"""
generate.py - fully automated synthetic defect generation from the master defect plan.

One command runs the whole workflow:
  1. ANALYZE   every source photo (cached; done once per photo): clean or defect, panel
               corners, each defect's type and box. Default: local models on this
               computer, free (app/local_vision.py). --analyzer openai uses the paid API.
  2. EXTRACT   each source defect: cut out, segmented, its own surface painted out.
  3. PLACE     for every scenario row of the plan (Material Damage Scenarios sheet),
               make "Quantity of Images" images: pick a clean panel photo + a source
               defect of the scenario's type, place it in the scenario's zone at a random
               spot with size / orientation from the row.
  4. COMPOSE   --method (one or more):
                 classical  no AI, free: the defect is applied as a change of the clean
                            panel's own surface; nothing else in the photo changes.
                 local      free AI on this computer's GPU: the classical result's small
                            area around the defect is redrawn by Stable Diffusion
                            inpainting for depth/edges, then pasted back.
                 openai     PAID image API on a small masked crop; needs --allow-paid.
  5. QC + LABEL each image gets a defect mask + box; faint/failed results go to rejected/.
               manifest.csv + index.html (visual review page) are written per run.

Originals are never modified. Output: output/runs/<timestamp>/

Usage
  .venv\\Scripts\\python generate.py --dry-run                     # plan only, nothing runs
  .venv\\Scripts\\python generate.py --scenarios MAT-001-C04 --count 3
  .venv\\Scripts\\python generate.py --types Scratches Chips --method classical local
  .venv\\Scripts\\python generate.py                                # the whole plan

  Two specific photos instead of the photo library:
  .venv\\Scripts\\python generate.py --clean "Good Samples\\IMG_4872.jpg" \\
        --defect "Bad Samples\\IMG_4856.jpg" --scenarios MAT-001 --count 5
"""
from __future__ import annotations

import argparse
import dataclasses
import base64
import csv
import hashlib
import math
import html
import json
import random
import sys
import threading
import time
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app import analyze
from app.config import ANALYZER, IMAGE_MODEL, ROOT, RUNS_DIR
from app.defects import DefectPatch, extract
from app.imaging import decode, encode, load_upright, save_jpg, save_png
from app.place import (ai_inputs, ai_paste_back, ai_prompt, composite_classical,
                       composite_clone, plan_pattern, warp_to)
from app.scenarios import Scenario, load_scenarios

MANIFEST_FIELDS = [
    "file", "mask_file", "qc", "qc_reason", "scenario_id", "defect_type", "appearance",
    "face", "zone", "orientation", "size", "cat", "color_code", "color_name", "method",
    "base_photo", "defect_photo", "defect_index", "pattern", "copies", "bbox", "center",
    "angle_deg", "scale", "placement", "material", "plan_color_match", "other_defects",
    "surface_mismatch", "light_match", "focus_blur",
    "change_inside", "visibility", "attempts", "grown", "ai_kept", "seconds",
]


# ---------------------------------------------------------------------------
# Photo / patch caches (full-resolution photos are big; keep a few)
# ---------------------------------------------------------------------------
class PhotoCache:
    def __init__(self, size=8):
        self.size, self.d = size, OrderedDict()
        self.lock = threading.Lock()

    def get(self, rel: str) -> np.ndarray:
        with self.lock:
            return self._get(rel)

    def _get(self, rel: str) -> np.ndarray:
        if rel in self.d:
            self.d.move_to_end(rel)
            return self.d[rel]
        img = load_upright(ROOT / rel)
        self.d[rel] = img
        if len(self.d) > self.size:
            self.d.popitem(last=False)
        return img


PHOTOS = PhotoCache()
_PATCHES: dict[tuple, DefectPatch] = {}
_PATCH_LOCK = threading.Lock()


def get_patch(a: dict, i: int) -> DefectPatch:
    """The cut-out of defect i. Cached by photo + box + type (not by list position, which
    changes when people remove or add defects)."""
    from app import segment
    d = a["defects"][i]
    mp = segment.mask_path(a["file"], d["mask_id"]) if d.get("mask") and d.get("mask_id") else None
    mtime = mp.stat().st_mtime if mp is not None and mp.exists() else None
    key = (a["file"], tuple(round(v) for v in d["box"]), d["type"], mtime)
    with _PATCH_LOCK:
        if key not in _PATCHES:
            img = PHOTOS.get(a["file"])
            um = segment.load(a["file"], d["mask_id"], img.shape) if mtime else None
            _PATCHES[key] = extract(img, d["box"], a["file"], i, d["type"], d["on"],
                                    user_mask=um)
        return _PATCHES[key]


def base_holes(b: dict) -> list:
    """The drill / hardware holes in a blank panel photo (cached)."""
    from app.holes import find_holes
    return find_holes(b["file"], PHOTOS.get(b["file"]), b.get("front_face"))


def usable(src) -> bool:
    """Could the defect actually be traced? (Never fake it with a blob.)"""
    return bool(getattr(get_patch(*src), "ok", True))


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------
@dataclass
class Job:
    scenario: Scenario
    k: int
    method: str
    base: dict
    source: tuple[dict, int] | None   # (analysis, defect index); None = text-only (ai)
    seed: int
    mismatch: float | None = None     # how different the two surfaces look (0 = alike)
    same_panel: bool = False          # placed on the defect's own panel (base = its photo)
    fallback: tuple | None = None     # (bases, weights, mismatches): same-color panels to use
                                      # if it doesn't fit on its own panel
    alternates: tuple = ()            # other (source, base, same_panel, mismatch, fallback)
                                      # choices to try if this source doesn't fit anywhere


def pair_weights(src, bases, log=None) -> tuple[list[float], list[float]]:
    """Weights favouring clean panels whose surface looks like the source defect's own
    (brightness, colour, texture). Still random, so results stay varied, but a dark
    wood-grain defect rarely lands on a white weave panel when better panels exist."""
    from app.match import base_descriptor, mismatch, source_descriptor
    sd = source_descriptor(get_patch(*src))
    mm = [mismatch(sd, base_descriptor(b["file"], PHOTOS.get(b["file"]), b["front_face"]))
          for b in bases]
    best = min(mm)
    return [math.exp(-3.0 * (m - best)) for m in mm], mm


def quad_for(a: dict, sc: Scenario):
    return a["edge"] if sc.is_edge else a["front_face"]


def build_pools(analyses: dict, forced_clean=None, forced_defect=None,
                confirmed_only: bool = False):
    """Clean photos usable as bases, and source defects by type. With confirmed_only,
    only panels and defect types a person has confirmed are used."""
    bases, sources = [], defaultdict(list)
    for rel, a in analyses.items():
        if confirmed_only and a.get("model") == "local":
            if not a.get("panel_confirmed"):
                a = {**a, "front_face": None}
            a = {**a, "defects": [d for d in a["defects"] if d.get("confirmed")]}
        if forced_clean is not None:
            is_base = rel in forced_clean
        else:
            is_base = a["kind"] == "clean"
        if is_base:
            bases.append(a)
        if forced_defect is not None and rel not in forced_defect:
            continue
        if not is_base:
            for i, d in enumerate(a["defects"]):
                sources[d["type"]].append((a, i))
    return bases, sources


_PAIRS: dict = {}


def _material(a: dict) -> str:
    return (a.get("material") or "").strip().lower()


def placement_options(src, sc_bases, mode: str):
    """Where this real defect may go: its own panel (needs a panel outline on its photo)
    and/or clean panels of the same material. mode: both / same-panel / same-material /
    any (old behaviour: any clean panel, preferring similar-looking ones)."""
    a = src[0]
    own = bool(a.get("front_face") and a.get("panel_confirmed")) and mode in ("both", "same-panel")
    if mode == "any":
        others = list(sc_bases)
    elif mode in ("both", "same-material") and _material(a):
        others = [b for b in sc_bases if _material(b) == _material(a)]
    else:
        others = []
    return own, others


def _choose_base(src, opt, r: random.Random, args):
    """Where to put this source defect: (base, same_panel, mismatch, fallback).
    opt = (own panel allowed, clean panels of the same material)."""
    own, others = opt
    base, same_panel, mm, fb = None, False, None, None
    if own and (not others or r.random() < 0.5):
        base, same_panel, mm = src[0], True, 0.0
        if others and not args.dry_run:
            key = (src[0]["file"], src[1], tuple(b["file"] for b in others))
            if key not in _PAIRS:
                _PAIRS[key] = pair_weights(src, others)
            fb = (others, *_PAIRS[key])
    elif len(others) > 1 and not args.dry_run:
        key = (src[0]["file"], src[1], tuple(b["file"] for b in others))
        if key not in _PAIRS:
            _PAIRS[key] = pair_weights(src, others)
        w, mms = _PAIRS[key]
        j = r.choices(range(len(others)), weights=w)[0]
        base, mm = others[j], mms[j]
    else:
        base = r.choice(others)
    return base, same_panel, mm, fb


def plan_jobs(scenarios, bases, sources, args) -> tuple[list[Job], list[dict]]:
    jobs, skipped = [], []
    methods = args.method
    mode = getattr(args, "placement", "both")
    any_type = args.defect is not None    # two-photo mode: use that defect for any scenario
    if any_type:
        mode = "any"
    for sc in scenarios:
        n = args.count if args.count is not None else sc.quantity
        if n <= 0:
            continue
        sc_bases = [b for b in bases if quad_for(b, sc)]
        if any_type:
            srcs = [s for lst in sources.values() for s in lst]
        else:
            srcs = list(sources.get(sc.defect_type, []))
        # prefer source defects on the same kind of surface
        want = ("edge", "corner") if sc.is_edge else ("front_face",)
        same = [s for s in srcs if s[0]["defects"][s[1]]["on"] in want]
        srcs = same or srcs
        if not args.dry_run and srcs:
            srcs = [s for s in srcs if usable(s)]
        if not srcs and not ("openai" in methods and args.allow_text_only):
            skipped.append({"scenario_id": sc.id, "reason":
                            f"no source photo with a '{sc.defect_type}' defect that could be traced"})
            continue
        if sc.is_edge:           # edge strips are not supported for own-panel placement
            opts = {id(s): (False, list(sc_bases) if mode == "any" else
                            placement_options(s, sc_bases, mode)[1]) for s in srcs}
        else:
            opts = {id(s): placement_options(s, sc_bases, mode) for s in srcs}
        if not args.dry_run:
            for s_ in srcs:
                if getattr(get_patch(*s_), "hole", None):
                    # chipping around a hole: only the rim moves, onto a blank panel that
                    # has a hole of its own (never on a face without one, never on an edge)
                    own_, others_ = opts[id(s_)]
                    opts[id(s_)] = (False, [] if sc.is_edge else
                                    [b for b in others_ if base_holes(b)])
        placeable = [s for s in srcs if opts[id(s)][0] or opts[id(s)][1]]
        if srcs and not placeable:
            skipped.append({"scenario_id": sc.id, "reason":
                            f"no blank panel of the same material as any '{sc.defect_type}' "
                            "defect (chips around a hole also need a blank panel with a hole)"})
            continue
        srcs = placeable
        # the plan names a panel color per scenario: use defects on that color when we can
        pc = getattr(args, "plan_color", "prefer")
        if pc != "ignore" and srcs:
            on_color = [s for s in srcs if _material(s[0]) == sc.color_name.strip().lower()]
            if on_color:
                srcs = on_color
            elif pc == "strict":
                skipped.append({"scenario_id": sc.id, "reason":
                                f"no '{sc.defect_type}' defect photographed on {sc.color_name}"})
                continue
        for k in range(n):
            seed = int(hashlib.sha1(f"{args.seed}|{sc.id}|{k}".encode()).hexdigest()[:8], 16)
            r = random.Random(seed)
            src = r.choice(srcs) if srcs else None
            mm, same_panel = None, False
            if src is None:
                base = r.choice(sc_bases) if sc_bases else None
                if base is None:
                    continue
            else:
                base, same_panel, mm, fb = _choose_base(src, opts[id(src)], r, args)
            # substitutes, in random order, if this source turns out not to fit anywhere
            alts = ()
            if src is not None and not args.dry_run:
                rest = [s_ for s_ in srcs if s_ is not src]
                r.shuffle(rest)
                alts = tuple(rest[:4])
            for m in methods:
                if m != "openai" and src is None:
                    continue
                jobs.append(Job(sc, k + 1, m, base, src, seed, mm, same_panel,
                                fb if src is not None else None,
                                tuple((s_, opts[id(s_)]) for s_ in alts)))
    return jobs, skipped


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------
def call_image_model(crop_s, mask_png, ref, prompt, quality):
    images = [("target.jpg", encode(crop_s, ".jpg", 95), "image/jpeg")]
    if ref is not None:
        images.append(("reference.jpg", encode(ref, ".jpg", 95), "image/jpeg"))
    # no automatic retries: every attempt may be billed
    resp = analyze.client().with_options(max_retries=0, timeout=300).images.edit(
        model=IMAGE_MODEL, image=images, mask=("mask.png", encode(mask_png, ".png"), "image/png"),
        prompt=prompt, size="1024x1024", quality=quality, n=1, output_format="jpeg",
    )
    return decode(base64.b64decode(resp.data[0].b64_json))


def run_job(job: Job, out_dir: Path, args) -> dict:
    t0 = time.time()
    sc = job.scenario
    rng = random.Random(job.seed)
    base = PHOTOS.get(job.base["file"])
    quad = quad_for(job.base, sc)
    row = {
        "scenario_id": sc.id, "defect_type": sc.defect_type, "appearance": sc.appearance,
        "face": sc.face, "zone": sc.zone, "orientation": sc.orientation, "size": sc.size,
        "cat": sc.cat, "color_code": sc.color_code, "color_name": sc.color_name,
        "method": job.method, "base_photo": job.base["file"],
        "defect_photo": job.source[0]["file"] if job.source else "(text only)",
        "defect_index": job.source[1] if job.source else "",
    }

    if job.source:
        patch = get_patch(*job.source)
    else:   # text-only: a placeholder blob decides size/position; the model draws the defect
        patch = _blob_patch(sc)
    avoid, fixed_scale, others = None, None, []
    if job.same_panel:
        # the defect's own photo: keep its real size, stay clear of the defects already there
        # every defect still marked in the photo (confirmed or not) is avoided and labelled
        a = {**job.base, "defects": [d for d in job.base.get("defects_all", job.base["defects"])
                                     if not d.get("removed")]}
        others = list(range(len(a["defects"])))
        avoid = np.zeros(base.shape[:2], np.uint8)
        for d in a["defects"]:
            x0, y0, x1, y1 = map(int, d["box"])
            m_ = int(0.3 * max(x1 - x0, y1 - y0)) + 20
            avoid[max(0, y0 - m_):y1 + m_, max(0, x0 - m_):x1 + m_] = 1
        fixed_scale = (1.0 / patch.origin[2]) * rng.uniform(0.92, 1.0) \
            if getattr(patch, "origin", None) else 1.0
    if job.base.get("panel_mask") and not sc.is_edge:
        # the panel area a person painted: defects only go inside it
        from app import segment
        pm = segment.load(job.base["file"], "panel", base.shape)
        if pm is not None:
            pm = cv2.erode(pm, np.ones((9, 9), np.uint8))
            avoid = (pm == 0).astype(np.uint8) if avoid is None else (avoid | (pm == 0)).astype(np.uint8)
    row.update(placement="own panel" if job.same_panel else "same color",
               material=job.base.get("material", ""), other_defects=len(others),
               plan_color_match="yes" if _material(job.base) == sc.color_name.strip().lower()
               else "no")
    light = None
    if job.method == "classical" and not sc.is_edge:
        from app.match import base_descriptor
        light = base_descriptor(job.base["file"], base, quad)["light"]
    from app.config import MIN_DEFECT_SIZE, MIN_VISIBILITY, RETRIES, RETRY_GROW
    from app.match import visibility
    # Only the free local methods are retried; a paid image call is never repeated.
    n_try = RETRIES if job.method == "classical" else 1
    holes = base_holes(job.base) if getattr(patch, "hole", None) else None
    best = None
    for attempt in range(n_try):
        grow = RETRY_GROW[min(attempt, len(RETRY_GROW) - 1)]
        r_ = rng if attempt == 0 else random.Random(job.seed * 7919 + attempt)
        res = _attempt(job, args, base, quad, patch, sc, r_, light, avoid, fixed_scale, grow,
                       holes)
        if res is None and fixed_scale is not None:
            # own panel: the defect at its real photographed size is often longer than the
            # plan's zone (a 1600 px scratch vs a 600 px "Top Left"); size it by the plan instead
            res = _attempt(job, args, base, quad, patch, sc, r_, light, avoid, None, grow,
                           holes)
            if res is not None:
                res[5]["placement"] = "own panel (resized to fit zone)"
        if res is None:
            continue
        img, label, pl, pattern, placements, extra = res
        vis, size = visibility(img, base, label) if label.any() else (0.0, 0)
        diff = np.abs(cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.int16)[..., 0]
                      - cv2.cvtColor(base, cv2.COLOR_BGR2LAB).astype(np.int16)[..., 0])
        inside = float(diff[label > 0].mean()) if label.any() else 0.0
        qc, reason = "pass", ""
        if label.sum() < 20:
            qc, reason = "fail", "no visible defect in the result"
        elif float(extra.get("ai_kept", 1)) < 0.5:
            qc, reason = "fail", f"AI washed the defect out (kept {float(extra['ai_kept']):.0%})"
        elif size < MIN_DEFECT_SIZE * max(base.shape[:2]):
            qc, reason = "fail", f"too small to see ({size} px)"
        elif vis < MIN_VISIBILITY:
            qc, reason = "fail", (f"blends into the panel's texture (visibility {vis:.1f}, "
                                  f"needs {MIN_VISIBILITY})")
        elif inside < args.min_change:
            qc, reason = "fail", f"too faint (mean change {inside:.1f} < {args.min_change})"
        cand = (qc == "pass", vis, img, label, pl, pattern, placements, extra, inside, qc,
                reason, attempt, grow)
        if best is None or cand[:2] > best[:2]:
            best = cand
        if qc == "pass":
            break
    if best is None:
        if job.same_panel and job.fallback:
            # no room in that zone of its own photo: use a clean panel of the same color
            others, w, mms = job.fallback
            j = random.Random(job.seed).choices(range(len(others)), weights=w)[0]
            return run_job(dataclasses.replace(job, base=others[j], mismatch=mms[j],
                                               same_panel=False, fallback=None), out_dir, args)
        if job.alternates:
            # this defect has no room anywhere it may go: use another real defect of the type
            return _run_alternate(job, out_dir, args)
        if job.same_panel:
            why = (f"no free space in the {sc.zone or 'chosen'} zone of its own photo (the "
                   "defects already there are in the way) and no clean panel of the same "
                   "material to use instead")
        elif holes is not None:
            why = "no hole on that blank panel suits this chip (hole sizes too different)"
        else:
            why = f"could not fit the defect in the {sc.zone or 'chosen'} zone"
        return {**row, "qc": "fail", "qc_reason": why}
    (_, vis, img, label, pl, pattern, placements, extra, inside, qc, reason,
     attempt, grow) = best
    if qc != "pass" and job.alternates and job.method == "classical":
        # too faint even after the retries: another real defect of the type may show up
        # better. If none does, this (best) attempt is the one kept below.
        alt = _run_alternate(job, out_dir, args)
        if alt.get("qc") == "pass":
            return alt
    row.update(extra)
    if holes is not None:
        row["placement"] += " (around one of its holes)"
    row.update(center=f"{pl.center[0]:.0f},{pl.center[1]:.0f}", angle_deg=f"{pl.angle:.1f}",
               scale=f"{pl.scale:.3f}", pattern=pattern, copies=len(placements),
               surface_mismatch="" if job.mismatch is None else f"{job.mismatch:.2f}",
               light_match="" if pl.light_match is None else f"{pl.light_match:.2f}",
               visibility=f"{vis:.2f}", attempts=attempt + 1, grown=f"{grow:.1f}")

    ys, xs = np.nonzero(label)       # bbox / QC: the defect that was added
    bbox = f"{xs.min()},{ys.min()},{xs.max()},{ys.max()}" if len(xs) else ""
    if others:      # the mask also labels the real defects already in this photo
        label = np.maximum(label, (_existing_defects_mask(a, others, base.shape) > 0.5)
                           .astype(np.uint8))
    sub = "images" if qc == "pass" else "rejected"
    stem = f"{sc.id}_{job.k:03d}_{job.method}"
    img_path = out_dir / sub / sc.id / f"{stem}.jpg"
    mask_path = out_dir / sub / sc.id / f"{stem}_mask.png"
    save_jpg(img_path, img)
    save_png(mask_path, label * 255)
    _save_preview(out_dir / "previews" / f"{stem}.jpg", img, label, pl.center)
    return {**row, "file": str(img_path.relative_to(out_dir)),
            "mask_file": str(mask_path.relative_to(out_dir)), "qc": qc, "qc_reason": reason,
            "bbox": bbox, "change_inside": f"{inside:.1f}",
            "seconds": f"{time.time() - t0:.1f}"}


def _run_alternate(job: Job, out_dir: Path, args) -> dict:
    """Run the job again with the next substitute source defect."""
    (src2, opt2), rest = job.alternates[0], job.alternates[1:]
    r2 = random.Random(job.seed * 31 + len(rest))
    base2, same2, mm2, fb2 = _choose_base(src2, opt2, r2, args)
    return run_job(dataclasses.replace(job, source=src2, base=base2, same_panel=same2,
                                       mismatch=mm2, fallback=fb2, alternates=rest),
                   out_dir, args)


def _attempt(job, args, base, quad, patch, sc, rng, light, avoid, fixed_scale, grow,
             holes=None):
    """One try at placing and blending the defect. Returns (image, label, first placement,
    pattern, placements, extra manifest fields) or None if it doesn't fit the zone."""
    pattern, placements = plan_pattern(base.shape, quad, patch, sc, rng, light=light,
                                       avoid=avoid, fixed_scale=fixed_scale, grow=grow,
                                       holes=holes)
    if not placements:
        return None
    pl = placements[0]
    extra = {}
    if job.method == "classical":
        # every copy is the same real defect, applied one after another
        img, alpha = base, np.zeros(base.shape[:2], np.float32)
        for p_ in placements:
            if getattr(patch, "clone", False):     # chips: real pixels, blended in
                img, a_ = composite_clone(img, patch, p_, quad, rng)
            else:
                img, a_ = composite_classical(img, patch, p_, quad, rng)
            alpha = np.maximum(alpha, a_)
        extra["focus_blur"] = f"{getattr(pl, 'focus_blur', 0.0):.1f}"
        label = (alpha > 0.5).astype(np.uint8)
    elif job.method == "local":
        from app import local_inpaint
        draft, alpha = composite_classical(base, patch, pl, quad, rng)
        window, crop, _, _, region, _ = ai_inputs(base, patch, pl, alpha)
        x0, y0, side = window
        refined = local_inpaint.refine(draft[y0:y0 + side, x0:x0 + side], region, sc,
                                       job.seed, strength=args.strength)
        img, lab = ai_paste_back(base, crop, refined, window, region)
        label = ((lab > 0) | (alpha > 0.5)).astype(np.uint8)
        # the AI must not wash the defect out: compare with the classical draft
        core = alpha > 0.5
        if core.any():
            Lb = cv2.cvtColor(base, cv2.COLOR_BGR2LAB)[..., 0].astype(np.int16)
            kept = (np.abs(cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.int16) - Lb)[core].mean()
                    / max(1.0, np.abs(cv2.cvtColor(draft, cv2.COLOR_BGR2LAB)[..., 0].astype(np.int16) - Lb)[core].mean()))
            extra["ai_kept"] = f"{kept:.2f}"
    else:
        alpha = warp_to(base.shape, patch.alpha, pl.matrix)
        window, crop, crop_s, mask_png, region, ref = ai_inputs(base, patch, pl, alpha)
        if not job.source:
            ref = None
        gen = call_image_model(crop_s, mask_png, ref, ai_prompt(sc, ref is not None),
                               args.quality)
        img, lab = ai_paste_back(base, crop, gen, window, region)
        label = (lab > 0).astype(np.uint8)

    return img, label, pl, pattern, placements, extra


def _existing_defects_mask(a: dict, idx: list[int], shape) -> np.ndarray:
    """Masks of the defects already in a photo, at their original places."""
    out = np.zeros(shape[:2], np.float32)
    for i in idx:
        p = get_patch(a, i)
        if getattr(p, "ok", True) and getattr(p, "origin", None) and p.alpha.max() > 0:
            cx0, cy0, s_ = p.origin
            M = np.float32([[1 / s_, 0, cx0], [0, 1 / s_, cy0]])
            out = np.maximum(out, cv2.warpAffine(p.alpha, M, (shape[1], shape[0])))
        else:           # couldn't trace it (e.g. a hole): label its whole box
            x0, y0, x1, y1 = map(int, a["defects"][i]["box"])
            out[y0:y1, x0:x1] = 1.0
    return out


def _blob_patch(sc: Scenario) -> DefectPatch:
    """Stand-in shape for text-only ai jobs: an elongated ellipse (scratches/cracks/cuts)
    or a round spot (everything else)."""
    long = any(k in sc.defect_type.lower() for k in ("scratch", "crack", "cut"))
    w, h = (200, 24) if long else (90, 90)
    a = np.zeros((h + 20, w + 20), np.float32)
    cv2.ellipse(a, ((w + 20) / 2, (h + 20) / 2), (w, h), 0, 0, 360, 1.0, -1)
    img = np.full((*a.shape, 3), 128, np.uint8)
    return DefectPatch(img, img, a, 0.0, "(text only)", 0, sc.defect_type, "front_face")


def _save_preview(path: Path, img, label, center):
    """Small review image: whole photo with a box | zoom on the defect."""
    ys, xs = np.nonzero(label)
    if len(xs):
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    else:
        x0 = x1 = int(center[0]); y0 = y1 = int(center[1])
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    r = max(120, int(1.6 * max(x1 - x0, y1 - y0)))
    zx0, zy0 = max(0, cx - r), max(0, cy - r)
    zoom = img[zy0:cy + r, zx0:cx + r]
    zoom = cv2.resize(zoom, (400, 400), interpolation=cv2.INTER_AREA)
    full = img.copy()
    t = max(3, img.shape[1] // 300)
    cv2.rectangle(full, (int(x0) - 3 * t, int(y0) - 3 * t), (int(x1) + 3 * t, int(y1) + 3 * t),
                  (0, 0, 255), t)
    s = 400 / full.shape[0]
    full = cv2.resize(full, (int(full.shape[1] * s), 400), interpolation=cv2.INTER_AREA)
    save_jpg(path, np.hstack([full, zoom]), 85)


def write_index(out_dir: Path, rows: list[dict], skipped: list[dict]):
    by_sc = defaultdict(list)
    for r in rows:
        by_sc[r["scenario_id"]].append(r)
    parts = ["<!DOCTYPE html><meta charset='utf-8'><title>Synthetic defects - review</title>",
             "<style>body{font:14px system-ui;margin:24px;background:#f6f6f4;color:#222}"
             "h2{margin:28px 0 4px}.meta{color:#666;margin-bottom:8px}"
             ".grid{display:flex;flex-wrap:wrap;gap:12px}.card{background:#fff;padding:8px;"
             "border-radius:6px;box-shadow:0 1px 3px #0002;font-size:12px}"
             ".card img{height:220px;display:block}.fail{outline:2px solid #c33}"
             ".fail b{color:#c33}</style>",
             f"<h1>Synthetic defects - {html.escape(out_dir.name)}</h1>",
             f"<p>{sum(r['qc'] == 'pass' for r in rows)} passed, "
             f"{sum(r['qc'] != 'pass' for r in rows)} rejected, {len(skipped)} scenarios skipped "
             "(see skipped.csv).</p>"]
    for sid, rs in by_sc.items():
        r0 = rs[0]
        parts.append(f"<h2>{html.escape(sid)}</h2><div class='meta'>"
                     + html.escape(" | ".join(x for x in (r0["defect_type"], r0["appearance"],
                                                          r0["face"], r0["zone"],
                                                          r0["orientation"], r0["size"],
                                                          r0["cat"]) if x))
                     + "</div><div class='grid'>")
        for r in rs:
            stem = Path(r.get("file") or f"{sid}_x").stem
            cls = "card" + ("" if r["qc"] == "pass" else " fail")
            prev = f"previews/{stem}.jpg"
            parts.append(
                f"<div class='{cls}'><a href='{html.escape(r.get('file', ''))}'>"
                f"<img src='{html.escape(prev)}' loading='lazy'></a>"
                f"<b>{html.escape(r['method'])}</b> {html.escape(r['qc'])} "
                f"{html.escape(r.get('qc_reason', ''))}<br>base: {html.escape(Path(r['base_photo']).name)}"
                f" | defect: {html.escape(Path(str(r['defect_photo'])).name)}</div>")
        parts.append("</div>")
    (out_dir / "index.html").write_text("\n".join(parts), encoding="utf-8")


# ---------------------------------------------------------------------------
def select_scenarios(all_sc: list[Scenario], args) -> list[Scenario]:
    out = all_sc
    if args.scenarios:
        out = [s for s in out if any(s.id == p or s.id.startswith(p + "-") or
                                     s.id.startswith(p) for p in args.scenarios)]
    if args.types:
        t = {x.lower() for x in args.types}
        out = [s for s in out if s.defect_type.lower() in t]
    if args.faces:
        f = {x.lower() for x in args.faces}
        out = [s for s in out if s.face.lower() in f]
    if args.max_scenarios:
        out = out[:args.max_scenarios]
    return out


class PipelineError(Exception):
    """A run can't start (bad options, missing photos, paid API not allowed)."""


class Stopped(Exception):
    """The run was stopped by the user."""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--scenarios", nargs="+", help="scenario IDs or prefixes, e.g. MAT-001 MAT-005-C04")
    p.add_argument("--types", nargs="+", help="defect types, e.g. Scratches Chips")
    p.add_argument("--faces", nargs="+", help='faces, e.g. "Front Face"')
    p.add_argument("--max-scenarios", type=int, help="only the first N matching scenarios")
    p.add_argument("--count", type=int, help="images per scenario (default: the plan's quantity)")
    p.add_argument("--method", nargs="+", default=["classical"],
                   choices=["classical", "local", "openai"],
                   help="classical / local are free; openai is paid and needs --allow-paid")
    p.add_argument("--analyzer", default=ANALYZER, choices=["local", "openai"],
                   help="photo analysis: local (free, default) or openai (paid)")
    p.add_argument("--allow-paid", action="store_true",
                   help="required for anything that calls the paid OpenAI API")
    p.add_argument("--strength", type=float, default=0.5,
                   help="method local: how much the AI may redraw the defect area (0-1)")
    p.add_argument("--quality", default="low", choices=["low", "medium", "high"],
                   help="method openai: image quality")
    p.add_argument("--allow-text-only", action="store_true",
                   help="method openai: generate from the description when no source photo "
                        "of the defect type exists")
    p.add_argument("--clean", nargs="+", help="use only these clean photo(s) as bases")
    p.add_argument("--defect", nargs="+", help="use only these defect photo(s) as sources")
    p.add_argument("--min-change", type=float, default=4.0,
                   help="QC: minimum mean brightness change inside the defect")
    p.add_argument("--workers", type=int, default=4, help="parallel jobs (method openai only)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--placement", default="same-material", choices=["same-material", "any"],
                   help="which blank panels defects go on: the same material as the defect's "
                        "own panel (default) or any blank panel. A defect photo is never "
                        "used as the base.")
    p.add_argument("--plan-color", default="prefer", choices=["prefer", "strict", "ignore"],
                   help="use defects/panels of the scenario's color from the plan: prefer "
                        "(default; else any color pair), strict (skip if none), ignore")
    p.add_argument("--confirmed-only", action="store_true",
                   help="use only panel outlines and defect types a person confirmed")
    p.add_argument("--no-analyze", action="store_true",
                   help="use only photos that are already analyzed")
    p.add_argument("--dry-run", action="store_true",
                   help="analyze nothing, generate nothing: print the plan from cached analysis")
    return p


def default_options() -> argparse.Namespace:
    return build_parser().parse_args([])


def run(args, log=print, should_stop=lambda: False, progress=lambda done, total: None) -> dict:
    """The whole workflow. Used by the command line and by the web app."""
    paid = [x for x in (["analysis"] if args.analyzer == "openai" else [])
            + (["image generation"] if "openai" in args.method else [])]
    if paid and not args.allow_paid and not args.dry_run:
        raise PipelineError(f"This run would use the PAID OpenAI API for: {', '.join(paid)}. "
                            "Check the call count with a dry run first, then allow paid use.")

    scenarios = select_scenarios(load_scenarios(), args)
    log(f"Scenarios selected: {len(scenarios)}")
    summary = {"scenarios": len(scenarios), "planned": 0, "paid_calls": 0, "skipped": [],
               "out_dir": None, "passed": 0, "done": 0}
    if not scenarios:
        return summary

    # 1. analyze
    if args.clean or args.defect:
        if not (args.clean and args.defect):
            raise PipelineError("--clean and --defect go together")
        photos = [ROOT / x for x in args.clean + args.defect]
        for ph in photos:
            if not ph.exists():
                raise PipelineError(f"Not found: {ph}")
    else:
        photos = analyze.list_photos()
    analyses = analyze.analyze_all(photos, dry_run=args.dry_run or args.no_analyze,
                                   analyzer=args.analyzer, log=log, should_stop=should_stop)
    if args.no_analyze and len(analyses) < len(photos):
        log(f"  {len(photos) - len(analyses)} photos are not analyzed yet and are not used "
            "(run the analysis first to include them).")
    from app import materials
    n_new = materials.ensure(analyses, log=log)
    if n_new:
        log(f"Suggested panel materials for {n_new} photo(s).")
    analyses = analyze.apply_corrections(analyses)

    norm = lambda xs: {str((ROOT / x).resolve().relative_to(ROOT)) for x in xs} if xs else None
    bases, sources = build_pools(analyses, norm(args.clean), norm(args.defect),
                                 confirmed_only=args.confirmed_only)
    log(f"Clean bases: {len(bases)}  source defects: "
          + (", ".join(f"{t} {len(v)}" for t, v in sorted(sources.items())) or "none"))

    # 2. plan
    jobs, skipped = plan_jobs(scenarios, bases, sources, args)
    n_ai = sum(j.method == "openai" for j in jobs)
    log(f"Images planned: {len(jobs)}  (paid OpenAI image calls: {n_ai})  "
        f"scenarios skipped: {len(skipped)}")
    summary.update(planned=len(jobs), paid_calls=n_ai, skipped=skipped)
    reasons = defaultdict(int)
    for s in skipped:
        reasons[s["reason"]] += 1
    for r, c in sorted(reasons.items(), key=lambda x: -x[1]):
        log(f"  skipped {c:4d}: {r}")
    if args.dry_run or not jobs:
        return summary

    # 3-5. generate
    out_dir = RUNS_DIR / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True)
    summary["out_dir"] = str(out_dir)
    (out_dir / "run.json").write_text(json.dumps(vars(args), indent=2))
    with open(out_dir / "skipped.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["scenario_id", "reason"])
        w.writeheader()
        w.writerows(skipped)

    # extract patches up front (single-threaded, cached)
    for j in jobs:
        if j.source:
            get_patch(*j.source)

    if n_ai:
        analyze.client()   # create the API client once, before the worker threads start
    rows = []
    workers = args.workers if n_ai else 1
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_run_unless_stopped, j, out_dir, args, should_stop): j for j in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            j = futs[fut]
            progress(i, len(jobs))
            try:
                r = fut.result()
            except Stopped:
                continue
            except Exception as e:
                r = {"scenario_id": j.scenario.id, "defect_type": j.scenario.defect_type,
                     "appearance": j.scenario.appearance, "face": j.scenario.face,
                     "zone": j.scenario.zone, "orientation": j.scenario.orientation,
                     "size": j.scenario.size, "cat": j.scenario.cat, "method": j.method,
                     "base_photo": j.base["file"],
                     "defect_photo": j.source[0]["file"] if j.source else "(text only)",
                     "qc": "error", "qc_reason": f"{type(e).__name__}: {str(e)[:300]}"}
            rows.append(r)
            log(f"  [{i}/{len(jobs)}] {r['scenario_id']} #{j.k} {j.method}: {r['qc']} "
                f"{r.get('qc_reason', '')}")

    rows.sort(key=lambda r: (r["scenario_id"], r.get("file", "")))
    with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    write_index(out_dir, rows, skipped)
    ok = sum(r["qc"] == "pass" for r in rows)
    summary.update(passed=ok, done=len(rows))
    stopped = " (stopped early)" if should_stop() else ""
    log(f"Done{stopped}: {ok}/{len(rows)} passed QC.  Review: {out_dir / 'index.html'}")
    return summary


def _run_unless_stopped(job, out_dir, args, should_stop):
    if should_stop():
        raise Stopped()
    return run_job(job, out_dir, args)


def main():
    args = build_parser().parse_args()
    try:
        run(args)
    except PipelineError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
