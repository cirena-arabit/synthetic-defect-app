"""Local web app for the synthetic defect pipeline.

Start with:  .venv\\Scripts\\python run_app.py      (opens http://127.0.0.1:8000)

Pages (single page, static/index.html):
  Photos    upload photos, run the (free, local) analysis, check / correct what was found
  Generate  choose scenarios from the master plan + method, start, watch progress
  Runs      review generated images, approve / reject, download approved ones

The server listens on 127.0.0.1 only (this computer). Paid OpenAI use is not offered in
the app at all; it stays a command-line option (generate.py --allow-paid).
"""
from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import generate
from app import analyze
from app import workbook as ref
from app.config import ANALYZER, IMAGE_EXTS, ROOT, RUNS_DIR, SOURCE_FOLDERS
from app.imaging import encode, file_hash, load_upright
from app.scenarios import load_scenarios
from app.web.jobs import JobRunner

STATIC = Path(__file__).parent / "static"
THUMBS = ROOT / "output" / "thumbs"

app = FastAPI(title="Synthetic Defect Generator")
jobs = JobRunner()


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _safe_photo(rel: str) -> Path:
    """Only files inside the configured photo folders may be read."""
    p = (ROOT / rel).resolve()
    folders = [(ROOT / f).resolve() for f in SOURCE_FOLDERS]
    if not any(f in p.parents for f in folders) or not p.is_file():
        raise HTTPException(404, "photo not found")
    return p


def _safe_run(name: str) -> Path:
    if not re.fullmatch(r"[0-9]{8}-[0-9]{6}", name):
        raise HTTPException(404, "run not found")
    d = RUNS_DIR / name
    if not d.is_dir():
        raise HTTPException(404, "run not found")
    return d


def _analyses() -> dict:
    """Cached analysis of every photo (no analysis is run here)."""
    cache = analyze.load_cache()
    key_suffix = ":local" if ANALYZER == "local" else ""
    out = {}
    for p in analyze.list_photos():
        a = cache.get(file_hash(p) + key_suffix)
        if a:
            out[str(p.relative_to(ROOT))] = a
    return out


def _gpu() -> str:
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)"
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------
@app.get("/api/status")
def status():
    photos = analyze.list_photos()
    analyzed = _analyses()
    return {"photos": len(photos), "analyzed": len(analyzed), "analyzer": ANALYZER,
            "gpu": _gpu(), "job": jobs.snapshot()}


# ---------------------------------------------------------------------------
# photos
# ---------------------------------------------------------------------------
@app.get("/api/photos")
def photos():
    analyzed = analyze.apply_corrections(_analyses())
    corr = analyze.load_corrections()
    out = []
    for p in analyze.list_photos():
        rel = str(p.relative_to(ROOT))
        a = analyzed.get(rel)
        folder = p.parent.relative_to(ROOT).as_posix()
        item = {"file": rel, "folder": folder, "name": p.name, "analyzed": bool(a),
                "kind": a["kind"] if a else
                {"base": "clean", "defect": "defect"}.get(SOURCE_FOLDERS.get(folder), "defect"),
                "panel": bool(a and a.get("front_face")), "size": a["size"] if a else None,
                "panel_confirmed": bool(a and a.get("panel_confirmed")),
                "front_face": a.get("front_face") if a else None, "defects": [],
                "material": a.get("material", "") if a else "",
                "material_suggested": a.get("material_suggested", "") if a else "",
                "material_candidates": a.get("material_candidates", []) if a else [],
                "panel_mask": bool(a and a.get("panel_mask")),
                "material_confirmed": bool(a and a.get("material_confirmed"))}
        if a:
            for i, d in enumerate(a.get("defects_all", a["defects"])):
                item["defects"].append({"index": i, "type": d["type"], "box": d["box"],
                                        "confidence": d.get("confidence", 0),
                                        "confirmed": bool(d.get("confirmed")),
                                        "removed": bool(d.get("removed")),
                                        "added": bool(d.get("added")),
                                        "mask": bool(d.get("mask")),
                                        "mask_auto": bool(d.get("mask_auto")),
                                        "review": d.get("outline_review")})
        item["kind_corrected"] = bool(corr.get(rel, {}).get("kind"))
        out.append(item)
    return out


@app.get("/api/photo")
def photo(file: str, w: int = 480):
    p = _safe_photo(file)
    w = max(64, min(w, 2400))
    THUMBS.mkdir(parents=True, exist_ok=True)
    key = f"{file_hash(p)[:16]}_{w}.jpg"
    t = THUMBS / key
    if not t.exists():
        img = load_upright(p)
        s = w / img.shape[1]
        img = cv2.resize(img, (w, round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
        t.write_bytes(encode(img, ".jpg", 85))
    return FileResponse(t, media_type="image/jpeg")


@app.get("/api/cutout")
def cutout(file: str, i: int):
    """What will be cut out of defect i (index as in /api/photos): the photo crop with the
    traced defect in red. Header X-Traced: 1/0 says whether tracing worked."""
    import cv2
    import numpy as np
    import generate as gen
    from app.imaging import encode
    _safe_photo(file)
    a = analyze.apply_corrections(_analyses()).get(file)
    if a is None or not (0 <= i < len(a["defects_all"])):
        raise HTTPException(404, "no such defect")
    p = gen.get_patch({**a, "defects": a["defects_all"]}, i)
    im = p.image.copy()
    sel = p.alpha > 0.3
    im[sel] = (0.35 * im[sel] + 0.65 * np.array([40, 40, 230])).astype(np.uint8)
    s_ = 360 / max(im.shape[:2])
    if s_ < 1:
        im = cv2.resize(im, None, fx=s_, fy=s_, interpolation=cv2.INTER_AREA)
    return Response(encode(im, ".jpg", 88), media_type="image/jpeg",
                    headers={"X-Traced": "1" if getattr(p, "ok", True) else "0",
                             "X-Reason": getattr(p, "reason", ""),
                             "X-Hole": "1" if getattr(p, "hole", None) else "0",
                             "Cache-Control": "no-store"})


@app.get("/api/coverage")
def coverage():
    """What can be generated: for each defect type and panel material, how many checked
    source defects there are, how many checked clean panels of that material, and how many
    of those chips surround a hole (they also need a blank panel with a hole)."""
    from collections import defaultdict
    analyzed = analyze.apply_corrections(_analyses())
    bases, sources = generate.build_pools(analyzed, confirmed_only=True)
    panels, holed = defaultdict(int), defaultdict(int)
    for b in bases:
        if b.get("front_face") and b.get("material"):
            panels[b["material"]] += 1
            holed[b["material"]] += bool(generate.base_holes(b))
    cells = defaultdict(lambda: {"sources": 0, "hole_chips": 0})
    for t, lst in sources.items():
        for a, i in lst:
            m = a.get("material") or "(no material)"
            cells[(t, m)]["sources"] += 1
            if "chip" in t.lower():
                cells[(t, m)]["hole_chips"] += bool(getattr(generate.get_patch(a, i), "hole", None))
    mats = sorted(set(panels) | {m for _, m in cells})
    types = [x.name for x in ref.defects()]
    return {"materials": mats, "panels": dict(panels), "holed": dict(holed), "types": types,
            "cells": [{"type": t, "material": m, **v} for (t, m), v in cells.items()]}


@app.get("/api/colors")
def guide_colors():
    """The Bobrick CGL colors guide: name, code, pattern family."""
    from app import colors
    colors.swatches()
    return [{"name": n, "code": c, "family": f, "swatch": f"/api/swatch/{colors.slug(n)}.jpg"}
            for n, c, f, _ in colors.COLORS]


@app.get("/api/swatch/{name}")
def swatch(name: str):
    from app import colors
    colors.swatches()
    f = colors.SWATCH_DIR / Path(name).name
    if f.suffix != ".jpg" or not f.exists():
        raise HTTPException(404, "no such swatch")
    return FileResponse(f, headers={"Cache-Control": "max-age=86400"})


def _suggest_materials_in_background():
    import threading

    def work():
        try:
            from app import materials
            materials.ensure(_analyses())
        except Exception as e:           # never take the app down for a suggestion
            print("material suggestions failed:", e)
    threading.Thread(target=work, daemon=True).start()


_suggest_materials_in_background()


# ---------------------------------------------------------------------------
# click-to-select shapes (Segment Anything, local GPU)
# ---------------------------------------------------------------------------
def _locked(fn):
    """Run an endpoint while holding the corrections lock (no lost updates when the
    outline job and a person save at the same moment)."""
    import functools

    @functools.wraps(fn)
    def run(*a, **kw):
        with analyze.CORR_LOCK:
            return fn(*a, **kw)
    return run


def _png(mask: np.ndarray) -> Response:
    ok, buf = cv2.imencode(".png", (mask > 0).astype(np.uint8) * 255)
    return Response(buf.tobytes(), media_type="image/png", headers={"Cache-Control": "no-store"})


def _target(t: str) -> str:
    if t != "panel" and not re.fullmatch(r"d\d{1,3}", t):
        raise HTTPException(400, "target must be 'panel' or 'd<index>'")
    return t


class SegmentRequest(BaseModel):
    file: str
    points: list[list[float]] = []        # [x, y, 1 = add / 0 = remove], photo pixels
    box: list[float] | None = None        # [x0, y0, x1, y1], photo pixels


@app.post("/api/segment")
def segment_click(r: SegmentRequest):
    from app import segment
    _safe_photo(r.file)
    if not r.points and r.box is None:
        raise HTTPException(400, "give a click or a box")
    pts = [(p[0], p[1], int(p[2])) for p in r.points if len(p) == 3]
    try:
        return _png(segment.predict(r.file, pts, r.box))
    except Exception as e:                # e.g. GPU out of memory: say so, keep running
        raise HTTPException(500, f"selection model failed: {e}")


@app.get("/api/segment/status")
def segment_status():
    from app import segment
    return {"loaded": segment.loaded()}


@app.get("/api/mask")
def mask_get(file: str, target: str):
    from app import segment
    _safe_photo(file)
    m = segment.load(file, _target(target))
    if m is None:
        raise HTTPException(404, "no saved shape")
    return _png(m)


def _order_quad(pts: np.ndarray) -> list[list[int]]:
    s, d = pts.sum(1), np.diff(pts, axis=1)[:, 0]
    q = [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]]
    return [[int(round(x)), int(round(y))] for x, y in q]


class MaskSave(BaseModel):
    file: str
    target: str
    png: str | None = None                # data URL / base64 PNG (white = selected); None deletes


@app.post("/api/mask")
@_locked
def mask_save(r: MaskSave):
    import base64
    from app import segment
    _safe_photo(r.file)
    t = _target(r.target)
    corr = analyze.load_corrections()
    entry = corr.setdefault(r.file, {})
    if r.png is None:
        segment.delete(r.file, t)
        if t == "panel":
            entry.pop("panel_mask", None)
            if entry.pop("front_face_from_mask", None):
                entry.pop("front_face", None)
        else:
            entry.get("defects", {}).get(t[1:], {}).pop("mask", None)
        analyze.save_corrections(corr)
        return {"ok": True}
    raw = base64.b64decode(r.png.split(",", 1)[-1])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise HTTPException(400, "not an image")
    if img.ndim == 3:
        img = img[..., 3] if img.shape[2] == 4 and img[..., 3].min() < 255 else img[..., :3].max(2)
    m = (img > 127).astype(np.uint8)
    if m.sum() < 8:
        raise HTTPException(400, "the shape is empty")
    work, s = segment.work_image(r.file)
    if m.shape[:2] != work.shape[:2]:
        m = cv2.resize(m, (work.shape[1], work.shape[0]), interpolation=cv2.INTER_NEAREST)
    segment.save(r.file, t, m)
    if t == "panel":
        # zones of the plan (top / middle / ...) still need 4 corners: the rotated rectangle
        # around the painted area, in full-photo pixels
        ys, xs = np.nonzero(m)
        box = cv2.boxPoints(cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))) / s
        H, W = work.shape[0] / s, work.shape[1] / s
        box[:, 0], box[:, 1] = box[:, 0].clip(0, W - 1), box[:, 1].clip(0, H - 1)
        entry["front_face"], entry["front_face_from_mask"] = _order_quad(box), True
        entry["panel_mask"] = True
    else:
        dc = entry.setdefault("defects", {}).setdefault(t[1:], {})
        dc["mask"] = True
        dc.pop("mask_auto", None)          # a person saved it: reviewed
        dc.pop("outline_review", None)
    analyze.save_corrections(corr)
    return {"ok": True}


@app.post("/api/job/outline")
def job_outline():
    """Outline every defect that has no saved outline yet with the selection model.
    Saved as 'auto - check' (mask_auto) so people can see which ones they reviewed."""
    def fn(log, should_stop, progress):
        from app import segment
        an = analyze.apply_corrections(_analyses())
        todo = [(rel, d) for rel, a in sorted(an.items()) if a["kind"] == "defect"
                for d in a["defects"] if not d.get("mask")]
        log(f"Defects to outline: {len(todo)} (already outlined ones are kept)")
        done = failed = 0
        for k, (rel, d) in enumerate(todo, 1):
            if should_stop():
                log("Stopped.")
                break
            progress(k - 1, len(todo))
            try:
                m = segment.auto_outline(rel, d["box"])
            except Exception as e:           # e.g. GPU memory: report and keep going
                m = None
                log(f"  {rel} #{d['mask_id']}: {e}")
            if m is None:
                failed += 1
                log(f"  {rel} {d['mask_id']} ({d['type']}): no clear outline - do this one by hand")
                continue
            with analyze.CORR_LOCK:
                corr = analyze.load_corrections()
                dc = corr.setdefault(rel, {}).setdefault("defects", {}).setdefault(d["mask_id"][1:], {})
                if dc.get("mask"):           # a person saved one meanwhile: keep theirs
                    continue
                segment.save(rel, d["mask_id"], m)
                dc["mask"], dc["mask_auto"] = True, True
                analyze.save_corrections(corr)
            done += 1
        progress(len(todo), len(todo))
        log(f"Outlined {done}; {failed} need a manual outline.")
        return {"outlined": done, "manual": failed}
    try:
        return {"id": jobs.start("outlining", fn)}
    except RuntimeError as e:
        raise HTTPException(409, str(e))


class Correction(BaseModel):
    file: str
    kind: str | None = None             # clean / defect / unusable
    defect_index: int | None = None
    type: str | None = None
    removed: bool | None = None
    add_box: list[float] | None = None  # [x0, y0, x1, y1] drawn by a person (needs type)
    front_face: list[list[float]] | None = None   # 4 corners
    panel_ok: bool | None = None
    material: str | None = None         # panel material / finish; "" clears the correction


@app.post("/api/photos/correct")
@_locked
def correct(c: Correction):
    _safe_photo(c.file)
    corr = analyze.load_corrections()
    entry = corr.setdefault(c.file, {})
    if c.kind:
        if c.kind not in ("clean", "defect", "unusable"):
            raise HTTPException(400, "bad kind")
        entry["kind"] = c.kind
    if c.defect_index is not None and c.add_box is None:
        d = entry.setdefault("defects", {}).setdefault(str(c.defect_index), {})
        if c.type is not None:
            names = [x.name for x in ref.defects()]
            if c.type not in names:
                raise HTTPException(400, "unknown defect type")
            d["type"] = c.type
        if c.removed is not None:
            d["removed"] = c.removed
    if c.add_box is not None:
        names = [x.name for x in ref.defects()]
        if c.type not in names or len(c.add_box) != 4:
            raise HTTPException(400, "a new box needs 4 numbers and a known defect type")
        x0, y0, x1, y1 = c.add_box
        box = [round(min(x0, x1)), round(min(y0, y1)), round(max(x0, x1)), round(max(y0, y1))]
        if box[2] - box[0] < 4 or box[3] - box[1] < 4:
            raise HTTPException(400, "box too small")
        entry.setdefault("added", []).append({"box": box, "type": c.type})
    if c.front_face is not None:
        if len(c.front_face) != 4 or any(len(q) != 2 for q in c.front_face):
            raise HTTPException(400, "front_face needs 4 corners")
        entry["front_face"] = [[round(x), round(y)] for x, y in c.front_face]
    if c.panel_ok is not None:
        entry["panel_ok"] = c.panel_ok
    if c.material is not None:
        from app import colors
        m = c.material.strip()
        if m and m not in colors.NAMES:
            raise HTTPException(400, "pick a color from the Bobrick colors guide")
        if m:
            entry["material"] = m
        else:
            entry.pop("material", None)
    analyze.save_corrections(corr)
    return {"ok": True}


@app.post("/api/photos/upload")
async def upload(kind: str = Form(...), files: list[UploadFile] = File(...)):
    folder = {"clean": "Uploads/Clean", "defect": "Uploads/Defect"}.get(kind)
    if not folder:
        raise HTTPException(400, "kind must be clean or defect")
    d = ROOT / folder
    d.mkdir(parents=True, exist_ok=True)
    saved = []
    for f in files:
        name = Path(f.filename or "photo.jpg").name
        if Path(name).suffix.lower() not in IMAGE_EXTS:
            continue
        data = await f.read()
        if cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) is None:
            continue   # not a readable image
        target = d / name
        n = 1
        while target.exists():
            target = d / f"{Path(name).stem}_{n}{Path(name).suffix}"
            n += 1
        target.write_bytes(data)
        saved.append(str(target.relative_to(ROOT)))
    return {"saved": saved}


@app.get("/api/defect-types")
def defect_types():
    return [d.name for d in ref.defects()]


# ---------------------------------------------------------------------------
# scenarios
# ---------------------------------------------------------------------------
@app.get("/api/scenarios")
def scenarios():
    return [s.__dict__ for s in load_scenarios()]


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------
@app.get("/api/job")
def job():
    return jobs.snapshot()


@app.post("/api/job/stop")
def job_stop():
    jobs.stop()
    return {"ok": True}


@app.post("/api/job/analyze")
def job_analyze():
    def fn(log, should_stop, progress):
        res = analyze.analyze_all(analyze.list_photos(), log=log, analyzer=ANALYZER,
                                  progress=progress, should_stop=should_stop)
        from app import materials
        materials.ensure(_analyses(), log=log)
        return {"analyzed": len(res)}
    try:
        return {"id": jobs.start("analysis", fn)}
    except RuntimeError as e:
        raise HTTPException(409, str(e))


class GenerateRequest(BaseModel):
    scenarios: list[str] = []
    types: list[str] = []
    faces: list[str] = []
    count: int | None = None
    methods: list[str] = ["classical"]
    strength: float = 0.5
    dry_run: bool = False
    seed: int = 1
    placement: str = "same-material"    # blank panels of the same material (only option)
    plan_color: str = "prefer"          # prefer / strict / ignore


@app.post("/api/job/generate")
def job_generate(r: GenerateRequest):
    # the app only transplants real defects; AI redrawing is not offered here
    if r.methods != ["classical"]:
        raise HTTPException(400, "the app only uses the classical (real defect) method")
    args = generate.default_options()
    args.scenarios = r.scenarios or None
    args.types = r.types or None
    args.faces = r.faces or None
    args.count = r.count
    args.method = r.methods
    args.strength = max(0.1, min(r.strength, 0.9))
    args.dry_run = r.dry_run
    args.seed = r.seed
    args.analyzer = ANALYZER
    args.allow_paid = False          # never from the web app
    args.no_analyze = True           # analysis is its own step (Photos tab)
    args.confirmed_only = True       # only what people checked on the Photos tab
    # defects only ever go on blank panels: own-panel placement was removed (2026-12-14)
    args.placement = "same-material"
    if r.plan_color not in ("prefer", "strict", "ignore"):
        raise HTTPException(400, "bad plan_color")
    args.plan_color = r.plan_color

    def fn(log, should_stop, progress):
        return generate.run(args, log=log, should_stop=should_stop, progress=progress)
    try:
        return {"id": jobs.start("dry run" if r.dry_run else "generation", fn)}
    except RuntimeError as e:
        raise HTTPException(409, str(e))


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------
def _manifest(d: Path) -> list[dict]:
    m = d / "manifest.csv"
    if not m.exists():
        return []
    with open(m, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _reviews(d: Path) -> dict:
    f = d / "review.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


@app.get("/api/runs")
def runs():
    out = []
    if RUNS_DIR.exists():
        for d in sorted(RUNS_DIR.iterdir(), reverse=True):
            if not d.is_dir() or not re.fullmatch(r"[0-9]{8}-[0-9]{6}", d.name):
                continue
            rows = _manifest(d)
            rv = _reviews(d)
            opts = json.loads((d / "run.json").read_text()) if (d / "run.json").exists() else {}
            made = [r for r in rows if r.get("file")]
            good = [r for r in made if r.get("qc") == "pass"]
            out.append({"name": d.name, "images": len(made), "not_made": len(rows) - len(made),
                        "passed": len(good),
                        "to_review": sum(1 for r in good if not rv.get(r["file"])),
                        "approved": sum(v == "approved" for v in rv.values()),
                        "rejected": sum(v == "rejected" for v in rv.values()),
                        "methods": opts.get("method"),
                        "scenarios": sorted({r["scenario_id"] for r in rows})[:6]})
    return out


@app.get("/api/runs/{name}")
def run_detail(name: str):
    d = _safe_run(name)
    rv = _reviews(d)
    rows = _manifest(d)
    for r in rows:
        r["review"] = rv.get(r.get("file", ""), "")
        r["preview"] = f"previews/{Path(r['file']).stem}.jpg" if r.get("file") else ""
    skipped = []
    if (d / "skipped.csv").exists():
        with open(d / "skipped.csv", encoding="utf-8") as f:
            skipped = list(csv.DictReader(f))
    return {"name": name, "rows": rows, "skipped": skipped}


def _run_row(d: Path, file: str) -> dict:
    row = next((r for r in _manifest(d) if r.get("file") == file), None)
    if row is None or not row.get("base_photo"):
        raise HTTPException(404, "image not in this run")
    return row


def _defect_label(d: Path, row: dict, shape) -> tuple[np.ndarray, list[float]]:
    """Where the defect is (the run's saved mask) and its center, at the photo's size."""
    label = np.zeros(shape[:2], np.uint8)
    mf = d / row["mask_file"] if row.get("mask_file") else None
    if mf and mf.exists():
        m = cv2.imread(str(mf), cv2.IMREAD_GRAYSCALE)
        if m is not None:
            if m.shape != label.shape:
                m = cv2.resize(m, (label.shape[1], label.shape[0]),
                               interpolation=cv2.INTER_NEAREST)
            label = (m > 127).astype(np.uint8)
    try:
        center = [float(v) for v in row.get("center", "").split(",")]
    except ValueError:
        center = []
    if len(center) != 2:
        center = [shape[1] / 2, shape[0] / 2]
    return label, center


@app.get("/api/runs/{name}/before")
def before_preview(name: str, file: str):
    """The clean partition photo the image was made from, laid out like the review preview
    (whole photo with the same red box | zoom on the same spot), for a before/after look."""
    d = _safe_run(name)
    row = _run_row(d, file)
    out = d / "previews_before" / f"{Path(file).stem}.jpg"
    if not out.exists():
        img = load_upright(_safe_photo(row["base_photo"]))
        label, center = _defect_label(d, row, img.shape)
        generate._save_preview(out, img, label, center)
    return FileResponse(out, media_type="image/jpeg")


@app.get("/api/runs/{name}/marked")
def marked(name: str, file: str, which: str = "after"):
    """Full-size photo with the red box around the defect: the new image (after) or the
    defect-free partition it was made from (before)."""
    if which not in ("after", "before"):
        raise HTTPException(400, "which must be after or before")
    d = _safe_run(name)
    row = _run_row(d, file)
    out = d / "previews_marked" / f"{Path(file).stem}_{which}.jpg"
    if not out.exists():
        if which == "after":
            src = (d / file).resolve()
            if d.resolve() not in src.parents or not src.is_file():
                raise HTTPException(404, "image not found")
            img = load_upright(src)
        else:
            img = load_upright(_safe_photo(row["base_photo"]))
        label, center = _defect_label(d, row, img.shape)
        ys, xs = np.nonzero(label)
        if len(xs):
            x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
        else:
            x0 = x1 = int(center[0])
            y0 = y1 = int(center[1])
        t = max(3, img.shape[1] // 300)            # same box as the review preview
        cv2.rectangle(img, (int(x0) - 3 * t, int(y0) - 3 * t), (int(x1) + 3 * t, int(y1) + 3 * t),
                      (0, 0, 255), t)
        s = min(1.0, 2400 / max(img.shape[:2]))
        if s < 1.0:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(encode(img, ".jpg", 92))
    return FileResponse(out, media_type="image/jpeg")


class Review(BaseModel):
    file: str
    verdict: str   # approved / rejected / ""


@app.post("/api/runs/{name}/review")
def review(name: str, r: Review):
    d = _safe_run(name)
    if r.verdict not in ("approved", "rejected", ""):
        raise HTTPException(400, "bad verdict")
    files = {x.get("file") for x in _manifest(d)}
    if r.file not in files:
        raise HTTPException(404, "image not in this run")
    rv = _reviews(d)
    if r.verdict:
        rv[r.file] = r.verdict
    else:
        rv.pop(r.file, None)
    (d / "review.json").write_text(json.dumps(rv, indent=1), encoding="utf-8")
    return {"ok": True}


@app.get("/api/runs/{name}/download")
def download(name: str):
    """Zip of approved images + masks + a manifest of just those."""
    d = _safe_run(name)
    rv = _reviews(d)
    rows = [r for r in _manifest(d) if rv.get(r.get("file")) == "approved"]
    if not rows:
        raise HTTPException(404, "no approved images in this run")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for r in rows:
            for k in ("file", "mask_file"):
                if r.get(k) and (d / r[k]).exists():
                    z.write(d / r[k], r[k])
        s = io.StringIO()
        w = csv.DictWriter(s, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
        z.writestr("manifest_approved.csv", s.getvalue())
    buf.seek(0)
    return StreamingResponse(buf, media_type="application/zip", headers={
        "Content-Disposition": f'attachment; filename="defects_{name}_approved.zip"'})


# generated images and previews
RUNS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/runs", StaticFiles(directory=RUNS_DIR), name="runs")
app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
