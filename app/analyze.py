"""Automatic photo analysis: a vision model looks at each source photo once and reports

  - whether it shows a clean panel, a defect, or is unusable,
  - the 4 corners of the visible front face and of a visible edge strip,
  - each defect: its type (from the master catalog) and bounding box.

Results are cached in assets/analysis.json by file hash, so re-runs cost nothing and
only new or changed photos are sent. Coordinates are stored in full-resolution pixels
of the upright photo.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from app import workbook as ref
from app.config import (ANALYSIS_CACHE, ANALYZE_MAX_SIDE, ANALYZER, CATALOG, IMAGE_EXTS, ROOT,
                        SOURCE_FOLDERS, VISION_MODEL)
from app.imaging import data_url, file_hash, load_upright, scale_to

QUAD = {"type": ["array", "null"], "items": {"type": "array", "items": {"type": "number"}},
        "description": "4 corners [[x,y],...] in order top-left, top-right, bottom-right, "
                       "bottom-left; 0-1000 scale; null if not visible"}


def _schema(defect_names: list[str]) -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["kind", "front_face", "edge", "panel_color", "defects", "notes"],
        "properties": {
            "kind": {"type": "string", "enum": ["clean", "defect", "unusable"]},
            "front_face": QUAD,
            "edge": QUAD,
            "panel_color": {"type": "string"},
            "defects": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["type", "box", "on", "description", "confidence"],
                    "properties": {
                        "type": {"type": "string", "enum": defect_names + ["Other"]},
                        "box": {"type": "array", "items": {"type": "number"},
                                "description": "[x0,y0,x1,y1] tight box, 0-1000 scale"},
                        "on": {"type": "string", "enum": ["front_face", "edge", "corner"]},
                        "description": {"type": "string"},
                        "confidence": {"type": "number"},
                    },
                },
            },
            "notes": {"type": "string"},
        },
    }


PROMPT = """You are inspecting a photo of a toilet-partition component (door / stile / panel,
solid phenolic or laminate). Report, as JSON:

kind: "clean" if the visible panel surface has no damage, "defect" if it shows material
  damage, "unusable" if no panel surface is clearly visible (or it is mostly blurry/occluded).
front_face: the 4 corners of the visible region of the panel's large flat face, clipped to
  the photo frame (if the face runs off the photo, use the frame border as that side).
  Exclude background, other parts, hands, labels and stickers as much as a quadrilateral allows.
edge: the 4 corners of a visible narrow edge strip of the panel (the thickness side), or null.
panel_color: short color/pattern description.
defects: every material-damage defect visible, each with a TIGHT box around just the damage.
  Ignore factory-drilled holes, inserts, hardware, labels, pen marks and dust - they are not
  defects. Use the closest type from the list; "Other" if none fit.
notes: one short sentence about anything unusual.

All coordinates use a 0-1000 scale for x (left->right) and y (top->bottom) of the image."""


def _client():
    from openai import OpenAI

    # On Windows, prefer the saved user variable: terminals / VS Code keep the value they
    # had when they were opened, so after a key change their copy is stale.
    if sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                saved = winreg.QueryValueEx(k, "OPENAI_API_KEY")[0]
            if saved:
                os.environ["OPENAI_API_KEY"] = saved
        except OSError:
            pass
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set. Set it as an environment variable and retry.")
    return OpenAI()


_CLIENT = None


def client():
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = _client()
    return _CLIENT


def list_photos() -> list[Path]:
    out = []
    for folder in SOURCE_FOLDERS:
        d = ROOT / folder
        if d.is_dir():
            out += sorted(p for p in d.iterdir()
                          if p.suffix.lower() in IMAGE_EXTS and not p.name.startswith("~$"))
    return out


def load_cache() -> dict:
    if ANALYSIS_CACHE.exists():
        return json.loads(ANALYSIS_CACHE.read_text(encoding="utf-8"))
    return {}


def save_cache(cache: dict) -> None:
    ANALYSIS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    tmp = ANALYSIS_CACHE.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    tmp.replace(ANALYSIS_CACHE)


def _to_px(v, w, h):
    return [round(v[0] / 1000 * w), round(v[1] / 1000 * h)]


REFINE_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["found", "box"],
    "properties": {
        "found": {"type": "boolean"},
        "box": {"type": "array", "items": {"type": "number"},
                "description": "[x0,y0,x1,y1] tight box around the damage, 0-1000 scale"},
    },
}

REFINE_PROMPT = """This is a close-up crop of a toilet-partition panel that should show one
material-damage defect: {type} ({description}). Return a TIGHT box around just the damage
(the full extent of it, nothing else), in 0-1000 coordinates of THIS crop. Ignore drilled
holes, hardware, labels, pen marks and dust. If no such damage is visible, found = false."""


def refine_defects(img, defects: list[dict]) -> list[dict]:
    """Second, zoomed-in pass: boxes from the whole photo are only roughly placed, so
    ask again on a crop around each one. Defects not confirmed on the crop are dropped."""
    H, W = img.shape[:2]
    out = []
    for d in defects:
        x0, y0, x1, y1 = d["box"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        side = int(min(max(3 * max(x1 - x0, y1 - y0), 320), W, H))
        ox = int(min(max(cx - side / 2, 0), W - side))
        oy = int(min(max(cy - side / 2, 0), H - side))
        crop, s = scale_to(img[oy:oy + side, ox:ox + side], 1024)
        resp = client().responses.create(
            model=VISION_MODEL,
            input=[{"role": "user", "content": [
                {"type": "input_text", "text": REFINE_PROMPT.format(**d)},
                {"type": "input_image", "image_url": data_url(crop), "detail": "high"},
            ]}],
            text={"format": {"type": "json_schema", "name": "defect_box",
                             "schema": REFINE_SCHEMA, "strict": True}},
        )
        r = json.loads(resp.output_text)
        if not r["found"] or len(r["box"]) != 4:
            continue
        bx = [ox + v / 1000 * side for v in (r["box"][0], r["box"][2])]
        by = [oy + v / 1000 * side for v in (r["box"][1], r["box"][3])]
        box = [round(min(bx)), round(min(by)), round(max(bx)), round(max(by))]
        if box[2] - box[0] < 4 or box[3] - box[1] < 4:
            continue
        out.append({**d, "box": box, "box_coarse": d["box"]})
    return out


def analyze_photo(path: Path) -> dict:
    img = load_upright(path)
    h, w = img.shape[:2]
    small, _ = scale_to(img, ANALYZE_MAX_SIDE)
    names = [d.name for d in ref.defects()]
    resp = client().responses.create(
        model=VISION_MODEL,
        input=[{"role": "user", "content": [
            {"type": "input_text", "text": PROMPT},
            {"type": "input_image", "image_url": data_url(small), "detail": "high"},
        ]}],
        text={"format": {"type": "json_schema", "name": "photo_analysis",
                         "schema": _schema(names), "strict": True}},
    )
    raw = json.loads(resp.output_text)

    def quad(q):
        return [_to_px(p, w, h) for p in q] if q and len(q) == 4 else None

    defects = []
    for d in raw["defects"]:
        if len(d["box"]) != 4:
            continue
        x0, y0 = _to_px(d["box"][:2], w, h)
        x1, y1 = _to_px(d["box"][2:], w, h)
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        defects.append({**d, "box": [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]})
    defects = refine_defects(img, defects)

    return {
        "file": str(path.relative_to(ROOT)),
        "size": [w, h],
        "kind": raw["kind"],
        "front_face": quad(raw["front_face"]),
        "edge": quad(raw["edge"]),
        "panel_color": raw["panel_color"],
        "defects": defects,
        "notes": raw["notes"],
        "model": VISION_MODEL,
        "refined": True,
    }


# ---------------------------------------------------------------------------
# Corrections made by people in the app (wrong defect type, false detection, ...).
# Stored separately so re-analysis never overwrites them.
# ---------------------------------------------------------------------------
CORRECTIONS = ANALYSIS_CACHE.parent / "corrections.json"


import threading as _threading
CORR_LOCK = _threading.RLock()   # hold while reading-changing-saving corrections.json


def load_corrections() -> dict:
    if CORRECTIONS.exists():
        return json.loads(CORRECTIONS.read_text(encoding="utf-8"))
    return {}


def save_corrections(c: dict) -> None:
    CORRECTIONS.parent.mkdir(parents=True, exist_ok=True)
    tmp = CORRECTIONS.with_suffix(".tmp")
    tmp.write_text(json.dumps(c, indent=1), encoding="utf-8")
    tmp.replace(CORRECTIONS)


def apply_corrections(analyses: dict) -> dict:
    """Overlay people's corrections on the automatic analysis.

    corrections.json, per photo:
      kind         clean / defect / unusable
      front_face   4 corners drawn or confirmed by a person
      panel_ok     the automatic outline was confirmed as right
      added        [{"box": [x0,y0,x1,y1], "type": ...}]  boxes drawn by a person
      defects      {"<index>": {"type": ..., "removed": bool}}  (index over detected + added)
    """
    corr = load_corrections()
    out = {}
    for rel, a in analyses.items():
        c = corr.get(rel, {})
        a = json.loads(json.dumps(a))   # copy
        if c.get("kind"):
            a["kind"] = c["kind"]
        from app.materials import candidates, suggested
        a["material_suggested"] = suggested(rel)
        a["material_candidates"] = candidates(rel)
        a["material"] = c.get("material") or a["material_suggested"]
        a["material_confirmed"] = bool(c.get("material"))
        a["panel_mask"] = bool(c.get("panel_mask"))   # panel area painted in the editor
        if c.get("front_face"):
            a["front_face"], a["panel_confirmed"] = c["front_face"], True
        elif c.get("panel_ok") and a.get("front_face"):
            a["panel_confirmed"] = True
        for d in a["defects"]:
            d["added"] = False
        for add in c.get("added", []):
            a["defects"].append({"type": add["type"], "box": add["box"], "on": "front_face",
                                 "description": add["type"].lower(), "confidence": 1.0,
                                 "confirmed": True, "added": True})
        for i, d in enumerate(a["defects"]):
            dc = c.get("defects", {}).get(str(i), {})
            d["mask_id"] = f"d{i}"              # saved outline: assets/masks/<hash>_d<i>.png
            d["mask"] = bool(dc.get("mask"))
            d["mask_auto"] = bool(dc.get("mask_auto"))   # drawn by the model, not reviewed
            d["outline_review"] = dc.get("outline_review") if d["mask_auto"] else None
            if dc.get("type"):
                d["type"], d["confidence"], d["confirmed"] = dc["type"], 1.0, True
            if dc.get("removed"):
                d["removed"] = True
        a["defects_all"] = a["defects"]
        a["defects"] = [d for d in a["defects"] if not d.get("removed")]
        out[rel] = a
    return out


# ---------------------------------------------------------------------------
# Local analysis (free; see app/local_vision.py)
# ---------------------------------------------------------------------------
def catalog_tags() -> dict:
    """Type / Defect / Face typed into photo_catalog.xlsx, keyed by relative path."""
    if not CATALOG.exists():
        return {}
    from openpyxl import load_workbook
    try:
        wb = load_workbook(CATALOG, read_only=True, data_only=True)
    except Exception:
        return {}
    rows = list(wb["Photos"].iter_rows(values_only=True))
    wb.close()
    head = [str(c or "") for c in rows[0]]
    col = {k: head.index(k) for k in ("Folder", "Original file", "Type", "Defect", "Face")
           if k in head}
    out = {}
    for r in rows[1:]:
        if not r or not r[col["Folder"]]:
            continue
        rel = str(Path(r[col["Folder"]]) / r[col["Original file"]])
        out[rel] = {k: (str(r[i]).strip() if r[i] else "") for k, i in col.items()}
    return out


def _catalog_defect_name(text: str, names: list[str]) -> str:
    """'DEF-001 Scratches' -> 'Scratches'."""
    for n in names:
        if text and n.lower() in text.lower():
            return n
    return ""


def analyze_photo_local(path: Path, tags: dict) -> dict:
    from app import local_vision as lv

    img = load_upright(path)
    h, w = img.shape[:2]
    rel = str(path.relative_to(ROOT))
    tag = tags.get(rel, {})
    folder_kind = SOURCE_FOLDERS.get(path.parent.relative_to(ROOT).as_posix(), "defect")
    kind = {"base": "clean", "defect": "defect", "skip": "unusable"}.get(
        (tag.get("Type") or folder_kind).lower(), "defect")

    boxes = lv.dedupe(lv.detect_boxes(img))
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1]) / (w * h)
    big = [b for b in boxes if area(b) >= 0.15]
    small = [b for b in boxes if 0.00002 < area(b) < 0.15]

    front = None
    if big:
        front = lv.panel_quad(img, max(big, key=area))

    defects = []
    names = [d.name for d in ref.defects()]
    forced = _catalog_defect_name(tag.get("Defect", ""), names)
    if kind == "defect":
        for b in small:
            if forced:
                dtype, conf = forced, 1.0
            else:
                dtype, conf = lv.classify_defect(img, b)
            defects.append({"type": dtype, "box": b, "on": "front_face",
                            "description": dtype.lower(), "confidence": round(conf, 3)})
    return {
        "file": rel, "size": [w, h], "kind": kind, "front_face": front, "edge": None,
        "panel_color": "", "defects": defects,
        "notes": f"local: {len(boxes)} boxes, {len(defects)} defects",
        "model": "local", "refined": True,
    }


def analyze_all(photos: list[Path], dry_run: bool = False, log=print,
                analyzer: str = ANALYZER, progress=None, should_stop=None) -> dict:
    """Analyze every photo not already in the cache. Returns {relative path: analysis}."""
    if analyzer == "local":
        return _analyze_all_local(photos, dry_run, log, progress or (lambda d, t: None),
                                  should_stop or (lambda: False))
    cache = load_cache()
    by_file = {}
    todo = []
    for p in photos:
        h = file_hash(p)
        if h in cache and not cache[h].get("refined") and not dry_run:
            a = cache[h]
            try:
                a["defects"] = refine_defects(load_upright(p), a["defects"])
                a["refined"] = True
                save_cache(cache)
                log(f"  refined boxes: {p.name}")
            except Exception as e:
                log(f"  {p.name}: refine ERROR {type(e).__name__}: {str(e)[:200]}")
        if h in cache:
            by_file[str(p.relative_to(ROOT))] = cache[h]
        else:
            todo.append((p, h))

    log(f"Photos: {len(photos)}  already analyzed: {len(photos) - len(todo)}  "
        f"to analyze: {len(todo)}")
    if dry_run or not todo:
        return by_file

    for i, (p, h) in enumerate(todo, 1):
        try:
            a = analyze_photo(p)
        except Exception as e:  # keep going; the photo is retried next run
            if type(e).__name__ in ("AuthenticationError", "PermissionDeniedError"):
                sys.exit(f"OpenAI rejected the API key: {str(e)[:200]}")
            log(f"  [{i}/{len(todo)}] {p.name}: ERROR {type(e).__name__}: {str(e)[:200]}")
            continue
        cache[h] = a
        by_file[a["file"]] = a
        save_cache(cache)   # save as we go so an interruption loses nothing
        types = ", ".join(d["type"] for d in a["defects"]) or "-"
        log(f"  [{i}/{len(todo)}] {p.name}: {a['kind']}  defects: {types}")
    return by_file


def _analyze_all_local(photos: list[Path], dry_run: bool, log, progress, should_stop) -> dict:
    cache = load_cache()
    tags = catalog_tags()
    by_file, todo = {}, []
    for p in photos:
        key = file_hash(p) + ":local"
        if key in cache:
            by_file[str(p.relative_to(ROOT))] = cache[key]
        else:
            todo.append((p, key))
    log(f"Photos: {len(photos)}  already analyzed: {len(photos) - len(todo)}  "
        f"to analyze (local, free): {len(todo)}")
    if dry_run or not todo:
        return by_file
    from app import local_vision as lv
    log(f"  local models on: {lv.device()}")
    for i, (p, key) in enumerate(todo, 1):
        if should_stop():
            log("Stopped.")
            break
        progress(i - 1, len(todo))
        try:
            a = analyze_photo_local(p, tags)
        except Exception as e:
            log(f"  [{i}/{len(todo)}] {p.name}: ERROR {type(e).__name__}: {str(e)[:200]}")
            continue
        cache[key] = a
        by_file[a["file"]] = a
        save_cache(cache)
        types = ", ".join(f"{d['type']} ({d['confidence']:.2f})" for d in a["defects"]) or "-"
        log(f"  [{i}/{len(todo)}] {p.name}: {a['kind']}  panel: {'yes' if a['front_face'] else 'no'}"
            f"  defects: {types}")
    progress(len(todo), len(todo))
    lv.unload()
    return by_file
