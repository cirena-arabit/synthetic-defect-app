"""Panel color of each photo, named as in the Bobrick CGL colors guide (e.g. "Pewter Mesh").

Defects are only transplanted between photos of the same material: a chip on a white woven
laminate exposes different core, edges and texture than one on dark wood grain, so moving
defects across materials is what made results look unlike real defects.

The app suggests a material from simple surface measurements on the panel (away from the
defects); people confirm or correct it on the Photos tab. A correction always wins.
Suggestions are cached in assets/materials.json by photo hash.
"""
from __future__ import annotations

import json
import math
import threading

import cv2
import numpy as np

from app.config import ASSETS, ROOT
from app.imaging import file_hash, load_upright

CACHE = ASSETS / "materials.json"
_LOCK = threading.Lock()
VERSION = 4


def _load() -> dict:
    if CACHE.exists():
        try:
            return json.loads(CACHE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def _save(d: dict):
    tmp = CACHE.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1), encoding="utf-8")
    tmp.replace(CACHE)


def _surface_mask(img: np.ndarray, a: dict) -> np.ndarray:
    """Panel surface, away from defect boxes and the panel border."""
    H, W = img.shape[:2]
    m = np.zeros((H, W), np.uint8)
    if a.get("front_face"):
        cv2.fillPoly(m, [np.int32(a["front_face"])], 1)
    else:
        m[H // 6:5 * H // 6, W // 6:5 * W // 6] = 1
    for d in a.get("defects_all", a.get("defects", [])):
        x0, y0, x1, y1 = map(int, d["box"])
        p = max(x1 - x0, y1 - y0) // 2 + 20
        m[max(0, y0 - p):y1 + p, max(0, x0 - p):x1 + p] = 0
    return cv2.erode(m, np.ones((31, 31), np.uint8))


def _window(m: np.ndarray):
    """A square window fully on the surface, as close to its middle as possible."""
    ys, xs = np.nonzero(m)
    if len(xs) < 5000:
        return None
    cx, cy = int(xs.mean()), int(ys.mean())
    for s, step, rng_ in ((256, 60, 6), (128, 40, 10)):
        best = None
        for dy in range(-rng_, rng_ + 1):
            for dx in range(-rng_, rng_ + 1):
                x, y = cx + dx * step, cy + dy * step
                if y - s < 0 or x - s < 0 or y + s > m.shape[0] or x + s > m.shape[1]:
                    continue
                if m[y - s:y + s, x - s:x + s].mean() > 0.97:
                    d = dx * dx + dy * dy
                    if best is None or d < best[0]:
                        best = (d, x, y)
        if best:
            return best[1], best[2], s
    return None


def features(img: np.ndarray, a: dict) -> dict | None:
    w = _window(_surface_mask(img, a))
    if w is None:
        return None
    x, y, s = w
    lab = cv2.cvtColor(img[y - s:y + s, x - s:x + s], cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0]
    hp = L - cv2.GaussianBlur(L, (0, 0), 3)
    tex = float(np.median(np.abs(hp - np.median(hp))) * 1.4826)
    G = cv2.GaussianBlur(L, (0, 0), 1.5)
    gx, gy = cv2.Sobel(G, cv2.CV_32F, 1, 0), cv2.Sobel(G, cv2.CV_32F, 0, 1)
    jxx, jyy, jxy = float((gx * gx).mean()), float((gy * gy).mean()), float((gx * gy).mean())
    coh = math.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)
    f = np.fft.fft2(hp - hp.mean())
    ac = np.fft.fftshift(np.real(np.fft.ifft2(f * np.conj(f))))
    ac /= ac.max()
    c = ac.shape[0] // 2
    ac[c - 3:c + 4, c - 3:c + 4] = 0
    return {"L": float(np.median(L)), "a": float(np.median(lab[..., 1])),
            "b": float(np.median(lab[..., 2])), "texture": tex, "grain": coh,
            "pattern": float(ac.max())}


def suggest(ft: dict | None) -> list[str]:
    """The 3 most likely Bobrick guide colors (see app/colors.py), best first."""
    from app import colors
    return [n for n, _ in colors.rank(ft)[:3]]


def _entry(rel: str) -> dict:
    e = _load().get(file_hash(ROOT / rel))
    return e if e and e.get("v") == VERSION else {}


def suggested(rel: str) -> str:
    """Cached best guess for a photo (empty if not computed yet)."""
    return (_entry(rel).get("candidates") or [""])[0]


def candidates(rel: str) -> list[str]:
    return _entry(rel).get("candidates") or []


def ensure(analyses: dict, log=lambda *a: None) -> int:
    """Compute missing suggestions for analyzed photos. Returns how many were added."""
    with _LOCK:
        cache = _load()
        todo = []
        for rel, a in analyses.items():
            h = file_hash(ROOT / rel)
            e = cache.get(h)
            if not e or e.get("v") != VERSION:
                todo.append((rel, a, h))
        for k, (rel, a, h) in enumerate(todo, 1):
            old = cache.get(h) or {}
            if "features" in old and old["features"] is not None:
                ft = old["features"]             # measurements don't change: just re-rank
            else:
                try:
                    ft = features(load_upright(ROOT / rel), a)
                except Exception as ex:          # unreadable photo: leave it unsuggested
                    log(f"  material: {rel}: {ex}")
                    ft = None
            cache[h] = {"v": VERSION, "features": ft, "candidates": suggest(ft)}
            if k % 10 == 0:
                _save(cache)
                log(f"  materials suggested: {k}/{len(todo)}")
        if todo:
            _save(cache)
        return len(todo)
