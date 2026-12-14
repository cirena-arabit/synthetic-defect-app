"""Make a transplanted defect fit its new photo: matching surfaces, light direction, focus.

All ordinary image measurements - nothing is generated.

  surface stats   mean color (Lab) and texture of a panel surface, used to pair each
                  source defect with clean panels whose surface looks like its own
  light           which way the light falls across a clean panel (it gets brighter towards
                  the light), so a defect can be turned so its shadows fall the same way
  sharpness       how crisp fine detail is; a defect from a sharper photo is softened to
                  match the focus of the spot it goes to
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from app.defects import fine_texture


# ---------------------------------------------------------------------------
# measurements
# ---------------------------------------------------------------------------
def sharpness(L: np.ndarray, sel: np.ndarray | None = None) -> float:
    """Fine detail relative to medium detail (higher = crisper focus)."""
    g1 = cv2.GaussianBlur(L, (0, 0), 1.0)
    g3 = cv2.GaussianBlur(L, (0, 0), 3.0)
    fine, mid = L - g1, g1 - g3
    if sel is not None:
        fine, mid = fine[sel], mid[sel]
    return float(fine.std() / (mid.std() + 1e-3))


def surface_stats(bgr: np.ndarray, sel: np.ndarray | None = None) -> dict:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    px = lab[sel] if sel is not None else lab.reshape(-1, 3)
    if len(px) < 50:
        px = lab.reshape(-1, 3)
        sel = None
    med = np.median(px, axis=0)
    return {"L": float(med[0]), "a": float(med[1]), "b": float(med[2]),
            "texture": fine_texture(lab[..., 0], sel)}


def panel_light(bgr: np.ndarray, quad) -> tuple[np.ndarray | None, float]:
    """Direction (unit vector, image coords) in which the panel gets brighter - towards
    the light - and how strong that is (relative brightness change across the panel).
    Returns (None, strength) when the lighting is too even to tell."""
    H, W = bgr.shape[:2]
    s = min(1.0, 600 / max(H, W))
    small = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    L = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    m = np.zeros(L.shape, np.uint8)
    cv2.fillPoly(m, [np.int32(np.float32(quad) * s)], 1)
    m = cv2.erode(m, np.ones((9, 9), np.uint8)) > 0
    ys, xs = np.nonzero(m)
    if len(xs) < 200:
        return None, 0.0
    L = cv2.GaussianBlur(L, (0, 0), 6)       # lighting, not texture
    v = L[ys, xs]
    A = np.stack([np.ones_like(xs), xs, ys], 1).astype(np.float32)
    coef, *_ = np.linalg.lstsq(A, v, rcond=None)
    # robust refit without marks / shadows of other objects
    r = np.abs(A @ coef - v)
    keep = r < 2.5 * max(np.median(r), 0.5)
    coef, *_ = np.linalg.lstsq(A[keep], v[keep], rcond=None)
    g = np.array([coef[1], coef[2]])
    span = math.hypot(xs.max() - xs.min(), ys.max() - ys.min())
    strength = float(np.linalg.norm(g) * span / max(float(np.median(v)), 1.0))
    if strength < 0.08:
        return None, strength
    return g / np.linalg.norm(g), strength


def defect_light(patch_image: np.ndarray, background: np.ndarray, alpha: np.ndarray,
                 dtype: str) -> tuple[np.ndarray | None, float]:
    """Which side the light came from in the defect's own photo, read from its shading.

    In a cut, chip, dent or scratch (a hollow), the wall on the light's side is in its own
    shadow, so the dark part of the defect sits towards the light. For raised defects
    (bumps) it's the other way round. Returns (unit vector towards the light in patch
    coords, strength) or (None, strength) when the shading doesn't say."""
    L = cv2.cvtColor(patch_image, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    Lb = cv2.cvtColor(background, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    rel = cv2.GaussianBlur(L - Lb, (0, 0), 1.0)
    m = alpha > 0.3
    if m.sum() < 20:
        return None, 0.0
    ys, xs = np.nonzero(m)
    w = -rel[ys, xs]                          # darker = positive
    w = w - w.mean()                          # where it's darker than the defect's average
    pts = np.stack([xs, ys], 1).astype(np.float32)
    c0 = pts.mean(0)
    tot = np.abs(w).sum()
    if tot < 1e-3:
        return None, 0.0
    v = ((pts - c0) * w[:, None]).sum(0) / tot
    # strength: how far the shading is shifted, relative to the defect's half-width
    d = pts - c0
    cov = np.cov(d.T)
    half_w = math.sqrt(max(np.linalg.eigvalsh(cov).min(), 1.0)) * 2
    strength = float(np.linalg.norm(v) / half_w)
    if "bump" in dtype.lower():
        v = -v
    if strength < 0.12:
        return None, strength
    return v / np.linalg.norm(v), strength


# ---------------------------------------------------------------------------
# per-photo / per-defect descriptors (cached)
# ---------------------------------------------------------------------------
_BASE: dict = {}


def base_descriptor(file: str, img: np.ndarray, quad) -> dict:
    key = (file, tuple(map(tuple, quad)))
    if key not in _BASE:
        H, W = img.shape[:2]
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.int32(quad)], 1)
        # surface stats on a central crop of the panel at full resolution (texture is
        # scale-dependent, so don't measure it on a shrunken image)
        ys, xs = np.nonzero(m)
        cx, cy = int(xs.mean()), int(ys.mean())
        r = int(min(400, (xs.max() - xs.min()) / 3, (ys.max() - ys.min()) / 3))
        crop = img[max(0, cy - r):cy + r, max(0, cx - r):cx + r]
        sel = m[max(0, cy - r):cy + r, max(0, cx - r):cx + r] > 0
        st = surface_stats(crop, sel)
        light, strength = panel_light(img, quad)
        _BASE[key] = {**st, "light": light, "light_strength": strength}
    return _BASE[key]


def source_descriptor(patch) -> dict:
    if getattr(patch, "_desc", None) is None:
        around = cv2.dilate((patch.alpha > 0.05).astype(np.uint8), np.ones((15, 15), np.uint8)) == 0
        patch._desc = surface_stats(patch.image, around)
    return patch._desc


def mismatch(src: dict, base: dict) -> float:
    """0 = surfaces look alike; ~1 = noticeably different; >2 = very different."""
    dL = abs(src["L"] - base["L"]) / 25
    dab = math.hypot(src["a"] - base["a"], src["b"] - base["b"]) / 12
    dt = abs(math.log((src["texture"] + 1) / (base["texture"] + 1))) / 0.7
    return dL + dab + dt


# ---------------------------------------------------------------------------
# focus matching
# ---------------------------------------------------------------------------
def focus_blur(patch, scale: float, base: np.ndarray, center, radius: int) -> float:
    """Blur (in target pixels) that brings the defect's photo down to the focus of the
    spot it goes to. 0 if it's already as soft or softer."""
    Lp = cv2.cvtColor(patch.image, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    Ls = cv2.resize(Lp, None, fx=scale, fy=scale, interpolation=interp)
    around = cv2.resize((patch.alpha < 0.05).astype(np.uint8), (Ls.shape[1], Ls.shape[0]),
                        interpolation=cv2.INTER_NEAREST) > 0
    around = cv2.erode(around.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if around.sum() < 100:
        return 0.0
    x, y = int(center[0]), int(center[1])
    r = max(60, radius)
    tgt = base[max(0, y - r):y + r, max(0, x - r):x + r]
    if tgt.size == 0:
        return 0.0
    Lt = cv2.cvtColor(tgt, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    s_t = sharpness(Lt)
    if sharpness(Ls, around) <= 1.15 * s_t:
        return 0.0
    for sig in (0.5, 0.8, 1.2, 1.7, 2.4, 3.2):
        if sharpness(cv2.GaussianBlur(Ls, (0, 0), sig), around) <= 1.05 * s_t:
            return sig
    return 3.2


# ---------------------------------------------------------------------------
# visibility of an added defect
# ---------------------------------------------------------------------------
def visibility(out: np.ndarray, base: np.ndarray, label: np.ndarray) -> tuple[float, int]:
    """How clearly the added defect stands out from the panel's own texture, and its size.

    Returns (visibility, size_px): the colour/brightness change over the stronger half of
    the defect, divided by the fine texture variation of the untouched panel right around
    it. Below ~2 the defect is lost in the grain / weave; 3+ is clearly visible."""
    ys, xs = np.nonzero(label)
    if len(xs) == 0:
        return 0.0, 0
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    size = int(max(x1 - x0, y1 - y0)) + 1
    pad = max(30, 2 * size)
    X0, Y0 = max(0, x0 - pad), max(0, y0 - pad)
    X1, Y1 = x1 + pad + 1, y1 + pad + 1
    o = cv2.cvtColor(out[Y0:Y1, X0:X1], cv2.COLOR_BGR2LAB).astype(np.float32)
    b = cv2.cvtColor(base[Y0:Y1, X0:X1], cv2.COLOR_BGR2LAB).astype(np.float32)
    lab = label[Y0:Y1, X0:X1] > 0
    dE = np.sqrt(((o - b) ** 2).sum(-1))[lab]
    v = np.sort(dE)[::-1]
    contrast = float(v[:max(1, len(v) // 2)].mean())
    L = b[..., 0]
    hp = L - cv2.GaussianBlur(L, (0, 0), 3)
    ring = (cv2.dilate(lab.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0) & ~lab
    noise = float(hp[ring].std()) if ring.any() else 0.0
    return contrast / max(noise, 2.0), size
