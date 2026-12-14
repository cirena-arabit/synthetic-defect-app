"""Cut a defect out of its photo.

Given the photo and the vision model's (approximate) box, produce a DefectPatch:
  - the pixels around the defect,
  - a soft mask of the defect itself (found by how much each pixel differs from the
    surrounding surface),
  - the clean surface under it: a smooth lighting surface fitted to the area around the
    box, so the defect can be expressed as a *change* relative to its own surface and
    re-applied to another one.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

PAD = 0.45          # context around the model's box, as a fraction of the box size
MAX_PATCH = 900     # longest side of a stored patch (px)


@dataclass
class DefectPatch:
    image: np.ndarray       # BGR uint8, defect + context
    background: np.ndarray  # BGR uint8, the surface's smooth lighting without the defect
    alpha: np.ndarray       # float32 0..1, soft defect mask
    angle: float            # principal direction of the defect, degrees (image coords)
    source: str             # photo it came from
    index: int              # defect number within that photo
    type: str
    on: str                 # front_face / edge / corner
    smooth: float = 0.0     # blur (px) that removes the source panel's own texture
    texture: float = 0.0    # how textured the source surface is (fine-detail L std)


def fine_texture(L: np.ndarray, sel: np.ndarray | None = None) -> float:
    """How textured a surface is: robust spread (MAD) of its fine detail in L. Robust, so
    a panel edge or a stray mark in the sample doesn't count as texture."""
    hp = L - cv2.GaussianBlur(L, (0, 0), 3)
    v = hp[sel] if sel is not None else hp.reshape(-1)
    if v.size < 50:
        return 0.0
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def _odd(n: int) -> int:
    n = max(3, int(n))
    return n if n % 2 else n + 1


def _threshold(score: np.ndarray, roi: np.ndarray, sig: float) -> np.ndarray:
    """Otsu threshold inside the box (kept above the surface's own noise level),
    then join nearby pieces and drop specks."""
    vals = score[roi > 0]
    outside = score[roi == 0]
    floor = (np.median(outside) + 4 * outside.std()) if outside.size > 50 else 0
    top = max(float(vals.max()), 1e-6)
    t, _ = cv2.threshold(np.clip(vals / top * 255, 0, 255).astype(np.uint8), 0, 255,
                         cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(t / 255 * top, floor)
    m = ((score > thr) & (roi > 0)).astype(np.uint8)
    # close gaps of up to ~1/12 of the patch (pale middles of gouges, broken scratches)
    k = max(_odd(2 * sig + 3), _odd(min(score.shape) / 12))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = 1 + np.nonzero(areas >= max(12, areas.max() * 0.05))[0]
        m = np.isin(lbl, keep).astype(np.uint8)
    # fill holes
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(m, cnts, -1, 1, -1)
    return m


LINE_TYPES = ("scratch", "crack", "cut")


def is_line_type(dtype: str) -> bool:
    return any(k in (dtype or "").lower() for k in LINE_TYPES)


def _ridge(L: np.ndarray, sig: float) -> np.ndarray:
    """Thin-line strength at one scale: bright or dark lines about 2*sig wide. Step edges
    (the edge of a panel, a shadow line) are suppressed: next to an edge the brightness
    slope is large, in the middle of a line it is ~0."""
    G = cv2.GaussianBlur(L, (0, 0), sig)
    gx = cv2.Sobel(G, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(G, cv2.CV_32F, 0, 1, ksize=3) / 8
    xx = cv2.Sobel(G, cv2.CV_32F, 2, 0, ksize=3) / 4
    yy = cv2.Sobel(G, cv2.CV_32F, 0, 2, ksize=3) / 4
    xy = cv2.Sobel(G, cv2.CV_32F, 1, 1, ksize=3) / 4
    tmp = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2)
    l1, l2 = (xx + yy + tmp) / 2, (xx + yy - tmp) / 2     # l1 >= l2
    bright = np.clip(-l2, 0, None) - np.abs(l1)           # strongly curved across, flat along
    dark = np.clip(l1, 0, None) - np.abs(l2)
    r = sig ** 2 * np.maximum(bright, dark) - 1.0 * sig * np.sqrt(gx ** 2 + gy ** 2)
    return np.clip(r, 0, None)


def _oriented(r: np.ndarray, length: int, n_ang: int = 24):
    """Average line strength along each of n_ang directions over `length` pixels: a real
    scratch stays strong along its length, speckle / weave texture averages away.
    Returns (best average, its direction in degrees)."""
    best = np.zeros_like(r)
    arg = np.zeros(r.shape, np.float32)
    c = length // 2
    for k in range(n_ang):
        ang = 180.0 * k / n_ang
        ker = np.zeros((length, length), np.float32)
        dx, dy = np.cos(np.radians(ang)) * c, np.sin(np.radians(ang)) * c
        cv2.line(ker, (int(round(c - dx)), int(round(c - dy))),
                 (int(round(c + dx)), int(round(c + dy))), 1.0, 1, cv2.LINE_AA)
        ker /= ker.sum()
        f = cv2.filter2D(r, -1, ker, borderType=cv2.BORDER_REFLECT)
        upd = f > best
        best[upd], arg[upd] = f[upd], ang
    return best, arg


def _is_step_edge(L: np.ndarray, comp: np.ndarray, ang: float, width: float) -> bool:
    """True if the two sides of this line differ clearly in brightness: the edge of a
    panel or a shadow, not a scratch (a scratch has the same surface on both sides)."""
    ys, xs = np.nonzero(comp)
    if len(xs) < 5:
        return False
    nx, ny = -np.sin(np.radians(ang)), np.cos(np.radians(ang))
    d = max(6.0, 3 * width)
    G = cv2.GaussianBlur(L, (0, 0), max(1.5, width / 2))
    h, w = L.shape
    def side(sgn):
        sx = np.clip(np.round(xs + sgn * d * nx), 0, w - 1).astype(int)
        sy = np.clip(np.round(ys + sgn * d * ny), 0, h - 1).astype(int)
        return G[sy, sx]
    a, b = side(1), side(-1)
    diff = float(np.median(a - b))
    return abs(diff) > max(10.0, 2.5 * float(np.std(a - b)) / np.sqrt(len(a)) * 4) and         abs(diff) > 0.5 * float(np.median(np.abs(L[ys, xs] - (a + b) / 2)) + 1)


def _centerline(R: np.ndarray, arg: np.ndarray, band: np.ndarray) -> np.ndarray:
    """Pixels of the band where R peaks across the line's direction (its centre line)."""
    h, w = R.shape
    ys, xs = np.nonzero(band)
    th = np.radians(arg[ys, xs])
    nx, ny = -np.sin(th), np.cos(th)
    v = R[ys, xs]
    keep = np.ones(len(xs), bool)
    for t in (1.0, 2.0):
        for sgn in (1, -1):
            sx = np.clip(np.round(xs + sgn * t * nx), 0, w - 1).astype(int)
            sy = np.clip(np.round(ys + sgn * t * ny), 0, h - 1).astype(int)
            keep &= v >= R[sy, sx]
    m = np.zeros((h, w), np.uint8)
    m[ys[keep], xs[keep]] = 1
    return m


def _texture_dirs(R: np.ndarray, arg: np.ndarray, n_ang: int = 24) -> list[float]:
    """Directions in which the surface itself is streaky (wood grain, weave threads):
    angle bins holding far more line strength than average across the whole patch."""
    hist = np.bincount(np.round(arg.ravel() / (180 / n_ang)).astype(int) % n_ang,
                       weights=R.ravel(), minlength=n_ang)
    mean = hist.mean() + 1e-9
    return [180.0 * k / n_ang for k in range(n_ang) if hist[k] > 1.8 * mean]


def _ang_diff(a: float, b: float) -> float:
    d = abs(a - b) % 180
    return min(d, 180 - d)


def _line_mask(L: np.ndarray, roi: np.ndarray, box) -> np.ndarray | None:
    """Trace a scratch / crack as thin line(s) inside the box. None if nothing line-like
    clearly stands out from the surface's own texture."""
    ix0, iy0, ix1, iy1 = box
    diag = float(np.hypot(ix1 - ix0, iy1 - iy0))
    inside = np.zeros_like(roi)
    inside[iy0:iy1, ix0:ix1] = 1
    klen = int(max(15, min(121, 0.15 * diag))) | 1
    best = None
    for sig in (1.2, 2.0, 3.5):
        r = _ridge(L, sig)
        R, arg = _oriented(r, klen)
        tex = _texture_dirs(R, arg)
        # judge against this surface's own texture: a line covers only a few % of the box
        vals = R[inside > 0]
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med))) + 1e-6
        hi = med + 12 * mad
        lo = med + 6 * mad
        weak = ((R > lo) & (inside > 0)).astype(np.uint8)
        n, lbl, stats, _ = cv2.connectedComponentsWithStats(weak)
        comps = []
        for k in range(1, n):
            if stats[k, cv2.CC_STAT_AREA] < 10:
                continue
            cm = lbl == k
            if R[cm].max() < hi:
                continue
            core = _centerline(R, arg, cm)
            ys, xs = np.nonzero(core)
            if len(xs) < 5:
                continue
            (_, _), (a, b), _ = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
            length = max(a, b)
            if length < 0.15 * diag or length / max(1.0, min(a, b)) < 3:
                continue
            ang = float(np.median(arg[cm]))
            if any(_ang_diff(ang, t) < 12 for t in tex):
                continue                       # runs along the grain / weave: texture
            if _is_step_edge(L, core, ang, 2 * sig):
                continue
            comps.append((length, ang, float(R[cm].mean()), core))
        if not comps:
            continue
        comps.sort(key=lambda c: -c[0])
        L0, A0 = comps[0][0], comps[0][1]
        keep = [c for c in comps
                if c[0] >= 0.25 * L0 and min(abs(c[1] - A0), 180 - abs(c[1] - A0)) < 25]
        m = np.zeros(L.shape, np.uint8)
        for c in keep:
            m |= c[3]
        # join small breaks along the line, then give it the scratch's width
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        wpx = _odd(max(3, 2 * sig))
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (wpx, wpx)))
        score = sum(c[0] for c in keep) * np.mean([c[2] for c in keep]) / hi
        if best is None or score > best[0]:
            best = (score, m)
    return None if best is None else best[1]


def _chip_core(lab: np.ndarray, bg_lab: np.ndarray, area: np.ndarray,
               outside: np.ndarray) -> np.ndarray:
    """How much each pixel inside `area` is chip (0..1), judged against the source panel's
    own surface in `outside`: a pixel only counts as chip when it differs from that surface
    more than nearly all of the surface's own texture does. So the weave, grain or color of
    the source panel inside a generous outline is NOT copied onto the new panel - only the
    exposed core, dark pits and broken edges are."""
    # compare small neighbourhoods, not single pixels: a weave or speckled surface has
    # single pixels as bright/dark as a chip, but not whole patches of them
    sig = max(1.5, min(lab.shape[:2]) / 90)
    sm = cv2.GaussianBlur(lab, (0, 0), sig)
    d = np.abs(sm - bg_lab)
    sel = outside > 0 if (outside > 0).sum() > 200 else area == 0
    if sel.sum() < 50:
        sel = np.ones(area.shape, bool)
    # each channel in units of the surface's own variation in it: on a grey weave a beige
    # core stands out in color even when the weave's light/dark texture is much stronger
    spread = [max(floor, float(np.percentile(d[..., c][sel], 90))) for c, floor in
              ((0, 2.0), (1, 1.0), (2, 1.0))]
    score = np.sqrt(sum((d[..., c] / spread[c]) ** 2 for c in range(3)))
    ref = score[sel]
    t1 = float(np.percentile(ref, 98))
    t2 = max(t1 + 0.5, float(np.percentile(ref, 99.8)), 1.3 * t1)
    core = np.clip((score - t1) / (t2 - t1), 0, 1) * (area > 0)
    core = cv2.morphologyEx(core, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    # drop isolated specks of texture that happened to cross the threshold
    n, lbl, st, _ = cv2.connectedComponentsWithStats((core > 0.3).astype(np.uint8))
    if n > 1:
        big = st[1:, cv2.CC_STAT_AREA].max()
        small = 1 + np.nonzero(st[1:, cv2.CC_STAT_AREA] < max(6, 0.04 * big))[0]
        core[np.isin(lbl, small)] = 0
    return cv2.GaussianBlur(core.astype(np.float32), (0, 0), 1.0) * (area > 0)


def _strip_hole(L: np.ndarray, Lb: np.ndarray, mask: np.ndarray, arc_deg: int = 110):
    """Chipping around a hole (drill / hardware hole): the hole itself is not the defect.
    Finds a dark, round hole inside the traced area and returns the chipped rim without
    it - one section of the rim (arc_deg wide, the most chipped side), so it reads as a
    chip rather than a halo. Returns (chip_mask, found_hole, chip_ok)."""
    import math
    m = (mask > 0).astype(np.uint8)
    dark = ((L < 0.4 * Lb) & (m > 0)).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lbl, st, cen = cv2.connectedComponentsWithStats(dark)
    if n < 2:
        return mask, False, True
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    hole = (lbl == k).astype(np.uint8)
    if hole.sum() < 0.12 * m.sum():
        return mask, False, True
    cnts, _ = cv2.findContours(hole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    hole = np.zeros_like(hole)
    cv2.drawContours(hole, [hull], -1, 1, -1)
    per = cv2.arcLength(hull, True)
    if 4 * math.pi * hole.sum() / max(per * per, 1) < 0.6:
        return mask, False, True          # dark but not round: a deep chip, keep it all
    r = math.sqrt(hole.sum() / math.pi)
    ring = (m > 0) & (cv2.dilate(hole, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (_odd(r * 0.25),) * 2)) == 0)
    ys, xs = np.nonzero(ring)
    if len(xs) < 0.15 * hole.sum():
        return np.zeros_like(m), True, False   # only a hole with a hairline rim
    cx, cy = cen[k]
    ang = (np.degrees(np.arctan2(ys - cy, xs - cx)) + 360) % 360
    hist = np.bincount(ang.astype(int) % 360, minlength=360)
    win = np.convolve(np.r_[hist, hist], np.ones(arc_deg), "valid")[:360]
    a0 = int(np.argmax(win))
    sel = ((ang - a0) % 360) < arc_deg
    out = np.zeros_like(m)
    out[ys[sel], xs[sel]] = 1
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ok = out.sum() >= 0.1 * hole.sum() and out.sum() >= 30
    return out, True, ok


def _fit_surface(lab: np.ndarray, roi: np.ndarray) -> np.ndarray:
    """Smooth lighting surface: a 2nd-order polynomial per Lab channel fitted to the
    pixels around the box (outside roi), evaluated everywhere."""
    h, w = roi.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx, yy = xx / w - 0.5, yy / h - 0.5
    A = np.stack([np.ones_like(xx), xx, yy, xx * xx, xx * yy, yy * yy], -1).reshape(-1, 6)
    sel = (roi == 0).reshape(-1)
    if sel.sum() < 50:
        sel = np.ones_like(sel)
    out = np.empty_like(lab)
    for c in range(3):
        v = lab[..., c].reshape(-1)
        coef, *_ = np.linalg.lstsq(A[sel], v[sel], rcond=None)
        # one robust pass: drop outliers (stray marks, other defects) and refit
        r = np.abs(A[sel] @ coef - v[sel])
        keep = r < 2.5 * max(np.median(r), 0.5)
        coef, *_ = np.linalg.lstsq(A[sel][keep], v[sel][keep], rcond=None)
        out[..., c] = (A @ coef).reshape(h, w)
    return out


def _texture_blur(L: np.ndarray, roi: np.ndarray, keep: float = 0.15) -> float:
    """Smallest blur (px) that removes most of the surface texture outside the box.

    The variation around the lighting trend falls as the blur grows, then levels off at
    slow shading that isn't texture. Pick the blur where what's left of the removable
    part is below `keep`."""
    out = roi == 0
    if out.sum() < 50:
        return 3.0
    trend = cv2.GaussianBlur(L, (0, 0), min(L.shape) / 4)
    sigs = (0.5, 1.5, 2.5, 4, 6, 9, 13, 18)
    std = [float((cv2.GaussianBlur(L, (0, 0), s) - trend)[out].std()) for s in sigs]
    floor, span = std[-1], max(std[0] - std[-1], 1e-6)
    return next(s for s, v in zip(sigs, std) if v - floor <= keep * span)


def _principal_angle(mask: np.ndarray) -> float:
    ys, xs = np.nonzero(mask > 0.5)
    if len(xs) < 5:
        return 0.0
    pts = np.stack([xs, ys], 1).astype(np.float32)
    pts -= pts.mean(0)
    _, _, vt = np.linalg.svd(pts, full_matrices=False)
    vx, vy = vt[0]
    return float(np.degrees(np.arctan2(vy, vx)))


def extract(img: np.ndarray, box, source: str, index: int, dtype: str, on: str,
            user_mask: np.ndarray | None = None) -> DefectPatch:
    """user_mask: the defect's outline drawn/approved by a person (full photo size, 0/1).
    When given it is used as is instead of the automatic tracing."""
    H, W = img.shape[:2]
    if user_mask is not None:
        ys_, xs_ = np.nonzero(user_mask)
        if len(xs_):
            box = (int(xs_.min()), int(ys_.min()), int(xs_.max()) + 1, int(ys_.max()) + 1)
        else:
            user_mask = None
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    px, py = max(24, int(bw * PAD)), max(24, int(bh * PAD))
    cx0, cy0 = max(0, x0 - px), max(0, y0 - py)
    cx1, cy1 = min(W, x1 + px), min(H, y1 + py)
    patch = img[cy0:cy1, cx0:cx1].copy()

    # keep patches a manageable size
    s = min(1.0, MAX_PATCH / max(patch.shape[:2]))
    if s < 1.0:
        patch = cv2.resize(patch, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ix0, iy0 = round((x0 - cx0) * s), round((y0 - cy0) * s)
    ix1, iy1 = round((x1 - cx0) * s), round((y1 - cy0) * s)
    h, w = patch.shape[:2]

    # 1. how different is each pixel from the local surface? Textured panels (weaves,
    #    wood grain) are noisy at fine scale, so try a few smoothing levels and keep the
    #    one that gives the most coherent mask (least fragmented).
    gx, gy = max(4, (ix1 - ix0) // 8), max(4, (iy1 - iy0) // 8)
    roi = np.zeros((h, w), np.uint8)
    roi[max(0, iy0 - gy):min(h, iy1 + gy), max(0, ix0 - gx):min(w, ix1 + gx)] = 1
    box_area = max(1, (ix1 - ix0) * (iy1 - iy0))

    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_lab = _fit_surface(lab, roi)
    background = cv2.cvtColor(np.clip(bg_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

    # how textured is the source surface? (L std of the fine detail outside the box)
    texture = fine_texture(lab[..., 0], roi == 0)

    best, best_score, best_sig = None, -1.0, 0.0
    um = None
    if user_mask is not None:
        um = cv2.resize(user_mask[cy0:cy1, cx0:cx1].astype(np.uint8), (w, h),
                        interpolation=cv2.INTER_NEAREST)
    line = None
    if um is None and is_line_type(dtype):
        line = _line_mask(lab[..., 0], roi, (ix0, iy0, ix1, iy1))
    sigmas = [] if (line is not None or um is not None) else         sorted({1.5, max(2.0, min(h, w) / 70), max(3.0, min(h, w) / 35)})
    for sig in sigmas:
        d = np.abs(cv2.GaussianBlur(lab, (0, 0), sig) - bg_lab)
        score = d[..., 0] + 1.5 * (d[..., 1] + d[..., 2])
        m = _threshold(score, roi, sig)
        area = int(m.sum())
        if not (0.01 * box_area <= area <= 0.85 * box_area):
            continue
        n, _, stats, _ = cv2.connectedComponentsWithStats(m)
        coherence = stats[1:, cv2.CC_STAT_AREA].max() / area if n > 1 else 0
        if coherence > best_score:
            best, best_score, best_sig = m, coherence, sig
    mask = um if um is not None else (line if line is not None else best)
    ok = mask is not None and mask.sum() >= 8
    if ok and um is None and line is None and is_line_type(dtype):
        # a line-type defect traced as a blob: only accept it if it is clearly elongated
        ys, xs = np.nonzero(mask)
        (_, _), (a, b), _ = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
        ok = max(a, b) / max(1.0, min(a, b)) >= 2.5
    reason = "" if ok else "could not trace the defect"
    clone, chip_core = False, None
    if "chip" in (dtype or "").lower() and um is not None and ok:
        # chip outlined by a person: copy exactly that, blended in over a few pixels
        k = max(3, int(0.06 * max(ix1 - ix0, iy1 - iy0))) | 1
        region = cv2.dilate(um, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        far = cv2.dilate(um, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3 * k, 3 * k))) == 0
        chip_core = _chip_core(lab, bg_lab, region, far)
        if chip_core.sum() < 0.05 * um.sum():   # nothing stands out: trust the outline
            chip_core = cv2.GaussianBlur(um.astype(np.float32), (0, 0), max(1.0, k / 4)) * region
        mask, clone = region, True
    elif "chip" in (dtype or "").lower():
        # Chips expose core material with its own real colour, so they are copied as real
        # pixels and blended in (place.composite_clone), not applied as a brightness
        # change. No precise outline is needed: the area is the box a person checked.
        ell = np.zeros((h, w), np.uint8)
        cv2.ellipse(ell, ((ix0 + ix1) // 2, (iy0 + iy1) // 2),
                    (max(2, int((ix1 - ix0) * 0.62)), max(2, int((iy1 - iy0) * 0.62))),
                    0, 0, 360, 1, -1)
        # chipping around a drill / hardware hole only looks right with the hole, so it
        # isn't used as a stand-alone chip
        _, found_hole, _ = _strip_hole(lab[..., 0], bg_lab[..., 0], ell)
        if found_hole:
            ok, reason = False, "chipping around a hole"
        else:
            mask, ok, reason, clone = ell, True, "", True
            # how much each pixel is "chip" rather than surface (0..1): copied from the
            # source where it is chip, the target panel's own surface elsewhere, so no
            # foreign texture comes along
            chip_core = _chip_core(lab, bg_lab, ell, roi == 0)
            if chip_core.sum() < 0.03 * ell.sum():
                # nothing clearly stands out: fall back to the middle of the checked box
                bw_, bh_ = ix1 - ix0, iy1 - iy0
                inner = np.zeros((h, w), np.float32)
                cv2.ellipse(inner, ((ix0 + ix1) // 2, (iy0 + iy1) // 2),
                            (max(1, int(bw_ * 0.40)), max(1, int(bh_ * 0.40))), 0, 0, 360, 1.0, -1)
                chip_core = cv2.GaussianBlur(inner, (0, 0), max(1.0, 0.08 * min(bw_, bh_))) * ell
    if not ok:
        # could not trace the defect: never fake it with a blob - the source is skipped
        mask = np.zeros((h, w), np.uint8)

    # soft edge
    alpha = cv2.GaussianBlur(cv2.dilate(mask, np.ones((3, 3), np.uint8)).astype(np.float32),
                             (0, 0), 1.5)
    alpha = np.clip(alpha, 0, 1)
    # Blur that removes the source panel's texture (weave, grain) from the defect. The
    # target panel's own texture is kept regardless: the defect only scales its brightness.
    # Never blur more than ~1/4 of the defect's thickness, so hairline scratches stay sharp
    # (their few pixels of source texture don't show anyway).
    thickness = 2 * float(cv2.distanceTransform(mask, cv2.DIST_L2, 5).max())
    smooth = min(_texture_blur(lab[..., 0], roi), 0.25 * thickness)

    pa = _principal_angle(alpha) if ok else 0.0
    dp = DefectPatch(patch, background, alpha, pa, source, index, dtype, on, smooth, texture)
    dp.ok = bool(ok)
    dp.reason = reason if not ok else ""
    dp.clone = clone
    dp.origin = (cx0, cy0, s)        # patch pixel (x, y) = photo ((x / s) + cx0, ...)
    dp.core = chip_core if clone else None
    dp.user_mask = um is not None
    return dp
