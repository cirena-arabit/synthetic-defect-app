"""Drill / hardware holes.

Chipping around a hole is moved WITHOUT the hole: only the chipped rim is cut out of the
source photo, and it is placed around a hole that the blank target panel already has.
This module finds the hole in a chip's cut-out and the holes in a blank panel photo.
"""
from __future__ import annotations

import math
import threading

import cv2
import numpy as np

_BASE_HOLES: dict = {}
_LOCK = threading.Lock()


def _round_dark_blob(dark: np.ndarray, k: int, lbl: np.ndarray):
    """(filled convex hull, circularity, solidity) of component k."""
    comp = (lbl == k).astype(np.uint8)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    filled = np.zeros_like(comp)
    cv2.drawContours(filled, [hull], -1, 1, -1)
    per = cv2.arcLength(hull, True)
    circ = 4 * math.pi * filled.sum() / max(per * per, 1)
    return filled, circ, comp.sum() / max(filled.sum(), 1)


def edge_radius(L: np.ndarray, cx: float, cy: float, r0: float, bg: float | None = None,
                tol: float = 0.12) -> float:
    """Radius where the surface is back to the panel's own brightness, all the way round
    (median over directions, so chipped spots don't count): the edge of the hole, or of the
    metal insert/grommet around it. r0: radius of the dark centre. bg: the panel's
    brightness; by default measured just outside the hole (2.5-3.5 x r0)."""
    h, w = L.shape
    ang = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    if bg is None:
        vals = []
        for rr in np.linspace(2.5 * r0, 3.5 * r0, 5):
            xs = np.clip((cx + rr * np.cos(ang)).astype(int), 0, w - 1)
            ys = np.clip((cy + rr * np.sin(ang)).astype(int), 0, h - 1)
            vals.append(L[ys, xs])
        bg = float(np.median(np.concatenate(vals)))
    step = max(1.0, r0 / 25)
    r, run = r0, 0
    while r < 4 * r0:
        xs = np.clip((cx + r * np.cos(ang)).astype(int), 0, w - 1)
        ys = np.clip((cy + r * np.sin(ang)).astype(int), 0, h - 1)
        if np.median(np.abs(L[ys, xs].astype(np.float32) - bg)) < tol * bg:
            run += 1
            if run >= 3:
                return r - 2 * step
        else:
            run = 0
        r += step
    return r0


def source_hole(L: np.ndarray, Lb: np.ndarray, mask: np.ndarray):
    """The hole inside a chip's traced area, if there is one.
    L: lightness of the cut-out, Lb: the fitted surface without the defect.
    The hole is the largest round area inside the darkest part: chips around it can be
    dark too, but they are not round, and a chipped ring of exposed core is lighter than
    the hole itself. Tries the darkest level first.
    Returns (hole_mask, cx, cy, r) in cut-out pixels, or None."""
    m = (mask > 0).astype(np.uint8)
    if m.sum() < 20:
        return None
    for level in (0.4, 0.5, 0.6):
        dark = ((L < level * Lb) & (m > 0)).astype(np.uint8)
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        # fill bright reflections at the bottom of the hole
        ff = dark.copy()
        cv2.floodFill(ff, np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8), (0, 0), 1)
        dark = dark | (ff == 0).astype(np.uint8)
        n, lbl, st, _ = cv2.connectedComponentsWithStats(dark)
        if n < 2:
            continue
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        comp = (lbl == k).astype(np.uint8)
        dt = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
        r0 = float(dt.max())
        cy, cx = np.unravel_index(int(np.argmax(dt)), dt.shape)
        circle = math.pi * r0 * r0
        # a hole: big enough, and most of that dark area is the round part
        if r0 >= 4 and circle >= 0.10 * m.sum() and circle >= 0.45 * comp.sum():
            r = 1.05 * r0                   # its soft edge
            hole = np.zeros_like(m)
            cv2.circle(hole, (int(cx), int(cy)), int(round(r)), 1, -1)
            return hole, float(cx), float(cy), r
    return None


def find_holes(file: str, img: np.ndarray, quad) -> list[tuple[float, float, float]]:
    """Holes in a blank panel photo: clearly dark, round, and at least ~1% of the photo
    across (wood grain and speckle make small dark dots that are not holes).
    Returns [(cx, cy, r)] in photo pixels. Cached per photo."""
    if quad is None:
        return []
    key = (file, img.shape)
    with _LOCK:
        if key in _BASE_HOLES:
            return _BASE_HOLES[key]
    H, W = img.shape[:2]
    s = 1200 / max(H, W)
    sm = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    L = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB)[..., 0]
    q = np.float32(quad) * s
    inside = np.zeros(L.shape, np.uint8)
    cv2.fillPoly(inside, [np.int32(q)], 1)
    side = [float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4)]
    short = min(side)
    # the panel's own brightness, with dark holes and grain lines filled in
    bg = cv2.medianBlur(L, 2 * int(short * 0.02) + 1)
    bg = cv2.dilate(bg, np.ones((int(short * 0.3) | 1,) * 2, np.uint8))
    bg = cv2.GaussianBlur(bg.astype(np.float32), (0, 0), short * 0.05)
    dark = ((L.astype(np.float32) < 0.45 * bg) & (inside > 0)).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lbl, st, cen = cv2.connectedComponentsWithStats(dark)
    out = []
    for k in range(1, n):
        r = math.sqrt(st[k, cv2.CC_STAT_AREA] / math.pi)
        if r < 0.01 * 1200 or r > 0.15 * short:
            continue
        _, circ, solid = _round_dark_blob(dark, k, lbl)
        if circ < 0.75 or solid < 0.8:
            continue
        cx, cy = cen[k]
        re = edge_radius(L, cx, cy, r)
        out.append((float(cx / s), float(cy / s), float(re / s)))
    with _LOCK:
        _BASE_HOLES[key] = out
    return out
