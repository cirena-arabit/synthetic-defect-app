"""Decide where a defect goes on a clean panel, and put it there.

Placement
  The clean panel's face (or edge strip) is a quadrilateral found by the vision model.
  A homography maps the unit square onto it, so the scenario's zone (3x3 grid on a face,
  Near Start / Middle / Near End along an edge) follows the panel's real perspective.

Two ways to put the defect in:
  classical  The defect is carried over as a *change* of the surface (brightness ratio and
             color shift relative to its own surrounding surface), then applied to the clean
             panel. Lighting, texture, angle and everything else of the clean photo stay as
             photographed. No API cost.
  ai         Only a small square around the target is sent to the image model with a mask;
             the result is color-matched and pasted back with a soft mask. The rest of the
             photo is the original, pixel for pixel.
"""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass

import cv2
import numpy as np

from app.config import DEFAULT_SIZE, MIN_DOWNSCALE, SIZE_RULES
from app.defects import DefectPatch

FACE_ZONES = [["Top Left", "Middle Top", "Top Right"],
              ["Middle Left", "Middle", "Middle Right"],
              ["Bottom Left", "Middle Bottom", "Bottom Right"]]
EDGE_ZONES = ["Near Start", "Middle", "Near End"]

MAX_UPSCALE = 2.0   # never enlarge a source defect more than this

ORIENTATION_DEG = {"horizontal": 0, "lengthwise": 0, "vertical": 90,
                   "cross-edge": 90, "diagonal": 45}


@dataclass
class Placement:
    center: tuple[float, float]   # px in the clean photo
    angle: float                  # final defect direction, degrees (image coords)
    scale: float                  # patch px -> photo px
    flip: bool
    matrix: np.ndarray            # 2x3 affine: patch -> photo
    uv: tuple[float, float]       # position on the panel, 0..1 (u along, v across)
    gap: list | None = None       # "interrupted": stretches of the defect to hide,
                                  # [(t0, t1), ...] as fractions 0..1 along its length
    light_match: float | None = None   # how well its shadows match the photo's light (-1..1)
    hole: tuple | None = None     # chips around a hole: (cx, cy, r) of the target's own hole


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
def homography(quad) -> np.ndarray:
    src = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    return cv2.getPerspectiveTransform(src, np.float32(quad))


def map_uv(Hm, u, v) -> np.ndarray:
    p = Hm @ np.array([u, v, 1.0])
    return p[:2] / p[2]


def quad_mask(shape, quad, shrink_px: int = 0) -> np.ndarray:
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.int32(quad)], 1)
    if shrink_px > 0:
        m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                   (2 * shrink_px + 1, 2 * shrink_px + 1)))
    return m


def _side_lengths(quad):
    q = np.float32(quad)
    return [float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4)]


def size_fraction(size_text: str, rng: random.Random) -> float:
    t = size_text.lower()
    for keys, (lo, hi) in SIZE_RULES:
        if any(k in t for k in keys):
            return rng.uniform(lo, hi)
    return rng.uniform(*DEFAULT_SIZE)


def zone_range(zone: str, is_edge: bool, long_axis_u: bool):
    """(u0, u1, v0, v1) of the zone on the unit square."""
    if is_edge:
        i = EDGE_ZONES.index(zone) if zone in EDGE_ZONES else 1
        a0, a1 = i / 3, (i + 1) / 3
        return (a0, a1, 0.2, 0.8) if long_axis_u else (0.2, 0.8, a0, a1)
    for r, row in enumerate(FACE_ZONES):
        if zone in row:
            c = row.index(zone)
            return c / 3, (c + 1) / 3, r / 3, (r + 1) / 3
    return 1 / 3, 2 / 3, 1 / 3, 2 / 3   # unknown zone -> middle


def plan_placement(base_shape, quad, patch: DefectPatch, scenario, rng: random.Random,
                   tries: int = 40, scale_mult: float = 1.0, light=None,
                   avoid: np.ndarray | None = None,
                   fixed_scale: float | None = None) -> Placement | None:
    """avoid: mask of pixels the defect must not touch (e.g. the defects already in the
    photo). fixed_scale: keep this scale (same photo: the defect keeps its real size)."""
    Hm = homography(quad)
    sides = _side_lengths(quad)
    len_u, len_v = (sides[0] + sides[2]) / 2, (sides[1] + sides[3]) / 2
    long_axis_u = len_u >= len_v
    short_side, long_side = min(len_u, len_v), max(len_u, len_v)

    # target length of the defect's long side, in photo pixels
    frac = size_fraction(scenario.size, rng)
    if scenario.is_edge:
        target_len = min(frac * long_side, 0.3 * long_side)
    else:
        target_len = frac * short_side

    geom = _patch_geom(patch)
    if geom is None:
        return None
    _, _, defect_len, defect_wid, _, _ = geom
    scale = min(target_len * scale_mult / defect_len, MAX_UPSCALE)  # bigger looks blurry
    if patch.source != "(text only)":
        # shrinking a real defect a lot wipes out its detail: keep at least MIN_DOWNSCALE
        real = 1.0 / patch.origin[2] if getattr(patch, "origin", None) else 1.0   # patch -> photo px
        scale = max(scale, MIN_DOWNSCALE * real * scale_mult)
    if fixed_scale is not None:
        scale = fixed_scale * scale_mult
    if scenario.is_edge:   # a defect on an edge can't be wider than the edge
        scale = min(scale, 0.8 * short_side / defect_wid)

    u0, u1, v0, v1 = zone_range(scenario.zone, scenario.is_edge, long_axis_u)
    inside = quad_mask(base_shape, quad, shrink_px=max(4, int(0.02 * short_side)))
    if avoid is not None:
        inside = inside & (avoid == 0)
    for attempt in range(tries):
        shrink = 0.95 if fixed_scale is not None else 0.85   # real size: barely shrink
        s = scale * (shrink ** (attempt // 10))        # shrink if it keeps not fitting
        u, v = rng.uniform(u0 + 0.04, u1 - 0.04), rng.uniform(v0 + 0.04, v1 - 0.04)
        cx, cy = map_uv(Hm, u, v)

        # panel direction at this point (along u), to honor Horizontal / Vertical / ...
        du = map_uv(Hm, min(u + 0.01, 1), v) - map_uv(Hm, max(u - 0.01, 0), v)
        panel_deg = math.degrees(math.atan2(du[1], du[0]))
        o = scenario.orientation.lower()
        rel = next((d for k, d in ORIENTATION_DEG.items() if k in o), None)
        if rel is None:
            rel = rng.uniform(0, 180)
        elif rel == 45:
            rel = rng.choice([45, 135])
        target_deg = panel_deg + rel + rng.uniform(-8, 8)
        target_deg, flip, lm = orient(patch, (cx, cy), target_deg, s, light, rng)

        pl = make_placement(patch, (cx, cy), target_deg, s, flip, (u, v))
        if fits(pl, patch, base_shape, inside):
            pl.light_match = lm
            return pl
    return None


def patch_light(patch: DefectPatch):
    """(unit vector towards the light in patch coords, strength) - cached on the patch."""
    if getattr(patch, "_light", None) is None:
        from app.match import defect_light
        patch._light = defect_light(patch.image, patch.background, patch.alpha, patch.type)
    return patch._light


def orient(patch: DefectPatch, center, deg: float, scale: float, light, rng: random.Random):
    """Choose between the 4 ways of placing the defect that keep its line direction
    (as is / turned 180 deg, each optionally mirrored across its own axis) so that its
    shadows fall the same way as the target photo's. Random when either side's lighting
    can't be read. Returns (deg, flip, light_match) with light_match in -1..1 or None."""
    variants = [(deg, False), (deg, True), (deg + 180, False), (deg + 180, True)]
    v, _ = patch_light(patch)
    if light is None or v is None:
        d, f = rng.choice(variants)
        return d, f, None
    best = None
    for d, f in variants:
        A = make_placement(patch, center, d, scale, f).matrix[:, :2]
        w = A @ v
        score = float(w @ light / (np.linalg.norm(w) + 1e-9))
        if best is None or score > best[2] + 1e-6:
            best = (d, f, score)
    return best


def _patch_geom(patch: DefectPatch):
    """Center, length and width of the defect inside its patch (patch pixels)."""
    ys, xs = np.nonzero(patch.alpha > 0.5)
    if len(xs) < 3:
        return None
    dcx, dcy = float(xs.mean()), float(ys.mean())
    pts = np.stack([xs, ys], 1).astype(np.float32) - [dcx, dcy]
    a = math.radians(patch.angle)
    along = pts @ np.array([math.cos(a), math.sin(a)], np.float32)
    across = pts @ np.array([-math.sin(a), math.cos(a)], np.float32)
    return (dcx, dcy, max(4.0, float(np.ptp(along))), max(2.0, float(np.ptp(across))),
            float(along.min()), float(along.max()))


def make_placement(patch: DefectPatch, center, deg: float, scale: float, flip: bool,
                   uv=(0.0, 0.0), gap=None) -> Placement:
    """Affine patch -> photo: rotate the defect to `deg`, scale, optionally mirror across
    its own axis, and put the defect's own center on `center`."""
    ph, pw = patch.alpha.shape
    dcx, dcy = _patch_geom(patch)[:2]
    M = cv2.getRotationMatrix2D((pw / 2, ph / 2), -(deg - patch.angle), scale)
    if flip:  # mirror across the defect's own axis, keeps its direction
        M = _compose(M, _mirror_about_axis(pw / 2, ph / 2, patch.angle))
    M[:, 2] += np.array(center, float) - M @ np.array([dcx, dcy, 1.0])
    return Placement((float(center[0]), float(center[1])), deg, scale, flip, M, uv, gap)


def fits(pl: Placement, patch: DefectPatch, base_shape, inside) -> bool:
    # warp only into the defect's bounding box: a full-photo warp per try was very slow
    m = (placed_alpha(patch, pl) > 0.3).astype(np.uint8)
    ph, pw = m.shape
    corners = np.array([[0, 0, 1], [pw, 0, 1], [0, ph, 1], [pw, ph, 1]], float) @ pl.matrix.T
    x0, y0 = np.floor(corners.min(0)).astype(int) - 1
    x1, y1 = np.ceil(corners.max(0)).astype(int) + 1
    M = pl.matrix.copy()
    M[:, 2] -= (x0, y0)
    warped = cv2.warpAffine(m, M, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_NEAREST)
    # as before: only the part on the photo counts (the panel may run past the frame)
    H, W = base_shape[:2]
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if cx1 <= cx0 or cy1 <= cy0:
        return False
    w = warped[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    n = int(w.sum())
    return n > 0 and int((w & inside[cy0:cy1, cx0:cx1]).sum()) >= 0.98 * n


def placed_alpha(patch: DefectPatch, pl: Placement) -> np.ndarray:
    """The patch's defect mask for this placement (with the gap of an 'interrupted' one)."""
    if not pl.gap:
        return patch.alpha
    dcx, dcy, _, _, lo, hi = _patch_geom(patch)
    ph, pw = patch.alpha.shape
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    a = math.radians(patch.angle)
    t = ((xx - dcx) * math.cos(a) + (yy - dcy) * math.sin(a) - lo) / max(hi - lo, 1e-6)
    # each break fades in/out over ~ the defect's width, like a real scratch that skips
    _, _, dlen, dwid, _, _ = _patch_geom(patch)
    fade = max(0.02, 0.6 * dwid / max(dlen, 1.0))       # in fractions of the length
    keep = np.ones_like(t)
    for g0, g1 in pl.gap:
        inside_gap = np.clip(np.minimum(t - g0, g1 - t) / fade + 0.5, 0, 1)
        keep = np.minimum(keep, 1 - inside_gap)
    return patch.alpha * keep.astype(np.float32)


# ---------------------------------------------------------------------------
# Patterns from the plan ("Parallel scratches", "Crossed", "Cluster of ...", ...):
# built from several copies of the SAME real defect - nothing is drawn.
# ---------------------------------------------------------------------------
_WORD_NUM = {"two": 2, "three": 3, "four": 4, "five": 5, "pair": 2}


def pattern_of(scenario) -> tuple[str, int | None]:
    t = f"{scenario.appearance} {scenario.orientation} {scenario.size}".lower()
    n = next((v for k, v in _WORD_NUM.items() if re.search(rf"\b{k}\b", t)), None)
    if "parallel" in t:
        return "parallel", n
    if ("crossed" in t or "intersect" in t) and "cross-edge" not in t:
        return "crossed", n
    if "interrupted" in t or "broken" in t:
        return "interrupted", 3 if ("several" in t or "segments" in t) else 2
    if any(k in t for k in ("cluster", "several", "multiple", "group of")):
        return "cluster", n
    if "branch" in t:
        return "branching", n
    return "single", n


def place_at_hole(base_shape, quad, patch: DefectPatch, holes, rng: random.Random,
                  light=None, avoid: np.ndarray | None = None) -> Placement | None:
    """Chipping around a hole: put the chipped rim around one of the target panel's own
    holes, scaled so the source's hole matches that hole, turned to a random side."""
    hcx, hcy, hr = patch.hole
    real = 1.0 / patch.origin[2] if getattr(patch, "origin", None) else 1.0
    inside = quad_mask(base_shape, quad)
    if avoid is not None:
        inside = inside & (avoid == 0)
    dcx, dcy = _patch_geom(patch)[:2]
    order = list(holes)
    rng.shuffle(order)
    for bx, by, br in order:
        scale = br / hr
        if not (0.4 <= scale / real <= 2.5):     # hole sizes too different to look right
            continue
        for _ in range(6):
            deg = rng.uniform(0, 360)
            deg, flip, lm = orient(patch, (bx, by), deg, scale, light, rng)
            pl = make_placement(patch, (bx, by), deg, scale, flip)
            # move it so the source hole's center lands on the target hole's center
            pl.matrix[:, 2] += np.array([bx, by]) - pl.matrix @ np.array([hcx, hcy, 1.0])
            c = pl.matrix @ np.array([dcx, dcy, 1.0])
            pl.center = (float(c[0]), float(c[1]))
            pl.hole, pl.light_match = (bx, by, br), lm
            if fits(pl, patch, base_shape, inside):
                return pl
    return None


def plan_pattern(base_shape, quad, patch: DefectPatch, scenario,
                 rng: random.Random, light=None, avoid: np.ndarray | None = None,
                 fixed_scale: float | None = None,
                 grow: float = 1.0, holes=None) -> tuple[str, list[Placement]]:
    """The scenario's pattern as a list of placements of the same real defect.
    `light`: direction towards the light in the target photo (or None).
    `grow`: make the defect this much bigger than the plan's size (retries of faint ones).
    `holes`: the target panel's holes; chips around a hole only go around one of them."""
    if getattr(patch, "hole", None):
        pl = place_at_hole(base_shape, quad, patch, holes or [], rng, light, avoid)
        return "around a hole", ([pl] if pl else [])
    kind, n = pattern_of(scenario)
    primary = plan_placement(base_shape, quad, patch, scenario, rng,
                             scale_mult=(0.65 if kind == "cluster" else 1.0) * grow, light=light,
                             avoid=avoid, fixed_scale=fixed_scale)
    if primary is None:
        return kind, []
    sides = _side_lengths(quad)
    inside = quad_mask(base_shape, quad, shrink_px=max(4, int(0.02 * min(sides))))
    if avoid is not None:
        inside = inside & (avoid == 0)
    _, _, dlen, dwid, _, _ = _patch_geom(patch)
    L, Wd = dlen * primary.scale, dwid * primary.scale          # defect size in the photo
    c = np.array(primary.center)
    a = math.radians(primary.angle)
    along, across = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    out = [primary]

    def add(center, deg, scale, tries_left=1):
        deg, flip, lm = orient(patch, center, deg, scale, light, rng)
        pl = make_placement(patch, center, deg, scale, flip)
        pl.light_match = lm
        if fits(pl, patch, base_shape, inside):
            out.append(pl)
            return True
        return False

    if kind == "interrupted":       # n segments -> n-1 breaks, spread along the length
        segs = n or 2
        primary.gap = []
        for i in range(1, segs):
            mid = i / segs + rng.uniform(-0.06, 0.06)
            w = rng.uniform(0.12, 0.2)
            primary.gap.append((mid - w / 2, mid + w / 2))
    elif kind == "parallel":
        k = (n or rng.choice([2, 2, 3])) - 1
        gap = max(3 * Wd, 0.06 * L, 6.0) * rng.uniform(0.9, 1.6)
        side = rng.choice([-1, 1])
        for i in range(1, k + 1):
            for _ in range(8):
                ctr = c + side * i * gap * across + rng.uniform(-0.15, 0.15) * L * along
                if add(ctr, primary.angle + rng.uniform(-3, 3),
                       primary.scale * rng.uniform(0.75, 1.0)):
                    break
    elif kind == "crossed":
        for _ in range(12):
            d = primary.angle + rng.choice([-1, 1]) * rng.uniform(35, 80)
            ctr = c + rng.uniform(-0.2, 0.2) * L * along
            if add(ctr, d, primary.scale * rng.uniform(0.8, 1.0)):
                break
    elif kind == "cluster":
        k = (n or rng.randint(3, 6)) - 1
        r = 1.4 * L
        for _ in range(k):
            for _ in range(10):
                ang, rad = rng.uniform(0, 2 * math.pi), rng.uniform(0.6, 1.0) * r
                ctr = c + rad * np.array([math.cos(ang), math.sin(ang)])
                if add(ctr, rng.uniform(0, 180), primary.scale * rng.uniform(0.6, 1.0)):
                    break
    elif kind == "branching":
        for _ in range(n or rng.choice([1, 2])):
            for _ in range(10):
                s2 = primary.scale * rng.uniform(0.4, 0.65)
                d = primary.angle + rng.choice([-1, 1]) * rng.uniform(25, 50)
                start = c + rng.uniform(-0.3, 0.3) * L * along
                db = np.array([math.cos(math.radians(d)), math.sin(math.radians(d))])
                if add(start + 0.5 * dlen * s2 * db, d, s2):
                    break
    return kind, out


def _mirror_about_axis(cx, cy, deg) -> np.ndarray:
    a = math.radians(2 * deg)
    R = np.array([[math.cos(a), math.sin(a)], [math.sin(a), -math.cos(a)]])
    t = np.array([cx, cy]) - R @ np.array([cx, cy])
    return np.hstack([R, t[:, None]])


def _compose(A, B) -> np.ndarray:
    """A after B, both 2x3."""
    A3, B3 = np.vstack([A, [0, 0, 1]]), np.vstack([B, [0, 0, 1]])
    return (A3 @ B3)[:2]


def warp_to(base_shape, arr, M, interp=cv2.INTER_LINEAR, border=0):
    return cv2.warpAffine(arr, M, (base_shape[1], base_shape[0]), flags=interp,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


# ---------------------------------------------------------------------------
# Classical composite
# ---------------------------------------------------------------------------
def _grain_std(img: np.ndarray, mask: np.ndarray) -> float:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hp = g - cv2.GaussianBlur(g, (0, 0), 2)
    v = hp[mask > 0]
    return float(v.std()) if v.size else 0.0


def composite_classical(base: np.ndarray, patch: DefectPatch, pl: Placement,
                        quad, rng: random.Random, match_focus: bool = True):
    """Returns (image, alpha_in_photo). With match_focus, a defect from a crisper photo is
    softened to the focus of the spot it goes to (pl.focus_blur records how much)."""
    shape = base.shape
    lab_d = cv2.cvtColor(patch.image, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_b = cv2.cvtColor(patch.background, cv2.COLOR_BGR2LAB).astype(np.float32)
    if patch.smooth > 0:   # don't carry the source panel's texture over
        lab_d = cv2.GaussianBlur(lab_d, (0, 0), patch.smooth)
    ratio_L = np.clip((lab_d[..., 0] + 4) / (lab_b[..., 0] + 4), 0.05, 3.0)
    shift_ab = lab_d[..., 1:] - lab_b[..., 1:]

    alpha = warp_to(shape, placed_alpha(patch, pl), pl.matrix)
    alpha *= quad_mask(shape, quad).astype(np.float32)
    ys, xs = np.nonzero(alpha > 0.01)
    if len(xs) == 0:
        return base.copy(), alpha
    pad = 8
    y0, y1 = max(0, ys.min() - pad), min(shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(shape[1], xs.max() + pad + 1)

    rL = warp_to(shape, ratio_L, pl.matrix, border=1.0)[y0:y1, x0:x1]
    sab = np.dstack([warp_to(shape, shift_ab[..., i], pl.matrix) for i in range(2)])[y0:y1, x0:x1]
    a = alpha[y0:y1, x0:x1]
    sig = 0.0
    if match_focus:
        from app.match import focus_blur
        sig = focus_blur(patch, pl.scale, base, pl.center, int(max(x1 - x0, y1 - y0)))
        if sig > 0:
            rL = cv2.GaussianBlur(rL, (0, 0), sig)
            sab = cv2.GaussianBlur(sab, (0, 0), sig)
            a = cv2.GaussianBlur(a, (0, 0), 0.7 * sig)
            alpha = alpha.copy()
            alpha[y0:y1, x0:x1] = a
    pl.focus_blur = sig

    roi = cv2.cvtColor(base[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).astype(np.float32)
    out = roi.copy()
    out[..., 0] = roi[..., 0] * (1 - a + a * rL)
    out[..., 1:] = roi[..., 1:] + a[..., None] * sab

    # when the defect was enlarged its own grain is smoothed out: add back the panel's grain
    if pl.scale > 1.2:
        ring = (cv2.dilate((a > 0.05).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & (a < 0.05)
        std = _grain_std(base[y0:y1, x0:x1], ring)
        noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, std, a.shape)
        out[..., 0] += (a * noise).astype(np.float32)

    out = np.clip(out, 0, 255).astype(np.uint8)
    result = base.copy()
    result[y0:y1, x0:x1] = cv2.cvtColor(out, cv2.COLOR_LAB2BGR)
    return result, alpha


# ---------------------------------------------------------------------------
# AI composite (local crop -> image model -> paste back)
# ---------------------------------------------------------------------------
AI_SIZE = 1024


def composite_clone(base: np.ndarray, patch: DefectPatch, pl: Placement, quad,
                    rng: random.Random, match_focus: bool = True):
    """Copy the real defect pixels (rotated / scaled / mirrored by the placement) and blend
    them in with Poisson blending, which matches the surrounding lighting at the border.
    Used for chips. Returns (image, label) where label marks where the photo changed."""
    H, W = base.shape[:2]
    ph, pw = patch.alpha.shape
    M = pl.matrix
    corners = np.array([[0, 0, 1], [pw, 0, 1], [pw, ph, 1], [0, ph, 1]], float) @ M.T
    x0, y0 = np.floor(corners.min(0)).astype(int) - 4
    x1, y1 = np.ceil(corners.max(0)).astype(int) + 4
    x0, y0, x1, y1 = max(1, x0), max(1, y0), min(W - 1, x1), min(H - 1, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return base, np.zeros((H, W), np.float32)
    Ml = M.copy()
    Ml[:, 2] -= (x0, y0)
    size = (x1 - x0, y1 - y0)
    interp = cv2.INTER_AREA if pl.scale < 1 else cv2.INTER_CUBIC
    src = cv2.warpAffine(patch.image, Ml, size, flags=interp, borderMode=cv2.BORDER_REFLECT)
    m = (cv2.warpAffine(patch.alpha, Ml, size) > 0.3).astype(np.uint8) * 255
    m[:2, :] = m[-2:, :] = 0
    m[:, :2] = m[:, -2:] = 0
    if pl.hole:     # never paint over the target's own hole
        bx, by, br = pl.hole
        cv2.circle(m, (int(round(bx - x0)), int(round(by - y0))), int(br), 0, -1)
    if m.sum() == 0:
        return base, np.zeros((H, W), np.float32)
    sig = 0.0
    if match_focus:
        # blur only the copied source pixels to the target's focus; the target's own
        # surface mixed in below must keep its texture (else a smooth smear appears)
        from app.match import focus_blur
        sig = focus_blur(patch, pl.scale, base, pl.center, int(max(size)))
        if sig > 0:
            src = cv2.GaussianBlur(src, (0, 0), sig)
    pl.focus_blur = sig
    core = getattr(patch, "core", None)
    if core is not None:
        # source pixels only where it is chip; the target's own surface around it
        w = cv2.warpAffine(core, Ml, size)
        if w.max() < 0.2:
            return base, np.zeros((H, W), np.float32)
        if pl.hole:
            # around a hole the traced area is mostly plain surface: blend only near the chip
            near = cv2.dilate((w > 0.05).astype(np.uint8), np.ones((9, 9), np.uint8))
            m = m * near
            if m.sum() == 0:
                return base, np.zeros((H, W), np.float32)
        src = (w[..., None] * src + (1 - w[..., None]) * base[y0:y1, x0:x1]).astype(np.uint8)
    ys, xs = np.nonzero(m)
    c = (x0 + (xs.min() + xs.max()) // 2, y0 + (ys.min() + ys.max()) // 2)
    # seamlessClone overwrites the mask it is given: pass a copy, `m` is needed below
    out = cv2.seamlessClone(src, base, m.copy(), c, cv2.NORMAL_CLONE)
    # seamlessClone also repaints what the mask encloses (a hole inside a ring-shaped
    # chip): keep the target's own pixels everywhere outside the mask
    keep = np.ones((H, W), bool)
    keep[y0:y1, x0:x1] = m == 0
    out[keep] = base[keep]
    # label: where the photo visibly changed, inside the blended area
    diff = cv2.absdiff(cv2.cvtColor(out, cv2.COLOR_BGR2LAB), cv2.cvtColor(base, cv2.COLOR_BGR2LAB))
    d = diff[..., 0].astype(np.float32) + diff[..., 1] + diff[..., 2]
    region = np.zeros((H, W), np.uint8)
    region[y0:y1, x0:x1] = m > 0
    lab_ = ((d > 8) & (region > 0)).astype(np.uint8)
    lab_ = cv2.morphologyEx(lab_, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(lab_)
    if n > 1:   # keep the defect, drop specks where only the lighting shifted slightly
        keep = 1 + np.nonzero(st[1:, cv2.CC_STAT_AREA] >= 0.1 * st[1:, cv2.CC_STAT_AREA].max())[0]
        lab_ = np.isin(lbl, keep).astype(np.uint8)
    return out, lab_.astype(np.float32)


def ai_window(shape, alpha, min_side=512):
    """Square window around the defect area: about 3x the defect, inside the photo."""
    ys, xs = np.nonzero(alpha > 0.01)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    ext = max(xs.max() - xs.min(), ys.max() - ys.min())
    side = int(min(max(min_side, 3 * ext), shape[0], shape[1]))
    x0 = int(min(max(cx - side / 2, 0), shape[1] - side))
    y0 = int(min(max(cy - side / 2, 0), shape[0] - side))
    return x0, y0, side


def ai_inputs(base, patch: DefectPatch, pl: Placement, alpha):
    """Crop of the clean photo, edit mask (transparent = may change), defect reference."""
    x0, y0, side = ai_window(base.shape, alpha)
    crop = base[y0:y0 + side, x0:x0 + side]
    region = cv2.dilate((alpha[y0:y0 + side, x0:x0 + side] > 0.05).astype(np.uint8),
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    crop_s = cv2.resize(crop, (AI_SIZE, AI_SIZE), interpolation=cv2.INTER_AREA)
    region_s = cv2.resize(region, (AI_SIZE, AI_SIZE), interpolation=cv2.INTER_NEAREST)
    mask_png = np.dstack([crop_s, np.where(region_s > 0, 0, 255).astype(np.uint8)])  # BGRA

    # reference: the defect rotated to the direction it should have on the target
    ph, pw = patch.image.shape[:2]
    rot = pl.angle - patch.angle
    R = cv2.getRotationMatrix2D((pw / 2, ph / 2), -rot, 1.0)
    cos, sin = abs(R[0, 0]), abs(R[0, 1])
    nw, nh = int(ph * sin + pw * cos), int(ph * cos + pw * sin)
    R[:, 2] += [nw / 2 - pw / 2, nh / 2 - ph / 2]
    src = patch.image
    if patch.smooth > 0:   # hide the source panel's texture so the model doesn't copy it
        a = cv2.GaussianBlur(patch.alpha, (0, 0), 2)[..., None]
        blurred_bg = cv2.GaussianBlur(src, (0, 0), patch.smooth * 2)
        src = (cv2.GaussianBlur(src, (0, 0), patch.smooth) * a
               + blurred_bg * (1 - a)).astype(np.uint8)
    ref = cv2.warpAffine(src, R, (nw, nh), borderMode=cv2.BORDER_REFLECT)
    return (x0, y0, side), crop, crop_s, mask_png, region, ref


def ai_prompt(scenario, has_reference: bool) -> str:
    what = (f"one defect of type '{scenario.defect_type}': {scenario.appearance.lower()}"
            + (f", orientation {scenario.orientation.lower()}" if scenario.orientation else "")
            + (f", {scenario.size.lower()}" if scenario.size else ""))
    ref = ("Image 2 is a close-up photo of a real defect of this kind, taken on a different "
           "panel; reproduce the damage's shape, depth and character (it is already rotated "
           "to the right direction), but NOT image 2's surface pattern, weave or color - the "
           "undamaged surface must look like image 1. "
           if has_reference else "")
    return (
        "Image 1 is a close-up photo of a defect-free solid phenolic toilet partition panel. "
        f"Add {what} inside the masked area only. {ref}"
        "Make it physically real for THIS panel: match image 1's surface color, texture, "
        "grain, lighting direction, shadows, sharpness and camera noise, as if the damage was "
        "photographed in the same shot. Keep everything else exactly as it is. "
        "No text, marks, outlines or circles."
    )


def ai_paste_back(base, crop, generated, window, region):
    """Color-match the model's crop to the original and blend it in with a soft mask."""
    x0, y0, side = window
    gen = cv2.resize(generated, (side, side), interpolation=cv2.INTER_LANCZOS4)

    # global color/brightness drift of the model, measured on a ring around the region
    ring = (cv2.dilate(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))) > 0) & (region == 0)
    if ring.sum() > 100:
        g = cv2.cvtColor(gen, cv2.COLOR_BGR2LAB).astype(np.float32)
        o = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
        g += (o[ring].mean(0) - g[ring].mean(0))
        gen = cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

    soft = cv2.GaussianBlur(region.astype(np.float32), (0, 0), max(3, side / 150))
    soft = np.clip(soft * 1.5, 0, 1)[..., None]
    blended = (crop * (1 - soft) + gen * soft).astype(np.uint8)
    out = base.copy()
    out[y0:y0 + side, x0:x0 + side] = blended

    # where did the model actually draw a defect? -> label mask
    diff = np.abs(cv2.cvtColor(blended, cv2.COLOR_BGR2LAB).astype(np.float32)
                  - cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)).sum(2)
    diff = cv2.GaussianBlur(diff, (0, 0), 2)
    lab = ((diff > 18) & (region > 0)).astype(np.float32)
    full = np.zeros(base.shape[:2], np.float32)
    full[y0:y0 + side, x0:x0 + side] = lab
    return out, full
