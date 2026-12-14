"""Click-to-select masks with Segment Anything 2.1 (small), free and local on the GPU.

Used by the photo editor: a person clicks on a defect or on the panel surface and the model
outlines it; more clicks add (or, with Shift, remove) parts. Masks the person saves are stored
as PNGs (white = selected) at WORK resolution in assets/masks and used by the generator in place
of the automatic defect tracing / the 4-corner panel outline.

The model loads on first use (about 180 MB, downloaded once) to keep memory free until needed.
"""
from __future__ import annotations

import threading
from collections import OrderedDict

import cv2
import numpy as np

from app.config import ASSETS, ROOT
from app.imaging import file_hash, load_upright

MODEL_ID = "facebook/sam2.1-hiera-small"
WORK = 1600                      # long side of the image the masks are made and stored at
MASK_DIR = ASSETS / "masks"
_LOCK = threading.Lock()
_STATE: dict = {}
_EMB: OrderedDict = OrderedDict()  # photo -> (embeddings, work image size); last 2 photos


def _model():
    if "model" not in _STATE:
        import torch
        from transformers import Sam2Model, Sam2Processor
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _STATE["proc"] = Sam2Processor.from_pretrained(MODEL_ID)
        model = Sam2Model.from_pretrained(MODEL_ID)
        _STATE["finetuned"] = False
        from app.config import SAM_FINETUNED
        tuned = ASSETS / "sam_finetuned" / "mask_decoder.pt"
        if SAM_FINETUNED and tuned.exists():   # made by train_sam.py from your outlines
            model.mask_decoder.load_state_dict(torch.load(tuned, map_location="cpu"))
            _STATE["finetuned"] = True
        _STATE["model"] = model.to(dev).eval()
        _STATE["dev"] = dev
    return _STATE["model"], _STATE["proc"], _STATE["dev"]


def loaded() -> bool:
    return "model" in _STATE


def work_image(rel: str) -> tuple[np.ndarray, float]:
    """The photo at WORK size (BGR) and the factor photo px -> work px."""
    img = load_upright(ROOT / rel)
    s = min(1.0, WORK / max(img.shape[:2]))
    if s < 1.0:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img, s


def _embedding(rel: str):
    import torch
    from PIL import Image
    if rel in _EMB:
        _EMB.move_to_end(rel)
        return _EMB[rel]
    model, proc, dev = _model()
    img, s = work_image(rel)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    inp = proc(images=pil, return_tensors="pt")
    with torch.no_grad():
        emb = model.get_image_embeddings(inp["pixel_values"].to(dev))
    _EMB[rel] = (emb, img.shape[:2], s)
    while len(_EMB) > 2:
        _EMB.popitem(last=False)
    return _EMB[rel]


def predict(rel: str, points: list[tuple[float, float, int]], box=None) -> np.ndarray:
    """Mask (uint8 0/1, WORK size) for clicks given in photo pixels: (x, y, 1 = add / 0 = remove),
    and/or a box [x0, y0, x1, y1] in photo pixels."""
    import torch
    with _LOCK:
        model, proc, dev = _model()
        emb, (h, w), s = _embedding(rel)
        kw = {"original_sizes": [[h, w]], "return_tensors": "pt"}
        if points:
            kw["input_points"] = [[[[x * s, y * s] for x, y, _ in points]]]
            kw["input_labels"] = [[[int(l) for _, _, l in points]]]
        if box is not None:
            kw["input_boxes"] = [[[v * s for v in box]]]
        inp = proc(**kw)
        args = {k: inp[k].to(dev) for k in ("input_points", "input_labels", "input_boxes") if k in inp}
        with torch.no_grad():
            out = model(image_embeddings=emb, multimask_output=len(points) <= 1, **args)
        masks = proc.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"])[0][0]
        best = int(out.iou_scores[0, 0].argmax()) if masks.shape[0] > 1 else 0
        return masks[best].numpy().astype(np.uint8)


def auto_outline(rel: str, box) -> np.ndarray | None:
    """The model's outline of the defect in `box` (photo pixels), or None if it doesn't look
    like a sensible outline (nearly empty, or spilling far outside the box)."""
    m = predict(rel, [], box)
    _, _, s = _EMB[rel]
    x0, y0, x1, y1 = [int(round(v * s)) for v in box]
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    px, py = int(0.15 * bw) + 2, int(0.15 * bh) + 2
    keep = np.zeros_like(m)
    keep[max(0, y0 - py):y1 + py, max(0, x0 - px):x1 + px] = 1
    inside = int((m & keep).sum())
    if inside < max(8, 0.02 * bw * bh) or m.sum() > 1.5 * inside:
        return None
    return m & keep


# ---------------------------------------------------------------------------
# zoomed outlining (v2): the model sees an enlarged crop around the defect, so thin
# scratches are several pixels wide instead of 1-2; then per-type clean-up
# ---------------------------------------------------------------------------
LINE_WORDS = ("scratch", "crack", "cut")
_FULL: OrderedDict = OrderedDict()


def _full_image(rel: str) -> np.ndarray:
    if rel not in _FULL:
        _FULL[rel] = load_upright(ROOT / rel)
        while len(_FULL) > 1:
            _FULL.popitem(last=False)
    return _FULL[rel]


def _masks_on(img: np.ndarray, points, box) -> list[tuple[np.ndarray, float]]:
    """All candidate masks (with the model's own quality score) for prompts on `img`."""
    import torch
    from PIL import Image
    model, proc, dev = _model()
    h, w = img.shape[:2]
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    kw = {"images": pil, "return_tensors": "pt"}
    if points:
        kw["input_points"] = [[[[x, y] for x, y, _ in points]]]
        kw["input_labels"] = [[[int(l) for _, _, l in points]]]
    if box is not None:
        kw["input_boxes"] = [[list(box)]]
    inp = proc(**kw)
    args = {k: inp[k].to(dev) for k in ("pixel_values", "input_points", "input_labels",
                                         "input_boxes") if k in inp}
    with torch.no_grad():
        out = model(multimask_output=True, **args)
    masks = proc.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"])[0][0]
    sc = out.iou_scores[0, 0].cpu().numpy()
    return [(masks[i].numpy().astype(np.uint8), float(sc[i])) for i in range(masks.shape[0])]


def _elongation(m: np.ndarray) -> float:
    ys, xs = np.nonzero(m)
    if len(xs) < 5:
        return 0.0
    (_, _), (a, b), _ = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
    return max(a, b) / max(1.0, min(a, b))


def _insert_circle(crop: np.ndarray, box_c) -> np.ndarray | None:
    """Mask of a metal insert (bright, busy, round hardware) inside the box, if there is one.
    Dark round holes are NOT inserts (chipping around holes keeps its hole)."""
    x0, y0, x1, y1 = [int(v) for v in box_c]
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    size = max(8, min(x1 - x0, y1 - y0))
    circles = cv2.HoughCircles(cv2.GaussianBlur(g, (0, 0), 2), cv2.HOUGH_GRADIENT, 1.2, size,
                               param1=120, param2=40, minRadius=int(0.12 * size),
                               maxRadius=int(0.6 * size))
    if circles is None:
        return None
    surface = float(np.median(g))
    for cx, cy, r in circles[0]:
        if not (x0 <= cx <= x1 and y0 <= cy <= y1):
            continue
        m = np.zeros_like(g)
        cv2.circle(m, (int(cx), int(cy)), int(r), 1, -1)
        inside = g[m > 0]
        # metal: not darker than the panel overall, with strong specular / thread contrast
        if inside.mean() > 0.55 * surface and inside.std() > 35:
            return cv2.dilate(m, np.ones((5, 5), np.uint8))
    return None


def _clean(m: np.ndarray, box_c, dtype: str) -> np.ndarray:
    x0, y0, x1, y1 = [int(v) for v in box_c]
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    keep = np.zeros_like(m)
    px, py = int(0.12 * bw) + 2, int(0.12 * bh) + 2
    keep[max(0, y0 - py):y1 + py, max(0, x0 - px):x1 + px] = 1
    m = (m & keep).astype(np.uint8)
    line = any(k in dtype.lower() for k in LINE_WORDS)
    if line:
        # join fragments along the scratch direction
        ys, xs = np.nonzero(m)
        if len(xs) >= 5:
            (_, _), (a, b), ang = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
            if a < b:
                ang += 90
            L = max(5, int(0.06 * max(bw, bh))) | 1
            k = np.zeros((L, L), np.uint8)
            c = L // 2
            dx, dy = np.cos(np.radians(ang)) * c, np.sin(np.radians(ang)) * c
            cv2.line(k, (int(c - dx), int(c - dy)), (int(c + dx), int(c + dy)), 1, 1)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    # drop specks: keep components that are big relative to the largest one
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 2:
        big = st[1:, cv2.CC_STAT_AREA].max()
        ok = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= (0.08 if line else 0.15) * big]
        m = np.isin(lab, ok).astype(np.uint8)
    if not line:
        # fill small gaps inside blobs (not large ones: a chip's hole stays what the model said)
        inv = (1 - m).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(inv, 4)
        for i in range(1, n):
            x, y, w_, h_, a = st[i]
            touches = x == 0 or y == 0 or x + w_ >= m.shape[1] or y + h_ >= m.shape[0]
            if not touches and a < 0.02 * bw * bh:
                m[lab == i] = 1
    return m


def auto_outline_v2(rel: str, box, dtype: str = "") -> np.ndarray | None:
    """Outline of the defect in `box` (photo pixels) as a WORK-size mask, or None."""
    with _LOCK:
        img = _full_image(rel)
        H, W = img.shape[:2]
        x0, y0, x1, y1 = [float(v) for v in box]
        bw, bh = x1 - x0, y1 - y0
        pad = max(48.0, 0.6 * max(bw, bh))
        cx0, cy0 = int(max(0, x0 - pad)), int(max(0, y0 - pad))
        cx1, cy1 = int(min(W, x1 + pad)), int(min(H, y1 + pad))
        crop = img[cy0:cy1, cx0:cx1]
        # small crops are enlarged so the model sees fine detail (it works at 1024 px)
        z = min(4.0, 1024 / max(crop.shape[:2]))
        if z > 1.05:
            crop = cv2.resize(crop, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
        else:
            z = 1.0
        bc = [(x0 - cx0) * z, (y0 - cy0) * z, (x1 - cx0) * z, (y1 - cy0) * z]
        cands = _masks_on(crop, [], bc)
        line = any(k in dtype.lower() for k in LINE_WORDS)
        area = (bc[2] - bc[0]) * (bc[3] - bc[1])

        def score(mc):
            m, s = mc
            inside = int(m[int(bc[1]):int(bc[3]), int(bc[0]):int(bc[2])].sum())
            spill = (int(m.sum()) - inside) / max(1, inside)
            fill = inside / max(1.0, area)
            v = s - 0.6 * spill
            if line:                       # a scratch is long and thin, not a patch
                v += 0.05 * min(_elongation(m), 12) - (0.5 if fill > 0.55 else 0)
            return v if inside > max(8, 0.01 * area) else -9
        m, _ = max(cands, key=score)
        if score((m, 0)) <= -9 and max(score(c) for c in cands) <= -9:
            return None
        if "chip" not in dtype.lower():
            ins = _insert_circle(crop, bc)
            if ins is not None:
                m = (m & (1 - ins)).astype(np.uint8)
        m = _clean(m, bc, dtype)
        if m.sum() < 8:
            return None
        full = np.zeros((H, W), np.uint8)
        back = cv2.resize(m, (cx1 - cx0, cy1 - cy0), interpolation=cv2.INTER_NEAREST) \
            if z != 1.0 else m
        full[cy0:cy1, cx0:cx1] = back
    s = min(1.0, WORK / max(H, W))
    if s < 1.0:
        full = cv2.resize(full, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
        full = (full > 0).astype(np.uint8) if full.max() <= 1 else (full > 127).astype(np.uint8)
    return full


# ---------------------------------------------------------------------------
# saved masks
# ---------------------------------------------------------------------------
def _key(rel: str, target: str) -> str:
    return f"{file_hash(ROOT / rel)}_{target}.png"


def mask_path(rel: str, target: str):
    """target: 'panel' or 'd<index>' (defect index as on the Photos tab)."""
    return MASK_DIR / _key(rel, target)


def save(rel: str, target: str, mask: np.ndarray):
    MASK_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(mask_path(rel, target)), (mask > 0).astype(np.uint8) * 255)


def delete(rel: str, target: str):
    p = mask_path(rel, target)
    if p.exists():
        p.unlink()


def load(rel: str, target: str, shape=None) -> np.ndarray | None:
    """A saved mask (uint8 0/1), resized to `shape` (h, w) of the full photo if given."""
    p = mask_path(rel, target)
    if not p.exists():
        return None
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    if shape is not None and m.shape[:2] != tuple(shape[:2]):
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return (m > 127).astype(np.uint8)


def saved_targets(rel: str) -> list[str]:
    if not MASK_DIR.exists():
        return []
    pre = file_hash(ROOT / rel) + "_"
    return sorted(p.stem[len(pre):] for p in MASK_DIR.glob(pre + "*.png"))
