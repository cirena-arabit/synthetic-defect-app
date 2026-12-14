"""Local (free, offline) photo analysis on this computer's GPU - no API calls.

  clean / defect   from the photo's folder (Good Samples = clean, the others = defect),
                   or the Type column of photo_catalog.xlsx when it has been edited.
  panel            Florence-2 object detection finds the panel's box; OpenCV (GrabCut)
                   traces the panel inside it and fits its 4 corners.
  defects          Florence-2 object detection + phrase grounding give boxes; small boxes
                   on defect photos are taken as defects.
  defect type      SigLIP2 zero-shot: the defect crop is compared to a short description
                   of each defect type in the master catalog; the best match wins.
                   A Defect value typed in photo_catalog.xlsx overrides it.

Models are downloaded once (Hugging Face cache) and run on the GPU when there is one.
"""
from __future__ import annotations

import threading

import cv2
import numpy as np
from PIL import Image

from app.config import (LOCAL_CLASSIFIER, LOCAL_DETECTOR, LOCAL_DEVICE, LOCAL_DTYPE)

# Descriptions used for zero-shot defect typing (keys must match the master catalog)
TYPE_PROMPTS = {
    "Scratches": "a thin scratch line on a smooth plastic panel surface",
    "Dents": "a small dent or shallow round depression in a flat panel",
    "Chips": "a chipped corner or edge with a small piece of material broken off",
    "Deep Cut into Phenolic": "a deep gouge cut into a panel exposing the dark inner core",
    "Cracks": "a crack running through a hard panel",
    "Discoloration": "a discolored or stained patch on a panel surface",
    "Surface Bumps": "a small raised bump on a flat panel surface",
    "Burns": "a dark scorched burn mark on a panel surface",
    "Blemishes": "a small blemish, spot or surface flaw on a panel",
}
GROUNDING_TEXT = "scratch. chip. dent. crack. gouge. stain. burn mark. damage"

_lock = threading.Lock()
_models: dict = {}


def _torch():
    import torch
    return torch


def device() -> str:
    torch = _torch()
    if LOCAL_DEVICE != "auto":
        return LOCAL_DEVICE
    return "cuda" if torch.cuda.is_available() else "cpu"


def _dtype():
    torch = _torch()
    return torch.float16 if (LOCAL_DTYPE == "float16" and device() == "cuda") else torch.float32


def _detector():
    with _lock:
        if "det" not in _models:
            from transformers import AutoProcessor, Florence2ForConditionalGeneration
            proc = AutoProcessor.from_pretrained(LOCAL_DETECTOR)
            model = Florence2ForConditionalGeneration.from_pretrained(
                LOCAL_DETECTOR, dtype=_dtype()).to(device()).eval()
            _models["det"] = (proc, model)
        return _models["det"]


def _classifier():
    with _lock:
        if "cls" not in _models:
            from transformers import AutoModel, AutoProcessor
            proc = AutoProcessor.from_pretrained(LOCAL_CLASSIFIER)
            model = AutoModel.from_pretrained(LOCAL_CLASSIFIER, dtype=_dtype()).to(device()).eval()
            _models["cls"] = (proc, model)
        return _models["cls"]


def unload() -> None:
    """Free GPU memory (call before running the inpainting model)."""
    _models.clear()
    torch = _torch()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _florence(pil: Image.Image, task: str, text: str = "") -> dict:
    torch = _torch()
    proc, model = _detector()
    inp = proc(text=task + text, images=pil, return_tensors="pt").to(device(), _dtype())
    with torch.no_grad():
        ids = model.generate(**inp, max_new_tokens=256, num_beams=3)
    out = proc.batch_decode(ids, skip_special_tokens=False)[0]
    return proc.post_process_generation(out, task=task, image_size=pil.size)[task]


def detect_boxes(img_bgr: np.ndarray) -> list[list[int]]:
    """All boxes Florence-2 finds (object detection + damage phrase grounding)."""
    pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    boxes = list(_florence(pil, "<OD>")["bboxes"])
    boxes += list(_florence(pil, "<CAPTION_TO_PHRASE_GROUNDING>", GROUNDING_TEXT)["bboxes"])
    return [[round(v) for v in b] for b in boxes]


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def dedupe(boxes, thr=0.5):
    out = []
    for b in sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])):
        if all(_iou(b, o) < thr for o in out):
            out.append(b)
    return out


def classify_defect(img_bgr: np.ndarray, box) -> tuple[str, float]:
    """Zero-shot defect type for the crop around `box`. Returns (type, probability)."""
    torch = _torch()
    proc, model = _classifier()
    H, W = img_bgr.shape[:2]
    x0, y0, x1, y1 = box
    pad = int(0.4 * max(x1 - x0, y1 - y0)) + 16
    crop = img_bgr[max(0, y0 - pad):min(H, y1 + pad), max(0, x0 - pad):min(W, x1 + pad)]
    pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    names = list(TYPE_PROMPTS)
    inp = proc(text=[TYPE_PROMPTS[n] for n in names], images=pil, padding="max_length",
               max_length=64, return_tensors="pt").to(device())
    if "pixel_values" in inp:
        inp["pixel_values"] = inp["pixel_values"].to(_dtype())
    with torch.no_grad():
        logits = model(**inp).logits_per_image[0].float()
    p = torch.softmax(logits, 0).cpu().numpy()
    i = int(p.argmax())
    return names[i], float(p[i])


# ---------------------------------------------------------------------------
# Panel corners
# ---------------------------------------------------------------------------
def _order(pts: np.ndarray) -> list[list[int]]:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = pts.astype(np.float32)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return [pts[np.argmin(s)].round().astype(int).tolist(),
            pts[np.argmin(d)].round().astype(int).tolist(),
            pts[np.argmax(s)].round().astype(int).tolist(),
            pts[np.argmax(d)].round().astype(int).tolist()]


def panel_quad(img_bgr: np.ndarray, box) -> list[list[int]]:
    """Trace the panel inside its detected box (GrabCut) and fit 4 corners.
    Falls back to the box itself."""
    H, W = img_bgr.shape[:2]
    s = min(1.0, 800 / max(H, W))
    small = cv2.resize(img_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    x0, y0, x1, y1 = [int(v * s) for v in box]
    fallback = [[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]]
    if x1 - x0 < 20 or y1 - y0 < 20:
        return fallback
    mask = np.zeros(small.shape[:2], np.uint8)
    rect = (max(1, x0), max(1, y0), min(small.shape[1] - 2, x1) - max(1, x0),
            min(small.shape[0] - 2, y1) - max(1, y0))
    try:
        cv2.grabCut(small, mask, rect, np.zeros((1, 65)), np.zeros((1, 65)), 4,
                    cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return fallback
    fg = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return fallback
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.5 * (x1 - x0) * (y1 - y0):
        return fallback       # GrabCut lost the panel
    hull = cv2.convexHull(c)
    approx = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
    pts = approx.reshape(-1, 2) if len(approx) == 4 else cv2.boxPoints(cv2.minAreaRect(hull))
    pts = np.clip(pts / s, [0, 0], [W - 1, H - 1])
    return _order(pts)
