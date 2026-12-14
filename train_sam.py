r"""
train_sam.py - teach the outline model (SAM 2.1 small) your defects. Free, local, on the GPU.

Learns from the defect outlines saved in the app (assets/masks):
  - outlines a person saved by hand              (weight 1.0, the real ground truth)
  - automatic outlines reviewed as "ok"          (weight 0.5; leave out with --people-only)
  Outlines marked "fix" / "check", and removed defects, are never used.

Only SAM's mask decoder (the part that turns a click/box into an outline, ~4M of 38M weights)
is trained; the image encoder stays frozen. That fits a 4 GB GPU and suits a small data set.

Some photos with hand-saved outlines are held out as a test set. The new decoder is saved only
if it outlines the held-out defects better than the original model:
  assets/sam_finetuned/mask_decoder.pt   (used by the app when SAM_FINETUNED is on in config)
  assets/sam_finetuned/report.json       (scores before/after)

  .venv\Scripts\python train_sam.py                 # ~10-20 min on mains power
  .venv\Scripts\python train_sam.py --epochs 40 --augs 4
  .venv\Scripts\python train_sam.py --dry-run       # list the training data only

Retrain whenever you've hand-corrected more outlines: more good examples = better outlines.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np

from app import analyze, segment
from app.config import ASSETS, ROOT
from app.imaging import load_upright

OUT_DIR = ASSETS / "sam_finetuned"

import warnings  # noqa: E402

warnings.filterwarnings("ignore")
import transformers  # noqa: E402

transformers.logging.set_verbosity_error()
transformers.logging.disable_progress_bar()


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def collect(people_only: bool) -> list[dict]:
    items = []
    for rel, entry in analyze.load_corrections().items():
        for idx, d in entry.get("defects", {}).items():
            if not d.get("mask") or d.get("removed"):
                continue
            verdict = (d.get("outline_review") or {}).get("verdict")
            if d.get("mask_auto"):
                if people_only or verdict != "ok":
                    continue
                weight, source = 0.5, "auto-ok"
            else:
                weight, source = 1.0, "person"
            if not segment.mask_path(rel, f"d{idx}").exists() or not (ROOT / rel).exists():
                continue
            items.append({"rel": rel, "target": f"d{idx}", "type": d.get("type") or "",
                          "weight": weight, "source": source})
    return items


def split(items: list[dict], frac: float, seed: int):
    """Hold out whole photos (not single defects) that have hand-saved outlines."""
    photos = sorted({it["rel"] for it in items if it["source"] == "person"})
    rng = random.Random(seed)
    rng.shuffle(photos)
    val_photos = set(photos[:max(1, round(len(photos) * frac))])
    train = [it for it in items if it["rel"] not in val_photos]
    val = [it for it in items if it["rel"] in val_photos and it["source"] == "person"]
    return train, val


def load_region(it: dict) -> bool:
    """Full-res image region around the defect + its mask, kept in memory."""
    img = load_upright(ROOT / it["rel"])
    m = segment.load(it["rel"], it["target"], shape=img.shape)
    if m is None or m.sum() < 8:
        return False
    ys, xs = np.nonzero(m)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    side = max(x1 - x0, y1 - y0)
    pad = int(max(96, 1.2 * side))
    H, W = m.shape
    rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
    rx1, ry1 = min(W, x1 + pad), min(H, y1 + pad)
    it["img"] = img[ry0:ry1, rx0:rx1].copy()
    it["mask"] = m[ry0:ry1, rx0:rx1].copy()
    it["box"] = [x0 - rx0, y0 - ry0, x1 - rx0, y1 - ry0]
    return True


def make_crop(it: dict, rng: random.Random | None):
    """A crop like the app's zoomed outlining (segment.auto_outline_v2) makes; random when rng."""
    img, m = it["img"], it["mask"]
    x0, y0, x1, y1 = it["box"]
    bw, bh = x1 - x0, y1 - y0
    f = rng.uniform(0.35, 0.95) if rng else 0.6
    pad = max(48.0, f * max(bw, bh))
    sx = rng.uniform(-0.3, 0.3) * pad if rng else 0   # off-center a little
    sy = rng.uniform(-0.3, 0.3) * pad if rng else 0
    H, W = m.shape
    cx0, cy0 = int(max(0, x0 - pad + sx)), int(max(0, y0 - pad + sy))
    cx1, cy1 = int(min(W, x1 + pad + sx)), int(min(H, y1 + pad + sy))
    cx0, cy0 = min(cx0, x0), min(cy0, y0)     # the defect always stays fully inside
    cx1, cy1 = max(cx1, x1), max(cy1, y1)
    crop, mc = img[cy0:cy1, cx0:cx1], m[cy0:cy1, cx0:cx1]
    if rng:
        if rng.random() < 0.5:
            crop, mc = crop[:, ::-1], mc[:, ::-1]
        if rng.random() < 0.5:
            crop, mc = crop[::-1], mc[::-1]
        k = rng.randrange(4)
        crop, mc = np.rot90(crop, k), np.rot90(mc, k)
        a, b = rng.uniform(0.85, 1.15), rng.uniform(-15, 15)   # contrast / brightness
        crop = np.clip(crop.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    crop, mc = np.ascontiguousarray(crop), np.ascontiguousarray(mc)
    z = min(4.0, 1024 / max(crop.shape[:2]))
    if z > 1.05:
        crop = cv2.resize(crop, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
        mc = cv2.resize(mc, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST)
    return crop, mc


def mask_box(mc: np.ndarray) -> list[float]:
    ys, xs = np.nonzero(mc)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
class Sam:
    def __init__(self):
        import torch
        from transformers import Sam2Model, Sam2Processor
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.proc = Sam2Processor.from_pretrained(segment.MODEL_ID)
        self.model = Sam2Model.from_pretrained(segment.MODEL_ID).to(self.dev).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        for p in self.model.mask_decoder.parameters():
            p.requires_grad_(True)

    def embed(self, crop_bgr: np.ndarray):
        from PIL import Image
        pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        pv = self.proc(images=pil, return_tensors="pt")["pixel_values"].to(self.dev)
        with self.torch.no_grad():
            emb = self.model.get_image_embeddings(pv)
        return [e.half().cpu() for e in emb]          # kept in RAM, half size

    def run(self, emb, h, w, box=None, points=None):
        """Logits (3, h, w) and the model's own quality scores (3,)."""
        t = self.torch
        sx, sy = 1024 / w, 1024 / h                   # the processor squashes to 1024x1024
        kw = {}
        if box is not None:
            kw["input_boxes"] = t.tensor([[[box[0] * sx, box[1] * sy, box[2] * sx,
                                            box[3] * sy]]], device=self.dev)
        if points:
            kw["input_points"] = t.tensor([[[[x * sx, y * sy] for x, y, _ in points]]],
                                          device=self.dev)
            kw["input_labels"] = t.tensor([[[l for _, _, l in points]]], device=self.dev)
        out = self.model(image_embeddings=[e.to(self.dev).float() for e in emb],
                         multimask_output=True, **kw)
        logits = t.nn.functional.interpolate(out.pred_masks[0], size=(h, w), mode="bilinear",
                                             align_corners=False)[0]
        return logits, out.iou_scores[0, 0]


def loss_fn(torch, logits, scores, gt):
    """SAM-style: focal x20 + dice on the best of the 3 candidates, + score regression."""
    F = torch.nn.functional
    g = gt.expand_as(logits)
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, g, reduction="none")
    pt = p * g + (1 - p) * (1 - g)
    focal = (ce * (1 - pt) ** 2 * (0.25 * g + 0.75 * (1 - g))).mean(dim=(1, 2))
    inter = (p * g).sum(dim=(1, 2))
    dice = 1 - (2 * inter + 1) / (p.sum(dim=(1, 2)) + g.sum(dim=(1, 2)) + 1)
    per = 20 * focal + dice
    with torch.no_grad():
        hard = (logits > 0).float()
        i = (hard * g).sum(dim=(1, 2))
        u = ((hard + g) > 0).float().sum(dim=(1, 2)).clamp(min=1)
        iou = i / u
    return per.min() + F.mse_loss(scores, iou)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


def evaluate(sam: Sam, val_cache) -> dict:
    """Box prompt = the defect's box, the app's way: keep the candidate the model scores best."""
    t = sam.torch
    picked, best = [], []
    with t.no_grad():
        for emb, mc, box in val_cache:
            h, w = mc.shape
            logits, sc = sam.run(emb, h, w, box=box)
            masks = (logits > 0).cpu().numpy()
            ious = [iou(m, mc > 0) for m in masks]
            picked.append(ious[int(sc.argmax())])
            best.append(max(ious))
    return {"iou": round(float(np.mean(picked)), 4), "iou_best_candidate":
            round(float(np.mean(best)), 4), "per_defect": [round(v, 3) for v in picked]}


def random_prompt(mc: np.ndarray, rng: random.Random):
    """Mostly a slightly-off box (as drawn or detected), sometimes 1-3 clicks."""
    x0, y0, x1, y1 = mask_box(mc)
    bw, bh = x1 - x0, y1 - y0
    if rng.random() < 0.7:
        j = lambda s: rng.uniform(-0.1, 0.1) * s   # noqa: E731
        h, w = mc.shape
        return [max(0, x0 + j(bw)), max(0, y0 + j(bh)), min(w, x1 + j(bw)), min(h, y1 + j(bh))], None
    dist = cv2.distanceTransform(mc.astype(np.uint8), cv2.DIST_L2, 3)
    ys, xs = np.nonzero(dist >= 0.5 * dist.max())
    pts = []
    for _ in range(rng.randint(1, 3)):
        k = rng.randrange(len(xs))
        pts.append((float(xs[k]), float(ys[k]), 1))
    return None, pts


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--augs", type=int, default=3, help="varied crops per defect (RAM ~8 MB each)")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--val", type=float, default=0.25, help="share of photos held out for testing")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--people-only", action="store_true", help="skip the reviewed automatic outlines")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    items = collect(a.people_only)
    train, val = split(items, a.val, a.seed)
    src = lambda xs: {s: sum(i["source"] == s for i in xs) for s in ("person", "auto-ok")}  # noqa: E731
    print(f"outlines: {len(items)} usable  |  train {len(train)} {src(train)}  |  test {len(val)} (hand-saved)")
    if a.dry_run:
        for it in items:
            print(f"  {'TEST ' if it in val else 'train'} {it['source']:8} {it['type']:24} {it['rel']} {it['target']}")
        return
    if len(val) < 3 or len(train) < 10:
        raise SystemExit("Too few outlines to train and test. Hand-correct more outlines first.")

    t0 = time.time()
    rng = random.Random(a.seed)
    import torch
    torch.manual_seed(a.seed)
    sam = Sam()
    print(f"device: {sam.dev}")

    print("Preparing crops (the slow part: the frozen image encoder runs once per crop)...")
    train_cache, val_cache = [], []
    for n, it in enumerate(train + val, 1):
        if not load_region(it):
            continue
        if it in val:
            crop, mc = make_crop(it, None)                    # the app's own crop, no tricks
            val_cache.append((sam.embed(crop), mc, mask_box(mc)))
        else:
            for _ in range(a.augs):
                crop, mc = make_crop(it, rng)
                train_cache.append((sam.embed(crop), mc, it["weight"]))
        del it["img"], it["mask"]
        print(f"\r  {n}/{len(train) + len(val)}", end="", flush=True)
    print(f"\n  {len(train_cache)} training crops, {len(val_cache)} test defects "
          f"({time.time() - t0:.0f}s)")

    base = evaluate(sam, val_cache)
    print(f"original model on the test defects: IoU {base['iou']:.3f} "
          f"(best of its 3 candidates: {base['iou_best_candidate']:.3f})")

    opt = torch.optim.AdamW(sam.model.mask_decoder.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    best_score, best_state, best_epoch, history = base["iou"], None, 0, []
    ACC = 4
    for ep in range(1, a.epochs + 1):
        sam.model.mask_decoder.train()
        rng.shuffle(train_cache)
        total = 0.0
        opt.zero_grad()
        for k, (emb, mc, wgt) in enumerate(train_cache, 1):
            box, pts = random_prompt(mc, rng)
            h, w = mc.shape
            logits, sc = sam.run(emb, h, w, box=box, points=pts)
            gt = torch.from_numpy(mc.astype(np.float32)).to(sam.dev)[None]
            loss = loss_fn(torch, logits, sc, gt) * wgt
            (loss / ACC).backward()
            total += loss.item()
            if k % ACC == 0 or k == len(train_cache):
                torch.nn.utils.clip_grad_norm_(sam.model.mask_decoder.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
        sched.step()
        sam.model.mask_decoder.eval()
        ev = evaluate(sam, val_cache)
        history.append({"epoch": ep, "loss": round(total / len(train_cache), 4), **ev})
        mark = ""
        if ev["iou"] > best_score:
            best_score, best_epoch = ev["iou"], ep
            best_state = copy.deepcopy(sam.model.mask_decoder.state_dict())
            mark = "  <- best so far"
        print(f"epoch {ep:2}/{a.epochs}  loss {total / len(train_cache):.4f}  test IoU {ev['iou']:.3f}{mark}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "date": time.strftime("%Y-%m-%d %H:%M"), "model": segment.MODEL_ID,
        "train_outlines": len(train), "train_sources": src(train), "test_defects": len(val),
        "test_photos": sorted({it["rel"] for it in val}),
        "original": base, "best_epoch": best_epoch, "best_iou": best_score,
        "settings": vars(a), "history": history, "minutes": round((time.time() - t0) / 60, 1),
    }
    if best_state is None:
        report["saved"] = False
        print(f"\nNo improvement over the original model (IoU {base['iou']:.3f}); nothing saved. "
              "The app keeps using the original.")
    else:
        torch.save({k: v.cpu() for k, v in best_state.items()}, OUT_DIR / "mask_decoder.pt")
        report["saved"] = True
        print(f"\nTest IoU {base['iou']:.3f} -> {best_score:.3f} (epoch {best_epoch}). "
              f"Saved {OUT_DIR / 'mask_decoder.pt'}. Restart the app to use it.")
    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
