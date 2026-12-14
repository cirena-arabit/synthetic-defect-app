"""
probe.py - repeat the Playground test through the API and try a few variations.

Variants
  A  Exactly what worked in the Playground: [defect, clean] + markup circling the
     defect on the defect image, the same prompt, 1024x1024.
  B  Same inputs, but a scenario-style prompt that says WHERE to put the defect
     (Excel placement zone) and asks the model to match the target surface.
  C  Clean image FIRST with the markup drawn on the TARGET zone of the clean panel,
     plus a close crop of the defect as image 2. This is how the app would control
     placement automatically.

B and C are post-processed: the result is pasted back onto the original clean photo
only inside the target zone, so the rest of the panel stays exactly as photographed.

Usage
  .venv\\Scripts\\python probe.py --dry-run          # build inputs only, no API calls
  .venv\\Scripts\\python probe.py --variants A B C   # call the API
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parent
MODEL = "gpt-image-2.6-sunburst"

# ---------------------------------------------------------------------------
# Test inputs (hand-entered for this probe; the app will read these from
# defects.csv / assets.json instead)
# ---------------------------------------------------------------------------
DEFECT_IMG = ROOT / "Bad Samples" / "IMG_4856.jpg"
CLEAN_IMG = ROOT / "Good Samples" / "IMG_4872.jpg"

# Boxes are (left, top, right, bottom) in pixels of the upright (EXIF-rotated) photo.
DEFECT_BOX = (300, 1880, 960, 2080)     # the gouge on IMG_4856
PANEL_BOX = (127, 540, 2214, 2420)      # the white panel on IMG_4872 (right edge runs off-frame)

# Scenario used for B and C - a Front Face scratch row from the workbook.
SCENARIO = {
    "scenario_id": "MAT-005 (probe)",
    "defect_type": "Scratches",
    "appearance": "Curved / irregular scratch",
    "face": "Front Face",
    "zone": "Middle",
    "size": "Medium / deep",
    "visibility": "Visible at 18 inches",
}

PLAYGROUND_PROMPT = (
    "With the selected area place those defects onto the other image and do not modify "
    "anything else except for taking the selected defects and placing it onto the other image"
)

MAX_SIDE = 2048          # downscale uploads to this long side (keeps requests small)
MARK_COLOR = (255, 0, 0, 255)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_api_key() -> None:
    """Make sure OPENAI_API_KEY is available without ever printing it.

    VS Code / terminals opened before the variable was created don't see it, so on
    Windows fall back to the saved user-level variable.
    """
    if os.environ.get("OPENAI_API_KEY"):
        return
    if sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                value, _ = winreg.QueryValueEx(k, "OPENAI_API_KEY")
                if value:
                    os.environ["OPENAI_API_KEY"] = value
                    return
        except OSError:
            pass
    sys.exit("OPENAI_API_KEY is not set. Set it as an environment variable and retry.")


def load_upright(path: Path) -> Image.Image:
    """Open a photo, apply the phone's rotation flag, drop all metadata (incl. GPS)."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return Image.frombytes("RGB", im.size, im.tobytes())  # fresh image, no EXIF


def scale_to(im: Image.Image, max_side: int) -> tuple[Image.Image, float]:
    s = min(1.0, max_side / max(im.size))
    if s < 1.0:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    return im, s


def scale_box(box, s):
    return tuple(round(v * s) for v in box)


def jpeg_data_url(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def png_data_url(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def ellipse_markup(size, box, pad=0.25, width=None) -> Image.Image:
    """Transparent PNG, same size as the image, with a red ellipse around `box`."""
    l, t, r, b = box
    pw, ph = (r - l) * pad, (b - t) * pad
    mark = Image.new("RGBA", size, (0, 0, 0, 0))
    w = width or max(6, round(max(size) / 250))
    ImageDraw.Draw(mark).ellipse((l - pw, t - ph, r + pw, b + ph), outline=MARK_COLOR, width=w)
    return mark


def zone_box(panel, zone: str, frac=0.34):
    """3x3 grid zone on the panel -> target box (centered in the zone cell)."""
    names = [["Top Left", "Middle Top", "Top Right"],
             ["Middle Left", "Middle", "Middle Right"],
             ["Bottom Left", "Middle Bottom", "Bottom Right"]]
    pos = {n: (r, c) for r, row in enumerate(names) for c, n in enumerate(row)}
    if zone not in pos:
        raise ValueError(f"Unknown zone {zone!r}")
    r, c = pos[zone]
    l, t, rr, b = panel
    cw, ch = (rr - l) / 3, (b - t) / 3
    cx, cy = l + cw * (c + 0.5), t + ch * (r + 0.5)
    w, h = cw * frac * 2, ch * frac * 1.2
    return (round(cx - w / 2), round(cy - h / 2), round(cx + w / 2), round(cy + h / 2))


def crop_to_aspect(im: Image.Image, aspect: float, keep_box=None):
    """Crop to width/height == aspect, keeping keep_box inside. Returns (img, offset)."""
    W, H = im.size
    if abs(W / H - aspect) < 1e-3:
        return im, (0, 0)
    if W / H > aspect:                      # too wide -> trim width
        nw, nh = round(H * aspect), H
    else:                                   # too tall -> trim height
        nw, nh = W, round(W / aspect)
    cx = (keep_box[0] + keep_box[2]) / 2 if keep_box else W / 2
    cy = (keep_box[1] + keep_box[3]) / 2 if keep_box else H / 2
    x0 = int(min(max(cx - nw / 2, 0), W - nw))
    y0 = int(min(max(cy - nh / 2, 0), H - nh))
    return im.crop((x0, y0, x0 + nw, y0 + nh)), (x0, y0)


def paste_back(clean: Image.Image, generated: Image.Image, box, feather=0.15):
    """Keep `clean` everywhere except a feathered `box`, taken from `generated`."""
    gen = generated.resize(clean.size, Image.LANCZOS)
    l, t, r, b = box
    mask = Image.new("L", clean.size, 0)
    ImageDraw.Draw(mask).rectangle(box, fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(max(2, round(min(r - l, b - t) * feather))))
    out = Image.composite(gen, clean, mask)
    # How much did the model change OUTSIDE the target box? (lower is better)
    a = np.asarray(clean, dtype=np.int16)
    g = np.asarray(gen, dtype=np.int16)
    outside = np.ones(a.shape[:2], bool)
    outside[t:b, l:r] = False
    inside_diff = float(np.abs(a[t:b, l:r] - g[t:b, l:r]).mean())
    outside_diff = float(np.abs(a[outside] - g[outside]).mean())
    return out, {"mean_change_inside_box": round(inside_diff, 2),
                 "mean_change_outside_box": round(outside_diff, 2)}


def overlay(im: Image.Image, mark: Image.Image) -> Image.Image:
    return Image.alpha_composite(im.convert("RGBA"), mark).convert("RGB")


def scenario_prompt(s: dict, layout: str) -> str:
    place = (f"Place it on the {s['face'].lower()} of the panel, in the {s['zone'].lower()} "
             f"zone" if layout == "B" else "Place it inside the area circled in red on image 1")
    target, ref = ("image 2", "image 1") if layout == "B" else ("image 1", "image 2")
    return (
        f"Image {target[-1]} is a defect-free toilet partition panel. "
        f"{ref.capitalize()} shows a real manufacturing defect ({s['defect_type'].lower()})"
        f"{' (circled in red)' if layout == 'B' else ''}. "
        f"Recreate that defect on {target}. {place}. "
        f"Defect: {s['appearance'].lower()}, {s['size'].lower()}, {s['visibility'].lower()}. "
        f"Adapt the defect to {target}'s surface color, texture and lighting so it looks "
        f"physically real, as if photographed in the same shot. "
        f"Keep {target}'s framing, camera angle, panel, background and colors exactly the same; "
        f"change nothing outside the defect area. Do not draw any red marks, circles or outlines."
    )


# ---------------------------------------------------------------------------
# Variants
# ---------------------------------------------------------------------------
@dataclass
class Job:
    name: str
    prompt: str
    images: list          # PIL images, in order
    markup: Image.Image   # same size as images[0]
    size: str
    target_box: tuple | None = None   # box on the clean image for paste-back
    clean_for_paste: Image.Image | None = None


def build_jobs(quality: str) -> list[Job]:
    defect_full = load_upright(DEFECT_IMG)
    clean_full = load_upright(CLEAN_IMG)

    defect, sd = scale_to(defect_full, MAX_SIDE)
    clean, sc = scale_to(clean_full, MAX_SIDE)
    dbox = scale_box(DEFECT_BOX, sd)
    pbox = scale_box(PANEL_BOX, sc)

    jobs = []

    # A - replicate the Playground call
    jobs.append(Job("A_playground", PLAYGROUND_PROMPT, [defect, clean],
                    ellipse_markup(defect.size, dbox), "1024x1024"))

    # Portrait output for B/C; crop the clean photo to the same 2:3 shape so the
    # result maps back onto it 1:1.
    clean_23, off = crop_to_aspect(clean, 1024 / 1536, keep_box=pbox)
    pbox_23 = (pbox[0] - off[0], pbox[1] - off[1],
               min(pbox[2] - off[0], clean_23.width), pbox[3] - off[1])
    tbox = zone_box(pbox_23, SCENARIO["zone"])

    # B - same layout as A, but scenario prompt with the zone in words
    jobs.append(Job("B_zone_in_prompt", scenario_prompt(SCENARIO, "B"), [defect, clean_23],
                    ellipse_markup(defect.size, dbox), "1024x1536",
                    target_box=tbox, clean_for_paste=clean_23))

    # C - clean first, markup on the TARGET zone, defect crop second
    l, t, r, b = dbox
    pad_x, pad_y = (r - l) // 3, (b - t)
    crop = defect.crop((max(0, l - pad_x), max(0, t - pad_y),
                        min(defect.width, r + pad_x), min(defect.height, b + pad_y)))
    jobs.append(Job("C_target_marked", scenario_prompt(SCENARIO, "C"), [clean_23, crop],
                    ellipse_markup(clean_23.size, tbox, pad=0.08), "1024x1536",
                    target_box=tbox, clean_for_paste=clean_23))
    return jobs


def request_body(job: Job, quality: str) -> dict:
    return {
        "model": MODEL,
        "prompt": job.prompt,
        "images": [{"image_url": jpeg_data_url(im)} for im in job.images],
        "markup": {"image_url": png_data_url(job.markup)},
        "n": 1,
        "output_format": "jpeg",
        "size": job.size,
        "quality": quality,
        "complexity": "low",
        "background": "opaque",
        "moderation": "auto",
    }


def run(args):
    out_dir = ROOT / "output" / "probe" / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [j for j in build_jobs(args.quality) if j.name[0] in args.variants]

    client = None
    if not args.dry_run:
        load_api_key()
        from openai import OpenAI
        from openai.types import ImagesResponse
        client = OpenAI()

    summary = []
    for job in jobs:
        d = out_dir / job.name
        d.mkdir()
        for i, im in enumerate(job.images, 1):
            im.save(d / f"input{i}.jpg", quality=90)
        overlay(job.images[0], job.markup).save(d / "input1_with_markup.jpg", quality=90)
        meta = {"variant": job.name, "model": MODEL, "size": job.size,
                "quality": args.quality, "prompt": job.prompt,
                "target_box": job.target_box, "scenario": SCENARIO}
        print(f"\n[{job.name}] {'(dry run)' if args.dry_run else 'calling API...'}")
        print("  prompt:", job.prompt[:160] + ("..." if len(job.prompt) > 160 else ""))

        if client is not None:
            t0 = time.time()
            try:
                resp = client.post("/images/edits", cast_to=ImagesResponse,
                                   body=request_body(job, args.quality))
            except Exception as e:  # report and continue with the next variant
                msg = getattr(e, "message", None) or str(e)
                print(f"  ERROR: {type(e).__name__}: {msg[:500]}")
                meta["error"] = f"{type(e).__name__}: {msg[:2000]}"
                (d / "meta.json").write_text(json.dumps(meta, indent=2))
                summary.append(meta)
                continue
            meta["seconds"] = round(time.time() - t0, 1)
            usage = getattr(resp, "usage", None)
            meta["usage"] = usage.model_dump() if hasattr(usage, "model_dump") else usage
            raw = Image.open(io.BytesIO(base64.b64decode(resp.data[0].b64_json))).convert("RGB")
            raw.save(d / "output_raw.jpg", quality=95)
            meta["output_size"] = raw.size
            print(f"  done in {meta['seconds']}s, output {raw.size}")

            if job.target_box and job.clean_for_paste is not None:
                final, stats = paste_back(job.clean_for_paste, raw, job.target_box)
                final.save(d / "output_pasted_back.jpg", quality=95)
                meta["paste_back"] = stats
                print(f"  paste-back stats: {stats}")

        (d / "meta.json").write_text(json.dumps(meta, indent=2))
        summary.append(meta)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nResults: {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--variants", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    p.add_argument("--quality", default="low", choices=["low", "medium", "high"])
    p.add_argument("--dry-run", action="store_true", help="build and save inputs, no API calls")
    run(p.parse_args())
