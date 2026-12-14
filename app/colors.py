"""Bobrick Compact Grade Laminate (CGL) standard colors, from bobrick-cgl-colors-guide.pdf.

These are the same 24 colors the master defect plan uses (color code + name per scenario),
so a photo named with one of them can serve that color's scenarios. Each color has a pattern
family (what the surface texture looks like) and a swatch cut from the guide, used to suggest
the nearest color for a photo. Suggestions are rough (camera light changes colors); a person
confirms them on the Photos tab.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from app.config import ASSETS, ROOT

GUIDE = ROOT / "bobrick-cgl-colors-guide (1).pdf"
SWATCH_DIR = ASSETS / "colors"

# name, code, family, swatch box on page 1 rendered at scale 4 (x, y, w, h)
COLORS = [
    ("Dove Grey with Dove Grey Core", "D92-SC-60SC", "solid", (144, 567, 324, 143)),
    ("Satin Stainless with Dove Grey Core", "4830-SC-60SC", "brushed", (511, 567, 324, 143)),
    ("Satin Stainless with Black Core", "4830-60", "brushed", (878, 567, 325, 143)),
    ("White", "949-58", "solid", (1245, 567, 325, 143)),
    ("Grey Grit", "P-886-CA", "speckle", (1612, 567, 325, 143)),
    ("Pewter Mesh", "4878-60", "weave", (1980, 567, 324, 143)),
    ("Citadel Warp", "5882-58", "weave", (144, 887, 324, 143)),
    ("Navy Grafix", "7018-58", "speckle", (511, 887, 325, 143)),
    ("Graphite Grafix", "515-58", "speckle", (878, 887, 325, 143)),
    ("Black Stone", "P-500-CA", "speckle", (1245, 887, 325, 143)),
    ("Black", "909-58", "solid", (1613, 887, 324, 143)),
    ("Ice White", "410-SEI", "solid", (144, 1334, 324, 143)),
    ("Sand", "414-SEI", "solid", (511, 1334, 325, 143)),
    ("Light Grey", "478-SEI", "solid", (878, 1334, 325, 143)),
    ("Pearl Grey", "475-SEI", "solid", (1245, 1334, 325, 143)),
    ("Brushed Aluminum", "0328-FH", "brushed", (1612, 1334, 325, 143)),
    ("Charcoal", "0077-FH", "solid", (1980, 1334, 324, 143)),
    ("Silvretta", "0229-FH", "wood grain", (144, 1607, 324, 143)),
    ("Cello", "0811-FH", "wood grain", (511, 1607, 325, 143)),
    ("Designer White with White Core", "D354-SC-60SC", "solid", (144, 2163, 324, 143)),
    ("Pressed Linen", "4991-SC-60SC", "weave", (511, 2163, 325, 143)),
    ("High Line", "7970-SC-60SC", "wood grain", (878, 2163, 325, 143)),
    ("Phantom Ecru", "8212-SC-60SC", "wood grain", (1245, 2163, 325, 143)),
    ("Field Elm", "7999-SC-60SC", "wood grain", (1612, 2163, 325, 143)),
]
NAMES = [c[0] for c in COLORS]
CODE = {c[0]: c[1] for c in COLORS}
FAMILY = {c[0]: c[2] for c in COLORS}

# which guide families a measured surface texture can be
_COMPATIBLE = {
    "grain": ("wood grain", "brushed"),
    "weave": ("weave",),
    "speckle": ("speckle", "solid"),     # a fine speckle can read as a plain matte color
    "smooth": ("solid", "speckle", "brushed"),
}


def slug(name: str) -> str:
    return "".join(ch if ch.isalnum() else "-" for ch in name.lower()).strip("-")


def swatches() -> dict:
    """{name: Lab median of the swatch}; cuts the swatch images from the guide once."""
    meta = SWATCH_DIR / "swatches.json"
    if meta.exists():
        return json.loads(meta.read_text(encoding="utf-8"))
    import pypdfium2 as pdfium
    page = pdfium.PdfDocument(str(GUIDE))[0].render(scale=4).to_numpy()[..., :3]   # pdfium gives BGR(x)
    SWATCH_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, _, _, (x, y, w, h) in COLORS:
        sw = np.ascontiguousarray(page[y + 6:y + h - 6, x + 6:x + w - 6])
        cv2.imwrite(str(SWATCH_DIR / f"{slug(name)}.jpg"), sw)
        lab = cv2.cvtColor(sw, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        out[name] = [float(v) for v in np.median(lab, axis=0)]
    meta.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def texture_kind(ft: dict) -> str:
    if ft["grain"] >= 0.5:
        return "grain"
    if ft["pattern"] >= 0.3 or (ft["texture"] >= 15 and ft["L"] >= 120):
        return "weave"
    if ft["texture"] >= 15:
        return "speckle"
    return "smooth"


def rank(ft: dict | None) -> list[tuple[str, float]]:
    """Guide colors from most to least likely for a photo's surface measurements.
    Brightness counts less than hue: exposure changes it much more."""
    if not ft:
        return []
    sw = swatches()
    ok = _COMPATIBLE[texture_kind(ft)]
    out = []
    for name, (L, a, b) in sw.items():
        d = ((ft["L"] - L) * 0.5) ** 2 + ((ft["a"] - a) * 2.0) ** 2 + ((ft["b"] - b) * 2.0) ** 2
        d = d ** 0.5 + (0 if FAMILY[name] in ok else 40)
        out.append((name, d))
    return sorted(out, key=lambda t: t[1])
