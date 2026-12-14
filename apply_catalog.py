"""
apply_catalog.py - read photo_catalog.xlsx and copy the tagged photos into assets/
with standard names. Originals are never modified.

  defect rows -> assets/defects/DEF-001-001.jpg ...   + assets/defects/defects.csv
  base rows   -> assets/base/BASE_949-58_FRONT_001.jpg + assets/base/base.csv

Copies are rotated upright and stripped of metadata (incl. GPS).

Names are stable: a photo keeps its name on every run (remembered in
assets/catalog_map.csv). It only gets a new name if you change its defect / color /
face, and new photos get the next free number.

Usage
  .venv\\Scripts\\python apply_catalog.py --dry-run    # check entries, show what would happen
  .venv\\Scripts\\python apply_catalog.py
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook
from PIL import Image, ImageOps

from app import workbook as ref
from app.config import (ASSETS, BASE_CSV, BASE_DIR, CATALOG, DEFECT_DIR, DEFECTS_CSV,
                        ROOT)

MAP_CSV = ASSETS / "catalog_map.csv"
DEFECT_FIELDS = ["file", "defect_id", "defect_name", "appearance", "face", "color_code",
                 "color_name", "notes", "source_folder", "original_name", "defect_box"]
BASE_FIELDS = ["file", "color_code", "color_name", "face", "notes", "source_folder",
               "original_name", "panel_box"]
# Columns filled in later by other tools; preserved when the CSVs are regenerated.
PRESERVE = {"defect_box", "panel_box"}


def face_tag(face: str) -> str:
    return "FRONT" if face == "Front Face" else "EDGE"


def read_catalog():
    if not CATALOG.exists():
        sys.exit(f"{CATALOG.name} not found - run build_catalog.py first.")
    wb = load_workbook(CATALOG, read_only=True, data_only=True)
    rows = wb["Photos"].iter_rows(values_only=True)
    header = list(next(rows))
    out = []
    for excel_row, r in enumerate(rows, start=2):
        rec = {h: ("" if v is None else str(v).strip()) for h, v in zip(header, r)}
        if rec.get("Folder") and rec.get("Original file"):
            rec["_row"] = excel_row
            out.append(rec)
    wb.close()
    return out


def validate(rows):
    defects = {d.id: d for d in ref.defects()}
    colors = {c.code: c for c in ref.colors()}
    apps = {(a.defect_name, a.name) for a in ref.appearances()}
    faces = set(ref.FACES)

    errors, items = [], []
    counts = Counter()
    for rec in rows:
        row, t = rec["_row"], rec.get("Type", "").lower()
        src = ROOT / rec["Folder"] / rec["Original file"]
        if not t:
            counts["not filled in"] += 1
            continue
        if t == "skip":
            counts["skip"] += 1
            continue
        if t not in ("defect", "base"):
            errors.append(f"row {row}: Type {rec['Type']!r} must be defect, base or skip")
            continue
        if not src.exists():
            errors.append(f"row {row}: original file missing: {rec['Folder']}/{rec['Original file']}")
            continue

        color_code = rec.get("Color", "").split("|")[0].strip()
        color = colors.get(color_code) if color_code else None
        if color_code and not color:
            errors.append(f"row {row}: unknown color {rec['Color']!r}")
        face = rec.get("Face", "")
        if face and face not in faces:
            errors.append(f"row {row}: unknown face {face!r}")

        item = {"row": row, "type": t, "src": src, "folder": rec["Folder"],
                "original": rec["Original file"], "notes": rec.get("Notes", ""),
                "face": face, "color": color}
        if t == "defect":
            m = re.match(r"(DEF-\d{3})", rec.get("Defect", ""))
            if not m or m.group(1) not in defects:
                errors.append(f"row {row}: defect rows need a Defect (DEF-001 ... )")
                continue
            d = defects[m.group(1)]
            app = rec.get("Appearance", "")
            if app and (d.name, app) not in apps:
                errors.append(f"row {row}: appearance {app!r} is not a {d.name} type")
            item.update(defect=d, appearance=app, prefix=d.id)
        else:
            if not color:
                errors.append(f"row {row}: base rows need a Color")
                continue
            if not face:
                errors.append(f"row {row}: base rows need a Face")
                continue
            item.update(prefix=f"BASE_{color.code}_{face_tag(face)}")
        counts[t] += 1
        items.append(item)
    return items, errors, counts


def load_map() -> dict:
    if not MAP_CSV.exists():
        return {}
    with MAP_CSV.open(newline="", encoding="utf-8") as f:
        return {(r["source_folder"], r["original_name"]): r["file"] for r in csv.DictReader(f)}


def number_of(name: str) -> int:
    m = re.search(r"[-_](\d{3,})\.jpg$", name)
    return int(m.group(1)) if m else 0


def prefix_of(name: str) -> str:
    return re.sub(r"[-_]\d{3,}\.jpg$", "", name)


def assign_names(items, old_map):
    """Keep existing names where the prefix still matches; number new ones."""
    used = Counter()
    keep = {}
    for it in items:
        old = old_map.get((it["folder"], it["original"]))
        if old and prefix_of(old) == it["prefix"]:
            keep[id(it)] = old
            used[it["prefix"]] = max(used[it["prefix"]], number_of(old))
    for it in items:
        if id(it) in keep:
            it["file"] = keep[id(it)]
        else:
            used[it["prefix"]] += 1
            sep = "-" if it["type"] == "defect" else "_"
            it["file"] = f"{it['prefix']}{sep}{used[it['prefix']]:03d}.jpg"
        it["dir"] = DEFECT_DIR if it["type"] == "defect" else BASE_DIR


def read_preserved(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {r["file"]: {k: r.get(k, "") for k in PRESERVE if k in r} for r in csv.DictReader(f)}


def write_csv(path: Path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def copy_clean(src: Path, dst: Path):
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    clean = Image.frombytes("RGB", im.size, im.tobytes())     # no EXIF / GPS
    dst.parent.mkdir(parents=True, exist_ok=True)
    clean.save(dst, "JPEG", quality=95)


def main(dry_run: bool):
    rows = read_catalog()
    items, errors, counts = validate(rows)
    print(f"Catalog: {len(rows)} photos -> " + ", ".join(f"{v} {k}" for k, v in counts.items()))
    if errors:
        print(f"\n{len(errors)} problem(s) to fix in {CATALOG.name}:")
        for e in errors:
            print("  -", e)
        sys.exit("\nNothing was copied. Fix the rows above and run again.")

    old_map = load_map()
    assign_names(items, old_map)

    current = {(it["folder"], it["original"]): it["file"] for it in items}
    stale = [f for k, f in old_map.items() if current.get(k) != f]

    if dry_run:
        for it in items:
            print(f"  row {it['row']:>3}  {it['folder']}/{it['original']}  ->  {it['dir'].name}/{it['file']}")
        if stale:
            print(f"\n{len(stale)} previously copied file(s) would be removed (renamed or now skip/blank).")
        print("\nDry run - nothing copied.")
        return

    for f in stale:     # our own copies whose photo was renamed / skipped
        for d in (DEFECT_DIR, BASE_DIR):
            (d / f).unlink(missing_ok=True)

    for n, it in enumerate(items, 1):
        dst = it["dir"] / it["file"]
        if not dst.exists():
            copy_clean(it["src"], dst)
        print(f"  {n:>3}/{len(items)} {dst.parent.name}/{dst.name}", end="\r")

    keep_d, keep_b = read_preserved(DEFECTS_CSV), read_preserved(BASE_CSV)
    drows, brows = [], []
    for it in sorted(items, key=lambda x: x["file"]):
        c = it["color"]
        common = {"file": it["file"], "face": it["face"], "notes": it["notes"],
                  "color_code": c.code if c else "", "color_name": c.name if c else "",
                  "source_folder": it["folder"], "original_name": it["original"]}
        if it["type"] == "defect":
            drows.append({**common, "defect_id": it["defect"].id, "defect_name": it["defect"].name,
                          "appearance": it["appearance"], **keep_d.get(it["file"], {})})
        else:
            brows.append({**common, **keep_b.get(it["file"], {})})
    write_csv(DEFECTS_CSV, DEFECT_FIELDS, drows)
    write_csv(BASE_CSV, BASE_FIELDS, brows)
    write_csv(MAP_CSV, ["source_folder", "original_name", "file"],
              [{"source_folder": it["folder"], "original_name": it["original"], "file": it["file"]}
               for it in items])
    print(f"\nCopied {len(drows)} defect and {len(brows)} base photos into {ASSETS.name}\\"
          + (f" (removed {len(stale)} outdated copies)" if stale else ""))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--dry-run", action="store_true")
    main(p.parse_args().dry_run)
