"""
build_catalog.py - create photo_catalog.xlsx: one row per photo, with thumbnails
and dropdowns, for tagging which photos are defects / clean bases / skipped.

Re-running is safe: answers already entered in an existing catalog are kept (matched
by folder + file name), new photos are added as new rows, and the previous file is
backed up first.

Usage
  .venv\\Scripts\\python build_catalog.py
"""
from __future__ import annotations

import io
import shutil
import time

from openpyxl import Workbook, load_workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.workbook.defined_name import DefinedName
from openpyxl.worksheet.datavalidation import DataValidation
from PIL import Image, ImageOps

from app import workbook as ref
from app.config import CATALOG, IMAGE_EXTS, ROOT, SOURCE_FOLDERS

THUMB_PX = 150
TYPES = ["defect", "base", "skip"]

# Column layout of the Photos sheet
COLS = ["#", "Photo", "Folder", "Original file", "Type", "Defect",
        "Appearance", "Color", "Face", "Notes"]
WIDTHS = [5, 23, 18, 18, 10, 28, 34, 40, 18, 40]
USER_COLS = ["Type", "Defect", "Appearance", "Color", "Face", "Notes"]  # kept on re-run


def defect_label(d) -> str:
    return f"{d.id} {d.name}"


def color_label(c) -> str:
    return f"{c.code} | {c.name}"


def list_photos():
    for folder in SOURCE_FOLDERS:
        p = ROOT / folder
        if not p.is_dir():
            print(f"  (folder not found, skipped: {folder})")
            continue
        for f in sorted(p.iterdir(), key=lambda x: x.name.lower()):
            if f.suffix.lower() in IMAGE_EXTS:
                yield folder, f


def thumbnail(path) -> io.BytesIO:
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im.thumbnail((THUMB_PX, THUMB_PX))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    buf.seek(0)
    return buf


def read_existing() -> dict:
    """(folder, file) -> {column: value} from an existing catalog."""
    if not CATALOG.exists():
        return {}
    wb = load_workbook(CATALOG, read_only=True, data_only=True)
    ws = wb["Photos"]
    rows = ws.iter_rows(values_only=True)
    header = list(next(rows))
    idx = {h: i for i, h in enumerate(header)}
    keep = {}
    for r in rows:
        folder, name = r[idx["Folder"]], r[idx["Original file"]]
        if folder and name:
            keep[(folder, name)] = {c: r[idx[c]] for c in USER_COLS if c in idx}
    wb.close()
    return keep


def write_lists(wb: Workbook):
    """Lists sheet: dropdown values + one named range of appearances per defect."""
    ws = wb.create_sheet("Lists")
    defects, apps, colors = ref.defects(), ref.appearances(), ref.colors()

    columns = {"A": ("Type", TYPES),
               "B": ("Defect", [defect_label(d) for d in defects]),
               "C": ("Color", [color_label(c) for c in colors]),
               "D": ("Face", ref.FACES)}
    ranges = {}
    for col, (title, values) in columns.items():
        ws[f"{col}1"] = title
        ws[f"{col}1"].font = Font(bold=True)
        for i, v in enumerate(values, start=2):
            ws[f"{col}{i}"] = v
        ranges[title] = f"Lists!${col}$2:${col}${len(values) + 1}"

    # Appearance lists, one column per defect, named DEF_001 ... for a dependent dropdown
    for j, d in enumerate(defects):
        col = get_column_letter(6 + j)   # from column F
        names = [a.name for a in apps if a.defect_name == d.name]
        ws[f"{col}1"] = d.id
        ws[f"{col}1"].font = Font(bold=True)
        for i, n in enumerate(names, start=2):
            ws[f"{col}{i}"] = n
        last = max(2, len(names) + 1)
        wb.defined_names[d.id.replace("-", "_")] = DefinedName(
            d.id.replace("-", "_"), attr_text=f"Lists!${col}$2:${col}${last}")
    ws.sheet_state = "hidden"
    return ranges


def write_instructions(wb: Workbook):
    ws = wb.active
    ws.title = "Instructions"
    lines = [
        ("PHOTO CATALOG - HOW TO FILL IN", True),
        ("", False),
        ("Go to the Photos sheet. Each row is one photo; click the file name to open it full size.", False),
        ("Every column you fill in is a dropdown - pick from the list.", False),
        ("", False),
        ("Type  (required)", True),
        ("   defect = shows a material damage defect we want to copy", False),
        ("   base   = a clean, defect-free panel we can put defects onto", False),
        ("   skip   = not useful (drill holes, inserts, hardware, protective film, blurry, ...)", False),
        ("   Pre-filled from the folder: Good Samples = base, others = defect. Change where wrong.", False),
        ("", False),
        ("For defect rows", True),
        ("   Defect      required  - family from the Master Defect Catalog (DEF-001 Scratches ...)", False),
        ("   Appearance  optional  - the list only shows types for the chosen Defect", False),
        ("   Face        optional  - Front Face, a named Edge Face, or Edge", False),
        ("   Color       optional  - the panel color, if you know it", False),
        ("   If a photo shows several defects, choose the main one and mention the rest in Notes.", False),
        ("", False),
        ("For base rows", True),
        ("   Color  required - one of the 24 Door_Stile colors", False),
        ("   Face   required - Front Face, a named Edge Face, or Edge", False),
        ("", False),
        ("When done: save, close Excel, then run   .venv\\Scripts\\python apply_catalog.py", True),
        ("That copies the photos into assets\\ with the new names. Originals are never changed.", False),
        ("New photos later: put them in the photo folders and run build_catalog.py again -", False),
        ("your answers are kept and new photos are added at the bottom.", False),
    ]
    for i, (text, bold) in enumerate(lines, start=1):
        ws.cell(row=i, column=1, value=text).font = Font(bold=bold, size=13 if i == 1 else 11)
    ws.column_dimensions["A"].width = 110


def build():
    existing = read_existing()
    if CATALOG.exists():
        backup = CATALOG.with_name(f"photo_catalog.backup-{time.strftime('%Y%m%d-%H%M%S')}.xlsx")
        shutil.copy2(CATALOG, backup)
        print(f"Backed up existing catalog to {backup.name} ({len(existing)} rows kept)")

    wb = Workbook()
    write_instructions(wb)
    ws = wb.create_sheet("Photos", 0)
    wb.active = 0
    ranges = write_lists(wb)

    head_fill = PatternFill("solid", fgColor="1F4E78")
    for c, (title, width) in enumerate(zip(COLS, WIDTHS), start=1):
        cell = ws.cell(row=1, column=c, value=title)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = head_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")
        ws.column_dimensions[get_column_letter(c)].width = width
    ws.freeze_panes = "E2"

    col = {name: i + 1 for i, name in enumerate(COLS)}
    photos = list(list_photos())
    for n, (folder, path) in enumerate(photos, start=1):
        r = n + 1
        ws.row_dimensions[r].height = THUMB_PX * 0.78
        ws.cell(row=r, column=col["#"], value=n)
        ws.cell(row=r, column=col["Folder"], value=folder)
        link = ws.cell(row=r, column=col["Original file"], value=path.name)
        link.hyperlink = f"{folder}/{path.name}"
        link.font = Font(color="0563C1", underline="single")

        prev = existing.get((folder, path.name), {})
        values = {"Type": SOURCE_FOLDERS[folder], **{k: v for k, v in prev.items() if v}}
        for k in USER_COLS:
            if values.get(k):
                ws.cell(row=r, column=col[k], value=values[k])

        img = XLImage(thumbnail(path))
        img.anchor = f"B{r}"
        ws.add_image(img)

        for c in range(1, len(COLS) + 1):
            ws.cell(row=r, column=c).alignment = Alignment(vertical="center", wrap_text=True)
        print(f"  {n:>3}/{len(photos)} {folder}/{path.name}", end="\r")

    last = len(photos) + 1
    def add_list(column, formula, prompt):
        dv = DataValidation(type="list", formula1=formula, allow_blank=True,
                            showErrorMessage=True, errorTitle="Pick from the list",
                            error="Please choose a value from the dropdown.",
                            promptTitle=column, prompt=prompt, showInputMessage=True)
        letter = get_column_letter(col[column])
        dv.add(f"{letter}2:{letter}{last}")
        ws.add_data_validation(dv)

    add_list("Type", ranges["Type"], "defect, base or skip")
    add_list("Defect", ranges["Defect"], "Defect family (required for defect rows)")
    add_list("Color", ranges["Color"], "Panel color (required for base rows)")
    add_list("Face", ranges["Face"], "Face shown (required for base rows)")
    # Dependent dropdown: appearances for the chosen defect (named range DEF_001 ...)
    letter = get_column_letter(col["Defect"])
    add_list("Appearance", f'INDIRECT(SUBSTITUTE(LEFT(${letter}2,7),"-","_"))',
             "Choose Defect first; shows only that family's types")
    ws.auto_filter.ref = f"A1:{get_column_letter(len(COLS))}{last}"

    try:
        wb.save(CATALOG)
    except PermissionError:
        raise SystemExit(f"\nCannot write {CATALOG.name} - is it open in Excel? Close it and retry.")
    print(f"\nWrote {CATALOG.name}: {len(photos)} photos")


if __name__ == "__main__":
    build()
