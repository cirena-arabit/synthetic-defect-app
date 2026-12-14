"""Read the scenario rows from the master defect plan (Material Damage Scenarios sheet).

The header row is found by its "Scenario ID" cell, and columns are looked up by
header text, so inserted rows/columns in the workbook don't break this.
"""
from __future__ import annotations

from dataclasses import dataclass

from openpyxl import load_workbook

from app.config import WORKBOOK

SHEET = "Material Damage Scenarios"

# field name -> header text in the sheet
COLUMNS = {
    "id": "Scenario ID",
    "defect_type": "Defect Type",
    "part": "Part Type / Model",
    "face": "Face / Surface",
    "zone": "Placement Zone",
    "appearance": "Defect Appearance / Case",
    "orientation": "Orientation / Pattern",
    "size": "Size / Amount / Deviation",
    "visibility": "Visibility / Acceptance Condition",
    "cat": "CAT Type",
    "quantity": "Quantity of Images",
    "status": "Progress Status",
    "color_name": "Color Name",
    "color_code": "Color Number",
}


@dataclass(frozen=True)
class Scenario:
    id: str
    defect_type: str
    part: str
    face: str
    zone: str
    appearance: str
    orientation: str
    size: str
    visibility: str
    cat: str
    quantity: int
    status: str
    color_name: str
    color_code: str

    @property
    def is_edge(self) -> bool:
        return self.face != "Front Face" and self.face != "Back Face"


def _clean(v) -> str:
    s = "" if v is None else str(v).strip()
    return "" if s in {"—", "–", "-", "�"} else s   # dash placeholders


def load_scenarios(path=WORKBOOK) -> list[Scenario]:
    wb = load_workbook(path, read_only=True, data_only=True)
    rows = list(wb[SHEET].iter_rows(values_only=True))
    wb.close()

    header_i = next(i for i, r in enumerate(rows) if r and _clean(r[0]) == COLUMNS["id"])
    header = [_clean(c) for c in rows[header_i]]
    idx = {}
    for field, text in COLUMNS.items():
        if text not in header:
            raise ValueError(f"Column {text!r} not found in sheet {SHEET!r}")
        idx[field] = header.index(text)

    out = []
    for r in rows[header_i + 1:]:
        if not r or not _clean(r[0]):
            continue
        vals = {f: _clean(r[i]) if i < len(r) else "" for f, i in idx.items()}
        try:
            vals["quantity"] = int(float(vals["quantity"] or 0))
        except ValueError:
            vals["quantity"] = 0
        out.append(Scenario(**vals))
    return out
