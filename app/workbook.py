"""Read reference lists from the VADD workbook.

Only the three sheets in scope are read: Master Defect Catalog, Material Damage
Scenarios and Door_Stile Colors. Tables are located by their header text, not by
fixed row numbers, so rows added to the workbook are picked up automatically.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from openpyxl import load_workbook

from app.config import WORKBOOK

MASTER = "Master Defect Catalog"
SCENARIOS = "Material Damage Scenarios"

FACES = ["Front Face", "Top Edge Face", "Bottom Edge Face", "Left Edge Face",
         "Right Edge Face", "Edge"]


@dataclass(frozen=True)
class Defect:
    id: str        # DEF-001
    name: str      # Scratches


@dataclass(frozen=True)
class Appearance:
    defect_name: str   # Scratches
    name: str          # Curved scratch


@dataclass(frozen=True)
class Color:
    code: str          # 949-58
    name: str          # White


def _clean(v) -> str:
    return "" if v is None else str(v).strip()


@lru_cache(maxsize=1)
def _master_rows(path: Path = WORKBOOK) -> list[tuple[str, ...]]:
    wb = load_workbook(path, read_only=True, data_only=True)
    rows = [tuple(_clean(c) for c in r) for r in wb[MASTER].iter_rows(values_only=True)]
    wb.close()
    return rows


def _table_after(rows, header_a: str, header_b: str | None = None):
    """Yield rows below the row whose column A (and B) match, until column A is blank."""
    start = None
    for i, r in enumerate(rows):
        if r and r[0] == header_a and (header_b is None or (len(r) > 1 and r[1] == header_b)):
            start = i + 1
            break
    if start is None:
        raise ValueError(f"Header {header_a!r} not found in {MASTER!r}")
    for r in rows[start:]:
        if not r or not r[0]:
            break
        yield r


def defects() -> list[Defect]:
    return [Defect(r[0], r[1]) for r in _table_after(_master_rows(), "Defect ID", "Defect Name")
            if r[0].startswith("DEF-")]


def appearances() -> list[Appearance]:
    return [Appearance(r[0], r[1])
            for r in _table_after(_master_rows(), "Defect Name", "Proposed Appearance / Type")]


def colors() -> list[Color]:
    return [Color(r[1], r[0]) for r in _table_after(_master_rows(), "Color Name", "Color Number")]
