"""Step 4 — emptiness and size gate.

Reject with a clear message when: the frame has 0 rows or 0 columns; every
cell is null; there are fewer than 2 columns (need at least a date and a
value); or row count is below the absolute floor `max(10, 2*m)`, where `m`
is the expected seasonal period. Below 2m no seasonal model is
identifiable at all.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class GateCheck:
    key: str
    label: str
    passed: bool
    detail: str = ""


@dataclass
class GateResult:
    passed: bool
    rows: int
    cols: int
    floor: int
    seasonal_period: int
    checks: list[GateCheck]
    message: str = ""


def evaluate_gate(df: pd.DataFrame, seasonal_period: int = 12) -> GateResult:
    m = max(1, int(seasonal_period))
    floor = max(10, 2 * m)
    rows, cols = df.shape

    checks: list[GateCheck] = []

    has_rows = rows > 0
    checks.append(GateCheck("has_rows", "has rows", has_rows, f"{rows} rows"))

    has_cols = cols >= 2
    checks.append(
        GateCheck(
            "min_columns",
            "≥ 2 columns",
            has_cols,
            f"{cols} column{'s' if cols != 1 else ''} — need at least a date and a value",
        )
    )

    all_null = rows > 0 and cols > 0 and bool(df.isna().all().all())
    checks.append(GateCheck("not_all_null", "not all-null", not all_null))

    above_floor = rows >= floor
    checks.append(
        GateCheck(
            "above_floor",
            "above floor",
            above_floor,
            f"floor = max(10, 2×{m}) = {floor}",
        )
    )

    passed = has_rows and has_cols and (not all_null) and above_floor

    message = ""
    if not passed:
        if not has_rows or cols == 0:
            message = "The file parsed to an empty table. Check the parse settings and try again."
        elif all_null:
            message = "Every cell in this table is empty after parsing. Check the parse settings — the header row or delimiter is probably wrong."
        elif not has_cols:
            message = "Parsed 1 column. You need at least a date and a value — the delimiter is probably wrong."
        elif not above_floor:
            message = (
                f"Only {rows} rows after parsing. A seasonal model with period {m} needs "
                f"at least {floor}. Add more history or change the header row."
            )

    return GateResult(
        passed=passed,
        rows=rows,
        cols=cols,
        floor=floor,
        seasonal_period=m,
        checks=checks,
        message=message,
    )
