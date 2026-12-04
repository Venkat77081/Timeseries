"""Step 16 — outlier detection. Flag, don't auto-delete: a flagged point
is a candidate for review, not automatically an error. A 25x festival
spike is exactly the kind of "outlier" a model needs to learn from a
holiday regressor, not have winsorised away.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

OUTLIER_TREATMENTS = ["keep_as_is", "holiday_regressor", "winsorize"]

STANDARD_Z_THRESHOLD = 4.0
# Stronger evidence is required before calling a large demand event an
# error on an intermittent/lumpy series -- a big order is often genuine
# demand for a lumpy product, not a mistake.
INTERMITTENT_Z_THRESHOLD = 6.0


@dataclass
class OutlierPoint:
    index: int
    date: str | None
    value: float
    robust_z: float


@dataclass
class OutlierResult:
    method: str  # "standard" | "intermittent"
    median: float | None
    mad: float | None
    threshold: float
    points: list[OutlierPoint]
    note: str


def _robust_z_flag(valid: pd.Series, dates: pd.Series, threshold: float, method: str, empty_note: str) -> OutlierResult:
    if valid.empty:
        return OutlierResult(method=method, median=None, mad=None, threshold=threshold, points=[], note=empty_note)

    median = float(valid.median())
    mad = float((valid - median).abs().median())
    if mad == 0:
        # The ordinary robust z-score fails when too many values are
        # identical (the textbook case: 0,0,0,0,0,0,50,0,0,100 has
        # median 0, MAD 0, so every non-zero point would score undefined
        # or infinite) -- guard it explicitly rather than dividing by zero.
        return OutlierResult(
            method=method, median=round(median, 4), mad=0.0, threshold=threshold, points=[],
            note="MAD is 0 (too many identical values) — the robust z-score is undefined here, so nothing is flagged rather than flagging everything.",
        )

    z = 0.6745 * (valid - median) / mad
    flagged = z[z.abs() > threshold]
    points = [
        OutlierPoint(
            index=int(i),
            date=str(pd.to_datetime(dates.loc[i]).date()) if i in dates.index and pd.notna(dates.loc[i]) else None,
            value=round(float(valid.loc[i]), 4),
            robust_z=round(float(z.loc[i]), 2),
        )
        for i in flagged.index
    ]
    # median/mad are rounded only for display here -- the z-scores above
    # were already computed from the full-precision values.
    return OutlierResult(method=method, median=round(median, 4), mad=round(mad, 4), threshold=threshold, points=points, note="")


def detect_outliers_standard(train: pd.Series, dates: pd.Series, threshold: float = STANDARD_Z_THRESHOLD) -> OutlierResult:
    valid = train.dropna()
    return _robust_z_flag(valid, dates, threshold, "standard", "No observed values in train.")


def detect_outliers_intermittent(
    train: pd.Series, dates: pd.Series, threshold: float = INTERMITTENT_Z_THRESHOLD
) -> OutlierResult:
    """The plain robust z-score fails on an intermittent/lumpy series: the
    median and MAD of the whole series (mostly zeros) are both 0, so every
    non-zero point scores undefined or infinite. Separate the zero periods
    (no demand, not a candidate outlier) from the non-zero demand sizes,
    and compute the robust bounds on the non-zero values only."""
    valid = train.dropna()
    non_zero = valid[valid != 0]
    return _robust_z_flag(non_zero, dates, threshold, "intermittent", "No non-zero demand observed in train.")


def detect_outliers(train: pd.Series, dates: pd.Series, intermittency_label: str | None) -> OutlierResult:
    if intermittency_label in ("Intermittent", "Lumpy"):
        return detect_outliers_intermittent(train, dates)
    return detect_outliers_standard(train, dates)


def winsorize_confirmed_errors(
    train: pd.Series, confirmed_error_indices: list[int], lower_pct: float = 1.0, upper_pct: float = 99.0,
    bounds_from: pd.Series | None = None,
) -> pd.Series:
    """Winsorisation applies only to points a human has confirmed are data
    errors (never to a flagged-but-unconfirmed point, and never as the
    default treatment for a real event like a holiday spike) — and even
    then it's preferred over deleting the timestamp, which breaks the
    date index.

    `bounds_from` is the series the clip percentiles are computed from,
    which must be TRAIN rows only. It is separate from `train` (the series
    being clipped) because callers legitimately clip a wider window than
    they may look at: clipping the validation and test rows is correct,
    letting them influence where the clip lands is not."""
    if not confirmed_error_indices:
        return train.copy()
    source = train if bounds_from is None else bounds_from
    valid = source.dropna()
    if valid.empty:
        return train.copy()
    lo, hi = valid.quantile(lower_pct / 100), valid.quantile(upper_pct / 100)
    out = train.copy()
    for i in confirmed_error_indices:
        if i in out.index and pd.notna(out.loc[i]):
            out.loc[i] = min(max(out.loc[i], lo), hi)
    return out
