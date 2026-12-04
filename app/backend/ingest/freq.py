"""Shared cadence/frequency classification, used by both step 5 (role
inference's seasonal-period guess) and step 8 (sort/index/asfreq)."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

# (max_hours, label, default seasonal period m, pandas offset alias)
# A gap's bucket is the first entry whose max_hours it falls under.
CADENCE_BUCKETS = [
    (1.5, "hourly", 24, "h"),
    (28, "daily", 7, "D"),
    (8 * 24, "weekly", 52, "W-MON"),
    (32 * 24, "monthly", 12, "MS"),
    (95 * 24, "quarterly", 4, "QS"),
    (370 * 24, "yearly", 1, "YS"),
]

_MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
_WEEKDAYS = ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"]

# Share of observations that must sit on an anchor (month end, a given
# weekday, ...) before the series is treated as anchored there. Below 1.0
# so one stray row does not throw the anchoring away.
ANCHOR_SHARE = 0.9


def _build_period_aliases() -> dict[str, str]:
    """offset alias -> pandas Period alias (used for "what period does this
    timestamp fall in"). Covers every anchored variant `anchored_alias`
    can return, not just the bucket defaults."""
    out = {"h": "h", "D": "D", "MS": "M", "ME": "M", "QS": "Q", "QE": "Q", "YS": "Y", "YE": "Y"}
    for day in _WEEKDAYS:
        out[f"W-{day}"] = f"W-{day}"
    for i, mon in enumerate(_MONTHS):
        # A period is named by the month it ENDS in; a start-anchored
        # period ends in the month before its start month.
        prev = _MONTHS[i - 1]
        out[f"QE-{mon}"] = "Q" if mon == "DEC" else f"Q-{mon}"
        out[f"YE-{mon}"] = "Y" if mon == "DEC" else f"Y-{mon}"
        out[f"QS-{mon}"] = "Q" if prev == "DEC" else f"Q-{prev}"
        out[f"YS-{mon}"] = "Y" if prev == "DEC" else f"Y-{prev}"
    return out


OFFSET_TO_PERIOD_ALIAS = _build_period_aliases()


def alias_family(alias: str | None) -> str | None:
    """"h" | "D" | "W" | "M" | "Q" | "Y" for any offset alias this module
    produces, so callers can branch on the unit without listing anchors."""
    if not alias:
        return None
    if alias in ("h", "D"):
        return alias
    return alias[0] if alias[0] in "WMQY" else None


def anchored_alias(dates, alias: str | None) -> str | None:
    """Re-anchor a cadence alias to where the observations actually sit.

    CADENCE_BUCKETS names one alias per cadence, and that names a bucket
    of gap sizes -- not a position in the period. "monthly" carries MS,
    whose grid contains none of a month-end series' dates; reindexing onto
    it replaces every observation with NaN. This returns ME for month ends,
    W-FRI for a Friday series, QE-NOV for quarters ending Feb/May/Aug/Nov,
    and so on. When the dates hold no consistent anchor (a monthly series
    on the 15th) the alias comes back unchanged -- check `grid_covers`
    before rebuilding a grid from it.
    """
    family = alias_family(alias)
    if family not in ("W", "M", "Q", "Y"):
        return alias
    ds = pd.to_datetime(pd.Series(dates)).dropna()
    if ds.empty:
        return alias

    def share(mask) -> float:
        return float(pd.Series(mask).mean())

    if family == "W":
        weekday = int(ds.dt.dayofweek.mode().iloc[0])
        if share(ds.dt.dayofweek == weekday) >= ANCHOR_SHARE:
            return f"W-{_WEEKDAYS[weekday]}"
        return alias

    if family == "M":
        if share(ds.dt.is_month_end) >= ANCHOR_SHARE:
            return "ME"
        if share(ds.dt.is_month_start) >= ANCHOR_SHARE:
            return "MS"
        return alias

    step = 3 if family == "Q" else 12
    month = int(ds.dt.month.mode().iloc[0])
    if share(ds.dt.month % step == month % step) < ANCHOR_SHARE:
        return alias
    if share(ds.dt.is_month_end) >= ANCHOR_SHARE:
        end_month = 12 - ((12 - month) % step)  # latest month in the cycle
        return f"{family}E" if end_month == 12 else f"{family}E-{_MONTHS[end_month - 1]}"
    if share(ds.dt.is_month_start) >= ANCHOR_SHARE:
        start_month = (month - 1) % step + 1  # earliest month in the cycle
        return f"{family}S" if start_month == 1 else f"{family}S-{_MONTHS[start_month - 1]}"
    return alias


def grid_covers(dates, alias: str | None) -> bool:
    """True when every observed timestamp lies on the `alias` grid between
    the first and last observation. Gaps are fine -- a missing period is
    what reindexing is for. A date OFF the grid is not: reindexing would
    silently drop that row and leave a NaN in its place."""
    if not alias:
        return False
    ds = pd.DatetimeIndex(pd.to_datetime(pd.Series(dates)).dropna().unique())
    if ds.empty:
        return False
    try:
        grid = pd.date_range(ds.min(), ds.max(), freq=alias)
    except (ValueError, TypeError):
        return False
    return bool(ds.isin(grid).all())


def classify_gap_hours(hours: float) -> tuple[str, int, str | None]:
    for max_hours, label, m, alias in CADENCE_BUCKETS:
        if hours < max_hours:
            return label, m, alias
    return "irregular", 12, None


@dataclass
class CadenceInfo:
    label: str  # "hourly" | "daily" | "weekly" | "monthly" | "quarterly" | "yearly" | "irregular" | "unknown"
    suggested_m: int
    alias: str | None  # pandas offset alias, or None if irregular/unknown
    agreement: float  # fraction of gaps matching the mode bucket
    has_time: bool


def infer_cadence(sorted_unique_ts: pd.Series) -> CadenceInfo:
    """`sorted_unique_ts`: sorted, de-duplicated datetime64 Series.

    Buckets the gap between every consecutive pair of unique timestamps
    (hourly/daily/weekly/...) and reports what fraction of gaps agree with
    the most common bucket — that's the "how regular is this" signal step 8
    uses to decide whether to route to the irregular (Prophet) branch.
    """
    if len(sorted_unique_ts) < 3:
        return CadenceInfo(label="unknown", suggested_m=12, alias=None, agreement=0.0, has_time=False)

    has_time = bool(((sorted_unique_ts.dt.hour != 0) | (sorted_unique_ts.dt.minute != 0) | (sorted_unique_ts.dt.second != 0)).any())

    diffs = sorted_unique_ts.diff().dropna()
    if diffs.empty:
        return CadenceInfo(label="unknown", suggested_m=12, alias=None, agreement=0.0, has_time=has_time)

    hours = diffs.dt.total_seconds() / 3600
    buckets = hours.map(lambda h: classify_gap_hours(h)[0])
    mode_bucket = buckets.mode().iloc[0]
    agreement = float((buckets == mode_bucket).mean())

    for _, label, m, alias in CADENCE_BUCKETS:
        if label == mode_bucket:
            return CadenceInfo(label=label, suggested_m=m, alias=anchored_alias(sorted_unique_ts, alias),
                               agreement=agreement, has_time=has_time)
    return CadenceInfo(label="irregular", suggested_m=12, alias=None, agreement=agreement, has_time=has_time)


# ---------------------------------------------------------- horizon units
# A horizon is always a COUNT OF PERIODS to the rest of the pipeline. These
# are the calendar units a user may express one in, per detected cadence --
# offering "days" on monthly data would be a promise the pipeline cannot
# keep, so each cadence only lists units it can actually honour.
UNITS_BY_CADENCE = {
    "hourly": ["hour", "day", "week"],
    "daily": ["day", "week", "month", "quarter", "half_year", "year"],
    "weekly": ["week", "month", "quarter", "half_year", "year"],
    "monthly": ["month", "quarter", "half_year", "year"],
    "quarterly": ["quarter", "half_year", "year"],
    "yearly": ["year"],
}

# Fallback conversions for a clean cadence, used when the data is too short
# to measure the rate empirically. The "daily" row assumes CALENDAR days;
# a business-daily file has ~21 rows per month, not 30, and the detector
# cannot tell the two apart (both classify as "daily" -- business-daily
# merely scores a lower gap agreement, because its Fri->Mon jumps bucket as
# weekly). That is exactly why `periods_per_unit` measures the real rate
# from the timestamps instead of trusting this table.
NOMINAL_PERIODS_PER_UNIT = {
    "hourly": {"hour": 1, "day": 24, "week": 168},
    "daily": {"day": 1, "week": 7, "month": 30, "quarter": 91, "half_year": 182, "year": 365},
    "weekly": {"week": 1, "month": 4, "quarter": 13, "half_year": 26, "year": 52},
    "monthly": {"month": 1, "quarter": 3, "half_year": 6, "year": 12},
    "quarterly": {"quarter": 1, "half_year": 2, "year": 4},
    "yearly": {"year": 1},
}

UNIT_DAYS = {"hour": 1 / 24, "day": 1, "week": 7, "month": 30.44, "quarter": 91.31,
             "half_year": 182.62, "year": 365.25}

UNIT_LABELS = {"hour": ("hour", "hours"), "day": ("day", "days"), "week": ("week", "weeks"),
               "month": ("month", "months"), "quarter": ("quarter", "quarters"),
               "half_year": ("half-year", "half-years"), "year": ("year", "years")}


def suggested_m_for(label: str) -> int | None:
    """The seasonal period a cadence implies, by label. `m` describes the
    file -- it is the cycle length in rows -- so it is detected, not chosen,
    and this is the single place that mapping lives."""
    for _, bucket_label, m, _alias in CADENCE_BUCKETS:
        if bucket_label == label:
            return m
    return None


def units_for_cadence(label: str) -> list[str]:
    """Empty means "no calendar unit is safe here" -- the caller must ask
    for the horizon in periods (rows) instead. That is the honest answer
    for an irregular or unrecognised cadence, where "1 month" has no fixed
    number of rows behind it."""
    return list(UNITS_BY_CADENCE.get(label, []))


def periods_per_unit(sorted_unique_ts: pd.Series, unit: str, cadence_label: str) -> tuple[int, str]:
    """How many rows one `unit` of calendar time actually occupies in THIS
    file. Returns (periods, basis).

    Measured, not looked up. A business-daily file and a calendar-daily
    file both classify as "daily", but a month is 21 rows in one and 30 in
    the other, and the detector has no label that separates them. Counting
    the observed timestamps gets it right for both -- and for a file with
    public holidays, or one that skips August, where neither table entry
    would have been correct anyway.

    Falls back to the nominal table when the span is shorter than the unit
    being asked for, which is the only case where measuring is meaningless.
    """
    if unit not in UNIT_DAYS:
        raise ValueError(f"{unit!r} is not a horizon unit. Known: {sorted(UNIT_DAYS)}")
    ts = pd.to_datetime(pd.Series(sorted_unique_ts)).dropna().drop_duplicates().sort_values()
    unit_days = UNIT_DAYS[unit]
    if len(ts) >= 2:
        span_days = (ts.iloc[-1] - ts.iloc[0]).total_seconds() / 86400
        if span_days >= unit_days:
            measured = len(ts) * unit_days / span_days
            return max(1, int(round(measured))), "measured from this file's timestamps"
    table = NOMINAL_PERIODS_PER_UNIT.get(cadence_label)
    if table is None or unit not in table:
        raise ValueError(
            f"cannot convert {unit!r} for {cadence_label!r} data -- the span is shorter than "
            f"one {unit} and there is no nominal rate for this cadence. Give the horizon in periods."
        )
    return max(1, int(table[unit])), f"nominal rate for {cadence_label} data (span too short to measure)"


def horizon_to_periods(count: int, unit: str, sorted_unique_ts: pd.Series, cadence_label: str) -> tuple[int, str]:
    """(count, unit) -> a period count, plus a one-line explanation of how
    it was derived, so the number is never hidden behind a label."""
    if unit == "period":
        return max(1, int(count)), "periods given directly"
    per, basis = periods_per_unit(sorted_unique_ts, unit, cadence_label)
    total = max(1, int(count) * per)
    singular, plural = UNIT_LABELS[unit]
    name = singular if count == 1 else plural
    return total, f"{count} {name} = {total} periods ({per} per {singular}, {basis})"
