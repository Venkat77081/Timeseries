"""Step 5 — identify column roles.

- Date column: highest `pd.to_datetime` parse success rate above ~95%,
  tie-broken by name (date, ds, period, month, timestamp).
- Target column: numeric, user-selectable — we suggest a candidate.
- Grouping keys: low-cardinality strings (SKU, region, store) —
  user-selectable, suggestions pre-checked.
- Exogenous regressors: remaining numerics/flags — user-selectable,
  suggestions pre-checked.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import pandas as pd

from .clean import (_field_order_hint, coerce_numeric_series, parse_date_series,
                    strip_utc_offset, try_boolean_series)
from .freq import infer_cadence

DATE_SUCCESS_THRESHOLD = 0.95
DATE_NAME_HINTS = ("date", "ds", "period", "month", "timestamp", "time")
DATE_SAMPLE_SIZE = 200
NUMERIC_SAMPLE_SIZE = 500
GROUP_KEY_MAX_UNIQUE_RATIO = 0.5
GROUP_KEY_MAX_UNIQUE_ABS = 500


@dataclass
class ColumnInfo:
    name: str
    sample: str
    kind: str  # "date" | "datetime" | "numeric" | "string" | "empty"
    nunique: int
    non_empty: int
    parse_rate: float | None  # for date candidates
    suggested_role: str  # "date" | "target" | "group" | "regressor" | "ignore"
    confidence: float | None = None  # shown only for the date column
    is_flag: bool = False
    has_time: bool = False  # date column only: values carry a time-of-day, not just a calendar date
    frequency_label: str | None = None  # date column only: "hourly" | "daily" | ... | "irregular"


@dataclass
class RoleSuggestions:
    columns: list[ColumnInfo]
    date_column: str | None
    target_column: str | None
    target_alternate: str | None
    group_keys: list[str]
    regressors: list[str]
    has_time: bool = False
    frequency_label: str | None = None
    suggested_seasonal_period: int = 12


@dataclass
class FrequencyInfo:
    has_time: bool
    label: str
    suggested_m: int


def _infer_frequency(parsed: pd.Series) -> FrequencyInfo:
    """Look at the spacing between consecutive *unique* timestamps to guess
    the data's cadence (hourly/daily/weekly/monthly/...) and a sane default
    seasonal period `m` for it. Using unique values means this still works
    when the same timestamp repeats across many grouped series."""
    valid = parsed.dropna()
    uniq = valid.drop_duplicates().sort_values()
    cadence = infer_cadence(uniq)
    return FrequencyInfo(has_time=cadence.has_time, label=cadence.label, suggested_m=cadence.suggested_m)


def _pick_date_column(df: pd.DataFrame) -> tuple[str | None, dict[str, float]]:
    date_rates = {col: _date_parse_rate(df[col]) for col in df.columns}
    date_column = None
    if date_rates:
        best_rate = max(date_rates.values())
        if best_rate >= DATE_SUCCESS_THRESHOLD:
            top = [c for c, r in date_rates.items() if r >= best_rate - 0.005]
            named = [c for c in top if any(h in c.lower() for h in DATE_NAME_HINTS)]
            date_column = (named or top)[0]
    return date_column, date_rates


def infer_seasonal_period(df: pd.DataFrame) -> FrequencyInfo | None:
    """Best-effort default `m` for the size gate, inferred from whichever
    column looks like the date/time index — used to pre-fill the gate
    screen before the user has confirmed column roles. Returns None if no
    confident date column is found (caller should fall back to a default)."""
    date_column, _ = _pick_date_column(df)
    if not date_column:
        return None
    return _infer_frequency(parse_date_series(df[date_column]))


def _non_empty_mask(series: pd.Series) -> pd.Series:
    return series.notna() & (series.astype(str).str.strip() != "")


def _to_datetime_quiet(text: pd.Series, **kwargs) -> pd.Series:
    # A trailing UTC offset on some rows and not others makes pandas raise
    # "Mixed timezones detected" -- through errors="coerce", so it reached
    # the user as a 500 on upload. See clean.strip_utc_offset.
    text = strip_utc_offset(text)
    with warnings.catch_warnings():
        # pandas warns when it can't infer one format and falls back to
        # per-element dateutil parsing — expected and frequent here, since
        # this runs on plenty of columns that were never going to parse.
        warnings.simplefilter("ignore", UserWarning)
        return pd.to_datetime(text, errors="coerce", **kwargs)


def _date_parse_rate(series: pd.Series) -> float:
    """Called once per column to find the date column among all of them —
    on a typical file that's one real hit and many misses.

    pandas' date parser falls back to slow per-element dateutil parsing
    any time it can't confidently infer one format for the whole column —
    which is most non-date columns, and that fallback can be pathological
    on certain values (a `"$12.34"` price column measured ~9s alone at
    ~400k rows; most other non-date columns were a few hundred ms — still
    adds up at 15+ columns). Rather than trust pandas to fail fast, check
    a small sample first: if nothing in the sample looks date-ish at all,
    skip the full-column parse entirely. Genuine date columns lose nothing
    here (a real date column parses the same in the sample as in the
    whole file); only columns that were never going to match are skipped.
    """
    mask = _non_empty_mask(series)
    total = int(mask.sum())
    if total == 0:
        return 0.0
    # Parse from the string form, not the raw dtype: pandas will happily
    # treat a bare int64 column as nanoseconds-since-epoch and "succeed" on
    # every value, which would misclassify a units/id column as a date on
    # already-typed input (e.g. parquet, which isn't forced to dtype=str).
    text = series.astype(str)
    non_empty_text = text[mask]

    sample = non_empty_text.iloc[:DATE_SAMPLE_SIZE]
    # dayfirst matters even for the cheap "is anything here date-ish"
    # probe: on a dd-mm-yyyy column pandas infers %m-%d-%Y from the first
    # value and returns NaT for every row whose day exceeds 12. On this
    # file that was 360 of 600 rows, a 0.40 parse rate, and a column
    # literally named "date" offered to the user as "Ignore".
    dayfirst = _field_order_hint(non_empty_text) == "dd/mm"
    if _to_datetime_quiet(sample, dayfirst=dayfirst).notna().sum() == 0:
        return 0.0

    parsed = _to_datetime_quiet(text, dayfirst=dayfirst)
    rate = (parsed.notna() & mask).sum() / total
    if rate >= DATE_SUCCESS_THRESHOLD:
        return rate

    # The single-format path having failed says nothing about whether this
    # is a date column: pandas infers ONE format from the first value, so a
    # file mixing `2021-01-03` with `04/01/2021` scores by whichever shape
    # happens to come first. On a real legacy export that was 0.33 -- and
    # the gate on the retry below used to be `0.5 <= rate`, so a column
    # literally named "date", every value of which parses, was offered to
    # the user as "Ignore" and the wizard could not proceed at all.
    #
    # Deciding on the SAMPLE keeps the cost where it was: `format="mixed"`
    # is the slow per-row path, and it now runs on the full column only
    # when 200 sampled values nearly all parse under it, which a column
    # that was never a date will not manage.
    sample_mixed = _to_datetime_quiet(sample, dayfirst=dayfirst, format="mixed")
    if len(sample) and sample_mixed.notna().mean() >= DATE_SUCCESS_THRESHOLD:
        parsed_mixed = _to_datetime_quiet(text, dayfirst=dayfirst, format="mixed")
        rate = max(rate, (parsed_mixed.notna() & mask).sum() / total)
    return rate


def _is_flag(series: pd.Series) -> bool:
    # Reuse clean.py's boolean detection so "is this a flag" means the same
    # thing here as it does when Phase B actually coerces it — including
    # the cheap cardinality gate up front (a high-cardinality numeric
    # column can have as many unique values as rows, and stringifying
    # every one of them before checking is real, avoidable cost at a few
    # hundred thousand rows).
    return try_boolean_series(series) is not None


def infer_roles(df: pd.DataFrame) -> RoleSuggestions:
    rows = len(df)
    # Parse each column to numeric once and cache it — _range below used
    # to call pd.to_numeric a second time per candidate, which at a few
    # hundred thousand rows is real, avoidable work repeated for every
    # numeric column. Use the same stripped-symbol parse Phase B will
    # actually apply (currency signs, %, thousands commas, parens-as-
    # negative) rather than bare pd.to_numeric: a "$20.00" price or a
    # "13%" discount column is genuinely numeric and Phase B will coerce
    # it as such, so Phase A's role suggestion should agree — otherwise
    # these get misread as low-cardinality strings and land in group_keys
    # instead of regressors (see below).
    numeric_parsed: dict[str, pd.Series] = {}
    numeric_rates: dict[str, float] = {}
    for col in df.columns:
        series = df[col]
        # Sample pre-check, same idea as _date_parse_rate: a pure-text
        # column (a name, an id, a category label) will have a sample
        # success rate of exactly 0, and skipping the full-column strip
        # + pd.to_numeric pass for it saves real time when several of a
        # file's 15+ columns are non-numeric. A genuinely numeric column
        # can't score 0 on a sample and still be a candidate overall, so
        # this never mis-skips one that would have qualified.
        mask = _non_empty_mask(series)
        total = int(mask.sum())
        if total == 0:
            numeric_parsed[col] = pd.Series(float("nan"), index=series.index)
            numeric_rates[col] = 0.0
            continue
        sample = series[mask].iloc[:NUMERIC_SAMPLE_SIZE]
        _, sample_failed, sample_attempted = coerce_numeric_series(sample)
        if sample_attempted and sample_failed == sample_attempted:
            numeric_parsed[col] = pd.Series(float("nan"), index=series.index)
            numeric_rates[col] = 0.0
            continue
        parsed, failed, attempted = coerce_numeric_series(series)
        numeric_parsed[col] = parsed
        numeric_rates[col] = float((attempted - failed) / attempted) if attempted else 0.0

    # --- pick the date column ---------------------------------------
    date_column, date_rates = _pick_date_column(df)
    freq = FrequencyInfo(has_time=False, label="unknown", suggested_m=12)
    if date_column:
        freq = _infer_frequency(parse_date_series(df[date_column]))

    # --- numeric candidates (excluding the date column) --------------
    numeric_candidates = [
        c for c, r in numeric_rates.items() if c != date_column and r >= 0.90
    ]
    flagged = {c: _is_flag(df[c]) for c in numeric_candidates}

    # Boolean-like *string* columns (Y/N, yes/no, True/False, T/F) are
    # flags too, even though they never enter numeric_candidates above.
    # Without this, every one of them falls into the "low-cardinality
    # string" bucket below and gets suggested as a group key instead of a
    # regressor — harmless with one such column, but a realistic file
    # with several flag columns (common at 15+ columns) multiplies the
    # number of distinct groups by 2 for each one, which is exactly the
    # kind of blowup that turns a few hundred thousand rows into millions
    # of tiny groups for every later groupby.
    string_flags = [
        c for c in df.columns
        if c != date_column and c not in numeric_candidates and _is_flag(df[c])
    ]

    def _range(col: str) -> float:
        valid = numeric_parsed[col].dropna()
        if valid.empty:
            return 0.0
        return float(valid.max() - valid.min())

    non_flag_numeric = [c for c in numeric_candidates if not flagged[c]]
    ranked = sorted(non_flag_numeric or numeric_candidates, key=_range, reverse=True)
    target_column = ranked[0] if ranked else None
    target_alternate = ranked[1] if len(ranked) > 1 else None

    # --- grouping keys: low-cardinality strings -----------------------
    group_keys: list[str] = []
    for col in df.columns:
        if col in (date_column, target_column):
            continue
        if col in numeric_candidates or col in string_flags:
            continue
        nunique = df[col].nunique(dropna=True)
        if 1 < nunique <= min(GROUP_KEY_MAX_UNIQUE_ABS, max(2, int(rows * GROUP_KEY_MAX_UNIQUE_RATIO))):
            group_keys.append(col)

    # --- regressors: remaining numerics/flags -------------------------
    regressors = [
        c for c in numeric_candidates if c != target_column
    ] + string_flags

    columns: list[ColumnInfo] = []
    for col in df.columns:
        series = df[col]
        non_empty = int(_non_empty_mask(series).sum())
        sample = ""
        non_null_vals = series.dropna()
        if not non_null_vals.empty:
            sample = str(non_null_vals.iloc[0])
        nunique = int(series.nunique(dropna=True))

        if col == date_column:
            kind = "datetime" if freq.has_time else "date"
            role = "date"
            confidence = round(date_rates[col] * 100, 1)
            parse_rate = date_rates[col]
        elif col == target_column:
            kind, role = "numeric", "target"
            confidence = None
            parse_rate = numeric_rates[col]
        elif col in regressors:
            if col in numeric_candidates:
                kind, role = "numeric", "regressor"
                confidence = None
                parse_rate = numeric_rates[col]
            else:
                # a boolean-like string (Y/N, yes/no, True/False) — not
                # numeric-parseable itself, but still a usable regressor
                # once Phase B coerces it to a real boolean.
                kind, role = "string", "regressor"
                confidence = None
                parse_rate = None
        elif col in group_keys:
            kind, role = "string", "group"
            confidence = None
            parse_rate = None
        else:
            kind = "numeric" if numeric_rates[col] >= 0.90 else "string"
            role = "ignore"
            confidence = None
            parse_rate = numeric_rates.get(col) if kind == "numeric" else None

        columns.append(
            ColumnInfo(
                name=col,
                sample=sample,
                kind=kind,
                nunique=nunique,
                non_empty=non_empty,
                parse_rate=parse_rate,
                suggested_role=role,
                confidence=confidence,
                is_flag=flagged.get(col, False) or col in string_flags,
                has_time=freq.has_time if col == date_column else False,
                frequency_label=freq.label if col == date_column else None,
            )
        )

    return RoleSuggestions(
        columns=columns,
        date_column=date_column,
        target_column=target_column,
        target_alternate=target_alternate,
        group_keys=group_keys,
        regressors=regressors,
        has_time=freq.has_time if date_column else False,
        frequency_label=freq.label if date_column else None,
        suggested_seasonal_period=freq.suggested_m if date_column else 12,
    )


@dataclass
class SeriesStats:
    n_series: int
    total_rows: int
    longest: int
    shortest: int
    below_floor: int
    floor: int


def compute_series_stats(
    df: pd.DataFrame,
    date_column: str,
    group_keys: list[str],
    floor: int,
) -> SeriesStats:
    if not date_column or date_column not in df.columns:
        return SeriesStats(0, len(df), 0, 0, 0, floor)

    valid_dates = parse_date_series(df[date_column]).notna()
    usable = df.loc[valid_dates]

    if not group_keys:
        n = len(usable)
        below = 1 if 0 < n < floor else 0
        return SeriesStats(
            n_series=1 if n else 0,
            total_rows=n,
            longest=n,
            shortest=n,
            below_floor=below,
            floor=floor,
        )

    sizes = usable.groupby(group_keys, dropna=False).size()
    if sizes.empty:
        return SeriesStats(0, 0, 0, 0, 0, floor)

    return SeriesStats(
        n_series=int(sizes.shape[0]),
        total_rows=int(sizes.sum()),
        longest=int(sizes.max()),
        shortest=int(sizes.min()),
        below_floor=int((sizes < floor).sum()),
        floor=floor,
    )
