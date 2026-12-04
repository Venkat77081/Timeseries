"""Phase B — structural cleaning (chats' step 6-9). None of these operations
learn parameters from the data, so they run on the whole dataset, before any
train/test split — unlike Phase C (imputation, outliers, scaling).
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass

import pandas as pd

from .freq import OFFSET_TO_PERIOD_ALIAS, alias_family, anchored_alias, grid_covers, infer_cadence

FAILURE_DECISION_THRESHOLD = 0.30  # >30% coercion failures needs a user decision
_CURRENCY_CHARS = "$€£¥₹"
_BOOL_TRUE = {"y", "yes", "true", "t", "1"}
_BOOL_FALSE = {"n", "no", "false", "f", "0"}
_RATE_NAME_HINTS = ("price", "rate", "pct", "percent", "avg", "average", "mean", "temp", "ratio", "margin")


# ============================================================== step 6
# Every column gets one of these "kinds" — the default ("auto") is chosen
# from the column's Phase A role, but the user can override any column to
# any kind, regardless of role (e.g. force a regressor to be read as text,
# or a group key as numeric).
KIND_OPTIONS = ["date", "numeric", "boolean", "category", "text", "drop"]
_DEFAULT_KIND_BY_ROLE = {"date": "date", "target": "numeric", "regressor": "numeric", "group": "category"}


@dataclass
class CoercionEntry:
    column: str
    role: str  # "date" | "target" | "group" | "regressor"
    kind: str  # the effective kind applied — one of KIND_OPTIONS
    before_dtype: str
    after_dtype: str
    sample_before: str
    sample_after: str
    failed: int
    attempted: int
    failed_pct: float
    blocking: bool  # must be resolved before "Apply cleaning" is allowed
    resolved: bool
    is_override: bool  # true if the user explicitly picked this kind (vs the role's default)
    note: str = ""


@dataclass
class CoercionResult:
    df: pd.DataFrame
    entries: list[CoercionEntry]
    dropped_columns: list[str]
    outstanding_blocking: int


def _non_empty_mask(series: pd.Series) -> pd.Series:
    return series.notna() & (series.astype(str).str.strip() != "")


_NULL_TOKENS = {"", "nan", "none", "null", "n/a", "na", "<na>"}
# Missing markers inside a flag column. `-` only counts here: in a numeric
# column it already fails coercion and is reported as a failed value.
_BOOL_MISSING = _NULL_TOKENS | {"-", "--"}
# Case-insensitive spellings, so the raw column can show each in a few
# cases (Y/y, TRUE/True/true); generous on purpose, still tiny.
_BOOL_MAX_SPELLINGS = 3 * len(_BOOL_TRUE | _BOOL_FALSE) + len(_BOOL_MISSING)


def coerce_numeric_series(series: pd.Series) -> tuple[pd.Series, int, int]:
    """Strip currency symbols, thousands separators, %, and parens-as-negative,
    then parse. Returns (numeric_series, failed_count, attempted_count).

    Fully vectorized (no per-cell Python calls) — this runs on every
    target/regressor column and needs to stay fast on large files (hundreds
    of thousands of rows), not just the small examples in the wireframe.
    """
    mask = _non_empty_mask(series)
    attempted = int(mask.sum())

    s = series.astype(str).str.strip()
    is_null_token = s.str.lower().isin(_NULL_TOKENS)

    neg_paren = s.str.startswith("(") & s.str.endswith(")") & (s.str.len() >= 2)
    s = s.mask(neg_paren, s.str.slice(1, -1).str.strip())

    # Separate non-regex str.replace calls, not one combined regex: on
    # pandas' Arrow-backed string dtype, regex=True falls back to a slow
    # per-element Python map, while regex=False for a fixed literal hits
    # a fast native path — measured ~2x slower combined-regex at this
    # scale even though it's fewer passes.
    for ch in _CURRENCY_CHARS:
        s = s.str.replace(ch, "", regex=False)
    s = s.str.replace("%", "", regex=False).str.replace(",", "", regex=False).str.strip()
    s = s.mask(is_null_token)

    numeric = pd.to_numeric(s, errors="coerce")
    numeric = numeric.mask(neg_paren & numeric.notna(), -numeric)
    failed = int((numeric.isna() & mask).sum())
    return numeric, failed, attempted


def try_boolean_series(series: pd.Series) -> pd.Series | None:
    """Y/N, yes/no, 1/0, T/F (any case) -> real booleans. Returns None if the
    column's value vocabulary isn't a recognized boolean pair.

    Checks cardinality first (cheap regardless of row count) before ever
    stringifying a value: this runs on every target/regressor column, and
    a high-cardinality one (a price, any continuous measurement) can have
    nearly as many unique values as rows — str(v) on every single one of
    them, just to conclude "too many uniques, not boolean", is real,
    avoidable cost at a few hundred thousand rows and multiple columns.
    """
    # The cap is the whole vocabulary plus the missing markers, not 2: a
    # real Promo_Flag carried 0/1/N/Y/no/yes/TRUE/FALSE and a bare `-`,
    # and a 0/1 column with a stray `-` or N/A beside its NULLs read as
    # three values. Both fell through -- one became a nine-way group key,
    # the other stayed numeric and step 7 summed two promo=1 rows into 2.
    uniq = series.dropna().unique()
    if not (0 < len(uniq) <= _BOOL_MAX_SPELLINGS):
        return None
    vals = {str(v).strip().lower() for v in uniq} - _BOOL_MISSING
    if not vals or not vals <= (_BOOL_TRUE | _BOOL_FALSE):
        return None

    # Vectorized instead of series.map(python_function): a per-row Python
    # call for every one of a few hundred thousand rows, times however
    # many boolean-shaped columns a file has, is the same class of
    # avoidable cost as everywhere else in this module. NaN safely stays
    # NaN here: "nan" (however a missing value stringifies) matches
    # neither vocabulary, so it's never coerced to True/False.
    lowered = series.astype(str).str.strip().str.lower()
    result = pd.Series(pd.NA, index=series.index, dtype="boolean")
    result = result.mask(lowered.isin(_BOOL_TRUE), True)
    result = result.mask(lowered.isin(_BOOL_FALSE), False)
    return result


# A UTC offset (or Z / UTC / GMT) at the end of a timestamp. It is only
# matched right after a time of day, so the "-05" of "2024-01-05" is never
# mistaken for an offset.
_UTC_OFFSET_RE = re.compile(
    r"(\d{1,2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?)\s*(?:Z|UTC|GMT|[+-]\d{2}(?::?\d{2})?)\s*$",
    re.IGNORECASE,
)


def strip_utc_offset(text: pd.Series) -> pd.Series:
    """Drop a trailing UTC offset from timestamp strings, keeping the wall
    clock time as written.

    pandas raises "Mixed timezones detected" -- even under
    errors="coerce" -- when some rows carry an offset and others don't, or
    when rows carry different offsets. A forecast is indexed on the local
    period anyway, so the offset is dropped rather than converted.
    Non-string columns (already datetime, numeric) pass through untouched.
    """
    if not (pd.api.types.is_object_dtype(text) or pd.api.types.is_string_dtype(text)):
        return text
    as_str = text.where(text.isna(), text.astype(str))
    return as_str.str.replace(_UTC_OFFSET_RE, r"\1", regex=True)


# Year-first rows (2021-04-01, 2021/04/01, with or without a time) are
# unambiguous, but pandas applies dayfirst=True to them anyway and returns
# 4 January. They are always read year-month-day.
_YEAR_FIRST = re.compile(r"^\s*\d{4}[-/.]\d{1,2}[-/.]\d{1,2}")


def _parse_dates(text: pd.Series, dayfirst: bool, mask: pd.Series) -> pd.Series:
    parsed = _parse_dates_one_order(text, dayfirst, mask)
    if not dayfirst:
        return parsed
    as_text = text.astype(str)
    year_first = as_text.str.match(_YEAR_FIRST) & mask
    if not year_first.any():
        return parsed
    rows = strip_utc_offset(text[year_first])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fixed = pd.to_datetime(rows, errors="coerce", format="ISO8601")
        missed = fixed.isna()
        if missed.any():
            fixed = fixed.copy()
            fixed[missed] = pd.to_datetime(rows[missed], errors="coerce", format="mixed", dayfirst=False)
    parsed = parsed.copy()
    parsed[year_first] = fixed
    return parsed


def _parse_dates_one_order(text: pd.Series, dayfirst: bool, mask: pd.Series) -> pd.Series:
    """Try pandas' fast single-format inference first — vectorized, and fine
    whenever the column actually uses one consistent format (the common
    case). Only fall back to `format="mixed"` (per-row format guessing, via
    dateutil) when the fast path leaves a real chunk of values unparsed —
    it's dramatically slower at scale, so isn't worth paying up front.
    `dayfirst=True` combined with `format="mixed"` in particular can be
    100x+ slower than `dayfirst=False` on the very same column, even when
    every value is unambiguous ISO-8601 — a pandas quirk, not a signal that
    the data actually needs the slow path."""
    text = strip_utc_offset(text)
    with warnings.catch_warnings():
        # We deliberately try both dayfirst=True and dayfirst=False on the
        # same column to see which one actually fits — pandas warning that
        # one of them doesn't match its own format guess is expected noise.
        warnings.simplefilter("ignore", UserWarning)
        fast = pd.to_datetime(text, errors="coerce", dayfirst=dayfirst)
    attempted = int(mask.sum())
    fast_failed = int((fast.isna() & mask).sum())
    if attempted == 0 or fast_failed / attempted <= 0.05:
        if fast_failed:
            # The fast path infers ONE format from the leading rows; a few
            # rows written differently (a stray "T00:00:00" after its offset
            # was stripped) come back NaT. Re-read only those rows per-row --
            # cheap, since there are few of them.
            missed = fast.isna() & mask
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                fast = fast.copy()
                fast[missed] = pd.to_datetime(text[missed], errors="coerce", dayfirst=dayfirst,
                                              format="mixed")
        return fast
    return pd.to_datetime(text, errors="coerce", dayfirst=dayfirst, format="mixed")


def _score_date_parse(parsed: pd.Series, mask: pd.Series) -> tuple[int, float, int]:
    """(monotonic, consistency, failed) — higher monotonic/consistency and
    lower failed is a better parse."""
    valid = parsed.dropna().sort_values()
    failed = int((parsed.isna() & mask).sum())
    if len(valid) >= 3:
        diffs = valid.diff().dropna().dt.total_seconds()
        consistency = 1.0 - min(1.0, (diffs.std() / diffs.mean())) if diffs.mean() else 0.0
        monotonic = 1 if (parsed.dropna().is_monotonic_increasing or parsed.dropna().is_monotonic_decreasing) else 0
    else:
        consistency, monotonic = 0.0, 0
    return monotonic, round(consistency, 4), failed


# d/m/yyyy, m/d/yyyy, and the 2-digit-year forms -- the only shapes where
# the first two fields can be swapped. ISO and anything else is unambiguous
# and is deliberately not matched here.
_AMBIGUOUS_DMY = re.compile(r"^\s*(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})\s*$")


def field_order_evidence(text: pd.Series) -> tuple[int, int]:
    """(rows that can only be day-first, rows that can only be month-first).

    A field above 12 cannot be a month, so it pins the order for that row.
    Both counts non-zero means the column mixes the two orders.
    """
    matches = text.astype(str).str.extract(_AMBIGUOUS_DMY, expand=True).dropna()
    if matches.empty:
        return 0, 0
    first = pd.to_numeric(matches[0], errors="coerce")
    second = pd.to_numeric(matches[1], errors="coerce")
    return int((first > 12).sum()), int((second > 12).sum())


def _field_order_hint(text: pd.Series) -> str | None:
    """Read the field order off the digits, not off whether parsing threw.

    This is the only reliable signal, and the reason is `format="mixed"`:
    it parses each row on its own, so on a dd-mm-yyyy column it silently
    reads `13-01-2024` as 13 January (month 13 being impossible) and
    `12-08-2025` as 8 December -- two different orders inside one column,
    and *zero* parse failures to show for it. Any rule that scores a parse
    by how many values failed will therefore prefer the scrambled reading,
    which is how a clean 600-row daily file became 708 days with 108
    invented gaps, phantom outages and a phantom level shift.

    Returns "dd/mm", "mm/dd", or None when the column cannot say -- either
    because no row breaks the tie, or because rows disagree.
    """
    day_rows, month_rows = field_order_evidence(text)
    day_first, month_first = day_rows > 0, month_rows > 0
    if day_first and month_first:
        return None      # the column contradicts itself; let scoring decide
    if day_first:
        return "dd/mm"
    if month_first:
        return "mm/dd"
    return None          # every row is genuinely ambiguous


AMBIGUITY_SAMPLE = 2000


def _spacing_score(parsed: pd.Series) -> tuple[int, float]:
    """(-failed, regularity) of a set of DISTINCT dates. Regularity is how
    even the gaps between consecutive dates are (1 = perfectly even).
    Distinct and sorted, so panel data -- the same dates once per series,
    nowhere near monotonic as a column -- is judged on its calendar."""
    failed = int(parsed.isna().sum())
    valid = pd.Series(parsed.dropna().unique()).sort_values()
    if len(valid) < 3:
        return -failed, 0.0
    gaps = valid.diff().dropna().dt.total_seconds()
    mean = gaps.mean()
    regularity = 1.0 - min(1.0, gaps.std() / mean) if mean else 0.0
    return -failed, round(float(regularity), 4)


def _ambiguous_tie_break(text: pd.Series) -> str | None:
    """"dd/mm", "mm/dd" or None, for a column whose digits never settle it.

    Decided on up to AMBIGUITY_SAMPLE distinct d/m-shaped values, so a
    60k-row file costs the same as a 2k-row one; the caller then parses
    the column once in the chosen order. Ties stay with mm/dd, which is
    what this module has always defaulted to."""
    distinct = pd.Series(text.astype(str).unique())
    distinct = distinct[distinct.str.match(_AMBIGUOUS_DMY)]
    if len(distinct) < 3:
        return None
    sample = distinct.iloc[:AMBIGUITY_SAMPLE].reset_index(drop=True)
    every = pd.Series(True, index=sample.index)
    month_first = _spacing_score(_parse_dates(sample, False, every))
    day_first = _spacing_score(_parse_dates(sample, True, every))
    if day_first > month_first:
        return "dd/mm"
    return "mm/dd"


def _resolve_date_column(series: pd.Series) -> tuple[pd.Series, str, int]:
    """Test dd/mm vs mm/dd (also handles 2-digit years, which pd.to_datetime
    resolves on its own) and pick whichever produces a more monotonic, more
    evenly-spaced sequence — that's the one that's actually a consistent
    calendar, not a coincidence of ambiguous dates parsing."""
    mask = _non_empty_mask(series)
    attempted = int(mask.sum())
    text = series.astype(str)

    # Ask the digits first. When some row has a field above 12 the order is
    # not a judgement call, and neither the fast path's failure count nor
    # the monotonicity score is allowed to overrule it.
    hint = _field_order_hint(text[mask]) if attempted else None
    if hint is not None:
        parsed = _parse_dates(text, hint == "dd/mm", mask)
        return parsed, hint, int((parsed.isna() & mask).sum())

    parsed_a = _parse_dates(text, False, mask)
    monotonic_a, consistency_a, failed_a = _score_date_parse(parsed_a, mask)

    # The common case — a format that isn't actually dd/mm-ambiguous (ISO,
    # or just no rows where day/month could be swapped) — needs no
    # disambiguation at all: skip trying dayfirst=True, which for reasons
    # that look like a pandas/environment quirk around passing
    # dayfirst=True at all (reproducible: identical for dayfirst=False)
    # can be 100x+ slower even when it wouldn't change the outcome.
    #
    # Gate this on the parse failure rate alone, NOT monotonicity: with
    # group keys, this column is many series concatenated (each store's
    # own date range starting over), so it's normal for the whole column
    # to be far from globally monotonic even though every value parsed
    # correctly. Requiring monotonicity here meant this fast path never
    # actually fired for realistic grouped/panel data — exactly the data
    # this app is built around — silently falling through to the slow
    # path on every real multi-series upload.
    if attempted == 0 or (failed_a / attempted) <= 0.02:
        # mm/dd parsed cleanly -- but on a column where EVERY row could be
        # either order (01-02-2010 for 1 February) it would: monthly
        # dd-mm data then reads as twelve consecutive January days and the
        # cadence probe calls the file daily. Ask the shape of the dates.
        if attempted and _ambiguous_tie_break(text[mask]) == "dd/mm":
            parsed_b = _parse_dates(text, True, mask)
            return parsed_b, "dd/mm", int((parsed_b.isna() & mask).sum())
        return parsed_a, "mm/dd", failed_a

    parsed_b = _parse_dates(text, True, mask)
    monotonic_b, consistency_b, failed_b = _score_date_parse(parsed_b, mask)

    score_a = (monotonic_a, consistency_a, -failed_a)
    score_b = (monotonic_b, consistency_b, -failed_b)
    if score_b > score_a:
        return parsed_b, "dd/mm", failed_b
    return parsed_a, "mm/dd", failed_a


def date_field_order(series: pd.Series) -> str:
    """"dd/mm" or "mm/dd" -- which way this column's first two fields read.

    Recorded in the exported bundle so a deployed model reads a new file
    the same way it read the file it was trained on, instead of letting
    pandas re-guess from whatever the new file's first row happens to be.
    """
    return _resolve_date_column(series)[1]


def parse_date_series(series: pd.Series) -> pd.Series:
    """Parse a date column the one way this app parses date columns.

    Every caller that reads dates off the *raw* upload goes through here,
    so Phase A's role suggestion, the frequency probe and Phase B's actual
    coercion cannot disagree about whether `12-08-2025` is August or
    December. They disagreeing is not hypothetical -- it is the bug this
    function was extracted to close.
    """
    return _resolve_date_column(series)[0]


def _default_agg_func(col_name: str, series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "max"
    name = col_name.lower()
    if any(hint in name for hint in _RATE_NAME_HINTS):
        return "mean"
    return "sum"


def _dtype_label(series: pd.Series) -> str:
    sample = ""
    non_null = series.dropna()
    if not non_null.empty:
        sample = str(non_null.iloc[0])
    return f'{series.dtype} "{sample}"' if sample else str(series.dtype)


def _apply_kind(series: pd.Series, kind: str, try_bool_first: bool) -> tuple[pd.Series | None, str, int, int, str]:
    """Convert `series` to `kind`. Returns (result, after_dtype_label, failed,
    attempted, note). `result` is None for kind == "drop"."""
    attempted = int(_non_empty_mask(series).sum())

    if kind == "date":
        parsed, dayfirst_label, failed = _resolve_date_column(series)
        # Say which evidence decided it. "monotonic, consistent spacing"
        # was printed even when the order came from a field above 12,
        # which is a stronger and completely different reason.
        present = series.astype(str)[_non_empty_mask(series)]
        forced = _field_order_hint(present)
        day_rows, month_rows = field_order_evidence(present)
        if day_rows and month_rows:
            # The column contradicts itself; claiming "consistent spacing"
            # would assert a consistency it does not have.
            why = (f"column mixes both orders: {day_rows} rows can only be day-first, "
                   f"{month_rows} can only be month-first")
        elif forced == dayfirst_label:
            why = "a field above 12 can only be a day"
        else:
            why = "monotonic, consistent spacing"
        return parsed, f"datetime64 ({dayfirst_label})", failed, attempted, f"{dayfirst_label} chosen ({why})"

    if kind == "numeric":
        if try_bool_first:
            as_bool = try_boolean_series(series)
            if as_bool is not None:
                return as_bool, "bool", 0, attempted, "looked boolean (Y/N, yes/no, 1/0, T/F) — mapped to True/False"
        numeric, failed, attempted = coerce_numeric_series(series)
        return numeric, str(numeric.dtype), failed, attempted, "strips currency symbols, thousands separators, %, and (1,234) -> -1234"

    if kind == "boolean":
        as_bool = try_boolean_series(series)
        if as_bool is not None:
            return as_bool, "bool", 0, attempted, "Y/N, yes/no, 1/0, T/F -> True/False"
        # Not a recognized boolean vocabulary (e.g. free text) -- "has a
        # value" is a more defensible universal truthy heuristic than
        # guessing which arbitrary words count as true.
        mask = _non_empty_mask(series)
        result = mask.astype("boolean")
        return result, "bool (best-effort)", 0, attempted, "vocabulary wasn't a clean Y/N-style pair — treated any non-empty value as True"

    if kind == "category":
        return series.astype("category"), f"category ({series.nunique()} uniques)", 0, attempted, ""

    if kind == "text":
        return series.astype(str), "object (text)", 0, attempted, ""

    if kind == "drop":
        return None, "(dropped)", 0, attempted, ""

    raise ValueError(f"unknown dtype kind: {kind}")


def coerce_dtypes(
    df: pd.DataFrame,
    date_column: str,
    target_column: str,
    group_keys: list[str],
    regressors: list[str],
    decisions: dict[str, str] | None = None,
) -> CoercionResult:
    """Resolve every confirmed column to a dtype. Each column defaults to
    the kind implied by its Phase A role (date/numeric/category), but
    `decisions` can override any column to any kind in KIND_OPTIONS,
    regardless of role — e.g. force a regressor to stay text, or a group
    key to be read as numeric."""
    decisions = decisions or {}
    out = df.copy()
    entries: list[CoercionEntry] = []
    dropped: list[str] = []

    role_by_col: dict[str, str] = {}
    if date_column:
        role_by_col[date_column] = "date"
    if target_column:
        role_by_col[target_column] = "target"
    for k in group_keys:
        role_by_col[k] = "group"
    for r in regressors:
        role_by_col[r] = "regressor"

    for col in out.columns:
        role = role_by_col.get(col)
        if role is None:
            continue  # not a confirmed column — run_cleaning_pipeline already filters these out

        override = decisions.get(col)
        is_override = bool(override) and override != "auto"
        kind = override if is_override else _DEFAULT_KIND_BY_ROLE[role]

        before = _dtype_label(out[col])
        try_bool_first = (not is_override) and role in ("target", "regressor")
        result, after_dtype, failed, attempted, note = _apply_kind(out[col], kind, try_bool_first)

        if kind == "drop":
            out = out.drop(columns=[col])
            dropped.append(col)
            sample_after = ""
        else:
            out[col] = result
            non_null = result.dropna() if result is not None else None
            sample_after = str(non_null.iloc[0]) if non_null is not None and len(non_null) else ""

        failed_pct = round(100 * failed / attempted, 1) if attempted else 0.0
        needs_decision = attempted > 0 and (failed / attempted) > FAILURE_DECISION_THRESHOLD and kind != "drop"
        resolved = is_override or not needs_decision

        entries.append(
            CoercionEntry(
                column=col, role=role, kind=kind,
                before_dtype=before, after_dtype=after_dtype,
                sample_before=before.split('"')[-2] if '"' in before else "",
                sample_after=sample_after,
                failed=failed, attempted=attempted, failed_pct=failed_pct,
                blocking=needs_decision, resolved=resolved, is_override=is_override,
                note=note,
            )
        )

    outstanding = sum(1 for e in entries if e.blocking and not e.resolved)
    return CoercionResult(df=out, entries=entries, dropped_columns=dropped, outstanding_blocking=outstanding)


# ============================================================== step 7
@dataclass
class DuplicatesResult:
    df: pd.DataFrame
    identical_dropped: int
    rows_before_agg: int
    rows_after_agg: int
    had_group_duplicates: bool
    agg_plan: dict[str, str]
    group_keys: list[str]


def resolve_duplicates(
    df: pd.DataFrame,
    date_column: str,
    group_keys: list[str],
    agg_overrides: dict[str, str] | None = None,
) -> DuplicatesResult:
    agg_overrides = agg_overrides or {}

    before = len(df)
    deduped = df.drop_duplicates(keep="first")
    identical_dropped = before - len(deduped)

    subset_keys = [k for k in [date_column, *group_keys] if k]
    if not subset_keys:
        return DuplicatesResult(deduped, identical_dropped, len(deduped), len(deduped), False, {}, group_keys)

    dup_mask = deduped.duplicated(subset=subset_keys, keep=False)
    if not dup_mask.any():
        return DuplicatesResult(deduped, identical_dropped, len(deduped), len(deduped), False, {}, group_keys)

    agg_cols = [c for c in deduped.columns if c not in subset_keys]
    agg_plan = {c: agg_overrides.get(c, _default_agg_func(c, deduped[c])) for c in agg_cols}
    rows_before_agg = len(deduped)
    grouped = deduped.groupby(subset_keys, as_index=False, dropna=False, observed=True).agg(agg_plan)
    return DuplicatesResult(
        df=grouped,
        identical_dropped=identical_dropped,
        rows_before_agg=rows_before_agg,
        rows_after_agg=len(grouped),
        had_group_duplicates=True,
        agg_plan=agg_plan,
        group_keys=group_keys,
    )


# ============================================================== step 8
# A single stray date (a mistyped year, a "9999-12-31" no-end-date sentinel)
# can make a group's min-to-max span cover centuries. asfreq-ing that at
# even an hourly alias would try to materialize millions of periods and
# hang. Cap it: a group whose full calendar index would blow past this many
# periods is left un-reindexed (sorted, but gaps stay implicit) instead.
# Approximate seconds-per-period, used only to *estimate* the period count
# from the span cheaply — never to materialize the range just to measure it.
MAX_PERIODS_PER_GROUP = 500_000
_ALIAS_APPROX_SECONDS = {
    "h": 3600, "D": 86400, "W-MON": 7 * 86400,
    "MS": 30 * 86400, "QS": 91 * 86400, "YS": 365 * 86400,
}
# Any anchoring (ME, W-FRI, QE-NOV, ...) is looked up via its family's base alias.
_FAMILY_BASE_ALIAS = {"h": "h", "D": "D", "W": "W-MON", "M": "MS", "Q": "QS", "Y": "YS"}


def _estimate_period_count(span_seconds: float, alias: str) -> float:
    base = _FAMILY_BASE_ALIAS.get(alias_family(alias))
    return span_seconds / _ALIAS_APPROX_SECONDS.get(base, 86400) + 1


@dataclass
class FrequencyResult:
    df: pd.DataFrame
    alias: str | None
    label: str
    agreement: float
    is_irregular: bool
    missing_periods: int
    coverage_start: str | None
    coverage_end: str | None
    recent_bars: list[bool]  # True = period has data, False = gap (most-recent last)
    oversized_groups_skipped: int = 0


def sort_index_infer_frequency(
    df: pd.DataFrame,
    date_column: str,
    group_keys: list[str],
    freq_override: str | None = None,
) -> FrequencyResult:
    working = df.dropna(subset=[date_column]).copy()
    working[date_column] = pd.to_datetime(working[date_column])

    unique_dates = working[date_column].drop_duplicates().sort_values()
    cadence = infer_cadence(unique_dates)
    # An override names a cadence ("MS"), not where the dates sit: anchor
    # it the same way infer_cadence anchors its own alias.
    alias = anchored_alias(unique_dates, freq_override) if freq_override else cadence.alias
    is_irregular = alias is None or (freq_override is None and cadence.agreement < 0.90)

    sort_cols = [*group_keys, date_column] if group_keys else [date_column]

    if is_irregular or not alias:
        sorted_df = working.sort_values(sort_cols)
        return FrequencyResult(
            df=sorted_df, alias=None, label=cadence.label, agreement=round(cadence.agreement, 3),
            is_irregular=True, missing_periods=0,
            coverage_start=str(unique_dates.min().date()) if len(unique_dates) else None,
            coverage_end=str(unique_dates.max().date()) if len(unique_dates) else None,
            recent_bars=[],
        )

    pieces = []
    missing_total = 0
    oversized_skipped = 0
    groups = working.groupby(group_keys, dropna=False, observed=True) if group_keys else [(None, working)]
    for key, g in groups:
        g = g.sort_values(date_column).set_index(date_column)
        if len(g.index) < 1:
            continue
        span_seconds = (g.index.max() - g.index.min()).total_seconds()
        est_periods = _estimate_period_count(span_seconds, alias)
        if est_periods <= MAX_PERIODS_PER_GROUP and not grid_covers(g.index, alias):
            # Dates off the grid (a monthly series on the 15th): reindexing
            # would replace them with NaN rows. Keep the rows as they are.
            g2 = g
        elif est_periods > MAX_PERIODS_PER_GROUP:
            # A date far outside the series' real range (bad data, a sentinel
            # like 9999-12-31) — don't try to materialize that whole span.
            oversized_skipped += 1
            g2 = g
        else:
            full_idx = pd.date_range(g.index.min(), g.index.max(), freq=alias)
            before_n = len(g)
            g2 = g.reindex(full_idx)
            missing_total += len(g2) - before_n
        if group_keys:
            key_vals = key if isinstance(key, tuple) else (key,)
            for k, v in zip(group_keys, key_vals):
                g2[k] = v
        g2.index.name = date_column
        pieces.append(g2.reset_index())

    combined = pd.concat(pieces, ignore_index=True) if pieces else working.iloc[0:0]
    combined = combined.sort_values(sort_cols).reset_index(drop=True)

    # A compact "does this calendar period have any data" bar strip across
    # the most recent handful of periods, mirroring the wireframe's gap
    # visualization (dashed bars = missing periods). The candidate periods
    # come straight from the data's own distinct timestamps (never a
    # synthetic pd.date_range over the full span — that can still be huge
    # even when an oversized group was left un-reindexed above), and the
    # presence check runs only on the tiny slice matching those few
    # periods — not a groupby(date_column).apply(...) over every period in
    # the file, which is what actually hangs on a large ungrouped series.
    recent_bars: list[bool] = []
    if len(combined):
        recent_periods = sorted(combined[date_column].dropna().unique())[-9:]
        non_date_cols = [c for c in combined.columns if c not in (date_column, *group_keys)]
        subset = combined[combined[date_column].isin(recent_periods)]
        if non_date_cols and len(subset):
            presence = subset.groupby(date_column, observed=True)[non_date_cols].apply(
                lambda g: bool(g.notna().any().any())
            )
        else:
            presence = pd.Series(True, index=pd.Index(subset[date_column].unique()))
        recent_bars = [bool(presence.get(p, False)) for p in recent_periods]

    return FrequencyResult(
        df=combined, alias=alias, label=cadence.label, agreement=round(cadence.agreement, 3),
        is_irregular=False, missing_periods=int(missing_total),
        coverage_start=str(combined[date_column].min().date()) if len(combined) else None,
        coverage_end=str(combined[date_column].max().date()) if len(combined) else None,
        recent_bars=recent_bars,
        oversized_groups_skipped=oversized_skipped,
    )


# ============================================================== step 9
@dataclass
class TruncateResult:
    df: pd.DataFrame
    applied: bool
    last_usable_period: str | None
    elapsed_pct: float
    rows_before: int
    rows_after: int
    series_before: int
    series_after: int
    today: str
    reason: str = ""


def _format_period_label(period: pd.Period, period_alias: str) -> str:
    if period_alias == "M":
        return period.strftime("%b %Y")
    if period_alias.startswith("Q"):
        return f"Q{period.quarter} {period.year}"
    if period_alias.startswith(("Y", "A")):
        return str(period.year)
    if period_alias.startswith("W-"):
        return f"week of {period.start_time.date()}"
    if period_alias == "h":
        return period.start_time.strftime("%Y-%m-%d %H:00")
    return str(period.start_time.date())


def truncate_incomplete_period(
    df: pd.DataFrame,
    date_column: str,
    group_keys: list[str],
    alias: str | None,
    truncate: bool = True,
    now: pd.Timestamp | None = None,
) -> TruncateResult:
    now = now or pd.Timestamp.now()
    rows_before = len(df)
    series_before = df[group_keys].drop_duplicates().shape[0] if group_keys else (1 if rows_before else 0)

    if not alias or alias not in OFFSET_TO_PERIOD_ALIAS or df.empty:
        return TruncateResult(
            df=df, applied=False, last_usable_period=None, elapsed_pct=0.0,
            rows_before=rows_before, rows_after=rows_before, series_before=series_before,
            series_after=series_before, today=str(now.date()),
            reason="irregular series — no fixed period to check",
        )

    period_alias = OFFSET_TO_PERIOD_ALIAS[alias]
    last_date = df[date_column].max()
    period = pd.Period(last_date, freq=period_alias)
    period_start, period_end = period.start_time, period.end_time

    if not (period_start <= now <= period_end):
        return TruncateResult(
            df=df, applied=False, last_usable_period=_format_period_label(period, period_alias), elapsed_pct=100.0,
            rows_before=rows_before, rows_after=rows_before, series_before=series_before,
            series_after=series_before, today=str(now.date()),
            reason="last period is already complete",
        )

    elapsed_pct = round(100 * (now - period_start) / (period_end - period_start), 1)
    prev_period_label = _format_period_label(period - 1, period_alias)

    if not truncate:
        return TruncateResult(
            df=df, applied=False, last_usable_period=prev_period_label, elapsed_pct=elapsed_pct,
            rows_before=rows_before, rows_after=rows_before, series_before=series_before,
            series_after=series_before, today=str(now.date()), reason="truncation turned off",
        )

    truncated = df[df[date_column] < period_start]
    rows_after = len(truncated)
    series_after = truncated[group_keys].drop_duplicates().shape[0] if group_keys else (1 if rows_after else 0)

    return TruncateResult(
        df=truncated, applied=True, last_usable_period=prev_period_label,
        elapsed_pct=elapsed_pct, rows_before=rows_before, rows_after=rows_after,
        series_before=series_before, series_after=series_after, today=str(now.date()),
    )


# ============================================================== orchestration
@dataclass
class CleaningReport:
    coercion: CoercionResult
    duplicates: DuplicatesResult
    frequency: FrequencyResult
    truncate: TruncateResult
    outstanding: int
    final_df: pd.DataFrame


def run_cleaning_pipeline(
    df: pd.DataFrame,
    date_column: str,
    target_column: str,
    group_keys: list[str],
    regressors: list[str],
    dtype_decisions: dict[str, str] | None = None,
    agg_overrides: dict[str, str] | None = None,
    freq_override: str | None = None,
    truncate: bool = True,
) -> CleaningReport:
    # Work only with the confirmed columns from Phase A — everything else
    # was already marked "Ignore" and never should have made it this far.
    keep_cols = [c for c in [date_column, target_column, *group_keys, *regressors] if c and c in df.columns]
    working = df[keep_cols].copy()

    coercion = coerce_dtypes(working, date_column, target_column, group_keys, regressors, dtype_decisions)
    live_group_keys = [k for k in group_keys if k in coercion.df.columns]
    live_regressors = [k for k in regressors if k in coercion.df.columns]

    dup = resolve_duplicates(coercion.df, date_column, live_group_keys, agg_overrides)
    freq = sort_index_infer_frequency(dup.df, date_column, live_group_keys, freq_override)
    trunc = truncate_incomplete_period(freq.df, date_column, live_group_keys, freq.alias, truncate)

    return CleaningReport(
        coercion=coercion, duplicates=dup, frequency=freq, truncate=trunc,
        outstanding=coercion.outstanding_blocking, final_df=trunc.df,
    )
