"""Phase F — ML feature engineering (steps 22-27). ML branch only: skipped
entirely when the eligible set from Phase E2 is classical-only.

Scope note (mirrors the same simplification already documented for Phase
E's variance/seasonality steps): this app has no rolling-origin CV loop
(Phase G isn't built), so "the current training fold" is the single
chronological train/validation split step 12 already produced, not one of
several CV folds. Everything below is still fitted on TRAIN rows only and
discarded afterward -- the fold-vs-production transformer distinction the
spec draws (step 27) is real, just with one fold instead of several.

No scipy/statsmodels/scikit-learn in this project's dependencies (the
established convention from every earlier phase): the OLS trend fit reuses
variance.py's from-scratch simple regression, and step 26.4's "mutual
information / model-based / permutation importance" feature selection is
replaced here by a fold-train-only Pearson-correlation-with-target filter.
That is a filter method, not any of the three the spec names, and it is
weaker than all of them -- it sees monotone linear association and nothing
else. It is not a stand-in that will later become the real thing: see
`select_features` for why the original justification (no fitted model
available) no longer holds and the filter stayed anyway.
The one genuinely new dependency is the `holidays` library (step 23.2 needs
a real calendar, not a hand-maintained date list).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

try:
    import holidays as holidays_lib
except ImportError:  # pragma: no cover - exercised only if the dependency is missing
    holidays_lib = None

from .variance import _ols_slope

FORECAST_STRATEGIES = ["direct", "recursive"]
DEFAULT_FORECAST_STRATEGY = "direct"

MODEL_FAMILIES = ["linear", "tree"]
# LightGBM and CatBoost were added to the shortlist without being added
# here, so anything asking "which feature families does this series need"
# could not see them: a series whose only ML models were those two read as
# classical-only and got no features built at all. They are gradient
# boosted trees and want exactly what the other trees want.
FAMILY_MODELS = {"linear": ["Linear/Ridge/Lasso"],
                 "tree": ["RandomForest", "XGBoost", "LightGBM", "CatBoost"]}
FAMILY_LIBRARY = {"linear": "numpy (from-scratch OLS) -- see README for why not scikit-learn", "tree": "n/a -- trees don't need scaling"}

LINEAR_CORR_PRUNE_THRESHOLD = 0.95
TREE_CORR_PRUNE_THRESHOLD = 0.995  # "lighter pruning" for trees, per spec 26.2
VIF_THRESHOLD = 10.0  # conventional "high multicollinearity" cutoff (5 is the stricter alternative)
NEAR_ZERO_VARIANCE_SHARE = 0.99  # 99%+ one value
ROLLING_STATS = ["mean", "std", "min", "max", "median"]

# Curated, bounded named-holiday shortlist -- checked for presence in
# whatever country/subdivision calendar the user picks, rather than
# auto-generating one column per entry the holidays library happens to
# define (which is how "hundreds of holiday columns" happens).
NAMED_HOLIDAY_HINTS = ["New Year", "Christmas", "Thanksgiving", "Independence Day", "Labor Day"]

# Black Friday / Cyber Monday are derived relative to the US Thanksgiving
# date (the day after / the Monday after) rather than a fixed date list,
# per the spec's own reasoning in 23.2 -- so they're only generated when
# the selected country actually carries a "Thanksgiving" holiday to anchor
# on. Singles' Day (Nov 11) is a fixed calendar rule, generated regardless.
CUSTOM_EVENT_ANCHOR_COUNTRY = "US"


@dataclass
class FeatureCandidate:
    group: str  # "calendar" | "holidays" | "target_lags" | "rolling" | "exogenous" | "detrending"
    name: str
    how: str
    library: str
    status: str  # "kept" | "pruned" | "skipped" | "rejected" | "excluded" | "applied"
    reason: str = ""


# ============================================================== 23.1 calendar
_CALENDAR_SPECS = {
    "hourly": [
        ("hour", lambda idx: idx.hour, "index.hour", "pandas"),
        ("dayofweek", lambda idx: idx.dayofweek, "index.dayofweek", "pandas"),
        ("is_weekend", lambda idx: (idx.dayofweek >= 5).astype(int), "dayofweek >= 5", "pandas"),
        ("day", lambda idx: idx.day, "index.day", "pandas"),
        ("month", lambda idx: idx.month, "index.month", "pandas"),
        ("sin_hour", lambda idx: np.sin(2 * np.pi * idx.hour / 24), "sin(2π × hour / 24)", "numpy"),
        ("cos_hour", lambda idx: np.cos(2 * np.pi * idx.hour / 24), "cos(2π × hour / 24)", "numpy"),
        ("sin_dow", lambda idx: np.sin(2 * np.pi * idx.dayofweek / 7), "sin(2π × dow / 7)", "numpy"),
        ("cos_dow", lambda idx: np.cos(2 * np.pi * idx.dayofweek / 7), "cos(2π × dow / 7)", "numpy"),
    ],
    "daily": [
        ("dayofweek", lambda idx: idx.dayofweek, "index.dayofweek", "pandas"),
        ("day", lambda idx: idx.day, "index.day", "pandas"),
        ("dayofyear", lambda idx: idx.dayofyear, "index.dayofyear", "pandas"),
        ("week", lambda idx: idx.isocalendar().week.astype(int).to_numpy(), "index.isocalendar().week", "pandas"),
        ("month", lambda idx: idx.month, "index.month", "pandas"),
        ("is_weekend", lambda idx: (idx.dayofweek >= 5).astype(int), "dayofweek >= 5", "pandas"),
        ("is_month_start", lambda idx: idx.is_month_start.astype(int), "index.is_month_start", "pandas"),
        ("is_month_end", lambda idx: idx.is_month_end.astype(int), "index.is_month_end", "pandas"),
        ("sin_dow", lambda idx: np.sin(2 * np.pi * idx.dayofweek / 7), "sin(2π × dow / 7)", "numpy"),
        ("cos_dow", lambda idx: np.cos(2 * np.pi * idx.dayofweek / 7), "cos(2π × dow / 7)", "numpy"),
        ("sin_dayofyear", lambda idx: np.sin(2 * np.pi * idx.dayofyear / 365.25), "sin(2π × doy / 365.25)", "numpy"),
        ("cos_dayofyear", lambda idx: np.cos(2 * np.pi * idx.dayofyear / 365.25), "cos(2π × doy / 365.25)", "numpy"),
    ],
    "weekly": [
        ("week", lambda idx: idx.isocalendar().week.astype(int).to_numpy(), "index.isocalendar().week", "pandas"),
        ("month", lambda idx: idx.month, "index.month", "pandas"),
        ("quarter", lambda idx: idx.quarter, "index.quarter", "pandas"),
        ("year", lambda idx: idx.year, "index.year", "pandas"),
        ("sin_week", lambda idx: np.sin(2 * np.pi * idx.isocalendar().week.astype(int).to_numpy() / 52), "sin(2π × week / 52)", "numpy"),
        ("cos_week", lambda idx: np.cos(2 * np.pi * idx.isocalendar().week.astype(int).to_numpy() / 52), "cos(2π × week / 52)", "numpy"),
    ],
    "monthly": [
        ("month", lambda idx: idx.month, "index.month", "pandas"),
        ("quarter", lambda idx: idx.quarter, "index.quarter", "pandas"),
        ("year", lambda idx: idx.year, "index.year", "pandas"),
        ("sin_month", lambda idx: np.sin(2 * np.pi * idx.month / 12), "sin(2π × month / 12)", "numpy"),
        ("cos_month", lambda idx: np.cos(2 * np.pi * idx.month / 12), "cos(2π × month / 12)", "numpy"),
    ],
    "quarterly": [
        ("quarter", lambda idx: idx.quarter, "index.quarter", "pandas"),
        ("year", lambda idx: idx.year, "index.year", "pandas"),
    ],
    "yearly": [
        ("year", lambda idx: idx.year, "index.year", "pandas"),
    ],
}


def generate_calendar_features(dates: pd.Series, frequency_label: str) -> tuple[pd.DataFrame, list[FeatureCandidate]]:
    # idx (a DatetimeIndex) is only for date arithmetic -- the returned
    # frame keeps `dates`' own positional index, so it lines up row-for-row
    # with every other candidate group when they're all concat'd together.
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    row_index = dates.index
    specs = _CALENDAR_SPECS.get(frequency_label)
    if not specs:
        return pd.DataFrame(index=row_index), [
            FeatureCandidate("calendar", "(none)", f"frequency '{frequency_label}' has no defined calendar candidates", "-", "skipped",
                              "Irregular or unrecognised cadence -- generating calendar features here would just encode noise.")
        ]
    out = {}
    candidates = []
    for name, fn, how, lib in specs:
        out[name] = np.asarray(fn(idx))
        candidates.append(FeatureCandidate("calendar", name, how, lib, "generated"))
    return pd.DataFrame(out, index=row_index), candidates


# ============================================================== 23.2 holidays
def _thanksgiving_dates(cal: dict) -> dict[int, "pd.Timestamp"]:
    out = {}
    for d, name in cal.items():
        if "thanksgiving" in name.lower():
            out[d.year] = pd.Timestamp(d)
    return out


def generate_holiday_features(
    dates: pd.Series, frequency_label: str, country: str, subdiv: str | None,
) -> tuple[pd.DataFrame, list[FeatureCandidate]]:
    # As in generate_calendar_features: idx is for date arithmetic only,
    # row_index (dates' own positional index) is what the output frame
    # uses, so every candidate group concat's together row-for-row.
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    row_index = dates.index
    if holidays_lib is None or not country or frequency_label not in ("hourly", "daily", "weekly", "monthly", "quarterly"):
        return pd.DataFrame(index=row_index), [
            FeatureCandidate("holidays", "(none)", "no calendar library or unsupported frequency", "holidays", "skipped")
        ]

    start_year, end_year = int(idx.min().year), int(idx.max().year) + 2  # +2 covers the forecast horizon
    try:
        cal = holidays_lib.country_holidays(country, subdiv=subdiv or None, years=range(start_year, end_year + 1))
    except (NotImplementedError, KeyError):
        return pd.DataFrame(index=row_index), [
            FeatureCandidate("holidays", "(none)", f"country '{country}' not supported by the holidays library", "holidays", "skipped")
        ]
    cal_dict = dict(cal)
    holiday_dates = pd.DatetimeIndex(sorted(cal_dict.keys()))

    out: dict[str, np.ndarray] = {}
    candidates: list[FeatureCandidate] = []
    fine = frequency_label in ("hourly", "daily")
    # pandas .to_period() aliases -- distinct from the "MS"/"QS" offset
    # aliases freq.py uses for date_range/asfreq.
    to_period_alias = {"hourly": "h", "daily": "D", "weekly": "W-MON", "monthly": "M", "quarterly": "Q"}[frequency_label]

    if fine:
        dates_only = idx.normalize()
        out["is_holiday"] = dates_only.isin(holiday_dates).astype(int)
        candidates.append(FeatureCandidate("holidays", "is_holiday", "date in country_holidays(...)", "holidays", "generated"))

        if len(holiday_dates):
            pos = np.searchsorted(holiday_dates.values, dates_only.values, side="left")
            next_h = np.where(pos < len(holiday_dates), holiday_dates.values[np.clip(pos, 0, len(holiday_dates) - 1)], np.datetime64("NaT"))
            prev_h = np.where(pos > 0, holiday_dates.values[np.clip(pos - 1, 0, len(holiday_dates) - 1)], np.datetime64("NaT"))
            out["days_to_next_holiday"] = (next_h - dates_only.values) / np.timedelta64(1, "D")
            out["days_since_last_holiday"] = (dates_only.values - prev_h) / np.timedelta64(1, "D")
            candidates.append(FeatureCandidate("holidays", "days_to_next_holiday", "nearest holiday date, forward", "holidays", "generated"))
            candidates.append(FeatureCandidate("holidays", "days_since_last_holiday", "nearest holiday date, backward", "holidays", "generated"))
    else:
        periods = idx.to_period(to_period_alias)
        holiday_periods = pd.DatetimeIndex(holiday_dates).to_period(to_period_alias)
        counts = pd.Series(1, index=holiday_periods).groupby(level=0).sum()
        out["n_holidays_in_period"] = periods.map(counts).fillna(0).to_numpy()
        candidates.append(FeatureCandidate("holidays", "n_holidays_in_period", "count of calendar holidays in each period", "holidays", "generated"))
        if frequency_label == "weekly":
            major = {"New Year", "Christmas", "Thanksgiving", "Independence Day"}
            major_dates = pd.DatetimeIndex([d for d, name in cal_dict.items() if any(m.lower() in name.lower() for m in major)])
            major_periods = set(pd.DatetimeIndex(major_dates).to_period(to_period_alias)) if len(major_dates) else set()
            out["contains_major_holiday"] = np.array([1 if p in major_periods else 0 for p in periods])
            candidates.append(FeatureCandidate("holidays", "contains_major_holiday", "week overlaps a New Year/Christmas/Thanksgiving/Independence Day", "holidays", "generated"))

    suffix = "" if fine else "_" + {"weekly": "week", "monthly": "month", "quarterly": "quarter"}[frequency_label]
    period_of = idx if fine else idx.to_period(to_period_alias)

    # A named holiday is a fixed point in the year. Flagging "the period
    # containing Christmas" only says something the calendar block has not
    # already said when the period is SHORTER than the resolution the
    # holiday moves at. Weekly qualifies -- Dec 25 lands in a different
    # ISO week each year. Monthly and coarser do not: `is_christmas_month`
    # is 1 in every December, which is bit-for-bit `month == 12`, and
    # `is_thanksgiving_month`, `is_black_friday_month` and
    # `is_singles_day_month` are three more copies of `month == 11`.
    # Measured on a 180-row monthly file: five of the eight named flags
    # were identical to a month test and the rest near-duplicates.
    #
    # They are not merely useless. The selection filter ranks on |r| with
    # the target, so four copies of the same column crowd out four real
    # candidates inside the feature budget, and VIF pruning then has to
    # clean up collinearity that never needed creating.
    named_flags_are_informative = frequency_label in ("hourly", "daily", "weekly")
    if not named_flags_are_informative:
        candidates.append(FeatureCandidate(
            "holidays", f"named holiday flags{suffix}", "one flag per named holiday", "holidays", "skipped",
            f"at {frequency_label} cadence a fixed-date holiday falls in the same period every year, "
            f"so each flag restates the calendar features (is_christmas{suffix} IS month == 12)"))
        return pd.DataFrame(out, index=row_index), candidates

    for hint in NAMED_HOLIDAY_HINTS:
        matching = pd.DatetimeIndex([d for d, name in cal_dict.items() if hint.lower() in name.lower()])
        if not len(matching):
            continue
        flag_name = f"is_{hint.lower().replace(' ', '_')}{suffix}"
        if fine:
            flags = idx.normalize().isin(matching).astype(int)
        else:
            matching_periods = set(pd.DatetimeIndex(matching).to_period(to_period_alias))
            flags = np.array([1 if p in matching_periods else 0 for p in period_of])
        out[flag_name] = flags
        candidates.append(FeatureCandidate("holidays", flag_name, f"named flag: '{hint}'", "holidays", "generated"))

    if country == CUSTOM_EVENT_ANCHOR_COUNTRY:
        tg = _thanksgiving_dates(cal_dict)
        if tg:
            black_friday = pd.DatetimeIndex([d + pd.Timedelta(days=1) for d in tg.values()])
            cyber_monday = pd.DatetimeIndex([d + pd.Timedelta(days=4) for d in tg.values()])
            for name, event_dates, how in [
                ("is_black_friday", black_friday, "rule: day after Thanksgiving"),
                ("is_cyber_monday", cyber_monday, "rule: Monday after Thanksgiving"),
            ]:
                col = f"{name}{suffix}"
                if fine:
                    flags = idx.normalize().isin(event_dates).astype(int)
                else:
                    ev_periods = set(pd.DatetimeIndex(event_dates).to_period(to_period_alias))
                    flags = np.array([1 if p in ev_periods else 0 for p in period_of])
                out[col] = flags
                candidates.append(FeatureCandidate("holidays", col, how, "custom event pack", "generated"))
    else:
        candidates.append(FeatureCandidate("holidays", "is_black_friday / is_cyber_monday", "rule needs a US Thanksgiving anchor", "custom event pack", "skipped",
                                            f"country '{country}' has no Thanksgiving date to derive from"))

    singles_day = pd.DatetimeIndex([pd.Timestamp(y, 11, 11) for y in range(start_year, end_year + 1)])
    col = f"is_singles_day{suffix}"
    if fine:
        flags = idx.normalize().isin(singles_day).astype(int)
    else:
        sd_periods = set(pd.DatetimeIndex(singles_day).to_period(to_period_alias))
        flags = np.array([1 if p in sd_periods else 0 for p in period_of])
    out[col] = flags
    candidates.append(FeatureCandidate("holidays", col, "rule: Nov 11", "custom event pack", "generated"))

    return pd.DataFrame(out, index=row_index), candidates


# ============================================================== 23.4 target lags
def base_target_lags(h: int, m: int, strategy: str) -> list[int]:
    """The two lag families before any widening: horizon-anchored (how the
    series moved a forecast step ago) and season-anchored (where it was
    one, two, three cycles back). A set, so when h == m the two families
    are the same numbers and six intended lags become three -- which is
    what `target_lag_plan` then widens around."""
    if strategy == "direct":
        return sorted({h, 2 * h, 3 * h, m, 2 * m, 3 * m})
    return sorted({1, 2, 3, m, 2 * m, 3 * m})


def target_lag_plan(h: int, m: int, strategy: str, max_available_lag: int) -> tuple[list[int], list[int], bool]:
    """Returns (kept_lags, dropped_too_long, widened_for_collision)."""
    floor = h if strategy == "direct" else 1
    base = base_target_lags(h, m, strategy)
    collided = h == m and m > 1
    widened = []
    if collided:
        for candidate in (m // 2, 4 * m):
            if candidate >= floor and candidate >= 1 and candidate not in base:
                widened.append(candidate)
    all_lags = sorted(set(base + widened))
    kept = [L for L in all_lags if floor <= L <= max_available_lag]
    dropped = [L for L in all_lags if L > max_available_lag]
    return kept, dropped, collided


def generate_target_lag_features(y: pd.Series, lags: list[int]) -> tuple[pd.DataFrame, list[FeatureCandidate]]:
    out = {}
    candidates = []
    for L in lags:
        name = f"y_lag_{L}"
        out[name] = y.shift(L)
        candidates.append(FeatureCandidate("target_lags", name, f"y.shift({L})", "pandas", "generated"))
    return pd.DataFrame(out, index=y.index), candidates


# ============================================================== 23.5/23.6/23.7 rolling, expanding, diffs
def rolling_windows_for(m: int) -> list[int]:
    windows = sorted({max(2, m // 2), m, 2 * m})
    return [w for w in windows if w >= 2]


def generate_rolling_expanding_diff_features(
    y: pd.Series, shift_amount: int, m: int,
) -> tuple[pd.DataFrame, list[FeatureCandidate]]:
    out = {}
    candidates = []
    base = y.shift(shift_amount)

    for w in rolling_windows_for(m):
        rolled = base.rolling(w)
        for stat in ROLLING_STATS:
            name = f"roll_{w}_{stat}"
            out[name] = getattr(rolled, stat)()
            candidates.append(FeatureCandidate("rolling", name, f"y.shift({shift_amount}).rolling({w}).{stat}()", "pandas", "generated"))

    out["expanding_mean"] = base.expanding().mean()
    out["expanding_std"] = base.expanding().std()
    candidates.append(FeatureCandidate("rolling", "expanding_mean", f"y.shift({shift_amount}).expanding().mean()", "pandas", "generated"))
    candidates.append(FeatureCandidate("rolling", "expanding_std", f"y.shift({shift_amount}).expanding().std()", "pandas", "generated"))

    older = y.shift(shift_amount + 1)
    out["diff_1"] = base - older
    candidates.append(FeatureCandidate("rolling", "diff_1", f"y.shift({shift_amount}) - y.shift({shift_amount + 1})", "pandas", "generated"))

    if m > 1:
        older_m = y.shift(shift_amount + m)
        out[f"diff_{m}"] = base - older_m
        candidates.append(FeatureCandidate("rolling", f"diff_{m}", f"y.shift({shift_amount}) - y.shift({shift_amount + m})", "pandas", "generated"))
        ratio = base / older_m.replace(0, np.nan)
        out[f"ratio_{m}"] = ratio
        candidates.append(FeatureCandidate("rolling", f"ratio_{m}", f"y.shift({shift_amount}) / y.shift({shift_amount + m}) -- zero denom → NaN", "pandas + numpy", "generated"))
        out[f"growth_{m}"] = ratio - 1
        candidates.append(FeatureCandidate("rolling", f"growth_{m}", f"ratio_{m} - 1", "pandas", "generated"))

    # 23.5's explicit negative example: unshifted rolling leaks the current
    # target into its own feature. Never generated, always recorded as
    # rejected so the leakage rule is visible in the output, not just
    # enforced silently.
    candidates.append(FeatureCandidate("rolling", "roll_mean unshifted", "y.rolling(w).mean() -- no shift", "pandas", "rejected",
                                        "the current target would enter its own feature -- leakage"))

    return pd.DataFrame(out, index=y.index), candidates


# ============================================================== 23.3 detrending
@dataclass
class DetrendResult:
    applied: bool
    reason: str
    intercept: float | None = None
    slope: float | None = None


def apply_detrending(
    y_full: pd.Series, trend_strength: float, detrending_mode: str, threshold: float, train_row_count: int | None = None,
) -> tuple[pd.Series | None, DetrendResult]:
    """should_detrend = mode == "forced" or (mode == "auto" and trend_strength >
    threshold). Deliberately NOT `mode != None` -- that guard is always
    true (None isn't one of the three defined states) and would detrend
    every series unconditionally, stripping a real level from flat ones.

    `y_full` may cover train + validation; the trend line is fit ONLY on
    the leading `train_row_count` rows (all of `y_full` if omitted) and
    then evaluated across the full range -- fitting on validation rows
    would leak future information into the detrended feature."""
    should_detrend = detrending_mode == "forced" or (detrending_mode == "auto" and trend_strength > threshold)
    if not should_detrend:
        return None, DetrendResult(False, f"trend_strength {trend_strength} ≤ {threshold} and detrending_mode='{detrending_mode}' -- not applied")

    n_train = train_row_count if train_row_count is not None else len(y_full)
    fit_portion = y_full.iloc[:n_train]
    full_t = np.arange(len(y_full), dtype=float)
    fit_t = full_t[:n_train]
    valid_mask = fit_portion.notna().to_numpy()
    if valid_mask.sum() < 3:
        return None, DetrendResult(False, "not enough train points to fit a trend")
    t = fit_t[valid_mask]
    valid_arr = fit_portion.to_numpy(dtype=float)[valid_mask]
    slope, _, _, _ = _ols_slope(t, valid_arr)
    intercept = float(valid_arr.mean() - slope * t.mean())
    trend_hat = pd.Series(intercept + slope * full_t, index=y_full.index)
    residual = y_full - trend_hat
    return residual, DetrendResult(True, f"trend {trend_strength} > {threshold}, mode='{detrending_mode}'", intercept=round(intercept, 4), slope=round(slope, 6))


# ============================================================== 23.8 exogenous
def generate_exogenous_features(
    df: pd.DataFrame, known_ahead_columns: list[str], excluded_columns: list[str], n_lags: int = 3,
) -> tuple[pd.DataFrame, list[FeatureCandidate]]:
    out = {}
    candidates = []
    for col in known_ahead_columns:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        out[col] = series.to_numpy()
        candidates.append(FeatureCandidate("exogenous", col, "supplied directly at t (known-ahead)", "pandas", "generated"))
        for L in range(1, n_lags + 1):
            name = f"{col}_lag_{L}"
            out[name] = series.shift(L).to_numpy()
            candidates.append(FeatureCandidate("exogenous", name, f"{col}.shift({L})", "pandas", "generated"))
    for col in excluded_columns:
        candidates.append(FeatureCandidate("exogenous", col, "future value not known at forecast time", "-", "excluded",
                                            "not known-ahead -- would need its own forecast to use safely"))
    return pd.DataFrame(out, index=df.index), candidates


# ============================================================== step 24: profile
@dataclass
class FeatureProfile:
    name: str
    dtype: str
    missing_count: int
    missing_pct: float
    unique_count: int
    zero_pct: float
    variance: float | None
    near_zero_variance: bool
    has_infinite: bool
    structural_nan_count: int  # leading NaNs from lag/window warm-up, expected not flagged as a problem


def profile_features(df: pd.DataFrame) -> list[FeatureProfile]:
    out = []
    n = len(df)
    for col in df.columns:
        s = df[col]
        numeric = pd.to_numeric(s, errors="coerce")
        finite = numeric.replace([np.inf, -np.inf], np.nan)
        missing = int(finite.isna().sum())
        # structural head NaNs: a contiguous run of NaN starting at row 0
        head_nan = 0
        for v in finite.to_numpy():
            if pd.isna(v):
                head_nan += 1
            else:
                break
        variance = float(finite.var(ddof=1)) if finite.notna().sum() >= 2 else None
        value_counts = finite.dropna().value_counts()
        near_zero = bool(len(value_counts) and value_counts.iloc[0] / max(1, finite.notna().sum()) >= NEAR_ZERO_VARIANCE_SHARE)
        out.append(FeatureProfile(
            name=col, dtype=str(s.dtype), missing_count=missing,
            missing_pct=round(100 * missing / n, 2) if n else 0.0,
            unique_count=int(finite.nunique(dropna=True)),
            zero_pct=round(100 * float((finite == 0).mean()), 2) if n else 0.0,
            variance=round(variance, 6) if variance is not None else None,
            near_zero_variance=near_zero or (variance is not None and variance == 0),
            has_infinite=bool(np.isinf(numeric.to_numpy(dtype=float)).any()),
            structural_nan_count=head_nan,
        ))
    return out


# ============================================================== step 25: clean
# Marks a row whose lag/rolling history contained an unknown target, so a
# median-filled feature is distinguishable from a measured one.
INCOMPLETE_WINDOW_FEATURE = "history_incomplete"


def clean_features(df: pd.DataFrame, max_structural_lag: int, train_row_count: int | None = None,
                   medians: dict[str, float] | None = None) -> tuple[pd.DataFrame, dict]:
    """Inf -> NaN, drop the head rows the largest lag/window makes
    unusable (never backfilled -- that would invent history), then a
    simple median impute for whatever NaN remains (a documented
    simplification: the spec allows any fold-fitted strategy here, and a
    per-column train-median is the least assumption-laden choice without
    per-feature-type routing this app doesn't have for generated
    features).

    `train_row_count` is the number of TRAIN rows in `df` (post-head-drop
    rows are counted from the same origin). The median is computed from
    those rows only. Without it this took the median over the whole frame
    including the forecast rows, so a future value could set the fill
    value for a training row -- leakage, and a contradiction of the
    "train-median" this docstring already promised."""
    cleaned = df.replace([np.inf, -np.inf], np.nan)
    dropped_rows = min(max_structural_lag, len(cleaned))
    cleaned = cleaned.iloc[dropped_rows:].copy()
    if train_row_count is None:
        fit_slice = cleaned
    else:
        fit_slice = cleaned.iloc[:max(0, train_row_count - dropped_rows)]

    # Which rows are about to be filled, BEFORE any filling happens.
    #
    # Past the structural head rows, a NaN here means the window behind
    # this row contained an unknown target: `y.shift(k)` propagates it, and
    # `rolling(w)` needs w non-NaN values so one unknown voids the whole
    # window. Median-filling that is not wrong -- the estimator cannot take
    # a NaN -- but it hands the model a synthesised value indistinguishable
    # from a measured one. The indicator column below is what makes the
    # difference visible, so the model can learn "this row's history was
    # incomplete" instead of treating the median as an observation.
    incomplete = cleaned.isna().any(axis=1) if len(cleaned.columns) else pd.Series(False, index=cleaned.index)

    # `medians` supplied = transform only, never fit. The recursive strategy
    # rebuilds features on a window that grows by one PREDICTED row each
    # step; re-deriving the fill from that frame would make the engineered-
    # feature transform a moving target rather than something frozen at the
    # training fit, and would let the model's own output feed back into the
    # values it is next fed.
    frozen = medians is not None
    medians = dict(medians) if frozen else {}
    for col in cleaned.columns:
        if cleaned[col].isna().any():
            if frozen:
                med = medians.get(col)
                if med is None:
                    # A column that never needed filling at fit time now
                    # does. Fall back to this window's train rows rather
                    # than inventing a zero, and record it.
                    source = fit_slice[col] if len(fit_slice) else cleaned[col]
                    med = float(source.median()) if source.notna().any() else 0.0
                    medians[col] = round(med, 6)
            else:
                source = fit_slice[col] if len(fit_slice) else cleaned[col]
                med = float(source.median()) if source.notna().any() else 0.0
                medians[col] = round(med, 6)
            cleaned[col] = cleaned[col].fillna(med)

    n_incomplete = int(incomplete.sum())
    if n_incomplete:
        # Constant columns are pruned later anyway, so this only survives
        # when it actually separates some rows from others.
        cleaned[INCOMPLETE_WINDOW_FEATURE] = incomplete.astype(float).to_numpy()
    return cleaned, {
        "dropped_head_rows": dropped_rows,
        "imputed_medians": medians,
        "incomplete_window_rows": n_incomplete,
        "medians_were_frozen": frozen,
    }


def detect_feature_outliers(df: pd.DataFrame, z_threshold: float = 4.0) -> dict[str, int]:
    """Robust z-score per column, fold-train-only -- flags, never clips.
    Mirrors outliers.py's method but scoped to generated features rather
    than the raw target/regressors."""
    flagged = {}
    for col in df.columns:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(s) < 5:
            continue
        median = float(s.median())
        mad = float((s - median).abs().median())
        if mad == 0:
            continue
        robust_z = 0.6745 * (s - median) / mad
        count = int((robust_z.abs() > z_threshold).sum())
        if count:
            flagged[col] = count
    return flagged


# ============================================================== step 26: prune
def prune_features(df: pd.DataFrame, family: str) -> tuple[pd.DataFrame, dict]:
    threshold = LINEAR_CORR_PRUNE_THRESHOLD if family == "linear" else TREE_CORR_PRUNE_THRESHOLD
    constants = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    remaining = df.drop(columns=constants)

    dropped_redundant = []
    if len(remaining.columns) > 1:
        corr = remaining.corr().abs()
        cols = list(remaining.columns)
        keep = set(cols)
        for i, a in enumerate(cols):
            if a not in keep:
                continue
            for b in cols[i + 1:]:
                if b not in keep:
                    continue
                r = corr.loc[a, b]
                if pd.notna(r) and r > threshold:
                    keep.discard(b)
                    dropped_redundant.append((b, a, round(float(r), 4)))
        remaining = remaining[[c for c in cols if c in keep]]

    return remaining, {
        "threshold": threshold, "constants_dropped": constants,
        "redundant_dropped": dropped_redundant,
    }


def compute_vif(df: pd.DataFrame) -> dict[str, float]:
    """Variance Inflation Factor per column: VIF_i = 1 / (1 - R_i^2), where
    R_i^2 comes from regressing column i on every other column via
    ordinary least squares (numpy.linalg.lstsq -- no scipy/statsmodels,
    the same from-scratch convention as everywhere else in this project).

    Unlike the pairwise correlation pruning above, VIF catches a feature
    that's redundant against a *combination* of several others even when
    no single pair of columns crosses the correlation threshold -- e.g.
    three rolling stats that jointly reconstruct a fourth. Needs >= 2
    columns to mean anything; returns {} otherwise."""
    cols = list(df.columns)
    if len(cols) < 2:
        return {}
    X = df.to_numpy(dtype=float)
    n = X.shape[0]
    vif: dict[str, float] = {}
    for i, col in enumerate(cols):
        y = X[:, i]
        others = np.delete(X, i, axis=1)
        design = np.column_stack([np.ones(n), others])
        coefs, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
        y_hat = design @ coefs
        ss_res = float(np.sum((y - y_hat) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        r2 = min(max(r2, 0.0), 1 - 1e-10)  # guard: r2 -> 1 (perfect collinearity) would divide by ~0
        vif[col] = round(1.0 / (1.0 - r2), 3)
    return vif


def prune_vif(df: pd.DataFrame, threshold: float = VIF_THRESHOLD) -> tuple[pd.DataFrame, dict]:
    """Iteratively drops the single highest-VIF column above `threshold`,
    recomputing VIF after each drop (removing one column changes every
    remaining column's VIF -- they're not independent). Stops at 2
    columns left: VIF on exactly two columns collapses to the same
    information pairwise correlation already used, so there's nothing
    further to catch."""
    remaining = df.copy()
    dropped: list[tuple[str, float]] = []
    while remaining.shape[1] > 2:
        vif = compute_vif(remaining)
        worst_col, worst_val = max(vif.items(), key=lambda kv: kv[1])
        if worst_val <= threshold:
            break
        remaining = remaining.drop(columns=[worst_col])
        dropped.append((worst_col, worst_val))
    return remaining, {"threshold": threshold, "dropped": dropped}


def select_features(df: pd.DataFrame, y: pd.Series, budget: int) -> tuple[list[str], dict]:
    """Feature selection is a fold-train-only **|Pearson r| with target**
    filter. It is not mutual information, not model-based importance and
    not permutation importance, and nothing here should be described as
    those.

    It began as a substitute because no model was fitted at selection time.
    That justification has since expired -- Phase G fits models -- but the
    filter stayed, because selection runs BEFORE the fit inside every fold
    and a model-based ranking would need its own nested fit per fold per
    candidate set. The honest position is: this is a filter method, chosen
    for cost, and a weaker one than the spec's options. It catches monotone
    linear association and misses anything non-linear.

    Only kicks in as a hard cutoff once the survivor count exceeds
    `budget`; below that everything is kept and nothing is ranked away."""
    aligned = df.join(y.rename("__target__")).dropna(subset=["__target__"])
    if aligned.empty or len(df.columns) <= budget:
        return list(df.columns), {"method": "correlation filter (all kept, under budget)", "budget": budget}
    scores = {}
    for col in df.columns:
        pair = aligned[[col, "__target__"]].dropna()
        if len(pair) < 5 or pair[col].nunique() < 2:
            scores[col] = 0.0
            continue
        r = pair[col].corr(pair["__target__"])
        scores[col] = abs(float(r)) if pd.notna(r) else 0.0
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    selected = [name for name, _ in ranked[:budget]]
    return selected, {"method": "correlation filter (|Pearson r| with target, train fold only)", "budget": budget, "scores": {k: round(v, 4) for k, v in scores.items()}}
