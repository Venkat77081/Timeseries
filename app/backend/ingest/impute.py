"""Step 15 — handle remaining missing observations, after step 13's
provenance fill and independent of step 14's label (which only chooses
whether "unknown" may ever become zero — never a statement about *how*
to fill anything else).

Every statistic here is fit on train only (the leakage rule from step 12
is in force): means, medians, skew, IQR bounds, modes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .profile import OUTLIER_IQR_MULT, SPARSE_MISSING_PCT, _run_lengths

SHORT_GAP_MAX = 3  # periods; configurable policy, not a universal rule
HIGH_MISSING_PCT = 50.0
SKEW_SYMMETRIC = 0.5
SKEW_MODERATE = 1.0
IQR_CONTAMINATION_PCT = 5.0
INDICATOR_MISSING_PCT = 20.0  # "substantial or potentially informative" — configurable
FALSE_DEFAULT_NAME_HINTS = ("promo", "flag", "is_", "did_", "has_")


# ============================================================== target
@dataclass
class TargetGapRun:
    start_index: int
    end_index: int  # exclusive
    length: int
    start_date: str | None
    end_date: str | None
    situation: str  # "short_gap" | "long_outage" | "ambiguous"
    action: str  # "interpolate_time" | "keep_nan_flagged" | "surface_to_user"


@dataclass
class TargetImputationPlan:
    is_intermittent: bool  # gate: never convert unknown -> 0 regardless of gap length
    runs: list[TargetGapRun]
    resolved: pd.Series  # post-interpolation target series (short gaps filled, others still NaN)
    short_gap_max: int = SHORT_GAP_MAX


def plan_target_imputation(
    dates: pd.Series, train_target: pd.Series, is_intermittent: bool, short_gap_max: int = SHORT_GAP_MAX
) -> TargetImputationPlan:
    """Never mean/median-impute the target — it pulls the series toward
    its own average and destroys the autocorrelation structure ARIMA/ETS
    exist to model. Short gaps get time-interpolated (a configurable
    policy); everything else stays NaN, explicitly flagged rather than
    silently filled."""
    mask = train_target.isna().to_numpy()
    lengths, starts, ends = _run_lengths(mask)
    dt = pd.to_datetime(dates).reset_index(drop=True)
    target = train_target.reset_index(drop=True)

    runs: list[TargetGapRun] = []
    resolved = target.copy()

    for length, s, e in zip(lengths, starts, ends):
        start_date = str(dt.iloc[s].date()) if s < len(dt) else None
        end_date = str(dt.iloc[e - 1].date()) if e - 1 < len(dt) else None
        if is_intermittent:
            # "do not convert unknown values to zero" — and by extension,
            # don't interpolate a demand series either: a filled-in value
            # between two real demand events invents a trend that was
            # never observed for a series whose whole character is long
            # stretches of nothing.
            situation, action = "ambiguous", "surface_to_user"
        elif length <= short_gap_max:
            situation, action = "short_gap", "interpolate_time"
            ts_index = pd.Series(target.to_numpy(), index=dt)
            filled = ts_index.interpolate(method="time", limit_area="inside")
            resolved.iloc[s:e] = filled.to_numpy()[s:e]
        elif length > short_gap_max * 4:
            situation, action = "long_outage", "keep_nan_flagged"
        else:
            situation, action = "ambiguous", "surface_to_user"
        runs.append(
            TargetGapRun(
                start_index=int(s), end_index=int(e), length=int(length),
                start_date=start_date, end_date=end_date, situation=situation, action=action,
            )
        )

    return TargetImputationPlan(is_intermittent=is_intermittent, runs=runs, resolved=resolved, short_gap_max=short_gap_max)


# ============================================================== numeric features
@dataclass
class NumericFeaturePlan:
    column: str
    missing_pct: float
    skew: float | None
    iqr_flag_pct: float
    strategy: str  # "mean" | "median" | "user_decision"
    reason: str
    fill_value: float | None
    log_suggested: bool = False


def plan_numeric_feature_imputation(train_series: pd.Series, column: str) -> NumericFeaturePlan:
    total = len(train_series)
    missing = int(train_series.isna().sum())
    missing_pct = round(100 * missing / total, 1) if total else 0.0
    valid = train_series.dropna().astype(float)

    if missing_pct > HIGH_MISSING_PCT:
        return NumericFeaturePlan(
            column=column, missing_pct=missing_pct, skew=None, iqr_flag_pct=0.0,
            strategy="user_decision", reason="Too sparse to impute reliably — drop, fill, or missing-indicator.",
            fill_value=None,
        )
    if valid.empty:
        return NumericFeaturePlan(
            column=column, missing_pct=missing_pct, skew=None, iqr_flag_pct=0.0,
            strategy="user_decision", reason="No observed values in train to fit a statistic from.",
            fill_value=None,
        )

    skew = float(valid.skew()) if len(valid) >= 3 else 0.0
    q1, q3 = valid.quantile(0.25), valid.quantile(0.75)
    iqr = q3 - q1
    if iqr > 0:
        lo, hi = q1 - OUTLIER_IQR_MULT * iqr, q3 + OUTLIER_IQR_MULT * iqr
        iqr_flag_pct = round(100 * float(((valid < lo) | (valid > hi)).mean()), 1)
    else:
        iqr_flag_pct = 0.0

    if iqr_flag_pct > IQR_CONTAMINATION_PCT:
        strategy, reason = "median", "Mean is not robust to the values present — strong outlier contamination."
    elif abs(skew) <= SKEW_SYMMETRIC:
        strategy, reason = "mean", "Approximately symmetric — mean is unbiased and uses all observations."
    elif abs(skew) <= SKEW_MODERATE:
        strategy, reason = "median", "Moderately skewed — mean is pulled toward the tail."
    else:
        strategy, reason = "median", "Highly skewed — mean is not representative of a typical value; consider log first."

    fill_value = float(valid.median()) if strategy == "median" else float(valid.mean())
    return NumericFeaturePlan(
        column=column, missing_pct=missing_pct, skew=round(skew, 3), iqr_flag_pct=iqr_flag_pct,
        strategy=strategy, reason=reason, fill_value=round(fill_value, 4),
        log_suggested=abs(skew) > SKEW_MODERATE,
    )


# ============================================================== categorical / boolean / datetime
@dataclass
class CategoricalFeaturePlan:
    column: str
    missing_pct: float
    strategy: str  # "mode" | "unknown_category" | "user_decision"
    fill_value: str | None
    reason: str


def plan_categorical_feature_imputation(train_series: pd.Series, column: str) -> CategoricalFeaturePlan:
    total = len(train_series)
    missing = int(train_series.isna().sum())
    missing_pct = round(100 * missing / total, 1) if total else 0.0
    valid = train_series.dropna()

    if missing_pct > SPARSE_MISSING_PCT:
        return CategoricalFeaturePlan(
            column=column, missing_pct=missing_pct, strategy="unknown_category", fill_value="Unknown",
            reason="Missingness this high may itself be informative — default is an explicit \"Unknown\" category, or drop/indicator on user decision.",
        )
    mode_val = valid.mode()
    fill_value = str(mode_val.iloc[0]) if not mode_val.empty else None
    return CategoricalFeaturePlan(
        column=column, missing_pct=missing_pct, strategy="mode", fill_value=fill_value,
        reason="Low missingness — the mode is a reasonable default.",
    )


@dataclass
class BooleanFeaturePlan:
    column: str
    missing_pct: float
    mode_value: bool | None
    strategy: str  # "mode" | "false_default"
    fill_value: bool | None
    reason: str


def plan_boolean_feature_imputation(train_series: pd.Series, column: str) -> BooleanFeaturePlan:
    total = len(train_series)
    missing = int(train_series.isna().sum())
    missing_pct = round(100 * missing / total, 1) if total else 0.0
    valid = train_series.dropna()
    mode_val = bool(valid.mode().iloc[0]) if not valid.empty else None

    name_suggests_event = any(h in column.lower() for h in FALSE_DEFAULT_NAME_HINTS)
    if name_suggests_event:
        return BooleanFeaturePlan(
            column=column, missing_pct=missing_pct, mode_value=mode_val, strategy="false_default",
            fill_value=False,
            reason='Column name suggests "did this happen" — missing almost always means it did not, not the mode.',
        )
    return BooleanFeaturePlan(
        column=column, missing_pct=missing_pct, mode_value=mode_val, strategy="mode", fill_value=mode_val,
        reason="No event-flag naming hint — the mode is a reasonable default.",
    )


@dataclass
class DatetimeFeaturePlan:
    column: str
    missing_pct: float
    strategy: str  # "ffill_in_group" | "retain_nat"
    reason: str


def plan_datetime_feature_imputation(train_series: pd.Series, column: str, group_valid: bool) -> DatetimeFeaturePlan:
    total = len(train_series)
    missing = int(pd.to_datetime(train_series, errors="coerce").isna().sum())
    missing_pct = round(100 * missing / total, 1) if total else 0.0
    if group_valid:
        return DatetimeFeaturePlan(
            column=column, missing_pct=missing_pct, strategy="ffill_in_group",
            reason="Forward-filled within its own entity/group — a mean or mode of timestamps is meaningless.",
        )
    return DatetimeFeaturePlan(
        column=column, missing_pct=missing_pct, strategy="retain_nat",
        reason="No logically valid fill within a group — retained as NaT.",
    )


def missingness_indicator_needed(train_series: pd.Series, threshold_pct: float = INDICATOR_MISSING_PCT) -> bool:
    total = len(train_series)
    if total == 0:
        return False
    return 100 * float(train_series.isna().mean()) >= threshold_pct


def missingness_indicator(original: pd.Series) -> pd.Series:
    return original.isna().astype(int)


# ============================================================== fit / apply
@dataclass
class FeatureImputer:
    """The step 15 plans, fitted on one window's TRAIN rows and frozen.

    The planners above were only ever a report: they computed a strategy
    and a `fill_value` per column and nothing consumed either. This is the
    object that turns them into an actual transformation, with the same
    fit-on-train / apply-to-later-rows discipline everything else follows.
    """
    strategies: dict[str, str] = field(default_factory=dict)
    fills: dict[str, object] = field(default_factory=dict)
    # Columns the planner explicitly declined to fill (too sparse, or
    # nothing observed in train). Left as NaN on purpose: a fabricated
    # value is worse than a missing one the downstream code can see.
    unfilled: list[str] = field(default_factory=list)
    kinds: dict[str, str] = field(default_factory=dict)
    # Columns where the user's pick replaced the planner's recommendation.
    overridden: list[str] = field(default_factory=list)


def _is_boolean_like(series: pd.Series) -> bool:
    """A bool column containing a NaN comes back from pandas as `object`,
    which would route it to the categorical planner and fill it with the
    STRING "True". Check the observed values, not just the dtype."""
    if pd.api.types.is_bool_dtype(series):
        return True
    valid = series.dropna()
    return bool(len(valid)) and valid.map(lambda v: isinstance(v, (bool, np.bool_))).all()


# What a user may pick per column, by column kind. "leave_missing" is
# always offered: declining to impute is a legitimate choice, not an
# absence of one, and it is the only honest option for a column too sparse
# to fit a statistic from.
IMPUTATION_STRATEGIES = {
    "numeric": ["mean", "median", "zero", "leave_missing"],
    "categorical": ["mode", "unknown_category", "leave_missing"],
    "boolean": ["mode", "false_default", "leave_missing"],
    "datetime": ["ffill_in_group", "retain_nat"],
}
UNKNOWN_CATEGORY = "__unknown__"


def feature_kind(series: pd.Series) -> str:
    if _is_boolean_like(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    return "categorical"


def plan_for_kind(series: pd.Series, column: str, kind: str, group_keys_present: bool = False):
    if kind == "boolean":
        return plan_boolean_feature_imputation(series, column)
    if kind == "datetime":
        return plan_datetime_feature_imputation(series, column, group_keys_present)
    if kind == "numeric":
        return plan_numeric_feature_imputation(series, column)
    return plan_categorical_feature_imputation(series, column)


def fill_for_strategy(train_series: pd.Series, strategy: str):
    """The value a chosen strategy resolves to on THIS window's train rows.

    None means "leave the column alone" -- either because the user asked
    for that, or because the strategy has no value to compute (a forward
    fill is applied at transform time, not precomputed)."""
    valid = train_series.dropna()
    if strategy in ("leave_missing", "user_decision", "retain_nat", "ffill_in_group"):
        return None
    if strategy == "zero":
        return 0.0
    if strategy == "unknown_category":
        return UNKNOWN_CATEGORY
    if strategy == "false_default":
        return False
    if valid.empty:
        return None
    if strategy == "mean":
        return float(pd.to_numeric(valid, errors="coerce").mean())
    if strategy == "median":
        return float(pd.to_numeric(valid, errors="coerce").median())
    if strategy == "mode":
        modes = valid.mode()
        return modes.iloc[0] if len(modes) else None
    return None


def fit_feature_imputer(
    train_df: pd.DataFrame, group_keys_present: bool = False, overrides: dict[str, str] | None = None
) -> FeatureImputer:
    """Run each column through its own planner against TRAIN rows only and
    keep the fill it chose. Mean for roughly symmetric numerics, median for
    skewed ones, mode for booleans/categoricals -- i.e. exactly what the
    step 15 screen has always displayed.

    `overrides` is the user's per-column choice from that screen. The value
    is still computed from this window's train rows: choosing "median"
    picks the statistic, never a number carried in from elsewhere."""
    overrides = overrides or {}
    imputer = FeatureImputer()
    for col in train_df.columns:
        series = train_df[col]
        kind = feature_kind(series)
        chosen = overrides.get(col)
        if chosen and chosen in IMPUTATION_STRATEGIES[kind]:
            strategy = chosen
            fill = fill_for_strategy(series, strategy)
            imputer.overridden.append(col)
        else:
            plan = plan_for_kind(series, col, kind, group_keys_present)
            strategy = plan.strategy
            fill = getattr(plan, "fill_value", None)
        imputer.strategies[col] = strategy
        imputer.kinds[col] = kind
        if fill is None:
            imputer.unfilled.append(col)
        else:
            imputer.fills[col] = fill
    return imputer


def apply_feature_imputer(df: pd.DataFrame, imputer: FeatureImputer,
                          group_keys: list[str] | None = None) -> pd.DataFrame:
    """Transform only -- never fits, so a later row can never move the
    value it is filled with. Columns the planner declined to fill are left
    exactly as they are.

    `group_keys` matters for one strategy only, `ffill_in_group`. Pass them
    whenever `df` might hold more than one series; omit them only when the
    frame is already a single series, which is what every caller in this
    app does."""
    if not len(df.columns):
        return df
    group_keys = list(group_keys or [])
    out = df.copy()
    for col in out.columns:
        if col in imputer.fills:
            out[col] = out[col].fillna(imputer.fills[col])
        elif imputer.strategies.get(col) == "ffill_in_group":
            # A datetime column carried alongside a group key: the last
            # known timestamp is the only defensible guess, and it never
            # reaches forward.
            #
            # A plain ffill() is correct here ONLY because every caller
            # hands over a single series -- `_select_series` filters before
            # the imputer ever sees the frame, so there is no second group
            # for a value to leak across. The name says "in group" and does
            # no groupby, which is exactly the kind of gap that turns into a
            # silent bug the first time someone calls this on a full panel:
            # SKU B's missing timestamp would inherit SKU A's last value.
            # Fail loudly instead of quietly doing the wrong thing.
            if group_keys and any(k in out.columns for k in group_keys):
                present = [k for k in group_keys if k in out.columns]
                out[col] = out.groupby(present, observed=True)[col].ffill()
            elif group_keys:
                raise ValueError(
                    f"{col!r} needs a group-wise forward fill but the group keys {group_keys} "
                    f"are not in this frame. Pass the group columns, or filter to one series first."
                )
            else:
                out[col] = out[col].ffill()
    return out
