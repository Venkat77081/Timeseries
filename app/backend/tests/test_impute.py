"""Unit tests for Phase E step 15 (remaining missing observations)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest.impute import (
    missingness_indicator,
    missingness_indicator_needed,
    plan_boolean_feature_imputation,
    plan_categorical_feature_imputation,
    plan_datetime_feature_imputation,
    plan_numeric_feature_imputation,
    plan_target_imputation,
)


# ------------------------------------------------------------- target
def test_short_gap_gets_time_interpolated():
    dates = pd.Series(pd.date_range("2024-01-01", periods=10, freq="D"))
    target = pd.Series([10.0, 11.0, np.nan, np.nan, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0])
    plan = plan_target_imputation(dates, target, is_intermittent=False)
    run = plan.runs[0]
    assert run.situation == "short_gap"
    assert run.action == "interpolate_time"
    assert not plan.resolved.iloc[2:4].isna().any()
    # interpolated values fall between the neighbors
    assert 11.0 < plan.resolved.iloc[2] < 14.0


def test_long_outage_keeps_nan_and_is_flagged():
    dates = pd.Series(pd.date_range("2024-01-01", periods=30, freq="D"))
    values = [10.0] * 10 + [np.nan] * 15 + [10.0] * 5
    target = pd.Series(values)
    plan = plan_target_imputation(dates, target, is_intermittent=False)
    run = plan.runs[0]
    assert run.situation == "long_outage"
    assert run.action == "keep_nan_flagged"
    assert plan.resolved.iloc[10:25].isna().all()


def test_intermittent_series_never_gets_interpolated_or_zero_filled():
    """do not convert unknown values to zero -- and by extension, an
    intermittent series' gaps are never interpolated either."""
    dates = pd.Series(pd.date_range("2024-01-01", periods=10, freq="D"))
    target = pd.Series([5.0, np.nan, np.nan, 5.0, np.nan, 5.0, np.nan, np.nan, 5.0, 5.0])
    plan = plan_target_imputation(dates, target, is_intermittent=True)
    assert all(r.action == "surface_to_user" for r in plan.runs)
    assert plan.resolved.isna().sum() == target.isna().sum()  # untouched
    assert not (plan.resolved.fillna(-1) == 0).any()  # never silently zeroed


def test_target_plan_never_offers_mean_or_median():
    dates = pd.Series(pd.date_range("2024-01-01", periods=10, freq="D"))
    target = pd.Series([10.0, np.nan, 12.0, 13.0, np.nan, 15.0, 16.0, 17.0, 18.0, 19.0])
    plan = plan_target_imputation(dates, target, is_intermittent=False)
    actions = {r.action for r in plan.runs}
    assert "mean" not in actions and "median" not in actions


# ------------------------------------------------------------- numeric features
def test_numeric_symmetric_uses_mean():
    rng = np.random.default_rng(1)
    s = pd.Series(rng.normal(50, 5, 500))
    plan = plan_numeric_feature_imputation(s, "temp_c")
    assert abs(plan.skew) <= 0.5
    assert plan.strategy == "mean"


def test_numeric_highly_skewed_uses_median():
    rng = np.random.default_rng(2)
    s = pd.Series(rng.exponential(2, 500) ** 2)  # heavily right-skewed
    plan = plan_numeric_feature_imputation(s, "basket_val")
    assert abs(plan.skew) > 1.0
    assert plan.strategy == "median"
    assert plan.log_suggested is True


def test_numeric_high_missingness_requires_user_decision():
    s = pd.Series([1.0, 2.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan])  # 75% missing
    plan = plan_numeric_feature_imputation(s, "price")
    assert plan.strategy == "user_decision"


def test_numeric_outlier_contamination_forces_median_even_if_symmetric_looking():
    rng = np.random.default_rng(3)
    base = rng.normal(50, 2, 400).tolist()
    outliers = [500.0] * 30  # >5% strong outliers
    s = pd.Series(base + outliers)
    plan = plan_numeric_feature_imputation(s, "visits")
    assert plan.iqr_flag_pct > 5.0
    assert plan.strategy == "median"


# ------------------------------------------------------------- categorical / boolean / datetime
def test_categorical_low_missingness_uses_mode():
    s = pd.Series(["West"] * 90 + ["East"] * 8 + [None] * 2)
    plan = plan_categorical_feature_imputation(s, "region")
    assert plan.strategy == "mode"
    assert plan.fill_value == "West"


def test_categorical_high_missingness_uses_unknown_category():
    s = pd.Series(["A"] * 50 + [None] * 50)
    plan = plan_categorical_feature_imputation(s, "channel")
    assert plan.strategy == "unknown_category"
    assert plan.fill_value == "Unknown"


def test_boolean_promo_flag_defaults_false_not_mode():
    s = pd.Series([True] * 80 + [False] * 20 + [None] * 10)  # mode is True
    plan = plan_boolean_feature_imputation(s, "promo")
    assert plan.mode_value is True
    assert plan.strategy == "false_default"
    assert plan.fill_value is False


def test_boolean_non_event_column_uses_mode():
    s = pd.Series([True] * 80 + [False] * 20 + [None] * 10)
    plan = plan_boolean_feature_imputation(s, "stock_status")
    assert plan.strategy == "mode"
    assert plan.fill_value is True


def test_datetime_ffill_in_group_vs_retain_nat():
    s = pd.Series(pd.to_datetime(["2024-01-01", None, "2024-01-03"]))
    plan_grouped = plan_datetime_feature_imputation(s, "last_order", group_valid=True)
    assert plan_grouped.strategy == "ffill_in_group"
    plan_ungrouped = plan_datetime_feature_imputation(s, "last_order", group_valid=False)
    assert plan_ungrouped.strategy == "retain_nat"


# ------------------------------------------------------------- missingness indicator
def test_missingness_indicator_created_above_threshold():
    s = pd.Series([1.0] * 70 + [np.nan] * 30)  # 30% missing
    assert missingness_indicator_needed(s) is True
    ind = missingness_indicator(s)
    assert ind.sum() == 30


def test_missingness_indicator_skipped_below_threshold():
    s = pd.Series([1.0] * 95 + [np.nan] * 5)  # 5% missing
    assert missingness_indicator_needed(s) is False


# ================================================== fit / apply (step 15 wired)
from ingest.impute import (  # noqa: E402
    IMPUTATION_STRATEGIES,
    FeatureImputer,
    apply_feature_imputer,
    fill_for_strategy,
    fit_feature_imputer,
)


def test_imputer_uses_the_strategy_the_planner_chose_per_column():
    train = pd.DataFrame({
        "symmetric": [10.0, 11.0, 12.0, 13.0, 14.0],
        # A long right tail: the mean sits above nearly every value, which
        # is exactly why the planner picks the median here.
        "skewed": [1.0, 1.0, 1.0, 1.0, 400.0],
    })
    im = fit_feature_imputer(train)
    assert im.strategies["symmetric"] == "mean"
    assert im.strategies["skewed"] == "median"
    assert im.fills["symmetric"] == pytest.approx(12.0)
    assert im.fills["skewed"] == pytest.approx(1.0)


def test_fills_come_from_train_rows_only():
    full = pd.Series([10.0, 11.0, 12.0, np.nan, 9_000.0, 9_000.0])
    im = fit_feature_imputer(pd.DataFrame({"a": full.iloc[:3]}))
    out = apply_feature_imputer(pd.DataFrame({"a": full}), im)
    # The 9000s are after the train boundary. They must not drag the fill.
    assert out["a"].iloc[3] == pytest.approx(11.0)


def test_later_rows_are_filled_they_just_do_not_set_the_value():
    im = fit_feature_imputer(pd.DataFrame({"a": [1.0, 2.0, 3.0]}))
    out = apply_feature_imputer(pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan]}), im)
    assert not out["a"].isna().any()


def test_boolean_column_holding_a_nan_is_not_filled_with_the_string_true():
    # A bool column with a NaN comes back from pandas as object dtype and
    # would otherwise route to the categorical planner, whose mode is a
    # string -- silently turning a boolean feature into a text one.
    df = pd.DataFrame({"store_open": [True, True, None, False]})
    im = fit_feature_imputer(df)
    out = apply_feature_imputer(df, im)
    assert im.strategies["store_open"] == "mode"
    assert bool(im.fills["store_open"]) is True          # the mode, as a bool
    assert not isinstance(out["store_open"].iloc[2], str)


def test_an_event_flag_column_still_defaults_to_false_not_its_mode():
    # The planner's naming rule: for a promo/event flag, "no record" means
    # the event did not happen, which is not the same as "whatever was most
    # common". Wiring the plans up must not quietly drop that distinction.
    df = pd.DataFrame({"promo_flag": [True, True, None, False]})
    im = fit_feature_imputer(df)
    assert im.strategies["promo_flag"] == "false_default"
    assert bool(im.fills["promo_flag"]) is False


def test_a_column_too_sparse_to_impute_is_left_missing_not_invented():
    df = pd.DataFrame({"mostly_gone": [1.0, np.nan, np.nan, np.nan, np.nan]})
    im = fit_feature_imputer(df)
    assert "mostly_gone" in im.unfilled
    assert "mostly_gone" not in im.fills
    out = apply_feature_imputer(df, im)
    assert out["mostly_gone"].isna().sum() == 4


def test_apply_never_refits():
    im = fit_feature_imputer(pd.DataFrame({"a": [1.0, 2.0, 3.0]}))
    before = dict(im.fills)
    apply_feature_imputer(pd.DataFrame({"a": [500.0, np.nan]}), im)
    assert im.fills == before


def test_empty_frame_is_a_no_op():
    empty = pd.DataFrame(index=range(3))
    im = fit_feature_imputer(empty)
    assert apply_feature_imputer(empty, im).equals(empty)


# ================================================== per-column strategy override
def test_an_override_replaces_the_planners_recommendation():
    train = pd.DataFrame({"symmetric": [10.0, 11.0, 12.0, 13.0, 14.0]})
    assert fit_feature_imputer(train).strategies["symmetric"] == "mean"
    im = fit_feature_imputer(train, overrides={"symmetric": "median"})
    assert im.strategies["symmetric"] == "median"
    assert "symmetric" in im.overridden


def test_an_overridden_value_is_still_computed_from_train_rows():
    # Choosing "median" picks the STATISTIC, never a constant carried in
    # from the full series.
    full = pd.Series([1.0, 2.0, 3.0, np.nan, 9_000.0])
    im = fit_feature_imputer(pd.DataFrame({"a": full.iloc[:3]}), overrides={"a": "median"})
    assert im.fills["a"] == pytest.approx(2.0)
    assert apply_feature_imputer(pd.DataFrame({"a": full}), im)["a"].iloc[3] == pytest.approx(2.0)


def test_leave_missing_is_honoured_as_a_real_choice():
    df = pd.DataFrame({"a": [1.0, 2.0, np.nan]})
    im = fit_feature_imputer(df.iloc[:2], overrides={"a": "leave_missing"})
    assert "a" in im.unfilled and "a" not in im.fills
    assert bool(apply_feature_imputer(df, im)["a"].isna().iloc[2])


def test_zero_is_selectable_for_a_numeric_column():
    im = fit_feature_imputer(pd.DataFrame({"a": [5.0, 6.0, 7.0]}), overrides={"a": "zero"})
    assert im.fills["a"] == 0.0


def test_an_override_for_the_wrong_kind_is_ignored_not_applied():
    # "mean" is meaningless for a categorical column; the planner's own
    # recommendation stands rather than a nonsense fill being invented.
    df = pd.DataFrame({"c": ["x", "x", "y"]})
    im = fit_feature_imputer(df, overrides={"c": "mean"})
    assert im.strategies["c"] != "mean"
    assert "c" not in im.overridden


def test_every_offered_strategy_resolves_to_something_usable():
    numeric = pd.Series([1.0, 2.0, 3.0, 4.0])
    for st in IMPUTATION_STRATEGIES["numeric"]:
        v = fill_for_strategy(numeric, st)
        assert v is None or np.isfinite(v)
    cat = pd.Series(["x", "y", "x"])
    for st in IMPUTATION_STRATEGIES["categorical"]:
        fill_for_strategy(cat, st)  # must not raise


# ------------------------------------------- group-wise datetime forward fill
def _dt_frame():
    return pd.DataFrame({
        "sku": ["A", "A", "A", "B", "B"],
        "last_seen": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", None, "2024-06-02"]),
    })


def test_a_missing_timestamp_never_inherits_another_series_value():
    # The bug this guards: a plain ffill() across a panel gives SKU B's
    # missing timestamp SKU A's last value.
    df = _dt_frame()
    im = fit_feature_imputer(df[["last_seen"]].iloc[:3], group_keys_present=True)
    im.strategies["last_seen"] = "ffill_in_group"
    out = apply_feature_imputer(df, im, group_keys=["sku"])
    assert pd.isna(out.loc[3, "last_seen"]), "B's first row has no earlier B value to carry forward"
    assert out.loc[2, "last_seen"] == pd.Timestamp("2024-01-03")


def test_a_plain_ffill_is_allowed_when_the_frame_is_one_series():
    # Every caller in this app filters to a single series first, so the
    # group is the frame and a plain ffill is correct.
    df = _dt_frame().iloc[:3].drop(columns=["sku"])
    df.loc[1, "last_seen"] = pd.NaT
    im = fit_feature_imputer(df, group_keys_present=False)
    im.strategies["last_seen"] = "ffill_in_group"
    out = apply_feature_imputer(df, im)
    assert out.loc[1, "last_seen"] == pd.Timestamp("2024-01-01")


def test_group_keys_that_are_not_in_the_frame_fail_loudly():
    # Silently doing the wrong thing is the failure mode being prevented.
    df = _dt_frame().drop(columns=["sku"])
    im = fit_feature_imputer(df, group_keys_present=True)
    im.strategies["last_seen"] = "ffill_in_group"
    with pytest.raises(ValueError, match="group keys"):
        apply_feature_imputer(df, im, group_keys=["sku"])
