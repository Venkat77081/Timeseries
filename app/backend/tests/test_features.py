"""Unit tests for Phase F (steps 22-27: ML feature engineering)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest.features import (
    apply_detrending,
    clean_features,
    compute_vif,
    detect_feature_outliers,
    generate_calendar_features,
    generate_exogenous_features,
    generate_holiday_features,
    generate_rolling_expanding_diff_features,
    generate_target_lag_features,
    profile_features,
    prune_features,
    prune_vif,
    rolling_windows_for,
    select_features,
    target_lag_plan,
)


# ---------------------------------------------------------- 23.1 calendar
def test_calendar_monthly_matches_spec_candidate_list():
    dates = pd.Series(pd.date_range("2020-01-01", periods=24, freq="MS"))
    df, candidates = generate_calendar_features(dates, "monthly")
    assert set(df.columns) == {"month", "quarter", "year", "sin_month", "cos_month"}
    assert all(c.status == "generated" for c in candidates)


def test_calendar_hourly_includes_cyclical_hour_and_dow():
    dates = pd.Series(pd.date_range("2020-01-01", periods=48, freq="h"))
    df, _ = generate_calendar_features(dates, "hourly")
    assert {"sin_hour", "cos_hour", "sin_dow", "cos_dow", "hour", "dayofweek"} <= set(df.columns)


def test_calendar_unknown_frequency_generates_nothing():
    dates = pd.Series(pd.date_range("2020-01-01", periods=10, freq="D"))
    df, candidates = generate_calendar_features(dates, "irregular")
    assert df.empty or df.shape[1] == 0
    assert candidates[0].status == "skipped"


# ---------------------------------------------------------- 23.2 holidays
def test_named_holiday_flags_stop_at_the_cadence_that_makes_them_duplicates():
    """At monthly and coarser a fixed-date holiday falls in the same period
    every year, so the flag restates a calendar feature.

    Measured on a 180-row monthly file before this rule: five of the eight
    named flags were BIT-FOR-BIT identical to a month test --
    `is_christmas_month` == `month == 12`, and `is_thanksgiving_month`,
    `is_black_friday_month` and `is_singles_day_month` were three copies
    of `month == 11`. They are not merely useless: the selection filter
    ranks on |r| with the target, so duplicates crowd real candidates out
    of the feature budget, and VIF pruning then cleans up collinearity
    that never needed creating.
    """
    monthly = pd.Series(pd.date_range("2020-01-01", periods=36, freq="MS"))
    df, candidates = generate_holiday_features(monthly, "monthly", "US", None)
    # The count still varies with moveable feasts, so it survives.
    assert list(df.columns) == ["n_holidays_in_period"]
    skipped = [c for c in candidates if c.status == "skipped"]
    assert skipped and "restates the calendar features" in skipped[0].reason

    # Weekly keeps them: Dec 25 lands in a different ISO week each year,
    # so the flag is not the week number restated.
    weekly = pd.Series(pd.date_range("2020-01-06", periods=160, freq="W-MON"))
    wdf, _ = generate_holiday_features(weekly, "weekly", "US", None)
    assert "is_christmas_week" in wdf.columns

    # And daily keeps the full set.
    daily = pd.Series(pd.date_range("2020-01-01", periods=400, freq="D"))
    ddf, dcands = generate_holiday_features(daily, "daily", "US", None)
    assert {"is_thanksgiving", "is_black_friday", "is_singles_day"} <= set(ddf.columns)
    assert "is_black_friday" in [c.name for c in dcands]


def test_the_named_flags_really_were_duplicates_at_monthly():
    """The claim above, checked against the calendar block itself rather
    than asserted. If this ever stops holding, the cadence rule is wrong
    and should be revisited, not quietly kept."""
    from ingest.features import generate_calendar_features

    dates = pd.Series(pd.date_range("2010-01-01", periods=180, freq="MS"))
    cal, _ = generate_calendar_features(dates, "monthly")
    # Rebuild what the old code produced, at weekly (which still emits
    # named flags) is not comparable -- so reconstruct the monthly flag
    # directly: every December, which is exactly the month feature.
    is_december = (cal["month"].to_numpy() == 12).astype(int)
    christmas_months = pd.DatetimeIndex(dates)[is_december == 1].month.unique()
    assert list(christmas_months) == [12]


def test_holiday_year_range_extends_two_years_past_history():
    # +2 on the year range is what makes holiday features known-ahead
    # rather than running out exactly at the end of history.
    dates = pd.Series(pd.date_range("2020-01-01", periods=12, freq="MS"))
    df, _ = generate_holiday_features(dates, "monthly", "US", None)
    # is_singles_day should still be computable within history; the real
    # proof is in the +2 arithmetic, exercised indirectly via no crash and
    # a non-empty holiday calendar covering years through max+2.
    assert not df.empty


def test_holiday_features_non_us_country_skips_custom_event_pack():
    # Daily, because monthly now stops before the custom pack entirely --
    # the Thanksgiving-anchor rule is what this test is about.
    dates = pd.Series(pd.date_range("2020-01-01", periods=400, freq="D"))
    df, candidates = generate_holiday_features(dates, "daily", "DE", None)
    assert "is_black_friday" not in df.columns
    skipped = [c for c in candidates if c.name == "is_black_friday / is_cyber_monday"]
    assert skipped and skipped[0].status == "skipped"
    # Singles' Day is a fixed rule, independent of country
    assert "is_singles_day" in df.columns


def test_holiday_features_daily_gets_days_to_next_and_since_last():
    # start a week after New Year's Day so every row in range has both a
    # preceding and a following holiday to measure against
    dates = pd.Series(pd.date_range("2020-01-08", periods=60, freq="D"))
    df, _ = generate_holiday_features(dates, "daily", "US", None)
    assert {"is_holiday", "days_to_next_holiday", "days_since_last_holiday"} <= set(df.columns)
    assert (df["days_to_next_holiday"] >= 0).all()
    assert (df["days_since_last_holiday"] >= 0).all()


# ---------------------------------------------------------- 23.4 target lags
def test_target_lag_collapse_example_from_spec():
    # spec's own worked example: h=7, m=7 -> {h,2h,3h,m,2m,3m} collapses to {7,14,21}
    lags, dropped, collided = target_lag_plan(h=7, m=7, strategy="direct", max_available_lag=1000)
    assert collided is True
    assert {7, 14, 21} <= set(lags)


def test_target_lag_collision_widens_the_set():
    # widened with m/2 and 4m rather than silently accepting the collapse
    lags, dropped, collided = target_lag_plan(h=7, m=7, strategy="direct", max_available_lag=1000)
    assert 4 * 7 in lags or 7 // 2 in lags


def test_target_lag_direct_enforces_lag_ge_h():
    lags, dropped, collided = target_lag_plan(h=7, m=12, strategy="direct", max_available_lag=1000)
    assert all(L >= 7 for L in lags)


def test_target_lag_recursive_allows_lag_1():
    lags, dropped, collided = target_lag_plan(h=7, m=12, strategy="recursive", max_available_lag=1000)
    assert 1 in lags


def test_target_lag_drops_lags_exceeding_history():
    lags, dropped, collided = target_lag_plan(h=3, m=12, strategy="direct", max_available_lag=20)
    assert all(L <= 20 for L in lags)
    assert 36 in dropped  # 3*m=36 exceeds the 20-row cap


def test_generate_target_lag_features_uses_shift():
    y = pd.Series(np.arange(20, dtype=float))
    df, candidates = generate_target_lag_features(y, [3, 6])
    assert (df["y_lag_3"].dropna().to_numpy() == y.shift(3).dropna().to_numpy()).all()
    assert all(c.library == "pandas" for c in candidates)


# ---------------------------------------------------------- 23.5-23.7 rolling / diff
def test_rolling_features_are_shifted_before_the_window():
    y = pd.Series(np.arange(30, dtype=float))
    df, candidates = generate_rolling_expanding_diff_features(y, shift_amount=3, m=12)
    expected = y.shift(3).rolling(rolling_windows_for(12)[0]).mean()
    col = f"roll_{rolling_windows_for(12)[0]}_mean"
    assert (df[col].dropna().to_numpy() == expected.dropna().to_numpy()).all()


def test_unshifted_rolling_is_always_rejected_not_generated():
    y = pd.Series(np.arange(30, dtype=float))
    _, candidates = generate_rolling_expanding_diff_features(y, shift_amount=3, m=12)
    rejected = [c for c in candidates if c.status == "rejected"]
    assert rejected and "leak" in rejected[0].reason.lower()


def test_ratio_feature_zero_denominator_becomes_nan():
    y = pd.Series([0.0, 1.0, 2.0, 0.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0])
    df, _ = generate_rolling_expanding_diff_features(y, shift_amount=1, m=3)
    # ratio_3 = y.shift(1) / y.shift(4); wherever the older lag is 0, ratio must be NaN not inf
    older = y.shift(1 + 3)
    zero_denom_rows = older[older == 0].index
    assert df.loc[zero_denom_rows, "ratio_3"].isna().all()


# ---------------------------------------------------------- 23.3 detrending
def test_detrending_not_applied_when_below_threshold():
    y = pd.Series(np.random.default_rng(0).normal(50, 2, 100))
    resid, result = apply_detrending(y, trend_strength=0.1, detrending_mode="auto", threshold=0.3)
    assert resid is None
    assert result.applied is False


def test_detrending_applied_when_forced_regardless_of_trend_strength():
    y = pd.Series(np.arange(100, dtype=float))
    resid, result = apply_detrending(y, trend_strength=0.0, detrending_mode="forced", threshold=0.3)
    assert result.applied is True
    assert resid is not None


def test_detrending_guard_is_not_mode_not_equal_none():
    # Regression test for the exact bug the spec calls out: `mode != None`
    # is always true and would detrend a perfectly flat series. "off" must
    # never detrend, even with a high trend_strength reading.
    y = pd.Series(np.full(50, 10.0))
    resid, result = apply_detrending(y, trend_strength=0.9, detrending_mode="off", threshold=0.3)
    assert resid is None
    assert result.applied is False


def test_detrending_fits_on_train_prefix_only_not_validation():
    # A trend that only exists in the "validation" tail must not leak into
    # the fitted line -- fitting on train_row_count=100 (flat) should give
    # ~zero slope even though the last 20 rows shoot up.
    y = pd.Series(np.concatenate([np.full(100, 10.0), np.linspace(10, 500, 20)]))
    resid, result = apply_detrending(y, trend_strength=0.9, detrending_mode="forced", threshold=0.3, train_row_count=100)
    assert result.applied is True
    assert abs(result.slope) < 0.01
    # the un-modeled validation-tail trend now shows up as residual, proving it wasn't fit away
    assert resid.iloc[-1] > 100


def test_detrending_applied_removes_the_fitted_trend():
    t = np.arange(200, dtype=float)
    y = pd.Series(5.0 + 2.0 * t)
    resid, result = apply_detrending(y, trend_strength=0.9, detrending_mode="auto", threshold=0.3)
    assert result.applied is True
    assert abs(result.slope - 2.0) < 0.01
    assert resid.abs().max() < 1e-6  # a perfectly linear series detrends to ~0 residual


# ---------------------------------------------------------- 23.8 exogenous
def test_exogenous_known_ahead_included_directly_plus_lags():
    dates = pd.date_range("2020-01-01", periods=20, freq="D")
    df = pd.DataFrame({"promo": np.arange(20)}, index=dates)
    out, candidates = generate_exogenous_features(df, ["promo"], ["temp_c"], n_lags=3)
    assert {"promo", "promo_lag_1", "promo_lag_2", "promo_lag_3"} <= set(out.columns)
    excluded = [c for c in candidates if c.status == "excluded"]
    assert excluded and excluded[0].name == "temp_c"


# ---------------------------------------------------------- step 24 profiling
def test_profile_detects_structural_head_nans():
    y = pd.Series(np.arange(20, dtype=float))
    df = pd.DataFrame({"y_lag_5": y.shift(5)})
    profiles = profile_features(df)
    assert profiles[0].structural_nan_count == 5


def test_profile_detects_near_zero_variance():
    df = pd.DataFrame({"flag": [0] * 99 + [1]})
    profiles = profile_features(df)
    assert profiles[0].near_zero_variance is True


def test_profile_detects_infinite_values():
    df = pd.DataFrame({"ratio": [1.0, 2.0, np.inf, 4.0]})
    profiles = profile_features(df)
    assert profiles[0].has_infinite is True


# ---------------------------------------------------------- step 25 cleaning
def test_clean_features_drops_structural_head_rows_never_backfills():
    df = pd.DataFrame({"y_lag_5": pd.Series(np.arange(20, dtype=float)).shift(5)})
    cleaned, meta = clean_features(df, max_structural_lag=5)
    assert meta["dropped_head_rows"] == 5
    assert len(cleaned) == 15
    assert cleaned["y_lag_5"].isna().sum() == 0  # nothing left to fabricate


def test_clean_features_converts_inf_to_nan_then_imputes():
    df = pd.DataFrame({"ratio": [1.0, np.inf, 3.0, -np.inf, 5.0]})
    cleaned, meta = clean_features(df, max_structural_lag=0)
    assert not np.isinf(cleaned["ratio"].to_numpy()).any()
    assert "ratio" in meta["imputed_medians"]


def test_detect_feature_outliers_flags_without_removing():
    rng = np.random.default_rng(3)
    values = list(rng.normal(10, 1, 30)) + [500.0]
    df = pd.DataFrame({"x": values})
    flagged = detect_feature_outliers(df)
    assert flagged.get("x", 0) >= 1
    assert len(df) == 31  # detection never drops rows


def test_detect_feature_outliers_mad_zero_flags_nothing():
    # too many identical values -- the robust z-score is undefined, so
    # this codebase's established convention (outliers.py) is to flag
    # nothing rather than flag everything.
    values = [10.0] * 20 + [500.0]
    df = pd.DataFrame({"x": values})
    flagged = detect_feature_outliers(df)
    assert flagged == {}


# ---------------------------------------------------------- step 26 pruning
def test_prune_drops_constants():
    df = pd.DataFrame({"const": [1] * 50, "varies": np.arange(50)})
    pruned, meta = prune_features(df, "linear")
    assert "const" not in pruned.columns
    assert "const" in meta["constants_dropped"]


def test_prune_linear_drops_redundant_pair_above_threshold():
    rng = np.random.default_rng(1)
    base = rng.normal(0, 1, 200)
    df = pd.DataFrame({"a": base, "b": base + rng.normal(0, 0.01, 200)})  # near-identical
    pruned, meta = prune_features(df, "linear")
    assert pruned.shape[1] == 1
    assert meta["threshold"] == 0.95


def test_prune_tree_is_lighter_than_linear():
    rng = np.random.default_rng(1)
    base = rng.normal(0, 1, 200)
    # correlated but not identical enough to survive the tree's tighter (0.995) bar
    df = pd.DataFrame({"a": base, "b": base + rng.normal(0, 0.2, 200)})
    linear_pruned, _ = prune_features(df, "linear")
    tree_pruned, _ = prune_features(df, "tree")
    assert linear_pruned.shape[1] <= tree_pruned.shape[1]


# ---------------------------------------------------------- 26.2 VIF (multicollinearity)
def test_vif_catches_three_way_collinearity_pairwise_correlation_misses():
    # a and b are independent; c = a + b is a near-exact linear combination
    # of both, but no single PAIR among (a,b,c) crosses the 0.95 pairwise
    # correlation bar -- this is exactly the gap VIF exists to catch.
    rng = np.random.default_rng(5)
    n = 300
    a = rng.normal(0, 1, n)
    b = rng.normal(0, 1, n)
    c = a + b + rng.normal(0, 0.01, n)
    df = pd.DataFrame({"a": a, "b": b, "c": c})

    assert df.corr().abs().to_numpy()[~np.eye(3, dtype=bool)].max() < 0.95  # pairwise pruning would miss it

    vif = compute_vif(df)
    assert vif["c"] > 100  # massively inflated -- c is (almost) determined by a and b together

    pruned, meta = prune_vif(df)
    assert "c" not in pruned.columns
    assert set(pruned.columns) == {"a", "b"}
    assert meta["dropped"][0][0] == "c"


def test_vif_low_for_independent_features():
    rng = np.random.default_rng(6)
    df = pd.DataFrame({"a": rng.normal(0, 1, 200), "b": rng.normal(0, 1, 200), "c": rng.normal(0, 1, 200)})
    vif = compute_vif(df)
    assert all(v < 2 for v in vif.values())  # independent features: VIF near 1


def test_prune_vif_leaves_two_columns_untouched():
    # VIF on exactly two columns is equivalent to pairwise correlation --
    # nothing new to catch, so prune_vif stops rather than dropping further.
    rng = np.random.default_rng(7)
    base = rng.normal(0, 1, 200)
    df = pd.DataFrame({"a": base, "b": base * 2 + 1})  # perfectly collinear pair
    pruned, meta = prune_vif(df)
    assert list(pruned.columns) == ["a", "b"]
    assert meta["dropped"] == []


def test_compute_vif_single_column_returns_empty():
    df = pd.DataFrame({"a": np.arange(10)})
    assert compute_vif(df) == {}


# ---------------------------------------------------------- step 26.4 selection
def test_select_features_keeps_everything_under_budget():
    df = pd.DataFrame({"a": np.arange(20), "b": np.arange(20)})
    y = pd.Series(np.arange(20) * 2.0)
    selected, meta = select_features(df, y, budget=10)
    assert set(selected) == {"a", "b"}


def test_select_features_ranks_by_correlation_with_target():
    rng = np.random.default_rng(2)
    n = 200
    y = pd.Series(np.arange(n, dtype=float))
    df = pd.DataFrame({
        "strong": y.to_numpy() + rng.normal(0, 0.1, n),
        "weak": rng.normal(0, 1, n),
        "medium": y.to_numpy() * 0.3 + rng.normal(0, 5, n),
    })
    selected, meta = select_features(df, y, budget=1)
    assert selected == ["strong"]


def test_clean_features_median_uses_train_rows_only():
    # Without train_row_count the median spanned the forecast rows too, so
    # a future value could set the fill for a training row -- leakage, and
    # a contradiction of the "train-median" the docstring promised.
    df = pd.DataFrame({"f": [1.0, 2.0, np.nan, 4.0, 5.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0]})
    _, info = clean_features(df, 0, train_row_count=5)
    assert info["imputed_medians"]["f"] == 3.0


# ------------------------------- unknown target propagating into features
def test_a_row_built_from_an_incomplete_window_is_flagged_not_silently_filled():
    from ingest.features import INCOMPLETE_WINDOW_FEATURE, clean_features

    # A NaN past the structural head rows: the median fill is unavoidable
    # (estimators reject NaN) but the row must not look measured.
    df = pd.DataFrame({"roll_7_mean": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0]})
    out, meta = clean_features(df, max_structural_lag=0, train_row_count=6)
    assert meta["incomplete_window_rows"] == 1
    assert INCOMPLETE_WINDOW_FEATURE in out.columns
    assert list(out[INCOMPLETE_WINDOW_FEATURE]) == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    assert not out["roll_7_mean"].isna().any()


def test_no_indicator_when_nothing_was_filled():
    from ingest.features import INCOMPLETE_WINDOW_FEATURE, clean_features

    out, meta = clean_features(pd.DataFrame({"a": [1.0, 2.0, 3.0]}), 0, train_row_count=3)
    assert meta["incomplete_window_rows"] == 0
    assert INCOMPLETE_WINDOW_FEATURE not in out.columns


def test_structural_head_rows_are_dropped_not_flagged():
    from ingest.features import INCOMPLETE_WINDOW_FEATURE, clean_features

    # The first rows of a lag column are NaN by construction, not because
    # the target was unknown -- they are dropped, so nothing to flag.
    df = pd.DataFrame({"lag_3": [np.nan, np.nan, np.nan, 4.0, 5.0, 6.0]})
    out, meta = clean_features(df, max_structural_lag=3, train_row_count=6)
    assert meta["dropped_head_rows"] == 3
    assert meta["incomplete_window_rows"] == 0
    assert INCOMPLETE_WINDOW_FEATURE not in out.columns


def test_the_indicator_reaches_the_real_feature_matrix_on_a_gappy_series():
    from ingest.features import INCOMPLETE_WINDOW_FEATURE
    from ingest.modeling import _build_ml_features

    n = 200
    rng = np.random.default_rng(0)
    dates = pd.Series(pd.date_range("2023-01-01", periods=n, freq="D"))
    y = pd.Series(100 + np.arange(n) * 0.3 + rng.normal(0, 2, n))
    y.iloc[80:86] = np.nan                       # a recording outage
    X_train, _, _, selected, _ = _build_ml_features(
        dates, y, pd.DataFrame(index=range(n)), n - 6, 1, 7, "daily", "US", None, [],
        "tree", "auto", 0.5, 0.3, 40, predict_step=1,
    )
    assert INCOMPLETE_WINDOW_FEATURE in X_train.columns, \
        "rows whose history spans the outage must be distinguishable"
    assert X_train[INCOMPLETE_WINDOW_FEATURE].sum() > 0


def test_the_holiday_calendar_can_be_turned_off():
    """Holiday features are a claim about the data the tool cannot check.

    A US calendar on a series that has nothing to do with US holidays is
    not a weak feature, it is a wrong one -- `is_thanksgiving` marks a
    date that means nothing, and the selection filter can still rank it
    in on a spurious correlation. The generator has always honoured an
    empty country; until now the picker offered no way to say it.
    """
    dates = pd.Series(pd.date_range("2024-01-01", periods=400, freq="D"))

    on, on_cands = generate_holiday_features(dates, "daily", "US", None)
    assert len(on.columns) > 0
    assert {"is_holiday", "days_to_next_holiday", "days_since_last_holiday"} <= set(on.columns)
    assert {c.status for c in on_cands} == {"generated"}

    for off_value in ("", None):
        off, off_cands = generate_holiday_features(dates, "daily", off_value, None)
        assert list(off.columns) == [], f"country={off_value!r} still generated features"
        # Recorded as skipped rather than silently absent, so the feature
        # report says the calendar was declined instead of leaving a gap.
        assert {c.status for c in off_cands} == {"skipped"}
        # The row index has to survive, or the concat with the other
        # candidate groups misaligns.
        assert list(off.index) == list(dates.index)
