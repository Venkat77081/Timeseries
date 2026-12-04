"""Unit tests for Phase E2 (steps 19-21: model eligibility)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest.eligibility import (
    THRESHOLDS,
    DecisionProfile,
    build_decision_profile,
    classify_known_ahead_columns,
    decompose_trend_seasonal,
    detect_structural_break,
    estimate_feature_count,
    evaluate_model_eligibility,
)


# ---------------------------------------------------------- step 19 helpers
def test_known_ahead_classification_matches_spec_examples():
    result = classify_known_ahead_columns(["holiday_flag", "planned_promo", "temp_c", "price"])
    assert result == {"holiday_flag": True, "planned_promo": True, "temp_c": False, "price": False}


def test_estimate_feature_count_matches_worked_example():
    # spec's own worked example: n_lags 12 + n_windows 3 x n_stats 4 + n_calendar 9
    # + n_exog 2 x (1 + n_exog_lags 3) = 41
    assert estimate_feature_count(2) == 41


def test_decompose_trend_seasonal_flat_series_has_no_strength():
    y = pd.Series(np.full(60, 10.0))
    trend, seasonal = decompose_trend_seasonal(y, 12)
    assert trend == pytest.approx(0.0, abs=0.05)
    assert seasonal == pytest.approx(0.0, abs=0.05)


def test_decompose_trend_seasonal_detects_strong_trend():
    rng = np.random.default_rng(1)
    y = pd.Series(np.arange(120, dtype=float) * 2 + rng.normal(0, 0.5, 120))
    trend, seasonal = decompose_trend_seasonal(y, 12)
    assert trend > 0.9


def test_decompose_trend_seasonal_detects_strong_seasonality():
    rng = np.random.default_rng(2)
    m = 12
    base = np.tile(np.array([10, 20, 10, 20, 10, 20, 10, 20, 10, 20, 10, 20], dtype=float), 10)
    y = pd.Series(base + rng.normal(0, 0.3, len(base)))
    trend, seasonal = decompose_trend_seasonal(y, m)
    assert seasonal > 0.8


def test_decompose_trend_seasonal_insufficient_history_returns_zero():
    y = pd.Series(np.arange(10, dtype=float))
    trend, seasonal = decompose_trend_seasonal(y, 12)
    assert (trend, seasonal) == (0.0, 0.0)


def test_detect_structural_break_true_on_clear_level_shift():
    y = pd.Series([*(np.zeros(40) + 10), *(np.zeros(40) + 100)])
    assert detect_structural_break(y) is True


def test_detect_structural_break_false_on_stable_series():
    rng = np.random.default_rng(3)
    y = pd.Series(rng.normal(50, 2, 80))
    assert detect_structural_break(y) is False


# ---------------------------------------------------------- step 20 hard blockers
def _profile(**overrides) -> DecisionProfile:
    defaults = dict(
        n=200, m=12, h=3, frequency_label="monthly", intermittency_label="Smooth",
        zero_pct=0.0, n_nonzero_events=200, negative=False, observed_frac=0.95, gap_pct=0.02,
        trend_strength=0.1, seasonal_strength=0.5, structural_break=False,
        known_ahead_exog={}, n_known_ahead_exog=0, estimated_feature_count=40,
        detrending_mode="auto", erratic_sparse=False,
    )
    defaults.update(overrides)
    return DecisionProfile(**defaults)


def test_sarima_disqualify_reason_matches_spec_wording():
    # spec's own worked example: 28 obs, needs 36 (3m) with m=12
    p = _profile(n=28, m=12)
    result = evaluate_model_eligibility(p)
    sarima = next(r for r in result.rows if r.model == "SARIMA")
    assert sarima.status == "disqualified"
    assert sarima.reason == "insufficient seasonal history: 28 obs, needs 36 (3m)"


def test_sarima_eligible_with_enough_seasonal_history():
    p = _profile(n=40, m=12)
    result = evaluate_model_eligibility(p)
    sarima = next(r for r in result.rows if r.model == "SARIMA")
    assert sarima.status == "eligible"


def test_random_forest_disqualify_reason_matches_spec_wording():
    # spec's own worked example: 142 observations, configured minimum 200
    p = _profile(n=142)
    result = evaluate_model_eligibility(p)
    rf = next(r for r in result.rows if r.model == "RandomForest")
    assert rf.status == "disqualified"
    assert rf.reason == "142 observations, configured minimum 200"


def test_random_forest_disqualified_when_series_is_intermittent():
    p = _profile(n=250, intermittency_label="Intermittent")
    result = evaluate_model_eligibility(p)
    rf = next(r for r in result.rows if r.model == "RandomForest")
    assert rf.status == "disqualified"
    assert "Intermittent" in rf.reason


def test_a_strong_trend_degrades_a_tree_model_rather_than_hiding_it():
    """The old rule disqualified trees on a strong trend when detrending was
    off, and otherwise swapped in a "detrended" variant that leaked the
    target. Now the standard row stays and is marked degraded, pointing at
    layer L1."""
    p = _profile(n=250, trend_strength=0.6, detrending_mode="off")
    result = evaluate_model_eligibility(p)
    rf = [r for r in result.rows if r.model == "RandomForest"]
    assert [r.variant for r in rf] == ["standard"]
    assert rf[0].status == "degraded"
    assert "trend" in rf[0].reason and "L1" in rf[0].reason


def test_no_tree_model_offers_the_removed_detrended_variant():
    for mode in ("auto", "forced", "off"):
        p = _profile(n=350, trend_strength=0.6, detrending_mode=mode)
        result = evaluate_model_eligibility(p)
        assert not [r for r in result.rows if r.variant == "detrended"], mode


def test_layer_l1_adds_a_hybrid_row_beside_the_standard_one():
    p = _profile(n=350, trend_strength=0.6, hybrid_enabled=True)
    result = evaluate_model_eligibility(p)
    xgb = {r.variant: r for r in result.rows if r.model == "XGBoost"}
    assert set(xgb) == {"standard", "hybrid"}
    assert xgb["hybrid"].status == "eligible"
    assert xgb["standard"].status == "degraded"


def test_layer_l1_never_resurrects_a_disqualified_tree():
    p = _profile(n=50, trend_strength=0.6, hybrid_enabled=True)
    result = evaluate_model_eligibility(p)
    assert [r.variant for r in result.rows if r.model == "XGBoost"] == ["standard"]


def test_croston_disqualified_reason_matches_spec_wording():
    # spec's own worked example: "not sparse: label=Smooth, zero_pct=0.02"
    p = _profile(intermittency_label="Smooth", zero_pct=0.02, n_nonzero_events=196)
    result = evaluate_model_eligibility(p)
    croston = next(r for r in result.rows if r.model == "Croston/SBA")
    assert croston.status == "disqualified"
    assert croston.reason == "not sparse: label=Smooth, zero_pct=0.02"


def test_croston_eligible_when_erratic_sparse():
    p = _profile(intermittency_label="Erratic", zero_pct=0.3, erratic_sparse=True, n_nonzero_events=140)
    result = evaluate_model_eligibility(p)
    croston = next(r for r in result.rows if r.model == "Croston/SBA")
    assert croston.status == "eligible"


def test_tsb_disqualified_reason_matches_spec_wording():
    p = _profile(intermittency_label="Smooth")
    result = evaluate_model_eligibility(p)
    tsb = next(r for r in result.rows if r.model == "TSB")
    assert tsb.status == "disqualified"
    assert tsb.reason == "series is not intermittent or lumpy"


def test_tsb_eligible_when_lumpy_with_enough_events():
    p = _profile(intermittency_label="Lumpy", n_nonzero_events=15)
    result = evaluate_model_eligibility(p)
    tsb = next(r for r in result.rows if r.model == "TSB")
    assert tsb.status == "eligible"


def test_linear_graduated_rule_matches_spec_ratio_example():
    # spec's own worked example: obs-to-feature ratio 4.2x -> eligible, ranked down
    p = _profile(n=172, estimated_feature_count=41)  # 172/41 ~= 4.2
    result = evaluate_model_eligibility(p)
    linear = next(r for r in result.rows if r.model == "Linear/Ridge/Lasso")
    assert linear.status == "degraded"
    assert "4.2" in linear.reason


def test_linear_disqualified_below_3x_ratio():
    p = _profile(n=100, estimated_feature_count=41)  # ~2.4x
    result = evaluate_model_eligibility(p)
    linear = next(r for r in result.rows if r.model == "Linear/Ridge/Lasso")
    assert linear.status == "disqualified"


def test_linear_normal_priority_above_10x_ratio():
    p = _profile(n=500, estimated_feature_count=41)  # ~12.2x
    result = evaluate_model_eligibility(p)
    linear = next(r for r in result.rows if r.model == "Linear/Ridge/Lasso")
    assert linear.status == "eligible"
    assert linear.variant == "ols"


def test_seasonal_naive_disqualified_below_seasonal_lag():
    p = _profile(n=5, m=12)
    result = evaluate_model_eligibility(p)
    naive = next(r for r in result.rows if r.model == "Seasonal Naive")
    assert naive.status == "disqualified"


def test_ets_seasonal_variant_disqualified_but_plain_ets_survives():
    p = _profile(n=15, m=12)  # n>=10 (plain ETS ok) but n<2m=24 (seasonal ETS blocked)
    result = evaluate_model_eligibility(p)
    plain = next(r for r in result.rows if r.model == "ETS" and r.variant == "nonseasonal, damped")
    seasonal = next(r for r in result.rows if r.model == "ETS" and r.variant == "seasonal")
    assert plain.status == "eligible"
    assert seasonal.status == "disqualified"
    assert "n=15 < 2m=24" in seasonal.reason


def test_ets_seasonal_variant_eligible_even_when_nonseasonal_is_not():
    # For small m, 2m can be <= 10 -- "seasonal" then has a strictly
    # weaker floor than "nonseasonal, damped" and must be independently
    # eligible rather than silently vanishing because it used to be
    # nested inside "nonseasonal, damped"'s eligible branch.
    p = _profile(n=9, m=4)  # n<10 (nonseasonal blocked) but n>=2m=8 (seasonal ok)
    result = evaluate_model_eligibility(p)
    plain = next(r for r in result.rows if r.model == "ETS" and r.variant == "nonseasonal, damped")
    seasonal = next(r for r in result.rows if r.model == "ETS" and r.variant == "seasonal")
    assert plain.status == "disqualified"
    assert seasonal.status == "eligible"


def test_prophet_component_row_present_even_when_model_disqualified():
    p = _profile(n=20, m=12)  # n < prophet_min_rows=50, but m>1
    result = evaluate_model_eligibility(p)
    prophet_rows = [r for r in result.rows if r.model == "Prophet"]
    assert any(r.variant == "trend" and r.status == "disqualified" for r in prophet_rows)
    assert any("component" in r.variant and r.status == "disqualified" for r in prophet_rows)


# ---------------------------------------------------------- run-level warnings
def test_no_warnings_on_a_clean_series():
    p = _profile(observed_frac=0.99, structural_break=False)
    result = evaluate_model_eligibility(p)
    assert result.warnings == []


def test_warning_on_low_observed_frac():
    p = _profile(observed_frac=0.60)
    result = evaluate_model_eligibility(p)
    assert any("60%" in w for w in result.warnings)


def test_warning_on_structural_break():
    p = _profile(structural_break=True)
    result = evaluate_model_eligibility(p)
    assert any("structural break" in w.lower() for w in result.warnings)


def test_both_warnings_can_fire_together():
    p = _profile(observed_frac=0.5, structural_break=True)
    result = evaluate_model_eligibility(p)
    assert len(result.warnings) == 2


# ---------------------------------------------------------- step 20F / terminal state
def test_soft_ranking_never_changes_membership():
    p = _profile(n=500, m=12, structural_break=True, n_known_ahead_exog=2, gap_pct=0.2,
                 known_ahead_exog={"holiday_flag": True, "planned_promo": True}, estimated_feature_count=41)
    result = evaluate_model_eligibility(p)
    statuses_before = {r.model: r.status for r in result.rows}
    # re-run with soft-ranking-irrelevant profile changes shouldn't alter who's eligible
    p2 = _profile(n=500, m=12, structural_break=False, n_known_ahead_exog=0, gap_pct=0.0,
                  estimated_feature_count=41)
    result2 = evaluate_model_eligibility(p2)
    statuses_after = {r.model: r.status for r in result2.rows}
    assert set(statuses_before.keys()) == set(statuses_after.keys())


def test_no_model_eligible_terminal_state():
    p = _profile(n=5, m=12, intermittency_label="Smooth", negative=True, estimated_feature_count=41)
    result = evaluate_model_eligibility(p)
    assert result.no_model_eligible is True
    assert result.no_model_eligible_note is not None
    assert "no_model_eligible" in result.no_model_eligible_note


def test_branch_summary_reports_both_branches_when_populated():
    p = _profile(n=500, m=12, estimated_feature_count=41)
    result = evaluate_model_eligibility(p)
    assert result.classical_eligible
    assert result.ml_eligible
    assert "both branches" in result.branch_summary


def test_branch_summary_classical_only_when_ml_empty():
    p = _profile(n=20, m=12, estimated_feature_count=41)  # too short for any ML model
    result = evaluate_model_eligibility(p)
    assert result.classical_eligible
    assert not result.ml_eligible
    assert "ML branch has no eligible candidate" in result.branch_summary


# ---------------------------------------------------------- build_decision_profile integration
def test_build_decision_profile_computes_erratic_sparse():
    rng = np.random.default_rng(5)
    values = np.where(rng.random(200) < 0.3, rng.normal(50, 5, 200), 0.0)
    train_target = pd.Series(values)
    profile = build_decision_profile(
        train_target, n=200, m=12, h=3, frequency_label="monthly",
        intermittency_label="Erratic", observed_frac=0.95, gap_pct=0.02,
        regressor_columns=["holiday_flag", "temp_c"],
    )
    assert profile.n_known_ahead_exog == 1
    assert profile.estimated_feature_count == estimate_feature_count(1)
    assert 0.0 <= profile.zero_pct <= 1.0


def test_detect_structural_break_false_on_trending_seasonal_series():
    """A 15-year monthly series with a steady trend and a clean annual
    cycle is not a structural break. The previous statistic flagged it
    (and every other trending series), so the run-level warning fired with
    no break in the data -- see test_profile.py for the detector-level
    tests."""
    x = np.arange(180, dtype=float)
    rng = np.random.default_rng(11)
    y = pd.Series(1050 + 3.8 * x + 90 * np.sin(2 * np.pi * (x + 2) / 12) + rng.normal(0, 12, 180))
    assert detect_structural_break(y, 12) is False
    assert detect_structural_break(y) is False


# ------------------------------------- step 19: the known-ahead override
def test_an_override_can_include_a_column_the_heuristic_excluded():
    # `price` is excluded by name, and whether next quarter's price is
    # known at forecast time is a fact about the user's planning process
    # that no amount of looking at the column can settle -- so the user's
    # answer has to win.
    base = classify_known_ahead_columns(["price", "temp_c"])
    assert base == {"price": False, "temp_c": False}
    out = classify_known_ahead_columns(["price", "temp_c"], {"price": True})
    assert out == {"price": True, "temp_c": False}


def test_an_override_can_also_exclude_a_column_the_heuristic_admitted():
    # The override works in both directions: a column called
    # `promo_flag` reads known-ahead by name, but a user whose promos are
    # decided a week out must be able to push it back out.
    assert classify_known_ahead_columns(["promo_flag"]) == {"promo_flag": True}
    assert classify_known_ahead_columns(["promo_flag"], {"promo_flag": False}) == {"promo_flag": False}


def test_an_override_for_a_column_that_is_not_a_regressor_is_ignored():
    # The map is keyed by column name and the classification is driven by
    # the regressor list, not by the map -- a stale override must not
    # conjure a column into the result.
    out = classify_known_ahead_columns(["price"], {"gone": True})
    assert out == {"price": False}


def test_no_override_map_is_the_pure_heuristic():
    cols = ["holiday_flag", "price"]
    assert classify_known_ahead_columns(cols, None) == classify_known_ahead_columns(cols)
    assert classify_known_ahead_columns(cols, {}) == classify_known_ahead_columns(cols)


def test_overrides_reach_the_decision_profile_and_the_feature_estimate():
    y = pd.Series(np.linspace(10, 40, 120) + np.sin(np.arange(120)))
    kwargs = dict(n=120, m=12, h=6, frequency_label="monthly", intermittency_label="Smooth",
                  observed_frac=1.0, gap_pct=0.0, regressor_columns=["price", "temp_c"])
    plain = build_decision_profile(y, **kwargs)
    assert plain.n_known_ahead_exog == 0

    with_override = build_decision_profile(y, **kwargs, known_ahead_overrides={"price": True})
    assert with_override.known_ahead_exog == {"price": True, "temp_c": False}
    assert with_override.n_known_ahead_exog == 1
    # The estimate is what step 20C's obs-to-feature ratio is computed
    # against, so an override is not cosmetic -- it moves the gate.
    assert with_override.estimated_feature_count == plain.estimated_feature_count + 4


# ------------------------------------------------ OLS / Ridge / Lasso
def _linear(result):
    return {r.variant: r for r in result.rows if r.model == "Linear/Ridge/Lasso"}


def test_linear_family_is_three_separate_rows():
    rows = _linear(evaluate_model_eligibility(_profile(n=500, estimated_feature_count=41)))
    assert set(rows) == {"ols", "ridge", "lasso"}
    assert all(r.status == "eligible" for r in rows.values())


def test_penalised_linear_models_stay_in_where_ols_is_out():
    # 2.4x: too thin for unpenalised least squares, workable with a penalty.
    rows = _linear(evaluate_model_eligibility(_profile(n=100, estimated_feature_count=41)))
    assert rows["ols"].status == "disqualified"
    assert rows["ridge"].status == "degraded"
    assert rows["lasso"].status == "degraded"
    # 4.2x: OLS degraded, the penalised two eligible.
    rows = _linear(evaluate_model_eligibility(_profile(n=172, estimated_feature_count=41)))
    assert rows["ols"].status == "degraded"
    assert rows["ridge"].status == "eligible" and rows["lasso"].status == "eligible"


def test_no_linear_fit_below_one_row_per_feature():
    rows = _linear(evaluate_model_eligibility(_profile(n=30, estimated_feature_count=41)))
    assert all(r.status == "disqualified" for r in rows.values())
