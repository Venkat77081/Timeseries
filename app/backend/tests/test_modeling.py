"""Unit tests for steps 28-29 (shortlist + fit). The statistical fitters
(ETS/ARIMA/SARIMA/Prophet/ML) are exercised end-to-end via real libraries
in test_modeling_live.py-style manual verification during development --
here we test the deterministic pieces: the shortlist ranking rule and the
hand-written Croston/SBA/TSB math, which have no library to lean on.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest.modeling import (
    BENCHMARK,
    _build_ml_features,
    _croston_core,
    _differencing_order,
    _make_ml_estimator,
    _oos_resid_std,
    _tsb_core,
    build_shortlist,
    fit_forecast_arima,
    fit_forecast_croston,
    fit_forecast_ets,
    fit_forecast_ml_direct,
    fit_forecast_ml_recursive,
    fit_forecast_sarima,
    fit_forecast_seasonal_naive,
    fit_forecast_tsb,
    select_shortlist,
)


# ---------------------------------------------------------- step 28: shortlist
def _row(model, status, rank, family="classical"):
    return {"model": model, "variant": "x", "status": status, "rank": rank, "family": family}


def test_shortlist_excludes_the_benchmark_even_if_present():
    rows = [_row(BENCHMARK, "eligible", None), _row("Prophet", "eligible", 1), _row("ETS", "eligible", 2)]
    shortlist = build_shortlist(rows, size=3)
    assert all(r["model"] != BENCHMARK for r in shortlist)


def test_shortlist_excludes_disqualified_rows():
    rows = [_row("ARIMA", "disqualified", None), _row("Prophet", "eligible", 1), _row("ETS", "eligible", 2)]
    shortlist = build_shortlist(rows, size=3)
    assert all(r["status"] != "disqualified" for r in shortlist)


def test_shortlist_takes_top_n_by_rank():
    rows = [_row("A", "eligible", 3), _row("B", "eligible", 1), _row("C", "eligible", 2), _row("D", "eligible", 4)]
    shortlist = build_shortlist(rows, size=2)
    assert [r["model"] for r in shortlist] == ["B", "C"]


def test_shortlist_includes_degraded_rows():
    rows = [_row("Linear/Ridge/Lasso", "degraded", 1), _row("Prophet", "eligible", 2)]
    shortlist = build_shortlist(rows, size=3)
    assert len(shortlist) == 2


# ---------------------------------------------------------- step 28: selection-driven shortlist
def test_select_shortlist_honours_user_selection_beyond_top_three():
    # 5 eligible models, all checked by the user -- select_shortlist must
    # fit all 5, not silently cap at 3 like the old auto top-N behaviour.
    rows = [_row(m, "eligible", i + 1) for i, m in enumerate(["A", "B", "C", "D", "E"])]
    selected_ids = [f"{r['model']}::x" for r in rows]
    shortlist = select_shortlist(rows, selected_ids)
    assert {r["model"] for r in shortlist} == {"A", "B", "C", "D", "E"}


def test_select_shortlist_excludes_unchecked_models():
    rows = [_row("A", "eligible", 1), _row("B", "eligible", 2), _row("C", "eligible", 3)]
    selected_ids = ["A::x", "C::x"]
    shortlist = select_shortlist(rows, selected_ids)
    assert {r["model"] for r in shortlist} == {"A", "C"}


def test_select_shortlist_empty_selection_yields_empty_shortlist():
    rows = [_row("A", "eligible", 1)]
    assert select_shortlist(rows, []) == []


def test_select_shortlist_cannot_resurrect_disqualified_rows():
    rows = [_row("A", "disqualified", None), _row("B", "eligible", 1)]
    selected_ids = ["A::x", "B::x"]  # user "selects" both, but A was never a real checkbox
    shortlist = select_shortlist(rows, selected_ids)
    assert {r["model"] for r in shortlist} == {"B"}


def test_select_shortlist_orders_by_rank():
    rows = [_row("A", "eligible", 3), _row("B", "eligible", 1), _row("C", "eligible", 2)]
    selected_ids = ["A::x", "B::x", "C::x"]
    shortlist = select_shortlist(rows, selected_ids)
    assert [r["model"] for r in shortlist] == ["B", "C", "A"]


# ---------------------------------------------------------- ETS variant honouring (bug fix)
def _trend_seasonal_series(n=60, m=12, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    y = 100 + 0.3 * t + 8 * np.sin(2 * np.pi * t / m) + rng.normal(0, 2, n)
    return pd.Series(y)


def test_ets_seasonal_variant_forces_a_seasonal_component():
    y = _trend_seasonal_series()
    r = fit_forecast_ets(y, m=12, h=6, variant="seasonal")
    assert r.info["config"]["seasonal"] == "add"


def test_ets_nonseasonal_variant_never_fits_a_seasonal_component():
    y = _trend_seasonal_series()
    r = fit_forecast_ets(y, m=12, h=6, variant="nonseasonal, damped")
    assert r.info["config"]["seasonal"] is None


def test_ets_two_variants_produce_different_forecasts():
    # Before the fix, both eligibility rows called fit_forecast_ets with no
    # variant, ran the identical unconstrained AICc search, and returned
    # byte-identical results -- this is the regression test for that.
    y = _trend_seasonal_series()
    r_none = fit_forecast_ets(y, m=12, h=6, variant="nonseasonal, damped")
    r_seasonal = fit_forecast_ets(y, m=12, h=6, variant="seasonal")
    assert not np.allclose(r_none.mean, r_seasonal.mean)


def test_ets_reports_when_a_seasonal_request_degraded_to_nonseasonal():
    # The symptom this catches: a "seasonal" row coming back byte-identical
    # to the nonseasonal one because no seasonal model could actually be
    # fit. The forecast is still usable, but the row must say so rather
    # than pass itself off as a seasonal fit.
    y = pd.Series(np.random.default_rng(0).normal(100, 5, 20))
    r = fit_forecast_ets(y, m=12, h=4, variant="seasonal")  # n=20 < 2m=24
    assert r.info["degraded"] is True
    assert "n=20 < 2m=24" in r.info["degraded_reason"]
    assert r.info["config"]["seasonal"] is None


def test_ets_does_not_flag_degraded_when_the_seasonal_fit_succeeds():
    y = _trend_seasonal_series(n=72, m=12)
    r = fit_forecast_ets(y, m=12, h=4, variant="seasonal")
    assert r.info["degraded"] is False
    assert r.info["config"]["seasonal"] == "add"


def test_ets_nonseasonal_variant_is_never_flagged_degraded():
    # Degradation is only meaningful against a seasonal *request*.
    y = pd.Series(np.random.default_rng(0).normal(100, 5, 20))
    r = fit_forecast_ets(y, m=12, h=4, variant="nonseasonal, damped")
    assert r.info["degraded"] is False


def test_ets_label_describes_what_was_actually_fit():
    y = _trend_seasonal_series(n=72, m=12)
    assert fit_forecast_ets(y, m=12, h=4, variant="seasonal").info["label"] == "ETS(trend + seasonal)"


def test_ets_seasonal_variant_still_fits_seasonal_with_a_zero_or_negative_value():
    # A second, separate bug: `can_seasonal` used to also require
    # `(y > 0).all()`, a positivity guard that's only meaningful for
    # multiplicative seasonal/trend -- this search only ever tries "add".
    # Any fold whose training window touched a zero or negative value
    # silently disabled the "seasonal" variant regardless of what was
    # requested, collapsing it back to nonseasonal.
    y = _trend_seasonal_series().copy()
    y.iloc[5] = 0.0
    y.iloc[20] = -0.5
    r = fit_forecast_ets(y, m=12, h=6, variant="seasonal")
    assert r.info["config"]["seasonal"] == "add"


# ---------------------------------------------------------- ETS interval widening (bug fix)
def test_ets_interval_widens_with_horizon_for_a_trending_fit():
    # `mean +/- 1.96 * std(resid)` gave an identical band at step 1 and
    # step 200. A forecast far into the future has to carry more
    # uncertainty than a one-step one.
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    from ingest.modeling import _ets_interval

    rng = np.random.default_rng(0)
    n, h = 200, 24
    y = pd.Series(100 + 0.5 * np.arange(n) + rng.normal(0, 6, n))
    fit = ExponentialSmoothing(y, trend="add", damped_trend=True, initialization_method="estimated").fit()
    mean = np.asarray(fit.forecast(h))
    lower, upper = _ets_interval(fit, mean, h)
    width = np.asarray(upper) - np.asarray(lower)
    assert width[-1] > width[0]


def test_ets_interval_brackets_the_point_forecast():
    y = _trend_seasonal_series(n=96, m=12)
    r = fit_forecast_ets(y, m=12, h=8, variant="seasonal")
    assert np.all(np.asarray(r.lower) <= r.mean + 1e-9)
    assert np.all(np.asarray(r.upper) >= r.mean - 1e-9)


def test_ets_interval_falls_back_when_simulation_is_unavailable():
    from ingest.modeling import _ets_interval

    class NoSimulate:
        resid = np.array([1.0, -1.0, 2.0, -2.0])

        def simulate(self, *a, **k):
            raise RuntimeError("not supported")

    mean = np.array([10.0, 10.0, 10.0])
    lower, upper = _ets_interval(NoSimulate(), mean, 3)
    assert np.all(lower < mean) and np.all(upper > mean)


# ---------------------------------------------------------- SARIMA seasonal-term floor (bug fix)
def test_sarima_always_fits_a_nonzero_seasonal_term_even_when_weak():
    # Before the fix, weak seasonal_strength (D=0) let the AIC search
    # freely pick P=Q=0, so SARIMA could land on a purely non-seasonal
    # order -- an expensive duplicate of ARIMA rather than a genuine
    # answer to "does seasonality help". P, Q, D must never all be 0.
    rng = np.random.default_rng(3)
    n = 60
    t = np.arange(n)
    y = pd.Series(50 + 0.5 * t + rng.normal(0, 3, n))  # trend + noise, no real seasonality
    r = fit_forecast_sarima(y, m=12, h=6, seasonal_strength="weak")
    P, D, Q, _m = r.info["seasonal_order"]
    assert (P, D, Q) != (0, 0, 0)


# ---------------------------------------------------------- ML interval calibration (bug fix)
def test_oos_resid_std_is_not_collapsed_for_an_overfit_prone_model():
    # A tree ensemble can nearly memorize its own training fold, so the
    # in-sample residual is a false floor for the interval width -- the
    # out-of-fold estimate must come out meaningfully larger, not ~0.
    rng = np.random.default_rng(2)
    n = 80
    X = pd.DataFrame(rng.normal(0, 1, (n, 4)), columns=list("abcd"))
    y = pd.Series(X["a"] * 2 + X["b"] - X["c"] + rng.normal(0, 3, n))
    model = _make_ml_estimator("RandomForest", None)
    model.fit(X.to_numpy(), y.to_numpy())
    in_sample_std = float(np.std(y.to_numpy() - model.predict(X.to_numpy())))
    oos_std = _oos_resid_std("RandomForest", X, y, None)
    assert oos_std > in_sample_std * 2


def test_oos_resid_std_falls_back_to_in_sample_when_too_little_data():
    X = pd.DataFrame({"a": [1.0, 2.0]})
    y = pd.Series([1.0, 2.0])
    # only 2 rows -- not enough for even one TimeSeriesSplit fold; must not raise
    assert _oos_resid_std("Linear/Ridge/Lasso", X, y, None) >= 0.0


# ---------------------------------------------------------- Croston / TSB core math
def test_croston_core_matches_hand_computation():
    # demand at t=0 (size 10) and t=3 (size 20); alpha=0.5
    y = np.array([10.0, 0.0, 0.0, 20.0])
    size, interval = _croston_core(y, alpha=0.5)
    # first nonzero seeds size=10, interval=1 (its own 1-based position)
    # second nonzero at idx=3: q = 3-0 = 3
    # size = 10 + 0.5*(20-10) = 15; interval = 1 + 0.5*(3-1) = 2
    assert size == pytest.approx(15.0)
    assert interval == pytest.approx(2.0)


def test_croston_all_zero_series_forecasts_zero():
    y = pd.Series(np.zeros(20))
    r = fit_forecast_croston(y, h=3)
    assert (r.mean == 0).all()


def test_sba_rate_is_always_le_croston_rate():
    rng = np.random.default_rng(0)
    y = pd.Series(np.where(rng.random(60) < 0.7, 0, rng.integers(1, 10, 60)).astype(float))
    croston = fit_forecast_croston(y, h=3, variant="croston", alpha=0.2)
    sba = fit_forecast_croston(y, h=3, variant="sba", alpha=0.2)
    assert sba.mean[0] <= croston.mean[0]  # SBA's bias-correction factor (1 - alpha/2) < 1


def test_tsb_core_probability_matches_observed_frequency_direction():
    y = np.array([0.0, 5.0, 0.0, 0.0, 5.0, 0.0])  # 2/6 occurrence
    size, prob = _tsb_core(y, alpha=0.3, beta=0.3)
    assert 0 < prob < 1
    assert size > 0


def test_tsb_forecast_is_size_times_probability():
    y = pd.Series([0.0, 5.0, 0.0, 0.0, 5.0, 0.0])
    r = fit_forecast_tsb(y, h=2, alpha=0.3, beta=0.3)
    # info's size/prob are rounded to 4dp for display; compare loosely
    assert r.mean[0] == pytest.approx(r.info["size"] * r.info["prob"], rel=1e-3)


# ---------------------------------------------------------- seasonal naive
def test_seasonal_naive_repeats_the_last_cycle():
    y = pd.Series(np.tile(np.array([1.0, 2.0, 3.0, 4.0]), 5))
    r = fit_forecast_seasonal_naive(y, m=4, h=4)
    assert list(r.mean) == [1.0, 2.0, 3.0, 4.0]


def test_seasonal_naive_keeps_phase_when_the_last_cycle_has_gaps():
    # A recording outage used to rotate the whole forecast: dropna()
    # deletes the slot instead of holding it open, so the "last m" window
    # slid back and Thursday's level landed on Monday.
    y = pd.Series(np.tile([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], 8))
    clean = list(fit_forecast_seasonal_naive(y, m=7, h=7).mean)
    gapped = y.copy()
    gapped.iloc[-3:] = np.nan
    assert list(fit_forecast_seasonal_naive(gapped, m=7, h=7).mean) == clean


def test_seasonal_naive_fills_a_gap_from_the_same_phase_one_cycle_back():
    y = pd.Series(np.tile([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], 8))
    gapped = y.copy()
    gapped.iloc[-1] = np.nan  # last Sunday missing -> use the previous Sunday
    assert list(fit_forecast_seasonal_naive(gapped, m=7, h=7).mean)[6] == 7.0


def test_seasonal_naive_handles_an_entirely_missing_series():
    r = fit_forecast_seasonal_naive(pd.Series([np.nan] * 12), m=7, h=3)
    assert list(r.mean) == [0.0, 0.0, 0.0]


def test_seasonal_naive_falls_back_to_m_1_when_series_shorter_than_m():
    y = pd.Series([5.0, 6.0, 7.0])
    r = fit_forecast_seasonal_naive(y, m=12, h=2)
    assert list(r.mean) == [7.0, 7.0]  # repeats the last observed value


# ---------------------------------------------------------- ARIMA differencing order
def test_differencing_order_zero_for_stationary_series():
    rng = np.random.default_rng(0)
    y = pd.Series(rng.normal(0, 1, 200))  # white noise: clearly stationary
    assert _differencing_order(y) == 0


def test_differencing_order_one_for_a_random_walk():
    rng = np.random.default_rng(0)
    y = pd.Series(np.cumsum(rng.normal(0, 1, 200)))  # random walk: clearly non-stationary
    assert _differencing_order(y) == 1


# ---------------------------------------------------------- gap handling (bug fix)
def _gappy_series(n=120, m=7, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    s = pd.Series(200 + 0.4 * t + 12 * np.sin(2 * np.pi * t / m) + rng.normal(0, 4, n))
    s.iloc[60:63] = np.nan  # a recording outage
    return s


@pytest.mark.parametrize("fit", [
    lambda s: fit_forecast_arima(s, 6),
    lambda s: fit_forecast_sarima(s, 7, 6, seasonal_strength="weak"),
    lambda s: fit_forecast_ets(s, 7, 6, variant="nonseasonal, damped"),
])
def test_classical_fitters_survive_a_gap(fit):
    # dropna() left a non-contiguous index, which statsmodels refuses to
    # forecast from ("No supported index is available") -- so every
    # classical fitter raised outright on a series with an outage and
    # vanished from the results table via the caller's broad except.
    r = fit(_gappy_series())
    assert np.isfinite(np.asarray(r.mean)).all()


def test_tsb_does_not_treat_an_unrecorded_period_as_non_occurrence():
    # TSB updates the occurrence probability every period, so reading a
    # gap as a zero actively pushes it down -- treating "nobody wrote it
    # down" as evidence that nothing happened.
    base = np.array([0.0, 5.0, 0.0, 0.0, 5.0, 0.0, 0.0, 5.0, 0.0, 0.0, 5.0, 0.0])
    as_zeros = base.copy()
    unrecorded = base.copy()
    unrecorded[[2, 3, 6]] = np.nan
    assert _tsb_core(unrecorded, 0.3, 0.3)[1] > _tsb_core(as_zeros, 0.3, 0.3)[1]


def test_croston_never_counts_an_unrecorded_period_as_a_demand_event():
    y = np.array([0.0, 10.0, np.nan, 0.0, 20.0])
    size, interval = _croston_core(y, alpha=0.5)
    assert np.isfinite(size) and np.isfinite(interval)
    assert size > 0  # the NaN must not have been read as a zero-sized demand


def test_sparse_fitters_produce_finite_intervals_with_gaps():
    # `NaN != 0` is True, so a gap used to land in the bootstrap's
    # demand-size pool and turn every resampled mean into NaN.
    s = pd.Series([0.0, 5.0, np.nan, 0.0, 5.0, 0.0, np.nan, 5.0, 0.0, 0.0, 5.0, 0.0])
    for r in (fit_forecast_croston(s, 3), fit_forecast_tsb(s, 3)):
        assert np.isfinite(np.asarray(r.mean)).all()
        assert np.isfinite(np.asarray(r.lower)).all()


def test_gap_fill_prefers_the_same_phase_one_cycle_back():
    from ingest.modeling import _fill_gaps_keeping_phase

    s = pd.Series(np.tile([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], 6))
    s.iloc[-2] = np.nan  # a missing Saturday takes the previous Saturday
    filled = _fill_gaps_keeping_phase(s, 7)
    assert filled.iloc[-2] == 6.0
    assert len(filled) == len(s)  # the slot is held open, never deleted


@pytest.mark.parametrize("model", ["Linear/Ridge/Lasso", "RandomForest", "XGBoost"])
@pytest.mark.parametrize("strategy", [fit_forecast_ml_direct, fit_forecast_ml_recursive])
def test_ml_fitters_survive_an_unlabelled_row(strategy, model):
    # clean_features imputes the FEATURES but the target keeps its NaN,
    # and sklearn/xgboost reject an unlabelled row outright, so every ML
    # model failed on a series with a recording outage.
    rng = np.random.default_rng(0)
    n, h = 200, 6
    dates = pd.Series(pd.date_range("2023-01-01", periods=n, freq="D"))
    t = np.arange(n)
    y = pd.Series(200 + 0.4 * t + 12 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 5, n))
    y.iloc[100:105] = np.nan
    r = strategy(model, dates, y, pd.DataFrame(index=range(n)), n - h, h, 7,
                 "daily", "US", None, [], "auto", 0.5, 0.3, 20)
    assert np.isfinite(np.asarray(r.mean)).all()


# ------------------------------------------------- feature scaling (linear)
def _linear_call(strategy, n=200, h=6):
    rng = np.random.default_rng(3)
    dates = pd.Series(pd.date_range("2023-01-01", periods=n, freq="D"))
    t = np.arange(n)
    # One regressor deliberately on a wildly different scale from the rest:
    # this is exactly the case Ridge's scale-dependent penalty mishandles.
    y = pd.Series(200 + 0.4 * t + 12 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 5, n))
    reg = pd.DataFrame({"big_units": 50_000 + 900 * rng.normal(size=n)})
    return strategy("Linear/Ridge/Lasso", dates, y, reg, n - h, h, 7,
                    "daily", "US", None, ["big_units"], "auto", 0.5, 0.3, 20)


def test_linear_features_reach_the_estimator_standardised():
    from ingest.modeling import _build_ml_features

    rng = np.random.default_rng(4)
    n = 160
    dates = pd.Series(pd.date_range("2023-01-01", periods=n, freq="D"))
    y = pd.Series(300 + rng.normal(0, 20, n))
    reg = pd.DataFrame({"big_units": 50_000 + 900 * rng.normal(size=n)})
    X_train, _, X_pred, _, tf = _build_ml_features(
        dates, y, reg, n - 6, 1, 7, "daily", "US", None, ["big_units"], "linear",
        "auto", 0.5, 0.3, 20, predict_step=1,
    )
    assert tf.scaler, "the linear family must come back with a fitted scaler"
    # Every surviving column is centred and unit-scaled on the train rows.
    assert np.allclose(X_train.mean().to_numpy(), 0.0, atol=1e-9)
    assert np.allclose(X_train.std(ddof=0).to_numpy(), 1.0, atol=1e-9)
    # The prediction row is transformed, never refitted -- it is one row,
    # so a refit would have centred it exactly on zero.
    assert not np.allclose(X_pred.to_numpy(), 0.0)


def test_tree_family_is_left_unscaled():
    from ingest.modeling import _build_ml_features

    rng = np.random.default_rng(5)
    n = 160
    dates = pd.Series(pd.date_range("2023-01-01", periods=n, freq="D"))
    y = pd.Series(300 + rng.normal(0, 20, n))
    reg = pd.DataFrame({"big_units": 50_000 + 900 * rng.normal(size=n)})
    X_train, _, _, _, tf = _build_ml_features(
        dates, y, reg, n - 6, 1, 7, "daily", "US", None, ["big_units"], "tree",
        "auto", 0.5, 0.3, 20, predict_step=1,
    )
    assert tf.scaler is None
    # Raw units, untouched: a standardised matrix would have every column
    # at mean 0 / sd 1, which is exactly what must NOT have happened here.
    sds = X_train.std(ddof=0).to_numpy()
    assert not np.allclose(sds, 1.0, atol=1e-6)


def test_scaler_is_fitted_on_train_rows_only():
    from ingest.modeling import _apply_feature_scaler, _fit_feature_scaler

    train = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]})
    later = pd.DataFrame({"a": [500.0]})
    scaler = _fit_feature_scaler(train)
    mu, sd = scaler["a"]
    assert mu == pytest.approx(3.0)
    # The far-future row is scaled by the TRAIN statistics -- it does not
    # drag the mean toward itself, which is the whole point.
    assert float(_apply_feature_scaler(later, scaler)["a"].iloc[0]) == pytest.approx((500.0 - 3.0) / sd)


def test_constant_train_column_does_not_divide_by_zero():
    from ingest.modeling import _apply_feature_scaler, _fit_feature_scaler

    scaler = _fit_feature_scaler(pd.DataFrame({"flat": [7.0, 7.0, 7.0]}))
    out = _apply_feature_scaler(pd.DataFrame({"flat": [7.0, 9.0]}), scaler)
    assert np.isfinite(out["flat"].to_numpy()).all()


@pytest.mark.parametrize("strategy", [fit_forecast_ml_direct, fit_forecast_ml_recursive])
def test_linear_forecasts_stay_finite_with_a_wildly_scaled_regressor(strategy):
    r = _linear_call(strategy)
    assert np.isfinite(np.asarray(r.mean)).all()


def test_recursive_reuses_the_training_scaler_across_steps():
    # The recursive strategy fits ONE model up front. If each step refitted
    # the scaler on its own (growing, partly predicted) window, the model
    # would be fed rows on a scale it never saw.
    from ingest.modeling import _build_ml_features

    seen: list[dict | None] = []
    import ingest.modeling as mod

    real = mod._build_ml_features

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        seen.append(kwargs.get("transformers"))
        return out

    mod._build_ml_features = spy
    try:
        _linear_call(fit_forecast_ml_recursive, n=120, h=4)
    finally:
        mod._build_ml_features = real
    per_step = seen[1:]  # seen[0] is the initial fit, which has nothing yet
    assert per_step, "recursive must call the feature builder once per step"
    assert all(t is not None for t in per_step)
    assert all(t is per_step[0] for t in per_step)
    assert per_step[0].scaler is not None
    assert per_step[0].imputer is not None


# ------------------------------------------------ the linear variant is the estimator
def test_linear_variant_builds_its_own_estimator():
    from sklearn.linear_model import Lasso, LinearRegression, Ridge
    from ingest.modeling import _make_ml_estimator, linear_params
    m = "Linear/Ridge/Lasso"
    assert isinstance(_make_ml_estimator(m, linear_params("ols", None)), LinearRegression)
    assert isinstance(_make_ml_estimator(m, linear_params("ridge", None)), Ridge)
    lasso = _make_ml_estimator(m, linear_params("lasso", {"alpha": 0.3}))
    assert isinstance(lasso, Lasso) and lasso.alpha == 0.3
    # No variant at all keeps the old behaviour: Ridge.
    assert isinstance(_make_ml_estimator(m, None), Ridge)
    # A tuned alpha never leaks into OLS.
    assert "alpha" not in linear_params("ols", {"alpha": 5.0})
