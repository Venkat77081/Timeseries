"""Layer L1 (trend + tree on residuals) and the leak it replaces.

The property everything here protects: no value at or after the forecast
origin can change a forecast. The old "detrended" tree variant broke it by
feeding `y_t - trend_t` as an input at the predicted row; these tests fail
on that code and pass now.
"""
import io
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest

import app as appmod
from ingest import modeling as M
from ingest.hybrid import TrendModel, fit_trend, future_trend, positions, trend_for_dates

N, TRAIN, H, M_ = 300, 270, 7, 7
CFG = {"country": "US", "subdiv": None, "feature_budget": 30}


def _trending(seed=0, slope=0.8, noise=3.0):
    rng = np.random.default_rng(seed)
    t = np.arange(N)
    y = pd.Series(50 + slope * t + 10 * np.sin(2 * np.pi * t / M_) + rng.normal(0, noise, N))
    dates = pd.Series(pd.date_range("2023-01-01", periods=N, freq="D"))
    return dates, y


def _fit(model, strategy, hybrid, dates, y, mode="forced"):
    fn = M.fit_forecast_ml_direct if strategy == "direct" else M.fit_forecast_ml_recursive
    regs = pd.DataFrame(index=y.index)
    if hybrid:
        return appmod._fit_hybrid(fn, model, dates, y, regs, TRAIN, H, M_, "daily", CFG, [],
                                  0.9, 0.3, None, False, None).mean
    return fn(model, dates, y, regs, TRAIN, H, M_, "daily", "US", None, [], mode, 0.9, 0.3, 30,
              with_intervals=False).mean


# ------------------------------------------------------------- the leak
@pytest.mark.parametrize("model", ["XGBoost", "LightGBM", "RandomForest", "Linear/Ridge/Lasso"])
@pytest.mark.parametrize("strategy", ["direct", "recursive"])
@pytest.mark.parametrize("hybrid", [False, True])
def test_no_future_value_can_move_a_forecast(model, strategy, hybrid):
    dates, y = _trending()
    scrambled = y.copy()
    scrambled.iloc[TRAIN:] += np.random.default_rng(9).normal(0, 500, N - TRAIN)
    a = _fit(model, strategy, hybrid, dates, y)
    b = _fit(model, strategy, hybrid, dates, scrambled)
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)


def test_the_removed_input_feature_is_never_built():
    dates, y = _trending()
    X_train, _, _, cols, _ = M._build_ml_features(
        dates, y, pd.DataFrame(index=y.index), TRAIN, 1, M_, "daily", "US", None, [], "tree",
        "forced", 0.9, 0.3, 40)
    assert "residual_from_trend" not in X_train.columns
    assert "residual_from_trend" not in cols


# -------------------------------------------------------- what L1 buys
def test_the_hybrid_follows_a_trend_the_plain_tree_flattens():
    dates, y = _trending(slope=1.5, noise=1.0)
    truth = (50 + 1.5 * np.arange(TRAIN, TRAIN + H) + 10 * np.sin(2 * np.pi * np.arange(TRAIN, TRAIN + H) / M_))
    plain = _fit("XGBoost", "direct", False, dates, y, mode="off")
    hybrid = _fit("XGBoost", "direct", True, dates, y)
    plain_err = float(np.mean(np.abs(plain - truth)))
    hybrid_err = float(np.mean(np.abs(hybrid - truth)))
    assert hybrid_err < plain_err
    assert hybrid_err / float(np.mean(truth)) < 0.05


def test_the_hybrid_records_its_trend_for_the_bundle():
    dates, y = _trending()
    fc = appmod._fit_hybrid(M.fit_forecast_ml_direct, "XGBoost", dates, y, pd.DataFrame(index=y.index),
                            TRAIN, H, M_, "daily", CFG, [], 0.9, 0.3, None, True, None)
    stored = fc.fitted["hybrid_trend"]
    assert stored["type"] == "hybrid"
    tm = TrendModel.from_json(stored)
    # The stored trend is the one fitted on the TRAIN rows only.
    again = fit_trend(dates.iloc[:TRAIN], y.iloc[:TRAIN], M_)
    np.testing.assert_allclose(tm.coef, again.coef)
    # Bounds carry the trend too, so the interval still contains the mean.
    assert np.all(fc.lower <= fc.mean) and np.all(fc.mean <= fc.upper)


# --------------------------------------------------------- the trend model
def test_positions_stay_exact_on_a_monthly_grid_over_a_decade():
    dates = pd.Series(pd.date_range("2010-01-01", periods=120, freq="MS"))
    tm = fit_trend(dates, pd.Series(np.arange(120, dtype=float)), 12)
    assert list(positions(dates, tm.anchor, tm.step_seconds)) == list(range(120))


def test_a_history_that_starts_later_gets_the_same_positions():
    dates = pd.Series(pd.date_range("2023-01-01", periods=200, freq="D"))
    y = pd.Series(10 + 0.5 * np.arange(200))
    tm = fit_trend(dates, y, 7)
    later = dates.iloc[50:]
    np.testing.assert_allclose(trend_for_dates(tm, later), trend_for_dates(tm, dates)[50:])
    np.testing.assert_allclose(future_trend(tm, later, 3), future_trend(tm, dates, 3))


def test_the_trend_recovers_a_clean_line():
    dates = pd.Series(pd.date_range("2023-01-01", periods=200, freq="D"))
    y = pd.Series(10 + 0.5 * np.arange(200))
    tm = fit_trend(dates, y, 7)
    np.testing.assert_allclose(future_trend(tm, dates, 3), 10 + 0.5 * np.arange(200, 203), rtol=1e-3)


def test_short_or_empty_windows_fall_back_safely():
    dates = pd.Series(pd.date_range("2023-01-01", periods=2, freq="D"))
    tm = fit_trend(dates, pd.Series([5.0, np.nan]), 7)
    assert tm.harmonics == 0
    np.testing.assert_allclose(future_trend(tm, dates, 2), [5.0, 5.0])


# --------------------------------------------------------------- the API
def _session():
    from test_app_caveats import _session_with_a_price_regressor
    return _session_with_a_price_regressor()


def test_layers_default_to_off_and_only_built_ones_can_be_switched_on():
    c, fid = _session()
    layers = {x["id"]: x for x in c.get(f"/api/files/{fid}/layers").get_json()["layers"]}
    assert not any(x["enabled"] for x in layers.values())
    assert layers["hybrid"]["implemented"] is True
    ok = c.post(f"/api/files/{fid}/layers", json={"layers": {"hybrid": {"enabled": True}}})
    assert ok.status_code == 200
    assert {x["id"]: x["enabled"] for x in ok.get_json()["layers"]}["hybrid"] is True
    # Every layer is built now; a prerequisite that is off still refuses.
    refused = c.post(f"/api/files/{fid}/layers", json={"layers": {"online": {"enabled": True}}})
    assert refused.status_code == 400
    assert "Needs L2" in refused.get_json()["error"]


def test_switching_l1_on_adds_hybrid_rows_at_step_20():
    c, fid = _session()
    def variants():
        rows = c.get(f"/api/files/{fid}/eligibility").get_json()["rows"]
        return {r["variant"] for r in rows if r["model"] == "XGBoost"}
    assert variants() == {"standard"}
    c.post(f"/api/files/{fid}/layers", json={"layers": {"hybrid": {"enabled": True}}})
    assert variants() == {"standard", "hybrid"}


def test_switching_a_layer_clears_stale_model_results():
    c, fid = _session()
    s = appmod.SESSIONS[fid]
    c.get(f"/api/files/{fid}/split")
    s["tune_results"] = {"": {"rows": [{"model": "ETS", "variant": "seasonal"}]}}
    r = c.post(f"/api/files/{fid}/layers", json={"layers": {"hybrid": {"enabled": True}}})
    assert r.headers.get("X-Model-Results-Dropped") == "1"
    assert "tune_results" not in s


def test_an_earlier_step_20_selection_gains_and_loses_the_hybrid_rows():
    c, fid = _session()
    s = appmod.SESSIONS[fid]
    s["eligibility_selection"] = {"": ["XGBoost::standard", "ETS::seasonal"]}
    c.post(f"/api/files/{fid}/layers", json={"layers": {"hybrid": {"enabled": True}}})
    assert s["eligibility_selection"][""] == ["XGBoost::standard", "ETS::seasonal", "XGBoost::hybrid"]
    c.post(f"/api/files/{fid}/layers", json={"layers": {"hybrid": {"enabled": False}}})
    assert s["eligibility_selection"][""] == ["XGBoost::standard", "ETS::seasonal"]
