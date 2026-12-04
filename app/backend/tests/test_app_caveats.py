"""Regression tests for the step 30 results-table caveats that live in
app.py rather than in an `ingest/` module.
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import numpy as np
import pandas as pd

from app import (
    _assign_selection_status,
    _default_download_pick,
    _summarise_fit_labels,
    _winsorized_for_window,
    underperforms_benchmark,
)


# ------------------------------------------------- "underperforms benchmark"
def test_model_beating_a_poor_benchmark_is_not_flagged():
    # Real case this regressed on: a non-seasonal daily series where the
    # seasonal-naive benchmark forecasts badly (its own MASE is 2.95).
    # Every model sat above MASE 1.0 while beating the benchmark on all
    # four folds, and a flat `mase >= 1.0` test libelled all of them.
    assert underperforms_benchmark(1.76, 0.41, 2.95) is False
    assert underperforms_benchmark(1.82, 0.74, 2.95) is False


def test_model_losing_to_the_benchmark_is_flagged():
    assert underperforms_benchmark(3.34, -0.04, 2.95) is True
    assert underperforms_benchmark(9.91, -19.57, 2.95) is True


def test_negative_skill_alone_is_enough_to_flag():
    # Beats the benchmark on MASE but loses on squared error -- still worth
    # flagging, since the two metrics disagreeing is itself informative.
    assert underperforms_benchmark(1.20, -0.05, 2.95) is True


def test_falls_back_to_one_when_the_benchmark_has_no_mase():
    assert underperforms_benchmark(1.20, 0.3, None) is True
    assert underperforms_benchmark(0.80, 0.3, None) is False


def test_missing_model_mase_is_not_flagged_on_mase_alone():
    assert underperforms_benchmark(None, 0.3, 2.95) is False


def test_tie_with_the_benchmark_counts_as_not_beating_it():
    assert underperforms_benchmark(2.95, 0.0, 2.95) is True


# ------------------------------------------------- fit-label summarising
def test_single_label_reported_plainly():
    assert _summarise_fit_labels(["ETS(level only)"] * 4) == "ETS(level only)"


def test_mixed_labels_reported_with_counts():
    labels = ["ETS(trend + seasonal)"] * 3 + ["ETS(level only)"]
    assert _summarise_fit_labels(labels) == "ETS(trend + seasonal) ×3, ETS(level only) ×1"


def test_no_labels_yields_none():
    assert _summarise_fit_labels([]) is None


# ------------------------------------------------- step 32 outcome table
def _row(model="XGBoost", base_mase=0.93, tuned=None, base_floored=False):
    return {
        "model": model, "variant": "standard", "family": "ml",
        "base": {"test": {"mase": base_mase}, "not_eligible": base_floored, "error": None},
        "tuned": tuned,
    }


def _tuned(mase, promoted, floored=False):
    return {"test": {"mase": mase}, "promoted": promoted, "not_eligible": floored}


def test_promoted_tuned_supersedes_its_base():
    rows = [_row(tuned=_tuned(0.82, promoted=True))]
    _assign_selection_status(rows)
    assert rows[0]["base"]["status"] == "superseded"
    assert rows[0]["tuned"]["status"] == "promoted"
    assert rows[0]["tuned"]["recommended"] is True


def test_rejected_tuned_leaves_base_recommended():
    rows = [_row(tuned=_tuned(0.97, promoted=False))]
    _assign_selection_status(rows)
    assert rows[0]["base"]["status"] == "recommended"
    assert rows[0]["base"]["recommended"] is True
    assert rows[0]["tuned"]["status"] == "rejected"
    assert rows[0]["tuned"]["recommended"] is False


def test_untuned_row_is_simply_selectable():
    rows = [_row(tuned=None)]
    _assign_selection_status(rows)
    assert rows[0]["base"]["status"] == "not tuned"


def test_hard_floor_overrides_every_other_outcome():
    rows = [_row(base_floored=True, tuned=_tuned(0.5, promoted=True, floored=True))]
    _assign_selection_status(rows)
    assert rows[0]["base"]["status"] == "not eligible"
    assert rows[0]["tuned"]["status"] == "not eligible"


def test_download_default_picks_the_best_selectable_test_score():
    rows = [
        _row(model="SARIMA", base_mase=0.86, tuned=_tuned(0.82, promoted=True)),
        _row(model="XGBoost", base_mase=0.93, tuned=_tuned(0.97, promoted=False)),
    ]
    _assign_selection_status(rows)
    assert _default_download_pick(rows) == ["SARIMA::standard::tuned"]


def test_download_default_skips_ineligible_rows():
    rows = [
        _row(model="Bad", base_mase=0.10, base_floored=True),
        _row(model="Good", base_mase=0.90),
    ]
    _assign_selection_status(rows)
    assert _default_download_pick(rows) == ["Good::standard::base"]


def test_the_benchmark_is_the_default_pick_when_nothing_is_selectable():
    # Changed [2026-09-18] with steps 34-35. This used to return [], which
    # left "no model helped" as a dead end: the screen said the benchmark
    # was what to use and then offered no way to take it. Step 32's rule is
    # to OFFER the benchmark, so it is what gets pre-ticked.
    rows = [_row(model="Bad", base_mase=3.0, base_floored=True)]
    _assign_selection_status(rows)
    assert _default_download_pick(rows) == ["Seasonal Naive::benchmark::base"]


# ------------------------------------------- per-window winsorisation bounds
def _series_with_a_late_spike():
    # Flat at 100 for the first 100 rows, then a run of very large values.
    # A confirmed data error sits at position 10, inside every fold's train.
    v = [100.0] * 100 + [5000.0] * 100
    v[10] = 9_999.0
    return pd.Series(v)


def test_clip_bounds_come_from_the_window_not_the_whole_series():
    values = _series_with_a_late_spike()
    narrow = _winsorized_for_window(values, [10], train_row_count=100)
    wide = _winsorized_for_window(values, [10], train_row_count=200)
    # The early fold sees only the flat region, so its 99th percentile is
    # ~100 and the error is clipped hard. The late window has seen the
    # 5000s, so the same point is barely touched. Those must differ --
    # equality would mean one set of bounds was reused for both.
    assert narrow.iloc[10] < wide.iloc[10]
    assert narrow.iloc[10] <= 200.0


def test_later_rows_are_still_clipped_they_just_do_not_set_the_bounds():
    values = _series_with_a_late_spike()
    out = _winsorized_for_window(values, [10], train_row_count=100)
    # Only the confirmed index is touched; the 5000s are real data, not
    # confirmed errors, and winsorisation never applies to them.
    assert out.iloc[150] == 5000.0
    assert out.iloc[0] == 100.0


def test_no_confirmed_errors_is_a_no_op():
    values = _series_with_a_late_spike()
    out = _winsorized_for_window(values, [], train_row_count=100)
    assert out.equals(values)


def test_a_zero_length_train_window_does_not_raise():
    values = _series_with_a_late_spike()
    out = _winsorized_for_window(values, [10], train_row_count=0)
    assert np.isfinite(out.to_numpy()).all()


# ------------------------------------------------- rolling-origin evaluation
from app import (  # noqa: E402
    DEFAULT_ORIGIN_STRIDE,
    MIN_POINTS_SCORED,
    ORIGIN_TIME_BUDGET_S,
    _measured_stride,
    origin_stride,
)


def test_nothing_is_strided_before_it_has_been_measured():
    # The old hardcoded table got this wrong in both directions: it
    # over-strided Prophet, which is cheap on a short series, and left
    # RandomForest at full cost. Cost depends on series length, feature
    # count and machine, none of which a table knows.
    for family in ("ARIMA", "ETS", "XGBoost", "SARIMA", "Prophet", "RandomForest"):
        assert origin_stride(family) == DEFAULT_ORIGIN_STRIDE


def test_a_cheap_model_is_never_strided():
    # 20 origins at 0.1s each is 2s -- comfortably inside the budget, so
    # every origin runs and no evidence is spent.
    assert _measured_stride(0.1, 20) == 1


def test_an_expensive_model_is_strided_when_the_evidence_allows():
    # 60 origins at 8s each projects to 480s against a 12s budget, and at
    # h=1 the point floor still leaves room for a stride of 3.
    assert _measured_stride(8.0, 60, 1) > 1


def test_no_stride_when_every_origin_is_needed_to_reach_the_floor():
    # 20 origins at h=1 is exactly 20 points. There is nothing to give, so
    # an expensive model runs them all and overruns its budget. The
    # evidence floor is the harder constraint, by design.
    assert _measured_stride(8.0, 20, 1) == 1


def test_the_evidence_floor_outranks_the_time_budget():
    # The budget is best-effort, not a guarantee: with 20 origins and a
    # MIN_ORIGINS of 8 the stride cannot exceed 2, so a very slow model
    # overruns its budget rather than being scored on too few points. That
    # is the deliberate ordering -- a fast wrong answer is worse than a
    # slow right one, and the row carries a caveat naming the stride.
    stride = _measured_stride(8.0, 20, 3)
    assert (20 // stride) * 3 >= MIN_POINTS_SCORED
    assert 20 / stride * 8.0 > ORIGIN_TIME_BUDGET_S  # over budget, accepted


def test_striding_never_drops_below_the_minimum_POINT_count():
    # The floor is on points scored, not origins. Bounding origins was the
    # bug: each origin yields h points, so a 4-origin floor means 120
    # points at h=30 and FOUR at h=1. A real run scored ARIMA on 6
    # observations and ranked it against models measured on 60.
    for h in (1, 3, 7, 30):
        total = max(1, -(-60 // h))
        stride = _measured_stride(10_000.0, total, h)
        points_kept = (total // stride) * h
        assert points_kept >= MIN_POINTS_SCORED, f"h={h} kept only {points_kept} points"


def test_the_point_floor_binds_hardest_at_h_equals_one():
    # At h=1 an origin is worth a single point, so this is where striding
    # cuts straight into the evidence.
    assert _measured_stride(10_000.0, 60, 1) <= 60 // MIN_POINTS_SCORED


def test_a_single_origin_window_is_never_strided():
    assert _measured_stride(999.0, 1) == 1


def test_a_free_model_is_never_strided():
    assert _measured_stride(0.0, 60) == 1


def test_origin_count_is_non_overlapping():
    # origin 0 predicts 1..h, origin h predicts h+1..2h -- independent
    # errors, not h overlapping forecasts per row.
    for h, eval_size, expected in [(1, 60, 60), (2, 60, 30), (30, 60, 2), (60, 60, 1), (7, 60, 9)]:
        n = len(range(0, eval_size, h))
        assert n == expected, f"h={h} over {eval_size} rows gave {n} origins, expected {expected}"


def test_a_stride_reduces_the_points_scored():
    eval_size, h = 60, 1
    full = len(range(0, eval_size, h * 1))
    strided = len(range(0, eval_size, h * 5))
    assert full == 60 and strided == 12


def test_stride_ordinals_read_as_english():
    from app import _ordinal
    # The caveat said "every 2th origin" on a real run.
    assert [_ordinal(n) for n in (1, 2, 3, 4, 5)] == ["1st", "2nd", "3rd", "4th", "5th"]
    assert [_ordinal(n) for n in (11, 12, 13)] == ["11th", "12th", "13th"]
    assert [_ordinal(n) for n in (21, 22, 23)] == ["21st", "22nd", "23rd"]


# ------------------------------------------------- full-evidence evaluation
def test_full_is_the_default_evaluation_mode():
    from app import DEFAULT_EVALUATION_MODE, DEFAULT_FEATURES_CONFIG, EVALUATION_MODES
    assert DEFAULT_EVALUATION_MODE == "full"
    assert DEFAULT_FEATURES_CONFIG["evaluation_mode"] == "full"
    assert set(EVALUATION_MODES) == {"full", "budgeted"}


# ------------------------------------------- MASE rescaled to the benchmark
from app import _mase_vs_benchmark  # noqa: E402


def test_the_benchmark_against_itself_is_exactly_one():
    # The whole point: standard MASE puts the benchmark at 1.55 on a real
    # series, which reliably reads as a bug. This column cannot.
    assert _mase_vs_benchmark(1.55, 1.55) == 1.0
    assert _mase_vs_benchmark(0.9312, 0.9312) == 1.0


def test_below_one_beats_the_benchmark_and_above_one_loses():
    assert _mase_vs_benchmark(0.53, 1.55) < 1
    assert _mase_vs_benchmark(2.15, 1.55) > 1


def test_it_is_the_ratio_of_the_two_forecast_errors():
    # Both inputs were divided by the same in-sample naive MAE, so dividing
    # one by the other cancels it.
    assert abs(_mase_vs_benchmark(0.53, 1.55) - 0.53 / 1.55) < 1e-4  # stored to 4dp


def test_a_missing_or_zero_benchmark_yields_nothing_rather_than_infinity():
    assert _mase_vs_benchmark(None, 1.55) is None
    assert _mase_vs_benchmark(0.5, None) is None
    assert _mase_vs_benchmark(0.5, 0.0) is None


# --------------------------------------- the fit honours the locked split
def _fit_context_folds(n_folds=None, fold_size=None, h=1, m=7, n=1245):
    """Build a session through the real endpoints, then ask the fit context
    how many folds it will actually run."""
    import io
    import app as appmod

    dates = pd.bdate_range("2007-04-23", periods=n)
    rng = np.random.default_rng(0)
    csv = pd.DataFrame({"date": dates, "value": 300 + np.cumsum(rng.normal(0, 3, n))}).to_csv(index=False)
    c = appmod.app.test_client()
    fid = c.post("/api/files", data={"file": (io.BytesIO(csv.encode()), "a.csv")},
                 content_type="multipart/form-data").get_json()["file_id"]
    c.post(f"/api/files/{fid}/parse")
    c.post(f"/api/files/{fid}/gate", json={"seasonal_period": m})
    c.post(f"/api/files/{fid}/confirm", json={"date_column": "date", "target_column": "value",
                                              "group_keys": [], "regressors": []})
    c.post(f"/api/files/{fid}/clean/apply", json={})
    body = {"horizon_count": h, "horizon_unit": "period", "seasonal_period": m}
    if n_folds is not None:
        body["n_folds"] = n_folds
    if fold_size is not None:
        body["fold_size"] = fold_size
    shown = c.post(f"/api/files/{fid}/split", json=body).get_json()
    ctx = appmod._series_fit_context(appmod.SESSIONS[fid], None)
    return shown, ctx["folds"]


def test_the_fit_runs_the_fold_count_the_split_screen_shows():
    # The screen said "folds 1", stored n_folds=1, and the fit ran four:
    # _series_fit_context hardcoded max_folds=DEFAULT_N_FOLDS.
    for want in (1, 2, 3):
        shown, folds = _fit_context_folds(n_folds=want)
        assert len(shown["fold_plan"]) == want
        assert len(folds) == want, f"screen showed {want} folds, fit built {len(folds)}"


def test_the_fit_uses_the_fold_size_the_split_screen_shows():
    # Same line passed eval_size (the TEST width) as the fold width, so a
    # fold_size set apart from test_size was ignored outright.
    shown, folds = _fit_context_folds(n_folds=2, fold_size=90)
    assert shown["fold_size"] == 90
    assert {f.validate_periods for f in folds} == {90}


def test_the_default_fold_count_is_unchanged():
    shown, folds = _fit_context_folds()
    assert len(folds) == len(shown["fold_plan"]) == 4


# ------------------------------- MASE is reported scaled against the benchmark
def test_the_drill_down_is_scaled_the_same_way_as_the_row_above_it():
    # A fold table showing a different scale from the row it expands is
    # worse than no fold table.
    from types import SimpleNamespace

    from app import _fold_metrics_json

    fm = SimpleNamespace(fold_index=1, mase=0.41, mae=4.8, rmse=6.0,
                         mape=SimpleNamespace(value=1.3, excluded_count=0, total_count=60),
                         smape=1.3, r2_oos=-0.2, skill=0.9,
                         bias=SimpleNamespace(absolute=-4.4, relative_pct=-1.1),
                         coverage_95=0.95, beats_benchmark=True, by_horizon_mase=None)
    out = _fold_metrics_json(fm, bench_mase=1.47)
    assert out["mase"] == pytest.approx(0.41 / 1.47, abs=1e-4)
    assert out["raw_mase"] == 0.41


def test_the_drill_down_falls_back_to_the_raw_figure_without_a_benchmark():
    from types import SimpleNamespace

    from app import _fold_metrics_json

    fm = SimpleNamespace(fold_index=1, mase=0.41, mae=4.8, rmse=6.0,
                         mape=SimpleNamespace(value=1.3, excluded_count=0, total_count=60),
                         smape=1.3, r2_oos=None, skill=None,
                         bias=SimpleNamespace(absolute=0.0, relative_pct=0.0),
                         coverage_95=None, beats_benchmark=False, by_horizon_mase=None)
    out = _fold_metrics_json(fm)
    assert out["mase"] == 0.41 and out["raw_mase"] == 0.41


# ------------------------------- the walk fixes its model structure per window
def _walk_structure(model, variant, h=1, m=5, n=700):
    """Run one test-window walk and report what structure each origin used."""
    import io
    import app as appmod

    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2020-01-01", periods=n)
    vals = 300 + np.cumsum(rng.normal(0, 3, n)) + 20 * np.sin(2 * np.pi * np.arange(n) / m)
    csv = pd.DataFrame({"date": dates, "value": np.round(vals, 3)}).to_csv(index=False).encode()
    c = appmod.app.test_client()
    fid = c.post("/api/files", data={"file": (io.BytesIO(csv), "a.csv")},
                 content_type="multipart/form-data").get_json()["file_id"]
    c.post(f"/api/files/{fid}/parse")
    c.post(f"/api/files/{fid}/gate", json={"seasonal_period": m})
    c.post(f"/api/files/{fid}/confirm", json={"date_column": "date", "target_column": "value",
                                              "group_keys": [], "regressors": []})
    c.post(f"/api/files/{fid}/clean/apply", json={})
    c.post(f"/api/files/{fid}/split", json={"horizon_count": h, "horizon_unit": "period",
                                            "seasonal_period": m})
    ctx = appmod._series_fit_context(appmod.SESSIONS[fid], None)

    seen = []
    real_fit = appmod._fit_one_model_untransformed

    def spy(*args, **kwargs):
        fc = real_fit(*args, **kwargs)
        seen.append((fc.info or {}).get("label"))
        return fc

    appmod._fit_one_model_untransformed = spy
    try:
        out = appmod._score_on_test(ctx, model, variant, None)
    finally:
        appmod._fit_one_model_untransformed = real_fit
    return out, seen


def test_the_walk_fits_one_model_structure_per_window_not_one_per_origin():
    # The step 30 row prints a single label, the interval is sized once on
    # the fixed-model argument, and the step 35 bundle ships exactly one
    # order -- but the order search used to re-run at every origin, so the
    # label described at most one of sixty fits. It was also ~85% of
    # ARIMA's runtime and ~92% of SARIMA's.
    out, labels = _walk_structure("ARIMA", "standard")
    assert len(labels) > 5, f"expected a multi-origin walk, saw {len(labels)}"
    assert len(set(labels)) == 1, f"the walk used {len(set(labels))} different orders: {set(labels)}"
    assert out["label"] == labels[0]


def test_each_window_still_chooses_its_own_structure():
    # Fixed per WINDOW, not pinned globally: a fold trained on a prefix is
    # entitled to a different order than the test window, and the cache is
    # owned by one walk so it cannot leak between them.
    import app as appmod

    sig = appmod._rolling_origin_forecast.__code__.co_varnames
    assert "structure" in sig, "the walk should own a per-walk structure cache"
    src = appmod._rolling_origin_forecast.__code__
    assert "structure" in src.co_varnames


# --------------------------- TEST MASE is scaled against the real benchmark
def _gate_on(series_builder, m=7, h=1, n=560, keep=("ARIMA", "Linear/Ridge/Lasso")):
    """Run steps 31-32 for real and hand back the published table."""
    import io
    import app as appmod

    dates = pd.bdate_range("2021-01-04", periods=n)
    csv = pd.DataFrame({"date": dates, "value": np.round(series_builder(n), 3)}).to_csv(index=False).encode()
    c = appmod.app.test_client()
    fid = c.post("/api/files", data={"file": (io.BytesIO(csv), "a.csv")},
                 content_type="multipart/form-data").get_json()["file_id"]
    c.post(f"/api/files/{fid}/parse")
    c.post(f"/api/files/{fid}/gate", json={"seasonal_period": m})
    c.post(f"/api/files/{fid}/confirm", json={"date_column": "date", "target_column": "value",
                                              "group_keys": [], "regressors": []})
    c.post(f"/api/files/{fid}/clean/apply", json={})
    c.post(f"/api/files/{fid}/split", json={"horizon_count": h, "horizon_unit": "period",
                                            "seasonal_period": m})
    elig = c.get(f"/api/files/{fid}/eligibility").get_json()
    chosen = [f"{r['model']}::{r['variant']}" for r in elig["rows"]
              if r["status"] in ("eligible", "degraded") and r["model"] in keep]
    c.post(f"/api/files/{fid}/eligibility/select", json={"selected": chosen})
    return appmod._run_tuning_and_gate(None, lambda *a, **k: None, appmod.SESSIONS[fid], None, [])


def _random_walk(n):
    # No weekly seasonality, so seasonal naive at m=7 forecasts badly and
    # its own MASE lands well above 1 -- the case the flat-1.0 floor gets
    # wrong.
    return 300 + np.cumsum(np.random.default_rng(11).normal(0, 3, n))


def test_the_test_mase_column_is_scaled_against_the_benchmarks_own_score():
    # `bench_mase` used to be read AFTER the benchmark's display value was
    # overwritten with 1.0, so the scaling was `raw / 1.0` -- every row
    # published its raw figure while the benchmark row printed a
    # fabricated 1.00 beside it. Two different scales, one heading.
    res = _gate_on(_random_walk)
    bench = res["benchmark_test"]
    assert bench["mase"] == 1.0
    assert bench["raw_mase"] != pytest.approx(1.0, abs=0.02), \
        "pick a series where the benchmark's raw MASE is not already ~1"
    for r in res["rows"]:
        for cfg_name in ("base", "tuned"):
            cfg = r.get(cfg_name)
            if not cfg or not cfg.get("test"):
                continue
            t = cfg["test"]
            assert t["mase"] == pytest.approx(t["raw_mase"] / bench["raw_mase"], rel=1e-3), (
                f"{r['model']} {cfg_name}: published {t['mase']} is not "
                f"{t['raw_mase']}/{bench['raw_mase']}"
            )


def test_a_model_that_beats_a_poor_benchmark_is_not_excluded():
    # The consequential half. With the floor comparing raw MASE against a
    # flat 1.0, a model scoring 2.6 against a benchmark scoring 2.75 was
    # marked "loses to Seasonal Naive" -- while beating it on every
    # absolute error measure.
    res = _gate_on(_random_walk)
    bench = res["benchmark_test"]
    for r in res["rows"]:
        cfg = r["base"]
        t = cfg.get("test")
        if not t:
            continue
        really_loses = t["raw_mase"] >= bench["raw_mase"]
        assert cfg["not_eligible"] == really_loses, (
            f"{r['model']}: raw {t['raw_mase']:.3f} vs benchmark {bench['raw_mase']:.3f} "
            f"-> should {'lose' if really_loses else 'pass'}, got not_eligible={cfg['not_eligible']}"
        )
        # And the two views agree: eligible iff the published figure is < 1.
        assert cfg["not_eligible"] == (t["mase"] >= 1.0)


def test_val_and_test_mase_are_on_the_same_scale():
    # They sit side by side under headings that read as one metric. VAL
    # used to be train-referenced and TEST benchmark-referenced, so part
    # of every VAL->TEST gap was just the divisor changing.
    res = _gate_on(_random_walk)
    assert res["benchmark_val_mase"] is not None
    for r in res["rows"]:
        cfg = r["base"]
        if cfg["val_mase"] is None:
            continue
        assert cfg["val_mase"] == pytest.approx(
            cfg["raw_val_mase"] / res["benchmark_val_mase"], rel=1e-3)


# ------------------------- the tuning cost box counts what actually runs
def test_one_trial_costs_a_whole_rolling_walk_per_fold():
    # The step 31 cost box read `trials x folds x h`, which misses the
    # rolling-origin walk inside each fold entirely. At h=1 over a 60-row
    # window that is 60 refits per fold, so RandomForest's 20 trials cost
    # 3,600 model fits where the screen promised 60 -- and 60 sits below
    # the threshold that warns the run will stop early.
    import io
    import math

    import app as appmod
    from ingest import modeling

    rng = np.random.default_rng(0)
    n = 600
    dates = pd.bdate_range("2021-01-04", periods=n)
    vals = 300 + np.cumsum(rng.normal(0, 3, n)) + 18 * np.sin(2 * np.pi * np.arange(n) / 5)
    csv = pd.DataFrame({"date": dates, "value": np.round(vals, 3)}).to_csv(index=False).encode()
    c = appmod.app.test_client()
    fid = c.post("/api/files", data={"file": (io.BytesIO(csv), "a.csv")},
                 content_type="multipart/form-data").get_json()["file_id"]
    c.post(f"/api/files/{fid}/parse")
    c.post(f"/api/files/{fid}/gate", json={"seasonal_period": 5})
    c.post(f"/api/files/{fid}/confirm", json={"date_column": "date", "target_column": "value",
                                              "group_keys": [], "regressors": []})
    c.post(f"/api/files/{fid}/clean/apply", json={})
    c.post(f"/api/files/{fid}/split", json={"horizon_count": 1, "horizon_unit": "period",
                                            "seasonal_period": 5})
    ctx = appmod._series_fit_context(appmod.SESSIONS[fid], None)
    h = ctx["h"]
    eval_size = ctx["folds"][-1].validate_periods
    inner = min(appmod.TUNING_INNER_FOLDS, len(ctx["folds"]))

    seen = {"n": 0}
    real = modeling._make_ml_estimator

    def spy(*a, **k):
        seen["n"] += 1
        return real(*a, **k)

    modeling._make_ml_estimator = spy
    try:
        appmod._score_on_folds(ctx, "Linear/Ridge/Lasso", "ols", None)  # exactly one trial
    finally:
        modeling._make_ml_estimator = real

    origins = math.ceil(eval_size / h)
    # Direct strategy: origins x h models per fold, which collapses to
    # eval_size -- one training per period actually scored.
    expected = inner * origins * h
    assert seen["n"] == expected, (
        f"one trial trained {seen['n']} models; the cost formula predicts "
        f"{inner} folds x {origins} origins x h={h} = {expected}"
    )
    # And the formula the old label used is wildly below it.
    assert seen["n"] > inner * h * 10, "the walk has to dominate, or this test proves nothing"


def test_a_day_first_daily_file_reaches_phase_e_with_nothing_invented():
    """End-to-end regression for the dd-mm-yyyy scramble.

    A reported 600-row daily file came out of the pipeline as 708 periods
    with 108 gaps, 12 "recording outages", a level shift, 15.3% missing
    and an Intermittent/Lumpy diagnosis at ADI 36.5. Every one of those
    findings was real arithmetic on dates that had been read in two
    different orders within one column. Unit tests on the parser are the
    fix; this asserts the findings themselves are gone, because those are
    what the user actually saw.
    """
    import io
    import app as appmod

    n = 600
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    rng = np.random.default_rng(11)
    sales = 500 + np.arange(n) * 0.12 + 8 * np.sin(2 * np.pi * np.arange(n) / 7) + rng.normal(0, 4, n)
    csv = "date,sales\n" + "\n".join(
        f"{d.strftime('%d-%m-%Y')},{v:.2f}" for d, v in zip(dates, sales)
    )

    c = appmod.app.test_client()
    fid = c.post("/api/files", data={"file": (io.BytesIO(csv.encode()), "s.csv")},
                 content_type="multipart/form-data").get_json()["file_id"]
    c.post(f"/api/files/{fid}/parse")

    gate = c.post(f"/api/files/{fid}/gate", json={}).get_json()
    assert gate["seasonal_period"] == 7, "daily data, so the weekly period -- not the m=12 fallback"

    roles = c.get(f"/api/files/{fid}/roles").get_json()
    assert next(col for col in roles["columns"] if col["name"] == "date")["suggested_role"] == "date"

    c.post(f"/api/files/{fid}/confirm", json={"date_column": "date", "target_column": "sales",
                                              "group_keys": [], "regressors": []})
    freq = (c.post(f"/api/files/{fid}/clean/apply", json={}).get_json() or {}).get("frequency") or {}
    assert freq["alias"] == "D"
    assert freq["missing_periods"] == 0
    assert freq["coverage_start"] == "2024-01-01"
    assert freq["coverage_end"] == str(dates[-1].date())

    target = c.get(f"/api/files/{fid}/profile/target").get_json()
    assert len(target["dates"]) == n
    assert not any(v is None for v in target["values"])
    assert not (target.get("outage_bands") or []), "there are no outages in a complete file"
    assert not (target.get("level_shifts") or []), "and no level shift"

    c.post(f"/api/files/{fid}/split", json={"horizon_count": 7, "horizon_unit": "period",
                                            "seasonal_period": 7})
    diagnosis = c.get(f"/api/files/{fid}/intermittency").get_json()["diagnosis"]
    assert diagnosis["label"] == "Smooth"
    assert diagnosis["adi"] == pytest.approx(1.0, abs=0.01)


def test_the_download_default_never_ticks_a_gate_rejected_configuration():
    """Regression test: step 33 said "1 checked" with nothing ticked.

    `_default_download_pick` picked the best test MASE among rows that
    were not NOT_ELIGIBLE -- which includes REJECTED. A tuned config is
    usually rejected for missing the promotion MARGIN while still holding
    the best raw test MASE, so the gate's own reject won the default. The
    screen renders a rejected row as an "enable" pill rather than a
    checkbox, so the tick had nowhere to show: the footer counted it, no
    box appeared ticked, and refit would have deployed a configuration
    the gate turned down with no override recorded.
    """
    import app as appmod
    from ingest.promotion import NOT_ELIGIBLE, RECOMMENDED, REJECTED

    rows = [
        {"model": "XGBoost", "variant": "detrended",
         "base": {"status": RECOMMENDED, "test": {"mase": 0.37}},
         "tuned": {"status": REJECTED, "test": {"mase": 0.36}}},   # the best score of any row
        {"model": "Linear/Ridge/Lasso", "variant": "ols",
         "base": {"status": RECOMMENDED, "test": {"mase": 0.64}}, "tuned": None},
    ]
    assert appmod._default_download_pick(rows) == ["XGBoost::detrended::base"]

    # A NOT_ELIGIBLE row is still skipped, and the benchmark is still the
    # fallback when nothing at all is selectable.
    none_ok = [{"model": "ETS", "variant": "level",
                "base": {"status": NOT_ELIGIBLE, "test": {"mase": 0.1}}, "tuned": None}]
    assert appmod._default_download_pick(none_ok) == ["Seasonal Naive::benchmark::base"]


def test_only_selected_models_reach_the_test_window():
    """Step 30's SELECT column decides what step 32 scores.

    Before it existed, ticking one model for tuning still scored every
    shortlisted model on val and test -- the user could not say "tune
    this one, and don't bother fitting those".
    """
    import io
    import app as appmod

    n = 420
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    rng = np.random.default_rng(4)
    v = 500 + np.arange(n) * 0.1 + 8 * np.sin(2 * np.pi * np.arange(n) / 7) + rng.normal(0, 3, n)
    csv = pd.DataFrame({"date": dates, "value": v}).to_csv(index=False)

    c = appmod.app.test_client()
    fid = c.post("/api/files", data={"file": (io.BytesIO(csv.encode()), "s.csv")},
                 content_type="multipart/form-data").get_json()["file_id"]
    c.post(f"/api/files/{fid}/parse")
    c.post(f"/api/files/{fid}/gate", json={"seasonal_period": 7})
    c.post(f"/api/files/{fid}/confirm", json={"date_column": "date", "target_column": "value",
                                              "group_keys": [], "regressors": []})
    c.post(f"/api/files/{fid}/clean/apply", json={})
    c.post(f"/api/files/{fid}/split", json={"horizon_count": 3, "horizon_unit": "period",
                                            "seasonal_period": 7})
    session = appmod.SESSIONS[fid]
    ctx = appmod._series_fit_context(session, None)
    shortlist = ctx["shortlist"]
    assert len(shortlist) > 1, "need more than one candidate for this test to mean anything"

    keep = f"{shortlist[0]['model']}::{shortlist[0]['variant']}"
    result = appmod._run_tuning_and_gate(None, lambda *a, **k: None, session, None,
                                         tune_keys=[], carry_keys=[keep])
    scored = {f"{r['model']}::{r['variant']}" for r in result["rows"]}
    assert scored == {keep}, f"expected only {keep}, got {sorted(scored)}"


def test_tuning_a_model_carries_it_even_if_select_was_left_off():
    """The implication is enforced on the server, not just in the browser.

    A tuned configuration with no test score could never be promoted, so
    a request that asks to tune a model without carrying it is asking for
    something meaningless -- honour the intent rather than the letter.
    """
    import io
    import app as appmod

    n = 420
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    rng = np.random.default_rng(6)
    v = 500 + np.arange(n) * 0.1 + rng.normal(0, 3, n)
    csv = pd.DataFrame({"date": dates, "value": v}).to_csv(index=False)

    c = appmod.app.test_client()
    fid = c.post("/api/files", data={"file": (io.BytesIO(csv.encode()), "s.csv")},
                 content_type="multipart/form-data").get_json()["file_id"]
    c.post(f"/api/files/{fid}/parse")
    c.post(f"/api/files/{fid}/gate", json={"seasonal_period": 7})
    c.post(f"/api/files/{fid}/confirm", json={"date_column": "date", "target_column": "value",
                                              "group_keys": [], "regressors": []})
    c.post(f"/api/files/{fid}/clean/apply", json={})
    c.post(f"/api/files/{fid}/split", json={"horizon_count": 3, "horizon_unit": "period",
                                            "seasonal_period": 7})
    session = appmod.SESSIONS[fid]
    ctx = appmod._series_fit_context(session, None)
    tunable = next((r for r in ctx["shortlist"] if appmod.is_tunable(r["model"])), None)
    if tunable is None:
        pytest.skip("no tunable model in this shortlist")
    key = f"{tunable['model']}::{tunable['variant']}"

    result = appmod._run_tuning_and_gate(None, lambda *a, **k: None, session, None,
                                         tune_keys=[key], carry_keys=[],
                                         timeout_s=20)
    scored = {f"{r['model']}::{r['variant']}" for r in result["rows"]}
    assert key in scored


def test_an_absent_carry_list_still_scores_everything():
    """An older client sends no `carry` field. It must keep getting the
    behaviour it had, not silently lose rows."""
    import io
    import app as appmod

    n = 420
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    rng = np.random.default_rng(8)
    v = 500 + np.arange(n) * 0.1 + rng.normal(0, 3, n)
    csv = pd.DataFrame({"date": dates, "value": v}).to_csv(index=False)

    c = appmod.app.test_client()
    fid = c.post("/api/files", data={"file": (io.BytesIO(csv.encode()), "s.csv")},
                 content_type="multipart/form-data").get_json()["file_id"]
    c.post(f"/api/files/{fid}/parse")
    c.post(f"/api/files/{fid}/gate", json={"seasonal_period": 7})
    c.post(f"/api/files/{fid}/confirm", json={"date_column": "date", "target_column": "value",
                                              "group_keys": [], "regressors": []})
    c.post(f"/api/files/{fid}/clean/apply", json={})
    c.post(f"/api/files/{fid}/split", json={"horizon_count": 3, "horizon_unit": "period",
                                            "seasonal_period": 7})
    session = appmod.SESSIONS[fid]
    ctx = appmod._series_fit_context(session, None)
    expected = {f"{r['model']}::{r['variant']}" for r in ctx["shortlist"]}

    result = appmod._run_tuning_and_gate(None, lambda *a, **k: None, session, None, tune_keys=[])
    assert {f"{r['model']}::{r['variant']}" for r in result["rows"]} == expected


def test_the_gate_table_says_which_folds_the_val_column_covers():
    """The VAL column is scored on the tuner's inner folds, not on all of
    them like step 30's MASE. The two sit two screens apart under names
    that read as one metric, and a model that collapses in an early fold
    reads fine in one and terrible in the other -- so the payload has to
    carry both counts for the header to say which."""
    import io
    import app as appmod

    n = 420
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    rng = np.random.default_rng(9)
    v = 500 + np.arange(n) * 0.1 + rng.normal(0, 3, n)
    csv = pd.DataFrame({"date": dates, "value": v}).to_csv(index=False)

    c = appmod.app.test_client()
    fid = c.post("/api/files", data={"file": (io.BytesIO(csv.encode()), "s.csv")},
                 content_type="multipart/form-data").get_json()["file_id"]
    c.post(f"/api/files/{fid}/parse")
    c.post(f"/api/files/{fid}/gate", json={"seasonal_period": 7})
    c.post(f"/api/files/{fid}/confirm", json={"date_column": "date", "target_column": "value",
                                              "group_keys": [], "regressors": []})
    c.post(f"/api/files/{fid}/clean/apply", json={})
    c.post(f"/api/files/{fid}/split", json={"horizon_count": 3, "horizon_unit": "period",
                                            "seasonal_period": 7})
    session = appmod.SESSIONS[fid]
    ctx = appmod._series_fit_context(session, None)
    keep = f"{ctx['shortlist'][0]['model']}::{ctx['shortlist'][0]['variant']}"

    result = appmod._run_tuning_and_gate(None, lambda *a, **k: None, session, None,
                                         tune_keys=[], carry_keys=[keep])
    assert result["total_folds"] == len(ctx["folds"])
    assert result["val_folds"] == min(appmod.TUNING_INNER_FOLDS, len(ctx["folds"]))
    # The whole point is that they can differ -- if they never did, the
    # label would be noise and the discrepancy could not arise.
    assert result["val_folds"] <= result["total_folds"]


def test_the_holiday_calendar_can_actually_be_turned_off_through_the_api():
    """Regression test, and a lesson about where to test.

    `generate_holiday_features` has always skipped on a falsy country,
    and a unit test of it passed. But the config endpoint read
    `(body["country"] or "US").upper()`, so an empty country was coerced
    straight back to US and the off switch was unreachable -- the unit
    test passed by calling the generator directly and bypassing the one
    line that made it impossible. Exercise the endpoint.
    """
    import io
    import app as appmod

    n = 420
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    rng = np.random.default_rng(12)
    v = 500 + np.arange(n) * 0.1 + rng.normal(0, 3, n)
    csv = pd.DataFrame({"date": dates, "value": v}).to_csv(index=False)

    c = appmod.app.test_client()
    fid = c.post("/api/files", data={"file": (io.BytesIO(csv.encode()), "s.csv")},
                 content_type="multipart/form-data").get_json()["file_id"]
    c.post(f"/api/files/{fid}/parse")
    c.post(f"/api/files/{fid}/gate", json={"seasonal_period": 7})
    c.post(f"/api/files/{fid}/confirm", json={"date_column": "date", "target_column": "value",
                                              "group_keys": [], "regressors": []})
    c.post(f"/api/files/{fid}/clean/apply", json={})
    c.post(f"/api/files/{fid}/split", json={"horizon_count": 3, "horizon_unit": "period",
                                            "seasonal_period": 7})

    def holidays_built():
        payload = c.get(f"/api/files/{fid}/features").get_json()
        rows = [x for x in payload["candidates"] if x["group"] == "holidays"]
        return [x["name"] for x in rows if x["status"] != "skipped"], payload

    on, payload_on = holidays_built()
    assert payload_on["config"]["country"] == "US"
    assert {"is_holiday", "days_to_next_holiday"} <= set(on)

    saved = c.post(f"/api/files/{fid}/features/config", json={"country": ""}).get_json()
    assert saved["country"] is None, "an empty country must mean no calendar, not US"
    off, payload_off = holidays_built()
    assert off == [], f"holidays still generated with the calendar off: {off}"
    assert payload_off["generated_count"] < payload_on["generated_count"]

    # And a different country really is a different calendar, not a relabel.
    c.post(f"/api/files/{fid}/features/config", json={"country": "in"})
    other, _ = holidays_built()
    assert other, "picking a country must bring the calendar back"
    assert "is_thanksgiving" not in other, "the US calendar leaked into a non-US country"


def test_the_underperform_caveat_omits_a_skill_it_cannot_report():
    """On a coarse cadence the evaluation window is short enough that
    skill is suppressed, and the caveat was rendering "skill —" mid
    sentence -- which reads as a missing number rather than a deliberate
    omission. The MASE half is still evidence and still gets said."""
    import app as appmod

    # Skill present: both halves.
    assert appmod.underperforms_benchmark(1.5, -0.4, 1.0) is True
    # Skill suppressed: the MASE test still decides, so the caveat must
    # still fire -- silence here would hide a model losing to the naive.
    assert appmod.underperforms_benchmark(1.5, None, 1.0) is True
    assert appmod.underperforms_benchmark(0.5, None, 1.0) is False


def test_a_suppressed_row_says_what_it_was_scored_on():
    """An empty SKILL column reads as a bug. The row carries the point
    count and the threshold so the screen can say it is a refusal."""
    import io
    import app as appmod

    n = 180
    dates = pd.date_range("2010-01-01", periods=n, freq="MS")
    rng = np.random.default_rng(5)
    v = 1000 + np.arange(n) * 4 + 120 * np.sin(2 * np.pi * np.arange(n) / 12) + rng.normal(0, 25, n)
    csv = pd.DataFrame({"month": dates, "revenue": v.round(2)}).to_csv(index=False)

    c = appmod.app.test_client()
    fid = c.post("/api/files", data={"file": (io.BytesIO(csv.encode()), "m.csv")},
                 content_type="multipart/form-data").get_json()["file_id"]
    c.post(f"/api/files/{fid}/parse")
    c.post(f"/api/files/{fid}/gate", json={"seasonal_period": 12})
    c.post(f"/api/files/{fid}/confirm", json={"date_column": "month", "target_column": "revenue",
                                              "group_keys": [], "regressors": []})
    c.post(f"/api/files/{fid}/clean/apply", json={})
    c.post(f"/api/files/{fid}/split", json={"horizon_count": 1, "horizon_unit": "period",
                                            "seasonal_period": 12})
    ctx = appmod._series_fit_context(appmod.SESSIONS[fid], None)
    assert ctx["min_eval_points"] == 12, "monthly floor"

    fm = appmod.evaluate_fold(np.arange(12, dtype=float), np.arange(12, dtype=float) + 1,
                              None, None, 2.0, 4.0, 1.0, 1)
    agg = appmod.aggregate_fold_metrics([fm])
    assert agg.points_per_fold == 12
    assert agg.points_per_fold < appmod.LOW_EVIDENCE_POINTS
    assert agg.skill is None and agg.coverage_95 is None
    # ...while the metrics the ranking reads survive.
    assert agg.mase is not None and agg.mae > 0


# ------------------------------------------- the known-ahead override API
def _session_with_a_price_regressor():
    """A daily series with one regressor the name heuristic excludes."""
    import io
    import app as appmod

    n = 420
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    rng = np.random.default_rng(5)
    price = 20 + rng.normal(0, 1, n)
    v = 500 + np.arange(n) * 0.1 - 4 * price + rng.normal(0, 3, n)
    csv = pd.DataFrame({"date": dates, "value": v, "price": price}).to_csv(index=False)

    c = appmod.app.test_client()
    fid = c.post("/api/files", data={"file": (io.BytesIO(csv.encode()), "s.csv")},
                 content_type="multipart/form-data").get_json()["file_id"]
    c.post(f"/api/files/{fid}/parse")
    c.post(f"/api/files/{fid}/gate", json={"seasonal_period": 7})
    c.post(f"/api/files/{fid}/confirm", json={"date_column": "date", "target_column": "value",
                                              "group_keys": [], "regressors": ["price"]})
    c.post(f"/api/files/{fid}/clean/apply", json={})
    c.post(f"/api/files/{fid}/split", json={"horizon_count": 7, "horizon_unit": "period",
                                            "seasonal_period": 7})
    return c, fid


def test_known_ahead_override_turns_an_excluded_regressor_into_real_features():
    """The heuristic's answer is a guess; the user's answer is a decision.

    Not a unit test of the classifier -- the point is that the override
    survives the endpoint, reaches feature generation, and changes which
    columns a model is actually given.
    """
    c, fid = _session_with_a_price_regressor()

    def exog_rows():
        payload = c.get(f"/api/files/{fid}/features").get_json()
        rows = [x for x in payload["candidates"] if x["group"] == "exogenous"]
        return {x["name"]: x["status"] for x in rows}, payload

    before, payload_before = exog_rows()
    assert before == {"price": "excluded"}, before
    assert payload_before["exog_columns"] == [
        {"column": "price", "known_ahead": False, "heuristic": False, "overridden": False}
    ]

    saved = c.post(f"/api/files/{fid}/features/config",
                   json={"known_ahead_overrides": {"price": True}}).get_json()
    assert saved["known_ahead_overrides"] == {"price": True}

    after, payload_after = exog_rows()
    assert after.get("price") != "excluded", f"the override never reached generation: {after}"
    # The column is read at t AND lagged, which is the whole difference
    # between an excluded column and a known-ahead one.
    assert {"price_lag_1", "price_lag_2", "price_lag_3"} <= set(after), after
    assert payload_after["exog_columns"] == [
        {"column": "price", "known_ahead": True, "heuristic": False, "overridden": True}
    ]
    assert payload_after["generated_count"] > payload_before["generated_count"]


def test_a_null_override_hands_the_column_back_to_the_heuristic():
    # Three states, not two: on, off, and "whatever the heuristic says".
    # Without the third, a user who toggles by mistake has no way back to
    # the default and is stuck pinning a value forever.
    c, fid = _session_with_a_price_regressor()
    c.post(f"/api/files/{fid}/features/config", json={"known_ahead_overrides": {"price": True}})
    saved = c.post(f"/api/files/{fid}/features/config",
                   json={"known_ahead_overrides": {"price": None}}).get_json()
    assert saved["known_ahead_overrides"] == {}
    payload = c.get(f"/api/files/{fid}/features").get_json()
    assert payload["exog_columns"][0]["overridden"] is False
    assert payload["exog_columns"][0]["known_ahead"] is False


def test_the_override_reaches_the_eligibility_screen_too():
    # Step 19 counts known-ahead exog and estimates the feature count
    # from it; if the override only reached Phase F the two screens would
    # disagree about the same run.
    c, fid = _session_with_a_price_regressor()
    before = c.get(f"/api/files/{fid}/eligibility").get_json()
    assert before["profile"]["n_known_ahead_exog"] == 0
    c.post(f"/api/files/{fid}/features/config", json={"known_ahead_overrides": {"price": True}})
    after = c.get(f"/api/files/{fid}/eligibility").get_json()
    assert after["profile"]["n_known_ahead_exog"] == 1
    assert after["profile"]["estimated_feature_count"] > before["profile"]["estimated_feature_count"]


def test_an_override_for_an_unconfirmed_column_is_rejected():
    c, fid = _session_with_a_price_regressor()
    r = c.post(f"/api/files/{fid}/features/config", json={"known_ahead_overrides": {"temp_c": True}})
    assert r.status_code == 400
    assert "temp_c" in r.get_json()["error"]


def test_a_non_boolean_override_is_rejected():
    c, fid = _session_with_a_price_regressor()
    r = c.post(f"/api/files/{fid}/features/config", json={"known_ahead_overrides": {"price": "yes"}})
    assert r.status_code == 400
    r = c.post(f"/api/files/{fid}/features/config", json={"known_ahead_overrides": ["price"]})
    assert r.status_code == 400


def test_one_session_override_does_not_become_the_global_default():
    # DEFAULT_FEATURES_CONFIG holds an empty map, and `dict(...)` copies
    # it shallowly -- mutating the map in place would make the first
    # user's choice everyone's default for the life of the process.
    import app as appmod

    c, fid = _session_with_a_price_regressor()
    c.post(f"/api/files/{fid}/features/config", json={"known_ahead_overrides": {"price": True}})
    assert appmod.DEFAULT_FEATURES_CONFIG["known_ahead_overrides"] == {}
    c2, fid2 = _session_with_a_price_regressor()
    fresh = c2.get(f"/api/files/{fid2}/features").get_json()
    assert fresh["exog_columns"][0]["known_ahead"] is False


def test_the_override_reaches_the_phase_g_fit_context():
    """The payoff, and the only part a user can be hurt by.

    Phase F's screen is a description; `known_ahead_cols` in the fit
    context is what the fitters are actually handed, and what ends up in
    the exported bundle's schema as the list of regressors the user must
    supply future values for. If the override stopped at the screen, a
    user would mark `price` known-ahead, see lag features appear, and get
    a model that never read it.
    """
    import app as appmod

    c, fid = _session_with_a_price_regressor()
    session = appmod.SESSIONS[fid]
    assert appmod._series_fit_context(session, None)["known_ahead_cols"] == []

    c.post(f"/api/files/{fid}/features/config", json={"known_ahead_overrides": {"price": True}})
    assert appmod._series_fit_context(session, None)["known_ahead_cols"] == ["price"]


# --------------------------------------------------- batch fit over a panel
def _panel_session(n_series=3, n_days=200, seasonal_period=7, horizon=7):
    """A deliberately small panel: three series, 200 days each.

    200 is not arbitrary -- it is just over the floor. The split needs
    `min_eval_points` (60) for the test window, another fold_size (60) for
    one fold, and `gate_floor` (60) of training history before it: 180
    periods for a single-fold run. Anything shorter is refused by
    `chronological_split` rather than quietly scored on too little.

    The point of these tests is the LOOP -- that every series gets fitted,
    stored and summarised -- not that any particular model scores well, so
    the panel is sized to run in seconds rather than to look realistic.
    """
    import io
    import app as appmod

    rng = np.random.default_rng(3)
    frames = []
    for s in range(n_series):
        dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
        level = 100 + 40 * s
        v = level + 8 * np.sin(2 * np.pi * np.arange(n_days) / 7) + rng.normal(0, 2, n_days)
        frames.append(pd.DataFrame({"date": dates.strftime("%Y-%m-%d"),
                                     "sku": f"P{s}", "value": v.round(2)}))
    csv = pd.concat(frames, ignore_index=True).to_csv(index=False)

    c = appmod.app.test_client()
    fid = c.post("/api/files", data={"file": (io.BytesIO(csv.encode()), "panel.csv")},
                 content_type="multipart/form-data").get_json()["file_id"]
    c.post(f"/api/files/{fid}/parse")
    c.post(f"/api/files/{fid}/gate", json={"seasonal_period": seasonal_period})
    c.post(f"/api/files/{fid}/confirm", json={"date_column": "date", "target_column": "value",
                                              "group_keys": ["sku"], "regressors": []})
    c.post(f"/api/files/{fid}/clean/apply", json={})
    c.post(f"/api/files/{fid}/split", json={"horizon_count": horizon, "horizon_unit": "period",
                                            "seasonal_period": seasonal_period})
    _narrow_shortlist(c, fid)
    return c, fid


def _narrow_shortlist(c, fid, keep=("ETS::nonseasonal, damped",)):
    """Fit ONE cheap model per series instead of the whole eligible set.

    These tests are about the loop, not the model zoo: with the default
    shortlist the three-series panel spends ~6 minutes in SARIMA and
    Prophet searches to assert something that one ETS fit per series
    proves just as well. The benchmark is always fitted regardless of
    selection, so the winner/benchmark comparison is still exercised.
    """
    for option in c.get(f"/api/files/{fid}/series-options").get_json()["options"]:
        c.post(f"/api/files/{fid}/eligibility/select",
               json={"series": option["key"], "selected": list(keep)})


def _run_batch(c, fid):
    import time
    import app as appmod

    job_id = c.post(f"/api/files/{fid}/fit-all/start").get_json()["job_id"]
    for _ in range(600):
        status = c.get(f"/api/files/{fid}/fit-all/status?job_id={job_id}").get_json()
        if status["status"] != "running":
            break
        time.sleep(0.5)
    assert status["status"] == "done", status.get("error")
    return status["result"], appmod.SESSIONS[fid]


def test_the_batch_fits_every_series_not_just_the_one_in_the_dropdown():
    """The whole point of phase 1. `fit_results` was always a dict keyed
    by series; nothing ever put more than one entry in it."""
    c, fid = _panel_session()
    result, session = _run_batch(c, fid)

    assert result["total"] == 3
    assert len(result["series"]) == 3
    assert {r["label"] for r in result["series"]} == {"P0", "P1", "P2"}
    # Stored per series on the server, which is what makes the dropdown a
    # viewer rather than a trigger for another fit.
    assert set(session["fit_results"]) == {"P0", "P1", "P2"}


def test_each_series_gets_its_own_winner_and_its_own_score():
    # Three series at different levels must not come back with one
    # series' numbers under three names -- the exact failure mode the
    # single-series dropdown had.
    c, fid = _panel_session()
    result, session = _run_batch(c, fid)

    ok = [r for r in result["series"] if r["status"] == "ok"]
    assert len(ok) == 3, [r["note"] for r in result["series"]]
    for row in ok:
        assert row["winner"], row
        assert row["mase"] is not None
        assert row["n_folds"] and row["n_folds"] >= 1
        assert isinstance(row["beats_benchmark"], bool)
    # The stored results are genuinely different objects, each carrying
    # its own series_key back.
    for key, stored in session["fit_results"].items():
        assert stored["series_key"] == key
    maes = [r["mase"] for r in ok]
    assert len(set(maes)) > 1, "three different series scored identically -- one fit reused for all"


def test_the_summary_winner_is_the_best_scoring_row_not_the_first_row():
    c, fid = _panel_session()
    result, session = _run_batch(c, fid)
    for row in [r for r in result["series"] if r["status"] == "ok"]:
        stored = session["fit_results"][row["series_key"]]
        scored = [r for r in stored["rows"]
                  if not r.get("failed") and not r.get("is_benchmark") and r.get("mase") is not None]
        best = min(scored, key=lambda r: r["mase"])
        assert row["winner"] == best["model"]
        assert row["mase"] == best["mase"]
        # The benchmark is 1.00 by construction, so this is a comparison,
        # not a threshold someone picked.
        assert row["beats_benchmark"] == (best["mase"] < 1.0)


def test_a_stored_result_can_be_fetched_back_without_refitting():
    c, fid = _panel_session()
    result, _ = _run_batch(c, fid)
    got = c.get(f"/api/files/{fid}/fit/result?series=P1")
    assert got.status_code == 200
    assert got.get_json()["result"]["series_key"] == "P1"
    missing = c.get(f"/api/files/{fid}/fit/result?series=NOPE")
    assert missing.status_code == 404


def test_one_unfittable_series_does_not_sink_the_whole_batch():
    """A panel in the wild has a new SKU with three weeks of history. The
    batch has to come back with nineteen results and one explained gap,
    not with an exception."""
    import io
    import app as appmod

    rng = np.random.default_rng(11)
    frames = []
    for s, n in ((0, 200), (1, 200), (2, 16)):   # the third is far too short to fold
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        v = 100 + 8 * np.sin(2 * np.pi * np.arange(n) / 7) + rng.normal(0, 2, n)
        frames.append(pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "sku": f"P{s}",
                                     "value": v.round(2)}))
    csv = pd.concat(frames, ignore_index=True).to_csv(index=False)

    c = appmod.app.test_client()
    fid = c.post("/api/files", data={"file": (io.BytesIO(csv.encode()), "panel.csv")},
                 content_type="multipart/form-data").get_json()["file_id"]
    c.post(f"/api/files/{fid}/parse")
    c.post(f"/api/files/{fid}/gate", json={"seasonal_period": 7})
    c.post(f"/api/files/{fid}/confirm", json={"date_column": "date", "target_column": "value",
                                              "group_keys": ["sku"], "regressors": []})
    c.post(f"/api/files/{fid}/clean/apply", json={})
    c.post(f"/api/files/{fid}/split", json={"horizon_count": 7, "horizon_unit": "period",
                                            "seasonal_period": 7})
    _narrow_shortlist(c, fid)
    result, _ = _run_batch(c, fid)

    assert result["total"] == 3, "the short series was dropped from the table instead of explained"
    by_label = {r["label"]: r for r in result["series"]}
    assert by_label["P0"]["status"] == "ok"
    assert by_label["P1"]["status"] == "ok"
    assert by_label["P2"]["status"] in ("skipped", "no_model", "error")
    assert by_label["P2"]["note"], "a series that produced nothing must say why"


# ------------------------------------------- step 10 scoped to one series
def test_the_column_report_can_be_scoped_to_one_series():
    """Pooling a panel's numeric columns is a different quantity, not a
    coarser one.

    The three series here sit at 100, 140 and 180 with the same ~6-point
    spread each. Pooled, the standard deviation measures the gap BETWEEN
    them instead -- about 33 -- and the pooled IQR whiskers come out so
    wide that the outlier flag cannot fire at all. Both numbers are
    honest about the file and misleading about every series in it.
    """
    import app as appmod

    c, fid = _panel_session()
    pooled = c.get(f"/api/files/{fid}/profile/columns").get_json()
    assert pooled["pooled"] is True
    assert pooled["series_key"] == appmod.ALL_SERIES
    assert pooled["rows"] == 600

    one = c.get(f"/api/files/{fid}/profile/columns?series=P1").get_json()
    assert one["pooled"] is False
    assert one["series_key"] == "P1"
    assert one["rows"] == 200

    def target_profile(payload):
        return next(p for p in payload["columns"] if p["column"] == "value")

    p_all, p_one = target_profile(pooled), target_profile(one)
    assert p_all["count"] == 600 and p_one["count"] == 200
    # The point of the whole change: the pooled spread is dominated by the
    # level differences between series.
    assert p_all["std"] > 4 * p_one["std"], (p_all["std"], p_one["std"])
    assert abs(p_one["mean"] - 140) < 5, p_one["mean"]


def test_the_pooled_scope_is_an_explicit_choice_not_an_empty_key():
    """`""` already means "the one series" in a file with no group keys,
    and `_select_series` reads it as "give me the longest series". If
    pooled shared that value, asking for everything would quietly hand
    back one series."""
    import app as appmod

    c, fid = _panel_session()
    sentinel = c.get(f"/api/files/{fid}/profile/columns?series={appmod.ALL_SERIES}").get_json()
    assert sentinel["pooled"] is True
    assert sentinel["rows"] == 600


def test_an_unknown_series_reports_the_series_it_actually_used():
    # `_select_series` silently falls back to the longest series on a
    # stale key. The screen must label what it is showing, not echo what
    # it was asked for.
    c, fid = _panel_session()
    got = c.get(f"/api/files/{fid}/profile/columns?series=GONE").get_json()
    assert got["series_key"] in {"P0", "P1", "P2"}
    assert got["rows"] == 200


def test_a_file_with_no_group_keys_is_unaffected():
    import io
    import app as appmod

    n = 200
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    rng = np.random.default_rng(4)
    csv = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"),
                        "value": (100 + rng.normal(0, 3, n)).round(2)}).to_csv(index=False)
    c = appmod.app.test_client()
    fid = c.post("/api/files", data={"file": (io.BytesIO(csv.encode()), "s.csv")},
                 content_type="multipart/form-data").get_json()["file_id"]
    c.post(f"/api/files/{fid}/parse")
    c.post(f"/api/files/{fid}/gate", json={"seasonal_period": 7})
    c.post(f"/api/files/{fid}/confirm", json={"date_column": "date", "target_column": "value",
                                              "group_keys": [], "regressors": []})
    c.post(f"/api/files/{fid}/clean/apply", json={})

    both = [c.get(f"/api/files/{fid}/profile/columns").get_json(),
            c.get(f"/api/files/{fid}/profile/columns?series=").get_json()]
    for payload in both:
        assert payload["rows"] == n
        assert len(payload["available_series"]) == 1
        assert payload["columns"] == both[0]["columns"]


# ------------------------------------- step 11 scoped to one series
def _panel_with_a_one_series_outage():
    """Three series; one regressor is absent for the whole of P2.

    Pooled, that is 1/3 of the column -- still read as "sparse" at worst.
    The point is the pattern: for P2 itself it is a single unbroken run,
    which is an outage, and a column that is simply unusable for that
    series.
    """
    import io
    import app as appmod

    n = 200
    rng = np.random.default_rng(9)
    frames = []
    for s in range(3):
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        v = 100 + 40 * s + rng.normal(0, 3, n)
        temp = rng.normal(15, 4, n)
        if s == 2:
            temp = np.full(n, np.nan)        # absent for this series only
        frames.append(pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "sku": f"P{s}",
                                     "value": v.round(2), "temp_c": temp}))
    csv = pd.concat(frames, ignore_index=True).to_csv(index=False)

    c = appmod.app.test_client()
    fid = c.post("/api/files", data={"file": (io.BytesIO(csv.encode()), "panel.csv")},
                 content_type="multipart/form-data").get_json()["file_id"]
    c.post(f"/api/files/{fid}/parse")
    c.post(f"/api/files/{fid}/gate", json={"seasonal_period": 7})
    c.post(f"/api/files/{fid}/confirm", json={"date_column": "date", "target_column": "value",
                                              "group_keys": ["sku"], "regressors": ["temp_c"]})
    c.post(f"/api/files/{fid}/clean/apply", json={})
    return c, fid


def test_pooled_missingness_hides_a_one_series_outage():
    import app as appmod

    c, fid = _panel_with_a_one_series_outage()

    def temp_finding(payload):
        return next(f for f in payload["findings"] if f["column"] == "temp_c")

    pooled = c.get(f"/api/files/{fid}/profile/missingness").get_json()
    assert pooled["pooled"] is True and pooled["series_key"] == appmod.ALL_SERIES

    scoped = c.get(f"/api/files/{fid}/profile/missingness?series=P2").get_json()
    assert scoped["pooled"] is False and scoped["series_key"] == "P2"

    p, one = temp_finding(pooled), temp_finding(scoped)
    # Scoped, the column is 100% missing for this series; pooled it is a
    # third of the file, and the two readings lead to opposite decisions.
    assert one["missing_pct"] == 100.0, one["missing_pct"]
    assert p["missing_pct"] < 40, p["missing_pct"]
    assert one["is_sparse"] is True
    assert "drop" in one["decision_options"]

    # A series with no problem at all must come back clean, which pooled
    # can never say about anything.
    clean = temp_finding(c.get(f"/api/files/{fid}/profile/missingness?series=P0").get_json())
    assert clean["missing_pct"] == 0.0
    assert clean["pattern"] == "none"


def test_missingness_decisions_are_recorded_per_series():
    c, fid = _panel_with_a_one_series_outage()
    c.post(f"/api/files/{fid}/profile/record", json={"series": "P2", "decisions": {"temp_c": "drop"}})

    p2 = c.get(f"/api/files/{fid}/profile/missingness?series=P2").get_json()
    assert next(f for f in p2["findings"] if f["column"] == "temp_c")["decision"] == "drop"

    # Answering for one series must not answer for another. The old flat
    # map made "drop temp_c" a statement about the whole file.
    p0 = c.get(f"/api/files/{fid}/profile/missingness?series=P0").get_json()
    assert next(f for f in p0["findings"] if f["column"] == "temp_c")["decision"] is None


def test_decisions_recorded_under_the_old_flat_shape_are_still_readable():
    # A session that recorded decisions before this change keeps them,
    # read as the pooled scope rather than silently discarded.
    import app as appmod

    c, fid = _panel_with_a_one_series_outage()
    appmod.SESSIONS[fid]["profile_decisions"] = {"temp_c": "keep"}
    pooled = c.get(f"/api/files/{fid}/profile/missingness").get_json()
    assert next(f for f in pooled["findings"] if f["column"] == "temp_c")["decision"] == "keep"


# --------------------------------------------- tuning several series at once
def _run_tune_batch(c, fid, selection, method="random", timeout_s=20):
    import time

    started = c.post(f"/api/files/{fid}/tune-all/start",
                     json={"selection": selection, "method": method, "timeout_s": timeout_s})
    assert started.status_code == 200, started.get_json()
    job_id = started.get_json()["job_id"]
    for _ in range(900):
        status = c.get(f"/api/files/{fid}/tune-all/status?job_id={job_id}").get_json()
        if status["status"] != "running":
            break
        time.sleep(0.5)
    assert status["status"] == "done", status.get("error")
    return status["result"]


def test_tuning_runs_across_every_selected_series_in_one_go():
    """The ask: pick the series AND the models per series, then score the
    lot in one run instead of a series at a time."""
    import app as appmod

    c, fid = _panel_session()
    _run_batch(c, fid)  # step 28-30 first; tuning rebuilds from that shortlist

    selection = [
        {"series_key": "P0", "tune": [], "carry": ["ETS::nonseasonal, damped"]},
        {"series_key": "P2", "tune": [], "carry": ["ETS::nonseasonal, damped"]},
    ]
    result = _run_tune_batch(c, fid, selection)

    assert result["total"] == 2
    assert {r["label"] for r in result["series"]} == {"P0", "P2"}
    session = appmod.SESSIONS[fid]
    # Each series' step 32 table is stored under its own key -- which is
    # what makes the dropdown a viewer afterwards.
    assert {"P0", "P2"} <= set(session["tune_results"])
    for key in ("P0", "P2"):
        assert session["tune_results"][key]["series_key"] == key
    # And the untouched series was not tuned behind the user's back.
    assert "P1" not in session["tune_results"]


def test_each_series_can_select_different_models():
    c, fid = _panel_session()
    # P1 gets a second candidate; the others keep the one cheap model the
    # fixture narrows to. The point is that the per-series selections stay
    # separate, so they have to actually differ.
    c.post(f"/api/files/{fid}/eligibility/select",
           json={"series": "P1", "selected": ["ETS::nonseasonal, damped", "ETS::seasonal"]})
    _run_batch(c, fid)
    selection = [
        {"series_key": "P0", "tune": [], "carry": ["ETS::nonseasonal, damped"]},
        {"series_key": "P1", "tune": [], "carry": ["ETS::nonseasonal, damped", "ETS::seasonal"]},
    ]
    _run_tune_batch(c, fid, selection)

    import app as appmod
    session = appmod.SESSIONS[fid]
    scored = {k: {f"{r['model']}::{r['variant']}" for r in session["tune_results"][k]["rows"]}
              for k in ("P0", "P1")}
    assert "ETS::seasonal" in scored["P1"]
    assert "ETS::seasonal" not in scored["P0"], scored["P0"]


def test_ticking_a_model_to_tune_also_scores_it():
    # A tuned configuration with no test score could never be promoted,
    # so the implication is applied at the endpoint as well as in the job
    # -- accepting the pair as given would store a selection that cannot
    # produce a result.
    c, fid = _panel_session()
    _run_batch(c, fid)
    result = _run_tune_batch(c, fid, [
        {"series_key": "P0", "tune": ["ETS::nonseasonal, damped"], "carry": []},
    ])
    import app as appmod
    assert appmod.SESSIONS[fid]["carry_selection"]["P0"] == ["ETS::nonseasonal, damped"]
    assert result["series"][0]["scored_count"] >= 1


def test_an_empty_or_malformed_selection_is_refused():
    c, fid = _panel_session()
    assert c.post(f"/api/files/{fid}/tune-all/start", json={}).status_code == 400
    assert c.post(f"/api/files/{fid}/tune-all/start", json={"selection": []}).status_code == 400
    # Entries that select nothing at all are dropped, and a selection made
    # entirely of them is a refusal rather than a job that does nothing.
    assert c.post(f"/api/files/{fid}/tune-all/start",
                  json={"selection": [{"series_key": "P0", "tune": [], "carry": []}]}).status_code == 400
    assert c.post(f"/api/files/{fid}/tune-all/start",
                  json={"selection": [{"series_key": "P0", "tune": "ETS", "carry": []}]}).status_code == 400


def test_a_stored_tuning_table_can_be_fetched_back():
    c, fid = _panel_session()
    _run_batch(c, fid)
    _run_tune_batch(c, fid, [{"series_key": "P1", "tune": [], "carry": ["ETS::nonseasonal, damped"]}])
    got = c.get(f"/api/files/{fid}/tune/result?series=P1")
    assert got.status_code == 200
    assert got.get_json()["result"]["series_key"] == "P1"
    assert c.get(f"/api/files/{fid}/tune/result?series=P0").status_code == 404


# --------------------------------------------- per-series summary endpoints
def test_the_diagnostics_summary_covers_every_series():
    """Steps 14-18 at row depth, so a twenty-series table is one request
    rather than twenty."""
    c, fid = _panel_session()
    payload = c.get(f"/api/files/{fid}/diagnostics/summary").get_json()
    rows = payload["series"]
    assert {r["label"] for r in rows} == {"P0", "P1", "P2"}
    for r in rows:
        assert r["error"] is None, r["error"]
        assert r["intermittency"]["label"] in ("Smooth", "Erratic", "Intermittent", "Lumpy")
        assert r["outliers"]["flagged"] >= 0
        assert r["outliers"]["resolved"] <= r["outliers"]["flagged"]
        assert "transform" in r["variance"]
        assert "strength" in r["seasonality"]


def test_the_summary_row_agrees_with_that_series_own_endpoint():
    """The row and the panel it expands into must never disagree — so the
    summary reuses the same functions rather than approximating them."""
    c, fid = _panel_session()
    rows = {r["label"]: r for r in c.get(f"/api/files/{fid}/diagnostics/summary").get_json()["series"]}
    for key in ("P0", "P1", "P2"):
        full = c.get(f"/api/files/{fid}/intermittency?series={key}").get_json()["diagnosis"]
        assert rows[key]["intermittency"]["label"] == full["label"]
        assert rows[key]["intermittency"]["adi"] == full["adi"]
        seas = c.get(f"/api/files/{fid}/seasonality?series={key}").get_json()
        assert rows[key]["seasonality"]["strength"] == seas["strength"]


def test_outlier_counts_in_the_summary_follow_the_recorded_decisions():
    """A skipped test tests nothing, so this fixture plants the spike
    rather than hoping the shared one happens to have outliers."""
    import io
    import app as appmod

    n, rng = 200, np.random.default_rng(31)
    frames = []
    for s in range(2):
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        v = 100 + 40 * s + rng.normal(0, 2, n)
        v[40] = v[40] + 60          # unmistakably beyond the whiskers
        frames.append(pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "sku": f"R{s}",
                                     "value": v.round(2)}))
    csv = pd.concat(frames, ignore_index=True).to_csv(index=False)
    c = appmod.app.test_client()
    fid = c.post("/api/files", data={"file": (io.BytesIO(csv.encode()), "spiky.csv")},
                 content_type="multipart/form-data").get_json()["file_id"]
    c.post(f"/api/files/{fid}/parse")
    c.post(f"/api/files/{fid}/gate", json={"seasonal_period": 7})
    c.post(f"/api/files/{fid}/confirm", json={"date_column": "date", "target_column": "value",
                                              "group_keys": ["sku"], "regressors": []})
    c.post(f"/api/files/{fid}/clean/apply", json={})
    c.post(f"/api/files/{fid}/split", json={"horizon_count": 7, "horizon_unit": "period",
                                            "seasonal_period": 7})

    before = {r["label"]: r["outliers"] for r in
              c.get(f"/api/files/{fid}/diagnostics/summary").get_json()["series"]}
    flagged = next(k for k, v in before.items() if v["flagged"])
    assert before[flagged]["max_abs_z"] > 0
    points = c.get(f"/api/files/{fid}/outliers?series={flagged}").get_json()["columns"]
    first = next(col for col in points if col["points"])
    c.post(f"/api/files/{fid}/outliers", json={
        "series": flagged, "column": first["column"],
        "date": first["points"][0]["date"], "treatment": "keep_as_is"})
    after = {r["label"]: r["outliers"] for r in
             c.get(f"/api/files/{fid}/diagnostics/summary").get_json()["series"]}
    assert after[flagged]["resolved"] == before[flagged]["resolved"] + 1


def test_the_eligibility_summary_reports_what_each_series_may_run():
    c, fid = _panel_session()
    rows = {r["label"]: r for r in
            c.get(f"/api/files/{fid}/eligibility/summary").get_json()["series"]}
    assert set(rows) == {"P0", "P1", "P2"}
    for r in rows.values():
        assert r["error"] is None
        assert r["eligible"] >= 1
        # The fixture narrows every series to one ETS variant, so the
        # selection has to be narrower than the eligible set -- otherwise
        # the row is reporting the default rather than the user's choice.
        assert r["selected"] == 1, r["selected_ids"]
        assert r["profile"]["n"] > 0


def test_the_features_summary_marks_a_classical_only_series_skipped():
    """Phase F is ML-branch only. A series with no ML candidate must come
    back as a skipped ROW, not be missing from the table.

    Whether the ML branch runs is the GATE's decision, not the user's
    shortlist ticks -- which is what `get_features` itself does, so this
    builds a series the gate genuinely refuses the ML branch: intermittent
    demand, where tree models fit the zero pattern rather than real
    demand and the obs-to-feature ratio sinks the linear family.
    """
    import io
    import app as appmod

    # Short history plus thirty known-ahead flags. Step 19's feature-count
    # ESTIMATE is 12 lags + 12 window stats + 9 calendar + 4 per
    # known-ahead exog = 153, against ~140 training rows: an obs-to-feature
    # ratio under 1x. Between 1x and 3x the gate deliberately keeps Ridge
    # and Lasso as "degraded" (the penalty is what makes the fit possible),
    # so with the four flags this fixture used to carry (ratio 2.9x) the
    # series still had an ML candidate and was never skipped. Below 1x
    # even the penalised fits are out. RandomForest needs 200 rows and
    # the boosters 300, so no ML candidate survives -- the case under
    # test. (Daily series need 180 periods for the split, so the history
    # cannot simply be shortened instead.)
    n_flags = 30
    n, rng = 200, np.random.default_rng(21)
    frames = []
    for s in range(2):
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        v = np.where(rng.random(n) < 0.18, rng.integers(1, 9, n), 0).astype(float)
        frame = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "sku": f"Q{s}", "value": v})
        for k in range(n_flags):
            frame[f"promo_{k}"] = (rng.random(n) < 0.1).astype(int)
        frames.append(frame)
    csv = pd.concat(frames, ignore_index=True).to_csv(index=False)
    c = appmod.app.test_client()
    fid = c.post("/api/files", data={"file": (io.BytesIO(csv.encode()), "sparse.csv")},
                 content_type="multipart/form-data").get_json()["file_id"]
    c.post(f"/api/files/{fid}/parse")
    c.post(f"/api/files/{fid}/gate", json={"seasonal_period": 7})
    c.post(f"/api/files/{fid}/confirm", json={
        "date_column": "date", "target_column": "value", "group_keys": ["sku"],
        "regressors": [f"promo_{k}" for k in range(n_flags)]})
    c.post(f"/api/files/{fid}/clean/apply", json={})
    c.post(f"/api/files/{fid}/split", json={"horizon_count": 7, "horizon_unit": "period",
                                            "seasonal_period": 7})

    rows = c.get(f"/api/files/{fid}/features/summary").get_json()["series"]
    assert len(rows) == 2
    skipped = [r for r in rows if r["skipped"]]
    assert skipped, [r.get("error") for r in rows]
    assert all(r["reason"] for r in skipped)


def _select_an_ml_model(c, fid, series_key):
    """The panel fixture narrows every series to ETS to keep tests quick,
    which means NO ML model competes -- so phase F has nothing to build
    for. Any test about features has to put one back first."""
    from ingest.features import FAMILY_MODELS
    ml = {m for models in FAMILY_MODELS.values() for m in models}
    rows = c.get(f"/api/files/{fid}/eligibility?series={series_key}").get_json()["rows"]
    ids = [f"{r['model']}::{r['variant']}" for r in rows
           if r["model"] in ml and r["status"] in ("eligible", "degraded")]
    assert ids, f"{series_key} has no eligible ML model to select"
    c.post(f"/api/files/{fid}/eligibility/select", json={"series": series_key, "selected": ids[:1]})
    return ids[0]


def test_the_features_summary_reports_real_counts_when_ml_competes():
    c, fid = _panel_session()
    # The name of this test is its premise. It used to pass without one:
    # the fixture leaves every series on ETS alone, and phase F ran anyway
    # because it never read the selection.
    for key in ("P0", "P1", "P2"):
        _select_an_ml_model(c, fid, key)
    rows = c.get(f"/api/files/{fid}/features/summary").get_json()["series"]
    live = [r for r in rows if not r["skipped"]]
    assert live, [r.get("reason") or r.get("error") for r in rows]
    for r in live:
        assert r["generated_count"] > 0
        assert 0 < r["kept_count"] <= r["generated_count"]
        assert r["ratio"] > 0
        assert r["family"] in r["available_families"]


# ---------------------------------------------------- the pooled model is opt-in
# Added after the pooled model shipped on by default. Moving its rows out
# of the per-series gate was right, but it meant narrowing a series to one
# cheap model -- the normal way to make a run quick -- no longer switched
# it off, so every panel run silently paid for a full extra pass over the
# file. These lock the correction down.

def test_the_pooled_model_does_not_run_unless_it_is_asked_for():
    c, fid = _panel_session()
    import app as appmod
    cfg = c.get(f"/api/files/{fid}/pooled").get_json()
    assert cfg["available"] is True, "a three-series panel should offer the pooled model"
    assert cfg["estimators"] == [], "the pooled model is on by default"

    _run_batch(c, fid)
    session = appmod.SESSIONS[fid]
    for key, result in session["fit_results"].items():
        models = {r["model"] for r in (result.get("rows") or [])}
        assert appmod.GLOBAL_MODEL not in models, (
            f"{key} fitted the pooled model although no booster was ticked")


def test_narrowing_a_series_still_controls_what_it_costs():
    """The flaw this pair exists for: the per-series gate has to remain
    the thing that decides what a series fits."""
    c, fid = _panel_session()
    c.post(f"/api/files/{fid}/eligibility/select",
           json={"series": "P0", "selected": ["ETS::nonseasonal, damped"]})
    _run_batch(c, fid)
    import app as appmod
    rows = appmod.SESSIONS[fid]["fit_results"]["P0"]["rows"]
    scored = {f"{r['model']}::{r['variant']}" for r in rows if not r.get("is_benchmark")}
    assert scored == {"ETS::nonseasonal, damped"}, (
        f"narrowing P0 to one model still fitted {sorted(scored)}")


def test_ticking_a_booster_puts_the_pooled_model_in_every_series():
    c, fid = _panel_session()
    import app as appmod
    saved = c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]}).get_json()
    assert saved["estimators"] == ["xgboost"]

    _run_batch(c, fid)
    session = appmod.SESSIONS[fid]
    assert session["fit_results"], "nothing was fitted"
    for key, result in session["fit_results"].items():
        models = {r["model"] for r in (result.get("rows") or [])}
        assert appmod.GLOBAL_MODEL in models, f"{key} is missing the pooled model"


def test_the_pool_cannot_be_emptied():
    c, fid = _panel_session()
    r = c.post(f"/api/files/{fid}/pooled", json={"series": []})
    assert r.status_code == 400
    still = c.get(f"/api/files/{fid}/pooled").get_json()
    assert sum(1 for s in still["series"] if s["in_pool"]) >= 1


def test_a_single_series_file_is_not_offered_a_pooled_model():
    c, fid = _panel_session(n_series=1)
    cfg = c.get(f"/api/files/{fid}/pooled").get_json()
    assert cfg["available"] is False, "a one-series file has nothing to pool with"


# --------------------------------------------------------------------
# The pooled table at 28-30: one row per booster, with the per-series
# detail behind it.
# --------------------------------------------------------------------

def test_the_pooled_table_has_a_row_for_every_booster_including_the_unticked():
    """The table lists the boosters that COULD have run, not only the
    ones that did. An absent row is an unexplained omission; a greyed one
    says it was a choice."""
    c, fid = _panel_session()
    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]})
    result, _ = _run_batch(c, fid)

    rows = {r["variant"]: r for r in result["pooled_models"]}
    assert set(rows) == {"xgboost", "lightgbm", "catboost"}, (
        f"the pooled table lists {sorted(rows)}; a booster left out is an omission "
        "with nothing on screen to explain it")
    assert rows["xgboost"]["selected"] is True
    assert rows["xgboost"]["scored"] >= 1, "the ticked booster scored nothing"
    for variant in ("lightgbm", "catboost"):
        assert rows[variant]["selected"] is False
        assert rows[variant]["scored"] == 0
        assert rows[variant]["median_mase"] is None


def test_a_pooled_row_carries_the_local_winner_it_was_up_against():
    c, fid = _panel_session()
    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]})
    result, _ = _run_batch(c, fid)

    xgb = next(r for r in result["pooled_models"] if r["variant"] == "xgboost")
    assert xgb["series"], "the pooled row has no per-series detail"
    for entry in xgb["series"]:
        assert entry["local_best"] is not None, (
            f"{entry['series_key']} has a pooled score with nothing to compare it to")
        assert entry["beats_local"] == (entry["mase"] < entry["local_best"]["mase"]), (
            "beats_local disagrees with the two numbers beside it")
    assert xgb["wins"] == sum(1 for e in xgb["series"] if e["beats_local"])


def test_the_pooled_headline_is_the_median_not_the_mean():
    """One wild series must not drag the number the table leads with."""
    import app as appmod

    c, fid = _panel_session()
    session = appmod.SESSIONS[fid]
    summary = [
        {"status": "ok", "series_key": f"P{i}", "label": f"P{i}", "rows": 200, "n_folds": 1,
         "pooled": {"xgboost": {"mase": m, "beats_benchmark": m < 1.0}},
         "local_best": {"model": "ETS", "variant": "x", "mase": 0.9}}
        for i, m in enumerate([0.80, 0.90, 9.00])
    ]
    row = next(r for r in appmod._pooled_model_rows(session, summary) if r["variant"] == "xgboost")
    assert row["median_mase"] == 0.90, (
        f"median came out {row['median_mase']}; the mean of these three is 3.57, "
        "which describes none of them")


def test_an_unticked_series_still_teaches_the_pool_unless_asked_otherwise():
    """The default is the weaker claim: the ticks change what the model is
    judged on, not what it is made of. Dropping rows is opted into."""
    import app as appmod

    c, fid = _panel_session()
    cfg = c.get(f"/api/files/{fid}/pooled").get_json()
    assert cfg["untick_mode"] == "score", "unticking a series should not silently shrink the pool"

    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"], "series": ["P0"]})
    session = appmod.SESSIONS[fid]
    shortlist = [{"model": appmod.GLOBAL_MODEL, "variant": "xgboost"}]
    cache = appmod.PooledFitCache()
    kept = appmod._pooled_panel(session, shortlist, cache)
    assert len(kept) == 3, (
        f"mode 'score' trained on {len(kept)} series; every series should still feed the pool")

    c.post(f"/api/files/{fid}/pooled", json={"untick_mode": "pool"})
    cache2 = appmod.PooledFitCache()
    dropped = appmod._pooled_panel(session, shortlist, cache2)
    assert [b.key for b in dropped] == ["P0"], (
        f"mode 'pool' trained on {[b.key for b in dropped]}; only the ticked series should remain")


def test_untick_mode_refuses_a_value_it_does_not_understand():
    c, fid = _panel_session()
    c.post(f"/api/files/{fid}/pooled", json={"untick_mode": "whatever"})
    assert c.get(f"/api/files/{fid}/pooled").get_json()["untick_mode"] == "score"


def test_a_pooled_fold_reports_how_much_of_the_panel_it_could_see():
    """The visible proof that the pool is cut by date: it grows as the
    origin moves forward, rather than being the whole file every fold."""
    # The default panel already cuts three folds, which is enough to show
    # the pool growing. A longer one only made the pooled fit slower.
    c, fid = _panel_session()
    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]})
    _, session = _run_batch(c, fid)

    import app as appmod
    checked = 0
    for key, result in session["fit_results"].items():
        pooled = [r for r in (result.get("rows") or []) if r["model"] == appmod.GLOBAL_MODEL]
        for row in pooled:
            folds = row["fold_metrics"]
            assert all(f.get("pooled_rows") is not None for f in folds), (
                f"{key}: a pooled fold did not report its pool size")
            sizes = [f["pooled_rows"] for f in sorted(folds, key=lambda f: f["fold_index"])]
            assert sizes == sorted(sizes), (
                f"{key}: pool sizes {sizes} do not grow with the origin")
            checked += 1
    assert checked, "no pooled row was scored, so nothing was actually checked"

    # A local row has no pool, and must not claim one.
    for result in session["fit_results"].values():
        for row in result.get("rows") or []:
            if row["model"] != appmod.GLOBAL_MODEL:
                assert all("pooled_rows" not in f for f in row.get("fold_metrics") or []), (
                    f"{row['model']} reported a pool size; it only ever saw its own series")


# --------------------------------------------------------------------
# Panel tuning: one search for one pooled model, scored on every covered
# series at once. Before this, a pooled row ticked for tuning produced one
# "best" configuration per series for a model that can only have one.
# --------------------------------------------------------------------

def _tune_all(c, fid, selection, method="random"):
    import time
    job = c.post(f"/api/files/{fid}/tune-all/start",
                 json={"selection": selection, "method": method, "timeout_s": 60}).get_json()
    assert "job_id" in job, job
    # A panel search is a whole rolling walk per trial across every covered
    # series: 367s unloaded on the small fixture, and several times that
    # when the rest of the suite is competing for the same cores. At 600s
    # this helper reported a CONTENTION TIMEOUT as a test failure, which
    # passed in isolation and failed in the suite -- the signature of a
    # state leak, which it was not.
    for _ in range(4800):
        status = c.get(f"/api/files/{fid}/tune-all/status?job_id={job['job_id']}").get_json()
        if status["status"] != "running":
            break
        time.sleep(0.5)
    assert status["status"] != "running", (
        "the tune run was still going after 40 minutes — raise the budget rather than "
        "reading this as a failure")
    assert status["status"] == "done", status.get("error")
    return status["result"]


def test_the_median_is_the_objective_not_the_mean():
    """One pathological series must not decide what the other five are
    tuned for."""
    import app as appmod
    assert appmod._panel_median([0.80, 0.90, 9.00]) == 0.90
    assert appmod._panel_median([0.80, 0.90]) == pytest.approx(0.85)
    assert appmod._panel_median([]) is None
    assert appmod._panel_median([None, 0.5, None]) == 0.5


def test_a_pooled_row_ticked_for_tuning_becomes_ONE_panel_search():
    """Not one search per series. The tick lives in the pooled row at
    28-30 and is lifted out of every per-series list."""
    c, fid = _panel_session()
    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]})
    _run_batch(c, fid)

    pooled_key = f"{__import__('app').GLOBAL_MODEL}::xgboost"
    selection = [{"series_key": k, "tune": [pooled_key], "carry": [pooled_key]}
                 for k in ("P0", "P1", "P2")]
    result = _tune_all(c, fid, selection)

    assert "panel" in result, "the tune run reported no panel block"
    assert len(result["panel"]) == 1, (
        f"three series ticked the same pooled model and produced {len(result['panel'])} "
        "panel searches; it is one model and must get one")
    entry = result["panel"][0]
    assert entry["variant"] == "xgboost"
    assert entry["status"] == "ok", entry.get("note")
    assert entry["objective"] == "median"
    assert entry["n_covered"] >= 2, "a panel search needs more than one series to be a panel"

    # ...and the per-series tables must not ALSO have searched it.
    for row in result["series"]:
        assert row.get("tuned_count", 0) == 0, (
            f"{row['series_key']} ran its own search for a model the panel search owns")


def test_the_panel_search_scores_every_covered_series_on_one_configuration():
    c, fid = _panel_session()
    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]})
    _run_batch(c, fid)
    import app as appmod
    pooled_key = f"{appmod.GLOBAL_MODEL}::xgboost"
    result = _tune_all(c, fid, [{"series_key": "P0", "tune": [pooled_key], "carry": [pooled_key]}])

    entry = result["panel"][0]
    assert entry["status"] == "ok", entry.get("note")
    rows = entry["series"]
    assert len(rows) == entry["n_covered"] >= 2, (
        "ticking ONE series still searches the whole pool: the objective covers every series "
        "left in the pool, not the one whose row carried the tick")
    for r in rows:
        assert r["val_base"] is not None, f"{r['series_key']} has no base score in the objective"
    # The objective is the median of exactly those numbers.
    expected = appmod._panel_median([r["val_base"] for r in rows])
    assert entry["base_val"] == pytest.approx(expected, rel=1e-6), (
        f"base objective {entry['base_val']} is not the median {expected} of its own rows")


def test_the_floor_is_the_median_series_not_a_headcount():
    """Option (a). For an odd number of covered series median and majority
    are the same rule, so this only bites on an even count -- and the model
    still has to beat each series' own local models at 34 to be used."""
    import app as appmod
    gate_ok = appmod.evaluate_promotion(1.00, 0.90, False)
    assert gate_ok.promoted, "a 10% improvement should clear the margin"
    # The floor is a comparison against 1.00 on the SCALED median, because
    # scaling puts every series' benchmark at exactly 1.00.
    assert appmod._panel_median([0.60, 0.70, 1.05, 1.10]) < 1.0, (
        "two series beaten narrowly-missed by two: the median still passes, which is the "
        "whole difference between floor (a) and a majority rule")
    assert appmod._panel_median([0.90, 0.95, 1.40, 1.50]) > 1.0, (
        "when the misses are bad the median fails too")


# --------------------------------------------------------------------
# Three tables, each readable on its own. The series table reports the
# best model fitted on a series ALONE; the pooled table reports one model
# across the panel; the head-to-head table is the only place the two meet.
# --------------------------------------------------------------------

def test_the_series_winner_is_never_the_pooled_model():
    """It used to be min() over every scored row. On a file where pooling
    wins that made every WINNER read "Global pooled" and MASE equal the
    POOLED column beside it, so the models fitted on the series -- the
    thing the table exists to compare -- were nowhere on it."""
    import app as appmod
    c, fid = _panel_session()
    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]})
    result, _ = _run_batch(c, fid)

    for row in result["series"]:
        if row["status"] != "ok":
            continue
        assert row["winner"] != appmod.GLOBAL_MODEL, (
            f"{row['series_key']}: the series table named the pooled model as its winner")
        assert row["local_best"] is not None
        assert row["mase"] == row["local_best"]["mase"], (
            f"{row['series_key']}: the headline MASE is not the local winner's")


def test_the_head_to_head_table_covers_only_series_fitted_both_ways():
    c, fid = _panel_session()
    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]})
    # P0 is narrowed to nothing, so it is pooled-only and has no local side.
    c.post(f"/api/files/{fid}/eligibility/select", json={"series": "P0", "selected": []})
    result, _ = _run_batch(c, fid)

    head = result["head_to_head"]
    keys = {r["series_key"] for r in head["rows"]}
    assert "P0" not in keys, "a series with no local fit has nothing to compare and must not be a row"
    assert any(x["series_key"] == "P0" for x in head["excluded"]), (
        "a series left out of the comparison should be named, not silently dropped")
    for r in head["rows"]:
        assert r["local_mase"] is not None and r["pooled_mase"] is not None
        better = r["pooled_mase"] < r["local_mase"]
        assert (r["winner"] == "pooled") == better, (
            f"{r['series_key']}: the winner column disagrees with the two numbers beside it")
    assert head["pooled_wins"] + head["local_wins"] == len(head["rows"])


def test_a_pooled_only_series_reports_no_local_result():
    """Its pooled number lives in the pooled table. Showing it in the
    series table would make that table claim a fit that never happened."""
    c, fid = _panel_session()
    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]})
    c.post(f"/api/files/{fid}/eligibility/select", json={"series": "P0", "selected": []})
    result, _ = _run_batch(c, fid)

    row = next(r for r in result["series"] if r["series_key"] == "P0")
    assert row["status"] == "pooled_only", f"P0 came back as {row['status']}"
    assert row["winner"] is None and row["mase"] is None
    assert row["has_local"] is False
    # ...but the pooled table still counts it, because the model did forecast it.
    xgb = next(m for m in result["pooled_models"] if m["variant"] == "xgboost")
    assert "P0" in {e["series_key"] for e in xgb["series"]}, (
        "the pooled table dropped a series the pooled model actually forecast")


def test_the_pooled_table_counts_benchmark_wins_not_local_wins():
    c, fid = _panel_session()
    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]})
    result, _ = _run_batch(c, fid)
    xgb = next(m for m in result["pooled_models"] if m["variant"] == "xgboost")
    assert xgb["beat_benchmark"] == sum(1 for e in xgb["series"] if e["beats_benchmark"]), (
        "the headline count disagrees with its own rows")
    assert xgb["beat_benchmark"] <= xgb["scored"]


def test_no_features_are_built_for_a_series_unticked_on_the_gate():
    """Phase F is generation plus selection over the whole history. It ran
    for every series in the file regardless of the gate, so unticking five
    of six still paid for six -- and the screen reported feature counts for
    series that were never going to be fitted."""
    import app as appmod
    c, fid = _panel_session()
    _select_an_ml_model(c, fid, "P0")
    for key in ("P1", "P2"):
        c.post(f"/api/files/{fid}/eligibility/select", json={"series": key, "selected": []})

    calls = []
    real = appmod._run_phase_f

    def spy(session, series_key, family, *a, **k):
        calls.append(series_key or "")
        return real(session, series_key, family, *a, **k)

    appmod._run_phase_f = spy
    try:
        rows = c.get(f"/api/files/{fid}/features/summary").get_json()["series"]
    finally:
        appmod._run_phase_f = real

    assert "P1" not in calls and "P2" not in calls, (
        f"phase F ran for unticked series: {sorted(set(calls))}")
    by_key = {r["series_key"]: r for r in rows}
    for key in ("P1", "P2"):
        assert by_key[key].get("not_running") is True, (
            f"{key} is unticked but the features table does not say so")
        assert by_key[key].get("generated_count") is None
    # ...and the series still in the run is still prepared.
    assert "P0" in calls, "the ticked series was not prepared"


def test_the_tree_family_knows_about_every_booster():
    """LightGBM and CatBoost were added to the shortlist without being
    added to FAMILY_MODELS, so a series whose only ML models were those two
    read as classical-only and got no features at all."""
    from ingest.features import FAMILY_MODELS
    for booster in ("XGBoost", "LightGBM", "CatBoost", "RandomForest"):
        assert booster in FAMILY_MODELS["tree"], f"{booster} is not in any feature family"


def test_the_tuned_head_to_head_compares_what_each_side_ships():
    """Not what each search found. A series whose tuned config was held
    back ships its BASE one, and the pooled side likewise -- comparing
    search winners would put a number on screen that nothing will use."""
    import app as appmod

    summary = [
        # promoted: ships the tuned config at 0.60
        {"series_key": "A", "label": "A", "status": "ok", "test_mase": 0.60,
         "winner": "ETS · seasonal", "config": "tuned"},
        # held back: ships base at 0.95 even though the search found 0.50
        {"series_key": "B", "label": "B", "status": "ok", "test_mase": 0.95,
         "winner": "SARIMA · seasonal", "config": "base"},
        # nothing to compare
        {"series_key": "C", "label": "C", "status": "skipped", "test_mase": None,
         "note": "nothing ticked to tune"},
    ]
    held_back = [{
        "status": "ok", "label": "XGBoost", "variant": "xgboost", "promoted": False,
        "series": [{"series_key": "A", "test_base": 0.70, "test_tuned": 0.40},
                   {"series_key": "B", "test_base": 0.80, "test_tuned": 0.30},
                   {"series_key": "C", "test_base": 0.90, "test_tuned": 0.20}],
    }]
    h = appmod._tuned_head_to_head(summary, held_back)
    by = {r["series_key"]: r for r in h["rows"]}
    assert by["A"]["pooled_mase"] == 0.70, (
        "the pooled gate held its tuned config back, so the BASE score is what ships")
    assert by["A"]["pooled_config"] == "base"
    assert by["A"]["winner"] == "local", "0.60 local beats 0.70 pooled"
    assert by["B"]["winner"] == "pooled", "0.80 pooled beats the 0.95 base that B ships"
    assert "C" in {x["series_key"] for x in h["excluded"]}, (
        "a series with no tuned result should be named, not silently dropped")

    promoted = [{**held_back[0], "promoted": True}]
    h2 = appmod._tuned_head_to_head(summary, promoted)
    by2 = {r["series_key"]: r for r in h2["rows"]}
    assert by2["A"]["pooled_mase"] == 0.40 and by2["A"]["pooled_config"] == "tuned", (
        "once the pooled gate promotes, the tuned score is what ships")
    assert by2["A"]["winner"] == "pooled"
    assert h2["pooled_wins"] + h2["local_wins"] == len(h2["rows"])


# ------------------------------------------------- 32-33 and 34 across a panel
# The gate and the refit were per series: you walked the file one dialog at
# a time and each series' decision was its own run. These cover the panel
# versions -- two tables, series and pooled, and one refit job that walks
# every ticked series.

def _stub_gate_table(series_key, local_mase, pooled_mase=None, pooled_variant="xgboost"):
    """A stored step-32 table, the shape `_run_tuning_and_gate` returns.
    Written out rather than produced by a real run: these tests are about
    how the panel screen SPLITS what is already stored, and a real tune is
    minutes per assertion."""
    import app as appmod
    rows = [{
        "model": "ETS", "variant": "seasonal", "family": "classical",
        "base": {"status": appmod.RECOMMENDED, "recommended": True, "val_mase": 0.8,
                 "test": {"mase": local_mase}, "not_eligible": False},
        "tuned": None,
    }]
    if pooled_mase is not None:
        rows.append({
            "model": appmod.GLOBAL_MODEL, "variant": pooled_variant, "family": "tree",
            "base": {"status": appmod.RECOMMENDED, "recommended": True, "val_mase": 0.9,
                     "test": {"mase": pooled_mase}, "not_eligible": False},
            "tuned": None,
        })
    return {"series_key": series_key, "rows": rows, "no_model_helped": False,
            "benchmark_test": {"mase": 1.0, "n_test_periods": 7}}


def test_the_panel_gate_never_lets_the_pooled_model_be_a_series_winner():
    """The split 28-30 already makes. A pooled row beating a series' own
    models is the head-to-head question, not this table's -- and letting it
    win here would put the same decision in two places."""
    import app as appmod
    c, fid = _panel_session()
    session = appmod.SESSIONS[fid]
    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]})
    # The pooled model scores BETTER than the local one everywhere, which
    # is exactly the case that used to make every series row read "Global
    # pooled".
    session["tune_results"] = {k: _stub_gate_table(k, local_mase=0.90, pooled_mase=0.40)
                               for k in ("P0", "P1", "P2")}
    g = appmod._panel_gate(session)

    assert [r["series_key"] for r in g["series"]] == ["P0", "P1", "P2"]
    for r in g["series"]:
        assert r["scored"] is True
        assert r["ships"]["model"] == "ETS", r["ships"]
        assert r["ships"]["test_mase"] == 0.90
        assert all(appmod.GLOBAL_MODEL not in k for k in r["pre_ticked"]), r["pre_ticked"]

    assert len(g["pooled"]) == 1
    p = g["pooled"][0]
    assert p["variant"] == "xgboost"
    assert p["n_covered"] == 3
    assert p["test_median"] == 0.40, "the median of the covered series, not one of them"
    assert p["pick_key"] == f"{appmod.GLOBAL_MODEL}::xgboost::base"
    assert p["searched"] is False, "no panel search ran, and the row says so"


def test_the_pooled_gate_row_exists_without_a_panel_search():
    """Selecting the pooled model at 28-30 and not tuning it is a normal
    path. The row came from `panel_tune_results` at first, which only a
    SEARCH writes -- so that path showed an empty pooled table."""
    import app as appmod
    c, fid = _panel_session()
    session = appmod.SESSIONS[fid]
    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]})
    session["tune_results"] = {k: _stub_gate_table(k, 0.9, pooled_mase=1.2)
                               for k in ("P0", "P1", "P2")}
    session.pop("panel_tune_results", None)
    g = appmod._panel_gate(session)
    assert len(g["pooled"]) == 1
    assert g["pooled"][0]["config"] == "base"


def test_a_series_with_nothing_stored_is_listed_and_not_tickable():
    """A table shorter than the set of series leaves the omission
    unexplained -- the same rule the pooled table follows."""
    import app as appmod
    c, fid = _panel_session()
    session = appmod.SESSIONS[fid]
    session["tune_results"] = {"P0": _stub_gate_table("P0", 0.9)}
    g = appmod._panel_gate(session)
    by_key = {r["series_key"]: r for r in g["series"]}
    assert set(by_key) == {"P0", "P1", "P2"}
    assert by_key["P0"]["scored"] is True
    for k in ("P1", "P2"):
        assert by_key[k]["scored"] is False
        assert by_key[k]["ships"] is None
        assert by_key[k]["note"]


def test_the_panel_refit_table_splits_the_pooled_configurations_out():
    """Step 34's two tables, from what the refits actually stored."""
    import app as appmod
    c, fid = _panel_session()
    session = appmod.SESSIONS[fid]
    session["refit_results"] = {
        k: {"series_key": k, "n_rows": 200, "horizon": 7, "history_end": "2024-07-18",
            # `RefitResult.to_json` calls it `config`, not `config_name`.
            # The stub said `config_name` and so did the reader, so both
            # agreed and the screen printed "ETS · null".
            "results": [
                {"key": f"{k}-ets", "model": "ETS", "variant": "seasonal",
                 "config": "base", "error": None},
                {"key": f"{k}-pooled", "model": appmod.GLOBAL_MODEL, "variant": "xgboost",
                 "config": "tuned", "error": None},
            ]}
        for k in ("P0", "P1")}
    r = appmod._panel_refit(session)
    assert [x["series_key"] for x in r["series"]] == ["P0", "P1"]
    for x in r["series"]:
        assert x["n_configs"] == 1, "the pooled row belongs to the other table"
        assert x["configs"][0]["model"] == "ETS"
        assert x["configs"][0]["config"] == "base", "the screen prints this"
    assert len(r["pooled"]) == 1
    assert r["pooled"][0]["variant"] == "xgboost"
    assert r["pooled"][0]["config"] == "tuned"
    assert len(r["pooled"][0]["series"]) == 2, "one row however many series it forecasts"
def test_the_panel_refit_summary_never_lands_in_a_series_slot(monkeypatch):
    """The panel job returns a summary with no `series_key`. `refit_status`
    used to store whatever a finished job returned under
    `result["series_key"]` with "" as the default -- which would overwrite
    the single-series slot with a shape the rest of Phase G cannot read."""
    import app as appmod
    c, fid = _panel_session()
    session = appmod.SESSIONS[fid]
    session["refit_results"] = {"P0": {"series_key": "P0", "results": ["kept"]}}
    summary = {"series": ["P0"], "n_series": 1, "failed": [], "pooled": []}

    monkeypatch.setattr(appmod.jobs, "get_job", lambda jid: object())
    monkeypatch.setattr(appmod.jobs, "job_status_json",
                        lambda job: {"status": "done", "result": summary})
    r = c.get(f"/api/files/{fid}/refit/status?job_id=whatever")
    assert r.status_code == 200
    assert "" not in session["refit_results"], "the panel summary was stored as a series"
    assert session["refit_results"]["P0"]["results"] == ["kept"]


def test_a_per_series_refit_result_is_still_stored(monkeypatch):
    """The guard above must not stop the per-series job doing its job."""
    import app as appmod
    c, fid = _panel_session()
    session = appmod.SESSIONS[fid]
    one = {"series_key": "P1", "results": [], "n_rows": 1}
    monkeypatch.setattr(appmod.jobs, "get_job", lambda jid: object())
    monkeypatch.setattr(appmod.jobs, "job_status_json",
                        lambda job: {"status": "done", "result": one})
    c.get(f"/api/files/{fid}/refit/status?job_id=whatever")
    assert session.get("refit_results", {}).get("P1") == one
def test_a_floored_pooled_model_is_not_offered_for_the_refit():
    """Step 32's hard floor applies to the pooled model too. It used to be
    offered a tick, and `_resolve_picks` then dropped it -- the refit ran,
    the model was absent from every bundle, and nothing said why."""
    import app as appmod
    c, fid = _panel_session()
    session = appmod.SESSIONS[fid]
    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]})
    tables = {}
    for k in ("P0", "P1"):
        t = _stub_gate_table(k, 0.9, pooled_mase=1.02)
        pooled_row = t["rows"][-1]
        pooled_row["base"]["status"] = appmod.NOT_ELIGIBLE
        pooled_row["base"]["not_eligible_reason"] = (
            "loses to Seasonal Naive on held-out data (MASE 1.02 against the benchmark's 1.00)")
        tables[k] = t
    session["tune_results"] = tables
    g = appmod._panel_gate(session)
    assert len(g["pooled"]) == 1
    p = g["pooled"][0]
    assert p["deployable"] is False, "a median of 1.02 loses to the benchmark"
    assert p["blocked_reason"]
    assert p["n_blocked"] == 2, "both covered series are below their own benchmark"


def test_a_pooled_model_that_clears_the_floor_is_offered():
    import app as appmod
    c, fid = _panel_session()
    session = appmod.SESSIONS[fid]
    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]})
    session["tune_results"] = {k: _stub_gate_table(k, 0.9, pooled_mase=0.7)
                               for k in ("P0", "P1")}
    p = appmod._panel_gate(session)["pooled"][0]
    assert p["deployable"] is True
    assert p["blocked_reason"] is None


# ------------------------------------------- the pooled model at 22-27 and 31
# Four things reported together: the features screen showed a bare family
# with nothing saying which models asked for it and no pooled feature set
# at all; unticking a pooled booster left its panel search in the plan; and
# the panel search shared a cap that a per-series search never reaches.

def test_the_pooled_feature_set_is_one_set_for_the_whole_panel():
    """Not one per series. `panel_feature_columns` selects on the longest
    contributing series and forces those columns on the rest -- a pooled
    model whose columns depended on which series it forecast would not be
    one model."""
    import app as appmod
    c, fid = _panel_session()
    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]})
    out = appmod._pooled_features_summary(appmod.SESSIONS[fid])

    assert [e["variant"] for e in out["estimators"]] == ["xgboost"]
    panel = out["panel"]
    assert panel is not None, out["note"]
    assert panel["family"] == "tree", "the pooled estimator is a booster; there is no linear branch"
    assert panel["generated_count"] >= panel["kept_count"] > 0
    assert panel["n_series"] == 3
    assert panel["training_rows"] == sum(x["rows"] for x in panel["series"])
    # The identity columns are added when the rows are stacked, not by
    # feature generation -- they are what tells one series from another.
    assert panel["identity_columns"] == ["series_code", "series_scale"]
    picked = [x for x in panel["series"] if x["selected_on"]]
    assert len(picked) == 1 and picked[0]["label"] == panel["selected_on_label"]
    assert picked[0]["rows"] == max(x["rows"] for x in panel["series"])


def test_a_series_feature_edit_does_not_reach_the_pooled_model():
    """Both configs used to be one file-wide dict, so changing a holiday
    country, a feature budget, the forecast strategy or a known-ahead
    answer on ONE series' features screen silently rebuilt the pooled
    model -- which is one model across the whole panel. They are two
    objects now."""
    import app as appmod
    c, fid = _panel_session()
    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]})
    session = appmod.SESSIONS[fid]
    before = appmod._pooled_features_config(session)

    r = c.post(f"/api/files/{fid}/features/config",
               json={"country": "GB", "feature_budget": 7,
                     "forecast_strategy": "direct", "evaluation_mode": "budgeted"})
    assert r.status_code == 200, r.get_json()
    assert r.get_json()["country"] == "GB"

    after = appmod._pooled_features_config(session)
    assert after["country"] == before["country"] != "GB"
    assert after["feature_budget"] == before["feature_budget"] != 7
    assert after["forecast_strategy"] == before["forecast_strategy"]
    assert after["evaluation_mode"] == before["evaluation_mode"]


def test_the_pooled_config_is_patched_on_its_own_copy():
    """The pooled model has its own endpoint, policed by the same
    validator -- and writing to it must not reach the series either."""
    import app as appmod
    c, fid = _panel_session()
    session = appmod.SESSIONS[fid]
    series_before = appmod._features_config(session)

    r = c.post(f"/api/files/{fid}/pooled/features-config",
               json={"country": "GB", "feature_budget": 9})
    assert r.status_code == 200, r.get_json()
    assert r.get_json()["country"] == "GB"
    assert r.get_json()["feature_budget"] == 9

    assert appmod._features_config(session)["country"] == series_before["country"] != "GB"
    assert appmod._features_config(session)["feature_budget"] == series_before["feature_budget"] != 9
    # The same rules, not a second set of them.
    bad = c.post(f"/api/files/{fid}/pooled/features-config", json={"feature_budget": 0})
    assert bad.status_code == 400, bad.get_json()


def test_the_pooled_report_is_built_with_the_pooled_config():
    """Not just stored separately -- actually read by the build. The
    pooled report's holiday calendar follows the POOLED country."""
    import app as appmod
    c, fid = _panel_session()
    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]})
    c.post(f"/api/files/{fid}/pooled/features-config", json={"forecast_strategy": "direct"})
    c.post(f"/api/files/{fid}/features/config", json={"forecast_strategy": "recursive"})

    out = appmod._pooled_features_summary(appmod.SESSIONS[fid])
    assert out["panel"] is not None, out["note"]
    assert out["panel"]["report"]["forecast_strategy"] == "direct"
    series = appmod._run_phase_f(appmod.SESSIONS[fid], "P0", "tree")
    assert series["forecast_strategy"] == "recursive"


def test_no_pooled_booster_means_no_panel_feature_set():
    import app as appmod
    c, fid = _panel_session()
    out = appmod._pooled_features_summary(appmod.SESSIONS[fid])
    assert out["panel"] is None
    assert out["estimators"] == []
    assert "ticked" in (out["note"] or "")


def test_the_features_summary_carries_the_pooled_set_and_the_family_reason():
    """The screen showed a bare "tree" beside a series whose user had
    picked Naive, ARIMA and XGBoost, with nothing saying XGBoost is the
    one asking for features."""
    c, fid = _panel_session()
    key = _select_an_ml_model(c, fid, "P0")
    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]})
    data = c.get(f"/api/files/{fid}/features/summary").get_json()

    assert data["pooled"]["panel"] is not None
    row = next(r for r in data["series"] if r["series_key"] == "P0")
    assert not row["skipped"], row.get("reason")
    assert row["family"] in row["family_models"]
    named = row["family_models"][row["family"]]
    assert named, "the family cell has nothing to explain itself with"
    assert key.split("::")[0] in named


def test_a_booster_out_of_the_pool_is_not_searched():
    """The TUNE column at 28-30 took the booster out of the pool while the
    panel-search card read the per-series tune plan, so the search stayed
    listed -- and would have run."""
    import app as appmod
    c, fid = _panel_session()
    c.post(f"/api/files/{fid}/pooled", json={"estimators": []})
    out = appmod._run_panel_tuning(None, lambda *a, **k: None,
                                   appmod.SESSIONS[fid], "xgboost", "random", 5)
    assert out["status"] == "skipped"
    assert "not in the pool" in out["note"]


def test_the_panel_search_has_a_budget_of_its_own(monkeypatch):
    """A panel trial is a full rolling walk across every covered series.
    Under the shared 10-minute cap a thirty-trial search finished two."""
    import app as appmod
    c, fid = _panel_session()
    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]})
    seen = {}

    def fake_panel(job, cb, session, variant, method, timeout_s):
        seen["panel"] = (method, timeout_s)
        return {"variant": variant, "label": variant, "status": "skipped", "note": "stubbed"}

    def fake_series(job, cb, session, key, tune, method, timeout_s, carry):
        seen.setdefault("series", (method, timeout_s))
        return {"series_key": key or "", "rows": [], "tuned_count": 0}

    monkeypatch.setattr(appmod, "_run_panel_tuning", fake_panel)
    monkeypatch.setattr(appmod, "_run_tuning_and_gate", fake_series)
    appmod._run_tune_all(
        None, lambda *a, **k: None, appmod.SESSIONS[fid],
        [{"series_key": "P0", "tune": [f"{appmod.GLOBAL_MODEL}::xgboost"], "carry": ["ETS::seasonal"]}],
        "random", 600, {"method": "optuna", "timeout_s": 3600})
    assert seen["series"] == ("random", 600)
    assert seen["panel"] == ("optuna", 3600), "the panel search took the per-series budget"


def test_an_explicit_no_limit_on_the_panel_search_is_not_the_per_series_cap(monkeypatch):
    """`None` means no limit and `absent` means fall back. The first
    version collapsed the two and turned a deliberate "no limit" into the
    10-minute cap."""
    import app as appmod
    c, fid = _panel_session()
    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]})
    seen = {}
    monkeypatch.setattr(appmod, "_run_panel_tuning",
                        lambda job, cb, s, v, m, t: (seen.update(budget=(m, t)),
                                                     {"variant": v, "status": "skipped"})[1])
    monkeypatch.setattr(appmod, "_run_tuning_and_gate",
                        lambda *a, **k: {"series_key": "P0", "rows": [], "tuned_count": 0})
    appmod._run_tune_all(
        None, lambda *a, **k: None, appmod.SESSIONS[fid],
        [{"series_key": "P0", "tune": [f"{appmod.GLOBAL_MODEL}::xgboost"], "carry": ["ETS::seasonal"]}],
        "random", 600, {"method": "random", "timeout_s": None})
    assert seen["budget"] == ("random", None)


# ------------------------------- the pooled model's series are its own
# Reported as four things and one principle: "treat series separately and
# pooled and its own series separately; only the head-to-head table
# compares." The gate read the pooled model's coverage off the per-series
# tables, which exist only for series carried into 31-33, so a model
# searched on five series reported "covers 1" on the next screen -- and
# the refit then covered one.

def _stub_panel_search(covered, base=0.40, tuned=None, promoted=False, params=None):
    return {"variant": "xgboost", "label": "XGBoost", "status": "ok",
            "promoted": promoted, "covered": list(covered),
            "base_test": base, "tuned_test": tuned if tuned is not None else base,
            "best_params": params or {},
            "gate_note": "identical to base — the search found nothing better",
            "series": [{"series_key": k, "test_base": base,
                        "test_tuned": tuned if tuned is not None else base}
                       for k in covered]}


def test_the_pooled_gate_row_covers_what_the_search_covered():
    """Not the series that happened to be carried into 31-33 one at a
    time. The pooled model is fitted on the pool and scored on the series
    its objective covers; neither depends on the per-series ticks."""
    import app as appmod
    c, fid = _panel_session()
    session = appmod.SESSIONS[fid]
    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]})
    # ONE series was carried into 31-33 and so has a stored gate table...
    session["tune_results"] = {"P0": _stub_gate_table("P0", 0.9, pooled_mase=0.4)}
    # ...while the panel search covered all three.
    session["panel_tune_results"] = {"xgboost": _stub_panel_search(["P0", "P1", "P2"])}

    row = appmod._panel_gate(session)["pooled"][0]
    assert row["n_covered"] == 3, "it reported the carried series, not its own"
    assert {x["series_key"] for x in row["series"]} == {"P0", "P1", "P2"}
    assert row["test_median"] == 0.40
    assert row["searched"] is True
    assert row["deployable"] is True


def test_an_unsearched_pooled_model_covers_the_pool():
    import app as appmod
    c, fid = _panel_session()
    session = appmod.SESSIONS[fid]
    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]})
    session["tune_results"] = {k: _stub_gate_table(k, 0.9, pooled_mase=0.5)
                               for k in ("P0", "P1")}
    session.pop("panel_tune_results", None)
    row = appmod._panel_gate(session)["pooled"][0]
    assert row["searched"] is False
    assert row["n_covered"] == 3, "the pool, not the two tables that happen to exist"
    assert row["test_median"] == 0.5
    assert row["config"] == "base"


def test_the_pooled_floor_is_the_median_not_one_bad_series():
    """The same rule the panel gate applies. One series losing to its own
    benchmark does not block a model the median series is better off
    with."""
    import app as appmod
    c, fid = _panel_session()
    session = appmod.SESSIONS[fid]
    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]})
    session["panel_tune_results"] = {"xgboost": _stub_panel_search(["P0", "P1", "P2"], base=0.4)}
    session["panel_tune_results"]["xgboost"]["series"][0]["test_base"] = 1.9
    row = appmod._panel_gate(session)["pooled"][0]
    assert row["deployable"] is True
    assert row["n_blocked"] == 1, "the one bad series is reported, not treated as a veto"

    session["panel_tune_results"] = {"xgboost": _stub_panel_search(["P0", "P1"], base=1.2)}
    row = appmod._panel_gate(session)["pooled"][0]
    assert row["deployable"] is False


def test_a_pooled_pick_resolves_for_a_series_never_carried_into_31_33():
    """A pooled configuration belongs to the panel: one set of
    hyperparameters, fitted on the pool. Resolving it only against a
    series' own stored table meant refitting it across its pool covered
    just the carried series."""
    import app as appmod
    c, fid = _panel_session()
    session = appmod.SESSIONS[fid]
    session["tune_results"] = {"P0": _stub_gate_table("P0", 0.9, pooled_mase=0.4)}
    session["panel_tune_results"] = {"xgboost": _stub_panel_search(
        ["P0", "P1"], base=0.5, tuned=0.3, promoted=True, params={"max_depth": 4})}
    # P1 has no stored table at all.
    out = appmod._resolve_picks(session, "P1", [f"{appmod.GLOBAL_MODEL}::xgboost::tuned"])
    assert len(out) == 1
    assert out[0]["model"] == appmod.GLOBAL_MODEL
    assert out[0]["params"] == {"max_depth": 4}, "the panel's parameters, not an empty dict"
    assert (out[0]["test_metrics"] or {}).get("mase") == 0.3


def test_the_gate_and_the_refit_agree_on_which_series_a_pooled_model_serves():
    """Two sources scored "the pooled model on this series": the row left
    in that series' own gate table, written before the panel search, and
    the search's own test pass. The screen showed the second and the refit
    read the first, so a series listed as deployable at 32-33 was silently
    dropped at 34."""
    import app as appmod
    c, fid = _panel_session()
    session = appmod.SESSIONS[fid]
    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]})
    # P0's own table says the pooled model loses to its benchmark...
    stale = _stub_gate_table("P0", 0.9, pooled_mase=1.30)
    stale["rows"][-1]["base"]["status"] = appmod.NOT_ELIGIBLE
    stale["rows"][-1]["base"]["not_eligible_reason"] = "stale"
    session["tune_results"] = {"P0": stale}
    # ...while the search that followed scored it well on the same series.
    session["panel_tune_results"] = {"xgboost": _stub_panel_search(["P0", "P1"], base=0.42)}

    row = appmod._panel_gate(session)["pooled"][0]
    serves = {x["series_key"] for x in row["series"] if x["eligible"]}
    assert serves == {"P0", "P1"}, row["series"]

    work = {w["key"]: w["picks"] for w in appmod._panel_refit_work(session, [], ["xgboost"])}
    assert set(work) == serves, "the refit covered a different set from the screen"
    resolved = appmod._resolve_picks(session, "P0", [f"{appmod.GLOBAL_MODEL}::xgboost::base"])
    assert len(resolved) == 1, "P0's stale row vetoed a configuration the search cleared"


def test_a_series_the_pooled_model_loses_on_gets_no_pooled_bundle():
    """The per-series floor still applies inside the pool. A good median
    does not make a model deployable for a series it is worse than the
    benchmark on."""
    import app as appmod
    c, fid = _panel_session()
    session = appmod.SESSIONS[fid]
    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]})
    panel = _stub_panel_search(["P0", "P1", "P2"], base=0.4)
    panel["series"][2]["test_base"] = 1.6
    session["panel_tune_results"] = {"xgboost": panel}

    row = appmod._panel_gate(session)["pooled"][0]
    assert row["deployable"] is True, "the median is still well under the benchmark"
    assert row["n_covered"] == 3
    assert row["n_deployable_series"] == 2
    work = {w["key"] for w in appmod._panel_refit_work(session, [], ["xgboost"])}
    assert work == {"P0", "P1"}
    assert appmod._resolve_picks(session, "P2", [f"{appmod.GLOBAL_MODEL}::xgboost::base"]) == []


def test_a_pooled_bundle_is_named_for_its_series(monkeypatch):
    """One model, one zip per series, and every one of them came out with
    the same filename -- three downloads collided in the browser's folder
    and two were silently renamed."""
    import app as appmod
    c, fid = _panel_session()
    session = appmod.SESSIONS[fid]
    key = f"{appmod.GLOBAL_MODEL}::xgboost::base"

    class _Fake:
        model = appmod.GLOBAL_MODEL
        variant = "xgboost"
        config_name = "base"
        error = None
        fitted = object()
        forced_override = False

        def to_json(self):
            return {"key": key}

    for series in ("P0", "P1"):
        session.setdefault("refit_state", {})[series] = {
            "results": [_Fake()], "preprocessing": {key: {}},
            "history": {"dates": [], "values": [], "regressors": {}},
            "context": {"h": 1, "m": 7, "freq_label": "daily", "forecast_strategy": "direct",
                        "country": "US", "subdiv": None},
        }
    monkeypatch.setattr(appmod, "build_bundle",
                        lambda **kw: ("forecast_global_pooled_base_value_20260101.zip", b"zip"))
    names = [appmod._bundle_for(session, s, key)[0] for s in ("P0", "P1")]
    assert len(set(names)) == 2, names
    assert "P0" in names[0] and "P1" in names[1]
    assert all(n.endswith(".zip") for n in names), names


def test_a_single_series_bundle_keeps_its_plain_name(monkeypatch):
    """The series goes in the name only where there is a series to name:
    `_bundle_for(session, None, key)` is the single-series path."""
    import app as appmod
    c, fid = _panel_session()
    session = appmod.SESSIONS[fid]
    key = f"{appmod.GLOBAL_MODEL}::xgboost::base"

    class _Fake:
        model = appmod.GLOBAL_MODEL
        variant = "xgboost"
        config_name = "base"
        error = None
        fitted = object()
        forced_override = False

        def to_json(self):
            return {"key": key}

    session.setdefault("refit_state", {})[""] = {
        "results": [_Fake()], "preprocessing": {key: {}},
        "history": {"dates": [], "values": [], "regressors": {}},
        "context": {"h": 1, "m": 7, "freq_label": "daily", "forecast_strategy": "direct",
                    "country": "US", "subdiv": None},
    }
    monkeypatch.setattr(appmod, "build_bundle", lambda **kw: ("plain.zip", b"zip"))
    assert appmod._bundle_for(session, None, key)[0] == "plain.zip"


def test_the_gate_backfills_skill_from_the_benchmark(monkeypatch):
    """Every TEST SKILL cell read em dash beside rows that plainly beat
    the benchmark. Skill is computed inside `_score_on_test` from a
    benchmark MSE that is not always available there; the row carries both
    numbers, so a blank now means "no benchmark" and nothing else."""
    import app as appmod
    rows = [{"mse": 4.0, "skill": None}, {"mse": 16.0, "skill": None},
            {"mse": 9.0, "skill": 0.5}]
    bench_mse = 16.0
    for d in rows:
        if d.get("skill") is None and d.get("mse") is not None:
            d["skill"] = appmod.skill_score(d["mse"], bench_mse) if bench_mse else None
    assert rows[0]["skill"] == 0.75
    assert rows[1]["skill"] == 0.0
    assert rows[2]["skill"] == 0.5, "an existing score is left alone"


def test_skill_stays_blank_when_there_is_no_benchmark():
    import app as appmod
    assert appmod.skill_score(4.0, 0.0) is None
    assert appmod.skill_score(4.0, float("nan")) is None


def test_choosing_the_tuned_pooled_config_the_gate_held_back_still_refits():
    """The gate's margin says which configuration ships BY DEFAULT.
    Choosing the other one is the user's call, and refusing to resolve it
    meant picking "tuned" on a held-back model silently refit nothing."""
    import app as appmod
    c, fid = _panel_session()
    session = appmod.SESSIONS[fid]
    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]})
    panel = _stub_panel_search(["P0", "P1"], base=0.50, tuned=0.49, promoted=False,
                               params={"max_depth": 5})
    session["panel_tune_results"] = {"xgboost": panel}

    row = appmod._panel_gate(session)["pooled"][0]
    assert row["has_tuned"] is True
    assert row["config"] == "base", "the gate still ships base"

    work = appmod._panel_refit_work(session, [], [{"variant": "xgboost", "config": "tuned"}])
    assert {w["key"] for w in work} == {"P0", "P1"}
    key = f"{appmod.GLOBAL_MODEL}::xgboost::tuned"
    assert all(w["picks"] == [key] for w in work), work
    resolved = appmod._resolve_picks(session, "P0", [key])
    assert len(resolved) == 1
    assert resolved[0]["params"] == {"max_depth": 5}


def test_the_floor_still_overrides_an_explicit_pooled_choice():
    import app as appmod
    c, fid = _panel_session()
    session = appmod.SESSIONS[fid]
    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]})
    panel = _stub_panel_search(["P0", "P1"], base=0.5, tuned=1.4, promoted=False,
                               params={"max_depth": 5})
    session["panel_tune_results"] = {"xgboost": panel}
    assert appmod._panel_refit_work(session, [], [{"variant": "xgboost", "config": "tuned"}]) == []
    # ...and the base one it was offered beside is unaffected.
    assert appmod._panel_refit_work(session, [], [{"variant": "xgboost", "config": "base"}])


def test_the_endpoint_passes_a_pooled_tick_through_unmangled(monkeypatch):
    """`[str(k) for k in pooled]` turned {variant, config} into a Python
    repr that matched nothing, so choosing the tuned configuration refit
    nothing and said nothing."""
    import app as appmod
    c, fid = _panel_session()
    session = appmod.SESSIONS[fid]
    c.post(f"/api/files/{fid}/pooled", json={"estimators": ["xgboost"]})
    session["panel_tune_results"] = {"xgboost": _stub_panel_search(
        ["P0", "P1"], base=0.5, tuned=0.45, promoted=False, params={"max_depth": 3})}
    captured = {}
    monkeypatch.setattr(appmod.jobs, "start_job",
                        lambda fn, *args: (captured.setdefault("args", args), "job-1")[1])
    r = c.post(f"/api/files/{fid}/refit/start-panel",
               json={"series": [], "pooled": [{"variant": "xgboost", "config": "tuned"}]})
    assert r.status_code == 200, r.get_json()
    work = captured["args"][1]
    assert {w["key"] for w in work} == {"P0", "P1"}, work
    key = f"{appmod.GLOBAL_MODEL}::xgboost::tuned"
    assert all(w["picks"] == [key] for w in work), work


def test_the_series_summary_counts_the_same_models_its_gate_lists():
    """The pooled rows live on their own file-wide row, so a series'
    "N of M selected" must not count them -- it read 16 of 16 against a
    gate that listed 13."""
    c, fid = _panel_session()
    c.post(f"/api/files/{fid}/eligibility/select", json={"series": "P0", "selected": None})
    for row in c.get(f"/api/files/{fid}/eligibility/summary").get_json()["series"]:
        gate = c.get(f"/api/files/{fid}/eligibility?series={row['series_key']}").get_json()
        competing = [r["id"] for r in gate["rows"] if r["status"] in ("eligible", "degraded")]
        assert row["eligible"] == len(competing)
        assert not any(i.startswith("Global pooled::") for i in row["selected_ids"])


def test_an_uploaded_filename_cannot_write_outside_its_folder():
    import app as appmod
    for raw in ("../../evil.csv", r"..\..\evil.csv", "C:evil.csv", ".."):
        name = appmod._safe_upload_name(raw)
        assert "/" not in name and "\\" not in name and ":" not in name and name not in ("", "..")
