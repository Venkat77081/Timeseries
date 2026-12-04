"""Unit tests for step 30's metric set."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest.metrics import (
    LOW_EVIDENCE_POINTS,
    aggregate_fold_metrics,
    bias,
    coverage_95,
    evaluate_fold,
    in_sample_mae_naive,
    mae,
    mape,
    mase,
    r2_out_of_sample,
    rmse,
    skill_score,
    smape,
)


def test_mase_perfect_forecast_is_zero():
    # a real (non-degenerate) seasonal train series, varying cycle to cycle
    rng = np.random.default_rng(1)
    train = np.tile(np.array([10, 12, 11, 13, 14, 12, 11, 13, 15, 12, 11, 14], dtype=float), 3)
    train = train + rng.normal(0, 0.3, len(train))
    naive_mae = in_sample_mae_naive(train, m=12)
    assert naive_mae > 0
    y_true = np.array([15.0, 16.0, 17.0])
    y_pred = y_true  # perfect forecast -> MASE == 0
    assert mase(y_true, y_pred, naive_mae) == 0.0


def test_mase_matches_hand_computed_example():
    train = np.arange(1, 25, dtype=float)  # 1..24, m=12 -> naive MAE = mean(|x[12:] - x[:-12]|) = 12
    naive_mae = in_sample_mae_naive(train, m=12)
    assert naive_mae == pytest.approx(12.0)
    y_true = np.array([100.0, 100.0])
    y_pred = np.array([106.0, 94.0])  # MAE = 6
    assert mase(y_true, y_pred, naive_mae) == pytest.approx(6.0 / 12.0)


def test_mase_none_when_naive_denominator_is_zero():
    assert mase(np.array([1.0]), np.array([1.0]), 0.0) is None


def test_mape_excludes_zero_actuals_and_reports_the_count():
    y_true = np.array([0.0, 10.0, 20.0])
    y_pred = np.array([5.0, 11.0, 18.0])
    result = mape(y_true, y_pred)
    assert result.excluded_count == 1
    assert result.total_count == 3
    # computed only over the two non-zero points: |10-11|/10=0.1, |20-18|/20=0.1 -> 10%
    assert result.value == pytest.approx(10.0)


def test_mape_none_when_all_actuals_are_zero():
    result = mape(np.array([0.0, 0.0]), np.array([1.0, 2.0]))
    assert result.value is None
    assert result.excluded_count == 2


def test_smape_bounded_and_symmetric():
    y_true = np.array([10.0, 20.0])
    y_pred = np.array([12.0, 18.0])
    value = smape(y_true, y_pred)
    assert 0 <= value <= 200


def test_r2_out_of_sample_matches_formula():
    y_true = np.array([10.0, 12.0, 14.0])
    y_pred = np.array([10.0, 12.0, 14.0])
    assert r2_out_of_sample(y_true, y_pred) == 1.0  # perfect fit


def test_r2_out_of_sample_can_be_negative():
    y_true = np.array([9.0, 10.0, 11.0])  # non-constant, so SST != 0
    y_pred = np.array([100.0, -80.0, 100.0])  # much worse than predicting the mean
    r2 = r2_out_of_sample(y_true, y_pred)
    assert r2 < 0


def test_r2_out_of_sample_none_when_test_period_is_flat():
    # SST == 0 when y_true is constant -- "better than the period mean" is
    # undefined, not a divide-by-zero to paper over
    assert r2_out_of_sample(np.array([10.0, 10.0, 10.0]), np.array([9.0, 11.0, 10.0])) is None


def test_skill_score_against_benchmark():
    # model MSE half the benchmark's -> skill 0.5
    assert skill_score(mse_model=5.0, mse_naive=10.0) == 0.5
    # model exactly matches benchmark -> skill 0 (spec's own reference row: MASE 1.00, skill 0.00)
    assert skill_score(mse_model=10.0, mse_naive=10.0) == 0.0


def test_bias_direction_and_relative_pct():
    y_true = np.array([100.0, 100.0])
    y_pred = np.array([105.0, 103.0])  # over-forecasting by 4 on average
    result = bias(y_true, y_pred)
    assert result.absolute == pytest.approx(4.0)
    assert result.relative_pct == pytest.approx(4.0)


def test_coverage_95_fraction_inside_interval():
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    lower = np.array([5.0, 5.0, 35.0, 35.0])
    upper = np.array([15.0, 15.0, 45.0, 45.0])
    # point0 (10) in [5,15]: yes. point1 (20) in [5,15]: no. point2 (30)
    # in [35,45]: no. point3 (40) in [35,45]: yes. -> 2/4
    assert coverage_95(y_true, lower, upper) == pytest.approx(0.5)


def test_evaluate_fold_and_aggregate_end_to_end():
    rng = np.random.default_rng(2)
    train = np.tile(np.array([10, 12, 11, 13, 14, 12, 11, 13, 15, 12, 11, 14], dtype=float), 3)
    train = train + rng.normal(0, 0.3, len(train))
    naive_mae = in_sample_mae_naive(train, m=12)

    y_true = np.array([15.0, 16.0, 17.0])
    good_pred = np.array([15.5, 15.0, 18.0])
    bad_pred = np.array([20.0, 5.0, 30.0])
    mase_good = mase(y_true, good_pred, naive_mae)
    mase_bad = mase(y_true, bad_pred, naive_mae)
    assert mase_good < mase_bad
    benchmark_mase = (mase_good + mase_bad) / 2  # strictly between the two, by construction

    fold1 = evaluate_fold(
        y_true=y_true, y_pred=good_pred,
        lower=np.array([10.0, 10.0, 10.0]), upper=np.array([20.0, 20.0, 20.0]),
        mae_naive_in_sample=naive_mae, mse_naive_this_fold=4.0, benchmark_mase_this_fold=benchmark_mase, fold_index=1,
    )
    fold2 = evaluate_fold(
        y_true=y_true, y_pred=bad_pred,
        lower=np.array([10.0, 10.0, 10.0]), upper=np.array([20.0, 20.0, 20.0]),
        mae_naive_in_sample=naive_mae, mse_naive_this_fold=4.0, benchmark_mase_this_fold=benchmark_mase, fold_index=2,
    )
    agg = aggregate_fold_metrics([fold1, fold2])
    assert agg.fold_total == 2
    assert agg.fold_wins == 1  # only fold1 (good_pred) beats the benchmark
    assert len(agg.by_horizon_mase) == 3


# ---------------------------------------------------------- NaN handling (bug fix)
def test_mase_denominator_survives_a_gap_in_the_training_window():
    # A single NaN used to make the whole mean NaN, so mase() returned
    # None for EVERY model in that fold and the fold silently vanished
    # from the aggregate.
    clean = np.tile([1.0, 2.0, 3.0, 4.0, 5.0, 7.0], 8)
    gapped = clean.copy()
    gapped[30:33] = np.nan
    assert in_sample_mae_naive(gapped, 6) == pytest.approx(in_sample_mae_naive(clean, 6))


def test_mase_denominator_is_nan_only_when_nothing_is_comparable():
    assert not np.isfinite(in_sample_mae_naive(np.array([np.nan] * 20), 6))


def test_the_fragile_metrics_are_suppressed_on_a_short_window():
    """Lowering the evaluation floor for coarse cadences opened a door,
    and this is what keeps the wrong thing walking through it.

    Coverage is a proportion: on 8 points it can only land on nine
    values, so "0.875" is one observation either way and not a
    calibration. R2 and skill divide by the spread of a handful of
    numbers, which is where they go unbounded. Printing them anyway is
    the exact defect the floor exists to prevent, arriving by another
    route -- so below the threshold they are None, not noise.

    MASE/MAE/RMSE stay: means of absolute errors are noisy at small n but
    well defined, and the ranking reads them.
    """
    rng = np.random.default_rng(0)

    for n in (6, 12, LOW_EVIDENCE_POINTS - 1):
        y = 100 + rng.normal(0, 5, n)
        p = y + rng.normal(0, 2, n)
        fm = evaluate_fold(y, p, p - 10, p + 10, 4.0, 25.0, 1.0, 1)
        assert fm.n_points == n
        assert fm.coverage_95 is None, f"coverage reported on {n} points"
        assert fm.r2_oos is None, f"R2 reported on {n} points"
        assert fm.skill is None, f"skill reported on {n} points"
        # The ranking metrics survive, or there would be nothing to rank.
        assert fm.mase is not None and fm.mae > 0 and fm.rmse > 0

    n = LOW_EVIDENCE_POINTS
    y = 100 + rng.normal(0, 5, n)
    p = y + rng.normal(0, 2, n)
    fm = evaluate_fold(y, p, p - 10, p + 10, 4.0, 25.0, 1.0, 1)
    assert fm.coverage_95 is not None
    assert fm.r2_oos is not None
    assert fm.skill is not None


# ------------------------------- a window with a few missing actuals
def test_a_few_missing_actuals_do_not_undefine_every_metric():
    """A validation window on a real calendar grid can contain gaps. Every
    metric used a plain np.mean, so FOUR missing actuals inside a 220-point
    window made every metric of every model undefined -- 494 non-finite
    numbers in one response, every row unscored, and the comparison step 30
    exists to produce simply gone.

    `in_sample_mae_naive` had already been fixed for exactly this, but only
    for MASE's denominator; the forecast-window metrics had not."""
    y_true = np.array([10.0, 11.0, np.nan, 13.0, 14.0, 15.0, np.nan, 17.0])
    y_pred = np.array([10.5, 11.2, 12.1, 12.8, 14.4, 15.3, 16.2, 17.1])

    assert mae(y_true, y_pred) is not None
    assert rmse(y_true, y_pred) is not None
    assert smape(y_true, y_pred) is not None
    assert coverage_95(y_true, y_pred - 2, y_pred + 2) is not None

    # and they equal the metric over the six points that DO exist
    keep = np.isfinite(y_true)
    assert mae(y_true, y_pred) == mae(y_true[keep], y_pred[keep])
    assert rmse(y_true, y_pred) == rmse(y_true[keep], y_pred[keep])


def test_mase_survives_a_gap_in_the_window():
    train = np.arange(60, dtype=float)
    denom = in_sample_mae_naive(train, 7)
    y_true = np.array([10.0, np.nan, 12.0, 13.0])
    y_pred = np.array([10.2, 11.1, 12.3, 12.7])
    got = mase(y_true, y_pred, denom)
    assert got is not None
    keep = np.isfinite(y_true)
    assert got == mase(y_true[keep], y_pred[keep], denom)


def test_a_window_with_no_usable_actuals_reports_none_not_nan():
    """None is renderable as an absent metric. NaN is not even valid JSON."""
    allnan = np.full(5, np.nan)
    pred = np.arange(5, dtype=float)
    assert mae(allnan, pred) is None
    assert rmse(allnan, pred) is None
    assert smape(allnan, pred) is None
    assert r2_out_of_sample(allnan, pred) is None
    assert bias(allnan, pred).absolute is None
    assert coverage_95(allnan, pred - 1, pred + 1) is None


def test_a_clean_window_is_unchanged():
    y_true = np.array([10.0, 11.0, 12.0, 13.0])
    y_pred = np.array([10.5, 11.5, 12.5, 13.5])
    assert mae(y_true, y_pred) == 0.5
    assert rmse(y_true, y_pred) == 0.5
    assert bias(y_true, y_pred).absolute == 0.5


# ------------------------------------------------ NaN-safe MSE and paired skill
def test_mse_ignores_missing_actuals():
    import numpy as np
    from ingest.metrics import mse
    y = np.array([1.0, np.nan, 3.0])
    p = np.array([2.0, 5.0, 3.0])
    assert mse(y, p) == 0.5          # (1 + 0) / 2, the gap skipped
    assert mse(np.array([np.nan]), np.array([1.0])) is None


def test_paired_skill_uses_only_points_all_three_share():
    import numpy as np
    from ingest.metrics import paired_skill
    y = np.array([10.0, 10.0, np.nan, 10.0])
    model = np.array([11.0, 11.0, 0.0, np.nan])     # last point not forecast
    bench = np.array([12.0, 12.0, 12.0, 0.0])
    # Shared points are the first two: model MSE 1, benchmark MSE 4.
    assert paired_skill(y, model, bench) == 0.75


def test_skill_is_none_not_nan_when_the_benchmark_is_undefined():
    from ingest.metrics import skill_score
    assert skill_score(float("nan"), 4.0) is None
    assert skill_score(None, 4.0) is None
