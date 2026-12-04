"""Step 30 — the metric set. MASE is the only ranking metric; MAPE and R^2
are reporting-only, by explicit spec rule (both have real, well-documented
ways to mislead when used to rank). Every formula here is the spec's own.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Under this many scored points, coverage_95 and the variance-ratio scores
# (R2 out-of-sample, skill) stop being estimates and are suppressed rather
# than printed. Coverage is a proportion: at 8 points it can only land on
# nine values, so "0.875" is one point either way, not a calibration.
# MASE/MAE/RMSE stay -- means of absolute errors are noisy at small n but
# well defined, and they are what the ranking reads.
LOW_EVIDENCE_POINTS = 30


def in_sample_mae_naive(train: np.ndarray, m: int) -> float:
    """MAE of the seasonal-naive one-step "forecast" on the TRAINING
    data -- MASE's denominator. Falls back to m=1 (first differences) if
    the series is shorter than one seasonal cycle, matching the standard
    MASE definition for a non-seasonal fallback."""
    train = np.asarray(train, dtype=float)
    m = m if m >= 1 and len(train) > m else 1
    if len(train) <= m:
        return float("nan")
    diffs = np.abs(train[m:] - train[:-m])
    # A single NaN in the window used to make the whole mean NaN, which
    # made mase() return None for EVERY model in that fold -- the fold
    # then vanished from the aggregate with nothing saying so. Skip the
    # pairs that span a gap instead; positions are preserved either way,
    # so the surviving pairs are still true m-apart comparisons.
    if not np.isfinite(diffs).any():
        return float("nan")
    return float(np.nanmean(diffs))


def _paired(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    """Align two series and drop any point where either side is missing.

    A validation window on a real calendar grid can contain gaps. A file
    with 50 missing days out of 1461 puts a handful of NaN into whichever
    windows they land in, and a plain `np.mean` then returns NaN for the
    WHOLE metric. On one real run, **four** missing actuals inside a
    220-point window made every metric of every model undefined -- 494
    non-finite numbers in a single response, every row unscored, and the
    comparison that the whole of step 30 exists to produce simply gone.

    `in_sample_mae_naive` was already fixed for exactly this, but only for
    MASE's denominator; the forecast-window metrics were not. Dropping the
    unusable pairs keeps every metric a true mean over the points that
    actually exist, which is what the screen already means by a score.
    """
    a = np.asarray(y_true, dtype=float)
    b = np.asarray(y_pred, dtype=float)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    keep = np.isfinite(a) & np.isfinite(b)
    return a[keep], b[keep]


def mase(y_true: np.ndarray, y_pred: np.ndarray, mae_naive_in_sample: float) -> float | None:
    y_true, y_pred = _paired(y_true, y_pred)
    if not len(y_true) or not np.isfinite(mae_naive_in_sample) or mae_naive_in_sample == 0:
        return None
    mae = float(np.mean(np.abs(y_true - y_pred)))
    return round(mae / mae_naive_in_sample, 4)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    y_true, y_pred = _paired(y_true, y_pred)
    if not len(y_true):
        return None
    return round(float(np.mean(np.abs(y_true - y_pred))), 4)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    y_true, y_pred = _paired(y_true, y_pred)
    if not len(y_true):
        return None
    return round(float(np.sqrt(np.mean((y_true - y_pred) ** 2))), 4)


@dataclass
class MapeResult:
    value: float | None
    excluded_count: int
    total_count: int


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> MapeResult:
    """Undefined at y=0 -- those points are excluded, and the exclusion
    count travels with the number so "MAPE on 60% of the window" is never
    silently presented as a full-window MAPE."""
    total = len(np.asarray(y_true, dtype=float))
    y_true, y_pred = _paired(y_true, y_pred)
    mask = y_true != 0
    excluded = int((~mask).sum())
    if not mask.any():
        return MapeResult(None, excluded, total)
    value = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
    return MapeResult(round(value, 3), excluded, total)


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    y_true, y_pred = _paired(y_true, y_pred)
    denom = np.abs(y_true) + np.abs(y_pred)
    mask = denom != 0
    if not mask.any():
        return None
    value = float(np.mean(2 * np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100)
    return round(value, 3)


def r2_out_of_sample(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    """Form 1: against the test-period's own mean -- "better than
    predicting the period average?" Retrospective (the mean isn't
    knowable at forecast time); descriptive, never a ranking metric."""
    y_true, y_pred = _paired(y_true, y_pred)
    if not len(y_true):
        return None
    sse = float(np.sum((y_true - y_pred) ** 2))
    sst = float(np.sum((y_true - y_true.mean()) ** 2))
    if sst == 0:
        return None
    return round(1 - sse / sst, 4)


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    """Mean squared error over the points where both sides exist.

    The one squared-error figure that was still a plain `np.mean`: a single
    missing actual in a test window made it NaN, the skill score built on
    it NaN with it, and every TEST SKILL cell read "no benchmark" on a run
    whose benchmark had scored perfectly well on every other metric."""
    y_true, y_pred = _paired(y_true, y_pred)
    if not len(y_true):
        return None
    return float(np.mean((y_true - y_pred) ** 2))


def paired_skill(y_true, y_model, y_bench) -> float | None:
    """Skill against the benchmark, over exactly the points where the
    actual, the model's forecast AND the benchmark's forecast all exist.

    Two MSEs over two different sets of points are not a ratio of anything:
    a model strided over half a window, or a benchmark whose seasonal lag
    lands on a gap, would otherwise be compared on days the other side
    never forecast."""
    a = np.asarray(y_true, dtype=float)
    b = np.asarray(y_model, dtype=float)
    c = np.asarray(y_bench, dtype=float)
    n = min(len(a), len(b), len(c))
    a, b, c = a[:n], b[:n], c[:n]
    keep = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
    if not keep.any():
        return None
    return skill_score(float(np.mean((a[keep] - b[keep]) ** 2)),
                       float(np.mean((a[keep] - c[keep]) ** 2)))


def skill_score(mse_model: float, mse_naive: float) -> float | None:
    """Form 2: skill against the seasonal-naive benchmark on the same
    window. The one to show when someone asks "how good is this model" --
    can be negative, which is informative, not an error."""
    if mse_model is None or mse_naive is None:
        return None
    if not np.isfinite(mse_naive) or mse_naive == 0 or not np.isfinite(mse_model):
        return None
    return round(1 - mse_model / mse_naive, 4)


@dataclass
class BiasResult:
    absolute: float | None  # mean(yhat - y), in the target's own units
    relative_pct: float | None  # mean(yhat - y) / mean(y), as a percent


def bias(y_true: np.ndarray, y_pred: np.ndarray) -> BiasResult:
    y_true, y_pred = _paired(y_true, y_pred)
    if not len(y_true):
        return BiasResult(None, None)
    abs_bias = float(np.mean(y_pred - y_true))
    mean_y = float(y_true.mean())
    rel = round(100 * abs_bias / mean_y, 3) if mean_y != 0 else None
    return BiasResult(round(abs_bias, 4), rel)


def coverage_95(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float | None:
    y_true = np.asarray(y_true, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    n = min(len(y_true), len(lower), len(upper))
    y_true, lower, upper = y_true[:n], lower[:n], upper[:n]
    keep = np.isfinite(y_true) & np.isfinite(lower) & np.isfinite(upper)
    y_true, lower, upper = y_true[keep], lower[keep], upper[keep]
    if len(y_true) == 0:
        return None
    inside = (y_true >= lower) & (y_true <= upper)
    return round(float(inside.mean()), 4)


@dataclass
class FoldMetrics:
    fold_index: int
    mase: float | None
    mae: float
    rmse: float
    mape: MapeResult
    smape: float | None
    r2_oos: float | None
    skill: float | None
    bias: BiasResult
    coverage_95: float | None
    n_points: int  # observations this fold's score rests on
    beats_benchmark: bool  # this fold's MASE < the benchmark's MASE on the same fold
    by_horizon_mase: list[float | None] = field(default_factory=list)
    by_horizon_mae: list[float] = field(default_factory=list)


def evaluate_fold(
    y_true: np.ndarray, y_pred: np.ndarray, lower: np.ndarray | None, upper: np.ndarray | None,
    mae_naive_in_sample: float, mse_naive_this_fold: float, benchmark_mase_this_fold: float | None,
    fold_index: int, y_bench: np.ndarray | None = None,
) -> FoldMetrics:
    """`y_bench`, when given, is the benchmark's forecast at the same
    points; skill is then measured over the points all three share, and
    `mse_naive_this_fold` is ignored."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    m = mase(y_true, y_pred, mae_naive_in_sample)
    mse_model = mse(y_true, y_pred)
    by_h_mase, by_h_mae = [], []
    for i in range(len(y_true)):
        by_h_mae.append(mae(y_true[i:i + 1], y_pred[i:i + 1]))
        by_h_mase.append(mase(y_true[i:i + 1], y_pred[i:i + 1], mae_naive_in_sample))
    cov = coverage_95(y_true, lower, upper) if lower is not None and upper is not None else None
    r2 = r2_out_of_sample(y_true, y_pred)
    sk = (paired_skill(y_true, y_pred, y_bench) if y_bench is not None
          else skill_score(mse_model, mse_naive_this_fold))
    beats = bool(m is not None and benchmark_mase_this_fold is not None and m < benchmark_mase_this_fold)

    # Coverage and the variance-ratio scores are suppressed, not merely
    # noisy, when the window is short. Coverage is a proportion: on 8
    # points it can only land on nine values, so "0.875" is one point
    # either way and not a calibration. R2 and skill divide by the spread
    # of a handful of numbers, which is where they go unbounded. Printing
    # them anyway would be the thing the evaluation floor exists to stop,
    # arriving through the door the lower cadence floors opened.
    #
    # MASE/MAE/RMSE stay: means of absolute errors are noisy at small n
    # but well defined, and they are what the ranking uses.
    n_points = int(len(y_true))
    if n_points < LOW_EVIDENCE_POINTS:
        cov, r2, sk = None, None, None

    return FoldMetrics(
        fold_index=fold_index, mase=m, mae=mae(y_true, y_pred), rmse=rmse(y_true, y_pred),
        mape=mape(y_true, y_pred), smape=smape(y_true, y_pred), r2_oos=r2,
        skill=sk, bias=bias(y_true, y_pred), coverage_95=cov, n_points=n_points,
        beats_benchmark=beats, by_horizon_mase=by_h_mase, by_horizon_mae=by_h_mae,
    )


@dataclass
class AggregateMetrics:
    mase: float | None
    mae: float
    rmse: float
    mape: MapeResult
    smape: float | None
    skill: float | None
    bias_pct: float | None
    coverage_95: float | None
    fold_wins: int
    fold_total: int
    points_per_fold: int  # smallest fold's scored-point count
    by_horizon_mase: list[float | None]


def aggregate_fold_metrics(fold_results: list[FoldMetrics]) -> AggregateMetrics:
    """Mean across folds for every metric except fold_wins (a count) --
    matches the spec's "results table" columns directly, not a weighted
    or otherwise reinterpreted average."""
    def _mean(vals):
        vals = [v for v in vals if v is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    n_h = max((len(f.by_horizon_mase) for f in fold_results), default=0)
    by_horizon = []
    for i in range(n_h):
        vals = [f.by_horizon_mase[i] for f in fold_results if i < len(f.by_horizon_mase) and f.by_horizon_mase[i] is not None]
        by_horizon.append(round(float(np.mean(vals)), 4) if vals else None)

    return AggregateMetrics(
        mase=_mean([f.mase for f in fold_results]),
        mae=_mean([f.mae for f in fold_results]) or 0.0,
        rmse=_mean([f.rmse for f in fold_results]) or 0.0,
        mape=MapeResult(
            _mean([f.mape.value for f in fold_results]),
            sum(f.mape.excluded_count for f in fold_results),
            sum(f.mape.total_count for f in fold_results),
        ),
        smape=_mean([f.smape for f in fold_results]),
        skill=_mean([f.skill for f in fold_results]),
        bias_pct=_mean([f.bias.relative_pct for f in fold_results]),
        coverage_95=_mean([f.coverage_95 for f in fold_results]),
        fold_wins=sum(1 for f in fold_results if f.beats_benchmark),
        fold_total=len(fold_results),
        points_per_fold=min((f.n_points for f in fold_results), default=0),
        by_horizon_mase=by_horizon,
    )
