"""The global (pooled) model: does it leak, and is it one model?

A pooled model has two ways to cheat that a per-series model does not,
and both are silent -- no error, no NaN, just a better score than it
earned. Most of this file is about those two. The last section is about
the cache that lets series share one fit, which adds a THIRD way to leak
and is tested as such.

These are written to fail on the obvious naive implementations: a flat
`shift()` over the concatenated panel, a row-count cut instead of a date
cut, and a cache key that forgets the cutoff.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ingest.global_model import (
    MIN_POOLED_ROWS, PooledFitCache, SeriesBlock, contributing, cutoff_for,
    fit_forecast_global, panel_feature_columns, pooled_training_matrix,
    rows_before, series_scale, target_prediction_row,
)


def _dates(n, start="2024-01-01"):
    return pd.Series(pd.date_range(start, periods=n, freq="D"))


def _block(key, n, base, start="2024-01-01"):
    """A series whose values are `base + index`, so any single value says
    which series and which row it came from."""
    return SeriesBlock(
        key=key, dates=_dates(n, start),
        target=pd.Series([float(base + i) for i in range(n)]),
        regressors=pd.DataFrame(index=pd.RangeIndex(n)), winsorize_idx=[])


def _no_winsorize(values, idx, n):
    return values


class Recorder:
    """A stand-in for the feature builder that records what each series
    was handed. The leakage claims are claims about these arguments, so
    this is the only way to assert them directly."""

    def __init__(self):
        self.calls = []

    def __call__(self, *, dates, target, regressors_df, train_row_count,
                 shift_amount, predict_step, force_features, **kwargs):
        self.calls.append({
            "dates": dates.reset_index(drop=True), "target": target.reset_index(drop=True),
            "train_row_count": train_row_count, "force_features": force_features,
        })
        n = len(target)
        X = pd.DataFrame({"f0": np.arange(n, dtype=float)})
        return X.iloc[:train_row_count], target.iloc[:train_row_count], X.iloc[:1], ["f0"], None


def _matrix(rec, blocks, cutoff, step=1, columns=("f0",)):
    """Build the pooled matrix with the column set fixed, so each series
    costs exactly one recorded call and the counts below mean something."""
    return pooled_training_matrix(rec, blocks, cutoff, step, list(columns),
                                  _no_winsorize, {})


# --------------------------------------------------------------- the cut

def test_no_series_contributes_a_row_dated_at_or_after_the_cutoff():
    """Series B is twice as long as A and runs past A's origin. Cut by
    row count -- or not at all -- and B's later rows land in the training
    matrix, so the model has seen A's future in B's handwriting."""
    a = _block("A", 40, base=1000)
    b = _block("B", 80, base=2000)
    rec = Recorder()
    cutoff = cutoff_for(a.dates, 30)

    _matrix(rec, [a, b], cutoff)

    assert len(rec.calls) == 2
    for call in rec.calls:
        assert call["dates"].max() < cutoff, (
            f"a pooled row is dated {call['dates'].max()}, at or after the cutoff {cutoff}")


def test_the_cut_is_by_date_not_by_row_count():
    """A series that STARTS later has fewer rows before the cutoff than
    the target does. The target trains on 40 rows; the late series starts
    31 days in, so only 9 of its rows predate the cutoff -- a row-count
    cut would take 40 and reach a month past where it may look."""
    a = _block("A", 60, base=1000, start="2024-01-01")
    late = _block("L", 60, base=3000, start="2024-02-01")
    rec = Recorder()
    cutoff = cutoff_for(a.dates, 40)
    assert rows_before(late, cutoff) == 9

    _matrix(rec, [a, late], cutoff)

    pooled = [c for c in rec.calls if c["dates"].min() == pd.Timestamp("2024-02-01")]
    assert not pooled, "a series with 9 legal rows was pooled anyway"
    assert len(rec.calls) == 1


def test_rows_before_counts_strictly_before_the_cutoff():
    b = _block("B", 10, base=0)
    assert rows_before(b, b.dates.iloc[0]) == 0
    assert rows_before(b, b.dates.iloc[5]) == 5
    assert rows_before(b, b.dates.iloc[-1] + pd.Timedelta(days=1)) == 10


# ------------------------------------------------- no cross-series bleed

def test_each_series_features_are_built_from_its_own_values_only():
    """The structural claim: no call to the feature builder ever sees two
    series' values in one array. That is what makes a flat `shift()`
    across the panel impossible -- there is no frame in which A's last row
    is adjacent to B's first."""
    blocks = [_block("A", 40, 1000), _block("B", 40, 2000), _block("C", 40, 3000)]
    rec = Recorder()
    _matrix(rec, blocks, cutoff_for(blocks[0].dates, 30))

    assert len(rec.calls) == 3
    for call in rec.calls:
        vals = call["target"].to_numpy(dtype=float)
        assert np.all(np.isfinite(vals))
        # Within one series the values span 39; between series the gap is
        # 1000. A call holding two series would blow this spread apart.
        assert (vals.max() - vals.min()) < (abs(vals).max() * 0.5), (
            "one call saw values spanning more than one series")


def test_a_series_too_short_before_the_cutoff_is_left_out():
    a = _block("A", 40, 1000)
    tiny = _block("T", 40, 2000, start="2024-02-05")
    cutoff = cutoff_for(a.dates, 30)
    assert rows_before(tiny, cutoff) < MIN_POOLED_ROWS

    rec = Recorder()
    _matrix(rec, [a, tiny], cutoff)
    assert len(rec.calls) == 1, "a series with almost no legal history was pooled anyway"


def test_the_filter_applies_to_the_forecast_target_too():
    """The matrix must not depend on who is being forecast, or it could
    not be shared between targets -- which is the whole point of the
    cache. A target with too little history contributes nothing and is
    forecast BY the panel instead."""
    a = _block("A", 40, 1000)
    tiny = _block("T", 40, 2000, start="2024-02-05")
    cutoff = cutoff_for(a.dates, 30)
    assert [b.key for b, _ in contributing([a, tiny], cutoff)] == ["A"]


# ------------------------------------------------------ per-series scale

def test_each_series_is_scaled_by_its_own_pre_cutoff_mean():
    a = _block("A", 40, 1000)
    b = _block("B", 40, 2000)
    cutoff = cutoff_for(a.dates, 30)
    rec = Recorder()
    _matrix(rec, [a, b], cutoff)

    expected_a = series_scale(a.target.iloc[:30])
    expected_b = series_scale(b.target.iloc[:rows_before(b, cutoff)])
    assert expected_a != pytest.approx(expected_b)
    assert float(rec.calls[0]["target"].iloc[0]) == pytest.approx(a.target.iloc[0] / expected_a)
    assert float(rec.calls[1]["target"].iloc[0]) == pytest.approx(b.target.iloc[0] / expected_b)


def test_scale_never_returns_zero_or_nan():
    assert series_scale(pd.Series([], dtype=float)) == 1.0
    assert series_scale(pd.Series([0.0, 0.0, 0.0])) == 1.0
    assert series_scale(pd.Series([float("nan")] * 3)) == 1.0
    assert series_scale(pd.Series([-4.0, 4.0])) == pytest.approx(4.0)


# ------------------------------------------- the end-to-end leakage proof

def _real_feature_kwargs():
    return dict(m=7, frequency_label="daily", country="US", subdiv=None,
                known_ahead_cols=[], family="tree", detrending_mode="off",
                trend_strength=0.0, trend_threshold=0.9, feature_budget=12,
                imputation_overrides=None)


def _seasonal_block(key, n, level, seed, start="2024-01-01"):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    y = level * (1.0 + 0.3 * np.sin(2 * np.pi * t / 7)) + rng.normal(0, level * 0.02, n)
    return SeriesBlock(key=key, dates=_dates(n, start), target=pd.Series(y),
                       regressors=pd.DataFrame(index=pd.RangeIndex(n)), winsorize_idx=[])


def _ragged_panel():
    """A deliberately UNBALANCED panel, which is what `clean` produces --
    each group is reindexed over its own span.

    B is aligned with A, which catches an implementation that does not cut
    the pool at all. C starts 20 days later, so its first 60 rows run 20
    days past A's origin -- which is what catches a row-count cut. A
    BALANCED panel cannot tell those two apart, because there the two cuts
    coincide; the row-count mutant survived until C was given a later
    start date.
    """
    return (_seasonal_block("A", 90, 100.0, seed=1),
            _seasonal_block("B", 90, 250.0, seed=2),
            _seasonal_block("C", 90, 40.0, seed=3, start="2024-01-21"))


def _poisoned(block, cutoff):
    bad = block.target.copy()
    bad[(block.dates >= cutoff).to_numpy()] = 1e9
    return SeriesBlock(block.key, block.dates, bad, block.regressors, block.winsorize_idx)


def _run(blocks, target="A", train_rows=60, h=5, cache=None):
    from ingest.modeling import ForecastResult, _build_ml_features, _make_ml_estimator, _oos_resid_std
    return fit_forecast_global(
        "RandomForest", list(blocks), target, train_rows, h, None,
        build_features=_build_ml_features, make_estimator=_make_ml_estimator,
        winsorize=_no_winsorize, resid_std=_oos_resid_std,
        forecast_result_cls=ForecastResult, feature_kwargs=_real_feature_kwargs(),
        with_intervals=False, cache=cache,
    )


def test_another_series_future_never_reaches_the_training_matrix():
    """The exact claim, tested exactly: poison every post-cutoff value of
    B and C and assert the pooled matrix is BIT-identical. A statement
    about inputs, so no estimator noise can mask it or fake it."""
    from ingest.modeling import _build_ml_features

    a, b, c = _ragged_panel()
    cutoff = cutoff_for(a.dates, 60)
    assert MIN_POOLED_ROWS <= rows_before(c, cutoff) < 60

    def pooled(blocks):
        cols = panel_feature_columns(_build_ml_features, blocks, cutoff, 1,
                                     _no_winsorize, _real_feature_kwargs(), 12)
        return pooled_training_matrix(_build_ml_features, blocks, cutoff, 1, cols,
                                      _no_winsorize, _real_feature_kwargs())

    X0, y0, _m0 = pooled([a, b, c])
    X1, y1, _m1 = pooled([a, _poisoned(b, cutoff), _poisoned(c, cutoff)])

    assert len(X0) > 0
    np.testing.assert_array_equal(
        X0.to_numpy(), X1.to_numpy(),
        err_msg="a post-cutoff value of another series reached the pooled training matrix")
    np.testing.assert_array_equal(y0.to_numpy(), y1.to_numpy())


def test_changing_another_series_future_cannot_change_the_forecast():
    """The same claim end to end, through the real fit.

    `assert_array_equal` would be wrong here, measurably:
    `RandomForestRegressor(n_jobs=-1)` is not bit-reproducible, because
    per-tree predictions accumulate in thread-completion order. Measured
    noise floor on identical inputs is ~1e-16 relative. The poison is 1e9
    against a series at level 100, so a real leak moves the forecast by
    orders of magnitude; rtol=1e-9 sits seven orders above the noise and
    seven below the smallest leak that could hide.
    """
    a, b, c = _ragged_panel()
    cutoff = cutoff_for(a.dates, 60)
    clean = _run([a, b, c])
    dirty = _run([a, _poisoned(b, cutoff), _poisoned(c, cutoff)])

    assert np.all(np.isfinite(clean.mean))
    np.testing.assert_allclose(
        clean.mean, dirty.mean, rtol=1e-9,
        err_msg="another series' post-cutoff values changed the forecast — the pool leaked")


def test_the_target_series_own_future_is_not_used_either():
    """The ordinary single-series leakage rule still has to hold."""
    a, b, _c = _ragged_panel()
    clean = _run([a, b])
    bad = a.target.copy()
    bad.iloc[60 + 5:] = 1e9
    dirty = _run([SeriesBlock("A", a.dates, bad, a.regressors, a.winsorize_idx), b])
    np.testing.assert_allclose(
        clean.mean, dirty.mean, rtol=1e-9,
        err_msg="the target series' own far future changed its forecast")


def test_a_pooled_fit_actually_pools():
    """Guard against the whole thing silently degenerating into a local
    model -- which would pass every leakage test above perfectly."""
    fc = _run(_ragged_panel(), h=3)
    assert fc.info["pooled_series"] == 3, f"only {fc.info['pooled_series']} series reached the fit"
    assert fc.info["pooled_rows"] > 60, (
        f"{fc.info['pooled_rows']} pooled rows is no more than one series' worth")
    assert np.all(np.isfinite(fc.mean))


# ------------------------------------------------------------- the cache

def test_series_sharing_an_origin_share_one_fitted_model():
    """The point of the cache. A panel ragged only at the START has every
    series on the same origins, because folds are counted backwards from
    the end -- so one model should serve them all."""
    a = _seasonal_block("A", 90, 100.0, 1)
    b = _seasonal_block("B", 90, 250.0, 2)
    c = _seasonal_block("C", 70, 40.0, 3, start="2024-01-21")   # later start, same end
    assert a.dates.iloc[-1] == c.dates.iloc[-1]

    cache = PooledFitCache()
    first = _run([a, b, c], target="A", h=2, cache=cache)
    misses_after_first = cache.misses
    second = _run([a, b, c], target="B", h=2, cache=cache)

    assert misses_after_first == 2, f"expected one fit per horizon step, got {misses_after_first}"
    assert cache.misses == misses_after_first, "the second series refitted instead of sharing"
    assert cache.hits == 2

    # Literally the same estimator object, not merely an equal one.
    for s1, s2 in zip(first.fitted["steps"], second.fitted["steps"]):
        assert s1["estimator"] is s2["estimator"], "the two series hold different fitted models"
    # ...and still different forecasts, because the prediction rows differ.
    assert not np.allclose(first.mean, second.mean)


def test_the_cache_is_keyed_on_the_cutoff():
    """The cache's own leakage test.

    Two origins in the same panel must not share a fit: the later one was
    trained on rows the earlier one may not see. A key that omitted the
    cutoff would hand a model trained up to March to an origin sitting in
    January, which is the largest leak this codebase could have.
    """
    blocks = list(_ragged_panel())
    cache = PooledFitCache()
    early = _run(blocks, target="A", train_rows=50, h=2, cache=cache)
    late = _run(blocks, target="A", train_rows=70, h=2, cache=cache)

    assert cache.hits == 0, "two different origins shared a fitted model"
    assert cache.misses == 4, f"expected 4 distinct fits, got {cache.misses}"
    for s_early, s_late in zip(early.fitted["steps"], late.fitted["steps"]):
        assert s_early["estimator"] is not s_late["estimator"], (
            "an origin reused a model trained up to a later cutoff")


def test_a_cache_hit_gives_the_same_answer_as_a_cold_fit():
    """Sharing must not change the numbers. If it does, the fits were
    never really interchangeable and the cache is a silent approximation
    rather than an optimisation."""
    blocks = list(_ragged_panel())
    cold = _run(blocks, target="B", h=3, cache=PooledFitCache())

    warm_cache = PooledFitCache()
    _run(blocks, target="A", h=3, cache=warm_cache)      # fills the cache
    warm = _run(blocks, target="B", h=3, cache=warm_cache)
    assert warm_cache.hits == 3

    np.testing.assert_allclose(
        cold.mean, warm.mean, rtol=1e-9,
        err_msg="a shared fit forecast differently from a fit of its own")


@pytest.mark.parametrize("estimator", ["XGBoost", "LightGBM", "CatBoost"])
def test_every_offered_booster_can_be_pooled(estimator):
    """The gate offers three, so all three have to actually fit."""
    from ingest.modeling import ForecastResult, _build_ml_features, _make_ml_estimator, _oos_resid_std
    fc = fit_forecast_global(
        estimator, list(_ragged_panel()), "A", 60, 3, None,
        build_features=_build_ml_features, make_estimator=_make_ml_estimator,
        winsorize=_no_winsorize, resid_std=_oos_resid_std,
        forecast_result_cls=ForecastResult, feature_kwargs=_real_feature_kwargs(),
        with_intervals=False)
    assert np.all(np.isfinite(fc.mean))
    assert fc.info["estimator"] == estimator
    assert fc.info["pooled_series"] == 3


def test_two_boosters_never_share_a_cached_fit():
    """The newest way the cache could be silently wrong.

    The three boosters are offered side by side at the same cutoff, so a
    key without the estimator would serve a LightGBM request whatever was
    fitted first -- and the row would report a LightGBM score for an
    XGBoost model.
    """
    from ingest.modeling import ForecastResult, _build_ml_features, _make_ml_estimator, _oos_resid_std
    blocks = list(_ragged_panel())
    cache = PooledFitCache()

    def run(estimator):
        return fit_forecast_global(
            estimator, blocks, "A", 60, 2, None,
            build_features=_build_ml_features, make_estimator=_make_ml_estimator,
            winsorize=_no_winsorize, resid_std=_oos_resid_std,
            forecast_result_cls=ForecastResult, feature_kwargs=_real_feature_kwargs(),
            with_intervals=False, cache=cache)

    xgb = run("XGBoost")
    lgbm = run("LightGBM")
    assert cache.hits == 0, "one booster was served another booster's fitted model"
    for a, b in zip(xgb.fitted["steps"], lgbm.fitted["steps"]):
        assert type(a["estimator"]).__name__ != type(b["estimator"]).__name__
    assert not np.allclose(xgb.mean, lgbm.mean)


def test_different_hyperparameters_do_not_share_a_fit():
    from ingest.modeling import ForecastResult, _build_ml_features, _make_ml_estimator, _oos_resid_std
    blocks = list(_ragged_panel())
    cache = PooledFitCache()

    def run(params):
        return fit_forecast_global(
            "RandomForest", blocks, "A", 60, 2, params,
            build_features=_build_ml_features, make_estimator=_make_ml_estimator,
            winsorize=_no_winsorize, resid_std=_oos_resid_std,
            forecast_result_cls=ForecastResult, feature_kwargs=_real_feature_kwargs(),
            with_intervals=False, cache=cache)

    run(None)
    run({"max_depth": 2})
    assert cache.hits == 0, "a tuned draw reused the base configuration's model"


def test_the_panel_feature_set_does_not_depend_on_the_target():
    """Columns chosen by panel agreement, not by whichever series happens
    to be asking -- otherwise no two fits could ever be the same model."""
    from ingest.modeling import _build_ml_features
    blocks = list(_ragged_panel())
    cutoff = cutoff_for(blocks[0].dates, 60)
    cols = panel_feature_columns(_build_ml_features, blocks, cutoff, 1,
                                 _no_winsorize, _real_feature_kwargs(), 12)
    assert cols and len(cols) <= 12
    assert cols == panel_feature_columns(_build_ml_features, list(reversed(blocks)), cutoff, 1,
                                         _no_winsorize, _real_feature_kwargs(), 12), (
        "the panel's feature set changed when the series were listed in another order")
