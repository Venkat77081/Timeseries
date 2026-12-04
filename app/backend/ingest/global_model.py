"""The global (pooled) model: one estimator trained across every series.

Why this exists
---------------
The rest of Phase G fits a LOCAL model per series -- its own ETS, its own
XGBoost, its own folds. That is the right default and it is what a panel
of genuinely unrelated series needs. But when twenty SKUs share a shape,
a model that sees all twenty has twenty times the rows to learn that
shape from, and the short series borrow strength from the long ones. This
is what M5-style competitions are won with, and it is the one structural
thing the local-only pipeline could not express.

The design decision that matters
--------------------------------
This is NOT a parallel pipeline. It is a fitter with the same signature
shape as every other fitter, called from the same dispatcher, inside the
same `_rolling_origin_forecast` walk. That is deliberate and it is the
whole reason the comparison is trustworthy:

  - identical folds, identical origins, identical validation rows;
  - MASE scaled by the same per-series naive denominator, against the
    same seasonal-naive benchmark;
  - the same promotion gate, the same test window, the same refit.

A separate "global pipeline" with its own folds would produce a number
that LOOKS comparable to the local table's and is not. The project's own
rule -- only under identical fold boundaries is MASE(A) vs MASE(B) a
valid comparison -- applies across model classes too, not only within a
table.

The two leakage hazards, and what is done about them
----------------------------------------------------
1.  CROSS-SERIES LAG BLEED. A panel is usually held as one long frame,
    and a flat `df["y"].shift(1)` on it reads the tail of series A into
    the head of series B. The bug is silent: no error, no NaN, just a
    model quietly trained on a feature that does not exist at predict
    time. Rather than guard against it, this module makes it structurally
    impossible -- every series' features are built from that series' own
    arrays, by the same `build_features` the local path uses, and the
    matrices are concatenated only AFTER they are complete. There is no
    point in this file where a shift crosses a series boundary, because
    there is no point where two series are in the same frame before
    their features exist.

2.  CROSS-SERIES TIME TRAVEL. Pooling series B's rows to predict series
    A is only honest if none of B's pooled rows are dated at or after
    A's forecast origin. Otherwise the model has seen A's future -- in
    B's handwriting. Every series is therefore cut by DATE at the target
    series' origin, not by row count. On a ragged panel (series starting
    or ending at different dates, which `clean` produces because each
    group is reindexed over its own span) the row counts differ while
    the dates do not, so the date cut is the only one that is correct.

Per-series scaling
------------------
Series on different scales cannot share one estimator usefully: a SKU
selling 10,000 units dominates the loss and one selling 12 is noise.
Each series is divided by the mean absolute value of its OWN training
rows before features are built -- so the lags and rolling statistics are
already on the shared scale -- and the prediction is multiplied back. The
scale comes from rows before the cutoff only, like every other fitted
quantity here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# A series contributes to the pool only if it has at least this many rows
# before the cutoff. Below it the rows are mostly structural-lag NaN and
# the series adds noise and a scale factor estimated from almost nothing.
MIN_POOLED_ROWS = 12

# The identity columns appended to every pooled row. `series_code` lets a
# tree split one series away from the others; `series_scale` tells it how
# big that series was before scaling, which is the information scaling
# deliberately removed.
IDENTITY_COLS = ["series_code", "series_scale"]


@dataclass
class SeriesBlock:
    """One series' pre-test history, as the pooled fit needs it.

    `winsorize_idx` is carried rather than applied, because the clip
    bounds have to be refit from whatever window this particular origin
    cuts -- exactly as the local path refits them per fold.
    """
    key: str
    dates: pd.Series
    target: pd.Series
    regressors: pd.DataFrame
    winsorize_idx: list[int]


def rows_before(block: SeriesBlock, cutoff: pd.Timestamp) -> int:
    """How many of this series' rows are dated strictly before `cutoff`.

    Strictly before, and by date. The target series' own origin row is
    the last row it trained on, so another series' row sharing that
    timestamp is contemporaneous, not future -- but it is also not
    something the forecaster is guaranteed to have had in hand, and the
    conservative cut is the one that cannot be wrong in the direction
    that flatters the new model.
    """
    if not len(block.dates):
        return 0
    return int((block.dates < cutoff).sum())


def series_scale(values: pd.Series) -> float:
    """The divisor that puts this series on the shared scale.

    Mean absolute value, not standard deviation: the point is to equalise
    MAGNITUDE across series, and a flat series with a large level has a
    tiny std and would be blown up enormously. Falls back to 1.0 for an
    empty or all-zero window, which leaves the series untouched rather
    than producing inf.
    """
    arr = values.to_numpy(dtype=float)
    arr = arr[np.isfinite(arr)]
    if not arr.size:
        return 1.0
    scale = float(np.mean(np.abs(arr)))
    if not np.isfinite(scale) or scale <= 0:
        return 1.0
    return scale


def cutoff_for(dates: pd.Series, train_row_count: int) -> pd.Timestamp:
    """The first timestamp this origin is NOT allowed to have seen.

    Everything pooled must be dated strictly before it. Taking the first
    non-training date rather than the last training date keeps the rule
    expressible as a single `<`, which is the form the tests assert on.
    """
    if train_row_count < len(dates):
        return dates.iloc[train_row_count]
    # The origin is the end of the series: nothing is excluded, so the
    # cutoff sits just past the last timestamp.
    return dates.iloc[-1] + pd.Timedelta(nanoseconds=1)


def _identity_frame(n: int, code: int, scale: float, index) -> pd.DataFrame:
    return pd.DataFrame(
        {"series_code": np.full(n, code, dtype=float),
         "series_scale": np.full(n, float(scale), dtype=float)},
        index=index,
    )


def series_codes(blocks: list[SeriesBlock]) -> dict[str, int]:
    """Stable integer per series, from sorted keys.

    Deliberately independent of which series is being forecast. The whole
    point of the cache below is that the pooled training matrix is the
    same object whoever asks for it, and a code that depended on the
    target would make two otherwise-identical fits differ.
    """
    return {b.key: i for i, b in enumerate(sorted(blocks, key=lambda b: b.key))}


def contributing(blocks: list[SeriesBlock], cutoff: pd.Timestamp) -> list[tuple[SeriesBlock, int]]:
    """The series with enough legal history to train on at this cutoff,
    with how many rows each contributes.

    The filter is applied to EVERY series alike, including the one being
    forecast. That is a change from the first version, which always
    included the target: a matrix that depends on who the target is
    cannot be shared between targets, and sharing it is the point. It
    also reads better than the old rule -- a brand-new series with five
    rows now gets forecast BY the panel instead of contributing five rows
    of noise to it.
    """
    out = []
    for b in blocks:
        n = rows_before(b, cutoff)
        if n >= MIN_POOLED_ROWS:
            out.append((b, n))
    return out


def panel_feature_columns(build_features, blocks, cutoff, step, winsorize,
                          feature_kwargs, budget) -> list[str]:
    """One feature set for the whole panel at this cutoff and step.

    Selected on the LONGEST contributing series, and used for all of
    them. Three reasons, in order of importance:

    1.  It must not depend on which series is being forecast, or no two
        fits could ever be the same model and the cache below would be
        pointless.
    2.  Selection is the expensive half of a feature build -- prune, VIF,
        then a scored ranking. The first version of this ran it on EVERY
        series at every cutoff, and since the walker visits a new cutoff
        at every origin, that multiplied the costliest operation in the
        pipeline by the number of series: a measured 3.4s per pooled step
        became 397.5s. Running it once per cutoff restores the old cost.
    3.  The longest series is the one with the most evidence to select
        on, and "longest, ties broken by key" is deterministic -- so the
        same panel always yields the same columns regardless of row order.

    The honest cost of this choice: the feature set reflects one series'
    structure rather than the panel's consensus. That is a real
    simplification, and the alternative measured two orders of magnitude
    slower for a set that differed very little.
    """
    rows = contributing(blocks, cutoff)
    if not rows:
        return []
    block, n = max(rows, key=lambda bn: (bn[1], bn[0].key))
    clipped = winsorize(block.target, block.winsorize_idx, n)
    values = clipped / series_scale(clipped.iloc[:n])
    _X, _y, _P, selected, _tf = build_features(
        dates=block.dates.iloc[:n].reset_index(drop=True),
        target=values.iloc[:n].reset_index(drop=True),
        regressors_df=block.regressors.iloc[:n].reset_index(drop=True),
        train_row_count=n, shift_amount=step, predict_step=step,
        force_features=None, **feature_kwargs,
    )
    return list(selected or [])[:max(1, int(budget))]


def pooled_training_matrix(build_features, blocks, cutoff, step, columns,
                           winsorize, feature_kwargs):
    """Every contributing series, sliced at the cutoff and stacked.

    No prediction row and no reference to a target series: this matrix is
    a function of (panel, cutoff, step, columns) alone, which is exactly
    what makes it cacheable across the series that share an origin.

    Returns (X, y, meta) where meta maps each series key to the
    (scale, transformers) it was built with -- the target's entry is what
    its prediction row has to be built with later, or the row would be
    transformed differently from the rows the model learned on.
    """
    codes = series_codes(blocks)
    frames, targets = [], []
    meta: dict[str, tuple[float, object]] = {}
    for block, n in contributing(blocks, cutoff):
        clipped = winsorize(block.target, block.winsorize_idx, n)
        scale = series_scale(clipped.iloc[:n])
        values = clipped / scale
        # Sliced to `n` BEFORE the call, not merely declared as the train
        # count: a row after the cutoff must not reach feature generation
        # at all, or a rolling window could read it even though it is not
        # a training row.
        X, y, _P, _sel, tf = build_features(
            dates=block.dates.iloc[:n].reset_index(drop=True),
            target=values.iloc[:n].reset_index(drop=True),
            regressors_df=block.regressors.iloc[:n].reset_index(drop=True),
            train_row_count=n, shift_amount=step, predict_step=step,
            force_features=list(columns), **feature_kwargs,
        )
        meta[block.key] = (scale, tf)
        if X.empty:
            continue
        frames.append(pd.concat(
            [X.reset_index(drop=True),
             _identity_frame(len(X), codes[block.key], scale, pd.RangeIndex(len(X)))], axis=1))
        targets.append(y.reset_index(drop=True))

    if not frames:
        return pd.DataFrame(), pd.Series(dtype=float), meta
    X = pd.concat(frames, ignore_index=True)
    y = pd.concat(targets, ignore_index=True)
    # A row whose label is unknown cannot be learned from. Dropped rather
    # than filled, exactly as the local ML path drops them.
    keep = y.notna().to_numpy()
    return X[keep].reset_index(drop=True), y[keep].reset_index(drop=True), meta


def target_prediction_row(build_features, block, train_row_count, step, columns,
                          scale, transformers, winsorize, feature_kwargs):
    """The one row being forecast, on the scale and transformers the
    pooled model was trained with.

    Built from the series' FULL array rather than the cutoff slice,
    because the row being predicted is by definition after the origin.
    That is not a leak: its features reach back over observed history
    only, and `transformers` are the frozen ones from the training build,
    so nothing here re-fits on anything.
    """
    clipped = winsorize(block.target, block.winsorize_idx, train_row_count)
    values = clipped / scale
    _X, _y, X_pred, _sel, _tf = build_features(
        dates=block.dates, target=values, regressors_df=block.regressors,
        train_row_count=train_row_count, shift_amount=step, predict_step=step,
        force_features=list(columns), transformers=transformers, **feature_kwargs,
    )
    return X_pred


# The pooled model is a TREE model and only a tree model. The linear
# family fits a per-series z-score scaler inside the feature builder, so
# pooling its matrices would stack columns standardised against different
# means -- each series' column would mean something different in the same
# position. Trees also need no such scaler, which is why global models in
# practice are gradient-boosted trees.
GLOBAL_FAMILY = "tree"
GLOBAL_MODEL = "Global pooled"


class PooledFitCache:
    """One fitted pooled model per (cutoff, step, params, intervals).

    Why a cache at all: the pooled fit is a function of the panel and the
    CUTOFF DATE, not of which series is being forecast. Folds are counted
    backwards from the end of each series, so two series that report up
    to the same date have the same origins -- and a panel that is ragged
    only at the START (new SKUs, new stores: the common shape) has every
    series on the same origins. Without this, that panel was fitting the
    same model once per series.

    **The key must carry the cutoff, and that is a correctness
    requirement, not a performance one.** A key that omitted it would
    hand a model trained up to March to an origin sitting in January --
    the largest leak this codebase could have. `test_the_cache_is_keyed_
    on_the_cutoff` exists for exactly that, and the mutation that drops
    the cutoff from the key is one the tests must fail on.

    `params` and `with_intervals` are in the key because they change what
    is fitted and what is measured; a tuned draw is not the same model as
    the base one, and an entry fitted without the residual CV has no
    interval to hand out.

    Lifetime is one job. The cache is created by the runner and passed
    down, so nothing can change underneath it mid-run and there is no
    invalidation rule to get wrong.
    """

    def __init__(self):
        self.fits: dict[tuple, tuple] = {}
        self.columns: dict[tuple, list[str]] = {}
        # The panel itself, assembled once per run. It lives here because
        # it has exactly the same lifetime as the fits and exactly the
        # same reason to exist: without it, extracting every series'
        # arrays happened once per series, which is N times more work
        # than the data requires.
        self.blocks = None
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _params_key(params: dict | None) -> tuple:
        return tuple(sorted((str(k), repr(v)) for k, v in (params or {}).items()))

    def columns_for(self, cutoff, step, builder):
        key = (str(cutoff), int(step))
        if key not in self.columns:
            self.columns[key] = builder()
        return self.columns[key]

    def fit_for(self, cutoff, step, estimator, params, with_intervals, builder):
        # `estimator` is in the key for the same reason the cutoff is: a
        # LightGBM request served an XGBoost model fitted at the same
        # cutoff would be silently wrong, and the two are now offered side
        # by side as separate rows.
        key = (str(cutoff), int(step), str(estimator),
               self._params_key(params), bool(with_intervals))
        if key in self.fits:
            self.hits += 1
            return self.fits[key]
        self.misses += 1
        self.fits[key] = builder()
        return self.fits[key]


def fit_forecast_global(
    estimator_name: str, blocks: list[SeriesBlock], target_key: str,
    train_row_count: int, h: int, params: dict | None,
    build_features, make_estimator, winsorize, resid_std, forecast_result_cls,
    feature_kwargs: dict, with_intervals: bool = True, cache: PooledFitCache | None = None,
):
    """One pooled fit per horizon step, forecasting `target_key`.

    Direct strategy, matching the local ML path: step i is predicted by a
    model trained on lag>=i features, never one model reused across all
    steps. A model trained on lag>=1 cannot legitimately predict step 5,
    because the lag-1 value it needs does not exist yet at that point.

    The fit is shared through `cache` with every other series whose
    forecast origin falls on the same DATE. On a panel that is ragged
    only at the start, that is every series, and the pooled model really
    is one model. Where end dates differ the origins differ, the keys
    differ, and each gets its own fit -- which is the correct answer
    there, not a fallback: forcing one cutoff on a ragged-ended panel
    means either training past an earlier series' origin (a leak) or
    discarding real history for every series still reporting.
    """
    target_block = next((b for b in blocks if b.key == target_key), None)
    if target_block is None:
        raise ValueError(f"target series {target_key!r} is not in the panel")
    cache = cache if cache is not None else PooledFitCache()
    cutoff = cutoff_for(target_block.dates, train_row_count)
    codes = series_codes(blocks)
    budget = feature_kwargs.get("feature_budget", 20)

    means: list[float] = []
    stds: list[float] = []
    per_step: list[dict] = []
    pooled_rows = 0
    pooled_series = 0
    target_scale = 1.0

    for step in range(1, h + 1):
        columns = cache.columns_for(
            cutoff, step,
            lambda: panel_feature_columns(build_features, blocks, cutoff, step,
                                          winsorize, feature_kwargs, budget))

        def _fit():
            X, y, meta = pooled_training_matrix(
                build_features, blocks, cutoff, step, columns, winsorize, feature_kwargs)
            if X.empty:
                return None, None, 0.0, meta, X, y
            model = make_estimator(estimator_name, params)
            model.fit(X.to_numpy(), y.to_numpy())
            std = resid_std(estimator_name, X, y, params) if with_intervals else 0.0
            return model, list(X.columns), float(std), meta, X, y

        model, fit_columns, std, meta, X, y = cache.fit_for(
            cutoff, step, estimator_name, params, with_intervals, _fit)

        scale, transformers = meta.get(target_key, (1.0, None))
        target_scale = scale
        if model is None:
            fallback = float(y.mean()) * scale if len(y) else 0.0
            means.append(fallback)
            stds.append(float(y.std()) * scale if len(y) > 1 else 0.0)
            per_step.append({"step": step, "estimator": None, "features": [],
                             "fallback": fallback, "transformers": transformers})
            continue

        X_pred = target_prediction_row(
            build_features, target_block, train_row_count, step, columns,
            scale, transformers, winsorize, feature_kwargs)
        if X_pred.empty:
            fallback = float(y.mean()) * scale if len(y) else 0.0
            means.append(fallback)
            stds.append(0.0)
            per_step.append({"step": step, "estimator": None, "features": [],
                             "fallback": fallback, "transformers": transformers})
            continue

        # The identity columns are constants of the series, not generated
        # features, so they are set here rather than produced upstream.
        X_pred = X_pred.reset_index(drop=True)
        X_pred = pd.concat(
            [X_pred, _identity_frame(len(X_pred), codes[target_key], scale, X_pred.index)], axis=1)
        X_pred = X_pred.reindex(columns=fit_columns).fillna(0.0)

        pooled_rows = max(pooled_rows, len(X))
        pooled_series = max(pooled_series, int(X["series_code"].nunique()))
        # Back onto the target's own scale: everything above, y included,
        # was fitted in scaled space.
        means.append(float(model.predict(X_pred.to_numpy())[0]) * scale)
        stds.append(std * scale)
        per_step.append({"step": step, "estimator": model, "features": list(fit_columns),
                         "fallback": None, "transformers": transformers})

    mean = np.array(means, dtype=float)
    info = {
        "model": GLOBAL_MODEL, "strategy": "direct", "estimator": estimator_name,
        "params": params or {},
        "label": f"pooled across {pooled_series} series · {pooled_rows} rows",
        "pooled_series": pooled_series, "pooled_rows": pooled_rows,
        "cutoff": str(cutoff), "shared_fits": cache.hits,
    }
    # `target_code` and `target_scale` are what makes an exported bundle
    # possible at all. The pooling is already baked into the fitted trees,
    # so predicting this series later needs only ITS features plus the two
    # identity columns it was trained under -- constants, which is why they
    # travel with the model rather than needing the panel at predict time.
    fitted = {"kind": "global_direct", "model": GLOBAL_MODEL, "estimator": estimator_name,
              "family": GLOBAL_FAMILY, "params": params or {}, "steps": per_step,
              "resid_stds": [float(v) for v in stds],
              "target_code": int(codes[target_key]), "target_scale": float(target_scale),
              "pooled_series": pooled_series, "pooled_rows": pooled_rows}
    if not with_intervals:
        return forecast_result_cls(mean, None, None, info, fitted=fitted)
    std_arr = np.array(stds, dtype=float)
    return forecast_result_cls(mean, mean - 1.96 * std_arr, mean + 1.96 * std_arr, info, fitted=fitted)
