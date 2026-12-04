"""Step 17 — variance stabilisation. A separate diagnostic from
intermittency (step 14): branches on that step's label, but is otherwise
independent of it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

N_BLOCKS = 6
SIGNIFICANCE_ALPHA = 0.05
MIN_IMPROVEMENT_RATIO = 0.5  # the post-transform slope must be at most half the pre-transform slope to "measurably improve"


# ---------------------------------------------------------- small stats utility
# No scipy in this project's dependencies (consistent with the rest of the
# ingest pipeline, which implements its statistics from scratch rather than
# reaching for a stats library) — the regularized incomplete beta function
# is the standard route from a t-statistic to a real p-value without one.
def _betacf(a: float, b: float, x: float, max_iter: int = 200, eps: float = 1e-12) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1e-30 if abs(d) < 1e-30 else d
    d = 1.0 / d
    h = d
    for i in range(1, max_iter + 1):
        m2 = 2 * i
        aa = i * (b - i) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1e-30 if abs(d) < 1e-30 else d
        c = 1.0 + aa / c
        c = 1e-30 if abs(c) < 1e-30 else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + i) * (qab + i) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1e-30 if abs(d) < 1e-30 else d
        c = 1.0 + aa / c
        c = 1e-30 if abs(c) < 1e-30 else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1 - x) / b


def t_dist_two_sided_p(t: float, df: int) -> float:
    """Two-sided p-value for Student's t, via the incomplete beta function."""
    if df <= 0:
        return 1.0
    x = df / (df + t * t)
    return min(1.0, _betai(df / 2, 0.5, x))


def _ols_slope(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, int]:
    """Simple linear regression y ~ x. Returns (slope, se_slope, p_value, df)."""
    n = len(x)
    df = n - 2
    if n < 3:
        return 0.0, float("nan"), 1.0, 0
    x_mean, y_mean = x.mean(), y.mean()
    sxx = float(((x - x_mean) ** 2).sum())
    if sxx == 0:
        return 0.0, float("nan"), 1.0, df
    sxy = float(((x - x_mean) * (y - y_mean)).sum())
    slope = sxy / sxx
    intercept = y_mean - slope * x_mean
    residuals = y - (intercept + slope * x)
    ssr = float((residuals ** 2).sum())
    mse = ssr / df if df > 0 else float("nan")
    se_slope = math.sqrt(mse / sxx) if mse == mse and sxx > 0 else float("nan")
    if se_slope and se_slope > 0:
        t_stat = slope / se_slope
        p_value = t_dist_two_sided_p(t_stat, df)
    else:
        p_value = 1.0
    return slope, se_slope, p_value, df


# ---------------------------------------------------------- step 17
@dataclass
class BlockTestResult:
    n_blocks: int
    block_means: list[float]
    block_stds: list[float]
    slope: float
    p_value: float
    significant_positive: bool


def cycle_aligned_blocks(valid: pd.Series, n_blocks: int, seasonal_period: int) -> list[pd.Series]:
    """Blocks that each cover a whole number of seasonal cycles.

    Equal `n // n_blocks` slices do not: at m=12 with 170 rows and 6
    blocks each slice is 28 periods -- two cycles plus four months -- so
    every block carries a different mix of seasonal phases, and that mix
    lands in the block's standard deviation and in its per-position means.
    Measured on a real 15-year monthly series, the phase artefact alone
    moved the mean/std slope from 0.003 to 0.024 (p 0.73 to 0.13) and
    inflated the seasonal amplitude spread fourfold. Neither verdict
    changed there, but both were decided on a number that was mostly
    blocking.

    The most recent rows are kept when the trim cannot be even: they are
    the ones describing the regime being forecast. Falls back to equal
    slices when the series is not seasonal, or too short for a whole cycle
    per block.
    """
    n = len(valid)
    m = max(1, int(seasonal_period or 1))
    per = (n // n_blocks) // m * m if m > 1 else 0
    if per >= m and per > 0:
        used = valid.iloc[n - per * n_blocks:].reset_index(drop=True)
        return [used.iloc[i * per:(i + 1) * per] for i in range(n_blocks)]
    size = n // n_blocks
    return [valid.iloc[i * size:(i + 1) * size if i < n_blocks - 1 else n] for i in range(n_blocks)]


def block_variance_test(train: pd.Series, n_blocks: int = N_BLOCKS,
                        seasonal_period: int = 1) -> BlockTestResult | None:
    """Divide chronological train data into blocks, compute mean/std per
    block, regress block std on block mean. A significantly positive slope
    suggests level-dependent variance -- IF this is a standard series. On
    an intermittent/lumpy series this test gives a false positive (see
    variance_stabilisation's docstring), so callers must not run it there.

    Blocks are whole seasonal cycles where the data affords it, so the
    std being regressed is the series' variability rather than a record of
    which months each slice happened to contain."""
    valid = train.dropna().reset_index(drop=True)
    n = len(valid)
    if n < n_blocks * 2:
        return None
    means, stds = [], []
    for block in cycle_aligned_blocks(valid, n_blocks, seasonal_period):
        if len(block) < 2:
            continue
        means.append(float(block.mean()))
        stds.append(float(block.std(ddof=1)))
    if len(means) < 3:
        return None
    slope, se, p_value, df = _ols_slope(np.array(means), np.array(stds))
    return BlockTestResult(
        n_blocks=len(means), block_means=[round(m, 4) for m in means], block_stds=[round(s, 4) for s in stds],
        slope=round(slope, 4), p_value=round(p_value, 6), significant_positive=bool(slope > 0 and p_value < SIGNIFICANCE_ALPHA),
    )


@dataclass
class TransformSpec:
    kind: str  # "log1p" | "boxcox"
    lam: float | None  # None for log1p (conceptually shift-log); the Box-Cox lambda otherwise
    shift: float = 0.0


@dataclass
class VarianceStabilisationResult:
    applicable: bool  # False for intermittent/lumpy series -- the test is skipped, not just uninformative
    skip_reason: str | None
    block_test_before: BlockTestResult | None
    transform: TransformSpec | None
    block_test_after: BlockTestResult | None
    accepted: bool
    note: str


def _boxcox(x: np.ndarray, lam: float) -> np.ndarray:
    if lam == 0:
        return np.log(x)
    return (np.power(x, lam) - 1) / lam


def _best_boxcox_lambda(valid: pd.Series, n_blocks: int, seasonal_period: int = 1) -> float:
    """Grid search over lambda for whichever value leaves the flattest
    block-std-on-block-mean slope on the transformed data — this both
    covers the strictly-positive "Log or Box-Cox" choice from a single
    procedure (lambda=0 is exactly the log transform) and picks lambda by
    the same variance-stability criterion the step is actually judged on."""
    best_lam, best_abs_slope = 0.0, float("inf")
    for lam in np.arange(-2.0, 2.01, 0.1):
        try:
            transformed = pd.Series(_boxcox(valid.to_numpy(dtype=float), lam), index=valid.index)
        except (ValueError, FloatingPointError):
            continue
        bt = block_variance_test(transformed, n_blocks, seasonal_period)
        if bt is None:
            continue
        if abs(bt.slope) < best_abs_slope:
            best_abs_slope = abs(bt.slope)
            best_lam = round(float(lam), 2)
    return best_lam


def variance_stabilisation(
    train: pd.Series, intermittency_label: str | None, n_blocks: int = N_BLOCKS,
    seasonal_period: int = 1,
) -> VarianceStabilisationResult:
    if intermittency_label in ("Intermittent", "Lumpy"):
        return VarianceStabilisationResult(
            applicable=False,
            skip_reason=(
                "intermittent demand — the mean/variance relationship is a mixture artefact, not level "
                "dependence. Blocks with more demand events have both a higher mean and a higher std purely "
                "from the zero/non-zero mixing, so the block test would report level-dependent variance when "
                "what it detected was uneven event counts. The model family (Croston/SBA/TSB) handles the "
                "occurrence process instead — that decomposition IS the variance handling."
            ),
            block_test_before=None, transform=None, block_test_after=None, accepted=False,
            note="transform = None",
        )

    valid = train.dropna()
    before = block_variance_test(valid, n_blocks, seasonal_period)
    if before is None or not before.significant_positive:
        return VarianceStabilisationResult(
            applicable=True, skip_reason=None, block_test_before=before, transform=None,
            block_test_after=None, accepted=False,
            note="No significant level-dependent variance detected — original scale kept.",
        )

    min_val = float(valid.min())
    if min_val < 0:
        return VarianceStabilisationResult(
            applicable=True, skip_reason=None, block_test_before=before, transform=None,
            block_test_after=None, accepted=False,
            note="Level-dependent variance detected, but the series has negative values — log/Box-Cox require non-negative data. No transform applied.",
        )

    if min_val == 0:
        transform = TransformSpec(kind="log1p", lam=None, shift=1.0)
        transformed = pd.Series(np.log1p(valid.to_numpy(dtype=float)), index=valid.index)
    else:
        lam = _best_boxcox_lambda(valid, n_blocks, seasonal_period)
        transform = TransformSpec(kind="boxcox", lam=lam, shift=0.0)
        transformed = pd.Series(_boxcox(valid.to_numpy(dtype=float), lam), index=valid.index)

    after = block_variance_test(transformed, n_blocks, seasonal_period)
    accepted = bool(
        after is not None and before.slope != 0 and abs(after.slope) <= abs(before.slope) * MIN_IMPROVEMENT_RATIO
    )
    note = (
        f"Accepted: slope {before.slope} → {after.slope if after else 'n/a'}."
        if accepted
        else "Transform did not measurably improve variance stability on train — kept on the original scale."
    )
    return VarianceStabilisationResult(
        applicable=True, skip_reason=None, block_test_before=before,
        transform=transform if accepted else None,
        block_test_after=after, accepted=accepted, note=note,
    )


# ---------------------------------------------------------- retransformation bias
def retransform_mean_log(mu_hat: float, sigma2_hat: float, shift: float = 0.0) -> float:
    """E[y] ~= exp(mu_hat) * exp(sigma2_hat/2) — the naive inverse
    (exp(mu_hat)) gives the conditional *median*, not the mean; without
    this correction the pipeline ships a systematically low forecast that
    worsens with residual variance."""
    return math.exp(mu_hat) * math.exp(sigma2_hat / 2) - shift


def retransform_mean_boxcox(y_star: float, sigma2_hat: float, lam: float, y_hat: float) -> float:
    """E[y] ~= y* * (1 + sigma2_hat*(1-lam) / (2*(lam*y_hat + 1)**2)),
    where y* is the naive inverse Box-Cox transform and y_hat is the
    model's transformed-space point forecast."""
    denom = 2 * (lam * y_hat + 1) ** 2
    if denom == 0:
        return y_star
    return y_star * (1 + sigma2_hat * (1 - lam) / denom)


def retransform_quantile(q_transformed_space_inverse: float) -> float:
    """Quantiles/prediction-interval bounds transform back with the naive
    inverse directly, no correction — quantiles are preserved under any
    monotone transform, unlike the mean."""
    return q_transformed_space_inverse


# ---------------------------------------------------------- forward / inverse
TRANSFORM_MODES = ("auto", "on", "off")
DEFAULT_TRANSFORM_MODE = "auto"


def forced_transform_spec(train: pd.Series, n_blocks: int = N_BLOCKS,
                          seasonal_period: int = 1) -> TransformSpec | None:
    """The spec to use when the user has asked for the transform outright,
    regardless of what the block test concluded.

    Still returns None for a series with negative values: log/Box-Cox are
    undefined there, and "on" is a request, not a licence to produce NaN
    for every row."""
    valid = pd.to_numeric(train, errors="coerce").dropna()
    if valid.empty:
        return None
    min_val = float(valid.min())
    if min_val < 0:
        return None
    if min_val == 0:
        return TransformSpec(kind="log1p", lam=None, shift=1.0)
    return TransformSpec(kind="boxcox", lam=_best_boxcox_lambda(valid, n_blocks, seasonal_period), shift=0.0)


def fit_transform_spec(
    train: pd.Series, intermittency_label: str | None, mode: str = DEFAULT_TRANSFORM_MODE,
    seasonal_period: int = 1,
) -> TransformSpec | None:
    """The spec to fit THIS window under, or None for the original scale.

    Fitted per window like every other transformer: the lambda a fold
    chooses is a statistic of that fold's training data, so carrying one
    lambda across folds would let a later fold's rows pick the transform an
    earlier fold is fitted under.

    `mode` is the user's choice from step 17:
      "off"  -- never transform.
      "auto" -- transform when step 17's own block test accepts it, i.e.
                when it measurably improves variance stability on train.
      "on"   -- transform whenever it is mathematically possible, even if
                the block test found no level dependence, and even for an
                intermittent series where the test is skipped as
                uninformative. An explicit request, not a recommendation.
    """
    if mode == "off":
        return None
    if mode == "on":
        return forced_transform_spec(train, N_BLOCKS, seasonal_period)
    result = variance_stabilisation(train, intermittency_label, N_BLOCKS, seasonal_period)
    return result.transform if result.accepted else None


def apply_transform(values: pd.Series, spec: TransformSpec) -> pd.Series:
    """Forward transform, NaN-preserving. A value that would leave the
    transform's domain (negative under log, non-positive under a Box-Cox
    with lambda<=0) becomes NaN rather than -inf: the fitters already know
    how to carry a missing observation, and an infinity poisons every
    statistic downstream of it."""
    x = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        if spec.kind == "log1p":
            out = np.where(x + spec.shift > 0, np.log1p(np.where(x > -1, x, np.nan)), np.nan)
        else:
            lam = float(spec.lam or 0.0)
            safe = np.where(x > 0, x, np.nan)
            out = _boxcox(safe, lam) if lam != 0 else np.log(safe)
    out = np.where(np.isfinite(out), out, np.nan)
    return pd.Series(out, index=values.index)


def invert_transform(values, spec: TransformSpec):
    """Naive inverse -- the conditional MEDIAN in original units. Correct
    as-is for interval bounds (quantiles survive any monotone transform);
    the mean needs `back_transform_forecast`'s correction on top."""
    x = np.asarray(values, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        if spec.kind == "log1p":
            out = np.expm1(x) - (spec.shift - 1.0)
        else:
            lam = float(spec.lam or 0.0)
            out = np.exp(x) if lam == 0 else np.power(np.maximum(lam * x + 1, 0.0), 1.0 / lam)
    return np.where(np.isfinite(out), out, np.nan)


def transformed_space_sigma2(mean, lower, upper, transformed_train: pd.Series) -> np.ndarray:
    """Per-step residual variance in transformed space, for the
    retransformation bias correction.

    Preferred source is the model's own interval, which already widens
    with the horizon: sigma = (upper - lower) / (2 * 1.96). When the caller
    skipped intervals -- step 31 ranks trials on MASE and doesn't pay for
    the interval CV -- fall back to half the variance of the transformed
    series' one-step differences. That fallback is a one-step quantity
    applied to an h-step forecast, so it understates, which pulls the
    correction toward zero (i.e. toward the median) rather than
    overshooting it."""
    n = len(np.asarray(mean, dtype=float))
    if lower is not None and upper is not None:
        sigma = (np.asarray(upper, dtype=float) - np.asarray(lower, dtype=float)) / (2 * 1.96)
        if np.isfinite(sigma).all():
            return sigma ** 2
    d = np.diff(pd.to_numeric(transformed_train, errors="coerce").to_numpy(dtype=float))
    v = float(np.nanvar(d)) / 2 if np.isfinite(d).any() else 0.0
    return np.full(n, v if np.isfinite(v) else 0.0)


def back_transform_forecast(mean, lower, upper, spec: TransformSpec, sigma2) -> tuple:
    """Back to original units: bias-corrected mean, naive-inverse bounds.

    Without the correction the pipeline ships the conditional median as if
    it were the mean -- systematically low, and worse the larger the
    residual variance. `retransform_mean_*` has existed and been tested
    since Phase E; until now nothing ever called it."""
    mean_star = invert_transform(mean, spec)
    s2 = np.asarray(sigma2, dtype=float)
    mean_hat = np.asarray(mean, dtype=float)
    corrected = np.empty_like(mean_star)
    for i, (y_star, v, y_hat) in enumerate(zip(mean_star, s2, mean_hat)):
        if not np.isfinite(y_star):
            corrected[i] = y_star
            continue
        try:
            if spec.kind == "log1p":
                corrected[i] = retransform_mean_log(float(y_hat), float(v), shift=spec.shift - 1.0)
            else:
                corrected[i] = retransform_mean_boxcox(float(y_star), float(v), float(spec.lam or 0.0), float(y_hat))
        except (OverflowError, ValueError):
            corrected[i] = y_star
    corrected = np.where(np.isfinite(corrected), corrected, mean_star)
    lo = invert_transform(lower, spec) if lower is not None else None
    hi = invert_transform(upper, spec) if upper is not None else None
    return corrected, lo, hi
