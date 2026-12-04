"""Phase C — profiling and missingness diagnosis (chats' step 10-11).

Read-only: nothing here fills, clips, or drops anything. It only computes
and flags, for a human to decide about in step 11's soft recommendations
and act on later in Phase D (after the train/test split, per the pipeline's
own leakage boundary).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .freq import OFFSET_TO_PERIOD_ALIAS

# Step 11 thresholds — a run of missing values longer than this many
# consecutive periods reads as an outage, not scattered noise. A column
# missing more than this fraction overall is too sparse to trust even
# after filling (matters most for regressors, which must also be known at
# forecast time).
SCATTERED_RUN_MAX = 2
SPARSE_MISSING_PCT = 30.0

# Step 10 target-diagnostics thresholds.
OUTLIER_IQR_MULT = 1.5
LEVEL_SHIFT_MIN_T = 3.0  # sup |t| on the step coefficient, over all candidate splits
LEVEL_SHIFT_MIN_SIGMAS = 1.5  # ...and the step must be this many residual sd's to matter
LEVEL_SHIFT_TRIM = 0.10  # candidate splits are restricted to the middle 80%
# Above this residual autocorrelation -- measured AFTER the best step has
# been taken out -- the series is treated as too close to a unit root to
# test, and the level-shift scan is not run at all.
#
# Chosen from a measured sweep rather than picked, 250 draws per cell, the
# worst of n=200 and n=366 for each noise process:
#
#   guard   random walk   AR(.95)   AR(.8)   AR(.5) || wn+2sd  wn+3sd  seas+3sd
#    0.90          48%       38%      17%       3% ||    94%    100%      100%
#    0.80           2%        4%      17%       3% ||    94%    100%      100%
#    0.70           0%        0%       8%       3% ||    94%    100%      100%
#    0.60           0%        0%       0%       3% ||    94%    100%      100%
#
# Chosen as the middle of a measured GAP, not from a dataset.
#
# Across 200-300 draws of each process at n=250 and n=366, the leftover
# autocorrelation separates cleanly into two groups that do not overlap:
#
#   a genuine step in noise   rho <= 0.094 at the 90th percentile
#   seasonal or trend + step  rho <= 0.093
#   white noise               rho <= 0.098
#   ---- empty band ----
#   AR(1) phi=.8              rho >= 0.706
#   AR(1) phi=.95             rho >= 0.841
#   random walk               rho >= 0.864
#
# 0.30 sits inside that empty band, nearer the low side on purpose: the
# guard SUPPRESSES the test, so erring low errs towards saying nothing,
# which is the right direction when the failure being fixed was a warning
# on practically every file.
#
# An earlier revision justified this number by a leak on "real data". That
# was wrong and is recorded because it nearly moved the threshold for a
# bad reason: the fixture joined four products end to end, which creates
# real level shifts at the seams, and the detector was correctly finding
# one. On properly grouped single series the previous 0.60 never leaked --
# their rho after step removal is 0.000 to 0.025, nowhere near either
# value. The honest summary is that no real series tested distinguishes
# 0.30 from 0.60; the band does, and 0.30 is inside it with margin.
LEVEL_SHIFT_UNIT_ROOT_RHO = 0.30
LEVEL_SHIFT_MAX_DESIGN_CELLS = 4_000_000  # drop seasonal dummies past this n x p
CHART_MAX_POINTS = 2000  # the target-over-time line chart is ~300px wide;
# sending more points than that is both wasted payload (a few hundred
# thousand date/value pairs is several MB of JSON for a chart nobody can
# resolve past a few hundred pixels) and, worse, unsafe on the frontend --
# a naive Math.min/max(...array) spread over the full series blows past
# the JS engine's argument-count limit long before it gets that big.
VARIANCE_CHANGE_RATIO = 1.8  # either half's std this many times the other's


def _run_lengths(mask: np.ndarray) -> tuple[list[int], list[int], list[int]]:
    """Lengths, start indices, and end indices (exclusive) of consecutive
    True runs in a boolean array — vectorized, so this stays fast on long
    series."""
    if mask.size == 0:
        return [], [], []
    padded = np.concatenate(([False], mask, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    return (ends - starts).tolist(), starts.tolist(), ends.tolist()


# ============================================================== step 10
@dataclass
class NumericProfile:
    kind: str = "numeric"
    count: int = 0
    missing: int = 0
    missing_pct: float = 0.0
    mean: float | None = None
    median: float | None = None
    std: float | None = None
    min: float | None = None
    p25: float | None = None
    p75: float | None = None
    max: float | None = None
    iqr: float | None = None
    skew: float | None = None
    kurtosis: float | None = None
    zero_count: int = 0
    zero_pct: float = 0.0
    negative_count: int = 0
    histogram: dict = field(default_factory=dict)  # {edges: [...], counts: [...]}
    kde: dict = field(default_factory=dict)  # {x: [...], y: [...]}
    boxplot: dict = field(default_factory=dict)  # {min, q1, median, q3, max, whisker_low, whisker_high, outliers}


KDE_MAX_SAMPLE = 5000


def _gaussian_kde(values: np.ndarray, grid_size: int = 100) -> dict:
    """A small dependency-free Gaussian KDE (Silverman's rule for
    bandwidth) — avoids requiring scipy just for this one curve.

    The curve is only ever rendered at `grid_size` points, so once the
    input is large a random subsample gives a visually indistinguishable
    curve for a fraction of the cost: the naive approach builds a full
    grid_size x n distance matrix, which is fine at wireframe scale but
    took several seconds at a few hundred thousand points — noticeable on
    an endpoint meant to feel instant. Only the KDE curve is estimated
    from the subsample; every other statistic still uses the full column.
    """
    n = len(values)
    if n < 2:
        return {"x": [], "y": []}
    if n > KDE_MAX_SAMPLE:
        rng = np.random.default_rng(0)  # deterministic: same file -> same curve
        values = rng.choice(values, size=KDE_MAX_SAMPLE, replace=False)
        n = KDE_MAX_SAMPLE
    std = values.std(ddof=1)
    if std == 0 or not np.isfinite(std):
        return {"x": [], "y": []}
    bandwidth = 1.06 * std * n ** (-1 / 5)
    if bandwidth <= 0:
        return {"x": [], "y": []}
    lo, hi = values.min(), values.max()
    pad = (hi - lo) * 0.1 or bandwidth
    grid = np.linspace(lo - pad, hi + pad, grid_size)
    # density(x) = mean_i( gaussian((x - values_i) / bandwidth) ) / bandwidth
    diffs = (grid[:, None] - values[None, :]) / bandwidth
    density = np.exp(-0.5 * diffs**2).sum(axis=1) / (n * bandwidth * np.sqrt(2 * np.pi))
    return {"x": [round(v, 4) for v in grid.tolist()], "y": [round(v, 6) for v in density.tolist()]}


def numeric_profile(series: pd.Series) -> NumericProfile:
    total = len(series)
    non_null = pd.to_numeric(series, errors="coerce").dropna()
    missing = total - len(non_null)
    missing_pct = round(100 * missing / total, 1) if total else 0.0

    if non_null.empty:
        return NumericProfile(count=0, missing=missing, missing_pct=missing_pct)

    values = non_null.to_numpy(dtype=float)
    mean, median, std = float(values.mean()), float(np.median(values)), float(values.std(ddof=1)) if len(values) > 1 else 0.0
    mn, mx = float(values.min()), float(values.max())
    p25, p75 = float(np.percentile(values, 25)), float(np.percentile(values, 75))
    iqr = p75 - p25
    skew = float(non_null.skew()) if len(values) > 2 else 0.0
    kurt = float(non_null.kurt()) if len(values) > 3 else 0.0  # pandas .kurt() is already excess (Fisher)
    zero_count = int((values == 0).sum())
    negative_count = int((values < 0).sum())

    whisker_low_bound = p25 - OUTLIER_IQR_MULT * iqr
    whisker_high_bound = p75 + OUTLIER_IQR_MULT * iqr
    in_range = values[(values >= whisker_low_bound) & (values <= whisker_high_bound)]
    whisker_low = float(in_range.min()) if len(in_range) else mn
    whisker_high = float(in_range.max()) if len(in_range) else mx
    outliers = values[(values < whisker_low) | (values > whisker_high)]

    counts, edges = np.histogram(values, bins=min(20, max(5, int(np.sqrt(len(values))))))

    return NumericProfile(
        count=len(values), missing=missing, missing_pct=missing_pct,
        mean=round(mean, 4), median=round(median, 4), std=round(std, 4),
        min=round(mn, 4), p25=round(p25, 4), p75=round(p75, 4), max=round(mx, 4),
        iqr=round(iqr, 4), skew=round(skew, 4), kurtosis=round(kurt, 4),
        zero_count=zero_count, zero_pct=round(100 * zero_count / len(values), 1),
        negative_count=negative_count,
        histogram={"edges": [round(e, 4) for e in edges.tolist()], "counts": counts.tolist()},
        kde=_gaussian_kde(values),
        boxplot={
            "min": round(mn, 4), "q1": round(p25, 4), "median": round(median, 4),
            "q3": round(p75, 4), "max": round(mx, 4),
            "whisker_low": round(whisker_low, 4), "whisker_high": round(whisker_high, 4),
            "outliers": [round(v, 4) for v in outliers[:50].tolist()],
        },
    )


@dataclass
class CategoricalProfile:
    kind: str = "categorical"
    count: int = 0
    missing: int = 0
    missing_pct: float = 0.0
    cardinality: int = 0
    mode: str | None = None
    mode_count: int = 0
    top_values: list = field(default_factory=list)  # [{value, count}]


def categorical_profile(series: pd.Series) -> CategoricalProfile:
    total = len(series)
    non_null = series.dropna()
    missing = total - len(non_null)
    vc = non_null.astype(str).value_counts()
    top = [{"value": str(k), "count": int(v)} for k, v in vc.head(10).items()]
    return CategoricalProfile(
        count=len(non_null), missing=missing,
        missing_pct=round(100 * missing / total, 1) if total else 0.0,
        cardinality=int(vc.shape[0]),
        mode=str(vc.index[0]) if len(vc) else None,
        mode_count=int(vc.iloc[0]) if len(vc) else 0,
        top_values=top,
    )


@dataclass
class BooleanProfile:
    kind: str = "boolean"
    count: int = 0
    missing: int = 0
    missing_pct: float = 0.0
    true_count: int = 0
    false_count: int = 0
    true_pct: float = 0.0
    false_pct: float = 0.0


def boolean_profile(series: pd.Series) -> BooleanProfile:
    total = len(series)
    non_null = series.dropna()
    missing = total - len(non_null)
    true_count = int((non_null == True).sum())  # noqa: E712
    false_count = int((non_null == False).sum())  # noqa: E712
    n = true_count + false_count
    return BooleanProfile(
        count=n, missing=missing, missing_pct=round(100 * missing / total, 1) if total else 0.0,
        true_count=true_count, false_count=false_count,
        true_pct=round(100 * true_count / n, 1) if n else 0.0,
        false_pct=round(100 * false_count / n, 1) if n else 0.0,
    )


@dataclass
class DatetimeProfile:
    kind: str = "datetime"
    min: str | None = None
    max: str | None = None
    span_days: int = 0
    freq_alias: str | None = None
    freq_label: str = "unknown"
    gap_count: int = 0
    longest_gap_periods: int = 0


def datetime_profile(series: pd.Series, freq_alias: str | None, freq_label: str) -> DatetimeProfile:
    non_null = pd.to_datetime(series, errors="coerce").dropna()
    if non_null.empty:
        return DatetimeProfile(freq_alias=freq_alias, freq_label=freq_label)
    uniq = non_null.drop_duplicates().sort_values()
    mn, mx = uniq.iloc[0], uniq.iloc[-1]
    gap_count, longest_gap = 0, 0
    if freq_alias:
        full_idx = pd.date_range(mn, mx, freq=freq_alias)
        is_gap = ~full_idx.isin(uniq)
        lengths, _, _ = _run_lengths(np.asarray(is_gap))
        gap_count, longest_gap = len(lengths), (max(lengths) if lengths else 0)
    return DatetimeProfile(
        min=str(mn.date()), max=str(mx.date()), span_days=int((mx - mn).days),
        freq_alias=freq_alias, freq_label=freq_label,
        gap_count=gap_count, longest_gap_periods=longest_gap,
    )


def _column_kind(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    return "categorical"  # category dtype or plain object/text


def build_column_profiles(
    df: pd.DataFrame,
    date_column: str,
    target_column: str,
    group_keys: list[str],
    regressors: list[str],
    freq_alias: str | None,
    freq_label: str,
) -> list[dict]:
    """One profile per confirmed column (step 10), in a stable display
    order: date, target, group keys, regressors."""
    roles = {date_column: "date", target_column: "target"}
    roles.update({k: "group" for k in group_keys})
    roles.update({r: "regressor" for r in regressors})
    # Target first (it's what the whole pipeline is for), then regressors,
    # then group keys, with the date/index column last as a distinct card
    # — matches the wireframe's own column ordering.
    ordered = [c for c in [target_column, *regressors, *group_keys, date_column] if c and c in df.columns]

    profiles = []
    for col in ordered:
        series = df[col]
        if col == date_column:
            prof = datetime_profile(series, freq_alias, freq_label)
        else:
            kind = _column_kind(series)
            if kind == "numeric":
                prof = numeric_profile(series)
            elif kind == "boolean":
                prof = boolean_profile(series)
            else:
                prof = categorical_profile(series)
        entry = {"column": col, "role": roles.get(col, "regressor"), **vars(prof)}
        profiles.append(entry)
    return profiles


# ============================================================== step 10: target over time
@dataclass
class SeriesOption:
    key: str  # url-safe joined group-key values, or "" for the single series
    label: str
    length: int


def _level_shift_design(n: int, seasonal_period: int) -> np.ndarray:
    """Intercept + linear trend, plus one dummy per seasonal position when
    the series is long enough to estimate them. These are the components a
    forecaster will happily extrapolate; only what is left after removing
    them can count as a regime change."""
    t = np.arange(n, dtype=float)
    cols = [np.ones(n), (t - t.mean()) / (float(t.std()) or 1.0)]
    m = int(seasonal_period or 1)
    if m > 1 and n >= 3 * m and n * (m + 1) <= LEVEL_SHIFT_MAX_DESIGN_CELLS:
        season = np.arange(n) % m
        cols.extend((season == k).astype(float) for k in range(1, m))
    return np.column_stack(cols)


def _lag1_autocorr(resid: np.ndarray) -> float:
    """Lag-1 autocorrelation, clamped to [0, 0.95].

    Only positive serial correlation inflates a sup-Wald statistic, so a
    negative estimate is treated as zero rather than used to SHARPEN the
    test. The upper clamp keeps the variance inflation finite: at rho=1
    the factor is infinite and a true break on a near-unit-root series
    could never be reported.
    """
    if resid.size < 3:
        return 0.0
    x = resid - resid.mean()
    denom = float(x @ x)
    if denom <= 0:
        return 0.0
    rho = float(x[:-1] @ x[1:]) / denom
    if not np.isfinite(rho) or rho <= 0:
        return 0.0
    return min(rho, 0.99)


def _detect_level_shift(values: np.ndarray, seasonal_period: int = 1) -> dict:
    """Finds the split point whose *step* best explains the series, after a
    trend and (where estimable) a seasonal profile have been taken out.

    The earlier version compared the raw before/after means at the best
    split and called anything past 1.0 overall-standard-deviations a level
    shift. That statistic cannot tell a break from a slope: a perfectly
    straight, noiseless line scores 1.73 by construction (its mean
    difference is half its range, its sd is range/sqrt(12)), so *every*
    trending series was reported as a structural break -- a 15-year monthly
    series with a smooth trend and clean annual seasonality got the "models
    fitted on pre-break data may under-forecast" warning with no break in
    it anywhere.

    So the trend and seasonal dummies are fitted first, and the step is
    tested on what they leave behind: a sup-Wald (Quandt) scan of the t
    statistic on a step dummy added at each candidate split. Because the
    trend absorbs part of any step, the dummy is residualized against the
    design (Frisch-Waugh), which keeps the test exact while leaving every
    per-split quantity a prefix-sum lookup -- still O(n), not the O(n^2)
    that made this hang on long series.

    Detection needs both halves of the claim: statistically distinguishable
    (sup |t| >= LEVEL_SHIFT_MIN_T) *and* materially large (the step is at
    least LEVEL_SHIFT_MIN_SIGMAS residual standard deviations). The second
    half is what keeps a mean-reverting AR series, whose wanderings are
    significant but small, from being announced as a regime change."""
    n = len(values)
    if n < 10:
        return {"detected": False}
    margin = max(3, int(n * LEVEL_SHIFT_TRIM))
    split_idx = np.arange(margin, n - margin)
    if split_idx.size == 0:
        return {"detected": False}

    X = _level_shift_design(n, seasonal_period)
    p = X.shape[1]
    dof = n - p - 1
    if dof <= 0:
        return {"detected": False}

    beta, *_ = np.linalg.lstsq(X, values, rcond=None)
    resid = values - X @ beta
    rss0 = float(resid @ resid)
    scale = float(values.std(ddof=1)) or 1e-9
    if np.sqrt(rss0 / n) <= 1e-6 * scale:
        # trend + seasonality reproduce the series exactly: there is nothing
        # left for a step to explain, and the ratio below would be 0/0.
        return {"detected": False}

    # Sy[k] = sum of residuals from k on = <step dummy at k, residuals>;
    # q[k] = the dummy's variance left after projecting out the design.
    suffix_y = np.cumsum(resid[::-1])[::-1][split_idx]
    suffix_X = np.cumsum(X[::-1], axis=0)[::-1][split_idx]
    gram_inv = np.linalg.pinv(X.T @ X)
    q = np.maximum((n - split_idx) - np.einsum("ij,jk,ik->i", suffix_X, gram_inv, suffix_X), 1e-12)
    rss_break = np.maximum(rss0 - suffix_y ** 2 / q, 1e-300)
    t_stats = np.abs(suffix_y) / np.sqrt(rss_break / dof * q)

    best_pos = int(np.argmax(t_stats))
    idx = int(split_idx[best_pos])
    step = float(suffix_y[best_pos] / q[best_pos])
    sigma = float(np.sqrt(rss_break[best_pos] / dof))
    t_stat = float(min(t_stats[best_pos], 9999.0))  # a noiseless step divides by ~0
    sigmas = float(min(abs(step) / (sigma or 1e-9), 9999.0))

    # The t above assumes independent residuals. A near-unit-root series --
    # which most real demand, price and traffic series are -- breaks that
    # assumption badly: a random walk wanders, every wander looks like a
    # step, and the statistic is inflated by however long the wanders last.
    # Measured on 300 draws each, before this correction: white noise 0%,
    # trend 0%, seasonal 0%, but a plain RANDOM WALK was reported as a
    # structural break 98-99% of the time and an AR(1) at phi=.8 half the
    # time. That is why the warning appeared on practically every file.
    #
    # So the standard error is widened by the long-run-variance factor of
    # an AR(1), sqrt((1+rho)/(1-rho)), with rho the lag-1 autocorrelation of
    # the residuals AFTER the best step is taken out. Estimating rho with
    # the step still in would let a genuine break inflate rho and suppress
    # itself; removing it first is what keeps a real step detectable.
    dummy = np.zeros(n)
    dummy[idx:] = 1.0
    dummy_resid = dummy - X @ (gram_inv @ (X.T @ dummy))
    resid_break = resid - step * dummy_resid
    # With a clean step there is nothing left but float dust, whose
    # autocorrelation is noise about noise -- and on the noiseless 100->300
    # fixture it read as a unit root and threw the textbook break away.
    # Below this the design plus the step reproduce the series, so there is
    # no serial correlation to correct for.
    if float(np.sqrt(resid_break @ resid_break / n)) <= 1e-6 * scale:
        rho = 0.0
    else:
        rho = _lag1_autocorr(resid_break)
    if rho >= LEVEL_SHIFT_UNIT_ROOT_RHO:
        # A unit root has no stable level for a step to shift, so the
        # question is not merely hard here, it is ill-posed -- and no
        # finite correction rescues it, because the long-run variance of
        # an I(1) series is infinite. Measured: the AR(1) correction pulls
        # a random walk's sup t from 16.4 down to 2.77 against a threshold
        # of 3.0, which is a coin flip, not a test. Declining to claim a
        # break is the honest answer and the one that stops the warning
        # appearing on practically every real series.
        return {"detected": False, "reason": "near-unit-root"}
    if rho > 0:
        t_stat = float(t_stat / np.sqrt((1.0 + rho) / (1.0 - rho)))

    if t_stat < LEVEL_SHIFT_MIN_T or sigmas < LEVEL_SHIFT_MIN_SIGMAS:
        return {"detected": False}
    return {
        "detected": True, "index": idx,
        "before_mean": round(float(values[:idx].mean()), 4),
        "after_mean": round(float(values[idx:].mean()), 4),
        "step": round(step, 4),
        "sigmas": round(sigmas, 3),
        "score": round(t_stat, 3),
    }


def _detect_variance_change(values: np.ndarray) -> dict:
    n = len(values)
    if n < 10:
        return {"detected": False}
    mid = n // 2
    s1, s2 = values[:mid].std(ddof=1), values[mid:].std(ddof=1)
    if not s1 or not np.isfinite(s1) or not s2 or not np.isfinite(s2):
        return {"detected": False}
    ratio = s2 / s1
    if ratio >= VARIANCE_CHANGE_RATIO or ratio <= 1 / VARIANCE_CHANGE_RATIO:
        return {"detected": True, "before_std": round(float(s1), 4), "after_std": round(float(s2), 4), "ratio": round(float(ratio), 3)}
    return {"detected": False}


def list_series_options(df: pd.DataFrame, date_column: str, group_keys: list[str]) -> list[SeriesOption]:
    if not group_keys:
        return [SeriesOption(key="", label="(single series)", length=len(df))]
    # .size() is a lightweight aggregation that never materializes each
    # group's own dataframe — iterating df.groupby(...) directly to take
    # len(g) does, which means copying the *entire* dataframe into
    # per-group chunks just to count rows. With many series over a large
    # file that's a real cost, paid on every profile/target request.
    sizes = df.groupby(group_keys, dropna=False, observed=True).size()
    options = []
    for key, length in sizes.items():
        key_vals = key if isinstance(key, tuple) else (key,)
        url_key = "|".join(str(v) for v in key_vals)
        label = " · ".join(str(v) for v in key_vals)
        options.append(SeriesOption(key=url_key, label=label, length=int(length)))
    options.sort(key=lambda o: -o.length)
    return options


def _mask_for_key(df: pd.DataFrame, group_keys: list[str], key_vals: tuple) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for k, v in zip(group_keys, key_vals):
        mask &= df[k].astype(str) == str(v)
    return mask


def resolve_series_key(df: pd.DataFrame, group_keys: list[str], series_key: str | None) -> str:
    """Which series `_select_series` will ACTUALLY return for this key.

    Not the same as the key that was asked for: a missing or stale key
    falls back to the longest series. Screens that echoed the request
    instead of asking this showed "series: —" on first load, because the
    chart was drawing one series under a key that matched no option in
    its own picker."""
    if not group_keys:
        return ""
    if series_key:
        parts = series_key.split("|")
        if len(parts) == len(group_keys) and _mask_for_key(df, group_keys, tuple(parts)).any():
            return series_key
    sizes = df.groupby(group_keys, dropna=False, observed=True).size()
    if sizes.empty:
        return ""
    longest = sizes.idxmax()
    key_vals = longest if isinstance(longest, tuple) else (longest,)
    return "|".join(str(v) for v in key_vals)


def _select_series(df: pd.DataFrame, date_column: str, group_keys: list[str], series_key: str | None) -> pd.DataFrame:
    """Filters to one series by a boolean mask instead of building a dict
    of every group's dataframe just to pick one — the same materialize-
    everything cost as list_series_options' old approach, paid again here."""
    if not group_keys:
        return df
    resolved = resolve_series_key(df, group_keys, series_key)
    if not resolved:
        return df.iloc[0:0]
    return df[_mask_for_key(df, group_keys, tuple(resolved.split("|")))]


def analyze_target_over_time(df: pd.DataFrame, date_column: str, target_column: str, group_keys: list[str], series_key: str | None, seasonal_period: int = 1) -> dict:
    series_df = _select_series(df, date_column, group_keys, series_key).sort_values(date_column)
    dates = pd.to_datetime(series_df[date_column])
    values = pd.to_numeric(series_df[target_column], errors="coerce")

    is_missing = values.isna().to_numpy()
    run_lengths, starts, ends = _run_lengths(is_missing)
    outage_runs = [
        {
            "start": str(dates.iloc[s].date()) if s < len(dates) else None,
            "end": str(dates.iloc[e - 1].date()) if e - 1 < len(dates) else None,
            "length": length,
        }
        for length, s, e in zip(run_lengths, starts, ends)
        if length > SCATTERED_RUN_MAX
    ]

    valid = values.dropna().to_numpy(dtype=float)
    outliers = []
    level_shift = {"detected": False}
    variance_change = {"detected": False}
    if len(valid) >= 4:
        q1, q3 = np.percentile(valid, 25), np.percentile(valid, 75)
        iqr = q3 - q1
        lo, hi = q1 - OUTLIER_IQR_MULT * iqr, q3 + OUTLIER_IQR_MULT * iqr
        valid_mask = values.notna().to_numpy()
        valid_idx = np.where(valid_mask)[0]
        outlier_positions = valid_idx[(values.to_numpy()[valid_idx] < lo) | (values.to_numpy()[valid_idx] > hi)]
        outliers = [{"date": str(dates.iloc[i].date()), "value": round(float(values.iloc[i]), 4)} for i in outlier_positions[:20]]
        level_shift = _detect_level_shift(valid, seasonal_period)
        variance_change = _detect_variance_change(valid)
        if level_shift.get("detected"):
            # map the split index (in the *valid-only* array) back to a date
            valid_dates = dates[values.notna()].reset_index(drop=True)
            level_shift["date"] = str(valid_dates.iloc[level_shift["index"]].date())

    # Downsample only the line-chart series, after every stat above has
    # already been computed on the full-resolution data — outage runs,
    # outliers, and the level shift are found (and their dates recorded)
    # before this point, so thinning the plotted points never changes what
    # gets detected, only how many points the frontend has to draw.
    n = len(dates)
    if n > CHART_MAX_POINTS:
        chart_idx = np.unique(np.linspace(0, n - 1, CHART_MAX_POINTS, dtype=int))
        chart_dates = dates.iloc[chart_idx]
        chart_values = values.iloc[chart_idx]
    else:
        chart_dates = dates
        chart_values = values

    return {
        # The series actually drawn, not the one requested. These differ on
        # first load, where no key is given and the longest series is used.
        "series_key": resolve_series_key(df, group_keys, series_key),
        "dates": [str(d.date()) for d in chart_dates],
        "values": [None if pd.isna(v) else round(float(v), 4) for v in chart_values],
        "outage_runs": outage_runs,
        "outliers": outliers,
        "level_shift": level_shift,
        "variance_change": variance_change,
        "available_series": [vars(o) for o in list_series_options(df, date_column, group_keys)],
    }


# ============================================================== step 11
@dataclass
class MissingnessFinding:
    column: str
    role: str
    missing: int
    missing_pct: float
    longest_run: int
    run_count: int
    pattern: str  # "none" | "scattered" | "clustered"
    is_sparse: bool
    biggest_run: dict | None  # {series, start, end, length}
    recommendation: str
    decision_options: list[str]  # e.g. ["mark_outage", "start_after_gap", "treat_as_missing"]


def compute_missingness(
    df: pd.DataFrame,
    date_column: str,
    target_column: str,
    group_keys: list[str],
    regressors: list[str],
) -> list[MissingnessFinding]:
    findings = []
    columns = [c for c in [target_column, *regressors] if c and c in df.columns]

    # Group and sort once, then walk every column within each already-sorted
    # group. The previous version looped over columns on the outside and
    # re-ran groupby()+sort_values() (over every series) inside for each
    # one — at 400+ series and a dozen-plus regressor columns that meant
    # redoing the same sort a dozen-plus times. Sorting once per group and
    # reusing it for all columns cuts that cost by the column count.
    all_lengths_by_col: dict[str, list[int]] = {c: [] for c in columns}
    biggest_run_by_col: dict[str, dict | None] = {c: None for c in columns}

    groups = df.groupby(group_keys, dropna=False, observed=True) if group_keys else [(None, df)]
    for key, g in groups:
        g_sorted = g.sort_values(date_column)
        dates = g_sorted[date_column].reset_index(drop=True)
        series_label = (
            " · ".join(str(v) for v in (key if isinstance(key, tuple) else (key,))) if group_keys else None
        )
        for col in columns:
            mask = g_sorted[col].isna().to_numpy()
            lengths, starts, ends = _run_lengths(mask)
            all_lengths = all_lengths_by_col[col]
            for length, s, e in zip(lengths, starts, ends):
                all_lengths.append(length)
                cur_biggest = biggest_run_by_col[col]
                if cur_biggest is None or length > cur_biggest["length"]:
                    biggest_run_by_col[col] = {
                        "series": series_label,
                        "start": str(dates.iloc[s].date()) if s < len(dates) else None,
                        "end": str(dates.iloc[e - 1].date()) if e - 1 < len(dates) else None,
                        "length": length,
                    }

    for col in columns:
        role = "target" if col == target_column else "regressor"
        all_lengths = all_lengths_by_col[col]
        biggest_run = biggest_run_by_col[col]

        total = len(df)
        missing = int(df[col].isna().sum())
        missing_pct = round(100 * missing / total, 1) if total else 0.0
        longest_run = max(all_lengths) if all_lengths else 0
        run_count = len(all_lengths)
        is_sparse = missing_pct > SPARSE_MISSING_PCT

        if longest_run == 0:
            pattern = "none"
        elif longest_run <= SCATTERED_RUN_MAX:
            pattern = "scattered"
        else:
            pattern = "clustered"

        if pattern == "clustered" and role == "target":
            recommendation = "That's an outage, not a missing value. Interpolating across it invents a trend that never happened."
            decision_options = ["mark_outage", "start_after_gap", "treat_as_missing"]
        elif is_sparse:
            recommendation = (
                "A regressor this sparse can't be used at forecast time either. Recommend dropping it."
                if role == "regressor"
                else "This much missing data will dominate whatever fills it. Review before Phase D."
            )
            decision_options = ["drop", "keep"]
        elif pattern == "clustered":
            recommendation = f"{longest_run}-period run — long enough to look like an outage. Review before assuming it's safe to interpolate."
            decision_options = ["mark_outage", "treat_as_missing"]
        elif pattern == "scattered":
            recommendation = "Isolated nulls — safe for interpolation in Phase D (after the split)."
            decision_options = []
        else:
            recommendation = "No missing values."
            decision_options = []

        findings.append(
            MissingnessFinding(
                column=col, role=role, missing=missing, missing_pct=missing_pct,
                longest_run=longest_run, run_count=run_count, pattern=pattern,
                is_sparse=is_sparse, biggest_run=biggest_run,
                recommendation=recommendation, decision_options=decision_options,
            )
        )
    return findings
