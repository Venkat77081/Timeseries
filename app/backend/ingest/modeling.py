"""Steps 28-30 — shortlist, fit, base validation.

Unlike every earlier phase in this project, real fitting here has no
honest from-scratch substitute (ARIMA's Kalman filter, ETS's AICc search,
Prophet's changepoint model), so this module uses real libraries:
statsmodels (ETS, ARIMA/SARIMA, ADF/KPSS, Ljung-Box), prophet, and
scikit-learn (Ridge, RandomForest, TimeSeriesSplit) / xgboost for the ML
family, reusing Phase F's real feature-generation functions per fold.
Croston/SBA/TSB stay hand-written, per the spec's own note that they are
"just parameter sets" with a ten-line forecast, not a library's job.
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .features import (
    apply_detrending,
    clean_features,
    generate_calendar_features,
    generate_exogenous_features,
    generate_holiday_features,
    generate_rolling_expanding_diff_features,
    generate_target_lag_features,
    prune_features,
    prune_vif,
    rolling_windows_for,
    select_features,
    target_lag_plan,
)
from .impute import FeatureImputer, apply_feature_imputer, fit_feature_imputer

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)

BENCHMARK = "Seasonal Naive"
SHORTLIST_SIZE = 3
TUNABLE_FAMILIES = {"Prophet", "XGBoost", "RandomForest", "Linear/Ridge/Lasso", "Croston/SBA", "TSB"}
FREQUENCY_TO_PANDAS_ALIAS = {"hourly": "h", "daily": "D", "weekly": "W-MON", "monthly": "MS", "quarterly": "QS", "yearly": "YS"}


@dataclass
class ForecastResult:
    mean: np.ndarray
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None
    info: dict = field(default_factory=dict)
    # Everything step 34 needs to persist this fit and step 35 needs to
    # replay it outside this process: the estimator itself where one
    # exists, and the parameter set where the "model" is just numbers.
    # `info` stays JSON-shaped and user-facing; this is the machinery.
    # Default None, so every caller that only wants a forecast is
    # unaffected and nothing is pickled on the hot validation path.
    fitted: dict | None = None


# ============================================================== step 28: shortlist
def build_shortlist(eligibility_rows: list[dict], size: int = SHORTLIST_SIZE) -> list[dict]:
    """Ranks an already-filtered set (Phase E2's eligible/degraded rows) by
    the step 20F soft-ranking score already computed there -- never a
    second eligibility check. Takes the top `size` by rank; seasonal naive
    is added separately by the caller as the always-present benchmark,
    never counted against this size.

    Kept for callers that want the spec's literal "top 2-3" auto-shortlist;
    the app itself uses `select_shortlist` below so a user's own checkbox
    choices on the Phase E2 screen are honoured rather than silently
    capped and overridden."""
    competing = [r for r in eligibility_rows if r["status"] in ("eligible", "degraded") and r["model"] != BENCHMARK]
    ranked = sorted(competing, key=lambda r: (r["rank"] if r["rank"] is not None else 999))
    return ranked[:size]


def select_shortlist(eligibility_rows: list[dict], selected_ids: list[str]) -> list[dict]:
    """Step 28, selection-driven: fits exactly the eligible/degraded rows
    the user checked (by "Model::Variant" id) on the eligibility screen,
    with no automatic top-N cap. Still excludes the benchmark (never a
    candidate) and anything disqualified/disabled (a checkbox can't
    resurrect a row the gate already rejected). Ordered by the step 20F
    rank purely for display -- selection, not ranking, decides membership
    here."""
    selected_set = set(selected_ids)
    competing = [r for r in eligibility_rows if r["status"] in ("eligible", "degraded") and r["model"] != BENCHMARK]
    chosen = [r for r in competing if f"{r['model']}::{r['variant']}" in selected_set]
    return sorted(chosen, key=lambda r: (r["rank"] if r["rank"] is not None else 999))


# ============================================================== step 29: classical fits
def fit_forecast_seasonal_naive(train: pd.Series, m: int, h: int) -> ForecastResult:
    """Repeats the last full cycle, keeping seasonal PHASE intact.

    This used to `dropna()` first and take the last m surviving values. On
    a series with a recording outage that silently rotates the forecast:
    a clean Mon-Sun series predicts [Mon..Sun], but with the final three
    days missing it predicted [Thu, Fri, Sat, Sun, Mon, Tue, Wed] --
    Thursday's level applied to Monday. Dropping a row deletes the slot
    rather than holding it open, so everything after it shifts.

    Positions are preserved instead, and a NaN inside the last cycle is
    filled from the same phase one cycle earlier (the previous Monday for
    a missing Monday), which is what seasonal naive means in the first
    place. This matters more than a candidate model would: seasonal naive
    is the benchmark every MASE and skill score is measured against.
    """
    arr = pd.to_numeric(train, errors="coerce").to_numpy(dtype=float)
    observed = arr[~np.isnan(arr)]
    if len(observed) == 0:
        mean = np.zeros(h)
        return ForecastResult(mean, mean, mean, {"method": "seasonal_naive", "note": "no observed values"})
    m = m if m >= 1 and len(arr) >= m else 1

    last_cycle = arr[-m:].copy()
    for i in range(m):
        if np.isnan(last_cycle[i]):
            j = len(arr) - m + i - m  # same phase, one cycle back
            while j >= 0 and np.isnan(arr[j]):
                j -= m
            last_cycle[i] = arr[j] if j >= 0 else float(np.mean(observed))

    mean = np.array([last_cycle[i % m] for i in range(h)], dtype=float)
    if len(arr) > m:
        diffs = arr[m:] - arr[:-m]
        std = float(np.nanstd(diffs)) if np.isfinite(diffs).any() else 0.0
    else:
        std = 0.0
    return ForecastResult(
        mean, mean - 1.96 * std, mean + 1.96 * std, {"method": "seasonal_naive"},
        # No estimator exists -- the whole model is the last cycle and the
        # seasonal-difference spread. Serialised as numbers, so a bundle
        # carries no pickle and no version risk (spec 35.7).
        fitted={"kind": "seasonal_naive", "m": int(m),
                "last_cycle": [float(v) for v in last_cycle], "std": std},
    )


def _contiguous(train: pd.Series) -> pd.Series:
    """Numeric series on a clean 0..n-1 index, gaps left as NaN.

    `dropna()` used to be the first line of every classical fitter, which
    did two bad things at once: it deleted the period rather than holding
    its slot (so everything after a gap shifted), and it left a
    non-contiguous index that statsmodels refuses to forecast from --
    "No supported index is available" -- so ETS/ARIMA/SARIMA raised
    outright on any series with a recording outage and disappeared from
    the results table via the caller's broad except."""
    return pd.to_numeric(train, errors="coerce").reset_index(drop=True)


def _fill_gaps_keeping_phase(series: pd.Series, m: int) -> pd.Series:
    """Impute gaps *in place* on the time axis, for fitters that cannot
    take NaN at all (ExponentialSmoothing returns a NaN forecast).

    Prefers the same phase one cycle back -- a missing Monday takes the
    previous Monday -- then linear interpolation, then the nearest
    observed value. Deleting the row is never an option here: the whole
    point is that period still happened."""
    arr = series.to_numpy(dtype=float).copy()
    if not np.isnan(arr).any():
        return pd.Series(arr)
    if m > 1:
        for i in np.flatnonzero(np.isnan(arr)):
            j = i - m
            while j >= 0 and np.isnan(arr[j]):
                j -= m
            if j >= 0:
                arr[i] = arr[j]
    filled = pd.Series(arr).interpolate(limit_direction="both")
    if filled.isna().any():  # nothing observed at all
        filled = filled.fillna(0.0)
    return filled


def fit_forecast_ets(train: pd.Series, m: int, h: int, variant: str | None = None,
                     config: dict | None = None) -> ForecastResult:
    """`variant` pins which of the two eligibility-screen ETS rows this
    call is for ("nonseasonal, damped" vs "seasonal") -- without it, both
    rows ran the identical unconstrained AICc search and silently returned
    identical results. "seasonal" must include a seasonal term; anything
    else must not, so the two rows can actually diverge."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    # ExponentialSmoothing returns a NaN forecast if handed NaN, so gaps
    # are imputed on the spot rather than deleted.
    y = _fill_gaps_keeping_phase(_contiguous(train), m)
    n = len(y)
    # Positivity is only a requirement for multiplicative seasonal/trend,
    # which this search never offers (only "add" is ever tried below) --
    # a stray `(y > 0).all()` guard here used to silently disable the
    # "seasonal" variant for any fold whose window touched a zero or
    # negative value, making it collapse back to nonseasonal regardless
    # of what was requested.
    can_seasonal = m > 1 and n >= 2 * m
    if variant == "seasonal":
        seasonal_options: list[str | None] = ["add"] if can_seasonal else [None]
    else:
        seasonal_options = [None]
    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # `config` pins the AICc search's outcome, supplied by the rolling
        # walk after its first origin. Same argument as ARIMA's `order`:
        # the search is ~5 fits where one will do, and a row labelled
        # "Holt, damped" should describe every origin behind it.
        if config is not None:
            try:
                fit = ExponentialSmoothing(
                    y, trend=config["trend"], damped_trend=config["damped"], seasonal=config["seasonal"],
                    seasonal_periods=m if config["seasonal"] else None, initialization_method="estimated",
                ).fit()
                best = (fit.aicc, fit, dict(config))
            except Exception:  # noqa: BLE001 - fall back to the search below
                best = None
        for trend in ([] if best is not None else (None, "add")):
            for damped in ((False,) if trend is None else (False, True)):
                for seasonal in seasonal_options:
                    try:
                        fit = ExponentialSmoothing(
                            y, trend=trend, damped_trend=damped, seasonal=seasonal,
                            seasonal_periods=m if seasonal else None, initialization_method="estimated",
                        ).fit()
                        aicc = fit.aicc
                        if np.isfinite(aicc) and (best is None or aicc < best[0]):
                            best = (aicc, fit, {"trend": trend, "damped": damped, "seasonal": seasonal})
                    except Exception:
                        continue
        if best is None:
            fit = ExponentialSmoothing(y, initialization_method="estimated").fit()
            best = (getattr(fit, "aicc", float("nan")), fit, {"trend": None, "damped": False, "seasonal": None})
    aicc, fit, config = best
    mean = np.asarray(fit.forecast(h))
    lower, upper = _ets_interval(fit, mean, h)
    # Both the `can_seasonal` guard above and the `best is None` fallback
    # can hand back a model with no seasonal term at all -- and the
    # nonseasonal variant's own search frequently settles on exactly that
    # same bare SES, so a silently-degraded "seasonal" row comes out
    # byte-identical to the nonseasonal one with nothing saying why.
    # Record what was actually fit, and whether it matched the request.
    degraded = variant == "seasonal" and config["seasonal"] is None
    reason = None
    if degraded:
        if m <= 1:
            reason = f"no seasonal period to fit (m={m})"
        elif n < 2 * m:
            reason = f"fold window too short: n={n} < 2m={2 * m}"
        else:
            reason = "no seasonal fit converged"
    return ForecastResult(
        mean, lower, upper,
        {
            "aicc": round(float(aicc), 2) if np.isfinite(aicc) else None,
            "config": config,
            "label": _ets_label(config),
            "degraded": degraded,
            "degraded_reason": reason,
        },
        fitted={"kind": "statsmodels_ets", "estimator": fit, "config": config,
                "seasonal_periods": int(m) if config["seasonal"] else None},
    )


def _ets_interval(fit, mean: np.ndarray, h: int, n_sims: int = 400, seed: int = 0):
    """ETS prediction interval that actually widens with the horizon.

    `mean +/- 1.96 * std(fit.resid)` -- what this used to do -- is a flat
    band: identical width at step 1 and step 200. That understates a
    long-horizon forecast badly, and it showed up as ETS under-covering
    (0.85-0.86) on early folds while ARIMA/SARIMA, which get proper
    widening intervals from statsmodels' `conf_int`, sat at 0.97.

    `simulate()` bootstraps whole forecast paths from the fitted state, so
    the spread grows with the horizon the way the model actually implies.
    Falls back to the flat band only if simulation is unavailable."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            np.random.seed(seed)
            sims = np.asarray(fit.simulate(h, repetitions=n_sims, error="add", random_errors="bootstrap"))
        if sims.ndim == 3:
            sims = sims.reshape(h, -1)
        if sims.shape[0] == h and sims.shape[-1] > 1:
            return np.percentile(sims, 2.5, axis=-1), np.percentile(sims, 97.5, axis=-1)
    except Exception:  # noqa: BLE001 - simulation is an improvement, never a requirement
        pass
    resid_std = float(np.std(fit.resid)) if len(getattr(fit, "resid", [])) else 0.0
    return mean - 1.96 * resid_std, mean + 1.96 * resid_std


def _ets_label(config: dict) -> str:
    parts = []
    if config.get("trend"):
        parts.append("damped trend" if config.get("damped") else "trend")
    if config.get("seasonal"):
        parts.append("seasonal")
    return "ETS(" + (" + ".join(parts) if parts else "level only") + ")"


def _differencing_order(y: pd.Series) -> int:
    """d from ADF + KPSS agreement: both reading "already stationary"
    keeps d=0; anything else differences once. Bounded at d<=1 -- chasing
    d=2 on a short series overfits the differencing choice itself."""
    from statsmodels.tsa.stattools import adfuller, kpss

    try:
        adf_p = adfuller(y, autolag="AIC", result_object=False)[1]
    except Exception:
        adf_p = 1.0
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kpss_p = kpss(y, nlags="auto")[1]
    except Exception:
        kpss_p = 0.0
    adf_says_stationary = adf_p < 0.05
    kpss_says_stationary = kpss_p >= 0.05
    return 0 if (adf_says_stationary and kpss_says_stationary) else 1


def fit_forecast_arima(train: pd.Series, h: int, order: tuple | None = None) -> ForecastResult:
    """`order` pins (p, d, q) instead of searching for it.

    The rolling walk supplies it after the first origin. Two reasons, and
    the second matters more than the speed:

    1. The AIC search is 8-9 fits where one will do, and it was being
       re-run at every origin -- about 85% of this model's cost in a walk
       (measured: 1.19s per origin with the search, 0.16s without).
    2. A walk that re-picks its order every origin is not one model being
       measured, it is up to sixty. The step 30 row prints a single label
       (`ARIMA(2,1,2)`), the interval is sized once on the fixed-model
       argument, and the bundle exported at step 35 ships exactly one
       order. Selecting once per window and re-estimating the coefficients
       at each origin is what all three of those already assume.
    """
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.arima.model import ARIMA

    # The Kalman filter treats NaN as a genuinely missing observation, so
    # the gap is kept open rather than closed. ADF/KPSS can't, hence the
    # dropna for the differencing test only.
    y = _contiguous(train)
    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if order is not None:
            d = int(order[1])
            try:
                fit = ARIMA(y, order=tuple(order)).fit()
                best = (fit.aic, fit, tuple(order))
            except Exception:  # noqa: BLE001 - fall back to the search below
                best = None
        else:
            d = _differencing_order(y.dropna().reset_index(drop=True))
        if best is None:
            d = _differencing_order(y.dropna().reset_index(drop=True))
            for p in range(3):
                for q in range(3):
                    if p == 0 and q == 0 and d == 0:
                        continue
                    try:
                        fit = ARIMA(y, order=(p, d, q)).fit()
                        if np.isfinite(fit.aic) and (best is None or fit.aic < best[0]):
                            best = (fit.aic, fit, (p, d, q))
                    except Exception:
                        continue
        if best is None:
            fit = ARIMA(y, order=(0, d, 0)).fit()
            best = (fit.aic, fit, (0, d, 0))
        aic, fit, order = best
        fc = fit.get_forecast(h)
        mean = np.asarray(fc.predicted_mean)
        ci = fc.conf_int(alpha=0.05)
        lower, upper = np.asarray(ci.iloc[:, 0]), np.asarray(ci.iloc[:, 1])
        lb_p = None
        try:
            lb = acorr_ljungbox(fit.resid, lags=[min(10, max(1, len(fit.resid) - 1))], return_df=True)
            lb_p = round(float(lb["lb_pvalue"].iloc[0]), 4)
        except Exception:
            pass
    return ForecastResult(mean, lower, upper, {"order": order, "aic": round(float(aic), 2), "ljung_box_p": lb_p,
                                                "label": f"ARIMA{order}"},
                          fitted={"kind": "statsmodels_arima", "estimator": fit, "order": order})


def fit_forecast_sarima(train: pd.Series, m: int, h: int, seasonal_strength: str | None = None,
                        order: tuple | None = None, seasonal_order: tuple | None = None) -> ForecastResult:
    """`order`/`seasonal_order` pin the structure instead of searching.

    Same reasoning as ARIMA, and the arithmetic is starker: this search is
    up to 3x3x2x2 candidate fits, every one of them a SARIMAX on the full
    window, re-run at every origin of the walk."""
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    y = _contiguous(train)
    d = _differencing_order(y.dropna().reset_index(drop=True))
    D = 1 if seasonal_strength == "strong" else 0
    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if order is not None and seasonal_order is not None:
            try:
                fit = SARIMAX(y, order=tuple(order), seasonal_order=tuple(seasonal_order),
                              enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
                best = (fit.aic, fit, tuple(order), tuple(seasonal_order))
            except Exception:  # noqa: BLE001 - fall back to the search below
                best = None
        for p in ([] if best is not None else range(3)):
            for q in range(3):
                for P in range(2):
                    for Q in range(2):
                        # Every candidate must carry at least one nonzero
                        # seasonal term (P, Q, or D). Without this, weak
                        # seasonal_strength (D=0) plus an AIC-best pick of
                        # P=Q=0 lets SARIMA's search land on a purely
                        # non-seasonal order -- at that point it's not
                        # answering "does seasonality help", it's just a
                        # slower, duplicate ARIMA fit on the same data.
                        if P == 0 and Q == 0 and D == 0:
                            continue
                        try:
                            fit = SARIMAX(
                                y, order=(p, d, q), seasonal_order=(P, D, Q, m),
                                enforce_stationarity=False, enforce_invertibility=False,
                            ).fit(disp=False)
                            if np.isfinite(fit.aic) and (best is None or fit.aic < best[0]):
                                best = (fit.aic, fit, (p, d, q), (P, D, Q, m))
                        except Exception:
                            continue
        if best is None:
            # Fallback still tries to honour "at least one seasonal term"
            # (P=1) before giving up and returning a plain order -- better
            # than silently emitting a non-seasonal SARIMA even here.
            for seasonal_order in ((1, D, 0, m), (0, D, 0, m)):
                try:
                    fit = SARIMAX(y, order=(0, d, 0), seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
                    best = (fit.aic, fit, (0, d, 0), seasonal_order)
                    break
                except Exception:
                    continue
        aic, fit, order, seasonal_order = best
        fc = fit.get_forecast(h)
        mean = np.asarray(fc.predicted_mean)
        ci = fc.conf_int(alpha=0.05)
        lower, upper = np.asarray(ci.iloc[:, 0]), np.asarray(ci.iloc[:, 1])
        lb_p = None
        try:
            lb = acorr_ljungbox(fit.resid, lags=[min(10, max(1, len(fit.resid) - 1))], return_df=True)
            lb_p = round(float(lb["lb_pvalue"].iloc[0]), 4)
        except Exception:
            pass
    return ForecastResult(mean, lower, upper, {"order": order, "seasonal_order": seasonal_order, "aic": round(float(aic), 2), "ljung_box_p": lb_p,
                                                "label": f"SARIMA{order}x{seasonal_order}"},
                          fitted={"kind": "statsmodels_sarimax", "estimator": fit,
                                  "order": order, "seasonal_order": seasonal_order})


# ---------------------------------------------------------- Croston / SBA / TSB
def _croston_core(y: np.ndarray, alpha: float) -> tuple[float, float]:
    """NaN means "not recorded", which is not the same as zero demand. An
    unrecorded period still advances the inter-demand clock (time passed)
    but is never itself a demand event, and never contributes a size."""
    observed = np.nan_to_num(y, nan=0.0)
    nonzero_idx = np.flatnonzero((observed != 0) & ~np.isnan(y))
    if len(nonzero_idx) == 0:
        return 0.0, 1.0
    size = float(y[nonzero_idx[0]])
    interval = float(nonzero_idx[0] + 1)
    last_idx = nonzero_idx[0]
    for idx in nonzero_idx[1:]:
        q = idx - last_idx
        size = size + alpha * (float(y[idx]) - size)
        interval = interval + alpha * (q - interval)
        last_idx = idx
    return size, interval


def _tsb_core(y: np.ndarray, alpha: float, beta: float) -> tuple[float, float]:
    """TSB updates the occurrence probability EVERY period, which is what
    makes reading an unrecorded period as a zero actively harmful: it
    drives the probability down as though absence of a record were
    evidence of non-occurrence. Unrecorded periods are skipped entirely
    here -- they carry no information either way -- and the seed uses
    observed periods only."""
    seen = y[~np.isnan(y)] if len(y) else y
    prob = float((seen != 0).mean()) if len(seen) else 0.0
    size = 0.0
    have_first = False
    for v in y:
        if np.isnan(v):
            continue
        occurred = v != 0
        if occurred and not have_first:
            size = float(v)
            have_first = True
        elif occurred:
            size = size + alpha * (float(v) - size)
        prob = prob + beta * ((1.0 if occurred else 0.0) - prob)
    return size, prob


def _bootstrap_interval(rates_fn, y: np.ndarray, h: int, n_boot: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Croston/SBA/TSB have no analytical likelihood, so no analytical
    interval -- bootstrap the demand-size and inter-demand-interval
    distributions directly, per spec, rather than faking a normal CI."""
    # `NaN != 0` is True, so an unrecorded period would otherwise land in
    # the demand-size pool and turn every resampled mean into NaN.
    is_demand = (y != 0) & ~np.isnan(y)
    nonzero = y[is_demand]
    idx = np.flatnonzero(is_demand)
    intervals = np.diff(idx) if len(idx) > 1 else np.array([1.0])
    if len(nonzero) < 2:
        rate = rates_fn(nonzero.mean() if len(nonzero) else 0.0, 1.0)
        return np.full(h, rate), np.full(h, rate)
    rng = np.random.default_rng(seed)
    rates = []
    for _ in range(n_boot):
        sizes_bs = rng.choice(nonzero, size=len(nonzero), replace=True)
        intervals_bs = rng.choice(intervals, size=len(intervals), replace=True)
        rates.append(rates_fn(float(sizes_bs.mean()), float(intervals_bs.mean()) if len(intervals_bs) else 1.0))
    rates = np.array(rates)
    return np.full(h, np.percentile(rates, 2.5)), np.full(h, np.percentile(rates, 97.5))


def fit_forecast_croston(train: pd.Series, h: int, variant: str = "croston", alpha: float = 0.1) -> ForecastResult:
    y = pd.to_numeric(train, errors="coerce").to_numpy(dtype=float)
    size, interval = _croston_core(y, alpha)
    rate = (size / interval) if interval else 0.0
    if variant == "sba":
        rate *= (1 - alpha / 2)
    lower, upper = _bootstrap_interval(
        lambda s, i: (s / i if i else 0.0) * (1 - alpha / 2 if variant == "sba" else 1.0), y, h,
    )
    return ForecastResult(
        np.full(h, rate), lower, upper,
        {"alpha": alpha, "variant": variant, "size": round(size, 4), "interval": round(interval, 4)},
        # A parameter set, not an object (spec 35.7). The interval is a
        # bootstrap around a flat rate, so its half-width is constant and
        # travels as one number rather than a re-run of the bootstrap.
        fitted={"kind": "croston", "variant": variant, "alpha": float(alpha),
                "size": float(size), "interval": float(interval), "rate": float(rate),
                "half_width": float(np.mean(np.asarray(upper) - np.asarray(lower)) / 2.0)},
    )


def fit_forecast_tsb(train: pd.Series, h: int, alpha: float = 0.1, beta: float = 0.1) -> ForecastResult:
    y = pd.to_numeric(train, errors="coerce").to_numpy(dtype=float)
    size, prob = _tsb_core(y, alpha, beta)
    rate = size * prob
    lower, upper = _bootstrap_interval(lambda s, i: s * prob, y, h)
    return ForecastResult(
        np.full(h, rate), lower, upper,
        {"alpha": alpha, "beta": beta, "size": round(size, 4), "prob": round(prob, 4)},
        fitted={"kind": "tsb", "alpha": float(alpha), "beta": float(beta),
                "size": float(size), "prob": float(prob), "rate": float(rate),
                "half_width": float(np.mean(np.asarray(upper) - np.asarray(lower)) / 2.0)},
    )


# ---------------------------------------------------------- Prophet
def fit_forecast_prophet(
    train_dates: pd.Series, train_values: pd.Series, h: int, frequency_label: str,
    seasonality_mode: str = "additive", changepoint_prior_scale: float = 0.05,
    holidays_df: pd.DataFrame | None = None, params: dict | None = None,
) -> ForecastResult:
    from prophet import Prophet

    # Step 31's tuned draw overrides the step 29 defaults; `seasonality_mode`
    # arrives either from step 18's assessment (base) or from the search.
    params = params or {}
    seasonality_mode = params.get("seasonality_mode", seasonality_mode)
    changepoint_prior_scale = params.get("changepoint_prior_scale", changepoint_prior_scale)

    freq_alias = FREQUENCY_TO_PANDAS_ALIAS.get(frequency_label, "D")
    df = pd.DataFrame({"ds": pd.to_datetime(train_dates.to_numpy()), "y": pd.to_numeric(train_values, errors="coerce").to_numpy()}).dropna()
    # coverage_95() grades every model against a 95% band; Prophet defaults
    # to 80% (interval_width=0.8) which would fail that check even on a
    # well-calibrated fit, so it's pinned to match what's being measured.
    kwargs = {"seasonality_mode": seasonality_mode, "changepoint_prior_scale": changepoint_prior_scale, "interval_width": 0.95}
    if "seasonality_prior_scale" in params:
        kwargs["seasonality_prior_scale"] = params["seasonality_prior_scale"]
    if "changepoint_range" in params:
        kwargs["changepoint_range"] = params["changepoint_range"]
    if holidays_df is not None and len(holidays_df):
        kwargs["holidays"] = holidays_df
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = Prophet(**kwargs)
        model.fit(df)
        future = model.make_future_dataframe(periods=h, freq=freq_alias, include_history=False)
        fc = model.predict(future)
    return ForecastResult(
        fc["yhat"].to_numpy(), fc["yhat_lower"].to_numpy(), fc["yhat_upper"].to_numpy(),
        {"changepoint_prior_scale": changepoint_prior_scale, "seasonality_mode": seasonality_mode,
         "label": f"Prophet(cps={changepoint_prior_scale:g}, {seasonality_mode})"},
        # Prophet does not pickle reliably across versions; the bundle
        # serialises it with prophet.serialize (spec 35.7), which needs
        # the model object itself.
        fitted={"kind": "prophet", "estimator": model, "freq_alias": freq_alias,
                "kwargs": {k: v for k, v in kwargs.items() if k != "holidays"},
                "has_holidays": bool(holidays_df is not None and len(holidays_df))},
    )


# ---------------------------------------------------------- ML family (reuses Phase F's real feature functions)
def _build_ml_features(
    dates: pd.Series, target: pd.Series, regressors_df: pd.DataFrame, train_row_count: int,
    shift_amount: int, m: int, frequency_label: str, country: str, subdiv: str | None,
    known_ahead_cols: list[str], family: str,
    detrending_mode: str, trend_strength: float, trend_threshold: float,
    feature_budget: int, predict_step: int = 1, transformers: FoldTransformers | None = None,
    force_features: list[str] | None = None, imputation_overrides: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, list[str], FoldTransformers]:
    """One horizon-step's worth of fold features, built with the exact
    same real functions Phase F's screen uses -- generate, clean, prune
    (+VIF for linear), select, all fitted on this fold's train rows only.

    `predict_step` is which row past the train/validation boundary to
    predict (1 = the row immediately after train). For the direct
    strategy this must equal `shift_amount` (the model trained on lag>=i
    features has to predict the row i steps past the forecast origin, not
    always the very next row) -- passing them separately rather than
    conflating "how far back the lags reach" with "how far forward we're
    predicting" is what fixes that."""
    transformers = transformers or FoldTransformers()

    # Step 15's imputation plans, finally applied rather than only drawn.
    # Fitted on this window's train rows (mean for symmetric numerics,
    # median for skewed, mode for booleans/categoricals) and applied to
    # the whole window, so a later row never sets the value it is filled
    # with. Columns the planner declined to fill stay NaN; `clean_features`
    # still median-fills the ENGINEERED features downstream, which is a
    # different and narrower job.
    if len(regressors_df.columns):
        if transformers.imputer is None:
            transformers.imputer = fit_feature_imputer(
                regressors_df.iloc[:train_row_count], overrides=imputation_overrides
            )
        regressors_df = apply_feature_imputer(regressors_df, transformers.imputer)

    cal_df, _ = generate_calendar_features(dates, frequency_label)
    hol_df, _ = generate_holiday_features(dates, frequency_label, country, subdiv)
    lags, _, _ = target_lag_plan(shift_amount, m, "direct", max(0, train_row_count - 1))
    lag_df, _ = generate_target_lag_features(target, lags)
    roll_df, _ = generate_rolling_expanding_diff_features(target, shift_amount, m)
    exog_df, _ = generate_exogenous_features(regressors_df, known_ahead_cols, [])

    detrend_df = pd.DataFrame(index=dates.index)
    if family == "tree":
        should = detrending_mode == "forced" or (detrending_mode == "auto" and trend_strength > trend_threshold)
        if should:
            if transformers.detrend is not None:
                # Already fitted for this model: evaluate the stored line
                # across however many rows this call covers rather than
                # re-estimating it.
                intercept, slope = transformers.detrend
                t = np.arange(len(target), dtype=float)
                detrend_df["residual_from_trend"] = target - (intercept + slope * t)
            else:
                resid, dt = apply_detrending(target, trend_strength, detrending_mode, trend_threshold, train_row_count=train_row_count)
                if resid is not None:
                    detrend_df["residual_from_trend"] = resid
                    transformers.detrend = (float(dt.intercept), float(dt.slope))

    candidate_df = pd.concat([cal_df, hol_df, lag_df, roll_df, exog_df, detrend_df], axis=1)
    windows = rolling_windows_for(m)
    max_structural_lag = min(train_row_count, max([*lags, *[w + shift_amount for w in windows], shift_amount + 1, 0]))
    if len(candidate_df.columns):
        cleaned_df, clean_meta = clean_features(
            candidate_df, max_structural_lag, train_row_count, medians=transformers.feature_medians
        )
        if transformers.feature_medians is None:
            transformers.feature_medians = clean_meta["imputed_medians"]
    else:
        cleaned_df, clean_meta = candidate_df, {"dropped_head_rows": 0}
    rows_dropped = min(max_structural_lag, len(candidate_df))
    cleaned_train_row_count = max(0, train_row_count - rows_dropped)
    target_cleaned = target.iloc[rows_dropped:].reset_index(drop=True)
    cleaned_df = cleaned_df.reset_index(drop=True)

    train_slice = cleaned_df.iloc[:cleaned_train_row_count]
    if len(cleaned_df.columns):
        pruned_train, _ = prune_features(train_slice, family)
        if family == "linear" and len(pruned_train.columns) >= 3:
            pruned_train, _ = prune_vif(pruned_train)
    else:
        pruned_train = train_slice

    if force_features is not None:
        # The recursive strategy fits ONE model and then steps forward,
        # rebuilding features on a window that grows by one predicted row
        # each step. Re-running prune/select on that growing window can
        # legitimately land on a different column set than the model was
        # trained with, and handing those columns to `.predict` raises
        # "X has 18 features, but Ridge is expecting 20". So the training
        # call's selection is passed back in and reused verbatim.
        selected = list(force_features)
        # `reindex` rather than `[]` so a name that somehow isn't in this
        # window yields a NaN column instead of a KeyError. Feature
        # generation is deterministic by name, so this is a guard, not an
        # expected path; 0.0 keeps the matrix finite if it ever fires.
        X_full = cleaned_df.reindex(columns=selected).fillna(0.0)
    else:
        pruned_full = cleaned_df[pruned_train.columns]
        selected, _ = select_features(pruned_train, target_cleaned.iloc[:cleaned_train_row_count], feature_budget)
        X_full = pruned_full[selected]
    y_full = target_cleaned
    predict_pos = train_row_count + predict_step - 1 - rows_dropped
    X_pred = X_full.iloc[predict_pos:predict_pos + 1] if 0 <= predict_pos < len(X_full) else X_full.iloc[0:0]

    X_train = X_full.iloc[:cleaned_train_row_count]
    y_train = y_full.iloc[:cleaned_train_row_count]
    # `clean_features` imputes the FEATURES, but the target keeps its NaN,
    # and sklearn/xgboost reject an unlabelled row outright ("Input y
    # contains NaN") -- so every ML model failed on a series with a
    # recording outage. A row whose label is unknown genuinely can't be
    # learned from, so it's dropped from the training matrix. That is not
    # the same as dropping it from the series: features were already
    # built on the full positional array, so lags and rolling windows for
    # every other row still reach back to the right periods.
    labelled = y_train.notna().to_numpy()
    if not labelled.all():
        X_train, y_train = X_train[labelled], y_train[labelled]

    # Fitted on the training matrix actually handed to .fit(), then applied
    # unchanged to the prediction row -- the prediction row never
    # contributes to the mean/std it is scaled by. `scaler` is supplied by
    # the recursive strategy, which fits one model up front and then has to
    # keep feeding it rows on that same model's scale; refitting per step
    # would hand the model inputs it was never trained on.
    if family == "linear":
        if transformers.scaler is None and len(X_train):
            transformers.scaler = _fit_feature_scaler(X_train)
        if transformers.scaler is not None:
            X_train = _apply_feature_scaler(X_train, transformers.scaler)
            X_pred = _apply_feature_scaler(X_pred, transformers.scaler)
    return X_train, y_train, X_pred, selected, transformers


def linear_params(variant: str | None, params: dict | None) -> dict:
    """The params a linear fit runs with: the variant names the estimator.

    Kept out of the tuned params on purpose -- a search over Ridge's alpha
    must not be able to wander into Lasso -- so it is added at the point
    of fitting, from the row the fit belongs to."""
    out = dict(params or {})
    if variant in ("ols", "ridge", "lasso"):
        out["penalty"] = variant
    if out.get("penalty") == "ols":
        out.pop("alpha", None)   # nothing to regularise
    return out


def _make_ml_estimator(model_name: str, params: dict | None = None):
    params = params or {}
    if model_name == "Linear/Ridge/Lasso":
        # `penalty` comes from the row's variant (see `linear_params`). A
        # missing one means Ridge, which is what every linear fit was
        # before the three became separate models -- so an older caller
        # or a bundle built then gets the estimator it always got.
        penalty = params.get("penalty", "ridge")
        if penalty == "ols":
            from sklearn.linear_model import LinearRegression
            return LinearRegression()
        if penalty == "lasso":
            from sklearn.linear_model import Lasso
            # Coordinate descent on standardised features; the default
            # 1000 iterations stops short on small alphas.
            return Lasso(alpha=params.get("alpha", 1.0), max_iter=20000)
        from sklearn.linear_model import Ridge
        return Ridge(alpha=params.get("alpha", 1.0))
    if model_name == "RandomForest":
        from sklearn.ensemble import RandomForestRegressor
        # n_jobs=-1: 200 trees are embarrassingly parallel and were being
        # grown on one core. Under the rolling-origin walk this model is
        # refit at every origin, so the single-threaded default was the
        # largest single cost in the whole run.
        return RandomForestRegressor(
            n_estimators=200, max_depth=params.get("max_depth"), min_samples_leaf=params.get("min_samples_leaf", 1),
            max_features=params.get("max_features", "sqrt"), random_state=0, n_jobs=-1,
        )
    if model_name == "XGBoost":
        from xgboost import XGBRegressor
        return XGBRegressor(
            n_estimators=params.get("n_estimators", 200), learning_rate=params.get("learning_rate", 0.1),
            max_depth=params.get("max_depth", 4), subsample=params.get("subsample", 1.0),
            colsample_bytree=params.get("colsample_bytree", 1.0), min_child_weight=params.get("min_child_weight", 1),
            random_state=0, verbosity=0, n_jobs=-1,
        )
    if model_name == "LightGBM":
        from lightgbm import LGBMRegressor
        # verbose=-1: LightGBM prints a warning per fit when a leaf cannot
        # be split, which on a rolling-origin walk is thousands of lines of
        # noise for a condition that is expected on short windows.
        return LGBMRegressor(
            n_estimators=params.get("n_estimators", 200), learning_rate=params.get("learning_rate", 0.1),
            num_leaves=params.get("num_leaves", 31), max_depth=params.get("max_depth", -1),
            min_child_samples=params.get("min_child_samples", 20),
            subsample=params.get("subsample", 1.0), colsample_bytree=params.get("colsample_bytree", 1.0),
            random_state=0, n_jobs=-1, verbose=-1,
        )
    if model_name == "CatBoost":
        from catboost import CatBoostRegressor
        # allow_writing_files=False: CatBoost otherwise drops a
        # `catboost_info/` directory beside the working directory on every
        # fit, which on this walk means one per origin per fold.
        return CatBoostRegressor(
            iterations=params.get("iterations", 200), learning_rate=params.get("learning_rate", 0.1),
            depth=params.get("depth", 6), l2_leaf_reg=params.get("l2_leaf_reg", 3.0),
            random_seed=0, verbose=0, allow_writing_files=False, thread_count=-1,
        )
    raise ValueError(f"unknown ML model {model_name}")


@dataclass
class FoldTransformers:
    """Everything fitted on one window's train rows that a later call may
    need to REUSE rather than refit. The recursive strategy fits one model
    and then steps forward over a growing window; refitting per step would
    quietly hand that model inputs on a scale, and with fills, it never saw."""
    scaler: dict[str, tuple[float, float]] | None = None
    imputer: FeatureImputer | None = None
    # Engineered-feature fill values, frozen at the training fit. Without
    # this `clean_features` re-derived them on each recursive step's growing
    # frame, so the transform was never actually fixed.
    feature_medians: dict[str, float] | None = None
    # The detrending line, frozen the same way and for the same reason.
    # `apply_detrending` fits on the leading `train_row_count` rows, and
    # the recursive strategy grows that count by one PREDICTED row per
    # step -- so the trend the model was trained against was being re-fit
    # underneath it, partly on its own output. Stored as (intercept,
    # slope) and reused verbatim once set.
    detrend: tuple[float, float] | None = None


def _fit_feature_scaler(X_train: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Per-column mean/std taken from this window's TRAIN rows only -- the
    same fit-on-train, apply-to-later-rows discipline the medians and the
    detrending line already follow.

    Linear family only. Ridge's L2 penalty is scale dependent: unscaled, a
    feature measured in thousands is effectively unregularised while one
    on 0-1 gets crushed, so the penalty ends up distributed by accident of
    units rather than by evidence. Trees are invariant to any monotone
    rescaling, so scaling them would cost runtime and change nothing."""
    scaler: dict[str, tuple[float, float]] = {}
    for col in X_train.columns:
        v = pd.to_numeric(X_train[col], errors="coerce")
        if not v.notna().any():
            scaler[col] = (0.0, 1.0)
            continue
        mu = float(v.mean())
        sd = float(v.std(ddof=0))
        # A column constant across the train rows has no spread to divide
        # by -- dividing anyway yields inf/NaN and kills the whole fit, so
        # it passes through centred only. Pruning removes most of these
        # already; this covers the one that is constant on train and
        # varies later.
        scaler[col] = (mu, sd if sd > 0 else 1.0)
    return scaler


def _apply_feature_scaler(X: pd.DataFrame, scaler: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """Transform only -- never fits. A column absent from `scaler` passes
    through untouched rather than being silently centred on itself."""
    if not len(X.columns):
        return X
    out = X.copy()
    for col in out.columns:
        mu, sd = scaler.get(col, (0.0, 1.0))
        out[col] = (pd.to_numeric(out[col], errors="coerce") - mu) / sd
    return out


def _oos_resid_std(model_name: str, X_train: pd.DataFrame, y_train: pd.Series, params: dict | None) -> float:
    """Residual std for the prediction interval, estimated out-of-fold via
    TimeSeriesSplit rather than from the model's own training-fit
    residuals. RandomForest/XGBoost can nearly memorize a training fold,
    so an in-sample residual understates true uncertainty by an order of
    magnitude -- this is what widens the interval back to something the
    coverage check can actually pass. Falls back to the (flagged-as-
    approximate) in-sample residual only when there's too little data for
    even one time-ordered split."""
    from sklearn.model_selection import TimeSeriesSplit

    X, y = X_train.to_numpy(), y_train.to_numpy()
    n = len(X)
    n_splits = min(3, n - 1)
    oos_resid: list[float] = []
    if n_splits >= 2:
        for train_idx, test_idx in TimeSeriesSplit(n_splits=n_splits).split(X):
            if len(train_idx) == 0 or len(test_idx) == 0:
                continue
            m = _make_ml_estimator(model_name, params)
            m.fit(X[train_idx], y[train_idx])
            oos_resid.extend((y[test_idx] - m.predict(X[test_idx])).tolist())
    if oos_resid:
        return float(np.std(oos_resid))
    model = _make_ml_estimator(model_name, params)
    model.fit(X, y)
    return float(np.std(y - model.predict(X)))


def fit_forecast_ml_direct(
    model_name: str, dates: pd.Series, target: pd.Series, regressors_df: pd.DataFrame, train_row_count: int,
    h: int, m: int, frequency_label: str, country: str, subdiv: str | None, known_ahead_cols: list[str],
    detrending_mode: str, trend_strength: float, trend_threshold: float, feature_budget: int,
    params: dict | None = None, with_intervals: bool = True, imputation_overrides: dict[str, str] | None = None,
) -> ForecastResult:
    """Direct strategy: one model per horizon step, each with its own
    lag>=step features (never lag>=h for every step alike -- step i only
    ever uses lag>=i, which is what makes step i's own forecast valid).

    `with_intervals=False` skips the out-of-fold residual cross-validation
    that sizes the prediction interval. Step 31 ranks trials on MASE,
    which needs only the point forecast, and that CV is several extra fits
    per horizon step -- paying for it on every trial of every fold would
    dominate the tuning budget for nothing."""
    family = "linear" if model_name == "Linear/Ridge/Lasso" else "tree"
    means, resid_stds = [], []
    # One entry per horizon step, in step order. A step that fell back to
    # the train mean records estimator=None and the fallback value, so a
    # bundle replays the same fallback rather than silently skipping it.
    per_step: list[dict] = []
    for step in range(1, h + 1):
        X_train, y_train, X_pred, selected, transformers = _build_ml_features(
            dates, target, regressors_df, train_row_count, step, m, frequency_label, country, subdiv,
            known_ahead_cols, family, detrending_mode, trend_strength, trend_threshold, feature_budget,
            predict_step=step, imputation_overrides=imputation_overrides,
        )
        if X_train.empty or len(X_train.columns) == 0 or X_pred.empty:
            fallback = float(y_train.mean()) if len(y_train) else 0.0
            means.append(fallback)
            resid_stds.append(float(y_train.std()) if len(y_train) > 1 else 0.0)
            per_step.append({"step": step, "estimator": None, "features": [], "fallback": fallback,
                             "transformers": transformers})
            continue
        model = _make_ml_estimator(model_name, params)
        model.fit(X_train.to_numpy(), y_train.to_numpy())
        pred = float(model.predict(X_pred.to_numpy())[0])
        means.append(pred)
        resid_stds.append(_oos_resid_std(model_name, X_train, y_train, params) if with_intervals else 0.0)
        per_step.append({"step": step, "estimator": model, "features": list(selected), "fallback": None,
                         "transformers": transformers})
    mean = np.array(means)
    info = {"model": model_name, "strategy": "direct", "params": params or {}}
    fitted = {"kind": "ml_direct", "model": model_name, "family": family,
              "params": params or {}, "steps": per_step,
              "resid_stds": [float(v) for v in resid_stds]}
    if not with_intervals:
        return ForecastResult(mean, None, None, info, fitted=fitted)
    std = np.array(resid_stds)
    return ForecastResult(mean, mean - 1.96 * std, mean + 1.96 * std, info, fitted=fitted)


def fit_forecast_ml_recursive(
    model_name: str, dates: pd.Series, target: pd.Series, regressors_df: pd.DataFrame, train_row_count: int,
    h: int, m: int, frequency_label: str, country: str, subdiv: str | None, known_ahead_cols: list[str],
    detrending_mode: str, trend_strength: float, trend_threshold: float, feature_budget: int,
    params: dict | None = None, with_intervals: bool = True, imputation_overrides: dict[str, str] | None = None,
) -> ForecastResult:
    """Recursive strategy: one model (lag >= 1), stepped forward -- each
    prediction is appended to the working series so the next step's lag/
    rolling features see it as if it were observed. Errors compound by
    construction; that is the real trade-off, not a bug in this loop.

    `with_intervals=False` skips the interval's out-of-fold residual CV,
    for the same reason as the direct strategy: step 31 ranks on MASE."""
    family = "linear" if model_name == "Linear/Ridge/Lasso" else "tree"
    X_train, y_train, _, train_features, transformers = _build_ml_features(
        dates, target, regressors_df, train_row_count, 1, m, frequency_label, country, subdiv,
        known_ahead_cols, family, detrending_mode, trend_strength, trend_threshold, feature_budget,
        imputation_overrides=imputation_overrides,
    )
    if X_train.empty or len(X_train.columns) == 0:
        mean = np.full(h, float(y_train.mean()) if len(y_train) else 0.0)
        return ForecastResult(
            mean, mean, mean,
            {"model": model_name, "strategy": "recursive", "note": "no features survived; fell back to the train mean"},
            fitted={"kind": "ml_recursive", "model": model_name, "family": family, "params": params or {},
                    "estimator": None, "features": [], "transformers": transformers,
                    "fallback": float(mean[0]), "resid_std": 0.0},
        )
    model = _make_ml_estimator(model_name, params)
    model.fit(X_train.to_numpy(), y_train.to_numpy())
    resid_std = _oos_resid_std(model_name, X_train, y_train, params) if with_intervals else 0.0

    working_target = target.iloc[:train_row_count].reset_index(drop=True)
    working_dates = dates.iloc[:train_row_count].reset_index(drop=True)
    working_regressors = regressors_df.iloc[:train_row_count].reset_index(drop=True)
    means = []
    for step in range(h):
        # The calendar timeline is always known ahead, so the *next* date
        # (and any known-ahead regressor value for it) can be appended for
        # feature-building purposes even though the target at that row is
        # exactly what's being predicted -- padded with NaN, never read,
        # since predict_step=1's lag features only ever reach back to the
        # row before it (the last row actually in `working_target`).
        next_date = dates.iloc[train_row_count + step] if train_row_count + step < len(dates) else working_dates.iloc[-1]
        next_reg = regressors_df.iloc[train_row_count + step] if train_row_count + step < len(regressors_df) else regressors_df.iloc[-1]
        dates_for_call = pd.concat([working_dates, pd.Series([next_date])], ignore_index=True)
        target_for_call = pd.concat([working_target, pd.Series([np.nan])], ignore_index=True)
        regressors_for_call = pd.concat([working_regressors, pd.DataFrame([next_reg])], ignore_index=True)

        X_t, _, X_pred, _, _ = _build_ml_features(
            dates_for_call, target_for_call, regressors_for_call, len(working_target), 1, m, frequency_label,
            country, subdiv, known_ahead_cols, family, detrending_mode, trend_strength, trend_threshold, feature_budget,
            predict_step=1, transformers=transformers, force_features=train_features,
            imputation_overrides=imputation_overrides,
        )
        # The old guard compared X_pred's columns to X_t's. Both come out
        # of the same call, so they are always equal and it never fired --
        # which is how a column-count mismatch reached `.predict` and took
        # the whole model out of the results table via the caller's broad
        # `except`. Compare against the columns the model was FIT on.
        if X_pred.empty or list(X_pred.columns) != list(train_features) or len(X_pred.columns) == 0:
            pred = float(working_target.iloc[-m:].mean()) if len(working_target) >= m else float(working_target.mean())
        else:
            pred = float(model.predict(X_pred.to_numpy())[0])
        means.append(pred)
        working_target = pd.concat([working_target, pd.Series([pred])], ignore_index=True)
        working_dates = dates_for_call
        working_regressors = regressors_for_call

    mean = np.array(means)
    info = {"model": model_name, "strategy": "recursive", "params": params or {}}
    fitted = {"kind": "ml_recursive", "model": model_name, "family": family, "params": params or {},
              "estimator": model, "features": list(train_features), "transformers": transformers,
              "fallback": None, "resid_std": float(resid_std)}
    if not with_intervals:
        return ForecastResult(mean, None, None, info, fitted=fitted)
    step_std = np.array([resid_std * np.sqrt(i + 1) for i in range(h)])  # naive compounding-error approximation
    return ForecastResult(mean, mean - 1.96 * step_std, mean + 1.96 * step_std, info, fitted=fitted)
