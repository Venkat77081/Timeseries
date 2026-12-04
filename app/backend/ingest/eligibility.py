"""Steps 19-21 — model eligibility.

19: build a decision profile from everything steps 12-18 already computed
(plus two new from-scratch diagnostics this module adds: trend/seasonal
strength via classical decomposition, and a known-ahead exogenous
classification), 20: run every model/variant through a three-level gate
(20A capability reference -> 20B-E hard blockers -> 20F soft ranking),
21: split the surviving set into the classical and ML branches that Phase
F/G evaluate identically.

Governing principle, kept literally from the spec: "The gate decides what
is allowed to compete, not who wins. Keep it permissive and let
rolling-origin validation discriminate." Every disqualification below
carries its exact reason; nothing is silently dropped, and the soft
ranking (20F) never removes a model, only reorders it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .global_model import GLOBAL_MODEL
from .intermittency import LOW_OBSERVED_FRAC
from .profile import _detect_level_shift

THRESHOLDS = {
    "arima_min_rows": 30,
    "prophet_min_rows": 50,
    "rf_min_rows": 200,
    "xgb_min_rows": 300,
    "lgbm_min_rows": 300,
    "catboost_min_rows": 300,
    # Deliberately far below the per-series tree minimums: the pooled
    # model's training set is the whole panel, so a short series needs
    # only enough rows to clear its own structural lags and contribute.
    "global_min_rows_per_series": 40,
    "min_nonzero_events": 10,
    "trend_strength_threshold": 0.3,
    "erratic_sparse_zero_pct": 0.25,
}

DETRENDING_MODES = ["auto", "off", "forced"]
DEFAULT_DETRENDING_MODE = "auto"

# Feature-count estimate defaults (step 19's "an estimate" box). Real counts
# aren't known until step 23 builds the feature set; this is a gating
# estimate only, not a promise -- step 25 re-checks the realised count.
FEATURE_DEFAULTS = {
    "n_lags": 12,
    "n_windows": 3,
    "n_stats": 4,
    "n_calendar": 9,
    "n_exog_lags": 3,
}

# Known-ahead classification is a name heuristic, not a data inspection --
# only a human (or an upstream metadata contract this project doesn't have)
# actually knows whether a column's *future* values exist at forecast time.
# Defaults to NOT known-ahead, per the spec's own examples (temp_c, price,
# units history all read "no" unless a human says otherwise).
_KNOWN_AHEAD_HINTS = ("holiday", "promo", "event", "calendar", "plan", "flag", "weekday", "dow")
_NOT_KNOWN_AHEAD_HINTS = ("price", "unit", "temp", "weather", "actual", "sales", "demand", "history", "sold", "lag")


def _matches_any_hint(lower_name: str, hints: tuple[str, ...]) -> bool:
    # word-boundary-anchored substring match (matches a plural/suffixed
    # form like "units" against the "unit" hint), not a bare substring --
    # "holiday_flag" must not match the "lag" hint just because "flag"
    # contains it after the f.
    return any(re.search(rf"\b{re.escape(h)}", lower_name) for h in hints)


def classify_known_ahead_columns(
    regressor_columns: list[str], overrides: dict[str, bool] | None = None,
) -> dict[str, bool]:
    """The name heuristic, with a per-column human override on top.

    The heuristic is a guess about the world, not a measurement, so it has
    to be overridable: whether next quarter's `price` is known at forecast
    time is a fact about the user's planning process, which no amount of
    staring at the column can settle. `overrides` is the user's answer and
    wins outright -- in both directions, so a column the heuristic
    *admitted* on a name match can also be pushed out.
    """
    ov = overrides or {}
    out: dict[str, bool] = {}
    for col in regressor_columns:
        if col in ov:
            out[col] = bool(ov[col])
            continue
        lower = col.lower()
        if _matches_any_hint(lower, _NOT_KNOWN_AHEAD_HINTS):
            out[col] = False
        elif _matches_any_hint(lower, _KNOWN_AHEAD_HINTS):
            out[col] = True
        else:
            out[col] = False
    return out


def estimate_feature_count(n_known_ahead_exog: int, defaults: dict | None = None) -> int:
    d = defaults or FEATURE_DEFAULTS
    return (
        d["n_lags"]
        + d["n_windows"] * d["n_stats"]
        + d["n_calendar"]
        + n_known_ahead_exog * (1 + d["n_exog_lags"])
    )


def decompose_trend_seasonal(values: pd.Series, period: int) -> tuple[float, float]:
    """Classical (centred moving-average) decomposition, strengths via
    Hyndman's formula: strength = max(0, 1 - Var(remainder) / Var(component
    + remainder)). No statsmodels/scipy in this project's dependencies --
    this is the same from-scratch convention as variance.py's t-test and
    seasonality.py's block comparison."""
    y = pd.to_numeric(values, errors="coerce").reset_index(drop=True)
    n = int(y.notna().sum())
    m = max(1, int(period))
    if m <= 1 or n < 2 * m:
        return 0.0, 0.0

    if m % 2 == 0:
        kernel = np.array([0.5] + [1.0] * (m - 1) + [0.5])
        window = m + 1
    else:
        kernel = np.ones(m)
        window = m
    kernel = kernel / kernel.sum()

    def _weighted(w: np.ndarray) -> float:
        if np.isnan(w).any():
            return np.nan
        return float(np.dot(w, kernel))

    trend = y.rolling(window, center=True).apply(_weighted, raw=True)
    detrended = y - trend
    position = pd.Series(np.arange(len(y)) % m)
    seasonal_component = detrended.groupby(position).transform("mean")
    remainder = y - trend - seasonal_component

    def _var(s: pd.Series) -> float:
        s = s.dropna()
        return float(s.var(ddof=1)) if len(s) >= 2 else 0.0

    var_resid = _var(remainder)
    var_trend_resid = _var(y - seasonal_component)
    var_seasonal_resid = _var(y - trend)

    trend_strength = max(0.0, 1 - var_resid / var_trend_resid) if var_trend_resid > 0 else 0.0
    seasonal_strength = max(0.0, 1 - var_resid / var_seasonal_resid) if var_seasonal_resid > 0 else 0.0
    return round(min(trend_strength, 1.0), 3), round(min(seasonal_strength, 1.0), 3)


def structural_break_detail(values: pd.Series, seasonal_period: int = 1) -> dict:
    """The level-shift scan's full answer, not just its verdict.

    The warning this feeds used to say only that a break existed, which
    left nothing to check it against -- and step 10, which scans the FULL
    series while the gate scans the TRAIN slice, can legitimately disagree
    with it. Reporting where the step was found and what the level did
    either side turns an assertion into something falsifiable.
    """
    arr = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    out = _detect_level_shift(arr, seasonal_period)
    if out.get("detected"):
        out["n"] = len(arr)
    return out


def detect_structural_break(values: pd.Series, seasonal_period: int = 1) -> bool:
    """Reuses profile.py's level-shift scan (step 10's diagnostic) rather
    than reimplementing CUSUM -- same statistic, same threshold, one
    definition of "structural break" across the whole app. The seasonal
    period is passed through so the scan can take the seasonal profile out
    before testing for a step; without it a strongly seasonal series just
    has a larger residual for the step to clear."""
    arr = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    return bool(_detect_level_shift(arr, seasonal_period).get("detected", False))


@dataclass
class DecisionProfile:
    n: int
    m: int
    h: int
    frequency_label: str | None
    intermittency_label: str | None
    zero_pct: float
    n_nonzero_events: int
    negative: bool
    observed_frac: float
    gap_pct: float
    trend_strength: float
    seasonal_strength: float
    structural_break: bool
    known_ahead_exog: dict[str, bool]
    n_known_ahead_exog: int
    estimated_feature_count: int
    detrending_mode: str
    erratic_sparse: bool
    # How many series the FILE has, not this one. The pooled model is the
    # only decision that depends on it, and it is the whole question for
    # that one: there is nothing to pool on a single series.
    n_panel_series: int = 1
    # Where the level-shift scan found its step and what the level did
    # either side, so the warning it drives can be checked rather than
    # taken on trust. None when no break was found. Last in the dataclass
    # because it carries a default and every field above it does not.
    structural_break_detail: dict | None = None
    # Layer L1 is switched on for this run: tree models get a "hybrid"
    # row (trend model + tree on the residual) next to their standard one.
    hybrid_enabled: bool = False


def build_decision_profile(
    train_target: pd.Series,
    n: int,
    m: int,
    h: int,
    frequency_label: str | None,
    intermittency_label: str | None,
    observed_frac: float,
    gap_pct: float,
    regressor_columns: list[str],
    detrending_mode: str = DEFAULT_DETRENDING_MODE,
    thresholds: dict | None = None,
    known_ahead_overrides: dict[str, bool] | None = None,
    n_panel_series: int = 1,
    hybrid_enabled: bool = False,
) -> DecisionProfile:
    t = thresholds or THRESHOLDS
    observed = pd.to_numeric(train_target, errors="coerce").dropna()
    zero_pct = round(float((observed == 0).mean()), 3) if len(observed) else 0.0
    n_nonzero_events = int((observed != 0).sum())
    negative = bool((observed < 0).any())

    trend_strength, seasonal_strength = decompose_trend_seasonal(train_target, m)
    break_detail = structural_break_detail(train_target, m)
    structural_break = bool(break_detail.get("detected"))

    known_ahead = classify_known_ahead_columns(regressor_columns, known_ahead_overrides)
    n_known_ahead = sum(1 for v in known_ahead.values() if v)
    est_features = estimate_feature_count(n_known_ahead)

    erratic_sparse = bool(intermittency_label == "Erratic" and zero_pct > t["erratic_sparse_zero_pct"])

    return DecisionProfile(
        n=n, m=m, h=h, frequency_label=frequency_label, intermittency_label=intermittency_label,
        zero_pct=zero_pct, n_nonzero_events=n_nonzero_events, negative=negative,
        observed_frac=observed_frac, gap_pct=gap_pct,
        trend_strength=trend_strength, seasonal_strength=seasonal_strength, structural_break=structural_break,
        structural_break_detail=break_detail if structural_break else None,
        known_ahead_exog=known_ahead, n_known_ahead_exog=n_known_ahead, estimated_feature_count=est_features,
        detrending_mode=detrending_mode, erratic_sparse=erratic_sparse,
        n_panel_series=int(n_panel_series), hybrid_enabled=bool(hybrid_enabled),
    )


# ============================================================== step 20
@dataclass
class ModelRow:
    model: str
    variant: str
    family: str  # "classical" | "ml"
    status: str  # "eligible" | "degraded" | "disabled" | "disqualified"
    reason: str
    description: str = ""  # plain-English version of `reason`, for a non-technical reader
    rank: int | None = None
    rank_arrow: str | None = None  # "up" | "down" | None
    score: float = 0.0


SPARSE_LABELS = ("Intermittent", "Lumpy")
TREE_DISABLED_LABELS = ("Intermittent", "Lumpy")

# Fixed priority order used only as the "no soft-ranking adjustment"
# baseline that 20F's rank arrows are measured against -- an arbitrary but
# documented and stable ordering, not itself a claim about which model is
# best.
BASE_PRIORITY = ["Prophet", "ETS", "ARIMA", "SARIMA", "Linear/Ridge/Lasso",
                 "XGBoost", "LightGBM", "CatBoost", "RandomForest",
                 GLOBAL_MODEL, "Croston/SBA", "TSB"]


def _classical_rows(p: DecisionProfile, t: dict) -> list[ModelRow]:
    rows: list[ModelRow] = []

    # Seasonal Naive -- the always-present baseline, never soft-ranked.
    if p.n < p.m + 1:
        rows.append(ModelRow("Seasonal Naive", "baseline", "classical", "disqualified",
                              f"insufficient history for the seasonal lag (n={p.n} < m+1={p.m + 1})",
                              description="Not enough history yet — this needs at least one full seasonal cycle plus one more data point."))
    else:
        rows.append(ModelRow("Seasonal Naive", "baseline", "classical", "eligible",
                              "n >= m + 1 ✓ -- always competes as the reference",
                              description="Always included as a simple baseline that every other model gets compared against."))

    # ETS -- two independently-gated candidate variants (20B rows "ETS
    # (all)" and "ETS (seasonal)"). Each variant carries its own floor and
    # is evaluated on its own, rather than nesting "seasonal" inside
    # "nonseasonal, damped"'s eligible branch -- nesting isn't just a
    # missing-row cosmetic issue here: for small m (2m <= 10), "seasonal"
    # can genuinely be eligible while "nonseasonal, damped" is not, and a
    # nested gate would silently omit that valid candidate rather than
    # merely fail to explain it.
    if p.n < 10:
        rows.append(ModelRow("ETS", "nonseasonal, damped", "classical", "disqualified",
                              f"insufficient observations ({p.n} < 10)",
                              description="Too few data points to fit even a simple trend model reliably."))
    else:
        rows.append(ModelRow("ETS", "nonseasonal, damped", "classical", "eligible", "n >= 10 ✓",
                              description="Enough data to fit a simple trend-following model."))
    if p.m > 1:
        if p.n < 2 * p.m:
            rows.append(ModelRow("ETS", "seasonal", "classical", "disqualified",
                                  f"insufficient seasonal history: n={p.n} < 2m={2 * p.m}",
                                  description="Not enough repeated cycles yet to capture a seasonal pattern."))
        else:
            rows.append(ModelRow("ETS", "seasonal", "classical", "eligible", f"n >= 2m={2 * p.m} ✓",
                                  description="Enough repeated cycles to capture both the trend and the seasonal pattern."))

    # ARIMA
    if p.n < t["arima_min_rows"]:
        rows.append(ModelRow("ARIMA", "standard", "classical", "disqualified",
                              f"below practical minimum ({p.n} < {t['arima_min_rows']})",
                              description="Too few data points for this model to fit reliably."))
    else:
        rows.append(ModelRow("ARIMA", "standard", "classical", "eligible", "n >= 30 ✓ -- NaN tolerant",
                              description="Enough data to fit this trend-based model. Note: it won't capture a repeating seasonal pattern on its own."))

    # SARIMA -- only a candidate at all when there's a seasonal period to model.
    if p.m > 1:
        need = 3 * p.m
        if p.n < need:
            rows.append(ModelRow("SARIMA", "seasonal", "classical", "disqualified",
                                  f"insufficient seasonal history: {p.n} obs, needs {need} (3m)",
                                  description=f"Not enough repeated seasonal cycles yet — needs roughly {need} data points, has {p.n}."))
        else:
            rows.append(ModelRow("SARIMA", "seasonal", "classical", "eligible", f"n >= {need} (3m) ✓",
                                  description="Enough repeated cycles to fit the trend and the seasonal pattern together."))

    # Prophet -- model-level blocker, then a component-level "disabled but
    # still eligible" case. Unlike ETS's two variants, "trend" and its
    # seasonal component are never independently fit -- the component is
    # a modifier of the same single Prophet call, not a separate
    # candidate -- so this nesting doesn't hide a valid candidate the way
    # the ETS one did. Still emits an explicit component-level row when
    # the whole model is blocked, purely so a user with a seasonal series
    # sees why no seasonal-component row exists at all, rather than
    # having to infer it from the model-level reason.
    if p.n < t["prophet_min_rows"]:
        rows.append(ModelRow("Prophet", "trend", "classical", "disqualified",
                              f"insufficient observations ({p.n} < {t['prophet_min_rows']})",
                              description="Too few data points for this model to fit reliably."))
        if p.m > 1:
            component_name = {"hourly": "daily", "daily": "weekly", "weekly": "weekly", "monthly": "yearly",
                               "quarterly": "yearly", "yearly": "yearly"}.get(p.frequency_label or "", "seasonal")
            rows.append(ModelRow("Prophet", f"{component_name} component", "classical", "disqualified",
                                  f"model itself disqualified (n={p.n} < {t['prophet_min_rows']}); component not independently evaluated",
                                  description="The model as a whole doesn't have enough data yet, so its seasonal component was never separately considered."))
    else:
        component_name = {"hourly": "daily", "daily": "weekly", "weekly": "weekly", "monthly": "yearly",
                           "quarterly": "yearly", "yearly": "yearly"}.get(p.frequency_label or "", "seasonal")
        if p.m > 1 and p.n >= 2 * p.m:
            rows.append(ModelRow("Prophet", f"trend, {component_name}", "classical", "eligible",
                                  f"multi-seasonality, {p.n_known_ahead_exog} known-ahead exog"
                                  + (", structural break" if p.structural_break else ""),
                                  description="Enough data and enough repeated cycles to model the trend and the seasonal pattern together."))
        else:
            rows.append(ModelRow("Prophet", "trend", "classical", "eligible", "n >= 50 ✓",
                                  description="Enough data to fit the trend, but not yet enough repeated cycles to also model a seasonal pattern."))
            if p.m > 1:
                rows.append(ModelRow("Prophet", f"{component_name} component", "classical", "disabled",
                                      "component disabled, model still eligible",
                                      description="Not enough repeated cycles for this particular seasonal pattern yet — the rest of the model still runs fine without it."))

    # Croston / SBA -- sparse-demand family.
    croston_ok = (p.intermittency_label == "Intermittent") or p.erratic_sparse
    if p.negative:
        rows.append(ModelRow("Croston/SBA", "standard", "classical", "disqualified",
                              "Croston/SBA requires non-negative demand",
                              description="This model assumes demand can't go negative, and your data has negative values."))
    elif not croston_ok:
        rows.append(ModelRow("Croston/SBA", "standard", "classical", "disqualified",
                              f"not sparse: label={p.intermittency_label}, zero_pct={p.zero_pct}",
                              description="This model is built for demand that's mostly zero with occasional spikes. Your data doesn't look like that."))
    elif p.n_nonzero_events < t["min_nonzero_events"]:
        rows.append(ModelRow("Croston/SBA", "standard", "classical", "disqualified",
                              f"fewer than {t['min_nonzero_events']} non-zero demand events ({p.n_nonzero_events})",
                              description="Your data is sparse enough, but there aren't yet enough non-zero events to fit this model reliably."))
    else:
        rows.append(ModelRow("Croston/SBA", "standard", "classical", "eligible",
                              f">= {t['min_nonzero_events']} events ✓",
                              description="Your data has the mostly-zero, occasional-spike pattern this model is designed for."))

    # TSB -- intermittent or lumpy only.
    tsb_ok = p.intermittency_label in SPARSE_LABELS
    if not tsb_ok:
        rows.append(ModelRow("TSB", "standard", "classical", "disqualified", "series is not intermittent or lumpy",
                              description="This model is built for intermittent or lumpy demand. Your data doesn't look sparse enough for that."))
    elif p.negative:
        rows.append(ModelRow("TSB", "standard", "classical", "disqualified", "TSB requires non-negative demand",
                              description="This model assumes demand can't go negative, and your data has negative values."))
    elif p.n_nonzero_events < t["min_nonzero_events"]:
        rows.append(ModelRow("TSB", "standard", "classical", "disqualified",
                              f"fewer than {t['min_nonzero_events']} non-zero demand events ({p.n_nonzero_events})",
                              description="Your data is sparse enough, but there aren't yet enough non-zero events to fit this model reliably."))
    else:
        rows.append(ModelRow("TSB", "standard", "classical", "eligible",
                              f">= {t['min_nonzero_events']} events ✓",
                              description="Your data has the sparse, irregular-demand pattern this model is designed for."))

    return rows


LINEAR_MODEL = "Linear/Ridge/Lasso"
# Three real estimators, one family. The variant IS the estimator: it is
# what `_make_ml_estimator` builds (via the `penalty` param), not a label.
# Before this the family always fitted Ridge(alpha=1) whatever the row said,
# and the variant only recorded how thin the data was.
LINEAR_VARIANTS = ("ols", "ridge", "lasso")


def _linear_rows(p: DecisionProfile, t: dict) -> list[ModelRow]:
    """OLS, Ridge and Lasso, each judged on the obs-to-feature ratio.

    Plain least squares has nothing holding its coefficients back, so it
    keeps the spec's graduated rule: out below 3x, degraded from 3x to 10x.
    Ridge (L2) and Lasso (L1) exist precisely for the thin-data case -- the
    penalty is what stops a fit with few rows per input from chasing noise
    -- so each is one step more lenient: degraded from 1x to 3x, eligible
    from 3x. Below one row per input no linear fit is identified enough to
    trust, penalised or not."""
    feat = max(1, p.estimated_feature_count)
    ratio = p.n / feat
    r = f"{ratio:.1f}×"

    if ratio < 3:
        ols = ModelRow(LINEAR_MODEL, "ols", "ml", "disqualified",
                       f"insufficient observations for the feature count (n={p.n}, {r} < 3×)",
                       description="Too few data points relative to how many inputs this model would use — an unpenalised fit would be unreliable.")
    elif ratio < 10:
        ols = ModelRow(LINEAR_MODEL, "ols", "ml", "degraded",
                       f"obs-to-feature ratio {r} -- between 3× and 10×",
                       description="Enough data to fit, but with no penalty on the coefficients the ratio of data points to inputs is on the thin side.")
    else:
        ols = ModelRow(LINEAR_MODEL, "ols", "ml", "eligible", f"obs-to-feature ratio {r} ≥ 10×",
                       description="Plenty of data relative to the number of inputs, so plain least squares is well determined.")

    def penalised(variant: str, what: str) -> ModelRow:
        if ratio < 1:
            return ModelRow(LINEAR_MODEL, variant, "ml", "disqualified",
                            f"fewer observations than features (n={p.n}, {r} < 1×)",
                            description="Fewer data points than inputs — even with a penalty the fit is not identified.")
        if ratio < 3:
            return ModelRow(LINEAR_MODEL, variant, "ml", "degraded",
                            f"obs-to-feature ratio {r} -- between 1× and 3×; the {what} penalty is what makes this fit possible",
                            description=f"Thin data for this many inputs; the {what} penalty keeps the fit stable, but expect it to lean on few signals.")
        return ModelRow(LINEAR_MODEL, variant, "ml", "eligible",
                        f"obs-to-feature ratio {r} ≥ 3× with a {what} penalty",
                        description=f"Enough data for a penalised linear fit; the {what} penalty is tuned at step 31.")

    return [ols, penalised("ridge", "L2 (ridge)"), penalised("lasso", "L1 (lasso)")]


def _tree_rows(model: str, min_rows: int, p: DecisionProfile, t: dict) -> list[ModelRow]:
    """The standard row, plus a hybrid row when layer L1 is on and the
    standard one is usable. The hybrid never replaces the standard row:
    both compete, so the user sees what the layer bought."""
    base = _tree_row(model, min_rows, p, t)
    if not p.hybrid_enabled or base.status not in ("eligible", "degraded"):
        return [base]
    hybrid = ModelRow(model, "hybrid", "ml", "eligible",
                      f"L1 · trend fitted on train rows + {model} on the residual",
                      description="A trend line is fitted first and this model learns what the trend misses. "
                                  "The forecast adds the two, so it keeps following a trend instead of flattening out.")
    return [base, hybrid]


def _tree_row(model: str, min_rows: int, p: DecisionProfile, t: dict) -> ModelRow:
    if not booster_available(model):
        return ModelRow(model, "standard", "ml", "disqualified",
                         f"{_BOOSTER_MODULE[model]} is not installed on the server",
                         description=f"This model needs the {_BOOSTER_MODULE[model]} library, which is not installed. "
                                     f"Install it (`pip install -r requirements.txt`) and reload to use it.")
    if p.n < min_rows:
        return ModelRow(model, "standard", "ml", "disqualified",
                         f"{p.n} observations, configured minimum {min_rows}",
                         description=f"Too few data points — this model needs at least {min_rows}.")
    if p.intermittency_label in TREE_DISABLED_LABELS:
        return ModelRow(model, "standard", "ml", "disqualified",
                         f"label={p.intermittency_label} -- tree models fit the zero pattern, not real demand; "
                         "Croston/SBA/TSB candidates instead",
                         description="Your data is mostly zeros with occasional spikes. This kind of model tends to just repeat that pattern rather than predict real demand, so it's excluded here.")

    # The old "detrended" variant is gone: it fed y_t - trend_t as an input
    # at the predicted row and so read the answer during validation. A
    # strong trend now DEGRADES the standard row (it still competes, and
    # loses visibly if it flattens out) and points at layer L1.
    if p.trend_strength > t["trend_strength_threshold"]:
        hint = ("the L1 hybrid row next to it handles the trend" if p.hybrid_enabled
                else "switch on layer L1 (trend + tree on residuals) for a variant that handles it")
        return ModelRow(model, "standard", "ml", "degraded",
                         f"trend {p.trend_strength} > {t['trend_strength_threshold']} -- trees cannot extrapolate past "
                         f"the range they saw; {hint}",
                         description="There's a strong trend. On its own this model tends to flatten out at the last level it saw.")
    return ModelRow(model, "standard", "ml", "eligible", f"n >= {min_rows} ✓",
                     description="Enough data, and no trend problem to work around.")


POOLED_ESTIMATORS = ("xgboost", "lightgbm", "catboost")

# Which pip package each boosting family needs to be importable at all.
_BOOSTER_MODULE = {"XGBoost": "xgboost", "LightGBM": "lightgbm", "CatBoost": "catboost",
                   "xgboost": "xgboost", "lightgbm": "lightgbm", "catboost": "catboost"}


def booster_available(name: str) -> bool:
    """Is this booster's library actually installed?

    Checked at the GATE rather than left to blow up at fit time. Without
    it a missing package surfaced as `fit failed: No module named
    'lightgbm'` three screens later, in a results table, next to rows
    that had worked -- which reads as a broken model rather than a
    missing dependency. The gate is the screen whose job is to say what
    may compete and why, so an uninstalled library belongs there.
    """
    module = _BOOSTER_MODULE.get(name)
    if module is None:
        return True
    import importlib.util
    return importlib.util.find_spec(module) is not None


def _global_rows(p: DecisionProfile, t: dict) -> list[ModelRow]:
    """One row per booster the pooled model can be built from.

    Offered as VARIANTS rather than a dropdown, so they go through the
    same tick boxes, the same shortlist and the same scoring as every
    other candidate -- three rows that compete, not a setting that
    silently changes what one row means. A reader comparing them gets
    three MASE numbers on the same folds instead of having to re-run.
    """
    base = _global_row(p, t)
    rows = []
    for v in POOLED_ESTIMATORS:
        if base.status != "disqualified" and not booster_available(v):
            rows.append(ModelRow(
                GLOBAL_MODEL, v, "ml", "disqualified",
                f"{v} is not installed on the server",
                description=f"The pooled model can be built from {v}, but that library is not installed. "
                            f"Install it (`pip install -r requirements.txt`) and reload to use it."))
            continue
        rows.append(ModelRow(GLOBAL_MODEL, v, "ml", base.status, base.reason,
                              description=base.description))
    return rows


def _global_row(p: DecisionProfile, t: dict) -> ModelRow:
    """The pooled model: one estimator trained on every series at once.

    Its row is gated on the PANEL, not on this series. That is the point
    of it -- a series too short to support a tree of its own can still be
    forecast by a model that learned the shape from its nineteen
    siblings, so the per-series row minimum deliberately does not apply.
    What does apply is that there has to be something to pool.
    """
    if p.n_panel_series < 2:
        return ModelRow(GLOBAL_MODEL, "pooled", "ml", "disqualified",
                         "one series in this file — nothing to pool with",
                         description="This file holds a single series, so there are no other series to learn from. Pooled models need a panel.")
    if p.intermittency_label in TREE_DISABLED_LABELS:
        return ModelRow(GLOBAL_MODEL, "pooled", "ml", "disqualified",
                         f"label={p.intermittency_label} -- a tree fits the zero pattern, not real demand",
                         description="Your data is mostly zeros with occasional spikes. Pooling doesn't change what a tree learns from that, so it's excluded here too.")
    if p.n < t["global_min_rows_per_series"]:
        return ModelRow(GLOBAL_MODEL, "pooled", "ml", "disqualified",
                         f"{p.n} observations, configured minimum {t['global_min_rows_per_series']}",
                         description="This series is too short to contribute usable rows to the pool, even with the others alongside it.")
    return ModelRow(GLOBAL_MODEL, "pooled", "ml", "eligible",
                     f"{p.n_panel_series} series in the panel ✓",
                     description="One model trained on every series at once, so this series borrows the shape the others share. Each series is scaled to its own level first, and no series contributes a row dated at or after this one's forecast origin.")


def _ml_rows(p: DecisionProfile, t: dict) -> list[ModelRow]:
    return [
        *_linear_rows(p, t),
        *_tree_rows("RandomForest", t["rf_min_rows"], p, t),
        *_tree_rows("XGBoost", t["xgb_min_rows"], p, t),
        *_tree_rows("LightGBM", t["lgbm_min_rows"], p, t),
        *_tree_rows("CatBoost", t["catboost_min_rows"], p, t),
        *_global_rows(p, t),
    ]


def _apply_soft_ranking(rows: list[ModelRow], p: DecisionProfile, t: dict) -> None:
    """20F -- reorders eligible/degraded rows, never removes one. Mutates
    `rank`/`rank_arrow`/`score` in place. Explicitly not a validated
    ranking: it's a deterministic, documented heuristic that surfaces the
    spec's own stated preferences (more known-ahead signal, a structural
    break, NaN tolerance under high gap_pct) -- Phase G's rolling-origin
    validation is the real arbiter of who wins."""
    ranked = [r for r in rows if r.status in ("eligible", "degraded") and r.model != "Seasonal Naive"]
    nan_tolerant = {"ARIMA", "SARIMA", "Prophet", "Linear/Ridge/Lasso", "RandomForest",
                    "XGBoost", "LightGBM", "CatBoost"}

    for r in ranked:
        score = 0.0
        # n_seasonalities is fixed at 1 in this implementation (only the
        # single configured seasonal period is ever assessed -- see the
        # README's Phase E2 design-decisions note), so the spec's
        # "n_seasonalities > 1 -> Prophet up" rule never fires here.
        if p.n_known_ahead_exog > 0 and r.model in ("Prophet", "Linear/Ridge/Lasso", "XGBoost",
                                                    "LightGBM", "CatBoost"):
            score += 0.5 * min(p.n_known_ahead_exog, 3)
        if p.structural_break and r.model in ("Prophet", "Linear/Ridge/Lasso", "RandomForest",
                                              "XGBoost", "LightGBM", "CatBoost"):
            score += 0.5
        if p.gap_pct > 0.10 and r.model in nan_tolerant:
            score += 0.25
        if p.seasonal_strength < 0.3 and r.model == "SARIMA":
            score -= 1.0
        if p.m > 24 and r.model == "SARIMA":
            score -= 0.5
        if r.status == "degraded":
            score -= 2.0
        r.score = round(score, 3)

    base_order = [m for m in BASE_PRIORITY if any(r.model == m for r in ranked)]
    base_rank = {model: i + 1 for i, model in enumerate(base_order)}

    ranked_sorted = sorted(ranked, key=lambda r: (-r.score, base_rank.get(r.model, 99)))
    for i, r in enumerate(ranked_sorted):
        r.rank = i + 1
        b = base_rank.get(r.model)
        if b is None or b == r.rank:
            r.rank_arrow = None
        elif r.rank < b:
            r.rank_arrow = "up"
        else:
            r.rank_arrow = "down"


@dataclass
class EligibilityResult:
    profile: DecisionProfile
    thresholds: dict
    rows: list[ModelRow]
    eligible_count: int
    degraded_count: int
    disqualified_count: int
    disabled_count: int
    no_model_eligible: bool
    no_model_eligible_note: str | None
    classical_eligible: list[dict]
    ml_eligible: list[dict]
    branch_summary: str
    warnings: list[str]


def _run_level_warnings(p: DecisionProfile) -> list[str]:
    """Run-level, non-blocking warnings for conditions the gate only ever
    used as a rank *boost* (20F), never a blocker -- so a series can pass
    the gate cleanly and still be scored on a badly-compromised sample
    (observed_frac) or across a regime the fitted models never saw
    (structural_break) with nothing in the output calling that out. These
    disqualify nothing; they explain a confusing results table before
    someone has to ask why every model under-forecasts."""
    warnings_out: list[str] = []
    if p.observed_frac < LOW_OBSERVED_FRAC:
        warnings_out.append(
            f"Low data completeness: only {p.observed_frac:.0%} of periods are recorded. "
            "Every score below is computed on that reduced sample, not the full intended series."
        )
    if p.structural_break:
        d = p.structural_break_detail or {}
        where = ""
        if d.get("index") and d.get("n"):
            where = (f" Found around row {d['index']} of {d['n']} in the TRAIN slice"
                     f" — level {d.get('before_mean')} before, {d.get('after_mean')} after,"
                     f" a step of {d.get('sigmas')} residual standard deviations.")
        warnings_out.append(
            "Structural break detected in the training history. Models fitted on pre-break data "
            "may systematically over- or under-forecast until the series is long enough to include "
            "the new regime." + where +
            " This scan reads the training rows only, so step 10 — which profiles the whole series,"
            " test window included — can legitimately differ."
        )
    return warnings_out


def evaluate_model_eligibility(profile: DecisionProfile, thresholds: dict | None = None) -> EligibilityResult:
    t = thresholds or THRESHOLDS
    rows = _classical_rows(profile, t) + _ml_rows(profile, t)
    _apply_soft_ranking(rows, profile, t)

    eligible = [r for r in rows if r.status == "eligible"]
    degraded = [r for r in rows if r.status == "degraded"]
    disqualified = [r for r in rows if r.status == "disqualified"]
    disabled = [r for r in rows if r.status == "disabled"]

    competing = eligible + degraded
    no_model_eligible = len(competing) == 0
    note = None
    if no_model_eligible:
        top_reasons = [f"{r.model}: {r.reason}" for r in disqualified[:3]]
        note = (
            "No model survived the gate. The run does not return nothing: a drift or mean forecast with "
            "deliberately wide intervals is emitted, marked no_model_eligible, and the full disqualification "
            "list is the primary output -- the fallback is never published as a model result. "
            f"Typical causes here: {'; '.join(top_reasons) if top_reasons else 'see the disqualification list.'}"
        )

    classical_eligible = [
        {"model": r.model, "variant": r.variant, "status": r.status, "rank": r.rank}
        for r in competing if r.family == "classical"
    ]
    ml_eligible = [
        {"model": r.model, "variant": r.variant, "status": r.status, "rank": r.rank}
        for r in competing if r.family == "ml"
    ]
    if no_model_eligible:
        branch_summary = "no_model_eligible -- neither branch has a candidate."
    elif ml_eligible:
        branch_summary = (
            f"Classical {len(classical_eligible)} · ML {len(ml_eligible)} → both branches, "
            "identical folds and metrics."
        )
    else:
        branch_summary = f"Classical {len(classical_eligible)} only -- ML branch has no eligible candidate, skipped."

    return EligibilityResult(
        profile=profile, thresholds=t, rows=rows,
        eligible_count=len(eligible), degraded_count=len(degraded),
        disqualified_count=len(disqualified), disabled_count=len(disabled),
        no_model_eligible=no_model_eligible, no_model_eligible_note=note,
        classical_eligible=classical_eligible, ml_eligible=ml_eligible, branch_summary=branch_summary,
        warnings=_run_level_warnings(profile),
    )
