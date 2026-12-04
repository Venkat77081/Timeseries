"""Step 31 — hyperparameter tuning.

Two rules from the spec make the base-vs-tuned comparison at step 32
honest, and both are structural here rather than advisory:

1. **The base configuration is in the search space** — it is always trial
   0, so the tuner can only match or beat it on the tuning folds. A tuned
   model that then loses on the test window is unambiguous evidence of
   overfitting, not of a badly specified search.
2. **Tuning scores on the validation folds only, never the test window.**
   `tune_model` never sees test data: it calls a `score_fn` the caller
   wires to the same rolling-origin folds step 30 used. Step 32 is what
   adjudicates base against tuned, and if the tuner had seen that window
   the adjudication would be meaningless.

What tuning must not touch: the lag set, window sizes, seasonal period,
transform, and detrending choice. Those change *what data the model
sees* rather than *how it fits*, and they were decided in Phases E/F on
training data. None of them appear in any search space below — that's
the enforcement.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np

from .global_model import GLOBAL_MODEL

# The app's run log (runlog.py) -- by name, so this module does not import it.
_log = logging.getLogger("forecast")

# The pooled model is one row per booster, and what a trial changes is the
# BOOSTER's hyperparameters -- the pooling is structure, not something to
# search over. So a pooled row tunes the space its variant names.
POOLED_TUNING_FAMILY = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "catboost": "CatBoost"}


def tuning_family(family: str, variant: str | None = None) -> str:
    """Which search space a row actually tunes over.

    For everything except the pooled model this is the family itself. The
    pooled rows share one family name and differ by variant, so without
    this they looked untunable: `MAX_TRIALS` has no "Global pooled" entry
    and the TUNE column showed a dash for every one of them.
    """
    if family == GLOBAL_MODEL:
        return POOLED_TUNING_FAMILY.get(variant or "", family)
    if family == "Linear/Ridge/Lasso" and variant == "ols":
        # Plain least squares has no hyperparameter. Searching "alpha"
        # for it would run 12 identical fits and report the base back.
        return "Linear/Ridge/Lasso (ols)"
    return family


# Per the spec's budget box. Families absent here are not tuned at all.
MAX_TRIALS = {
    "XGBoost": 30,
    "LightGBM": 30,
    "CatBoost": 20,
    "RandomForest": 20,
    "Prophet": 20,
    "Linear/Ridge/Lasso": 12,
    "Croston/SBA": 6,
    "TSB": 36,
}
INNER_TIMEOUT_S = 600
EARLY_STOP_PATIENCE = 10

# A best trial far ahead of the median found a lucky corner rather than a
# better region. Flagged here; step 32 then demands a wider margin.
WIDE_SPREAD_RATIO = 0.85

# Reference table for the step 31 screen -- families, what gets searched,
# how, and roughly how many trials. Mirrors the wireframe's own table.
SEARCH_SPACE_REFERENCE = [
    {"family": "XGBoost", "parameters": "n_estimators, learning_rate, max_depth, subsample, colsample_bytree, min_child_weight",
     "method": "random search, early stopping", "trials": "30", "tunable": True},
    {"family": "Prophet", "parameters": "changepoint_prior_scale, seasonality_prior_scale, seasonality_mode, changepoint_range",
     "method": "random search", "trials": "20", "tunable": True},
    {"family": "LightGBM", "parameters": "n_estimators, learning_rate, num_leaves, max_depth, min_child_samples, subsample, colsample_bytree",
     "method": "random search, early stopping", "trials": "30", "tunable": True},
    {"family": "CatBoost", "parameters": "iterations, learning_rate, depth, l2_leaf_reg",
     "method": "random search", "trials": "20", "tunable": True},
    {"family": "RandomForest", "parameters": "max_depth, min_samples_leaf, max_features",
     "method": "random search", "trials": "20", "tunable": True},
    {"family": "Linear/Ridge/Lasso · ridge, lasso", "parameters": "alpha (L2 / L1 penalty strength)", "method": "log grid, TimeSeriesSplit", "trials": "12", "tunable": True},
    {"family": "Linear/Ridge/Lasso · ols", "parameters": "no hyperparameters", "method": "—", "trials": "—", "tunable": False},
    {"family": "Croston/SBA", "parameters": "alpha", "method": "grid 0.05-0.3", "trials": "6", "tunable": True},
    {"family": "TSB", "parameters": "alpha, beta", "method": "grid 0.05-0.3", "trials": "36", "tunable": True},
    {"family": "SARIMA", "parameters": "already order-searched at step 29", "method": "residual refinement only", "trials": "—", "tunable": False},
    {"family": "ETS", "parameters": "already variant-searched by AICc", "method": "—", "trials": "—", "tunable": False},
    {"family": "ARIMA", "parameters": "already order-searched at step 29", "method": "—", "trials": "—", "tunable": False},
    {"family": "Seasonal Naive", "parameters": "no hyperparameters", "method": "—", "trials": "—", "tunable": False},
]

# The base configuration each fitter uses when handed no params. Kept in
# one place so "the base config is trial 0" is enforced by construction
# rather than by remembering to mirror the fitters' defaults.
BASE_PARAMS = {
    "XGBoost": {"n_estimators": 200, "learning_rate": 0.1, "max_depth": 4, "subsample": 1.0,
                "colsample_bytree": 1.0, "min_child_weight": 1},
    "LightGBM": {"n_estimators": 200, "learning_rate": 0.1, "num_leaves": 31, "max_depth": -1,
                 "min_child_samples": 20, "subsample": 1.0, "colsample_bytree": 1.0},
    "CatBoost": {"iterations": 200, "learning_rate": 0.1, "depth": 6, "l2_leaf_reg": 3.0},
    "RandomForest": {"max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt"},
    "Linear/Ridge/Lasso": {"alpha": 1.0},
    "Prophet": {"changepoint_prior_scale": 0.05, "seasonality_prior_scale": 10.0,
                "seasonality_mode": "additive", "changepoint_range": 0.8},
    "Croston/SBA": {"alpha": 0.1},
    "TSB": {"alpha": 0.1, "beta": 0.1},
}

_ALPHA_GRID = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]

SEARCH_METHODS = ("random", "grid", "optuna")
DEFAULT_SEARCH_METHOD = "random"

# Explicit grids for the exhaustive option. Deliberately coarser than the
# random spaces: a grid's cost is the product of its axes, so the same
# resolution that's free to sample randomly is unaffordable to enumerate.
GRID_SPACES = {
    "XGBoost": {
        "n_estimators": [100, 300],
        "learning_rate": [0.03, 0.1, 0.3],
        "max_depth": [3, 6],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "min_child_weight": [1, 5],
    },
    "LightGBM": {
        "n_estimators": [100, 300],
        "learning_rate": [0.03, 0.1, 0.3],
        "num_leaves": [15, 31, 63],
        "min_child_samples": [5, 20],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
    },
    "CatBoost": {
        "iterations": [100, 300],
        "learning_rate": [0.03, 0.1, 0.3],
        "depth": [4, 6, 8],
        "l2_leaf_reg": [1.0, 3.0, 9.0],
    },
    "RandomForest": {
        "max_depth": [None, 6, 12],
        "min_samples_leaf": [1, 4],
        "max_features": ["sqrt", "log2", 0.5],
    },
    "Linear/Ridge/Lasso": {"alpha": [10 ** e for e in range(-3, 4)]},
    "Prophet": {
        "changepoint_prior_scale": [0.01, 0.05, 0.5],
        "seasonality_prior_scale": [0.1, 1.0, 10.0],
        "seasonality_mode": ["additive", "multiplicative"],
        "changepoint_range": [0.8, 0.9],
    },
    "Croston/SBA": {"alpha": _ALPHA_GRID},
    "TSB": {"alpha": _ALPHA_GRID, "beta": _ALPHA_GRID},
}


def grid_params(family: str) -> list[dict]:
    """The full cartesian product for `family`, with the base
    configuration first so "trial 0 is the base" holds for grid search
    exactly as it does for random."""
    import itertools

    space = GRID_SPACES.get(family)
    if not space:
        return []
    keys = list(space)
    combos = [dict(zip(keys, values)) for values in itertools.product(*(space[k] for k in keys))]
    base = dict(BASE_PARAMS.get(family, {}))
    rest = [c for c in combos if c != base]
    return ([base] if base else []) + rest


def grid_size(family: str) -> int:
    return len(grid_params(family))


def trial_budget(family: str, method: str = DEFAULT_SEARCH_METHOD, variant: str | None = None) -> int:
    """How many trials this family will actually run. A grid is never
    truncated to `MAX_TRIALS` -- silently running 30 of 96 combinations
    would be a grid search in name only -- so its size is its budget, and
    the caller shows that cost before the run starts."""
    family = tuning_family(family, variant)
    if method == "grid":
        return grid_size(family) or MAX_TRIALS.get(family, 0)
    return MAX_TRIALS.get(family, 0)


def is_tunable(family: str, variant: str | None = None) -> bool:
    return tuning_family(family, variant) in MAX_TRIALS


def sample_params(family: str, rng: np.random.Generator) -> dict:
    """One trial's parameter draw. Deliberately contains no structural
    knob (lags, windows, seasonal period, transform, detrending)."""
    if family == "XGBoost":
        return {
            "n_estimators": int(rng.choice([100, 200, 300, 500])),
            "learning_rate": float(round(10 ** rng.uniform(-2, -0.5), 4)),
            "max_depth": int(rng.integers(2, 9)),
            "subsample": float(round(rng.uniform(0.6, 1.0), 2)),
            "colsample_bytree": float(round(rng.uniform(0.6, 1.0), 2)),
            "min_child_weight": int(rng.integers(1, 11)),
        }
    if family == "LightGBM":
        # `num_leaves` is LightGBM's real capacity knob -- it grows leaf-wise,
        # so max_depth alone does not bound the tree the way it does for a
        # depth-wise learner. Both are drawn, with -1 meaning unbounded.
        depth = rng.choice([-1, 4, 6, 8, 12])
        return {
            "n_estimators": int(rng.choice([100, 200, 300, 500])),
            "learning_rate": float(round(10 ** rng.uniform(-2, -0.5), 4)),
            "num_leaves": int(rng.choice([15, 31, 63, 127])),
            "max_depth": int(depth),
            "min_child_samples": int(rng.choice([5, 10, 20, 40])),
            "subsample": float(round(rng.uniform(0.6, 1.0), 2)),
            "colsample_bytree": float(round(rng.uniform(0.6, 1.0), 2)),
        }
    if family == "CatBoost":
        # Fewer axes than the other two on purpose: CatBoost's ordered
        # boosting makes it the least sensitive of the three to tuning,
        # and its trials are the most expensive.
        return {
            "iterations": int(rng.choice([100, 200, 300])),
            "learning_rate": float(round(10 ** rng.uniform(-2, -0.5), 4)),
            "depth": int(rng.integers(3, 9)),
            "l2_leaf_reg": float(round(10 ** rng.uniform(-0.5, 1.2), 3)),
        }
    if family == "RandomForest":
        depth = rng.choice([None, 4, 6, 8, 12])
        return {
            "max_depth": None if depth is None else int(depth),
            "min_samples_leaf": int(rng.choice([1, 2, 4, 8])),
            "max_features": rng.choice(["sqrt", "log2", 0.5], p=[0.4, 0.3, 0.3]),
        }
    if family == "Linear/Ridge/Lasso":
        return {"alpha": float(round(10 ** rng.uniform(-3, 3), 5))}
    if family == "Prophet":
        return {
            "changepoint_prior_scale": float(round(10 ** rng.uniform(-3, -0.3), 5)),
            "seasonality_prior_scale": float(round(10 ** rng.uniform(-2, 1), 4)),
            "seasonality_mode": str(rng.choice(["additive", "multiplicative"])),
            "changepoint_range": float(rng.choice([0.8, 0.9, 0.95])),
        }
    if family == "Croston/SBA":
        return {"alpha": float(rng.choice(_ALPHA_GRID))}
    if family == "TSB":
        return {"alpha": float(rng.choice(_ALPHA_GRID)), "beta": float(rng.choice(_ALPHA_GRID))}
    raise ValueError(f"no search space for {family}")


def suggest_params(family: str, trial) -> dict:
    """The same spaces as `sample_params`, expressed for an Optuna trial.

    Deliberately a parallel function rather than a clever shared
    abstraction: Optuna needs to know the SHAPE of each axis (float vs
    int, log scale vs linear, categorical) to model it, and that
    information does not exist in a function that only draws numbers.
    Writing it twice is what lets the sampler do its job.

    The bounds are identical to the random spaces on purpose, so
    "optuna beat random" is a statement about the search and not about
    one of them having been given a bigger box to look in.
    """
    if family == "XGBoost":
        return {
            "n_estimators": trial.suggest_categorical("n_estimators", [100, 200, 300, 500]),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.316, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        }
    if family == "LightGBM":
        return {
            "n_estimators": trial.suggest_categorical("n_estimators", [100, 200, 300, 500]),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.316, log=True),
            "num_leaves": trial.suggest_categorical("num_leaves", [15, 31, 63, 127]),
            "max_depth": trial.suggest_categorical("max_depth", [-1, 4, 6, 8, 12]),
            "min_child_samples": trial.suggest_categorical("min_child_samples", [5, 10, 20, 40]),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        }
    if family == "CatBoost":
        return {
            "iterations": trial.suggest_categorical("iterations", [100, 200, 300]),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.316, log=True),
            "depth": trial.suggest_int("depth", 3, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.316, 15.8, log=True),
        }
    if family == "RandomForest":
        return {
            "max_depth": trial.suggest_categorical("max_depth", [None, 4, 6, 8, 12]),
            "min_samples_leaf": trial.suggest_categorical("min_samples_leaf", [1, 2, 4, 8]),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
        }
    if family == "Linear/Ridge/Lasso":
        return {"alpha": trial.suggest_float("alpha", 1e-3, 1e3, log=True)}
    if family == "Prophet":
        return {
            "changepoint_prior_scale": trial.suggest_float("changepoint_prior_scale", 1e-3, 0.5, log=True),
            "seasonality_prior_scale": trial.suggest_float("seasonality_prior_scale", 0.01, 10.0, log=True),
            "seasonality_mode": trial.suggest_categorical("seasonality_mode", ["additive", "multiplicative"]),
            "changepoint_range": trial.suggest_categorical("changepoint_range", [0.8, 0.9, 0.95]),
        }
    if family == "Croston/SBA":
        return {"alpha": trial.suggest_categorical("alpha", list(_ALPHA_GRID))}
    if family == "TSB":
        return {"alpha": trial.suggest_categorical("alpha", list(_ALPHA_GRID)),
                "beta": trial.suggest_categorical("beta", list(_ALPHA_GRID))}
    raise ValueError(f"no search space for {family}")


def _optuna_study(seed: int):
    """A TPE study, or None if optuna is not installed.

    Returning None rather than raising means a deployment without optuna
    degrades to random search instead of failing the run -- the caller
    reports which method actually ran, so the result is never mislabelled.
    """
    try:
        import optuna
    except ImportError:
        return None
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))


@dataclass
class Trial:
    index: int
    params: dict
    score: float | None  # mean MASE across the tuning folds; None = fit failed
    is_base: bool = False


@dataclass
class TuningResult:
    family: str
    variant: str
    method: str
    budget_trials: int
    n_trials: int
    n_scored: int
    base_score: float | None
    best_score: float | None
    best_params: dict
    median_score: float | None
    spread_ratio: float | None  # best / median -- lower means best is far ahead of typical
    wide_spread: bool
    improved: bool  # best strictly better than base
    stopped_reason: str
    trials: list[Trial] = field(default_factory=list)


def _median(vals: list[float]) -> float | None:
    return float(np.median(vals)) if vals else None


def tune_model(
    family: str,
    variant: str,
    score_fn,
    max_trials: int | None = None,
    seed: int = 0,
    timeout_s: float | None = INNER_TIMEOUT_S,
    patience: int = EARLY_STOP_PATIENCE,
    progress_cb=None,
    method: str = DEFAULT_SEARCH_METHOD,
) -> TuningResult:
    """Search `family`'s space, scored by `score_fn(params)` (lower is
    better -- caller supplies mean MASE across the validation folds).
    Trial 0 is always the base configuration, so `best_score` can never
    be worse than `base_score`.

    `method` is "random" (sampled draws, the default), "grid" (the full
    cartesian product of `GRID_SPACES`) or "optuna" (TPE: each draw is
    conditioned on what the earlier ones scored). Grid is the slower
    option, not the faster one -- its cost is the product of its axes.

    Optuna is driven through ask/tell rather than `study.optimize`, so
    the loop below is the same loop for all three methods: trial 0 is
    still the base configuration by construction, the same patience and
    timeout apply, and every draw is still recorded as a `Trial`. Handing
    the search to `optimize` would have put the stopping rules inside
    optuna and made "best can never be worse than base" a thing to hope
    for rather than a property of the code.

    `timeout_s=None` removes the time limit entirely. This runs as a
    background job, so a long search is a legitimate choice -- but an
    unbounded grid on a long horizon can run for hours, which is why the
    caller shows the trial count and fit count before starting.
    """
    # The reported family stays what the row is CALLED; only the space it
    # searches is resolved, so a pooled row still reads "Global pooled".
    space = tuning_family(family, variant)
    method = method if method in SEARCH_METHODS else DEFAULT_SEARCH_METHOD
    study = _optuna_study(seed) if method == "optuna" else None
    if method == "optuna" and study is None:
        # Said plainly rather than silently: the result records what
        # actually ran, so a screen reading "optuna" always means optuna.
        method = "random"
    grid = grid_params(space) if method == "grid" else []
    if max_trials is not None:
        budget = max_trials
    else:
        budget = len(grid) if method == "grid" and grid else MAX_TRIALS.get(space, 0)
    rng = np.random.default_rng(seed)
    base = dict(BASE_PARAMS.get(space, {}))

    trials: list[Trial] = []
    started = time.monotonic()
    stopped_reason = "completed"
    since_improvement = 0
    best_score: float | None = None
    best_params: dict = base

    for i in range(budget):
        ask = None
        if method == "grid" and grid:
            if i >= len(grid):
                break
            params = grid[i]
        elif method == "optuna" and i > 0:
            ask = study.ask()
            params = suggest_params(space, ask)
        else:
            # Trial 0 is the base configuration whatever the method, which
            # is what makes `best_score <= base_score` true by
            # construction rather than by luck of the draw.
            params = base if i == 0 else sample_params(space, rng)
        if progress_cb:
            progress_cb(i + 1, budget)
        try:
            score = score_fn(params)
        except Exception as exc:  # noqa: BLE001 - one bad draw shouldn't sink the search
            # Kept going, but written down: a search whose trials all raise
            # used to finish as "tuned" with nothing on record to say why.
            _log.warning("tuning %s · %s trial %d/%d failed: %s: %s  params=%s",
                         family, variant, i + 1, budget, type(exc).__name__, exc, params)
            score = None
        if ask is not None:
            # A failed or non-finite trial is told to the sampler as a
            # bad region rather than hidden from it; TPE learns from
            # where the space breaks as much as from where it works.
            study.tell(ask, float(score) if score is not None and np.isfinite(score) else float("inf"))
        trials.append(Trial(index=i, params=params, score=score, is_base=i == 0))

        if score is not None and np.isfinite(score) and (best_score is None or score < best_score):
            best_score, best_params = float(score), params
            since_improvement = 0
        else:
            since_improvement += 1

        # A grid is meant to be exhaustive, so early stopping would make
        # it a partial grid with no record of what was skipped. It only
        # applies to random search.
        if method != "grid" and patience and since_improvement >= patience:
            stopped_reason = f"early stop after {patience} trials without improvement"
            break
        if timeout_s is not None and time.monotonic() - started > timeout_s:
            stopped_reason = f"timeout after {timeout_s:.0f}s"
            break

    scored = [t.score for t in trials if t.score is not None and np.isfinite(t.score)]
    base_trial = next((t for t in trials if t.is_base), None)
    base_score = base_trial.score if base_trial else None
    median_score = _median(scored)
    spread = (best_score / median_score) if (best_score and median_score) else None
    # Only meaningful once there are enough trials for a median to mean
    # anything -- with 3 scored trials "best vs median" is noise.
    wide = bool(spread is not None and spread < WIDE_SPREAD_RATIO and len(scored) >= 5)

    _log.info("tuning %s · %s finished: %d/%d trials (%d scored) · %s · base %s → best %s",
              family, variant, len(trials), budget, len(scored), stopped_reason,
              _fmt_score(base_score), _fmt_score(best_score))
    return TuningResult(
        family=family, variant=variant, method=method, budget_trials=budget,
        n_trials=len(trials), n_scored=len(scored),
        base_score=base_score, best_score=best_score, best_params=best_params,
        median_score=median_score, spread_ratio=round(spread, 4) if spread else None,
        wide_spread=wide,
        improved=bool(best_score is not None and base_score is not None and best_score < base_score),
        stopped_reason=stopped_reason, trials=trials,
    )


def estimate_cost(families: list[str], n_folds: int, method: str = DEFAULT_SEARCH_METHOD) -> dict:
    """The spec's "cost shown first" box: trials x folds before anyone
    commits to a run."""
    per_model = [(f, trial_budget(f, method)) for f in families]
    total_trials = sum(t for _, t in per_model)
    total_fits = total_trials * max(1, n_folds)
    return {
        "models": len(families),
        "method": method,
        "trials_total": total_trials,
        "folds": n_folds,
        "fits": total_fits,
        "per_model": [{"family": f, "trials": t} for f, t in per_model],
    }


def _fmt_score(v) -> str:
    return f"{v:.4f}" if v is not None and np.isfinite(v) else "—"
