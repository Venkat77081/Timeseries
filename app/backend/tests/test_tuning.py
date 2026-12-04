"""Unit tests for step 31 (hyperparameter tuning) and step 32 (the
promotion gate)."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest.promotion import (
    PROMOTION_MARGIN,
    WIDE_SPREAD_MARGIN,
    evaluate_promotion,
    gate_margin,
    loses_to_benchmark,
)
from ingest import tuning
from ingest.tuning import (
    BASE_PARAMS,
    GRID_SPACES,
    MAX_TRIALS,
    SEARCH_SPACE_REFERENCE,
    estimate_cost,
    grid_params,
    grid_size,
    is_tunable,
    trial_budget,
    sample_params,
    tune_model,
)


# ------------------------------------------------------------ search space
def test_structural_choices_are_absent_from_every_search_space():
    # "What tuning must not touch": anything that changes what data the
    # model sees rather than how it fits. Enforced by the spaces simply
    # not containing these knobs.
    forbidden = {"lags", "lag_set", "window", "windows", "seasonal_period", "m",
                 "transform", "detrending", "detrending_mode", "forecast_strategy"}
    rng = np.random.default_rng(0)
    for family in MAX_TRIALS:
        for _ in range(5):
            drawn = set(sample_params(family, rng))
            assert not (drawn & forbidden), f"{family} exposes a structural knob: {drawn & forbidden}"


def test_every_tunable_family_has_base_params():
    for family in MAX_TRIALS:
        assert family in BASE_PARAMS


def test_non_tunable_families_are_listed_with_a_reason():
    non_tunable = [r for r in SEARCH_SPACE_REFERENCE if not r["tunable"]]
    assert {r["family"] for r in non_tunable} >= {"ETS", "SARIMA", "Seasonal Naive"}
    for row in non_tunable:
        assert row["parameters"], "a greyed-out family must still say why"


def test_is_tunable_matches_the_budget_table():
    assert is_tunable("XGBoost")
    assert not is_tunable("ETS")
    assert not is_tunable("Seasonal Naive")


# ------------------------------------------------------------ the tuner
def test_trial_zero_is_always_the_base_configuration():
    seen = []

    def score(p):
        seen.append(p)
        return 1.0

    r = tune_model("XGBoost", "standard", score, max_trials=4)
    assert r.trials[0].is_base
    assert seen[0] == BASE_PARAMS["XGBoost"]


def test_best_can_never_be_worse_than_base():
    # Base is in the search space, so the tuner can only match or beat it.
    # This is what makes a tuned model losing at step 32 evidence of
    # overfitting rather than of a badly specified search.
    rng = np.random.default_rng(1)

    def score(p):
        return float(rng.uniform(0.5, 2.0))

    for seed in range(5):
        r = tune_model("RandomForest", "standard", score, max_trials=8, seed=seed)
        assert r.best_score <= r.base_score


def test_improved_flag_is_false_when_base_wins():
    def score(p):
        return 1.0 if p == BASE_PARAMS["Linear/Ridge/Lasso"] else 5.0

    r = tune_model("Linear/Ridge/Lasso", "ridge", score, max_trials=6)
    assert r.best_score == 1.0
    assert r.improved is False


def test_ols_is_not_tunable_but_ridge_and_lasso_are():
    # Plain least squares has no hyperparameter; Ridge and Lasso search alpha.
    from ingest.tuning import is_tunable
    assert not is_tunable("Linear/Ridge/Lasso", "ols")
    assert is_tunable("Linear/Ridge/Lasso", "ridge")
    assert is_tunable("Linear/Ridge/Lasso", "lasso")


def test_wide_spread_flagged_when_best_is_far_ahead_of_median():
    scores = iter([1.0, 1.0, 1.0, 1.0, 1.0, 0.2])

    def score(p):
        return next(scores)

    r = tune_model("XGBoost", "standard", score, max_trials=6, patience=99)
    assert r.best_score == pytest.approx(0.2)
    assert r.wide_spread is True


def test_narrow_spread_not_flagged():
    scores = iter([1.00, 0.99, 0.98, 0.97, 0.96, 0.95])

    def score(p):
        return next(scores)

    r = tune_model("XGBoost", "standard", score, max_trials=6, patience=99)
    assert r.wide_spread is False


def test_wide_spread_not_flagged_on_too_few_trials():
    # best/median is noise with 3 points -- must not trip the wider margin
    scores = iter([1.0, 1.0, 0.1])

    def score(p):
        return next(scores)

    r = tune_model("XGBoost", "standard", score, max_trials=3, patience=99)
    assert r.wide_spread is False


def test_early_stopping_halts_after_patience_without_improvement():
    def score(p):
        return 1.0

    r = tune_model("XGBoost", "standard", score, max_trials=30, patience=3)
    assert r.n_trials < 30
    assert "early stop" in r.stopped_reason


def test_failing_trials_do_not_sink_the_search():
    def score(p):
        if p != BASE_PARAMS["Prophet"]:
            raise RuntimeError("fit blew up")
        return 0.7

    r = tune_model("Prophet", "trend", score, max_trials=5, patience=99)
    assert r.best_score == pytest.approx(0.7)
    assert r.n_scored == 1


def test_cost_estimate_multiplies_trials_by_folds():
    est = estimate_cost(["XGBoost", "Prophet"], 5)
    assert est["trials_total"] == MAX_TRIALS["XGBoost"] + MAX_TRIALS["Prophet"]
    assert est["fits"] == est["trials_total"] * 5


# ------------------------------------------------------------ promotion gate
def test_tuned_promoted_only_past_the_margin():
    # 5% better clears the 3% bar
    out = evaluate_promotion(base_test=1.00, tuned_test=0.95, wide_spread=False)
    assert out.promoted is True
    assert out.delta_pct == pytest.approx(-5.0)


def test_tuned_rejected_when_improvement_is_within_the_margin():
    # 1% better is not worth the extra parameters
    out = evaluate_promotion(base_test=1.00, tuned_test=0.99, wide_spread=False)
    assert out.promoted is False
    assert "margin required" in out.reason


def test_tuned_rejected_when_worse_on_test():
    out = evaluate_promotion(base_test=0.93, tuned_test=0.97, wide_spread=False)
    assert out.promoted is False
    assert out.delta_pct > 0
    assert "worse on test" in out.reason


def test_wide_spread_demands_the_wider_margin():
    # 4% better: clears 3% but not the widened 5%
    narrow = evaluate_promotion(1.00, 0.96, wide_spread=False)
    wide = evaluate_promotion(1.00, 0.96, wide_spread=True)
    assert narrow.promoted is True
    assert wide.promoted is False
    assert "wide trial spread" in wide.reason


def test_gate_margin_values():
    assert gate_margin(False) == PROMOTION_MARGIN
    assert gate_margin(True) == WIDE_SPREAD_MARGIN


def test_missing_score_never_promotes():
    assert evaluate_promotion(None, 0.5, False).promoted is False
    assert evaluate_promotion(0.5, None, False).promoted is False


# ------------------------------------------------------------ the hard floor
def test_hard_floor_compares_to_the_benchmark_not_to_one():
    # The real case: a non-seasonal series where the benchmark's own test
    # MASE is 2.95. A model at 1.76 beats it decisively and must survive,
    # even though a literal "MASE >= 1.0" reading would disqualify it.
    assert loses_to_benchmark(1.76, 2.95) is False
    assert loses_to_benchmark(3.10, 2.95) is True


def test_hard_floor_falls_back_to_one_without_a_benchmark_score():
    assert loses_to_benchmark(1.20, None) is True
    assert loses_to_benchmark(0.80, None) is False


def test_hard_floor_treats_a_missing_model_score_as_failing():
    assert loses_to_benchmark(None, 2.95) is True


def test_identical_scores_are_not_described_as_worse_on_test():
    # The base config is trial 0, so the search settling back on it is a
    # normal outcome -- describing two identical rows as "better on
    # validation, worse on test" was plainly false.
    out = evaluate_promotion(base_test=0.97, tuned_test=0.97, wide_spread=False)
    assert out.promoted is False
    assert "found nothing better" in out.reason


# ------------------------------------------------------------ search method
def test_grid_trial_zero_is_the_base_configuration():
    # The "base is trial 0" invariant has to hold for grid exactly as it
    # does for random, or step 32's adjudication loses its meaning.
    for family in GRID_SPACES:
        assert grid_params(family)[0] == BASE_PARAMS[family]


def test_grid_contains_no_duplicate_of_the_base():
    for family in GRID_SPACES:
        combos = grid_params(family)
        assert combos.count(BASE_PARAMS[family]) == 1


def test_grid_is_never_truncated_to_max_trials():
    # Running 30 of 97 combinations would be a grid search in name only.
    assert trial_budget("XGBoost", "grid") == grid_size("XGBoost")
    assert trial_budget("XGBoost", "random") == MAX_TRIALS["XGBoost"]


def test_grid_search_runs_every_combination():
    seen = []

    def score(p):
        seen.append(p)
        return float(len(seen))

    r = tune_model("Croston/SBA", "standard", score, method="grid", patience=99)
    assert r.n_trials == grid_size("Croston/SBA")
    assert r.method == "grid"


def test_grid_search_ignores_early_stopping():
    # A partial grid with no record of what was skipped is worse than
    # either a full grid or an honest random search.
    def score(p):
        return 1.0  # never improves

    r = tune_model("TSB", "standard", score, method="grid", patience=2)
    assert r.n_trials == grid_size("TSB")
    assert "early stop" not in r.stopped_reason


def test_no_timeout_means_the_search_runs_to_completion():
    def score(p):
        return 1.0

    r = tune_model("Croston/SBA", "standard", score, method="grid", timeout_s=None)
    assert r.n_trials == grid_size("Croston/SBA")
    assert r.stopped_reason == "completed"


def test_cost_estimate_reflects_the_chosen_method():
    rnd = estimate_cost(["XGBoost"], 3, "random")
    grd = estimate_cost(["XGBoost"], 3, "grid")
    assert grd["trials_total"] > rnd["trials_total"]  # grid is the slower option
    assert grd["method"] == "grid"


# ---------------------------------------------------------------- optuna
# Added with the LightGBM/CatBoost families and the TPE search method.

def _toy_objective(params):
    """A smooth objective with a known optimum, so a search that models
    the space should beat one that samples it blindly."""
    return abs(float(params.get("learning_rate", 0.1)) - 0.05)


@pytest.mark.parametrize("method", ["random", "grid", "optuna"])
def test_trial_zero_is_the_base_configuration_whatever_the_method(method):
    """The one guarantee the whole screen rests on: the tuner can only
    match or beat the base, because the base is trial 0 by construction
    rather than by luck of the draw."""
    r = tuning.tune_model("XGBoost", "standard", _toy_objective,
                          max_trials=8, method=method, timeout_s=30)
    assert r.trials[0].is_base
    assert r.trials[0].params == tuning.BASE_PARAMS["XGBoost"]
    assert r.base_score is not None
    assert r.best_score <= r.base_score


def test_optuna_records_that_optuna_actually_ran():
    r = tuning.tune_model("XGBoost", "standard", _toy_objective,
                          max_trials=6, method="optuna", timeout_s=30)
    assert r.method == "optuna"
    assert r.n_scored == 6


def test_optuna_falls_back_to_random_rather_than_failing(monkeypatch):
    """A deployment without optuna installed must still tune. The result
    has to say `random`, though -- a screen reading "optuna" over a random
    search would be the wrong kind of graceful."""
    monkeypatch.setattr(tuning, "_optuna_study", lambda seed: None)
    r = tuning.tune_model("XGBoost", "standard", _toy_objective,
                          max_trials=5, method="optuna", timeout_s=30)
    assert r.method == "random", "the run was labelled optuna but optuna was unavailable"
    assert r.n_scored == 5


def test_a_failed_trial_is_told_to_the_sampler_not_hidden_from_it():
    """TPE learns from where the space breaks as much as from where it
    works, and a search that silently dropped failures would keep
    proposing the same broken corner."""
    seen = []

    def flaky(params):
        seen.append(params)
        if len(seen) % 2 == 0:
            raise RuntimeError("this draw does not fit")
        return _toy_objective(params)

    r = tuning.tune_model("XGBoost", "standard", flaky,
                          max_trials=8, method="optuna", timeout_s=30, patience=0)
    assert r.n_trials == 8
    assert r.n_scored < r.n_trials, "no trial failed, so this proves nothing"
    assert r.best_score is not None


@pytest.mark.parametrize("family", ["LightGBM", "CatBoost"])
def test_the_new_families_are_tunable_and_their_draws_fit(family):
    """A search space that produces parameters the estimator rejects is
    worse than no search space, because every trial fails silently and
    the row just reports 'no improvement'."""
    import numpy as np
    from ingest.modeling import _make_ml_estimator

    assert tuning.is_tunable(family)
    assert family in tuning.BASE_PARAMS
    rng = np.random.default_rng(0)
    rows, cols = 80, 6
    X = rng.normal(size=(rows, cols))
    y = X[:, 0] * 2 + rng.normal(size=rows)
    for params in [tuning.BASE_PARAMS[family]] + [tuning.sample_params(family, rng) for _ in range(3)]:
        model = _make_ml_estimator(family, params)
        model.fit(X, y)
        assert np.isfinite(model.predict(X[:2])).all()


@pytest.mark.parametrize("family", ["XGBoost", "LightGBM", "CatBoost", "RandomForest",
                                    "Linear/Ridge/Lasso", "Croston/SBA", "TSB"])
def test_the_optuna_space_covers_every_tunable_family(family):
    """`suggest_params` is a parallel implementation of `sample_params`,
    so the two can drift. This is the check that they have not."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize")
    params = tuning.suggest_params(family, study.ask())
    assert set(params) == set(tuning.BASE_PARAMS[family]), (
        f"{family}: optuna tunes {sorted(params)}, the base config has "
        f"{sorted(tuning.BASE_PARAMS[family])}")
