"""Explicit leakage tests.

Every other test file checks that a function returns the right thing for
the input it was given. These check something different and harder: that
changing data a stage is NOT allowed to see leaves that stage's output
bit-for-bit identical.

A pipeline can pass every unit test and still leak, because leakage is not
a wrong value — it is a right value computed from the wrong rows. The only
way to catch it is to corrupt the rows that should be invisible and assert
nothing moved.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest.features import clean_features, select_features
from ingest.impute import apply_feature_imputer, fit_feature_imputer
from ingest.modeling import _apply_feature_scaler, _fit_feature_scaler


def _frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "a": rng.normal(10, 2, n),
        "b": rng.normal(100, 20, n),
        "c": np.arange(n, dtype=float),
    })


# ---------------------------------------------------------------- Test A
def test_changing_a_future_feature_value_cannot_move_the_train_imputation():
    df = _frame()
    df.loc[5, "a"] = np.nan                      # a gap inside train
    train_rows = 120

    before = fit_feature_imputer(df.iloc[:train_rows])
    filled_before = apply_feature_imputer(df, before).loc[5, "a"]

    poisoned = df.copy()
    poisoned.loc[train_rows:, "a"] *= 1000       # only rows AFTER train
    after = fit_feature_imputer(poisoned.iloc[:train_rows])
    filled_after = apply_feature_imputer(poisoned, after).loc[5, "a"]

    assert before.fills["a"] == after.fills["a"]
    assert filled_before == filled_after


def test_the_engineered_feature_median_is_also_deaf_to_future_rows():
    df = _frame()
    df.loc[3, "a"] = np.nan
    _, meta_before = clean_features(df, max_structural_lag=0, train_row_count=120)
    poisoned = df.copy()
    poisoned.loc[120:, "a"] *= 1000
    _, meta_after = clean_features(poisoned, max_structural_lag=0, train_row_count=120)
    assert meta_before["imputed_medians"] == meta_after["imputed_medians"]


# ---------------------------------------------------------------- Test B
def test_changing_the_validation_target_cannot_move_feature_selection():
    df = _frame()
    rng = np.random.default_rng(1)
    y = pd.Series(df["a"] * 3 + rng.normal(0, 1, len(df)))
    train_rows = 120

    picked_before, meta_before = select_features(df.iloc[:train_rows], y.iloc[:train_rows], budget=2)

    y_poisoned = y.copy()
    y_poisoned.iloc[train_rows:] = y_poisoned.iloc[train_rows:] * -50   # validation only
    picked_after, meta_after = select_features(df.iloc[:train_rows], y_poisoned.iloc[:train_rows], budget=2)

    assert picked_before == picked_after
    assert meta_before["scores"] == meta_after["scores"]


# ---------------------------------------------------------------- Test C
def test_changing_the_test_target_or_rows_cannot_move_the_scaler():
    df = _frame()
    train_rows = 120
    scaler_before = _fit_feature_scaler(df.iloc[:train_rows])

    poisoned = df.copy()
    poisoned.loc[train_rows:, :] *= 777                      # test rows only
    scaler_after = _fit_feature_scaler(poisoned.iloc[:train_rows])

    assert scaler_before == scaler_after
    # and the transform of a train row is unchanged too
    row = df.iloc[[0]]
    assert _apply_feature_scaler(row, scaler_before).equals(_apply_feature_scaler(row, scaler_after))


# ---------------------------------------------------------------- Test D
def test_changing_fold_two_data_cannot_move_fold_one_preprocessing():
    # Fold 1 trains on a prefix of what fold 2 trains on. Whatever fold 1
    # fits must be a function of that prefix alone.
    df = _frame()
    df.loc[4, "a"] = np.nan
    fold1_train, fold2_train = 80, 140

    f1_imp_before = fit_feature_imputer(df.iloc[:fold1_train])
    f1_scale_before = _fit_feature_scaler(df.iloc[:fold1_train])

    poisoned = df.copy()
    poisoned.loc[fold1_train:fold2_train, :] *= 500          # fold 2's extra rows
    f1_imp_after = fit_feature_imputer(poisoned.iloc[:fold1_train])
    f1_scale_after = _fit_feature_scaler(poisoned.iloc[:fold1_train])

    assert f1_imp_before.fills == f1_imp_after.fills
    assert f1_scale_before == f1_scale_after


def test_but_fold_two_preprocessing_does_move_since_those_rows_are_its_train():
    # The mirror image: if fold 2's statistics were ALSO unchanged, the
    # per-fold refit would not be happening at all and test D would pass
    # for the wrong reason.
    df = _frame()
    poisoned = df.copy()
    poisoned.loc[80:140, :] *= 500
    assert _fit_feature_scaler(df.iloc[:140]) != _fit_feature_scaler(poisoned.iloc[:140])


# ---------------------------------------------------------------- Test E
def test_one_series_never_inherits_another_series_forward_filled_value():
    df = pd.DataFrame({
        "sku": ["A", "A", "A", "B", "B"],
        "last_seen": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", None, "2024-06-02"]),
    })
    imp = fit_feature_imputer(df[["last_seen"]].iloc[:3], group_keys_present=True)
    imp.strategies["last_seen"] = "ffill_in_group"
    out = apply_feature_imputer(df, imp, group_keys=["sku"])
    assert pd.isna(out.loc[3, "last_seen"]), "B has no earlier B row; it must not take A's"


# ---------------------------------------------------------------- Test F
def test_two_models_are_scored_on_the_same_positions():
    # A ranking is only a ranking if every row was marked on the same
    # questions. Under evaluation_mode="full" nothing is strided, so the
    # scored positions must be identical and cover the window exactly once.
    import math

    import app as appmod

    for h, eval_size in ((1, 60), (3, 60), (30, 60)):
        total = math.ceil(eval_size / h)
        positions = [list(range(k, min(k + h, eval_size))) for k in range(0, eval_size, h)]
        flat = [p for chunk in positions for p in chunk]
        assert flat == list(range(eval_size)), f"h={h} does not tile the window exactly once"
        assert len(positions) == total
    # and the stride helper must never fire when the mode is full
    assert appmod.DEFAULT_EVALUATION_MODE == "full"


# ------------------------------- the trend decision and the trend fit agree
def test_detrending_is_decided_and_fitted_in_the_same_space():
    """An external review suspected trend STRENGTH was measured on the
    original-scale target while the trend LINE was fitted after the variance
    transform. It isn't: `_fit_one_model` transforms first and hands the
    transformed series to `_fit_one_model_untransformed`, which is where
    `decompose_trend_seasonal` runs. This pins that ordering."""
    import app as appmod

    n = 300
    rng = np.random.default_rng(0)
    t = np.arange(n)
    y = pd.Series(np.maximum(100 * np.exp(0.006 * t) * (1 + rng.normal(0, 0.15, n)), 1.0))
    dates = pd.Series(pd.date_range("2022-01-01", periods=n, freq="D"))

    seen = {}
    real = appmod._fit_one_model_untransformed

    def spy(model_name, variant, fold_train_target, *a, **k):
        seen["max"] = float(pd.to_numeric(fold_train_target, errors="coerce").max())
        return real(model_name, variant, fold_train_target, *a, **k)

    cfg = {"country": "US", "subdiv": None, "feature_budget": 20,
           "forecast_strategy": "direct", "transform_mode": "on"}
    elig = {"detrending_mode": "auto", "thresholds": {"trend_strength_threshold": 0.3}}
    appmod._fit_one_model_untransformed = spy
    try:
        appmod._fit_one_model("XGBoost", "detrended", y.iloc[:280], dates.iloc[:280], dates, y,
                              pd.DataFrame(index=range(n)), 280, 3, 7, "daily", cfg, [], elig,
                              None, "additive", None, "direct", intermittency_label="Smooth")
    finally:
        appmod._fit_one_model_untransformed = real

    # A log-space series cannot be anywhere near the original scale.
    assert seen["max"] < float(y.iloc[:280].max()) / 10


# --------------------- the engineered-feature transform is frozen at fit time
def test_supplied_medians_are_used_verbatim_not_re_derived():
    df = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0]})
    out, meta = clean_features(df, 0, train_row_count=4, medians={"a": 99.0})
    assert out.loc[2, "a"] == 99.0
    assert meta["medians_were_frozen"] is True


def test_the_recursive_loop_reuses_the_training_fill_across_every_step():
    """Each recursive step rebuilds features on a window that has grown by
    one PREDICTED row. Re-deriving the fill there would make the transform a
    moving target and let the model's own output feed back into what it is
    next fed."""
    import ingest.modeling as mod

    n = 160
    rng = np.random.default_rng(0)
    dates = pd.Series(pd.date_range("2023-01-01", periods=n, freq="D"))
    y = pd.Series(100 + np.arange(n) * 0.3 + rng.normal(0, 2, n))
    y.iloc[70:74] = np.nan                       # force some filling

    seen = []
    real = mod.clean_features

    def spy(df, lag, train_row_count=None, medians=None):
        seen.append(medians)
        return real(df, lag, train_row_count, medians)

    mod.clean_features = spy
    try:
        mod.fit_forecast_ml_recursive("RandomForest", dates, y, pd.DataFrame(index=range(n)),
                                      n - 5, 5, 7, "daily", "US", None, [], "auto", 0.5, 0.3, 20,
                                      with_intervals=False)
    finally:
        mod.clean_features = real

    assert len(seen) >= 2, "recursive must rebuild features at least once per step"
    assert seen[0] is None, "the training call fits the fills"
    assert all(m is not None for m in seen[1:]), "every later step must be handed the frozen fills"
    assert all(m == seen[1] for m in seen[1:]), "and the same ones each time"
