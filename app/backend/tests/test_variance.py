"""Unit tests for Phase E step 17 (variance stabilisation)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest.variance import (
    block_variance_test,
    retransform_mean_boxcox,
    retransform_mean_log,
    t_dist_two_sided_p,
    variance_stabilisation,
)


def test_t_distribution_matches_known_critical_value():
    # for df=10, a two-sided p=0.05 critical t-value is ~2.228
    p = t_dist_two_sided_p(2.228, 10)
    assert p == pytest.approx(0.05, abs=0.005)


def test_t_distribution_large_t_gives_tiny_p():
    p = t_dist_two_sided_p(10.0, 20)
    assert p < 0.001


def test_block_test_detects_level_dependent_variance():
    rng = np.random.default_rng(4)
    # variance grows with level: 6 blocks, increasing mean AND std
    blocks = []
    for i in range(6):
        level = 50 + i * 40
        blocks.append(rng.normal(level, 2 + i * 3, 100))
    train = pd.Series(np.concatenate(blocks))
    result = block_variance_test(train, n_blocks=6)
    assert result is not None
    assert result.slope > 0
    assert result.significant_positive is True


def test_block_test_no_effect_on_stable_variance():
    rng = np.random.default_rng(5)
    blocks = []
    for i in range(6):
        level = 50 + i * 40  # level still rises
        blocks.append(rng.normal(level, 5, 100))  # but std stays constant
    train = pd.Series(np.concatenate(blocks))
    result = block_variance_test(train, n_blocks=6)
    assert result is not None
    assert result.significant_positive is False


def test_variance_stabilisation_skips_for_intermittent():
    train = pd.Series([0.0] * 50 + [10.0, 20.0, 5.0])
    result = variance_stabilisation(train, "Lumpy")
    assert result.applicable is False
    assert result.transform is None
    assert "mixture artefact" in result.skip_reason


def test_variance_stabilisation_skips_for_intermittent_label_intermittent_too():
    train = pd.Series([0.0] * 50 + [10.0, 20.0, 5.0])
    result = variance_stabilisation(train, "Intermittent")
    assert result.applicable is False


def test_variance_stabilisation_picks_log1p_for_nonnegative_with_zeros():
    rng = np.random.default_rng(6)
    blocks = []
    for i in range(6):
        level = 10 + i * 30
        blocks.append(np.clip(rng.normal(level, level * 0.3, 100), 0, None))
    blocks[0] = np.concatenate([blocks[0], [0.0, 0.0, 0.0]])  # guarantee an exact zero is present
    train = pd.Series(np.concatenate(blocks))
    assert float(train.min()) == 0.0
    result = variance_stabilisation(train, "Smooth")
    assert result.applicable is True
    if result.accepted:
        assert result.transform.kind == "log1p"


def test_variance_stabilisation_picks_boxcox_for_strictly_positive():
    rng = np.random.default_rng(8)
    blocks = []
    for i in range(6):
        level = 10 + i * 30
        vals = rng.normal(level, level * 0.3, 100)
        blocks.append(np.clip(vals, 0.5, None))  # strictly positive, never touches 0
    train = pd.Series(np.concatenate(blocks))
    result = variance_stabilisation(train, "Erratic")
    if result.accepted:
        assert result.transform.kind == "boxcox"
        assert result.transform.lam is not None


def test_variance_stabilisation_rejects_transform_that_does_not_help():
    rng = np.random.default_rng(9)
    train = pd.Series(rng.normal(100, 5, 600))  # already stable variance
    result = variance_stabilisation(train, "Smooth")
    assert result.accepted is False
    assert result.transform is None


def test_retransform_log_mean_exceeds_naive_inverse():
    """E[y] ~= exp(mu)*exp(sigma2/2) is always >= the naive exp(mu) when
    sigma2 > 0 -- the whole point of the correction."""
    mu, sigma2 = 3.0, 0.5
    naive = np.exp(mu)
    corrected = retransform_mean_log(mu, sigma2)
    assert corrected > naive


def test_retransform_boxcox_formula_runs_and_is_finite():
    result = retransform_mean_boxcox(y_star=100.0, sigma2_hat=4.0, lam=0.3, y_hat=50.0)
    assert np.isfinite(result)


# ================================================== forward / inverse (wired)
from ingest.variance import (  # noqa: E402
    TransformSpec,
    apply_transform,
    back_transform_forecast,
    fit_transform_spec,
    invert_transform,
    transformed_space_sigma2,
)


@pytest.mark.parametrize("spec", [
    TransformSpec("boxcox", 0.0), TransformSpec("boxcox", 0.5),
    TransformSpec("boxcox", -0.5), TransformSpec("log1p", None, 1.0),
])
def test_forward_then_inverse_returns_the_original_values(spec):
    v = pd.Series([1.0, 5.0, 10.0, 100.0, 1000.0])
    back = invert_transform(apply_transform(v, spec).to_numpy(), spec)
    assert np.allclose(back, v.to_numpy())


@pytest.mark.parametrize("spec", [TransformSpec("boxcox", 0.0), TransformSpec("log1p", None, 1.0)])
def test_a_missing_observation_stays_missing_through_the_transform(spec):
    v = pd.Series([1.0, np.nan, 10.0])
    t = apply_transform(v, spec)
    assert bool(t.isna().iloc[1])
    assert t.notna().iloc[0] and t.notna().iloc[2]


def test_out_of_domain_values_become_nan_not_infinity():
    # log of a non-positive value is -inf, and one infinity poisons every
    # statistic downstream. The fitters already know how to carry a NaN.
    t = apply_transform(pd.Series([-5.0, 0.0, 10.0]), TransformSpec("boxcox", 0.0))
    assert np.isfinite(t.dropna().to_numpy()).all()
    assert int(t.isna().sum()) == 2


def test_the_bias_correction_lifts_the_mean_above_the_naive_inverse():
    # The naive inverse is the conditional MEDIAN. Shipping it as the mean
    # is a systematically low forecast that gets worse as residual variance
    # grows -- which is the whole reason retransform_mean_* exists.
    spec = TransformSpec("boxcox", 0.0)
    mean_t = np.array([2.0, 2.0, 2.0])
    naive = invert_transform(mean_t, spec)
    corrected, _, _ = back_transform_forecast(mean_t, None, None, spec, np.array([0.5, 0.5, 0.5]))
    assert (corrected > naive).all()


def test_zero_residual_variance_leaves_the_mean_at_the_naive_inverse():
    spec = TransformSpec("boxcox", 0.0)
    mean_t = np.array([2.0, 3.0])
    corrected, _, _ = back_transform_forecast(mean_t, None, None, spec, np.zeros(2))
    assert np.allclose(corrected, invert_transform(mean_t, spec))


def test_interval_bounds_get_the_naive_inverse_with_no_correction():
    # Quantiles are preserved under any monotone transform; the mean is not.
    spec = TransformSpec("boxcox", 0.0)
    lo, hi = np.array([1.0, 1.0]), np.array([3.0, 3.0])
    _, lo_out, hi_out = back_transform_forecast(np.array([2.0, 2.0]), lo, hi, spec, np.array([0.5, 0.5]))
    assert np.allclose(lo_out, invert_transform(lo, spec))
    assert np.allclose(hi_out, invert_transform(hi, spec))


def test_sigma2_prefers_the_models_own_interval():
    mean = np.array([10.0, 10.0])
    lo, hi = np.array([8.04, 4.12]), np.array([11.96, 15.88])  # sigma 1 then 3
    s2 = transformed_space_sigma2(mean, lo, hi, pd.Series([1.0, 2.0, 3.0]))
    assert s2[0] == pytest.approx(1.0, rel=1e-2)
    assert s2[1] == pytest.approx(9.0, rel=1e-2)


def test_sigma2_falls_back_when_the_caller_skipped_intervals():
    # Step 31 ranks on MASE and doesn't pay for the interval CV, so the
    # correction still has to come from somewhere.
    s2 = transformed_space_sigma2(np.array([1.0, 2.0]), None, None, pd.Series([1.0, 2.0, 3.0, 4.5]))
    assert len(s2) == 2
    assert np.isfinite(s2).all() and (s2 >= 0).all()


def test_no_transform_is_fitted_for_an_intermittent_series():
    y = pd.Series([0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 12.0, 0.0] * 12)
    assert fit_transform_spec(y, "Lumpy") is None


def test_no_transform_is_fitted_when_variance_is_already_stable():
    rng = np.random.default_rng(0)
    y = pd.Series(100 + rng.normal(0, 5, 300))  # constant spread at every level
    assert fit_transform_spec(y, "Smooth") is None


def test_a_transform_is_fitted_when_spread_grows_with_the_level():
    rng = np.random.default_rng(1)
    t = np.arange(400)
    level = 100 * np.exp(0.006 * t)
    y = pd.Series(level * (1 + rng.normal(0, 0.15, 400)))
    spec = fit_transform_spec(y.clip(lower=1.0), "Smooth")
    assert spec is not None
    assert spec.kind in ("boxcox", "log1p")


# ================================================== transform_mode auto/on/off
def _flat_variance_series():
    rng = np.random.default_rng(0)
    return pd.Series(100 + rng.normal(0, 5, 300))  # constant spread at every level


def test_off_never_transforms_even_when_the_block_test_accepts():
    rng = np.random.default_rng(1)
    t = np.arange(400)
    y = pd.Series(100 * np.exp(0.006 * t) * (1 + rng.normal(0, 0.15, 400))).clip(lower=1.0)
    assert fit_transform_spec(y, "Smooth", "auto") is not None
    assert fit_transform_spec(y, "Smooth", "off") is None


def test_auto_declines_when_the_block_test_found_nothing_to_fix():
    assert fit_transform_spec(_flat_variance_series(), "Smooth", "auto") is None


def test_on_forces_a_transform_the_block_test_rejected():
    spec = fit_transform_spec(_flat_variance_series(), "Smooth", "on")
    assert spec is not None
    assert spec.kind in ("boxcox", "log1p")


def test_on_forces_a_transform_for_an_intermittent_series_too():
    # "auto" skips intermittent series because the block test is
    # uninformative there, not because a transform is impossible. "on" is an
    # explicit request and is honoured.
    y = pd.Series(([0.0] * 7 + [9.0]) * 40)
    assert fit_transform_spec(y, "Lumpy", "auto") is None
    assert fit_transform_spec(y, "Lumpy", "on") is not None


def test_on_still_declines_where_the_transform_is_undefined():
    # Negative values: log/Box-Cox have no answer. "on" is a request, not a
    # licence to return NaN for every row.
    rng = np.random.default_rng(2)
    y = pd.Series(rng.normal(0, 5, 300))
    assert float(y.min()) < 0
    assert fit_transform_spec(y, "Smooth", "on") is None


def test_a_zero_floored_series_forces_log1p_not_boxcox():
    y = pd.Series([0.0, 1.0, 2.0, 3.0] * 50)
    spec = fit_transform_spec(y, "Smooth", "on")
    assert spec.kind == "log1p"
