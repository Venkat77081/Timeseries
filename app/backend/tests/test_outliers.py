"""Unit tests for Phase E step 16 (outlier detection)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest.outliers import (
    detect_outliers,
    detect_outliers_intermittent,
    detect_outliers_standard,
    winsorize_confirmed_errors,
)


def _dates(n):
    return pd.Series(pd.date_range("2024-01-01", periods=n, freq="D"))


def test_standard_flags_a_clear_outlier():
    rng = np.random.default_rng(7)
    values = list(rng.normal(20, 2, 30)) + [500.0]  # a Diwali-style spike
    train = pd.Series(values)
    result = detect_outliers_standard(train, _dates(len(values)))
    assert len(result.points) == 1
    assert result.points[0].value == 500.0
    assert abs(result.points[0].robust_z) > 4.0


def test_standard_no_false_positives_on_stable_series():
    rng = np.random.default_rng(1)
    values = rng.normal(100, 2, 200)
    train = pd.Series(values)
    result = detect_outliers_standard(train, _dates(len(values)))
    assert len(result.points) == 0


def test_mad_zero_guard_matches_spec_example():
    """0,0,0,0,0,0,50,0,0,100 -> median 0, MAD 0 -> the ordinary z-score
    is undefined for every non-zero point. The standard path must guard
    this rather than dividing by zero."""
    train = pd.Series([0, 0, 0, 0, 0, 0, 50, 0, 0, 100], dtype=float)
    result = detect_outliers_standard(train, _dates(10))
    assert result.mad == 0.0
    assert result.points == []
    assert "undefined" in result.note.lower()


def test_intermittent_path_separates_zero_from_demand_sizes():
    """Same spec example, run through the intermittent path instead: the
    zero periods are excluded before computing the robust bounds, so the
    non-zero demand sizes (50, 100) get a real median/MAD to compare
    against instead of an undefined one."""
    train = pd.Series([0, 0, 0, 0, 0, 0, 50, 0, 0, 100], dtype=float)
    result = detect_outliers_intermittent(train, _dates(10))
    assert result.mad is not None
    assert result.mad >= 0


def test_intermittent_requires_stronger_evidence_than_standard():
    """A large but not extreme non-zero demand event should be less
    readily flagged on the intermittent path (higher threshold) than the
    standard path would flag an equivalent relative deviation."""
    # non-zero demand sizes with one moderately large event
    values = [0.0] * 20 + [10.0, 12.0, 9.0, 11.0, 10.0, 40.0]
    train = pd.Series(values)
    standard = detect_outliers_standard(train, _dates(len(values)))
    intermittent = detect_outliers_intermittent(train, _dates(len(values)))
    # intermittent threshold is strictly higher
    assert intermittent.threshold > standard.threshold


def test_detect_outliers_routes_by_label():
    values = [0.0] * 20 + [5.0, 5.0, 5.0, 5.0, 5.0]
    train = pd.Series(values)
    dates = _dates(len(values))
    lumpy_result = detect_outliers(train, dates, "Lumpy")
    assert lumpy_result.method == "intermittent"
    standard_result = detect_outliers(train, dates, "Smooth")
    assert standard_result.method == "standard"
    none_label_result = detect_outliers(train, dates, None)
    assert none_label_result.method == "standard"


def test_winsorize_only_touches_confirmed_indices():
    train = pd.Series([10.0, 12.0, 11.0, 500.0, 13.0, -90.0, 12.0])
    out = winsorize_confirmed_errors(train, confirmed_error_indices=[3, 5])
    assert out.iloc[3] < 500.0
    assert out.iloc[5] > -90.0
    # untouched points are identical
    assert out.iloc[0] == train.iloc[0]
    assert out.iloc[1] == train.iloc[1]


def test_winsorize_no_confirmed_indices_is_a_no_op():
    train = pd.Series([10.0, 12.0, 500.0])
    out = winsorize_confirmed_errors(train, confirmed_error_indices=[])
    assert out.equals(train)


def test_clip_bounds_come_from_train_only_when_given():
    # Phase G clips the whole train+validation+test window, which is
    # right -- but letting the later rows decide WHERE the clip lands is
    # a train/test leak. Here the test window is on a far larger scale,
    # which would hide a genuine train-window error entirely.
    train = [10.0, 20.0, 500.0, 30.0, 40.0, 45.0, 50.0, 55.0, 58.0, 60.0]
    values = pd.Series(train + [5000.0, 5500.0, 6000.0])
    bounds_from = values.iloc[: len(train)]

    leaked = winsorize_confirmed_errors(values, [2])
    fixed = winsorize_confirmed_errors(values, [2], bounds_from=bounds_from)
    assert leaked.iloc[2] == 500.0  # the test scale swallowed the error
    assert fixed.iloc[2] < 500.0


def test_bounds_from_defaults_to_the_series_being_clipped():
    # Callers that already pass train-only rows keep their behaviour.
    train = pd.Series([1.0, 2.0, 99.0, 3.0, 4.0])
    assert winsorize_confirmed_errors(train, [2]).equals(
        winsorize_confirmed_errors(train, [2], bounds_from=train)
    )


def test_winsorize_is_a_noop_when_the_bounds_window_is_empty():
    values = pd.Series([1.0, 2.0, 99.0])
    out = winsorize_confirmed_errors(values, [2], bounds_from=pd.Series(dtype=float))
    assert out.iloc[2] == 99.0
