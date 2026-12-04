"""Unit tests for step 30's rolling-origin fold generator."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest.folds import generate_rolling_folds


def test_generates_max_folds_with_enough_history():
    dates = pd.Series(pd.date_range("2010-01-01", periods=200, freq="MS"))
    folds = generate_rolling_folds(dates, horizon=3, gate_floor=30, max_folds=5)
    assert len(folds) == 5


def test_folds_are_strictly_ordered_oldest_origin_first():
    dates = pd.Series(pd.date_range("2010-01-01", periods=200, freq="MS"))
    folds = generate_rolling_folds(dates, horizon=3, gate_floor=30, max_folds=5)
    for i in range(1, len(folds)):
        assert folds[i].train_periods > folds[i - 1].train_periods
        assert folds[i].index == folds[i - 1].index + 1


def test_fewer_folds_when_history_is_short():
    dates = pd.Series(pd.date_range("2010-01-01", periods=40, freq="MS"))
    folds = generate_rolling_folds(dates, horizon=3, gate_floor=30, max_folds=5)
    assert 0 < len(folds) < 5
    for f in folds:
        assert f.train_periods >= 30


def test_no_folds_when_history_never_clears_the_gate():
    dates = pd.Series(pd.date_range("2010-01-01", periods=20, freq="MS"))
    folds = generate_rolling_folds(dates, horizon=3, gate_floor=30, max_folds=5)
    assert folds == []


def test_validate_window_length_matches_horizon():
    dates = pd.Series(pd.date_range("2010-01-01", periods=100, freq="MS"))
    folds = generate_rolling_folds(dates, horizon=4, gate_floor=30, max_folds=3)
    assert all(f.validate_periods == 4 for f in folds)


def test_folds_never_touch_periods_beyond_what_was_passed_in():
    # simulates the caller passing only pre-test (train+validation) dates
    dates = pd.Series(pd.date_range("2010-01-01", periods=50, freq="MS"))
    folds = generate_rolling_folds(dates, horizon=3, gate_floor=30, max_folds=5)
    last_fold = folds[-1]
    assert pd.Timestamp(last_fold.validate_end_date) <= dates.iloc[-1]
