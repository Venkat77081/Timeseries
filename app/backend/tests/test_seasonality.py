"""Unit tests for Phase E step 18 (seasonality assessment)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest.seasonality import assess_seasonality


def _multiplicative_series(m=12, n_cycles=9, base=100.0, growth=1.15, amp_ratio=0.2):
    """Level grows each cycle; seasonal swing grows *with* the level (ratio stays ~constant)."""
    values = []
    level = base
    for _cycle in range(n_cycles):
        for month in range(m):
            seasonal_mult = 1 + amp_ratio * np.sin(2 * np.pi * month / m)
            values.append(level * seasonal_mult)
        level *= growth
    return pd.Series(values)


def _additive_series(m=12, n_cycles=9, base=100.0, growth=1.15, amp=20.0):
    """Level grows each cycle; the seasonal swing stays a constant absolute amount."""
    values = []
    level = base
    for _cycle in range(n_cycles):
        for month in range(m):
            seasonal_add = amp * np.sin(2 * np.pi * month / m)
            values.append(level + seasonal_add)
        level *= growth
    return pd.Series(values)


def test_multiplicative_series_detected_as_multiplicative():
    train = _multiplicative_series()
    result = assess_seasonality(train, seasonal_period=12)
    assert result.applicable is True
    assert result.mode == "multiplicative"
    assert result.ratio_cv < result.absolute_cv


def test_additive_series_detected_as_additive():
    train = _additive_series()
    result = assess_seasonality(train, seasonal_period=12)
    assert result.applicable is True
    assert result.mode == "additive"
    assert result.absolute_cv < result.ratio_cv


def test_spec_example_ratio_flat_absolute_growing_is_multiplicative():
    """Spec's own worked numbers: amplitude/level 0.18, 0.19, 0.17 (flat)
    while absolute swing grows 18 -> 41 -> 68 -> multiplicative."""
    # construct 3 blocks directly matching that shape, m=4 for simplicity
    block_levels = [100.0, 220.0, 400.0]
    ratios = [0.18, 0.19, 0.17]
    m = 4
    values = []
    for level, ratio in zip(block_levels, ratios):
        half_amp = level * ratio / 2
        cycle = [level - half_amp, level, level + half_amp, level]
        values.extend(cycle * 6)  # >= MIN_CYCLES_PER_BLOCK
    train = pd.Series(values)
    result = assess_seasonality(train, seasonal_period=m, n_blocks=3)
    assert result.mode == "multiplicative"


def test_insufficient_history_marks_not_applicable():
    train = pd.Series(range(10))  # far too short for m=12, n_blocks=3
    result = assess_seasonality(train, seasonal_period=12)
    assert result.applicable is False
    assert "Not enough" in result.reason


def test_seasonal_period_of_one_is_not_applicable():
    train = pd.Series(range(100))
    result = assess_seasonality(train, seasonal_period=1)
    assert result.applicable is False


def test_strength_label_strong_for_large_amplitude_ratio():
    train = _multiplicative_series(amp_ratio=0.4)
    result = assess_seasonality(train, seasonal_period=12)
    assert result.strength == "strong"


def test_runs_for_intermittent_series_too():
    """An intermittent series can carry real seasonal demand -- mostly
    zeros, events far more frequent in one part of the cycle. This must
    not be skipped or special-cased away just because the series is
    sparse."""
    m = 12
    values = []
    for _cycle in range(6):
        cycle_vals = [0.0] * m
        cycle_vals[11] = 50.0  # a December spike
        values.extend(cycle_vals)
    train = pd.Series(values)
    result = assess_seasonality(train, seasonal_period=m)
    assert result.applicable is True
    assert result.mode in ("additive", "multiplicative")


# ----------------------------------- the amplitude is seasonality, not trend
def _seasonal(level, swing_fraction=None, swing_units=None, n=180, m=12):
    x = np.arange(n)
    sin = np.sin(2 * np.pi * (x % m) / m)
    base = level(x)
    if swing_fraction is not None:
        return pd.Series(base * (1 + swing_fraction * sin))
    return pd.Series(base + swing_units * sin)


def test_a_multiplicative_swing_is_measured_at_its_real_size():
    """A block carries a trend, and the per-position means carry it too:
    position 11 sits eleven periods later than position 0 in every cycle.
    Measured raw, a true 20% swing read 17.6% on a linear trend and 13.1%
    on an exponential one -- and 13.1% is under the 15% threshold, so a
    strongly seasonal series was reported weak."""
    linear = _seasonal(lambda x: 1000 + 6 * x, swing_fraction=0.10)
    result = assess_seasonality(linear, 12)
    for block in result.blocks:
        assert block.amplitude_ratio == pytest.approx(0.20, abs=0.01)
    assert result.strength == "strong"
    assert result.mode == "multiplicative"


def test_the_same_swing_on_an_exponential_level_is_not_called_weak():
    exponential = _seasonal(lambda x: 1000 * 1.012 ** x, swing_fraction=0.10)
    result = assess_seasonality(exponential, 12)
    for block in result.blocks:
        assert block.amplitude_ratio == pytest.approx(0.20, abs=0.01)
    assert result.strength == "strong", "a 20% swing is strong however steeply the level grows"
    assert result.mode == "multiplicative"


def test_an_additive_swing_keeps_a_constant_amplitude_across_blocks():
    """The other half: detrending must not turn a constant swing into a
    varying one, or every additive series would read as multiplicative."""
    additive = _seasonal(lambda x: 1000 + 6 * x, swing_units=100)
    result = assess_seasonality(additive, 12)
    amplitudes = [b.amplitude for b in result.blocks]
    for amplitude in amplitudes:
        assert amplitude == pytest.approx(200.0, abs=1.0)
    assert result.absolute_cv == pytest.approx(0.0, abs=0.002)
    assert result.mode == "additive"


def test_the_block_level_still_describes_the_block():
    """Detrending is mean-preserving, so `level` and the ratio keep saying
    what they say."""
    series = _seasonal(lambda x: 1000 + 6 * x, swing_units=100)
    result = assess_seasonality(series, 12)
    used = series.iloc[len(series) - result.rows_used:].reset_index(drop=True)
    size = result.rows_used // len(result.blocks)
    for i, block in enumerate(result.blocks):
        assert block.level == pytest.approx(float(used.iloc[i * size:(i + 1) * size].mean()), abs=1e-6)


def test_gaps_in_the_train_target_do_not_shift_the_seasonal_phase():
    """Recording outages stay NaN through step 13, and step 15's imputation
    is not applied before step 18. Dropping the NaN before reading position
    from row order used to shift every later value onto the wrong seasonal
    position, shrinking the amplitude and flipping the mode."""
    rng = np.random.default_rng(0)
    t = np.arange(240)
    clean = pd.Series(100 + 0.3 * t + 20 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 1, len(t)))
    gappy = clean.copy()
    for start in (40, 100, 170):
        gappy.iloc[start:start + 5] = np.nan

    base = assess_seasonality(clean, 12)
    result = assess_seasonality(gappy, 12)

    assert result.mode == base.mode == "additive"
    assert result.strength == "strong"
    for a, b in zip(result.blocks, base.blocks):
        assert a.amplitude == pytest.approx(b.amplitude, rel=0.05)
