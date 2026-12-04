"""Step 18 — seasonality assessment. Independent of both step 14
(intermittency) and step 17 (variance stabilisation) — additive vs.
multiplicative is its own question, assessed directly by comparing
seasonal amplitude across chronological blocks, never inferred from the
step 17 mean-variance slope (a series can show either property without
the other).

Must be run for intermittent series too: an intermittent series can carry
real seasonal demand (mostly zeros, events far more frequent every
December) that Croston/SBA/TSB cannot represent — the label and the
seasonality finding are independent facts that both feed routing.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

N_BLOCKS = 3
MIN_CYCLES_PER_BLOCK = 2
STRONG_RATIO_THRESHOLD = 0.15  # amplitude/level this large or more reads as a strong seasonal swing


@dataclass
class SeasonalBlock:
    level: float
    amplitude: float  # additive: max - min of per-position means, block trend removed first
    amplitude_ratio: float  # amplitude / level -- the multiplicative view


@dataclass
class SeasonalityResult:
    applicable: bool
    reason: str | None
    seasonal_period: int
    blocks: list[SeasonalBlock]
    # How the blocks were cut, so the screen can say what the amplitudes
    # were measured on rather than leaving it to be assumed.
    cycles_per_block: int = 0
    rows_used: int = 0
    rows_dropped: int = 0
    mode: str | None = None  # "additive" | "multiplicative"
    strength: str | None = None  # "strong" | "weak" | "none"
    absolute_cv: float | None = None  # coefficient of variation of block amplitudes
    ratio_cv: float | None = None  # coefficient of variation of block amplitude/level ratios


def _detrended(block: pd.Series, m: int) -> np.ndarray:
    """The block with its own trend removed, mean preserved.

    The amplitude below is max - min of the per-position means, and a
    trend inside the block lands in those means: position 11 sits eleven
    periods later than position 0 in every cycle, so a rising series lifts
    the late positions and a falling one drops them. That is not
    seasonality, and it does not cancel -- it biases the amplitude by
    whatever the trend covers in one cycle, in whichever direction happens
    to oppose or reinforce the seasonal shape. Measured: a series whose
    swing is a true 20% of its level read 17.6% on a linear trend and
    13.1% on an exponential one, and 13.1% is under the 15% threshold, so
    a strongly seasonal series was reported "weak".

    The slope comes from the WHOLE-CYCLE MEANS, not from a fit to every
    point. A mean over a whole cycle contains each seasonal position
    exactly once, so seasonality cancels out of it and what is left is
    trend. Fitting the points directly does not have that property: a
    discrete sine is not orthogonal to a ramp, so an ordinary least
    squares line absorbs about 2% of the swing it is meant to leave
    alone. Measured on a +/-100 swing: cycle means recover 200.0, a
    point-wise fit 196.3.

    The block mean is preserved, so `level` and the amplitude/level ratio
    keep meaning what they say.
    """
    y = block.to_numpy(dtype=float)
    n = len(y)
    cycles = n // m if m > 1 else 0
    if cycles < 2:
        return y
    # NaN-aware: a gap stays in place (so every value keeps its seasonal
    # position) and a cycle with no observations at all drops out of the fit.
    chunks = [y[i * m:(i + 1) * m] for i in range(cycles)]
    keep = [i for i, c in enumerate(chunks) if np.isfinite(c).any()]
    if len(keep) < 2:
        return y
    cycle_means = np.array([np.nanmean(chunks[i]) for i in keep], dtype=float)
    centres = np.array(keep, dtype=float) * m + (m - 1) / 2
    centred = centres - centres.mean()
    denom = float((centred ** 2).sum())
    if denom == 0:
        return y
    slope = float((centred * (cycle_means - cycle_means.mean())).sum() / denom)
    idx = np.arange(n, dtype=float)
    return y - slope * (idx - idx.mean())


def _coefficient_of_variation(values: list[float]) -> float:
    arr = np.array(values, dtype=float)
    mean = arr.mean()
    if mean == 0:
        return float("inf")
    return float(arr.std(ddof=0) / abs(mean))


def assess_seasonality(train_target: pd.Series, seasonal_period: int, n_blocks: int = N_BLOCKS) -> SeasonalityResult:
    m = max(1, int(seasonal_period))
    # Keep gaps IN PLACE. Seasonal position is read from row order below,
    # so dropping NaN first would shift every value after a gap onto the
    # wrong position -- three 5-period outages in a clean monthly sine were
    # enough to cut the measured amplitude from ~40 to ~13 and flip the
    # verdict to "multiplicative". Leading/trailing NaN carry no position
    # information and are trimmed.
    series = pd.to_numeric(train_target, errors="coerce").reset_index(drop=True).astype(float)
    observed = series.notna()
    n = int(observed.sum())
    if n:
        first = int(observed.idxmax())
        last = int(observed[::-1].idxmax())
        series = series.iloc[first:last + 1].reset_index(drop=True)

    if m <= 1:
        return SeasonalityResult(
            applicable=False, reason="Seasonal period is 1 (no cycle to assess).",
            seasonal_period=m, blocks=[], mode=None, strength=None, absolute_cv=None, ratio_cv=None,
        )

    min_needed = n_blocks * m * MIN_CYCLES_PER_BLOCK
    if n < min_needed:
        return SeasonalityResult(
            applicable=False,
            reason=f"Not enough train history: needs >= {min_needed} observed periods ({n_blocks} blocks x {MIN_CYCLES_PER_BLOCK} full cycles), has {n}.",
            seasonal_period=m, blocks=[], mode=None, strength=None, absolute_cv=None, ratio_cv=None,
        )

    # Whole cycles per block, or the amplitude is partly a record of which
    # months each block happened to contain: at m=12 with 170 rows, equal
    # thirds are 4.67 cycles each, so some positions carry five
    # observations and others four while the series is trending. Measured
    # on a real 15-year monthly series that inflated the amplitude spread
    # (absolute_cv) from 0.013 to 0.050 -- the mode verdict survived, but
    # the number it is read from did not describe the seasonality.
    #
    # The guard above (n >= n_blocks * m * MIN_CYCLES_PER_BLOCK) means at
    # least two whole cycles per block are always available here. The most
    # recent rows are the ones kept.
    total = len(series)  # timeline length, gaps included (>= n)
    cycles_per_block = (total // n_blocks) // m
    block_size = cycles_per_block * m
    used = series.iloc[total - block_size * n_blocks:].reset_index(drop=True)
    blocks: list[SeasonalBlock] = []
    for i in range(n_blocks):
        block = used.iloc[i * block_size:(i + 1) * block_size]
        position = np.arange(len(block)) % m
        by_position = pd.Series(_detrended(block, m), index=position).groupby(level=0).mean()
        amplitude = float(by_position.max() - by_position.min())
        level = float(block.mean())
        ratio = amplitude / abs(level) if level != 0 else float("inf")
        blocks.append(SeasonalBlock(level=round(level, 4), amplitude=round(amplitude, 4), amplitude_ratio=round(ratio, 4)))

    absolute_cv = _coefficient_of_variation([b.amplitude for b in blocks])
    ratio_cv = _coefficient_of_variation([b.amplitude_ratio for b in blocks if np.isfinite(b.amplitude_ratio)])

    # Whichever view (absolute amplitude, or amplitude/level ratio) stays
    # flatter across the blocks is the one that actually describes how
    # this series' seasonality behaves as the level changes.
    mode = "multiplicative" if ratio_cv < absolute_cv else "additive"

    mean_ratio = float(np.mean([b.amplitude_ratio for b in blocks if np.isfinite(b.amplitude_ratio)]) or 0.0)
    if mean_ratio == 0:
        strength = "none"
    elif mean_ratio >= STRONG_RATIO_THRESHOLD:
        strength = "strong"
    else:
        strength = "weak"

    return SeasonalityResult(
        applicable=True, reason=None, seasonal_period=m, blocks=blocks, mode=mode, strength=strength,
        absolute_cv=round(absolute_cv, 4) if np.isfinite(absolute_cv) else None,
        ratio_cv=round(ratio_cv, 4) if np.isfinite(ratio_cv) else None,
        cycles_per_block=int(cycles_per_block), rows_used=int(used.notna().sum()),
        rows_dropped=int(n - used.notna().sum()),
    )
