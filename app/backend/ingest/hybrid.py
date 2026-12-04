"""Layer L1 — residual hybrid: a trend model plus a tree on what it misses.

Trees cannot extrapolate: a gradient-boosted model forecasts inside the
range of targets it saw in training, so on a rising series it flattens out
at the last level. The hybrid splits the job:

1. a small linear trend model -- ridge on time plus `k` Fourier pairs of
   the seasonal period -- fitted on the window's TRAIN rows only;
2. the tree is trained on the residual `y - trend(t)`, with the usual
   Phase F features built from that residual;
3. forecast = trend(t_future) + tree(features).

Time is a POSITION on the series' own calendar grid, anchored to a date and
an average period length rather than to a row number. A deployed bundle is
handed a history that need not start where training started; anchoring to
dates means the same calendar period always gets the same `t`.

Pure numpy by design: this file is vendored into every exported bundle
(`pipeline/hybrid.py`) and must not pull a dependency the bundle lacks.

This replaces the old "detrended" tree variant, which fed `y_t - trend_t`
as an input feature at the very row being predicted. During validation
that row's `y_t` is the actual being forecast, so the scores read part of
the answer (scrambling the future moved those forecasts; with the feature
gone, nothing from the future can).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

HYBRID_VARIANT = "hybrid"
DEFAULT_RIDGE_ALPHA = 1.0
MAX_HARMONICS = 2


@dataclass
class TrendModel:
    anchor: str            # ISO timestamp of t = 0
    step_seconds: float    # average period length on the training grid
    t_scale: float         # t is divided by this before fitting (conditioning)
    m: int                 # seasonal period the harmonics are built on
    harmonics: int         # Fourier pairs used (0 = straight line)
    coef: list             # [intercept, slope, sin1, cos1, ...]

    def to_json(self) -> dict:
        return {"type": "hybrid", **asdict(self)}

    @staticmethod
    def from_json(d: dict) -> "TrendModel":
        return TrendModel(anchor=d["anchor"], step_seconds=float(d["step_seconds"]),
                          t_scale=float(d["t_scale"]), m=int(d["m"]), harmonics=int(d["harmonics"]),
                          coef=[float(c) for c in d["coef"]])


def positions(dates, anchor: str, step_seconds: float) -> np.ndarray:
    """Grid position of each date: periods since the anchor, rounded.

    Using the AVERAGE step measured on the training rows keeps month and
    quarter cadences exact over long spans (a fixed 31-day step would drift
    by most of a period in a decade)."""
    d = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    secs = (d - pd.Timestamp(anchor)).dt.total_seconds().to_numpy(dtype=float)
    return np.round(secs / step_seconds) if step_seconds > 0 else np.arange(len(d), dtype=float)


def _design(t: np.ndarray, t_scale: float, m: int, harmonics: int) -> np.ndarray:
    cols = [np.ones_like(t), t / t_scale]
    for k in range(1, harmonics + 1):
        ang = 2.0 * np.pi * k * t / m
        cols += [np.sin(ang), np.cos(ang)]
    return np.column_stack(cols)


def fit_trend(train_dates, train_y, m: int, alpha: float = DEFAULT_RIDGE_ALPHA) -> TrendModel:
    """Ridge on [1, t, Fourier(t)] over the TRAIN rows (NaN targets skipped).

    Only the Fourier terms are penalised. Shrinking the slope would make the
    trend under-extrapolate -- the exact failure this layer exists to fix
    (a ridge penalty on `t` read a clean +0.5/period line ~2.6% low). Harmonics are dropped when the window is
    too short to estimate them, and the whole thing falls back to a flat
    line at the train mean when there are fewer than three observations."""
    d = pd.to_datetime(pd.Series(train_dates)).reset_index(drop=True)
    y = pd.to_numeric(pd.Series(train_y), errors="coerce").reset_index(drop=True).to_numpy(dtype=float)
    anchor = str(d.iloc[0]) if len(d) else "1970-01-01"
    if len(d) >= 2:
        span = (d.iloc[-1] - d.iloc[0]).total_seconds()
        step = span / (len(d) - 1) if span > 0 else 1.0
    else:
        step = 1.0
    t = positions(d, anchor, step)
    ok = np.isfinite(y)
    n_obs = int(ok.sum())
    m = max(1, int(m))
    harmonics = min(MAX_HARMONICS, m // 2) if m >= 2 else 0
    while harmonics and n_obs < 4 * (2 + 2 * harmonics):
        harmonics -= 1
    t_scale = float(max(1.0, t.max() if len(t) else 1.0))
    if n_obs < 3:
        mean = float(np.nanmean(y)) if n_obs else 0.0
        return TrendModel(anchor, float(step), t_scale, m, 0, [mean, 0.0])
    X = _design(t[ok], t_scale, m, harmonics)
    penalty = alpha * np.eye(X.shape[1])
    penalty[0, 0] = penalty[1, 1] = 0.0
    coef = np.linalg.solve(X.T @ X + penalty, X.T @ y[ok])
    return TrendModel(anchor, float(step), t_scale, m, harmonics, [float(c) for c in coef])


def trend_at(model: TrendModel, t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    return _design(t, model.t_scale, model.m, model.harmonics) @ np.asarray(model.coef, dtype=float)


def trend_for_dates(model: TrendModel, dates) -> np.ndarray:
    return trend_at(model, positions(dates, model.anchor, model.step_seconds))


def future_trend(model: TrendModel, history_dates, h: int) -> np.ndarray:
    """The trend over the h periods after the last history date: positions
    last+1 .. last+h on the same grid, so no future dates are needed."""
    last = positions(pd.Series(history_dates).iloc[-1:], model.anchor, model.step_seconds)[0]
    return trend_at(model, last + np.arange(1, h + 1, dtype=float))
