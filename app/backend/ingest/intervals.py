"""Layer L5 — calibrated P10 / P50 / P90 from real validation errors.

The model's own intervals are mostly `mean ± 1.96·σ`: symmetric, the same
shape at every horizon, and only as right as the normality assumption.
This layer replaces the assumption with evidence. Step 29 now keeps every
validation forecast (`oof`: fold, horizon, y_true, y_pred), so for each
horizon k the errors `e = y_true - y_pred` at that horizon ARE the
distribution the next forecast's error comes from. The band is

    P_q(k) = forecast(k) + quantile_q(e at horizon k)

(split conformal, per horizon). It widens as the horizon grows when the
errors do, and it is lopsided when the errors are.

Honesty of the reported coverage: offsets computed from a fold and then
checked on that same fold would cover by construction. The coverage shown
at step 30 is therefore cross-fold -- each fold is checked against offsets
built from the OTHER folds -- and step 32 checks the final offsets once
more on the held-out test window.

Pure numpy: vendored into bundles as `pipeline/intervals.py`.
"""
from __future__ import annotations

import numpy as np

BAND_QUANTILES = (0.1, 0.5, 0.9)      # what the user sees and the bundle outputs
WIDE_QUANTILES = (0.025, 0.975)       # for the like-for-like 95% comparison
ALL_QUANTILES = (0.025, 0.1, 0.5, 0.9, 0.975)
MIN_POINTS_PER_HORIZON = 8            # fewer than this at a horizon -> pool across horizons
MIN_POINTS = 8                        # fewer than this overall -> no calibration at all


def _errors(entry: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(fold, horizon, error) for every point with both values present."""
    fold = np.asarray(entry.get("fold") or [], dtype=float)
    horizon = np.asarray(entry.get("horizon") or [], dtype=float)
    yt = np.array([np.nan if v is None else v for v in (entry.get("y_true") or [])], dtype=float)
    yp = np.array([np.nan if v is None else v for v in (entry.get("y_pred") or [])], dtype=float)
    ok = np.isfinite(yt) & np.isfinite(yp)
    return fold[ok].astype(int), horizon[ok].astype(int), (yt - yp)[ok]


def offsets_from_errors(horizon: np.ndarray, err: np.ndarray, h: int,
                        quantiles=ALL_QUANTILES) -> dict | None:
    """Per-horizon error quantiles. A horizon with too few errors borrows
    the pooled distribution (and says so), rather than reporting a band
    measured on three points."""
    if len(err) < MIN_POINTS:
        return None
    pooled = {q: float(np.quantile(err, q)) for q in quantiles}
    by_q = {str(q): [] for q in quantiles}
    pooled_flags, counts = [], []
    for k in range(1, h + 1):
        e_k = err[horizon == k]
        use_pool = len(e_k) < MIN_POINTS_PER_HORIZON
        pooled_flags.append(bool(use_pool))
        counts.append(int(len(e_k)))
        for q in quantiles:
            by_q[str(q)].append(pooled[q] if use_pool else float(np.quantile(e_k, q)))
    # Quantile order can cross at a thin horizon; sort each horizon's set.
    qs = [str(q) for q in quantiles]
    for k in range(h):
        vals = sorted(by_q[q][k] for q in qs)
        for q, v in zip(qs, vals):
            by_q[q][k] = v
    return {"quantiles": list(quantiles), "by_horizon": by_q, "pooled": pooled_flags, "n_points": counts}


def offset_at(offsets: dict, q: float, k: int) -> float:
    """Offset for quantile q at 1-based horizon k. Past the validated
    horizon the last one is the closest honest stand-in."""
    vals = offsets["by_horizon"][str(q)]
    return float(vals[min(max(k, 1), len(vals)) - 1])


def band(mean, offsets: dict, q: float, horizons) -> np.ndarray:
    mean = np.asarray(mean, dtype=float)
    return mean + np.array([offset_at(offsets, q, int(k)) for k in horizons], dtype=float)


def coverage(y, lower, upper) -> float | None:
    y, lo, hi = (np.asarray(a, dtype=float) for a in (y, lower, upper))
    ok = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    if not ok.any():
        return None
    return float(np.mean((y[ok] >= lo[ok]) & (y[ok] <= hi[ok])))


def pinball(y, pred, q: float) -> float | None:
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    ok = np.isfinite(y) & np.isfinite(pred)
    if not ok.any():
        return None
    d = y[ok] - pred[ok]
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def calibrate(entry: dict, h: int) -> dict | None:
    """Everything step 30 shows for one row: the offsets (from all folds,
    for deployment) and the CROSS-FOLD scores that say whether they hold."""
    fold, horizon, err = _errors(entry)
    offsets = offsets_from_errors(horizon, err, h)
    if offsets is None:
        return None
    folds = sorted(set(fold.tolist()))
    cov80 = cov95 = pin = None
    if len(folds) >= 2:
        hits80, hits95, n, losses = 0, 0, 0, []
        for f in folds:
            held = fold == f
            other = offsets_from_errors(horizon[~held], err[~held], h)
            if other is None:
                continue
            # Work in error space: the forecast is 0, the actual is `err`.
            ks = horizon[held]
            e = err[held]
            lo10, hi90 = band(np.zeros(len(e)), other, 0.1, ks), band(np.zeros(len(e)), other, 0.9, ks)
            lo2, hi97 = band(np.zeros(len(e)), other, 0.025, ks), band(np.zeros(len(e)), other, 0.975, ks)
            hits80 += int(np.sum((e >= lo10) & (e <= hi90)))
            hits95 += int(np.sum((e >= lo2) & (e <= hi97)))
            n += len(e)
            losses += [pinball(e, band(np.zeros(len(e)), other, q, ks), q) for q in BAND_QUANTILES]
        if n:
            cov80, cov95 = hits80 / n, hits95 / n
            losses = [v for v in losses if v is not None]
            pin = float(np.mean(losses)) if losses else None
    return {
        "offsets": offsets,
        "coverage_80": None if cov80 is None else round(cov80, 4),
        "coverage_95": None if cov95 is None else round(cov95, 4),
        "pinball": None if pin is None else round(pin, 6),
        "n_points": int(len(err)),
        "n_folds": len(folds),
        "method": "split conformal, per horizon, cross-fold checked",
    }
