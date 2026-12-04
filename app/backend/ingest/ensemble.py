"""Layer L2 — Combine models: a constrained, honestly-scored blend.

Inputs are step 29's stored validation forecasts (`oof`): for every model,
every validation point's fold, position, horizon, actual and forecast. No
model is refitted here; choosing members and solving weights is pure
arithmetic on those numbers, which is why the user can untick a member
and see the weights re-solve instantly.

Weights: minimise validation MAE of `F @ w` subject to w >= 0, sum(w) = 1,
w <= cap (SLSQP). The cap stops one model from taking everything on a
slightly better validation score; the simplex keeps every blended forecast
inside the range of its members' forecasts.

Honesty: the score reported for the ensemble is EXPANDING-FOLD. Fold k is
blended with weights solved on folds 1..k-1 only, so the weights never see
the fold they are graded on; fold 1 has no history and is not scored. The
members are scored on the same folds and points, so the comparison is
like-for-like. The weights that SHIP are solved on every fold.

Automatic members (the default; the user can override per series):
eligible rows that did not fail, are not the benchmark and beat it on
validation; near-duplicates (error correlation > 0.98) keep only the
better one; at most MAX_MEMBERS, best first.
"""
from __future__ import annotations

import numpy as np

ENSEMBLE_MODEL = "Ensemble"
ENSEMBLE_VARIANT = "weighted"
MAX_MEMBERS = 6
DEFAULT_CAP = 0.6
DUPLICATE_CORR = 0.98


def _matrix(oof: dict, keys: list[str], folds: set[int] | None = None):
    """Aligned (fold, position) points every member forecast, as
    (fold, horizon, y_true, F[n, members]); positions via `_positions`."""
    maps = []
    for k in keys:
        e = oof[k]
        m = {}
        for f, p, hz, yt, yp in zip(e["fold"], e["position"], e["horizon"], e["y_true"], e["y_pred"]):
            if (folds is None or f in folds) and yt is not None and yp is not None:
                m[(f, p)] = (hz, yt, yp)
        maps.append(m)
    common = sorted(set.intersection(*(set(m) for m in maps))) if maps else []
    fold = np.array([c[0] for c in common], dtype=int)
    horizon = np.array([maps[0][c][0] for c in common], dtype=int)
    y = np.array([maps[0][c][1] for c in common], dtype=float)
    F = np.array([[m[c][2] for m in maps] for c in common], dtype=float).reshape(len(common), len(keys))
    _matrix.last_positions = np.array([c[1] for c in common], dtype=int)
    return fold, horizon, y, F


def solve_weights(y: np.ndarray, F: np.ndarray, cap: float = DEFAULT_CAP, loss: str = "mae") -> np.ndarray:
    """Constrained weights. A cap below 1/k is infeasible; it is raised to
    1/k (equal weights) rather than failing."""
    k = F.shape[1]
    if k == 1:
        return np.ones(1)
    cap = max(float(cap), 1.0 / k)
    from scipy.optimize import minimize

    scale = float(np.mean(np.abs(y))) or 1.0

    def objective(w):
        r = (y - F @ w) / scale
        if loss == "rmse":
            return float(np.sqrt(np.mean(r ** 2)))
        # Smoothed absolute error: SLSQP needs a gradient that exists.
        return float(np.mean(np.sqrt(r ** 2 + 1e-8)))

    w0 = np.full(k, 1.0 / k)
    res = minimize(objective, w0, method="SLSQP", bounds=[(0.0, cap)] * k,
                   constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
                   options={"maxiter": 500, "ftol": 1e-10})
    w = np.clip(res.x if res.success else w0, 0.0, cap)
    w = w / w.sum() if w.sum() > 0 else w0
    w[w < 1e-4] = 0.0
    return w / w.sum()


def auto_members(rows: list[dict], oof: dict, benchmark_key: str) -> tuple[list[str], list[dict]]:
    """(chosen keys, [{key, reason}] for every candidate left out)."""
    bench_row = next((r for r in rows if r.get("is_benchmark")), None)
    bench_mase = bench_row.get("mase") if bench_row else None
    cands, left_out = [], []
    for r in rows:
        key = f"{r['model']}::{r['variant']}"
        if r.get("is_benchmark") or r.get("model") == ENSEMBLE_MODEL:
            continue
        if r.get("failed") or r.get("mase") is None or key not in oof:
            left_out.append({"key": key, "reason": "no validation score"})
        elif bench_mase is not None and r["mase"] >= bench_mase:
            left_out.append({"key": key, "reason": "does not beat seasonal naive on validation"})
        else:
            cands.append((r["mase"], key))
    cands.sort()
    chosen: list[str] = []
    for _, key in cands:
        dup = None
        for kept in chosen:
            _, _, y, F = _matrix(oof, [kept, key])
            if len(y) >= 5:
                e1, e2 = y - F[:, 0], y - F[:, 1]
                if np.std(e1) > 0 and np.std(e2) > 0 and np.corrcoef(e1, e2)[0, 1] > DUPLICATE_CORR:
                    dup = kept
                    break
        if dup:
            left_out.append({"key": key, "reason": f"errors >{DUPLICATE_CORR:.2f} correlated with {dup} (kept the better one)"})
        elif len(chosen) >= MAX_MEMBERS:
            left_out.append({"key": key, "reason": f"only the best {MAX_MEMBERS} are combined"})
        else:
            chosen.append(key)
    return chosen, left_out


def build(oof: dict, members: list[str], scale_by_fold: dict, cap: float = DEFAULT_CAP,
          loss: str = "mae") -> dict | None:
    """The ensemble for these members: shipped weights, expanding-fold
    validation, and the same-fold scores of each member for comparison.

    `scale_by_fold` maps fold -> that fold's in-sample naive MAE (the MASE
    denominator), so the numbers line up with the step 30 table."""
    members = [k for k in members if k in oof]
    if not members:
        return None
    fold, horizon, y, F = _matrix(oof, members)
    position = _matrix.last_positions
    if len(y) < 5:
        return None
    weights = solve_weights(y, F, cap, loss)
    folds = sorted(set(fold.tolist()))

    ens_pred = np.full(len(y), np.nan)
    for f in folds[1:]:
        past = fold < f
        if past.sum() < 5:
            continue
        w_f = solve_weights(y[past], F[past], cap, loss)
        ens_pred[fold == f] = F[fold == f] @ w_f
    scored = np.isfinite(ens_pred)
    if not scored.any():
        return None

    def mase_over(pred) -> float | None:
        vals = []
        for f in sorted(set(fold[scored].tolist())):
            sel = scored & (fold == f)
            s = scale_by_fold.get(f) or scale_by_fold.get(str(f))
            if s:
                vals.append(float(np.mean(np.abs(y[sel] - pred[sel]))) / s)
        return float(np.mean(vals)) if vals else None

    member_scores = {k: mase_over(F[:, i]) for i, k in enumerate(members)}
    ens_mase = mase_over(ens_pred)
    best_key = min(member_scores, key=lambda k: member_scores[k] if member_scores[k] is not None else np.inf)
    return {
        "members": members,
        "weights": {k: round(float(w), 4) for k, w in zip(members, weights)},
        "raw_mase": ens_mase,
        "mae": float(np.mean(np.abs(y[scored] - ens_pred[scored]))),
        "member_raw_mase": member_scores,
        "best_member": best_key,
        "scored_folds": sorted(set(fold[scored].tolist())),
        "points": int(scored.sum()),
        "cap": max(float(cap), 1.0 / len(members)),
        "loss": loss,
        # Out-of-fold ensemble forecasts, for layer L5 and later layers.
        "oof": {
            "fold": fold[scored].tolist(), "position": position[scored].tolist(),
            "horizon": horizon[scored].tolist(), "y_true": y[scored].tolist(),
            "y_pred": ens_pred[scored].tolist(),
        },
    }


def combine(forecasts: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    """Weighted sum of member forecasts (same length, same dates)."""
    keys = [k for k, w in weights.items() if w > 0]
    return np.sum([weights[k] * np.asarray(forecasts[k], dtype=float) for k in keys], axis=0)
