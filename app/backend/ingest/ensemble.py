"""Layer L2 — Combine models: a constrained, honestly-scored blend.

Inputs are step 29's stored validation forecasts (`oof`): for every model,
every validation point's fold, position, horizon, actual and forecast. No
model is refitted here; choosing members and solving weights is pure
arithmetic on those numbers, which is why the user can untick a member
and see the weights re-solve instantly.

Weights: minimise validation MAE of `F @ w` subject to w >= 0, sum(w) = 1
(SLSQP), so the optimiser decides each member's share and a member that
does not help gets ~0. An optional cap (off by default) limits any single
weight; the simplex keeps every blended forecast inside the range of its
members' forecasts.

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
# No cap by default: the optimiser decides every member's weight (>= 0,
# sum 1) and gives a harmful member ~0 on its own. A cap is an optional
# setting for anyone who wants forced diversity, and even then it never
# forces weight onto a member (see `effective_cap`).
DEFAULT_CAP = 1.0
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


def effective_cap(cap: float, k: int) -> float:
    """The cap that can actually do its job for k members.

    A cap exists to stop one model taking everything; it must never FORCE
    weight onto a model. With two members a 60% cap guarantees the weaker
    one at least 40% -- a real run blended ETS (0.98) with Ridge (2.97)
    into 1.80 that way. max(cap, 1/(k-1)) lifts the cap whenever it would
    force weight: no cap at k=2, 60% from k=3 up (where 1/(k-1) <= 0.5)."""
    if k <= 2:
        return 1.0
    return max(float(cap), 1.0 / (k - 1))


def solve_weights(y: np.ndarray, F: np.ndarray, cap: float = DEFAULT_CAP, loss: str = "mae") -> np.ndarray:
    """Constrained weights, with the cap lifted wherever it would force
    weight onto a member (see `effective_cap`)."""
    k = F.shape[1]
    if k == 1:
        return np.ones(1)
    cap = effective_cap(cap, k)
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
    # One qualifier only: blending it with seasonal naive is a cheap,
    # well-known way to steady a forecast. It still has to earn its place:
    # pruning and the no-gain check in `build` decide.
    if len(chosen) == 1 and benchmark_key in oof:
        chosen.append(benchmark_key)
    return chosen, left_out


# How the weights are set. "auto" scores every method with the same honest
# expanding-fold rule and keeps the best; ties go to the simpler method
# (listed simplest first), because tuned weights that only tie a plain
# average are the overfit-prone choice. Observed on a real series: free
# weights put 81-86% on Ridge after it won folds 1-2, Ridge then collapsed
# in fold 3 (MAE 20.6 vs ETS 3.8) and the blend scored 2.03 -- the
# "forecast combination puzzle", where simple weights beat tuned ones.
METHODS = ("equal", "inverse_error", "optimised")
METHOD_LABELS = {"equal": "Equal weights", "inverse_error": "Inverse-error weights",
                 "optimised": "Optimised weights"}
AUTO = "auto"


def weights_for(method: str, y: np.ndarray, F: np.ndarray, cap: float = DEFAULT_CAP,
                loss: str = "mae") -> np.ndarray:
    """Weights by one method, from the rows given (never later ones)."""
    k = F.shape[1]
    if k == 1:
        return np.ones(1)
    if method == "equal":
        return np.full(k, 1.0 / k)
    if method == "inverse_error":
        err = np.mean(np.abs(y[:, None] - F), axis=0)
        inv = 1.0 / np.maximum(err, 1e-12)
        return inv / inv.sum()
    if method == "optimised":
        return solve_weights(y, F, cap, loss)
    raise ValueError(f"unknown weighting method {method!r}; one of {METHODS}")


def _honest(fold, y, F, scale_by_fold, method, cap, loss):
    """(expanding-fold predictions, ensemble MASE) for one method: fold k is
    blended with weights from folds < k only; fold 1 is not scored."""
    pred = np.full(len(y), np.nan)
    for f in sorted(set(fold.tolist()))[1:]:
        past = fold < f
        if past.sum() >= 5:
            pred[fold == f] = F[fold == f] @ weights_for(method, y[past], F[past], cap, loss)
    return pred, _mase_over(fold, y, pred, np.isfinite(pred), scale_by_fold)


def _mase_over(fold, y, pred, scored, scale_by_fold) -> float | None:
    vals = []
    for f in sorted(set(fold[scored].tolist())):
        sel = scored & (fold == f)
        s = scale_by_fold.get(f) or scale_by_fold.get(str(f))
        if s:
            vals.append(float(np.mean(np.abs(y[sel] - pred[sel]))) / s)
    return float(np.mean(vals)) if vals else None


def build(oof: dict, members: list[str], scale_by_fold: dict, cap: float = DEFAULT_CAP,
          loss: str = "mae", method: str = AUTO) -> dict | None:
    """The ensemble for these members.

    Every weighting method is scored honestly (expanding-fold, same points
    for all); `method="auto"` ships the best, else the one asked for. The
    shipped weights are that method applied to ALL folds. Members are
    scored on the same points so the comparison is like-for-like.

    `scale_by_fold` maps fold -> that fold's in-sample naive MAE (the MASE
    denominator), so the numbers line up with the step 30 table."""
    members = [k for k in members if k in oof]
    if not members:
        return None
    fold, horizon, y, F = _matrix(oof, members)
    position = _matrix.last_positions
    if len(y) < 5:
        return None

    runs = {m: _honest(fold, y, F, scale_by_fold, m, cap, loss) for m in METHODS}
    scores = {m: r[1] for m, r in runs.items()}
    if method == AUTO:
        valid = [m for m in METHODS if scores[m] is not None]
        if not valid:
            return None
        # Simplest first, so a tie (within 0.5%) keeps the simpler method.
        chosen = valid[0]
        for m in valid[1:]:
            if scores[m] < scores[chosen] * 0.995:
                chosen = m
    elif method in METHODS:
        chosen = method
    else:
        raise ValueError(f"unknown weighting method {method!r}; one of {METHODS} or {AUTO!r}")
    ens_pred, ens_mase = runs[chosen]
    scored = np.isfinite(ens_pred)
    if not scored.any() or ens_mase is None:
        return None
    weights = weights_for(chosen, y, F, cap, loss)

    member_scores = {k: _mase_over(fold, y, F[:, i], scored, scale_by_fold) for i, k in enumerate(members)}
    best_key = min(member_scores, key=lambda k: member_scores[k] if member_scores[k] is not None else np.inf)
    gain = (member_scores.get(best_key) is not None and ens_mase < member_scores[best_key])
    return {
        "method": chosen,
        "method_auto": method == AUTO,
        "method_scores": scores,
        "beats_best_member": bool(gain),
        # Members a method gave (practically) nothing: picked, but not
        # helping, which is said rather than silently kept.
        "unused_members": [k for k, w in zip(members, weights) if w < 0.01],
        "members": members,
        "weights": {k: round(float(w), 4) for k, w in zip(members, weights)},
        "raw_mase": ens_mase,
        "mae": float(np.mean(np.abs(y[scored] - ens_pred[scored]))),
        "member_raw_mase": member_scores,
        "best_member": best_key,
        "scored_folds": sorted(set(fold[scored].tolist())),
        "points": int(scored.sum()),
        "cap": effective_cap(cap, len(members)),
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
