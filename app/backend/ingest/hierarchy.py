"""Layer L4 — make the levels of a hierarchy add up.

A file with group keys (say category and sku) is forecast one series at a
time, so the SKU forecasts of a category do not sum to any forecast of
that category, and no forecast sums to the total. Plans made at different
levels then disagree. Reconciliation adjusts every level's forecasts so
they add up exactly, and -- done well -- makes them more accurate too,
because each level's forecast carries information the others lack.

Structure: the bottom level is every series (the full group key). The
user picks which group-key columns form upper levels, top first; a Total
node is always added. `S` maps bottom series to every node.

Base forecasts: bottom series use their own best validated model's
forecasts (step 29); every upper node gets its own forecast (ETS by
default, see the caller). Reconciliation (`G`):

    reconciled = S @ G @ base,   G = (S' W^-1 S)^-1 S' W^-1

with W chosen by the method:
    bottom_up    -- ignore upper base forecasts, sum the bottom ones
    ols          -- W = I
    wls_struct   -- W = diag(number of bottom series under each node)
    mint_shrink  -- W = covariance of base-forecast errors, shrunk toward
                    its diagonal (Schaefer-Strimmer); the usual best choice
                    once there is enough history.

Honest scoring, like layers L2 and L5: fold k is reconciled with errors
from folds < k only (MinT needs them); fold 1 is not scored. Each level's
accuracy is MASE (MAE over that node's in-sample seasonal-naive MAE,
averaged over the level's nodes), reported for the base forecasts and for
every method, so a level that got worse is visible. 'auto' keeps the
method with the best mean over levels; near-ties go to the simpler one.
"""
from __future__ import annotations

import numpy as np

METHODS = ("bottom_up", "ols", "wls_struct", "mint_shrink")
METHOD_LABELS = {"bottom_up": "Bottom-up", "ols": "OLS", "wls_struct": "WLS (structural)",
                 "mint_shrink": "MinT (shrinkage)"}
TOTAL = "Total"


def build_structure(series_keys: list[str], group_keys: list[str], levels: list[str]) -> dict:
    """Nodes top-down and the summing matrix S (nodes x bottom series).

    `levels` are group-key columns, top first; level i groups by the first
    i+1 of them. A column not in the group keys is refused by the caller."""
    order = [c for c in group_keys if c in levels]
    bottom = list(series_keys)
    parts = {k: dict(zip(group_keys, k.split("|"))) for k in bottom}
    nodes = [{"id": TOTAL, "level": TOTAL, "label": TOTAL, "members": list(bottom)}]
    for i in range(len(order)):
        cols = order[:i + 1]
        groups: dict[tuple, list[str]] = {}
        for k in bottom:
            groups.setdefault(tuple(parts[k][c] for c in cols), []).append(k)
        for vals, members in sorted(groups.items()):
            nodes.append({"id": "|".join(f"{c}={v}" for c, v in zip(cols, vals)), "level": cols[-1],
                          "label": " · ".join(vals), "members": members, "filter": dict(zip(cols, vals))})
    for k in bottom:
        nodes.append({"id": k, "level": "series", "label": k.replace("|", " · "), "members": [k]})
    S = np.array([[1.0 if b in n["members"] else 0.0 for b in bottom] for n in nodes])
    return {"nodes": nodes, "S": S, "bottom": bottom,
            "levels": [TOTAL, *order, "series"]}


def _shrunk_cov(E: np.ndarray) -> np.ndarray:
    """Schaefer-Strimmer shrinkage of the error covariance toward its
    diagonal; well-defined even with more nodes than error rows."""
    n = E.shape[0]
    E = E - E.mean(axis=0)
    cov = (E.T @ E) / max(n - 1, 1)
    sd = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    corr = cov / np.outer(sd, sd)
    if n < 3:
        lam = 1.0
    else:
        Es = E / sd
        w = np.einsum("ti,tj->tij", Es, Es)
        var_r = n / ((n - 1) ** 3) * ((w - w.mean(axis=0)) ** 2).sum(axis=0)
        off = ~np.eye(len(sd), dtype=bool)
        denom = (corr[off] ** 2).sum()
        lam = float(np.clip(var_r[off].sum() / denom, 0.0, 1.0)) if denom > 0 else 1.0
    shrunk = corr * (1 - lam)
    np.fill_diagonal(shrunk, 1.0)
    return shrunk * np.outer(sd, sd)


def g_matrix(S: np.ndarray, method: str, errors: np.ndarray | None = None) -> np.ndarray:
    n_nodes, n_bottom = S.shape
    if method == "bottom_up":
        G = np.zeros((n_bottom, n_nodes))
        G[:, n_nodes - n_bottom:] = np.eye(n_bottom)
        return G
    if method == "ols":
        W_inv = np.eye(n_nodes)
    elif method == "wls_struct":
        W_inv = np.diag(1.0 / S.sum(axis=1))
    elif method == "mint_shrink":
        if errors is None or errors.shape[0] < 2:
            W_inv = np.diag(1.0 / S.sum(axis=1))            # not enough errors yet -> structural
        else:
            W_inv = np.linalg.pinv(_shrunk_cov(errors))
    else:
        raise ValueError(f"unknown reconciliation method {method!r}; one of {METHODS}")
    A = S.T @ W_inv @ S
    return np.linalg.solve(A, S.T @ W_inv)


def reconcile(S: np.ndarray, G: np.ndarray, base: np.ndarray) -> np.ndarray:
    """base: points x nodes -> reconciled points x nodes."""
    return (S @ G @ base.T).T


def evaluate(structure: dict, fold: np.ndarray, base: np.ndarray, actual: np.ndarray,
             scale: np.ndarray, method: str = "auto") -> dict:
    """Honest per-level scores for the base forecasts and every method,
    and the method to use. `scale` is each node's in-sample naive MAE."""
    S, nodes, levels = structure["S"], structure["nodes"], structure["levels"]
    folds = sorted(set(fold.tolist()))
    scored = np.isin(fold, folds[1:])
    if not scored.any():
        return {"error": "needs at least two validation folds to score reconciliation honestly"}
    preds = {}
    for m in METHODS:
        out = np.full_like(base, np.nan)
        for f in folds[1:]:
            past = fold < f
            errors = (actual[past] - base[past]) if m == "mint_shrink" else None
            out[fold == f] = reconcile(S, g_matrix(S, m, errors), base[fold == f])
        preds[m] = out

    def level_scores(p):
        res = {}
        for lv in levels:
            idx = [i for i, n in enumerate(nodes) if n["level"] == lv]
            vals = [np.mean(np.abs(actual[scored, i] - p[scored, i])) / scale[i]
                    for i in idx if scale[i] > 0]
            res[lv] = float(np.mean(vals)) if vals else None
        return res

    base_scores = level_scores(base)
    method_scores = {m: level_scores(p) for m, p in preds.items()}
    overall = {m: float(np.mean([v for v in sc.values() if v is not None])) for m, sc in method_scores.items()}
    if method == "auto":
        chosen = METHODS[0]
        for m in METHODS[1:]:
            if overall[m] < overall[chosen] * 0.995:
                chosen = m
    elif method in METHODS:
        chosen = method
    else:
        raise ValueError(f"unknown reconciliation method {method!r}")
    return {
        "levels": levels, "base": base_scores, "methods": method_scores, "overall": overall,
        "base_overall": float(np.mean([v for v in base_scores.values() if v is not None])),
        "method": chosen, "method_auto": method == "auto",
        "best_method": min(overall, key=overall.get),
        # Reconciliation always makes the levels add up; whether it also
        # made them more accurate is a separate, reported question.
        "beats_base": overall[chosen] < float(np.mean([v for v in base_scores.values() if v is not None])),
        "scored_folds": folds[1:], "points": int(scored.sum()),
    }
