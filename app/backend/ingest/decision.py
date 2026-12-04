"""Layer L6, stage 1 — turn a forecast into an order quantity.

The newsvendor rule. Ordering one unit too many costs `holding` (it sits,
spoils, ties up cash); one too few costs `stockout` (a lost sale, a rush
order, a penalty). Stock up to the demand quantile at the critical ratio

    q* = stockout / (stockout + holding)

and the expected total of those two costs is as low as it can be. With a
stockout cost of 6 and a holding cost of 1.5, q* = 0.8: be in stock four
times out of five.

The demand that matters is over the periods an order has to COVER (the
lead time, plus the review period if orders are placed periodically), so
the per-period forecasts are summed:

    mean  = sum over k of (forecast_k + median error_k)
    var   = sum s_k^2 + 2 * rho * sum_{i<j} s_i s_j

where s_k is the spread at horizon k. With layer L5 on, s_k and the median
correction come from the calibrated, per-horizon error quantiles
((P90 - P10) / 2.563 for a normal-equivalent spread). Without L5 they come
from the model's own 95% band ((upper - lower) / 3.92) and the plan says it
is uncalibrated. `rho` is how much consecutive errors move together: 0 is
independent days (the narrowest, most optimistic total), 1 is "a bad week
is bad every day" (the widest). Forecast errors usually lean positive, so
the default is 0.5.

Then: order = target - on hand - on order, rounded up to whole packs, and
raised to the minimum order if anything is ordered at all.
"""
from __future__ import annotations

import csv
import io
import math

import numpy as np

DEFAULTS = {"stockout_cost": 6.0, "holding_cost": 1.5, "cover_periods": 7, "moq": 0,
            "pack_size": 1, "error_correlation": 0.5}
# Stage 2: shared limits across models. None = no limit.
LIMIT_DEFAULTS = {"budget": None, "capacity": None}
_Q_GRID = (0.025, 0.1, 0.5, 0.9, 0.975)
_P90_P10_Z = 2.5631031310892007   # z(0.9) - z(0.1)
_UPPER_LOWER_Z = 3.919927969080108  # z(0.975) - z(0.025)


def _phi(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)


def _Phi(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def z_of(p: float) -> float:
    from scipy.stats import norm
    return float(norm.ppf(min(max(p, 1e-6), 1 - 1e-6)))


def critical_ratio(stockout_cost: float, holding_cost: float) -> float:
    total = float(stockout_cost) + float(holding_cost)
    return 0.5 if total <= 0 else float(stockout_cost) / total


def _offset(offsets: dict, q: float, k: int) -> float:
    vals = offsets["by_horizon"][str(q)]
    return float(vals[min(max(k, 1), len(vals)) - 1])


def cover_demand(rows: list[dict], cover: int, offsets: dict | None, rho: float) -> dict:
    """Mean and spread of total demand over the first `cover` periods."""
    use = rows[:cover]
    if len(use) < cover:
        raise ValueError(f"the forecast covers {len(use)} periods; this plan needs {cover}. "
                         f"Run the forecast again with a horizon of at least {cover}.")
    mu, spreads = 0.0, []
    calibrated = bool(offsets and offsets.get("by_horizon"))
    for k, r in enumerate(use, start=1):
        f = float(r["forecast"])
        if calibrated:
            mu += f + _offset(offsets, 0.5, k)
            spreads.append(max(0.0, (_offset(offsets, 0.9, k) - _offset(offsets, 0.1, k)) / _P90_P10_Z))
        else:
            mu += f
            lo, hi = r.get("lower"), r.get("upper")
            spreads.append(max(0.0, (float(hi) - float(lo)) / _UPPER_LOWER_Z) if lo is not None and hi is not None else 0.0)
    var = sum(s * s for s in spreads)
    rho = min(max(float(rho), 0.0), 1.0)
    for i in range(len(spreads)):
        for j in range(i + 1, len(spreads)):
            var += 2 * rho * spreads[i] * spreads[j]
    return {"mean": mu, "sd": math.sqrt(max(var, 0.0)), "calibrated": calibrated, "periods": cover}


def expected_outcomes(stock: float, mean: float, sd: float) -> tuple[float, float]:
    """(expected units short, expected units left over) for a stock level,
    under a normal demand with this mean and spread."""
    if sd <= 0:
        return max(0.0, mean - stock), max(0.0, stock - mean)
    z = (stock - mean) / sd
    short = sd * (_phi(z) - z * (1 - _Phi(z)))
    left = (stock - mean) + short
    return short, left


def plan_item(rows: list[dict], offsets: dict | None, *, stockout_cost: float, holding_cost: float,
              cover_periods: int, on_hand: float = 0.0, on_order: float = 0.0, moq: float = 0.0,
              pack_size: float = 1.0, error_correlation: float = DEFAULTS["error_correlation"]) -> dict:
    cr = critical_ratio(stockout_cost, holding_cost)
    d = cover_demand(rows, int(cover_periods), offsets, error_correlation)
    target = d["mean"] + z_of(cr) * d["sd"]
    position = float(on_hand) + float(on_order)
    need = target - position
    pack = max(float(pack_size), 1.0)
    if need <= 0:
        order, why = 0.0, "stock on hand and on order already covers the target"
    else:
        order = math.ceil(need / pack - 1e-9) * pack
        why = f"need {need:.0f}" + (f", rounded up to packs of {pack:g}" if pack > 1 else "")
        if order < float(moq):
            order = float(moq)
            why = f"need {need:.0f}, raised to the minimum order of {moq:g}"
    short, left = expected_outcomes(position + order, d["mean"], d["sd"])
    return {
        "critical_ratio": cr, "cover_periods": d["periods"],
        "demand_p50": d["mean"], "demand_sd": d["sd"], "calibrated": d["calibrated"],
        "target_stock": target, "position": position, "order": order, "why": why,
        "expected_short": short, "expected_left": left,
        "expected_cost": short * float(stockout_cost) + left * float(holding_cost),
        "in_stock_probability": _Phi((position + order - d["mean"]) / d["sd"]) if d["sd"] > 0 else
        (1.0 if position + order >= d["mean"] else 0.0),
    }


RULE_COLUMNS = ("on_hand", "on_order", "cover_periods", "moq", "pack_size", "unit_cost", "unit_volume")


def parse_rules(text: str) -> tuple[dict[str, dict], list[str]]:
    """Per-model rules from a CSV with a `model` column (saved name or id)
    and any of RULE_COLUMNS. Returns ({model: {col: value}}, problems)."""
    rules, problems = {}, []
    reader = csv.DictReader(io.StringIO(text or ""))
    cols = [c.strip().lower() for c in (reader.fieldnames or [])]
    if "model" not in cols:
        return {}, ["the rules file needs a 'model' column (the saved model's name or id)"]
    unknown = [c for c in cols if c not in ("model", *RULE_COLUMNS)]
    if unknown:
        problems.append(f"ignored columns: {', '.join(unknown)}")
    for i, raw in enumerate(reader, start=2):
        row = {k.strip().lower(): (v or "").strip() for k, v in raw.items() if k}
        name = row.get("model")
        if not name:
            continue
        entry = {}
        for c in RULE_COLUMNS:
            if row.get(c):
                try:
                    entry[c] = float(row[c])
                except ValueError:
                    problems.append(f"line {i}: {c} '{row[c]}' is not a number")
        rules[name.lower()] = entry
    return rules, problems


# ======================================================== stage 2: shared limits
MAX_CANDIDATES = 60   # order sizes considered per model (pack steps, coarsened if many)


def _candidates(item: dict) -> list[float]:
    """Order sizes a model can take: 0, then every allowed size from the
    minimum order up to its own unconstrained order, in pack steps (made
    coarser when there would be more than MAX_CANDIDATES). Nothing above
    the unconstrained order is ever useful: past it, expected cost rises."""
    top = float(item["order"])
    if top <= 0:
        return [0.0]
    pack = max(float(item.get("pack_size", 1)), 1.0)
    first = max(pack, math.ceil(float(item.get("moq", 0)) / pack - 1e-9) * pack)
    n_steps = int(round((top - first) / pack)) + 1
    stride = max(1, math.ceil(n_steps / MAX_CANDIDATES))
    sizes = [first + i * pack for i in range(0, n_steps, stride)]
    if sizes[-1] != top:
        sizes.append(top)
    return [0.0] + [s for s in sizes if s <= top + 1e-9]


def _cost_at(item: dict, q: float, stockout_cost: float, holding_cost: float) -> float:
    short, left = expected_outcomes(item["position"] + q, item["demand_p50"], item["demand_sd"])
    return short * stockout_cost + left * holding_cost


def _top_up(items, chosen, stockout_cost, holding_cost, budget, capacity, max_iter=20000):
    """Add whole packs while the limits allow and expected cost keeps
    falling, best gain per unit of the tightest limit first. Candidate
    sizes are thinned for large orders, so the solver's answer can leave
    room under a limit; this closes it exactly. Never exceeds an item's
    unconstrained order, never creates an order below its minimum."""
    q = [float(v) for v in chosen]

    def used(key):
        return sum(qi * float(it.get(key, 1.0)) for qi, it in zip(q, items))

    for _ in range(max_iter):
        best = None
        for i, it in enumerate(items):
            pack = max(float(it.get("pack_size", 1)), 1.0)
            step = pack if q[i] > 0 else max(pack, math.ceil(float(it.get("moq", 0)) / pack - 1e-9) * pack)
            new = q[i] + step
            if new > float(it["order"]) + 1e-9:
                continue
            if budget is not None and used("unit_cost") + step * float(it.get("unit_cost", 1.0)) > float(budget) + 1e-9:
                continue
            if capacity is not None and used("unit_volume") + step * float(it.get("unit_volume", 1.0)) > float(capacity) + 1e-9:
                continue
            gain = _cost_at(it, q[i], stockout_cost, holding_cost) - _cost_at(it, new, stockout_cost, holding_cost)
            if gain <= 1e-12:
                continue
            spend = step * max(float(it.get("unit_cost", 1.0)) if budget is not None else 0.0,
                               float(it.get("unit_volume", 1.0)) if capacity is not None else 0.0, 1e-12)
            if best is None or gain / spend > best[0]:
                best = (gain / spend, i, new)
        if best is None:
            break
        q[best[1]] = best[2]
    return q


def plan_constrained(items: list[dict], *, stockout_cost: float, holding_cost: float,
                     budget: float | None = None, capacity: float | None = None) -> dict:
    """Choose every item's order together: minimise total expected
    stockout + holding cost subject to

        sum(unit_cost_i * q_i)   <= budget     (if given)
        sum(unit_volume_i * q_i) <= capacity   (if given)

    with each q_i one of its allowed sizes (0, or the minimum order and up
    in whole packs). A multiple-choice knapsack, solved exactly as a small
    integer program (HiGHS via scipy.optimize.milp). `items` are stage 1
    results plus unit_cost, unit_volume, moq and pack_size."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    # Limits that the stage 1 plan already fits are not binding: keep that
    # plan exactly. (The solver would otherwise round some orders down a
    # pack where that is marginally cheaper, and adding a limit that does
    # not bind would quietly change orders.)
    def need(key):
        return sum(float(it["order"]) * float(it.get(key, 1.0)) for it in items)
    fits = ((budget is None or need("unit_cost") <= float(budget) + 1e-9)
            and (capacity is None or need("unit_volume") <= float(capacity) + 1e-9))
    if fits:
        cost = sum(_cost_at(it, it["order"], stockout_cost, holding_cost) for it in items)
        usage = {name: {"limit": float(cap), "used": need(key), "wanted": need(key), "binding": False}
                 for name, cap, key in (("budget", budget, "unit_cost"), ("capacity", capacity, "unit_volume"))
                 if cap is not None}
        return {"orders": [float(it["order"]) for it in items], "usage": usage,
                "expected_cost_unconstrained": cost, "expected_cost": cost, "cost_of_limits": 0.0}

    cands = [_candidates(it) for it in items]
    costs = [[_cost_at(it, q, stockout_cost, holding_cost) for q in c] for it, c in zip(items, cands)]
    n = sum(len(c) for c in cands)
    obj = np.concatenate([np.array(c, dtype=float) for c in costs]) if n else np.zeros(0)
    rows, lo, hi = [], [], []
    offset = 0
    for c in cands:                       # exactly one size per item
        r = np.zeros(n)
        r[offset:offset + len(c)] = 1.0
        rows.append(r); lo.append(1.0); hi.append(1.0)
        offset += len(c)
    limits = {}
    for name, cap, key in (("budget", budget, "unit_cost"), ("capacity", capacity, "unit_volume")):
        if cap is None:
            continue
        r = np.concatenate([np.array(c, dtype=float) * float(it.get(key, 1.0)) for it, c in zip(items, cands)])
        rows.append(r); lo.append(-np.inf); hi.append(float(cap))
        limits[name] = (r, float(cap))
    res = milp(c=obj, integrality=np.ones(n), bounds=Bounds(0, 1),
               constraints=LinearConstraint(np.array(rows), lo, hi))
    if not res.success:
        raise ValueError(f"the solver could not find a plan: {res.message}")
    x = np.round(res.x).astype(int)
    chosen, offset = [], 0
    for c in cands:
        j = int(np.argmax(x[offset:offset + len(c)]))
        chosen.append(c[j])
        offset += len(c)
    chosen = _top_up(items, chosen, stockout_cost, holding_cost, budget, capacity)
    unconstrained_cost = sum(_cost_at(it, it["order"], stockout_cost, holding_cost) for it in items)
    constrained_cost = sum(_cost_at(it, q, stockout_cost, holding_cost) for it, q in zip(items, chosen))
    usage = {}
    for name, (r, cap) in limits.items():
        # From the FINAL orders (after the top-up), not the solver's vector.
        used = float(sum(q * float(it.get("unit_cost" if name == "budget" else "unit_volume", 1.0))
                         for q, it in zip(chosen, items)))
        wanted = float(sum(float(it["order"]) * float(it.get("unit_cost" if name == "budget" else "unit_volume", 1.0))
                           for it in items))
        usage[name] = {"limit": cap, "used": used, "wanted": wanted, "binding": wanted > cap + 1e-9}
    return {"orders": chosen, "usage": usage,
            "expected_cost_unconstrained": unconstrained_cost,
            "expected_cost": constrained_cost,
            "cost_of_limits": constrained_cost - unconstrained_cost}
