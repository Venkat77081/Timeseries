"""Layer L6 stage 1: order quantities from a forecast (newsvendor)."""
import io
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest

from ingest import decision as D


def _rows(n=7, f=100.0, half_width=1.959963984540054 * 10):
    """A 95% band of +/-1.96 sd with sd = 10 per period."""
    return [{"forecast": f, "lower": f - half_width, "upper": f + half_width} for _ in range(n)]


def test_the_critical_ratio_is_stockout_over_both_costs():
    assert D.critical_ratio(6, 1.5) == pytest.approx(0.8)
    assert D.critical_ratio(1, 1) == pytest.approx(0.5)


def test_the_target_is_the_cost_minimising_stock_level():
    """Brute force: expected cost over a grid of stock levels is lowest at
    the newsvendor target."""
    r = D.plan_item(_rows(1), None, stockout_cost=6, holding_cost=1.5, cover_periods=1)
    grid = np.linspace(80, 130, 2001)
    costs = [6 * s_ + 1.5 * l_ for s_, l_ in (D.expected_outcomes(x, 100, 10) for x in grid)]
    assert r["target_stock"] == pytest.approx(grid[int(np.argmin(costs))], abs=0.05)
    assert r["target_stock"] == pytest.approx(100 + D.z_of(0.8) * 10, abs=1e-6)


def test_cover_demand_adds_periods_and_correlation_widens_the_spread():
    ind = D.cover_demand(_rows(4), 4, None, rho=0.0)
    full = D.cover_demand(_rows(4), 4, None, rho=1.0)
    assert ind["mean"] == pytest.approx(400)
    assert ind["sd"] == pytest.approx(20.0, rel=1e-6)      # sqrt(4) * 10
    assert full["sd"] == pytest.approx(40.0, rel=1e-6)     # 4 * 10


def test_calibrated_quantiles_are_used_when_the_bundle_has_them():
    offsets = {"by_horizon": {"0.025": [-30.0], "0.1": [-5.0], "0.5": [2.0], "0.9": [20.0], "0.975": [40.0]}}
    d = D.cover_demand(_rows(1), 1, offsets, rho=0.5)
    assert d["calibrated"] and d["mean"] == pytest.approx(102.0)
    assert d["sd"] == pytest.approx(25 / 2.5631031310892007)


def test_orders_round_up_to_packs_and_respect_the_minimum():
    r = D.plan_item(_rows(1), None, stockout_cost=1, holding_cost=1, cover_periods=1, on_hand=73, pack_size=12)
    assert r["order"] == 36 and "packs of 12" in r["why"]                # need 27 -> 3 packs
    r = D.plan_item(_rows(1), None, stockout_cost=1, holding_cost=1, cover_periods=1, on_hand=95, moq=50)
    assert r["order"] == 50 and "minimum order" in r["why"]


def test_enough_stock_orders_nothing():
    r = D.plan_item(_rows(1), None, stockout_cost=6, holding_cost=1.5, cover_periods=1, on_hand=150)
    assert r["order"] == 0 and "already covers" in r["why"]
    assert r["in_stock_probability"] > 0.99


def test_a_forecast_shorter_than_the_cover_period_is_refused_with_a_way_out():
    with pytest.raises(ValueError, match="horizon of at least 7"):
        D.cover_demand(_rows(4), 7, None, 0.5)


def test_rules_parse_by_model_name_and_flag_bad_values():
    rules, problems = D.parse_rules("model,on_hand,moq,colour\nStore 12,40,50,red\nX,abc,\n")
    assert rules["store 12"] == {"on_hand": 40.0, "moq": 50.0}
    assert any("colour" in p for p in problems) and any("abc" in p for p in problems)
    assert D.parse_rules("name,on_hand\nA,1\n")[1]


# ------------------------------------------------- stage 2: shared limits
import itertools
import math


def _items():
    out = []
    for f, on_hand, cost, vol, moq, pack in ((100, 20, 2.0, 1.0, 0, 10), (60, 0, 5.0, 3.0, 30, 6), (40, 35, 1.0, 2.0, 0, 1)):
        r = D.plan_item(_rows(3, f=f), None, stockout_cost=6, holding_cost=1.5, cover_periods=3,
                        on_hand=on_hand, moq=moq, pack_size=pack)
        out.append({**r, "unit_cost": cost, "unit_volume": vol, "moq": moq, "pack_size": pack})
    return out


def test_no_binding_limit_leaves_the_stage_1_plan_unchanged():
    items = _items()
    res = D.plan_constrained(items, stockout_cost=6, holding_cost=1.5, budget=1e9, capacity=1e9)
    assert res["orders"] == [it["order"] for it in items]
    assert res["cost_of_limits"] == pytest.approx(0, abs=1e-9)
    assert not any(u["binding"] for u in res["usage"].values())


def test_the_solver_finds_the_cheapest_plan_that_fits():
    """Brute force over EVERY allowed size (the full pack grid, not the
    solver's thinned candidates)."""
    items = _items()
    budget, capacity = 400.0, 260.0
    res = D.plan_constrained(items, stockout_cost=6, holding_cost=1.5, budget=budget, capacity=capacity)

    def every_size(it):
        pack = max(it["pack_size"], 1)
        first = max(pack, math.ceil(it["moq"] / pack) * pack)
        return [0.0] + [float(v) for v in np.arange(first, it["order"] + 1e-9, pack)]

    best = None
    for combo in itertools.product(*[every_size(it) for it in items]):
        spend = sum(q * it["unit_cost"] for q, it in zip(combo, items))
        space = sum(q * it["unit_volume"] for q, it in zip(combo, items))
        if spend <= budget + 1e-9 and space <= capacity + 1e-9:
            cost = sum(D._cost_at(it, q, 6, 1.5) for q, it in zip(combo, items))
            best = cost if best is None else min(best, cost)
    assert res["expected_cost"] == pytest.approx(best, rel=1e-9)
    assert res["usage"]["budget"]["used"] <= budget + 1e-9
    assert res["cost_of_limits"] > 0


def test_cut_orders_still_respect_packs_and_the_minimum():
    items = _items()
    res = D.plan_constrained(items, stockout_cost=6, holding_cost=1.5, budget=250)
    for q, it in zip(res["orders"], items):
        assert q == 0 or q >= it["moq"]
        assert q == it["order"] or abs(q / it["pack_size"] - round(q / it["pack_size"])) < 1e-9


def test_a_large_order_uses_the_budget_up_to_the_last_pack():
    """The bug this guards: thinned candidate sizes jumped 1 -> 290 -> 579,
    so a 500 budget bought 290 while still short of stock."""
    r = D.plan_item(_rows(4, f=270), None, stockout_cost=20, holding_cost=1.5, cover_periods=4, on_hand=150)
    assert r["order"] > 900
    it = {**r, "unit_cost": 1.0, "unit_volume": 1.0, "moq": 0, "pack_size": 1}
    res = D.plan_constrained([it], stockout_cost=20, holding_cost=1.5, budget=500)
    assert res["orders"] == [500.0]
    assert res["usage"]["budget"]["used"] == 500.0
    it6 = {**it, "pack_size": 6}
    res6 = D.plan_constrained([{**it6, "order": math.ceil(r["order"] / 6) * 6}], stockout_cost=20,
                              holding_cost=1.5, budget=500)
    assert res6["orders"] == [498.0]          # 83 whole packs of 6


def test_a_zero_budget_orders_nothing():
    res = D.plan_constrained(_items(), stockout_cost=6, holding_cost=1.5, budget=0)
    assert res["orders"] == [0.0, 0.0, 0.0] and res["usage"]["budget"]["binding"]


# ---------------------------------------------------------------- end to end
def test_plan_from_a_saved_models_latest_forecast(tmp_path, monkeypatch):
    from ingest import registry
    from test_bundle import _built_session, _seed_step32, _run_refit

    monkeypatch.setattr(registry, "MODEL_STORE", tmp_path / "store")
    c, fid, session = _built_session()
    _seed_step32(session, [("ETS", "seasonal")])
    key = "ETS::seasonal::base"
    assert _run_refit(c, fid, session, [key])["results"][0]["error"] is None
    mid = c.post(f"/api/files/{fid}/models", json={"key": key, "name": "Store 12"}).get_json()["id"]

    listing = c.get("/api/plan").get_json()
    assert next(m for m in listing["models"] if m["id"] == mid)["has_forecast"] is False

    h = session["refit_state"][""]["history"]
    hist = pd.DataFrame({"order_date": h["dates"], "units": h["values"], "is_promo": h["regressors"]["is_promo"]})
    up = c.post(f"/api/models/{mid}/upload", data={"file": (io.BytesIO(hist.to_csv(index=False).encode()), "h.csv")},
                content_type="multipart/form-data").get_json()
    assert c.post(f"/api/models/{mid}/predict", json={"upload_id": up["upload_id"]}).get_json()["ok"]

    body = {"settings": {"stockout_cost": 6, "holding_cost": 1.5, "cover_periods": 4, "pack_size": 12},
            "items": [{"model_id": mid, "on_hand": 100, "on_order": 0}]}
    out = c.post("/api/plan", json=body).get_json()
    row = out["rows"][0]
    assert "error" not in row, row
    assert out["critical_ratio"] == pytest.approx(0.8)
    assert row["order"] % 12 == 0 and row["target_stock"] > row["demand_p50"]
    assert "Store 12" in out["csv"]

    # A rules file overrides what was typed in, for the model it names.
    out2 = c.post("/api/plan", json={**body, "rules_csv": "model,on_hand\nStore 12,100000\n"}).get_json()
    assert out2["rows"][0]["order"] == 0 and out2["rows"][0]["from_rules"] is True

    # Stage 2: a budget smaller than the order cuts it, and says which limit did.
    want = row["order"]
    tight = c.post("/api/plan", json={**body, "settings": {**body["settings"], "budget": want / 2},
                                      "items": [{"model_id": mid, "on_hand": 100, "unit_cost": 1}]}).get_json()
    r2 = tight["rows"][0]
    assert r2["order"] <= want / 2 and r2["order_unconstrained"] == want
    assert tight["limits"]["budget"]["binding"] and "budget" in r2["why"]
    assert tight["cost_of_limits"] > 0
    assert c.post("/api/plan", json={**body, "settings": {**body["settings"], "budget": -1}}).status_code == 400

    too_long = c.post("/api/plan", json={**body, "settings": {**body["settings"], "cover_periods": 99}}).get_json()
    assert "horizon of at least 99" in too_long["rows"][0]["error"]
    assert c.post("/api/plan", json={**body, "settings": {"stockout_cost": 0, "holding_cost": 0}}).status_code == 400
