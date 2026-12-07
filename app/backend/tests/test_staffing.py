"""Layer L7: staffing from a forecast (Erlang A, B, C and workload)."""
import heapq
import math
import random
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from ingest import staffing as S


# ------------------------------------------------------------ the formulas
@pytest.mark.parametrize("n,a,expected", [(12, 10, 0.1197), (15, 10, 0.0365), (5, 2, 0.0367), (30, 25, 0.0526)])
def test_erlang_b_matches_published_tables(n, a, expected):
    assert S.erlang_b(n, a) == pytest.approx(expected, abs=5e-4)


def test_erlang_b_is_stable_for_large_systems():
    b = S.erlang_b(2000, 1900)
    assert 0 < b < 0.05 and math.isfinite(b)


def test_erlang_c_matches_the_published_value_and_service_level_formula():
    assert S.erlang_c(12, 10) == pytest.approx(0.4494, abs=5e-4)
    # 80/20 with 24 Erlangs and a 240 s handle time: 28 agents give 76%, 29 give 84%.
    assert S.erlang_c_service_level(28, 24, 240, 20) == pytest.approx(0.7613, abs=5e-4)
    assert S.erlang_c_service_level(29, 24, 240, 20) > 0.8
    assert S.erlang_c(24, 24) == 1.0 and S.erlang_c_service_level(24, 24, 240, 20) == 0.0


def test_erlang_a_becomes_erlang_c_when_nobody_gives_up():
    lam, mu = 24 / 240, 1 / 240
    r = S.erlang_a(28, lam, mu, 1e-9, 20)
    assert r["service_level"] == pytest.approx(S.erlang_c_service_level(28, 24, 240, 20), abs=1e-3)
    assert r["p_wait"] == pytest.approx(S.erlang_c(28, 24), abs=1e-3)
    assert r["p_abandon"] == pytest.approx(0, abs=1e-6)


def _simulate(n, lam, mu, theta, t, N=150000, seed=7):
    """FCFS M/M/n+M: each arrival is served by the first server to free up,
    unless its patience runs out first."""
    rnd = random.Random(seed)
    free = [0.0] * n
    now = answered = abandoned = 0
    for _ in range(N):
        now += rnd.expovariate(lam)
        patience = rnd.expovariate(theta)
        start = max(now, free[0])
        wait = start - now
        if wait > patience:
            abandoned += 1
            continue
        heapq.heapreplace(free, start + rnd.expovariate(mu))
        answered += wait <= t
    return answered / N, abandoned / N


@pytest.mark.parametrize("n,patience", [(22, 90), (25, 60), (18, 120)])
def test_erlang_a_matches_a_simulation(n, patience):
    lam, mu = 0.1, 1 / 240
    r = S.erlang_a(n, lam, mu, 1 / patience, 20)
    sl, ab = _simulate(n, lam, mu, 1 / patience, 20)
    assert r["service_level"] == pytest.approx(sl, abs=0.01)
    assert r["p_abandon"] == pytest.approx(ab, abs=0.01)


def test_erlang_a_stays_finite_when_overloaded():
    r = S.erlang_a(5, 1.0, 1 / 60, 1 / 30, 20)   # 60 Erlangs on 5 servers
    assert 0 <= r["service_level"] < 0.2 and 0.8 < r["p_abandon"] < 1 and math.isfinite(r["asa"])


# ------------------------------------------------------------ sizing
def test_the_models_rank_as_they_should_on_the_same_load():
    """Same calls: B (nobody waits) needs the most, C fewer, A fewer still
    (people who hang up lighten the load); workload is the bare minimum."""
    kw = dict(aht=300, service_level=0.8, answer_within=20, patience=90, blocking=0.01, max_occupancy=1.0)
    n = {m: S.size_interval(m, 100, 1800, **kw)["agents"] for m in "BCAW"}
    assert n["B"] > n["C"] > n["A"] >= n["W"]


def test_sizing_meets_its_target_and_one_fewer_would_not():
    r = S.size_interval("C", 100, 1800, aht=300, service_level=0.8, answer_within=20, max_occupancy=1.0)
    a = 100 / 1800 * 300
    assert r["service_level"] >= 0.8
    assert S.erlang_c_service_level(r["servers"] - 1, a, 300, 20) < 0.8
    b = S.size_interval("B", 100, 1800, aht=300, blocking=0.01)
    assert b["blocking"] <= 0.01 and S.erlang_b(b["servers"] - 1, a) > 0.01


def test_chat_concurrency_divides_slots_into_agents():
    one = S.size_interval("C", 120, 1800, aht=600, concurrency=1, max_occupancy=1.0)
    three = S.size_interval("C", 120, 1800, aht=600, concurrency=3, max_occupancy=1.0)
    assert three["servers"] == one["servers"] and three["agents"] == math.ceil(one["servers"] / 3)


def test_max_occupancy_caps_how_busy_agents_are():
    loose = S.size_interval("C", 500, 1800, aht=300, max_occupancy=1.0)
    capped = S.size_interval("C", 500, 1800, aht=300, max_occupancy=0.8)
    assert capped["agents"] >= loose["agents"] and capped["occupancy"] <= 0.8


def test_workload_clears_a_window_within_its_target():
    r = S.size_interval("W", 30, 1800, aht=240, max_occupancy=0.9, window_volume=120, window_seconds=4 * 3600)
    assert r["agents"] == math.ceil(120 * 240 / (4 * 3600) / 0.9)


def test_an_empty_interval_needs_nobody():
    assert S.size_interval("A", 0, 1800, aht=300, patience=90)["agents"] == 0


# ------------------------------------------------------------ forecast -> intervals
def _hourly(day="2026-03-02", vols=None):  # a Monday
    vols = vols or [0] * 8 + [60, 120, 160, 170, 140, 120, 130, 150, 130, 100, 70, 50] + [0] * 4
    return [{"date": f"{day} {h:02d}:00:00", "forecast": float(v), "lower": v * 0.8, "upper": v * 1.2}
            for h, v in enumerate(vols)]


def test_hourly_forecast_split_into_half_hours_keeps_the_volume():
    rows = _hourly()
    ivs, info = S.to_intervals([r["date"] for r in rows], [r["forecast"] for r in rows], 30,
                               open_min=480, close_min=1200, days=list(range(7)))
    assert len(ivs) == 24 and info["how"] == "split flat"
    assert sum(i["volume"] for i in ivs) == pytest.approx(sum(r["forecast"] for r in rows))
    assert ivs[0]["start"].endswith("08:00") and ivs[0]["volume"] == pytest.approx(30)


def test_quarter_hour_forecast_summed_to_hours():
    rows = [{"date": f"2026-03-02 {9 + i // 4:02d}:{(i % 4) * 15:02d}:00", "forecast": 10.0} for i in range(8)]
    ivs, info = S.to_intervals([r["date"] for r in rows], [10.0] * 8, 60, open_min=480, close_min=1200, days=list(range(7)))
    assert [i["volume"] for i in ivs] == [40, 40] and info["how"] == "summed"


def test_daily_forecast_split_by_an_uploaded_profile():
    prof = S.parse_profile("weekday,time,share\nMon,08:00,1\nMon,08:30,3\n")
    ivs, info = S.to_intervals(["2026-03-02"], [400.0], 30, open_min=480, close_min=540,
                               days=list(range(7)), split="profile", profile=prof)
    assert [round(i["volume"]) for i in ivs] == [100, 300] and info["how"] == "split by profile"


def test_volume_outside_opening_hours_is_reported_not_staffed():
    rows = _hourly(vols=[10] * 24)
    ivs, info = S.to_intervals([r["date"] for r in rows], [10.0] * 24, 60, open_min=480, close_min=1200, days=list(range(7)))
    assert len(ivs) == 12 and info["volume_outside_hours"] == pytest.approx(120)


def test_closed_days_are_skipped():
    rows = _hourly(day="2026-03-08")   # a Sunday
    with pytest.raises(ValueError, match="opening hours"):
        S.staffing_plan(rows, None, workload="calls", days=[0, 1, 2, 3, 4])


def test_a_weekly_forecast_is_refused():
    with pytest.raises(ValueError, match="daily or finer"):
        S.to_intervals(["2026-03-02", "2026-03-09"], [1.0, 1.0], 30, open_min=480, close_min=1200, days=list(range(7)))


def test_p80_comes_from_the_calibrated_band_when_there_is_one():
    rows = [{"date": "2026-03-02 09:00:00", "forecast": 100.0, "lower": 80, "upper": 120}]
    p50, _, _ = S.forecast_quantiles(rows, None, "P50")
    p80, cal, _ = S.forecast_quantiles(rows, None, "P80")
    assert p50 == [100.0] and p80[0] == pytest.approx(100 + 0.8416 * 40 / 3.9199, abs=0.01) and not cal
    offsets = {"by_horizon": {"0.1": [-10.0], "0.5": [5.0], "0.9": [15.0]}}
    c80, cal, _ = S.forecast_quantiles(rows, offsets, "P80")
    assert cal and c80[0] == pytest.approx(105 + 0.8416 * 25 / 2.5631, abs=0.01)


# ------------------------------------------------------------ the plan
@pytest.mark.parametrize("workload", list(S.WORKLOADS))
@pytest.mark.parametrize("model", ["auto", "A", "B", "C", "W"])
def test_every_model_runs_with_every_workload(workload, model):
    plan = S.staffing_plan(_hourly(), None, workload=workload, model=model, interval=30)
    used = S.WORKLOADS[workload]["recommended"] if model == "auto" else model
    assert plan["model"] == used and len(plan["intervals"]) == 24
    assert plan["summary"]["peak_agents"] > 0
    assert plan["fit_note"] == S.FIT_NOTES[workload][used]
    assert (plan["fit_note"] in plan["notes"]) == bool(plan["fit_note"])


def test_shrinkage_raises_the_schedule_but_not_for_lines():
    calls = S.staffing_plan(_hourly(), None, workload="calls", settings={"shrinkage": 0.3})
    r = calls["intervals"][5]
    assert r["scheduled"] == math.ceil(r["agents"] / 0.7)
    lines = S.staffing_plan(_hourly(), None, workload="lines")
    assert all(i["scheduled"] == i["agents"] for i in lines["intervals"])


def test_p90_needs_at_least_as_many_as_p50():
    p50 = S.staffing_plan(_hourly(), None, workload="calls", quantile="P50")
    p90 = S.staffing_plan(_hourly(), None, workload="calls", quantile="P90")
    assert all(b["agents"] >= a["agents"] for a, b in zip(p50["intervals"], p90["intervals"]))
    assert p90["summary"]["agent_hours"] > p50["summary"]["agent_hours"]


def test_bad_inputs_are_refused_with_a_reason():
    for bad, msg in [({"service_level": 80}, "below 100%"), ({"shrinkage": 1}, "shrinkage"),
                     ({"aht": 0}, "above zero"), ({"blocking": 0}, "blocking")]:
        with pytest.raises(ValueError, match=msg):
            S.staffing_plan(_hourly(), None, workload="calls", settings=bad)
    with pytest.raises(ValueError, match="interval"):
        S.staffing_plan(_hourly(), None, workload="calls", interval=20)
    with pytest.raises(ValueError, match="profile"):
        S.staffing_plan(_hourly(), None, workload="calls", split="profile")


# ------------------------------------------------------------ the API
def test_staffing_api_reads_the_saved_forecast(monkeypatch):
    import app as appmod
    from ingest import registry
    rows = _hourly()
    monkeypatch.setattr(registry, "list_models", lambda: [{"id": "m1", "name": "Calls v1", "frequency": "hourly"}])
    monkeypatch.setattr(registry, "get_model", lambda mid: {"id": "m1", "name": "Calls v1"} if mid == "m1" else None)
    monkeypatch.setattr(registry, "last_forecast", lambda mid: {"rows": rows, "offsets": None, "at": "2026-03-01T10:00:00Z"})
    c = appmod.app.test_client()
    opts = c.get("/api/staffing").get_json()
    assert opts["saved_models"][0]["has_forecast"] and set(opts["workloads"]) == set(S.WORKLOADS)
    out = c.post("/api/staffing", json={"model_id": "m1", "workload": "chats", "model": "C", "interval": 60,
                                        "quantile": "P80", "settings": {"concurrency": 2}}).get_json()
    assert out["model"] == "C" and len(out["intervals"]) == 12 and out["csv"].startswith("start,end,volume")
    assert out["intervals"][3]["agents"] == math.ceil(out["intervals"][3]["servers"] / 2)
    assert c.post("/api/staffing", json={"model_id": "nope"}).status_code == 404
    assert c.post("/api/staffing", json={"model_id": "m1", "settings": {"service_level": 5}}).status_code == 400
    assert c.post("/api/staffing", json={"model_id": "m1", "days": [9]}).status_code == 400
    layers = {lay["id"]: lay for lay in appmod._layers_json({})["layers"]}
    assert layers["staffing"]["code"] == "L7" and layers["staffing"]["blocked_reason"] is None
