"""Layer L4: make the levels of a hierarchy add up."""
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

from ingest import hierarchy as H

KEYS = ["A|a1", "A|a2", "B|b1", "B|b2"]


def test_structure_has_total_each_declared_level_and_every_series():
    st = H.build_structure(KEYS, ["cat", "sku"], ["cat"])
    assert [n["id"] for n in st["nodes"]] == ["Total", "cat=A", "cat=B", *KEYS]
    assert st["levels"] == ["Total", "cat", "series"]
    assert st["S"][0].tolist() == [1, 1, 1, 1] and st["S"][1].tolist() == [1, 1, 0, 0]


@pytest.mark.parametrize("method", H.METHODS)
def test_every_method_makes_every_level_add_up(method):
    st = H.build_structure(KEYS, ["cat", "sku"], ["cat"])
    base = np.random.default_rng(1).normal(50, 10, size=(5, len(st["nodes"])))
    errors = np.random.default_rng(2).normal(size=(30, len(st["nodes"])))
    rec = H.reconcile(st["S"], H.g_matrix(st["S"], method, errors), base)
    np.testing.assert_allclose(rec[:, 0], rec[:, 3:].sum(axis=1))
    np.testing.assert_allclose(rec[:, 1], rec[:, 3] + rec[:, 4])
    np.testing.assert_allclose(rec[:, 2], rec[:, 5] + rec[:, 6])


def test_bottom_up_is_the_sum_of_the_bottom_forecasts():
    st = H.build_structure(KEYS, ["cat", "sku"], [])
    base = np.array([[999.0, 1, 2, 3, 4]])
    rec = H.reconcile(st["S"], H.g_matrix(st["S"], "bottom_up"), base)
    assert rec[0].tolist() == [10, 1, 2, 3, 4]


def _synthetic(n_points=200, seed=0):
    """Bottom forecasts noisy and independent; the total's own forecast is
    good. Reconciliation should borrow the total's accuracy."""
    rng = np.random.default_rng(seed)
    st = H.build_structure(KEYS, ["cat", "sku"], ["cat"])
    truth_b = rng.normal(100, 10, size=(n_points, 4))
    truth = (st["S"] @ truth_b.T).T
    base = truth.copy()
    base[:, 3:] += rng.normal(0, 8, size=(n_points, 4))          # bottom: noisy
    base[:, 1:3] += rng.normal(0, 6, size=(n_points, 2))         # categories: middling
    base[:, 0] += rng.normal(0, 2, size=n_points)                # total: good
    fold = np.repeat([1, 2, 3, 4], n_points // 4)
    return st, fold, base, truth


def test_reconciliation_beats_the_base_forecasts_when_levels_carry_different_information():
    st, fold, base, truth = _synthetic()
    ev = H.evaluate(st, fold, base, truth, np.ones(len(st["nodes"])))
    assert ev["overall"][ev["method"]] < ev["base_overall"]
    assert ev["methods"][ev["method"]]["series"] < ev["base"]["series"]
    assert ev["beats_base"] is True


def test_the_choice_is_honest_and_picks_the_best_overall():
    st, fold, base, truth = _synthetic(seed=3)
    ev = H.evaluate(st, fold, base, truth, np.ones(len(st["nodes"])))
    assert ev["scored_folds"] == [2, 3, 4]
    assert ev["overall"][ev["method"]] <= min(ev["overall"].values()) * 1.005 + 1e-12


def test_a_pinned_method_is_used():
    st, fold, base, truth = _synthetic()
    assert H.evaluate(st, fold, base, truth, np.ones(len(st["nodes"])), "ols")["method"] == "ols"


# ---------------------------------------------------------------- end to end
def _panel(c):
    n, rng = 420, np.random.default_rng(7)
    dates = pd.date_range("2023-01-02", periods=n, freq="D")
    t = np.arange(n)
    frames = []
    for cat, skus in (("A", ["a1", "a2"]), ("B", ["b1", "b2"])):
        level = rng.normal(0, 4, n).cumsum() * 0.2
        for j, sku in enumerate(skus):
            y = 100 + 30 * j + level + 15 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 6, n)
            frames.append(pd.DataFrame({"date": dates, "cat": cat, "sku": sku, "units": np.round(y, 2)}))
    csv = pd.concat(frames, ignore_index=True).to_csv(index=False)
    fid = c.post("/api/files", data={"file": (io.BytesIO(csv.encode()), "h.csv")},
                 content_type="multipart/form-data").get_json()["file_id"]
    c.post(f"/api/files/{fid}/parse")
    c.post(f"/api/files/{fid}/gate", json={"seasonal_period": 7})
    c.post(f"/api/files/{fid}/confirm", json={"date_column": "date", "target_column": "units",
                                              "group_keys": ["cat", "sku"], "regressors": []})
    c.post(f"/api/files/{fid}/clean/apply", json={})
    c.post(f"/api/files/{fid}/split", json={"horizon_count": 7, "horizon_unit": "period", "seasonal_period": 7})
    return fid


def test_levels_are_reconciled_on_validation_and_forward(tmp_path):
    import app as appmod

    c = appmod.app.test_client()
    fid = _panel(c)
    session = appmod.SESSIONS[fid]
    bad = c.post(f"/api/files/{fid}/layers", json={"layers": {"hierarchy": {"enabled": True, "levels": ["colour"]}}})
    assert bad.status_code == 400
    ok = c.post(f"/api/files/{fid}/layers", json={"layers": {"hierarchy": {"enabled": True, "levels": ["cat"]}}})
    assert ok.status_code == 200, ok.get_json()

    keys = [o["key"] for o in c.get(f"/api/files/{fid}/series-options").get_json()["options"]]
    for k in keys:
        c.post(f"/api/files/{fid}/eligibility/select", json={"series": k, "selected": ["ETS::seasonal"]})

    def poll(path, job):
        t0 = time.time()
        while time.time() - t0 < 1500:
            st = c.get(f"/api/files/{fid}/{path}?job_id={job}").get_json()
            if st["status"] in ("done", "error"):
                assert st["status"] == "done", st
                return st["result"]
            time.sleep(0.5)
        raise AssertionError("timed out")

    poll("fit-all/status", c.post(f"/api/files/{fid}/fit-all/start", json={}).get_json()["job_id"])
    res = poll("hierarchy/status", c.post(f"/api/files/{fid}/hierarchy/start", json={}).get_json()["job_id"])
    assert "error" not in res, res
    assert res["levels"] == ["Total", "cat", "series"] and res["method"] in H.METHODS
    assert set(res["base"]) == set(res["levels"])
    assert all(v is not None for v in res["methods"][res["method"]].values())

    # Step 34 for every series, then the reconciled forward forecast.
    for k in keys:
        session.setdefault("tune_results", {})[k] = {"series_key": k, "rows": [{
            "model": "ETS", "variant": "seasonal", "family": "classical",
            "base": {"status": "recommended", "recommended": True, "val_mase": 0.8,
                     "test": {"mase": 0.9}, "not_eligible": False}, "tuned": None}]}
        poll("refit/status", c.post(f"/api/files/{fid}/refit/start",
                                    json={"series": k, "picks": ["ETS::seasonal::base"]}).get_json()["job_id"])
    fwd = c.get(f"/api/files/{fid}/hierarchy/forecast").get_json()
    assert "error" not in fwd, fwd
    by = {n["id"]: np.array(n["reconciled"]) for n in fwd["nodes"]}
    np.testing.assert_allclose(by["Total"], sum(by[k] for k in keys), rtol=1e-9)
    np.testing.assert_allclose(by["cat=A"], by["A|a1"] + by["A|a2"], rtol=1e-9)
    assert fwd["csv"].startswith("node,level,date,base,reconciled")
