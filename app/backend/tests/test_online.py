"""Layer L3: re-weighting a deployed ensemble as actuals arrive.

Unit tests pin the update rule (direction, floor, step limit), that a
forecast point is scored once, the propose/apply/keep log, and the retrain
hint. The end-to-end test saves a real ensemble, forecasts, brings back
actuals that one member got exactly right, and checks the weight moves to
that member and the next forecast is blended with the new weights.
"""
import io
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest

from ingest import online


def test_weight_moves_toward_the_member_with_the_smaller_recent_error():
    new = online.hedge_update({"A": 0.5, "B": 0.5}, {"A": 1.0, "B": 3.0}, eta=0.5, floor=0.05, max_step=1.0)
    assert new["A"] > 0.5 > new["B"] and abs(sum(new.values()) - 1) < 1e-9


def test_one_update_never_moves_a_weight_by_more_than_the_step_limit():
    new = online.hedge_update({"A": 0.5, "B": 0.5}, {"A": 0.0, "B": 50.0}, eta=5.0, floor=0.0, max_step=0.15)
    assert abs(new["A"] - 0.65) < 1e-6 and abs(new["B"] - 0.35) < 1e-6


def test_a_member_never_drops_below_the_floor():
    w = {"A": 0.5, "B": 0.5}
    for _ in range(30):
        w = online.hedge_update(w, {"A": 0.0, "B": 10.0}, eta=2.0, floor=0.05, max_step=0.15)
    assert w["B"] >= 0.05 - 1e-9 and abs(w["B"] - 0.05) < 1e-6


def _store(tmp_path, mode="propose"):
    folder = tmp_path / "m1"
    folder.mkdir()
    online.init(folder, {"A": 0.5, "B": 0.5}, mode=mode)
    online.record_issued(folder, "2024-01-07", ["2024-01-08", "2024-01-09"], [10.0, 10.0],
                         {"A": [10.0, 10.0], "B": [14.0, 14.0]}, {"A": 0.5, "B": 0.5})
    return folder


def test_a_forecast_point_is_scored_once_ever(tmp_path):
    folder = _store(tmp_path, mode="auto")
    first = online.step(folder, {"2024-01-08": 10.0, "2024-01-09": 10.0})
    assert first["event"] == "applied" and first["n_points"] == 2
    assert online.step(folder, {"2024-01-08": 10.0, "2024-01-09": 10.0}) is None


def test_propose_waits_for_a_person_and_keep_leaves_weights_alone(tmp_path):
    folder = _store(tmp_path)
    ev = online.step(folder, {"2024-01-08": 10.0})
    assert ev["event"] == "proposed" and online.pending(folder)["id"] == ev["id"]
    assert online.current_weights(folder) == {"A": 0.5, "B": 0.5}
    online.decide(folder, accept=False)
    assert online.pending(folder) is None and online.current_weights(folder) == {"A": 0.5, "B": 0.5}


def test_apply_puts_the_proposal_in_force(tmp_path):
    folder = _store(tmp_path)
    ev = online.step(folder, {"2024-01-08": 10.0})
    online.decide(folder, accept=True)
    assert online.current_weights(folder) == ev["weights"] and ev["weights"]["A"] > 0.5


def test_off_mode_changes_nothing(tmp_path):
    folder = _store(tmp_path, mode="off")
    assert online.step(folder, {"2024-01-08": 10.0}) is None
    assert [e["event"] for e in online.events(folder)] == ["start"]


def test_the_weights_can_be_replayed_from_the_log_alone(tmp_path):
    folder = _store(tmp_path, mode="auto")
    online.step(folder, {"2024-01-08": 10.0})
    replayed = [e for e in online.events(folder) if e["event"] in ("start", "applied")][-1]["weights"]
    assert replayed == online.current_weights(folder)


def test_a_member_stuck_at_the_floor_suggests_retraining(tmp_path):
    folder = tmp_path / "m2"
    folder.mkdir()
    online.init(folder, {"A": 0.95, "B": 0.05}, mode="auto")
    for i in range(online.STALE_UPLOADS):
        d = f"2024-02-{10 + i:02d}"
        online.record_issued(folder, "x", [d], [10.0], {"A": [10.0], "B": [30.0]}, {})
        online.step(folder, {d: 10.0})
    assert "B" in (online.retrain_hint(folder) or "")


def test_a_torn_last_line_loses_one_event_not_the_log(tmp_path):
    folder = _store(tmp_path)
    with (folder / "weights.jsonl").open("a") as fh:
        fh.write('{"event": "applied", "weig')
    assert online.current_weights(folder) == {"A": 0.5, "B": 0.5}


# ---------------------------------------------------------------- end to end
def test_a_deployed_ensemble_reweights_from_returned_actuals(tmp_path, monkeypatch):
    from ingest import registry
    from test_bundle import _built_session, _run_refit
    import app as appmod

    monkeypatch.setattr(registry, "MODEL_STORE", tmp_path / "store")
    c, fid, session = _built_session()
    c.post(f"/api/files/{fid}/layers", json={"layers": {"ensemble": {"enabled": True},
                                                        "online": {"enabled": True}}})
    members = ["ETS::seasonal", "Linear/Ridge/Lasso::ridge"]
    c.post(f"/api/files/{fid}/eligibility/select", json={"series": "", "selected": members})

    def run(path, body, status):
        job = c.post(f"/api/files/{fid}/{path}", json=body).get_json()["job_id"]
        t0 = time.time()
        while time.time() - t0 < 1200:
            st = c.get(f"/api/files/{fid}/{status}?job_id={job}").get_json()
            if st["status"] in ("done", "error"):
                assert st["status"] == "done", st
                return st["result"]
            time.sleep(0.25)
        raise AssertionError("timed out")

    run("fit/start", {}, "fit/status")
    # Pin both members and equal weights, so the test does not depend on
    # which method best-of-3 would pick on this series.
    c.post(f"/api/files/{fid}/ensemble", json={"series": "", "members": members, "method": "equal"})
    run("tune/start", {"tune": [], "carry": ["Ensemble::weighted"]}, "tune/status")
    key = "Ensemble::weighted::base"
    assert _run_refit(c, fid, session, [key])["results"][0]["error"] is None
    saved = c.post(f"/api/files/{fid}/models", json={"key": key, "name": "ens"}).get_json()
    mid = saved["id"]

    st = c.get(f"/api/models/{mid}/online").get_json()
    assert st["available"] and st["mode"] == "propose"
    w0 = st["weights"]
    assert set(w0) == set(members)

    hist = pd.DataFrame({"order_date": session["refit_state"][""]["history"]["dates"],
                         "units": session["refit_state"][""]["history"]["values"],
                         "is_promo": session["refit_state"][""]["history"]["regressors"]["is_promo"]})

    def predict(frame):
        up = c.post(f"/api/models/{mid}/upload",
                    data={"file": (io.BytesIO(frame.to_csv(index=False).encode()), "h.csv")},
                    content_type="multipart/form-data").get_json()
        out = c.post(f"/api/models/{mid}/predict", json={"upload_id": up["upload_id"]}).get_json()
        assert out["ok"], out
        return out

    first = predict(hist)
    assert set(first["members"]) == set(members)
    assert first["online"]["this_run"] is None and first["online"]["forecasts_issued"] == 1

    # The actuals arrive, and ETS called them exactly.
    ets = first["members"]["ETS::seasonal"]
    arrived = pd.DataFrame({"order_date": [r["date"] for r in first["rows"]], "units": ets,
                            "is_promo": [0] * len(ets)})
    second = predict(pd.concat([hist, arrived], ignore_index=True))
    ev = second["online"]["this_run"]
    assert ev["event"] == "proposed" and ev["n_points"] == len(ets)
    assert ev["weights"]["ETS::seasonal"] > w0["ETS::seasonal"]
    # Nothing changes until a person decides.
    assert second["online"]["weights"] == w0

    after = c.post(f"/api/models/{mid}/online", json={"decision": "apply"}).get_json()
    assert after["weights"] == ev["weights"] and after["pending"] is None

    third = predict(pd.concat([hist, arrived], ignore_index=True))
    w = third["online"]["weights"]
    blend = sum(w[k] * np.asarray(third["members"][k], dtype=float) for k in members)
    np.testing.assert_allclose([r["forecast"] for r in third["rows"]], blend, rtol=1e-5)
