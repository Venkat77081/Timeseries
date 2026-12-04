"""Projects: a run made inside one is on disk, and comes back after the
server forgets it -- which is the whole point of having them."""
import io
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def client(tmp_path, monkeypatch):
    import projects
    import app as appmod
    from ingest import registry
    monkeypatch.setattr(projects, "PROJECT_STORE", tmp_path / "projects")
    monkeypatch.setattr(registry, "MODEL_STORE", tmp_path / "models")
    return appmod, appmod.app.test_client()


def _csv(n=200):
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    rng = np.random.default_rng(0)
    return pd.DataFrame({"date": dates, "value": 100 + np.cumsum(rng.normal(0, 1, n))}).to_csv(index=False)


def _project(c, name="Retail demand"):
    r = c.post("/api/projects", json={"name": name, "description": "weekly stores"})
    assert r.status_code == 200, r.get_json()
    return r.get_json()["id"]


def test_create_list_rename_and_reject_duplicates(client):
    _, c = client
    pid = _project(c)
    assert c.post("/api/projects", json={"name": "retail DEMAND"}).status_code == 409
    assert c.post("/api/projects", json={"name": "  "}).status_code == 400
    listed = c.get("/api/projects").get_json()["projects"]
    assert [p["name"] for p in listed] == ["Retail demand"]
    assert listed[0]["run_count"] == 0
    r = c.patch(f"/api/projects/{pid}", json={"name": "Store demand"})
    assert r.get_json()["name"] == "Store demand"


def test_upload_into_unknown_project_is_refused(client):
    _, c = client
    r = c.post("/api/files", data={"file": (io.BytesIO(_csv().encode()), "a.csv"),
                                   "project_id": "nope123"},
               content_type="multipart/form-data")
    assert r.status_code == 404


def test_run_survives_the_server_forgetting_it(client):
    import projects
    appmod, c = client
    pid = _project(c)
    fid = c.post("/api/files", data={"file": (io.BytesIO(_csv().encode()), "a.csv"),
                                     "project_id": pid},
                 content_type="multipart/form-data").get_json()["file_id"]
    c.post(f"/api/files/{fid}/parse")
    c.post(f"/api/files/{fid}/gate", json={"seasonal_period": 7})
    c.post(f"/api/files/{fid}/confirm", json={"date_column": "date", "target_column": "value",
                                              "group_keys": [], "regressors": []})
    projects.flush()
    c.put(f"/api/projects/{pid}/runs/{fid}/ui",
          json={"ui": {"screen": 5, "seasonalPeriod": 7},
                "progress": {"screen": 5, "step_n": 6, "step_label": "Clean"}})

    # The upload went with the run, not to the server's temp dir.
    rdir = projects.run_dir(pid, fid)
    assert (rdir / "a.csv").is_file() and (rdir / "session.pkl").is_file()

    confirmed = appmod.SESSIONS[fid]["confirmed"]
    appmod.SESSIONS.pop(fid)   # as after a restart

    # Explicit resume returns the browser state...
    r = c.post(f"/api/projects/{pid}/runs/{fid}/open").get_json()
    assert r["ui"] == {"screen": 5, "seasonalPeriod": 7}
    assert r["run"]["step_label"] == "Clean"
    assert appmod.SESSIONS[fid]["confirmed"] == confirmed

    # ...and a request for a forgotten run restores it on its own.
    appmod.SESSIONS.pop(fid)
    assert c.post(f"/api/files/{fid}/clean/preview", json={}).status_code == 200

    proj = c.get(f"/api/projects/{pid}").get_json()
    assert [r["file_id"] for r in proj["runs"]] == [fid]
    assert proj["runs"][0]["resumable"] is True


def test_deleting_a_run_and_a_project(client):
    import projects
    appmod, c = client
    pid = _project(c)
    fid = c.post("/api/files", data={"file": (io.BytesIO(_csv().encode()), "a.csv"),
                                     "project_id": pid},
                 content_type="multipart/form-data").get_json()["file_id"]
    assert c.delete(f"/api/projects/{pid}/runs/{fid}").status_code == 200
    assert fid not in appmod.SESSIONS
    assert c.get(f"/api/projects/{pid}").get_json()["runs"] == []
    assert c.delete(f"/api/projects/{pid}").status_code == 200
    assert c.get(f"/api/projects/{pid}").status_code == 404


def test_ids_from_urls_cannot_escape_the_store(client):
    _, c = client
    assert c.get("/api/projects/..%2F..").status_code == 404
    # Routed nowhere or refused -- either way, nothing outside the store is read.
    assert c.post("/api/projects/abc/runs/..%2Fx/open").status_code in (404, 405)
