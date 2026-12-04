"""Changing an earlier step must invalidate Phase G results.

Steps 34-35 refit and export straight from the stored step-32 table. If the
split, the cleaned data or a Phase E decision changes after that table was
built, it describes models that no longer match the pipeline above them.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import app as appmod
from test_app_caveats import _session_with_a_price_regressor


def _seed_results(session):
    session["fit_results"] = {"": {"series_key": "", "marker": "old"}}
    session["tune_results"] = {"": {"rows": [{"model": "ETS", "variant": "standard"}]}}
    session["refit_results"] = {"": {"marker": "old"}}


def test_relocking_the_split_with_a_new_horizon_drops_model_results():
    c, fid = _session_with_a_price_regressor()
    s = appmod.SESSIONS[fid]
    c.get(f"/api/files/{fid}/split")  # fingerprint recorded
    _seed_results(s)

    r = c.post(f"/api/files/{fid}/split",
               json={"horizon_count": 28, "horizon_unit": "period", "seasonal_period": 7})

    assert r.headers.get("X-Model-Results-Dropped") == "1"
    assert c.get(f"/api/files/{fid}/fit/result").status_code == 404
    assert appmod._tune_rows(s, None) == []
    assert "refit_results" not in s


def test_reapplying_cleaning_drops_model_results():
    c, fid = _session_with_a_price_regressor()
    s = appmod.SESSIONS[fid]
    c.get(f"/api/files/{fid}/split")
    _seed_results(s)
    c.post(f"/api/files/{fid}/clean/apply", json={})
    assert "tune_results" not in s


def test_an_outlier_decision_drops_model_results():
    c, fid = _session_with_a_price_regressor()
    s = appmod.SESSIONS[fid]
    c.get(f"/api/files/{fid}/split")
    _seed_results(s)
    c.post(f"/api/files/{fid}/outliers",
           json={"column": "value", "date": "2024-02-01", "treatment": "winsorize"})
    assert "fit_results" not in s


def test_a_save_that_changes_nothing_keeps_model_results():
    c, fid = _session_with_a_price_regressor()
    s = appmod.SESSIONS[fid]
    c.get(f"/api/files/{fid}/split")
    _seed_results(s)

    r = c.post(f"/api/files/{fid}/split",
               json={"horizon_count": 7, "horizon_unit": "period", "seasonal_period": 7})
    c.post(f"/api/files/{fid}/features/config", json={})
    c.get(f"/api/files/{fid}/provenance")

    assert "X-Model-Results-Dropped" not in r.headers
    assert appmod._tune_rows(s, None) == [{"model": "ETS", "variant": "standard"}]
    assert c.get(f"/api/files/{fid}/fit/result").status_code == 200
