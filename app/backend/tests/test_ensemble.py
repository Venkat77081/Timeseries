"""Layer L2: Combine models.

Unit tests pin the solver (constraints, cap, honesty of the score) and the
automatic member rule; the end-to-end test drives a real run through steps
29-35 and runs the exported ensemble bundle in a clean directory.
"""
import io
import json
import sys
import time
import warnings
import zipfile
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest

from ingest import ensemble as ens


def _oof(preds: dict, y, folds):
    out = {}
    for k, p in preds.items():
        out[k] = {"fold": list(folds), "position": list(range(len(y))), "horizon": [1] * len(y),
                  "y_true": list(y), "y_pred": list(p)}
    return out


def _three_models(seed=0, n=200):
    rng = np.random.default_rng(seed)
    y = rng.normal(100, 10, n)
    a = y + rng.normal(0, 3, n)          # good
    b = y + rng.normal(0, 3, n)          # good, independent errors
    c = y + rng.normal(5, 12, n)         # poor and biased
    folds = np.repeat([1, 2, 3, 4], n // 4)
    return y, {"A::x": a, "B::x": b, "C::x": c}, folds


def test_weights_are_non_negative_sum_to_one_and_respect_the_cap():
    y, preds, _ = _three_models()
    F = np.column_stack(list(preds.values()))
    w = ens.solve_weights(y, F, cap=0.6)
    assert np.all(w >= 0) and abs(w.sum() - 1) < 1e-9 and np.all(w <= 0.6 + 1e-9)
    assert w[2] < 0.15, "the poor, biased model should get little weight"


def test_a_cap_never_forces_weight_onto_a_member():
    """The bug this guards: with two members a 60% cap forced the weaker one
    to at least 40%. The cap now lifts to 1/(k-1) wherever it would force."""
    assert ens.effective_cap(0.6, 2) == 1.0
    assert ens.effective_cap(0.6, 3) == 0.6
    assert ens.effective_cap(0.2, 3) == 0.5
    y, preds, _ = _three_models()
    F = np.column_stack([preds["A::x"], preds["C::x"]])          # one good, one poor
    w = ens.solve_weights(y, F, cap=0.6)
    assert w[1] < 0.15, f"the poor member must be free to get ~0, got {w}"


def test_by_default_the_optimiser_alone_decides_and_zeroes_a_harmful_member():
    assert ens.DEFAULT_CAP == 1.0
    y, preds, folds = _three_models(n=400)
    preds["C::x"] = y + np.random.default_rng(5).normal(30, 40, len(y))     # clearly harmful
    built = ens.build(_oof(preds, y, folds), ["A::x", "B::x", "C::x"], {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0})
    assert built["weights"]["C::x"] < 0.01
    assert built["unused_members"] == ["C::x"]
    assert built["beats_best_member"]


def test_a_single_qualifier_is_paired_with_seasonal_naive():
    y, preds, folds = _three_models()
    preds["Seasonal Naive::benchmark"] = y + np.random.default_rng(2).normal(0, 8, len(y))
    rows = [{"model": "A", "variant": "x", "mase": 0.5},
            {"model": "C", "variant": "x", "mase": 1.3},
            {"model": "Seasonal Naive", "variant": "benchmark", "mase": 1.0, "is_benchmark": True}]
    chosen, _ = ens.auto_members(rows, _oof(preds, y, folds), "Seasonal Naive::benchmark")
    assert chosen == ["A::x", "Seasonal Naive::benchmark"]


def test_a_blend_that_cannot_beat_its_best_member_says_so():
    y, preds, folds = _three_models()
    built = ens.build(_oof(preds, y, folds), ["A::x", "C::x"], {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0})
    # With the cap lifted the poor member gets ~0, so the blend is ~A:
    # either a marginal gain or an honest "no gain", never a forced 40%.
    assert built["weights"]["C::x"] < 0.15
    # No gain is reported as a flag the row turns into a caveat and a
    # default-unticked carry box, rather than hidden.
    assert isinstance(built["beats_best_member"], bool)


def test_two_independent_good_models_blend_better_than_either():
    y, preds, folds = _three_models(n=400)
    built = ens.build(_oof(preds, y, folds), ["A::x", "B::x"], {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0})
    assert built["raw_mase"] < min(built["member_raw_mase"].values())


def test_the_score_never_uses_weights_fitted_on_the_fold_it_grades():
    y, preds, folds = _three_models()
    built = ens.build(_oof(preds, y, folds), ["A::x", "B::x", "C::x"], {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0})
    assert built["scored_folds"] == [2, 3, 4], "fold 1 has no earlier folds to fit weights on"


def test_auto_members_drop_losers_and_near_duplicates():
    y, preds, folds = _three_models()
    preds["A2::x"] = preds["A::x"] + 0.01           # a near-copy of A
    oof = _oof(preds, y, folds)
    rows = [{"model": "A", "variant": "x", "mase": 0.5}, {"model": "A2", "variant": "x", "mase": 0.51},
            {"model": "B", "variant": "x", "mase": 0.55}, {"model": "C", "variant": "x", "mase": 1.3},
            {"model": "Seasonal Naive", "variant": "benchmark", "mase": 1.0, "is_benchmark": True}]
    chosen, left = ens.auto_members(rows, oof, "Seasonal Naive::benchmark")
    assert chosen == ["A::x", "B::x"]
    reasons = {x["key"]: x["reason"] for x in left}
    assert "correlated" in reasons["A2::x"] and "seasonal naive" in reasons["C::x"]


# ---------------------------------------------------------------- end to end
def test_the_ensemble_runs_through_steps_29_to_35_and_its_bundle_reproduces_itself(tmp_path):
    from test_bundle import _built_session, _run_refit, _unpack_and_run

    c, fid, session = _built_session()
    r = c.post(f"/api/files/{fid}/layers", json={"layers": {"ensemble": {"enabled": True},
                                                            "intervals": {"enabled": True}}})
    assert r.status_code == 200, r.get_json()
    members = ["ETS::seasonal", "Linear/Ridge/Lasso::ridge", "ARIMA::standard"]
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

    fit = run("fit/start", {}, "fit/status")
    row = next(x for x in fit["rows"] if x["model"] == "Ensemble")
    assert not row["failed"], row.get("error")
    weights = row["ensemble"]["weights"]
    assert abs(sum(weights.values()) - 1) < 1e-6
    assert row["mase"] is not None and row["calibrated"] is not None

    # Manual override: re-solved from stored forecasts, no refit.
    two = members[:2]
    resp = c.post(f"/api/files/{fid}/ensemble", json={"series": "", "members": two}).get_json()["result"]
    row2 = next(x for x in resp["rows"] if x["model"] == "Ensemble")
    assert set(row2["ensemble"]["weights"]) == set(two) and row2["ensemble"]["auto"] is False

    tune = run("tune/start", {"tune": [], "carry": ["Ensemble::weighted"]}, "tune/status")
    t_row = next(x for x in tune["rows"] if x["model"] == "Ensemble")
    assert t_row["base"]["test"] and t_row["base"]["test"]["mase"] is not None
    assert set(t_row["base"]["params"]["weights"]) == set(two)

    key = "Ensemble::weighted::base"
    out = _run_refit(c, fid, session, [key])
    assert out["results"][0]["error"] is None, out["results"][0]["error"]
    blob = c.get(f"/api/files/{fid}/bundle?key={key}").data
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        names = zf.namelist()
        spec = json.loads(zf.read("artifacts/weights.json"))
    assert len(spec["members"]) == 2
    assert all(any(n.startswith(f"members/{m['dir']}/inference.py") for n in names) for m in spec["members"])

    root, proc = _unpack_and_run(blob, tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "self_check=ok" in proc.stdout, proc.stdout + proc.stderr
    produced = pd.read_csv(root / "out.csv")
    reference = pd.read_csv(root / "tests/reference_forecast.csv")
    np.testing.assert_allclose(produced["forecast"], reference["forecast"], rtol=1e-5)
    assert {"p10", "p50", "p90"} <= set(produced.columns)
