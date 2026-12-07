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
    built = ens.build(_oof(preds, y, folds), ["A::x", "B::x", "C::x"], {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0},
                      method="optimised")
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
    built = ens.build(_oof(preds, y, folds), ["A::x", "C::x"], {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0},
                      method="optimised")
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


# ------------------------------------------------------- weighting methods
SCALE = {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}


def test_inverse_error_weights_are_proportional_to_one_over_the_error():
    y = np.zeros(4)
    F = np.column_stack([np.full(4, 1.0), np.full(4, 2.0), np.full(4, 4.0)])   # MAE 1, 2, 4
    np.testing.assert_allclose(ens.weights_for("inverse_error", y, F), np.array([4, 2, 1]) / 7)
    np.testing.assert_allclose(ens.weights_for("equal", y, F), [1 / 3] * 3)


def test_auto_ships_the_method_with_the_best_honest_score():
    y, preds, folds = _three_models(n=400)
    built = ens.build(_oof(preds, y, folds), ["A::x", "B::x", "C::x"], SCALE)
    assert built["method_auto"]
    best = min(built["method_scores"].values())
    assert built["method_scores"][built["method"]] <= best * 1.005 + 1e-12


def test_a_near_tie_goes_to_the_simpler_method():
    y, preds, folds = _three_models(n=400)
    # Two equally good, independent models: every method lands close.
    built = ens.build(_oof(preds, y, folds), ["A::x", "B::x"], SCALE)
    s = built["method_scores"]
    if abs(s["equal"] - min(s.values())) <= 0.005 * min(s.values()):
        assert built["method"] == "equal"


def test_an_early_winner_that_collapses_does_not_take_the_blend_with_it():
    """The real failure, made exact. On the user's series Ridge won folds
    1-2, the optimised weights bet on it, it collapsed, and the optimised
    blend scored 2.02 while equal weights scored 1.46.

    Here every error is a constant: Flaky is perfect in folds 1-2 and +10
    after; Steady is +1 and Other +1.5 throughout, so only Flaky looks
    perfect early and both tuned methods bet on it. By hand, the honest
    scores (folds 2-4) are equal 3.06, optimised 3.67, inverse-error ~4.2,
    so best-of-3 must ship equal weights."""
    n = 40
    folds = np.repeat([1, 2, 3, 4], n // 4)
    y = np.zeros(n)
    preds = {"Steady::x": y + 1.0, "Other::x": y + 1.5, "Flaky::x": np.where(folds <= 2, 0.0, 10.0)}
    built = ens.build(_oof(preds, y, folds), list(preds), SCALE)
    s = built["method_scores"]
    assert s["equal"] == pytest.approx((2.5 / 3 + 2 * 12.5 / 3) / 3, rel=1e-3)
    assert s["optimised"] == pytest.approx(11 / 3, rel=2e-2)
    assert s["optimised"] > s["equal"] and s["inverse_error"] > s["equal"]
    assert built["method"] == "equal"


def test_a_pinned_method_is_used_even_when_another_scores_better():
    y, preds, folds = _three_models(n=400)
    built = ens.build(_oof(preds, y, folds), ["A::x", "B::x", "C::x"], SCALE, method="equal")
    assert built["method"] == "equal" and not built["method_auto"]
    assert all(abs(w - 1 / 3) < 1e-3 for w in built["weights"].values())


def test_an_unknown_method_is_refused():
    y, preds, folds = _three_models()
    with pytest.raises(ValueError):
        ens.build(_oof(preds, y, folds), ["A::x", "B::x"], SCALE, method="magic")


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
    # The blend carries the full metric set, scored like every other row,
    # and its 95% coverage comes from its calibrated (L5) band.
    for k in ("rmse", "smape", "bias_pct", "fold_wins", "fold_total"):
        assert row[k] is not None, k
    assert row["rmse"] >= row["mae"] and 0 <= row["fold_wins"] <= row["fold_total"]
    assert row["coverage_95"] == row["calibrated"].get("coverage_95")
    assert len(row["fold_metrics"]) == row["fold_total"]

    # Manual override: re-solved from stored forecasts, no refit.
    two = members[:2]
    resp = c.post(f"/api/files/{fid}/ensemble", json={"series": "", "members": two}).get_json()["result"]
    row2 = next(x for x in resp["rows"] if x["model"] == "Ensemble")
    assert set(row2["ensemble"]["weights"]) == set(two) and row2["ensemble"]["auto"] is False

    # Pinning a method keeps the member pick; null goes back to best of 3.
    resp = c.post(f"/api/files/{fid}/ensemble", json={"series": "", "method": "equal"}).get_json()["result"]
    row3 = next(x for x in resp["rows"] if x["model"] == "Ensemble")
    assert row3["ensemble"]["method"] == "equal" and set(row3["ensemble"]["weights"]) == set(two)
    assert set(row3["ensemble"]["method_scores"]) == {"equal", "inverse_error", "optimised"}
    assert c.post(f"/api/files/{fid}/ensemble", json={"series": "", "method": "magic"}).status_code == 400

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


# ------------------------------------------- tuning the ensemble's members
def _ens_session():
    from test_bundle import _built_session
    c, fid, session = _built_session()
    c.post(f"/api/files/{fid}/layers", json={"layers": {"ensemble": {"enabled": True}}})
    members = ["ETS::seasonal", "Linear/Ridge/Lasso::ridge"]
    c.post(f"/api/files/{fid}/eligibility/select", json={"series": "", "selected": members})
    job = c.post(f"/api/files/{fid}/fit/start", json={}).get_json()["job_id"]
    while c.get(f"/api/files/{fid}/fit/status?job_id={job}").get_json()["status"] == "running":
        time.sleep(0.3)
    c.post(f"/api/files/{fid}/ensemble", json={"series": "", "members": members, "method": "equal"})
    return c, fid, session, members


def test_validation_decides_base_or_tuned_and_the_weights_are_re_solved():
    import types
    import app as appmod

    c, fid, session, members = _ens_session()
    ctx = appmod._series_fit_context(session, None)
    ridge = "Linear/Ridge/Lasso::ridge"

    row = {"params": appmod._ensemble_params(session, None)}
    big_gain = {ridge: types.SimpleNamespace(base_score=1.0, best_score=0.80, best_params={"alpha": 25.0})}
    info = appmod._retune_ensemble(session, None, ctx, row, big_gain, None)
    used = {m["key"]: m["used"] for m in info["members"]}
    assert used == {"ETS::seasonal": "base", ridge: "tuned"}
    assert row["params"]["member_params"] == {ridge: {"alpha": 25.0}}
    assert abs(sum(row["params"]["weights"].values()) - 1) < 1e-6
    assert info["changed"] and info["val_after"] is not None

    row2 = {"params": appmod._ensemble_params(session, None)}
    tiny_gain = {ridge: types.SimpleNamespace(base_score=1.0, best_score=0.99, best_params={"alpha": 3.0})}
    info2 = appmod._retune_ensemble(session, None, ctx, row2, tiny_gain, None)
    assert {m["key"]: m["used"] for m in info2["members"]}[ridge] == "base"
    assert "margin required" in next(m for m in info2["members"] if m["key"] == ridge)["reason"]
    assert "member_params" not in row2["params"] and not info2["changed"]


def test_ticking_the_ensemble_tunes_its_members_and_ships_their_configuration():
    from test_bundle import _run_refit

    c, fid, session, members = _ens_session()
    fit = c.get(f"/api/files/{fid}/fit/result").get_json()["result"]
    ens_row = next(r for r in fit["rows"] if r["model"] == "Ensemble")
    assert ens_row["tunable"] and ens_row["tunes_members"] == ["Linear/Ridge/Lasso::ridge"]

    job = c.post(f"/api/files/{fid}/tune/start", json={"tune": ["Ensemble::weighted"],
                                                      "carry": ["Ensemble::weighted"],
                                                      "method": "random", "timeout_s": 60}).get_json()["job_id"]
    while True:
        st = c.get(f"/api/files/{fid}/tune/status?job_id={job}").get_json()
        if st["status"] != "running":
            break
        time.sleep(0.5)
    assert st["status"] == "done", st
    rows = {r["model"]: r for r in st["result"]["rows"]}
    assert rows["Linear/Ridge/Lasso"]["tuned"] is not None, "the member was tuned via the Ensemble tick"
    et = rows["Ensemble"]["ensemble_tuning"]
    assert {m["key"] for m in et["members"]} == set(members)
    assert rows["Ensemble"]["base"]["test"]["mase"] is not None

    out = _run_refit(c, fid, session, ["Ensemble::weighted::base"])
    assert out["results"][0]["error"] is None
    fitted = session["refit_state"][""]["results"][0].fitted
    ridge_member = next(m for m in fitted["members"] if m["key"] == "Linear/Ridge/Lasso::ridge")
    expect = rows["Ensemble"]["base"]["params"].get("member_params", {}).get("Linear/Ridge/Lasso::ridge") or {}
    assert ridge_member["params"] == expect
