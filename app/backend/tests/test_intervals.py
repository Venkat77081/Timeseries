"""Layer L5: calibrated P10 / P50 / P90 from validation errors.

Unit tests pin the arithmetic (per-horizon quantiles, pooling, honest
cross-fold coverage); the end-to-end test drives a real run through step
30 (calibration), step 32 (test-window coverage) and steps 34-35 (the
bundle's p10/p50/p90 columns).
"""
import io
import subprocess
import sys
import time
import warnings
import zipfile
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from ingest.intervals import band, calibrate, coverage, offsets_from_errors, pinball


def _oof(h=7, folds=4, per_fold=30, scale=lambda k: 1.0 + k, skew=0.0, seed=0):
    rng = np.random.default_rng(seed)
    entry = {"fold": [], "horizon": [], "y_true": [], "y_pred": []}
    for f in range(1, folds + 1):
        for i in range(per_fold):
            k = i % h + 1
            e = rng.normal(0, scale(k)) + skew * rng.exponential(scale(k))
            entry["fold"].append(f); entry["horizon"].append(k)
            entry["y_true"].append(100 + e); entry["y_pred"].append(100.0)
    return entry


def test_bands_widen_with_the_horizon_when_the_errors_do():
    cal = calibrate(_oof(per_fold=70), 7)
    w = [hi - lo for lo, hi in zip(cal["offsets"]["by_horizon"]["0.1"], cal["offsets"]["by_horizon"]["0.9"])]
    assert w[-1] > 2 * w[0]


def test_lopsided_errors_give_a_lopsided_band():
    """Purely exponential errors: the upper half-band (q90 - q50) is
    ln(5)/(ln 2 - ln(10/9)) ~ 2.76x the lower one in theory."""
    rng = np.random.default_rng(1)
    n = 7 * 4 * 70
    entry = {"fold": [i // (7 * 70) + 1 for i in range(n)], "horizon": [i % 7 + 1 for i in range(n)],
             "y_true": list(100 + rng.exponential(1.0, n)), "y_pred": [100.0] * n}
    by = calibrate(entry, 7)["offsets"]["by_horizon"]
    up = np.mean(by["0.9"]) - np.mean(by["0.5"])
    down = np.mean(by["0.5"]) - np.mean(by["0.1"])
    assert up > 2 * down


def test_cross_fold_coverage_is_near_the_target():
    cal = calibrate(_oof(per_fold=140), 7)
    assert abs(cal["coverage_80"] - 0.80) < 0.06
    assert abs(cal["coverage_95"] - 0.95) < 0.04


def test_a_thin_horizon_borrows_the_pooled_distribution_and_says_so():
    entry = _oof(per_fold=30)
    keep = [i for i, k in enumerate(entry["horizon"]) if k != 7 or i < 3]
    thin = {k: [v[i] for i in keep] for k, v in entry.items()}
    off = offsets_from_errors(np.array(thin["horizon"]), np.array(thin["y_true"]) - np.array(thin["y_pred"]), 7)
    assert off["pooled"][-1] is True and off["pooled"][0] is False


def test_too_little_evidence_gives_no_calibration_rather_than_a_guess():
    assert calibrate({"fold": [1, 1], "horizon": [1, 2], "y_true": [1.0, 2.0], "y_pred": [1.0, 2.0]}, 2) is None


def test_quantiles_never_cross():
    cal = calibrate(_oof(per_fold=12), 7)
    by = cal["offsets"]["by_horizon"]
    for k in range(7):
        assert by["0.025"][k] <= by["0.1"][k] <= by["0.5"][k] <= by["0.9"][k] <= by["0.975"][k]


def test_band_past_the_validated_horizon_reuses_the_last_offsets():
    off = offsets_from_errors(np.array([1, 2] * 10), np.arange(20, dtype=float), 2)
    np.testing.assert_allclose(band([0, 0, 0], off, 0.9, [1, 2, 3])[2], band([0], off, 0.9, [2])[0])


def test_coverage_and_pinball_basics():
    assert coverage([1, 2, 3], [0, 0, 0], [2, 2, 2]) == 2 / 3
    assert pinball([10.0], [8.0], 0.9) == 0.9 * 2


# ---------------------------------------------------------------- end to end
def test_l5_runs_through_steps_30_32_and_ships_in_the_bundle(tmp_path):
    from test_bundle import _built_session, _run_refit, _unpack_and_run
    import app as appmod

    c, fid, session = _built_session()
    assert c.post(f"/api/files/{fid}/layers", json={"layers": {"intervals": {"enabled": True}}}).status_code == 200
    c.post(f"/api/files/{fid}/eligibility/select", json={"series": "", "selected": ["ETS::seasonal"]})

    def run(path, body, status):
        job = c.post(f"/api/files/{fid}/{path}", json=body).get_json()["job_id"]
        t0 = time.time()
        while time.time() - t0 < 900:
            st = c.get(f"/api/files/{fid}/{status}?job_id={job}").get_json()
            if st["status"] in ("done", "error"):
                assert st["status"] == "done", st
                return st["result"]
            time.sleep(0.25)
        raise AssertionError("timed out")

    fit = run("fit/start", {}, "fit/status")
    ets = next(r for r in fit["rows"] if r["model"] == "ETS")
    cal = ets["calibrated"]
    assert cal and cal["coverage_80"] is not None and 0.5 < cal["coverage_80"] <= 1.0
    assert len(cal["offsets"]["by_horizon"]["0.1"]) == fit["horizon"]

    tune = run("tune/start", {"tune": [], "carry": ["ETS::seasonal"]}, "tune/status")
    row = next(r for r in tune["rows"] if r["model"] == "ETS")
    assert row["base"]["test"]["calibrated"]["coverage_80"] is not None

    key = "ETS::seasonal::base"
    out = _run_refit(c, fid, session, [key])
    assert out["results"][0]["error"] is None
    blob = c.get(f"/api/files/{fid}/bundle?key={key}").data
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        assert "pipeline/intervals.py" in zf.namelist()
    root, proc = _unpack_and_run(blob, tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "self_check=ok" in proc.stdout
    produced = pd.read_csv(root / "out.csv")
    assert {"p10", "p50", "p90"} <= set(produced.columns)
    assert (produced["p10"] <= produced["p50"]).all() and (produced["p50"] <= produced["p90"]).all()
    # P10..P90 is an 80% band: on a noisy series it must have real width.
    assert (produced["p90"] - produced["p10"]).min() > 0
