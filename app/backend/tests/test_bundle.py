"""Steps 34-35: the refit on full history, and the bundle that ships it.

The test that matters here is not "does a zip come out" -- it is whether
the zip, unpacked in an empty directory and run by a fresh interpreter,
reproduces the forecast the app computed. Everything else in these two
steps is machinery in service of that one property, and it is the only
check that catches a transformer serialised at the wrong granularity, a
statistic quietly refitted at inference time, or a pickle that only loads
inside the process that wrote it.
"""
import io
import json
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
import pytest

import app as appmod
from ingest.refit import extend_for_forecast, future_dates


# --------------------------------------------------------------- fixtures
def _series_csv(n=420, m=7, seed=3, intermittent=False, multiplicative=False):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(START, periods=n, freq="D")
    t = np.arange(n)
    if intermittent:
        values = np.where(rng.random(n) < 0.3, rng.integers(1, 9, n), 0).astype(float)
    elif multiplicative:
        # Variance that grows with the level: step 17 fits a transform for
        # this, and the bundle then has to undo it -- forward transform,
        # naive inverse and the retransformation bias correction all have
        # to agree with what the app did.
        level = 40 * np.exp(0.006 * t) * (1 + 0.3 * np.sin(2 * np.pi * t / m))
        values = level * np.exp(rng.normal(0, 0.18, n))
    else:
        values = 200 + 0.2 * t + 25 * np.sin(2 * np.pi * t / m) + rng.normal(0, 6, n)
    promo = (rng.random(n) < 0.2).astype(int)
    return pd.DataFrame({"order_date": dates, "units": np.round(values, 3),
                         "is_promo": promo}).to_csv(index=False)


# The split floor is max(60, 8m) for the test window and each fold, so a
# usable session needs 60 + 4x60 + 60 periods before it will build at all.
ROWS = 420
START = "2022-01-03"


def _built_session(h=4, m=7, n=ROWS, intermittent=False, multiplicative=False):
    """A session carried through the real endpoints up to the split."""
    c = appmod.app.test_client()
    csv = _series_csv(n=n, m=m, intermittent=intermittent, multiplicative=multiplicative).encode()
    fid = c.post("/api/files", data={"file": (io.BytesIO(csv), "s.csv")},
                 content_type="multipart/form-data").get_json()["file_id"]
    c.post(f"/api/files/{fid}/parse")
    c.post(f"/api/files/{fid}/gate", json={"seasonal_period": m})
    c.post(f"/api/files/{fid}/confirm", json={"date_column": "order_date", "target_column": "units",
                                              "group_keys": [], "regressors": ["is_promo"]})
    c.post(f"/api/files/{fid}/clean/apply", json={})
    c.post(f"/api/files/{fid}/split", json={"horizon_count": h, "horizon_unit": "period",
                                            "seasonal_period": m})
    return c, fid, appmod.SESSIONS[fid]


def _seed_step32(session, rows):
    """Stand in for a full tune run.

    Step 34 reads the step 32 table for the hyperparameters and the test
    figures, and re-deriving them would mean re-running the search -- which
    is exactly what step 34 must not do. Seeding the table directly tests
    the refit against a known input instead of against a 20-minute search.
    """
    session["tune_results"] = {"": {
        "series_key": "",
        "rows": [{
            "model": model, "variant": variant, "family": "classical",
            "base": {"status": "recommended", "recommended": True, "val_mase": 0.81,
                     "test": {"mase": 0.87, "mae": 4.2, "rmse": 5.5, "coverage_95": 0.94},
                     "not_eligible": False},
            "tuned": None,
        } for model, variant in rows],
    }}


def _run_refit(c, fid, session, picks, budget=900):
    job = c.post(f"/api/files/{fid}/refit/start", json={"picks": picks}).get_json()["job_id"]
    t0 = time.time()
    while time.time() - t0 < budget:
        st = c.get(f"/api/files/{fid}/refit/status?job_id={job}").get_json()
        if st["status"] in ("done", "error"):
            assert st["status"] == "done", st
            return st["result"]
        time.sleep(0.25)
    raise AssertionError("refit timed out")


# --------------------------------------------------- future date projection
def test_future_dates_follow_the_cadence_and_never_include_the_last_observation():
    dates = pd.Series(pd.date_range("2024-01-01", periods=10, freq="D"))
    out = future_dates(dates, 3, "daily")
    assert list(out) == list(pd.to_datetime(["2024-01-11", "2024-01-12", "2024-01-13"]))
    assert (out > dates.iloc[-1]).all()


def test_future_dates_fall_back_to_the_observed_spacing():
    # An irregular grid no pandas alias describes: the median step is the
    # only defensible answer, and refusing to name the next date would make
    # an otherwise complete run unusable.
    dates = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-04", "2024-01-07", "2024-01-10"]))
    out = future_dates(dates, 2, "unknown")
    assert list(out) == list(pd.to_datetime(["2024-01-13", "2024-01-16"]))


def test_extending_the_frame_leaves_the_future_target_unknown():
    dates = pd.Series(pd.date_range("2024-01-01", periods=6, freq="D"))
    y = pd.Series([1.0, 2, 3, 4, 5, 6])
    reg = pd.DataFrame({"is_promo": [0, 1, 0, 0, 1, 0]})
    d2, y2, r2 = extend_for_forecast(dates, y, reg, 3, "daily")
    assert len(d2) == len(y2) == len(r2) == 9
    assert y2.iloc[6:].isna().all(), "the future target is what is being predicted, not an input"
    assert r2["is_promo"].iloc[6:].isna().all()


def test_a_supplied_known_ahead_value_survives_into_the_future_rows():
    dates = pd.Series(pd.date_range("2024-01-01", periods=4, freq="D"))
    d2, _y2, r2 = extend_for_forecast(
        dates, pd.Series([1.0, 2, 3, 4]), pd.DataFrame({"is_promo": [0, 0, 1, 0]}),
        2, "daily", known_ahead={"is_promo": [1, 1]},
    )
    assert list(r2["is_promo"].iloc[4:]) == [1, 1]


# ------------------------------------------------------- the refit itself
def test_the_refit_trains_on_the_test_window_too():
    c, fid, session = _built_session()
    _seed_step32(session, [("ARIMA", "standard")])
    out = _run_refit(c, fid, session, ["ARIMA::standard::base"])
    r = out["results"][0]
    assert r["error"] is None, r["error"]
    # Every row, not just the pre-test region: holding the test window out
    # bought a score, and that score has already been taken.
    last = pd.Timestamp(START) + pd.Timedelta(days=ROWS - 1)
    assert r["n_rows"] == out["n_rows"] == ROWS
    assert r["history_end"] == str(last.date())
    assert r["origin_date"] == r["history_end"]


def test_the_forecast_starts_after_the_last_observation():
    c, fid, session = _built_session(h=4)
    _seed_step32(session, [("ARIMA", "standard")])
    out = _run_refit(c, fid, session, ["ARIMA::standard::base"])
    rows = out["results"][0]["forecast"]
    expected = [str((pd.Timestamp(START) + pd.Timedelta(days=ROWS - 1 + i)).date()) for i in range(1, 5)]
    assert [row["date"] for row in rows] == expected
    assert all(row["mean"] is not None for row in rows)
    assert all(row["lower"] <= row["mean"] <= row["upper"] for row in rows)


def test_nothing_is_re_searched_at_refit():
    # The tuned hyperparameters must arrive verbatim from the step 32 row.
    c, fid, session = _built_session()
    session["tune_results"] = {"": {"series_key": "", "rows": [{
        "model": "Prophet", "variant": "trend, weekly", "family": "classical",
        "base": {"status": "superseded", "recommended": False, "val_mase": 0.9,
                 "test": {"mase": 0.95}, "not_eligible": False},
        "tuned": {"status": "promoted", "recommended": True, "val_mase": 0.7,
                  "test": {"mase": 0.8}, "not_eligible": False,
                  "best_params": {"changepoint_prior_scale": 0.5, "seasonality_mode": "additive"}},
    }]}}
    picks = appmod._resolve_picks(session, None, ["Prophet::trend, weekly::tuned"])
    assert picks[0]["params"] == {"changepoint_prior_scale": 0.5, "seasonality_mode": "additive"}


def test_a_configuration_that_lost_to_the_benchmark_is_never_refitted():
    # The step 32 hard floor still holds at 34: a force-enable at step 33
    # only ever covered "rejected" (tuning didn't help), never "not eligible".
    c, fid, session = _built_session()
    session["tune_results"] = {"": {"series_key": "", "rows": [{
        "model": "ETS", "variant": "seasonal", "family": "classical",
        "base": {"status": "not eligible", "recommended": False, "val_mase": 2.0,
                 "test": {"mase": 1.4}, "not_eligible": True},
        "tuned": None,
    }]}}
    assert appmod._resolve_picks(session, None, ["ETS::seasonal::base"]) == []


def test_one_model_failing_does_not_sink_the_others():
    c, fid, session = _built_session()
    _seed_step32(session, [("ARIMA", "standard"), ("NotAModel", "x")])
    out = _run_refit(c, fid, session, ["ARIMA::standard::base", "NotAModel::x::base"])
    by_model = {r["model"]: r for r in out["results"]}
    assert by_model["ARIMA"]["error"] is None
    assert by_model["NotAModel"]["error"] is not None
    assert out["n_failed"] == 1


# ------------------------------------------------------------- the bundle
def _bundle_bytes(c, fid, key):
    resp = c.get(f"/api/files/{fid}/bundle?key={key}")
    assert resp.status_code == 200, resp.get_json()
    return resp.data


def _unpack_and_run(blob, tmp_path, extra_args=()):
    """Unzip into an empty directory and run the bundle with a fresh
    interpreter -- no import of this project, no shared state."""
    root = tmp_path / "bundle"
    root.mkdir()
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        zf.extractall(root)
    proc = subprocess.run(
        [sys.executable, "inference.py", "--data", "data/training_history.csv",
         "--mode", "frozen", "--out", "out.csv", *extra_args],
        cwd=root, capture_output=True, text=True, timeout=900,
    )
    return root, proc


@pytest.mark.parametrize("model,variant", [
    ("Seasonal Naive", "benchmark"),
    ("ETS", "seasonal"),
    ("ARIMA", "standard"),
    ("SARIMA", "seasonal"),
    ("Linear/Ridge/Lasso", "ols"),
    ("XGBoost", "standard"),
    ("XGBoost", "hybrid"),
])
def test_the_bundle_reproduces_its_own_forecast_in_a_clean_directory(model, variant, tmp_path):
    c, fid, session = _built_session()
    _seed_step32(session, [(model, variant)])
    key = f"{model}::{variant}::base"
    out = _run_refit(c, fid, session, [key])
    assert out["results"][0]["error"] is None, out["results"][0]["error"]

    root, proc = _unpack_and_run(_bundle_bytes(c, fid, key), tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "self_check=ok" in proc.stdout, proc.stdout + proc.stderr

    produced = pd.read_csv(root / "out.csv")
    reference = pd.read_csv(root / "tests/reference_forecast.csv")
    assert len(produced) == len(reference)
    np.testing.assert_allclose(produced["forecast"], reference["forecast"], rtol=1e-6, atol=1e-6)
    # The dates have to line up too: a forecast off by one period is still
    # numerically identical and completely wrong.
    assert list(produced["date"]) == list(reference["date"])


def test_the_recursive_strategy_reproduces_its_forecast_too(tmp_path):
    # A different replay path entirely: one estimator stepped forward over
    # its own predictions, with a single frozen transformer rather than one
    # per horizon step.
    c, fid, session = _built_session()
    c.post(f"/api/files/{fid}/features/config", json={"forecast_strategy": "recursive"})
    _seed_step32(session, [("RandomForest", "hybrid")])
    key = "RandomForest::hybrid::base"
    out = _run_refit(c, fid, session, [key])
    assert out["results"][0]["error"] is None, out["results"][0]["error"]

    blob = _bundle_bytes(c, fid, key)
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        prep = json.loads(zf.read("artifacts/preprocessing.json"))
    assert prep["transformer"]["strategy"] == "recursive"
    assert prep["transformer"]["by_step"] is None
    assert prep["transformer"]["selected_features"]
    # Layer L1: the trend the tree's residual was measured against ships
    # with the bundle, and inference.py adds it back.
    assert prep["detrending"]["type"] == "hybrid"
    assert len(prep["detrending"]["coef"]) >= 2
    assert "residual_from_trend" not in prep["transformer"]["selected_features"]

    root, proc = _unpack_and_run(blob, tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "self_check=ok" in proc.stdout, proc.stdout + proc.stderr


def test_prophet_is_serialised_with_its_own_format_not_a_pickle(tmp_path):
    # Prophet does not pickle reliably across versions (spec 35.7).
    c, fid, session = _built_session()
    _seed_step32(session, [("Prophet", "trend, weekly")])
    key = "Prophet::trend, weekly::base"
    out = _run_refit(c, fid, session, [key])
    assert out["results"][0]["error"] is None, out["results"][0]["error"]
    blob = _bundle_bytes(c, fid, key)
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        names = set(zf.namelist())
        manifest = json.loads(zf.read("manifest.json"))
    assert "artifacts/model.json" in names and "artifacts/model.pkl" not in names
    assert manifest["artifact_kind"] == "prophet"

    root, proc = _unpack_and_run(blob, tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "self_check=ok" in proc.stdout, proc.stdout + proc.stderr


def test_an_intermittent_model_bundles_as_parameters_with_no_pickle(tmp_path):
    c, fid, session = _built_session(intermittent=True)
    _seed_step32(session, [("Croston/SBA", "sba")])
    key = "Croston/SBA::sba::base"
    out = _run_refit(c, fid, session, [key])
    assert out["results"][0]["error"] is None, out["results"][0]["error"]
    blob = _bundle_bytes(c, fid, key)
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        names = set(zf.namelist())
        manifest = json.loads(zf.read("manifest.json"))
    # Croston is alpha, a smoothed size and a smoothed interval. A pickle
    # of that is version risk bought for nothing (spec 35.7).
    assert "artifacts/model_params.json" in names
    assert "artifacts/model.pkl" not in names
    assert manifest["artifact_kind"] == "params"
    assert "statsmodels" not in manifest["environment"]

    root, proc = _unpack_and_run(blob, tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "self_check=ok" in proc.stdout, proc.stdout


def test_the_bundle_carries_no_object_from_this_project(tmp_path):
    # A pickle of one of our own dataclasses records `ingest.modeling....`
    # as its import path, so the bundle would load only inside the app that
    # built it. Everything we fitted travels as numbers instead.
    c, fid, session = _built_session()
    _seed_step32(session, [("Linear/Ridge/Lasso", "ols")])
    key = "Linear/Ridge/Lasso::ols::base"
    _run_refit(c, fid, session, [key])
    with zipfile.ZipFile(io.BytesIO(_bundle_bytes(c, fid, key))) as zf:
        raw = zf.read("artifacts/model.pkl")
    assert b"ingest.modeling" not in raw
    assert b"FoldTransformers" not in raw
    assert b"FeatureImputer" not in raw


def test_every_fitted_statistic_is_readable_in_preprocessing_json():
    c, fid, session = _built_session()
    _seed_step32(session, [("Linear/Ridge/Lasso", "ols")])
    key = "Linear/Ridge/Lasso::ols::base"
    _run_refit(c, fid, session, [key])
    with zipfile.ZipFile(io.BytesIO(_bundle_bytes(c, fid, key))) as zf:
        prep = json.loads(zf.read("artifacts/preprocessing.json"))
    assert prep["schema"]["date_column"] == "order_date"
    assert prep["schema"]["target_column"] == "units"
    assert prep["schema"]["aggregation"]  # step 7's duplicate rule travels
    assert prep["min_history_rows"] > prep["seasonal_period"]
    # The direct strategy has one transformer PER HORIZON STEP. Shipping
    # step 1's for all of them was correct at h=1 and an order of magnitude
    # out by h=2.
    tr = prep["transformer"]
    assert tr["strategy"] == "direct"
    assert set(tr["by_step"]) == {str(i) for i in range(1, prep["horizon"] + 1)}
    for block in tr["by_step"].values():
        assert block["selected_features"]
        assert block["feature_scaler"], "the linear family is scaled; the scaler has to travel"


def test_the_manifest_states_the_deployed_model_has_no_score_of_its_own():
    c, fid, session = _built_session()
    _seed_step32(session, [("ARIMA", "standard")])
    key = "ARIMA::standard::base"
    _run_refit(c, fid, session, [key])
    with zipfile.ZipFile(io.BytesIO(_bundle_bytes(c, fid, key))) as zf:
        manifest = json.loads(zf.read("manifest.json"))
        readme = zf.read("README.md").decode()
    assert manifest["test"]["mase"] == 0.87
    assert "not to the model in this bundle" in manifest["test"]["note"]
    assert "has never been scored" in readme
    assert manifest["training"]["rows"] == ROWS


def test_every_shipped_file_is_checksummed():
    c, fid, session = _built_session()
    _seed_step32(session, [("ARIMA", "standard")])
    key = "ARIMA::standard::base"
    _run_refit(c, fid, session, [key])
    with zipfile.ZipFile(io.BytesIO(_bundle_bytes(c, fid, key))) as zf:
        names = set(zf.namelist())
        manifest = json.loads(zf.read("manifest.json"))
    covered = set(manifest["artifact_sha256"])
    # manifest.json and README.md are written after the checksums (they
    # contain them), so they are the only two exempt.
    assert names - covered == {"manifest.json", "README.md"}


def test_a_tampered_artifact_fails_loudly(tmp_path):
    c, fid, session = _built_session()
    _seed_step32(session, [("ARIMA", "standard")])
    key = "ARIMA::standard::base"
    _run_refit(c, fid, session, [key])
    root = tmp_path / "bundle"
    root.mkdir()
    with zipfile.ZipFile(io.BytesIO(_bundle_bytes(c, fid, key))) as zf:
        zf.extractall(root)
    prep = json.loads((root / "artifacts/preprocessing.json").read_text())
    prep["seasonal_period"] = 999
    (root / "artifacts/preprocessing.json").write_text(json.dumps(prep))
    proc = subprocess.run([sys.executable, "inference.py", "--data", "data/training_history.csv"],
                          cwd=root, capture_output=True, text=True, timeout=300)
    assert proc.returncode != 0
    assert "checksum mismatch" in proc.stderr


def test_too_little_history_is_refused_rather_than_filled_in(tmp_path):
    c, fid, session = _built_session()
    _seed_step32(session, [("Linear/Ridge/Lasso", "ols")])
    key = "Linear/Ridge/Lasso::ols::base"
    _run_refit(c, fid, session, [key])
    root = tmp_path / "bundle"
    root.mkdir()
    with zipfile.ZipFile(io.BytesIO(_bundle_bytes(c, fid, key))) as zf:
        zf.extractall(root)
    proc = subprocess.run([sys.executable, "inference.py", "--data", "sample_input.csv"],
                          cwd=root, capture_output=True, text=True, timeout=300)
    assert proc.returncode != 0
    assert "not enough history" in proc.stderr


def test_the_wrong_cadence_is_refused(tmp_path):
    c, fid, session = _built_session()
    _seed_step32(session, [("ARIMA", "standard")])
    key = "ARIMA::standard::base"
    _run_refit(c, fid, session, [key])
    root = tmp_path / "bundle"
    root.mkdir()
    with zipfile.ZipFile(io.BytesIO(_bundle_bytes(c, fid, key))) as zf:
        zf.extractall(root)
    hist = pd.read_csv(root / "data/training_history.csv")
    hist["order_date"] = pd.date_range("2022-01-01", periods=len(hist), freq="MS")
    hist.to_csv(root / "monthly.csv", index=False)
    proc = subprocess.run([sys.executable, "inference.py", "--data", "monthly.csv"],
                          cwd=root, capture_output=True, text=True, timeout=300)
    assert proc.returncode != 0
    assert "cadence mismatch" in proc.stderr


def test_selecting_several_models_yields_one_zip_each_plus_a_comparison():
    c, fid, session = _built_session()
    _seed_step32(session, [("ARIMA", "standard"), ("Seasonal Naive", "benchmark")])
    keys = ["ARIMA::standard::base", "Seasonal Naive::benchmark::base"]
    _run_refit(c, fid, session, keys)
    resp = c.get(f"/api/files/{fid}/bundles")
    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.data)) as zf:
        names = zf.namelist()
        comparison = [n for n in names if n.endswith("comparison.csv")]
        inner = [n for n in names if n.endswith(".zip")]
        assert len(inner) == 2, names
        assert comparison, names
        rows = pd.read_csv(io.BytesIO(zf.read(comparison[0])))
    assert set(rows["model"]) == {"ARIMA", "Seasonal Naive"}
    assert "test_mase" in rows.columns
    # Each inner zip must be independently runnable, which means its own
    # pinned requirements -- two models can need incompatible versions.
    with zipfile.ZipFile(io.BytesIO(resp.data)) as outer:
        for name in inner:
            with zipfile.ZipFile(io.BytesIO(outer.read(name))) as one:
                assert "requirements.txt" in one.namelist()
                assert "inference.py" in one.namelist()


# ------------------------------------------- "no model helped" is not a dead end
def test_the_benchmark_is_offered_when_nothing_beat_it(tmp_path):
    # Step 32's last rule. The screen already said "the benchmark is what
    # to use"; without this it said that and then handed over nothing.
    c, fid, session = _built_session()
    session["tune_results"] = {"": {
        "series_key": "", "rows": [{
            "model": "ETS", "variant": "seasonal", "family": "classical",
            "base": {"status": "not eligible", "recommended": False, "val_mase": 2.0,
                     "test": {"mase": 1.4}, "not_eligible": True},
            "tuned": None,
        }],
        "no_model_helped": True,
        "benchmark_test": {"mase": 1.0, "raw_mase": 2.9, "mae": 9.1, "coverage_95": 0.95},
    }}
    picks = appmod._resolve_picks(session, None, ["Seasonal Naive::benchmark::base"])
    assert len(picks) == 1 and picks[0]["model"] == "Seasonal Naive"

    key = "Seasonal Naive::benchmark::base"
    out = _run_refit(c, fid, session, [key])
    assert out["results"][0]["error"] is None, out["results"][0]["error"]
    root, proc = _unpack_and_run(_bundle_bytes(c, fid, key), tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "self_check=ok" in proc.stdout, proc.stdout


def test_the_benchmark_is_pre_ticked_when_nothing_else_is_selectable():
    rows = [{"model": "ETS", "variant": "seasonal",
             "base": {"status": "not eligible", "test": {"mase": 1.4}}, "tuned": None}]
    assert appmod._default_download_pick(rows) == ["Seasonal Naive::benchmark::base"]


def test_the_benchmark_is_not_offered_when_a_model_did_help():
    # It is a fallback, not a candidate: MASE is defined against it.
    c, fid, session = _built_session()
    _seed_step32(session, [("ARIMA", "standard")])
    assert appmod._resolve_picks(session, None, ["Seasonal Naive::benchmark::base"]) == []


# ------------------------------------------ the step 17 transform survives export
@pytest.mark.parametrize("model,variant", [
    ("ARIMA", "standard"),
    ("Linear/Ridge/Lasso", "ols"),
])
def test_a_transformed_model_is_inverted_the_same_way_outside_the_app(model, variant, tmp_path):
    # The one path a synthetic homoscedastic series never exercises. A
    # reimplemented inverse here was wrong by a shift term and by an
    # `expm1` where an `exp` belonged -- both invisible until the transform
    # actually fires, and both producing a forecast that reads as a
    # modelling problem rather than a bug.
    c, fid, session = _built_session(multiplicative=True)
    c.post(f"/api/files/{fid}/features/config", json={"transform_mode": "on"})
    _seed_step32(session, [(model, variant)])
    key = f"{model}::{variant}::base"
    out = _run_refit(c, fid, session, [key])
    assert out["results"][0]["error"] is None, out["results"][0]["error"]

    blob = _bundle_bytes(c, fid, key)
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        prep = json.loads(zf.read("artifacts/preprocessing.json"))
    assert prep["transform"]["kind"] in ("log1p", "boxcox"), prep["transform"]
    # Per step, not collapsed to a mean: sigma2 comes from the model's own
    # interval, which widens with the horizon.
    assert isinstance(prep["transform"]["sigma2"], list)
    assert len(prep["transform"]["sigma2"]) == prep["horizon"]

    root, proc = _unpack_and_run(blob, tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "self_check=ok" in proc.stdout, proc.stdout + proc.stderr
    produced = pd.read_csv(root / "out.csv")
    reference = pd.read_csv(root / "tests/reference_forecast.csv")
    np.testing.assert_allclose(produced["forecast"], reference["forecast"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(produced["lower"], reference["lower"], rtol=1e-6, atol=1e-6)
    # And the forecast must be back in the target's own units, not in log
    # space -- a bundle that skipped the inverse entirely would still
    # reproduce a reference that skipped it too.
    assert produced["forecast"].min() > 10, produced["forecast"].tolist()


def _unpack(blob, tmp_path):
    root = tmp_path / "bundle"
    root.mkdir()
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        zf.extractall(root)
    return root


def test_the_direct_strategy_refuses_a_horizon_it_has_no_model_for(tmp_path):
    # Direct means one model PER horizon step. Step h+1 is not "less
    # accurate" here, it is unanswerable -- and the first version of this
    # silently ran off the end of the list with an IndexError.
    c, fid, session = _built_session(h=4)
    _seed_step32(session, [("Linear/Ridge/Lasso", "ols")])
    key = "Linear/Ridge/Lasso::ols::base"
    _run_refit(c, fid, session, [key])
    root = _unpack(_bundle_bytes(c, fid, key), tmp_path)
    proc = subprocess.run(
        [sys.executable, "inference.py", "--data", "data/training_history.csv",
         "--horizon", "6", "--mode", "frozen", "--out", "long.csv"],
        cwd=root, capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode != 0
    assert "one model per horizon step" in proc.stderr
    assert "--horizon 4" in proc.stderr


def test_a_recursive_model_can_be_stepped_past_the_validated_horizon(tmp_path):
    # One model stepped forward, so a longer horizon is mechanically fine.
    # It is still unverified accuracy, and the run says so.
    c, fid, session = _built_session(h=4)
    c.post(f"/api/files/{fid}/features/config", json={"forecast_strategy": "recursive"})
    _seed_step32(session, [("RandomForest", "hybrid")])
    key = "RandomForest::hybrid::base"
    _run_refit(c, fid, session, [key])
    root = _unpack(_bundle_bytes(c, fid, key), tmp_path)
    proc = subprocess.run(
        [sys.executable, "inference.py", "--data", "data/training_history.csv",
         "--horizon", "6", "--mode", "frozen", "--out", "long.csv"],
        cwd=root, capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, proc.stderr
    assert "exceeds the validated horizon" in proc.stderr
    out = pd.read_csv(root / "long.csv")
    assert len(out) == 6 and out["forecast"].notna().all()
    ref = pd.read_csv(root / "tests/reference_forecast.csv")
    np.testing.assert_allclose(out["forecast"][:4], ref["forecast"], rtol=1e-6, atol=1e-6)


def test_a_gap_in_the_supplied_file_holds_its_slot_open(tmp_path):
    # Step 8 reindexes onto the full calendar grid. Without that here, a
    # dropped row DELETES the period rather than holding it open, and every
    # lag and seasonal phase after the gap shifts by one -- a forecast that
    # comes out looking fine and is a day out of phase.
    c, fid, session = _built_session()
    _seed_step32(session, [("Seasonal Naive", "benchmark")])
    key = "Seasonal Naive::benchmark::base"
    _run_refit(c, fid, session, [key])
    root = _unpack(_bundle_bytes(c, fid, key), tmp_path)

    hist = pd.read_csv(root / "data/training_history.csv")
    # Drop a row from the middle. Its slot must be restored as a missing
    # value, so the rows after it keep their positions.
    gapped = hist.drop(index=200).reset_index(drop=True)
    gapped.to_csv(root / "gapped.csv", index=False)
    proc = subprocess.run(
        [sys.executable, "inference.py", "--data", "gapped.csv", "--mode", "frozen", "--out", "g.csv"],
        cwd=root, capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, proc.stderr
    got = pd.read_csv(root / "g.csv")
    ref = pd.read_csv(root / "tests/reference_forecast.csv")
    assert list(got["date"]) == list(ref["date"])
    np.testing.assert_allclose(got["forecast"], ref["forecast"], rtol=1e-6, atol=1e-6)


# ------------------------------------- supplying the forecast periods' inputs
def _known_ahead_session(h=3, m=7, n=ROWS):
    """A session whose regressor is classified known-ahead, so the bundle
    genuinely requires values for the forecast periods."""
    import io
    import app as appmod

    rng = np.random.default_rng(3)
    dates = pd.date_range(START, periods=n, freq="D")
    t = np.arange(n)
    promo = (rng.random(n) < 0.2).astype(int)
    vals = 200 + 0.2 * t + 25 * np.sin(2 * np.pi * t / m) + 30 * promo + rng.normal(0, 6, n)
    csv = pd.DataFrame({"order_date": dates, "units": np.round(vals, 3),
                        "promo_flag": promo}).to_csv(index=False).encode()
    c = appmod.app.test_client()
    fid = c.post("/api/files", data={"file": (io.BytesIO(csv), "s.csv")},
                 content_type="multipart/form-data").get_json()["file_id"]
    c.post(f"/api/files/{fid}/parse")
    c.post(f"/api/files/{fid}/gate", json={"seasonal_period": m})
    c.post(f"/api/files/{fid}/confirm", json={"date_column": "order_date", "target_column": "units",
                                              "group_keys": [], "regressors": ["promo_flag"]})
    c.post(f"/api/files/{fid}/clean/apply", json={})
    c.post(f"/api/files/{fid}/split", json={"horizon_count": h, "horizon_unit": "period",
                                            "seasonal_period": m})
    return c, fid, appmod.SESSIONS[fid]


def _run(root, data, out):
    return subprocess.run([sys.executable, "inference.py", "--data", data, "--out", out],
                          cwd=root, capture_output=True, text=True, timeout=600)


def test_trailing_blank_target_rows_are_forecast_periods_not_history(tmp_path):
    # The natural way to supply known-ahead values is a row per forecast
    # date with the target left blank. Treating those as history moved the
    # origin forward by three days, so the forecast silently covered dates
    # the caller never asked about -- and looked perfectly plausible.
    c, fid, session = _known_ahead_session()
    _seed_step32(session, [("Linear/Ridge/Lasso", "ols")])
    key = "Linear/Ridge/Lasso::ols::base"
    _run_refit(c, fid, session, [key])
    root = _unpack(_bundle_bytes(c, fid, key), tmp_path)

    hist = pd.read_csv(root / "data/training_history.csv")
    last = pd.Timestamp(hist["order_date"].iloc[-1])
    future = pd.DataFrame({
        "order_date": [str((last + pd.Timedelta(days=i)).date()) for i in (1, 2, 3)],
        "units": [None, None, None], "promo_flag": [False] * 3,
    })
    pd.concat([hist, future], ignore_index=True).to_csv(root / "with_future.csv", index=False)

    base = _run(root, "data/training_history.csv", "a.csv")
    withf = _run(root, "with_future.csv", "b.csv")
    assert base.returncode == 0 and withf.returncode == 0, base.stderr + withf.stderr
    assert "future_rows_supplied=3" in withf.stdout, withf.stdout
    # Same origin, same forecast dates: the blank rows did not become history.
    assert f"origin={last.date()}" in withf.stdout, withf.stdout
    assert list(pd.read_csv(root / "a.csv")["date"]) == list(pd.read_csv(root / "b.csv")["date"])


def test_a_supplied_known_ahead_value_actually_changes_the_forecast(tmp_path):
    # The README promises the regressor is "required for every forecast
    # period". It was validated for presence and then never read -- the
    # future rows were always imputed, so the promised lever did nothing.
    c, fid, session = _known_ahead_session()
    _seed_step32(session, [("Linear/Ridge/Lasso", "ols")])
    key = "Linear/Ridge/Lasso::ols::base"
    _run_refit(c, fid, session, [key])
    root = _unpack(_bundle_bytes(c, fid, key), tmp_path)

    hist = pd.read_csv(root / "data/training_history.csv")
    last = pd.Timestamp(hist["order_date"].iloc[-1])
    dates = [str((last + pd.Timedelta(days=i)).date()) for i in (1, 2, 3)]
    for flag in (False, True):
        fut = pd.DataFrame({"order_date": dates, "units": [None] * 3, "promo_flag": [flag] * 3})
        pd.concat([hist, fut], ignore_index=True).to_csv(root / f"f_{flag}.csv", index=False)
        assert _run(root, f"f_{flag}.csv", f"o_{flag}.csv").returncode == 0

    off = pd.read_csv(root / "o_False.csv")["forecast"].to_numpy()
    on = pd.read_csv(root / "o_True.csv")["forecast"].to_numpy()
    # The series was built with a +30 promo effect; the model should
    # recover most of it rather than ignoring the column.
    assert (on > off).all(), f"promo made no difference: {off} vs {on}"
    assert 15 < float(np.mean(on - off)) < 45, float(np.mean(on - off))


def test_an_unobserved_period_is_not_aggregated_into_a_zero(tmp_path):
    # `groupby.sum()` turns an all-missing group into 0.0, and inference
    # used to group unconditionally -- so every blank row came back as a
    # real observation of zero. Training only aggregates when timestamps
    # are actually duplicated.
    c, fid, session = _known_ahead_session()
    _seed_step32(session, [("Linear/Ridge/Lasso", "ols")])
    key = "Linear/Ridge/Lasso::ols::base"
    _run_refit(c, fid, session, [key])
    root = _unpack(_bundle_bytes(c, fid, key), tmp_path)
    sys.path.insert(0, str(root))
    try:
        for mod in [m for m in list(sys.modules) if m == "pipeline" or m.startswith("pipeline.")]:
            del sys.modules[mod]
        import importlib.util
        spec = importlib.util.spec_from_file_location("bundle_inf", root / "inference.py")
        inf = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(inf)
        prep = json.loads((root / "artifacts/preprocessing.json").read_text())
        hist = pd.read_csv(root / "data/training_history.csv")
        last = pd.Timestamp(hist["order_date"].iloc[-1])
        fut = pd.DataFrame({"order_date": [str((last + pd.Timedelta(days=1)).date())],
                            "units": [None], "promo_flag": [True]})
        df = pd.concat([hist, fut], ignore_index=True)
        dates, y, _reg, future_reg = inf.build_history(df, prep)
        assert len(future_reg) == 1, "the blank row should be a forecast period"
        assert len(y) == len(hist), "history must not absorb the blank row"
        assert 0.0 not in set(y.tail(5)), "a blank target must not become a zero observation"
    finally:
        sys.path.remove(str(root))


# ------------------------------------------------ ISO is never day-first
def _inference_module():
    """The bundle template's own module, imported directly -- these are
    pure functions of `prep`, so they need no built bundle."""
    import importlib.util
    path = Path(__file__).resolve().parent.parent / "ingest" / "bundle_template" / "inference.py"
    spec = importlib.util.spec_from_file_location("bundle_inference_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pandas_still_applies_dayfirst_to_iso_strings():
    """A tripwire, not a wish. If a future pandas stops doing this, the
    exemption below becomes dead weight and this test says so."""
    parsed = pd.to_datetime(["2010-02-01", "2010-03-01"], dayfirst=True)
    assert [str(d.date()) for d in parsed] == ["2010-01-02", "2010-01-03"], (
        "pandas no longer reinterprets ISO under dayfirst -- revisit read_dates"
    )


def test_a_day_first_bundle_still_reads_iso_dates_as_iso():
    """Otherwise a model trained on dd-mm-yyyy would misread the one
    format that cannot be ambiguous: 2010-02-01 would come back as 2
    January, twelve months would become twelve days, and the cadence
    check would refuse a perfectly good file."""
    inf = _inference_module()
    prep = {"schema": {"date_field_order": "dd/mm"}}
    iso = pd.Series(["2010-01-01", "2010-02-01", "2010-03-01", "2010-12-01"])
    parsed = inf.read_dates(iso, prep)
    assert [str(d.date()) for d in parsed] == ["2010-01-01", "2010-02-01", "2010-03-01", "2010-12-01"]


def test_a_day_first_bundle_still_reads_day_first_dates_day_first():
    inf = _inference_module()
    prep = {"schema": {"date_field_order": "dd/mm"}}
    dmy = pd.Series(["01-01-2010", "01-02-2010", "01-03-2010", "01-12-2010"])
    parsed = inf.read_dates(dmy, prep)
    assert [str(d.date()) for d in parsed] == ["2010-01-01", "2010-02-01", "2010-03-01", "2010-12-01"]


def test_a_month_first_bundle_is_unaffected_by_the_iso_exemption():
    inf = _inference_module()
    prep = {"schema": {"date_field_order": "mm/dd"}}
    mdy = pd.Series(["01-01-2010", "02-01-2010", "03-01-2010", "12-01-2010"])
    parsed = inf.read_dates(mdy, prep)
    assert [str(d.date()) for d in parsed] == ["2010-01-01", "2010-02-01", "2010-03-01", "2010-12-01"]


def test_the_bundles_cadence_check_accepts_its_own_cadence():
    """Same regression as registry.expected_step, on the other side of the
    fence: the bundle refused every quarterly file it was given."""
    inf = _inference_module()
    for label, periods in [("quarterly", "QS"), ("monthly", "MS"), ("yearly", "YS"),
                           ("weekly", "W-MON"), ("daily", "D")]:
        dates = pd.Series(pd.date_range("2010-01-01", periods=24, freq=periods))
        prep = {"frequency": label, "schema": {"date_field_order": "mm/dd"}}
        inf.check_cadence(dates, prep)  # must not raise


def test_the_bundle_still_refuses_a_cadence_it_was_not_trained_on():
    inf = _inference_module()
    monthly = pd.Series(pd.date_range("2010-01-01", periods=24, freq="MS"))
    with pytest.raises(ValueError, match="cadence mismatch"):
        inf.check_cadence(monthly, {"frequency": "quarterly", "schema": {}})


# --------------------------------- prophet forecasts the dates it is labelled
class _StubProphet:
    """Stands in for a fitted Prophet. `make_future_dataframe` projects
    from the model's OWN history, exactly as Prophet's does — which is the
    behaviour the bug rode on."""

    def __init__(self, history_end="2024-10-01"):
        self.history_end = pd.Timestamp(history_end)
        self.asked_for = None

    def make_future_dataframe(self, periods, freq, include_history=False):
        grid = pd.date_range(self.history_end, periods=periods + 1, freq=freq)
        return pd.DataFrame({"ds": [t for t in grid if t > self.history_end][:periods]})

    def predict(self, future):
        self.asked_for = [pd.Timestamp(t) for t in future["ds"]]
        n = len(future)
        return pd.DataFrame({"yhat": np.arange(n, dtype=float),
                             "yhat_lower": np.arange(n, dtype=float) - 1,
                             "yhat_upper": np.arange(n, dtype=float) + 1})


def _prophet_call(mode, file_end="2025-01-01", h=1):
    inf = _inference_module()
    stub = _StubProphet()
    dates = pd.Series(pd.date_range("1980-01-01", pd.Timestamp(file_end), freq="QS"))
    y = pd.Series(np.linspace(1000, 3000, len(dates)))
    manifest = {"fitted_kind": "prophet", "freq_alias": "QS",
                "training": {"rows": len(pd.date_range("1980-01-01", "2024-10-01", freq="QS"))}}
    prep = {"frequency": "quarterly", "seasonal_period": 4}
    origin, mean, lo, hi = inf.forecast(manifest, prep, stub, dates, y,
                                        pd.DataFrame(index=dates.index), h, mode)
    return stub, origin, mean


def test_prophet_continue_forecasts_the_periods_after_the_supplied_file():
    """The bug: with a file extending past training, Prophet was asked for
    the periods after TRAINING while the output was labelled with the
    periods after the FILE. The user appended one row, asked for the next
    quarter, and got the value for the quarter before it."""
    stub, origin, _mean = _prophet_call("continue", file_end="2025-01-01", h=1)
    assert stub.asked_for == [pd.Timestamp("2025-04-01")]
    assert origin == pd.Timestamp("2025-01-01")


def test_prophet_frozen_still_forecasts_from_the_training_end():
    stub, origin, _mean = _prophet_call("frozen", file_end="2025-01-01", h=1)
    assert stub.asked_for == [pd.Timestamp("2025-01-01")]
    assert origin == pd.Timestamp("2024-10-01")


def test_prophet_continue_covers_every_step_of_a_longer_horizon():
    stub, _origin, mean = _prophet_call("continue", file_end="2025-01-01", h=3)
    assert stub.asked_for == [pd.Timestamp("2025-04-01"), pd.Timestamp("2025-07-01"),
                              pd.Timestamp("2025-10-01")]
    assert len(mean) == 3


# --------------------------------- forecast dates sit on the series' own grid
def test_future_dates_keep_a_month_end_series_on_month_ends():
    """The alias route put a month-end series onto month starts, because
    "monthly" carries the alias MS. February clamps to the 28th."""
    from ingest.refit import future_dates
    dates = pd.Series(pd.date_range("2024-10-31", periods=3, freq="ME"))
    got = [str(t.date()) for t in future_dates(dates, 4, "monthly")]
    assert got == ["2025-01-31", "2025-02-28", "2025-03-31", "2025-04-30"]


def test_future_dates_hold_month_end_from_a_30_day_month():
    """The case the clamping route got wrong.

    A plain month offset preserves month end only by accident: 31 Jan + 1
    month clamps to 28 Feb and looks anchored, but 30 Nov + 1 month is 30
    December, a day short, and every 30-day month end (April, June,
    September, November) lands the same way. A file that happens to stop
    in one of those months forecast onto dates its own grid does not
    contain.
    """
    dates = pd.Series(pd.date_range("2024-01-31", periods=11, freq="ME"))
    assert str(dates.iloc[-1].date()) == "2024-11-30"
    got = [str(t.date()) for t in future_dates(dates, 3, "monthly")]
    assert got == ["2024-12-31", "2025-01-31", "2025-02-28"]


def test_future_dates_hold_month_end_from_a_leap_february():
    """29 February + 1 month is 29 March under a plain offset."""
    dates = pd.Series(pd.date_range("2024-01-31", periods=2, freq="ME"))
    assert str(dates.iloc[-1].date()) == "2024-02-29"
    got = [str(t.date()) for t in future_dates(dates, 3, "monthly")]
    assert got == ["2024-03-31", "2024-04-30", "2024-05-31"]


def test_future_dates_hold_quarter_end_and_year_end():
    q = pd.Series(pd.date_range("2023-03-31", periods=7, freq="QE"))
    assert str(q.iloc[-1].date()) == "2024-09-30"
    assert [str(t.date()) for t in future_dates(q, 3, "quarterly")] == [
        "2024-12-31", "2025-03-31", "2025-06-30"]

    y = pd.Series(pd.date_range("2019-12-31", periods=5, freq="YE"))
    assert [str(t.date()) for t in future_dates(y, 2, "yearly")] == [
        "2024-12-31", "2025-12-31"]


def test_future_dates_do_not_forecast_a_business_calendar_onto_a_weekend():
    """A Monday-to-Friday file buckets as daily, because its median gap is
    one day. Stepping a plain day from its last Friday put the forecast on
    a Saturday and a Sunday -- dates the series never contained, the model
    was never fitted on, and a weekly roll-up then counted as a seven-day
    week when the data only ever holds five."""
    dates = pd.Series(pd.bdate_range("2022-01-03", periods=780))
    assert dates.iloc[-1].day_name() == "Friday"
    got = [str(t.date()) for t in future_dates(dates, 4, "daily")]
    assert got == ["2024-12-30", "2024-12-31", "2025-01-01", "2025-01-02"]


def test_future_dates_follow_whatever_weekdays_a_file_uses():
    """Not hard-coded to Monday-Friday: a file that only ever lands on
    Mondays, Wednesdays and Fridays keeps that pattern."""
    span = pd.date_range("2024-01-01", periods=120, freq="D")
    dates = pd.Series([d for d in span if d.dayofweek in (0, 2, 4)])
    got = [str(t.date()) for t in future_dates(dates, 3, "daily")]
    assert [pd.Timestamp(g).dayofweek for g in got] == [2, 4, 0]


def test_future_dates_keep_the_weekend_for_an_ordinary_daily_series():
    dates = pd.Series(pd.date_range("2024-01-01", periods=200, freq="D"))
    got = [str(t.date()) for t in future_dates(dates, 3, "daily")]
    assert got == ["2024-07-19", "2024-07-20", "2024-07-21"]


def test_a_short_daily_series_is_not_read_as_a_business_calendar():
    """Ten weekdays span eleven days. That a Saturday has not appeared yet
    is not evidence that Saturdays never appear, so the plain day step
    stands until there is enough history to tell."""
    dates = pd.Series(pd.bdate_range("2024-01-01", periods=10))
    got = [str(t.date()) for t in future_dates(dates, 2, "daily")]
    assert got == ["2024-01-13", "2024-01-14"]


def test_future_dates_leave_period_START_series_alone():
    """End anchoring must not capture a month-start or quarter-start file."""
    ms = pd.Series(pd.date_range("2024-01-01", periods=11, freq="MS"))
    assert [str(t.date()) for t in future_dates(ms, 2, "monthly")] == [
        "2024-12-01", "2025-01-01"]

    qs = pd.Series(pd.date_range("2023-01-01", periods=7, freq="QS"))
    assert [str(t.date()) for t in future_dates(qs, 2, "quarterly")] == [
        "2024-10-01", "2025-01-01"]


def test_future_dates_keep_a_mid_month_series_on_its_day():
    from ingest.refit import future_dates
    dates = pd.Series(pd.to_datetime(["2024-10-15", "2024-11-15", "2024-12-15"]))
    got = [str(t.date()) for t in future_dates(dates, 2, "monthly")]
    assert got == ["2025-01-15", "2025-02-15"]


def test_future_dates_keep_a_friday_series_on_fridays():
    from ingest.refit import future_dates
    dates = pd.Series(pd.date_range("2024-01-05", periods=4, freq="W-FRI"))
    got = [str(t.date()) for t in future_dates(dates, 2, "weekly")]
    assert got == ["2024-02-02", "2024-02-09"]


def test_future_dates_step_from_the_last_date_not_from_each_other():
    """A month-end series would drift off the end of the month if each
    step were taken from the previous generated date: 31 Jan + 1 month is
    29 Feb, and 29 Feb + 1 month is 29 March, not the 31st."""
    from ingest.refit import future_dates
    dates = pd.Series(pd.date_range("2023-12-31", periods=2, freq="ME"))
    got = [str(t.date()) for t in future_dates(dates, 3, "monthly")]
    assert got == ["2024-02-29", "2024-03-31", "2024-04-30"]
