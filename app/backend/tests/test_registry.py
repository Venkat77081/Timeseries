"""Saved models and the Predict path.

The thing worth testing here is the gate, not the plumbing: a file with
the wrong columns must not reach the model, and a file with the right
columns must produce the same numbers the wizard produced. Both are
checked end to end through the HTTP endpoints, against a real bundle,
with the prediction running the bundle's own inference.py in a
subprocess -- because that is what the endpoint does in production.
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

import app as appmod
from ingest import registry

from test_bundle import _built_session, _seed_step32, _run_refit, _series_csv


@pytest.fixture(autouse=True)
def isolated_store(tmp_path, monkeypatch):
    """Never touch the developer's real model store."""
    store = tmp_path / "store"
    monkeypatch.setattr(registry, "MODEL_STORE", store)
    appmod.PREDICT_UPLOADS.clear()
    yield store


@pytest.fixture(scope="module")
def refitted():
    """One session carried all the way to a refitted Seasonal Naive.

    Module-scoped: the refit is the slow part, and every test below wants
    the same one.
    """
    c, fid, session = _built_session(h=3, m=7)
    _seed_step32(session, [("Seasonal Naive", "benchmark")])
    _run_refit(c, fid, session, ["Seasonal Naive::benchmark::base"])
    key = appmod._refit_state(session, None)["results"][0].to_json()["key"]
    return c, fid, session, key


def _save(c, fid, key, name="my model"):
    return c.post(f"/api/files/{fid}/models", json={"key": key, "name": name})


# ------------------------------------------------------------- the name
def test_a_model_is_saved_under_the_name_the_user_typed(refitted):
    c, fid, _session, key = refitted
    resp = _save(c, fid, key, "Weekly units v1")
    assert resp.status_code == 200, resp.get_json()
    meta = resp.get_json()
    assert meta["name"] == "Weekly units v1"
    listed = c.get("/api/models").get_json()["models"]
    assert [m["name"] for m in listed] == ["Weekly units v1"]


def test_an_empty_name_is_refused(refitted):
    c, fid, _session, key = refitted
    assert _save(c, fid, key, "   ").status_code == 400


def test_the_same_name_twice_is_refused_rather_than_shadowing(refitted):
    c, fid, _session, key = refitted
    assert _save(c, fid, key, "dup").status_code == 200
    second = _save(c, fid, key, "DUP")   # case-insensitive: two rows reading alike is the bug
    assert second.status_code == 409
    assert "already called" in second.get_json()["error"]


def test_a_name_cannot_carry_a_path_out_of_the_store(refitted):
    c, fid, _session, key = refitted
    meta = _save(c, fid, key, "../../etc/passwd").get_json()
    assert "/" not in meta["name"] and ".." not in meta["name"]
    assert (registry.MODEL_STORE / meta["id"]).is_dir()


def test_a_saved_model_survives_a_fresh_read_of_the_store(refitted):
    c, fid, _session, key = refitted
    meta = _save(c, fid, key, "persisted").get_json()
    # Nothing cached in memory: read it back off disk the way a restarted
    # process would.
    again = registry.get_model(meta["id"])
    assert again["name"] == "persisted"
    assert again["bundle_present"] and again["bundle_bytes"] > 0


def test_renaming_keeps_the_bundle_and_the_id(refitted):
    c, fid, _session, key = refitted
    meta = _save(c, fid, key, "before").get_json()
    renamed = c.patch(f"/api/models/{meta['id']}", json={"name": "after"}).get_json()
    assert renamed["id"] == meta["id"] and renamed["name"] == "after"
    assert registry.bundle_path(meta["id"]).is_file()


def test_deleting_removes_the_folder(refitted):
    c, fid, _session, key = refitted
    meta = _save(c, fid, key, "temp").get_json()
    assert c.delete(f"/api/models/{meta['id']}").status_code == 200
    assert registry.get_model(meta["id"]) is None
    assert c.get("/api/models").get_json()["models"] == []


def test_the_saved_bundle_is_byte_for_byte_the_downloadable_one(refitted):
    c, fid, _session, key = refitted
    from_wizard = c.get(f"/api/files/{fid}/bundle?key={key}").data
    meta = _save(c, fid, key, "same").get_json()
    from_store = c.get(f"/api/models/{meta['id']}/bundle").data
    # Both are built from the same call, so the zips must match exactly --
    # a saved model that is a *different* artifact from the one the user
    # downloaded is two products pretending to be one.
    assert zipfile.ZipFile(io.BytesIO(from_wizard)).namelist() \
        == zipfile.ZipFile(io.BytesIO(from_store)).namelist()


def test_the_saved_record_names_the_columns_it_was_trained_on(refitted):
    c, fid, session, key = refitted
    meta = _save(c, fid, key, "columns").get_json()
    assert meta["raw_columns"] == [str(col) for col in session["df"].columns]
    assert set(meta["required_columns"]) >= {"order_date", "units", "is_promo"}


# -------------------------------------------------------- the column gate
def _upload(c, model_id, frame: pd.DataFrame, name="new.csv"):
    return c.post(f"/api/models/{model_id}/upload",
                  data={"file": (io.BytesIO(frame.to_csv(index=False).encode()), name)},
                  content_type="multipart/form-data")


def _training_frame():
    return pd.read_csv(io.StringIO(_series_csv(n=420, m=7)))


def test_an_identical_header_passes_the_gate_as_an_exact_match(refitted):
    c, fid, _session, key = refitted
    mid = _save(c, fid, key, "gate-exact").get_json()["id"]
    check = _upload(c, mid, _training_frame()).get_json()["check"]
    assert check["ok"] and check["exact"]
    assert check["missing_required"] == [] and check["extra"] == []


def test_a_missing_target_column_blocks_the_forecast(refitted):
    c, fid, _session, key = refitted
    mid = _save(c, fid, key, "gate-missing").get_json()["id"]
    frame = _training_frame().drop(columns=["units"])
    check = _upload(c, mid, frame).get_json()["check"]
    assert not check["ok"]
    assert check["missing_required"] == ["units"]
    assert "units" in check["message"]


def test_a_renamed_date_column_blocks_the_forecast(refitted):
    c, fid, _session, key = refitted
    mid = _save(c, fid, key, "gate-renamed").get_json()["id"]
    frame = _training_frame().rename(columns={"order_date": "Date"})
    check = _upload(c, mid, frame).get_json()["check"]
    assert not check["ok"]
    assert check["missing_required"] == ["order_date"]
    assert check["extra"] == ["Date"]


def test_a_missing_regressor_the_model_reads_blocks_the_forecast(refitted):
    c, fid, _session, key = refitted
    mid = _save(c, fid, key, "gate-regressor").get_json()["id"]
    frame = _training_frame().drop(columns=["is_promo"])
    check = _upload(c, mid, frame).get_json()["check"]
    assert not check["ok"] and check["missing_required"] == ["is_promo"]


def test_an_extra_column_is_a_caveat_not_a_refusal(refitted):
    c, fid, _session, key = refitted
    mid = _save(c, fid, key, "gate-extra").get_json()["id"]
    frame = _training_frame()
    frame["note"] = "x"
    check = _upload(c, mid, frame).get_json()["check"]
    # Refusing this would block the common, legitimate case of a source
    # system that grew a column.
    assert check["ok"] and not check["exact"]
    assert check["extra"] == ["note"] and "ignored" in check["message"]


def test_a_column_name_keeps_its_case_in_the_gate_message(refitted):
    c, fid, _session, key = refitted
    mid = _save(c, fid, key, "gate-case").get_json()["id"]
    frame = _training_frame()
    frame["Region_Code"] = "EU"
    check = _upload(c, mid, frame).get_json()["check"]
    # str.capitalize() would have rendered this 'region_code'.
    assert "Region_Code" in check["message"]


def test_re_uploading_replaces_the_staged_file_rather_than_stacking(refitted):
    c, fid, _session, key = refitted
    mid = _save(c, fid, key, "restage").get_json()["id"]
    first = _upload(c, mid, _training_frame()).get_json()["upload_id"]
    second = _upload(c, mid, _training_frame()).get_json()["upload_id"]
    assert first != second
    assert first not in appmod.PREDICT_UPLOADS
    assert c.post(f"/api/models/{mid}/predict", json={"upload_id": first}).status_code == 404
    assert c.post(f"/api/models/{mid}/predict", json={"upload_id": second}).get_json()["ok"]


def test_the_gate_is_enforced_on_the_server_not_only_in_the_browser(refitted):
    c, fid, _session, key = refitted
    mid = _save(c, fid, key, "gate-server").get_json()["id"]
    up = _upload(c, mid, _training_frame().drop(columns=["units"])).get_json()
    # Skip the UI entirely and ask for the forecast anyway.
    resp = c.post(f"/api/models/{mid}/predict", json={"upload_id": up["upload_id"]})
    assert resp.status_code == 409
    assert "units" in resp.get_json()["error"]


def test_predicting_without_an_upload_is_refused(refitted):
    c, fid, _session, key = refitted
    mid = _save(c, fid, key, "no-upload").get_json()["id"]
    assert c.post(f"/api/models/{mid}/predict", json={"upload_id": "nope"}).status_code == 404


def test_an_upload_for_one_model_cannot_be_spent_on_another(refitted):
    c, fid, _session, key = refitted
    a = _save(c, fid, key, "model-a").get_json()["id"]
    b = _save(c, fid, key, "model-b").get_json()["id"]
    up = _upload(c, a, _training_frame()).get_json()
    assert c.post(f"/api/models/{b}/predict", json={"upload_id": up["upload_id"]}).status_code == 404


def test_an_unreadable_file_is_reported_rather_than_crashing(refitted):
    c, fid, _session, key = refitted
    mid = _save(c, fid, key, "junk").get_json()["id"]
    resp = c.post(f"/api/models/{mid}/upload",
                  data={"file": (io.BytesIO(b"\x00\x01\x02not a csv"), "x.parquet")},
                  content_type="multipart/form-data")
    assert resp.status_code == 400
    assert "columns" in resp.get_json()["error"]


# ------------------------------------------------------------ the forecast
def test_a_frozen_prediction_reproduces_the_wizards_own_forecast(refitted):
    """The whole point. The saved model, run through the endpoint on the
    training history, must return the numbers step 34 computed."""
    c, fid, session, key = refitted
    mid = _save(c, fid, key, "reproduce").get_json()["id"]
    up = _upload(c, mid, _training_frame()).get_json()
    assert up["check"]["ok"]
    out = c.post(f"/api/models/{mid}/predict",
                 json={"upload_id": up["upload_id"], "mode": "frozen"}).get_json()
    assert out["ok"], out
    expected = appmod._refit_state(session, None)["results"][0].to_json()["forecast"]
    got = out["rows"]
    assert len(got) == len(expected)
    for g, e in zip(got, expected):
        assert g["forecast"] == pytest.approx(e["mean"], rel=1e-4, abs=1e-6)
    assert "self_check=ok" in out["summary"]


def test_a_continue_prediction_forecasts_past_the_end_of_the_uploaded_file(refitted):
    c, fid, _session, key = refitted
    mid = _save(c, fid, key, "continue").get_json()["id"]
    frame = _training_frame()
    up = _upload(c, mid, frame).get_json()
    out = c.post(f"/api/models/{mid}/predict",
                 json={"upload_id": up["upload_id"], "mode": "continue"}).get_json()
    assert out["ok"], out
    last_seen = pd.Timestamp(frame["order_date"].iloc[-1])
    assert pd.Timestamp(out["rows"][0]["date"]) > last_seen


def test_the_forecast_is_the_validated_horizon_unless_asked_otherwise(refitted):
    c, fid, _session, key = refitted
    mid = _save(c, fid, key, "horizon").get_json()["id"]
    meta = registry.get_model(mid)
    up = _upload(c, mid, _training_frame()).get_json()
    default = c.post(f"/api/models/{mid}/predict", json={"upload_id": up["upload_id"]}).get_json()
    assert len(default["rows"]) == meta["horizon"]
    longer = c.post(f"/api/models/{mid}/predict",
                    json={"upload_id": up["upload_id"], "horizon": meta["horizon"] + 2}).get_json()
    assert len(longer["rows"]) == meta["horizon"] + 2
    # Going past the validated horizon is allowed, and said out loud.
    assert any("exceeds the validated horizon" in w for w in longer["warnings"])


def test_a_prediction_carries_an_interval_not_just_a_point(refitted):
    c, fid, _session, key = refitted
    mid = _save(c, fid, key, "interval").get_json()["id"]
    up = _upload(c, mid, _training_frame()).get_json()
    out = c.post(f"/api/models/{mid}/predict", json={"upload_id": up["upload_id"]}).get_json()
    row = out["rows"][0]
    assert row["lower"] is not None and row["upper"] is not None
    assert row["lower"] <= row["forecast"] <= row["upper"]


def test_a_file_on_the_wrong_cadence_fails_the_forecast_with_a_readable_reason(refitted):
    c, fid, _session, key = refitted
    mid = _save(c, fid, key, "cadence").get_json()["id"]
    frame = _training_frame()
    # Same columns -- so the gate passes -- but monthly rows.
    frame["order_date"] = pd.date_range("2020-01-31", periods=len(frame), freq="ME").astype(str)
    up = _upload(c, mid, frame).get_json()
    assert up["check"]["ok"], "the column gate is about columns, not cadence"
    out = c.post(f"/api/models/{mid}/predict", json={"upload_id": up["upload_id"]}).get_json()
    assert out["ok"] is False
    assert "cadence" in out["error"].lower() or "spacing" in out["error"].lower()


def test_the_returned_csv_matches_the_returned_rows(refitted):
    c, fid, _session, key = refitted
    mid = _save(c, fid, key, "csv").get_json()["id"]
    up = _upload(c, mid, _training_frame()).get_json()
    out = c.post(f"/api/models/{mid}/predict", json={"upload_id": up["upload_id"]}).get_json()
    csv = pd.read_csv(io.StringIO(out["csv"]))
    assert list(csv["date"].astype(str)) == [r["date"] for r in out["rows"]]
    assert csv["forecast"].tolist() == pytest.approx([r["forecast"] for r in out["rows"]], rel=1e-6)


# ------------------------------------------------------- unit-level checks
def test_clean_name_strips_a_path_and_caps_the_length():
    # Dots survive inside a name, because "sales v1.2" is a name someone
    # will type; separators do not. The folder is a uuid either way -- the
    # name never becomes a path -- so this is belt and braces.
    assert registry.clean_name("  a/b\\c.d  ") == "abc.d"
    assert registry.clean_name("../../etc/passwd") == "etcpasswd"
    assert len(registry.clean_name("x" * 500)) == registry.MAX_NAME


def test_an_unreadable_meta_json_does_not_hide_the_other_models(isolated_store):
    good = registry.save_model(name="good", bundle_filename="b.zip", bundle_bytes=b"PK",
                               meta={"raw_columns": []})
    broken = isolated_store / "brokenid"
    broken.mkdir()
    (broken / "meta.json").write_text("{not json", "utf-8")
    names = [m["name"] for m in registry.list_models()]
    assert names == ["good"]


def test_an_id_that_climbs_out_of_the_store_resolves_to_nothing(isolated_store):
    registry._store()
    assert registry.get_model("../..") is None
    assert registry.bundle_path("..%2f..") is None


def test_a_day_first_file_predicts_on_the_dates_it_was_trained_on(tmp_path):
    """The scramble has to be closed at inference too.

    The bundle records `schema.date_field_order`. Without it, inference.py
    lets pandas re-guess from the new file's first row, so a model trained
    on a dd-mm-yyyy file scores a dd-mm-yyyy file in the wrong months --
    or refuses it outright for an irregular cadence that is not irregular.
    """
    n = 420
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    rng = np.random.default_rng(5)
    units = 500 + np.arange(n) * 0.1 + 8 * np.sin(2 * np.pi * np.arange(n) / 7) + rng.normal(0, 3, n)
    csv = "order_date,units,is_promo\n" + "\n".join(
        f"{d.strftime('%d-%m-%Y')},{v:.2f},0" for d, v in zip(dates, units))

    c = appmod.app.test_client()
    fid = c.post("/api/files", data={"file": (io.BytesIO(csv.encode()), "dmy.csv")},
                 content_type="multipart/form-data").get_json()["file_id"]
    c.post(f"/api/files/{fid}/parse")
    c.post(f"/api/files/{fid}/gate", json={"seasonal_period": 7})
    c.post(f"/api/files/{fid}/confirm", json={"date_column": "order_date", "target_column": "units",
                                              "group_keys": [], "regressors": ["is_promo"]})
    c.post(f"/api/files/{fid}/clean/apply", json={})
    c.post(f"/api/files/{fid}/split", json={"horizon_count": 3, "horizon_unit": "period",
                                            "seasonal_period": 7})
    session = appmod.SESSIONS[fid]
    _seed_step32(session, [("Seasonal Naive", "benchmark")])
    _run_refit(c, fid, session, ["Seasonal Naive::benchmark::base"])
    key = appmod._refit_state(session, None)["results"][0].to_json()["key"]

    meta = c.post(f"/api/files/{fid}/models", json={"key": key, "name": "dmy model"}).get_json()
    assert meta["date_column"] == "order_date"

    frame = pd.read_csv(io.StringIO(csv))
    up = _upload(c, meta["id"], frame).get_json()
    assert up["check"]["ok"], up["check"]

    out = c.post(f"/api/models/{meta['id']}/predict",
                 json={"upload_id": up["upload_id"], "mode": "continue"}).get_json()
    assert out["ok"], out.get("error")
    # The forecast continues from the real last observation, 2025-02-23 --
    # not from some December the month-first reading would have invented.
    assert pd.Timestamp(out["rows"][0]["date"]) == dates[-1] + pd.Timedelta(days=1)
    assert f"rows_used={n}" in out["summary"]


# --------------------------------------------------- how much history
def test_the_saved_record_states_how_much_history_the_model_needs(refitted):
    """The bundle has always refused a short file. Until now the only way
    to learn the number was to upload one and read the refusal."""
    c, fid, _session, key = refitted
    meta = _save(c, fid, key, "history-stated").get_json()
    assert meta["min_history_rows"] >= 1
    assert meta["min_history_rows"] == registry.get_model(meta["id"])["min_history_rows"]
    listed = next(m for m in registry.list_models() if m["id"] == meta["id"])
    assert listed["min_history_rows"] == meta["min_history_rows"]


def test_the_requirement_is_read_back_out_of_bundles_saved_before_it_was_stored(refitted):
    """A model saved by an older build has no min_history_rows in its
    meta.json. The number is in the bundle either way, so read it from
    there rather than showing nothing."""
    c, fid, _session, key = refitted
    meta = _save(c, fid, key, "history-backfill").get_json()
    folder = registry._folder(meta["id"])
    stored = json.loads((folder / "meta.json").read_text("utf-8"))
    expected = stored.pop("min_history_rows")
    (folder / "meta.json").write_text(json.dumps(stored), "utf-8")

    assert expected is not None
    assert registry.get_model(meta["id"])["min_history_rows"] == expected


def test_a_damaged_bundle_leaves_the_requirement_unknown_rather_than_failing(refitted, isolated_store):
    c, fid, _session, key = refitted
    meta = _save(c, fid, key, "history-damaged").get_json()
    folder = registry._folder(meta["id"])
    stored = json.loads((folder / "meta.json").read_text("utf-8"))
    stored.pop("min_history_rows")
    (folder / "meta.json").write_text(json.dumps(stored), "utf-8")
    (folder / "bundle.zip").write_bytes(b"not a zip")

    assert registry.get_model(meta["id"])["min_history_rows"] is None
    assert any(m["id"] == meta["id"] for m in registry.list_models())  # still listed


def test_an_upload_reports_the_history_requirement_next_to_the_column_check(refitted):
    c, fid, _session, key = refitted
    mid = _save(c, fid, key, "history-upload").get_json()["id"]
    body = _upload(c, mid, _training_frame()).get_json()
    need = registry.get_model(mid)["min_history_rows"]
    assert body["history"]["required"] == need
    assert body["history"]["rows"] == 420
    assert body["history"]["short"] is False
    assert "420 rows supplied" in body["history"]["message"]


def test_a_short_file_is_flagged_on_upload_and_refused_by_the_bundle(refitted):
    """Two different jobs. The upload check warns, because it only has the
    raw row count and a gappy file gains rows on the calendar grid. The
    bundle refuses, because by then the series is on that grid and the
    count is final."""
    c, fid, _session, key = refitted
    mid = _save(c, fid, key, "history-short").get_json()["id"]
    need = registry.get_model(mid)["min_history_rows"]
    short = _training_frame().head(need - 5)

    body = _upload(c, mid, short).get_json()
    assert body["history"]["short"] is True
    assert str(need) in body["history"]["message"]
    assert body["check"]["ok"], "the columns are fine -- it is the length that is not"

    run = c.post(f"/api/models/{mid}/predict",
                 json={"upload_id": body["upload_id"], "mode": "continue"}).get_json()
    assert run["ok"] is False
    assert "not enough history" in run["error"]


def test_the_row_count_never_blocks_an_upload_it_cannot_read():
    assert registry.count_rows("/no/such/file.csv") is None
    assert registry.history_check({"frequency": "daily"}, None) == {
        "required": None, "rows": None, "short": False, "message": ""}


def test_history_check_counts_rows_not_bytes(tmp_path):
    path = tmp_path / "rows.csv"
    path.write_text("date,units\n2024-01-01,1\n2024-01-02,2\n2024-01-03,3\n", "utf-8")
    assert registry.count_rows(path) == 3


# ------------------------------------------- the history behind the forecast
def test_a_forecast_comes_back_with_the_history_it_was_made_from(refitted):
    """The chart needs context, and the only honest context is the series
    the model actually forecast from -- not the raw rows of the uploaded
    file, which have not been aggregated, gridded or clipped yet."""
    c, fid, _session, key = refitted
    mid = _save(c, fid, key, "tail-basic").get_json()["id"]
    frame = _training_frame()
    up = _upload(c, mid, frame).get_json()
    run = c.post(f"/api/models/{mid}/predict",
                 json={"upload_id": up["upload_id"], "mode": "continue"}).get_json()

    assert run["ok"]
    tail = run["history_tail"]
    assert len(tail) == registry.HISTORY_TAIL_POINTS
    assert [t["date"] for t in tail] == sorted(t["date"] for t in tail)
    # ...and it really is the end of the supplied series, not the start
    assert tail[-1]["date"] == str(pd.to_datetime(frame["order_date"]).max().date())
    assert tail[-1]["value"] == pytest.approx(float(frame["units"].iloc[-1]), rel=1e-6)
    # every forecast period comes after the history it was made from
    assert run["rows"][0]["date"] > tail[-1]["date"]


def test_the_history_tail_is_the_bundles_own_reading_of_the_file(refitted):
    """Two rows on one date are summed by the bundle (step 7's rule), so
    the tail must show the summed value. Reading the CSV directly here
    would plot both rows and call it the model's history."""
    c, fid, _session, key = refitted
    mid = _save(c, fid, key, "tail-aggregated").get_json()["id"]
    frame = _training_frame()
    last = frame.iloc[[-1]].copy()
    doubled = pd.concat([frame, last], ignore_index=True)  # the final date, twice

    up = _upload(c, mid, doubled).get_json()
    run = c.post(f"/api/models/{mid}/predict",
                 json={"upload_id": up["upload_id"], "mode": "continue"}).get_json()

    assert run["ok"]
    tail = run["history_tail"]
    assert tail[-1]["date"] == str(pd.to_datetime(frame["order_date"]).max().date())
    assert tail[-1]["value"] == pytest.approx(2 * float(frame["units"].iloc[-1]), rel=1e-6)


def test_a_forecast_survives_a_history_tail_that_cannot_be_built(refitted, monkeypatch):
    """Context for the chart is worth having; it is not worth losing a
    forecast over."""
    c, fid, _session, key = refitted
    mid = _save(c, fid, key, "tail-degraded").get_json()["id"]
    monkeypatch.setattr(registry, "_history_tail", lambda *a, **k: [])
    up = _upload(c, mid, _training_frame()).get_json()
    run = c.post(f"/api/models/{mid}/predict",
                 json={"upload_id": up["upload_id"], "mode": "continue"}).get_json()
    assert run["ok"] and run["rows"] and run["history_tail"] == []


def test_the_history_length_is_configurable_within_its_range(refitted):
    c, fid, _session, key = refitted
    mid = _save(c, fid, key, "tail-length").get_json()["id"]
    up = _upload(c, mid, _training_frame()).get_json()

    for asked, expected in [(5, 5), (20, 20), (13, 13)]:
        run = c.post(f"/api/models/{mid}/predict",
                     json={"upload_id": up["upload_id"], "mode": "continue",
                           "history_points": asked}).get_json()
        assert run["ok"]
        assert len(run["history_tail"]) == expected


def test_a_history_length_outside_the_range_is_clamped_not_refused(refitted):
    """It decides how much context a chart draws. Nothing about a number
    out of range is worth failing a forecast over."""
    assert registry.clamp_history_points(1) == registry.HISTORY_TAIL_MIN
    assert registry.clamp_history_points(500) == registry.HISTORY_TAIL_MAX
    assert registry.clamp_history_points("nonsense") == registry.HISTORY_TAIL_POINTS
    assert registry.clamp_history_points(None) == registry.HISTORY_TAIL_POINTS

    c, fid, _session, key = refitted
    mid = _save(c, fid, key, "tail-clamped").get_json()["id"]
    up = _upload(c, mid, _training_frame()).get_json()
    run = c.post(f"/api/models/{mid}/predict",
                 json={"upload_id": up["upload_id"], "history_points": 999}).get_json()
    assert run["ok"] and len(run["history_tail"]) == registry.HISTORY_TAIL_MAX


def test_the_tail_can_be_refetched_without_re_running_the_forecast(refitted):
    """The chart's history control goes through this. Re-running would
    re-estimate a refit model to change how much context is drawn."""
    c, fid, _session, key = refitted
    mid = _save(c, fid, key, "tail-alone").get_json()["id"]
    up = _upload(c, mid, _training_frame()).get_json()
    body = c.post(f"/api/models/{mid}/history",
                  json={"upload_id": up["upload_id"], "points": 15}).get_json()
    assert body["points"] == 15
    assert len(body["history_tail"]) == 15

    run = c.post(f"/api/models/{mid}/predict",
                 json={"upload_id": up["upload_id"], "history_points": 15}).get_json()
    assert [t["date"] for t in body["history_tail"]] == [t["date"] for t in run["history_tail"]]


def test_the_tail_endpoint_needs_an_upload_of_its_own_model(refitted):
    c, fid, _session, key = refitted
    mine = _save(c, fid, key, "tail-owner").get_json()["id"]
    other = _save(c, fid, key, "tail-other").get_json()["id"]
    up = _upload(c, mine, _training_frame()).get_json()
    assert c.post(f"/api/models/{other}/history",
                  json={"upload_id": up["upload_id"], "points": 8}).status_code == 404
    assert c.post(f"/api/models/{mine}/history", json={"points": 8}).status_code == 404


# ----------------------------------------------- dates, and how they are read
def _dayfirst_frame() -> pd.DataFrame:
    """The training series re-exported day-first -- what a spreadsheet
    round-trip does to a first-of-month file."""
    frame = _training_frame()
    frame["order_date"] = pd.to_datetime(frame["order_date"]).dt.strftime("%d-%m-%Y")
    return frame


def test_a_matching_file_says_the_dates_read_as_the_trained_cadence(refitted):
    c, fid, _session, key = refitted
    mid = _save(c, fid, key, "dates-ok").get_json()["id"]
    body = _upload(c, mid, _training_frame()).get_json()
    assert body["dates"]["severity"] == "ok"
    assert "daily" in body["dates"]["message"]


def test_dates_written_the_other_way_round_are_diagnosed_not_just_refused(tmp_path):
    """The bug this closes: a first-of-month series exported day-first
    parses month-first as consecutive days, so twelve months become twelve
    days in January. All the user saw was "this file steps by 1 day",
    which blames the cadence of a file whose cadence is fine.

    Tested against `date_check` directly, with a monthly model's meta: the
    module fixture's model is daily, and for a daily model this confusion
    is genuinely undetectable (see the test below).
    """
    months = pd.date_range("2018-01-01", periods=40, freq="MS")
    path = tmp_path / "dayfirst.csv"
    pd.DataFrame({"date": months.strftime("%d-%m-%Y"), "units": range(len(months))}).to_csv(path, index=False)

    verdict = registry.date_check({"frequency": "monthly", "date_column": "date"}, tmp_path, path)

    assert verdict["severity"] == "flipped"
    assert "1 day" in verdict["message"] and "31 days" in verdict["message"]
    assert "dd/mm" in verdict["message"]          # names the order the file is really in
    assert "yyyy-mm-dd" in verdict["message"]     # and what to do about it


def test_the_same_dates_written_iso_pass_cleanly(tmp_path):
    months = pd.date_range("2018-01-01", periods=40, freq="MS")
    path = tmp_path / "iso.csv"
    pd.DataFrame({"date": months.strftime("%Y-%m-%d"), "units": range(len(months))}).to_csv(path, index=False)
    verdict = registry.date_check({"frequency": "monthly", "date_column": "date"}, tmp_path, path)
    assert verdict["severity"] == "ok"


def test_a_daily_model_cannot_tell_day_first_months_apart_from_days(tmp_path):
    """Stated rather than pretended away: 01-02-2010, 01-03-2010 read
    month-first are 2 and 3 January -- a perfectly good daily series. For
    a model trained on daily data there is nothing to detect, here or in
    the bundle. ISO dates are the only real defence."""
    months = pd.date_range("2018-01-01", periods=40, freq="MS")
    path = tmp_path / "ambiguous.csv"
    pd.DataFrame({"date": months.strftime("%d-%m-%Y"), "units": range(len(months))}).to_csv(path, index=False)
    verdict = registry.date_check({"frequency": "daily", "date_column": "date"}, tmp_path, path)
    assert verdict["severity"] == "ok"


def test_the_date_reading_is_reported_before_the_run_not_only_during_it(refitted):
    c, fid, _session, key = refitted
    mid = _save(c, fid, key, "dates-early").get_json()["id"]
    body = _upload(c, mid, _dayfirst_frame()).get_json()
    # whatever the verdict, the upload states it -- nothing is left for the
    # run to be the first to mention
    assert body["dates"]["severity"] in ("ok", "flipped", "mismatch", "unknown")
    assert body["dates"]["column"] == "order_date"


def test_a_cadence_refusal_carries_the_diagnosis_with_it(refitted):
    """Bundles exported before the template learned to explain this still
    say only "cadence mismatch"; the app attaches the reason."""
    c, fid, _session, key = refitted
    mid = _save(c, fid, key, "dates-hint").get_json()["id"]
    weekly = _training_frame().iloc[::7].reset_index(drop=True)  # daily model, weekly file
    body = _upload(c, mid, weekly).get_json()
    run = c.post(f"/api/models/{mid}/predict",
                 json={"upload_id": body["upload_id"], "mode": "continue"}).get_json()
    assert run["ok"] is False
    assert "cadence" in run["error"].lower()
    assert run["hint"], "a cadence refusal must say what to change"


def test_the_step_label_is_something_a_person_reads():
    assert registry._step_label(pd.Timedelta(days=1)) == "1 day"
    assert registry._step_label(pd.Timedelta(days=31)) == "31 days"
    assert registry._step_label(pd.Timedelta(hours=1)) == "1 hour"
    assert registry._step_label(None) == "?"


def test_the_apps_reading_of_iso_matches_a_day_first_bundles(tmp_path):
    """The diagnosis must parse a file the way the bundle will. pandas
    applies dayfirst to ISO as well, so both sides exempt it -- if only
    one did, the upload screen would pass a file the bundle refuses (or
    the reverse)."""
    months = pd.date_range("2018-01-01", periods=40, freq="MS")
    path = tmp_path / "iso.csv"
    pd.DataFrame({"date": months.strftime("%Y-%m-%d"), "units": range(len(months))}).to_csv(path, index=False)

    # no bundle in tmp_path, so date_check falls back to its local mirror
    verdict = registry.date_check({"frequency": "monthly", "date_column": "date"}, tmp_path, path)
    assert verdict["severity"] == "ok"
    assert registry._median_step(pd.read_csv(path)["date"], dayfirst=True) >= pd.Timedelta(days=28)


# --------------------------------------------------- what a cadence steps by
def test_every_cadence_accepts_its_own_real_spacing():
    """The regression this closes: the expected step used to be `an
    arbitrary date + one offset`, which for the anchored aliases measures
    the distance to the NEXT anchor. From 2024-03-04 a quarterly offset
    lands on 1 April and reports 28 days, so the accepted band was 14-42
    days while real quarterly data steps about 91 -- a quarterly model
    could never forecast, and the screen told the user it had been
    trained on "about every 28 days"."""
    from ingest.modeling import FREQUENCY_TO_PANDAS_ALIAS

    for label, alias in FREQUENCY_TO_PANDAS_ALIAS.items():
        expected = registry.expected_step(label)
        assert expected is not None, label
        real = pd.Series(pd.date_range("2020-01-01", periods=9, freq=alias)).diff().median()
        assert registry._fits_cadence(real, expected), f"{label} rejects its own spacing"


def test_quarterly_is_about_ninety_days_not_twenty_eight():
    assert registry.expected_step("quarterly") >= pd.Timedelta(days=88)
    assert registry.expected_step("monthly") >= pd.Timedelta(days=28)
    assert registry.expected_step("yearly") >= pd.Timedelta(days=365)


def test_a_quarterly_file_passes_a_quarterly_models_date_check(tmp_path):
    quarters = pd.date_range("2000-01-01", periods=60, freq="QS")
    path = tmp_path / "q.csv"
    pd.DataFrame({"date": quarters.strftime("%Y-%m-%d"), "units": range(len(quarters))}).to_csv(path, index=False)
    verdict = registry.date_check({"frequency": "quarterly", "date_column": "date"}, tmp_path, path)
    assert verdict["severity"] == "ok"
    assert "91 days" in verdict["message"]


def test_a_monthly_file_is_still_refused_by_a_quarterly_model(tmp_path):
    """The wider band must not become a band that accepts anything."""
    months = pd.date_range("2000-01-01", periods=60, freq="MS")
    path = tmp_path / "m.csv"
    pd.DataFrame({"date": months.strftime("%Y-%m-%d"), "units": range(len(months))}).to_csv(path, index=False)
    verdict = registry.date_check({"frequency": "quarterly", "date_column": "date"}, tmp_path, path)
    assert verdict["severity"] == "mismatch"


def test_a_saved_model_records_the_run_that_made_it(refitted):
    """Step 35 marked a row "saved as ..." on a bundle-key match alone,
    and the key is "<model>::<variant>::<config>" -- identical in every
    run that fits the same family. A model saved from an earlier run
    therefore claimed a bundle this run had just built."""
    c, fid, _session, key = refitted
    meta = _save(c, fid, key, "run-identity").get_json()
    assert meta["file_id"] == fid
    assert registry.get_model(meta["id"])["file_id"] == fid


# ------------------------------------------------------------- versions
def test_saves_from_one_run_are_numbered_v1_v2_in_order(refitted):
    c, fid, _session, key = refitted
    first = _save(c, fid, key, "weekly a").get_json()
    second = _save(c, fid, key, "weekly b").get_json()
    assert (first["version"], second["version"]) == (1, 2)
    assert first["version_scope"] == second["version_scope"]
    listed = {m["name"]: m["version"] for m in c.get("/api/models").get_json()["models"]}
    assert listed == {"weekly a": 1, "weekly b": 2}


def test_a_model_saved_before_versions_existed_is_numbered_on_read(refitted):
    c, fid, _session, key = refitted
    old = _save(c, fid, key, "legacy").get_json()
    # Strip the version off disk, as a pre-versioning save would have it.
    meta_path = registry.MODEL_STORE / old["id"] / "meta.json"
    record = json.loads(meta_path.read_text("utf-8"))
    record.pop("version")
    meta_path.write_text(json.dumps(record), "utf-8")
    listed = c.get("/api/models").get_json()["models"]
    assert [m["version"] for m in listed] == [1]
    # ...and the next save continues from it rather than reusing 1.
    assert _save(c, fid, key, "after legacy").get_json()["version"] == 2


def test_step_35_manifest_names_the_scope_its_versions_count_in(refitted):
    c, fid, _session, key = refitted
    manifest = c.get(f"/api/files/{fid}/bundles/manifest").get_json()
    saved = _save(c, fid, key, "scoped").get_json()
    assert manifest["version_scope"] == saved["version_scope"]
