"""Phase A — ingest: Flask backend implementing the real pipeline described
in chats/chat1.md (format detection, encoding/delimiter/header sniffing,
format-specific dataframe reading, the size/emptiness gate, and column-role
inference), plus the HTTP API the frontend wizard talks to.

Run with:  python3 app.py   (serves the frontend too, on http://localhost:8000)
"""
from __future__ import annotations

import csv
import dataclasses
import io
import json
import math
import os
import re
import time
import shutil
import tempfile
import threading
import uuid
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, g, jsonify, request, send_file, send_from_directory
from flask.json.provider import DefaultJSONProvider

import runlog

import jobs
import projects

from ingest import (
    BENCHMARK,
    DEFAULT_DETRENDING_MODE,
    DETRENDING_MODES,
    EARLY_STOP_PATIENCE,
    ELIGIBILITY_THRESHOLDS,
    FAMILY_MODELS,
    FORECAST_STRATEGIES,
    DEFAULT_FORECAST_STRATEGY,
    INNER_TIMEOUT_S,
    KIND_OPTIONS,
    MAX_TRIALS,
    NOT_ELIGIBLE,
    NOT_TUNED,
    OUTLIER_TREATMENTS,
    PROMOTED,
    PROMOTION_MARGIN,
    RECOMMENDED,
    REJECTED,
    DEFAULT_SEARCH_METHOD,
    SEARCH_METHODS,
    SEARCH_SPACE_REFERENCE,
    SUPERSEDED,
    WIDE_SPREAD_MARGIN,
    bias,
    coverage_95,
    evaluate_promotion,
    grid_size,
    is_tunable,
    loses_to_benchmark,
    mae,
    mape,
    mase,
    r2_out_of_sample,
    rmse,
    skill_score,
    smape,
    trial_budget,
    tune_model,
    analyze_target_over_time,
    apply_detrending,
    apply_provenance,
    assess_seasonality,
    build_column_profiles,
    build_decision_profile,
    build_shortlist,
    select_shortlist,
    chronological_split,
    classify_known_ahead_columns,
    clean_features,
    compare_under_both_assumptions,
    compute_missingness,
    compute_series_stats,
    decompose_trend_seasonal,
    detect_encoding,
    detect_feature_outliers,
    detect_format,
    detect_header_row,
    detect_header_row_excel,
    detect_outliers,
    diagnose_intermittency,
    estimate_feature_count,
    evaluate_gate,
    evaluate_model_eligibility,
    evaluate_provenance,
    aggregate_fold_metrics,
    evaluate_fold,
    fit_forecast_arima,
    fit_forecast_croston,
    fit_forecast_ets,
    fit_forecast_ml_direct,
    fit_forecast_ml_recursive,
    fit_forecast_prophet,
    fit_forecast_sarima,
    fit_forecast_seasonal_naive,
    fit_forecast_tsb,
    CONFIG_NAMES,
    refit_one,
    preprocessing_document,
    build_bundle,
    build_multi_bundle,
    bundle_filename,
    generate_calendar_features,
    generate_exogenous_features,
    generate_holiday_features,
    generate_rolling_expanding_diff_features,
    generate_rolling_folds,
    generate_target_lag_features,
    in_sample_mae_naive,
    infer_roles,
    infer_seasonal_period,
    list_series_options,
    missingness_indicator_needed,
    plan_boolean_feature_imputation,
    plan_categorical_feature_imputation,
    plan_datetime_feature_imputation,
    plan_numeric_feature_imputation,
    plan_target_imputation,
    profile_features,
    prune_features,
    prune_vif,
    read_dataframe,
    read_raw_preview,
    rolling_windows_for,
    run_cleaning_pipeline,
    select_features,
    sniff_delimiter,
    base_target_lags,
    target_lag_plan,
    temporal_aggregation_check,
    variance_stabilisation,
    winsorize_confirmed_errors,
)
from ingest.clean import date_field_order
from ingest.global_model import (GLOBAL_FAMILY, GLOBAL_MODEL, PooledFitCache, SeriesBlock,
                                 contributing, fit_forecast_global, series_scale)
from ingest import registry
from ingest.freq import horizon_to_periods, suggested_m_for, units_for_cadence
from ingest.metrics import LOW_EVIDENCE_POINTS, paired_skill
from ingest.metrics import mse as paired_mse
from ingest.split import DEFAULT_N_FOLDS, SplitTooSmall, min_eval_points
from ingest.impute import (
    IMPUTATION_STRATEGIES,
    apply_feature_imputer,
    feature_kind,
    fit_feature_imputer,
)
from ingest.modeling import FREQUENCY_TO_PANDAS_ALIAS, ForecastResult
from ingest.variance import (
    DEFAULT_TRANSFORM_MODE,
    TRANSFORM_MODES,
    apply_transform,
    back_transform_forecast,
    fit_transform_spec,
    forced_transform_spec,
    transformed_space_sigma2,
)
from ingest.modeling import _fit_feature_scaler
from ingest.modeling import linear_params
# The pooled fitter is handed these rather than importing them, so the
# leakage tests can drive it with a recording stub and assert on what each
# series was passed. See ingest/global_model.py.
from ingest.modeling import _build_ml_features, _make_ml_estimator, _oos_resid_std
from ingest.hybrid import HYBRID_VARIANT, fit_trend as fit_hybrid_trend, future_trend, trend_for_dates
from ingest import ensemble as ens
from ingest import online
from ingest import decision
from ingest import hierarchy as hier
from ingest import staffing
from ingest.bundle import build_ensemble_bundle
from ingest.intervals import band as interval_band, calibrate as calibrate_intervals, coverage as interval_coverage, pinball

# The pooled model's estimator. A gradient-boosted tree is what global
# models are in practice, and the family is fixed rather than offered as a
# choice: the linear family fits a per-series scaler inside the feature
# builder, so its columns could not be stacked across series.
GLOBAL_ESTIMATOR = "XGBoost"

# The per-series ML families. Order is the shortlist's, not a ranking.
ML_MODELS = ("Linear/Ridge/Lasso", "RandomForest", "XGBoost", "LightGBM", "CatBoost")

# What the pooled model may be built from. Trees only: the linear family
# fits a per-series scaler inside the feature builder, so its columns
# cannot be stacked across series.
POOLED_ESTIMATORS = ("XGBoost", "LightGBM", "CatBoost")
# The gate's variant label -> the estimator it means.
POOLED_ESTIMATOR_BY_VARIANT = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "catboost": "CatBoost"}
POOLED_ESTIMATORS_BY_LABEL = tuple(POOLED_ESTIMATOR_BY_VARIANT)
from ingest.profile import _select_series, resolve_series_key

try:
    import holidays as holidays_lib
except ImportError:  # pragma: no cover
    holidays_lib = None

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
TEMP_ROOT = Path(tempfile.mkdtemp(prefix="ingest_wizard_"))
DEFAULT_SEASONAL_PERIOD = 12
SNIFF_SAMPLE_CHARS = 20_000
RAW_PREVIEW_LINES = 10

class _FiniteJSONProvider(DefaultJSONProvider):
    """Emit `null` for a non-finite number instead of bare `NaN`.

    Python's JSON encoder writes `NaN`, `Infinity` and `-Infinity`
    unquoted. No JSON parser is required to accept those, and the
    browser's does not: `JSON.parse` throws outright. So one non-finite
    metric anywhere in a response made the WHOLE response unreadable to
    the client.

    That is the difference between a clean file and a dirty one. A series
    carrying -999 sentinels and extreme outliers produces degenerate folds
    -- a benchmark error of zero gives MASE = inf, an all-zero window
    gives sMAPE = NaN -- and the fit result then could not be parsed at
    all, while the same endpoint on a clean file worked perfectly. The
    symptom was never in the metric; it was the entire run becoming
    invisible to the browser the moment one number went non-finite.

    `null` is what the screens already render as an absent metric, so
    nothing downstream has to change.
    """

    @staticmethod
    def _finite(o, path="", found=None):
        if isinstance(o, float):
            if math.isfinite(o):
                return o
            if found is not None:
                found.append(f"{path or '<root>'}={o}")
            return None
        if isinstance(o, dict):
            return {k: _FiniteJSONProvider._finite(v, f"{path}.{k}" if path else str(k), found)
                    for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_FiniteJSONProvider._finite(v, f"{path}[{i}]", found)
                    for i, v in enumerate(o)]
        # pandas' own missing markers. `pd.NA` and `NaT` are neither float
        # nor numpy scalars and have no `.item()`, so they would otherwise
        # reach the encoder and raise.
        if o is None:
            return None
        try:
            if o is pd.NA or o is pd.NaT:
                return None
        except Exception:  # noqa: BLE001
            pass
        # numpy scalars. float64 subclasses float and is caught above, but
        # bool_, int64 and float32 do not, so ask them directly.
        #
        # This used to unwrap the value and then THROW IT AWAY --
        # `... if isinstance(v, float) else o` returned the original numpy
        # scalar for everything that was not a float, so a numpy bool went
        # to the encoder untouched and raised "Object of type bool is not
        # JSON serializable" (numpy 2 calls `np.bool_` simply `bool`,
        # which makes that message read like nonsense). It only surfaced
        # once flag columns began being coerced to a real boolean dtype:
        # before that a 0/1 promo column was float64 and slipped through
        # the branch above.
        if hasattr(o, "item") and not isinstance(o, (str, bytes)):
            try:
                return _FiniteJSONProvider._finite(o.item(), path, found)
            except Exception:  # noqa: BLE001
                return o
        return o

    def dumps(self, obj, **kwargs):
        found: list[str] = []
        cleaned = self._finite(obj, "", found)
        if found:
            # Not an error in itself -- a degenerate fold legitimately
            # yields inf or NaN -- but this is the exact thing that made a
            # whole response unreadable before this class existed, so it
            # gets named, with the path to each one.
            runlog.warn("non-finite values sent as null (%d): %s",
                        len(found), ", ".join(found[:8]))
        return super().dumps(cleaned, **kwargs)


app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
app.json = _FiniteJSONProvider(app)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB
# A request that crashes (HTTP 500) is reported by Flask on `app.logger`,
# which only reached the terminal -- the one failure the run log exists for
# was the one it never held.
runlog.attach_file(app.logger)

# In-memory session store: prototype-grade, one process. Real deployment
# would move this to a job/object store keyed the same way.
SESSIONS: dict[str, dict] = {}


def asdict(obj):
    return dataclasses.asdict(obj) if obj is not None else None


def format_size(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} TB"


def jsonable_cell(v):
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, (pd.Timestamp,)):
        return v.isoformat()
    if hasattr(v, "item"):  # numpy scalar
        try:
            return v.item()
        except Exception:
            return str(v)
    if isinstance(v, (list, dict)):
        return v
    return v


def df_preview(df: pd.DataFrame, n: int = 6) -> list[dict]:
    head = df.head(n)
    records = head.to_dict(orient="records")
    return [{k: jsonable_cell(v) for k, v in row.items()} for row in records]


def require_session(file_id: str) -> dict | None:
    session = SESSIONS.get(file_id)
    if session is None:
        # A run inside a project outlives the process: if the server was
        # restarted under an open browser, bring the run back from disk
        # rather than answering "Unknown file_id" to a run that exists.
        session = _restore_project_run(file_id)
    if session is not None:
        _drop_stale_model_results(session)
    return session


# Everything steps 28-35 store. Dropped together whenever an input they were
# computed from changes, so step 34 can never refit -- and step 35 never
# export -- a configuration whose hyperparameters and test score came from
# a different split, different cleaned data or different Phase E decisions.
# The user's own tick-box preferences (tune_selection, carry_selection,
# eligibility_selection) are kept: they are choices, not results.
_MODEL_RESULT_KEYS = (
    "fit_all", "fit_all_job", "fit_jobs", "fit_results",
    "tune_all", "tune_all_job", "tune_jobs", "tune_results", "panel_tune_results",
    "refit_jobs", "refit_results", "refit_state", "panel_refit_failed", "panel_refit_job",
    "hierarchy_result", "hierarchy_job",
    "download_selection", "force_enabled",
)


def _upstream_fingerprint(session: dict) -> str | None:
    """What every Phase G result depends on, in resolved form, so a save
    that changes nothing (or only spells a default out) is not a change."""
    if session.get("cleaned_df") is None or not session.get("confirmed"):
        return None
    import json
    parts = {
        "confirmed": session.get("confirmed"),
        "cleaned": session.get("cleaned_token"),
        "split": _split_params(session),
        "provenance": session.get("provenance_decisions") or {},
        "imputation": session.get("imputation_decisions") or {},
        "outliers": session.get("outlier_decisions") or {},
        "eligibility": _eligibility_config(session),
        "features": _features_config(session),
        "pooled": _pooled_config(session),
        "pooled_features": _pooled_features_config(session),
        "layers": _layers_config(session),
    }
    return json.dumps(parts, sort_keys=True, default=str)


def _drop_stale_model_results(session: dict) -> None:
    try:
        fp = _upstream_fingerprint(session)
    except Exception as exc:  # noqa: BLE001 - never fail a request over this
        runlog.warn("upstream fingerprint failed: %s", exc)
        return
    if fp is None:
        return
    previous = session.get("_upstream_fp")
    session["_upstream_fp"] = fp
    if previous is None or previous == fp:
        return
    # A new generation: any job started before this point is now fitting
    # against inputs that no longer exist, and must not store its result.
    session["_results_epoch"] = int(session.get("_results_epoch", 0)) + 1
    dropped = [k for k in _MODEL_RESULT_KEYS if session.pop(k, None) is not None]
    if dropped:
        runlog.note("earlier step changed; dropped stale model results: %s", ", ".join(dropped))
        try:
            g.model_results_dropped = True
        except RuntimeError:  # outside a request (a job thread)
            pass


def _restore_project_run(file_id: str, project_id: str | None = None) -> dict | None:
    project_id = project_id or projects.find_run(file_id)
    if not project_id:
        return None
    try:
        session = projects.load_session(project_id, file_id)
    except Exception as exc:  # noqa: BLE001 - the caller reports it as missing
        runlog.warn("run %s: could not be restored: %s", file_id, exc)
        return None
    SESSIONS[file_id] = session
    runlog.note("run %s restored from project %s", file_id, project_id)
    return session


_RUN_PATH = re.compile(r"^/api/files/([A-Za-z0-9]+)/")


@app.after_request
def _save_project_run(response):
    """Queue a save of the run this request touched, if it is in a project.

    Status polls are skipped while their job is still running -- they fire
    every second or two and change nothing -- but not the poll that sees a
    job finish, because that is the one that copies its result into the
    session."""
    m = _RUN_PATH.match(request.path)
    if not m or response.status_code >= 400:
        return response
    session = SESSIONS.get(m.group(1))
    if not session or not session.get("_project"):
        return response
    if request.path.endswith("/status"):
        body = response.get_json(silent=True) or {}
        if body.get("status") == "running":
            return response
    projects.schedule_save(session)
    return response


def _save_after_job(fn, args):
    for arg in args:
        if isinstance(arg, dict) and arg.get("_project"):
            projects.schedule_save(arg)
            return


jobs.AFTER_JOB.append(_save_after_job)


def _stamp_job(job, args):
    """Record which results generation a job was started under."""
    for arg in args:
        if isinstance(arg, dict) and "confirmed" in arg:
            job.results_epoch = int(arg.get("_results_epoch", 0))
            return


jobs.BEFORE_JOB.append(_stamp_job)

STALE_JOB_MESSAGE = ("An earlier step changed while this was running, so its results describe "
                     "settings that no longer apply. Start it again.")


def _job_is_current(session: dict, job) -> bool:
    epoch = getattr(job, "results_epoch", None)
    return epoch is None or epoch == int(session.get("_results_epoch", 0))


def _job_status(session: dict, job) -> dict:
    """jobs.job_status_json, except a finished job from an older results
    generation reports an error instead of handing back -- and getting
    stored -- results computed under settings the user has since changed."""
    result = jobs.job_status_json(job)
    if result["status"] == "done" and not _job_is_current(session, job):
        result.pop("result", None)
        result["status"] = "error"
        result["error"] = STALE_JOB_MESSAGE
    return result


@app.after_request
def _flag_dropped_model_results(response):
    """Re-check AFTER the route ran, so the request that changed an earlier
    step is the one that drops the stale Phase G results -- and tells the
    browser, via a header, to drop its own copies too. Registered after
    _save_project_run, so it runs BEFORE it (Flask runs these in reverse):
    a saved run never holds results the next load would discard."""
    m = _RUN_PATH.match(request.path)
    session = SESSIONS.get(m.group(1)) if m else None
    if session is not None:
        _drop_stale_model_results(session)
    if getattr(g, "model_results_dropped", False):
        response.headers["X-Model-Results-Dropped"] = "1"
    return response


def error(message: str, status: int = 400, detail: dict | None = None):
    # Every refusal, with the path that produced it. A 404 for a lost
    # session and a 400 for a bad column used to leave no trace at all on
    # the server side -- the only copy was in the JSON the browser
    # fetched, so if that could not be read the reason was simply gone.
    try:
        runlog.warn("HTTP %s %s — %s", status, request.path, message)
    except Exception:  # noqa: BLE001 - called outside a request context
        pass
    body = {"error": message}
    if detail:
        body["detail"] = detail
    return jsonify(body), status


# --------------------------------------------------------------------------
# Step 1 (+ a head start on step 2): upload, detect format, sniff parse
# settings so the "parse settings" screen can render pre-filled.
# --------------------------------------------------------------------------
@app.get("/api/run-log")
def get_run_log():
    """The tail of the runtime log, so a failed run can be sent on without
    shell access to the machine it ran on."""
    try:
        lines = int(request.args.get("lines", 400))
    except (TypeError, ValueError):
        lines = 400
    lines = max(1, min(lines, 5000))
    path = runlog.LOG_PATH
    if not path.is_file():
        return jsonify({"path": str(path), "lines": [], "note": "no log written yet"})
    try:
        text = path.read_text("utf-8", errors="replace").splitlines()
    except Exception as exc:  # noqa: BLE001
        return error(f"could not read the run log: {exc}", 500)
    return jsonify({"path": str(path), "total_lines": len(text), "lines": text[-lines:]})


def _safe_upload_name(name: str) -> str:
    """The client's filename reduced to a bare name inside the upload folder.

    It arrives from the browser and was joined onto the folder as-is, so a
    name like `../../app.py` wrote outside it. Directory parts and Windows'
    `:` (drive letters, alternate streams) are dropped; the original name is
    still what the screens show."""
    base = re.split(r"[\\/]", name or "")[-1].replace(":", "_").strip()
    return base if base not in ("", ".", "..") else "upload"


@app.post("/api/files")
def upload_file():
    if "file" not in request.files:
        return error("No file uploaded (expected multipart field 'file').")
    f = request.files["file"]
    if not f.filename:
        return error("No file selected.")

    file_id = uuid.uuid4().hex[:12]
    # Inside a project the upload lives with the run, so the run survives
    # a restart; outside one it is scratch, as before.
    project_id = (request.form.get("project_id") or "").strip() or None
    if project_id and projects.get_project(project_id) is None:
        return error("Unknown project.", 404)
    folder = projects.new_run_dir(project_id, file_id) if project_id else TEMP_ROOT / file_id
    folder.mkdir(parents=True, exist_ok=True)
    save_path = folder / _safe_upload_name(f.filename)
    f.save(save_path)
    size_bytes = save_path.stat().st_size

    fmt = detect_format(save_path, f.filename)

    settings = {
        "format": fmt.format,
        "encoding": None,
        "delimiter": None,
        "header_row": 0,
        "sheet_name": None,
    }
    raw_preview_rows: list[list[str]] = []
    encoding_guess = None
    delimiter_guess = None
    header_guess_dict = {"header_row": 0, "junk_rows": 0}
    sheet_names: list[str] = []
    sheet_row_counts: dict[str, int] = {}

    try:
        if fmt.format == "delimited":
            encoding_guess = detect_encoding(save_path)
            settings["encoding"] = encoding_guess.encoding
            with open(save_path, "r", encoding=encoding_guess.encoding, errors="replace") as fh:
                sample_text = fh.read(SNIFF_SAMPLE_CHARS)
            delimiter_guess = sniff_delimiter(sample_text)
            settings["delimiter"] = delimiter_guess.delimiter

            raw = read_raw_preview(save_path, encoding_guess.encoding, n_lines=RAW_PREVIEW_LINES)
            header_guess = detect_header_row(raw.lines, delimiter_guess.delimiter)
            settings["header_row"] = header_guess.header_row
            header_guess_dict = dataclasses.asdict(header_guess)
            for line in raw.lines:
                try:
                    cells = next(csv.reader([line], delimiter=delimiter_guess.delimiter))
                except csv.Error:
                    cells = [line]
                raw_preview_rows.append(cells)

        elif fmt.format in ("xlsx", "xls"):
            engine = "openpyxl" if fmt.format == "xlsx" else None
            xl = pd.ExcelFile(save_path, engine=engine)
            sheet_names = xl.sheet_names
            probe_sheet = sheet_names[0]
            header_guess = detect_header_row_excel(save_path, probe_sheet)
            header_guess_dict = dataclasses.asdict(header_guess)

            for name in sheet_names:
                try:
                    probe = xl.parse(name, header=None, dtype=str)
                    sheet_row_counts[name] = max(0, len(probe) - header_guess.header_row - 1)
                except Exception:
                    sheet_row_counts[name] = 0
            chosen_sheet = max(sheet_row_counts, key=sheet_row_counts.get) if sheet_row_counts else probe_sheet
            settings["sheet_name"] = chosen_sheet
            settings["header_row"] = header_guess.header_row

            raw = pd.read_excel(
                save_path, sheet_name=chosen_sheet, header=None, dtype=str, nrows=RAW_PREVIEW_LINES
            ).fillna("")
            raw_preview_rows = raw.astype(str).values.tolist()

        elif fmt.format == "json":
            encoding_guess = detect_encoding(save_path)
            settings["encoding"] = encoding_guess.encoding
            raw = read_raw_preview(save_path, encoding_guess.encoding, n_lines=RAW_PREVIEW_LINES)
            raw_preview_rows = [[line] for line in raw.lines]

        elif fmt.format == "parquet":
            pq = pd.read_parquet(save_path)
            raw_preview_rows = [list(pq.columns.astype(str))] + pq.head(5).astype(str).values.tolist()

    except Exception as exc:  # detection/sniffing failure shouldn't 500 — surface it
        fmt.warnings.append(f"Couldn't fully sniff parse settings: {exc}")

    SESSIONS[file_id] = {
        "path": save_path,
        "filename": f.filename,
        "size_bytes": size_bytes,
        "format_detection": fmt,
        "settings": settings,
        "df": None,
        "gate_result": None,
        "seasonal_period": DEFAULT_SEASONAL_PERIOD,
        "role_suggestions": None,
        "confirmed": None,
    }
    if project_id:
        SESSIONS[file_id]["_project"] = {"project_id": project_id, "file_id": file_id}
        projects.register_run(project_id, file_id, f.filename, format_size(size_bytes))
        projects.save_session(SESSIONS[file_id])

    return jsonify(
        {
            "file_id": file_id,
            "project_id": project_id,
            "filename": f.filename,
            "size_bytes": size_bytes,
            "size_label": format_size(size_bytes),
            "format": dataclasses.asdict(fmt),
            "settings": settings,
            "encoding_guess": asdict(encoding_guess),
            "delimiter_guess": asdict(delimiter_guess),
            "header_guess": header_guess_dict,
            "sheet_names": sheet_names,
            "sheet_row_counts": sheet_row_counts,
            "raw_preview": raw_preview_rows,
        }
    )


# --------------------------------------------------------------------------
# Step 3: read into a dataframe with the (possibly user-edited) settings.
# --------------------------------------------------------------------------
@app.post("/api/files/<file_id>/parse")
def parse_file(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)

    body = request.get_json(silent=True) or {}
    settings = dict(session["settings"])
    for key in ("format", "encoding", "delimiter", "header_row", "sheet_name"):
        if body.get(key) is not None:
            settings[key] = body[key]

    try:
        result = read_dataframe(
            session["path"],
            settings["format"],
            encoding=settings.get("encoding") or "utf-8",
            delimiter=settings.get("delimiter") or ",",
            header_row=int(settings.get("header_row") or 0),
            sheet_name=settings.get("sheet_name"),
        )
    except Exception as exc:
        return error(f"Couldn't read the file with these settings: {exc}")

    df = result.df

    # Best-effort cadence detection from whichever column looks like the
    # date/time index, so the size-gate screen defaults `m` to something
    # sane (e.g. 24 for hourly data) instead of always assuming monthly.
    freq = infer_seasonal_period(df)
    seasonal_period = freq.suggested_m if freq else DEFAULT_SEASONAL_PERIOD

    session["settings"] = settings
    session["df"] = df
    session["seasonal_period"] = seasonal_period
    session["gate_result"] = None
    session["role_suggestions"] = None
    session["confirmed"] = None

    rows, cols = df.shape

    return jsonify(
        {
            "file_id": file_id,
            "rows": rows,
            "cols": cols,
            "columns": [str(c) for c in df.columns],
            "preview": df_preview(df, 6),
            "sheet_names": result.sheet_names,
            "sheet_row_counts": result.sheet_row_counts,
            "chosen_sheet": result.chosen_sheet,
            "settings": settings,
            "warnings": result.warnings,
            "frequency": {
                "has_time": freq.has_time if freq else False,
                "label": freq.label if freq else "unknown",
                "suggested_seasonal_period": seasonal_period,
            },
        }
    )


# --------------------------------------------------------------------------
# Step 4: size / emptiness gate.
# --------------------------------------------------------------------------
@app.post("/api/files/<file_id>/gate")
def gate_file(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    if session.get("df") is None:
        return error("Parse the file first.")

    body = request.get_json(silent=True) or {}
    m = int(body.get("seasonal_period") or session.get("seasonal_period") or DEFAULT_SEASONAL_PERIOD)
    session["seasonal_period"] = m

    result = evaluate_gate(session["df"], m)
    session["gate_result"] = result

    return jsonify(
        {
            "passed": result.passed,
            "rows": result.rows,
            "cols": result.cols,
            "floor": result.floor,
            "seasonal_period": result.seasonal_period,
            "checks": [dataclasses.asdict(c) for c in result.checks],
            "message": result.message,
        }
    )


# --------------------------------------------------------------------------
# Step 5: column role inference + series stats.
# --------------------------------------------------------------------------
@app.get("/api/files/<file_id>/roles")
def get_roles(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    df = session.get("df")
    if df is None:
        return error("Parse the file first.")

    m = int(request.args.get("seasonal_period") or session.get("seasonal_period") or DEFAULT_SEASONAL_PERIOD)
    suggestions = infer_roles(df)
    session["role_suggestions"] = suggestions
    floor = max(10, 2 * m)
    stats = compute_series_stats(df, suggestions.date_column, suggestions.group_keys, floor)

    return jsonify(
        {
            "columns": [dataclasses.asdict(c) for c in suggestions.columns],
            "date_column": suggestions.date_column,
            "target_column": suggestions.target_column,
            "target_alternate": suggestions.target_alternate,
            "group_keys": suggestions.group_keys,
            "regressors": suggestions.regressors,
            "has_time": suggestions.has_time,
            "frequency_label": suggestions.frequency_label,
            "suggested_seasonal_period": suggestions.suggested_seasonal_period,
            "series_stats": dataclasses.asdict(stats),
        }
    )


@app.post("/api/files/<file_id>/series")
def recompute_series(file_id):
    """Live recompute of series stats as the user edits date/group-key
    selection in the roles screen, before confirming."""
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    df = session.get("df")
    if df is None:
        return error("Parse the file first.")

    body = request.get_json(silent=True) or {}
    date_column = body.get("date_column")
    group_keys = body.get("group_keys") or []
    m = int(body.get("seasonal_period") or session.get("seasonal_period") or DEFAULT_SEASONAL_PERIOD)
    floor = max(10, 2 * m)

    stats = compute_series_stats(df, date_column, group_keys, floor)
    return jsonify(dataclasses.asdict(stats))


@app.post("/api/files/<file_id>/confirm")
def confirm_roles(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    df = session.get("df")
    if df is None:
        return error("Parse the file first.")

    body = request.get_json(silent=True) or {}
    date_column = body.get("date_column")
    target_column = body.get("target_column")
    group_keys = body.get("group_keys") or []
    regressors = body.get("regressors") or []

    problems = []
    if not date_column or date_column not in df.columns:
        problems.append("Pick exactly one date column.")
    if not target_column or target_column not in df.columns:
        problems.append("Pick exactly one numeric target column.")
    if target_column and date_column and target_column == date_column:
        problems.append("Target and date must be different columns.")
    overlap = set(group_keys) & set(regressors)
    if overlap:
        problems.append(f"Columns can't be both a group key and a regressor: {', '.join(sorted(overlap))}.")
    if problems:
        return error(" ".join(problems))

    m = int(session.get("seasonal_period") or DEFAULT_SEASONAL_PERIOD)
    floor = max(10, 2 * m)
    stats = compute_series_stats(df, date_column, group_keys, floor)

    confirmed = {
        "date_column": date_column,
        "target_column": target_column,
        "group_keys": group_keys,
        "regressors": regressors,
        "series_stats": dataclasses.asdict(stats),
    }
    session["confirmed"] = confirmed
    return jsonify(confirmed)


# --------------------------------------------------------------------------
# Phase B (steps 6-9): structural cleaning — dtype coercion, duplicates,
# sort/index/asfreq, truncate the incomplete final period. None of these
# learn from the data, so they run on the whole confirmed dataset.
# --------------------------------------------------------------------------
def _cleaning_report_json(report, include_final_preview: bool = False) -> dict:
    coercion, dup, freq, trunc = report.coercion, report.duplicates, report.frequency, report.truncate
    rows, cols = report.final_df.shape
    out = {
        "coercion": {
            "entries": [dataclasses.asdict(e) for e in coercion.entries],
            "dropped_columns": coercion.dropped_columns,
            "outstanding_blocking": coercion.outstanding_blocking,
            "kind_options": KIND_OPTIONS,
        },
        "duplicates": {
            "identical_dropped": dup.identical_dropped,
            "rows_before_agg": dup.rows_before_agg,
            "rows_after_agg": dup.rows_after_agg,
            "had_group_duplicates": dup.had_group_duplicates,
            "agg_plan": dup.agg_plan,
            "group_keys": dup.group_keys,
        },
        "frequency": {
            "alias": freq.alias,
            "label": freq.label,
            "agreement": freq.agreement,
            "is_irregular": freq.is_irregular,
            "missing_periods": freq.missing_periods,
            "coverage_start": freq.coverage_start,
            "coverage_end": freq.coverage_end,
            "recent_bars": freq.recent_bars,
            "oversized_groups_skipped": freq.oversized_groups_skipped,
        },
        "truncate": {
            "applied": trunc.applied,
            "last_usable_period": trunc.last_usable_period,
            "elapsed_pct": trunc.elapsed_pct,
            "rows_before": trunc.rows_before,
            "rows_after": trunc.rows_after,
            "series_before": trunc.series_before,
            "series_after": trunc.series_after,
            "today": trunc.today,
            "reason": trunc.reason,
        },
        "outstanding": report.outstanding,
        "final_shape": {"rows": rows, "cols": cols},
    }
    if include_final_preview:
        out["final_preview"] = df_preview(report.final_df, 6)
    return out


def _run_clean(session: dict, body: dict):
    confirmed = session["confirmed"]
    return run_cleaning_pipeline(
        session["df"],
        confirmed["date_column"],
        confirmed["target_column"],
        confirmed["group_keys"],
        confirmed["regressors"],
        dtype_decisions=body.get("dtype_decisions") or {},
        agg_overrides=body.get("agg_overrides") or {},
        freq_override=body.get("freq_override") or None,
        truncate=body.get("truncate", True),
    )


@app.post("/api/files/<file_id>/clean/preview")
def clean_preview(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    if session.get("df") is None:
        return error("Parse the file first.")
    if not session.get("confirmed"):
        return error("Confirm column roles first.")

    body = request.get_json(silent=True) or {}
    try:
        report = _run_clean(session, body)
    except Exception as exc:
        return error(f"Cleaning failed: {exc}")

    session["cleaning_report"] = report
    return jsonify(_cleaning_report_json(report))


@app.post("/api/files/<file_id>/clean/apply")
def clean_apply(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    if session.get("df") is None:
        return error("Parse the file first.")
    if not session.get("confirmed"):
        return error("Confirm column roles first.")

    body = request.get_json(silent=True) or {}
    try:
        report = _run_clean(session, body)
    except Exception as exc:
        return error(f"Cleaning failed: {exc}")

    if report.outstanding > 0:
        return error(f"{report.outstanding} decision(s) still need to be resolved before applying cleaning.")

    session["cleaning_report"] = report
    session["cleaned_df"] = report.final_df
    # A fresh token per application: re-applying cleaning (even with the
    # same choices) produces a new frame, and everything fitted on the old
    # one is invalidated by _drop_stale_model_results.
    session["cleaned_token"] = uuid.uuid4().hex
    return jsonify(_cleaning_report_json(report, include_final_preview=True))


# --------------------------------------------------------------------------
# Phase C (steps 10-11): profiling and missingness diagnosis. Read-only —
# nothing here fills, clips, or drops anything. Step 11's "decisions" are
# recorded for Phase D to act on, not applied to the data now.
# --------------------------------------------------------------------------
def _require_cleaned(session: dict):
    if session.get("cleaned_df") is None:
        return error("Apply Phase B cleaning first.")
    return None


# The column report's "every series at once" scope. A sentinel rather than
# an empty string because "" is already the key of the ONE series in a
# file with no group keys, and `_select_series` reads an empty key as
# "give me the longest series" -- so the two meanings cannot share a
# value without one of them silently becoming the other.
ALL_SERIES = "__all__"


@app.get("/api/files/<file_id>/profile/columns")
def profile_columns(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err

    confirmed = session["confirmed"]
    freq = session["cleaning_report"].frequency
    df = session["cleaned_df"]
    options = list_series_options(df, confirmed["date_column"], confirmed["group_keys"])

    # Scope. Pooling a panel's numeric columns is not a smaller version of
    # the per-series answer, it is a different quantity: on a file whose
    # series sit at different levels the pooled standard deviation
    # measures the gap BETWEEN series, not variation within any of them
    # (33.3 against a true 6.0 on this project's own three-series
    # fixture), and the pooled IQR whiskers come out so wide that the
    # outlier flag can never fire. Both numbers are honest about the file
    # and misleading about every series in it, so the scope is explicit
    # and the screen says which one is in force.
    #
    # Cardinality is the opposite case -- "20 distinct SKUs" is only true
    # of the whole file -- so pooled stays a first-class choice rather
    # than something to be fixed.
    requested = request.args.get("series")
    pooled = requested is None or requested == ALL_SERIES
    if pooled or not confirmed["group_keys"]:
        scoped, series_key = df, ALL_SERIES
    else:
        scoped = _select_series(df, confirmed["date_column"], confirmed["group_keys"], requested)
        # Asked for, not echoed: a stale key falls back to the longest
        # series, and the screen has to label what it is showing.
        series_key = resolve_series_key(df, confirmed["group_keys"], requested)

    profiles = build_column_profiles(
        scoped,
        confirmed["date_column"], confirmed["target_column"],
        confirmed["group_keys"], confirmed["regressors"],
        freq.alias, freq.label,
    )
    return jsonify({
        "columns": profiles,
        "series_key": series_key,
        "pooled": series_key == ALL_SERIES,
        "rows": int(len(scoped)),
        "available_series": [dataclasses.asdict(o) for o in options],
    })


@app.get("/api/files/<file_id>/profile/target")
def profile_target(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err

    confirmed = session["confirmed"]
    series_key = request.args.get("series") or None
    result = analyze_target_over_time(
        session["cleaned_df"], confirmed["date_column"], confirmed["target_column"],
        confirmed["group_keys"], series_key,
        # the cadence's default m, so the level-shift scan can remove the
        # seasonal profile before testing for a step (the user has not
        # picked a seasonal period yet at step 10)
        seasonal_period=int(getattr(getattr(session.get("report"), "frequency", None), "suggested_m", 1) or 1),
    )
    return jsonify(result)


def _profile_decisions(session: dict, series_key: str) -> dict:
    """Step 11's answers for one scope.

    These are recorded for the record and read back onto the screen;
    nothing downstream branches on them today. That is exactly why making
    them per-series is safe to do now rather than later -- there is no
    consumer whose shape has to change with them."""
    store = session.get("profile_decisions") or {}
    # A session that recorded decisions under the old flat {column:
    # decision} shape keeps them, read as the pooled scope.
    if store and all(not isinstance(v, dict) for v in store.values()):
        return dict(store) if series_key == ALL_SERIES else {}
    return dict(store.get(series_key) or {})


@app.get("/api/files/<file_id>/profile/missingness")
def profile_missingness(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err

    confirmed = session["confirmed"]
    df = session["cleaned_df"]
    options = list_series_options(df, confirmed["date_column"], confirmed["group_keys"])

    # Same scoping as step 10, and for a sharper reason: pooled
    # missingness does not merely blur, it can hide the finding outright.
    # A regressor absent for one of twenty series reads as 5% missing
    # file-wide -- "isolated nulls, safe to interpolate" -- when for that
    # one series it is a total outage and the column is unusable.
    requested = request.args.get("series")
    pooled = requested is None or requested == ALL_SERIES
    if pooled or not confirmed["group_keys"]:
        scoped, series_key = df, ALL_SERIES
    else:
        scoped = _select_series(df, confirmed["date_column"], confirmed["group_keys"], requested)
        series_key = resolve_series_key(df, confirmed["group_keys"], requested)

    findings = compute_missingness(
        scoped, confirmed["date_column"], confirmed["target_column"],
        confirmed["group_keys"], confirmed["regressors"],
    )
    recorded = _profile_decisions(session, series_key)
    return jsonify({
        "findings": [{**dataclasses.asdict(f), "decision": recorded.get(f.column)} for f in findings],
        "series_key": series_key,
        "pooled": series_key == ALL_SERIES,
        "rows": int(len(scoped)),
        "available_series": [dataclasses.asdict(o) for o in options],
    })


@app.post("/api/files/<file_id>/profile/record")
def profile_record(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err

    body = request.get_json(silent=True) or {}
    decisions = body.get("decisions") or {}
    # Keyed by series now, like every other decision this app records
    # (outliers, imputation, eligibility). An outage in one SKU is not a
    # statement about the other nineteen, and the single flat map meant
    # answering for one series answered for all of them.
    series_key = request.args.get("series") or (body.get("series") or ALL_SERIES)
    session.setdefault("profile_decisions", {})[series_key] = decisions
    return jsonify({"recorded": len(decisions), "series_key": series_key, "decisions": decisions})


# --------------------------------------------------------------------------
# Phase D (step 12: split) + Phase E (steps 13-18: provenance, intermittency,
# remaining missingness, outliers, variance, seasonality). Every statistic
# from step 14 on is fitted on TRAIN rows only, per the leakage rule locked
# in at step 12 -- see _train_series below, the single place that carves
# out one series' train rows using the resolved (post step-13) target.
# --------------------------------------------------------------------------
DEFAULT_SPLIT_HORIZON = 3


def _split_params(session: dict) -> dict:
    stored = session.get("split_params") or {}
    m = int(stored.get("seasonal_period") or session.get("seasonal_period") or DEFAULT_SEASONAL_PERIOD)
    return {
        "horizon": int(stored.get("horizon") or DEFAULT_SPLIT_HORIZON),
        "seasonal_period": m,
        # The horizon as the user expressed it. Kept alongside the period
        # count so the screen can show both, and so a cadence change
        # re-derives the periods instead of stranding a stale number.
        "horizon_count": int(stored.get("horizon_count") or stored.get("horizon") or DEFAULT_SPLIT_HORIZON),
        "horizon_unit": stored.get("horizon_unit") or "period",
        "test_size": stored.get("test_size"),
        "fold_size": stored.get("fold_size"),
        # None = "not chosen", which lets the split fit as many folds as
        # the file affords rather than asserting four. A number the user
        # typed survives as that number, and is refused if it does not fit.
        "n_folds": int(stored["n_folds"]) if stored.get("n_folds") else None,
    }


def _sorted_unique_dates(session: dict) -> pd.Series:
    df = session["cleaned_df"]
    col = session["confirmed"]["date_column"]
    return pd.Series(pd.to_datetime(df[col]).dropna().drop_duplicates().sort_values().to_numpy())


def _cadence_label(session: dict) -> str:
    report = session.get("cleaning_report")
    return (report.frequency.label if report is not None else "unknown") or "unknown"


def _resolve_horizon(session: dict, count, unit) -> tuple[int, str]:
    """(count, unit) -> periods, with the arithmetic spelled out.

    The original bug was a label that said "months" over a value the
    pipeline read as one period. The explanation string travels with the
    number so the two can never drift apart again."""
    cadence = _cadence_label(session)
    if not unit or unit == "period":
        return max(1, int(count)), f"{int(count)} periods given directly ({cadence} data)"
    if unit not in units_for_cadence(cadence):
        raise ValueError(
            f"{unit!r} is not available for {cadence} data. "
            f"Available: {units_for_cadence(cadence) or ['period']}."
        )
    return horizon_to_periods(int(count), unit, _sorted_unique_dates(session), cadence)


def _horizon_json(session: dict, count: int, unit: str, horizon: int, explain: str) -> dict:
    cadence = _cadence_label(session)
    units = units_for_cadence(cadence)
    return {
        "horizon_count": count,
        "horizon_unit": unit,
        "horizon_periods": horizon,
        "horizon_explain": explain,
        "cadence": cadence,
        # Empty means no calendar unit is honest here (irregular or
        # unrecognised cadence) and the control must ask for periods.
        "available_units": units,
        "units_note": ("" if units else
                       f"{cadence} cadence — no calendar unit has a fixed number of rows behind it here, "
                       f"so the horizon is given in periods (rows)."),
        # m describes the data, it is not a preference. Shown as detected
        # with an override for the cases detection cannot see.
        "seasonal_period_detected": suggested_m_for(cadence),
        # Calendar coverage. `gap_pct` and `observed_frac` both count NaN
        # among rows that EXIST, so a date with no row at all is invisible
        # to them -- a series missing every Friday reports as complete.
        # These three see it: `agreement` is the fraction of inter-row gaps
        # matching the modal cadence (a business-daily file scores ~0.80
        # against 1.00 for calendar-daily, because its Fri->Mon jumps
        # bucket as weekly), and `missing_periods` counts calendar slots
        # with no row.
        **_calendar_coverage(session),
    }


def _calendar_coverage(session: dict) -> dict:
    report = session.get("cleaning_report")
    if report is None or report.frequency is None:
        return {"calendar_coverage": None}
    f = report.frequency
    total = (f.missing_periods or 0)
    return {"calendar_coverage": {
        "gap_agreement": round(float(f.agreement), 3),
        "is_irregular": bool(f.is_irregular),
        "missing_periods": int(total),
        "coverage_start": f.coverage_start,
        "coverage_end": f.coverage_end,
        "note": (
            "Irregular spacing: the gaps between rows do not agree on one cadence, so m "
            "(the cycle length in rows) may not describe a real cycle and every seasonal term "
            "downstream is fitting a pattern the calendar does not support."
            if f.is_irregular else
            (f"{total} calendar period(s) have no row at all. These are invisible to gap_pct and "
             f"observed_frac, which only count NaN among rows that exist."
             if total else "Every calendar period in range has a row.")
        ),
    }}


@app.errorhandler(SplitTooSmall)
def _handle_split_too_small(exc):
    """The evaluation floor is a hard reject by design: a split that cannot
    be scored is not a smaller experiment, it is no experiment. Registered
    once here rather than wrapped around each of the nine call sites, so no
    endpoint can forget it and surface a 500 instead."""
    return error(str(exc), 400, getattr(exc, "detail", None))


def _compute_split(session: dict, horizon: int | None = None, seasonal_period: int | None = None):
    confirmed = session["confirmed"]
    params = _split_params(session)
    h = horizon if horizon is not None else params["horizon"]
    m = seasonal_period if seasonal_period is not None else params["seasonal_period"]
    report = session.get("cleaning_report")
    cadence = getattr(getattr(report, "frequency", None), "label", None)
    return chronological_split(
        session["cleaned_df"], confirmed["date_column"], confirmed["group_keys"], h, m,
        n_folds=params["n_folds"], test_size=params["test_size"], fold_size=params["fold_size"],
        cadence=cadence,
    )


def _split_json(result) -> dict:
    return {
        "horizon": result.horizon,
        "seasonal_period": result.seasonal_period,
        "gate_floor": result.gate_floor,
        "total_periods": result.total_periods,
        "windows": [dataclasses.asdict(w) for w in result.windows],
        "assertion_holds": result.assertion_holds,
        "has_validation_test": result.has_validation_test,
        "n_series": result.n_series,
        "below_gate_count": result.below_gate_count,
        "below_gate_keys": result.below_gate_keys,
        "shortest_series_train_periods": result.shortest_series_train_periods,
        "leakage_note": result.leakage_note,
        # The evaluation window is sized independently of h: h is how far
        # ahead each forecast reaches, eval_size is how many forecasts get
        # scored. Both are reported so the screen never has to imply one
        # from the other.
        "eval_size": result.eval_size,
        "min_eval_points": result.min_eval_points,
        "floor_applied": result.floor_applied,
        "fold_plan": [dataclasses.asdict(f) for f in result.fold_plan],
        "fold_size": result.fold_size,
        "n_folds": result.n_folds,
        "periods_needed": result.periods_needed,
    }


def _resolved_target(session: dict) -> pd.Series:
    """The target after step 13's provenance fill: structural_zero series
    have their gaps filled with 0, everything else (recording_outage, the
    ambiguous default) keeps NaN. Recomputed on demand from the persisted
    decisions rather than cached, so it can never go stale after a
    decision changes."""
    confirmed = session["confirmed"]
    decisions = session.get("provenance_decisions", {})
    return apply_provenance(session["cleaned_df"], confirmed["target_column"], confirmed["group_keys"], decisions)


def _apply_column_winsorization(
    session: dict, series_key: str | None, column: str, dates: pd.Series, values: pd.Series,
    train_mask=None,
) -> pd.Series:
    """A point a user has confirmed as a genuine data error (treatment
    "winsorize", recorded per series+column+date) gets clipped to that
    column's train 1st/99th percentile from here on -- affecting every
    later statistic fitted on this column, not just the outlier table's
    own display. Points marked "keep_as_is" or "holiday_regressor" are
    left untouched: winsorisation is only ever applied to a confirmed
    error, never to a flagged-but-unreviewed point or a real event.

    `train_mask` marks which of `values` are train rows. Callers that pass
    a window wider than train (Phase G hands over train+validation+test)
    must supply it: clipping those later rows is right, but computing the
    clip bounds from them is a leak -- the docstring above has always
    said "train percentile" while the code quietly used whatever it was
    handed."""
    decisions = (session.get("outlier_decisions", {}) or {}).get(series_key or "", {}).get(column, {})
    winsorize_dates = {d for d, t in decisions.items() if t == "winsorize"}
    if not winsorize_dates:
        return values
    date_strs = dates.astype(str)
    confirmed_indices = [i for i, d in date_strs.items() if d in winsorize_dates]
    if not confirmed_indices:
        return values
    bounds_from = values[train_mask] if train_mask is not None else None
    return winsorize_confirmed_errors(values, confirmed_indices, bounds_from=bounds_from)


def _imputation_overrides(session: dict, series_key: str | None) -> dict[str, str]:
    """The user's per-column strategy picks from step 15, for one series.
    Empty means "use the planner's recommendation for every column", which
    is the default state -- an override is a deliberate act, never assumed."""
    return dict((session.get("imputation_decisions", {}) or {}).get(series_key or "", {}))


def _winsorize_indices(session: dict, series_key: str | None, column: str, dates: pd.Series) -> list[int]:
    """Positions in `dates` the user has confirmed are data errors. Split
    out from `_apply_column_winsorization` so Phase G can resolve them once
    and then re-clip per window without re-reading the session each time."""
    decisions = (session.get("outlier_decisions", {}) or {}).get(series_key or "", {}).get(column, {})
    winsorize_dates = {d for d, t in decisions.items() if t == "winsorize"}
    if not winsorize_dates:
        return []
    return [i for i, d in dates.astype(str).items() if d in winsorize_dates]


def _winsorized_for_window(values: pd.Series, confirmed_indices: list[int], train_row_count: int) -> pd.Series:
    """Clip the confirmed data errors in `values`, with the clip bounds
    taken from the first `train_row_count` rows only.

    Refit per window rather than once for the whole run. Fold 1 trains on
    a prefix of what fold 5 trains on, so a single set of bounds computed
    from the widest train window lets rows that are fold 1's *validation*
    set the clip applied inside fold 1's own training data -- small, and
    only live once a point has actually been confirmed as an error, but
    the same class of leak as fitting a scaler on everything."""
    if not confirmed_indices:
        return values
    return winsorize_confirmed_errors(
        values, confirmed_indices, bounds_from=values.iloc[:max(0, train_row_count)]
    )


def _series_train_frame(session: dict, series_key: str | None) -> pd.DataFrame:
    """One series' TRAIN rows, all columns. Step 15 plans imputation from
    these because the fitters impute each series from its own train rows
    (fit_feature_imputer on that series' fold); planning from every
    series' rows pooled made the screen describe a different imputer --
    another store's missing rate, another store's median -- than the one
    the model was trained with."""
    confirmed = session["confirmed"]
    df = session["cleaned_df"]
    _, labels = _compute_split(session)
    sub = _select_series(df, confirmed["date_column"], confirmed["group_keys"], series_key)
    return sub[(labels.loc[sub.index] == "train").to_numpy()]


def _train_column_series(session: dict, series_key: str | None, column: str):
    """One series' TRAIN-only (date, values) pair for an arbitrary
    confirmed column (target or regressor) -- the target's own resolved
    (post step-13) series when `column` is the target, a plain numeric
    coercion otherwise. Any recorded winsorize decisions for this
    series+column are applied before returning."""
    confirmed = session["confirmed"]
    df = session["cleaned_df"]
    result, labels = _compute_split(session)
    sub = _select_series(df, confirmed["date_column"], confirmed["group_keys"], series_key)
    sub_labels = labels.loc[sub.index]
    train_mask = (sub_labels == "train").to_numpy()
    dates = sub.loc[train_mask, confirmed["date_column"]].reset_index(drop=True)

    if column == confirmed["target_column"]:
        sub_values = _resolved_target(session).loc[sub.index]
    else:
        sub_values = pd.to_numeric(sub[column], errors="coerce")
    values = sub_values.loc[train_mask].reset_index(drop=True)
    values = _apply_column_winsorization(session, series_key, column, dates, values)
    return dates, values


def _train_series(session: dict, series_key: str | None):
    """The target column's TRAIN-only (date, resolved target) pair -- the
    input every step 14/15/17/18 statistic is fitted on. A thin wrapper
    over _train_column_series for the one column those steps ever look at."""
    return _train_column_series(session, series_key, session["confirmed"]["target_column"])


@app.get("/api/files/<file_id>/series-options")
def get_series_options(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    confirmed = session["confirmed"]
    options = list_series_options(session["cleaned_df"], confirmed["date_column"], confirmed["group_keys"])
    return jsonify({"options": [dataclasses.asdict(o) for o in options]})


# ============================================================== step 12
@app.get("/api/files/<file_id>/split")
def get_split(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    params = _split_params(session)
    count = int(request.args.get("horizon_count") or params["horizon_count"])
    unit = request.args.get("horizon_unit") or params["horizon_unit"]
    try:
        horizon, explain = _resolve_horizon(session, count, unit)
    except ValueError as exc:
        return error(str(exc))
    if request.args.get("horizon"):  # explicit period count wins
        horizon = int(request.args["horizon"])
        explain = f"{horizon} periods given directly"
    seasonal_period = int(request.args.get("seasonal_period") or params["seasonal_period"])
    for key in ("test_size", "fold_size", "n_folds"):
        if request.args.get(key):
            params[key] = int(request.args[key])
    session_view = {**session, "split_params": {**params, "horizon": horizon,
                                                "seasonal_period": seasonal_period}}
    result, _ = _compute_split(session_view, horizon, seasonal_period)
    return jsonify(_split_json(result) | _horizon_json(session, count, unit, horizon, explain))


@app.post("/api/files/<file_id>/split")
def lock_split(file_id):
    """"Lock split →" — persists the horizon/seasonal_period every
    downstream Phase E step will use."""
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    body = request.get_json(silent=True) or {}
    params = _split_params(session)
    count = int(body.get("horizon_count") or params["horizon_count"])
    unit = body.get("horizon_unit") or params["horizon_unit"]
    try:
        horizon, explain = _resolve_horizon(session, count, unit)
    except ValueError as exc:
        return error(str(exc))
    if body.get("horizon"):
        horizon = int(body["horizon"])
        count, unit, explain = horizon, "period", f"{horizon} periods given directly"
    seasonal_period = int(body.get("seasonal_period") or params["seasonal_period"])
    for key in ("test_size", "fold_size", "n_folds"):
        if body.get(key) is not None:
            params[key] = int(body[key]) if body[key] else None

    stored = {"horizon": horizon, "seasonal_period": seasonal_period,
              "horizon_count": count, "horizon_unit": unit,
              "test_size": params["test_size"], "fold_size": params["fold_size"],
              "n_folds": params["n_folds"]}
    # Validate BEFORE persisting: a rejected configuration must not become
    # the stored one, or the next screen loads against a split that raises.
    result, _ = _compute_split({**session, "split_params": stored}, horizon, seasonal_period)
    session["split_params"] = stored
    return jsonify(_split_json(result) | _horizon_json(session, count, unit, horizon, explain))


# --------------------------------------------------------------------------
# One row per series, for the screens that are now tables.
#
# Every one of these numbers was already computable per series -- the
# individual endpoints have returned them since Phase E was built. What
# was missing was a way to get all of them at once: a twenty-series table
# driven by the per-series endpoints would be twenty round trips per
# screen, each recomputing the split and re-deriving the same train rows.
#
# These summaries deliberately carry only what a ROW needs. Opening a
# series still calls that series' own endpoint for the full screen, so
# there is exactly one definition of each statistic and the table can
# never drift from the panel it expands into.
# --------------------------------------------------------------------------
def _diagnostics_row(session: dict, option, m: int) -> dict:
    """Steps 14-18 for one series, at row depth."""
    confirmed = session["confirmed"]
    series_key = option.key or None
    row = {"series_key": option.key, "label": option.label, "rows": option.length,
            "error": None}
    try:
        dates, target = _train_series(session, series_key)
    except Exception as exc:  # noqa: BLE001 -- one bad series must not blank the table
        runlog.get().warning("diagnostics: series %r failed: %s", option.key, exc)
        return {**row, "error": str(exc)}

    diagnosis = diagnose_intermittency(target)
    row["intermittency"] = {
        "label": diagnosis.label, "adi": diagnosis.adi, "cv2": diagnosis.cv2,
        "observed_frac": diagnosis.observed_frac, "low_confidence": diagnosis.low_confidence,
    }

    # 15 -- how many columns have a plan, and how many the user has answered
    overrides = _imputation_overrides(session, series_key)
    row["missing_observations"] = {
        "columns": len(confirmed["regressors"]),
        "answered": sum(1 for c in confirmed["regressors"] if c in overrides),
        "target_missing_pct": round(100 * float(pd.to_numeric(target, errors="coerce").isna().mean()), 1)
        if len(target) else 0.0,
    }

    # 16 -- flagged points across every numeric column, and how many are resolved
    decisions_root = (session.get("outlier_decisions", {}) or {}).get(series_key or "", {})
    flagged = resolved = 0
    max_abs_z = 0.0
    for role, col in [("target", confirmed["target_column"]), *(("regressor", c) for c in confirmed["regressors"])]:
        try:
            col_dates, values = _train_column_series(session, series_key, col)
        except Exception:  # noqa: BLE001
            continue
        label = diagnosis.label if col == confirmed["target_column"] else None
        detected = detect_outliers(values, col_dates, label)
        col_decisions = decisions_root.get(col, {})
        for point in detected.points:
            flagged += 1
            max_abs_z = max(max_abs_z, abs(point.robust_z or 0.0))
            if col_decisions.get(str(point.date)):
                resolved += 1
    row["outliers"] = {"flagged": flagged, "resolved": resolved, "max_abs_z": round(max_abs_z, 2)}

    # 17 and 18
    variance = variance_stabilisation(target, diagnosis.label, seasonal_period=m)
    before = variance.block_test_before
    row["variance"] = {
        "applicable": variance.applicable,
        "accepted": variance.accepted,
        "skip_reason": variance.skip_reason,
        "transform": (variance.transform.kind if variance.transform else None),
        # The slope of block standard deviation against block mean: the
        # one number that says "the spread grows with the level", which is
        # what the whole step is about.
        "slope": round(before.slope, 4) if before else None,
        "significant": bool(before.significant_positive) if before else False,
    }
    seasonality = assess_seasonality(target, m)
    row["seasonality"] = {
        "applicable": seasonality.applicable,
        "strength": seasonality.strength,
        "mode": seasonality.mode,
        "absolute_cv": seasonality.absolute_cv,
        "reason": seasonality.reason,
    }
    return row


@app.get("/api/files/<file_id>/diagnostics/summary")
def diagnostics_summary(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    confirmed = session["confirmed"]
    options = list_series_options(session["cleaned_df"], confirmed["date_column"], confirmed["group_keys"])
    m = _split_params(session)["seasonal_period"]
    provenance = session.get("provenance_decisions", {}) or {}
    rows = []
    for option in options:
        row = _diagnostics_row(session, option, m)
        row["provenance_decision"] = provenance.get(option.key)
        rows.append(row)
    return jsonify({"series": rows, "seasonal_period": m})


@app.get("/api/files/<file_id>/eligibility/summary")
def eligibility_summary(file_id):
    """Steps 19-21 at row depth: what the gate allowed for each series, and
    how much of it the user has kept ticked."""
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    confirmed = session["confirmed"]
    options = list_series_options(session["cleaned_df"], confirmed["date_column"], confirmed["group_keys"])
    selection = session.get("eligibility_selection", {}) or {}
    rows = []
    for option in options:
        series_key = option.key or None
        entry = {"series_key": option.key, "label": option.label, "rows": option.length, "error": None}
        try:
            result, profile, diagnosis = _series_eligibility(session, series_key)
        except Exception as exc:  # noqa: BLE001
            runlog.get().warning("eligibility summary: series %r failed: %s", option.key, exc)
            rows.append({**entry, "error": str(exc)})
            continue
        # The pooled rows are file-wide and live on their own row/screen,
        # exactly as in `get_eligibility`. Counting them here made a series
        # read "16 of 16 selected" while its own gate listed 13.
        competing = [r for r in result.classical_eligible + result.ml_eligible
                     if r["model"] != GLOBAL_MODEL]
        ids = [f"{r['model']}::{r['variant']}" for r in competing]
        chosen = selection.get(option.key)
        if chosen is None:
            chosen = ids              # the default is "everything that may compete"
        rows.append({**entry,
                      "profile": {"label": diagnosis.label, "n": profile.n, "m": profile.m,
                                   "trend_strength": profile.trend_strength,
                                   "seasonal_strength": profile.seasonal_strength,
                                   "n_known_ahead_exog": profile.n_known_ahead_exog},
                      "eligible": len(ids),
                      "selected": len([c for c in chosen if c in ids]),
                      "selected_ids": [c for c in chosen if c in ids],
                      "disqualified": result.disqualified_count,
                      "no_model_eligible": result.no_model_eligible,
                      "branch_summary": result.branch_summary})
    return jsonify({"series": rows})


@app.get("/api/files/<file_id>/features/summary")
def features_summary(file_id):
    """Steps 22-27 at row depth. Phase F is ML-branch only, so a series
    whose eligible set is classical-only comes back marked skipped rather
    than missing -- a table shorter than the panel is the one thing a
    summary screen exists to prevent."""
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    confirmed = session["confirmed"]
    options = list_series_options(session["cleaned_df"], confirmed["date_column"], confirmed["group_keys"])
    selection = session.get("eligibility_selection", {}) or {}
    rows = []
    for option in options:
        series_key = option.key or None
        entry = {"series_key": option.key, "label": option.label, "rows": option.length,
                  "skipped": False, "error": None}
        # A series the user unticked at 19-21 is NOT prepared here.
        #
        # This loop used to run phase F for every series in the file
        # regardless, which is generation plus selection over the whole
        # history -- real work, repeated for series that were never going
        # to be fitted. Unticking five of six series left the screen
        # reporting feature counts for all six and the cost of all six.
        #
        # `None` means untouched, which still means "everything eligible".
        # An explicit empty list is the user having said no.
        chosen = selection.get(option.key or "")
        if chosen is not None and not chosen:
            rows.append({**entry, "skipped": True, "not_running": True,
                          "reason": "unticked on the gate at 19-21 — no features are built for it"})
            continue
        try:
            elig_result, _profile, _diag = _series_eligibility(session, series_key)
            families = [fam for fam, models in FAMILY_MODELS.items()
                        if any(r["model"] in models for r in elig_result.ml_eligible)]
            # Only the families the user actually LEFT ticked need features.
            # A series narrowed to ETS alone is classical for this run even
            # when its gate would have admitted an ML model.
            if chosen is not None:
                picked = {c.split("::")[0] for c in chosen}
                families = [fam for fam in families
                            if any(mdl in picked for mdl in FAMILY_MODELS[fam])]
            if not families:
                rows.append({**entry, "skipped": True,
                              "reason": "no ML model is selected for this series"})
                continue
            # Which SELECTED models put this series in this family. The
            # screen showed a bare "tree" beside a series whose user had
            # picked Naive, ARIMA and XGBoost, with nothing saying that
            # XGBoost is the one asking for features and the other two
            # take none.
            picked_models = ({c.split("::")[0] for c in chosen} if chosen is not None
                             else {r["model"] for r in elig_result.ml_eligible})
            entry["family_models"] = {
                fam: sorted(mdl for mdl in FAMILY_MODELS[fam] if mdl in picked_models)
                for fam in families
            }
            result = _run_phase_f(session, series_key, families[0])
        except Exception as exc:  # noqa: BLE001
            runlog.get().warning("features summary: series %r failed: %s", option.key, exc)
            rows.append({**entry, "error": str(exc)})
            continue
        rows.append({**entry,
                      "family": result["family"],
                      "available_families": families,
                      "generated_count": result["generated_count"],
                      "kept_count": result["kept_count"],
                      "usable_training_rows": result["usable_training_rows"],
                      "ratio": result["ratio"],
                      "linear_reclassification": result["linear_reclassification"]})
    # The pooled model's feature set is PANEL-wide, not per series, so it
    # cannot be a row in the table above -- it gets its own.
    return jsonify({"series": rows, "pooled": _pooled_features_summary(session)})


# ============================================================== step 13
@app.get("/api/files/<file_id>/provenance")
def get_provenance(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    confirmed = session["confirmed"]
    result = evaluate_provenance(session["cleaned_df"], confirmed["target_column"], confirmed["group_keys"])
    decisions = session.get("provenance_decisions", {})
    series = [
        {**dataclasses.asdict(s), "decision": decisions.get(s.key, s.decision)}
        for s in result.series
    ]
    return jsonify({"target_column": result.target_column, "series": series, "decision_options": result.decision_options})


@app.post("/api/files/<file_id>/provenance")
def apply_provenance_decisions(file_id):
    """"Apply semantics →" — structural_zero series get their gaps filled
    with 0 (session["provenance_decisions"] drives _resolved_target from
    here on); everything else keeps NaN."""
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    body = request.get_json(silent=True) or {}
    decisions = body.get("decisions") or {}
    session["provenance_decisions"] = decisions
    return jsonify({"recorded": len(decisions), "decisions": decisions})


# ============================================================== step 14
@app.get("/api/files/<file_id>/intermittency")
def get_intermittency(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    confirmed = session["confirmed"]
    series_key = request.args.get("series") or None
    dates, target = _train_series(session, series_key)
    diagnosis = diagnose_intermittency(target)

    resp = {"series_key": series_key or "", "diagnosis": dataclasses.asdict(diagnosis)}

    decisions = session.get("provenance_decisions", {})
    decision = decisions.get(series_key or "", "ambiguous")
    if decision == "ambiguous":
        raw = pd.to_numeric(target, errors="coerce")
        # target is already the resolved (post step-13) series, which for
        # an ambiguous/default series is the NaN-kept "gaps unknown" view —
        # zero-filling it here gives the second "gaps zero" view for comparison.
        comparison = compare_under_both_assumptions(raw, raw.fillna(0))
        resp["ambiguous_comparison"] = {
            "gaps_unknown": dataclasses.asdict(comparison.gaps_unknown),
            "gaps_zero": dataclasses.asdict(comparison.gaps_zero),
            "labels_differ": comparison.labels_differ,
            "zero_pct_gap": comparison.zero_pct_gap,
        }

    freq_label = session["cleaning_report"].frequency.label
    aggregation = temporal_aggregation_check(dates, target, freq_label, diagnosis)
    resp["aggregation_check"] = dataclasses.asdict(aggregation)
    return jsonify(resp)


# ============================================================== step 15
@app.get("/api/files/<file_id>/missing-observations")
def get_missing_observations(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    confirmed = session["confirmed"]
    series_key = request.args.get("series") or None
    dates, target = _train_series(session, series_key)
    diagnosis = diagnose_intermittency(target)
    is_intermittent = diagnosis.label in ("Intermittent", "Lumpy")
    target_plan = plan_target_imputation(dates, target, is_intermittent)

    train_df = _series_train_frame(session, series_key)
    overrides = _imputation_overrides(session, series_key)
    feature_plans = []
    for col in confirmed["regressors"]:
        series = train_df[col]
        if pd.api.types.is_bool_dtype(series):
            plan, kind = plan_boolean_feature_imputation(series, col), "boolean"
        elif pd.api.types.is_datetime64_any_dtype(series):
            plan, kind = plan_datetime_feature_imputation(series, col, bool(confirmed["group_keys"])), "datetime"
        elif pd.api.types.is_numeric_dtype(series):
            plan, kind = plan_numeric_feature_imputation(series, col), "numeric"
        else:
            plan, kind = plan_categorical_feature_imputation(series, col), "categorical"
        entry = {"kind": kind, **dataclasses.asdict(plan)}
        entry["missingness_indicator_recommended"] = missingness_indicator_needed(series)
        # What the user may pick, what the planner recommends, and what is
        # actually in force. Previously the screen showed only the middle
        # one, and nothing anywhere acted on it.
        entry["options"] = IMPUTATION_STRATEGIES[kind]
        entry["recommended"] = plan.strategy
        entry["chosen"] = overrides.get(col)
        entry["in_force"] = overrides.get(col) or plan.strategy
        feature_plans.append(entry)

    return jsonify(
        {
            "series_key": series_key or "",
            "target_plan": {
                "is_intermittent": target_plan.is_intermittent,
                "short_gap_max": target_plan.short_gap_max,
                "runs": [dataclasses.asdict(r) for r in target_plan.runs],
            },
            "feature_plans": feature_plans,
            "strategies": IMPUTATION_STRATEGIES,
        }
    )


@app.post("/api/files/<file_id>/missing-observations")
def record_imputation_decision(file_id):
    """Step 15's strategy picker. `strategy: null` clears the override and
    hands the column back to the planner's recommendation.

    Only the STRATEGY is recorded, never a fill value: the number is
    recomputed from whichever window is being fitted, so choosing "median"
    picks the statistic, not a constant carried in from the full series."""
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    body = request.get_json(silent=True) or {}
    series_key = body.get("series") or ""
    column = body.get("column")
    strategy = body.get("strategy")
    if not column:
        return error("column is required.")
    if column not in session["confirmed"]["regressors"]:
        return error(f"{column} is not a confirmed regressor.")

    train_df = _series_train_frame(session, series_key or None)
    kind = feature_kind(train_df[column])
    if strategy is not None and strategy not in IMPUTATION_STRATEGIES[kind]:
        return error(f"strategy for a {kind} column must be one of {IMPUTATION_STRATEGIES[kind]}.")

    session.setdefault("imputation_decisions", {}).setdefault(series_key, {})
    if strategy is None:
        session["imputation_decisions"][series_key].pop(column, None)
    else:
        session["imputation_decisions"][series_key][column] = strategy
    return jsonify({"recorded": True, "series": series_key, "column": column,
                    "strategy": strategy, "kind": kind})


# ============================================================== step 16
@app.get("/api/files/<file_id>/outliers")
def get_outliers(file_id):
    """Runs outlier detection on every confirmed numeric column (target +
    regressors), not just the target -- a wide file can flag many points
    across many columns, so the response is grouped one entry per column
    rather than one flat list, and the frontend shows a collapsed summary
    row per column that expands to that column's own points on demand."""
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    series_key = request.args.get("series") or None
    confirmed = session["confirmed"]
    decisions_root = (session.get("outlier_decisions", {}) or {}).get(series_key or "", {})

    # Intermittency is a property of the target's demand pattern -- only
    # the target gets routed to the intermittent-aware path (zero periods
    # excluded, a higher threshold); every regressor always uses the
    # standard path regardless of the target's label.
    target_dates, target_values = _train_column_series(session, series_key, confirmed["target_column"])
    target_diag = diagnose_intermittency(target_values)

    columns_out = []
    for role, col in [("target", confirmed["target_column"]), *(("regressor", c) for c in confirmed["regressors"])]:
        if col == confirmed["target_column"]:
            dates, values, label = target_dates, target_values, target_diag.label
        else:
            dates, values = _train_column_series(session, series_key, col)
            label = None
        result = detect_outliers(values, dates, label)

        col_decisions = decisions_root.get(col, {})
        points = []
        for p in result.points:
            point = dataclasses.asdict(p)
            point["treatment"] = col_decisions.get(p.date)
            points.append(point)
        resolved_count = sum(1 for t in col_decisions.values() if t == "winsorize")
        max_abs_z = max((abs(p["robust_z"]) for p in points), default=0.0)

        columns_out.append(
            {
                "column": col,
                "role": role,
                "method": result.method,
                "median": result.median,
                "mad": result.mad,
                "threshold": result.threshold,
                "note": result.note,
                "points": points,
                "flagged_count": len(points),
                "resolved_count": resolved_count,
                "max_abs_z": round(max_abs_z, 2),
            }
        )

    return jsonify(
        {
            "series_key": series_key or "",
            "intermittency_label": target_diag.label,
            "treatments": OUTLIER_TREATMENTS,
            "columns": columns_out,
        }
    )


@app.post("/api/files/<file_id>/outliers")
def record_outlier_treatment(file_id):
    """Records what a human decided about one or more flagged points in
    one column -- pass `date` for a single point or `dates` for a bulk
    selection, applied identically either way. "winsorize" is the only
    treatment that changes the data (clipped to that column's train
    1st/99th percentile from here on, feeding every later step) --
    "keep_as_is" and "holiday_regressor" just annotate the point; a real
    event needs a holiday regressor/intervention dummy in modeling, not a
    transform here."""
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    body = request.get_json(silent=True) or {}
    series_key = body.get("series") or ""
    column = body.get("column")
    dates = body.get("dates")
    if dates is None:
        dates = [body["date"]] if body.get("date") else []
    treatment = body.get("treatment")
    if not column:
        return error("column is required.")
    if not dates:
        return error("date or dates is required.")
    if treatment is not None and treatment not in OUTLIER_TREATMENTS:
        return error(f"treatment must be one of {OUTLIER_TREATMENTS} or null.")

    session.setdefault("outlier_decisions", {})
    session["outlier_decisions"].setdefault(series_key, {})
    session["outlier_decisions"][series_key].setdefault(column, {})
    for d in dates:
        if treatment is None:
            session["outlier_decisions"][series_key][column].pop(d, None)
        else:
            session["outlier_decisions"][series_key][column][d] = treatment
    return jsonify({"recorded": True, "series": series_key, "column": column, "dates": dates, "treatment": treatment})


# ============================================================== step 17
@app.get("/api/files/<file_id>/variance")
def get_variance(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    series_key = request.args.get("series") or None
    dates, target = _train_series(session, series_key)
    diagnosis = diagnose_intermittency(target)
    m = _split_params(session)["seasonal_period"]
    result = variance_stabilisation(target, diagnosis.label, seasonal_period=m)
    # Say whether this will actually be used. The screen spent a long time
    # describing a transform nothing applied; a reader should not have to
    # guess which of the two it is looking at.
    mode = _features_config(session)["transform_mode"]
    return jsonify({
        "series_key": series_key or "", "intermittency_label": diagnosis.label,
        "transform_mode": mode, "transform_modes": list(TRANSFORM_MODES),
        "will_be_applied": bool(mode == "on" or (result.accepted and mode == "auto")),
        # "on" is a request, not a licence to produce NaN for every row:
        # log/Box-Cox are undefined for a negative value, so the forced
        # mode still declines there and says so.
        "forced_spec": (dataclasses.asdict(forced_transform_spec(target, seasonal_period=m))
                        if forced_transform_spec(target, seasonal_period=m) else None),
        # Refit per fold from that fold's own train rows -- what is shown
        # here is the spec for the full train window, which is what step 32
        # scores under, not a single spec reused everywhere.
        "refit_per_window": True,
        **dataclasses.asdict(result),
    })


# ============================================================== step 18
@app.get("/api/files/<file_id>/seasonality")
def get_seasonality(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    series_key = request.args.get("series") or None
    dates, target = _train_series(session, series_key)
    params = _split_params(session)
    result = assess_seasonality(target, params["seasonal_period"])
    return jsonify({"series_key": series_key or "", **dataclasses.asdict(result)})


@app.post("/api/files/<file_id>/prepare/finish")
def finish_phase_e(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    session["phase_de_finished"] = True
    return jsonify({"finished": True})


# --------------------------------------------------------------------------
# Phase E2 (steps 19-21: model eligibility). Step 19 builds a decision
# profile from everything steps 12-18 already computed on TRAIN rows; step
# 20 runs every model/variant through the capability -> hard-blocker ->
# soft-ranking gate; step 21 splits survivors into the classical/ML
# branches Phase G evaluates identically. See the eligibility.py module
# docstring and the README's Phase E2 design-decisions note for the scope
# simplifications (n_seasonalities fixed at 1, gap_pct approximated from
# whole-series completeness, known-ahead exog by name heuristic).
# --------------------------------------------------------------------------
def _eligibility_config(session: dict) -> dict:
    cfg = session.get("eligibility_config") or {}
    thresholds = {**ELIGIBILITY_THRESHOLDS, **(cfg.get("thresholds") or {})}
    detrending_mode = cfg.get("detrending_mode") or DEFAULT_DETRENDING_MODE
    return {"thresholds": thresholds, "detrending_mode": detrending_mode}


def _series_gap_pct(session: dict, series_key: str | None) -> float:
    """Completeness across the WHOLE series (train + validation + test),
    not just train -- deliberately a broader, informational stat, distinct
    from the leakage-safe train-only observed_frac step 14 already
    computes. See README for why these two numbers can legitimately
    differ."""
    confirmed = session["confirmed"]
    df = session["cleaned_df"]
    sub = _select_series(df, confirmed["date_column"], confirmed["group_keys"], series_key)
    target = pd.to_numeric(sub[confirmed["target_column"]], errors="coerce")
    total = len(target)
    return round(1 - target.notna().sum() / total, 3) if total else 0.0


@app.get("/api/files/<file_id>/eligibility")
def get_eligibility(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    series_key = request.args.get("series") or None
    confirmed = session["confirmed"]

    dates, target = _train_series(session, series_key)
    diagnosis = diagnose_intermittency(target)
    params = _split_params(session)
    freq_label = session["cleaning_report"].frequency.label
    gap_pct = _series_gap_pct(session, series_key)
    cfg = _eligibility_config(session)

    profile = build_decision_profile(
        target, n=len(target), m=params["seasonal_period"], h=params["horizon"],
        frequency_label=freq_label, intermittency_label=diagnosis.label,
        observed_frac=diagnosis.observed_frac, gap_pct=gap_pct,
        regressor_columns=confirmed["regressors"],
        detrending_mode=cfg["detrending_mode"], thresholds=cfg["thresholds"],
        known_ahead_overrides=_features_config(session)["known_ahead_overrides"],
        n_panel_series=_n_panel_series(session),
        hybrid_enabled=_layer_on(session, "hybrid"),
    )
    result = evaluate_model_eligibility(profile, cfg["thresholds"])

    # The pooled rows are a file-wide decision and live on their own
    # screen, so they are not offered inside each series' gate -- see
    # `_pooled_config`. They are still evaluated above, because the
    # pooled screen needs to know whether this series even qualifies.
    result.rows = [r for r in result.rows if r.model != GLOBAL_MODEL]
    selected = (session.get("eligibility_selection", {}) or {}).get(series_key or "")
    if selected is None:
        # default: every currently-eligible/degraded row selected -- the
        # wireframe's "Run both branches" behaviour, made overridable via
        # checkboxes rather than all-or-nothing.
        selected = [f"{r['model']}::{r['variant']}" for r in result.classical_eligible + result.ml_eligible]

    rows_out = []
    for r in result.rows:
        row_id = f"{r.model}::{r.variant}"
        rows_out.append({
            "id": row_id, "model": r.model, "variant": r.variant, "family": r.family,
            "status": r.status, "reason": r.reason, "description": r.description,
            "rank": r.rank, "rank_arrow": r.rank_arrow,
            "score": r.score, "selected": row_id in selected if r.status in ("eligible", "degraded") else False,
        })

    return jsonify({
        "series_key": series_key or "",
        "profile": dataclasses.asdict(profile),
        "thresholds": cfg["thresholds"],
        "detrending_mode": cfg["detrending_mode"],
        "detrending_modes": DETRENDING_MODES,
        "rows": rows_out,
        "eligible_count": result.eligible_count,
        "degraded_count": result.degraded_count,
        "disqualified_count": result.disqualified_count,
        "disabled_count": result.disabled_count,
        "no_model_eligible": result.no_model_eligible,
        "no_model_eligible_note": result.no_model_eligible_note,
        "classical_eligible": result.classical_eligible,
        "ml_eligible": result.ml_eligible,
        "branch_summary": result.branch_summary,
        "warnings": result.warnings,
        "selected": selected,
    })


@app.post("/api/files/<file_id>/eligibility/config")
def update_eligibility_config(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    body = request.get_json(silent=True) or {}
    cfg = session.setdefault("eligibility_config", {"thresholds": dict(ELIGIBILITY_THRESHOLDS), "detrending_mode": DEFAULT_DETRENDING_MODE})
    if "detrending_mode" in body:
        mode = body["detrending_mode"]
        if mode not in DETRENDING_MODES:
            return error(f"detrending_mode must be one of {DETRENDING_MODES}.")
        cfg["detrending_mode"] = mode
    if "thresholds" in body:
        incoming = body["thresholds"] or {}
        unknown = set(incoming) - set(ELIGIBILITY_THRESHOLDS)
        if unknown:
            return error(f"Unknown threshold keys: {sorted(unknown)}.")
        cfg.setdefault("thresholds", dict(ELIGIBILITY_THRESHOLDS)).update(incoming)
    return jsonify(_eligibility_config(session))


@app.get("/api/files/<file_id>/pooled")
def get_pooled_config(file_id):
    """The pooled model's file-wide settings, and what each series would
    contribute. One model across the panel means one place to configure
    it, not a copy of the decision inside every series."""
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    cfg = _pooled_config(session)
    options = list_series_options(session["cleaned_df"], session["confirmed"]["date_column"],
                                  session["confirmed"]["group_keys"])
    chosen = set(cfg["series"])
    return jsonify({
        "available": len(options) > 1,
        "estimators": list(cfg["estimators"]),
        "estimator_options": list(POOLED_ESTIMATORS_BY_LABEL),
        "series": [{"key": o.key, "label": o.label, "rows": o.length,
                    "in_pool": o.key in chosen} for o in options],
        # What an unticked series means. Without it the screen that offers
        # the choice could only ever show the default, whatever was saved.
        "untick_mode": cfg["untick_mode"],
        "n_series": len(options),
    })


@app.post("/api/files/<file_id>/pooled")
def update_pooled_config(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    body = request.get_json(silent=True) or {}
    cfg = _pooled_config(session)
    if isinstance(body.get("estimators"), list):
        cfg["estimators"] = [e for e in body["estimators"] if e in POOLED_ESTIMATORS_BY_LABEL]
    if isinstance(body.get("series"), list):
        keep = [k for k in body["series"] if k in cfg["available_series"]]
        # An empty pool is not a pooled model. Refused rather than
        # silently falling back, because a run that quietly pooled every
        # series after the user unticked them all would be the opposite
        # of what the screen just said.
        if not keep:
            return error("At least one series has to stay in the pool.")
        cfg["series"] = keep
    if body.get("untick_mode") in ("score", "pool"):
        cfg["untick_mode"] = body["untick_mode"]
    session["pooled_config"] = cfg
    return get_pooled_config(file_id)


@app.post("/api/files/<file_id>/eligibility/select")
def update_eligibility_selection(file_id):
    """Records which of the eligible/degraded model rows the user wants
    carried forward into Phase F/G -- an addition on top of the
    wireframe's single "Run both branches" button, so a user can narrow
    the candidate set without editing thresholds."""
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    body = request.get_json(silent=True) or {}
    series_key = body.get("series") or ""
    ids = body.get("selected")
    if ids is None or not isinstance(ids, list):
        return error("selected must be a list of row ids.")
    session.setdefault("eligibility_selection", {})[series_key] = ids
    return jsonify({"series": series_key, "selected": ids})


# --------------------------------------------------------------------------
# Phase F (steps 22-27: ML feature engineering). ML branch only -- skipped
# entirely when the series' eligible set from Phase E2 is classical-only.
# One "fold" here is the whole existing train/validation split from step
# 12 (this app has no rolling-origin CV loop -- Phase G isn't built), not
# one of several CV folds; everything is still fitted on TRAIN rows only.
# See ingest/features.py's module docstring and the README's Phase F
# design-decisions note for the rest of the scope simplifications.
# --------------------------------------------------------------------------
# "auto" (the default) applies step 17's transform whenever its own block
# test accepts it; "on" applies it wherever it is mathematically possible,
# even with no detected level dependence; "off" keeps the original scale.
# Defined in ingest.variance so the fitter and the API cannot drift apart.
# "full": every origin is evaluated, so every day in the window is checked
# and every row is scored on identical evidence. The run takes as long as
# it takes. "budgeted": the measured stride below bounds the time instead,
# at the cost of some rows being scored on fewer days than others.
EVALUATION_MODES = ("full", "budgeted")
DEFAULT_EVALUATION_MODE = "full"

DEFAULT_FEATURES_CONFIG = {
    "forecast_strategy": DEFAULT_FORECAST_STRATEGY,
    "country": "US",
    "subdiv": None,
    "feature_budget": 40,
    "transform_mode": DEFAULT_TRANSFORM_MODE,
    "evaluation_mode": DEFAULT_EVALUATION_MODE,
    # Per-column answers to "is this column's FUTURE value known at
    # forecast time?", keyed by regressor name. Empty by default, which
    # means "use the name heuristic for every column" -- so nothing about
    # a run changes until the user actually answers for a column.
    "known_ahead_overrides": {},
}


# --------------------------------------------------------------------------
# Optimisation layers (step 27.5). Each is a module the user switches on per
# run; with all of them off, steps 28-35 run exactly as before. A layer adds
# a candidate or a view -- it never replaces a model without the numbers
# being on screen. See PLAN-OPTIMIZATION-LAYERS.md.
# --------------------------------------------------------------------------
LAYER_DEFS = {
    "hybrid": {"code": "L1", "name": "Trend + tree on residuals", "where": "steps 28–29",
               "implemented": True, "needs": None},
    "intervals": {"code": "L5", "name": "Calibrated P10 / P50 / P90", "where": "after step 30",
                  "implemented": True, "needs": None},
    "ensemble": {"code": "L2", "name": "Combine models", "where": "step 30.5",
                 "implemented": True, "needs": None},
    "online": {"code": "L3", "name": "Keep re-weighting after deploy", "where": "Predict",
               "implemented": True, "needs": "ensemble"},
    "hierarchy": {"code": "L4", "name": "Make levels add up", "where": "group keys + after step 30",
                  "implemented": True, "needs": "panel"},
    "decision": {"code": "L6", "name": "Turn forecasts into orders", "where": "Plan, after Predict",
                 "implemented": True, "needs": "intervals"},
    "staffing": {"code": "L7", "name": "Staffing (Erlang A · B · C)", "where": "Plan, after Predict",
                 "implemented": True, "needs": None},
}
DEFAULT_LAYERS_CONFIG = {
    "hybrid": {"enabled": False, "trend": "ridge_fourier"},
    "intervals": {"enabled": False, "quantiles": [0.1, 0.5, 0.9], "method": "conformal"},
    "ensemble": {"enabled": False, "loss": "mae", "max_weight": 1.0, "members": "auto"},
    "online": {"enabled": False, "rule": "hedge", "mode": "propose", "eta": 0.5, "floor": 0.05},
    "hierarchy": {"enabled": False, "levels": [], "method": "mint_shrink"},
    "decision": {"enabled": False, "problem": "newsvendor"},
    "staffing": {"enabled": False},
}


def _layers_config(session: dict) -> dict:
    """Resolved layer settings: defaults with the user's choices on top.
    Always fresh dicts, so no caller can mutate the defaults."""
    stored = session.get("layers_config") or {}
    return {k: {**v, **(stored.get(k) or {})} for k, v in DEFAULT_LAYERS_CONFIG.items()}


def _layer_on(session: dict, layer: str) -> bool:
    cfg = _layers_config(session)
    return bool(cfg[layer]["enabled"]) and _layer_blocker(cfg, layer, session) is None


def _layer_blocker(cfg: dict, layer: str, session: dict | None = None) -> str | None:
    """Why this layer cannot be switched on right now, or None."""
    d = LAYER_DEFS[layer]
    if not d["implemented"]:
        return "Not built yet — planned in a later milestone."
    needs = d["needs"]
    if needs == "panel":
        confirmed = (session or {}).get("confirmed") or {}
        if not confirmed.get("group_keys"):
            return "Needs more than one series: set group key columns (e.g. category, sku) at step 5."
        if session.get("cleaning_report") is not None and _target_aggregation(session) != "sum":
            return ("Levels only add up for a summed target; this target is combined by "
                    f"'{_target_aggregation(session)}' at step 7.")
        return None
    if needs and not cfg[needs]["enabled"]:
        return f"Needs {LAYER_DEFS[needs]['code']} ({LAYER_DEFS[needs]['name']}) switched on."
    return None


def _layers_json(session: dict) -> dict:
    cfg = _layers_config(session)
    group_keys = list(((session.get("confirmed") or {}).get("group_keys")) or [])
    return {"layers": [
        {"id": k, **LAYER_DEFS[k],
         "enabled": bool(cfg[k]["enabled"]) and _layer_blocker(cfg, k, session) is None,
         "blocked_reason": _layer_blocker(cfg, k, session),
         "settings": {x: y for x, y in cfg[k].items() if x != "enabled"}}
        for k in LAYER_DEFS
    ], "group_keys": group_keys}


@app.get("/api/files/<file_id>/layers")
def get_layers(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    return jsonify(_layers_json(session))


@app.post("/api/files/<file_id>/layers")
def update_layers(file_id):
    """Body: {"layers": {"hybrid": {"enabled": true}, ...}}. A layer that is
    not built yet, or whose prerequisite is off, is refused rather than
    silently stored. Switching one off also switches off anything that
    depends on it. Any change clears steps 28-35 results (fingerprint)."""
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    body = request.get_json(silent=True) or {}
    changes = body.get("layers") or {}
    if not isinstance(changes, dict):
        return error("layers must be an object keyed by layer id.")
    cfg = _layers_config(session)
    for layer, update in changes.items():
        if layer not in LAYER_DEFS:
            return error(f"Unknown layer {layer!r}. Known: {sorted(LAYER_DEFS)}.")
        if not isinstance(update, dict):
            return error(f"Settings for {layer!r} must be an object.")
        cfg[layer] = {**cfg[layer], **update}
    levels = cfg["hierarchy"].get("levels") or []
    group_keys = list(((session.get("confirmed") or {}).get("group_keys")) or [])
    if not isinstance(levels, list) or any(c not in group_keys for c in levels):
        return error(f"hierarchy levels must be group key columns: {group_keys}.")
    if group_keys and set(levels) == set(group_keys):
        return error("The levels cannot use every group key: the full key is already the bottom level.")
    cfg["hierarchy"]["levels"] = [c for c in group_keys if c in levels]
    for layer in LAYER_DEFS:
        if cfg[layer]["enabled"]:
            reason = _layer_blocker(cfg, layer, session)
            if reason and layer in changes:
                return error(f"{LAYER_DEFS[layer]['name']}: {reason}")
            if reason:
                cfg[layer]["enabled"] = False  # its prerequisite was just switched off
    was_hybrid = _layer_on(session, "hybrid")
    session["layers_config"] = cfg
    _sync_hybrid_selection(session, was_hybrid, _layer_on(session, "hybrid"))
    return jsonify(_layers_json(session))


HYBRID_TREE_MODELS = ("RandomForest", "XGBoost", "LightGBM", "CatBoost")


def _sync_hybrid_selection(session: dict, was_on: bool, now_on: bool) -> None:
    """Keep step 20's saved tick-boxes in step with layer L1.

    A user who already ticked models at step 20 and then switches L1 on
    gets the hybrid row beside every tree model they ticked; switching it
    off takes those rows out. Without this an explicit earlier selection
    silently kept the hybrid rows out of fitting."""
    if was_on == now_on:
        return
    for key, ids in (session.get("eligibility_selection") or {}).items():
        ids = list(ids or [])
        if now_on:
            for model in HYBRID_TREE_MODELS:
                if f"{model}::standard" in ids and f"{model}::{HYBRID_VARIANT}" not in ids:
                    ids.append(f"{model}::{HYBRID_VARIANT}")
        else:
            ids = [i for i in ids if not i.endswith(f"::{HYBRID_VARIANT}")]
        session["eligibility_selection"][key] = ids


def _features_config(session: dict) -> dict:
    cfg = {**DEFAULT_FEATURES_CONFIG, **(session.get("features_config") or {})}
    # Always a fresh dict: DEFAULT_FEATURES_CONFIG's own empty map must
    # never be handed out, or the first caller to mutate it would make
    # one session's override the global default.
    cfg["known_ahead_overrides"] = dict(cfg.get("known_ahead_overrides") or {})
    return cfg


def _resolved_known_ahead(session: dict, overrides: dict | None = None) -> dict[str, bool]:
    """The known-ahead map every phase must agree on: the name heuristic
    with the user's per-column overrides applied. Read through this, never
    by calling the classifier directly -- an override that only some
    phases honoured would mean the features screen and the fitter
    disagreed about which regressors a model is allowed to see.

    `overrides` lets the pooled model pass its OWN answers; without it the
    per-series config's are used."""
    confirmed = session.get("confirmed") or {}
    if overrides is None:
        overrides = _features_config(session)["known_ahead_overrides"]
    return classify_known_ahead_columns(confirmed.get("regressors") or [], overrides)


def _exog_column_report(session: dict) -> list[dict]:
    """One row per confirmed regressor: what the heuristic said, what the
    user said, and which of the two is in force. The screen needs all
    three to offer an honest toggle -- a bare on/off switch cannot show
    that a column is excluded by a guess rather than by a decision."""
    confirmed = session.get("confirmed") or {}
    cols = list(confirmed.get("regressors") or [])
    overrides = _features_config(session)["known_ahead_overrides"]
    heuristic = classify_known_ahead_columns(cols)
    resolved = classify_known_ahead_columns(cols, overrides)
    return [
        {"column": c, "known_ahead": bool(resolved[c]), "heuristic": bool(heuristic[c]),
         "overridden": c in overrides}
        for c in cols
    ]


@app.get("/api/holiday-countries")
def get_holiday_countries():
    if holidays_lib is None:
        return jsonify({"countries": {}})
    supported = holidays_lib.list_supported_countries()
    countries = {code: subdivs for code, subdivs in supported.items() if len(code) == 2}
    return jsonify({"countries": dict(sorted(countries.items()))})


def _phase_f_series_data(session: dict, series_key: str | None):
    """The fold's (train + validation) rows only -- test stays held out.
    Returns (dates, target, regressors_df, train_row_count, feature_imputer)."""
    confirmed = session["confirmed"]
    df = session["cleaned_df"]
    result, labels = _compute_split(session)
    sub = _select_series(df, confirmed["date_column"], confirmed["group_keys"], series_key)
    sub_labels = labels.loc[sub.index]
    # Everything before the test window. There is no "validation" label any
    # more -- folds are cut from this region at run time.
    fold_mask = sub_labels == "train"
    sub_fold = sub.loc[fold_mask]
    sub_fold_labels = sub_labels.loc[fold_mask].reset_index(drop=True)
    train_row_count = int((sub_fold_labels == "train").sum())

    dates = sub_fold[confirmed["date_column"]].reset_index(drop=True)
    target = _resolved_target(session).loc[sub_fold.index].reset_index(drop=True)
    target = _apply_column_winsorization(session, series_key, confirmed["target_column"], dates, target,
                                         train_mask=(sub_fold_labels == "train").to_numpy())

    if confirmed["regressors"]:
        regressors_df = sub_fold[confirmed["regressors"]].reset_index(drop=True)
        # Same imputer the fitters use, fitted on the same train rows, so
        # the Phase F screen describes the data models actually receive
        # rather than a parallel un-imputed version of it.
        feature_imputer = fit_feature_imputer(
            regressors_df.iloc[:train_row_count],
            group_keys_present=bool(confirmed["group_keys"]),
            overrides=_imputation_overrides(session, series_key),
        )
        regressors_df = apply_feature_imputer(regressors_df, feature_imputer)
    else:
        regressors_df = pd.DataFrame(index=dates.index)
        feature_imputer = None
    return dates, target, regressors_df, train_row_count, feature_imputer


def _pooled_features_summary(session: dict) -> dict:
    """Steps 22-27 for the pooled model: the ONE feature set the panel
    shares.

    A pooled model is not N feature sets. `panel_feature_columns` selects
    once, on the longest contributing series, and every series in the pool
    is then built with exactly those columns -- otherwise no two pooled
    fits would be the same model. So this screen reports one feature set
    and names the series it was selected on, rather than a row per series
    that would imply six different builds.

    The family is always `tree`: the pooled estimator is a booster, and
    the gate at 19-21 offers it as one. There is no linear pooled branch
    to choose between.
    """
    cfg = _pooled_config(session)
    estimators = list(cfg.get("estimators") or [])
    labels = {o.key: o.label for o in list_series_options(
        session["cleaned_df"], session["confirmed"]["date_column"],
        session["confirmed"]["group_keys"])}
    out = {
        "available": bool(cfg.get("available")),
        "estimators": [{"variant": v, "label": POOLED_ESTIMATOR_BY_VARIANT.get(v, v)}
                       for v in estimators],
        "panel": None,
        "note": None,
    }
    if not estimators:
        out["note"] = ("No pooled model is ticked at 19-21, so no panel feature set is built. "
                       "Tick a booster in the pooled rows there and it appears here.")
        return out

    in_pool = {k for k in (cfg.get("series") or []) if k in (cfg.get("available_series") or [])}
    blocks = [b for b in _panel_blocks(session) if b.key in in_pool]
    if not blocks:
        out["note"] = "No series is in the pool, so there is nothing to build a panel feature set from."
        return out

    confirmed = session["confirmed"]
    # The POOLED config, which is why this screen can disagree with a
    # series' own: they are two settings now, not one shared dict.
    fcfg = _pooled_features_config(session)
    elig_cfg = _eligibility_config(session)
    params = _split_params(session)
    h, m = params["horizon"], params["seasonal_period"]
    freq_label = session["cleaning_report"].frequency.label
    known_ahead = _resolved_known_ahead(session, fcfg["known_ahead_overrides"])
    known_ahead_cols = [c for c, v in known_ahead.items() if v]
    step = h if fcfg["forecast_strategy"] == "direct" else 1

    # The last training origin: the first timestamp the test window owns.
    # Describing the feature set at any earlier cutoff would describe a
    # fold rather than the model that gets deployed.
    _result, split_labels = _compute_split(session)
    test_dates = session["cleaned_df"].loc[
        (split_labels == "test").to_numpy(), confirmed["date_column"]]
    cutoff = (pd.to_datetime(test_dates).min() if len(test_dates)
              else max(pd.to_datetime(b.dates).iloc[-1] for b in blocks) + pd.Timedelta(nanoseconds=1))

    rows = contributing(blocks, cutoff)
    if not rows:
        out["note"] = "No series has history before the test window, so the pool is empty at this origin."
        return out
    block, n = max(rows, key=lambda bn: (bn[1], bn[0].key))

    clipped = _winsorized_for_window(block.target, block.winsorize_idx, n)
    scale = series_scale(clipped.iloc[:n])
    values = clipped / scale
    trend_strength, _ = decompose_trend_seasonal(values.iloc[:n], m)
    X, _y, _P, selected, _tf = _build_ml_features(
        dates=block.dates.iloc[:n].reset_index(drop=True),
        target=values.iloc[:n].reset_index(drop=True),
        regressors_df=block.regressors.iloc[:n].reset_index(drop=True),
        train_row_count=n, shift_amount=step, predict_step=step, force_features=None,
        m=m, frequency_label=freq_label, country=fcfg["country"], subdiv=fcfg["subdiv"],
        known_ahead_cols=known_ahead_cols, family=GLOBAL_FAMILY,
        detrending_mode=elig_cfg["detrending_mode"], trend_strength=float(trend_strength),
        trend_threshold=elig_cfg["thresholds"]["trend_strength_threshold"],
        feature_budget=fcfg["feature_budget"],
        imputation_overrides=_imputation_overrides(session, block.key or None),
    )
    kept = list(selected or [])[:max(1, int(fcfg["feature_budget"]))]
    # The same report a series' dialog shows, for the build the pooled
    # model actually uses. `_phase_f_series_data` slices a series to its
    # pre-test rows, which is the same slice `contributing` counts before
    # the panel cutoff, so running phase F on the selection series with
    # the tree family reproduces this build column for column. The pooled
    # path additionally divides by `series_scale`, which changes feature
    # VALUES and not which features exist: generation does not look at
    # the scale, and pruning and selection are both correlation-based and
    # therefore scale-invariant. `columns_match` says so for this file
    # rather than leaving the reader to take it on trust.
    report = None
    try:
        report = _run_phase_f(session, block.key or None, GLOBAL_FAMILY, cfg_override=fcfg)
        # The same envelope `/features` puts round a per-series report, so
        # one renderer draws both. `available_families` is the pooled
        # family alone: the pooled estimator is a booster and there is no
        # linear pooled branch to switch to.
        report["available_families"] = [GLOBAL_FAMILY]
        report["forecast_strategies"] = FORECAST_STRATEGIES
        report["evaluation_modes"] = list(EVALUATION_MODES)
        report["evaluation_mode"] = fcfg["evaluation_mode"]
        report["config"] = fcfg
        creport = session.get("cleaning_report")
        report["cadence"] = getattr(getattr(creport, "frequency", None), "label", None)
    except Exception as exc:  # noqa: BLE001
        runlog.get().warning("pooled feature report failed: %s", exc)
    out["panel"] = {
        "report": report,
        "columns_match": (report is not None
                          and sorted((report.get("transformer_metadata") or {}).get("features") or [])
                          == sorted(kept)),
        "family": GLOBAL_FAMILY,
        # From the report when there is one, so the table and the dialog
        # behind it cannot print two different counts for one build: the
        # panel path counts columns AFTER cleaning and pruning, the report
        # counts what generation produced and reports the pruning
        # separately, which is the fuller story.
        "generated_count": report["generated_count"] if report else len(X.columns),
        "kept_count": report["kept_count"] if report else len(kept),
        "panel_columns": len(X.columns),
        "kept": kept,
        # Added when the rows are stacked, not by feature generation --
        # they are what tells one series from another inside one matrix.
        "identity_columns": ["series_code", "series_scale"],
        "selected_on": block.key,
        "selected_on_label": labels.get(block.key, block.key or "(single series)"),
        "selected_on_rows": int(n),
        "n_series": len(rows),
        "training_rows": int(sum(cnt for _b, cnt in rows)),
        "cutoff": str(pd.Timestamp(cutoff).date()),
        "series": [{"series_key": b.key, "label": labels.get(b.key, b.key), "rows": int(cnt),
                    "selected_on": b.key == block.key}
                   for b, cnt in sorted(rows, key=lambda bn: -bn[1])],
    }
    return out


def _run_phase_f(session: dict, series_key: str | None, family: str,
                 cfg_override: dict | None = None) -> dict:
    """`cfg_override` is how the POOLED report is built: same code, same
    series, the pooled model's own feature settings."""
    confirmed = session["confirmed"]
    cfg = cfg_override or _features_config(session)
    params = _split_params(session)
    h, m = params["horizon"], params["seasonal_period"]
    freq_label = session["cleaning_report"].frequency.label

    dates, target, regressors_df, train_row_count, feature_imputer = _phase_f_series_data(session, series_key)

    known_ahead = _resolved_known_ahead(session, cfg["known_ahead_overrides"])
    known_ahead_cols = [c for c, v in known_ahead.items() if v]
    excluded_cols = [c for c, v in known_ahead.items() if not v]

    shift_amount = h if cfg["forecast_strategy"] == "direct" else 1
    max_available_lag = max(0, train_row_count - 1)
    lags, dropped_lags, collided = target_lag_plan(h, m, cfg["forecast_strategy"], max_available_lag)

    cal_df, cal_c = generate_calendar_features(dates, freq_label)
    hol_df, hol_c = generate_holiday_features(dates, freq_label, cfg["country"], cfg["subdiv"])
    lag_df, lag_c = generate_target_lag_features(target, lags)
    roll_df, roll_c = generate_rolling_expanding_diff_features(target, shift_amount, m)
    exog_df, exog_c = generate_exogenous_features(regressors_df, known_ahead_cols, excluded_cols)

    # The `residual_from_trend` INPUT feature is gone: it was y_t - trend_t
    # at the predicted row, so it leaked the actual being forecast. Trend
    # handling for trees is layer L1, which detrends the TARGET instead and
    # adds the trend back to the forecast. Kept as one explanatory row so
    # the screen says where the group went rather than silently dropping it.
    detrend_df = pd.DataFrame(index=dates.index)
    detrend_meta = None
    hybrid_on = _layer_on(session, "hybrid")
    detrend_c: list = [{
        "group": "detrending", "name": "residual_from_trend", "how": "removed -- it read the value being predicted",
        "library": "-", "status": "skipped",
        "reason": ("layer L1 is on: hybrid rows fit a trend on train rows and model the residual target"
                   if hybrid_on else
                   "trend handling for trees is layer L1 (trend + tree on residuals), switched on at step 27.5"),
    }] if family == "tree" else [{
        "group": "detrending", "name": "residual_from_trend", "how": "-",
        "library": "-", "status": "skipped", "reason": "not applicable for the linear family",
    }]

    candidate_df = pd.concat([cal_df, hol_df, lag_df, roll_df, exog_df, detrend_df], axis=1)
    all_candidates = [dataclasses.asdict(c) for c in (cal_c + hol_c + lag_c + roll_c + exog_c)] + detrend_c

    windows = rolling_windows_for(m)
    max_structural_lag = max([*lags, *[w + shift_amount for w in windows], shift_amount + 1, 0])
    max_structural_lag = min(max_structural_lag, train_row_count)

    if len(candidate_df.columns):
        cleaned_df, clean_meta = clean_features(candidate_df, max_structural_lag, train_row_count)
    else:
        cleaned_df, clean_meta = candidate_df, {"dropped_head_rows": 0, "imputed_medians": {}}
    rows_dropped = clean_meta["dropped_head_rows"]
    cleaned_train_row_count = max(0, train_row_count - rows_dropped)
    target_cleaned = target.iloc[rows_dropped:].reset_index(drop=True)

    train_slice = cleaned_df.iloc[:cleaned_train_row_count]
    outlier_flags = detect_feature_outliers(train_slice) if len(train_slice.columns) else {}

    if len(cleaned_df.columns):
        pruned_train, prune_meta = prune_features(train_slice, family)
    else:
        pruned_train, prune_meta = train_slice, {"threshold": 0, "constants_dropped": [], "redundant_dropped": []}

    # VIF catches multicollinearity pairwise correlation misses -- a
    # feature that's redundant against a *combination* of several others
    # even though no single pair crosses the 0.95 bar. Linear-family only
    # (trees tolerate correlated inputs; VIF is specifically about
    # coefficient stability, which only linear/Ridge/Lasso have).
    vif_meta = None
    if family == "linear" and len(pruned_train.columns) >= 3:
        pruned_train, vif_meta = prune_vif(pruned_train)
    pruned_full = cleaned_df[pruned_train.columns]

    budget = cfg["feature_budget"]
    selected, select_meta = select_features(pruned_train, target_cleaned.iloc[:cleaned_train_row_count], budget)
    final_full = pruned_full[selected]
    final_train = final_full.iloc[:cleaned_train_row_count]
    final_validation = final_full.iloc[cleaned_train_row_count:]

    redundant_reason = {b: f"redundant with {a} (|r|={r})" for b, a, r in prune_meta["redundant_dropped"]}
    vif_reason = {name: f"VIF {val} > {vif_meta['threshold']} (multicollinear with other kept features)" for name, val in (vif_meta["dropped"] if vif_meta else [])}

    def _final_status(name: str, current: dict) -> dict:
        if current["status"] not in ("generated", "applied") or name not in candidate_df.columns:
            return current
        if name in prune_meta["constants_dropped"]:
            return {**current, "status": "pruned", "reason": "variance = 0 (constant)"}
        if name in redundant_reason:
            return {**current, "status": "pruned", "reason": redundant_reason[name]}
        if name in vif_reason:
            return {**current, "status": "pruned", "reason": vif_reason[name]}
        if name in selected:
            return {**current, "status": "kept"}
        return {**current, "status": "pruned", "reason": "not selected (below the correlation-with-target budget)"}

    all_candidates = [_final_status(c["name"], c) for c in all_candidates]

    kept_names = {c["name"] for c in all_candidates if c["status"] in ("kept",)}
    libraries_used = {"pandas"}
    for c in all_candidates:
        if c["status"] == "kept":
            libraries_used.add(c["library"])
    libraries_used.discard("-")

    n_known_ahead = len(known_ahead_cols)
    step19_estimate = estimate_feature_count(n_known_ahead)
    realised_count = len(selected)
    usable_rows = cleaned_train_row_count
    ratio = round(usable_rows / max(1, realised_count), 2)
    linear_reclass = None
    if family == "linear":
        if ratio < 3:
            linear_status = "disqualified"
        elif ratio < 10:
            linear_status = "degraded"
        else:
            linear_status = "eligible"
        linear_reclass = {"ratio": ratio, "status": linear_status,
                           "note": "re-evaluated against the same step 20C bands, using the REALISED feature count -- the step 19 estimate was provisional."}

    transformer_metadata = {
        "features": selected,
        "detrending_model": {"slope": detrend_meta.slope, "intercept": detrend_meta.intercept} if (detrend_meta and detrend_meta.applied) else None,
        # Two distinct layers, previously conflated under one key: the
        # step 15 plans applied to the RAW regressor columns, and the
        # median fill `clean_features` applies to the ENGINEERED features
        # (lags, rollings) whose leading rows are structurally missing.
        "imputation": {
            "regressors": ({"strategies": feature_imputer.strategies,
                            "fills": {k: (round(v, 6) if isinstance(v, float) else v)
                                      for k, v in feature_imputer.fills.items()},
                            "left_as_missing": feature_imputer.unfilled}
                           if feature_imputer is not None else None),
            "engineered_feature_medians": clean_meta["imputed_medians"],
        },
        # Real fitted numbers, not a description of an intention: this
        # string used to claim a z-score scaler that no code applied.
        # `_fit_feature_scaler` is the same function the fitters call, so
        # what is shown here is what the models actually receive.
        "scaler": ({"method": "z-score, fit-on-train (from-scratch, no scikit-learn)",
                    "columns": {c: {"mean": round(mu, 6), "std": round(sd, 6)}
                                for c, (mu, sd) in _fit_feature_scaler(final_train).items()}}
                   if family == "linear" and len(final_train.columns) else None),
        "feature_selector": select_meta["method"],
        "forecast_strategy": cfg["forecast_strategy"],
        "horizon": h,
        "model_family": family,
        "calendar_config": {"country": cfg["country"], "subdiv": cfg["subdiv"]},
    }

    return {
        "series_key": series_key or "", "family": family,
        "forecast_strategy": cfg["forecast_strategy"], "horizon": h, "seasonal_period": m,
        "lag_collision_widened": collided, "lags_dropped_too_long": dropped_lags,
        # Which lags the collision actually cost and actually bought. The
        # widened pair is (m//2, 4m), but m//2 is below the direct
        # strategy's floor whenever h == m, so a direct run only ever
        # gains 4m -- a caveat that names both would be describing a lag
        # the run does not have.
        "lag_plan": {
            "strategy": cfg["forecast_strategy"], "h": h, "m": m,
            "floor": h if cfg["forecast_strategy"] == "direct" else 1,
            "base": base_target_lags(h, m, cfg["forecast_strategy"]),
            "added": [L for L in lags if L not in base_target_lags(h, m, cfg["forecast_strategy"])],
            "final": lags,
        },
        "exog_columns": _exog_column_report(session),
        "generated_count": len(candidate_df.columns), "kept_count": len(selected),
        "usable_training_rows": usable_rows, "dropped_head_rows": rows_dropped,
        "ratio": ratio, "linear_reclassification": linear_reclass,
        "outliers_flagged": outlier_flags,
        "pruning": {"threshold": prune_meta["threshold"], "constants_dropped": len(prune_meta["constants_dropped"]),
                    "redundant_dropped": len(prune_meta["redundant_dropped"]),
                    "vif_threshold": vif_meta["threshold"] if vif_meta else None,
                    "vif_dropped": len(vif_meta["dropped"]) if vif_meta else 0},
        "selection": select_meta,
        "candidates": all_candidates,
        "libraries_used": sorted(libraries_used),
        "final_shape": {"train": list(final_train.shape), "validation": list(final_validation.shape)},
        "transformer_metadata": transformer_metadata,
    }


@app.get("/api/files/<file_id>/features")
def get_features(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    series_key = request.args.get("series") or None
    confirmed = session["confirmed"]

    dates, target = _train_series(session, series_key)
    diagnosis = diagnose_intermittency(target)
    params = _split_params(session)
    freq_label = session["cleaning_report"].frequency.label
    gap_pct = _series_gap_pct(session, series_key)
    elig_cfg = _eligibility_config(session)
    profile = build_decision_profile(
        target, n=len(target), m=params["seasonal_period"], h=params["horizon"],
        frequency_label=freq_label, intermittency_label=diagnosis.label,
        observed_frac=diagnosis.observed_frac, gap_pct=gap_pct,
        regressor_columns=confirmed["regressors"],
        detrending_mode=elig_cfg["detrending_mode"], thresholds=elig_cfg["thresholds"],
        known_ahead_overrides=_features_config(session)["known_ahead_overrides"],
        n_panel_series=_n_panel_series(session),
        hybrid_enabled=_layer_on(session, "hybrid"),
    )
    elig_result = evaluate_model_eligibility(profile, elig_cfg["thresholds"])

    available_families = [fam for fam, models in FAMILY_MODELS.items() if any(r["model"] in models for r in elig_result.ml_eligible)]
    if not available_families:
        return jsonify({"series_key": series_key or "", "skipped": True,
                         "reason": "eligible set is classical-only for this series -- Phase F is ML-branch only.",
                         # Still sent on the skipped path: known-ahead is
                         # not an ML-only question. Phase G hands the same
                         # known-ahead columns to Prophet as regressors,
                         # so a classical-only series needs the toggle
                         # just as much.
                         "exog_columns": _exog_column_report(session),
                         "config": _features_config(session)})

    family = request.args.get("family") or available_families[0]
    if family not in available_families:
        return error(f"family must be one of {available_families} for this series.")

    cfg = _features_config(session)
    result = _run_phase_f(session, series_key, family)
    result["available_families"] = available_families
    result["forecast_strategies"] = FORECAST_STRATEGIES
    result["evaluation_modes"] = list(EVALUATION_MODES)
    result["evaluation_mode"] = cfg["evaluation_mode"]
    result["config"] = cfg
    # The screen needs the cadence to say what the holiday choice is
    # actually generating -- at monthly and coarser the named flags are
    # suppressed as calendar duplicates, and a control that does not say
    # so reads like it is doing more than it is.
    report = session.get("cleaning_report")
    result["cadence"] = getattr(getattr(report, "frequency", None), "label", None)
    return jsonify(result)


def _apply_features_config(session: dict, cfg: dict, body: dict):
    """Validate a features-config patch and apply it IN PLACE.

    Lifted out of the endpoint so the pooled model can have a config of
    its own that the same rules police. Returns an error response, or
    None when the patch applied.
    """
    if "forecast_strategy" in body:
        if body["forecast_strategy"] not in FORECAST_STRATEGIES:
            return error(f"forecast_strategy must be one of {FORECAST_STRATEGIES}.")
        cfg["forecast_strategy"] = body["forecast_strategy"]
    if "country" in body:
        # An empty country means "no holiday calendar", and has to survive
        # to the generator, which already treats a falsy country as
        # skipped. This used to read `or "US"`, so the off switch was
        # unreachable through the API as well as absent from the picker:
        # every dataset got US holidays whether or not it had anything to
        # do with them, and a calendar from the wrong country is not a
        # weak feature, it is a wrong one.
        cfg["country"] = (body["country"] or "").strip().upper() or None
        cfg["subdiv"] = None  # a country change invalidates any previously chosen subdivision
    if "subdiv" in body:
        cfg["subdiv"] = body["subdiv"] or None
    if "feature_budget" in body:
        try:
            budget = int(body["feature_budget"])
        except (TypeError, ValueError):
            return error("feature_budget must be an integer.")
        if budget < 1:
            return error("feature_budget must be at least 1.")
        cfg["feature_budget"] = budget
    if "transform_mode" in body:
        if body["transform_mode"] not in TRANSFORM_MODES:
            return error(f"transform_mode must be one of {TRANSFORM_MODES}.")
        cfg["transform_mode"] = body["transform_mode"]
    if "evaluation_mode" in body:
        if body["evaluation_mode"] not in EVALUATION_MODES:
            return error(f"evaluation_mode must be one of {EVALUATION_MODES}.")
        cfg["evaluation_mode"] = body["evaluation_mode"]
    if "known_ahead_overrides" in body:
        patch = body["known_ahead_overrides"]
        if not isinstance(patch, dict):
            return error("known_ahead_overrides must be an object mapping column names to true/false.")
        valid = set(session["confirmed"]["regressors"] or [])
        unknown = [c for c in patch if c not in valid]
        if unknown:
            return error(f"not confirmed regressors: {', '.join(sorted(unknown))}.")
        # Merged, not replaced, so a single toggle can be sent on its own;
        # an explicit null clears that column's override and hands it back
        # to the name heuristic, which is a third state the UI needs and a
        # plain true/false cannot express.
        merged = dict(cfg.get("known_ahead_overrides") or {})
        for col, value in patch.items():
            if value is None:
                merged.pop(col, None)
            elif isinstance(value, bool):
                merged[col] = value
            else:
                return error(f"known_ahead_overrides['{col}'] must be true, false, or null.")
        cfg["known_ahead_overrides"] = merged
    return None


def _pooled_features_config(session: dict) -> dict:
    """The pooled model's own features config.

    It is a separate object on purpose. The per-series config is edited on
    a series' dialog -- a holiday country, a known-ahead override, a
    feature budget -- and those edits used to reach the pooled build as
    well, because both read one file-wide dict. A pooled model is one
    model across the panel, and changing what ONE of its series looks like
    should not silently rebuild it.

    Seeded from the file-wide config the first time it is asked for, so a
    user who set the country before putting a booster in the pool does not
    find the pooled model on a different calendar. After that the two move
    independently.
    """
    stored = session.get("pooled_features_config")
    if stored is None:
        stored = dict(_features_config(session))
        session["pooled_features_config"] = stored
    cfg = {**DEFAULT_FEATURES_CONFIG, **stored}
    cfg["known_ahead_overrides"] = dict(cfg.get("known_ahead_overrides") or {})
    return cfg


@app.post("/api/files/<file_id>/pooled/features-config")
def update_pooled_features_config(file_id):
    """The same patch shape as `/features/config`, against the pooled
    model's own copy."""
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    _pooled_features_config(session)  # seed before patching
    cfg = session["pooled_features_config"]
    bad = _apply_features_config(session, cfg, request.get_json(silent=True) or {})
    if bad is not None:
        return bad
    return jsonify(_pooled_features_config(session))


@app.post("/api/files/<file_id>/features/config")
def update_features_config(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    cfg = session.setdefault("features_config", dict(DEFAULT_FEATURES_CONFIG))
    bad = _apply_features_config(session, cfg, request.get_json(silent=True) or {})
    if bad is not None:
        return bad
    return jsonify(_features_config(session))


# --------------------------------------------------------------------------
# Phase G (steps 28-35: fitting, validation, selection, tuning, promotion,
# deployment). Both branches converge here. Fitting is genuinely
# long-running -- several models across several rolling-origin folds --
# so steps 29-30 (and later tuning/refit) run as background jobs the
# frontend polls (see jobs.py), rather than blocking the request.
# --------------------------------------------------------------------------
CAVEAT_FOLD_WIN_FLOOR = 3  # out of 5, per spec's example
CAVEAT_BIAS_PCT = 5.0
CAVEAT_COVERAGE_FLOOR = 0.95


def _pre_test_series_data(session: dict, series_key: str | None):
    """Full (train + validation + test) series data with split labels --
    Phase G carves rolling folds from the pre-test region while keeping
    the true test window (step 12) untouched for step 32."""
    confirmed = session["confirmed"]
    df = session["cleaned_df"]
    result, labels = _compute_split(session)
    sub = _select_series(df, confirmed["date_column"], confirmed["group_keys"], series_key)
    sub_labels = labels.loc[sub.index].reset_index(drop=True)
    dates = sub[confirmed["date_column"]].reset_index(drop=True)
    target = _resolved_target(session).loc[sub.index].reset_index(drop=True)
    # Deliberately NOT winsorised here. Phase G re-clips per window
    # (`_winsorized_for_window`) so each fold's clip bounds come from that
    # fold's own train rows; clipping once up front would bake one set of
    # bounds, taken from the widest train window, into every fold.
    winsorize_idx = _winsorize_indices(session, series_key, confirmed["target_column"], dates)
    if confirmed["regressors"]:
        regressors_df = sub[confirmed["regressors"]].reset_index(drop=True)
    else:
        regressors_df = pd.DataFrame(index=dates.index)
    return dates, target, regressors_df, sub_labels, winsorize_idx


def _pooled_config(session: dict) -> dict:
    """What the pooled model is, for the whole file.

    The pooled model is one model across the panel, so its settings are
    the PANEL's, not any one series'. It used to appear as three rows
    inside each series' gate, which put a file-wide decision in a
    per-series place: ticking lightgbm for P0 and catboost for P1 reads
    as a choice and is really a contradiction, because both describe the
    same pooled fit.

    `estimators` is which boosters compete. `series` is whose ROWS feed
    the pool -- a series can be dropped from the training set without
    being dropped from the forecast, which is how you exclude a series
    that is real but unrepresentative (a clearance line, a pilot store)
    while still forecasting it from the others.

    Defaults: NO booster, every series in. The pooled model is off until
    it is asked for, and that is the correction of a mistake worth
    recording. It first shipped with xgboost on by default, which made
    every panel run pay for a full extra pass over the file -- and,
    because the pooled rows had just moved OUT of the per-series gate,
    narrowing a series to one cheap model no longer switched it off. The
    cost was invisible and the obvious control no longer reached it. The
    same argument was already written down for the other two boosters; it
    applies just as well to the first.
    """
    keys = [o.key for o in list_series_options(
        session["cleaned_df"], session["confirmed"]["date_column"],
        session["confirmed"]["group_keys"])]
    cfg = session.setdefault("pooled_config", {})
    if "estimators" not in cfg:
        cfg["estimators"] = []
    if "series" not in cfg:
        cfg["series"] = list(keys)
    else:
        # A series that no longer exists (the file was re-cleaned) must
        # not linger as a phantom member of the pool.
        cfg["series"] = [k for k in cfg["series"] if k in keys]
    # What LEAVING A SERIES UNTICKED means. Two different things, and the
    # difference is a modelling decision rather than a display one:
    #
    #   "score" (default) -- every series still feeds the pool, so the
    #       unticked ones keep lending their history to the shared
    #       patterns, and the ticks instead say which series this pooled
    #       model is FOR: only they carry it into the search at 31-33.
    #       The model that gets deployed has seen the whole panel.
    #   "pool" -- the unticked series are cut out of the training matrix
    #       entirely. A smaller panel and a different model; they still
    #       get a forecast from it, having contributed nothing to it.
    #
    # "score" is the default because it is the weaker claim: it changes
    # what the model is judged on, not what it is. Dropping rows is the
    # bigger hammer and should be asked for.
    if cfg.get("untick_mode") not in ("score", "pool"):
        cfg["untick_mode"] = "score"
    cfg["available_series"] = keys
    cfg["available_estimators"] = list(POOLED_ESTIMATORS_BY_LABEL)
    return cfg


def _pooled_shortlist_rows(session: dict, elig_rows: list[dict]) -> list[dict]:
    """The pooled rows to append to a series' shortlist, from the
    file-wide config rather than from that series' own ticks."""
    cfg = _pooled_config(session)
    if len(cfg["available_series"]) < 2:
        return []
    allowed = {r["variant"] for r in elig_rows
               if r["model"] == GLOBAL_MODEL and r["status"] in ("eligible", "degraded")}
    return [{"model": GLOBAL_MODEL, "variant": v, "status": "eligible",
             "rank": 99, "family": "ml"}
            for v in cfg["estimators"] if v in allowed]


def _n_panel_series(session: dict) -> int:
    """How many series the FILE has. The pooled model's gate row is the
    only decision that depends on it, and for that one it is the whole
    question -- there is nothing to pool on a single series. Passed to
    every `build_decision_profile` call so the gate says the same thing
    on the eligibility screen, the features screen and inside the fit."""
    confirmed = session["confirmed"]
    return len(list_series_options(
        session["cleaned_df"], confirmed["date_column"], confirmed["group_keys"]))


def _panel_blocks(session: dict) -> list[SeriesBlock]:
    """Every series in the file, as the pooled model needs them.

    FULL series, not the pre-test slice. The pooled fit cuts by DATE at
    whatever origin it is called for, so one set of blocks is correct in
    every phase: inside a validation fold the cutoff falls in the pre-test
    region and the test rows are excluded by date; at step 32 the cutoff
    is the first test date; at step 34's refit on full history nothing is
    excluded. Slicing here instead would make the blocks right for one
    phase and quietly wrong for the others.

    Built once per fit run rather than once per origin. Not cached: a
    cache would have to be invalidated by every step that can change the
    target, the split or a winsorize decision, which is a correctness
    risk in exchange for a cost that has not been measured to matter.
    """
    confirmed = session["confirmed"]
    options = list_series_options(session["cleaned_df"], confirmed["date_column"], confirmed["group_keys"])
    blocks: list[SeriesBlock] = []
    for option in options:
        dates, target, regressors_df, _labels, winsorize_idx = _pre_test_series_data(
            session, option.key or None)
        blocks.append(SeriesBlock(key=option.key or "", dates=dates, target=target,
                                   regressors=regressors_df, winsorize_idx=winsorize_idx))
    return blocks


def _pooled_panel(session: dict, shortlist: list[dict], cache: PooledFitCache):
    """The panel, if the pooled model is going to need it.

    Assembled at most once per run and held on the cache, because every
    series' context would otherwise rebuild every series' arrays -- N
    extractions where the data supports one.
    """
    if not any(r["model"] == GLOBAL_MODEL for r in shortlist):
        return None
    if cache.blocks is None:
        cache.blocks = _panel_blocks(session)
    # Only the series the user left in the pool contribute rows -- the
    # way to stop a real but unrepresentative line (a clearance SKU, a
    # pilot store) teaching the panel its shape.
    #
    # The series being FORECAST is not filtered out here even when it is
    # unticked, and cannot be: the dispatcher appends it from the walk's
    # own arrays a moment later, because the walker owns that window and
    # its winsorising. That is also the behaviour that makes sense -- a
    # model forecasting P1 should learn from P1's own history. So the
    # checklist means "whose rows teach the OTHER series", which is what
    # the screen says.
    cfg = _pooled_config(session)
    if cfg["untick_mode"] == "score":
        # The ticks are about what the model is judged on, not what it is
        # made of, so the whole panel trains it.
        return cache.blocks
    chosen = set(cfg["series"])
    return [b for b in cache.blocks if b.key in chosen] or cache.blocks


def _series_eligibility(session: dict, series_key: str | None):
    """Recomputes Phase E2's eligibility result for one series -- the
    single source step 28's shortlist ranks, never a second gate."""
    confirmed = session["confirmed"]
    dates_train, target_train = _train_series(session, series_key)
    diagnosis = diagnose_intermittency(target_train)
    params = _split_params(session)
    freq_label = session["cleaning_report"].frequency.label
    gap_pct = _series_gap_pct(session, series_key)
    elig_cfg = _eligibility_config(session)
    profile = build_decision_profile(
        target_train, n=len(target_train), m=params["seasonal_period"], h=params["horizon"],
        frequency_label=freq_label, intermittency_label=diagnosis.label,
        observed_frac=diagnosis.observed_frac, gap_pct=gap_pct,
        regressor_columns=confirmed["regressors"],
        detrending_mode=elig_cfg["detrending_mode"], thresholds=elig_cfg["thresholds"],
        known_ahead_overrides=_features_config(session)["known_ahead_overrides"],
        n_panel_series=_n_panel_series(session),
        hybrid_enabled=_layer_on(session, "hybrid"),
    )
    result = evaluate_model_eligibility(profile, elig_cfg["thresholds"])
    return result, profile, diagnosis


def _prophet_holidays_df(dates: pd.Series, country: str, subdiv: str | None):
    if holidays_lib is None or not country:
        return None
    try:
        start_year = int(pd.to_datetime(dates).min().year)
        end_year = int(pd.to_datetime(dates).max().year) + 2
        cal = holidays_lib.country_holidays(country, subdiv=subdiv or None, years=range(start_year, end_year + 1))
    except Exception:
        return None
    items = sorted(cal.items())
    if not items:
        return None
    return pd.DataFrame({"ds": [pd.Timestamp(d) for d, _ in items], "holiday": [n for _, n in items]})


def _build_fallback_forecast(train_target: pd.Series, h: int) -> dict:
    """Step 20H's terminal state: drift-or-mean fallback with deliberately
    wide intervals, flagged as a fallback rather than a model result."""
    valid = train_target.dropna()
    if len(valid) >= 2:
        drift = float(valid.iloc[-1] - valid.iloc[0]) / max(1, len(valid) - 1)
        mean = valid.iloc[-1] + drift * np.arange(1, h + 1)
    else:
        mean = np.full(h, float(valid.mean()) if len(valid) else 0.0)
    std = float(valid.std()) if len(valid) > 1 else 0.0
    return {"mean": mean.tolist(), "lower": (mean - 2 * std).tolist(), "upper": (mean + 2 * std).tolist()}


def _fit_one_model(
    model_name: str, variant: str, fold_train_target: pd.Series, fold_train_dates: pd.Series,
    pre_test_dates: pd.Series, pre_test_target: pd.Series, pre_test_regressors: pd.DataFrame,
    train_row_count: int, h: int, m: int, freq_label: str, cfg: dict, known_ahead_cols: list[str],
    elig_cfg: dict, seasonal_strength_label: str | None, prophet_mode: str, holidays_df, forecast_strategy: str,
    params: dict | None = None, with_intervals: bool = True, intermittency_label: str | None = None,
    imputation_overrides: dict[str, str] | None = None, structure: dict | None = None,
    panel: list[SeriesBlock] | None = None, series_key: str | None = None,
    pooled_cache: PooledFitCache | None = None,
    pooled_cfg: dict | None = None, pooled_known_ahead_cols: list[str] | None = None,
):
    """Step 17's variance-stabilising transform, wrapped around the fit.

    The spec is refitted on THIS window's train rows (never carried across
    folds), the model is fitted in transformed space, and the forecast comes
    back in original units -- bias-corrected mean, naive-inverse bounds.
    Everything outside this function therefore still sees original units, so
    MASE/RMSE/coverage need no special handling.

    The benchmark is deliberately excluded. Seasonal naive predicts a past
    value, so transforming and naively inverting returns exactly what it
    would have returned anyway, while the mean correction would push it off
    that value for no reason -- and it is the denominator every MASE and
    skill score is measured against.

    The pooled model is excluded too, for a different reason. This
    transform is fitted on ONE series' train window, and the pooled model
    trains on every series at once -- applying the target series' Box-Cox
    to its rows and leaving the other nineteen in original units would
    stack columns that do not mean the same thing. It does its own
    normalisation instead: each series divided by its own mean absolute
    level, which is the equivalent step for a pooled fit and is applied
    to every series alike.
    """
    if model_name == ens.ENSEMBLE_MODEL:
        return _fit_ensemble(
            fold_train_target, fold_train_dates, pre_test_dates, pre_test_target, pre_test_regressors,
            train_row_count, h, m, freq_label, cfg, known_ahead_cols, elig_cfg, seasonal_strength_label,
            prophet_mode, holidays_df, forecast_strategy, params, with_intervals, intermittency_label,
            imputation_overrides, structure, panel, series_key, pooled_cache, pooled_cfg, pooled_known_ahead_cols,
        )
    spec = None
    if model_name not in (BENCHMARK, GLOBAL_MODEL):
        try:
            spec = fit_transform_spec(
                fold_train_target, intermittency_label, cfg.get("transform_mode", DEFAULT_TRANSFORM_MODE),
                seasonal_period=m,
            )
        except Exception:  # noqa: BLE001 - a transform that won't fit is a no-transform, not a failed fit
            spec = None
    if spec is None:
        return _fit_one_model_untransformed(
            model_name, variant, fold_train_target, fold_train_dates, pre_test_dates, pre_test_target,
            pre_test_regressors, train_row_count, h, m, freq_label, cfg, known_ahead_cols, elig_cfg,
            seasonal_strength_label, prophet_mode, holidays_df, forecast_strategy, params, with_intervals,
            imputation_overrides, structure, panel, series_key, pooled_cache,
            pooled_cfg, pooled_known_ahead_cols,
        )

    t_train = apply_transform(fold_train_target, spec)
    t_full = apply_transform(pre_test_target, spec)
    fc = _fit_one_model_untransformed(
        model_name, variant, t_train, fold_train_dates, pre_test_dates, t_full,
        pre_test_regressors, train_row_count, h, m, freq_label, cfg, known_ahead_cols, elig_cfg,
        seasonal_strength_label, prophet_mode, holidays_df, forecast_strategy, params, with_intervals,
        imputation_overrides, structure, panel, series_key, pooled_cache,
    )
    sigma2 = transformed_space_sigma2(fc.mean, fc.lower, fc.upper, t_train)
    mean, lower, upper = back_transform_forecast(fc.mean, fc.lower, fc.upper, spec, sigma2)
    info = dict(fc.info or {})
    info["transform"] = {"kind": spec.kind, "lam": spec.lam, "shift": spec.shift}
    # The transform is part of the fitted state, not a display detail: a
    # bundle that loads the estimator without it forecasts in transformed
    # units and is wrong by orders of magnitude. `sigma2` travels with it
    # because the bias-corrected inverse needs the residual variance the
    # correction was sized from.
    fitted = dict(fc.fitted) if fc.fitted else None
    if fitted is not None:
        # `sigma2` is PER STEP -- it comes from the model's own interval,
        # which widens with the horizon. Collapsing it to a mean would make
        # the bias correction too small at the far end of the forecast and
        # too large at the near end.
        fitted["transform"] = {
            "kind": spec.kind, "lam": spec.lam, "shift": spec.shift,
            "sigma2": [float(v) for v in np.atleast_1d(np.asarray(sigma2, dtype=float))]
            if sigma2 is not None else [0.0],
        }
    return ForecastResult(mean, lower, upper, info, fitted=fitted)


def _fit_ensemble(fold_train_target, fold_train_dates, pre_test_dates, pre_test_target, pre_test_regressors,
                  train_row_count, h, m, freq_label, cfg, known_ahead_cols, elig_cfg, seasonal_strength_label,
                  prophet_mode, holidays_df, forecast_strategy, params, with_intervals, intermittency_label,
                  imputation_overrides, structure, panel, series_key, pooled_cache, pooled_cfg,
                  pooled_known_ahead_cols):
    """Layer L2 as an ordinary model kind. `params` is {"weights": {key: w}}:
    each member is fitted exactly as its own row would be (its own step 17
    transform, its own structure cache), and the forecasts are blended.
    Because it is just a model, the rolling walk, step 32, the gate and the
    step 34 refit all handle it with no special case."""
    weights = {k: float(w) for k, w in ((params or {}).get("weights") or {}).items() if float(w) > 0}
    if not weights:
        raise ValueError("an ensemble needs at least one member with a positive weight")
    fcs, fitted_members = {}, []
    for key, w in weights.items():
        member, variant = key.split("::", 1)
        fc = _fit_one_model(
            member, variant, fold_train_target, fold_train_dates, pre_test_dates, pre_test_target,
            pre_test_regressors, train_row_count, h, m, freq_label, cfg, known_ahead_cols, elig_cfg,
            seasonal_strength_label, prophet_mode, holidays_df, forecast_strategy,
            ((params or {}).get("member_params") or {}).get(key), with_intervals,
            intermittency_label, imputation_overrides,
            structure.setdefault(key, {}) if structure is not None else None,
            panel, series_key, pooled_cache, pooled_cfg, pooled_known_ahead_cols,
        )
        fcs[key] = fc
        fitted_members.append({"key": key, "model": member, "variant": variant, "weight": w,
                               "params": ((params or {}).get("member_params") or {}).get(key) or {},
                               "fitted": fc.fitted,
                               "forecast": {"mean": [float(v) for v in np.asarray(fc.mean, dtype=float)],
                                            "lower": None if fc.lower is None else [float(v) for v in np.asarray(fc.lower, dtype=float)],
                                            "upper": None if fc.upper is None else [float(v) for v in np.asarray(fc.upper, dtype=float)]}})
    n = min(len(fc.mean) for fc in fcs.values())
    mean = ens.combine({k: np.asarray(f.mean, dtype=float)[:n] for k, f in fcs.items()}, weights)
    have_bounds = all(f.lower is not None and f.upper is not None for f in fcs.values())
    lower = ens.combine({k: np.asarray(f.lower, dtype=float)[:n] for k, f in fcs.items()}, weights) if have_bounds else None
    upper = ens.combine({k: np.asarray(f.upper, dtype=float)[:n] for k, f in fcs.items()}, weights) if have_bounds else None
    info = {"model": ens.ENSEMBLE_MODEL, "label": f"{len(weights)} members", "weights": weights}
    fitted = {"kind": "ensemble", "model": ens.ENSEMBLE_MODEL, "weights": weights, "members": fitted_members}
    return ForecastResult(mean, lower, upper, info, fitted=fitted)


def _fit_one_model_untransformed(
    model_name: str, variant: str, fold_train_target: pd.Series, fold_train_dates: pd.Series,
    pre_test_dates: pd.Series, pre_test_target: pd.Series, pre_test_regressors: pd.DataFrame,
    train_row_count: int, h: int, m: int, freq_label: str, cfg: dict, known_ahead_cols: list[str],
    elig_cfg: dict, seasonal_strength_label: str | None, prophet_mode: str, holidays_df, forecast_strategy: str,
    params: dict | None = None, with_intervals: bool = True, imputation_overrides: dict[str, str] | None = None,
    structure: dict | None = None, panel: list[SeriesBlock] | None = None, series_key: str | None = None,
    pooled_cache: PooledFitCache | None = None,
    pooled_cfg: dict | None = None, pooled_known_ahead_cols: list[str] | None = None,
):
    """`params` is step 31's tuned draw (None = the base configuration).
    It only ever carries fitting hyperparameters -- the structural
    choices (lags, windows, seasonal period, transform, detrending) come
    from `cfg`/`elig_cfg` and are not reachable from here.

    `structure` is the per-WINDOW model-structure cache the rolling walk
    owns: the ARIMA/SARIMA order or the ETS configuration, selected at the
    walk's first origin and reused at every later one. Empty dict means
    "select and record"; None means "select and don't record" (a one-off
    fit outside a walk, such as the step 34 refit).

    This is a fixed-model walk in the same sense the interval already is.
    Re-searching the order at each of sixty origins costs about 85% of
    ARIMA's runtime, and it also means the single order printed on the
    step 30 row never described more than one of them."""
    if model_name == BENCHMARK:
        return fit_forecast_seasonal_naive(fold_train_target, m, h)
    if model_name == "ETS":
        fc = fit_forecast_ets(fold_train_target, m, h, variant=variant,
                              config=(structure or {}).get("ets_config"))
        if structure is not None and "ets_config" not in structure:
            cfg_used = (fc.info or {}).get("config")
            if cfg_used:
                structure["ets_config"] = dict(cfg_used)
        return fc
    if model_name == "ARIMA":
        fc = fit_forecast_arima(fold_train_target, h, order=(structure or {}).get("arima_order"))
        if structure is not None and "arima_order" not in structure:
            found = (fc.info or {}).get("order")
            if found:
                structure["arima_order"] = tuple(found)
        return fc
    if model_name == "SARIMA":
        fc = fit_forecast_sarima(fold_train_target, m, h, seasonal_strength=seasonal_strength_label,
                                 order=(structure or {}).get("sarima_order"),
                                 seasonal_order=(structure or {}).get("sarima_seasonal_order"))
        if structure is not None and "sarima_order" not in structure:
            found, found_s = (fc.info or {}).get("order"), (fc.info or {}).get("seasonal_order")
            if found and found_s:
                structure["sarima_order"] = tuple(found)
                structure["sarima_seasonal_order"] = tuple(found_s)
        return fc
    if model_name == "Prophet":
        return fit_forecast_prophet(fold_train_dates, fold_train_target, h, freq_label, seasonality_mode=prophet_mode,
                                    holidays_df=holidays_df, params=params)
    if model_name == "Croston/SBA":
        return fit_forecast_croston(fold_train_target, h, variant="sba", **{k: v for k, v in (params or {}).items() if k == "alpha"})
    if model_name == "TSB":
        return fit_forecast_tsb(fold_train_target, h, **{k: v for k, v in (params or {}).items() if k in ("alpha", "beta")})
    if model_name == GLOBAL_MODEL:
        if not panel:
            raise ValueError("the pooled model needs the panel, and none was passed")
        trend_strength, _ = decompose_trend_seasonal(fold_train_target, m)
        threshold = elig_cfg["thresholds"]["trend_strength_threshold"]
        # The target series' own arrays come from THIS walk, not from the
        # block -- the walker owns the window, the winsorising and (for
        # every other model) the transform, and taking them from anywhere
        # else would quietly evaluate the pooled model on a different
        # series from the one the table says it is forecasting.
        blocks = [b for b in panel if b.key != (series_key or "")]
        blocks.append(SeriesBlock(key=series_key or "", dates=pre_test_dates,
                                   target=pre_test_target, regressors=pre_test_regressors,
                                   winsorize_idx=[]))
        # The variant names the booster: the gate offers one row per
        # estimator, so which one this is comes from the row the user
        # ticked rather than from a constant.
        estimator = POOLED_ESTIMATOR_BY_VARIANT.get(variant, GLOBAL_ESTIMATOR)
        # The POOLED feature config, not this series'. One model across the
        # panel does not get rebuilt because a holiday country or a
        # known-ahead override was changed on one of its series' screens.
        pcfg = pooled_cfg or cfg
        pknown = pooled_known_ahead_cols if pooled_known_ahead_cols is not None else known_ahead_cols
        return fit_forecast_global(
            estimator, blocks, series_key or "", train_row_count, h, params,
            build_features=_build_ml_features, make_estimator=_make_ml_estimator,
            winsorize=_winsorized_for_window, resid_std=_oos_resid_std,
            forecast_result_cls=ForecastResult,
            feature_kwargs=dict(
                m=m, frequency_label=freq_label, country=pcfg["country"], subdiv=pcfg["subdiv"],
                known_ahead_cols=pknown, family="tree",
                detrending_mode=elig_cfg["detrending_mode"], trend_strength=trend_strength,
                trend_threshold=threshold, feature_budget=pcfg["feature_budget"],
                imputation_overrides=imputation_overrides,
            ),
            with_intervals=with_intervals, cache=pooled_cache,
        )
    if model_name in ML_MODELS:
        if model_name == "Linear/Ridge/Lasso":
            params = linear_params(variant, params)
        trend_strength, _ = decompose_trend_seasonal(fold_train_target, m)
        threshold = elig_cfg["thresholds"]["trend_strength_threshold"]
        fn = fit_forecast_ml_direct if forecast_strategy == "direct" else fit_forecast_ml_recursive
        if variant == HYBRID_VARIANT:
            return _fit_hybrid(fn, model_name, pre_test_dates, pre_test_target, pre_test_regressors,
                               train_row_count, h, m, freq_label, cfg, known_ahead_cols, trend_strength,
                               threshold, params, with_intervals, imputation_overrides)
        return fn(
            model_name, pre_test_dates, pre_test_target, pre_test_regressors, train_row_count, h, m, freq_label,
            cfg["country"], cfg["subdiv"], known_ahead_cols, elig_cfg["detrending_mode"], trend_strength, threshold,
            cfg["feature_budget"], params=params, with_intervals=with_intervals,
            imputation_overrides=imputation_overrides,
        )
    raise ValueError(f"no fitter registered for {model_name}")


def _fit_hybrid(fn, model_name, dates, target, regressors, train_row_count, h, m, freq_label, cfg,
                known_ahead_cols, trend_strength, threshold, params, with_intervals, imputation_overrides):
    """Layer L1: trend on the TRAIN rows, the ML model on `y - trend`, and
    the trend added back to the forecast (and to both interval bounds).

    The trend is evaluated on every row of the window so the residual
    series the features are built from is continuous, but it is FITTED on
    `train_row_count` rows only, and the forecast's trend comes from grid
    positions after the last train date -- nothing past the origin is
    read. Runs inside the step 17 transform wrapper, so in a transformed
    run the trend lives in transformed space, exactly where the bundle's
    `inference.py` applies it."""
    train_dates = dates.iloc[:train_row_count]
    trend_model = fit_hybrid_trend(train_dates, target.iloc[:train_row_count], m)
    residual = target.reset_index(drop=True) - trend_for_dates(trend_model, dates)
    residual.index = target.index
    fc = fn(
        model_name, dates, residual, regressors, train_row_count, h, m, freq_label,
        cfg["country"], cfg["subdiv"], known_ahead_cols, "off", trend_strength, threshold,
        cfg["feature_budget"], params=params, with_intervals=with_intervals,
        imputation_overrides=imputation_overrides,
    )
    add = future_trend(trend_model, train_dates, len(fc.mean))
    mean = np.asarray(fc.mean, dtype=float) + add
    lower = None if fc.lower is None else np.asarray(fc.lower, dtype=float) + add
    upper = None if fc.upper is None else np.asarray(fc.upper, dtype=float) + add
    info = dict(fc.info or {})
    info["hybrid"] = {"harmonics": trend_model.harmonics, "slope_per_period": trend_model.coef[1] / trend_model.t_scale}
    if info.get("label"):
        info["label"] = f"{info['label']} + trend"
    fitted = dict(fc.fitted) if fc.fitted else None
    if fitted is not None:
        fitted["hybrid_trend"] = trend_model.to_json()
    return ForecastResult(mean, lower, upper, info, fitted=fitted)


def underperforms_benchmark(model_mase: float | None, model_skill: float | None, benchmark_mase: float | None) -> bool:
    """Does this model actually lose to the seasonal-naive benchmark?

    Compared against the benchmark's OWN aggregate MASE, never a flat 1.0.
    MASE's denominator is the in-sample one-step naive error, not the
    benchmark's out-of-sample score; the two only coincide when seasonal
    naive forecasts about as well out-of-sample as its own in-sample
    differences. On a series with no real seasonality it forecasts much
    worse than that (its own MASE lands well above 1), and a flat
    `mase >= 1.0` test then flags every model on the table -- including
    ones that beat the benchmark on every fold.
    """
    reference = benchmark_mase if benchmark_mase is not None else 1.0
    if model_skill is not None and model_skill < 0:
        return True
    return model_mase is not None and model_mase >= reference


def _fold_metrics_json(fm, bench_mase: float | None = None, pool: dict | None = None) -> dict:
    """One fold's full metric set, for the per-row drill-down. `r2_oos` and
    `beats_benchmark` exist only at fold level -- the aggregate row has no
    equivalent -- so this view is the only place they're visible.

    `mase` is scaled against THAT FOLD's benchmark, matching the row above
    it. A drill-down showing a different scale from the row it expands is
    worse than no drill-down."""
    return {
        "fold_index": fm.fold_index,
        "mase": _mase_vs_benchmark(fm.mase, bench_mase) if bench_mase is not None else fm.mase,
        "raw_mase": fm.mase,
        "mae": fm.mae,
        "rmse": fm.rmse,
        "mape": fm.mape.value,
        "mape_excluded": fm.mape.excluded_count,
        "mape_total": fm.mape.total_count,
        "smape": fm.smape,
        "r2_oos": fm.r2_oos,
        "skill": fm.skill,
        "bias_abs": fm.bias.absolute,
        "bias_pct": fm.bias.relative_pct,
        "coverage_95": fm.coverage_95,
        "beats_benchmark": fm.beats_benchmark,
        "by_horizon_mase": fm.by_horizon_mase,
        # Present only on a pooled row: how many series and rows were
        # legally visible at this fold's origin.
        **(pool or {}),
    }


def _summarise_fit_labels(labels: list[str]) -> str | None:
    """Compact "what did this row actually fit" descriptor across folds.
    Folds routinely land on different orders, so a single label would be
    a lie -- the distinct set with counts is the honest version."""
    if not labels:
        return None
    counts: dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    if len(counts) == 1:
        return next(iter(counts))
    return ", ".join(f"{label} ×{n}" for label, n in sorted(counts.items(), key=lambda kv: -kv[1]))


def _series_fit_context(session: dict, series_key: str | None,
                        panel_cache: PooledFitCache | None = None) -> dict:
    """Everything a Phase G run needs for one series, assembled once.

    Shared by step 30's base validation and steps 31-32's tuning/gate run
    so both operate on byte-identical folds, shortlist and feature config
    -- the spec's "only under identical fold boundaries is MASE(A) vs
    MASE(B) a valid comparison" applies across steps too, not just within
    the step 30 table.

    Returns a dict with a "stop" key when the run can't proceed (no model
    eligible, or too little history for a fold); callers surface that and
    return early.
    """
    confirmed = session["confirmed"]
    pooled_cache = panel_cache if panel_cache is not None else PooledFitCache()
    params = _split_params(session)
    h, m = params["horizon"], params["seasonal_period"]
    freq_label = session["cleaning_report"].frequency.label
    cfg = _features_config(session)
    elig_cfg = _eligibility_config(session)

    elig_result, profile, diagnosis = _series_eligibility(session, series_key)
    dates, target, regressors_df, labels, winsorize_idx = _pre_test_series_data(session, series_key)

    if elig_result.no_model_eligible:
        train_target = target[(labels == "train").to_numpy()]
        return {"stop": {
            "is_fallback": True, "series_key": series_key or "",
            "fallback": _build_fallback_forecast(train_target, h),
            "note": elig_result.no_model_eligible_note,
        }}

    elig_rows = [{"model": r.model, "variant": r.variant, "status": r.status, "rank": r.rank, "family": r.family} for r in elig_result.rows]
    # Honour whatever the user checked on the eligibility screen (Phase E2)
    # rather than silently overriding it with an automatic top-3 cap --
    # same default-resolution as get_eligibility itself: every eligible/
    # degraded row when nothing was explicitly recorded yet.
    selected_ids = (session.get("eligibility_selection", {}) or {}).get(series_key or "")
    if selected_ids is None:
        selected_ids = [f"{r['model']}::{r['variant']}" for r in elig_rows
                        if r["status"] in ("eligible", "degraded")
                        and r["model"] not in (BENCHMARK, GLOBAL_MODEL)]
    # A series the user unticked on the gate screen has an EMPTY selection,
    # which is different from never having touched it (None above). Said
    # here rather than left to produce a benchmark-only run that looks
    # like a modelling result.
    if not selected_ids and not _pooled_shortlist_rows(session, elig_rows):
        return {"stop": {"error": "This series is unticked on the model gate — nothing was selected to fit."}}
    shortlist = select_shortlist(elig_rows, [i for i in selected_ids if not i.startswith(f"{GLOBAL_MODEL}::")])
    # The pooled rows come from the FILE's config, not this series' ticks:
    # one model across the panel cannot be chosen per series.
    shortlist = shortlist + _pooled_shortlist_rows(session, elig_rows)

    pre_test_mask = (labels != "test").to_numpy()
    test_mask = (labels == "test").to_numpy()
    pre_test_dates = dates[pre_test_mask].reset_index(drop=True)
    pre_test_target = target[pre_test_mask].reset_index(drop=True)
    pre_test_regressors = regressors_df[pre_test_mask].reset_index(drop=True)
    # Re-based onto the pre-test slice, which is a leading prefix of the
    # full series, so a position only survives if it falls inside it.
    n_pre_test = int(pre_test_mask.sum())
    pre_test_winsorize_idx = [i for i in winsorize_idx if i < n_pre_test]

    # Fold size is the evaluation window, not h. Using h here would have
    # reproduced the one-row fold the split floor exists to prevent.
    #
    # Every argument comes from the split the user actually locked. This
    # line used to hardcode `max_folds=DEFAULT_N_FOLDS` and pass `eval_size`
    # as the fold width, so setting "folds 1" on the step 12 screen still
    # ran four, and a `fold_size` different from `test_size` was ignored
    # outright -- the screen described one experiment and the engine ran
    # another.
    split_result, _ = _compute_split(session)
    eval_size, gate_floor = split_result.eval_size, split_result.gate_floor
    folds = generate_rolling_folds(
        pre_test_dates, split_result.fold_size, gate_floor, max_folds=split_result.n_folds
    )
    if not folds:
        return {"stop": {"error": "Not enough history to build even one validation fold for this series."}}

    known_ahead = _resolved_known_ahead(session)
    known_ahead_cols = [c for c, v in known_ahead.items() if v]
    holidays_df = _prophet_holidays_df(pre_test_dates, cfg["country"], cfg["subdiv"])
    seasonality = assess_seasonality(
        _winsorized_for_window(pre_test_target, pre_test_winsorize_idx, folds[-1].train_periods)
        .iloc[:folds[-1].train_periods], m)

    return {
        "stop": None, "confirmed": confirmed, "h": h, "m": m, "freq_label": freq_label,
        "cfg": cfg, "elig_cfg": elig_cfg, "elig_result": elig_result, "profile": profile,
        "diagnosis": diagnosis, "shortlist": shortlist,
        "dates": dates, "target": target, "regressors_df": regressors_df, "labels": labels,
        "pre_test_dates": pre_test_dates, "pre_test_target": pre_test_target,
        "winsorize_idx": winsorize_idx, "pre_test_winsorize_idx": pre_test_winsorize_idx,
        "imputation_overrides": _imputation_overrides(session, series_key),
        "min_eval_points": split_result.min_eval_points, "eval_size": eval_size,
        "pre_test_regressors": pre_test_regressors, "test_mask": test_mask,
        "folds": folds, "known_ahead_cols": known_ahead_cols, "holidays_df": holidays_df,
        # The pooled model's own feature settings travel with every
        # context, so a pooled fit never reads the series config that the
        # series beside it is being edited with.
        "pooled_cfg": _pooled_features_config(session),
        "pooled_known_ahead_cols": [
            c for c, v in _resolved_known_ahead(
                session, _pooled_features_config(session)["known_ahead_overrides"]).items() if v],
        "prophet_mode": seasonality.mode or "additive", "seasonal_strength_label": seasonality.strength,
        "series_key": series_key or "",
        # Only assembled when the pooled model is actually on the
        # shortlist. On a file nobody pools, building every series'
        # arrays would be pure cost for a model that will not be fitted.
        # Held on the run-scoped cache, so a batch over twenty series
        # extracts the panel once rather than twenty times.
        "panel": _pooled_panel(session, shortlist, pooled_cache),
        "pooled_cache": pooled_cache,
    }


def _run_base_validation(job, progress_cb, session: dict, series_key: str | None,
                         panel_cache: PooledFitCache | None = None):
    progress_cb(0, 1, "checking eligibility…")
    ctx = _series_fit_context(session, series_key, panel_cache)
    if ctx["stop"]:
        return ctx["stop"]

    confirmed, h, m = ctx["confirmed"], ctx["h"], ctx["m"]
    freq_label, cfg, elig_cfg = ctx["freq_label"], ctx["cfg"], ctx["elig_cfg"]
    elig_result, diagnosis, shortlist = ctx["elig_result"], ctx["diagnosis"], ctx["shortlist"]
    pre_test_dates, pre_test_target = ctx["pre_test_dates"], ctx["pre_test_target"]
    pre_test_regressors, folds = ctx["pre_test_regressors"], ctx["folds"]
    known_ahead_cols, holidays_df = ctx["known_ahead_cols"], ctx["holidays_df"]
    prophet_mode, seasonal_strength_label = ctx["prophet_mode"], ctx["seasonal_strength_label"]

    models_to_fit = [{"model": BENCHMARK, "variant": "benchmark", "family": "classical"}] + shortlist
    total_steps = len(models_to_fit) * len(folds)
    step_count = 0

    fold_results: dict[str, list] = {f"{r['model']}::{r['variant']}": [] for r in models_to_fit}
    fit_errors: dict[str, str] = {}
    # What each model *actually* fit, per fold. Without this a row that
    # silently degraded (a "seasonal" variant that fell back to a
    # non-seasonal fit, a SARIMA whose seasonal order came out inert)
    # is indistinguishable from one that fit what its label claims.
    origin_info: dict[str, dict] = {}
    fit_labels: dict[str, list[str]] = {f"{r['model']}::{r['variant']}": [] for r in models_to_fit}
    fit_degraded: dict[str, list[str]] = {f"{r['model']}::{r['variant']}": [] for r in models_to_fit}
    # How much of the panel the pooled model could legally see at each
    # fold's origin. A local model has no equivalent -- it only ever sees
    # its own series -- so this is keyed per (row, fold) and attached only
    # where the fitter reported it. It is the visible proof that the pool
    # grows with the origin rather than being the whole file every time.
    fold_pool: dict[str, dict[int, dict]] = {}
    # Every validation forecast, not just its score (plan P0.1). Layers L2
    # (blend weights), L3 (starting weights), L4 (error covariance) and L5
    # (error quantiles per horizon) are all computed from these, without
    # refitting anything. Scoped by the stale-result fingerprint like the
    # rest of this result.
    oof: dict[str, dict[str, list]] = {}
    oof_scale: dict[int, float] = {}   # fold -> in-sample naive MAE (the MASE denominator)

    def _record_oof(key: str, fold_index: int, pos, y_true, y_pred, stride: int, base: int = 0) -> None:
        step = max(1, h * max(1, int(stride or 1)))
        entry = oof.setdefault(key, {"fold": [], "position": [], "horizon": [], "y_true": [], "y_pred": [],
                                     "date": []})
        for p_, yt, yp in zip(np.asarray(pos).tolist(), np.asarray(y_true, dtype=float).tolist(),
                              np.asarray(y_pred, dtype=float).tolist()):
            # The calendar date of this point, so other series (layer L4's
            # upper levels) can be lined up with it.
            row = base + int(p_)
            entry["date"].append(str(pd.Timestamp(pre_test_dates.iloc[row]).date())
                                 if 0 <= row < len(pre_test_dates) else None)
            entry["fold"].append(int(fold_index))
            entry["position"].append(int(p_))
            entry["horizon"].append(int(p_) % step + 1)
            entry["y_true"].append(yt if math.isfinite(yt) else None)
            entry["y_pred"].append(yp if math.isfinite(yp) else None)

    def _record_fit(key: str, info: dict, fold_index: int) -> None:
        label = (info or {}).get("label")
        if label:
            fit_labels[key].append(label)
        if (info or {}).get("degraded"):
            fit_degraded[key].append((info or {}).get("degraded_reason") or "degraded")
        if (info or {}).get("pooled_series") is not None:
            fold_pool.setdefault(key, {})[fold_index] = {
                "pooled_series": info["pooled_series"],
                "pooled_rows": info["pooled_rows"],
                "cutoff": info.get("cutoff"),
            }

    for fold in folds:
        # Clip bounds refit from THIS fold's train rows, so an earlier
        # fold never inherits a limit that a later fold's validation rows
        # helped set.
        fold_source = _winsorized_for_window(pre_test_target, ctx["pre_test_winsorize_idx"], fold.train_periods)
        fold_train_target = fold_source.iloc[:fold.train_periods].reset_index(drop=True)
        fold_train_dates = pre_test_dates.iloc[:fold.train_periods].reset_index(drop=True)
        y_true_all = fold_source.iloc[fold.train_periods:fold.train_periods + fold.validate_periods].to_numpy()
        naive_mae = in_sample_mae_naive(fold_train_target.to_numpy(), m)
        oof_scale[fold.index] = float(naive_mae) if naive_mae else None

        # The benchmark walks the same origins as everything else, or its
        # MASE and MSE would be measuring a different forecast task from
        # the models they are the denominator for.
        b_pos, b_mean, b_lo, b_hi, _bn, _bs, b_info = _rolling_origin_forecast(
            ctx, BENCHMARK, "benchmark", None, fold_source, pre_test_dates, pre_test_regressors,
            fold.train_periods, h, fold.validate_periods, with_intervals=True,
        )
        y_true = y_true_all[b_pos]
        mse_naive_this_fold = paired_mse(y_true, b_mean)
        bench_metrics = evaluate_fold(y_true, b_mean, b_lo, b_hi, naive_mae, mse_naive_this_fold, None, fold.index)
        # The benchmark's forecast by position in the window, so each
        # model's skill is taken over exactly the points both forecast.
        bench_at = np.full(len(y_true_all), np.nan)
        bench_at[b_pos] = b_mean
        bench_key = f"{BENCHMARK}::benchmark"
        fold_results[bench_key].append(bench_metrics)
        _record_oof(bench_key, fold.index, b_pos, y_true, b_mean, _bs, fold.train_periods)
        benchmark_mase_this_fold = bench_metrics.mase
        step_count += 1
        progress_cb(step_count, total_steps, f"fold {fold.index}/{len(folds)} · {BENCHMARK}")

        for row in shortlist:
            model_name, variant = row["model"], row["variant"]
            key = f"{model_name}::{variant}"
            progress_cb(step_count, total_steps, f"fold {fold.index}/{len(folds)} · {model_name} · {variant}")
            try:
                pos, mean_arr, lo_arr, hi_arr, n_org, stride, info = _rolling_origin_forecast(
                    ctx, model_name, variant, None, fold_source, pre_test_dates, pre_test_regressors,
                    fold.train_periods, h, fold.validate_periods, with_intervals=True,
                )
                if pos.size == 0:
                    raise ValueError("no origin produced a forecast")
                # A strided model scores a subset of the window, so its
                # truth vector is that subset -- never the full one.
                # A strided model scores a subset of the window, so the
                # benchmark MSE it is measured against has to be that same
                # subset -- otherwise the skill score compares errors over
                # two different sets of days.
                fold_metrics = evaluate_fold(y_true_all[pos], mean_arr, lo_arr, hi_arr, naive_mae,
                                             None, benchmark_mase_this_fold, fold.index,
                                             y_bench=bench_at[pos])
                fold_results[key].append(fold_metrics)
                _record_oof(key, fold.index, pos, y_true_all[pos], mean_arr, stride, fold.train_periods)
                origin_info[key] = {"n_origins": n_org, "stride": stride, "points": int(pos.size)}
                _record_fit(key, info, fold.index)
            except Exception as exc:  # noqa: BLE001 - one model's failure shouldn't sink the whole run
                fit_errors[key] = str(exc)
                runlog.get().warning("fit failed: %s · %s · fold %s/%s · series %r: %s: %s",
                                     model_name, variant, fold.index, len(folds), series_key or "",
                                     type(exc).__name__, exc)
            step_count += 1

    diagnosis_label = diagnosis.label
    rows_out = []
    bench_agg = aggregate_fold_metrics(fold_results[f"{BENCHMARK}::benchmark"])
    # Per-fold benchmark MASE, so each drill-down row can be scaled against
    # the benchmark for its own fold rather than the run-wide average.
    _bench_fold_mase = {fm.fold_index: fm.mase for fm in fold_results[f"{BENCHMARK}::benchmark"]}
    for entry in models_to_fit:
        model_name, variant = entry["model"], entry["variant"]
        key = f"{model_name}::{variant}"
        results = fold_results.get(key, [])
        if not results:
            rows_out.append({"model": model_name, "variant": variant, "family": entry["family"], "failed": True, "error": fit_errors.get(key, "no folds scored")})
            continue
        agg = aggregate_fold_metrics(results)
        caveats = []
        oi = origin_info.get(key)
        if oi and oi["stride"] > 1:
            # The stride is what makes an expensive family affordable, but
            # it spends the very thing the evaluation floor exists to
            # protect: this row's score rests on fewer observations than
            # every other row's, so the comparison is not like-for-like.
            note = (f"scored at every {_ordinal(oi['stride'])} origin "
                    f"({oi['n_origins']} origins, {oi['points']} points)")
            if oi["points"] < ctx["min_eval_points"]:
                note += f" — below the {ctx['min_eval_points']}-point floor the other rows clear"
            caveats.append(note)
        if diagnosis_label in ("Intermittent", "Lumpy"):
            caveats.append("MAPE suppressed on intermittent/lumpy series")
        if agg.coverage_95 is not None and agg.coverage_95 < CAVEAT_COVERAGE_FLOOR:
            caveats.append(f"coverage {agg.coverage_95:.2f} below 0.95")
        if agg.bias_pct is not None and abs(agg.bias_pct) > CAVEAT_BIAS_PCT:
            caveats.append(f"bias {agg.bias_pct:+.1f}% beyond ±5%")
        if model_name != BENCHMARK and agg.fold_wins < CAVEAT_FOLD_WIN_FLOOR:
            caveats.append(f"only {agg.fold_wins}/{agg.fold_total} fold wins")
        # A gate permissive enough to admit "200+ rows, valid feature
        # ratio" candidates will regularly seat models that never had a
        # chance (e.g. Prophet at skill -19.6). Rather than tighten the
        # gate, flag it here so a model that loses outright to the
        # benchmark doesn't sit in the same visual register as one that
        # beats it -- this caveat (via the row's caveats.length check)
        # is what puts it in the same muted styling as any other caveat.
        if model_name != BENCHMARK and underperforms_benchmark(agg.mase, agg.skill, bench_agg.mase):
            scaled = _mase_vs_benchmark(agg.mase, bench_agg.mase)
            mase_str = f"{scaled:.2f}" if scaled is not None else "—"
            # Skill is suppressed on a short evaluation window, and
            # "skill —" in the middle of a sentence reads like a missing
            # number rather than a deliberate omission. Say the part
            # there is evidence for.
            skill_clause = f", skill {agg.skill:.2f}" if agg.skill is not None else ""
            caveats.append(
                f"underperforms Seasonal Naive (MASE {mase_str} against the benchmark's 1.00{skill_clause})"
            )
        degraded_folds = fit_degraded.get(key, [])
        if degraded_folds:
            reasons = sorted(set(degraded_folds))
            caveats.append(
                f"fitted without a seasonal term in {len(degraded_folds)}/{len(results)} folds "
                f"({'; '.join(reasons)}) — this row is not actually a seasonal model"
            )
        rows_out.append({
            "model": model_name, "variant": variant, "family": entry["family"], "failed": False,
            "fit_label": _summarise_fit_labels(fit_labels.get(key, [])),
            # MASE, scaled against the benchmark: the benchmark is exactly
            # 1.00, below 1 beats it, above 1 loses to it.
            #
            # This is NOT Hyndman's MASE, which divides by the naive error
            # measured on TRAIN and therefore puts the benchmark at 1.0 only
            # by coincidence (1.55 on the reference series, because the
            # evaluation window is ~1.5x choppier in absolute terms than the
            # five-year average the denominator was built from). That is a
            # defensible definition and it is what makes MASE comparable
            # across runs -- but it reads as a bug every single time, because
            # "1.0 means as good as naive" is universally taught as a rule of
            # thumb and is not an identity under that definition.
            #
            # `raw_mase` keeps the standard figure for anyone who needs to
            # compare against a MASE quoted elsewhere.
            "mase": _mase_vs_benchmark(agg.mase, bench_agg.mase),
            "raw_mase": agg.mase,
            "mae": agg.mae, "rmse": agg.rmse,
            "mape": None if diagnosis_label in ("Intermittent", "Lumpy") else agg.mape.value,
            "mape_excluded": agg.mape.excluded_count, "mape_total": agg.mape.total_count,
            "smape": agg.smape, "skill": agg.skill, "bias_pct": agg.bias_pct, "coverage_95": agg.coverage_95,
            "fold_wins": agg.fold_wins, "fold_total": agg.fold_total, "by_horizon_mase": agg.by_horizon_mase,
            # What the suppressed columns are suppressed FOR. Without the
            # count and the threshold, an empty SKILL column reads as a
            # bug rather than a refusal to report.
            "points_per_fold": agg.points_per_fold,
            "low_evidence": agg.points_per_fold < LOW_EVIDENCE_POINTS,
            # Resolved per (model, variant): the pooled rows share one
            # family name and differ by booster, so a flat family lookup
            # reported every one of them as untunable.
            "tunable": is_tunable(model_name, variant), "caveats": caveats,
            "is_benchmark": model_name == BENCHMARK,
            "fold_metrics": [
                _fold_metrics_json(fm, _bench_fold_mase.get(fm.fold_index),
                                   fold_pool.get(key, {}).get(fm.fold_index))
                for fm in results
            ],
        })

    rows_out.sort(key=lambda r: (r["failed"], r["mase"] if not r["failed"] and r["mase"] is not None else float("inf")))
    # benchmark always shown, pinned last as a reference row regardless of its MASE (always 1.0-ish by definition)
    bench_row = next((r for r in rows_out if r["is_benchmark"]), None)
    if bench_row:
        rows_out.remove(bench_row)
        rows_out.append(bench_row)

    top2 = [r["model"] + "::" + r["variant"] for r in rows_out if not r["failed"] and not r["is_benchmark"]][:2]

    # Layer L5: calibrated bands from each row's own validation errors.
    # The offsets are what ships; the coverage next to them is CROSS-FOLD
    # (each fold checked against offsets from the others), so it is not
    # flattering itself.
    # Layer L2: the blend, built from the forecasts above (no refitting).
    if _layer_on(session, "ensemble"):
        ens_row = _ensemble_row(session, series_key, rows_out, oof, oof_scale)
        if ens_row is not None:
            bench_at = next((i for i, r in enumerate(rows_out) if r["is_benchmark"]), len(rows_out))
            rows_out.insert(bench_at, ens_row)

    if _layer_on(session, "intervals"):
        for r in rows_out:
            if r.get("failed"):
                continue
            entry = (r.get("ensemble") or {}).get("oof") if r["model"] == ens.ENSEMBLE_MODEL \
                else oof.get(f"{r['model']}::{r['variant']}")
            r["calibrated"] = calibrate_intervals(entry, h) if entry else None
            if r["model"] == ens.ENSEMBLE_MODEL and r["calibrated"]:
                r["coverage_95"] = r["calibrated"].get("coverage_95")

    return {
        "series_key": series_key or "", "is_fallback": False,
        "intermittency_label": diagnosis_label, "n_folds": len(folds),
        "low_evidence_points": LOW_EVIDENCE_POINTS,
        "folds": [{"index": f.index, "train_periods": f.train_periods, "validate_periods": f.validate_periods,
                   "train_end_date": f.train_end_date, "validate_start_date": f.validate_start_date, "validate_end_date": f.validate_end_date}
                  for f in folds],
        "rows": rows_out, "pre_ticked": top2,
        "oof": oof,
        "oof_scale": oof_scale,
        "layers": [k for k in LAYER_DEFS if _layer_on(session, k)],
        "forecast_strategy": cfg["forecast_strategy"], "horizon": h, "seasonal_period": m,
        "warnings": elig_result.warnings,
        # Step 31's "cost shown first" box, computed where the real budget
        # lives rather than guessed at in the template.
        "tuning_budget": {
            "max_trials": MAX_TRIALS,
            "grid_sizes": {f: grid_size(f) for f in MAX_TRIALS},
            "inner_folds": min(TUNING_INNER_FOLDS, len(folds)),
            "methods": list(SEARCH_METHODS),
            "default_timeout_s": INNER_TIMEOUT_S,
        },
    }


TUNING_INNER_FOLDS = 3  # the spec's inner_folds budget


def _score_on_folds(ctx, model_name: str, variant: str, params: dict | None) -> float | None:
    """Mean MASE across the rolling validation folds for one configuration.
    This is step 31's objective, and it never touches the test window --
    `ctx["folds"]` are carved from the pre-test region only.

    Uses the most recent `TUNING_INNER_FOLDS` folds (the spec's
    `inner_folds 3`) and skips interval computation, which MASE doesn't
    read. Both base and tuned configurations go through this same
    function, so the comparison step 31 reports is on identical folds."""
    m, cfg, elig_cfg = ctx["m"], ctx["cfg"], ctx["elig_cfg"]
    pre_test_target, pre_test_dates = ctx["pre_test_target"], ctx["pre_test_dates"]
    scores = []
    for fold in ctx["folds"][-TUNING_INNER_FOLDS:]:
        fold_source = _winsorized_for_window(pre_test_target, ctx["pre_test_winsorize_idx"], fold.train_periods)
        fold_train_target = fold_source.iloc[:fold.train_periods].reset_index(drop=True)
        y_true_all = fold_source.iloc[fold.train_periods:fold.train_periods + fold.validate_periods].to_numpy()
        naive_mae = in_sample_mae_naive(fold_train_target.to_numpy(), m)
        # Same walk as the test window, so validation and test measure the
        # same quantity. Intervals are skipped: MASE does not read them.
        positions, mean_arr, _lo, _hi, _n, _stride, _info = _rolling_origin_forecast(
            ctx, model_name, variant, params, fold_source, pre_test_dates, ctx["pre_test_regressors"],
            fold.train_periods, ctx["h"], fold.validate_periods, with_intervals=False,
        )
        if positions.size == 0:
            continue
        s = mase(y_true_all[positions], mean_arr, naive_mae)
        if s is not None:
            scores.append(s)
    return float(np.mean(scores)) if scores else None


# A full refit at every origin is the honest walk-forward, but the cost is
# not uniform: on a 1,200-row series ARIMA refits in ~0.9s, RandomForest in
# ~1.2s and SARIMA in ~8s. A hardcoded per-model stride table got this
# wrong in both directions -- it over-strided Prophet (cheap here) and left
# RandomForest at full cost -- because the real cost depends on the series
# length, the feature count and the machine, none of which a table knows.
#
# So the stride is MEASURED. The first origin is fitted anyway, so timing
# it is free; the projected total decides how many of the remaining origins
# to run. On a fast machine or a short series nothing is skipped and all
# the evidence survives.
ORIGIN_TIME_BUDGET_S = 12.0  # per model, per window ("budgeted" mode only)
# The floor is on POINTS SCORED, not on origins. Those are only the same
# thing at h=1, and putting it on origins was wrong there: each origin
# yields h points, so a floor of 4 origins means 120 points at h=30 and
# FOUR at h=1. A real run at h=1 scored ARIMA on 6 observations, which is
# not a weak measurement, it is noise -- and it was being ranked against
# models measured on 60.
MIN_POINTS_SCORED = 20
DEFAULT_ORIGIN_STRIDE = 1

# Kept only as a floor for families whose first fit is unrepresentatively
# cheap (Prophet's first fit warms caches the later ones reuse).
ORIGIN_STRIDE_FLOOR = {}


def _mase_vs_benchmark(model_mase: float | None, bench_mase: float | None) -> float | None:
    """MASE rescaled against the benchmark instead of against train.

    Both inputs were divided by the same in-sample naive MAE, so dividing
    one by the other cancels it: what is left is the ratio of the two
    forecast errors on the evaluation window. The benchmark against itself
    is exactly 1.0.

    Only strictly comparable when both rows were scored on the same origins,
    which is what `evaluation_mode="full"` guarantees; under "budgeted" a
    strided row carries a caveat saying so."""
    if model_mase is None or bench_mase is None or bench_mase == 0:
        return None
    return round(model_mase / bench_mase, 4)


def _ordinal(n: int) -> str:
    """2 -> "2nd", not "2th"."""
    n = int(n)
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def origin_stride(model_name: str) -> int:
    """The stride before measurement -- always 1 now. Retained because the
    step 30 caveat and the tests read it, and because a family can still be
    pinned here if one ever needs to be."""
    return ORIGIN_STRIDE_FLOOR.get(model_name, DEFAULT_ORIGIN_STRIDE)


def _measured_stride(elapsed_s: float, total_origins: int, h: int = 1,
                     budget_s: float = ORIGIN_TIME_BUDGET_S) -> int:
    """How many origins to skip so this model stays inside its time budget.

    `elapsed_s` is the cost of one already-fitted origin. Striding spends
    evidence, so it is bounded by MIN_POINTS_SCORED -- expressed in points,
    because each origin contributes h of them and a bound on origins means
    wildly different amounts of evidence at different horizons."""
    if elapsed_s <= 0 or total_origins <= 1:
        return 1
    projected = elapsed_s * total_origins
    if projected <= budget_s:
        return 1
    stride = int(math.ceil(projected / budget_s))
    # Origins needed to reach the point floor, then the stride that leaves
    # at least that many.
    origins_needed = max(1, int(math.ceil(MIN_POINTS_SCORED / max(1, h))))
    return max(1, min(stride, max(1, total_origins // origins_needed)))


def _rolling_origin_forecast(ctx, model_name, variant, params, source, dates, regressors_df,
                             base_train: int, h: int, eval_size: int, with_intervals: bool = True):
    """Walk the evaluation window forward, forecasting h steps from each
    origin and comparing against the actuals that follow it.

    Origins are NON-OVERLAPPING: origin 0 predicts rows 1..h, origin h
    predicts h+1..2h, and so on. Independent errors, honest variance, and
    ceil(eval_size/h) fits instead of one per row. At h=1 that is exactly
    the "predict day 1, observe it, predict day 2" walk -- 60 forecasts and
    60 errors over a 60-row window. At h=30 over the same window it is 2.

    History fed to each origin is the ACTUAL series up to that point, never
    the model's own predictions: this measures h-step accuracy repeatedly,
    not error compounding over 60 steps.

    Returns (positions, mean, lower, upper, n_origins, stride) where
    `positions` indexes into the evaluation window -- with a stride > 1 it
    is a subset, so the caller scores only what was actually forecast.
    """
    stride = origin_stride(model_name)
    # Every origin, no exceptions: each day in the window is checked and
    # every model is scored on the same evidence, so the ranking is a
    # comparison rather than an estimate.
    full_evidence = ctx["cfg"].get("evaluation_mode", DEFAULT_EVALUATION_MODE) == "full"
    total_origins = max(1, math.ceil(eval_size / max(1, h)))
    step = max(1, h * stride)
    measured = False
    positions: list[int] = []
    means: list[float] = []
    los: list[float] = []
    his: list[float] = []
    n_origins = 0
    last_info: dict = {}

    # The interval's width is a property of the model and this window, not
    # of each origin: the out-of-fold residual CV that sizes it re-fits the
    # estimator several times, and recomputing that at all 20 origins was
    # 64% of RandomForest's runtime and 64% of XGBoost's. It is measured at
    # the first origin and the half-width per step is reused, which is the
    # same fixed-model reasoning the walk already rests on.
    half_width: np.ndarray | None = None

    # The model's STRUCTURE -- ARIMA/SARIMA order, ETS configuration -- is
    # selected at the first origin and reused for the rest of this window,
    # exactly like the interval above and for the same reason. The
    # coefficients are still re-estimated at every origin, so the walk
    # stays honest; what is fixed is which model is being walked. Owned
    # per walk, so each fold and the test window still choose their own.
    structure: dict = {}

    k = 0
    while k < eval_size:
        steps = min(h, eval_size - k)
        if steps <= 0:
            break
        n_train = base_train + k
        want_intervals = with_intervals and half_width is None
        t_origin = time.perf_counter()
        fc = _fit_one_model(
            model_name, variant,
            source.iloc[:n_train].reset_index(drop=True), dates.iloc[:n_train].reset_index(drop=True),
            dates, source, regressors_df, n_train, steps, ctx["m"], ctx["freq_label"], ctx["cfg"],
            ctx["known_ahead_cols"], ctx["elig_cfg"], ctx["seasonal_strength_label"], ctx["prophet_mode"],
            ctx["holidays_df"], ctx["cfg"]["forecast_strategy"], params=params,
            with_intervals=want_intervals, intermittency_label=ctx["diagnosis"].label,
            imputation_overrides=ctx["imputation_overrides"], structure=structure,
            panel=ctx.get("panel"), series_key=ctx.get("series_key"),
            pooled_cache=ctx.get("pooled_cache"),
            pooled_cfg=ctx.get("pooled_cfg"),
            pooled_known_ahead_cols=ctx.get("pooled_known_ahead_cols"),
        )
        mean = np.asarray(fc.mean, dtype=float)[:steps]
        if want_intervals and fc.lower is not None and fc.upper is not None:
            hw = (np.asarray(fc.upper, dtype=float) - np.asarray(fc.lower, dtype=float))[:steps] / 2.0
            if np.isfinite(hw).all():
                # Pad to h so a final short origin can still index into it.
                half_width = np.resize(hw, h) if len(hw) < h else hw[:h]
        if with_intervals and half_width is not None:
            lo = mean - half_width[:steps]
            hi = mean + half_width[:steps]
        else:
            lo = np.asarray(fc.lower, dtype=float)[:steps] if fc.lower is not None else np.full(steps, np.nan)
            hi = np.asarray(fc.upper, dtype=float)[:steps] if fc.upper is not None else np.full(steps, np.nan)
        last_info = fc.info or {}
        positions.extend(range(k, k + steps))
        means.extend(mean.tolist())
        los.extend(lo.tolist())
        his.extend(hi.tolist())
        n_origins += 1

        if full_evidence:
            k += step
            continue
        if not measured and n_origins >= 2:
            # Measured on the SECOND origin, not the first. The first
            # carries the one-off interval CV, which for a tree model is
            # roughly four times the steady-state cost -- timing it made
            # the projection ~4x too high and strided RandomForest down to
            # 12 points when it could comfortably afford 60. The second
            # origin is the honest per-origin cost, and it is an origin the
            # walk wanted anyway.
            measured = True
            stride = max(stride, _measured_stride(time.perf_counter() - t_origin, total_origins - 1, h))
            step = max(1, h * stride)
        k += step

    lower = np.asarray(los, dtype=float)
    upper = np.asarray(his, dtype=float)
    if not np.isfinite(lower).all() or not np.isfinite(upper).all():
        lower = upper = None
    return (np.asarray(positions, dtype=int), np.asarray(means, dtype=float),
            lower, upper, n_origins, stride, last_info)


def _ensemble_row(session: dict, series_key: str | None, rows: list[dict], oof: dict,
                  oof_scale: dict) -> dict | None:
    """The step 30 row for layer L2, from stored validation forecasts.

    Members are automatic unless the user picked them for this series.
    The row's score is expanding-fold (weights never see the fold they are
    graded on) and is scaled against the benchmark ON THE SAME POINTS, so
    it reads exactly like every other row's MASE."""
    cfg = _layers_config(session)["ensemble"]
    auto, left_out = ens.auto_members(rows, oof, f"{BENCHMARK}::benchmark")
    chosen = ((session.get("ensemble_members") or {}).get(series_key or ""))
    members = [k for k in chosen if k in oof] if chosen is not None else auto
    candidates = sorted({f"{r['model']}::{r['variant']}" for r in rows
                         if not r.get("failed") and r["model"] != ens.ENSEMBLE_MODEL
                         and f"{r['model']}::{r['variant']}" in oof})
    # "Tunable" here means "ticking it tunes its members": the weights are
    # never tuned, they are re-solved after step 31 (see _retune_ensemble).
    tunable_members = [k for k in members if is_tunable(*k.split("::", 1))]
    base = {"model": ens.ENSEMBLE_MODEL, "variant": ens.ENSEMBLE_VARIANT, "family": "ensemble",
            "is_benchmark": False, "tunable": bool(tunable_members), "tunes_members": tunable_members,
            "fold_metrics": [], "caveats": []}
    method = (session.get("ensemble_method") or {}).get(series_key or "") or ens.AUTO
    built = ens.build(oof, members, oof_scale, cap=float(cfg.get("max_weight", ens.DEFAULT_CAP)),
                      loss=cfg.get("loss", "mae"), method=method) if len(members) >= 2 else None
    meta = {"auto": chosen is None, "auto_members": auto, "left_out": left_out,
            "candidates": candidates, "members": members,
            "method_requested": method, "methods": list(ens.METHODS), "method_labels": ens.METHOD_LABELS}
    if built is None:
        if len(members) < 2 and chosen is None:
            msg = (f"only {len(members)} model qualifies automatically -- the others do not beat seasonal "
                   f"naive on validation. Tick another model below to combine anyway.")
        elif len(members) < 2:
            msg = "tick at least two models to combine."
        else:
            msg = "these models have no validation points in common to fit weights on."
        return {**base, "failed": True, "error": msg, "ensemble": meta}
    bench = oof.get(f"{BENCHMARK}::benchmark")
    bench_raw = None
    if bench:
        keep = set(zip(built["oof"]["fold"], built["oof"]["position"]))
        per_fold = {}
        for f, p, yt, yp in zip(bench["fold"], bench["position"], bench["y_true"], bench["y_pred"]):
            if (f, p) in keep and yt is not None and yp is not None:
                per_fold.setdefault(f, []).append(abs(yt - yp))
        vals = [np.mean(v) / oof_scale[f] for f, v in per_fold.items() if oof_scale.get(f)]
        bench_raw = float(np.mean(vals)) if vals else None
    scaled = lambda v: _mase_vs_benchmark(v, bench_raw)  # noqa: E731
    best = built["best_member"]
    # The full metric set, fold by fold, from the blend's stored validation
    # forecasts -- the same evaluate_fold every other row goes through, so
    # RMSE, MAPE, sMAPE, skill, bias and fold wins mean the same thing here.
    # Skill and fold wins are against the benchmark ON THE SAME POINTS.
    bench_at_point = {}
    if bench:
        for f, p, yp in zip(bench["fold"], bench["position"], bench["y_pred"]):
            bench_at_point[(f, p)] = yp
    by_fold: dict = {}
    eo = built["oof"]
    for f, p, yt, yp in zip(eo["fold"], eo["position"], eo["y_true"], eo["y_pred"]):
        if yt is None or yp is None:
            continue
        d = by_fold.setdefault(f, {"t": [], "p": [], "b": []})
        d["t"].append(yt)
        d["p"].append(yp)
        bp = bench_at_point.get((f, p))
        d["b"].append(np.nan if bp is None else bp)
    fold_results, fold_bench = [], []
    for f in sorted(by_fold):
        d, scale = by_fold[f], oof_scale.get(f)
        if not scale:
            continue
        yt, yp, yb = np.array(d["t"]), np.array(d["p"]), np.array(d["b"])
        has_bench = bool(np.isfinite(yb).any())
        bench_fold_mase = (float(np.nanmean(np.abs(yt - yb))) / scale) if has_bench else None
        fold_results.append(evaluate_fold(yt, yp, None, None, scale, float("nan"), bench_fold_mase, f,
                                          y_bench=yb if has_bench else None))
        fold_bench.append(bench_fold_mase)
    agg = aggregate_fold_metrics(fold_results) if fold_results else None
    bench_row = next((r for r in rows if r.get("is_benchmark")), None)
    # MAPE is dropped where the step 30 table drops it (intermittent series).
    mape_off = bench_row is not None and bench_row.get("mape") is None and bench_row.get("mase") is not None
    caveats = [f"scored on folds {', '.join(str(f) for f in built['scored_folds'])} with weights "
               f"from earlier folds only; members re-scored on the same points"]
    if not built["beats_best_member"]:
        caveats.insert(0, f"no gain over {best.replace('::', ' · ')} alone -- left unticked for step 32")
    if built["unused_members"]:
        caveats.insert(0, "the optimiser gave ~0% to " + ", ".join(k.replace("::", " · ") for k in built["unused_members"])
                       + " -- it does not help this blend")
    return {
        **base, "failed": False,
        "fit_label": f"{len([w for w in built['weights'].values() if w > 0])} members · "
                     f"{ens.METHOD_LABELS[built['method']].lower()}"
                     f"{' (best of 3)' if built['method_auto'] else ' (your pick)'}",
        "mase": scaled(built["raw_mase"]), "raw_mase": built["raw_mase"],
        "mae": built["mae"],
        "rmse": agg.rmse if agg else None,
        "mape": None if (agg is None or mape_off) else agg.mape.value,
        "mape_excluded": agg.mape.excluded_count if agg else None,
        "mape_total": agg.mape.total_count if agg else None,
        "smape": agg.smape if agg else None, "skill": agg.skill if agg else None,
        "bias_pct": agg.bias_pct if agg else None,
        # The blend has no band of its own; with layer L5 on, its calibrated
        # band's cross-fold coverage is filled in where it is calibrated.
        "coverage_95": None,
        "fold_wins": agg.fold_wins if agg else None, "fold_total": agg.fold_total if agg else None,
        "points_per_fold": agg.points_per_fold if agg else built["points"],
        "low_evidence": bool(agg and agg.points_per_fold < LOW_EVIDENCE_POINTS),
        "by_horizon_mase": [scaled(v) if v is not None else None for v in agg.by_horizon_mase] if agg else None,
        "fold_metrics": [_fold_metrics_json(fm, b) for fm, b in zip(fold_results, fold_bench)],
        "caveats": caveats,
        "no_gain": not built["beats_best_member"],
        "ensemble": {**meta, "members": members, "left_out": left_out,
                     "weights": built["weights"], "cap": built["cap"], "loss": built["loss"],
                     "beats_best_member": built["beats_best_member"],
                     "method": built["method"], "method_auto": built["method_auto"],
                     "method_scores": {m: scaled(v) for m, v in built["method_scores"].items()},
                     "unused_members": built["unused_members"],
                     "member_mase": {k: scaled(v) for k, v in built["member_raw_mase"].items()},
                     "best_member": best, "best_member_mase": scaled(built["member_raw_mase"][best]),
                     "oof": built["oof"]},
    }


@app.post("/api/files/<file_id>/ensemble")
def set_ensemble_members(file_id):
    """Body: {"series": key, "members": [...] | null, "method": name | null}.
    null hands that choice back to the automatic rule. Re-solves from the stored step 29
    forecasts -- nothing is refitted -- and clears the step 32-35 results
    that described the old blend."""
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    if not _layer_on(session, "ensemble"):
        return error("Switch on layer L2 (Combine models) at step 18.5 first.")
    body = request.get_json(silent=True) or {}
    series_key = body.get("series") or ""
    fit = (session.get("fit_results") or {}).get(series_key)
    if not fit or "oof" not in fit:
        return error("Run steps 28-30 for this series first.", 409)
    # Each field is changed only when it is sent, so picking a method keeps
    # the member choice and vice versa. null hands either back to "auto".
    if "members" in body:
        members = body["members"]
        if members is not None and (not isinstance(members, list) or not all(isinstance(m, str) for m in members)):
            return error("members must be a list of 'model::variant' keys, or null.")
        session.setdefault("ensemble_members", {})[series_key] = members
    if "method" in body:
        method = body["method"]
        if method is not None and method not in ens.METHODS:
            return error(f"method must be one of {list(ens.METHODS)} or null (best of the three).")
        session.setdefault("ensemble_method", {})[series_key] = method
    rows = [r for r in fit["rows"] if r["model"] != ens.ENSEMBLE_MODEL]
    row = _ensemble_row(session, series_key or None, rows, fit["oof"], fit.get("oof_scale") or {})
    if row is not None and _layer_on(session, "intervals") and not row.get("failed"):
        row["calibrated"] = calibrate_intervals(row["ensemble"]["oof"], fit["horizon"])
        if row["calibrated"]:
            row["coverage_95"] = row["calibrated"].get("coverage_95")
    bench_at = next((i for i, r in enumerate(rows) if r["is_benchmark"]), len(rows))
    fit["rows"] = rows[:bench_at] + ([row] if row else []) + rows[bench_at:]
    for k in ("tune_results", "refit_results", "refit_state", "download_selection"):
        (session.get(k) or {}).pop(series_key, None)
    return jsonify({"result": fit})


def _member_oof(ctx: dict, model: str, variant: str, params: dict | None) -> dict:
    """One model's validation forecasts on EVERY fold, in the step 29
    format, for a given configuration (a tuned member's winning params).
    The same walk step 29 runs: per-fold clip bounds, non-overlapping
    origins, actual history fed at each origin."""
    h = ctx["h"]
    out = {"fold": [], "position": [], "horizon": [], "y_true": [], "y_pred": [], "date": []}
    for fold in ctx["folds"]:
        source = _winsorized_for_window(ctx["pre_test_target"], ctx["pre_test_winsorize_idx"], fold.train_periods)
        y_true_all = source.iloc[fold.train_periods:fold.train_periods + fold.validate_periods].to_numpy()
        pos, mean_arr, _lo, _hi, _n, stride, _info = _rolling_origin_forecast(
            ctx, model, variant, params, source, ctx["pre_test_dates"], ctx["pre_test_regressors"],
            fold.train_periods, h, fold.validate_periods, with_intervals=False)
        step = max(1, h * max(1, int(stride or 1)))
        for p_, yp in zip(np.asarray(pos).tolist(), np.asarray(mean_arr, dtype=float).tolist()):
            yt = float(y_true_all[p_])
            row = fold.train_periods + int(p_)
            out["fold"].append(int(fold.index))
            out["position"].append(int(p_))
            out["horizon"].append(int(p_) % step + 1)
            out["y_true"].append(yt if math.isfinite(yt) else None)
            out["y_pred"].append(yp if math.isfinite(yp) else None)
            out["date"].append(str(pd.Timestamp(ctx["pre_test_dates"].iloc[row]).date())
                               if row < len(ctx["pre_test_dates"]) else None)
    return out


def _retune_ensemble(session: dict, series_key: str | None, ctx: dict, ens_row: dict,
                     tuning: dict, bench_val_mase: float | None) -> dict:
    """Layer L2 after step 31, decided on VALIDATION only.

    A member keeps its tuned configuration only if it beats its base on
    the validation folds by the promotion margin (the same 3% step 32
    uses). Each kept member gets one validation walk with its tuned params
    so its forecasts exist on every fold; then the weights are re-solved
    (best of 3, honest expanding-fold) from the members actually used.
    Mutates `ens_row["params"]` so step 32, refit and the bundle use the
    tuned members and the new weights."""
    fit = (session.get("fit_results") or {}).get(series_key or "") or {}
    oof = dict(fit.get("oof") or {})
    scale = fit.get("oof_scale") or {}
    before_row = next((r for r in fit.get("rows") or [] if r["model"] == ens.ENSEMBLE_MODEL), {}) or {}
    weights_before = dict(ens_row["params"]["weights"])
    members = [k for k, w in weights_before.items() if w > 0]
    sv = lambda v: _mase_vs_benchmark(v, bench_val_mase)  # noqa: E731
    decisions, member_params = [], {}
    for k in members:
        m_, v_ = k.split("::", 1)
        t = tuning.get(k)
        if t is None:
            decisions.append({"key": k, "used": "base",
                              "reason": "nothing to tune" if not is_tunable(m_, v_) else "not ticked for tuning"})
            continue
        base_v, tuned_v = t.base_score, t.best_score
        better = base_v is not None and tuned_v is not None and tuned_v < base_v * PROMOTION_MARGIN
        d = {"key": k, "base_val": sv(base_v), "tuned_val": sv(tuned_v), "used": "tuned" if better else "base"}
        if better:
            d["reason"] = (f"{(1 - tuned_v / base_v) * 100:.1f}% better on validation, "
                           f"clears the {(1 - PROMOTION_MARGIN) * 100:.0f}% margin")
            member_params[k] = dict(t.best_params or {})
            oof[k] = _member_oof(ctx, m_, v_, member_params[k])
        elif base_v is not None and tuned_v is not None and tuned_v < base_v:
            d["reason"] = (f"only {(1 - tuned_v / base_v) * 100:.1f}% better on validation; "
                           f"{(1 - PROMOTION_MARGIN) * 100:.0f}% margin required")
        else:
            d["reason"] = "the search found nothing better than the base configuration"
        decisions.append(d)
    info = {"members": decisions, "weights_before": weights_before,
            "method_before": (before_row.get("ensemble") or {}).get("method"),
            "val_before": before_row.get("mase"), "changed": bool(member_params)}
    if not member_params:
        info.update({"weights_after": weights_before, "method_after": info["method_before"],
                     "val_after": info["val_before"]})
        return info
    cfg = _layers_config(session)["ensemble"]
    method = (session.get("ensemble_method") or {}).get(series_key or "") or ens.AUTO
    built = ens.build(oof, members, scale, cap=float(cfg.get("max_weight", ens.DEFAULT_CAP)),
                      loss=cfg.get("loss", "mae"), method=method)
    if built is None:
        info.update({"weights_after": weights_before, "method_after": info["method_before"],
                     "val_after": info["val_before"], "note": "could not re-solve; kept the step 30 weights"})
        return info
    bench = oof.get(f"{BENCHMARK}::benchmark") or {}
    keep = set(zip(built["oof"]["fold"], built["oof"]["position"]))
    per_fold = {}
    for f_, p_, yt, yp in zip(bench.get("fold", []), bench.get("position", []), bench.get("y_true", []),
                              bench.get("y_pred", [])):
        if (f_, p_) in keep and yt is not None and yp is not None:
            per_fold.setdefault(f_, []).append(abs(yt - yp))
    vals = [np.mean(v) / (scale.get(f_) or scale.get(str(f_))) for f_, v in per_fold.items()
            if scale.get(f_) or scale.get(str(f_))]
    bench_raw = float(np.mean(vals)) if vals else None
    ens_row["params"] = {"weights": dict(built["weights"]), "member_params": member_params}
    info.update({
        "weights_after": dict(built["weights"]), "method_after": built["method"],
        "val_after": _mase_vs_benchmark(built["raw_mase"], bench_raw),
        "best_member": built["best_member"],
        "best_member_val": _mase_vs_benchmark(built["member_raw_mase"][built["best_member"]], bench_raw),
        "beats_best_member": built["beats_best_member"],
    })
    # Layer L5: the ensemble's bands from its NEW validation errors.
    if _layer_on(session, "intervals"):
        cal = calibrate_intervals(built["oof"], ctx["h"])
        if cal:
            ctx.setdefault("interval_offsets", {})[f"{ens.ENSEMBLE_MODEL}::{ens.ENSEMBLE_VARIANT}"] = cal["offsets"]
    return info


def _ensemble_params(session: dict, series_key: str | None) -> dict | None:
    """{"weights": ...} of this series' step 30 ensemble row, if any."""
    fit = (session.get("fit_results") or {}).get(series_key or "") or {}
    row = next((r for r in fit.get("rows") or [] if r["model"] == ens.ENSEMBLE_MODEL and not r.get("failed")), None)
    return {"weights": dict(row["ensemble"]["weights"])} if row else None


def _calibrated_offsets(session: dict, series_key: str | None) -> dict:
    """{"<model>::<variant>": offsets} from this series' step 30 result,
    when layer L5 is on. Empty otherwise -- and the fingerprint guarantees
    a step 30 result is never from an older split or setting."""
    if not _layer_on(session, "intervals"):
        return {}
    fit = (session.get("fit_results") or {}).get(series_key or "") or {}
    out = {}
    for r in fit.get("rows") or []:
        cal = r.get("calibrated")
        if cal and cal.get("offsets"):
            out[f"{r['model']}::{r['variant']}"] = cal["offsets"]
    return out


def _score_on_test(ctx, model_name: str, variant: str, params: dict | None,
                   benchmark_mse: float | None = None,
                   benchmark: dict | None = None,
                   keep_forecast: bool = False) -> dict | None:
    """Step 32: fit on ALL pre-test history (train + validation) and score
    the held-out test window once. Every model is scored here in the same
    pass -- scoring several doesn't burn the window, going back to tune
    again after seeing these numbers would.

    Reports the full metric set, not just MASE. MASE stays the only thing
    the gate decides on (and the only thing step 31 ranks trials by), but
    a promotion decision is easier to sanity-check when you can see
    whether the winner is also better on bias and coverage -- per the
    spec's own "MAPE/R2 report, don't rank" split."""
    m, cfg, elig_cfg = ctx["m"], ctx["cfg"], ctx["elig_cfg"]
    dates, target, regressors_df = ctx["dates"], ctx["target"], ctx["regressors_df"]
    test_mask = ctx["test_mask"]
    n_test = int(test_mask.sum())
    if n_test == 0:
        return None

    train_rows = len(ctx["pre_test_target"])
    # Bounds from all pre-test rows -- which is exactly what this stage is
    # allowed to see. The test rows are still clipped; they just don't get
    # to say where the clip lands.
    source = _winsorized_for_window(target, ctx["winsorize_idx"], train_rows)
    y_true = source[test_mask].to_numpy()
    fold_train_target = source.iloc[:train_rows].reset_index(drop=True)
    fold_train_dates = ctx["pre_test_dates"]
    naive_mae = in_sample_mae_naive(fold_train_target.to_numpy(), m)

    # Walk the window forward h steps at a time rather than asking for one
    # n_test-step forecast. With the evaluation floor in force those are
    # different questions: at h=1 over 60 rows this is 60 next-day
    # forecasts, where the single call was a 60-step-ahead forecast wearing
    # a next-day label.
    positions, mean_arr, lo_arr, hi_arr, n_origins, stride, _info = _rolling_origin_forecast(
        ctx, model_name, variant, params, source, dates, regressors_df,
        train_rows, ctx["h"], n_test, with_intervals=True,
    )
    if positions.size == 0:
        return None
    y_true = y_true[positions]

    fc = ForecastResult(mean_arr, lo_arr, hi_arr, _info)
    mse = paired_mse(y_true, mean_arr)
    # Skill over the points the model AND the benchmark both forecast.
    # `benchmark` is the benchmark's forecast by window position (from a
    # `keep_forecast=True` call); the scalar `benchmark_mse` is the
    # fallback for a caller that only has the number.
    by_pos = benchmark
    if by_pos is not None:
        skill = paired_skill(y_true, mean_arr, [by_pos.get(int(p), np.nan) for p in positions])
    else:
        skill = skill_score(mse, benchmark_mse) if benchmark_mse else None
    mape_result = mape(y_true, fc.mean)
    bias_result = bias(y_true, fc.mean)
    intermittent = ctx["diagnosis"].label in ("Intermittent", "Lumpy")
    out = {
        "mase": mase(y_true, fc.mean, naive_mae),
        "mae": mae(y_true, fc.mean),
        "rmse": rmse(y_true, fc.mean),
        # Suppressed on sparse series for the same reason as step 30's table:
        # a MAPE next to a pile of zeros is a technically-defined number
        # that means nothing.
        "mape": None if intermittent else mape_result.value,
        "mape_excluded": mape_result.excluded_count,
        "mape_total": mape_result.total_count,
        "smape": smape(y_true, fc.mean),
        "r2_oos": r2_out_of_sample(y_true, fc.mean),
        "skill": skill,
        "bias_pct": bias_result.relative_pct,
        "coverage_95": (coverage_95(y_true, fc.lower, fc.upper)
                        if fc.lower is not None and fc.upper is not None else None),
        "mse": mse,
        # How the score was produced, so a strided model is never compared
        # against a full walk without the difference being visible.
        "n_origins": n_origins,
        "origin_stride": stride,
        "points_scored": int(positions.size),
        "n_test_periods": n_test,
        "label": (fc.info or {}).get("label"),
    }
    # Layer L5 on the held-out window: the offsets step 30 measured, applied
    # to this test forecast. The one check of the bands that nothing in
    # their making has seen.
    offsets = (ctx.get("interval_offsets") or {}).get(f"{model_name}::{variant}")
    if offsets is not None:
        step = max(1, ctx["h"] * max(1, int(stride or 1)))
        ks = [int(p) % step + 1 for p in positions]
        p10, p90 = interval_band(mean_arr, offsets, 0.1, ks), interval_band(mean_arr, offsets, 0.9, ks)
        p2, p97 = interval_band(mean_arr, offsets, 0.025, ks), interval_band(mean_arr, offsets, 0.975, ks)
        out["calibrated"] = {
            "coverage_80": interval_coverage(y_true, p10, p90),
            "coverage_95": interval_coverage(y_true, p2, p97),
            "pinball": float(np.mean([v for v in (pinball(y_true, interval_band(mean_arr, offsets, q, ks), q)
                                                  for q in (0.1, 0.5, 0.9)) if v is not None] or [np.nan])),
            # A tuned configuration has no validation walk of its own
            # stored; it is checked with its base configuration's offsets.
            "offsets_from": "step 30 validation errors (base configuration)",
        }
    if keep_forecast:
        # Not for the response: the caller pops it before anything is
        # stored or sent. Used only to pair the benchmark with each model.
        out["_forecast_by_pos"] = {int(p): float(v) for p, v in zip(positions, mean_arr)}
    return out


def _run_tuning_and_gate(job, progress_cb, session: dict, series_key: str | None, tune_keys: list[str],
                         method: str = DEFAULT_SEARCH_METHOD, timeout_s: float | None = INNER_TIMEOUT_S,
                         carry_keys: list[str] | None = None):
    """Steps 31 + 32 in one pass: tune the models ticked for tuning on the
    validation folds, then score the models ticked to carry forward (base,
    and tuned where it exists) once on the held-out test window and apply
    the promotion gate. Returns the table step 33 renders.

    Two separate selections, because they are two separate costs and two
    separate questions. Tuning is a whole rolling walk per trial and the
    user should be able to spend it on one model; carrying a model to the
    test window is one fit, and they may still want to see it scored.
    Tuning a model necessarily carries it -- a tuned configuration with no
    test score could never be promoted -- so that implication is applied
    HERE rather than trusted to the checkbox logic in the browser.

    `carry_keys=None` means every shortlist row, which is what this ran
    before the two controls were separated."""
    progress_cb(0, 1, "rebuilding fold context…")
    ctx = _series_fit_context(session, series_key)
    if ctx["stop"]:
        return ctx["stop"]
    ctx["interval_offsets"] = _calibrated_offsets(session, series_key)

    shortlist = ctx["shortlist"]
    tune_set = set(tune_keys or [])
    if carry_keys is None:
        carry_set = {f"{r['model']}::{r['variant']}" for r in shortlist}
    else:
        carry_set = set(carry_keys) | tune_set   # tuning implies carrying
    ens_params = _ensemble_params(session, series_key) if _layer_on(session, "ensemble") else None
    ens_key = f"{ens.ENSEMBLE_MODEL}::{ens.ENSEMBLE_VARIANT}"
    # Ticking the Ensemble for tuning tunes its members: the weights are
    # never tuned, they are re-solved afterwards from the members used.
    tune_ensemble = bool(ens_params) and ens_key in tune_set
    if tune_ensemble:
        shortlisted = {f"{r['model']}::{r['variant']}" for r in shortlist}
        for k, w in ens_params["weights"].items():
            m_, v_ = k.split("::", 1)
            if w > 0 and k in shortlisted and is_tunable(m_, v_):
                tune_set.add(k)
                carry_set.add(k)
    scored = [r for r in shortlist if f"{r['model']}::{r['variant']}" in carry_set]
    if ens_params and (carry_keys is None or ens_key in carry_set):
        scored.append({"model": ens.ENSEMBLE_MODEL, "variant": ens.ENSEMBLE_VARIANT,
                       "family": "ensemble", "params": ens_params})
    to_tune = [r for r in scored if f"{r['model']}::{r['variant']}" in tune_set and is_tunable(r["model"], r["variant"])]

    total_trials = sum(trial_budget(r["model"], method) for r in to_tune)
    # +1 test-window fit per base row, +1 per tuned row, +1 for the benchmark
    total_steps = total_trials + len(scored) + len(to_tune) + 1
    done = 0

    def bump(msg):
        nonlocal done
        done += 1
        progress_cb(done, total_steps, msg)

    # The benchmark's own score on the SAME validation folds. Without it
    # the VAL column is train-referenced while the TEST column beside it
    # is benchmark-referenced -- two different scales under two headings
    # that read as one metric, which makes the VAL->TEST gap look like
    # model degradation when part of it is just the divisor changing.
    # One seasonal-naive pass over the folds; it is the cheapest model here.
    try:
        bench_val_mase = _score_on_folds(ctx, BENCHMARK, "benchmark", None)
    except Exception:  # noqa: BLE001
        bench_val_mase = None

    # ---------------------------------------------------- step 31: tuning
    tuning: dict[str, object] = {}
    for row in to_tune:
        key = f"{row['model']}::{row['variant']}"

        def _cb(i, budget, _row=row):
            progress_cb(done + i, total_steps, f"tuning {_row['model']} · trial {i}/{budget}")

        result = tune_model(
            row["model"], row["variant"],
            score_fn=lambda p, _row=row: _score_on_folds(ctx, _row["model"], _row["variant"], p),
            seed=abs(hash(key)) % (2 ** 31), progress_cb=_cb,
            method=method, timeout_s=timeout_s,
        )
        tuning[key] = result
        done += result.n_trials
        progress_cb(done, total_steps, f"tuned {row['model']}")

    # The ensemble, after its members were tuned: validation decides base
    # vs tuned per member, then the weights are re-solved. The test window
    # has not been touched yet -- it meets the ensemble once, below.
    ens_tuning = None
    ens_scored = next((r for r in scored if r["model"] == ens.ENSEMBLE_MODEL), None)
    if tune_ensemble and ens_scored is not None:
        progress_cb(done, total_steps, "ensemble · re-solving weights from the members used")
        ens_tuning = _retune_ensemble(session, series_key, ctx, ens_scored, tuning, bench_val_mase)

    # ------------------------------------- step 32: one pass over the test window
    bench_test = None
    try:
        bench_test = _score_on_test(ctx, BENCHMARK, "benchmark", None, keep_forecast=True)
    except Exception:  # noqa: BLE001
        bench_test = None
    bump(f"test window · {BENCHMARK}")

    no_test_window = bench_test is None
    bench_mse = (bench_test or {}).get("mse")
    bench_fc = (bench_test or {}).pop("_forecast_by_pos", None)
    # Captured BEFORE the display value is overwritten below. Reading it
    # afterwards -- which is what used to happen -- handed every consumer
    # a literal 1.0: the display scaling became `raw / 1.0` (i.e. no
    # scaling at all, while the benchmark row still printed a fabricated
    # 1.00), and the hard floor compared raw MASE against a flat 1.0
    # instead of against the benchmark's actual score. `loses_to_benchmark`
    # documents at length why the flat reading is wrong and then never saw
    # anything else.
    bench_raw_mase = (bench_test or {}).get("mase")
    if bench_test is not None:
        # Skill is measured against the benchmark, so the benchmark's own
        # skill is 0 by definition -- same as the step 30 table shows.
        bench_test["skill"] = 0.0
        bench_test["raw_mase"] = bench_raw_mase
        bench_test["mase"] = 1.0

    rows_out = []
    for row in scored:
        model_name, variant = row["model"], row["variant"]
        key = f"{model_name}::{variant}"
        tuned = tuning.get(key)

        # The base row's VAL figure has to come from the same folds the
        # tuner scored on, or the base/tuned columns aren't comparable.
        # For a tuned row that's trial 0's score, already computed; for an
        # untuned row it's one extra pass.
        if tuned is not None:
            base_val = tuned.base_score
        else:
            try:
                base_val = _score_on_folds(ctx, model_name, variant, row.get("params"))
            except Exception:  # noqa: BLE001
                base_val = None

        base_test, base_err = None, None
        try:
            base_test = _score_on_test(ctx, model_name, variant, row.get("params"),
                                       benchmark_mse=bench_mse, benchmark=bench_fc)
        except Exception as exc:  # noqa: BLE001
            base_err = str(exc)
        bump(f"test window · {model_name} base")

        tuned_test, tuned_err = None, None
        if tuned is not None:
            try:
                tuned_test = _score_on_test(ctx, model_name, variant, tuned.best_params,
                                            benchmark_mse=bench_mse, benchmark=bench_fc)
            except Exception as exc:  # noqa: BLE001
                tuned_err = str(exc)
            bump(f"test window · {model_name} tuned")

        # Skill is computed inside `_score_on_test` from the benchmark's
        # MSE, and comes back None whenever that was not available at the
        # time. Backfilled here from the two numbers the row already
        # carries, so a blank SKILL means "no benchmark to compare
        # against" and nothing else -- reported as every TEST SKILL cell
        # reading "—" beside rows that plainly beat the benchmark.
        for d in (base_test, tuned_test):
            if d is not None and d.get("skill") is None and d.get("mse") is not None:
                d["skill"] = skill_score(d["mse"], bench_mse) if bench_mse else None

        base_test_mase = (base_test or {}).get("mase")
        tuned_test_mase = (tuned_test or {}).get("mase")
        bench_mase = bench_raw_mase
        # Same scaling as step 30, so the two screens agree on what "1.00"
        # means: the benchmark, exactly. The gate below still adjudicates on
        # the RAW figures -- dividing every row by the same positive
        # constant leaves the ordering and the multiplicative margin
        # untouched, so no promotion decision changes.
        for d, raw in ((base_test, base_test_mase), (tuned_test, tuned_test_mase)):
            if d is not None:
                d["raw_mase"] = raw
                d["mase"] = _mase_vs_benchmark(raw, bench_mase)

        base_floored = loses_to_benchmark(base_test_mase, bench_mase) if not no_test_window else False
        gate = None
        if tuned is not None:
            gate = evaluate_promotion(base_test_mase, tuned_test_mase, tuned.wide_spread)

        entry = {
            "model": model_name, "variant": variant, "family": row.get("family"),
            "base": {
                # Scaled against the benchmark's own fold score, so VAL and
                # TEST mean the same thing: 1.00 is the benchmark, below 1
                # beats it.
                # Non-empty only for a configuration defined by its params
                # (the L2 ensemble's weights); step 34 refits with these.
                "params": row.get("params") or {},
                "val_mase": _mase_vs_benchmark(base_val, bench_val_mase),
                "raw_val_mase": base_val,
                "test": base_test, "error": base_err,
                "not_eligible": bool(base_floored),
                "not_eligible_reason": (
                    f"loses to {BENCHMARK} on held-out data "
                    f"(MASE {_mase_vs_benchmark(base_test_mase, bench_mase):.2f} against the benchmark's 1.00)"
                    if base_floored and base_test_mase is not None and bench_mase is not None else
                    ("no test score" if base_test is None and not no_test_window else None)
                ),
            },
            "tuned": None,
        }

        if tuned is not None:
            tuned_floored = loses_to_benchmark(tuned_test_mase, bench_mase) if not no_test_window else False
            entry["tuned"] = {
                "val_mase": _mase_vs_benchmark(tuned.best_score, bench_val_mase),
                "raw_val_mase": tuned.best_score,
                "base_val_mase": _mase_vs_benchmark(tuned.base_score, bench_val_mase),
                "test": tuned_test, "error": tuned_err,
                "n_trials": tuned.n_trials, "n_scored": tuned.n_scored,
                "budget_trials": tuned.budget_trials,
                "method": tuned.method,
                "best_params": tuned.best_params,
                # On the same scale as the two columns beside it on the
                # step 31 table. `spread_ratio` is a ratio of val scores,
                # so a common divisor cancels and it is left alone.
                "median_val_mase": _mase_vs_benchmark(tuned.median_score, bench_val_mase),
                "spread_ratio": tuned.spread_ratio,
                "wide_spread": tuned.wide_spread, "improved_on_validation": tuned.improved,
                "stopped_reason": tuned.stopped_reason,
                "promoted": bool(gate and gate.promoted),
                "gate_margin": gate.margin if gate else None,
                "delta_pct": gate.delta_pct if gate else None,
                "gate_reason": gate.reason if gate else None,
                "not_eligible": bool(tuned_floored),
                "not_eligible_reason": (
                    f"loses to {BENCHMARK} on held-out data "
                    f"(MASE {_mase_vs_benchmark(tuned_test_mase, bench_mase):.2f} against the benchmark's 1.00)"
                    if tuned_floored and tuned_test_mase is not None and bench_mase is not None else None
                ),
            }
        if model_name == ens.ENSEMBLE_MODEL and ens_tuning is not None:
            entry["ensemble_tuning"] = ens_tuning
        rows_out.append(entry)

    _assign_selection_status(rows_out)
    offered = [r for r in rows_out if r["base"]["status"] != NOT_ELIGIBLE
               or (r["tuned"] and r["tuned"]["status"] != NOT_ELIGIBLE)]

    return {
        "series_key": series_key or "", "rows": rows_out,
        "benchmark_test": bench_test,
        "no_test_window": no_test_window,
        "no_model_helped": len(offered) == 0,
        "tuned_count": len(to_tune),
        # The VAL column is scored on the tuner's inner folds, not on all
        # of them. Both counts travel so the screen can say which, rather
        # than printing a number beside step 30's and leaving the reader
        # to assume they cover the same folds.
        "val_folds": min(TUNING_INNER_FOLDS, len(ctx["folds"])),
        "total_folds": len(ctx["folds"]),
        "search_space": SEARCH_SPACE_REFERENCE,
        "method": method,
        "budget": {"max_trials": MAX_TRIALS, "timeout_s": timeout_s, "early_stop_patience": EARLY_STOP_PATIENCE},
        "benchmark_val_mase": bench_val_mase,
        "promotion_margin": PROMOTION_MARGIN, "wide_spread_margin": WIDE_SPREAD_MARGIN,
        "pre_ticked": _default_download_pick(rows_out),
    }


def _assign_selection_status(rows_out: list[dict]) -> None:
    """Step 32's outcome table, applied to each row: which of base/tuned is
    selectable, which is recommended, which is disabled and why."""
    for r in rows_out:
        base, tuned = r["base"], r["tuned"]
        if base["not_eligible"]:
            base["status"] = NOT_ELIGIBLE
        elif tuned is None:
            base["status"] = NOT_TUNED
        elif tuned["promoted"]:
            base["status"] = SUPERSEDED
        else:
            base["status"] = RECOMMENDED
        base["recommended"] = base["status"] == RECOMMENDED

        if tuned is None:
            continue
        if tuned["not_eligible"]:
            tuned["status"] = NOT_ELIGIBLE
            tuned["recommended"] = False
        elif tuned["promoted"]:
            tuned["status"] = PROMOTED
            tuned["recommended"] = True
        else:
            tuned["status"] = REJECTED
            tuned["recommended"] = False


def _default_download_pick(rows_out: list[dict], local_only: bool = False) -> list[str]:
    """Step 33 default-ticks the overall winner so the common path is one
    click -- the best test MASE among rows that are actually selectable.

    "Selectable" has to mean exactly what the screen renders as a tickable
    box, and a REJECTED tuned configuration does not: it renders an
    "enable" pill behind an explicit override. Skipping only NOT_ELIGIBLE
    here let the gate's own reject win the default, because a tuned config
    is usually rejected for missing the promotion MARGIN while still
    holding the best raw test MASE -- exactly the row this function looks
    for. The result was a tick with no checkbox to show it: the footer
    read "1 checked", nothing appeared ticked, and refit would have
    deployed a configuration the gate turned down with no override
    recorded against the run."""
    candidates = []
    for r in rows_out:
        # The panel screen asks this question of the LOCAL models only --
        # the pooled model is one verdict for the whole file and gets its
        # own row there, so letting it win a series' default would put the
        # same decision in two places and let them disagree.
        if local_only and r["model"] == GLOBAL_MODEL:
            continue
        for cfg_name in ("base", "tuned"):
            c = r[cfg_name]
            if not c or c["status"] in (NOT_ELIGIBLE, REJECTED):
                continue
            score = (c.get("test") or {}).get("mase")
            if score is not None:
                candidates.append((score, f"{r['model']}::{r['variant']}::{cfg_name}"))
    if not candidates:
        # Nothing beat the benchmark. Step 32's rule is to offer the
        # benchmark rather than to offer nothing, so it is what gets
        # pre-ticked -- the common path stays one click even here.
        return [f"{BENCHMARK}::benchmark::base"]
    return [min(candidates, key=lambda kv: kv[0])[1]]


# ==========================================================================
# Phase G, steps 34-35: refit on full history, then export
# ==========================================================================
def _tune_rows(session: dict, series_key: str | None) -> list[dict]:
    """The step 32 table for this series, or [] if it hasn't been run."""
    return ((session.get("tune_results", {}) or {}).get(series_key or "") or {}).get("rows", []) or []


def _resolve_picks(session: dict, series_key: str | None, picks: list[str]) -> list[dict]:
    """Turn the step 33 tick-boxes into the exact configurations to refit.

    A key is "<model>::<variant>::<base|tuned>". Nothing is re-derived
    here: the hyperparameters come from the stored step 32 row, which is
    the same object the screen rendered. Re-searching at this point --
    even with the same budget -- can land on different orders than were
    validated, and then the number the user saw no longer describes the
    model in the bundle.
    """
    table = (session.get("tune_results", {}) or {}).get(series_key or "") or {}
    by_key = {f"{r['model']}::{r['variant']}": r for r in _tune_rows(session, series_key)}
    forced = set((session.get("force_enabled", {}) or {}).get(series_key or "", []))
    # "No model helped" is a legitimate, reportable result, and step 32's
    # rule for it is to OFFER the benchmark rather than to offer nothing.
    # The screen already says the benchmark is what to use; without this
    # the user is told that and then handed no way to take it.
    if table.get("no_model_helped") and table.get("benchmark_test"):
        by_key[f"{BENCHMARK}::benchmark"] = {
            "model": BENCHMARK, "variant": "benchmark", "family": "classical",
            "base": {"status": RECOMMENDED, "recommended": True, "val_mase": None,
                     "test": table["benchmark_test"], "not_eligible": False},
            "tuned": None,
        }
    # A pooled configuration belongs to the PANEL, not to a series: one
    # set of hyperparameters, fitted on the pool, forecasting every series
    # it covers. So it is resolvable for a series that was never carried
    # into 31-33 on its own -- and it has to be, or refitting the pooled
    # model across its pool would silently cover only the series that
    # happened to be carried.
    panel_results = session.get("panel_tune_results", {}) or {}

    out = []
    for key in picks:
        parts = key.split("::")
        if len(parts) != 3 or parts[2] not in CONFIG_NAMES:
            continue
        model, variant, config_name = parts
        row = by_key.get(f"{model}::{variant}")
        # When a panel search ran, IT is the authority on the pooled
        # configuration and on whether that configuration clears a series'
        # floor -- not the row left in that series' own gate table, which
        # was written before the search and scores a different
        # configuration. Two sources disagreed, and the one the screen
        # shows is this one, so a series could be listed as deployable at
        # 32-33 and then silently dropped at 34.
        if model == GLOBAL_MODEL and (row is None or variant in panel_results):
            panel = panel_results.get(variant) or {}
            per_series = {e["series_key"]: e for e in (panel.get("series") or [])}
            mine = per_series.get(series_key or "", {})
            promoted = bool(panel.get("promoted"))
            row = {
                "model": GLOBAL_MODEL, "variant": variant, "family": "tree",
                "base": {"status": (NOT_ELIGIBLE
                                    if (mine.get("test_base") is None or mine["test_base"] >= 1.0)
                                    else RECOMMENDED),
                         "recommended": not promoted,
                         "val_mase": mine.get("val_base"),
                         "test": {"mase": mine.get("test_base"), "skill": mine.get("skill_base")},
                         "not_eligible": (mine.get("test_base") is None
                                          or mine["test_base"] >= 1.0)},
                # Offered whenever the search produced parameters, not
                # only when the gate promoted them. The gate's margin says
                # which configuration SHIPS BY DEFAULT; choosing the other
                # one is the user's call, and refusing to resolve it meant
                # picking "tuned" on a held-back model silently refit
                # nothing. The hard floor is the one rule that still
                # overrides the choice.
                "tuned": ({"status": (NOT_ELIGIBLE
                                      if (mine.get("test_tuned") is None or mine["test_tuned"] >= 1.0)
                                      else (PROMOTED if promoted else REJECTED)),
                           "recommended": bool(promoted),
                           "val_mase": mine.get("val_tuned"),
                           "test": {"mase": mine.get("test_tuned"), "skill": mine.get("skill_tuned")},
                           "best_params": panel.get("best_params") or {},
                           "not_eligible": (mine.get("test_tuned") is None
                                            or mine["test_tuned"] >= 1.0)}
                          if panel.get("best_params") else None),
            }
        if row is None:
            continue
        cfg = row.get(config_name)
        if not cfg:
            continue
        # The hard floor from step 32 still holds here. A configuration
        # that loses to the benchmark on held-out data is never deployable,
        # and a force-enable at step 33 only ever covered "rejected"
        # (tuning didn't help), never "not eligible".
        if cfg.get("status") == NOT_ELIGIBLE:
            continue
        out.append({
            "model": model, "variant": variant, "config_name": config_name,
            "params": (cfg.get("best_params") or {}) if config_name == "tuned" else (cfg.get("params") or {}),
            "test_metrics": cfg.get("test"),
            "val_mase": cfg.get("val_mase"),
            "forced_override": key in forced,
            "recommended": bool(cfg.get("recommended")),
            "gate_reason": cfg.get("gate_reason"),
            "status": cfg.get("status"),
        })
    return out


def _series_label_map(session: dict) -> dict:
    confirmed = session["confirmed"]
    return {o.key: o for o in list_series_options(
        session["cleaned_df"], confirmed["date_column"], confirmed["group_keys"])}


def _panel_gate(session: dict) -> dict:
    """Steps 32-33 for the whole file: one row per series, one per pooled
    model, each saying what it would carry into step 34.

    Nothing is recomputed. The cross-series run at 31-33 already scored
    every series against its own test window and every pooled model
    against the median of the series it covers, and stored both; this
    reads them back.

    The split is the one steps 28-30 already make, for the same reason. A
    series row reports the best configuration fitted on that series
    ALONE. A pooled model is one model serving every series and carries
    one verdict for all of them, so it cannot be a row in a per-series
    list -- it gets its own table, and the tick there means "deploy this
    pooled model", not "deploy it for this one series".
    """
    options = _series_label_map(session)
    stored = session.get("tune_results", {}) or {}
    panel_stored = session.get("panel_tune_results", {}) or {}

    series_rows = []
    for key, option in options.items():
        table = stored.get(key) or {}
        rows_out = table.get("rows") or []
        if not rows_out:
            series_rows.append({
                "series_key": key, "label": option.label, "rows": option.length,
                "scored": False, "ships": None, "pre_ticked": [], "n_offered": 0,
                "no_model_helped": False,
                "note": "not scored — carry it at 28-30",
            })
            continue
        picks = _default_download_pick(rows_out, local_only=True)
        ships = None
        for r in rows_out:
            for cfg_name in ("base", "tuned"):
                if f"{r['model']}::{r['variant']}::{cfg_name}" not in picks:
                    continue
                cfg = r.get(cfg_name) or {}
                ships = {"model": r["model"], "variant": r["variant"],
                         "config": cfg_name,
                         "test_mase": (cfg.get("test") or {}).get("mase"),
                         "status": cfg.get("status")}
        offered = [r for r in rows_out
                   if r["model"] != GLOBAL_MODEL
                   and ((r["base"] or {}).get("status") != NOT_ELIGIBLE
                        or ((r.get("tuned") or {}).get("status") not in (None, NOT_ELIGIBLE)))]
        series_rows.append({
            "series_key": key, "label": option.label, "rows": option.length,
            "scored": True, "ships": ships, "pre_ticked": picks,
            "n_offered": len(offered),
            "no_model_helped": bool(table.get("no_model_helped")),
            "note": None,
        })

    # ------------------------------------------------- the pooled rows
    # A pooled model's series are ITS OWN. It is fitted on the pool and
    # scored on the series the panel search covered, neither of which has
    # anything to do with which series were carried into 31-33 one at a
    # time. Reading its coverage off the per-series gate tables -- which
    # only exist for carried series -- made a model searched on five
    # series report "covers 1 series" on the very next screen.
    pcfg = _pooled_config(session)
    pool = [k for k in (pcfg.get("series") or []) if k in (pcfg.get("available_series") or [])]
    pooled_rows = []
    for variant in (pcfg.get("estimators") or []):
        panel = panel_stored.get(variant) or {}
        searched = bool(panel)
        promoted = bool(panel.get("promoted"))
        config_name = "tuned" if promoted else "base"
        per_base: dict[str, float | None] = {}
        per_tuned: dict[str, float | None] = {}
        per_skill: dict[str, float | None] = {}
        if searched:
            covered = list(panel.get("covered") or [])
            for e in (panel.get("series") or []):
                per_base[e["series_key"]] = e.get("test_base")
                per_tuned[e["series_key"]] = e.get("test_tuned")
                per_skill[e["series_key"]] = e.get("skill_tuned" if promoted else "skill_base")
            per_series = per_tuned if promoted else per_base
            median = panel.get("tuned_test") if promoted else panel.get("base_test")
            note = panel.get("gate_note")
        else:
            # Never searched: the model still exists and was still scored
            # at 28-30, so its coverage is the pool and its numbers come
            # from whichever series' gate tables hold its row.
            covered = list(pool)
            per_series = {}
            for key in covered:
                for r in (stored.get(key) or {}).get("rows") or []:
                    if r.get("model") == GLOBAL_MODEL and r.get("variant") == variant:
                        test = (r.get("base") or {}).get("test") or {}
                        per_series[key] = test.get("mase")
                        per_skill[key] = test.get("skill")
            per_base = dict(per_series)
            median = _panel_median([v for v in per_series.values() if v is not None])
            note = "not searched — its base configuration is what ships"
        # The same hard floor the panel gate applies: a pooled model whose
        # median covered series loses to that series' own benchmark is
        # never deployable, and `_resolve_picks` drops it anyway.
        deployable = median is not None and median < 1.0
        pooled_rows.append({
            "variant": variant,
            "label": POOLED_ESTIMATOR_BY_VARIANT.get(variant, variant),
            "scored": median is not None,
            "deployable": deployable,
            "blocked_reason": None if deployable else (
                "the median covered series loses to its own benchmark on held-out data"
                if median is not None else "it has no held-out score"),
            "n_blocked": sum(1 for v in per_series.values() if v is not None and v >= 1.0),
            "promoted": promoted, "config": config_name, "searched": searched,
            "test_median": median,
            # Median of each covered series' skill against its own
            # benchmark, for the configuration that ships -- the same
            # summary the MASE headline uses.
            "test_skill": _panel_median(list(per_skill.values())),
            "base_test": panel.get("base_test"),
            "tuned_test": panel.get("tuned_test"),
            "n_covered": len(covered),
            "covered": covered,
            # Step 32's floor is per series as well as per panel: a
            # pooled model that loses to a SERIES' own benchmark is not
            # deployable for that series, whatever the median says.
            # `_resolve_picks` drops it there, so the plan has to agree or
            # the run finishes with fewer bundles than were asked for and
            # nothing saying which.
            "series": [{"series_key": k, "label": options[k].label if k in options else k,
                        "test_mase": per_series.get(k),
                        "test_skill": per_skill.get(k),
                        "test_base": per_base.get(k), "test_tuned": per_tuned.get(k),
                        "eligible": per_series.get(k) is not None and per_series[k] < 1.0,
                        "eligible_base": per_base.get(k) is not None and per_base[k] < 1.0,
                        "eligible_tuned": per_tuned.get(k) is not None and per_tuned[k] < 1.0}
                       for k in covered],
            "n_deployable_series": sum(1 for k in covered
                                       if per_series.get(k) is not None and per_series[k] < 1.0),
            # Whether there IS a tuned configuration to choose. The gate
            # picks one, but which of the two to deploy is the user's call
            # -- a search that lost by less than the margin is still a
            # configuration they may have reasons to prefer.
            "has_tuned": bool(searched and panel.get("best_params")),
            "median_base": panel.get("base_test") if searched else median,
            "median_tuned": panel.get("tuned_test") if searched else None,
            # Skill for each choosable configuration, so the column follows
            # the base/tuned toggle the same way the MASE column does.
            "skill_base": panel.get("base_skill") if searched else _panel_median(list(per_skill.values())),
            "skill_tuned": panel.get("tuned_skill") if searched else None,
            "gate_note": note or ("promoted by the panel search" if promoted else "base kept"),
            "pick_key": f"{GLOBAL_MODEL}::{variant}::{config_name}",
        })
    pooled_rows.sort(key=lambda r: r["label"])

    return {
        "series": series_rows,
        "pooled": pooled_rows,
        "promotion_margin": PROMOTION_MARGIN,
        "n_scored": sum(1 for r in series_rows if r["scored"]),
    }


def _run_panel_refit(job, progress_cb, session: dict, work: list[dict]):
    """Step 34 across the panel: every series that has something to refit,
    with exactly the configurations that apply to it.

    `work` is already resolved -- one entry per series, carrying its own
    local picks plus any pooled configuration whose POOL includes it. The
    two are assembled separately on purpose: a series is ticked for its
    own models, and a pooled model is ticked for the whole pool it was
    fitted on. Adding the pooled pick only to the ticked series meant one
    ticked series produced one pooled refit, for a model that forecasts
    six.

    Each series' result is stored exactly where the per-series refit
    stores it, so step 35 and `open` read one shape.
    """
    done, failed = [], []
    total = max(len(work), 1)
    for i, entry in enumerate(work):
        key = entry.get("key") or ""
        picks = list(entry.get("picks") or [])
        if not picks:
            continue
        progress_cb(i, total, f"series {i + 1}/{len(work)} · {key or '(single series)'}")

        def inner(cur, tot, message="", _i=i):
            progress_cb(_i, total, message or f"series {_i + 1}/{len(work)}")

        if not _job_is_current(session, job):
            break
        session.setdefault("download_selection", {})[key] = picks
        try:
            result = _run_final_refit(job, inner, session, key or None, picks)
        except Exception as exc:  # noqa: BLE001
            runlog.get().exception("refit-all: series %r failed", key)
            failed.append({"series_key": key, "error": str(exc)})
            continue
        if isinstance(result, dict) and result.get("error"):
            failed.append({"series_key": key, "error": result["error"]})
            continue
        if not _job_is_current(session, job):
            break
        session.setdefault("refit_results", {})[key] = result
        done.append(result)
    progress_cb(total, total, f"{len(done)} series refit")
    # Kept on the session, not only in the job result: a series that could
    # not be refit leaves no entry in `refit_results`, so without this the
    # screen simply shows fewer rows than were asked for and says nothing.
    if _job_is_current(session, job):
        session["panel_refit_failed"] = failed
    return {"series": [r["series_key"] for r in done], "n_series": len(done),
            "failed": failed}


def _panel_refit_work(session: dict, series_entries: list[dict],
                      pooled: list[str]) -> list[dict]:
    """Turn the two tick-lists at 32-33 into one per-series work plan.

    A pooled tick is keyed by booster on the screen and by configuration
    here, and it carries its own coverage -- the pool it was fitted on --
    which has nothing to do with which series were ticked beside it.
    """
    gate = _panel_gate(session)
    defaults = {r["series_key"]: r["pre_ticked"] for r in gate["series"]}
    by_variant = {r["variant"]: r for r in gate["pooled"]}

    work: dict[str, list[str]] = {}
    order: list[str] = []
    for entry in series_entries:
        if not isinstance(entry, dict):
            continue
        key = entry.get("key") or ""
        picks = list(entry.get("picks") or defaults.get(key) or [])
        if entry.get("forced"):
            session.setdefault("force_enabled", {})[key] = list(entry["forced"])
        if key not in work:
            work[key] = []
            order.append(key)
        for pk in picks:
            if pk not in work[key]:
                work[key].append(pk)

    for raw in pooled:
        # A booster, a configuration key, or {variant, config} -- the last
        # is how the screen says "deploy the tuned one" for a model the
        # gate would have shipped as base.
        want_cfg = None
        if isinstance(raw, dict):
            want_cfg = raw.get("config")
            raw = str(raw.get("variant") or "")
        else:
            raw = str(raw)
        row = by_variant.get(raw)
        if row is None:
            row = next((r for r in gate["pooled"] if r["pick_key"] == raw), None)
        if row is None:
            continue
        cfg_name = want_cfg if want_cfg in CONFIG_NAMES else row["config"]
        if cfg_name == "tuned" and not row.get("has_tuned"):
            cfg_name = "base"
        pick_key = f"{GLOBAL_MODEL}::{row['variant']}::{cfg_name}"
        # The floor is per configuration as well as per series: choosing
        # the tuned one does not exempt it from having to beat the
        # benchmark on the series it is deployed to.
        field = "eligible_tuned" if cfg_name == "tuned" else "eligible_base"
        if not any(e.get(field) for e in row["series"]):
            continue
        for entry in row["series"]:
            if not entry.get(field):
                continue
            key = entry["series_key"]
            if key not in work:
                work[key] = []
                order.append(key)
            if pick_key not in work[key]:
                work[key].append(pick_key)

    return [{"key": k, "picks": work[k]} for k in order if work[k]]


def _panel_refit(session: dict) -> dict:
    """Step 34 for the whole file: what was refit, split the same way 32-33
    splits it -- the series' own configurations in one table, the pooled
    ones in another."""
    options = _series_label_map(session)
    stored = session.get("refit_results", {}) or {}
    series_rows, pooled_by_variant = [], {}
    for key, option in options.items():
        result = stored.get(key)
        if not result:
            continue
        local, pooled = [], []
        for r in result.get("results") or []:
            (pooled if r.get("model") == GLOBAL_MODEL else local).append(r)
        series_rows.append({
            "series_key": key, "label": option.label,
            "n_rows": result.get("n_rows"), "horizon": result.get("horizon"),
            "history_end": result.get("history_end"),
            "n_configs": len(local), "n_failed": sum(1 for r in local if r.get("error")),
            "configs": [{"key": r.get("key"), "model": r.get("model"),
                         "variant": r.get("variant"), "config": r.get("config"),
                         "error": r.get("error")} for r in local],
        })
        for r in pooled:
            v = r.get("variant")
            slot = pooled_by_variant.setdefault(v, {
                "variant": v,
                "label": POOLED_ESTIMATOR_BY_VARIANT.get(v, v),
                "series": [], "n_failed": 0, "config": r.get("config"),
            })
            slot["series"].append({"series_key": key, "label": option.label,
                                   "key": r.get("key"), "error": r.get("error")})
            if r.get("error"):
                slot["n_failed"] += 1
    failed = [{**f, "label": options[f["series_key"]].label
               if f.get("series_key") in options else (f.get("series_key") or "(single series)")}
              for f in (session.get("panel_refit_failed") or [])]
    return {"series": series_rows,
            "pooled": sorted(pooled_by_variant.values(), key=lambda r: r["label"]),
            "failed": failed,
            "n_series": len(series_rows)}


def _full_history_series(session: dict, series_key: str | None):
    """Train + validation + test, with the winsorisation bounds taken from
    all of it.

    Everywhere else in Phase G those bounds come from a window's train
    rows only, because letting later rows set the clip applied to earlier
    ones is a leak. Here there are no later rows: every row is training
    data, so the honest bound is the one computed from all of them.
    """
    dates, target, regressors_df, _labels, winsorize_idx = _pre_test_series_data(session, series_key)
    clipped = _winsorized_for_window(target, winsorize_idx, len(target))
    return dates, clipped, regressors_df, winsorize_idx, target


def _winsorize_bounds_json(raw_values: pd.Series, winsorize_idx: list[int], dates: pd.Series) -> dict:
    """The clip actually in force, as two numbers and the dates it applies
    to. Empty when the user confirmed no data errors -- the common case,
    and saying so is better than emitting bounds nothing is clipped to.

    The dates matter as much as the bounds. Winsorisation here is NOT a
    blanket clip: it only ever touches points a human confirmed are data
    errors, and a bundle that clipped every row to the 1st/99th percentile
    would quietly flatten legitimate extremes the model was trained to see.
    The bounds come from the unclipped series, because that is what they
    were computed from."""
    if not winsorize_idx:
        return {}
    valid = pd.to_numeric(raw_values, errors="coerce").dropna()
    if valid.empty:
        return {}
    ds = pd.to_datetime(pd.Series(dates).reset_index(drop=True))
    return {
        "lower_pct": 1.0, "upper_pct": 99.0,
        "lower": float(valid.quantile(0.01)), "upper": float(valid.quantile(0.99)),
        "clipped_dates": [str(ds.iloc[i].date()) for i in winsorize_idx if 0 <= i < len(ds)],
    }


def _imputation_json(fitted: dict | None) -> dict:
    """Every fill the deployed model will apply to a SUPPLIED column, as a
    value rather than as a strategy name. "median" is not reproducible on
    new data; 42.0 is.

    Engineered-feature medians are deliberately not merged in here -- they
    belong to the transformer, key off names the user never supplies, and
    mixing the two makes the readable file unreadable."""
    out: dict[str, dict] = {}
    transformers = _fitted_transformers(fitted)
    imputer = getattr(transformers, "imputer", None) if transformers is not None else None
    if imputer is None:
        return out
    for col, strategy in imputer.strategies.items():
        entry = {"strategy": strategy, "kind": imputer.kinds.get(col)}
        if col in imputer.fills:
            entry["fill_value"] = _jsonable_scalar(imputer.fills[col])
        else:
            entry["fill_value"] = None
            entry["note"] = "left missing on purpose -- the planner declined to fill this column"
        if col in imputer.overridden:
            entry["overridden_by_user"] = True
        out[col] = entry
    return out


def _jsonable_scalar(v):
    if v is None:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        f = float(v)
        return None if not np.isfinite(f) else f
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (pd.Timestamp,)):
        return str(v)
    if isinstance(v, float):
        return v if np.isfinite(v) else None
    return v


def _fitted_transformers(fitted: dict | None):
    """The FoldTransformers a fit produced, whichever ML shape it came in.
    Classical families have none, and that is not an error.

    For the direct strategy this is step 1's object, and only the parts
    that are genuinely SHARED across steps may be read from it -- the
    regressor imputer and the detrending line, both fitted from the same
    `train_row_count` on every step. The medians, the scaler and the
    selected columns are per-step (each step has its own lag plan, so its
    own structural-lag cut, its own candidate columns and its own
    training matrix) and are serialised per step instead."""
    if not fitted:
        return None
    if fitted.get("kind") == "ml_recursive":
        return fitted.get("transformers")
    if fitted.get("kind") == "ml_direct":
        for step in fitted.get("steps", []):
            if step.get("transformers") is not None:
                return step["transformers"]
    return None


def _one_transformer_json(transformers, features: list[str]) -> dict:
    scaler = getattr(transformers, "scaler", None) if transformers is not None else None
    medians = getattr(transformers, "feature_medians", None) if transformers is not None else None
    return {
        "selected_features": list(features or []),
        "feature_medians": {k: _jsonable_scalar(v) for k, v in (medians or {}).items()},
        "feature_scaler": ({k: {"mean": float(v[0]), "std": float(v[1])} for k, v in scaler.items()}
                           if scaler else None),
    }


def _transformer_json(fitted: dict | None, ctx: dict) -> dict:
    """What an ML model needs to rebuild its feature matrix byte-for-byte
    on new data. Near-empty for the classical families, which have no
    feature matrix at all -- and saying "selected_features: []" for ARIMA
    is more honest than omitting the block and leaving the reader to guess.

    **The direct strategy has one transformer per horizon step, not one per
    model.** Step i trains on lag>=i features, so its structural-lag cut,
    its candidate columns, its surviving columns after pruning, its frozen
    medians and its scaler are all different from step 1's. Serialising
    step 1's and reusing it for the rest produced a forecast that was
    correct at h=1 and off by an order of magnitude by h=2 -- the numbers
    looked plausible enough at a glance to ship.
    """
    out = {
        "family": (fitted or {}).get("family"),
        "strategy": None,
        "known_ahead_cols": list(ctx["known_ahead_cols"]),
        "selected_features": [],
        "feature_medians": {},
        "feature_scaler": None,
        "by_step": None,
    }
    if not fitted:
        return out
    if fitted.get("kind") == "ml_recursive":
        out["strategy"] = "recursive"
        out.update(_one_transformer_json(fitted.get("transformers"), fitted.get("features") or []))
    elif fitted.get("kind") in ("ml_direct", "global_direct"):
        out["strategy"] = "direct"
        if fitted.get("kind") == "global_direct":
            # What the pooled fit needs at predict time, beyond the usual
            # per-step transformers: the identity constants it was
            # trained under. Written here so `preprocessing.json` states
            # them in readable form as well as carrying them in the blob.
            out["pooled"] = {
                "estimator": fitted.get("estimator"),
                "target_code": fitted.get("target_code"),
                "target_scale": fitted.get("target_scale"),
                "pooled_series": fitted.get("pooled_series"),
                "pooled_rows": fitted.get("pooled_rows"),
            }
        out["by_step"] = {
            str(st["step"]): _one_transformer_json(st.get("transformers"), st.get("features") or [])
            for st in fitted.get("steps", [])
        }
        # A reader who does not care about the per-step split still gets a
        # straight answer to "which features does this model use".
        first = out["by_step"].get("1") or {}
        out["selected_features"] = first.get("selected_features", [])
        out["feature_medians"] = first.get("feature_medians", {})
        out["feature_scaler"] = first.get("feature_scaler")
    return out


def _preprocessing_for(result, ctx, session, series_key, winsorize_idx, raw_target, dates) -> dict:
    """Step 35.3's document, assembled from what this refit actually
    fitted -- never from the config that was *requested*."""
    if (result.fitted or {}).get("kind") == "ensemble":
        return _ensemble_preprocessing(result, ctx, session, series_key, winsorize_idx, raw_target, dates)
    confirmed = session["confirmed"]
    transformers = _fitted_transformers(result.fitted)
    detrend = getattr(transformers, "detrend", None) if transformers is not None else None
    transform = (result.fitted or {}).get("transform") or {"kind": "none", "lam": None, "shift": 0.0, "sigma2": 0.0}
    known_ahead = list(ctx["known_ahead_cols"])
    doc = preprocessing_document(
        schema={
            "date_column": confirmed["date_column"],
            "target_column": confirmed["target_column"],
            "group_keys": list(confirmed["group_keys"] or []),
            "series_key": series_key or None,
            "exog_known_ahead": known_ahead,
            "exog_other": [c for c in (confirmed["regressors"] or []) if c not in known_ahead],
            "expected_dtypes": {confirmed["date_column"]: "datetime64[ns]",
                                confirmed["target_column"]: "float64"},
            # Which way this file's dates read. Without it the deployed
            # bundle re-guesses from whatever the NEW file's first row
            # happens to be, and `12-08-2025` flips between August and
            # December between training and inference.
            "date_field_order": _date_field_order(session),
            # Step 7's duplicate-timestamp rule. Two rows on one date are
            # summed (or whatever the user picked); a bundle that guessed
            # differently would silently halve or double the level.
            "aggregation": _target_aggregation(session),
            "exog_aggregation": _regressor_aggregation(session),
            # Step 8 reindexes a regular series onto its full calendar
            # grid, so a missing period is a row with a missing value
            # rather than an absent row. A bundle that skipped that would
            # hand the model a series with the slot DELETED -- which
            # silently rotates every lag and seasonal phase after it.
            "reindex_to_grid": not bool(getattr(
                getattr(session.get("cleaning_report"), "frequency", None), "is_irregular", False)),
        },
        frequency=ctx["freq_label"],
        seasonal_period=ctx["m"],
        horizon=ctx["h"],
        gap_provenance=_provenance_label(session, series_key),
        imputation=_imputation_json(result.fitted),
        outlier_bounds={confirmed["target_column"]: _winsorize_bounds_json(raw_target, winsorize_idx, dates)}
        if winsorize_idx else {},
        transform=transform,
        # Layer L1's trend model when this configuration is a hybrid; the
        # bundle adds it back after the tree predicts. The old "linear"
        # entry (a leaking input feature) is no longer produced.
        detrending=((result.fitted or {}).get("hybrid_trend")
                    or ({"type": "linear", "intercept": detrend[0], "slope": detrend[1]} if detrend
                        else {"type": "none"})),
        intermittency_label=ctx["diagnosis"].label,
        seasonality_mode=ctx["prophet_mode"],
        forecast_strategy=ctx["cfg"]["forecast_strategy"],
        feature_budget=ctx["cfg"]["feature_budget"],
        transformer=_transformer_json(result.fitted, ctx),
        calendar={"country": ctx["cfg"]["country"], "subdiv": ctx["cfg"]["subdiv"]},
    )
    doc["min_history_rows"] = _min_history_rows(ctx)
    # Which optimisation layers were on for the run that produced this
    # model, so a deployed bundle says how it was made.
    doc["layers"] = [k for k in LAYER_DEFS if _layer_on(session, k)]
    # Layer L5: the per-horizon error quantiles, in ORIGINAL units, added to
    # the back-transformed forecast by inference.py as p10 / p50 / p90.
    offsets = _calibrated_offsets(session, series_key).get(f"{result.model}::{result.variant}")
    if offsets is not None:
        doc["intervals"] = {"method": "split conformal per horizon", "source": "step 30 validation errors",
                            "offsets": offsets}
    return doc


def _ensemble_preprocessing(result, ctx, session, series_key, winsorize_idx, raw_target, dates) -> dict:
    """Layer L2: every member's own document, built exactly as if that
    member had been refitted alone, plus the weights. The shared parts
    (schema, frequency, horizon) are read off the first member."""
    import types
    members = []
    for mem in result.fitted["members"]:
        sub = types.SimpleNamespace(fitted=mem["fitted"], model=mem["model"], variant=mem["variant"])
        members.append({"key": mem["key"], "weight": mem["weight"],
                        "preprocessing": _preprocessing_for(sub, ctx, session, series_key,
                                                            winsorize_idx, raw_target, dates)})
    doc = {k: v for k, v in members[0]["preprocessing"].items()
           if k not in ("transform", "detrending", "transformer", "intervals", "imputation")}
    doc["ensemble"] = {"weights": dict(result.fitted["weights"]), "members": members}
    doc["layers"] = [k for k in LAYER_DEFS if _layer_on(session, k)]
    offsets = _calibrated_offsets(session, series_key).get(f"{result.model}::{result.variant}")
    if offsets is not None:
        doc["intervals"] = {"method": "split conformal per horizon",
                            "source": "the ensemble's own expanding-fold validation errors",
                            "offsets": offsets}
    return doc


def _min_history_rows(ctx: dict) -> int:
    """How much history a bundle must be handed before it may forecast.

    Derived from the model's own feature plan, not guessed: the longest
    target lag it reads, the longest rolling window plus the horizon, and
    two full seasonal cycles. Without this, a five-row file produced a
    seven-step forecast -- every lag and rolling feature filled from the
    frozen medians, so the numbers came out plausible and were meaningless.
    That is a worse failure than an error, because nothing about it looks
    wrong.
    """
    h, m = ctx["h"], ctx["m"]
    try:
        lags, _, _ = target_lag_plan(h, m, ctx["cfg"]["forecast_strategy"], max_available_lag=10 ** 6)
        windows = rolling_windows_for(m)
    except Exception:  # noqa: BLE001
        lags, windows = [h], [m]
    return int(max([*(lags or [h]), *[w + h for w in (windows or [m])], 2 * m, h + 1]) + 1)


def _target_aggregation(session: dict) -> str:
    """How step 7 collapsed duplicate timestamps for the target."""
    report = session.get("cleaning_report")
    plan = getattr(getattr(report, "duplicates", None), "agg_plan", None) or {}
    return str(plan.get(session["confirmed"]["target_column"], "sum"))


def _regressor_aggregation(session: dict) -> dict:
    report = session.get("cleaning_report")
    plan = getattr(getattr(report, "duplicates", None), "agg_plan", None) or {}
    return {c: str(plan.get(c, "first")) for c in (session["confirmed"]["regressors"] or [])}


def _provenance_label(session: dict, series_key: str | None) -> str:
    """Which step 13 decision this series is carrying. Default is the
    conservative one: an unexplained gap stays NaN."""
    decisions = session.get("provenance_decisions", {}) or {}
    return str(decisions.get(series_key or "", decisions.get("", "ambiguous")) or "ambiguous")


def _run_final_refit(job, progress_cb, session: dict, series_key: str | None, picks: list[str]):
    """Step 34. Every checked configuration, retrained on all available
    history with its exact hyperparameters, and the forward forecast that
    falls out of it.

    The forecast this produces is the first one in the whole run that is
    about the future rather than about a held-out window. It also has no
    score, and never will -- see the module docstring in ingest/refit.py.
    """
    progress_cb(0, 1, "rebuilding context…")
    ctx = _series_fit_context(session, series_key)
    if ctx["stop"]:
        return ctx["stop"]

    configs = _resolve_picks(session, series_key, picks)
    if not configs:
        return {"series_key": series_key or "", "results": [], "no_picks": True,
                "note": "Nothing selectable was checked at step 33."}

    dates, full_target, regressors_df, winsorize_idx, raw_target = _full_history_series(session, series_key)
    h, freq_label = ctx["h"], ctx["freq_label"]
    # Rebuilt over the full span so Prophet sees the holidays that fall in
    # the forecast window, not only the ones inside the pre-test region.
    holidays_df = _prophet_holidays_df(dates, ctx["cfg"]["country"], ctx["cfg"]["subdiv"])

    def fit_fn(model, variant, train_target, train_dates, all_dates, all_target, all_reg, n_train, hh, params):
        return _fit_one_model(
            model, variant, train_target, train_dates, all_dates, all_target, all_reg,
            n_train, hh, ctx["m"], freq_label, ctx["cfg"], ctx["known_ahead_cols"], ctx["elig_cfg"],
            ctx["seasonal_strength_label"], ctx["prophet_mode"], holidays_df,
            ctx["cfg"]["forecast_strategy"], params=params, with_intervals=True,
            intermittency_label=ctx["diagnosis"].label, imputation_overrides=ctx["imputation_overrides"],
            panel=ctx.get("panel"), series_key=ctx.get("series_key"),
            pooled_cache=ctx.get("pooled_cache"),
            pooled_cfg=ctx.get("pooled_cfg"),
            pooled_known_ahead_cols=ctx.get("pooled_known_ahead_cols"),
        )

    results = []
    for i, c in enumerate(configs):
        progress_cb(i, len(configs), f"refitting {c['model']} · {c['config_name']} on {len(full_target)} rows")
        r = refit_one(
            fit_fn, c["model"], c["variant"], c["config_name"], c["params"],
            dates, full_target, regressors_df, h, freq_label,
        )
        r.test_metrics = c["test_metrics"]
        r.val_mase = c["val_mase"]
        r.forced_override = c["forced_override"]
        r.recommended = c["recommended"]
        results.append(r)
    progress_cb(len(configs), len(configs), "done")

    # Held server-side: estimators and transformers don't cross the wire,
    # and step 35 builds every bundle from these exact objects rather than
    # refitting a second time (which would not be the same model).
    session.setdefault("refit_state", {})[series_key or ""] = {
        "results": results,
        "preprocessing": {r.to_json()["key"]: _preprocessing_for(r, ctx, session, series_key, winsorize_idx, raw_target, dates)
                          for r in results if r.error is None},
        "history": {
            "dates": [str(pd.Timestamp(d).date()) for d in pd.to_datetime(dates)],
            "values": [None if pd.isna(v) else float(v) for v in full_target],
            # The regressors travel with the series: a bundle whose model
            # reads a promo flag cannot verify itself against a file that
            # only has dates and a target.
            "regressors": {c: [None if pd.isna(v) else _jsonable_scalar(v)
                               for v in regressors_df[c]] for c in regressors_df.columns},
        },
        "context": {"h": h, "m": ctx["m"], "freq_label": freq_label,
                    "forecast_strategy": ctx["cfg"]["forecast_strategy"],
                    "country": ctx["cfg"]["country"], "subdiv": ctx["cfg"]["subdiv"]},
    }

    return {
        "series_key": series_key or "",
        "results": [r.to_json() for r in results],
        "n_rows": len(full_target),
        "horizon": h,
        "history_end": str(pd.to_datetime(dates).iloc[-1].date()),
        "no_picks": False,
        "n_failed": sum(1 for r in results if r.error),
    }


@app.post("/api/files/<file_id>/refit/start")
def start_refit(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    body = request.get_json(silent=True) or {}
    series_key = body.get("series") or None
    picks = body.get("picks") or []
    if body.get("forced"):
        session.setdefault("force_enabled", {})[series_key or ""] = list(body["forced"])
    session.setdefault("download_selection", {})[series_key or ""] = list(picks)
    job_id = jobs.start_job(_run_final_refit, session, series_key, picks)
    session.setdefault("refit_jobs", {})[series_key or ""] = job_id
    return jsonify({"job_id": job_id})


@app.get("/api/files/<file_id>/gate/panel")
def gate_panel(file_id):
    """The two tables at 32-33 when the file holds a panel."""
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    return jsonify(_panel_gate(session))


@app.post("/api/files/<file_id>/refit/start-panel")
def start_panel_refit(file_id):
    """Step 34 for every series ticked at 32-33, in one job."""
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    body = request.get_json(silent=True) or {}
    # NOT stringified on the way in: a pooled tick may be a booster, a
    # configuration key, or {variant, config} -- and `str()` turned the
    # last one into a Python repr that matched nothing, so choosing the
    # tuned configuration refit nothing at all and said nothing.
    work = _panel_refit_work(session, body.get("series") or [],
                             list(body.get("pooled") or []))
    if not work:
        return error("Nothing is ticked. Tick at least one series or pooled model to refit.", 400)
    job_id = jobs.start_job(_run_panel_refit, session, work)
    session["panel_refit_job"] = job_id
    return jsonify({"job_id": job_id, "series": len(work)})


@app.get("/api/files/<file_id>/refit/panel")
def refit_panel(file_id):
    """The two tables at 34, from the refits already stored."""
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    return jsonify(_panel_refit(session))


@app.get("/api/files/<file_id>/refit/status")
def refit_status(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    job_id = request.args.get("job_id")
    job = jobs.get_job(job_id) if job_id else None
    if not job:
        return error("Unknown job_id.", 404)
    result = _job_status(session, job)
    # Kept per series, so the table can show a finished refit without
    # re-running it -- the same reason fit and tune results are kept.
    # The panel job writes each series' result itself and returns a
    # summary with no `series_key`; storing that under "" would overwrite
    # the single-series slot with something the rest of Phase G cannot read.
    if (result["status"] == "done" and isinstance(result.get("result"), dict)
            and "series_key" in result["result"]):
        session.setdefault("refit_results", {})[result["result"]["series_key"]] = result["result"]
    return jsonify(result)


@app.get("/api/files/<file_id>/refit/result")
def get_stored_refit(file_id):
    """What step 34 produced for one series, if it has run.

    Completes the pattern /fit/result and /tune/result started: opening a
    series' row shows the refit it already has rather than starting
    another one, which on a panel is the most expensive possible way to
    change screen."""
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    stored = (session.get("refit_results") or {}).get(request.args.get("series") or "")
    if stored is None:
        return error("No stored refit for this series.", 404)
    return jsonify({"result": stored})


# ------------------------------------------------- step 35: bundle export
def _refit_state(session: dict, series_key: str | None) -> dict | None:
    return (session.get("refit_state", {}) or {}).get(series_key or "")


def _history_frame(session: dict, state: dict) -> pd.DataFrame:
    """The training series in the INPUT schema, so a bundle can verify
    itself on first run without the user having to supply data before they
    can tell whether it works at all."""
    confirmed = session["confirmed"]
    hist = state["history"]
    frame = pd.DataFrame({confirmed["date_column"]: hist["dates"],
                          confirmed["target_column"]: hist["values"]})
    for col, values in (hist.get("regressors") or {}).items():
        frame[col] = values
    return frame


def _bundle_for(session: dict, series_key: str | None, key: str):
    """(filename, bytes) for one checked configuration, or None."""
    state = _refit_state(session, series_key)
    if not state:
        return None
    result = next((r for r in state["results"] if r.to_json()["key"] == key and r.error is None), None)
    prep = (state.get("preprocessing") or {}).get(key)
    if result is None or prep is None or result.fitted is None:
        return None
    split_result, _ = _compute_split(session)
    is_ensemble = isinstance(result.fitted, dict) and result.fitted.get("kind") == "ensemble"
    builder = build_ensemble_bundle if is_ensemble else build_bundle
    built = builder(
        result_json=result.to_json(), fitted=result.fitted, preprocessing=prep,
        history=_history_frame(session, state),
        manifest_extra={
            "freq_alias": FREQUENCY_TO_PANDAS_ALIAS.get(state["context"]["freq_label"], "D"),
            "test_window_note": f"the last {split_result.eval_size} periods of history",
            "notes": ([
                "Exported under a step 33 force-enable override: tuning did not beat the base "
                "configuration by the promotion margin, and the user overrode that."
            ] if result.forced_override else []),
        },
    )
    # A pooled model is one zip PER SERIES, and every one of them came out
    # with the same name -- three downloads collided in the browser's
    # folder and two were silently renamed. The series goes in the name
    # wherever there is more than one series in the file.
    if built and series_key:
        name, blob = built
        stem, _, ext = name.rpartition(".")
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", series_key).strip("_")
        if safe and safe not in stem:
            built = (f"{stem}__{safe}.{ext}" if ext else f"{name}__{safe}", blob)
    return built


def _comparison_rows(session: dict, series_key: str | None) -> list[dict]:
    """`comparison.csv` -- what each bundle traded away, side by side."""
    state = _refit_state(session, series_key)
    rows = []
    for r in (state or {}).get("results", []):
        if r.error:
            continue
        test = r.test_metrics or {}
        rows.append({
            "model": r.model, "variant": r.variant, "config": r.config_name,
            "recommended": r.recommended, "force_enabled_override": r.forced_override,
            "val_mase": r.val_mase, "test_mase": test.get("mase"), "test_mae": test.get("mae"),
            "test_rmse": test.get("rmse"), "test_mape": test.get("mape"),
            "test_bias_pct": test.get("bias_pct"), "test_coverage_95": test.get("coverage_95"),
            "trained_rows": r.n_rows, "trained_through": r.history_end,
            "forecast_origin": r.origin_date,
        })
    return rows


@app.get("/api/files/<file_id>/bundle")
def download_bundle(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    series_key = request.args.get("series") or None
    key = request.args.get("key") or ""
    built = _bundle_for(session, series_key, key)
    if built is None:
        return error("No refitted model for that selection. Run step 34 first.", 404)
    name, blob = built
    return send_file(io.BytesIO(blob), mimetype="application/zip",
                     as_attachment=True, download_name=name)


@app.get("/api/files/<file_id>/bundles")
def download_all_bundles(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    series_key = request.args.get("series") or None
    state = _refit_state(session, series_key)
    if not state:
        return error("No refitted models. Run step 34 first.", 404)
    built = []
    for r in state["results"]:
        if r.error:
            continue
        one = _bundle_for(session, series_key, r.to_json()["key"])
        if one:
            built.append(one)
    if not built:
        return error("Every selected configuration failed to refit; there is nothing to export.", 409)
    if len(built) == 1:
        name, blob = built[0]
        return send_file(io.BytesIO(blob), mimetype="application/zip",
                         as_attachment=True, download_name=name)
    name, blob = build_multi_bundle(built, _comparison_rows(session, series_key),
                                    session["confirmed"]["target_column"])
    return send_file(io.BytesIO(blob), mimetype="application/zip",
                     as_attachment=True, download_name=name)


@app.get("/api/files/<file_id>/bundles/pooled")
def pooled_bundles_manifest(file_id):
    """Step 35 for one pooled model: its bundle for every series it was
    refit on.

    A pooled bundle is assembled PER SERIES -- the model is one object but
    the forecast it ships is that series' forecast, and a bundle without a
    forecast is not deployable. So the pooled model is one row on the
    screen and one zip per series behind it, rather than a zip that would
    have to carry six forecasts and no way to say which is which.
    """
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    variant = request.args.get("variant") or ""
    if not variant:
        return error("variant is required.")
    label = POOLED_ESTIMATOR_BY_VARIANT.get(variant, variant)
    rows = []
    labels = _series_label_map(session)
    for key in (session.get("refit_results") or {}):
        state = _refit_state(session, key or None)
        if not state:
            continue
        for r in state["results"]:
            if r.model != GLOBAL_MODEL or r.variant != variant:
                continue
            entry = {"series_key": key,
                     "label": labels[key].label if key in labels else (key or "(single series)"),
                     "key": r.to_json()["key"], "config": r.config_name,
                     "error": r.error, "filename": None, "bytes": None}
            if r.error is None:
                built = _bundle_for(session, key or None, entry["key"])
                if built:
                    entry["filename"] = built[0]
                    entry["bytes"] = len(built[1])
                else:
                    entry["error"] = "bundle could not be assembled"
            rows.append(entry)
    rows.sort(key=lambda r: r["label"])
    return jsonify({"variant": variant, "label": label, "series": rows,
                    "ready": any(not r["error"] for r in rows)})


@app.get("/api/files/<file_id>/bundles/pooled/download")
def download_pooled_bundles(file_id):
    """Every zip one pooled model produced, as one download.

    A pooled model is one estimator, so six separate downloads is six
    copies of the same thing to go and fetch. They cannot be collapsed
    into one runnable bundle, though: each carries its own series'
    history, preprocessing and forward forecast, and `inference.py`
    forecasts one series. So this is one FILE holding the set, the same
    shape as "download all" on a series.
    """
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    variant = request.args.get("variant") or ""
    if not variant:
        return error("variant is required.")
    built = []
    for key in (session.get("refit_results") or {}):
        state = _refit_state(session, key or None)
        if not state:
            continue
        for r in state["results"]:
            if r.model != GLOBAL_MODEL or r.variant != variant or r.error is not None:
                continue
            one = _bundle_for(session, key or None, r.to_json()["key"])
            if one:
                built.append(one)
    if not built:
        return error("No pooled bundle to download. Run step 34 first.", 404)
    name, blob = build_multi_bundle(
        built, [], f"{POOLED_ESTIMATOR_BY_VARIANT.get(variant, variant)}_pooled")
    return send_file(io.BytesIO(blob), mimetype="application/zip",
                     as_attachment=True, download_name=name)


@app.get("/api/files/<file_id>/bundles/manifest")
def bundles_manifest(file_id):
    """What step 35 renders: one row per exportable bundle, with the size
    and contents resolved for real rather than promised."""
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    series_key = request.args.get("series") or None
    state = _refit_state(session, series_key)
    if not state:
        return jsonify({"series_key": series_key or "", "bundles": [], "ready": False,
                        "version_scope": _run_version_scope(session, file_id)})
    rows = []
    for r in state["results"]:
        entry = {"key": r.to_json()["key"], "model": r.model, "variant": r.variant,
                 "config": r.config_name, "recommended": r.recommended,
                 "forced_override": r.forced_override, "error": r.error}
        if r.error is None:
            built = _bundle_for(session, series_key, entry["key"])
            if built:
                entry["filename"], blob = built[0], built[1]
                entry["bytes"] = len(blob)
                with zipfile.ZipFile(io.BytesIO(blob)) as zf:
                    entry["contents"] = sorted(zf.namelist())
            else:
                entry["error"] = "bundle could not be assembled"
        rows.append(entry)
    return jsonify({
        "series_key": series_key or "", "bundles": rows, "ready": any(not r["error"] for r in rows),
        "version_scope": _run_version_scope(session, file_id),
        "comparison": _comparison_rows(session, series_key),
        "multi": len([r for r in rows if not r["error"]]) > 1,
    })


@app.post("/api/files/<file_id>/tune/start")
def start_tuning(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    body = request.get_json(silent=True) or {}
    series_key = body.get("series") or None
    tune_keys = body.get("tune") or []
    # Which models reach the test window at all. Absent means "all of
    # them", which is what this screen did before the two controls were
    # separated -- an older client must not silently start dropping rows.
    carry_keys = body.get("carry")
    method = body.get("method") if body.get("method") in SEARCH_METHODS else DEFAULT_SEARCH_METHOD
    # 0 / null means "no time limit" -- a long search is a legitimate
    # choice for a background job, and a full grid on a long horizon
    # genuinely cannot finish inside the default 600s.
    raw_timeout = body.get("timeout_s", INNER_TIMEOUT_S)
    timeout_s = None if not raw_timeout else float(raw_timeout)
    session.setdefault("tune_selection", {})[series_key or ""] = tune_keys
    session.setdefault("carry_selection", {})[series_key or ""] = carry_keys
    job_id = jobs.start_job(_run_tuning_and_gate, session, series_key, tune_keys, method, timeout_s,
                            carry_keys)
    session.setdefault("tune_jobs", {})[series_key or ""] = job_id
    return jsonify({"job_id": job_id})


@app.get("/api/files/<file_id>/tune/status")
def tuning_status(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    job_id = request.args.get("job_id")
    job = jobs.get_job(job_id) if job_id else None
    if not job:
        return error("Unknown job_id.", 404)
    result = _job_status(session, job)
    # Step 34 needs the exact hyperparameters and test figures this table
    # was built from. Re-deriving them would mean re-running the search,
    # which can land somewhere else -- so the table itself is kept.
    if result["status"] == "done" and isinstance(result.get("result"), dict):
        session.setdefault("tune_results", {})[result["result"].get("series_key", "")] = result["result"]
    return jsonify(result)


# --------------------------------------------------------------------------
# Phase 1 of panel support: train EVERY series, not one at a time.
#
# Everything below step 9 was already per-series and already keyed by
# series -- `fit_results` is a dict -- but the only way to populate it was
# to pick a series from the dropdown, wait, pick the next, twenty times,
# with no screen that ever showed two series at once. The machinery was
# all here; the loop over it was not.
#
# This is deliberately NOT a new modelling path. It calls the same
# `_run_base_validation` the single-series button calls, with the same
# folds, the same gate and the same metrics, so a batch row and a
# hand-run row for the same series are the same number.
# --------------------------------------------------------------------------
def _summarise_series_fit(option, result: dict) -> dict:
    """One row of the cross-series table: who won for this series, and by
    how much against its own benchmark.

    A series that could not be fitted at all still gets a row. Dropping it
    would make the table quietly shorter than the panel and leave the user
    to work out which series went missing -- the one thing a summary
    screen exists to prevent."""
    base = {"series_key": option.key, "label": option.label, "rows": option.length,
            "status": "ok", "winner": None, "variant": None, "mase": None, "raw_mase": None,
            "skill": None, "beats_benchmark": None, "n_folds": None, "note": None,
            "models_scored": 0, "models_failed": 0, "global_offered": False,
            "global_mase": None}
    if not isinstance(result, dict):
        return {**base, "status": "error", "note": "the fit returned nothing"}
    if result.get("error"):
        return {**base, "status": "skipped", "note": result["error"]}
    if result.get("is_fallback"):
        return {**base, "status": "no_model", "note": result.get("note") or "no model survived the gate"}

    rows = result.get("rows") or []
    scored = [r for r in rows if not r.get("failed") and not r.get("is_benchmark") and r.get("mase") is not None]
    failed = [r for r in rows if r.get("failed")]
    base["n_folds"] = result.get("n_folds")
    base["models_scored"] = len(scored)
    base["models_failed"] = len(failed)
    if not scored:
        return {**base, "status": "no_model",
                "note": "every shortlisted model failed to score; the benchmark is all that is left"}
    pooled_rows = [r for r in scored if r["model"] == GLOBAL_MODEL]
    # One entry PER BOOSTER, not one for the pooled model as a whole.
    # The pooled table lists xgboost, lightgbm and catboost as three
    # competing rows, so a single `global_mase` could only ever describe
    # one of them -- and silently picking the best would make the other
    # rows unreadable.
    base["pooled"] = {
        r["variant"]: {"mase": r["mase"], "raw_mase": r.get("raw_mase"),
                       "skill": r.get("skill"), "fold_wins": r.get("fold_wins"),
                       "fold_total": r.get("fold_total"),
                       "beats_benchmark": bool(r["mase"] < 1.0)}
        for r in pooled_rows
    }
    # THE WINNER IS THE BEST LOCAL MODEL, not the best row.
    #
    # It used to be `min(scored)` over everything, pooled rows included,
    # which quietly turned the series table into a second view of the
    # pooled one: on a file where pooling wins, every WINNER read "Global
    # pooled" and MASE equalled the POOLED column beside it, so the models
    # fitted on that series -- the thing the table exists to compare --
    # were nowhere on it. The pooled model has its own table; whether it
    # beats these models is the head-to-head table's question and, in the
    # end, step 34's choice.
    local = [r for r in scored if r["model"] != GLOBAL_MODEL]
    local_best = min(local, key=lambda r: r["mase"]) if local else None
    base["local_best"] = ({"model": local_best["model"], "variant": local_best["variant"],
                           "mase": local_best["mase"]} if local_best else None)
    # A series can be covered by the pooled model with nothing fitted on
    # its own -- unticked at 19-21, or every local model failed. It is not
    # an error, and it is not a result for the series table either.
    base["has_local"] = local_best is not None
    if local_best is None:
        return {**base, "status": "pooled_only", "winner": None, "variant": None,
                "mase": None, "raw_mase": None, "skill": None, "beats_benchmark": None,
                "global_offered": bool(pooled_rows),
                "note": "forecast by the pooled model only — nothing was fitted on this series alone",
                "caveats": []}
    return {**base, "winner": local_best["model"], "variant": local_best["variant"],
            "global_offered": bool(pooled_rows),
            "mase": local_best["mase"], "raw_mase": local_best.get("raw_mase"),
            "skill": local_best.get("skill"),
            # MASE here is scaled so the benchmark is exactly 1.00 (see the
            # long note in `_run_base_validation`), which is what makes
            # this a straight comparison rather than a judgement call.
            "beats_benchmark": bool(local_best["mase"] < 1.0),
            "caveats": local_best.get("caveats") or []}


def _pooled_model_rows(session: dict, summary: list[dict]) -> list[dict]:
    """The pooled table: one row per BOOSTER, with the per-series detail
    behind it.

    Assembled from the same per-series results the local table is built
    from, so a pooled row's MASE for a series and that series' own fit
    table cannot disagree -- there is only one number and both read it.

    Every booster the file could offer gets a row, including ones left
    unticked at 19-21. Those are greyed rather than hidden, for the same
    reason an unticked series is listed: a table shorter than the set of
    things that could have run leaves the omission unexplained.
    """
    cfg = _pooled_config(session)
    ticked = set(cfg["estimators"])
    in_pool = set(cfg["series"])
    # "pooled_only" counts here. A series the pooled model forecast with
    # nothing fitted on its own is not a result for the SERIES table, but
    # it is very much one for this one -- dropping it would make the pooled
    # model look like it covered fewer series than it did.
    ok = [r for r in summary if r.get("status") in ("ok", "pooled_only")]
    rows = []
    for variant in POOLED_ESTIMATORS_BY_LABEL:
        per_series = []
        for r in ok:
            entry = (r.get("pooled") or {}).get(variant)
            if entry is None:
                continue
            local = r.get("local_best")
            per_series.append({
                "series_key": r["series_key"], "label": r["label"], "rows": r["rows"],
                "mase": entry["mase"], "raw_mase": entry.get("raw_mase"),
                "skill": entry.get("skill"),
                "fold_wins": entry.get("fold_wins"), "fold_total": entry.get("fold_total"),
                "beats_benchmark": entry["beats_benchmark"],
                "n_folds": r.get("n_folds"),
                "local_best": local,
                # Whether this one model beat everything fitted on that
                # series alone. The comparison that pooling is for.
                "beats_local": (None if not local or local["mase"] is None
                                else bool(entry["mase"] < local["mase"])),
                "in_pool": r["series_key"] in in_pool,
            })
        scores = sorted(e["mase"] for e in per_series if e["mase"] is not None)
        median = None
        if scores:
            mid = len(scores) // 2
            median = scores[mid] if len(scores) % 2 else (scores[mid - 1] + scores[mid]) / 2
        rows.append({
            "variant": variant,
            "label": POOLED_ESTIMATOR_BY_VARIANT[variant],
            "selected": variant in ticked,
            "scored": len(per_series),
            "median_mase": median,
            "wins": sum(1 for e in per_series if e["beats_local"]),
            "beat_benchmark": sum(1 for e in per_series if e["beats_benchmark"]),
            "n_folds": next((e["n_folds"] for e in per_series if e["n_folds"]), None),
            "series": per_series,
        })
    return rows


def _head_to_head(summary: list[dict], pooled_models: list[dict]) -> dict:
    """The third table: which was better, on the rows where that question
    has an answer.

    It exists because the other two tables deliberately stopped asking it.
    The series table reports the best model fitted on a series alone and
    the pooled table reports one model across the panel; mixing them made
    each unreadable. The comparison is still worth having -- it is just
    its own table, over its own population, deciding nothing.

    A series qualifies only if it was fitted BOTH ways. One the pooled
    model forecast but nothing was fitted locally for has no answer here
    and is excluded by name rather than shown as a row of em-dashes.
    """
    best_pooled: dict[str, dict] = {}
    for m in pooled_models:
        if not m.get("selected") or not m.get("series"):
            continue
        for e in m["series"]:
            if e.get("mase") is None:
                continue
            cur = best_pooled.get(e["series_key"])
            if cur is None or e["mase"] < cur["mase"]:
                best_pooled[e["series_key"]] = {
                    "label": m["label"], "variant": m["variant"], "mase": e["mase"]}

    rows, excluded = [], []
    for r in summary:
        key = r.get("series_key")
        local = r.get("local_best")
        pooled = best_pooled.get(key)
        if pooled is None:
            continue
        if not local or local.get("mase") is None:
            excluded.append({"series_key": key, "label": r.get("label"),
                             "why": "nothing was fitted on this series alone"})
            continue
        pooled_better = pooled["mase"] < local["mase"]
        worse = max(pooled["mase"], local["mase"])
        better = min(pooled["mase"], local["mase"])
        rows.append({
            "series_key": key, "label": r.get("label"),
            "local_model": local["model"], "local_variant": local["variant"],
            "local_mase": local["mase"],
            "pooled_label": pooled["label"], "pooled_variant": pooled["variant"],
            "pooled_mase": pooled["mase"],
            "winner": "pooled" if pooled_better else "local",
            # Both sides are scaled against the same benchmark, so the gap
            # is a straight ratio rather than a difference of two scales.
            "margin_pct": round(100.0 * (worse - better) / worse, 1) if worse else None,
        })
    return {
        "rows": rows,
        "pooled_wins": sum(1 for x in rows if x["winner"] == "pooled"),
        "local_wins": sum(1 for x in rows if x["winner"] == "local"),
        "excluded": excluded,
    }


def _run_fit_all(job, progress_cb, session: dict):
    confirmed = session["confirmed"]
    options = list_series_options(session["cleaned_df"], confirmed["date_column"], confirmed["group_keys"])
    total = len(options)
    summary: list[dict] = []
    store = session.setdefault("fit_results", {})
    # ONE cache for the whole batch. This is where the pooled model stops
    # being N models: every series whose forecast origin falls on the same
    # date reuses the same fitted estimator. Scoped to the run, so nothing
    # can change underneath it and there is no invalidation rule to get
    # wrong.
    panel_cache = PooledFitCache()

    for i, option in enumerate(options):
        head = f"series {i + 1}/{total} · {option.label}"
        progress_cb(i, total, head)
        series_key = option.key or None

        # The inner fit reports its own model/fold progress against its own
        # totals. Rescaling that onto the outer counter would make the bar
        # jump backwards at every series boundary; instead the outer
        # counter stays on series and the inner detail rides in the
        # message, so the screen can say "series 7/20 · SARIMA fold 3/5".
        def inner(cur, tot, message="", _head=head, _i=i):
            progress_cb(_i, total, f"{_head} — {message}" if message else _head)

        try:
            result = _run_base_validation(job, inner, session, series_key, panel_cache)
        except Exception as exc:  # noqa: BLE001
            # One bad series must not take the other nineteen with it. The
            # traceback goes to the run log; the table gets the reason.
            runlog.get().exception("fit-all: series %r failed", option.key)
            summary.append({"series_key": option.key, "label": option.label, "rows": option.length,
                             "status": "error", "winner": None, "variant": None, "mase": None,
                             "raw_mase": None, "skill": None, "beats_benchmark": None,
                             "n_folds": None, "note": str(exc), "models_scored": 0, "models_failed": 0})
            continue

        if isinstance(result, dict) and not result.get("error"):
            store[option.key] = result
        summary.append(_summarise_series_fit(option, result))

    progress_cb(total, total, f"{total} series done")
    ok = [r for r in summary if r["status"] == "ok"]
    pooled_models = _pooled_model_rows(session, summary)
    head = _head_to_head(summary, pooled_models)
    return {
        "total": total,
        "trained": len(ok),
        "beat_benchmark": sum(1 for r in ok if r["beats_benchmark"]),
        # How often the pooled model beat every local model for a series.
        # The pooled model competes row by row like any other candidate,
        # so this is a tally of results, not a separate verdict -- and it
        # is the one number that says whether pooling was worth it on
        # THIS file, which no single series' row can answer.
        # Recomputed from the head-to-head table now that the per-series
        # winner is local-only: `winner == GLOBAL_MODEL` can never be true
        # there any more, and leaving it would have reported zero forever.
        "global_wins": head.get("pooled_wins", 0),
        "global_offered": sum(1 for r in summary if r.get("global_offered")),
        "series": summary,
        "pooled_models": pooled_models,
        "head_to_head": head,
        "pooled_series": list(_pooled_config(session)["series"]),
        "pooled_untick_mode": _pooled_config(session)["untick_mode"],
    }


def _tuned_head_to_head(summary: list[dict], panel: list[dict]) -> dict:
    """Head to head after the gate.

    It compares what each side actually SHIPS, not what each search found:
    the configuration promoted for that series against the configuration
    promoted for the panel. A series whose tuned config was held back ships
    its base one, and that is the number that belongs here -- comparing
    search winners would put a figure on screen that nothing will ever use.
    """
    best_pooled: dict[str, dict] = {}
    for m in panel:
        if m.get("status") != "ok":
            continue
        # The pooled side ships the tuned config only if the gate promoted
        # it; otherwise the base one stays in service.
        field = "test_tuned" if m.get("promoted") else "test_base"
        for e in m.get("series") or []:
            v = e.get(field)
            if v is None:
                continue
            cur = best_pooled.get(e["series_key"])
            if cur is None or v < cur["mase"]:
                best_pooled[e["series_key"]] = {
                    "label": m["label"], "variant": m["variant"], "mase": v,
                    "config": "tuned" if m.get("promoted") else "base"}

    rows, excluded = [], []
    for r in summary:
        key = r.get("series_key")
        pooled = best_pooled.get(key)
        if pooled is None:
            continue
        if r.get("status") != "ok" or r.get("test_mase") is None:
            excluded.append({"series_key": key, "label": r.get("label"),
                             "why": r.get("note") or "no tuned result for this series"})
            continue
        local_mase = r["test_mase"]
        pooled_better = pooled["mase"] < local_mase
        worse = max(pooled["mase"], local_mase)
        better = min(pooled["mase"], local_mase)
        rows.append({
            "series_key": key, "label": r.get("label"),
            "local_model": r.get("winner"), "local_config": r.get("config"),
            "local_mase": local_mase,
            "pooled_label": pooled["label"], "pooled_variant": pooled["variant"],
            "pooled_config": pooled["config"], "pooled_mase": pooled["mase"],
            "winner": "pooled" if pooled_better else "local",
            "margin_pct": round(100.0 * (worse - better) / worse, 1) if worse else None,
        })
    return {"rows": rows,
            "pooled_wins": sum(1 for x in rows if x["winner"] == "pooled"),
            "local_wins": sum(1 for x in rows if x["winner"] == "local"),
            "excluded": excluded}


def _summarise_series_tune(option, result: dict) -> dict:
    """One row of the cross-series tuning table: what was searched for
    this series, and what the gate said about it afterwards."""
    base = {"series_key": option.key, "label": option.label, "status": "ok",
            "tuned_count": 0, "scored_count": 0, "promoted": None, "winner": None,
            "config": None, "test_mase": None, "test_skill": None, "note": None}
    if not isinstance(result, dict):
        return {**base, "status": "error", "note": "the run returned nothing"}
    if result.get("error"):
        return {**base, "status": "skipped", "note": result["error"]}
    if result.get("is_fallback"):
        return {**base, "status": "no_model", "note": result.get("note") or "no model survived the gate"}

    rows = result.get("rows") or []
    base["tuned_count"] = int(result.get("tuned_count") or 0)
    base["scored_count"] = len(rows)
    if result.get("no_test_window"):
        return {**base, "status": "no_test", "note": "no held-out test window for this series"}

    # The promoted configuration, by the same rule step 33 uses to
    # pre-tick one: best test MASE among rows the gate did not reject.
    # Derived here rather than read off a sort, so the table's claim about
    # who won is the gate's claim and not a row order.
    best, best_mase = None, None
    for r in rows:
        for cfg_name in ("base", "tuned"):
            c = r.get(cfg_name)
            if not c or c["status"] in (NOT_ELIGIBLE, REJECTED):
                continue
            score = (c.get("test") or {}).get("mase")
            if score is not None and (best_mase is None or score < best_mase):
                best, best_mase = (r, cfg_name), score
    if best is None:
        return {**base, "status": "no_model_helped",
                "note": "nothing cleared the promotion gate; the benchmark is what is on offer"}
    row, cfg_name = best
    chosen = row[cfg_name] or {}
    tuned = row.get("tuned") or {}
    base_cfg = row.get("base") or {}
    # What the gate actually decided, and the two pairs of numbers it
    # decided on. The table used to carry only the winner's test MASE,
    # which says who won but not whether tuning is what won it -- the
    # whole question steps 31-33 exist to answer.
    # The gate's verdict lives flat on the tuned entry, not in a nested
    # dict -- `gate_reason`/`promoted`, written where it is decided.
    return {**base, "winner": f"{row['model']} · {row['variant']}", "config": cfg_name,
            "test_mase": best_mase, "promoted": cfg_name == "tuned",
            "test_skill": (chosen.get("test") or {}).get("skill"),
            "val_base": base_cfg.get("val_mase"),
            "val_tuned": tuned.get("val_mase"),
            "test_base": (base_cfg.get("test") or {}).get("mase"),
            "test_tuned": (tuned.get("test") or {}).get("mase"),
            "gate_note": tuned.get("gate_reason"),
            "gate_promoted": bool(tuned.get("promoted")),
            "searched": bool(tuned)}


# ---------------------------------------------------------------- panel tuning
#
# A pooled model is ONE model serving every series, but `_run_tuning_and_gate`
# is per series -- so searching it the per-series way produced one "best"
# configuration per series for a model that can only have one, with nothing
# in the app to choose between them. That is not a missing feature so much as
# a question the code never answered.
#
# The answer is a single number per trial. `tune_model` already takes a
# `score_fn`, so the whole of it is: build one context per covered series,
# score every one of them under the same parameters, and collapse.


def _panel_median(values: list[float]) -> float | None:
    """The objective, and the headline, and the floor.

    Median rather than mean for the reason the 28-30 headline uses it: the
    mean of 0.80, 0.90 and 9.00 is 3.57, which describes none of them, and
    one pathological series must not be able to decide what the other five
    are tuned for.
    """
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    mid = len(vals) // 2
    return float(vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2)


def _panel_contexts(session: dict, covered: list[str], cache: PooledFitCache):
    """One fold context per covered series, built once and reused for every
    trial. Rebuilding them per trial was the first version and it dominated
    the run: the contexts do not depend on the parameters being searched."""
    out = []
    for key in covered:
        ctx = _series_fit_context(session, key or None, panel_cache=cache)
        if ctx.get("stop"):
            continue
        # The context only assembles the panel when the pooled model is on
        # THAT series' shortlist, which is the right rule for a fit run and
        # the wrong one here: a panel search is about the pooled model
        # whether or not this series happened to tick it at 19-21, and
        # without the panel the fitter refuses outright.
        if ctx.get("panel") is None:
            if cache.blocks is None:
                cache.blocks = _panel_blocks(session)
            ctx["panel"] = _pooled_panel(
                session, [{"model": GLOBAL_MODEL, "variant": "any"}], cache)
        out.append((key, ctx))
    return out


def _panel_objective(contexts, variant: str, params: dict | None, bench_val: dict) -> tuple:
    """One number for one configuration, across every covered series.

    Each series is scored on ITS OWN folds against ITS OWN benchmark, which
    is what makes the per-series numbers addable at all -- an unscaled MASE
    means something different on every series, so a median of unscaled
    values would be a median of incomparable things. Scaled, the benchmark
    is 1.00 everywhere and the median is a statement about the panel.

    Returns (objective, {series_key: scaled_mase}).
    """
    per_series: dict[str, float | None] = {}
    for key, ctx in contexts:
        try:
            raw = _score_on_folds(ctx, GLOBAL_MODEL, variant, params)
        except Exception:  # noqa: BLE001 - one series must not sink the trial
            raw = None
        per_series[key] = _mase_vs_benchmark(raw, bench_val.get(key))
    return _panel_median(list(per_series.values())), per_series


def _panel_setup(session: dict, covered: list[str]):
    """The contexts and the per-series benchmarks a panel pass needs.

    Shared by the search and by the plain test pass, because a pooled
    model that was never searched still has to be scored: its numbers at
    32-33 are the panel's, not whatever a series' own gate table happened
    to record while that series was being tuned.
    """
    contexts = _panel_contexts(session, covered, PooledFitCache())
    if not contexts:
        return None
    # Each series' own benchmark on its own folds. Without it the
    # per-series MASEs are on as many different scales as there are series.
    bench_val: dict[str, float | None] = {}
    bench_test_raw: dict[str, float | None] = {}
    bench_test_mse: dict[str, float | None] = {}
    bench_test_fc: dict[str, dict | None] = {}
    for key, ctx in contexts:
        try:
            bench_val[key] = _score_on_folds(ctx, BENCHMARK, "benchmark", None)
        except Exception:  # noqa: BLE001
            bench_val[key] = None
        try:
            bt = _score_on_test(ctx, BENCHMARK, "benchmark", None, keep_forecast=True)
        except Exception:  # noqa: BLE001
            bt = None
        bench_test_raw[key] = (bt or {}).get("mase")
        bench_test_mse[key] = (bt or {}).get("mse")
        bench_test_fc[key] = (bt or {}).pop("_forecast_by_pos", None)
    # The benchmark's forecasts ride along with its MSEs: the test pass
    # needs both, and they are always handed on together.
    return contexts, bench_val, bench_test_raw, (bench_test_mse, bench_test_fc)


def _panel_test_pass(contexts, variant, params, bench_test_raw, bench_test):
    """One pass over every covered series' held-out window, scaled against
    each series' own benchmark so the numbers can be compared and
    medianed.

    Returns ({series: scaled MASE}, {series: skill}). Skill is already
    relative to each series' own benchmark, so it needs no scaling to be
    medianed -- it used to be computed here and thrown away, which is why a
    pooled model had no TEST SKILL anywhere."""
    bench_test_mse, bench_test_fc = bench_test
    cache = PooledFitCache()
    for _k, c in contexts:
        c["pooled_cache"] = cache
    out, skill = {}, {}
    for key, ctx in contexts:
        try:
            res = _score_on_test(ctx, GLOBAL_MODEL, variant, params,
                                 benchmark_mse=bench_test_mse.get(key),
                                 benchmark=bench_test_fc.get(key))
        except Exception:  # noqa: BLE001
            res = None
        out[key] = _mase_vs_benchmark((res or {}).get("mase"), bench_test_raw.get(key))
        skill[key] = (res or {}).get("skill")
    return out, skill


def _score_panel_base(job, progress_cb, session: dict, variant: str) -> dict:
    """A pooled booster that is in the pool but not being searched, scored
    once on the panel's held-out window.

    Without this, a booster nobody ticked for tuning had no panel numbers
    at all, and 32-33 fell back to reading its row out of whichever
    series' gate table happened to exist -- which is a different scoring
    of a different set of series, and the reason the screen could say
    "covers 1 series" about a model fitted on six. Every booster in the
    pool now gets the same pass, searched or not.
    """
    cfg = _pooled_config(session)
    label = POOLED_ESTIMATOR_BY_VARIANT.get(variant, variant)
    covered = [k for k in cfg["series"] if k in cfg["available_series"]]
    if variant not in (cfg.get("estimators") or []) or not covered:
        return {"variant": variant, "label": label, "status": "skipped",
                "note": "this booster is not in the pool"}
    progress_cb(0, 1, f"pooled · {label} · test window")
    setup = _panel_setup(session, covered)
    if setup is None:
        return {"variant": variant, "label": label, "status": "skipped",
                "note": "no covered series could be prepared"}
    contexts, bench_val, bench_test_raw, bench_test = setup
    base_val, base_val_per = _panel_objective(contexts, variant, None, bench_val)
    base_test, base_skill = _panel_test_pass(contexts, variant, None, bench_test_raw, bench_test)
    median = _panel_median(list(base_test.values()))
    labels = {o.key: o.label for o in list_series_options(
        session["cleaned_df"], session["confirmed"]["date_column"],
        session["confirmed"]["group_keys"])}
    return {
        "variant": variant, "label": label, "status": "ok", "objective": "median",
        "covered": covered, "n_covered": len(contexts),
        "searched": False, "method": None, "n_trials": 0, "n_scored": 0,
        "budget_trials": 0, "stopped_reason": "not searched",
        "base_val": base_val, "tuned_val": None,
        "base_test": median, "tuned_test": None,
        "base_skill": _panel_median(list(base_skill.values())), "tuned_skill": None,
        "best_params": {}, "improved": False, "wide_spread": False,
        "promoted": False,
        "gate_note": "not searched — its base configuration is what ships",
        "gate_margin": None, "delta_pct": None, "floor_ok": median is not None and median < 1.0,
        "beat_benchmark": sum(1 for v in base_test.values() if v is not None and v < 1.0),
        "series": [{"series_key": k, "label": labels.get(k, k), "in_objective": True,
                    "val_base": base_val_per.get(k), "val_tuned": None,
                    "test_base": base_test.get(k), "test_tuned": None,
                    "skill_base": base_skill.get(k), "skill_tuned": None}
                   for k, _ctx in contexts],
        "uncovered": [{"series_key": k, "label": labels.get(k, k)}
                      for k in cfg["available_series"] if k not in covered],
        "trials": [],
    }


def _run_panel_tuning(job, progress_cb, session: dict, variant: str,
                      method: str, timeout_s: float | None) -> dict:
    """One search for one pooled booster, then one pass over the test window.

    The fit cache is rebuilt PER TRIAL: within a trial every covered series
    shares the pooled fits at a given origin, which is where the saving comes
    from, but keeping one cache across forty trials would hold forty sets of
    fitted estimators in memory for no reuse -- the cache is keyed on the
    parameters, so a later trial can never hit an earlier trial's entry.
    """
    cfg = _pooled_config(session)
    covered = [k for k in cfg["series"] if k in cfg["available_series"]]
    label = POOLED_ESTIMATOR_BY_VARIANT.get(variant, variant)
    # A booster taken out of the pool is not fitted, so searching it would
    # tune a model nothing else in the run will use. The screen drops the
    # search when the booster is unticked; this is the same rule where it
    # cannot be bypassed by a stale plan.
    if variant not in (cfg.get("estimators") or []):
        return {"variant": variant, "label": label, "status": "skipped",
                "note": "this booster is not in the pool — untick it at 28-30 and it is not searched"}
    if not covered:
        return {"variant": variant, "label": label, "status": "skipped",
                "note": "no series is ticked for this pooled model"}

    progress_cb(0, 1, f"panel search · {label} · building contexts…")
    setup = _panel_setup(session, covered)
    if setup is None:
        return {"variant": variant, "label": label, "status": "skipped",
                "note": "no covered series could be prepared"}
    contexts, bench_val, bench_test_raw, bench_test = setup

    budget = trial_budget(GLOBAL_MODEL, method, variant)
    trial_log: list[dict] = []

    def score_fn(params):
        # A fresh cache per trial: shared WITHIN the trial, never across.
        trial_cache = PooledFitCache()
        for _k, c in contexts:
            c["pooled_cache"] = trial_cache
        objective, per_series = _panel_objective(contexts, variant, params, bench_val)
        improved = sum(1 for k, v in per_series.items()
                       if v is not None and trial_log and trial_log[0]["per_series"].get(k) is not None
                       and v < trial_log[0]["per_series"][k])
        trial_log.append({"params": dict(params or {}), "objective": objective,
                          "per_series": per_series, "improved": improved})
        return objective

    def _cb(i, total, _label=label):
        progress_cb(i, max(total, 1),
                    f"panel search · {_label} · trial {i}/{total}"
                    + (f" · best {min((t['objective'] for t in trial_log if t['objective'] is not None), default=float('nan')):.3f}"
                       if any(t["objective"] is not None for t in trial_log) else ""))

    tuned = tune_model(
        GLOBAL_MODEL, variant, score_fn=score_fn,
        seed=abs(hash(f"panel::{variant}")) % (2 ** 31), progress_cb=_cb,
        method=method, timeout_s=timeout_s,
    )

    # ---------------------------------------------- the test window, one pass
    progress_cb(budget, budget + 2, f"panel search · {label} · test window · base")
    base_test, base_skill = _panel_test_pass(contexts, variant, None, bench_test_raw, bench_test)
    progress_cb(budget + 1, budget + 2, f"panel search · {label} · test window · tuned")
    tuned_test, tuned_skill = _panel_test_pass(contexts, variant, tuned.best_params,
                                               bench_test_raw, bench_test)

    base_test_median = _panel_median(list(base_test.values()))
    tuned_test_median = _panel_median(list(tuned_test.values()))

    # The gate is the SAME rule a per-series row gets -- `tuned < base *
    # margin` on the test window -- applied to the panel's median rather
    # than to one series' score. Only the quantity differs.
    gate = evaluate_promotion(base_test_median, tuned_test_median, tuned.wide_spread)

    # The floor, option (a): the MEDIAN covered series must beat the
    # benchmark. Scaled, the benchmark is exactly 1.00 on every series, so
    # this is one comparison rather than a count.
    #
    # Chosen over "a majority must beat it" and "every one must": for an ODD
    # number of covered series median and majority are the same rule, so the
    # choice only bites on an even count, and there the model still has to
    # beat each series' own local models at 34 to be used there. A series the
    # pooled model is bad at loses locally and never ships, so a stricter
    # floor here would throw away a model that was right for the others.
    floor_ok = tuned_test_median is not None and tuned_test_median < 1.0
    beat_count = sum(1 for v in tuned_test.values() if v is not None and v < 1.0)

    labels = {o.key: o.label for o in list_series_options(
        session["cleaned_df"], session["confirmed"]["date_column"],
        session["confirmed"]["group_keys"])}
    base_val_per, tuned_val_per = {}, {}
    if trial_log:
        base_val_per = trial_log[0]["per_series"]
        best = min((t for t in trial_log if t["objective"] is not None),
                   key=lambda t: t["objective"], default=None)
        tuned_val_per = best["per_series"] if best else {}

    return {
        "variant": variant, "label": label, "status": "ok",
        "objective": "median", "searched": True,
        "covered": covered,
        "n_covered": len(contexts),
        "method": tuned.method, "n_trials": tuned.n_trials, "n_scored": tuned.n_scored,
        "budget_trials": tuned.budget_trials, "stopped_reason": tuned.stopped_reason,
        "base_val": tuned.base_score, "tuned_val": tuned.best_score,
        "base_test": base_test_median, "tuned_test": tuned_test_median,
        "base_skill": _panel_median(list(base_skill.values())),
        "tuned_skill": _panel_median(list(tuned_skill.values())),
        "best_params": tuned.best_params,
        "improved": tuned.improved, "wide_spread": tuned.wide_spread,
        "promoted": bool(gate.promoted and floor_ok),
        "gate_note": gate.reason if floor_ok else
            (f"the median covered series loses to {BENCHMARK} on held-out data"
             if tuned_test_median is not None else "no test score"),
        "gate_margin": gate.margin, "delta_pct": gate.delta_pct,
        "floor_ok": floor_ok,
        "beat_benchmark": beat_count,
        "series": [
            {"series_key": k, "label": labels.get(k, k),
             "in_objective": True,
             "val_base": base_val_per.get(k), "val_tuned": tuned_val_per.get(k),
             "test_base": base_test.get(k), "test_tuned": tuned_test.get(k),
             "skill_base": base_skill.get(k), "skill_tuned": tuned_skill.get(k)}
            for k, _ctx in contexts
        ],
        # Every series in the file that is NOT covered: under the default
        # "keep it in the pool" setting it still trained the model, so it is
        # listed and marked rather than left out.
        "uncovered": [{"series_key": k, "label": labels.get(k, k)}
                      for k in cfg["available_series"] if k not in covered],
        "trials": [
            {"index": i, "params": t["params"], "objective": t["objective"],
             "improved": t["improved"]}
            for i, t in enumerate(trial_log)
        ],
    }


def _run_tune_all(job, progress_cb, session: dict, selection: list[dict],
                  method: str, timeout_s: float | None,
                  panel_budget: dict | None = None,
                  panel_tune: list[str] | None = None):
    """Tune and score every series the user ticked something for, in one
    run.

    The selection is per series and explicit -- {series, tune[], carry[]}
    -- rather than "every model everywhere", because tuning is the most
    expensive thing this app does: one search is a whole rolling walk per
    trial. Twenty series x six models of that is not a button anyone
    should be able to press by accident.
    """
    confirmed = session["confirmed"]
    options = {o.key: o for o in list_series_options(
        session["cleaned_df"], confirmed["date_column"], confirmed["group_keys"])}

    # A dict rather than two parameters, so "no limit" (None) and "not
    # given" stay different things -- the first resolution of this read a
    # deliberate `no limit` as `use the per-series cap`.
    panel_cfg = {"method": method, "timeout_s": timeout_s, **(panel_budget or {})}

    # Which boosters to SEARCH is its own list now. It used to be read out
    # of the per-series tune lists, which made a panel search a property of
    # a series: unticking that series' own models took the panel search
    # with it, and a pooled model is not any series' model.
    pcfg = _pooled_config(session)
    pool = list(pcfg.get("estimators") or [])
    prefix = f"{GLOBAL_MODEL}::"
    panel_variants = [v for v in (panel_tune or []) if v in pool]
    if panel_tune is None:
        # Older clients still send it inside the selection.
        for entry in selection:
            for key in list(entry.get("tune") or []):
                if key.startswith(prefix):
                    variant = key[len(prefix):]
                    if variant in pool and variant not in panel_variants:
                        panel_variants.append(variant)
    # Whatever the shape it arrived in, a pooled key never stays in a
    # series' list: it would search the same booster a second way.
    for entry in selection:
        entry["tune"] = [k for k in (entry.get("tune") or []) if not k.startswith(prefix)]
        entry["carry"] = [k for k in (entry.get("carry") or []) if not k.startswith(prefix)]

    # Every booster in the pool is scored on the panel, searched or not --
    # see `_score_panel_base`.
    panel_plain = [v for v in pool if v not in panel_variants]

    total = len(selection) + len(panel_variants) + len(panel_plain)
    summary: list[dict] = []
    store = session.setdefault("tune_results", {})

    for i, entry in enumerate(selection):
        key = entry["series_key"]
        option = options.get(key)
        if option is None:
            summary.append({"series_key": key, "label": key or "(single series)", "status": "skipped",
                             "tuned_count": 0, "scored_count": 0, "promoted": None, "winner": None,
                             "config": None, "test_mase": None,
                             "note": "this series is no longer in the file"})
            continue
        head = f"series {i + 1}/{total} · {option.label}"
        progress_cb(i, total, head)

        def inner(cur, tot, message="", _head=head, _i=i):
            progress_cb(_i, total, f"{_head} — {message}" if message else _head)

        session.setdefault("tune_selection", {})[key] = entry["tune"]
        session.setdefault("carry_selection", {})[key] = entry["carry"]
        try:
            result = _run_tuning_and_gate(job, inner, session, key or None, entry["tune"],
                                          method, timeout_s, entry["carry"])
        except Exception as exc:  # noqa: BLE001
            runlog.get().exception("tune-all: series %r failed", key)
            summary.append({"series_key": key, "label": option.label, "status": "error",
                             "tuned_count": 0, "scored_count": 0, "promoted": None, "winner": None,
                             "config": None, "test_mase": None, "note": str(exc)})
            continue

        if isinstance(result, dict) and not result.get("error"):
            store[key] = result
        summary.append(_summarise_series_tune(option, result))

    # ---------------------------------------------------- the panel searches
    panel: list[dict] = []
    for j, variant in enumerate(panel_variants):
        step = len(selection) + j
        head = f"panel search {j + 1}/{len(panel_variants)} · {POOLED_ESTIMATOR_BY_VARIANT.get(variant, variant)}"
        progress_cb(step, total, head)

        def inner(cur, tot, message="", _head=head, _step=step):
            progress_cb(_step, total, f"{_head} — {message}" if message else _head)

        try:
            panel.append(_run_panel_tuning(job, inner, session, variant,
                                           panel_cfg["method"], panel_cfg["timeout_s"]))
        except Exception as exc:  # noqa: BLE001
            runlog.get().exception("tune-all: panel search %r failed", variant)
            panel.append({"variant": variant,
                          "label": POOLED_ESTIMATOR_BY_VARIANT.get(variant, variant),
                          "status": "error", "note": str(exc)})

    for j, variant in enumerate(panel_plain):
        step = len(selection) + len(panel_variants) + j
        head = f"pooled {j + 1}/{len(panel_plain)} · {POOLED_ESTIMATOR_BY_VARIANT.get(variant, variant)}"
        progress_cb(step, total, head)

        def plain_cb(cur, tot, message="", _head=head, _step=step):
            progress_cb(_step, total, f"{_head} — {message}" if message else _head)

        try:
            panel.append(_score_panel_base(job, plain_cb, session, variant))
        except Exception as exc:  # noqa: BLE001
            runlog.get().exception("tune-all: pooled base pass %r failed", variant)
            panel.append({"variant": variant,
                          "label": POOLED_ESTIMATOR_BY_VARIANT.get(variant, variant),
                          "status": "error", "note": str(exc)})
    if panel:
        if _job_is_current(session, job):
            session["panel_tune_results"] = {p["variant"]: p for p in panel if p.get("status") == "ok"}

    progress_cb(total, total,
                f"{len(selection)} series · {len(panel_variants) + len(panel_plain)} pooled done")
    ok = [r for r in summary if r["status"] == "ok"]
    panel_ok = [r for r in panel if r.get("status") == "ok"]
    return {
        "total": total,
        "completed": len(ok),
        "promoted": sum(1 for r in ok if r["promoted"]) + sum(1 for r in panel_ok if r["promoted"]),
        "method": method,
        "panel_method": panel_cfg["method"],
        "panel_timeout_s": panel_cfg["timeout_s"],
        "series": summary,
        "panel": panel,
        "head_to_head": _tuned_head_to_head(summary, panel),
    }


@app.post("/api/files/<file_id>/tune-all/start")
def start_tune_all(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    body = request.get_json(silent=True) or {}
    raw = body.get("selection")
    if raw is None:
        raw = []
    if not isinstance(raw, list):
        return error("selection must be a list of {series_key, tune, carry} entries.")

    selection = []
    for entry in raw:
        if not isinstance(entry, dict):
            return error("every selection entry must be an object.")
        tune = entry.get("tune") or []
        carry = entry.get("carry") or []
        if not isinstance(tune, list) or not isinstance(carry, list):
            return error("tune and carry must be lists of 'model::variant' keys.")
        # Tuning implies carrying, applied here as well as inside the job:
        # a tuned configuration with no test score could never be
        # promoted, so accepting the pair as given would store a selection
        # that cannot produce a result.
        merged = list(dict.fromkeys([*carry, *tune]))
        if not merged:
            continue
        selection.append({"series_key": str(entry.get("series_key") or ""),
                           "tune": list(tune), "carry": merged})
    pooled_now = list((_pooled_config(session).get("estimators")) or [])
    if not selection and not pooled_now:
        return error("no series had a model selected to score, and no pooled model is in the pool.")

    method = body.get("method") if body.get("method") in SEARCH_METHODS else DEFAULT_SEARCH_METHOD
    raw_timeout = body.get("timeout_s", INNER_TIMEOUT_S)
    timeout_s = None if not raw_timeout else float(raw_timeout)
    # A panel trial is a full rolling walk across EVERY covered series,
    # where a per-series trial is one walk over one. Sharing a cap meant a
    # 10-minute budget that a per-series search finishes inside bought the
    # panel search two trials out of thirty -- reported as "2 trials" with
    # nothing saying the budget, not the space, was what ran out. It gets
    # its own method and its own cap, defaulting to the per-series ones.
    panel_method = (body.get("panel_method")
                    if body.get("panel_method") in SEARCH_METHODS else method)
    if "panel_timeout_s" in body:
        raw_panel = body.get("panel_timeout_s")
        panel_timeout_s = None if not raw_panel else float(raw_panel)
    else:
        panel_timeout_s = timeout_s
    # Which pooled boosters to SEARCH, as its own list. `None` means the
    # client is an old one that still hides them inside the selection.
    panel_tune = body.get("panel_tune")
    if panel_tune is not None:
        panel_tune = [str(v) for v in (panel_tune or [])]
    job_id = jobs.start_job(_run_tune_all, session, selection, method, timeout_s,
                            {"method": panel_method, "timeout_s": panel_timeout_s},
                            panel_tune)
    session["tune_all_job"] = job_id
    return jsonify({"job_id": job_id, "series": len(selection)})


@app.get("/api/files/<file_id>/tune-all/status")
def tune_all_status(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    job_id = request.args.get("job_id") or session.get("tune_all_job")
    job = jobs.get_job(job_id) if job_id else None
    if not job:
        return error("Unknown job_id.", 404)
    result = _job_status(session, job)
    if result["status"] == "done" and isinstance(result.get("result"), dict):
        session["tune_all"] = result["result"]
    return jsonify(result)


@app.get("/api/files/<file_id>/tune/result")
def get_stored_tune(file_id):
    """The step 32 table this session already holds for one series. Same
    reason as `/fit/result`: after a batch run the dropdown should show
    what was computed, not start computing it again."""
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    stored = (session.get("tune_results") or {}).get(request.args.get("series") or "")
    if stored is None:
        return error("No stored tuning result for this series.", 404)
    return jsonify({"result": stored})


@app.post("/api/files/<file_id>/fit-all/start")
def start_fit_all(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    job_id = jobs.start_job(_run_fit_all, session)
    session["fit_all_job"] = job_id
    return jsonify({"job_id": job_id})


@app.get("/api/files/<file_id>/fit-all/status")
def fit_all_status(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    job_id = request.args.get("job_id") or session.get("fit_all_job")
    job = jobs.get_job(job_id) if job_id else None
    if not job:
        return error("Unknown job_id.", 404)
    result = _job_status(session, job)
    if result["status"] == "done" and isinstance(result.get("result"), dict):
        session["fit_all"] = result["result"]
    return jsonify(result)


@app.get("/api/files/<file_id>/fit/result")
def get_stored_fit(file_id):
    """The result this session already has for one series, if any.

    Switching the dropdown used to refit unconditionally, which after a
    batch run means throwing away a result that is already on the server
    and spending minutes recomputing an identical one. With this the
    dropdown is a viewer: the fit happens once, per series."""
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    series_key = request.args.get("series") or ""
    stored = (session.get("fit_results") or {}).get(series_key)
    if stored is None:
        return error("No stored fit for this series.", 404)
    return jsonify({"result": stored})


@app.post("/api/files/<file_id>/fit/start")
def start_fit(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    err = _require_cleaned(session)
    if err:
        return err
    body = request.get_json(silent=True) or {}
    series_key = body.get("series") or None
    job_id = jobs.start_job(_run_base_validation, session, series_key)
    session.setdefault("fit_jobs", {})[series_key or ""] = job_id
    return jsonify({"job_id": job_id})


@app.get("/api/files/<file_id>/fit/status")
def fit_status(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    job_id = request.args.get("job_id")
    job = jobs.get_job(job_id) if job_id else None
    if not job:
        return error("Unknown job_id.", 404)
    result = _job_status(session, job)
    if result["status"] == "done":
        session.setdefault("fit_results", {})[result["result"].get("series_key", "")] = result["result"]
    return jsonify(result)


# --------------------------------------------------------------------------
# Frontend + misc
# --------------------------------------------------------------------------
@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


# --------------------------------------------------------------------------
# Saved models + Predict
#
# Step 35 hands you a bundle to download. That is the right artifact for a
# deployment, and the wrong one for "score next month's file" -- which
# wants the model to still be there tomorrow, under a name, without the
# wizard session it came from. `registry` keeps the very same bundle on
# disk under a user-chosen name; Predict runs it.
# --------------------------------------------------------------------------
PREDICT_UPLOADS: dict[str, dict] = {}


def _date_field_order(session: dict) -> str:
    df = session.get("df")
    col = (session.get("confirmed") or {}).get("date_column")
    if df is None or not col or col not in df.columns:
        return "mm/dd"
    return date_field_order(df[col])


def _raw_columns(session: dict) -> list[str]:
    """The header of the file the model was trained from, as parsed --
    which is what a later upload has to match."""
    df = session.get("df")
    return [str(c) for c in df.columns] if df is not None else []


def _required_columns(prep: dict) -> list[str]:
    """The columns inference.py will refuse to run without: the date, the
    target, and every known-ahead regressor. An `exog_other` column is
    read from history, so it is required too -- the model has a
    coefficient on it."""
    s = prep.get("schema") or {}
    cols = [s.get("date_column"), s.get("target_column")]
    cols += list(s.get("exog_known_ahead") or [])
    cols += list(s.get("exog_other") or [])
    seen, out = set(), []
    for c in cols:
        if c and c not in seen:
            seen.add(c)
            out.append(str(c))
    return out


# Saved models carry a version, counted per project: the first model saved
# in a project is v1, the next v2, whatever it is called. A run outside any
# project counts on its own. Models saved before versions existed have none
# on disk, so they are numbered on read in the order they were saved -- the
# same numbers a fresh save then continues from.
_MODEL_SAVE_LOCK = threading.Lock()


def _version_scope(meta: dict, cache: dict | None = None) -> str:
    pid = meta.get("project_id")
    fid = meta.get("file_id") or ""
    if not pid and fid:
        if cache is not None and fid in cache:
            pid = cache[fid]
        else:
            pid = projects.find_run(fid)
            if cache is not None:
                cache[fid] = pid
    return pid or f"file:{fid or meta.get('id')}"


def _with_versions(models: list[dict]) -> list[dict]:
    """Fill `version` and `version_scope` on every model, in place."""
    cache: dict = {}
    top: dict[str, int] = {}
    for m in sorted(models, key=lambda m: m.get("created_utc") or ""):
        scope = _version_scope(m, cache)
        m["version_scope"] = scope
        if isinstance(m.get("version"), int):
            top[scope] = max(top.get(scope, 0), m["version"])
        else:
            top[scope] = top.get(scope, 0) + 1
            m["version"] = top[scope]
    return models


def _run_version_scope(session: dict, file_id: str) -> str:
    return (session.get("_project") or {}).get("project_id") or f"file:{file_id}"


def _next_version(scope: str) -> int:
    return 1 + max((m["version"] for m in _with_versions(registry.list_models())
                    if m["version_scope"] == scope), default=0)


@app.post("/api/files/<file_id>/models")
def save_named_model(file_id):
    """Save one refitted configuration under a name the user chose."""
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    body = request.get_json(silent=True) or {}
    series_key = body.get("series") or None
    key = body.get("key") or ""
    name = registry.clean_name(body.get("name") or "")
    if not name:
        return error("Give the model a name.")
    if registry.name_taken(name):
        return error(f"A saved model is already called {name!r}. Pick another name.", 409)

    state = _refit_state(session, series_key)
    if not state:
        return error("Nothing to save. Run step 34 first.", 404)
    built = _bundle_for(session, series_key, key)
    if built is None:
        return error("No refitted model for that selection.", 404)
    result = next((r for r in state["results"] if r.to_json()["key"] == key), None)
    if result is None:
        return error("No refitted model for that selection.", 404)
    prep = (state.get("preprocessing") or {}).get(key) or {}
    test = result.test_metrics or {}
    filename, blob = built

    scope = _run_version_scope(session, file_id)
    with _MODEL_SAVE_LOCK:
        if registry.name_taken(name):
            return error(f"A saved model is already called {name!r}. Pick another name.", 409)
        meta = _save_versioned(session, file_id, scope, name, filename, blob, result, key, series_key, prep, test)
    return jsonify(meta)


def _save_versioned(session, file_id, scope, name, filename, blob, result, key, series_key, prep, test):
    version = _next_version(scope)
    meta = registry.save_model(
        name=name, bundle_filename=filename, bundle_bytes=blob,
        meta={
            "version": version,
            "project_id": (session.get("_project") or {}).get("project_id"),
            "model": result.model, "variant": result.variant, "config": result.config_name,
            "key": key,
            # The key is "<model>::<variant>::<config>" -- the same string
            # in every run that fits the same family. Step 35 used to mark
            # a row "saved as ..." on a key match alone, so a model saved
            # from an earlier run appeared against a bundle this run had
            # just built and nobody had saved. The file id is what makes a
            # save belong to the run that made it.
            "file_id": file_id,
            "source_filename": session.get("filename"),
            "date_column": (prep.get("schema") or {}).get("date_column"),
            "target_column": (prep.get("schema") or {}).get("target_column"),
            "series_key": series_key or "",
            "raw_columns": _raw_columns(session),
            "required_columns": _required_columns(prep),
            "known_ahead": list(((prep.get("schema") or {}).get("exog_known_ahead")) or []),
            "horizon": prep.get("horizon"),
            # How much history the bundle will demand before it forecasts.
            # Stored here so the Predict screen can say so before someone
            # uploads a file and hits the refusal.
            "min_history_rows": prep.get("min_history_rows"),
            # Step 7's duplicate-timestamp rule, which is also the rule for
            # rolling a forecast up to a coarser cadence: units sum, a rate
            # averages. Recorded so the Forecast screen never guesses.
            "aggregation": (prep.get("schema") or {}).get("aggregation"),
            "frequency": prep.get("frequency"),
            "seasonal_period": prep.get("seasonal_period"),
            "trained_rows": result.n_rows, "trained_through": result.history_end,
            "forecast_origin": result.origin_date,
            "val_mase": result.val_mase, "test_mase": test.get("mase"),
            "test_mae": test.get("mae"), "test_coverage_95": test.get("coverage_95"),
            "recommended": bool(result.recommended),
            "forced_override": bool(result.forced_override),
        },
    )
    meta["version_scope"] = scope
    # Layer L3: a saved ensemble starts its online log with the weights it
    # shipped with. Re-weighting is on ("propose") when the run had L3 on;
    # otherwise it starts off and can be switched on from Predict.
    if isinstance(result.fitted, dict) and result.fitted.get("kind") == "ensemble":
        folder = registry._folder(meta["id"])
        if folder is not None:
            online.init(folder, dict(result.fitted["weights"]),
                        mode=_layers_config(session)["online"].get("mode", "propose")
                        if _layer_on(session, "online") else "off")
    return meta


@app.get("/api/models")
def list_saved_models():
    return jsonify({"models": _with_versions(registry.list_models())})


@app.get("/api/models/<model_id>")
def get_saved_model(model_id):
    meta = next((m for m in _with_versions(registry.list_models()) if m["id"] == model_id), None)
    if meta is None:
        return error("Unknown model.", 404)
    return jsonify(meta)


@app.patch("/api/models/<model_id>")
def rename_saved_model(model_id):
    body = request.get_json(silent=True) or {}
    name = registry.clean_name(body.get("name") or "")
    if not name:
        return error("Give the model a name.")
    if registry.name_taken(name, exclude_id=model_id):
        return error(f"A saved model is already called {name!r}. Pick another name.", 409)
    meta = registry.rename_model(model_id, name)
    if meta is None:
        return error("Unknown model.", 404)
    return jsonify(meta)


@app.delete("/api/models/<model_id>")
def delete_saved_model(model_id):
    if not registry.delete_model(model_id):
        return error("Unknown model.", 404)
    return jsonify({"deleted": model_id})


@app.get("/api/models/<model_id>/bundle")
def download_saved_model(model_id):
    meta = registry.get_model(model_id)
    path = registry.bundle_path(model_id)
    if meta is None or path is None:
        return error("Unknown model.", 404)
    return send_file(path, mimetype="application/zip", as_attachment=True,
                     download_name=meta.get("bundle_filename") or f"{model_id}.zip")


@app.post("/api/models/<model_id>/upload")
def predict_upload(model_id):
    """Stage a file for prediction and report, before anything is run,
    whether its columns match the ones the model was trained on."""
    meta = registry.get_model(model_id)
    if meta is None:
        return error("Unknown model.", 404)
    if "file" not in request.files:
        return error("No file uploaded (expected multipart field 'file').")
    f = request.files["file"]
    if not f.filename:
        return error("No file selected.")

    # One staged file per model. Without this, a session that re-uploads a
    # few times leaves every earlier copy on disk for the life of the
    # process, and these are whole data files.
    for old_id, old in list(PREDICT_UPLOADS.items()):
        if old["model_id"] == model_id:
            shutil.rmtree(Path(old["path"]).parent, ignore_errors=True)
            PREDICT_UPLOADS.pop(old_id, None)

    upload_id = uuid.uuid4().hex[:12]
    folder = TEMP_ROOT / "predict" / upload_id
    folder.mkdir(parents=True, exist_ok=True)
    save_path = folder / _safe_upload_name(f.filename)
    f.save(save_path)

    try:
        found = registry.read_columns(save_path)
    except Exception as exc:
        shutil.rmtree(folder, ignore_errors=True)
        return error(f"Couldn't read that file's columns: {exc}")

    check = registry.check_columns(meta, found)
    history = registry.history_check(meta, registry.count_rows(save_path))
    folder = registry._folder(model_id)
    dates = registry.date_check(meta, folder, save_path) if folder else {"severity": "unknown", "message": ""}
    PREDICT_UPLOADS[upload_id] = {"model_id": model_id, "path": str(save_path),
                                  "filename": f.filename, "check": check.to_json()}
    return jsonify({
        "upload_id": upload_id, "filename": f.filename,
        "size_bytes": save_path.stat().st_size,
        "size_label": format_size(save_path.stat().st_size),
        "model": {"id": model_id, "name": meta.get("name"), "horizon": meta.get("horizon"),
                  "frequency": meta.get("frequency"),
                  "target_column": meta.get("target_column"),
                  "date_column": meta.get("date_column"),
                  "min_history_rows": meta.get("min_history_rows")},
        "check": check.to_json(),
        "history": history,
        "dates": dates,
    })


@app.post("/api/models/<model_id>/predict")
def predict_run(model_id):
    meta = registry.get_model(model_id)
    if meta is None:
        return error("Unknown model.", 404)
    body = request.get_json(silent=True) or {}
    upload = PREDICT_UPLOADS.get(body.get("upload_id") or "")
    if not upload or upload["model_id"] != model_id:
        return error("Upload a file for this model first.", 404)
    if not upload["check"]["ok"]:
        # The gate is enforced here as well as in the UI. A column check
        # that only the frontend runs is not a check.
        return error(upload["check"]["message"], 409)
    if not Path(upload["path"]).is_file():
        return error("That upload is no longer on disk. Upload the file again.", 410)

    horizon = body.get("horizon")
    mode = body.get("mode") or "continue"
    if mode not in ("continue", "frozen", "refit"):
        return error("mode must be continue, frozen or refit.")
    # Layer L3, before forecasting: score earlier forecasts against the
    # actuals this upload brings, and (re)weight the ensemble.
    online_event, weights = None, None
    folder = registry._folder(model_id)
    if meta.get("model") == ens.ENSEMBLE_MODEL and folder is not None:
        _ensure_online(folder, model_id)
        online_event = online.step(folder, registry.read_actuals(model_id, upload["path"]))
        weights = online.current_weights(folder)
    result = registry.run_prediction(model_id, upload["path"],
                                     horizon=int(horizon) if horizon else None, mode=mode,
                                     history_points=body.get("history_points"), weights=weights)
    if result.get("ok"):
        registry.save_last_forecast(model_id, result, mode)
    if result.get("ok") and folder is not None and result.get("members"):
        online.record_issued(folder, origin=(result.get("history_tail") or [{}])[-1].get("date", ""),
                             dates=[r["date"] for r in result["rows"]],
                             combined=[r["forecast"] for r in result["rows"]],
                             members=result["members"], weights=weights or {})
        result["online"] = {**online.summary(folder), "this_run": online_event}
    if not result.get("ok"):
        # A cadence refusal is usually a date-format problem wearing a
        # cadence problem's message. Say which, using the same reading of
        # the file the upload screen already did.
        hint = ""
        if "cadence" in (result.get("error") or "").lower():
            folder = registry._folder(model_id)
            diagnosis = registry.date_check(meta, folder, Path(upload["path"])) if folder else {}
            if diagnosis.get("severity") in ("flipped", "mismatch"):
                hint = diagnosis["message"]
        return jsonify({"ok": False, "error": result.get("error"), "hint": hint,
                        "stderr": result.get("stderr", "")}), 200
    result["model"] = {"id": model_id, "name": meta.get("name"),
                       "target_column": meta.get("target_column")}
    result["check"] = upload["check"]
    return jsonify(result)


def _ensure_online(folder, model_id: str) -> None:
    """Models saved before layer L3 existed have no online log yet: start
    one from the weights the bundle shipped with, switched off."""
    if online.events(folder):
        return
    import zipfile as _zf
    try:
        with _zf.ZipFile(registry.bundle_path(model_id)) as zf:
            spec = json.loads(zf.read("artifacts/weights.json"))
        online.init(folder, {m["key"]: m["weight"] for m in spec["members"]}, mode="off")
    except Exception:  # noqa: BLE001 - not an ensemble bundle
        pass


# --------------------------------------------------------------------------
# Layer L4: make the levels of a hierarchy add up. See ingest/hierarchy.py.
# --------------------------------------------------------------------------
def _hier_node_series(session: dict, node: dict, pre_test_only: bool = True) -> pd.Series:
    """A node's target summed over its series, indexed by date."""
    confirmed = session["confirmed"]
    df = session["cleaned_df"]
    target = pd.to_numeric(_resolved_target(session), errors="coerce")
    frame = pd.DataFrame({"d": pd.to_datetime(df[confirmed["date_column"]]), "y": target})
    keys = df[confirmed["group_keys"]].astype(str).agg("|".join, axis=1)
    mask = keys.isin(node["members"])
    if pre_test_only:
        _, labels = _compute_split(session)
        mask &= (labels != "test").to_numpy()
    return frame[mask.to_numpy()].groupby("d")["y"].sum(min_count=1).sort_index()


def _naive_scale(y: pd.Series, m: int) -> float:
    v = y.to_numpy(dtype=float)
    lag = m if m > 1 and len(v) > m else 1
    d = np.abs(v[lag:] - v[:-lag])
    d = d[np.isfinite(d)]
    return float(d.mean()) if len(d) else 0.0


def _hier_upper_forecast(y: pd.Series, origin, h: int, m: int) -> dict:
    """ETS on the node's history strictly before `origin`, h steps ahead,
    keyed by the dates that follow in the node's own calendar."""
    train = y[y.index < origin].dropna()
    future = list(y.index[y.index >= origin][:h])
    if len(train) < 3 or not future:
        return {}
    try:
        variant = "seasonal" if m > 1 and len(train) >= 2 * m else "nonseasonal, damped"
        fc = fit_forecast_ets(train.reset_index(drop=True), m, h, variant=variant)
        vals = np.asarray(fc.mean, dtype=float)
    except Exception:  # noqa: BLE001 - fall back to seasonal naive
        vals = np.asarray(fit_forecast_seasonal_naive(train.reset_index(drop=True), m, h).mean, dtype=float)
    return {str(pd.Timestamp(d).date()): float(v) for d, v in zip(future, vals[:len(future)])}


def _run_hierarchy(job, progress_cb, session: dict, method: str = "auto"):
    cfg = _layers_config(session)["hierarchy"]
    confirmed = session["confirmed"]
    options = list_series_options(session["cleaned_df"], confirmed["date_column"], confirmed["group_keys"])
    fits = session.get("fit_results") or {}
    missing = [o.label for o in options if o.key not in fits]
    if missing:
        return {"error": f"run steps 28-30 for every series first ({len(missing)} not fitted, e.g. {missing[0]})"}
    structure = hier.build_structure([o.key for o in options], confirmed["group_keys"], cfg.get("levels") or [])
    m = _split_params(session)["seasonal_period"]
    h = _split_params(session)["horizon"]

    # Bottom: each series' best validated model (by step 30 MASE).
    bottom_pred, chosen = {}, {}
    origins = set()
    for o in options:
        fit = fits[o.key]
        rows = [r for r in fit.get("rows") or [] if not r.get("failed") and not r.get("is_benchmark")
                and r["model"] != ens.ENSEMBLE_MODEL and r.get("mase") is not None]
        rows = [r for r in rows if "date" in (fit.get("oof", {}).get(f"{r['model']}::{r['variant']}") or {})]
        if not rows:
            return {"error": f"series {o.label} has no validated model with dated forecasts; re-run step 29"}
        best = min(rows, key=lambda r: r["mase"])
        chosen[o.key] = f"{best['model']}::{best['variant']}"
        e = fit["oof"][chosen[o.key]]
        bottom_pred[o.key] = {(f, d): yp for f, d, yp in zip(e["fold"], e["date"], e["y_pred"]) if d and yp is not None}
        origins |= {(f, d) for f, d, k in zip(e["fold"], e["date"], e["horizon"]) if k == 1 and d}

    nodes = structure["nodes"]
    series_by_node = {n["id"]: _hier_node_series(session, n) for n in nodes}
    upper = [n for n in nodes if n["level"] != "series"]
    upper_pred = {n["id"]: {} for n in upper}
    total_steps = len(upper) * len(origins)
    done = 0
    for n in upper:
        y = series_by_node[n["id"]]
        for f, d in sorted(origins):
            for date, v in _hier_upper_forecast(y, pd.Timestamp(d), h, m).items():
                upper_pred[n["id"]].setdefault((f, date), v)
            done += 1
            if done % 10 == 0:
                progress_cb(done, total_steps, f"forecasting upper levels · {n['label']}")

    keys = sorted(set.intersection(*[set(v) for v in bottom_pred.values()],
                                   *[set(v) for v in upper_pred.values()]))
    actual_by_node = {nid: {str(pd.Timestamp(d).date()): v for d, v in s.items()} for nid, s in series_by_node.items()}
    points = [(f, d) for f, d in keys if all(np.isfinite(actual_by_node[n["id"]].get(d, np.nan)) for n in nodes)]
    if len(points) < 10:
        return {"error": "too few validation dates shared by every level to reconcile"}
    base = np.array([[upper_pred[n["id"]][p] if n["level"] != "series" else bottom_pred[n["id"]][p]
                      for n in nodes] for p in points])
    actual = np.array([[actual_by_node[n["id"]][p[1]] for n in nodes] for p in points])
    fold = np.array([p[0] for p in points])
    scale = np.array([_naive_scale(series_by_node[n["id"]], m) for n in nodes])
    try:
        ev = hier.evaluate(structure, fold, base, actual, scale, method)
    except ValueError as exc:
        return {"error": str(exc)}
    if ev.get("error"):
        return ev
    # The G that ships: the chosen method with errors from EVERY fold.
    G = hier.g_matrix(structure["S"], ev["method"], actual - base)
    return {
        **ev, "method_labels": hier.METHOD_LABELS, "methods_order": list(hier.METHODS),
        "nodes": [{k: v for k, v in n.items() if k != "filter"} for n in nodes],
        "bottom_models": chosen, "levels_declared": cfg.get("levels") or [],
        "G": G.tolist(), "S": structure["S"].tolist(),
        "n_series": len(options), "n_nodes": len(nodes),
    }


@app.post("/api/files/<file_id>/hierarchy/start")
def start_hierarchy(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    if not _layer_on(session, "hierarchy"):
        return error("Switch on layer L4 (Make levels add up) at step 18.5 first.")
    method = (request.get_json(silent=True) or {}).get("method") or "auto"
    if method != "auto" and method not in hier.METHODS:
        return error(f"method must be auto or one of {list(hier.METHODS)}.")
    job_id = jobs.start_job(_run_hierarchy, session, method)
    session["hierarchy_job"] = job_id
    return jsonify({"job_id": job_id})


@app.get("/api/files/<file_id>/hierarchy/status")
def hierarchy_status(file_id):
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    job = jobs.get_job(request.args.get("job_id") or session.get("hierarchy_job") or "")
    if not job:
        return error("Unknown job_id.", 404)
    result = _job_status(session, job)
    if result["status"] == "done" and isinstance(result.get("result"), dict) and not result["result"].get("error"):
        session["hierarchy_result"] = result["result"]
    return jsonify(result)


@app.get("/api/files/<file_id>/hierarchy/forecast")
def hierarchy_forecast(file_id):
    """The reconciled FORWARD forecast for every node, after step 34:
    each series' refitted forecast at the bottom, ETS on each upper node's
    full history, then the G the validation run chose."""
    session = require_session(file_id)
    if not session:
        return error("Unknown file_id.", 404)
    res = session.get("hierarchy_result")
    if not res:
        return error("Run the reconciliation on the validation folds first.", 409)
    refits = session.get("refit_results") or {}
    nodes = res["nodes"]
    bottom = [n for n in nodes if n["level"] == "series"]
    fc = {}
    for n in bottom:
        out = refits.get(n["id"]) or {}
        rows = next((r for r in out.get("results") or [] if not r.get("error") and r.get("recommended")), None) \
            or next((r for r in out.get("results") or [] if not r.get("error")), None)
        if not rows:
            return error(f"refit series {n['label']} at step 34 first.", 409)
        fc[n["id"]] = {row["date"]: row["mean"] for row in rows["forecast"]}
    dates = sorted(set.intersection(*[set(v) for v in fc.values()]))
    if not dates:
        return error("the refitted series do not share forecast dates.", 409)
    m = _split_params(session)["seasonal_period"]
    for n in nodes:
        if n["level"] == "series":
            continue
        y = _hier_node_series(session, n, pre_test_only=False)
        y_ext = pd.concat([y, pd.Series(np.nan, index=pd.to_datetime(dates))])
        fc[n["id"]] = _hier_upper_forecast(y_ext, pd.Timestamp(dates[0]), len(dates), m)
    base = np.array([[fc[n["id"]].get(d, np.nan) for n in nodes] for d in dates])
    if not np.isfinite(base).all():
        return error("an upper level could not be forecast for every date.", 409)
    S, G = np.array(res["S"]), np.array(res["G"])
    rec = hier.reconcile(S, G, base)
    lines = ["node,level,date,base,reconciled"]
    out_nodes = []
    for j, n in enumerate(nodes):
        out_nodes.append({"id": n["id"], "label": n["label"], "level": n["level"],
                          "base": [float(v) for v in base[:, j]], "reconciled": [float(v) for v in rec[:, j]]})
        for i, d in enumerate(dates):
            lines.append(f"\"{n['label']}\",{n['level']},{d},{base[i, j]:.4f},{rec[i, j]:.4f}")
    return jsonify({"dates": dates, "method": res["method"], "nodes": out_nodes, "csv": "\n".join(lines) + "\n"})


# --------------------------------------------------------------------------
# Staffing (layer L7): agents or lines per interval from each saved model's
# latest forecast. See ingest/staffing.py for the models and conventions.
# --------------------------------------------------------------------------
@app.get("/api/staffing")
def staffing_options():
    out = []
    for m in registry.list_models():
        last = registry.last_forecast(m["id"])
        rows = (last or {}).get("rows") or []
        out.append({
            "id": m["id"], "name": m.get("name"), "target_column": m.get("target_column"),
            "model": m.get("model"), "frequency": m.get("frequency"),
            "has_forecast": bool(rows), "forecast_at": (last or {}).get("at"),
            "first_date": rows[0]["date"] if rows else None, "periods": len(rows),
            "calibrated": bool((last or {}).get("offsets")),
        })
    return jsonify({"defaults": staffing.DEFAULTS, "workloads": staffing.WORKLOADS,
                    "models": staffing.MODELS, "fit_notes": staffing.FIT_NOTES,
                    "intervals": list(staffing.INTERVALS), "quantiles": list(staffing.QUANTILES),
                    "saved_models": out})


@app.post("/api/staffing")
def staffing_run():
    """Body: {model_id, workload, model ("auto"|"A"|"B"|"C"|"W"), interval
    (15|30|60|1440), quantile ("P50"|"P80"|"P90"), settings: {aht,
    service_level, answer_within, patience, concurrency, blocking,
    shrinkage, max_occupancy, workload_occupancy}, open, close, days
    [0=Mon..6=Sun], split ("flat"|"profile"), profile_csv}."""
    body = request.get_json(silent=True) or {}
    mid = body.get("model_id")
    meta = registry.get_model(mid) if mid else None
    if meta is None:
        return error("Pick a saved model.", 404)
    last = registry.last_forecast(mid)
    if not last or not last.get("rows"):
        return error("This model has no forecast yet — run it on the Forecast step first.", 409)
    days = body.get("days")
    if days is not None and (not isinstance(days, list) or any(d not in range(7) for d in days)):
        return error("days must be a list of weekday numbers, 0 = Monday.")
    try:
        interval = int(body.get("interval") or staffing.DEFAULTS["interval"])
        plan = staffing.staffing_plan(
            last["rows"], last.get("offsets"), workload=body.get("workload") or "calls",
            model=body.get("model") or "auto", interval=interval,
            quantile=body.get("quantile") or staffing.DEFAULTS["quantile"],
            settings=body.get("settings") or {}, open_time=body.get("open") or staffing.DEFAULTS["open"],
            close_time=body.get("close") or staffing.DEFAULTS["close"], days=days,
            split=body.get("split") or "flat", profile_csv=body.get("profile_csv"))
    except ValueError as exc:
        return error(str(exc))
    plan["model_name"] = meta.get("name")
    plan["forecast_at"] = last.get("at")
    plan["csv"] = staffing.plan_csv(plan)
    return jsonify(_json_safe(plan))


def _json_safe(obj):
    """Infinite waits (an unstable queue) become null, not invalid JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


# --------------------------------------------------------------------------
# Plan (layer L6, stage 1): order quantities from each saved model's latest
# forecast. See ingest/decision.py for the rule and its assumptions.
# --------------------------------------------------------------------------
@app.get("/api/plan")
def plan_models():
    out = []
    for m in registry.list_models():
        last = registry.last_forecast(m["id"])
        out.append({
            "id": m["id"], "name": m.get("name"), "target_column": m.get("target_column"),
            "model": m.get("model"), "frequency": m.get("frequency"),
            "has_forecast": bool(last and last.get("rows")),
            "forecast_at": (last or {}).get("at"), "origin": (last or {}).get("origin"),
            "horizon": len((last or {}).get("rows") or []),
            "calibrated": bool((last or {}).get("offsets")),
        })
    return jsonify({"defaults": {**decision.DEFAULTS, **decision.LIMIT_DEFAULTS}, "models": out,
                    "rule_columns": list(decision.RULE_COLUMNS)})


@app.post("/api/plan")
def plan_run():
    """Body: {settings: {stockout_cost, holding_cost, cover_periods, moq,
    pack_size, error_correlation}, items: [{model_id, on_hand, on_order,
    cover_periods?, moq?, pack_size?}], rules_csv?: text}. A rules file
    overrides the typed-in values for the models it names."""
    body = request.get_json(silent=True) or {}
    raw_settings = body.get("settings") or {}
    limits = {}
    for k in decision.LIMIT_DEFAULTS:
        v = raw_settings.get(k)
        if v not in (None, ""):
            try:
                limits[k] = float(v)
            except (TypeError, ValueError):
                return error(f"{k} must be a number, or empty for no limit.")
            if limits[k] < 0:
                return error(f"{k} cannot be negative.")
    settings = {**decision.DEFAULTS, **{k: v for k, v in raw_settings.items()
                                         if k in decision.DEFAULTS}}
    try:
        settings = {k: float(v) for k, v in settings.items()}
    except (TypeError, ValueError):
        return error("Every setting must be a number.")
    if settings["stockout_cost"] < 0 or settings["holding_cost"] < 0:
        return error("Costs cannot be negative.")
    if settings["stockout_cost"] + settings["holding_cost"] <= 0:
        return error("Give a stockout cost or a holding cost; with both at zero there is nothing to balance.")
    rules, problems = decision.parse_rules(body.get("rules_csv") or "") if body.get("rules_csv") else ({}, [])
    rows, total_order, total_cost = [], 0.0, 0.0
    for item in body.get("items") or []:
        mid = item.get("model_id")
        meta = registry.get_model(mid) if mid else None
        if meta is None:
            continue
        rule = rules.get((meta.get("name") or "").lower()) or rules.get(mid.lower()) or {}
        get = lambda k, d: float(rule[k]) if k in rule else float(item.get(k) if item.get(k) not in (None, "") else d)  # noqa: E731
        last = registry.last_forecast(mid)
        base = {"model_id": mid, "name": meta.get("name"), "from_rules": bool(rule)}
        if not last or not last.get("rows"):
            rows.append({**base, "error": "no forecast yet -- run it on the Forecast step first"})
            continue
        try:
            r = decision.plan_item(
                last["rows"], last.get("offsets"),
                stockout_cost=settings["stockout_cost"], holding_cost=settings["holding_cost"],
                cover_periods=int(get("cover_periods", settings["cover_periods"])),
                on_hand=get("on_hand", 0), on_order=get("on_order", 0),
                moq=get("moq", settings["moq"]), pack_size=get("pack_size", settings["pack_size"]),
                error_correlation=settings["error_correlation"],
            )
        except ValueError as exc:
            rows.append({**base, "error": str(exc)})
            continue
        total_order += r["order"]
        total_cost += r["expected_cost"]
        rows.append({**base, **r, "forecast_at": last.get("at"), "origin": last.get("origin"),
                     "moq": get("moq", settings["moq"]), "pack_size": get("pack_size", settings["pack_size"]),
                     "unit_cost": get("unit_cost", 1.0), "unit_volume": get("unit_volume", 1.0)})
    # Stage 2: the shared limits, solved jointly across every planned model.
    stage2 = None
    planned = [r for r in rows if not r.get("error")]
    if limits and planned:
        try:
            stage2 = decision.plan_constrained(
                planned, stockout_cost=settings["stockout_cost"], holding_cost=settings["holding_cost"],
                budget=limits.get("budget"), capacity=limits.get("capacity"))
        except ValueError as exc:
            return error(str(exc))
        total_order = 0.0
        for r, q in zip(planned, stage2["orders"]):
            r["order_unconstrained"] = r["order"]
            r["order"] = q
            if q < r["order_unconstrained"]:
                short, left = decision.expected_outcomes(r["position"] + q, r["demand_p50"], r["demand_sd"])
                r["expected_short"], r["expected_left"] = short, left
                r["expected_cost"] = short * settings["stockout_cost"] + left * settings["holding_cost"]
                r["in_stock_probability"] = (decision._Phi((r["position"] + q - r["demand_p50"]) / r["demand_sd"])
                                             if r["demand_sd"] > 0 else float(r["position"] + q >= r["demand_p50"]))
                binding = [k for k, u in stage2["usage"].items() if u["binding"]]
                r["why"] = (f"cut from {r['order_unconstrained']:.0f} to fit the shared "
                            f"{' and '.join(binding) or 'limits'}")
            total_order += q
        total_cost = stage2["expected_cost"]
    cr = decision.critical_ratio(settings["stockout_cost"], settings["holding_cost"])
    header = ["model", "order", "target_stock", "on_hand_plus_on_order", "demand_p50_over_cover",
              "cover_periods", "in_stock_probability", "expected_short", "expected_left", "expected_cost", "why"]
    lines = [",".join(header)]
    for r in rows:
        if r.get("error"):
            lines.append(f"\"{r['name']}\",,,,,,,,,,\"{r['error']}\"")
        else:
            lines.append(",".join([f"\"{r['name']}\"", f"{r['order']:.0f}", f"{r['target_stock']:.1f}",
                                   f"{r['position']:.0f}", f"{r['demand_p50']:.1f}", str(r["cover_periods"]),
                                   f"{r['in_stock_probability']:.3f}", f"{r['expected_short']:.2f}",
                                   f"{r['expected_left']:.2f}", f"{r['expected_cost']:.2f}", f"\"{r['why']}\""]))
    return jsonify({"settings": {**settings, **{k: limits.get(k) for k in decision.LIMIT_DEFAULTS}},
                    "limits": stage2 and stage2["usage"],
                    "expected_cost_unconstrained": stage2 and stage2["expected_cost_unconstrained"],
                    "cost_of_limits": stage2 and stage2["cost_of_limits"],
                    "critical_ratio": cr, "rows": rows,
                    "total_order": total_order, "total_expected_cost": total_cost,
                    "problems": problems, "csv": "\n".join(lines) + "\n"})


@app.get("/api/models/<model_id>/online")
def get_online(model_id):
    meta = registry.get_model(model_id)
    folder = registry._folder(model_id)
    if meta is None or folder is None:
        return error("Unknown model.", 404)
    if meta.get("model") != ens.ENSEMBLE_MODEL:
        return jsonify({"available": False, "reason": "Re-weighting applies to ensembles (layer L2) only."})
    _ensure_online(folder, model_id)
    return jsonify({"available": True, **online.summary(folder)})


@app.post("/api/models/<model_id>/online")
def update_online(model_id):
    """Body: {mode?, eta?, floor?, max_step?} and/or {decision: "apply"|"keep"}
    for a pending proposal."""
    meta = registry.get_model(model_id)
    folder = registry._folder(model_id)
    if meta is None or folder is None:
        return error("Unknown model.", 404)
    if meta.get("model") != ens.ENSEMBLE_MODEL:
        return error("Re-weighting applies to ensembles (layer L2) only.")
    _ensure_online(folder, model_id)
    body = request.get_json(silent=True) or {}
    settings = online.load_settings(folder)
    if "mode" in body:
        if body["mode"] not in online.MODES:
            return error(f"mode must be one of {list(online.MODES)}.")
        settings["mode"] = body["mode"]
    for key, lo, hi in (("eta", 0.0, 5.0), ("floor", 0.0, 0.5), ("max_step", 0.01, 1.0)):
        if key in body:
            try:
                v = float(body[key])
            except (TypeError, ValueError):
                return error(f"{key} must be a number.")
            if not lo <= v <= hi:
                return error(f"{key} must be between {lo} and {hi}.")
            settings[key] = v
    online.save_settings(folder, settings)
    if "decision" in body:
        if body["decision"] not in ("apply", "keep"):
            return error("decision must be apply or keep.")
        if online.decide(folder, body["decision"] == "apply") is None:
            return error("There is no pending proposal to decide on.", 409)
    return jsonify({"available": True, **online.summary(folder)})


@app.post("/api/models/<model_id>/history")
def predict_history(model_id):
    """Just the history tail for a staged upload, at a requested length.

    The forecast screen's history control redraws through this rather than
    re-running the forecast: in `refit` mode a re-run re-estimates the
    model's parameters, which is a lot of work to change how much context
    a chart shows.
    """
    meta = registry.get_model(model_id)
    if meta is None:
        return error("Unknown model.", 404)
    body = request.get_json(silent=True) or {}
    upload = PREDICT_UPLOADS.get(body.get("upload_id") or "")
    if not upload or upload["model_id"] != model_id:
        return error("Upload a file for this model first.", 404)
    if not Path(upload["path"]).is_file():
        return error("That upload is no longer on disk. Upload the file again.", 410)
    points = registry.clamp_history_points(body.get("points"))
    return jsonify({"points": points,
                    "history_tail": registry.history_tail(model_id, upload["path"], points)})


# --------------------------------------------------------------------------
# Projects: named workspaces of training runs, each resumable. See
# projects.py for what is kept on disk and what is not.
# --------------------------------------------------------------------------
def _project_json(meta: dict) -> dict:
    runs = projects.list_runs(meta["id"])
    ids = {r["file_id"] for r in runs}
    models = [m for m in _with_versions(registry.list_models()) if m.get("file_id") in ids]
    for r in runs:
        r["live"] = r["file_id"] in SESSIONS
        r["models"] = [m.get("name") for m in models if m.get("file_id") == r["file_id"]]
        r["model_versions"] = [{"name": m.get("name"), "version": m.get("version")}
                               for m in models if m.get("file_id") == r["file_id"]]
    return {**meta, "runs": runs, "models": models}


@app.get("/api/projects")
def list_projects_route():
    out = projects.list_projects()
    model_counts: dict[str, int] = {}
    for m in registry.list_models():
        model_counts[m.get("file_id")] = model_counts.get(m.get("file_id"), 0) + 1
    for p in out:
        p["model_count"] = sum(model_counts.get(fid, 0) for fid in projects.project_file_ids(p["id"]))
    return jsonify({"projects": out})


@app.post("/api/projects")
def create_project_route():
    body = request.get_json(silent=True) or {}
    name = projects.clean_name(body.get("name") or "")
    if not name:
        return error("Give the project a name.")
    if projects.name_taken(name):
        return error(f"A project is already called {name!r}. Pick another name.", 409)
    meta = projects.create_project(name, body.get("description") or "")
    return jsonify(_project_json(meta))


@app.get("/api/projects/<project_id>")
def get_project_route(project_id):
    meta = projects.get_project(project_id)
    if meta is None:
        return error("Unknown project.", 404)
    return jsonify(_project_json(meta))


@app.patch("/api/projects/<project_id>")
def update_project_route(project_id):
    if projects.get_project(project_id) is None:
        return error("Unknown project.", 404)
    body = request.get_json(silent=True) or {}
    name = None
    if "name" in body:
        name = projects.clean_name(body.get("name") or "")
        if not name:
            return error("A project needs a name.")
        if projects.name_taken(name, exclude_id=project_id):
            return error(f"A project is already called {name!r}. Pick another name.", 409)
    meta = projects.update_project(project_id, name=name, description=body.get("description"))
    return jsonify(_project_json(meta))


@app.delete("/api/projects/<project_id>")
def delete_project_route(project_id):
    """Deletes the project's runs. Saved models are left alone: a model
    outlives the session it was trained in, and the project is one."""
    ids = projects.project_file_ids(project_id)
    if not projects.delete_project(project_id):
        return error("Unknown project.", 404)
    for fid in ids:
        SESSIONS.pop(fid, None)
    return jsonify({"ok": True})


@app.delete("/api/projects/<project_id>/runs/<file_id>")
def delete_run_route(project_id, file_id):
    if not projects.delete_run(project_id, file_id):
        return error("Unknown run.", 404)
    SESSIONS.pop(file_id, None)
    return jsonify({"ok": True})


@app.post("/api/projects/<project_id>/runs/<file_id>/open")
def open_run_route(project_id, file_id):
    """Bring a run back: the server session into memory, and the browser's
    wizard state back to the browser."""
    run = projects.get_run(project_id, file_id)
    if run is None:
        return error("Unknown run.", 404)
    session = SESSIONS.get(file_id)
    if session is None:
        try:
            session = projects.load_session(project_id, file_id)
        except Exception as exc:  # noqa: BLE001
            return error(f"This run cannot be resumed: {exc}", 409)
        SESSIONS[file_id] = session
    # Which of the jobs the browser was tracking this process still has.
    # Those can be polled again; the rest died with an earlier server, and
    # polling them would only produce a 404 that reads like a lost run.
    ui = projects.load_ui_state(project_id, file_id)
    live = [v for k, v in (ui or {}).items()
            if k.endswith("JobId") and isinstance(v, str) and jobs.get_job(v) is not None]
    return jsonify({"run": run, "ui": ui, "live_jobs": live})


@app.put("/api/projects/<project_id>/runs/<file_id>/ui")
def save_run_ui_route(project_id, file_id):
    body = request.get_json(silent=True) or {}
    ui = body.get("ui")
    if not isinstance(ui, dict):
        return error("Expected {ui: {...}}.")
    meta = projects.save_ui_state(project_id, file_id, ui, body.get("progress") or {})
    if meta is None:
        return error("Unknown run.", 404)
    return jsonify({"run": meta})


@app.get("/api/health")
def health():
    return jsonify({"ok": True})


if __name__ == "__main__":
    try:
        # use_reloader=False: the debug reloader restarts the whole process
        # on ANY change it detects to a loaded module's file — which,
        # depending on the local environment, can include files far outside
        # this project (seen in practice: an unrelated site-packages
        # library getting edited/reinstalled mid-session). A restart mid-
        # request kills the connection outright, and on this app's slower
        # requests (cleaning/profiling a few hundred thousand rows can take
        # several seconds) that reads as a spinner stuck forever with no
        # error — not a real hang, just a request that never got to finish.
        # debug=True is kept for in-browser tracebacks; only the file-
        # watching auto-restart is disabled.
        # Loopback by default: with debug=True the Werkzeug debugger runs
        # Python for whoever can reach it, so binding every interface
        # handed a console to the whole network. Set HOST=0.0.0.0 only on
        # a network you trust.
        app.run(host=os.environ.get("HOST", "127.0.0.1"), port=8000, debug=True, use_reloader=False)
    finally:
        projects.flush()
        shutil.rmtree(TEMP_ROOT, ignore_errors=True)
