"""Step 35 -- export a deployable bundle per selected configuration.

One zip per configuration, never a shared folder. A user handed two
models in one archive will mix the artifacts, and the failure is silent
because a mismatched preprocessing state usually still produces numbers.
Two models may also need incompatible library versions, which is the
second reason they cannot share a directory.

**What travels, and why.**

The spec's layout pickles the model and the transformer. Half of that is
kept and half is deliberately not:

* The *estimator* is pickled (statsmodels results, sklearn/xgboost
  regressors) or serialised in its own format (Prophet) -- there is no
  readable form of a fitted Kalman filter, and reconstructing one from
  coefficients would be a reimplementation that can drift.
* Everything **this project** fitted -- imputer fills, feature medians,
  the scaler, the detrending line, the transform, the clip bounds, the
  selected columns -- goes to `preprocessing.json` as numbers instead.
  Spec 35.3 asks for readable for a reason ("a user debugging a wrong
  forecast needs to see that the pipeline is imputing with median 42.0"),
  and it also removes a whole class of failure: a pickle of one of our own
  dataclasses only unpickles against our own import paths, so a bundle
  carrying one would load only inside the app that built it.
* Croston/SBA/TSB and seasonal naive are pure parameter sets, so they
  carry no pickle at all and no version risk (spec 35.7).

The feature-construction code is vendored into `pipeline/` rather than
reimplemented in `inference.py`. An ML bundle has to rebuild its feature
matrix exactly; a second implementation of lag plans, rolling windows,
holiday flags, pruning and scaling would diverge from this one the first
time either changed, and the divergence would be silent.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BUNDLE_VERSION = "1.0"
PIPELINE_VERSION = "6.0"

_HERE = Path(__file__).resolve().parent
_TEMPLATE_DIR = _HERE / "bundle_template"

# The import closure the vendored feature path needs, in dependency order.
# `refit.py` is renamed on the way in so the bundle never shadows a module
# name the host project also uses.
VENDORED = {
    "pipeline/__init__.py": None,          # generated, empty
    "pipeline/freq.py": "freq.py",
    "pipeline/profile.py": "profile.py",
    "pipeline/variance.py": "variance.py",
    "pipeline/impute.py": "impute.py",
    "pipeline/features.py": "features.py",
    "pipeline/modeling.py": "modeling.py",
    "pipeline/hybrid.py": "hybrid.py",
    "pipeline/intervals.py": "intervals.py",
    "pipeline/refit_support.py": "refit.py",
}

# Which libraries each family actually needs. A Croston bundle should not
# make the user install xgboost and prophet to run ten lines of arithmetic.
_REQUIREMENTS_BY_KIND = {
    "seasonal_naive": ["numpy", "pandas"],
    "croston": ["numpy", "pandas"],
    "tsb": ["numpy", "pandas"],
    "statsmodels_ets": ["numpy", "pandas", "scipy", "statsmodels"],
    "statsmodels_arima": ["numpy", "pandas", "scipy", "statsmodels"],
    "statsmodels_sarimax": ["numpy", "pandas", "scipy", "statsmodels"],
    "prophet": ["numpy", "pandas", "prophet"],
    "ml_direct": ["numpy", "pandas", "scipy", "scikit-learn", "joblib", "holidays"],
    "ml_recursive": ["numpy", "pandas", "scipy", "scikit-learn", "joblib", "holidays"],
    # The pooled model replays through the same vendored feature pipeline
    # as a direct ML model, so it needs the same stack; its estimator is
    # fixed, so xgboost is pinned unconditionally below.
    "global_direct": ["numpy", "pandas", "scipy", "scikit-learn", "joblib", "holidays"],
}
_IMPORT_NAME = {"scikit-learn": "sklearn"}
# Which pip package each boosting family needs at predict time.
_BOOSTER_PACKAGE = {"XGBoost": "xgboost", "LightGBM": "lightgbm", "CatBoost": "catboost"}


def _installed_version(package: str) -> str | None:
    import importlib
    try:
        mod = importlib.import_module(_IMPORT_NAME.get(package, package))
    except Exception:  # noqa: BLE001
        return None
    return getattr(mod, "__version__", None)


def _requirements_for(kind: str, model_name: str, pooled_estimator: str | None = None) -> tuple[str, dict]:
    """Exact pins, never ranges (spec 35.7). The versions are read from the
    interpreter that fitted the model, so what is written is what ran --
    not what a requirements file elsewhere in the repo happens to say."""
    packages = list(_REQUIREMENTS_BY_KIND.get(kind, ["numpy", "pandas"]))
    # The gradient-boosting libraries are not in the base stack: each is
    # pinned only when the bundle actually holds one of its estimators,
    # so a Ridge bundle does not drag in three boosters it never calls.
    extra = _BOOSTER_PACKAGE.get(model_name)
    if kind in ("ml_direct", "ml_recursive") and extra:
        packages.append(extra)
    if kind == "global_direct":
        # The pooled model records which booster it was built from, and
        # `model_name` here is the row label ("Global pooled"), so the
        # estimator name is passed through separately by the caller.
        packages.append(_BOOSTER_PACKAGE.get(pooled_estimator or "XGBoost", "xgboost"))
    lines, env = [], {"python": ".".join(str(v) for v in sys.version_info[:3])}
    for pkg in packages:
        version = _installed_version(pkg)
        if version is None:
            continue
        lines.append(f"{pkg}=={version}")
        env[_IMPORT_NAME.get(pkg, pkg)] = version
    return "\n".join(lines) + "\n", env


def bundle_filename(model: str, target: str, config_name: str, when: datetime | None = None) -> str:
    """`forecast_<model>_<target>_<YYYYMMDD>.zip`, with the configuration in
    the name too -- base and tuned are different deployables and a user
    holding both needs to tell them apart from the filename alone."""
    when = when or datetime.now(timezone.utc)
    return (f"forecast_{_slug(model)}_{_slug(config_name)}_{_slug(target)}_"
            f"{when.strftime('%Y%m%d')}.zip")


def _slug(text: str) -> str:
    out = "".join(ch.lower() if ch.isalnum() else "_" for ch in str(text or "model"))
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_") or "model"


def _strip_project_objects(fitted: dict) -> dict:
    """The ML blob that gets pickled: estimators and plain data only.

    `FoldTransformers` and `FeatureImputer` are this project's dataclasses.
    Pickling one records `ingest.modeling.FoldTransformers` as its import
    path, and nothing outside this app can resolve that -- the bundle would
    load only on the machine that built it. Their contents are already in
    `preprocessing.json`, in a form a human can read.
    """
    kind = fitted["kind"]
    if kind in ("ml_direct", "global_direct"):
        blob = {
            "kind": kind, "model": fitted.get("model"), "family": fitted.get("family"),
            "params": fitted.get("params") or {},
            "steps": [{"step": st["step"], "estimator": st["estimator"],
                       "features": list(st.get("features") or []), "fallback": st.get("fallback")}
                      for st in fitted.get("steps", [])],
            "resid_stds": [float(v) for v in (fitted.get("resid_stds") or [])],
        }
        if kind == "global_direct":
            # The pooling is already baked into the fitted trees, so a
            # bundle needs no panel at predict time -- only the two
            # identity constants this series was trained under, and the
            # scale its target was divided by.
            blob["target_code"] = int(fitted.get("target_code") or 0)
            blob["target_scale"] = float(fitted.get("target_scale") or 1.0)
            blob["estimator_name"] = fitted.get("estimator")
        return blob
    return {
        "kind": kind, "model": fitted.get("model"), "family": fitted.get("family"),
        "params": fitted.get("params") or {}, "estimator": fitted.get("estimator"),
        "features": list(fitted.get("features") or []), "fallback": fitted.get("fallback"),
        "resid_std": float(fitted.get("resid_std") or 0.0),
    }


def _write_artifact(fitted: dict) -> tuple[str, dict[str, bytes], dict | None]:
    """(artifact_kind, {path: bytes}, extra params json)."""
    kind = fitted["kind"]
    if kind in ("seasonal_naive", "croston", "tsb"):
        params = {k: v for k, v in fitted.items() if k not in ("estimator", "transformers", "steps")}
        return "params", {"artifacts/model_params.json": _json_bytes(params)}, None
    if kind == "prophet":
        from prophet.serialize import model_to_json
        payload = model_to_json(fitted["estimator"]).encode("utf-8")
        return "prophet", {"artifacts/model.json": payload}, None
    import joblib
    buf = io.BytesIO()
    if kind in ("ml_direct", "ml_recursive", "global_direct"):
        joblib.dump(_strip_project_objects(fitted), buf)
        return "pickle", {"artifacts/model.pkl": buf.getvalue()}, None
    joblib.dump(fitted["estimator"], buf)
    files = {"artifacts/model.pkl": buf.getvalue()}
    extra = None
    if kind == "statsmodels_ets":
        # `continue` mode re-estimates an ETS with the SAME structure,
        # because HoltWintersResults cannot be advanced without it. That
        # structure has to travel or the mode is not reproducible.
        extra = {"config": fitted.get("config"), "seasonal_periods": fitted.get("seasonal_periods")}
        files["artifacts/model_params.json"] = _json_bytes(extra)
    return "pickle", files, extra


def _json_bytes(obj) -> bytes:
    return (json.dumps(obj, indent=2, default=_default) + "\n").encode("utf-8")


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        f = float(o)
        return f if np.isfinite(f) else None
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, (pd.Timestamp, datetime)):
        return str(o)
    return str(o)


def _vendored_sources() -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    for dest, src in VENDORED.items():
        if src is None:
            out[dest] = (
                '"""Vendored from the forecasting pipeline that produced this bundle.\n\n'
                "Byte-identical to the modules that built the training feature matrix.\n"
                "Do not edit: the manifest checksums cover these files, and\n"
                "inference.py verifies them before it will run.\n"
                '"""\n'
            ).encode("utf-8")
            continue
        out[dest] = (_HERE / src).read_bytes()
    return out


def _readme(manifest: dict, prep: dict, result_json: dict) -> bytes:
    schema = prep["schema"]
    known = schema.get("exog_known_ahead") or []
    recommended = "the configuration this run recommended" if manifest["is_selected_winner"] else \
                  "an alternative to the recommended configuration"
    test = manifest.get("test") or {}
    mase = test.get("mase")
    lines = f"""# {manifest['model']} · {manifest['config']} — deployable forecast bundle

Self-contained. Runs outside the pipeline that produced it, against a data
file alone.

    pip install -r requirements.txt
    python inference.py --data data/training_history.csv --mode frozen

That command reproduces `tests/reference_forecast.csv` exactly; the script
says `self_check=ok` when it does. Point `--data` at your own file to
forecast forward.

## What this is

This is {recommended}. It was trained on **all {manifest['training']['rows']} rows**
of history — {manifest['training']['start']} to {manifest['training']['end']} —
including the test window that produced the score below.

**This exact model has never been scored, and cannot be.** There is no
held-out data left. The figure below belongs to the same configuration
trained the same way on slightly less data (everything up to
{manifest['training']['test_window_note']}), which is the only honest
estimate available for it.

| | |
|---|---|
| Test MASE (of the measurable twin) | {('%.3f' % mase) if mase is not None else '—'} |
| Validation MASE | {('%.3f' % manifest['validation']['mase']) if manifest['validation'].get('mase') is not None else '—'} |
| Horizon | {prep['horizon']} periods ({prep['frequency']}) |
| Seasonal period | {prep['seasonal_period']} |
| Forecast strategy | {prep['forecast_strategy']} |

MASE here is scaled so the seasonal-naive benchmark is exactly **1.00**.
Below 1 beats the benchmark; above 1 loses to it.

## Input contract

| column | role |
|---|---|
| `{schema['date_column']}` | timestamp, parseable by pandas |
| `{schema['target_column']}` | the value being forecast |
{chr(10).join(f"| `{c}` | known-ahead regressor — **required for every forecast period** |" for c in known) or "| _(no regressors)_ | |"}

`sample_input.csv` shows five rows in that shape. Its dates are ISO
`yyyy-mm-dd`. A spreadsheet will often *display* them as `dd-mm-yyyy` and
write them back that way when you save, which changes what the file says:
`01-02-2010` is 1 February day-first and 2 January month-first. This
bundle reads ISO as ISO whatever order it was trained on, so keeping the
dates ISO is always safe -- editing the file somewhere that rewrites them
is what is not. Duplicate timestamps are
aggregated with `{schema.get('aggregation', 'sum')}`, matching training.

The script refuses to run on a cadence that does not match
`{prep['frequency']}`, and on a file missing a known-ahead regressor. Both
failures are loud on purpose: a monthly file fed to a daily model produces
a forecast, and it is nonsense.

## Origin modes

| mode | what it does | use when |
|---|---|---|
| `continue` (default) | updates model state with observations newer than training, without re-estimating any parameter; forecasts from the new end | new data has arrived |
| `frozen` | ignores anything past the training end | reproducing the original forecast |
| `refit` | re-estimates parameters, keeping the stored orders and hyperparameters | the series has moved on substantially |

Every run prints the mode and the origin date it forecast from.

## Layout

    inference.py                 CLI entry point
    requirements.txt             exact pins — versions this model was fitted under
    manifest.json                provenance, metrics, schema contract, checksums
    artifacts/
      {'model.json' if manifest['artifact_kind'] == 'prophet' else ('model_params.json' if manifest['artifact_kind'] == 'params' else 'model.pkl')}{'' if manifest['artifact_kind'] != 'pickle' else '                    the fitted estimator'}
      preprocessing.json         every fitted statistic, human-readable
      calendar_config.json       holiday calendar used for features
    pipeline/                    vendored feature-construction code
    data/training_history.csv    the series this model was trained on
    sample_input.csv             five rows in the expected schema (ISO dates)
    tests/reference_forecast.csv known-good output for the self-check

## Two things that will bite

**Pickles are version-brittle.** `requirements.txt` pins exactly what this
model was fitted under. A different statsmodels or scikit-learn can fail to
load, or load and behave differently — `inference.py` warns on drift rather
than letting it pass quietly.

**Nothing is re-estimated at inference time.** Every median, clip bound,
scaler and trend line is read from `preprocessing.json`. If you edit that
file, the forecast changes and the checksum check will tell you the bundle
was modified.
"""
    return lines.encode("utf-8")


def build_bundle(
    *, result_json: dict, fitted: dict, preprocessing: dict, history: pd.DataFrame,
    manifest_extra: dict, when: datetime | None = None,
) -> tuple[str, bytes]:
    """One configuration's zip. Returns (filename, bytes).

    `history` is the exact series the model was trained on, in the input
    schema -- shipped so the bundle can verify itself on first run instead
    of asking the user to supply data before they can tell whether it
    works at all.
    """
    when = when or datetime.now(timezone.utc)
    kind = fitted["kind"]
    artifact_kind, artifact_files, _extra = _write_artifact(fitted)
    requirements, environment = _requirements_for(
        kind, result_json.get("model", ""), fitted.get("estimator"))

    forecast_df = pd.DataFrame([
        {"date": row["date"], "forecast": row["mean"], "lower": row["lower"], "upper": row["upper"]}
        for row in result_json.get("forecast", [])
    ])

    files: dict[str, bytes] = {}
    files.update(artifact_files)
    files["artifacts/preprocessing.json"] = _json_bytes(preprocessing)
    files["artifacts/calendar_config.json"] = _json_bytes(preprocessing.get("calendar_config") or {})
    files["inference.py"] = (_TEMPLATE_DIR / "inference.py").read_bytes()
    files["requirements.txt"] = requirements.encode("utf-8")
    files["data/training_history.csv"] = history.to_csv(index=False).encode("utf-8")
    files["sample_input.csv"] = history.tail(5).to_csv(index=False).encode("utf-8")
    files["tests/reference_forecast.csv"] = forecast_df.to_csv(index=False).encode("utf-8")
    files.update(_vendored_sources())

    manifest = {
        "bundle_version": BUNDLE_VERSION,
        "created_utc": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pipeline_version": PIPELINE_VERSION,
        "model": result_json["model"],
        "variant": result_json["variant"],
        "config": result_json["config"],
        "model_family": kind,
        "fitted_kind": kind,
        "artifact_kind": artifact_kind,
        "freq_alias": manifest_extra.get("freq_alias"),
        "is_selected_winner": bool(result_json.get("recommended")),
        "force_enabled_override": bool(result_json.get("forced_override")),
        "hyperparameters": result_json.get("params") or {},
        "fitted_structure": result_json.get("info") or {},
        "training": {
            "rows": result_json["n_rows"],
            "start": result_json["history_start"],
            "end": result_json["history_end"],
            "frequency": preprocessing["frequency"],
            "seasonal_period": preprocessing["seasonal_period"],
            "test_window_note": manifest_extra.get("test_window_note", "the step 12 test boundary"),
        },
        "validation": {"mase": result_json.get("val_mase")},
        "test": _test_block(result_json.get("test_metrics")),
        "environment": environment,
        "notes": manifest_extra.get("notes", []),
    }
    manifest["artifact_sha256"] = {path: hashlib.sha256(blob).hexdigest()
                                   for path, blob in sorted(files.items())}
    files["manifest.json"] = _json_bytes(manifest)
    files["README.md"] = _readme(manifest, preprocessing, result_json)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(files):
            zf.writestr(path, files[path])
    name = bundle_filename(result_json["model"], preprocessing["schema"]["target_column"],
                           result_json["config"], when)
    return name, buf.getvalue()


def _test_block(test_metrics: dict | None) -> dict:
    """The step 32 figures for this configuration, with the caveat attached
    rather than left for the reader to remember."""
    if not test_metrics:
        return {"mase": None, "note": "no test score -- this configuration was never scored on the held-out window"}
    return {
        "mase": test_metrics.get("mase"),
        "raw_mase": test_metrics.get("raw_mase"),
        "mae": test_metrics.get("mae"),
        "rmse": test_metrics.get("rmse"),
        "mape": test_metrics.get("mape"),
        "smape": test_metrics.get("smape"),
        "bias_pct": test_metrics.get("bias_pct"),
        "coverage_95": test_metrics.get("coverage_95"),
        "skill": test_metrics.get("skill"),
        "points_scored": test_metrics.get("points_scored"),
        "note": ("held out, scored once. MASE is scaled so the seasonal-naive benchmark is 1.00. "
                 "It belongs to this configuration trained on everything BEFORE the test window -- "
                 "not to the model in this bundle, which was trained on the test window too and "
                 "therefore has no score."),
    }


def build_multi_bundle(bundles: list[tuple[str, bytes]], comparison_rows: list[dict],
                       target: str, when: datetime | None = None) -> tuple[str, bytes]:
    """Several selections at once: a folder of independently runnable zips
    plus `comparison.csv`.

    Each zip keeps its own pinned requirements because two models may need
    incompatible library versions -- which is precisely why they cannot
    share a folder in the first place.
    """
    when = when or datetime.now(timezone.utc)
    root = f"forecast_bundles_{_slug(target)}_{when.strftime('%Y%m%d')}"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, blob in bundles:
            zf.writestr(f"{root}/{name}", blob)
        if comparison_rows:
            zf.writestr(f"{root}/comparison.csv", pd.DataFrame(comparison_rows).to_csv(index=False))
        zf.writestr(f"{root}/README.md",
                    "# Forecast bundles\n\n"
                    "One independently runnable zip per configuration you selected. They are not\n"
                    "interchangeable and must not be unpacked into a shared folder: each carries its\n"
                    "own pinned requirements, and two models can need incompatible library versions.\n\n"
                    "`comparison.csv` lists what each one scored, so you can see what each bundle\n"
                    "traded away.\n")
    return f"{root}.zip", buf.getvalue()


def build_ensemble_bundle(
    *, result_json: dict, fitted: dict, preprocessing: dict, history: pd.DataFrame,
    manifest_extra: dict, when: datetime | None = None,
) -> tuple[str, bytes]:
    """Layer L2's zip: one complete member bundle per member under
    `members/<n>_<slug>/` (each self-contained and self-checking), plus
    `artifacts/weights.json` and a top-level `inference.py` that runs every
    member in a fresh interpreter and blends the forecasts by weight.

    Nesting whole bundles rather than merging their files keeps every
    member exactly as it would ship alone -- its own pinned preprocessing,
    its own vendored pipeline -- so the ensemble can never replay a member
    differently from how it was validated."""
    when = when or datetime.now(timezone.utc)
    dates = [row["date"] for row in result_json.get("forecast", [])]
    member_docs = {m["key"]: m["preprocessing"] for m in (preprocessing.get("ensemble") or {}).get("members", [])}
    files: dict[str, bytes] = {}
    members_spec, req_lines = [], set()
    for i, mem in enumerate(fitted["members"], start=1):
        fc = mem["forecast"]
        member_json = {
            **{k: result_json.get(k) for k in ("n_rows", "history_start", "history_end", "origin_date",
                                                "test_metrics", "val_mase")},
            "model": mem["model"], "variant": mem["variant"], "config": "base",
            "key": f"{mem['model']}::{mem['variant']}::{'tuned' if mem.get('params') else 'base'}",
            "params": mem.get("params") or {}, "info": {},
            "forecast": [{"date": d, "mean": m_, "lower": (fc["lower"] or [None] * len(dates))[j],
                          "upper": (fc["upper"] or [None] * len(dates))[j]}
                         for j, (d, m_) in enumerate(zip(dates, fc["mean"]))],
            "recommended": False, "forced_override": False,
        }
        _, blob = build_bundle(result_json=member_json, fitted=mem["fitted"],
                               preprocessing=member_docs[mem["key"]], history=history,
                               manifest_extra=manifest_extra, when=when)
        folder = f"{i}_{_slug(mem['model'] + '_' + mem['variant'])}"
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            for name in zf.namelist():
                data = zf.read(name)
                files[f"members/{folder}/{name}"] = data
                if name == "requirements.txt":
                    req_lines.update(l for l in data.decode("utf-8").splitlines() if l.strip())
        members_spec.append({"dir": folder, "key": mem["key"], "model": mem["model"],
                             "variant": mem["variant"], "weight": float(mem["weight"])})

    spec = {"members": members_spec, "intervals": preprocessing.get("intervals")}
    forecast_df = pd.DataFrame([
        {"date": row["date"], "forecast": row["mean"], "lower": row["lower"], "upper": row["upper"]}
        for row in result_json.get("forecast", [])
    ])
    files["artifacts/weights.json"] = _json_bytes(spec)
    files["inference.py"] = (_TEMPLATE_DIR / "ensemble_inference.py").read_bytes()
    files["requirements.txt"] = ("\n".join(sorted(req_lines)) + "\n").encode("utf-8")
    files["data/training_history.csv"] = history.to_csv(index=False).encode("utf-8")
    files["tests/reference_forecast.csv"] = forecast_df.to_csv(index=False).encode("utf-8")
    manifest = {
        "bundle_version": BUNDLE_VERSION,
        "created_utc": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pipeline_version": PIPELINE_VERSION,
        "model": result_json["model"], "variant": result_json["variant"], "config": result_json["config"],
        "model_family": "ensemble", "fitted_kind": "ensemble",
        "members": members_spec,
        "training": {"rows": result_json["n_rows"], "start": result_json["history_start"],
                     "end": result_json["history_end"]},
        "validation": {"mase": result_json.get("val_mase")},
        "test": _test_block(result_json.get("test_metrics")),
        "layers": preprocessing.get("layers") or [],
        "notes": manifest_extra.get("notes", []),
    }
    manifest["artifact_sha256"] = {path: hashlib.sha256(blob).hexdigest()
                                   for path, blob in sorted(files.items())}
    files["manifest.json"] = _json_bytes(manifest)
    lines = [f"# Ensemble of {len(members_spec)} models", "",
             "Run `python inference.py --data data/training_history.csv --mode frozen` to reproduce "
             "`tests/reference_forecast.csv`.", "", "| member | weight |", "|---|---|"]
    lines += [f"| {m['model']} · {m['variant']} | {m['weight']:.2%} |" for m in members_spec]
    lines += ["", "Each member under `members/` is a complete bundle and can also be run on its own."]
    files["README.md"] = ("\n".join(lines) + "\n").encode("utf-8")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(files):
            zf.writestr(path, files[path])
    name = bundle_filename(result_json["model"], preprocessing["schema"]["target_column"],
                           result_json["config"], when)
    return name, buf.getvalue()
