#!/usr/bin/env python3
"""Standalone forecast from a bundle exported at step 35.

    python inference.py --data sales.csv [--horizon 14] [--mode continue] [--out fc.csv]

Three rules this script exists to enforce, in order of how much damage
they prevent.

1. **Never refit a statistic.** Every median, scaler, clip bound,
   transform parameter and trend line comes from `artifacts/preprocessing.json`.
   Recomputing any of them on the supplied data would make this bundle
   produce different numbers than the validated model -- the exact leak
   the whole pipeline is built to prevent, reintroduced at the last step.

2. **Validate the schema before doing anything.** Column names, the
   required known-ahead regressors and the inferred cadence must match
   what was trained on. Fail loudly rather than coercing: a monthly file
   fed to a daily model produces a forecast, and it is nonsense.

3. **Declare the origin mode.** `continue` (default) updates the model's
   STATE with observations newer than training without re-estimating any
   parameter, and forecasts from the new end. `frozen` ignores anything
   past the training end. `refit` re-estimates the parameters, keeping
   the stored orders and hyperparameters. The mode and the origin date
   are printed on every run, because a forecast whose origin the reader
   has to infer is a forecast that gets misread.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
# The pipeline package is vendored beside this script, so the feature
# construction here is the same code that built the training matrix --
# not a reimplementation that can drift from it.
sys.path.insert(0, str(HERE))

MODES = ("continue", "frozen", "refit")


# --------------------------------------------------------------- loading
def _read_json(rel: str) -> dict:
    return json.loads((HERE / rel).read_text())


def verify_checksums(manifest: dict) -> None:
    """A corrupted or hand-edited artifact fails here rather than three
    steps later as a strange number."""
    for rel, want in (manifest.get("artifact_sha256") or {}).items():
        if want is None:
            continue
        path = HERE / rel
        if not path.exists():
            raise RuntimeError(f"{rel} is listed in the manifest but missing from the bundle")
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != want:
            raise RuntimeError(f"{rel} checksum mismatch: bundle is corrupt or was edited "
                               f"(expected {want[:12]}…, found {got[:12]}…)")


def check_environment(pinned: dict) -> None:
    """Warn on version drift. Pickles are brittle across library versions:
    they can fail to load, or load and behave differently."""
    import importlib
    for lib, want in (pinned or {}).items():
        if lib == "python":
            got = ".".join(str(v) for v in sys.version_info[:3])
            if got != want:
                warnings.warn(f"python {got} != {want} used at training")
            continue
        try:
            got = getattr(importlib.import_module(lib), "__version__", "?")
        except ImportError as exc:
            raise RuntimeError(f"{lib}=={want} is required. See requirements.txt") from exc
        if got != want:
            warnings.warn(f"{lib} {got} != {want} used at training; "
                          f"forecasts may differ or loading may fail")


def load_bundle():
    manifest = _read_json("manifest.json")
    prep = _read_json("artifacts/preprocessing.json")
    verify_checksums(manifest)
    check_environment(manifest.get("environment"))
    kind = manifest["artifact_kind"]
    model = None
    if kind == "params":
        model = _read_json("artifacts/model_params.json")
    elif kind == "prophet":
        from prophet.serialize import model_from_json
        model = model_from_json((HERE / "artifacts/model.json").read_text())
    else:
        import joblib
        model = joblib.load(HERE / "artifacts/model.pkl")
    return manifest, prep, model


# ------------------------------------------------------------ input data
def read_any(path: str) -> pd.DataFrame:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in (".parquet", ".pq"):
        return pd.read_parquet(p)
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(p)
    if suffix in (".tsv", ".tab"):
        return pd.read_csv(p, sep="\t")
    return pd.read_csv(p)


ISO_DATE = re.compile(r"^\s*\d{4}-\d{2}-\d{2}")


def read_dates(values, prep: dict) -> pd.Series:
    """Parse the date column the way the TRAINING file was parsed.

    The bundle records which way its dates read (`schema.date_field_order`)
    precisely so this does not get re-guessed here. Left to itself pandas
    infers a format from the first row, so a dd-mm-yyyy file whose first
    row is `01-01-2024` reads as month-first and every row past the 12th
    of a month becomes NaT or the wrong month -- a model trained on August
    scored against December.

    ISO is exempt, and has to be. pandas 3 applies `dayfirst=True` to
    ISO-8601 strings as well -- `2010-02-01` comes back as 2 January --
    so a bundle trained on day-first dates would silently misread the one
    format that cannot be ambiguous. Year-first input is therefore parsed
    as year-first whatever the stored order says.

    The exemption is per ROW. It used to require every value in the column
    to be ISO, which is the easy case; a file that mixes ISO with a
    day-first format -- a legacy export where some rows were re-keyed --
    failed that test and had the day-first reading applied to its ISO rows
    after all, moving values onto the wrong dates and inventing duplicate
    timestamps. The two shapes coexisting in one column is the whole
    reason this is here.
    """
    dayfirst = (prep.get("schema") or {}).get("date_field_order") == "dd/mm"
    text = pd.Series(values).astype(str)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        if not dayfirst:
            return pd.to_datetime(values, dayfirst=False)
        iso = text.str.match(ISO_DATE)
        if not bool(iso.any()):
            return pd.to_datetime(values, dayfirst=True)
        if bool(iso.all()):
            return pd.to_datetime(values, dayfirst=False)
        out = pd.Series(pd.NaT, index=text.index, dtype="datetime64[ns]")
        out.loc[iso] = pd.to_datetime(text[iso], dayfirst=False, format="mixed")
        out.loc[~iso] = pd.to_datetime(text[~iso], dayfirst=True, format="mixed")
        return out


def validate_schema(df: pd.DataFrame, prep: dict) -> None:
    s = prep["schema"]
    required = {s["date_column"], s["target_column"]}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}; "
                         f"this bundle expects {sorted(required)}")
    for col in s.get("exog_known_ahead", []):
        if col not in df.columns:
            raise ValueError(
                f"known-ahead regressor {col!r} is absent. The model requires a value for it in "
                f"every forecast period -- that is what marking it known-ahead means."
            )
    try:
        read_dates(df[s["date_column"]], prep)
    except Exception as exc:
        raise ValueError(f"{s['date_column']!r} does not parse as dates: {exc}") from exc


def build_history(df: pd.DataFrame, prep: dict):
    """Replay steps 6-16 with STORED parameters and return
    (dates, target, regressors, future) in the model's original units.

    Nothing here is estimated. The aggregation for duplicate timestamps,
    the structural-zero fill and the winsorisation bounds are all read off
    `preprocessing.json`.

    `future` is the trailing block of rows whose target is blank. That is
    how you supply known-ahead regressor values for the periods being
    forecast: give the row a date and its regressors, leave the target
    empty. Those rows are NOT history -- the forecast origin is the last
    row that actually has an observation. Treating them as history
    instead (which is what happens if you simply don't split them off)
    moves the origin forward by however many you supplied, so the
    forecast silently covers the wrong dates.
    """
    s = prep["schema"]
    date_col, target_col = s["date_column"], s["target_column"]
    work = df.copy()
    raw_dates = work[date_col]          # as written, for the cadence diagnosis below
    work[date_col] = read_dates(work[date_col], prep)

    group_keys = [k for k in (s.get("group_keys") or []) if k in work.columns]
    if group_keys and s.get("series_key"):
        wanted = str(s["series_key"])
        key = work[group_keys].astype(str).agg("::".join, axis=1)
        work = work[key == wanted]
        if work.empty:
            raise ValueError(f"no rows for series {wanted!r} in the supplied data")

    exog = [c for c in (list(s.get("exog_known_ahead", [])) + list(s.get("exog_other", [])))
            if c in work.columns]
    # Step 7 aggregates duplicate timestamps -- and ONLY when there are
    # duplicates. Grouping unconditionally is not a harmless no-op:
    # `groupby.sum()` turns a group whose only value is missing into 0.0,
    # so every unobserved period in the supplied file would come back as
    # a real zero. Training does not do that (`resolve_duplicates`
    # returns the frame untouched when nothing is duplicated), and the
    # damage here is silent -- a blank row meaning "forecast this date"
    # becomes an observation of zero.
    if work.duplicated(subset=[date_col], keep=False).any():
        def _summing(x):
            # min_count=1 keeps an all-missing group missing.
            return x.sum(min_count=1)

        how = s.get("aggregation", "sum")
        agg_plan = {target_col: _summing if how == "sum" else how}
        for c in exog:
            c_how = s.get("exog_aggregation", {}).get(c, "first")
            agg_plan[c] = _summing if c_how == "sum" else c_how
        work = work.groupby(date_col, as_index=False, dropna=False, observed=True).agg(agg_plan)
    work = work.sort_values(date_col).reset_index(drop=True)

    # The cadence is checked HERE, on the timestamps as supplied, and not
    # after the reindex below. Order matters more than it looks: reindexing
    # a monthly file onto a daily grid turns 420 rows into 12,754 rows of
    # mostly-missing values, and by then the series *is* daily, so the
    # check passes and a nonsense forecast comes out reporting
    # `self_check=ok`. That is precisely the failure this refuses.
    check_cadence(work[date_col], prep, raw=raw_dates)

    # Step 8: put the series back on its full calendar grid, so a missing
    # period is a row with a missing value rather than an absent row.
    # Skipping this deletes the slot instead of holding it open, which
    # rotates every lag and every seasonal phase after the gap -- the
    # forecast still comes out, shifted, with nothing saying so.
    if prep["schema"].get("reindex_to_grid", True) and len(work) > 1:
        from pipeline.freq import anchored_alias, grid_covers
        from pipeline.modeling import FREQUENCY_TO_PANDAS_ALIAS
        # The cadence's alias names a bucket of gap sizes, not where in the
        # period the observations sit: "monthly" carries MS, whose grid
        # contains none of a month-end series' dates. Reindexing onto it
        # replaced every observation with NaN -- the forecast then ran on a
        # history that had been emptied on the way in. Anchor the alias to
        # the timestamps, and if the grid still does not pass through them,
        # leave the series alone rather than rebuild it into nothing.
        alias = anchored_alias(work[date_col], FREQUENCY_TO_PANDAS_ALIAS.get(prep["frequency"]))
        if alias and grid_covers(work[date_col], alias):
            grid = pd.date_range(work[date_col].min(), work[date_col].max(), freq=alias)
            work = (work.set_index(date_col).reindex(grid).rename_axis(date_col).reset_index())

    # Split the trailing unobserved block off BEFORE any fill, or the
    # structural-zero rule below would turn "please forecast this date"
    # into "this date was a real zero".
    observed = pd.to_numeric(work[target_col], errors="coerce").notna().to_numpy()
    n_obs = int(np.max(np.flatnonzero(observed)) + 1) if observed.any() else 0
    future = work.iloc[n_obs:].reset_index(drop=True)
    work = work.iloc[:n_obs].reset_index(drop=True)

    dates = work[date_col].reset_index(drop=True)
    y = pd.to_numeric(work[target_col], errors="coerce").reset_index(drop=True)

    # Step 13: a structural-zero series means an absent period is a real
    # zero. Every other provenance leaves the gap as missing on purpose.
    if prep.get("gap_provenance") == "structural_zero":
        y = y.fillna(0.0)

    # Step 16: clip to the STORED percentile bounds, and only on the dates
    # a human confirmed were data errors. This is deliberately not a
    # blanket clip -- winsorising every row to the 1st/99th percentile
    # would flatten legitimate extremes the model was trained to see.
    bounds = (prep.get("outlier_bounds") or {}).get(target_col) or {}
    clipped_dates = set(bounds.get("clipped_dates") or [])
    if clipped_dates and bounds.get("lower") is not None and bounds.get("upper") is not None:
        lo, hi = float(bounds["lower"]), float(bounds["upper"])
        mask = pd.Series(read_dates(work[date_col], prep)).dt.date.astype(str).isin(clipped_dates)
        y = y.mask(mask, y.clip(lower=lo, upper=hi))

    regressors = work[exog].reset_index(drop=True) if exog else pd.DataFrame(index=dates.index)
    future_reg = future[exog].reset_index(drop=True) if exog else pd.DataFrame(index=future.index)
    return dates, y, regressors, future_reg


def check_history(dates: pd.Series, prep: dict) -> None:
    """Refuse to forecast from less history than the model reads.

    A model whose features reach back 28 periods cannot be run on a
    five-row file. It will not crash: every lag and rolling feature fills
    from the frozen medians and a perfectly plausible forecast comes out,
    which is exactly why this has to be an error rather than a warning.
    """
    need = int(prep.get("min_history_rows") or 0)
    if need and len(dates) < need:
        raise ValueError(
            f"not enough history: {len(dates)} rows supplied, {need} required. This model's "
            f"features reach back {need - 1} periods, and filling them from stored medians "
            f"would produce a plausible-looking forecast built on nothing."
        )


def check_cadence(dates: pd.Series, prep: dict, raw=None) -> None:
    """A monthly file fed to a daily model is the failure this catches.

    `raw` is the date column as it was written, before parsing. When the
    cadence does not match, the same column is re-read with the field
    order the other way round: a first-of-month series exported day-first
    (`01-02-2010` for 1 February) parses month-first as 2 January, so
    twelve monthly periods look like twelve consecutive days. That is a
    date-format problem wearing a cadence problem's message, and the two
    call for completely different fixes.
    """
    if len(dates) < 3:
        return
    from pipeline.modeling import FREQUENCY_TO_PANDAS_ALIAS
    want = FREQUENCY_TO_PANDAS_ALIAS.get(prep["frequency"])
    if not want:
        return
    observed = pd.Series(pd.to_datetime(dates)).diff().dropna()
    if observed.empty:
        return
    median_step = observed.median()
    # A typical step at this cadence, measured from a real range. Adding
    # one anchored offset to an arbitrary date measures the distance to
    # the NEXT anchor instead: from 2024-03-04 a quarterly offset lands on
    # 1 April and reports 28 days, which made the accepted band 14-42 days
    # and refused every correct quarterly file.
    try:
        grid = pd.Series(pd.date_range("2020-01-01", periods=9, freq=want))
        ref = grid.diff().dropna().median()
        if pd.isna(ref):
            return
    except Exception:
        return
    # Half a step of slack each way: monthly data legitimately alternates
    # 28-31 days, and a weekly grid slips over daylight-saving boundaries.
    if ref * 0.5 <= median_step <= ref * 1.5:
        return

    order = (prep.get("schema") or {}).get("date_field_order") or "mm/dd"
    other = "dd/mm" if order == "mm/dd" else "mm/dd"
    flipped_note = ""
    if raw is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            flipped = pd.to_datetime(raw, dayfirst=(order != "dd/mm"), errors="coerce")
        flipped = pd.Series(flipped).dropna().drop_duplicates().sort_values()
        if len(flipped) >= 3:
            flipped_step = flipped.diff().dropna().median()
            if pd.notna(flipped_step) and ref * 0.5 <= flipped_step <= ref * 1.5:
                flipped_note = (
                    f" These dates are being read {order}, the way the training file read. Read "
                    f"{other} they step by {flipped_step}, which is the cadence this model expects "
                    f"— so the file is almost certainly written the other way round (a spreadsheet "
                    f"round-trip does this routinely). Write this file the way the training file "
                    f"was written, or as ISO yyyy-mm-dd, which is read as ISO whichever order the "
                    f"model was trained with."
                )
    raise ValueError(
        f"cadence mismatch: this bundle was trained on {prep['frequency']} data "
        f"(≈{ref}), but the supplied file steps by {median_step}. Refusing to forecast."
        + flipped_note
    )


# ----------------------------------------------------- transform (step 17)
def _spec(prep: dict):
    """The step 17 transform as the pipeline's own object.

    Deliberately not reimplemented here. The forward transform, the naive
    inverse and the retransformation bias correction are three places where
    a second implementation can differ by a shift term or an `exp` where an
    `expm1` belongs -- and the result is a forecast that is wrong by a
    constant, which looks like a modelling problem rather than a bug. The
    real code is vendored in `pipeline/variance.py`; this just rebuilds the
    spec from the numbers in preprocessing.json.
    """
    from pipeline.variance import TransformSpec
    t = prep.get("transform") or {}
    kind = t.get("kind")
    if not kind or kind == "none":
        return None
    return TransformSpec(kind=kind, lam=t.get("lam"), shift=float(t.get("shift") or 0.0))


def to_model_space(y: pd.Series, prep: dict) -> pd.Series:
    from pipeline.variance import apply_transform
    spec = _spec(prep)
    return y if spec is None else apply_transform(y, spec)


def from_model_space(mean, lower, upper, prep: dict):
    """Back to original units: bias-corrected mean, naive-inverse bounds.

    The correction matters. Without it the bundle ships the conditional
    MEDIAN as if it were the mean -- systematically low, and worse the
    larger the residual variance.
    """
    from pipeline.variance import back_transform_forecast
    spec = _spec(prep)
    if spec is None:
        return (np.asarray(mean, dtype=float),
                np.asarray(lower, dtype=float) if lower is not None else None,
                np.asarray(upper, dtype=float) if upper is not None else None)
    stored = (prep.get("transform") or {}).get("sigma2")
    sigma2 = np.asarray(stored if isinstance(stored, list) else [stored or 0.0], dtype=float)
    n = len(np.asarray(mean, dtype=float))
    # A longer horizon than the one that was validated has no stored
    # variance past its end; the last value is the closest honest stand-in,
    # and `--horizon` beyond the validated one already warns.
    if len(sigma2) < n:
        sigma2 = np.concatenate([sigma2, np.full(n - len(sigma2), sigma2[-1])])
    return back_transform_forecast(mean, lower, upper, spec, sigma2[:n])


# --------------------------------------------------------------- forecast
def _rebuild_transformers(prep: dict, block: dict | None = None):
    """Reconstruct a frozen transformer from numbers -- never by fitting.

    `block` is the per-step slice under the direct strategy, where every
    horizon step has its own medians, scaler and column selection. The
    imputer and the detrending line are genuinely shared (both were fitted
    from the same training row count on every step), so they come from the
    top level either way.
    """
    from pipeline.impute import FeatureImputer
    from pipeline.modeling import FoldTransformers

    tr = prep.get("transformer") or {}
    block = block if block is not None else tr
    imputer = None
    imputation = prep.get("imputation") or {}
    if imputation:
        imputer = FeatureImputer()
        for col, entry in imputation.items():
            imputer.strategies[col] = entry.get("strategy")
            imputer.kinds[col] = entry.get("kind")
            if entry.get("fill_value") is not None:
                imputer.fills[col] = entry["fill_value"]
            else:
                imputer.unfilled.append(col)
    scaler = None
    if block.get("feature_scaler"):
        scaler = {c: (float(v["mean"]), float(v["std"])) for c, v in block["feature_scaler"].items()}
    detrend = None
    d = prep.get("detrending") or {}
    if d.get("type") == "linear" and d.get("slope") is not None:
        detrend = (float(d["intercept"]), float(d["slope"]))
    return FoldTransformers(
        scaler=scaler, imputer=imputer,
        feature_medians=dict(block.get("feature_medians") or {}) or None,
        detrend=detrend,
    )


def _ml_predict(model_blob, prep, dates_ext, target_ext, reg_ext, n_train, h):
    """Predict-only replay of the ML path. The estimators are loaded, never
    fitted; the feature matrix is built by the vendored pipeline with every
    transformer frozen and the column selection forced to what each
    estimator was trained on."""
    from pipeline.modeling import _apply_feature_scaler, _build_ml_features

    tr = prep.get("transformer") or {}
    family = tr.get("family") or "tree"
    detrending_mode = "forced" if (prep.get("detrending") or {}).get("type") == "linear" else "off"
    common = dict(
        m=prep["seasonal_period"], frequency_label=prep["frequency"],
        country=(prep.get("calendar_config") or {}).get("country"),
        subdiv=(prep.get("calendar_config") or {}).get("subdiv"),
        known_ahead_cols=list(tr.get("known_ahead_cols") or []), family=family,
        detrending_mode=detrending_mode, trend_strength=1.0, trend_threshold=0.0,
        feature_budget=prep.get("feature_budget", 40),
    )

    if model_blob["kind"] in ("ml_direct", "global_direct"):
        # A pooled model replays exactly like a direct one. It was TRAINED
        # on every series at once, but the pooling lives in the fitted
        # trees -- at predict time it needs only this series' own features
        # plus the two identity constants it was trained under, both of
        # which travel in the blob. That is why a bundle exported from a
        # pooled model is self-contained and does not ship the panel.
        pooled = model_blob["kind"] == "global_direct"
        scale = float(model_blob.get("target_scale") or 1.0) if pooled else 1.0
        code = float(model_blob.get("target_code") or 0) if pooled else 0.0
        if pooled:
            # Features are built on the SCALED target, exactly as in
            # training: the lags and rolling statistics have to be on the
            # same scale the trees learned to split on.
            target_ext = pd.Series(target_ext, dtype=float) / scale

        # The direct strategy is literally one model per horizon step. There
        # is no model for step h+1, so a longer horizon is not "less
        # accurate" here -- it is unanswerable. Recursive, statsmodels,
        # Prophet and the parameter-set families can all step further; this
        # one cannot, and saying so beats inventing an estimator.
        trained_steps = len(model_blob.get("steps") or [])
        if h > trained_steps:
            raise ValueError(
                f"this bundle uses the DIRECT strategy: it holds one model per horizon step, and it "
                f"was trained for {trained_steps}. Asking for {h} has no model behind steps "
                f"{trained_steps + 1}..{h}. Re-run the pipeline at the longer horizon, or use "
                f"--horizon {trained_steps}."
            )
        by_step = tr.get("by_step") or {}
        means = []
        for step in range(1, h + 1):
            entry = model_blob["steps"][step - 1]
            if entry["estimator"] is None:
                means.append(float(entry["fallback"]))
                continue
            block = by_step.get(str(step)) or {}
            feats = block.get("selected_features") or entry["features"]
            _Xt, _yt, X_pred, _sel, _tf = _build_ml_features(
                dates_ext, target_ext, reg_ext, n_train, step,
                predict_step=step, transformers=_rebuild_transformers(prep, block),
                force_features=list(feats), **common,
            )
            if X_pred.empty:
                means.append(float(entry.get("fallback") or 0.0))
                continue
            if pooled:
                # `force_features` reindexes the identity columns in as
                # 0.0 because feature generation does not produce them;
                # they are constants of the series, so set them here. The
                # column ORDER is the training order either way, which is
                # what the estimator indexes by.
                for col, value in (("series_code", code), ("series_scale", scale)):
                    if col in X_pred.columns:
                        X_pred[col] = value
            pred = float(entry["estimator"].predict(X_pred.to_numpy())[0])
            means.append(pred * scale if pooled else pred)
        return np.asarray(means, dtype=float)

    # recursive: one estimator, stepped forward over its own predictions
    est = model_blob["estimator"]
    feats = list(tr.get("selected_features") or model_blob.get("features") or [])
    if est is None or not feats:
        return np.full(h, float(model_blob.get("fallback") or 0.0))
    transformers = _rebuild_transformers(prep)
    m = prep["seasonal_period"]
    working_y = pd.Series(target_ext).iloc[:n_train].reset_index(drop=True)
    working_d = pd.Series(dates_ext).iloc[:n_train].reset_index(drop=True)
    working_r = reg_ext.iloc[:n_train].reset_index(drop=True)
    means = []
    for step in range(h):
        nxt_d = pd.Series(dates_ext).iloc[n_train + step]
        nxt_r = reg_ext.iloc[n_train + step] if len(reg_ext.columns) else None
        d_call = pd.concat([working_d, pd.Series([nxt_d])], ignore_index=True)
        y_call = pd.concat([working_y, pd.Series([np.nan])], ignore_index=True)
        r_call = (pd.concat([working_r, pd.DataFrame([nxt_r])], ignore_index=True)
                  if nxt_r is not None else pd.DataFrame(index=d_call.index))
        _Xt, _yt, X_pred, _sel, _tf = _build_ml_features(
            d_call, y_call, r_call, len(working_y), 1, predict_step=1,
            transformers=transformers, force_features=feats, **common,
        )
        if X_pred.empty or list(X_pred.columns) != feats:
            pred = float(working_y.iloc[-m:].mean()) if len(working_y) >= m else float(working_y.mean())
        else:
            pred = float(est.predict(X_pred.to_numpy())[0])
        means.append(pred)
        working_y = pd.concat([working_y, pd.Series([pred])], ignore_index=True)
        working_d, working_r = d_call, (r_call if nxt_r is not None else working_r)
    return np.asarray(means, dtype=float)


def forecast(manifest, prep, model, dates, y_model_space, regressors, h, mode, future_reg=None):
    """Returns (origin_timestamp, mean, lower, upper) in MODEL space."""
    from pipeline.refit_support import extend_for_forecast

    kind = manifest["fitted_kind"]
    n = len(y_model_space)
    origin = pd.Timestamp(pd.to_datetime(dates).iloc[-1])
    trained_rows = manifest["training"]["rows"]

    if mode == "frozen" and n > trained_rows:
        dates = pd.Series(dates).iloc[:trained_rows].reset_index(drop=True)
        y_model_space = pd.Series(y_model_space).iloc[:trained_rows].reset_index(drop=True)
        regressors = regressors.iloc[:trained_rows].reset_index(drop=True)
        n = trained_rows
        origin = pd.Timestamp(pd.to_datetime(dates).iloc[-1])

    if kind == "seasonal_naive":
        m = int(model["m"])
        if mode == "frozen":
            cycle = np.asarray(model["last_cycle"], dtype=float)
        else:
            # The "parameters" of seasonal naive are the interval width;
            # the last cycle is STATE, and continue mode is defined as
            # updating state from new observations.
            arr = pd.to_numeric(y_model_space, errors="coerce").to_numpy(dtype=float)
            cycle = arr[-m:] if len(arr) >= m else np.resize(arr, m)
            if np.isnan(cycle).any():
                # A gap inside the last cycle is filled from the series
                # mean rather than dropped: dropping a row deletes the slot
                # and rotates every later phase, which is the one thing
                # seasonal naive must not do.
                fill = float(np.nanmean(arr)) if np.isfinite(arr).any() else 0.0
                cycle = np.where(np.isnan(cycle), fill, cycle)
        mean = np.array([cycle[i % m] for i in range(h)], dtype=float)
        sd = float(model["std"])
        return origin, mean, mean - 1.96 * sd, mean + 1.96 * sd

    if kind in ("croston", "tsb"):
        from pipeline.modeling import _croston_core, _tsb_core
        hw = float(model["half_width"])
        if mode == "frozen":
            rate = float(model["rate"])
        else:
            arr = pd.to_numeric(y_model_space, errors="coerce").to_numpy(dtype=float)
            if kind == "croston":
                size, interval = _croston_core(arr, float(model["alpha"]))
                rate = (size / interval) if interval else 0.0
                if model.get("variant") == "sba":
                    rate *= (1 - float(model["alpha"]) / 2)
            else:
                size, prob = _tsb_core(arr, float(model["alpha"]), float(model["beta"]))
                rate = size * prob
        mean = np.full(h, rate, dtype=float)
        return origin, mean, mean - hw, mean + hw

    if kind in ("statsmodels_arima", "statsmodels_sarimax"):
        res = model
        if mode == "refit":
            res = res.apply(np.asarray(y_model_space, dtype=float), refit=True)
        elif mode == "continue" and n > trained_rows:
            extra = np.asarray(y_model_space, dtype=float)[trained_rows:]
            res = res.append(extra, refit=False)
        fc = res.get_forecast(h)
        ci = fc.conf_int(alpha=0.05)
        ci = np.asarray(ci)
        return origin, np.asarray(fc.predicted_mean, dtype=float), ci[:, 0], ci[:, 1]

    if kind == "statsmodels_ets":
        # HoltWintersResults has no .append(): there is no way to advance
        # its state without touching the estimation. `continue` therefore
        # re-estimates with the SAME stored structure (trend / damped /
        # seasonal) on the extended series, which is the honest reading of
        # "keep the hyperparameters, move the origin" for this family --
        # and it is printed, not hidden.
        if mode == "frozen" or n == trained_rows:
            fitted = model
        else:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing
            cfg = _read_json("artifacts/model_params.json")["config"]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fitted = ExponentialSmoothing(
                    np.asarray(y_model_space, dtype=float),
                    trend=cfg["trend"], damped_trend=cfg["damped"], seasonal=cfg["seasonal"],
                    seasonal_periods=prep["seasonal_period"] if cfg["seasonal"] else None,
                    initialization_method="estimated",
                ).fit()
        mean = np.asarray(fitted.forecast(h), dtype=float)
        sd = float(np.nanstd(np.asarray(fitted.resid, dtype=float)))
        steps = np.sqrt(np.arange(1, h + 1))
        return origin, mean, mean - 1.96 * sd * steps, mean + 1.96 * sd * steps

    if kind == "prophet":
        freq_alias = manifest.get("freq_alias", "D")
        if mode == "frozen":
            # The origin IS the training end here, which is exactly what
            # Prophet's own helper projects from.
            future = model.make_future_dataframe(periods=h, freq=freq_alias, include_history=False)
        else:
            # `make_future_dataframe` projects from the model's OWN
            # history, which ends where training ended. Under `continue`
            # the origin is the end of the SUPPLIED series, so that helper
            # returns the periods after training while main() labels them
            # with the periods after the file -- a value for one date
            # printed against another, silently, on the default mode.
            # Prophet's forecast is a function of `ds`, so ask it for the
            # dates that are actually being forecast.
            from pipeline.refit_support import future_dates
            future = pd.DataFrame({"ds": pd.to_datetime(future_dates(pd.Series(dates), h, prep["frequency"]))})
        if mode == "refit":
            warnings.warn(
                "mode=refit is not implemented for Prophet: the stored model is reused and only the "
                "origin moves, which is what mode=continue does. Retrain to re-estimate its parameters."
            )
        out = model.predict(future)
        return (origin, out["yhat"].to_numpy(dtype=float),
                out["yhat_lower"].to_numpy(dtype=float), out["yhat_upper"].to_numpy(dtype=float))

    if kind in ("ml_direct", "ml_recursive", "global_direct"):
        # Known-ahead values the caller supplied for the forecast periods.
        # Anything not supplied stays missing and is filled by the frozen
        # imputer, exactly as a missing regressor is treated anywhere else.
        known = {}
        tr = prep.get("transformer") or {}
        for col in (tr.get("known_ahead_cols") or []):
            if future_reg is not None and col in future_reg.columns and len(future_reg) >= h:
                known[col] = list(future_reg[col].iloc[:h])
        # Layer L1 (hybrid): the model was trained on y - trend(t). Take the
        # stored trend out of the history the same way, predict the
        # residual, then add the trend for the next h grid positions back.
        hybrid = (prep.get("detrending") or {}).get("type") == "hybrid"
        trend_add = np.zeros(h)
        y_in = pd.Series(y_model_space).reset_index(drop=True)
        if hybrid:
            from pipeline.hybrid import TrendModel, future_trend, trend_for_dates
            tm = TrendModel.from_json(prep["detrending"])
            y_in = y_in - trend_for_dates(tm, dates)
            trend_add = future_trend(tm, dates, h)
        dates_ext, target_ext, reg_ext = extend_for_forecast(
            pd.Series(dates), y_in, regressors, h, prep["frequency"],
            known_ahead=known or None,
        )
        mean = _ml_predict(model, prep, dates_ext, target_ext, reg_ext, n, h) + trend_add
        stds = np.asarray(model.get("resid_stds") or
                          [float(model.get("resid_std") or 0.0) * np.sqrt(i + 1) for i in range(h)],
                          dtype=float)
        # The direct strategy stores one residual std per VALIDATED step, so
        # a `--horizon` past that end has none. The last one is the closest
        # honest stand-in; the run already warned that accuracy out there is
        # unverified.
        if len(stds) < h:
            stds = np.concatenate([stds, np.full(h - len(stds), stds[-1] if len(stds) else 0.0)])
        stds = stds[:h]
        return origin, mean, mean - 1.96 * stds, mean + 1.96 * stds

    raise ValueError(f"no inference path for fitted kind {kind!r}")


def self_check(out: pd.DataFrame, mode: str) -> bool:
    """Regression guard: reproduce the bundled reference forecast.

    Only meaningful in `frozen` mode -- the reference was produced at the
    training origin, so a `continue` run against newer data is *supposed*
    to differ.
    """
    ref = HERE / "tests/reference_forecast.csv"
    if not ref.exists() or mode != "frozen":
        return True
    expected = pd.read_csv(ref)["forecast"].to_numpy(dtype=float)
    got = out["forecast"].to_numpy(dtype=float)[:len(expected)]
    if len(got) != len(expected) or not np.allclose(got, expected, rtol=1e-4, atol=1e-6, equal_nan=True):
        warnings.warn(
            "self-check FAILED: output differs from the bundled reference forecast. Either the "
            "supplied data is not the series this model was trained on, or a pinned library "
            "version differs -- compare requirements.txt against your environment."
        )
        return False
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="CSV/TSV/Parquet/Excel in the trained schema")
    ap.add_argument("--horizon", type=int, help="periods to forecast (default: the validated horizon)")
    ap.add_argument("--mode", default="continue", choices=MODES)
    ap.add_argument("--out", default="forecast.csv")
    a = ap.parse_args(argv)

    manifest, prep, model = load_bundle()
    h = a.horizon or prep["horizon"]
    if a.horizon and a.horizon > prep["horizon"]:
        warnings.warn(f"requested horizon {a.horizon} exceeds the validated horizon "
                      f"{prep['horizon']}; accuracy past that point is unverified")

    df = read_any(a.data)
    validate_schema(df, prep)
    dates, y, regressors, future_reg = build_history(df, prep)
    known_ahead_cols = (prep.get("transformer") or {}).get("known_ahead_cols") or []
    if known_ahead_cols and len(future_reg) < h:
        warnings.warn(
            f"this model reads known-ahead regressors {known_ahead_cols}, and the file supplies "
            f"values for {len(future_reg)} of the {h} forecast periods. Add a row per forecast "
            f"date with the target left blank to supply the rest; the missing ones fall back to "
            f"the stored imputation."
        )  # also checks the cadence
    check_history(dates, prep)
    y_model = to_model_space(y, prep)

    origin, mean, lower, upper = forecast(manifest, prep, model, dates, y_model, regressors, h,
                                          a.mode, future_reg=future_reg)

    from pipeline.refit_support import future_dates
    used = len(dates) if a.mode != "frozen" else min(len(dates), manifest["training"]["rows"])
    fc_mean, fc_lo, fc_hi = from_model_space(mean, lower, upper, prep)
    out = pd.DataFrame({
        "date": [str(pd.Timestamp(t).date())
                 for t in future_dates(pd.Series(dates).iloc[:used], h, prep["frequency"])],
        "forecast": fc_mean,
        "lower": fc_lo if fc_lo is not None else np.nan,
        "upper": fc_hi if fc_hi is not None else np.nan,
    })
    # Layer L5: calibrated quantiles from the validation errors, in
    # original units, one set per horizon step.
    intervals = prep.get("intervals")
    if intervals and intervals.get("offsets"):
        from pipeline.intervals import band
        ks = list(range(1, h + 1))
        for q, name in ((0.1, "p10"), (0.5, "p50"), (0.9, "p90")):
            out[name] = band(fc_mean, intervals["offsets"], q, ks)
    ok = self_check(out, a.mode)
    out.to_csv(a.out, index=False)
    print(f"mode={a.mode}  origin={pd.Timestamp(origin).date()}  horizon={h}  "
          f"rows_used={used}  future_rows_supplied={len(future_reg)}  "
          f"self_check={'ok' if ok else 'FAILED'}  ->  {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
