"""Step 34 -- refit the selected configurations on full history.

The model the user deploys is the one trained on *everything*: train,
validation and the test window together. Holding the test window out was
only ever a way to buy an honest score, and once that score is taken,
throwing the data away is pure loss.

Two consequences run through this whole module.

1. **The deployed model is never scored.** There is nothing left to score
   it on. Its quality is inferred from the step 32 test figure of a model
   trained the same way on slightly less data -- which is exactly why the
   promotion gate insists on a real margin rather than trusting VAL.

2. **Nothing is re-searched.** The hyperparameters come verbatim from the
   row the user checked at step 33. Re-running the search on more data
   can land on different orders than were validated, and then the number
   on the screen no longer describes the object in the bundle.

Everything fitted here is a *new* object built on full history -- the
fold transformers are gone by now, and reusing one would mean deploying a
transform fitted on a prefix of the data the model was trained on.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .freq import ANCHOR_SHARE
from .modeling import FREQUENCY_TO_PANDAS_ALIAS

# How far past the end of history the frame is extended so the fitters
# have somewhere to put the forecast rows. Exactly the horizon: a model
# asked for more periods than were validated is a different question.
__all__ = [
    "RefitResult", "future_dates", "extend_for_forecast", "refit_one",
    "preprocessing_document", "CONFIG_NAMES",
]

CONFIG_NAMES = ("base", "tuned")


# A weekday must be absent across at least this many days of history before
# its absence is read as the shape of the calendar rather than as a gap. Four
# weeks gives every weekday four chances to appear.
BUSINESS_PATTERN_MIN_DAYS = 28


def _business_days(ds: pd.Series, frequency_label: str) -> set[int] | None:
    """The weekdays a daily series actually uses, when it uses only some.

    A business-calendar file — Monday to Friday, no weekends — buckets as
    daily, because its median gap is one day. Stepping a plain day from its
    last row puts the forecast on a Saturday and a Sunday: dates the series
    has never contained, that the model was never fitted on, and that a
    weekly roll-up then counts as a seven-day week when the data only ever
    holds five.

    Returns None when the series uses every weekday, when it is too short
    for an absence to mean anything, or when the cadence is not daily —
    and then the ordinary day step applies.
    """
    if frequency_label != "daily" or len(ds) < 2:
        return None
    try:
        present = {int(d) for d in ds.dt.dayofweek.unique()}
        span = (ds.iloc[-1] - ds.iloc[0]).days
    except Exception:  # noqa: BLE001 - a pattern is an improvement, not a requirement
        return None
    if not present or len(present) >= 7 or span < BUSINESS_PATTERN_MIN_DAYS:
        return None
    return present


def future_dates(dates: pd.Series, h: int, frequency_label: str) -> pd.Series:
    """The `h` timestamps that follow the end of history, on this series'
    own grid.

    Stepped from the LAST observed timestamp with a calendar offset, not
    generated from a cadence alias. The alias route put a month-end series
    (…2024-11-30, 2024-12-31) onto month starts — 2025-01-01, 2025-02-01 —
    because "monthly" carries the alias MS, and MS is a label for a bucket
    of gap sizes rather than a statement about where in the month the
    observations sit. Offsetting the last date keeps whatever anchoring
    the series has: the 15th stays the 15th, and a Friday weekly series
    stays on Fridays.

    Every step is measured from that same last date rather than from the
    previous generated one, so a series cannot drift off its anchor as it
    goes.

    A series that sits on period ENDS gets an end-anchored offset rather
    than a plain one, because a plain month offset does not preserve
    month end: 2024-11-30 + DateOffset(months=1) is 2024-12-30, a day
    short, and the same for every 30-day month end (April, June,
    September, November). It only looked right when the last observation
    happened to be a 31st, where pandas' clamping put February and the
    30-day months back on their last day by coincidence. MonthEnd /
    QuarterEnd / YearEnd roll to the end of the target period by
    definition, so they hold the anchor from whichever month the file
    happens to stop in.

    A daily series that uses only some weekdays steps along its own
    calendar instead, so a Friday is followed by the next Monday rather
    than by a Saturday the series has never contained. See
    `_business_days`.

    Falls back to the median observed spacing when the cadence is not one
    of the known calendar units — an irregular business calendar, say.
    Falling back rather than failing matters because this is the last step
    before the user gets a forecast, and refusing to name the next date
    would make an otherwise complete run unusable.
    """
    ds = pd.to_datetime(pd.Series(dates).reset_index(drop=True))
    if not len(ds):
        raise ValueError("cannot project future dates from an empty series")
    last = ds.iloc[-1]

    business = _business_days(ds, frequency_label)
    if business is not None:
        out = []
        t = last
        for _ in range(h):
            t = t + pd.Timedelta(days=1)
            for _ in range(7):
                if int(t.dayofweek) in business:
                    break
                t = t + pd.Timedelta(days=1)
            out.append(t)
        return pd.Series(pd.to_datetime(out))

    steps = {
        "hourly": lambda k: pd.DateOffset(hours=k),
        "daily": lambda k: pd.DateOffset(days=k),
        "weekly": lambda k: pd.DateOffset(weeks=k),
        "monthly": lambda k: pd.DateOffset(months=k),
        "quarterly": lambda k: pd.DateOffset(months=3 * k),
        "yearly": lambda k: pd.DateOffset(years=k),
    }
    end_steps = {
        "monthly": ("is_month_end", pd.offsets.MonthEnd),
        "quarterly": ("is_quarter_end", pd.offsets.QuarterEnd),
        "yearly": ("is_year_end", pd.offsets.YearEnd),
    }
    anchored = end_steps.get(frequency_label)
    if anchored is not None:
        flag, offset = anchored
        try:
            if float(getattr(ds.dt, flag).mean()) >= ANCHOR_SHARE:
                steps[frequency_label] = lambda k, _o=offset: _o(k)
        except Exception:  # noqa: BLE001 - anchoring is an improvement, not a requirement
            pass
    step = steps.get(frequency_label)
    if step is not None:
        try:
            out = [last + step(k) for k in range(1, h + 1)]
            if all(t > last for t in out):
                return pd.Series(pd.to_datetime(out))
        except Exception:  # noqa: BLE001 - fall through to the spacing route
            pass

    diffs = ds.diff().dropna()
    if diffs.empty:
        raise ValueError("cannot project future dates from a single timestamp")
    spacing = diffs.median()
    return pd.Series([last + spacing * (k + 1) for k in range(h)])

def extend_for_forecast(
    dates: pd.Series, target: pd.Series, regressors_df: pd.DataFrame, h: int,
    frequency_label: str, known_ahead: dict[str, list] | None = None,
) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Append `h` future rows so the ML fitters have prediction rows to
    build features on.

    The target is NaN there -- it is precisely what is being predicted, and
    `_build_ml_features` never reads it for the prediction row. Regressors
    are NaN too unless a known-ahead value was supplied: a promo flag for
    next week genuinely is known, and the whole point of marking a column
    known-ahead is that the user can provide it. The fold imputer (fitted
    on history) fills whatever is left, which is the same treatment any
    other missing regressor value gets.
    """
    fut = future_dates(dates, h, frequency_label)
    dates_ext = pd.concat([pd.to_datetime(pd.Series(dates)), fut], ignore_index=True)
    target_ext = pd.concat([pd.Series(target).reset_index(drop=True),
                            pd.Series([np.nan] * h)], ignore_index=True)
    if len(regressors_df.columns):
        future_block = pd.DataFrame({c: [np.nan] * h for c in regressors_df.columns})
        for col, values in (known_ahead or {}).items():
            if col in future_block.columns and len(values) == h:
                future_block[col] = list(values)
        reg_ext = pd.concat([regressors_df.reset_index(drop=True), future_block], ignore_index=True)
    else:
        reg_ext = pd.DataFrame(index=dates_ext.index)
    return dates_ext, target_ext, reg_ext


@dataclass
class RefitResult:
    """One checked configuration, retrained on everything."""
    model: str
    variant: str
    config_name: str           # "base" or "tuned"
    params: dict = field(default_factory=dict)
    n_rows: int = 0
    history_start: str | None = None
    history_end: str | None = None
    origin_date: str | None = None
    forecast_dates: list[str] = field(default_factory=list)
    mean: list[float] = field(default_factory=list)
    lower: list[float] = field(default_factory=list)
    upper: list[float] = field(default_factory=list)
    label: str | None = None
    info: dict = field(default_factory=dict)
    # Not JSON-serialisable: estimators, transformers. Held in the session
    # for step 35 and never sent to the browser.
    fitted: dict | None = None
    error: str | None = None
    # The step 32 figures for this exact row, carried forward so the
    # bundle's manifest can state what the deployed configuration scored
    # when it was last measurable.
    test_metrics: dict | None = None
    val_mase: float | None = None
    forced_override: bool = False
    recommended: bool = False

    def to_json(self) -> dict:
        return {
            "model": self.model, "variant": self.variant, "config": self.config_name,
            "key": f"{self.model}::{self.variant}::{self.config_name}",
            "params": self.params, "n_rows": self.n_rows,
            "history_start": self.history_start, "history_end": self.history_end,
            "origin_date": self.origin_date,
            "forecast": [
                {"date": d, "mean": _num(m), "lower": _num(lo), "upper": _num(hi)}
                for d, m, lo, hi in zip(self.forecast_dates, self.mean, self.lower, self.upper)
            ],
            "label": self.label, "info": _json_safe(self.info),
            "error": self.error, "test_metrics": self.test_metrics,
            "val_mase": _num(self.val_mase), "forced_override": self.forced_override,
            "recommended": self.recommended,
        }


def _num(v):
    if v is None:
        return None
    f = float(v)
    return None if not np.isfinite(f) else round(f, 6)


def _json_safe(obj):
    """`info` carries tuples (ARIMA orders) and numpy scalars; both break
    `jsonify` or come back as something the frontend can't read."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return _num(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def refit_one(
    fit_fn, model: str, variant: str, config_name: str, params: dict | None,
    dates: pd.Series, target: pd.Series, regressors_df: pd.DataFrame,
    h: int, frequency_label: str, known_ahead_future: dict[str, list] | None = None,
) -> RefitResult:
    """Retrain one configuration on every row it is given and forecast the
    `h` periods that follow.

    `fit_fn(train_target, train_dates, all_dates, all_target, all_regressors,
    train_row_count, h, params)` is the app's own `_fit_one_model` with the
    fold-invariant arguments already bound, so a refit goes through exactly
    the same transform wrapper, imputation and feature path a fold fit does
    -- there is no second, parallel fitting route that could drift from it.
    """
    result = RefitResult(model=model, variant=variant, config_name=config_name, params=params or {})
    ds = pd.to_datetime(pd.Series(dates).reset_index(drop=True))
    ys = pd.Series(target).reset_index(drop=True)
    n = len(ys)
    result.n_rows = n
    result.history_start = str(ds.iloc[0].date()) if n else None
    result.history_end = str(ds.iloc[-1].date()) if n else None
    result.origin_date = result.history_end

    try:
        dates_ext, target_ext, reg_ext = extend_for_forecast(
            ds, ys, regressors_df, h, frequency_label, known_ahead_future
        )
        fc = fit_fn(model, variant, ys, ds, dates_ext, target_ext, reg_ext, n, h, params)
    except Exception as exc:  # noqa: BLE001 - one model failing must not sink the others
        result.error = str(exc)
        return result

    mean = np.asarray(fc.mean, dtype=float)[:h]
    lower = np.asarray(fc.lower, dtype=float)[:h] if fc.lower is not None else np.full(h, np.nan)
    upper = np.asarray(fc.upper, dtype=float)[:h] if fc.upper is not None else np.full(h, np.nan)
    fut = future_dates(ds, h, frequency_label)
    result.forecast_dates = [str(pd.Timestamp(t).date()) for t in fut]
    result.mean = [_num(v) for v in mean]
    result.lower = [_num(v) for v in lower]
    result.upper = [_num(v) for v in upper]
    result.info = dict(fc.info or {})
    result.label = (fc.info or {}).get("label")
    result.fitted = fc.fitted
    return result


def preprocessing_document(
    *, schema: dict, frequency: str, seasonal_period: int, horizon: int,
    gap_provenance: str, imputation: dict, outlier_bounds: dict, transform: dict,
    detrending: dict | None, intermittency_label: str | None, seasonality_mode: str | None,
    forecast_strategy: str, feature_budget: int, transformer: dict, calendar: dict,
) -> dict:
    """Step 35.3's `preprocessing.json` -- every fitted statistic, readable.

    Readable is the requirement, not a nicety. Someone debugging a wrong
    forecast needs to see that the pipeline is filling with median 42.0,
    not unpickle an object to find out. Everything here is a number, a
    string or a list; nothing in this document needs code to interpret,
    and nothing in it is recomputed at inference time.

    `transformer` is the one block the spec's example doesn't spell out,
    because its example is a classical model. It carries what an ML model
    needs to rebuild its feature matrix identically -- the frozen medians,
    the scaler's mean/std per column, and the exact selected columns (per
    horizon step under the direct strategy). Re-deriving any of those on
    new data is the leak this whole pipeline exists to prevent, arriving
    at the last possible moment.
    """
    return {
        "schema": schema,
        "frequency": frequency,
        "seasonal_period": int(seasonal_period),
        "horizon": int(horizon),
        "gap_provenance": gap_provenance,
        "imputation": imputation,
        "outlier_bounds": outlier_bounds,
        "transform": transform,
        "detrending": detrending,
        "intermittency_label": intermittency_label,
        "seasonality_mode": seasonality_mode,
        "forecast_strategy": forecast_strategy,
        "feature_budget": int(feature_budget),
        "transformer": transformer,
        "calendar_config": calendar,
    }
