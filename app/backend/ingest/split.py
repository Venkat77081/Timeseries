"""Step 12 — chronological train / validation / test split.

Never shuffle, never sample randomly: forecasting evaluation is only valid
if train precedes validation precedes test in time, because the model
will be asked to predict a future it has never seen. Everything else in
Phase D/E (steps 13-18) is fitted on the `train` rows this module marks
and only ever applied *forward* onto validation/test/future data — that
leakage rule is enforced by every later step taking a `train_mask` (or a
pre-filtered train-only series) as its input, never the whole column.

Split boundary: one shared, absolute calendar cutoff derived from the
*whole* dataset's date range (not a per-series relative tail) — test is
the last `h` periods, validation the `h` periods before that, train is
everything earlier. A single global cutoff is what makes the ordering
assertion trivially true by construction, and it is also the realistic
shape of a real forecast evaluation: every series is judged against the
same "as of today, predict the next h periods" window, not a different
window per series. A series with no rows in that window (it stopped
reporting earlier) legitimately contributes 0 rows to validation/test —
that is not a bug.

Per-series gate: for grouped (multi-series) data, a shared calendar cutoff
can still leave an individual series with too little *train* history to
fit reliably (a brand-new SKU with 6 months of data). The gate formula,
n >= max(5h, 3m, min_eval_points), is evaluated per series against that
series' own period count within train.

A series below the gate is NOT MODELLED, and cannot be:
`generate_rolling_folds` requires `train_end_idx >= gate_floor`, so a
below-gate series yields zero folds and `_series_fit_context` stops. This
docstring used to promise "flagged for rolling-origin CV on their own train
data" — a reduced-CV fallback that was never implemented, so the screen
advertised one behaviour while the engine did another. The floor is a hard
reject here for the same reason it is one for the whole dataset: a fit that
cannot be scored is not a smaller experiment, it is no experiment.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .folds import generate_rolling_folds
from .metrics import LOW_EVIDENCE_POINTS


MIN_EVAL_FLOOR = 60
DEFAULT_N_FOLDS = 4

# How many scored points a cadence's evaluation window must carry.
#
# The statistics do not care how far apart the points are -- 60 points is
# 60 points -- but the data does. Sixty daily rows is two months and every
# real file has them; sixty monthly rows is five years of test window
# alone, and sixty annual rows is a series nobody has. Holding every
# cadence to the same count does not buy a better measurement on coarse
# data, it just refuses to measure it, and the alternative a user reaches
# for then is a spreadsheet with no validation at all.
#
# So the floor falls with the cadence, and what is bought with it is paid
# for out loud: below LOW_EVIDENCE_POINTS the metrics that genuinely need
# volume are suppressed rather than printed (see metrics.py), the same way
# MAPE is suppressed on an intermittent series.
CADENCE_EVAL_FLOOR = {
    "hourly": 60,
    "daily": 60,
    "weekly": 26,      # half a year
    "monthly": 12,     # a year
    "quarterly": 8,    # two years
    "yearly": 6,
}



def min_eval_points(seasonal_period: int = 1, cadence: str | None = None) -> int:
    """How many observations a score needs before it means anything.

    A flat point count, because that is what the reasoning rests on: a
    metric computed on a handful of observations is not a weak
    measurement, it is a different quantity -- coverage on one point is
    0.0 or 1.0, and R2 against the mean of two points is unbounded noise.
    None of that depends on how far apart the points are.

    This used to be `max(60, 8m)`, which applied "see 8 seasonal cycles"
    to the EVALUATION window. Seasonal cycles are what a model needs to
    LEARN seasonality, and that requirement already lives on the training
    side as the `3m` term in `gate_floor`. Demanding them of the test
    window too priced out every cadence coarser than daily: weekly needed
    416 points (8 years) of test window alone, monthly 96, so a weekly
    file needed 24 years of history to run at all and 48 at the default
    fold count. Only hourly and daily were reachable.

    `seasonal_period` is kept in the signature, unused, because every
    caller passes it and the argument documents that m was considered
    here and deliberately does not enter.

    `cadence` does enter, for the reason on CADENCE_EVAL_FLOOR: the count
    a metric needs is cadence-free, but the count a real file can spare
    is not, and a floor no monthly series can clear measures nothing at
    all. An unknown cadence keeps the strict floor.
    """
    return CADENCE_EVAL_FLOOR.get(cadence or "", MIN_EVAL_FLOOR)


class SplitTooSmall(ValueError):
    """The series cannot produce a scoreable split. Raised rather than
    silently shrinking the test window: a split that cannot be scored is
    not a smaller experiment, it is no experiment.

    Carries the arithmetic as `detail` as well as prose. The screen has to
    offer the user the boxes they need to change, and on a FIRST load
    there is no previous split to read sensible values off -- so the
    numbers that were attempted have to travel with the refusal.
    """

    def __init__(self, message: str, **detail):
        super().__init__(message)
        self.detail = detail


@dataclass
class SplitWindow:
    label: str  # "train" | "test"
    rows: int
    periods: int
    start: str | None
    end: str | None
    pct: float


@dataclass
class SeriesGateInfo:
    key: str  # " · "-joined group key values, or "" when ungrouped
    train_periods: int
    passes_gate: bool


@dataclass
class SplitResult:
    horizon: int
    seasonal_period: int
    gate_floor: int  # max(5h, 3m, 30)
    total_periods: int  # distinct periods across the whole (cleaned) dataset
    windows: list[SplitWindow]
    assertion_holds: bool  # train.max < test.min (or trivially True if either is empty)
    has_validation_test: bool  # kept name for API compatibility: is there a test window at all
    eval_size: int  # rows in the test window AND in each fold's validation window
    min_eval_points: int  # the floor on points scored; see min_eval_points()
    floor_applied: bool  # True when eval_size came from the floor rather than from h
    fold_size: int  # rows in each fold's validation window
    n_folds: int  # folds requested (fold_plan may be shorter if history runs out)
    periods_needed: int  # test + n_folds*fold_size + gate_floor
    n_series: int  # 1 when ungrouped
    series_gates: list[SeriesGateInfo]
    below_gate_count: int  # series excluded: too little train history to fit
    below_gate_keys: list[str]
    shortest_series_train_periods: int | None
    fold_plan: list = field(default_factory=list)  # RollingFold rows, cut from pre-test
    leakage_note: str = (
        "bfill(), centred rolling statistics, and forward-looking interpolation "
        "are disabled pipeline-wide from here on — every statistic used below is "
        "fitted on train only, then applied forward."
    )


def _series_key(key) -> str:
    # "|"-joined, matching profile.py's list_series_options/_select_series
    # url-safe key format, so a key emitted here round-trips through the
    # same series-selection endpoints as the rest of the app.
    if isinstance(key, tuple):
        return "|".join(str(v) for v in key)
    return "" if key is None else str(key)


def chronological_split(
    df: pd.DataFrame,
    date_column: str,
    group_keys: list[str],
    horizon: int,
    seasonal_period: int,
    n_folds: int | None = None,
    test_size: int | None = None,
    fold_size: int | None = None,
    cadence: str | None = None,
) -> tuple[SplitResult, pd.Series]:
    """Returns (SplitResult, split_labels) where split_labels is a Series
    aligned to df's index with values "train" | "test" -- two labels, not
    three. There is no fixed validation block: validation comes from
    rolling-origin folds cut inside the train region at run time
    (`fold_plan`), so a static third label would describe an experiment
    this app does not run."""
    h = max(1, int(horizon))
    m = max(1, int(seasonal_period))
    gate_floor = max(5 * h, 3 * m, 30)

    dates = pd.to_datetime(df[date_column])
    unique_periods = np.sort(dates.dropna().unique())
    total_periods = len(unique_periods)

    min_eval = min_eval_points(m, cadence)
    # The evaluation window is NOT h. h is how far ahead each forecast
    # reaches; this is how many forecasts get scored. Tying them together
    # meant h=1 produced a one-row test set, where coverage_95 can only be
    # 0.0 or 1.0 and a model comparison is decided by which model was
    # luckier on a single day.
    eval_size = max(h, min_eval) if test_size is None else int(test_size)
    fold_eval = eval_size if fold_size is None else int(fold_size)
    # `None` means "as many as this file can afford, up to the default".
    # A number the user typed is honoured exactly, and refused if it does
    # not fit -- their choice, their refusal. Adapting the DEFAULT is what
    # stops a coarse cadence failing on first load for a fold count nobody
    # asked for: on monthly data four folds is four extra years of
    # history, and the file is what it is.
    fold_count_is_explicit = n_folds is not None
    if fold_count_is_explicit:
        n_folds = max(1, int(n_folds))

    # An explicit size is still held to the floor. Accepting 10 silently
    # would hand back a window that cannot carry a metric, which is the
    # defect this whole floor exists to prevent -- so it is rejected with
    # the arithmetic rather than quietly raised to 60.
    for name, value in (("test_size", eval_size), ("fold_size", fold_eval)):
        if value < min_eval:
            raise SplitTooSmall(
                f"{name}={value} is below the {min_eval}-point floor. "
                f"A score computed on {value} observations is not a "
                f"weaker measurement, it is a different quantity: coverage on a handful of points "
                f"can only take a few discrete values, and R2 against their mean is unbounded noise.",
                total_periods=total_periods, min_eval_points=min_eval, horizon=h, seasonal_period=m,
                test_size=eval_size, fold_size=fold_eval,
                n_folds=n_folds if n_folds is not None else DEFAULT_N_FOLDS,
            )

    gate_floor = max(5 * h, 3 * m, min_eval)
    if not fold_count_is_explicit:
        # Solve the budget for folds instead of asserting four of them.
        # Never below one: a file too short even for that is genuinely too
        # short, and says so below with the arithmetic.
        affordable = (total_periods - eval_size - gate_floor) // max(1, fold_eval)
        n_folds = max(1, min(DEFAULT_N_FOLDS, int(affordable)))
    # The real budget: the test window, plus the slide room every fold
    # after the first needs, plus a first-fold training set that clears the
    # gate. Stated as one sum so an impossible combination is arithmetic,
    # not a surprise three screens later.
    needed = eval_size + n_folds * fold_eval + gate_floor
    if total_periods < needed:
        raise SplitTooSmall(
            f"This series has {total_periods} periods. This configuration needs {needed}: "
            f"{eval_size} for the test window + {n_folds} folds x {fold_eval} "
            f"+ {gate_floor} for the first fold's training set. "
            f"Reduce the fold count or the window sizes, or supply more history.",
            total_periods=total_periods, periods_needed=needed, min_eval_points=min_eval,
            horizon=h, seasonal_period=m, gate_floor=gate_floor,
            test_size=eval_size, fold_size=fold_eval, n_folds=n_folds,
        )

    test_start = unique_periods[-eval_size]
    labels = pd.Series(np.where(dates >= test_start, "test", "train"), index=df.index, dtype=object)

    windows: list[SplitWindow] = []
    bounds: dict[str, tuple[pd.Timestamp, pd.Timestamp] | None] = {}
    total_rows = len(df)
    # Sub-daily data needs the time in the label, or the boundary reads as
    # "2000-03-21 → 2000-03-21" and says nothing about where it falls.
    has_time = bool(((dates.dt.hour != 0) | (dates.dt.minute != 0) | (dates.dt.second != 0)).any())
    stamp = (lambda t: t.strftime("%Y-%m-%d %H:%M")) if has_time else (lambda t: str(t.date()))
    for label in ["train", "test"]:
        mask = labels == label
        sub_dates = dates[mask]
        rows = int(mask.sum())
        bounds[label] = (sub_dates.min(), sub_dates.max()) if rows else None
        windows.append(
            SplitWindow(
                label=label, rows=rows, periods=int(sub_dates.nunique()),
                start=stamp(sub_dates.min()) if rows else None,
                end=stamp(sub_dates.max()) if rows else None,
                pct=round(100 * rows / total_rows, 1) if total_rows else 0.0,
            )
        )

    train_w, test_w = windows
    # Compared on the timestamps, never on the labels above. Those are
    # formatted for reading, and were date-only: on hourly data the last
    # train row and the first test row land on the same calendar day, so
    # the check read "2000-03-21 < 2000-03-21" and reported the leakage
    # assertion as FAILING on every correct sub-daily split -- while a
    # genuine one-hour overlap would have looked identical to it.
    assertion_holds = (
        bool(bounds["train"][1] < bounds["test"][0])
        if (bounds["train"] and bounds["test"]) else True
    )
    has_val_test = bool(test_w.rows)

    # Folds are cut from the pre-test region at run time, so the plan shown
    # here and the folds Phase G actually uses come from one function.
    pre_test_dates = dates[labels == "train"]
    fold_plan = generate_rolling_folds(pre_test_dates, fold_eval, gate_floor, max_folds=n_folds)

    # --- per-series gate -------------------------------------------------
    series_gates: list[SeriesGateInfo] = []
    if group_keys:
        train_mask = labels == "train"
        train_dates_by_group = dates[train_mask].groupby(
            [df[k][train_mask] for k in group_keys]
        )
        period_counts = train_dates_by_group.nunique()
        for key, train_periods in period_counts.items():
            passes = bool(train_periods >= gate_floor)
            series_gates.append(SeriesGateInfo(key=_series_key(key), train_periods=int(train_periods), passes_gate=passes))
        n_series = len(series_gates)
    else:
        n_series = 1
        series_gates.append(SeriesGateInfo(key="", train_periods=train_w.periods, passes_gate=train_w.periods >= gate_floor))

    below_gate = [g for g in series_gates if not g.passes_gate]
    shortest = min((g.train_periods for g in series_gates), default=None)

    result = SplitResult(
        horizon=h,
        seasonal_period=m,
        eval_size=eval_size,
        fold_size=fold_eval,
        n_folds=n_folds,
        periods_needed=needed,
        min_eval_points=min_eval,
        floor_applied=bool(eval_size > h),
        fold_plan=fold_plan,
        gate_floor=gate_floor,
        total_periods=total_periods,
        windows=windows,
        assertion_holds=assertion_holds,
        has_validation_test=has_val_test,
        n_series=n_series,
        series_gates=series_gates,
        below_gate_count=len(below_gate),
        below_gate_keys=[g.key for g in below_gate][:50],
        shortest_series_train_periods=shortest,
    )
    return result, labels
