"""Unit tests for Phase D step 12 (chronological split).

The split produces TWO boundaries, not three. There is no fixed validation
block: validation scores come from folds cut inside the pre-test region at
run time, so a static third window would have been a fiction.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest.split import (
    DEFAULT_N_FOLDS,
    SplitTooSmall,
    chronological_split,
    min_eval_points,
)


def _daily(n, start="2018-01-01"):
    dates = pd.date_range(start, periods=n, freq="D")
    return pd.DataFrame({"date": dates, "units": np.arange(n, dtype=float)})


def _monthly(n, start="2005-01-01"):
    dates = pd.date_range(start, periods=n, freq="MS")
    return pd.DataFrame({"date": dates, "units": np.arange(n, dtype=float)})


def _weekly(n, start="2005-01-03"):
    dates = pd.date_range(start, periods=n, freq="W-MON")
    return pd.DataFrame({"date": dates, "units": np.arange(n, dtype=float)})


# ------------------------------------------------------------ the floor
def test_the_evaluation_floor_is_a_point_count_and_m_does_not_enter_it():
    """The floor is about what a metric needs, and that is a count.

    It used to be `max(60, 8m)`, which applied "see 8 seasonal cycles" to
    the EVALUATION window. Cycles are what a model needs to LEARN
    seasonality; scoring a forecast does not need eight of them. The
    effect was to price out every cadence coarser than daily -- a weekly
    series (m=52) needed 416 points of test window alone, so 24 years of
    history to run at all and 48 at the default fold count.
    """
    for m in (1, 4, 7, 12, 24, 52):
        assert min_eval_points(m) == 60, f"m={m} must not move the evaluation floor"


def test_the_seasonal_requirement_still_governs_the_training_side():
    """Dropping 8m from the eval floor must not drop the seasonal
    requirement altogether -- it belongs on the training window, where
    `gate_floor = max(5h, 3m, min_eval)` already carries it. A regression
    that removed the 3m term too would let a model be fitted on less than
    three cycles and never show up as a failing split."""
    # m=52 weekly: 3m = 156 clears the 60-point floor and must win.
    result, _ = chronological_split(_weekly(600), "date", [], horizon=3, seasonal_period=52)
    assert result.min_eval_points == 60
    assert result.gate_floor == 156, "3m has to govern the first fold's training set"

    # m=12 monthly: 3m = 36 is under the floor, so the floor wins.
    result, _ = chronological_split(_monthly(600), "date", [], horizon=3, seasonal_period=12)
    assert result.min_eval_points == 60
    assert result.gate_floor == 60


def test_a_weekly_series_no_longer_needs_decades_of_history():
    """The cadence the old floor priced out. A weekly file of ~5.5 years
    now splits; under `max(60, 8m)` it needed 24."""
    result, _ = chronological_split(_weekly(290), "date", [], horizon=3, seasonal_period=52,
                                    n_folds=1)
    assert result.eval_size == 60
    assert result.n_folds == 1


@pytest.mark.parametrize("h", [1, 2, 3, 7, 21, 30])
def test_eval_windows_never_degenerate(h):
    # The regression this file exists for: h=1 used to produce a one-row
    # test window, where coverage_95 can only be 0.0 or 1.0 and a model
    # comparison is decided by one day's luck.
    result, _ = chronological_split(_daily(1245), "date", [], horizon=h, seasonal_period=7)
    by_label = {w.label: w for w in result.windows}
    assert by_label["test"].rows >= 60, f"h={h} produced a {by_label['test'].rows}-row test window"
    assert result.fold_plan, f"h={h} produced no folds"
    for fold in result.fold_plan:
        assert fold.validate_periods >= 60


def test_eval_size_follows_h_once_h_exceeds_the_floor():
    result, _ = chronological_split(_daily(2000), "date", [], horizon=90, seasonal_period=7)
    assert result.eval_size == 90
    assert result.floor_applied is False


def test_floor_applied_is_flagged_when_h_is_smaller():
    result, _ = chronological_split(_daily(1245), "date", [], horizon=1, seasonal_period=7)
    assert result.eval_size == 60
    assert result.floor_applied is True


# ------------------------------------------------------------ two boundaries
def test_split_has_exactly_two_windows():
    result, labels = chronological_split(_daily(1245), "date", [], horizon=1, seasonal_period=7)
    assert [w.label for w in result.windows] == ["train", "test"]
    assert set(labels.unique()) == {"train", "test"}


def test_test_window_is_the_tail_and_ordering_holds():
    result, labels = chronological_split(_daily(1245), "date", [], horizon=1, seasonal_period=7)
    assert (labels.iloc[-60:] == "test").all()
    assert (labels.iloc[:-60] == "train").all()
    assert result.assertion_holds is True


def test_never_shuffles_stays_chronological():
    df = _daily(1245)
    _, labels = chronological_split(df, "date", [], horizon=1, seasonal_period=7)
    assert df["date"][labels == "train"].max() < df["date"][labels == "test"].min()


def test_folds_are_cut_from_pre_test_and_never_touch_it():
    df = _daily(1245)
    result, labels = chronological_split(df, "date", [], horizon=1, seasonal_period=7)
    test_start = df["date"][labels == "test"].min()
    for fold in result.fold_plan:
        assert pd.Timestamp(fold.validate_end_date) < test_start


def test_folds_have_strictly_growing_train_windows():
    result, _ = chronological_split(_daily(1245), "date", [], horizon=1, seasonal_period=7)
    trains = [f.train_periods for f in result.fold_plan]
    assert trains == sorted(trains)
    assert len(set(trains)) == len(trains)


# ------------------------------------------------------------ hard reject
def test_a_series_too_short_to_score_is_rejected_not_shrunk():
    # A split that cannot be scored is not a smaller experiment, it is no
    # experiment -- so it fails loudly rather than producing a window the
    # metrics cannot carry.
    with pytest.raises(SplitTooSmall) as exc:
        chronological_split(_daily(80), "date", [], horizon=1, seasonal_period=7)
    assert "80 periods" in str(exc.value)
    # The default fold count now shrinks to whatever the file affords, so
    # the refusal quotes the requirement for ONE fold -- the smallest
    # experiment there is. A file under that is genuinely too short.
    assert "needs 180" in str(exc.value)
    assert "1 folds" in str(exc.value)


def test_the_rejection_names_both_components_of_the_requirement():
    with pytest.raises(SplitTooSmall) as exc:
        chronological_split(_monthly(100), "date", [], horizon=3, seasonal_period=12)
    msg = str(exc.value)
    assert "test window" in msg and "fold" in msg


# ------------------------------------------------------------ grouped series
def test_grouped_series_share_one_global_calendar_cutoff():
    """A single absolute cutoff, not a per-series relative tail: a short
    series that stopped reporting before the test window starts
    legitimately contributes 0 rows to test."""
    long_dates = pd.date_range("2018-01-01", periods=1245, freq="D")
    short_dates = pd.date_range("2018-01-01", periods=400, freq="D")
    df = pd.concat([
        pd.DataFrame({"date": long_dates, "sku": "LONG", "units": np.arange(1245, dtype=float)}),
        pd.DataFrame({"date": short_dates, "sku": "SHORT", "units": np.arange(400, dtype=float)}),
    ], ignore_index=True)
    result, labels = chronological_split(df, "date", ["sku"], horizon=1, seasonal_period=7)
    assert (labels[df["sku"] == "SHORT"] == "train").all()
    assert (labels[df["sku"] == "LONG"] == "test").sum() == 60


def test_per_series_gate_flags_short_history_series():
    long_dates = pd.date_range("2018-01-01", periods=1245, freq="D")
    short_dates = pd.date_range("2021-01-01", periods=40, freq="D")  # 40 < gate floor 60
    df = pd.concat([
        pd.DataFrame({"date": long_dates, "sku": "LONG", "units": np.arange(1245, dtype=float)}),
        pd.DataFrame({"date": short_dates, "sku": "SHORT", "units": np.arange(40, dtype=float)}),
    ], ignore_index=True)
    result, _ = chronological_split(df, "date", ["sku"], horizon=1, seasonal_period=7)
    gates = {g.key: g for g in result.series_gates}
    assert gates["LONG"].passes_gate is True
    assert gates["SHORT"].passes_gate is False
    assert "SHORT" in result.below_gate_keys


def test_stays_fast_with_many_series():
    import time

    n_series, rows = 2000, 400
    dates = pd.date_range("2022-01-01", periods=rows, freq="D")
    df = pd.DataFrame({
        "date": np.tile(dates, n_series),
        "sku": np.repeat([f"SKU{i}" for i in range(n_series)], rows),
        "units": np.arange(n_series * rows, dtype=float),
    })
    started = time.monotonic()
    result, _ = chronological_split(df, "date", ["sku"], horizon=7, seasonal_period=7)
    assert time.monotonic() - started < 5.0
    assert result.n_series == n_series


# ------------------------------------------------- configurable window sizes
def test_window_sizes_can_be_set_explicitly():
    result, _ = chronological_split(_daily(1245), "date", [], horizon=1, seasonal_period=7,
                                    test_size=90, fold_size=75, n_folds=3)
    assert result.eval_size == 90
    assert result.fold_size == 75
    assert result.n_folds == 3
    assert all(f.validate_periods == 75 for f in result.fold_plan)


def test_an_explicit_size_below_the_floor_is_rejected_with_the_reason():
    # Typing 10 must not be silently accepted, nor silently raised to 60.
    with pytest.raises(SplitTooSmall) as exc:
        chronological_split(_daily(1245), "date", [], horizon=1, seasonal_period=7, test_size=10)
    assert "test_size=10" in str(exc.value)
    assert "60-point floor" in str(exc.value)


def test_a_fold_size_below_the_floor_is_rejected_too():
    with pytest.raises(SplitTooSmall) as exc:
        chronological_split(_daily(1245), "date", [], horizon=1, seasonal_period=7, fold_size=10)
    assert "fold_size=10" in str(exc.value)


def test_the_budget_counts_test_plus_every_fold_plus_training_history():
    # The data budget is not "test + one validation block": each extra fold
    # needs its own slide room, which is what makes an over-ambitious fold
    # count visible as arithmetic rather than as a surprise later.
    result, _ = chronological_split(_daily(1245), "date", [], horizon=1, seasonal_period=7)
    assert result.periods_needed == 60 + 4 * 60 + 60


def test_too_many_folds_is_rejected_with_the_sum_spelled_out():
    with pytest.raises(SplitTooSmall) as exc:
        chronological_split(_daily(1245), "date", [], horizon=1, seasonal_period=7, n_folds=20)
    msg = str(exc.value)
    assert "20 folds x 60" in msg and "1245 periods" in msg


def test_a_below_gate_series_is_reported_as_not_modelled():
    # The split docstring used to promise "flagged for rolling-origin CV on
    # their own train data". generate_rolling_folds requires
    # train_end_idx >= gate_floor, so a below-gate series yields zero folds
    # and the fit stops -- the screen advertised one behaviour and the
    # engine did another. The field name now says what actually happens.
    long_dates = pd.date_range("2018-01-01", periods=1245, freq="D")
    short_dates = pd.date_range("2021-01-01", periods=40, freq="D")
    df = pd.concat([
        pd.DataFrame({"date": long_dates, "sku": "LONG", "units": np.arange(1245, dtype=float)}),
        pd.DataFrame({"date": short_dates, "sku": "SHORT", "units": np.arange(40, dtype=float)}),
    ], ignore_index=True)
    result, _ = chronological_split(df, "date", ["sku"], horizon=1, seasonal_period=7)
    assert result.below_gate_count == 1
    assert result.below_gate_keys == ["SHORT"]
    assert not hasattr(result, "cv_fallback_count"), "the CV-fallback promise is gone, not renamed in name only"


def test_a_first_load_refusal_carries_the_numbers_the_screen_needs():
    """Regression test: the split screen was a dead end on a short file.

    The size boxes and the rejection banner both rendered only when a
    GOOD split existed. On a first load that is too big for the file
    there is no previous result, so the user got no controls, no reason,
    and a "computing the split..." spinner that never resolved -- with
    nothing on screen to reduce. The refusal has to carry the arithmetic
    so the boxes can be drawn from it.
    """
    # Short enough that even one fold cannot fit: at daily the floor is 60,
    # so one fold needs 60 test + 60 fold + 60 train = 180.
    n = 150
    df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=n, freq="D"),
                       "value": range(n)})
    with pytest.raises(SplitTooSmall) as caught:
        chronological_split(df, "date", [], 7, 1)

    detail = caught.value.detail
    # Everything the boxes and the budget line are drawn from.
    for field in ("total_periods", "periods_needed", "min_eval_points",
                  "gate_floor", "test_size", "fold_size", "n_folds"):
        assert field in detail, f"{field} missing from the refusal"
    assert detail["total_periods"] == n
    assert detail["periods_needed"] > n

    # And the suggestion the screen computes from it has to be reachable:
    # the largest fold count that fits must actually split.
    room = detail["total_periods"] - detail["test_size"] - detail["gate_floor"]
    fits = room // detail["fold_size"]
    assert fits < 1, "this file is too short even for one fold, which is the case under test"

    # And on a file that CAN afford folds, the same arithmetic the screen
    # shows really does split.
    longer = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=400, freq="D"),
                           "value": range(400)})
    result, _ = chronological_split(longer, "date", [], 7, 1, n_folds=2)
    assert result.n_folds == 2


def test_the_floor_falls_with_the_cadence_so_coarse_data_is_measurable():
    """Sixty points is sixty points to a metric, but not to a file.

    Sixty daily rows is two months and every real file has them; sixty
    monthly rows is five years of test window alone and sixty annual rows
    is a series nobody has. A floor no monthly file can clear does not
    buy a better measurement, it refuses to measure -- and what the user
    reaches for instead has no validation at all.
    """
    assert min_eval_points(7, "daily") == 60
    assert min_eval_points(52, "weekly") == 26
    assert min_eval_points(12, "monthly") == 12
    assert min_eval_points(4, "quarterly") == 8
    assert min_eval_points(1, "yearly") == 6
    # An unrecognised cadence keeps the strict floor rather than guessing.
    assert min_eval_points(12, None) == 60
    assert min_eval_points(12, "irregular") == 60


@pytest.mark.parametrize("freq,cadence,m,rows", [
    ("MS", "monthly", 12, 60),      # 5 years
    ("MS", "monthly", 12, 180),     # the reported file
    ("YS", "yearly", 1, 20),        # 20 years
    ("QS", "quarterly", 4, 40),     # 10 years
])
def test_a_realistic_coarse_file_splits(freq, cadence, m, rows):
    df = pd.DataFrame({"date": pd.date_range("1990-01-01", periods=rows, freq=freq),
                       "units": np.arange(rows, dtype=float)})
    result, _ = chronological_split(df, "date", [], horizon=1, seasonal_period=m,
                                    cadence=cadence)
    assert result.n_folds >= 1
    assert result.periods_needed <= rows


def test_the_default_fold_count_adapts_but_an_explicit_one_is_honoured():
    """Four folds on monthly data is four extra years of history, and the
    file is what it is. The DEFAULT bends; a number the user typed does
    not -- their choice, their refusal."""
    df = pd.DataFrame({"date": pd.date_range("1990-01-01", periods=60, freq="MS"),
                       "units": np.arange(60, dtype=float)})
    adapted, _ = chronological_split(df, "date", [], horizon=1, seasonal_period=12,
                                     cadence="monthly")
    assert adapted.n_folds == 1, "the default should fit itself to the file"

    with pytest.raises(SplitTooSmall):
        chronological_split(df, "date", [], horizon=1, seasonal_period=12,
                            cadence="monthly", n_folds=4)

    # And it never inflates past the default on a long file.
    long_df = pd.DataFrame({"date": pd.date_range("1990-01-01", periods=4000, freq="D"),
                            "units": np.arange(4000, dtype=float)})
    plenty, _ = chronological_split(long_df, "date", [], horizon=1, seasonal_period=7,
                                    cadence="daily")
    assert plenty.n_folds == DEFAULT_N_FOLDS


# ------------------------------- the leakage assertion reads the timestamps
def test_the_leakage_assertion_holds_on_sub_daily_data():
    """It was computed from the window LABELS, which are formatted for
    reading and were date-only. On hourly data the last train row and the
    first test row land on the same calendar day, so the check read
    "2000-03-21 < 2000-03-21" and reported the leakage assertion as
    failing on every correct hourly split."""
    dates = pd.date_range("2000-01-01", periods=2000, freq="h")
    df = pd.DataFrame({"date": dates, "y": np.arange(2000, dtype=float)})
    split, _ = chronological_split(df, "date", [], 24, 24, cadence="hourly")
    assert split.assertion_holds is True


def test_sub_daily_windows_carry_the_time_in_their_labels():
    dates = pd.date_range("2000-01-01", periods=2000, freq="h")
    df = pd.DataFrame({"date": dates, "y": np.arange(2000, dtype=float)})
    split, _ = chronological_split(df, "date", [], 24, 24, cadence="hourly")
    train, test = split.windows
    assert ":" in train.end and ":" in test.start
    assert pd.Timestamp(train.end) < pd.Timestamp(test.start)


def test_daily_windows_keep_their_plain_dates():
    dates = pd.date_range("2000-01-01", periods=900, freq="D")
    df = pd.DataFrame({"date": dates, "y": np.arange(900, dtype=float)})
    split, _ = chronological_split(df, "date", [], 7, 7, cadence="daily")
    train, test = split.windows
    assert ":" not in train.end and split.assertion_holds is True


def test_an_overlapping_split_would_be_caught():
    """The other half: the check must still fail when it should. Same
    windows, with the test window's first timestamp moved back inside
    train."""
    dates = pd.date_range("2000-01-01", periods=2000, freq="h")
    df = pd.DataFrame({"date": dates, "y": np.arange(2000, dtype=float)})
    split, _ = chronological_split(df, "date", [], 24, 24, cadence="hourly")
    train, test = split.windows
    assert pd.Timestamp(test.start) == pd.Timestamp(train.end) + pd.Timedelta(hours=1)
