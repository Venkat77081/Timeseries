"""Unit tests for Phase B structural cleaning (chats/chat1.md, steps 6-9)."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest.clean import (
    _field_order_hint,
    _resolve_date_column,
    date_field_order,
    parse_date_series,
    coerce_dtypes,
    coerce_numeric_series,
    resolve_duplicates,
    run_cleaning_pipeline,
    sort_index_infer_frequency,
    truncate_incomplete_period,
    try_boolean_series,
)


# ------------------------------------------------------------- step 6: numeric
def test_coerce_numeric_strips_currency_and_thousands():
    s = pd.Series(["$1,234.50", "$99", "2,000"])
    numeric, failed, attempted = coerce_numeric_series(s)
    assert list(numeric) == [1234.50, 99.0, 2000.0]
    assert failed == 0
    assert attempted == 3


def test_coerce_numeric_parens_as_negative():
    s = pd.Series(["(1,234)", "500", "(12.5)"])
    numeric, failed, attempted = coerce_numeric_series(s)
    assert list(numeric) == [-1234.0, 500.0, -12.5]
    assert failed == 0


def test_coerce_numeric_percent_sign_stripped():
    numeric, failed, attempted = coerce_numeric_series(pd.Series(["45%", "12.5%"]))
    assert list(numeric) == [45.0, 12.5]


def test_coerce_numeric_counts_failures():
    s = pd.Series(["12", "abc", "34", "n/a def", "56"])
    numeric, failed, attempted = coerce_numeric_series(s)
    assert attempted == 5
    assert failed == 2  # "abc" and "n/a def" don't parse


# ------------------------------------------------------------- step 6: boolean
def test_boolean_detection_yn():
    result = try_boolean_series(pd.Series(["Y", "N", "Y", "Y"]))
    assert result is not None
    assert list(result) == [True, False, True, True]


def test_boolean_detection_01():
    result = try_boolean_series(pd.Series(["0", "1", "1", "0"]))
    assert result is not None
    assert list(result) == [False, True, True, False]


def test_boolean_detection_rejects_non_boolean_vocabulary():
    assert try_boolean_series(pd.Series(["West", "East", "North"])) is None
    assert try_boolean_series(pd.Series(["1", "2", "3"])) is None  # not just 0/1


def test_boolean_detection_preserves_missing_values():
    result = try_boolean_series(pd.Series(["Y", None, "N", "Y"]))
    assert result.tolist()[1] is pd.NA
    assert result.tolist()[0] is True
    assert result.tolist()[2] is False


def test_try_boolean_series_stays_fast_on_high_cardinality_columns():
    """Regression test: the vocabulary check used to stringify every
    unique value before checking cardinality — cheap for a real 2-value
    boolean column, but a high-cardinality numeric column (a price, any
    continuous measurement) can have nearly as many unique values as
    rows, making that check itself the slow part on every non-boolean
    target/regressor column. And once a column IS boolean-shaped, mapping
    it used to be a per-row Python function via .map(...)."""
    import time

    n = 300_000
    prices = pd.Series([f"{(i % 5000) + 0.5}" for i in range(n)])
    started = time.monotonic()
    result = try_boolean_series(prices)
    elapsed = time.monotonic() - started
    assert result is None
    assert elapsed < 2.0, f"took {elapsed:.1f}s — the cardinality pre-check likely isn't short-circuiting"

    flags = pd.Series(["Y", "N"] * (n // 2))
    started = time.monotonic()
    result = try_boolean_series(flags)
    elapsed = time.monotonic() - started
    assert result is not None
    assert elapsed < 2.0, f"took {elapsed:.1f}s — the boolean mapping is likely back to a per-row .map() call"


# ------------------------------------------------------------- step 6: full pipeline
def _messy_df():
    return pd.DataFrame(
        {
            "date": ["2024-01-31", "2024-02-29", "2024-03-31", "2024-04-30"],
            "sku": ["A-100", "A-100", "A-100", "A-100"],
            "region": ["West", "West", "West", "West"],
            "units": ["812", "790", "655", "700"],
            "price": ["$4.99", "$4.99", "bad-value", "also-bad"],
            "promo": ["Y", "N", "Y", "N"],
        }
    )


def test_coerce_dtypes_flags_high_failure_column_as_blocking():
    df = _messy_df()
    result = coerce_dtypes(df, "date", "units", ["sku", "region"], ["price", "promo"])
    price_entry = next(e for e in result.entries if e.column == "price")
    assert price_entry.blocking is True  # 2/4 = 50% > 30%
    assert price_entry.resolved is False
    assert result.outstanding_blocking == 1


def test_coerce_dtypes_low_failure_column_not_blocking():
    df = pd.DataFrame({"date": ["2024-01-01"] * 10, "x": ["1"] * 9 + ["bad"]})
    result = coerce_dtypes(df, "date", "x", [], [])
    x_entry = next(e for e in result.entries if e.column == "x")
    assert x_entry.blocking is False  # 1/10 = 10%, below 30% threshold
    assert x_entry.resolved is True


def test_coerce_dtypes_promo_becomes_bool():
    df = _messy_df()
    result = coerce_dtypes(df, "date", "units", ["sku", "region"], ["price", "promo"])
    assert pd.api.types.is_bool_dtype(result.df["promo"])


def test_coerce_dtypes_group_keys_become_category():
    df = _messy_df()
    result = coerce_dtypes(df, "date", "units", ["sku", "region"], ["price", "promo"])
    assert isinstance(result.df["sku"].dtype, pd.CategoricalDtype)
    assert isinstance(result.df["region"].dtype, pd.CategoricalDtype)


def test_coerce_dtypes_decision_drop_removes_column():
    df = _messy_df()
    result = coerce_dtypes(df, "date", "units", ["sku", "region"], ["price", "promo"], decisions={"price": "drop"})
    assert "price" not in result.df.columns
    assert "price" in result.dropped_columns
    assert result.outstanding_blocking == 0


def test_coerce_dtypes_decision_keep_as_text():
    df = _messy_df()
    result = coerce_dtypes(df, "date", "units", ["sku", "region"], ["price", "promo"], decisions={"price": "text"})
    assert not pd.api.types.is_numeric_dtype(result.df["price"])
    assert list(result.df["price"]) == ["$4.99", "$4.99", "bad-value", "also-bad"]


# ------------------------------------------------------- step 6: arbitrary overrides
def test_coerce_dtypes_every_column_gets_an_entry():
    """The dtypes screen lists every confirmed column, not just flagged
    ones — coerce_dtypes must emit an entry per column regardless."""
    df = _messy_df()
    result = coerce_dtypes(df, "date", "units", ["sku", "region"], ["price", "promo"])
    assert {e.column for e in result.entries} == {"date", "units", "sku", "region", "price", "promo"}
    assert all(not e.is_override for e in result.entries)  # nothing overridden yet


def test_coerce_dtypes_override_group_key_to_numeric():
    df = pd.DataFrame({"date": ["2024-01-01", "2024-02-01"], "units": ["1", "2"], "store_id": ["10", "20"]})
    result = coerce_dtypes(df, "date", "units", ["store_id"], [], decisions={"store_id": "numeric"})
    entry = next(e for e in result.entries if e.column == "store_id")
    assert entry.kind == "numeric"
    assert entry.is_override is True
    assert pd.api.types.is_numeric_dtype(result.df["store_id"])


def test_coerce_dtypes_override_regressor_to_category():
    df = pd.DataFrame({"date": ["2024-01-01", "2024-02-01"], "units": ["1", "2"], "tier": ["gold", "silver"]})
    result = coerce_dtypes(df, "date", "units", [], ["tier"], decisions={"tier": "category"})
    entry = next(e for e in result.entries if e.column == "tier")
    assert entry.is_override is True
    assert isinstance(result.df["tier"].dtype, pd.CategoricalDtype)


def test_coerce_dtypes_override_date_column_to_text():
    df = pd.DataFrame({"date": ["2024-01-01", "2024-02-01"], "units": ["1", "2"]})
    result = coerce_dtypes(df, "date", "units", [], [], decisions={"date": "text"})
    entry = next(e for e in result.entries if e.column == "date")
    assert entry.kind == "text"
    assert not pd.api.types.is_datetime64_any_dtype(result.df["date"])
    assert list(result.df["date"]) == ["2024-01-01", "2024-02-01"]


def test_coerce_dtypes_override_to_boolean_with_clean_vocabulary():
    df = pd.DataFrame({"date": ["2024-01-01", "2024-02-01"], "units": ["1", "2"], "flag": ["yes", "no"]})
    result = coerce_dtypes(df, "date", "units", [], ["flag"], decisions={"flag": "boolean"})
    entry = next(e for e in result.entries if e.column == "flag")
    assert entry.after_dtype == "bool"
    assert list(result.df["flag"]) == [True, False]


def test_coerce_dtypes_override_to_boolean_falls_back_to_truthy():
    df = pd.DataFrame(
        {"date": ["2024-01-01", "2024-02-01", "2024-03-01"], "units": ["1", "2", "3"], "note": ["active", "", "active"]}
    )
    result = coerce_dtypes(df, "date", "units", [], ["note"], decisions={"note": "boolean"})
    entry = next(e for e in result.entries if e.column == "note")
    assert "best-effort" in entry.after_dtype
    assert result.df["note"].tolist() == [True, False, True]  # "active" has a value -> True, "" -> False


def test_coerce_dtypes_explicit_numeric_override_skips_boolean_autodetect():
    """promo is 0/1 -- auto mode maps it to bool, but an explicit 'numeric'
    override should honor the user's choice and keep it numeric."""
    df = pd.DataFrame({"date": ["2024-01-01", "2024-02-01"], "units": ["1", "2"], "promo": ["0", "1"]})
    auto = coerce_dtypes(df, "date", "units", [], ["promo"])
    assert pd.api.types.is_bool_dtype(auto.df["promo"])

    forced = coerce_dtypes(df, "date", "units", [], ["promo"], decisions={"promo": "numeric"})
    assert pd.api.types.is_numeric_dtype(forced.df["promo"])


def test_coerce_dtypes_explicit_override_resolves_a_blocking_column():
    df = _messy_df()  # price is 50% garbage -> blocking by default
    default = coerce_dtypes(df, "date", "units", ["sku", "region"], ["price", "promo"])
    price_default = next(e for e in default.entries if e.column == "price")
    assert price_default.blocking is True and price_default.resolved is False

    # Re-picking the SAME kind explicitly still counts as resolved -- the
    # user has acknowledged it, even if the outcome doesn't change.
    forced = coerce_dtypes(df, "date", "units", ["sku", "region"], ["price", "promo"], decisions={"price": "numeric"})
    price_forced = next(e for e in forced.entries if e.column == "price")
    assert price_forced.blocking is True and price_forced.resolved is True


def test_coerce_dtypes_bad_date_parse_now_blocks_too():
    """A date column that mostly fails to parse should require a decision,
    same as a numeric column would -- previously dates never blocked."""
    df = pd.DataFrame(
        {
            "date": ["2024-01-01", "garbage", "not-a-date", "still-not", "2024-05-01"],
            "units": ["1", "2", "3", "4", "5"],
        }
    )
    result = coerce_dtypes(df, "date", "units", [], [])
    date_entry = next(e for e in result.entries if e.column == "date")
    assert date_entry.blocking is True
    assert date_entry.resolved is False


def test_coerce_dtypes_date_picks_dayfirst_when_it_is_monotonic():
    # 03/02/2024, 04/02/2024, 05/02/2024 as dd/mm -> Feb 3,4,5 (monotonic)
    # as mm/dd that would be Mar 2, Apr 2, May 2 -- also monotonic actually,
    # so use a case where only dd/mm is monotonic: day > 12 forces dd/mm.
    df = pd.DataFrame({"date": ["15/01/2024", "16/01/2024", "17/01/2024"], "units": ["1", "2", "3"]})
    result = coerce_dtypes(df, "date", "units", [], [])
    assert pd.api.types.is_datetime64_any_dtype(result.df["date"])
    assert list(result.df["date"].dt.day) == [15, 16, 17]
    assert list(result.df["date"].dt.month) == [1, 1, 1]


def test_a_day_first_column_is_not_scrambled_by_the_mixed_parse():
    """Regression test for the worst data bug this app has had.

    A clean 600-row daily file in dd-mm-yyyy came out the far end as 708
    days with 108 invented gaps, twelve phantom "recording outages", a
    phantom level shift and an "intermittent, ADI 36.5" diagnosis.

    The cause: `format="mixed"` parses each row on its own. On this
    column it read `13-01-2024` as 13 January (month 13 being impossible)
    and `12-08-2025` as 8 December -- two orders inside one column -- and
    reported ZERO parse failures for it. `_resolve_date_column` gated its
    dd/mm-vs-mm/dd disambiguation on the failure count, so a parse that
    cannot fail always won, and the disambiguation never ran in the one
    case it exists for.

    The order is now read off the digits, which cannot be fooled this way.
    """
    dates = pd.date_range("2024-01-01", periods=600, freq="D")
    text = [d.strftime("%d-%m-%Y") for d in dates]
    parsed, order, failed = _resolve_date_column(pd.Series(text))

    assert order == "dd/mm"
    assert failed == 0
    assert parsed.is_monotonic_increasing
    assert parsed.min() == pd.Timestamp("2024-01-01")
    assert parsed.max() == pd.Timestamp("2025-08-22")
    # The scrambled reading spanned 708 days for the same 600 rows.
    assert (parsed.max() - parsed.min()).days + 1 == 600


def test_the_field_order_is_read_off_the_digits():
    # A first field above 12 can only be a day.
    assert _field_order_hint(pd.Series(["01-01-2024", "13-01-2024"])) == "dd/mm"
    # A second field above 12 can only be a day, so the first is a month.
    assert _field_order_hint(pd.Series(["01-01-2024", "01-13-2024"])) == "mm/dd"
    # Nothing breaks the tie: say so rather than guess.
    assert _field_order_hint(pd.Series(["01-02-2024", "03-04-2024"])) is None
    # The column contradicts itself; scoring gets to decide, not this.
    assert _field_order_hint(pd.Series(["13-01-2024", "01-13-2024"])) is None
    # ISO is unambiguous and must not be dragged into this at all.
    assert _field_order_hint(pd.Series(["2024-01-13", "2024-02-28"])) is None


def test_a_month_first_column_still_parses_month_first():
    dates = pd.date_range("2024-01-01", periods=400, freq="D")
    text = [d.strftime("%m/%d/%Y") for d in dates]
    parsed, order, failed = _resolve_date_column(pd.Series(text))
    assert order == "mm/dd" and failed == 0
    assert parsed.min() == pd.Timestamp("2024-01-01")
    assert parsed.max() == dates[-1]


def test_resolve_date_column_fast_path_works_on_non_monotonic_multi_series_dates():
    """Regression test: the fast-path skip of the slow dayfirst=True
    attempt used to require the WHOLE column to be monotonic. With group
    keys, the date column is many series concatenated (each one's own
    date range starting over), so it's normal for the whole column to be
    far from monotonic even though every value parses correctly and
    unambiguously -- the old monotonic gate meant this fast path never
    actually fired on realistic grouped/panel data, silently falling
    through to the pathologically slow path on every such file."""
    import time

    n_series = 50
    rows_per_series = 200  # 10,000 rows total -- big enough that a
    # regression back to the slow path would clearly blow the time budget
    dates_per_series = pd.date_range("2020-01-01", periods=rows_per_series, freq="D")
    dates = list(dates_per_series) * n_series  # NOT monotonic once concatenated
    df = pd.DataFrame({"date": [d.strftime("%Y-%m-%d") for d in dates], "units": range(len(dates))})

    started = time.monotonic()
    result = coerce_dtypes(df, "date", "units", [], [])
    elapsed = time.monotonic() - started

    assert elapsed < 5.0, f"took {elapsed:.1f}s — the fast path likely isn't firing for non-monotonic dates again"
    assert pd.api.types.is_datetime64_any_dtype(result.df["date"])
    date_entry = next(e for e in result.entries if e.column == "date")
    assert date_entry.failed == 0


# ------------------------------------------------------------- step 7: duplicates
def test_resolve_duplicates_drops_identical_rows():
    df = pd.DataFrame({"date": ["2024-01-01", "2024-01-01"], "sku": ["A", "A"], "units": [5, 5]})
    result = resolve_duplicates(df, "date", ["sku"])
    assert result.identical_dropped == 1
    assert len(result.df) == 1


def test_resolve_duplicates_aggregates_transaction_level_data():
    df = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-01", "2024-01-01"],
            "sku": ["A", "A", "A"],
            "units": [5, 3, 2],
            "price": [10.0, 12.0, 11.0],
        }
    )
    result = resolve_duplicates(df, "date", ["sku"])
    assert result.had_group_duplicates is True
    assert result.rows_after_agg == 1
    assert result.agg_plan["units"] == "sum"
    assert result.agg_plan["price"] == "mean"
    assert result.df["units"].iloc[0] == 10  # 5+3+2
    assert result.df["price"].iloc[0] == 11.0  # mean(10,12,11)


def test_resolve_duplicates_boolean_flag_defaults_to_max():
    df = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-01"],
            "sku": ["A", "A"],
            "promo": [True, False],
        }
    )
    result = resolve_duplicates(df, "date", ["sku"])
    assert result.agg_plan["promo"] == "max"
    assert bool(result.df["promo"].iloc[0]) is True


def test_resolve_duplicates_respects_agg_override():
    df = pd.DataFrame({"date": ["2024-01-01", "2024-01-01"], "sku": ["A", "A"], "units": [5, 3]})
    result = resolve_duplicates(df, "date", ["sku"], agg_overrides={"units": "mean"})
    assert result.agg_plan["units"] == "mean"
    assert result.df["units"].iloc[0] == 4.0


def test_resolve_duplicates_no_duplicates_is_a_noop():
    df = pd.DataFrame({"date": ["2024-01-01", "2024-02-01"], "sku": ["A", "A"], "units": [5, 3]})
    result = resolve_duplicates(df, "date", ["sku"])
    assert result.identical_dropped == 0
    assert result.had_group_duplicates is False
    assert len(result.df) == 2


# ------------------------------------------------------------- step 8: freq
def test_sort_index_infer_frequency_monthly_no_gaps():
    dates = pd.date_range("2024-01-01", periods=12, freq="MS")
    df = pd.DataFrame({"date": dates, "sku": ["A"] * 12, "units": range(12)})
    result = sort_index_infer_frequency(df, "date", ["sku"])
    assert result.alias == "MS"
    assert result.label == "monthly"
    assert result.is_irregular is False
    assert result.missing_periods == 0


def test_sort_index_infer_frequency_fills_gaps_as_nan():
    # 24 points -> 23 gaps; a single missing month is ~4% disagreement,
    # comfortably under the spec's "more than ~10% disagree -> irregular".
    dates = list(pd.date_range("2024-01-01", periods=24, freq="MS"))
    del dates[10]  # remove one month -> a gap
    df = pd.DataFrame({"date": dates, "sku": ["A"] * 23, "units": range(23)})
    result = sort_index_infer_frequency(df, "date", ["sku"])
    assert result.is_irregular is False
    assert result.missing_periods == 1
    assert len(result.df) == 24  # gap becomes an explicit NaN row
    assert result.df["units"].isna().sum() == 1


def test_sort_index_infer_frequency_multiple_series_independent():
    dates_a = pd.date_range("2024-01-01", periods=4, freq="MS")
    dates_b = pd.date_range("2024-01-01", periods=6, freq="MS")
    df = pd.concat(
        [
            pd.DataFrame({"date": dates_a, "sku": "A", "units": range(4)}),
            pd.DataFrame({"date": dates_b, "sku": "B", "units": range(6)}),
        ],
        ignore_index=True,
    )
    result = sort_index_infer_frequency(df, "date", ["sku"])
    assert len(result.df) == 10  # 4 + 6, no cross-series gap-filling
    assert result.missing_periods == 0


def test_sort_index_infer_frequency_irregular_flagged():
    # wildly inconsistent gaps -> should NOT asfreq
    dates = pd.to_datetime(["2024-01-01", "2024-01-03", "2024-03-01", "2024-03-02", "2024-09-01"])
    df = pd.DataFrame({"date": dates, "units": range(5)})
    result = sort_index_infer_frequency(df, "date", [])
    assert result.is_irregular is True
    assert result.alias is None


def test_sort_index_infer_frequency_override_forces_alias():
    dates = pd.date_range("2024-01-01", periods=5, freq="MS")
    df = pd.DataFrame({"date": dates, "units": range(5)})
    result = sort_index_infer_frequency(df, "date", [], freq_override="MS")
    assert result.alias == "MS"
    assert result.is_irregular is False


# ------------------------------------------------------------- step 9: truncate
def test_truncate_drops_partial_current_month():
    dates = pd.date_range("2024-01-01", periods=9, freq="MS")  # last = Sep 2024
    df = pd.DataFrame({"date": dates, "units": range(9)})
    now = pd.Timestamp("2024-09-11")  # 11 days into September
    result = truncate_incomplete_period(df, "date", [], alias="MS", now=now)
    assert result.applied is True
    assert result.rows_after == 8
    assert result.last_usable_period == "Aug 2024"
    assert 30 < result.elapsed_pct < 40


def test_truncate_noop_when_last_period_already_complete():
    dates = pd.date_range("2024-01-01", periods=3, freq="MS")  # last = Mar 2024
    df = pd.DataFrame({"date": dates, "units": range(3)})
    now = pd.Timestamp("2024-09-11")  # long after March ended
    result = truncate_incomplete_period(df, "date", [], alias="MS", now=now)
    assert result.applied is False
    assert result.rows_after == 3


def test_truncate_respects_toggle_off():
    dates = pd.date_range("2024-01-01", periods=9, freq="MS")
    df = pd.DataFrame({"date": dates, "units": range(9)})
    now = pd.Timestamp("2024-09-11")
    result = truncate_incomplete_period(df, "date", [], alias="MS", truncate=False, now=now)
    assert result.applied is False
    assert result.rows_after == 9


def test_truncate_noop_when_irregular():
    df = pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2024-03-01"]), "units": [1, 2]})
    result = truncate_incomplete_period(df, "date", [], alias=None)
    assert result.applied is False
    assert "irregular" in result.reason


# ------------------------------------------------------------- full pipeline
def test_run_cleaning_pipeline_end_to_end():
    rows = []
    for sku in ["A-100", "B-220"]:
        for region in ["West", "East"]:
            for m in pd.date_range("2024-01-01", periods=20, freq="MS"):
                rows.append(
                    {
                        "date": m.strftime("%Y-%m-%d"),
                        "sku": sku,
                        "region": region,
                        "units": "100",
                        "price": "$4.99",
                        "promo": "N",
                    }
                )
    df = pd.DataFrame(rows)
    report = run_cleaning_pipeline(df, "date", "units", ["sku", "region"], ["price", "promo"])
    assert report.outstanding == 0
    assert report.duplicates.identical_dropped == 0
    assert pd.api.types.is_bool_dtype(report.coercion.df["promo"])
    assert isinstance(report.coercion.df["sku"].dtype, pd.CategoricalDtype)
    assert report.frequency.alias == "MS"
    assert len(report.final_df) > 0


def test_run_cleaning_pipeline_only_keeps_confirmed_columns():
    df = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-02-01"],
            "units": ["1", "2"],
            "junk_ignored_col": ["x", "y"],
        }
    )
    report = run_cleaning_pipeline(df, "date", "units", [], [])
    assert "junk_ignored_col" not in report.final_df.columns


# ------------------------------------------------------------- perf / scale
def test_large_single_series_frequency_stays_fast():
    """A single ungrouped series with ~100k mostly-unique hourly timestamps
    used to hang: recent_bars did a groupby(date).apply(...) over every
    period in the file. It must now finish quickly regardless of size."""
    import time

    n = 100_000
    dates = pd.date_range("2015-01-01", periods=n, freq="h")
    df = pd.DataFrame({"date": dates, "units": range(n)})

    started = time.monotonic()
    result = sort_index_infer_frequency(df, "date", [])
    elapsed = time.monotonic() - started

    assert elapsed < 5.0, f"took {elapsed:.1f}s — recent_bars is likely iterating every period again"
    assert result.alias == "h"
    assert result.is_irregular is False
    assert len(result.recent_bars) == 9
    assert all(result.recent_bars)  # fully dense series -> every recent bar present


def test_coerce_numeric_series_stays_fast_at_scale():
    import time

    n = 200_000
    values = [f"${i}.50" for i in range(n)]
    started = time.monotonic()
    numeric, failed, attempted = coerce_numeric_series(pd.Series(values))
    elapsed = time.monotonic() - started

    assert elapsed < 3.0, f"took {elapsed:.1f}s — numeric coercion regressed to a per-cell Python loop"
    assert failed == 0
    assert attempted == n
    assert numeric.iloc[0] == 0.50
    assert numeric.iloc[-1] == float(n - 1) + 0.50


def test_bad_sentinel_date_does_not_blow_up_asfreq():
    """A single far-future sentinel date (e.g. a "no end date" placeholder)
    on an hourly-cadence series must not make asfreq try to materialize a
    hundred-million-row date range (24 real points don't establish "hourly"
    on their own at ~500k-period threshold, so use a base cadence + span
    that's unambiguously hourly and unambiguously over the cap)."""
    import time

    dates = list(pd.date_range("2024-01-01", periods=48, freq="h"))
    dates.append(pd.Timestamp("9999-12-31"))  # the bad sentinel
    df = pd.DataFrame({"date": dates, "units": range(49)})

    started = time.monotonic()
    result = sort_index_infer_frequency(df, "date", [])
    elapsed = time.monotonic() - started

    assert elapsed < 5.0, f"took {elapsed:.1f}s — the sentinel date likely triggered a huge date_range"
    assert result.alias == "h"
    assert result.oversized_groups_skipped == 1
    assert len(result.df) == 49  # left as-is, not reindexed across ~70 million hours


def test_resolve_date_column_stays_fast_on_unambiguous_iso_dates():
    """Regression test: dayfirst=True through pd.to_datetime was observed to
    be 100x+ slower than dayfirst=False on identical, unambiguous ISO-8601
    data (a reproducible environment/pandas quirk, not a data problem).
    Unambiguous data must resolve using dayfirst=False alone, never paying
    that cost."""
    import time

    n = 100_000
    dates = pd.date_range("2015-01-01", periods=n, freq="h").strftime("%Y-%m-%d %H:%M:%S")
    series = pd.Series(dates)

    started = time.monotonic()
    parsed, label, failed = _resolve_date_column(series)
    elapsed = time.monotonic() - started

    assert elapsed < 5.0, f"took {elapsed:.1f}s — unambiguous ISO dates shouldn't need the dayfirst=True path"
    assert label == "mm/dd"
    assert failed == 0
    assert parsed.is_monotonic_increasing


# ------------------------------- a column where every row reads both ways
def test_a_day_first_monthly_column_is_not_read_as_daily():
    """The whole column is ambiguous: `01-02-2010` for 1 February has
    nothing above 12 in it, so the digits cannot settle the order. The
    fast path used to answer "mm/dd" without trying the other reading,
    turning twelve monthly periods into twelve consecutive days in
    January -- and the cadence probe then called the file daily, which is
    what a model would have been trained on.
    """
    months = pd.date_range("2010-01-01", periods=180, freq="MS")
    column = pd.Series(months.strftime("%d-%m-%Y"))

    assert date_field_order(column) == "dd/mm"
    parsed = parse_date_series(column)
    assert list(parsed) == list(months)
    assert parsed.diff().dropna().median() >= pd.Timedelta(days=28)


def test_the_same_column_written_month_first_still_reads_month_first():
    months = pd.date_range("2010-01-01", periods=180, freq="MS")
    column = pd.Series(months.strftime("%m-%d-%Y"))
    assert date_field_order(column) == "mm/dd"
    assert list(parse_date_series(column)) == list(months)


def test_an_ambiguous_daily_column_is_unharmed_in_either_order():
    """The tie-break must not invent a preference where both readings are
    equally regular -- a daily run of first-days-of-month is the one case
    where the two are genuinely indistinguishable, and everything else
    daily has a row above 12 to settle it."""
    days = pd.date_range("2022-01-01", periods=400, freq="D")
    assert list(parse_date_series(pd.Series(days.strftime("%d-%m-%Y")))) == list(days)
    assert list(parse_date_series(pd.Series(days.strftime("%m-%d-%Y")))) == list(days)


def test_iso_columns_do_not_pay_for_the_tie_break():
    """ISO cannot be read two ways, so it must keep the fast path: the
    slow dayfirst parse is 100x on large columns."""
    stamps = pd.date_range("2015-01-01", periods=50_000, freq="h")
    column = pd.Series(stamps.strftime("%Y-%m-%d %H:%M:%S"))
    started = time.monotonic()
    parsed = parse_date_series(column)
    assert time.monotonic() - started < 5.0
    assert list(parsed[:3]) == list(stamps[:3])


def test_the_tie_break_decides_on_a_sample_not_the_whole_column():
    """Correctness cannot cost a minute on a long file: the decision is
    made on AMBIGUITY_SAMPLE rows, then the column is parsed once."""
    months = pd.date_range("1900-01-01", periods=1200, freq="MS")
    column = pd.Series(list(months.strftime("%d-%m-%Y")) * 50)  # 60k ambiguous rows
    started = time.monotonic()
    order = date_field_order(column)
    elapsed = time.monotonic() - started
    assert order == "dd/mm"
    assert elapsed < 15.0, f"the tie-break took {elapsed:.1f}s on 60k rows"


def test_the_tie_break_survives_panel_data_where_every_date_repeats():
    """Grouped data is many series concatenated, so the same timestamp
    appears once per series and the column is nowhere near monotonic.
    The reading is decided on the shape of the DISTINCT dates, which is
    what makes that harmless."""
    months = pd.date_range("2012-01-01", periods=60, freq="MS")
    stores = [pd.Series(months.strftime("%d-%m-%Y")) for _ in range(40)]
    column = pd.concat(stores, ignore_index=True)     # 2,400 rows, 60 distinct dates
    assert date_field_order(column) == "dd/mm"
    assert parse_date_series(column).max() == months[-1]


# ------------------------------- rebuilding a series must not empty it out
def test_a_month_end_series_keeps_every_value():
    """The worst bug this file has carried: step 8 rebuilt the series on
    the cadence's grid, the cadence's alias was MS, and a month-end file's
    dates are on none of those days. 60 rows of real data came back as 59
    rows of NaN, and the "periods inserted" count read -1."""
    dates = pd.date_range("2020-01-31", periods=60, freq="ME")
    df = pd.DataFrame({"date": dates, "value": np.arange(60, dtype=float)})
    result = sort_index_infer_frequency(df, "date", [])
    assert result.alias == "ME"
    assert len(result.df) == 60
    assert int(result.df["value"].notna().sum()) == 60


def test_a_monthly_series_dated_mid_month_keeps_every_value():
    """Neither MS nor ME passes through the 15th. Better to leave the
    series on its own timestamps than to rebuild it into nothing."""
    dates = pd.to_datetime([f"{y}-{m:02d}-15" for y in range(2020, 2025) for m in range(1, 13)])
    df = pd.DataFrame({"date": dates, "value": np.arange(len(dates), dtype=float)})
    result = sort_index_infer_frequency(df, "date", [])
    assert len(result.df) == len(dates)
    assert int(result.df["value"].notna().sum()) == len(dates)


def test_a_gap_is_still_filled_when_the_grid_does_pass_through():
    dates = pd.date_range("2020-01-01", periods=60, freq="MS").delete([20, 21, 22])
    df = pd.DataFrame({"date": dates, "value": np.arange(len(dates), dtype=float)})
    result = sort_index_infer_frequency(df, "date", [])
    assert len(result.df) == 60
    assert int(result.df["value"].notna().sum()) == 57


# ------------------------- a column that mixes ISO with a day-first format
def _mixed_iso_and_dayfirst():
    """Four months of daily dates, most ISO, every fifth re-keyed
    dd/mm/yyyy -- the shape a legacy export produces when part of the file
    was typed by hand."""
    days = pd.date_range("2021-01-01", periods=120, freq="D")
    return pd.Series([
        d.strftime("%d/%m/%Y") if i % 5 == 3 else d.strftime("%Y-%m-%d")
        for i, d in enumerate(days)
    ]), days


def test_a_mixed_format_column_does_not_read_its_iso_rows_day_first():
    """pandas applies `dayfirst=True` to ISO-8601 strings too, so
    `2021-04-01` comes back as 4 January. The exemption used to require
    the WHOLE column to be ISO, which is the easy case -- a column mixing
    the two shapes failed that test and had the day-first reading applied
    to the one format that cannot be ambiguous. On a real 4-year daily
    file that moved several hundred values onto the wrong date and
    invented 122 duplicate timestamps, with nothing on screen to say so."""
    text, days = _mixed_iso_and_dayfirst()
    parsed, order, failed = _resolve_date_column(text)
    assert order == "dd/mm"          # the slash rows really are day-first
    assert failed == 0
    # Every row lands on the day it names, in both formats.
    assert list(parsed) == list(days)
    # ... and therefore no timestamp is invented twice.
    assert parsed.nunique() == len(days)


def test_an_all_iso_column_is_still_exempt_when_the_order_says_day_first():
    text = pd.Series([d.strftime("%Y-%m-%d")
                      for d in pd.date_range("2021-01-01", periods=60, freq="D")])
    parsed = parse_date_series(text)
    assert parsed.iloc[3] == pd.Timestamp("2021-01-04")
    assert parsed.is_monotonic_increasing


def test_a_pure_day_first_column_is_untouched_by_the_iso_exemption():
    days = pd.date_range("2021-01-01", periods=90, freq="D")
    parsed, order, failed = _resolve_date_column(
        pd.Series([d.strftime("%d/%m/%Y") for d in days]))
    assert order == "dd/mm" and failed == 0
    assert list(parsed) == list(days)


# ------------------------------- a flag column that carries a missing marker
def test_a_flag_column_with_a_missing_marker_is_still_a_flag():
    """A 0/1 promo column carrying a single `-` alongside NULL and N/A read
    as three distinct values, failed the cardinality gate, and stayed
    numeric -- so step 7 aggregated duplicate timestamps with `sum`, and a
    day holding two promo=1 rows came out as promo = 2. A binary indicator
    cannot take that value, and it went to the model as a regressor."""
    raw = pd.Series(["0", "1", "-", None, "N/A", "1", "0"])
    flags = try_boolean_series(raw)
    assert flags is not None
    assert list(flags[[0, 1, 5, 6]]) == [False, True, True, False]
    assert flags[[2, 3, 4]].isna().all()


def test_duplicate_days_do_not_add_a_flag_together():
    df = pd.DataFrame({
        "date": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-03"],
        "value": ["10", "20", "30", "40"],
        "promo": ["1", "1", "0", "-"],
    })
    report = run_cleaning_pipeline(df, "date", "value", [], ["promo"])
    assert report.duplicates.agg_plan["promo"] == "max"
    assert report.duplicates.agg_plan["value"] == "sum"
    out = report.frequency.df.set_index("date")
    assert out.loc[pd.Timestamp("2024-01-01"), "value"] == 30    # sales do add
    assert bool(out.loc[pd.Timestamp("2024-01-01"), "promo"]) is True   # the flag does not


def test_a_continuous_column_is_not_mistaken_for_a_flag():
    prices = pd.Series([str(round(9.5 + i * 0.37, 2)) for i in range(200)])
    assert try_boolean_series(prices) is None
    assert try_boolean_series(pd.Series(["0", "1", "2", "3"])) is None


# ------------------------------------------- a torture-file date column
def test_a_mixed_timezone_column_does_not_raise():
    """One stamp carrying `+05:30` among naive ones made
    `pd.to_datetime(..., format="mixed")` raise `Mixed timezones detected`
    -- through `errors="coerce"`, so it reached the user as a 500 on
    upload rather than as an unparsed column."""
    text = pd.Series(
        [d.strftime("%Y-%m-%d") for d in pd.date_range("2021-01-01", periods=40)]
        + ["2021-02-10T00:00:00+05:30"])
    parsed = parse_date_series(text)
    assert parsed.notna().all()
    # The wall clock is kept: normalising to UTC would move this row to
    # 18:30 the previous day, off the daily grid every other row sits on.
    assert parsed.iloc[-1] == pd.Timestamp("2021-02-10")


def test_a_column_mixing_both_field_orders_says_so():
    """`_field_order_hint` already detected the contradiction and returned
    None so scoring could pick one. The note shown to the user then read
    "mm/dd chosen (monotonic, consistent spacing)" -- claiming a
    consistency the column demonstrably does not have."""
    from ingest.clean import field_order_evidence

    text = pd.Series(["21/01/2021",     # can only be day-first
                      "01/23/2021",     # can only be month-first
                      "05/06/2021"])    # genuinely ambiguous
    assert field_order_evidence(text) == (1, 1)
    assert _field_order_hint(text) is None

    df = pd.DataFrame({
        "date": ["2021-01-0{}".format(i) for i in range(1, 10)] + ["21/01/2021", "01/23/2021"],
        "value": [str(i) for i in range(11)],
    })
    report = run_cleaning_pipeline(df, "date", "value", [], [])
    note = next(e.note for e in report.coercion.entries if e.role == "date")
    assert "mixes both orders" in note
    assert "1 rows can only be day-first" in note
    assert "1 can only be month-first" in note


def test_a_consistent_column_keeps_its_plain_note():
    df = pd.DataFrame({
        "date": [d.strftime("%d/%m/%Y") for d in pd.date_range("2021-01-01", periods=40)],
        "value": [str(i) for i in range(40)],
    })
    report = run_cleaning_pipeline(df, "date", "value", [], [])
    note = next(e.note for e in report.coercion.entries if e.role == "date")
    assert "mixes both orders" not in note
    assert "a field above 12 can only be a day" in note


def test_a_flag_spelled_several_ways_is_still_a_flag():
    """Promo_Flag carried 0, 1, N, Y, no, yes, TRUE, FALSE and a bare `-`.
    Every one of those is in the boolean vocabulary, but the gate required
    at most TWO distinct spellings -- so the column became a 9-valued
    group key, which would have shredded the series into nine."""
    raw = pd.Series(["0", "1", "N", "Y", "no", "yes", "TRUE", "FALSE", "-", None])
    flags = try_boolean_series(raw)
    assert flags is not None
    assert list(flags[[0, 2, 4, 7]]) == [False, False, False, False]
    assert list(flags[[1, 3, 5, 6]]) == [True, True, True, True]
    assert flags[[8, 9]].isna().all()
