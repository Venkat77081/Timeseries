"""Unit tests for the Phase A ingest pipeline (chats/chat1.md, steps 1-5)."""
import json
import sys
import textwrap
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest import (
    compute_series_stats,
    detect_format,
    evaluate_gate,
    infer_roles,
    infer_seasonal_period,
    read_dataframe,
    sniff_delimiter,
)
from ingest.parse import header_guess_from_rows


# --------------------------------------------------------------- step 1
def test_detect_format_by_extension_when_signature_agrees(tmp_path):
    p = tmp_path / "data.csv"
    p.write_text("date,units\n2024-01-01,5\n")
    d = detect_format(p, "data.csv")
    assert d.format == "delimited"
    assert not d.extension_mismatch


def test_detect_format_xlsx_signature_overrides_csv_extension(tmp_path):
    real_xlsx = tmp_path / "real.xlsx"
    pd.DataFrame({"a": [1, 2]}).to_excel(real_xlsx, index=False, engine="openpyxl")
    mislabeled = tmp_path / "mislabeled.csv"
    mislabeled.write_bytes(real_xlsx.read_bytes())

    d = detect_format(mislabeled, "mislabeled.csv")
    assert d.format == "xlsx"
    assert d.extension_mismatch
    assert "Excel" in d.warnings[0]


def test_detect_format_legacy_xls_signature(tmp_path):
    p = tmp_path / "old.xls"
    p.write_bytes(b"\xd0\xcf\x11\xe0" + b"\x00" * 20)
    assert detect_format(p, "old.xls").format == "xls"


def test_detect_format_parquet_signature(tmp_path):
    p = tmp_path / "data.parquet"
    pd.DataFrame({"a": [1, 2]}).to_parquet(p)
    assert detect_format(p, "data.parquet").format == "parquet"


def test_detect_format_json_by_first_char(tmp_path):
    p = tmp_path / "export.json"
    p.write_text('  \n{"data": [1,2,3]}')
    assert detect_format(p, "export.json").format == "json"


def test_detect_format_defaults_to_delimited(tmp_path):
    p = tmp_path / "notes.txt"
    p.write_text("just some plain text, comma separated\nrow2,val2\n")
    assert detect_format(p, "notes.txt").format == "delimited"


# --------------------------------------------------------------- step 2
def test_sniff_delimiter_tab():
    sample = "date\tsku\tunits\n2024-01-01\tA-1\t5\n2024-02-01\tA-1\t6\n"
    g = sniff_delimiter(sample)
    assert g.delimiter == "\t"


def test_sniff_delimiter_semicolon():
    sample = "date;sku;units\n2024-01-01;A-1;5\n2024-02-01;A-1;6\n"
    assert sniff_delimiter(sample).delimiter == ";"


def test_header_guess_skips_junk_rows():
    rows = [
        ['"Monthly export"'],
        ['"generated 2026-08-01"'],
        [],
        ["date", "sku", "units"],
        ["2024-01-01", "A-1", "5"],
        ["2024-02-01", "A-1", "6"],
    ]
    g = header_guess_from_rows(rows)
    assert g.header_row == 3
    assert g.junk_rows == 3


def test_header_guess_no_junk_rows():
    rows = [["date", "units"], ["2024-01-01", "5"], ["2024-02-01", "6"]]
    g = header_guess_from_rows(rows)
    assert g.header_row == 0


def test_header_guess_not_confused_by_missing_values_in_early_data_rows():
    """Regression test: an empty cell in a data row still has a field there
    (the delimiter is present) — counting only non-empty cells used to
    treat that row as if it had fewer columns, misdetecting the header on
    any realistic file where early rows happen to have a blank value."""
    rows = [
        ["date", "sku", "units", "price"],
        ["2024-01-01", "A-1", "100", "4.50"],
        ["2024-02-01", "A-1", "101", "4.55"],
        ["2024-03-01", "A-1", "102", ""],  # missing price -- still 4 fields
        ["2024-04-01", "A-1", "103", "4.65"],
        ["2024-05-01", "A-1", "104", ""],
        ["2024-06-01", "A-1", "105", ""],
    ]
    g = header_guess_from_rows(rows)
    assert g.header_row == 0
    assert g.junk_rows == 0


# --------------------------------------------------------------- step 3
def test_read_dataframe_delimited_skips_header_offset(tmp_path):
    p = tmp_path / "sales.csv"
    p.write_text('"junk line"\n\ndate,units\n2024-01-01,5\n2024-02-01,6\n')
    result = read_dataframe(p, "delimited", encoding="utf-8", delimiter=",", header_row=2)
    assert list(result.df.columns) == ["date", "units"]
    assert len(result.df) == 2
    assert result.df["units"].tolist() == ["5", "6"]


def test_read_dataframe_delimited_stays_fast_at_scale(tmp_path):
    """Regression test: read_dataframe used engine='python' for every
    delimited read, which is dramatically slower than the default C
    engine (tens of seconds vs ~1s at a few hundred thousand rows) and
    was never actually needed -- every delimiter offered is a single
    character, and encoding_errors/on_bad_lines are both C-engine
    compatible."""
    import time

    n = 200_000
    p = tmp_path / "big.csv"
    lines = ["date,units,price"] + [f"2024-01-01,{i},{i}.5" for i in range(n)]
    p.write_text("\n".join(lines))

    started = time.monotonic()
    result = read_dataframe(p, "delimited", encoding="utf-8", delimiter=",", header_row=0)
    elapsed = time.monotonic() - started

    assert elapsed < 5.0, f"took {elapsed:.1f}s — likely back on engine='python'"
    assert len(result.df) == n


def test_read_dataframe_picks_sheet_with_most_rows(tmp_path):
    p = tmp_path / "book.xlsx"
    with pd.ExcelWriter(p, engine="openpyxl") as writer:
        pd.DataFrame({"a": [1]}).to_excel(writer, sheet_name="Notes", index=False)
        pd.DataFrame({"date": ["2024-01-01"] * 10, "units": range(10)}).to_excel(
            writer, sheet_name="Data", index=False
        )
    result = read_dataframe(p, "xlsx", header_row=0)
    assert result.chosen_sheet == "Data"
    assert len(result.df) == 10


def test_read_dataframe_json_normalize_nested_records(tmp_path):
    p = tmp_path / "export.json"
    p.write_text(json.dumps({"data": [{"date": "2024-01-01", "units": 5}, {"date": "2024-02-01", "units": 6}]}))
    result = read_dataframe(p, "json")
    assert set(result.df.columns) == {"date", "units"}
    assert len(result.df) == 2


def test_read_dataframe_parquet(tmp_path):
    p = tmp_path / "data.parquet"
    pd.DataFrame({"date": pd.date_range("2024-01-01", periods=5), "units": range(5)}).to_parquet(p)
    result = read_dataframe(p, "parquet")
    assert len(result.df) == 5


# --------------------------------------------------------------- step 4
def test_gate_rejects_below_floor():
    df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=5), "units": range(5)})
    result = evaluate_gate(df, seasonal_period=12)
    assert not result.passed
    assert result.floor == 24
    assert "24" in result.message


def test_gate_rejects_fewer_than_two_columns():
    df = pd.DataFrame({"units": range(30)})
    result = evaluate_gate(df, seasonal_period=12)
    assert not result.passed
    checks = {c.key: c.passed for c in result.checks}
    assert checks["min_columns"] is False


def test_gate_rejects_all_null():
    df = pd.DataFrame({"date": [None] * 30, "units": [None] * 30})
    result = evaluate_gate(df, seasonal_period=12)
    assert not result.passed
    checks = {c.key: c.passed for c in result.checks}
    assert checks["not_all_null"] is False


def test_gate_passes_above_floor():
    df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=30), "units": range(30)})
    result = evaluate_gate(df, seasonal_period=12)
    assert result.passed
    assert result.message == ""


def test_gate_floor_is_max_of_10_and_2m():
    df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=12), "units": range(12)})
    # m=1 -> floor should be max(10, 2) = 10, so 12 rows passes
    result = evaluate_gate(df, seasonal_period=1)
    assert result.floor == 10
    assert result.passed


# --------------------------------------------------------------- step 5
def _sample_df():
    rows = []
    for sku in ["A-100", "B-200"]:
        for region in ["West", "East"]:
            for i in range(20):
                rows.append(
                    {
                        "date": f"2024-{(i % 12) + 1:02d}-01",
                        "sku": sku,
                        "region": region,
                        "units": 100 + i,
                        "price": 4.99,
                        "promo": i % 2,
                    }
                )
    return pd.DataFrame(rows).astype(str)


def test_infer_roles_picks_date_target_group_regressor():
    df = _sample_df()
    result = infer_roles(df)
    assert result.date_column == "date"
    assert result.target_column == "units"
    assert set(result.group_keys) == {"sku", "region"}
    assert "price" in result.regressors


def test_infer_roles_date_confidence_reported():
    df = _sample_df()
    result = infer_roles(df)
    date_col = next(c for c in result.columns if c.name == "date")
    assert date_col.confidence is not None
    assert date_col.confidence >= 95.0


def test_infer_roles_low_parse_rate_column_not_chosen_as_date():
    df = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-02-01", "2024-03-01", "not-a-date", "also-not"],
            "notes": ["x"] * 5,
            "units": [1, 2, 3, 4, 5],
        }
    )
    result = infer_roles(df)
    # 3/5 = 60% parse rate, below the 95% threshold -> no confident date column
    assert result.date_column is None


def test_a_day_first_date_column_is_suggested_as_the_date_column():
    """Regression test: a file whose date column is plain dd-mm-yyyy was
    offered to the user with role "Ignore".

    pandas infers `%m-%d-%Y` from the first value of `01-01-2024` and then
    returns NaT for every row whose day exceeds 12 -- 360 of 600 rows on
    the reported file, a 0.40 parse rate, comfortably under the 0.95
    threshold. A column literally named `date`, holding nothing but
    dates, was not a date.
    """
    from ingest.roles import _date_parse_rate

    dates = pd.date_range("2024-01-01", periods=600, freq="D")
    df = pd.DataFrame({
        "date": [d.strftime("%d-%m-%Y") for d in dates],
        "sales": [500.0 + i * 0.1 for i in range(600)],
    })
    assert _date_parse_rate(df["date"]) == 1.0

    result = infer_roles(df)
    assert result.date_column == "date"
    assert result.target_column == "sales"
    # And the cadence follows from reading the dates correctly: daily, so
    # the weekly period -- not the m=12 fallback used when no cadence is
    # known, which on daily data would mean 12 days and mean nothing.
    assert result.frequency_label == "daily"
    assert result.suggested_seasonal_period == 7


def test_date_parse_rate_correctly_rejects_currency_strings():
    """Regression test: a column of currency-formatted strings measured
    ~9s alone at ~400k rows under the old always-parse approach, because
    pandas' date parser falls back to slow per-element dateutil parsing
    on values it can't confidently match to one format -- and dateutil is
    pathologically slow on some non-date strings, not just slow in
    general. The rate must still come out at 0, just quickly."""
    import time
    from ingest.roles import _date_parse_rate

    n = 50_000
    prices = pd.Series([f"${(i % 500) + 0.99}" for i in range(n)])
    started = time.monotonic()
    rate = _date_parse_rate(prices)
    elapsed = time.monotonic() - started

    assert rate == 0.0
    assert elapsed < 2.0, f"took {elapsed:.1f}s — the sample pre-check likely isn't short-circuiting"


def test_infer_roles_stays_fast_with_many_non_date_columns():
    """Regression test: infer_roles calls _date_parse_rate once per
    column, so a file with several non-date columns used to pay the slow
    per-element dateutil fallback repeatedly -- multiplying an already
    slow per-column cost by the column count."""
    import time

    n = 100_000
    df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="h").strftime("%Y-%m-%d %H:%M:%S"),
            "units": range(n),
            "price": [f"${(i % 200) + 0.5}" for i in range(n)],
            "region": [f"R{i % 5}" for i in range(n)],
            "notes": [f"note-{i % 37}" for i in range(n)],
        }
    )
    started = time.monotonic()
    result = infer_roles(df)
    elapsed = time.monotonic() - started

    assert elapsed < 5.0, f"took {elapsed:.1f}s — per-column date detection is likely slow again"
    assert result.date_column == "date"


def test_infer_roles_percent_and_currency_strings_are_regressors_not_group_keys():
    """Regression test: a "13%"/"$20.00"-style numeric column fails plain
    pd.to_numeric and used to fall through to the low-cardinality-string
    bucket, getting suggested as a *group key* instead of a regressor —
    harmless with one such column, but a realistic file can have several,
    and each one multiplies the number of distinct groups downstream."""
    n = 200
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n).astype(str),
            "store": [f"S{i % 4}" for i in range(n)],
            "units": range(n),
            "price": [f"${(i % 50) + 0.99}" for i in range(n)],
            "discount_pct": [f"{i % 30}%" for i in range(n)],
        }
    )
    result = infer_roles(df)
    assert result.group_keys == ["store"]
    assert "price" in result.regressors
    assert "discount_pct" in result.regressors


def test_infer_roles_string_boolean_flags_are_regressors_not_group_keys():
    """Regression test: Y/N, yes/no, True/False, T/F columns are flags,
    but only numeric 0/1 flags were ever checked -- a string-valued flag
    column fell into the "low-cardinality string" group-key bucket
    instead. A file with several flag columns (common at 15+ columns)
    turned this into a combinatorial explosion of tiny groups."""
    n = 200
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n).astype(str),
            "store": [f"S{i % 4}" for i in range(n)],
            "units": range(n),
            "holiday_flag": ["Y" if i % 10 == 0 else "N" for i in range(n)],
            "stock_status": ["True" if i % 3 == 0 else "False" for i in range(n)],
            "clearance": ["yes" if i % 7 == 0 else "no" for i in range(n)],
        }
    )
    result = infer_roles(df)
    assert result.group_keys == ["store"]
    for flag_col in ("holiday_flag", "stock_status", "clearance"):
        assert flag_col in result.regressors
        info = next(c for c in result.columns if c.name == flag_col)
        assert info.is_flag is True
        assert info.suggested_role == "regressor"


def test_infer_roles_stays_fast_with_many_flag_and_percent_columns():
    """Regression test: infer_roles used to call plain pd.to_numeric on
    every column with no short-circuit, and the group-key misclassification
    above meant a realistic file with several flag/percent columns (common
    at 15+ columns) could also multiply groupby cost downstream. This
    checks role inference alone stays fast on a wide, large file."""
    import time

    n = 100_000
    rng_mod = [3, 7, 11, 13]
    df = pd.DataFrame(
        {
            "date": pd.date_range("2022-01-01", periods=n, freq="h").strftime("%Y-%m-%d %H:%M:%S"),
            "store": [f"S{i % 50}" for i in range(n)],
            "units": range(n),
            "price": [f"${(i % 200) + 0.5}" for i in range(n)],
            "discount_pct": [f"{i % 30}%" for i in range(n)],
            "holiday_flag": ["Y" if i % rng_mod[0] == 0 else "N" for i in range(n)],
            "promo": ["yes" if i % rng_mod[1] == 0 else "no" for i in range(n)],
            "stock_status": ["True" if i % rng_mod[2] == 0 else "False" for i in range(n)],
            "clearance": ["T" if i % rng_mod[3] == 0 else "F" for i in range(n)],
        }
    )
    started = time.monotonic()
    result = infer_roles(df)
    elapsed = time.monotonic() - started

    assert elapsed < 8.0, f"took {elapsed:.1f}s — numeric/flag detection is likely slow again"
    assert result.group_keys == ["store"]


def test_compute_series_stats_counts_groups_and_lengths():
    df = _sample_df()
    stats = compute_series_stats(df, "date", ["sku", "region"], floor=24)
    assert stats.n_series == 4
    assert stats.total_rows == 80
    assert stats.longest == 20
    assert stats.shortest == 20
    assert stats.below_floor == 4  # all 4 series have 20 rows, below floor of 24


def test_compute_series_stats_no_group_keys_is_single_series():
    df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=10).astype(str), "units": range(10)})
    stats = compute_series_stats(df, "date", [], floor=10)
    assert stats.n_series == 1
    assert stats.total_rows == 10


# ------------------------------------------------- step 5: datetime / cadence
def test_infer_roles_flags_time_of_day_as_datetime():
    df = pd.DataFrame(
        {
            "time": pd.date_range("1980-01-01", periods=48, freq="h").strftime("%Y-%m-%dT%H:%M"),
            "units": range(48),
        }
    )
    result = infer_roles(df)
    date_col = next(c for c in result.columns if c.name == "time")
    assert date_col.kind == "datetime"
    assert date_col.has_time is True
    assert date_col.frequency_label == "hourly"
    assert result.has_time is True
    assert result.frequency_label == "hourly"
    assert result.suggested_seasonal_period == 24


def test_infer_roles_calendar_date_is_not_datetime():
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=24, freq="MS").strftime("%Y-%m-%d"),
            "units": range(24),
        }
    )
    result = infer_roles(df)
    date_col = next(c for c in result.columns if c.name == "date")
    assert date_col.kind == "date"
    assert date_col.has_time is False
    assert date_col.frequency_label == "monthly"
    assert result.suggested_seasonal_period == 12


def test_infer_roles_datetime_with_midnight_only_is_not_flagged_has_time():
    # every timestamp happens to fall exactly at midnight -> no real time-of-day signal
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=10, freq="D").strftime("%Y-%m-%dT00:00:00"),
            "units": range(10),
        }
    )
    result = infer_roles(df)
    date_col = next(c for c in result.columns if c.name == "date")
    assert date_col.has_time is False
    assert date_col.frequency_label == "daily"


def test_infer_seasonal_period_hourly():
    df = pd.DataFrame(
        {
            "time": pd.date_range("2024-01-01", periods=72, freq="h").strftime("%Y-%m-%dT%H:%M"),
            "units": range(72),
        }
    )
    freq = infer_seasonal_period(df)
    assert freq is not None
    assert freq.label == "hourly"
    assert freq.has_time is True
    assert freq.suggested_m == 24


def test_infer_seasonal_period_weekly():
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=20, freq="7D").strftime("%Y-%m-%d"),
            "units": range(20),
        }
    )
    freq = infer_seasonal_period(df)
    assert freq is not None
    assert freq.label == "weekly"
    assert freq.suggested_m == 52


def test_infer_seasonal_period_none_without_a_date_column():
    df = pd.DataFrame({"a": ["x", "y", "z"], "b": [1, 2, 3]})
    assert infer_seasonal_period(df) is None


def test_infer_seasonal_period_repeated_dates_across_groups_still_detected(_sample_df=None):
    # Same calendar date repeats across multiple grouping keys (sku x region) —
    # frequency inference dedupes to unique timestamps first, so cadence is
    # still read correctly off the underlying (monthly) series.
    rows = []
    for sku in ["A", "B", "C"]:
        for m in pd.date_range("2024-01-01", periods=12, freq="MS"):
            rows.append({"date": m.strftime("%Y-%m-%d"), "sku": sku, "units": 1})
    df = pd.DataFrame(rows)
    freq = infer_seasonal_period(df)
    assert freq is not None
    assert freq.label == "monthly"


def test_a_mixed_format_date_column_is_not_offered_as_ignore():
    """pandas infers ONE format from the first value, so a file mixing
    `2021-01-03` with `04/01/2021` scores by whichever shape comes first
    -- 0.33 on a real legacy export. The retry under `format="mixed"` was
    gated at `0.5 <= rate`, so it never ran, and a column literally named
    "date", every value of which parses, was suggested as "Ignore". The
    wizard could not proceed at all: there was no date column to pick."""
    from ingest.roles import _date_parse_rate, infer_roles

    days = pd.date_range("2021-01-01", periods=300, freq="D")
    text = [d.strftime("%d/%m/%Y") if i % 3 == 0 else d.strftime("%Y-%m-%d")
            for i, d in enumerate(days)]
    df = pd.DataFrame({"date": text, "value": [float(i) for i in range(300)]})

    assert _date_parse_rate(df["date"]) == 1.0
    roles = infer_roles(df)
    assert roles.date_column == "date"
    assert roles.frequency_label == "daily"
    assert [c.suggested_role for c in roles.columns if c.name == "date"] == ["date"]


def test_a_text_column_is_still_not_mistaken_for_dates():
    """The mixed retry must not turn every string column into a date."""
    from ingest.roles import _date_parse_rate

    junk = pd.Series(["north", "south", "east", "west"] * 75)
    assert _date_parse_rate(junk) < 0.5
