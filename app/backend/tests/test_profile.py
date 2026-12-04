"""Unit tests for Phase C profiling and missingness diagnosis (steps 10-11)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest.profile import (
    CHART_MAX_POINTS,
    _detect_level_shift,
    _run_lengths,
    analyze_target_over_time,
    boolean_profile,
    build_column_profiles,
    categorical_profile,
    compute_missingness,
    datetime_profile,
    list_series_options,
    numeric_profile,
)


# ------------------------------------------------------------- run-length helper
def test_run_lengths_basic():
    mask = np.array([False, True, True, False, True, False, False, True, True, True])
    lengths, starts, ends = _run_lengths(mask)
    assert lengths == [2, 1, 3]
    assert starts == [1, 4, 7]
    assert ends == [3, 5, 10]


def test_run_lengths_all_false():
    lengths, starts, ends = _run_lengths(np.array([False, False, False]))
    assert lengths == []


def test_run_lengths_all_true():
    lengths, _, _ = _run_lengths(np.array([True, True, True]))
    assert lengths == [3]


def test_run_lengths_empty():
    assert _run_lengths(np.array([])) == ([], [], [])


# ------------------------------------------------------------- step 10: numeric
def test_numeric_profile_basic_stats():
    s = pd.Series([10, 20, 30, 40, 50])
    p = numeric_profile(s)
    assert p.count == 5
    assert p.missing == 0
    assert p.mean == 30
    assert p.median == 30
    assert p.min == 10
    assert p.max == 50
    assert p.p25 == 20
    assert p.p75 == 40
    assert p.iqr == 20


def test_numeric_profile_counts_missing():
    s = pd.Series([1, 2, None, 4, None])
    p = numeric_profile(s)
    assert p.count == 3
    assert p.missing == 2
    assert p.missing_pct == 40.0


def test_numeric_profile_zero_and_negative_counts():
    s = pd.Series([-5, 0, 0, 3, 7, -1])
    p = numeric_profile(s)
    assert p.zero_count == 2
    assert p.negative_count == 2


def test_numeric_profile_boxplot_flags_outliers():
    # a tight cluster plus one obvious outlier
    s = pd.Series([10, 11, 12, 10, 11, 12, 10, 11, 100])
    p = numeric_profile(s)
    assert 100 in p.boxplot["outliers"]
    assert p.boxplot["whisker_high"] < 100


def test_numeric_profile_histogram_and_kde_shapes():
    s = pd.Series(np.random.default_rng(0).normal(size=200))
    p = numeric_profile(s)
    assert len(p.histogram["counts"]) == len(p.histogram["edges"]) - 1
    assert sum(p.histogram["counts"]) == 200
    assert len(p.kde["x"]) == len(p.kde["y"]) > 0


def test_numeric_profile_kde_stays_fast_on_large_columns():
    """Regression test: the KDE built a full grid_size x n distance matrix
    with no cap, which took several seconds at a few hundred thousand
    rows — noticeable on an endpoint that should feel instant. Large
    inputs must subsample for the curve; every other stat still uses the
    full column (checked below)."""
    import time

    n = 500_000
    rng = np.random.default_rng(7)
    values = rng.normal(50, 5, n)
    s = pd.Series(values)

    started = time.monotonic()
    p = numeric_profile(s)
    elapsed = time.monotonic() - started

    assert elapsed < 3.0, f"took {elapsed:.1f}s — KDE likely isn't subsampling large inputs anymore"
    assert p.count == n  # non-KDE stats still cover every row
    assert len(p.kde["x"]) == 100


def test_numeric_profile_empty_series_does_not_crash():
    p = numeric_profile(pd.Series([None, None], dtype=float))
    assert p.count == 0
    assert p.missing == 2
    assert p.mean is None


# ------------------------------------------------------------- step 10: categorical
def test_categorical_profile_mode_and_top_values():
    s = pd.Series(["West", "West", "East", "West", "North", "East"])
    p = categorical_profile(s)
    assert p.mode == "West"
    assert p.mode_count == 3
    assert p.cardinality == 3
    assert p.top_values[0] == {"value": "West", "count": 3}


def test_categorical_profile_top_10_capped():
    s = pd.Series([f"cat{i}" for i in range(20)])
    p = categorical_profile(s)
    assert p.cardinality == 20
    assert len(p.top_values) == 10


def test_categorical_profile_missing_pct():
    s = pd.Series(["a", "b", None, None])
    p = categorical_profile(s)
    assert p.missing == 2
    assert p.missing_pct == 50.0


# ------------------------------------------------------------- step 10: boolean
def test_boolean_profile_percentages():
    s = pd.Series([True, False, True, True, False])
    p = boolean_profile(s)
    assert p.true_count == 3
    assert p.false_count == 2
    assert p.true_pct == 60.0
    assert p.false_pct == 40.0


# ------------------------------------------------------------- step 10: datetime
def test_datetime_profile_span_and_gaps():
    dates = list(pd.date_range("2024-01-01", periods=12, freq="MS"))
    del dates[5]  # one gap month
    s = pd.Series(dates)
    p = datetime_profile(s, freq_alias="MS", freq_label="monthly")
    assert p.gap_count == 1
    assert p.longest_gap_periods == 1
    assert p.span_days > 300


def test_datetime_profile_no_freq_no_gaps_computed():
    s = pd.Series(pd.to_datetime(["2024-01-01", "2024-06-01"]))
    p = datetime_profile(s, freq_alias=None, freq_label="irregular")
    assert p.gap_count == 0


# ------------------------------------------------------------- build_column_profiles
def test_build_column_profiles_covers_every_confirmed_column():
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=10, freq="MS"),
            "units": range(10),
            "region": ["West"] * 5 + ["East"] * 5,
            "promo": [True, False] * 5,
        }
    )
    profiles = build_column_profiles(df, "date", "units", ["region"], ["promo"], "MS", "monthly")
    cols = {p["column"] for p in profiles}
    assert cols == {"date", "units", "region", "promo"}
    kinds = {p["column"]: p["kind"] for p in profiles}
    assert kinds["date"] == "datetime"
    assert kinds["units"] == "numeric"
    assert kinds["region"] == "categorical"
    assert kinds["promo"] == "boolean"


# ------------------------------------------------------------- target over time
def _series_with_outage(n=100, outage_start=40, outage_len=15):
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    values = np.linspace(100, 200, n)
    values[outage_start : outage_start + outage_len] = np.nan
    return pd.DataFrame({"date": dates, "units": values})


def test_analyze_target_over_time_detects_outage():
    df = _series_with_outage()
    result = analyze_target_over_time(df, "date", "units", [], None)
    assert len(result["outage_runs"]) == 1
    assert result["outage_runs"][0]["length"] == 15


def test_analyze_target_over_time_no_outage_for_short_gaps():
    df = _series_with_outage(outage_len=1)  # a single missing point, not an outage
    result = analyze_target_over_time(df, "date", "units", [], None)
    assert result["outage_runs"] == []


def test_analyze_target_over_time_detects_outlier():
    n = 60
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    values = np.full(n, 50.0) + np.random.default_rng(1).normal(0, 1, n)
    values[30] = 500.0  # obvious spike
    df = pd.DataFrame({"date": dates, "units": values})
    result = analyze_target_over_time(df, "date", "units", [], None)
    assert any(o["value"] == 500.0 for o in result["outliers"])


def test_analyze_target_over_time_detects_level_shift():
    n = 100
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    values = np.concatenate([np.full(50, 100.0), np.full(50, 300.0)])
    df = pd.DataFrame({"date": dates, "units": values})
    result = analyze_target_over_time(df, "date", "units", [], None)
    assert result["level_shift"]["detected"] is True
    assert result["level_shift"]["before_mean"] == pytest.approx(100.0)
    assert result["level_shift"]["after_mean"] == pytest.approx(300.0)


def test_analyze_target_over_time_no_shift_for_stable_series():
    n = 100
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    values = np.full(n, 100.0) + np.random.default_rng(2).normal(0, 2, n)
    df = pd.DataFrame({"date": dates, "units": values})
    result = analyze_target_over_time(df, "date", "units", [], None)
    assert result["level_shift"]["detected"] is False


def test_analyze_target_over_time_detects_variance_change():
    n = 100
    rng = np.random.default_rng(3)
    values = np.concatenate([rng.normal(100, 1, 50), rng.normal(100, 20, 50)])
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    df = pd.DataFrame({"date": dates, "units": values})
    result = analyze_target_over_time(df, "date", "units", [], None)
    assert result["variance_change"]["detected"] is True


def test_analyze_target_over_time_series_selection_by_group():
    df = pd.concat(
        [
            _series_with_outage(n=50, outage_start=10, outage_len=10).assign(sku="A"),
            _series_with_outage(n=50, outage_start=0, outage_len=0).assign(sku="B"),
        ],
        ignore_index=True,
    )
    options = list_series_options(df, "date", ["sku"])
    assert {o.key for o in options} == {"A", "B"}

    result_a = analyze_target_over_time(df, "date", "units", ["sku"], "A")
    assert len(result_a["outage_runs"]) == 1
    result_b = analyze_target_over_time(df, "date", "units", ["sku"], "B")
    assert len(result_b["outage_runs"]) == 0


def test_list_series_options_single_series_when_no_group_keys():
    df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=5), "units": range(5)})
    options = list_series_options(df, "date", [])
    assert len(options) == 1
    assert options[0].key == ""
    assert options[0].length == 5


# ------------------------------------------------------------- perf / scale
def test_analyze_target_over_time_stays_fast_on_a_long_single_series():
    """Regression test: the level-shift scan used to recompute .mean() on
    a fresh slice at every candidate split point (O(n^2)) — fine at
    wireframe scale, a multi-minute hang on a few hundred thousand points,
    which is exactly the scale a real uploaded file can be."""
    import time

    n = 300_000
    dates = pd.date_range("2015-01-01", periods=n, freq="h")
    rng = np.random.default_rng(5)
    values = np.concatenate([rng.normal(100, 5, n // 2), rng.normal(140, 5, n - n // 2)])
    df = pd.DataFrame({"date": dates, "units": values})

    started = time.monotonic()
    result = analyze_target_over_time(df, "date", "units", [], None)
    elapsed = time.monotonic() - started

    assert elapsed < 5.0, f"took {elapsed:.1f}s — the level-shift scan is likely quadratic again"
    assert result["level_shift"]["detected"] is True


def test_analyze_target_over_time_downsamples_chart_series_on_large_files():
    """Regression test: analyze_target_over_time used to return the full
    dates/values arrays uncapped. The frontend's chart renderer used
    Math.min(...values)/Math.max(...values), which spreads every element
    as a function argument — a single-series file with a few hundred
    thousand rows (a real uploaded file, not just a stress test) blew past
    the JS engine's argument-count limit and crashed with "Maximum call
    stack size exceeded", taking down the whole profiling screen. The
    plotted series must be capped regardless of input size, while the
    full-resolution stats (outliers, level shift) must still be found."""
    n = 300_000
    dates = pd.date_range("2015-01-01", periods=n, freq="h")
    rng = np.random.default_rng(5)
    values = np.concatenate([rng.normal(100, 5, n // 2), rng.normal(140, 5, n - n // 2)])
    values[100] = 10_000.0  # an obvious outlier, unlikely to survive naive stride sampling
    df = pd.DataFrame({"date": dates, "units": values})

    result = analyze_target_over_time(df, "date", "units", [], None)

    assert len(result["dates"]) <= CHART_MAX_POINTS
    assert len(result["values"]) <= CHART_MAX_POINTS
    assert len(result["dates"]) == len(result["values"])
    # the chart series still spans the full date range, so the frontend's
    # date-interpolated marker placement has the correct endpoints to work with
    assert result["dates"][0] == str(dates[0].date())
    assert result["dates"][-1] == str(dates[-1].date())
    # detected on the full-resolution series, independent of downsampling
    assert result["level_shift"]["detected"] is True
    assert any(o["value"] == 10000.0 for o in result["outliers"])


def test_analyze_target_over_time_does_not_downsample_small_series():
    n = 50
    dates = pd.date_range("2024-01-01", periods=n)
    df = pd.DataFrame({"date": dates, "units": range(n)})
    result = analyze_target_over_time(df, "date", "units", [], None)
    assert len(result["dates"]) == n
    assert len(result["values"]) == n


def test_list_series_options_stays_fast_with_many_series():
    import time

    n_series = 2000
    rows_per_series = 50
    skus = [f"SKU{i}" for i in range(n_series)]
    dates = pd.date_range("2024-01-01", periods=rows_per_series, freq="D")
    df = pd.DataFrame(
        {
            "date": np.tile(dates, n_series),
            "sku": np.repeat(skus, rows_per_series),
            "units": np.arange(n_series * rows_per_series),
        }
    )

    started = time.monotonic()
    options = list_series_options(df, "date", ["sku"])
    elapsed = time.monotonic() - started

    assert elapsed < 5.0, f"took {elapsed:.1f}s — likely materializing every group's dataframe again"
    assert len(options) == n_series
    assert all(o.length == rows_per_series for o in options)


def test_select_series_stays_fast_with_many_series():
    import time
    from ingest.profile import _select_series

    n_series = 2000
    rows_per_series = 50
    skus = [f"SKU{i}" for i in range(n_series)]
    dates = pd.date_range("2024-01-01", periods=rows_per_series, freq="D")
    df = pd.DataFrame(
        {
            "date": np.tile(dates, n_series),
            "sku": np.repeat(skus, rows_per_series),
            "units": np.arange(n_series * rows_per_series),
        }
    )

    started = time.monotonic()
    selected = _select_series(df, "date", ["sku"], "SKU1000")
    elapsed = time.monotonic() - started

    assert elapsed < 5.0, f"took {elapsed:.1f}s — likely building a dict of every group's dataframe again"
    assert len(selected) == rows_per_series
    assert (selected["sku"] == "SKU1000").all()


# ------------------------------------------------------------- step 11: missingness
def test_compute_missingness_classifies_scattered_vs_clustered():
    df = _series_with_outage(n=100, outage_start=40, outage_len=10)
    df["price"] = 5.0
    df.loc[[3, 17, 55], "price"] = np.nan  # isolated nulls
    findings = compute_missingness(df, "date", "units", [], ["price"])
    by_col = {f.column: f for f in findings}

    assert by_col["units"].pattern == "clustered"
    assert by_col["units"].role == "target"
    assert "mark_outage" in by_col["units"].decision_options

    assert by_col["price"].pattern == "scattered"
    assert by_col["price"].decision_options == []


def test_compute_missingness_flags_sparse_regressor():
    n = 100
    df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=n), "units": range(n)})
    df["price"] = 5.0
    rng = np.random.default_rng(4)
    missing_idx = rng.choice(n, size=40, replace=False)  # 40% missing, scattered
    df.loc[missing_idx, "price"] = np.nan
    findings = compute_missingness(df, "date", "units", [], ["price"])
    price_finding = next(f for f in findings if f.column == "price")
    assert price_finding.is_sparse is True
    assert "drop" in price_finding.decision_options


def test_compute_missingness_no_missing_values():
    df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=20), "units": range(20)})
    findings = compute_missingness(df, "date", "units", [], [])
    assert findings[0].pattern == "none"
    assert findings[0].missing == 0


def test_compute_missingness_stays_fast_with_many_columns_and_series():
    """Regression test: compute_missingness used to loop over columns on
    the outside and re-run groupby()+sort_values() over every series
    inside that loop for each one — at hundreds of series and a dozen-plus
    regressor columns that's the same sort repeated a dozen-plus times.
    Sorting each group once and reusing it for every column should keep
    this roughly independent of the column count."""
    import time

    n_series = 400
    rows_per_series = 974
    n_cols = 13  # regressors, in addition to the target
    stores = [f"S{i}" for i in range(n_series)]
    dates = pd.date_range("2022-01-01", periods=rows_per_series, freq="D")
    rng = np.random.default_rng(7)
    total = n_series * rows_per_series

    data = {
        "date": np.tile(dates, n_series),
        "store": np.repeat(stores, rows_per_series),
        "units": rng.normal(100, 10, total),
    }
    regressors = [f"reg{i}" for i in range(n_cols)]
    for r in regressors:
        col = rng.normal(50, 5, total)
        missing_idx = rng.choice(total, size=int(total * 0.03), replace=False)
        col[missing_idx] = np.nan
        data[r] = col
    df = pd.DataFrame(data)

    started = time.monotonic()
    findings = compute_missingness(df, "date", "units", ["store"], regressors)
    elapsed = time.monotonic() - started

    assert elapsed < 5.0, f"took {elapsed:.1f}s — likely re-sorting every series once per column again"
    assert len(findings) == 1 + n_cols


def test_compute_missingness_per_series_not_across_series():
    """A run must not be detected as spanning the boundary between two
    different series just because they're adjacent in the concatenated
    dataframe."""
    df = pd.concat(
        [
            pd.DataFrame({"date": pd.date_range("2024-01-01", periods=5), "sku": "A", "units": [1, 2, np.nan, 4, 5]}),
            pd.DataFrame({"date": pd.date_range("2024-01-01", periods=5), "sku": "B", "units": [np.nan, 2, 3, 4, 5]}),
        ],
        ignore_index=True,
    )
    findings = compute_missingness(df, "date", "units", ["sku"], [])
    units_finding = findings[0]
    assert units_finding.longest_run == 1  # each series has its own isolated single-point gap
    assert units_finding.run_count == 2


def _trending_seasonal_monthly(n: int = 180, noise: float = 12.0) -> np.ndarray:
    """The shape of the 15-year monthly file that exposed the old
    detector: a steady upward trend, a clean annual cycle, mild noise, and
    no regime change anywhere in it."""
    x = np.arange(n, dtype=float)
    rng = np.random.default_rng(11)
    return 1050 + 3.8 * x + 90 * np.sin(2 * np.pi * (x + 2) / 12) + rng.normal(0, noise, n)


def test_level_shift_not_reported_for_a_straight_line():
    """The old statistic was |mean difference| / overall sd at the best
    split, which a noiseless straight line scores ~1.73 on by
    construction -- well past its 1.0 threshold. Every trending series was
    therefore reported as a structural break."""
    line = np.linspace(1000.0, 1700.0, 180)
    assert _detect_level_shift(line)["detected"] is False


def test_level_shift_not_reported_for_trend_plus_seasonality():
    values = _trending_seasonal_monthly()
    assert _detect_level_shift(values, seasonal_period=12)["detected"] is False
    assert _detect_level_shift(values)["detected"] is False  # and without m either


def test_level_shift_still_found_under_trend_and_seasonality():
    """The flip side: removing the trend must not remove a real step with
    it. Same series, plus a one-off +250 jump half way through."""
    values = _trending_seasonal_monthly()
    values[90:] += 250.0
    result = _detect_level_shift(values, seasonal_period=12)
    assert result["detected"] is True
    assert abs(result["index"] - 90) <= 2
    assert result["step"] == pytest.approx(250.0, abs=25.0)


def test_level_shift_not_reported_for_a_mean_reverting_series():
    """An AR(0.8) series wanders enough to be statistically detectable but
    not by enough to call a regime change -- the magnitude half of the
    rule is what keeps it quiet."""
    values = np.zeros(180)
    rng = np.random.default_rng(4)
    for i in range(1, 180):
        values[i] = 0.8 * values[i - 1] + rng.normal(0, 5)
    assert _detect_level_shift(1000 + values, seasonal_period=12)["detected"] is False


def test_analyze_target_over_time_no_shift_for_trending_seasonal_series():
    n = 180
    dates = pd.date_range("2010-01-01", periods=n, freq="MS")
    df = pd.DataFrame({"date": dates, "units": _trending_seasonal_monthly(n)})
    result = analyze_target_over_time(df, "date", "units", [], None, seasonal_period=12)
    assert result["level_shift"]["detected"] is False


# --------------------------------------------------------------------
# A structural break has to be rarer than "every series". The scan is a
# sup-Wald over ~n candidate splits and its t assumes independent
# residuals -- which a near-unit-root series, i.e. most real demand and
# price data, violates badly enough to fire almost every time.
# --------------------------------------------------------------------

def _ar(n, rng, phi):
    import numpy as np
    x = np.zeros(n)
    e = rng.normal(0, 1, n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def _break_rate(make, n, trials=120, seed=99):
    import numpy as np
    from ingest.profile import _detect_level_shift
    rng = np.random.default_rng(seed)
    hits = sum(bool(_detect_level_shift(make(n, rng), 7).get("detected")) for _ in range(trials))
    return hits / trials


def test_a_random_walk_is_not_a_structural_break():
    """It wanders; it does not break. Before the unit-root guard this was
    reported as a break on 98% of draws, which is why the warning showed
    up on practically every file."""
    import numpy as np
    for n in (200, 366):
        rate = _break_rate(lambda nn, r: np.cumsum(r.normal(0, 1, nn)), n)
        assert rate <= 0.02, f"n={n}: a plain random walk was called a structural break {rate:.0%} of the time"


def test_a_strongly_autocorrelated_series_is_not_a_structural_break():
    for phi in (0.8, 0.95):
        rate = _break_rate(lambda n, r, p=phi: _ar(n, r, p), 366)
        assert rate <= 0.05, f"AR(1) phi={phi} was called a structural break {rate:.0%} of the time"


def test_a_real_step_is_still_detected():
    """The guard must not have been bought by refusing to detect anything."""
    import numpy as np

    def wn_step(size):
        def make(n, r):
            x = r.normal(0, 1, n)
            x[n // 2:] += size
            return x
        return make

    def seasonal_step(size):
        def make(n, r):
            x = 10 * np.sin(2 * np.pi * np.arange(n) / 7) + r.normal(0, 1, n)
            x[n // 2:] += size
            return x
        return make

    for n in (200, 366):
        assert _break_rate(wn_step(3.0), n) >= 0.95, f"n={n}: a 3-sd step went unreported"
    assert _break_rate(seasonal_step(3.0), 366) >= 0.95, "a 3-sd step under seasonality went unreported"


def test_trend_and_seasonality_alone_are_not_breaks():
    import numpy as np
    flat = _break_rate(lambda n, r: np.arange(n) * 0.05 + r.normal(0, 1, n), 366)
    seas = _break_rate(lambda n, r: 10 * np.sin(2 * np.pi * np.arange(n) / 7) + r.normal(0, 1, n), 366)
    assert flat == 0.0, f"a smooth trend was called a break {flat:.0%} of the time"
    assert seas == 0.0, f"clean seasonality was called a break {seas:.0%} of the time"


def test_a_real_single_series_is_not_a_break_at_any_slice_length():
    """A REAL series, one product, not four concatenated.

    The first version of this test used the whole panel fixture as if it
    were one series -- the grouping check read `dtype == object`, which is
    `str` in this pandas version, so it silently found no group column and
    joined four products end to end. That creates genuine level shifts at
    the boundaries, so the test was asserting that the detector ignores the
    seam between two different products, which is not a property anyone
    wants and is not what the warning is about.

    On the real single series the guard was never the thing doing the work:
    the residual autocorrelation after the step is removed is 0.000, which
    is what a well-behaved series looks like.
    """
    import pandas as pd
    from pathlib import Path
    from ingest.profile import _detect_level_shift

    fixture = Path(__file__).resolve().parent / "fixtures" / "real_single_series.csv"
    v = pd.to_numeric(pd.read_csv(fixture)["value"], errors="coerce").dropna().to_numpy(float)
    assert len(v) >= 150, "the fixture should be one product's history, not a panel"
    for frac in (1.0, 0.8, 0.6, 0.5):
        arr = v[:int(len(v) * frac)]
        got = _detect_level_shift(arr, 7)
        assert not got.get("detected"), (
            f"the first {int(frac * 100)}% of one real product's history ({len(arr)} rows) "
            "was reported as a structural break")


def test_concatenating_two_series_is_a_break_and_should_be():
    """The counterpart, which is why the fixture mistake mattered: joining
    two products end to end IS a level shift in the joined array. The
    detector finding it is correct behaviour, and mistaking that for a
    false positive is what sent a threshold the wrong way."""
    import numpy as np
    from ingest.profile import _detect_level_shift

    rng = np.random.default_rng(3)
    a = 100 + rng.normal(0, 2, 150)
    b = 160 + rng.normal(0, 2, 150)
    got = _detect_level_shift(np.concatenate([a, b]), 7)
    assert got.get("detected"), "a 30-sigma seam between two products should be found"
