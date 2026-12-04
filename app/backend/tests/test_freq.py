"""Cadence detection and horizon-unit conversion (steps 8 and 12).

The horizon is a COUNT OF PERIODS to the whole pipeline. These tests pin
the conversion from the (count, unit) a user types, and the cases where no
calendar unit is honest.
"""
import sys
import warnings
from pathlib import Path

import pandas as pd
import pytest

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest.freq import (
    grid_covers,
    horizon_to_periods,
    infer_cadence,
    periods_per_unit,
    suggested_m_for,
    units_for_cadence,
)

CAL_DAILY = pd.Series(pd.date_range("2007-04-23", "2012-05-01", freq="D"))
BUS_DAILY = pd.Series(pd.bdate_range("2007-04-23", "2012-05-01"))
MONTHLY = pd.Series(pd.date_range("2000-01-01", periods=120, freq="MS"))


# ------------------------------------------------------------ detection
def test_business_daily_is_not_a_label_this_detector_produces():
    # A conversion table keyed on "business_daily" would never match: both
    # cadences classify as "daily". The discriminator is the gap agreement,
    # because a business-daily file's Fri->Mon jumps bucket as weekly.
    assert infer_cadence(CAL_DAILY).label == "daily"
    assert infer_cadence(BUS_DAILY).label == "daily"
    assert infer_cadence(CAL_DAILY).agreement == pytest.approx(1.0)
    assert infer_cadence(BUS_DAILY).agreement < 0.9


def test_suggested_m_comes_from_the_cadence_not_from_the_user():
    assert suggested_m_for("hourly") == 24
    assert suggested_m_for("daily") == 7
    assert suggested_m_for("weekly") == 52
    assert suggested_m_for("monthly") == 12
    assert suggested_m_for("quarterly") == 4
    assert suggested_m_for("irregular") is None


# ------------------------------------------------------------ units offered
def test_only_units_a_cadence_can_honour_are_offered():
    assert "hour" not in units_for_cadence("monthly")
    assert "day" not in units_for_cadence("monthly")
    assert units_for_cadence("monthly") == ["month", "quarter", "half_year", "year"]


def test_an_unknown_cadence_offers_no_calendar_unit_at_all():
    # "1 month" has no fixed number of rows behind it here, so the control
    # must ask for periods rather than promise a conversion.
    assert units_for_cadence("irregular") == []
    assert units_for_cadence("unknown") == []


# ------------------------------------------------------------ conversion
def test_the_rate_is_measured_from_the_file_not_looked_up():
    # The whole reason for measuring: these two are the same cadence label
    # and a different number of rows per month.
    assert periods_per_unit(CAL_DAILY, "month", "daily")[0] == 30
    assert periods_per_unit(BUS_DAILY, "month", "daily")[0] == 22


def test_measured_conversions_report_their_basis():
    periods, basis = periods_per_unit(BUS_DAILY, "week", "daily")
    assert periods == 5
    assert "measured" in basis


def test_horizon_conversion_explains_itself():
    total, explain = horizon_to_periods(3, "month", BUS_DAILY, "daily")
    assert total == 66
    assert "3 months = 66 periods" in explain
    assert "22 per month" in explain


def test_a_one_count_horizon_reads_singular():
    _, explain = horizon_to_periods(1, "month", CAL_DAILY, "daily")
    assert explain.startswith("1 month = 30 periods")


def test_periods_can_be_given_directly():
    total, explain = horizon_to_periods(14, "period", BUS_DAILY, "daily")
    assert total == 14
    assert "directly" in explain


def test_monthly_data_converts_a_month_to_one_row():
    assert horizon_to_periods(1, "month", MONTHLY, "monthly")[0] == 1
    assert horizon_to_periods(1, "year", MONTHLY, "monthly")[0] == 12


def test_a_span_shorter_than_the_unit_falls_back_to_the_nominal_rate():
    short = pd.Series(pd.date_range("2024-01-01", periods=5, freq="D"))
    periods, basis = periods_per_unit(short, "year", "daily")
    assert periods == 365
    assert "nominal" in basis


def test_an_unconvertible_request_raises_rather_than_guessing():
    short = pd.Series(pd.date_range("2024-01-01", periods=5, freq="D"))
    with pytest.raises(ValueError):
        periods_per_unit(short, "year", "irregular")
    with pytest.raises(ValueError):
        periods_per_unit(CAL_DAILY, "fortnight", "daily")


def test_every_alias_in_the_tables_is_one_this_pandas_accepts():
    """Regression test, and a tripwire for the next pandas upgrade.

    A yearly file failed cleaning with "Invalid frequency: AS. Did you
    mean YS?". pandas 2.2 renamed the yearly aliases and 3.0 removed the
    old spellings outright, so `AS` and `A` went from a deprecation
    warning to a hard raise -- and nothing here noticed, because no test
    exercised a yearly cadence and the alias tables were plain strings
    nobody validated.

    Asserting each table against pandas itself means the NEXT rename
    fails the suite rather than a user's upload. The two vocabularies are
    checked separately on purpose: pandas accepts "MS" as an offset and
    rejects it as a period alias, and the reverse for "M". Validating
    either table with the wrong call would pass while the product broke.
    """
    from pandas.tseries.frequencies import to_offset

    from ingest.clean import _ALIAS_APPROX_SECONDS
    from ingest.freq import CADENCE_BUCKETS, OFFSET_TO_PERIOD_ALIAS
    from ingest.modeling import FREQUENCY_TO_PANDAS_ALIAS

    offsets = (
        {alias for *_rest, alias in CADENCE_BUCKETS if alias}
        | set(OFFSET_TO_PERIOD_ALIAS)
        | set(_ALIAS_APPROX_SECONDS)
        | set(FREQUENCY_TO_PANDAS_ALIAS.values())
    )
    for alias in sorted(offsets):
        to_offset(alias)  # raises on a spelling this pandas dropped

    sample = pd.DatetimeIndex(pd.date_range("2020-01-01", periods=3, freq="D"))
    for period_alias in sorted(set(OFFSET_TO_PERIOD_ALIAS.values())):
        sample.to_period(period_alias)


def test_a_yearly_cadence_is_classified_and_usable():
    """The cadence the alias bug made unreachable. Classifying it is not
    enough -- the alias it hands back has to survive a date_range, which
    is where `AS` actually blew up."""
    dates = pd.Series(pd.date_range("1985-01-01", periods=40, freq="YS"))
    cadence = infer_cadence(dates)
    assert cadence.label == "yearly"
    assert cadence.alias == "YS"
    rebuilt = pd.date_range(dates.min(), dates.max(), freq=cadence.alias)
    assert len(rebuilt) == len(dates)


# ------------------------------------- the alias must match where data sits
def test_a_month_end_series_gets_a_month_end_alias():
    """CADENCE_BUCKETS names one alias per cadence, and those name a
    bucket of gap sizes -- not where in the period the observations sit.
    A month-end series buckets as monthly and was handed "MS", whose grid
    contains none of its dates."""
    month_end = pd.Series(pd.date_range("2020-01-31", periods=60, freq="ME"))
    assert infer_cadence(month_end).alias == "ME"
    month_start = pd.Series(pd.date_range("2020-01-01", periods=60, freq="MS"))
    assert infer_cadence(month_start).alias == "MS"


def test_quarter_and_year_ends_are_anchored_too():
    quarter_end = pd.Series(pd.date_range("2020-03-31", periods=40, freq="QE"))
    assert infer_cadence(quarter_end).alias == "QE"
    year_end = pd.Series(pd.date_range("2000-12-31", periods=25, freq="YE"))
    assert infer_cadence(year_end).alias == "YE"


def test_a_weekly_series_is_anchored_to_its_own_weekday():
    friday = pd.Series(pd.date_range("2024-01-05", periods=60, freq="W-FRI"))
    assert infer_cadence(friday).alias == "W-FRI"


def test_grid_covers_says_when_a_rebuild_would_lose_the_rows():
    """The defence that does not depend on having anticipated the
    anchoring: a monthly file dated the 15th matches neither MS nor ME."""
    fifteenth = pd.Series(pd.to_datetime([f"{y}-{m:02d}-15" for y in range(2020, 2025) for m in range(1, 13)]))
    assert infer_cadence(fifteenth).label == "monthly"
    assert grid_covers(fifteenth, "MS") is False
    assert grid_covers(fifteenth, "ME") is False
    month_end = pd.Series(pd.date_range("2020-01-31", periods=60, freq="ME"))
    assert grid_covers(month_end, "ME") is True


def test_a_gappy_series_still_counts_as_covered():
    """Covered means "the grid passes through these timestamps", not "no
    period is missing" -- filling gaps is the point of the reindex."""
    gappy = pd.Series(pd.date_range("2020-01-01", periods=60, freq="MS").delete([20, 21, 22]))
    assert grid_covers(gappy, "MS") is True
