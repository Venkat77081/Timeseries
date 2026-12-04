"""The roll-up arithmetic on the Forecast screen, exercised in a browser.

`rollUp` and the calendar helpers around it live in `app.js`, which is a
browser script with no module boundary -- so the honest way to test them
is to load the real page and call them there, rather than to keep a second
copy of the logic in Python and test that instead.

The assertions are the shapes that broke the first implementation:
month-end monthly dates, weekday-only daily dates, a stamp written with a
space instead of a `T`, and a forecast that starts part way through a
coarser period.

Skipped, not failed, when the dev server or Chromium is not there: this is
an integration test and the rest of the suite must still run without them.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request

import pytest

BASE = "http://127.0.0.1:8000"
CHROME = "/opt/pw-browsers/chromium-1194/chrome-linux/chrome"

UNIT_JS = r"""
() => {
  const out = {};
  const put = (name, value) => { out[name] = value; };

  // A space-separated stamp is parsed in the BROWSER's zone by V8; only
  // the `T` form is specified as UTC. Which quarter a row lands in must
  // not depend on where the person reading it is sitting.
  put("space_form", parseStamp("2025-01-31 07:00").toISOString());
  put("t_form", parseStamp("2025-01-31T07:00").toISOString());
  put("date_only", parseStamp("2025-01-31").toISOString());

  put("month_end_month", rollupBucket("2025-01-31", "monthly").key);
  put("month_end_quarter", rollupBucket("2025-01-31", "quarterly").key);
  put("week_of_sunday", rollupBucket("2022-01-02", "weekly").key);
  put("week_of_monday", rollupBucket("2022-01-03", "weekly").key);

  const day = (d) => d.toISOString().slice(0, 10);
  put("month_before_jan31", day(nativeNeighbour(parseStamp("2010-01-31"), "monthly", -1, null)));
  put("month_after_jan31", day(nativeNeighbour(parseStamp("2010-01-31"), "monthly", 1, null)));
  put("weekday_after_friday",
      day(nativeNeighbour(parseStamp("2022-01-07"), "daily", 1, new Set([1, 2, 3, 4, 5]))));

  // A WHOLE quarter of month-end monthly rows is not partial.
  const q = [["2010-01-31", 1], ["2010-02-28", 2], ["2010-03-31", 3]]
    .map(([d, v]) => ({ date: d, value: v, kind: "forecast" }));
  const qr = rollUp(q, "quarterly", "sum", "monthly");
  put("quarter_len", qr.length);
  put("quarter_total", qr[0].value);
  put("quarter_partial", qr[0].partial);
  put("two_of_three_partial", rollUp(q.slice(0, 2), "quarterly", "sum", "monthly")[0].partial);
  put("quarter_mean", rollUp(q, "quarterly", "mean", "monthly")[0].value);

  // A complete Mon-Fri week of weekday-only data is not partial.
  const wk = ["2022-01-03", "2022-01-04", "2022-01-05", "2022-01-06", "2022-01-07",
              "2022-01-10", "2022-01-11", "2022-01-12", "2022-01-13", "2022-01-14"]
    .map((d) => ({ date: d, value: 1, kind: "forecast" }));
  const wr = rollUp(wk, "weekly", "sum", "daily");
  put("weekday_counts", wr.map((b) => b.n));
  put("weekday_partial", wr.map((b) => b.partial));

  // History and forecast in one bucket report what they are made of.
  const mr = rollUp([
    { date: "2025-01-31", value: 10, kind: "actual" },
    { date: "2025-02-28", value: 20, kind: "actual" },
    { date: "2025-03-31", value: 30, kind: "forecast" },
  ], "quarterly", "sum", "monthly");
  put("mixed_total", mr[0].value);
  put("mixed_actual", mr[0].nActual);
  put("mixed_forecast", mr[0].nForecast);
  put("mixed_partial", mr[0].partial);

  put("levels_monthly", rollupLevelsFor("monthly"));
  put("levels_hourly", rollupLevelsFor("hourly"));
  put("levels_yearly", rollupLevelsFor("yearly"));
  put("levels_unknown", rollupLevelsFor("fortnightly"));
  return out;
}
"""


def _server_up() -> bool:
    try:
        with urllib.request.urlopen(BASE + "/api/health", timeout=2) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False


@pytest.fixture(scope="module")
def evaluated():
    pytest.importorskip("playwright.sync_api")
    if not _server_up():
        pytest.skip("dev server is not running on 127.0.0.1:8000")
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=CHROME)
        page = browser.new_page()
        page.goto(BASE, wait_until="networkidle")
        got = page.evaluate(UNIT_JS)
        browser.close()
    return got


def test_a_space_separated_stamp_is_read_as_utc(evaluated):
    assert evaluated["space_form"] == evaluated["t_form"]
    assert evaluated["date_only"] == "2025-01-31T00:00:00.000Z"


def test_a_month_end_date_buckets_to_its_own_month_and_quarter(evaluated):
    assert evaluated["month_end_month"] == "2025-01"
    assert evaluated["month_end_quarter"] == "2025-Q1"


def test_weeks_run_monday_to_sunday(evaluated):
    assert evaluated["week_of_sunday"] == "2021-12-27"
    assert evaluated["week_of_monday"] == "2022-01-03"


def test_the_neighbouring_period_is_calendar_arithmetic(evaluated):
    """Not "minus the median gap": 2010-01-31 less 30 days is still
    January, which would call every month-end file's first quarter
    partial."""
    assert evaluated["month_before_jan31"] == "2009-12-01"
    assert evaluated["month_after_jan31"] == "2010-02-01"


def test_the_day_after_a_friday_in_weekday_only_data_is_monday(evaluated):
    assert evaluated["weekday_after_friday"] == "2022-01-10"


def test_a_whole_quarter_of_month_end_rows_is_not_partial(evaluated):
    assert evaluated["quarter_len"] == 1
    assert evaluated["quarter_total"] == 6
    assert evaluated["quarter_partial"] is False


def test_two_months_of_a_quarter_is_partial(evaluated):
    assert evaluated["two_of_three_partial"] is True


def test_the_models_own_aggregation_rule_is_used(evaluated):
    assert evaluated["quarter_mean"] == 2


def test_complete_weekday_weeks_are_not_reported_as_missing_the_weekend(evaluated):
    assert evaluated["weekday_counts"] == [5, 5]
    assert evaluated["weekday_partial"] == [False, False]


def test_a_bucket_spanning_the_origin_totals_both_and_says_so(evaluated):
    assert evaluated["mixed_total"] == 60
    assert evaluated["mixed_actual"] == 2
    assert evaluated["mixed_forecast"] == 1
    assert evaluated["mixed_partial"] is False


def test_only_the_models_cadence_and_coarser_are_offered(evaluated):
    assert evaluated["levels_monthly"] == ["monthly", "quarterly", "yearly"]
    assert evaluated["levels_hourly"] == [
        "hourly", "daily", "weekly", "monthly", "quarterly", "yearly"]
    assert evaluated["levels_yearly"] == ["yearly"]
    assert evaluated["levels_unknown"] == []
