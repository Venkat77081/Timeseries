"""Unit tests for Phase E steps 13 (provenance) and 14 (intermittency)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest.intermittency import (
    apply_provenance,
    compare_under_both_assumptions,
    diagnose_intermittency,
    evaluate_provenance,
    temporal_aggregation_check,
)


# ------------------------------------------------------------- step 13: provenance
def test_evaluate_provenance_reports_missing_and_both_zero_pcts():
    df = pd.DataFrame({"units": [1.0, 0.0, np.nan, np.nan, 2.0]})
    result = evaluate_provenance(df, "units", [])
    s = result.series[0]
    assert s.total == 5
    assert s.missing == 2
    assert s.missing_pct == 40.0
    # gaps -> zero: 0.0 and the two filled NaNs are zero -> 3/5 = 60%
    assert s.zero_pct_if_zero == 60.0
    # gaps -> unknown (dropped): only the observed 0.0 out of 3 observed -> 33.3%
    assert s.zero_pct_if_unknown == pytest.approx(33.3, abs=0.1)
    assert s.decision == "ambiguous"  # default


def test_apply_provenance_structural_zero_fills_only_that_series():
    df = pd.DataFrame(
        {
            "sku": ["A", "A", "A", "B", "B", "B"],
            "units": [1.0, np.nan, 3.0, 1.0, np.nan, 3.0],
        }
    )
    resolved = apply_provenance(df, "units", ["sku"], {"A": "structural_zero", "B": "recording_outage"})
    assert resolved.tolist() == [1.0, 0.0, 3.0, 1.0, None, 3.0] or (
        resolved.iloc[1] == 0.0 and pd.isna(resolved.iloc[4])
    )


def test_apply_provenance_defaults_to_keeping_nan_when_ambiguous():
    df = pd.DataFrame({"units": [1.0, np.nan, 3.0]})
    resolved = apply_provenance(df, "units", [], {})  # no decision recorded -> default "ambiguous"
    assert pd.isna(resolved.iloc[1])


# ------------------------------------------------------------- step 14: intermittency
def test_spare_part_example_gaps_unknown_gives_adi_1():
    """Spec's worked example: demand on 10 of 365 days. Gaps as unknown
    (dropped) -> 10 observed, all non-zero -> ADI = 1.0 -> Smooth."""
    values = [5.0] * 10  # 10 observed non-zero values; the 355 gaps are simply not in this series (dropped)
    train = pd.Series(values)
    d = diagnose_intermittency(train)
    assert d.adi == 1.0
    assert d.label == "Smooth"


def test_spare_part_example_gaps_zero_gives_adi_36_5():
    """Same file, gaps filled with 0 -> 10 events in 365 periods -> ADI = 36.5.
    The spec's own demand sizes aren't given, so use varying event sizes
    (CV2 >= 0.49) to land in Lumpy rather than Intermittent — ADI alone
    doesn't determine the quadrant, CV2 does the rest."""
    values = [0.0] * 355 + [1.0, 2.0, 1.0, 20.0, 1.0, 2.0, 1.0, 25.0, 1.0, 2.0]
    train = pd.Series(values)
    d = diagnose_intermittency(train)
    assert d.adi == pytest.approx(36.5)
    assert d.cv2 >= 0.49
    assert d.label == "Lumpy"


def test_negative_values_skip_diagnosis():
    train = pd.Series([1.0, -2.0, 3.0, 4.0, 5.0])
    d = diagnose_intermittency(train)
    assert d.applicable is False
    assert d.reason == "not_applicable_negative_values"
    assert d.label is None


def test_cv2_is_none_not_inf_when_undefined_single_nonzero():
    # n_nonzero == 1 -> CV2 undefined (std of one point)
    train = pd.Series([0.0, 0.0, 0.0, 7.0])
    d = diagnose_intermittency(train)
    assert d.cv2 is None
    assert d.label is None  # NaN forces explicit handling, not a silent classification


def test_adi_is_infinite_when_all_zero():
    train = pd.Series([0.0, 0.0, 0.0, 0.0])
    d = diagnose_intermittency(train)
    assert d.adi_is_infinite is True
    assert d.adi is None
    assert d.cv2 is None
    assert d.label is None


def test_quadrant_thresholds_all_four_labels():
    # Smooth: ADI < 1.32, CV2 < 0.49 -> every period has demand, low variance
    smooth = diagnose_intermittency(pd.Series([10.0, 10.0, 10.0, 10.0, 10.0, 10.0]))
    assert smooth.label == "Smooth"

    # Erratic: ADI < 1.32, CV2 >= 0.49 -> demand every period, high variance
    erratic = diagnose_intermittency(pd.Series([1.0, 50.0, 2.0, 60.0, 1.0, 55.0]))
    assert erratic.adi < 1.32
    assert erratic.cv2 >= 0.49
    assert erratic.label == "Erratic"

    # Intermittent: ADI >= 1.32, CV2 < 0.49 -> sparse but steady demand size
    intermittent = diagnose_intermittency(pd.Series([10.0, 0.0, 10.0, 0.0, 10.0, 0.0, 10.0, 0.0, 10.0]))
    assert intermittent.adi >= 1.32
    assert intermittent.cv2 < 0.49
    assert intermittent.label == "Intermittent"

    # Lumpy: ADI >= 1.32, CV2 >= 0.49 -> sparse and highly variable
    lumpy = diagnose_intermittency(pd.Series([0.0, 0.0, 5.0, 0.0, 0.0, 100.0, 0.0, 0.0, 3.0]))
    assert lumpy.adi >= 1.32
    assert lumpy.cv2 >= 0.49
    assert lumpy.label == "Lumpy"


def test_observed_frac_low_confidence_below_90_pct():
    # 20% recording outage -> observed_frac = 0.8, below the 0.90 threshold
    train = pd.Series([1.0] * 8 + [np.nan] * 2)
    d = diagnose_intermittency(train)
    assert d.observed_frac == 0.8
    assert d.low_confidence is True


def test_observed_frac_full_confidence_at_100_pct():
    train = pd.Series([1.0] * 10)
    d = diagnose_intermittency(train)
    assert d.observed_frac == 1.0
    assert d.low_confidence is False


def test_ambiguous_comparison_flags_differing_labels():
    unknown = pd.Series([5.0] * 10)  # only observed periods (gaps dropped) -- matches the spare-part example
    zero_filled = pd.Series([0.0] * 355 + [1.0, 2.0, 1.0, 20.0, 1.0, 2.0, 1.0, 25.0, 1.0, 2.0])
    cmp = compare_under_both_assumptions(unknown, zero_filled)
    assert cmp.gaps_unknown.label == "Smooth"
    assert cmp.gaps_zero.label == "Lumpy"
    assert cmp.labels_differ is True
    assert cmp.zero_pct_gap > 0.9  # "0.03 vs 0.97" scale jump in the spec's own example


def test_temporal_aggregation_check_detects_substantial_improvement():
    # Daily series: demand every 7th day (weekly cadence hidden inside daily granularity)
    dates = pd.date_range("2024-01-01", periods=70, freq="D")
    values = [0.0] * 70
    for i in range(0, 70, 7):
        values[i] = 10.0
    train = pd.Series(values)
    before = diagnose_intermittency(train)
    check = temporal_aggregation_check(pd.Series(dates), train, "daily", before)
    assert check.performed is True
    assert check.to_label == "weekly"
    assert check.after.adi < check.before.adi
    assert check.substantially_improved is True
