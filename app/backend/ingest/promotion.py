"""Step 32 — the promotion gate.

A tuned configuration replaces its base only if it beats it on the test
window by a real margin, not by a rounding error. The margin covers what
the metric doesn't show: more parameters fitted to a finite sample, more
brittleness under drift, a wider gap between validation and production.
Tuning that buys 1% is not worth those.

The margin widens when step 31 recorded a wide trial spread -- a best
trial far ahead of its median found a lucky corner, and luck does not
transfer to held-out data.
"""
from __future__ import annotations

from dataclasses import dataclass

PROMOTION_MARGIN = 0.97  # tuned must be <= base * 0.97 (3% better)
WIDE_SPREAD_MARGIN = 0.95  # widened to 5% when the trial spread was wide

# Statuses a row can carry into step 33.
SUPERSEDED = "superseded"
PROMOTED = "promoted"
KEPT = "kept"
RECOMMENDED = "recommended"
REJECTED = "rejected"
NOT_TUNED = "not tuned"
NOT_ELIGIBLE = "not eligible"


@dataclass
class GateOutcome:
    promoted: bool
    margin: float
    delta_pct: float | None  # tuned vs base on test, negative = tuned better
    reason: str


def gate_margin(wide_spread: bool) -> float:
    return WIDE_SPREAD_MARGIN if wide_spread else PROMOTION_MARGIN


def evaluate_promotion(base_test: float | None, tuned_test: float | None, wide_spread: bool) -> GateOutcome:
    """`tuned < base * margin` decides it. Both scores are test-window
    MASE, scored once and simultaneously -- scoring several models here
    doesn't burn the window, going back to tune again after seeing them
    does."""
    margin = gate_margin(wide_spread)
    if base_test is None or tuned_test is None:
        return GateOutcome(False, margin, None, "missing a test score on one side of the comparison")

    delta_pct = round(100.0 * (tuned_test - base_test) / base_test, 2) if base_test else None
    threshold = base_test * margin
    if tuned_test < threshold:
        return GateOutcome(True, margin, delta_pct, f"{abs(delta_pct):.1f}% better on test")

    required = f"{(1 - margin) * 100:.0f}% margin required"
    if wide_spread:
        required = f"wide trial spread, {required}"
    if delta_pct is not None and abs(delta_pct) < 0.05:
        # The base configuration is trial 0, so the search settling back on
        # it is a normal outcome -- and "better on validation, worse on
        # test" would be a plainly false description of two identical rows.
        return GateOutcome(False, margin, delta_pct, "identical to base — the search found nothing better")
    if delta_pct is not None and delta_pct < 0:
        return GateOutcome(False, margin, delta_pct, f"only {abs(delta_pct):.1f}% better on test — {required}")
    return GateOutcome(False, margin, delta_pct, f"better on validation, worse on test — {required}")


def loses_to_benchmark(model_test_mase: float | None, benchmark_test_mase: float | None) -> bool:
    """The hard floor: a model that loses to seasonal naive on held-out
    data is never offered, tuned or not.

    The spec words this as "MASE >= 1.0 on test", which assumes the
    benchmark's own MASE sits at 1.0. It does not: MASE's denominator is
    the in-sample one-step naive error, while the benchmark row's score
    is its out-of-sample multi-step error, and on a series the benchmark
    forecasts badly its own MASE lands well above 1. Taking the literal
    1.0 reading there would disqualify models that beat the benchmark
    outright, so this compares against the benchmark's actual test score
    and falls back to 1.0 only when there isn't one.
    """
    if model_test_mase is None:
        return True
    reference = benchmark_test_mase if benchmark_test_mase is not None else 1.0
    return model_test_mase >= reference
