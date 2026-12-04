"""Step 13 — resolve what a missing *target* value means, before anything
downstream (step 14 onward) is computed from it.

Step 13 is explicitly exempt from the train-only leakage rule: the fill it
applies comes from file/business provenance (a human fact about how the
data was recorded), not a statistic learned from the data, so it "carries
no leakage risk and may sit either side of the split." Everything from
step 14 on is fitted on train only.

Step 14 — intermittency diagnosis (Syntetos-Boylan quadrants). Emits a
label only; step 24 (out of scope here) owns the label -> model-family
shortlist so that mapping exists in exactly one place.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .freq import CADENCE_BUCKETS

PROVENANCE_OPTIONS = ["structural_zero", "recording_outage", "ambiguous"]
DEFAULT_PROVENANCE = "ambiguous"  # spec: "Ambiguous -> keep NaN (default)"

LOW_OBSERVED_FRAC = 0.90
ADI_THRESHOLD = 1.32
CV2_THRESHOLD = 0.49


def _series_key(key) -> str:
    # "|"-joined, matching profile.py's list_series_options/_select_series
    # url-safe key format, so a key emitted here round-trips through the
    # same series-selection endpoints as the rest of the app.
    if isinstance(key, tuple):
        return "|".join(str(v) for v in key)
    return "" if key is None else str(key)


def _groups(df: pd.DataFrame, group_keys: list[str]):
    if group_keys:
        return list(df.groupby(group_keys, dropna=False, observed=True))
    return [(None, df)]


# ============================================================== step 13
@dataclass
class SeriesProvenance:
    key: str
    total: int
    missing: int
    missing_pct: float
    zero_pct_if_zero: float  # share of periods that would read 0 if gaps -> 0
    zero_pct_if_unknown: float  # share of *observed* periods that are already 0
    decision: str = DEFAULT_PROVENANCE


@dataclass
class ProvenanceResult:
    target_column: str
    series: list[SeriesProvenance]
    decision_options: list[str] = field(default_factory=lambda: list(PROVENANCE_OPTIONS))


def evaluate_provenance(df: pd.DataFrame, target_column: str, group_keys: list[str]) -> ProvenanceResult:
    """Per series (or the whole file if ungrouped), report how much of the
    target is missing and what the data would look like under each
    provenance assumption. Runs on the whole cleaned dataset, not just
    train — this is a reporting/decision step, not a fitted statistic."""
    out: list[SeriesProvenance] = []
    for key, g in _groups(df, group_keys):
        values = pd.to_numeric(g[target_column], errors="coerce")
        total = len(values)
        missing = int(values.isna().sum())
        if total == 0:
            continue
        zero_if_zero = (values.fillna(0) == 0).sum()
        observed = values.dropna()
        zero_if_unknown = (observed == 0).sum() if len(observed) else 0
        out.append(
            SeriesProvenance(
                key=_series_key(key),
                total=total,
                missing=missing,
                missing_pct=round(100 * missing / total, 1),
                zero_pct_if_zero=round(100 * zero_if_zero / total, 1) if total else 0.0,
                zero_pct_if_unknown=round(100 * zero_if_unknown / len(observed), 1) if len(observed) else 0.0,
            )
        )
    return ProvenanceResult(target_column=target_column, series=out)


def apply_provenance(
    df: pd.DataFrame, target_column: str, group_keys: list[str], decisions: dict[str, str]
) -> pd.Series:
    """Returns a new target Series: structural_zero series have their
    missing values filled with 0; recording_outage and ambiguous series
    keep NaN (the safe default for anything not explicitly confirmed
    structural_zero)."""
    values = pd.to_numeric(df[target_column], errors="coerce").copy()
    if not group_keys:
        decision = decisions.get("", DEFAULT_PROVENANCE)
        if decision == "structural_zero":
            values = values.fillna(0)
        return values

    key_series = df[group_keys].apply(lambda row: "|".join(str(v) for v in row), axis=1)
    for key, decision in decisions.items():
        if decision == "structural_zero":
            mask = key_series == key
            values.loc[mask] = values.loc[mask].fillna(0)
    return values


# ============================================================== step 14
@dataclass
class IntermittencyDiagnosis:
    applicable: bool
    reason: str | None
    n_obs: int
    n_nonzero: int
    observed_frac: float
    adi: float | None  # None (JSON null) represents the inf case, kept as a real float where finite
    adi_is_infinite: bool
    cv2: float | None  # None represents NaN — "fails the comparison and forces explicit handling"
    label: str | None
    low_confidence: bool


def _quadrant(adi: float, cv2: float) -> str:
    if adi < ADI_THRESHOLD:
        return "Smooth" if cv2 < CV2_THRESHOLD else "Erratic"
    return "Intermittent" if cv2 < CV2_THRESHOLD else "Lumpy"


def diagnose_intermittency(train_target: pd.Series) -> IntermittencyDiagnosis:
    """`train_target`: the resolved (post step-13) target series, TRAIN
    rows only — this is a fitted statistic, unlike step 13's fill.

    Mirrors the spec's reference implementation directly, including its
    two edge-case guards: CV2 is None (NaN), never inf, when undefined —
    inf would silently propagate through the quadrant comparison and hand
    back a classification; None forces this function to say "no label"
    instead. The precondition on negative values is checked first since
    CV2 is undefined near a zero mean and Croston-family methods assume
    non-negative demand.
    """
    non_na = train_target.dropna()
    if (non_na < 0).any():
        return IntermittencyDiagnosis(
            applicable=False, reason="not_applicable_negative_values",
            n_obs=len(non_na), n_nonzero=int((non_na != 0).sum()),
            observed_frac=round(len(non_na) / len(train_target), 3) if len(train_target) else 0.0,
            adi=None, adi_is_infinite=False, cv2=None, label=None, low_confidence=False,
        )

    y = non_na
    n_obs = len(y)
    non_zero = y[y != 0]
    n_nonzero = len(non_zero)
    total = len(train_target)
    observed_frac = round(n_obs / total, 3) if total else 0.0

    if n_obs == 0:
        return IntermittencyDiagnosis(
            applicable=True, reason=None, n_obs=0, n_nonzero=0, observed_frac=observed_frac,
            adi=None, adi_is_infinite=False, cv2=None, label=None, low_confidence=observed_frac < LOW_OBSERVED_FRAC,
        )
    if n_nonzero == 0:
        adi, adi_inf, cv2 = None, True, None
    elif n_nonzero == 1:
        adi, adi_inf, cv2 = n_obs / n_nonzero, False, None
    else:
        adi = n_obs / n_nonzero
        adi_inf = False
        std = float(non_zero.std(ddof=1))
        mean = float(non_zero.mean())
        cv2 = (std / mean) ** 2 if mean != 0 else None

    label = _quadrant(adi, cv2) if (adi is not None and cv2 is not None) else None

    return IntermittencyDiagnosis(
        applicable=True, reason=None, n_obs=n_obs, n_nonzero=n_nonzero, observed_frac=observed_frac,
        adi=round(adi, 3) if adi is not None else None, adi_is_infinite=adi_inf,
        cv2=round(cv2, 3) if cv2 is not None else None,
        label=label, low_confidence=observed_frac < LOW_OBSERVED_FRAC,
    )


@dataclass
class AmbiguousComparison:
    gaps_unknown: IntermittencyDiagnosis
    gaps_zero: IntermittencyDiagnosis
    labels_differ: bool
    zero_pct_gap: float  # |zero_pct under "zero" - zero_pct under "unknown"| as a 0-1 fraction, "the loudest available signal"


def compare_under_both_assumptions(
    train_target_unknown: pd.Series, train_target_zero_filled: pd.Series
) -> AmbiguousComparison:
    """For an ambiguous-provenance series: run the diagnosis under both
    assumptions and flag when they disagree — that disagreement is the
    signal that the provenance decision, not the data, is doing all the
    work, and it means automatic model-family selection needs a human."""
    d_unknown = diagnose_intermittency(train_target_unknown)
    d_zero = diagnose_intermittency(train_target_zero_filled)
    zpu = float((train_target_unknown.dropna() == 0).mean()) if train_target_unknown.notna().any() else 0.0
    zpz = float((train_target_zero_filled == 0).mean())
    return AmbiguousComparison(
        gaps_unknown=d_unknown,
        gaps_zero=d_zero,
        labels_differ=d_unknown.label != d_zero.label,
        zero_pct_gap=round(abs(zpz - zpu), 3),
    )


def _next_coarser_bucket(label: str) -> tuple[str, str] | None:
    """Returns (label, pandas resample alias) for the next coarser
    standard cadence, or None if there isn't a well-defined next step
    (already yearly/irregular/unknown)."""
    order = [b[1] for b in CADENCE_BUCKETS]  # hourly, daily, weekly, monthly, quarterly, yearly
    alias_by_label = {b[1]: b[3] for b in CADENCE_BUCKETS}
    resample_alias_by_label = {"hourly": "D", "daily": "W-MON", "weekly": "MS", "monthly": "QS", "quarterly": "YS"}
    if label not in order:
        return None
    idx = order.index(label)
    if idx + 1 >= len(order):
        return None
    next_label = order[idx + 1]
    return next_label, resample_alias_by_label.get(label)


@dataclass
class AggregationCheck:
    performed: bool
    from_label: str | None = None
    to_label: str | None = None
    before: IntermittencyDiagnosis | None = None
    after: IntermittencyDiagnosis | None = None
    substantially_improved: bool = False
    note: str = ""


def temporal_aggregation_check(
    dates: pd.Series, train_target: pd.Series, cadence_label: str, before: IntermittencyDiagnosis
) -> AggregationCheck:
    """Recompute the diagnosis at the next coarser bucket. Aggregation is
    only ever reported here as a *candidate* — whether the coarser
    frequency still supports the business planning horizon is a judgment
    call for the user, not something inferable from the series alone."""
    step = _next_coarser_bucket(cadence_label)
    if step is None or before.adi is None or before.cv2 is None:
        return AggregationCheck(performed=False, note="No coarser standard bucket to check, or the base diagnosis has no label to compare against.")
    next_label, resample_alias = step
    if not resample_alias:
        return AggregationCheck(performed=False, note=f"No resampling rule defined for {cadence_label}.")

    s = pd.Series(train_target.to_numpy(), index=pd.to_datetime(dates.to_numpy())).sort_index()
    s = s.dropna()
    if s.empty:
        return AggregationCheck(performed=False, note="No observed values to aggregate.")
    aggregated = s.resample(resample_alias).sum(min_count=1)
    after = diagnose_intermittency(aggregated)

    improved = False
    if before.adi is not None and after.adi is not None:
        improved = after.adi < before.adi * 0.75  # "substantially decreases" — a clear, not marginal, drop
    return AggregationCheck(
        performed=True, from_label=cadence_label, to_label=next_label, before=before, after=after,
        substantially_improved=improved,
        note="Candidate only if the business planning horizon also supports the coarser frequency — never aggregate solely to make the series look easier.",
    )
