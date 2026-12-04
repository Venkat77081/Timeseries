"""Step 30 — rolling-origin CV folds for base validation.

Generated entirely within the train + validation region step 12 already
carved out, stepping the origin back by one horizon at a time. The true
test window from step 12 is never touched here -- it stays held out for
step 32's adjudication. Each fold's own train portion must still clear
the same gate (n >= max(5h, 3m, 30)) step 12 itself uses; a series with
too little history simply gets fewer folds, never a fabricated one.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DEFAULT_N_FOLDS = 5
MIN_USEFUL_FOLDS = 3


@dataclass
class RollingFold:
    index: int  # 1-based, oldest origin first
    train_periods: int  # how many leading periods are this fold's train
    validate_periods: int  # == horizon, unless truncated at the series' own end
    train_end_date: str
    validate_start_date: str
    validate_end_date: str


def generate_rolling_folds(
    pre_test_dates: pd.Series, horizon: int, gate_floor: int, max_folds: int = DEFAULT_N_FOLDS,
) -> list[RollingFold]:
    """`pre_test_dates`: this series' date column restricted to train +
    validation rows (i.e. everything step 12 didn't call "test"), in any
    row order -- only the distinct periods matter here."""
    unique_periods = np.sort(pd.to_datetime(pre_test_dates).dropna().unique())
    n = len(unique_periods)
    h = max(1, int(horizon))

    folds: list[RollingFold] = []
    for k in range(1, max_folds + 1):
        validate_end_idx = n - (k - 1) * h
        validate_start_idx = validate_end_idx - h
        train_end_idx = validate_start_idx
        if train_end_idx < gate_floor or validate_start_idx < 0 or validate_end_idx > n:
            break
        folds.append(RollingFold(
            index=k,  # placeholder, renumbered below
            train_periods=train_end_idx,
            validate_periods=validate_end_idx - validate_start_idx,
            train_end_date=str(pd.Timestamp(unique_periods[train_end_idx - 1]).date()),
            validate_start_date=str(pd.Timestamp(unique_periods[validate_start_idx]).date()),
            validate_end_date=str(pd.Timestamp(unique_periods[validate_end_idx - 1]).date()),
        ))
    folds.reverse()  # oldest origin first, matching "fold 1 ... fold 5" left-to-right in the UI
    for i, f in enumerate(folds, start=1):
        f.index = i
    return folds
