"""Chronological train/validation/test splitting with purge gaps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import SplitConfig
from .errors import DataValidationError


@dataclass(frozen=True)
class TemporalSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    def summary(self) -> dict[str, dict[str, object]]:
        def describe(frame: pd.DataFrame) -> dict[str, object]:
            return {
                "n_samples": int(len(frame)),
                "feature_start": str(frame.index.min().date()),
                "feature_end": str(frame.index.max().date()),
                "target_start": str(pd.Timestamp(frame["target_timestamp"].min()).date()),
                "target_end": str(pd.Timestamp(frame["target_timestamp"].max()).date()),
            }

        return {
            "train": describe(self.train),
            "validation": describe(self.validation),
            "test": describe(self.test),
        }


def chronological_split(frame: pd.DataFrame, config: SplitConfig) -> TemporalSplit:
    """Split ordered samples and purge lookback overlap at both boundaries."""

    if not frame.index.is_monotonic_increasing:
        frame = frame.sort_index()
    if frame.index.has_duplicates:
        raise DataValidationError("Supervised samples contain duplicate timestamps.")
    n_samples = len(frame)
    if n_samples < 30:
        raise DataValidationError("At least 30 complete supervised samples are required.")

    train_boundary = int(np.floor(n_samples * config.train_fraction))
    validation_boundary = int(
        np.floor(n_samples * (config.train_fraction + config.validation_fraction))
    )
    if train_boundary < 1 or validation_boundary <= train_boundary or validation_boundary >= n_samples:
        raise DataValidationError("Split fractions produce an empty raw partition.")

    train = frame.iloc[:train_boundary].copy()
    validation_raw = frame.iloc[train_boundary:validation_boundary].copy()
    test_raw = frame.iloc[validation_boundary:].copy()
    purge = pd.Timedelta(days=config.purge_gap_days)
    validation = validation_raw.loc[validation_raw.index > train.index.max() + purge].copy()
    test = test_raw.loc[test_raw.index > validation_raw.index.max() + purge].copy()

    if train.empty or validation.empty or test.empty:
        raise DataValidationError(
            "Purging produced an empty partition. Supply a longer series or reduce purge_gap_days."
        )
    return TemporalSplit(train=train, validation=validation, test=test)


def fit_target_threshold(train_delta: pd.Series, method: str) -> float:
    """Fit the classification threshold using training targets only."""

    if train_delta.empty or train_delta.isna().any():
        raise DataValidationError("Training target deltas must be non-empty and complete.")
    if method == "zero":
        return 0.0
    if method == "training_median":
        return float(train_delta.median())
    raise DataValidationError(f"Unsupported target method: {method}")


def apply_target_threshold(frame: pd.DataFrame, threshold: float) -> pd.Series:
    return (frame["target_delta"] > threshold).astype(np.uint8).rename("target")
