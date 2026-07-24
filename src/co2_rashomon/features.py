"""Leakage-safe daily feature construction for next-day change classification."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import FeatureConfig
from .errors import DataValidationError


@dataclass(frozen=True)
class FeatureDataset:
    frame: pd.DataFrame
    feature_columns: tuple[str, ...]


def _rolling_slope(series: pd.Series, window: int) -> pd.Series:
    x = np.arange(window, dtype=float)
    weights = x - x.mean()
    denominator = float(np.dot(weights, weights))
    return series.rolling(window, min_periods=window).apply(
        lambda values: float(np.dot(values, weights) / denominator), raw=True
    )


def _longest_true_run(values: np.ndarray) -> float:
    longest = current = 0
    for value in values.astype(bool):
        current = current + 1 if value else 0
        longest = max(longest, current)
    return float(longest)


def build_feature_dataset(daily: pd.DataFrame, config: FeatureConfig) -> FeatureDataset:
    """Build features using information available at or before timestamp ``t``.

    The continuous target is ``co2[t+1] - co2[t]``. Classification is deferred
    until after temporal splitting so a training-derived threshold can be used.
    """

    required = {"co2", "is_imputed", "valid_hours"}
    missing = required.difference(daily.columns)
    if missing:
        raise DataValidationError(f"Prepared daily data is missing columns: {sorted(missing)}")
    if not isinstance(daily.index, pd.DatetimeIndex):
        raise DataValidationError("Prepared daily data must use a DatetimeIndex.")

    data = daily.sort_index().copy()
    features: dict[str, pd.Series] = {}

    for lag in config.lags:
        if lag < 0:
            raise DataValidationError("Feature lags must be non-negative.")
        features[f"co2_lag_{lag}"] = data["co2"].shift(lag)

    for lag in config.change_lags:
        if lag <= 0:
            raise DataValidationError("Change lags must be positive.")
        features[f"co2_change_{lag}"] = data["co2"] - data["co2"].shift(lag)

    for window in config.rolling_windows:
        if window < 2:
            raise DataValidationError("Rolling windows must be at least 2 days.")
        rolling = data["co2"].rolling(window, min_periods=window)
        features[f"co2_mean_{window}"] = rolling.mean()
        features[f"co2_std_{window}"] = rolling.std(ddof=0)
        features[f"co2_range_{window}"] = rolling.max() - rolling.min()

    for window in config.slope_windows:
        if window < 2:
            raise DataValidationError("Slope windows must be at least 2 days.")
        features[f"co2_slope_{window}"] = _rolling_slope(data["co2"], window)

    if config.include_calendar:
        months = pd.Series(data.index.month, index=data.index)
        for month in range(1, 13):
            features[f"month_{month:02d}"] = (months == month).astype(np.uint8)
        season_number = ((months % 12) // 3).astype(int)
        season_names = {0: "winter", 1: "spring", 2: "summer", 3: "autumn"}
        for number, name in season_names.items():
            features[f"season_{name}"] = (season_number == number).astype(np.uint8)

    if config.include_quality:
        imputed = data["is_imputed"].astype(float)
        features["valid_hours_t"] = data["valid_hours"].astype(float)
        features["is_imputed_t"] = data["is_imputed"].astype(np.uint8)
        features["imputed_days_7"] = imputed.rolling(7, min_periods=7).sum()
        features["imputed_ratio_30"] = imputed.rolling(30, min_periods=30).mean()
        features["max_imputed_run_30"] = imputed.rolling(30, min_periods=30).apply(
            _longest_true_run, raw=True
        )

    frame = pd.DataFrame(features, index=data.index)
    feature_columns = tuple(frame.columns)
    frame["target_timestamp"] = pd.Series(data.index, index=data.index).shift(-1)
    frame["target_delta"] = data["co2"].shift(-1) - data["co2"]
    frame["target_is_imputed"] = data["is_imputed"].shift(-1, fill_value=True).astype(bool)

    # A target is scientifically evaluable only when it is a real observation.
    eligible_target = frame["target_delta"].notna() & ~frame["target_is_imputed"]
    complete_features = frame.loc[:, feature_columns].notna().all(axis=1)
    frame = frame.loc[eligible_target & complete_features].copy()
    if frame.empty:
        raise DataValidationError(
            "No supervised samples remain after feature completeness and observed-target filtering."
        )
    return FeatureDataset(frame=frame, feature_columns=feature_columns)
