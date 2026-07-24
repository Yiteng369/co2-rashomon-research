from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from co2_rashomon.config import DataConfig, FeatureConfig, SplitConfig
from co2_rashomon.data import prepare_daily_series
from co2_rashomon.features import build_feature_dataset
from co2_rashomon.errors import DataValidationError
from co2_rashomon.splitting import chronological_split


def test_forward_fill_is_causal_and_flagged(tmp_path: Path) -> None:
    path = tmp_path / "gaps.csv"
    pd.DataFrame(
        {
            "timestamp": pd.date_range("2020-01-01", periods=4, freq="D"),
            "co2": [400.0, np.nan, 410.0, 411.0],
            "valid_hours": [24, 0, 24, 24],
            "is_imputed": [False, False, False, False],
        }
    ).to_csv(path, index=False)
    prepared = prepare_daily_series(
        DataConfig(
            path=path,
            station_column=None,
            interpolation_method="forward",
            max_interpolation_gap_days=1,
        )
    )
    assert prepared.frame.loc["2020-01-02", "co2"] == 400.0
    assert bool(prepared.frame.loc["2020-01-02", "is_imputed"])
    assert prepared.frame.loc["2020-01-03", "co2"] == 410.0


def test_imputed_targets_are_excluded_and_splits_are_purged(pilot_csv: Path) -> None:
    prepared = prepare_daily_series(DataConfig(path=pilot_csv, station_id="TEST"))
    dataset = build_feature_dataset(prepared.frame, FeatureConfig())

    imputed_target_date = prepared.frame.index[210]
    assert imputed_target_date not in set(pd.to_datetime(dataset.frame["target_timestamp"]))
    assert not dataset.frame["target_is_imputed"].any()

    split = chronological_split(dataset.frame, SplitConfig(purge_gap_days=30))
    assert split.validation.index.min() > split.train.index.max() + pd.Timedelta(days=30)
    raw_validation_boundary = dataset.frame.iloc[
        int(np.floor(len(dataset.frame) * 0.8)) - 1
    ].name
    assert split.test.index.min() > raw_validation_boundary + pd.Timedelta(days=30)


def test_duplicate_daily_dates_are_not_aggregated(tmp_path: Path) -> None:
    path = tmp_path / "duplicates.csv"
    pd.DataFrame(
        {
            "timestamp": ["2020-01-01", "2020-01-01", "2020-01-02"],
            "co2": [400.0, 401.0, 402.0],
        }
    ).to_csv(path, index=False)
    with pytest.raises(DataValidationError, match="duplicate dates"):
        prepare_daily_series(DataConfig(path=path, station_column=None))
