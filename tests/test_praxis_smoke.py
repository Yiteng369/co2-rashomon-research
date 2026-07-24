from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from co2_rashomon.config import FeatureConfig, load_config
from co2_rashomon.errors import DataValidationError
from co2_rashomon.features import build_feature_dataset
from co2_rashomon.instability import functional_deduplicate, point_instability
from co2_rashomon.praxis_adapter import describe_extraction_scope


def test_smoke_configuration_has_authorised_limits() -> None:
    project_root = Path(__file__).resolve().parents[1]
    config = load_config(project_root / "configs" / "pilot_praxis_smoke.yaml")

    assert config.praxis.depth == 2
    assert config.praxis.lambda_reg == 0.02
    assert config.praxis.epsilon == 0.01
    assert config.praxis.max_extracted_trees == 1000
    assert config.project.random_seed == 42
    assert config.split.train_fraction == 0.60
    assert config.split.validation_fraction == 0.20
    assert config.split.test_fraction == 0.20
    assert config.split.purge_gap_days == 30
    assert config.target.method == "zero"
    assert config.data.expected_intake_height == 15.0
    assert config.data.interpolation_method == "none"
    assert config.data.max_interpolation_gap_days == 0


def test_prediction_rows_align_exactly_with_dates() -> None:
    dates = pd.date_range("2021-01-01", periods=3)
    predictions = np.array([[0, 1, 0], [1, 1, 0]], dtype=np.uint8)
    truth = pd.Series([0, 1, 1], index=dates, dtype=np.uint8)

    points = point_instability(predictions, truth, threshold=0.5, timestamps=dates)
    assert points.index.equals(dates.rename("timestamp"))
    with pytest.raises(DataValidationError, match="lengths do not match"):
        point_instability(predictions[:, :2], truth, threshold=0.5, timestamps=dates)


def test_functional_deduplication_uses_combined_validation_and_test_vectors() -> None:
    validation = np.array([[0, 1], [0, 1], [0, 1]], dtype=np.uint8)
    test = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.uint8)
    result = functional_deduplicate(validation, test)

    assert result.groups == ((0, 1), (2,))
    assert result.representative_indices == (0, 2)


def test_calendar_gap_invalidates_lag_and_rolling_samples() -> None:
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    daily = pd.DataFrame(
        {
            "co2": 400.0 + np.arange(100, dtype=float) * 0.1,
            "is_imputed": False,
            "valid_hours": 24,
        },
        index=dates,
    )
    daily.loc[dates[45], "co2"] = np.nan

    dataset = build_feature_dataset(daily, FeatureConfig())
    invalid_dates = pd.date_range(dates[44], dates[74], freq="D")
    assert dataset.frame.index.intersection(invalid_dates).empty
    assert dates[75] in dataset.frame.index


def test_extracted_subset_is_never_labelled_complete() -> None:
    assert describe_extraction_scope(5000, 1000) == "extracted_subset"
    assert describe_extraction_scope(1000, 1000) == "complete_eligible_set"
