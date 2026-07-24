from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from co2_rashomon.config import PraxisConfig
from co2_rashomon.praxis_adapter import PraxisAdapter
from co2_rashomon.errors import DataValidationError


class _DocumentedApiFake:
    prediction_calls = 0
    def fit(self, x, y, **kwargs) -> None:
        assert kwargs["lambda_reg"] == 0.01
        assert kwargs["depth_budget"] == 3
        assert kwargs["rashomon_mult"] == 0.03
        self.was_fit = True

    def count_trees(self) -> int:
        return 3

    def count_trees_within_mult(self, mult: float) -> int:
        assert mult == 0.03
        return 2

    def get_root_histogram(self) -> list[tuple[int, int]]:
        return [(5, 1), (6, 1), (7, 1)]

    def get_min_objective(self) -> int:
        return 5

    def get_tree_objective(self, index: int) -> tuple[int, float]:
        return 5 + index, 0.5 + index / 10

    def get_predictions(self, index: int, x: np.ndarray) -> np.ndarray:
        type(self).prediction_calls += 1
        return np.logical_xor(x[:, 0], index).astype(np.uint8)

    def get_tree_paths(self, index: int) -> tuple[list[list[int]], list[int]]:
        return [[1], [-1]], [1 - index, index]


def test_adapter_uses_documented_api_and_shapes(monkeypatch) -> None:
    _DocumentedApiFake.prediction_calls = 0
    adapter = PraxisAdapter(PraxisConfig(max_extracted_trees=10), random_seed=42)
    monkeypatch.setattr(adapter, "_load_class", lambda: (_DocumentedApiFake, "0.0.30"))
    x_train = pd.DataFrame({"a": [0, 1, 0, 1], "b": [1, 1, 0, 0]}, dtype=np.uint8)
    y_train = pd.Series([0, 1, 0, 1], dtype=np.uint8)
    result = adapter.fit_generate(x_train, y_train, x_train.iloc[:2], x_train.iloc[2:])

    assert result.total_enumerated_trees == 3
    assert result.eligible_trees == 2
    assert result.evaluated_tree_indices == (0, 1)
    assert result.train_predictions.shape == (2, 4)
    assert result.validation_predictions.shape == (2, 2)
    assert result.test_predictions.shape == (2, 2)
    assert result.extraction_scope == "complete_eligible_set"
    assert result.leaf_counts.tolist() == [2, 2]
    assert result.used_feature_indices == ((0,), (0,))
    assert result.feature_split_counts == ({0: 1}, {0: 1})
    assert all(
        item["validation_exact_match"] and item["test_exact_match"]
        for item in result.path_prediction_checks
    )


def test_count_preflight_stops_before_materialisation(monkeypatch) -> None:
    _DocumentedApiFake.prediction_calls = 0
    adapter = PraxisAdapter(PraxisConfig(max_extracted_trees=10), random_seed=42)
    monkeypatch.setattr(adapter, "_load_class", lambda: (_DocumentedApiFake, "0.0.30"))
    x = pd.DataFrame({"a": [0, 1, 0, 1]}, dtype=np.uint8)
    y = pd.Series([0, 1, 0, 1], dtype=np.uint8)
    with pytest.raises(DataValidationError, match="before model materialisation"):
        adapter.fit_generate(
            x,
            y,
            x.iloc[:2],
            x.iloc[2:],
            expected_minimum_objective=5,
            expected_eligible_bound=5,
            expected_eligible_trees=9_542,
        )
    assert _DocumentedApiFake.prediction_calls == 0
