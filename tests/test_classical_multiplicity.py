from __future__ import annotations

import inspect

import numpy as np
import pytest

from co2_rashomon.classical_multiplicity import (
    assert_classical_multiplicity_invariants,
    compute_test_ambiguity_discrepancy,
)
from co2_rashomon.errors import DataValidationError


def _synthetic_predictions() -> np.ndarray:
    return np.array(
        [
            [0, 0, 0, 0, 0],  # recorded baseline
            [0, 1, 0, 0, 0],
            [0, 1, 0, 0, 0],  # duplicate test prediction
            [1, 0, 1, 0, 0],
            [1, 0, 1, 0, 0],  # duplicate maximum-discrepancy pattern
        ],
        dtype=np.uint8,
    )


def test_definitions_counts_bounds_baseline_and_deterministic_tie() -> None:
    result = compute_test_ambiguity_discrepancy(
        _synthetic_predictions(),
        tree_ids=(10, 11, 12, 13, 14),
        baseline_tree_id=10,
    )

    assert result.test_date_count == 5
    assert result.analyzed_tree_count == 5
    assert result.unique_test_prediction_count == 3
    assert result.deduplication_removed_count == 2
    assert result.baseline_tree_id == 10
    assert result.baseline_extraction_index == 0
    assert np.array_equal(result.tree_conflict_counts, [0, 1, 1, 2, 2])
    assert np.array_equal(result.any_conflict_by_date, [True, True, True, False, False])
    assert np.array_equal(
        result.unique_conflicting_prediction_counts_by_date, [1, 1, 1, 0, 0]
    )
    assert result.ambiguity_count == 3
    assert result.test_ambiguity == pytest.approx(3 / 5)
    assert result.discrepancy_count == 2
    assert result.test_discrepancy == pytest.approx(2 / 5)
    assert 0.0 <= result.test_discrepancy <= result.test_ambiguity <= 1.0
    assert result.tree_conflict_counts[result.baseline_extraction_index] == 0
    assert result.maximum_discrepancy_tree_id == 13
    assert result.maximum_discrepancy_extraction_index == 3
    assert result.maximum_discrepancy_tie_tree_ids == (13, 14)
    assert result.deduplicated_ambiguity_count == result.ambiguity_count
    assert result.deduplicated_discrepancy_count == result.discrepancy_count
    assert result.deduplication_invariant
    assert_classical_multiplicity_invariants(result)
    assert not result.baseline_prediction.flags.writeable
    assert not result.tree_conflict_counts.flags.writeable
    assert not result.any_conflict_by_date.flags.writeable


def test_duplicate_rows_and_weighting_cannot_change_the_measures() -> None:
    full = compute_test_ambiguity_discrepancy(
        _synthetic_predictions(),
        tree_ids=(10, 11, 12, 13, 14),
        baseline_tree_id=10,
    )
    deduplicated = compute_test_ambiguity_discrepancy(
        np.array(
            [[0, 0, 0, 0, 0], [0, 1, 0, 0, 0], [1, 0, 1, 0, 0]],
            dtype=np.uint8,
        ),
        tree_ids=(10, 11, 13),
        baseline_tree_id=10,
    )
    assert full.ambiguity_count == deduplicated.ambiguity_count
    assert full.discrepancy_count == deduplicated.discrepancy_count
    assert full.test_ambiguity == deduplicated.test_ambiguity
    assert full.test_discrepancy == deduplicated.test_discrepancy

    signature = inspect.signature(compute_test_ambiguity_discrepancy)
    assert tuple(signature.parameters) == (
        "test_predictions",
        "tree_ids",
        "baseline_tree_id",
    )
    with pytest.raises(TypeError):
        compute_test_ambiguity_discrepancy(
            _synthetic_predictions(),
            tree_ids=(10, 11, 12, 13, 14),
            baseline_tree_id=10,
            weights=np.ones(5),  # type: ignore[call-arg]
        )


def test_test_labels_cannot_enter_the_metric_api() -> None:
    signature = inspect.signature(compute_test_ambiguity_discrepancy)
    assert all("label" not in name for name in signature.parameters)
    with pytest.raises(TypeError):
        compute_test_ambiguity_discrepancy(
            _synthetic_predictions(),
            tree_ids=(10, 11, 12, 13, 14),
            baseline_tree_id=10,
            test_labels=np.array([0, 1, 0, 1, 0]),  # type: ignore[call-arg]
        )


@pytest.mark.parametrize(
    ("predictions", "tree_ids", "baseline", "match"),
    (
        (_synthetic_predictions(), (10, 11, 12, 13, 14), 99, "absent"),
        (_synthetic_predictions(), (10, 11), 10, "prediction rows"),
        (_synthetic_predictions(), (10, 11, 11, 13, 14), 10, "unique"),
        (np.array([[0, 2]], dtype=int), (10,), 10, "finite 0/1"),
        (np.array([0, 1], dtype=int), (10,), 10, "shape"),
    ),
)
def test_invalid_or_misaligned_inputs_fail_closed(
    predictions: np.ndarray,
    tree_ids: tuple[int, ...],
    baseline: int,
    match: str,
) -> None:
    with pytest.raises(DataValidationError, match=match):
        compute_test_ambiguity_discrepancy(
            predictions, tree_ids=tree_ids, baseline_tree_id=baseline
        )
