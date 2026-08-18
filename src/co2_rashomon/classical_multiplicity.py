"""Classical test ambiguity and test discrepancy for frozen classifiers.

The public calculation is deliberately label-free.  It accepts only the
individual-tree test prediction matrix, the aligned tree identifiers, and the
identifier of the already-recorded baseline tree.  Dates, labels, vote
weights, validation scores, and model-selection information cannot enter the
two multiplicity measures through this API.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from co2_rashomon.errors import DataValidationError


def _readonly(values: Any, *, dtype: Any) -> np.ndarray:
    result = np.array(values, dtype=dtype, copy=True, order="C")
    result.setflags(write=False)
    return result


def _binary_prediction_matrix(values: Any) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != 2 or raw.shape[0] < 1 or raw.shape[1] < 1:
        raise DataValidationError(
            "test_predictions must have non-empty shape (trees, test dates)."
        )
    try:
        numeric = raw.astype(float, copy=False)
    except (TypeError, ValueError) as error:
        raise DataValidationError(
            "test_predictions must contain numeric binary values."
        ) from error
    if not np.isfinite(numeric).all() or not np.all(
        (numeric == 0.0) | (numeric == 1.0)
    ):
        raise DataValidationError(
            "test_predictions must contain only finite 0/1 values."
        )
    return np.ascontiguousarray(numeric, dtype=np.uint8)


def _aligned_tree_ids(values: Sequence[int], expected_count: int) -> tuple[int, ...]:
    try:
        tree_ids = tuple(int(value) for value in values)
    except (TypeError, ValueError) as error:
        raise DataValidationError("tree_ids must contain integer-like values.") from error
    if len(tree_ids) != expected_count:
        raise DataValidationError(
            f"Received {len(tree_ids)} tree IDs for {expected_count} prediction rows."
        )
    if len(set(tree_ids)) != len(tree_ids):
        raise DataValidationError("tree_ids must be unique.")
    return tree_ids


@dataclass(frozen=True, slots=True, eq=False)
class ClassicalMultiplicityResult:
    """Label-free classical multiplicity statistics on frozen test dates."""

    test_date_count: int
    analyzed_tree_count: int
    unique_test_prediction_count: int
    baseline_tree_id: int
    baseline_extraction_index: int
    ambiguity_count: int
    test_ambiguity: float
    discrepancy_count: int
    test_discrepancy: float
    maximum_discrepancy_tree_id: int
    maximum_discrepancy_extraction_index: int
    maximum_discrepancy_tie_tree_ids: tuple[int, ...]
    baseline_prediction: np.ndarray = field(repr=False)
    tree_conflict_counts: np.ndarray = field(repr=False)
    any_conflict_by_date: np.ndarray = field(repr=False)
    unique_conflicting_prediction_counts_by_date: np.ndarray = field(repr=False)
    deduplicated_ambiguity_count: int
    deduplicated_discrepancy_count: int

    @property
    def deduplication_removed_count(self) -> int:
        return self.analyzed_tree_count - self.unique_test_prediction_count

    @property
    def deduplication_invariant(self) -> bool:
        return (
            self.ambiguity_count == self.deduplicated_ambiguity_count
            and self.discrepancy_count == self.deduplicated_discrepancy_count
        )


def compute_test_ambiguity_discrepancy(
    test_predictions: Any,
    *,
    tree_ids: Sequence[int],
    baseline_tree_id: int,
) -> ClassicalMultiplicityResult:
    """Compute test ambiguity and test discrepancy from individual trees.

    Rows retain their supplied deterministic extraction order.  If several
    trees attain the maximum discrepancy, the first extraction row is used as
    the reported tree while every tied tree ID is retained for audit.
    """

    predictions = _binary_prediction_matrix(test_predictions)
    aligned_ids = _aligned_tree_ids(tree_ids, predictions.shape[0])
    try:
        normalized_baseline_id = int(baseline_tree_id)
        baseline_position = aligned_ids.index(normalized_baseline_id)
    except (TypeError, ValueError) as error:
        raise DataValidationError(
            f"Recorded baseline tree {baseline_tree_id!r} is absent from the analyzed set."
        ) from error

    baseline_prediction = predictions[baseline_position]
    conflicts = predictions != baseline_prediction
    tree_conflict_counts = conflicts.sum(axis=1, dtype=np.int64)
    any_conflict_by_date = conflicts.any(axis=0)
    ambiguity_count = int(any_conflict_by_date.sum())
    discrepancy_count = int(tree_conflict_counts.max())
    maximum_positions = np.flatnonzero(tree_conflict_counts == discrepancy_count)
    maximum_position = int(maximum_positions[0])

    unique_predictions = np.unique(predictions, axis=0)
    unique_conflicts = unique_predictions != baseline_prediction
    deduplicated_any_conflict = unique_conflicts.any(axis=0)
    deduplicated_conflict_counts = unique_conflicts.sum(axis=1, dtype=np.int64)
    deduplicated_ambiguity_count = int(deduplicated_any_conflict.sum())
    deduplicated_discrepancy_count = int(deduplicated_conflict_counts.max())
    unique_conflicting_counts = unique_conflicts.sum(axis=0, dtype=np.int64)

    result = ClassicalMultiplicityResult(
        test_date_count=int(predictions.shape[1]),
        analyzed_tree_count=int(predictions.shape[0]),
        unique_test_prediction_count=int(unique_predictions.shape[0]),
        baseline_tree_id=normalized_baseline_id,
        baseline_extraction_index=baseline_position,
        ambiguity_count=ambiguity_count,
        test_ambiguity=ambiguity_count / predictions.shape[1],
        discrepancy_count=discrepancy_count,
        test_discrepancy=discrepancy_count / predictions.shape[1],
        maximum_discrepancy_tree_id=aligned_ids[maximum_position],
        maximum_discrepancy_extraction_index=maximum_position,
        maximum_discrepancy_tie_tree_ids=tuple(
            aligned_ids[int(position)] for position in maximum_positions
        ),
        baseline_prediction=_readonly(baseline_prediction, dtype=np.uint8),
        tree_conflict_counts=_readonly(tree_conflict_counts, dtype=np.int64),
        any_conflict_by_date=_readonly(any_conflict_by_date, dtype=bool),
        unique_conflicting_prediction_counts_by_date=_readonly(
            unique_conflicting_counts, dtype=np.int64
        ),
        deduplicated_ambiguity_count=deduplicated_ambiguity_count,
        deduplicated_discrepancy_count=deduplicated_discrepancy_count,
    )
    assert_classical_multiplicity_invariants(result)
    return result


def assert_classical_multiplicity_invariants(
    result: ClassicalMultiplicityResult,
) -> None:
    """Validate the defining bounds, counts, baseline, and deduplication rules."""

    if result.test_date_count < 1 or result.analyzed_tree_count < 1:
        raise DataValidationError("Multiplicity dimensions must be positive.")
    if not 0.0 <= result.test_ambiguity <= 1.0:
        raise DataValidationError("test ambiguity must be in [0, 1].")
    if not 0.0 <= result.test_discrepancy <= 1.0:
        raise DataValidationError("test discrepancy must be in [0, 1].")
    if result.test_discrepancy > result.test_ambiguity:
        raise DataValidationError("test discrepancy cannot exceed test ambiguity.")
    if result.ambiguity_count != int(result.any_conflict_by_date.sum()):
        raise DataValidationError(
            "ambiguity_count does not equal the number of dates with any conflict."
        )
    if result.discrepancy_count != int(result.tree_conflict_counts.max()):
        raise DataValidationError(
            "discrepancy_count is not the largest single-tree conflict count."
        )
    if result.tree_conflict_counts[result.baseline_extraction_index] != 0:
        raise DataValidationError("The baseline tree must have zero self-conflict.")
    if not result.deduplication_invariant:
        raise DataValidationError(
            "Tree and test-prediction-deduplicated multiplicity values differ."
        )
    if not 1 <= result.unique_test_prediction_count <= result.analyzed_tree_count:
        raise DataValidationError("The unique test prediction count is invalid.")
    if len(result.baseline_prediction) != result.test_date_count:
        raise DataValidationError("The baseline prediction vector is misaligned.")
    if len(result.tree_conflict_counts) != result.analyzed_tree_count:
        raise DataValidationError("The per-tree conflict counts are misaligned.")
    if len(result.any_conflict_by_date) != result.test_date_count or len(
        result.unique_conflicting_prediction_counts_by_date
    ) != result.test_date_count:
        raise DataValidationError("The date-level conflict arrays are misaligned.")
    if result.maximum_discrepancy_tree_id not in result.maximum_discrepancy_tie_tree_ids:
        raise DataValidationError("The reported discrepancy tree is not in the tie set.")
