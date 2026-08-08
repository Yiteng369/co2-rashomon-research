"""Pure, leakage-safe utilities for the robustness revision.

The module has no file readers, writers, command-line entry point, or model
fitting.  Validation competence is frozen by :func:`freeze_validation_competence`
in an object that contains no test predictions or test-derived fields.  Test
prediction grouping is a separate, subsequent operation.
"""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from co2_rashomon.errors import DataValidationError


COMPETENCE_DELTAS = (0.01, 0.02, 0.03)
INSTABILITY_THRESHOLD = 0.50
BOOTSTRAP_BLOCK_DAYS = 30
BOOTSTRAP_REPLICATES = 2_000
DEFAULT_RANDOM_SEED = 42
SINGLE_CLASS_BOOTSTRAP_POLICY = "exclude_invalid_replicate_without_resampling"

COMBINED_SIGNATURE_SCHEME = "A"
TEST_ONLY_SIGNATURE_SCHEME = "B"
EQUAL_TREE_SCHEME = "C"
SIGNATURE_SCHEMES = (
    COMBINED_SIGNATURE_SCHEME,
    TEST_ONLY_SIGNATURE_SCHEME,
    EQUAL_TREE_SCHEME,
)
SIGNATURE_SCHEME_LABELS = {
    COMBINED_SIGNATURE_SCHEME: "combined_signature_equal_function",
    TEST_ONLY_SIGNATURE_SCHEME: "test_only_signature_equal_function",
    EQUAL_TREE_SCHEME: "equal_tree",
}


def _readonly(values: np.ndarray, *, dtype: Any | None = None) -> np.ndarray:
    result = np.array(values, dtype=dtype, copy=True, order="C")
    result.setflags(write=False)
    return result


def _binary_vector(
    values: Sequence[int] | np.ndarray,
    name: str,
    *,
    expected_length: int | None = None,
) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != 1 or raw.size < 1:
        raise DataValidationError(f"{name} must be a non-empty one-dimensional vector.")
    try:
        numeric = raw.astype(float, copy=False)
    except (TypeError, ValueError) as error:
        raise DataValidationError(f"{name} must contain numeric binary values.") from error
    if not np.isfinite(numeric).all() or not np.all((numeric == 0.0) | (numeric == 1.0)):
        raise DataValidationError(f"{name} must contain only finite 0/1 values.")
    if expected_length is not None and len(raw) != expected_length:
        raise DataValidationError(
            f"{name} has {len(raw)} values; expected {expected_length}."
        )
    return np.ascontiguousarray(numeric, dtype=np.uint8)


def _binary_matrix(values: Any, name: str) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != 2 or raw.shape[0] < 1 or raw.shape[1] < 1:
        raise DataValidationError(
            f"{name} must have shape (trees, dates) with both dimensions non-empty."
        )
    try:
        numeric = raw.astype(float, copy=False)
    except (TypeError, ValueError) as error:
        raise DataValidationError(f"{name} must contain numeric binary values.") from error
    if not np.isfinite(numeric).all() or not np.all((numeric == 0.0) | (numeric == 1.0)):
        raise DataValidationError(f"{name} must contain only finite 0/1 values.")
    return np.ascontiguousarray(numeric, dtype=np.uint8)


def _tree_id_tuple(tree_ids: Sequence[int] | None, count: int) -> tuple[int, ...]:
    if tree_ids is None:
        result = tuple(range(count))
    else:
        try:
            result = tuple(int(value) for value in tree_ids)
        except (TypeError, ValueError) as error:
            raise DataValidationError("Tree IDs must be integer-like values.") from error
    if len(result) != count:
        raise DataValidationError(f"Received {len(result)} tree IDs for {count} rows.")
    if len(set(result)) != len(result):
        raise DataValidationError("Tree IDs must be unique.")
    return result


def _datetime_index(values: Sequence[Any] | pd.Index, name: str = "dates") -> pd.DatetimeIndex:
    try:
        index = pd.DatetimeIndex(pd.to_datetime(values))
    except (TypeError, ValueError) as error:
        raise DataValidationError(f"{name} cannot be converted to datetimes.") from error
    if len(index) < 1 or index.hasnans:
        raise DataValidationError(f"{name} must be non-empty and contain no missing dates.")
    if index.has_duplicates or not index.is_monotonic_increasing:
        raise DataValidationError(f"{name} must be unique and chronologically increasing.")
    return index


def array_sha256(values: Any) -> str:
    """Hash an array together with its shape and dtype."""

    array = np.ascontiguousarray(np.asarray(values))
    if array.dtype.hasobject:
        raise DataValidationError("Object arrays do not have a stable binary hash contract.")
    digest = hashlib.sha256()
    digest.update(repr(tuple(int(value) for value in array.shape)).encode("ascii"))
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def dates_sha256(values: Sequence[Any] | pd.Index) -> str:
    """Hash normalized nanosecond timestamps, preserving chronological order."""

    index = _datetime_index(values)
    return array_sha256(index.asi8.astype(np.int64, copy=False))


@dataclass(frozen=True, slots=True)
class BinaryMetrics:
    accuracy: float
    balanced_accuracy: float
    f1: float
    mcc: float
    true_negative: int
    false_positive: int
    false_negative: int
    true_positive: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "accuracy": self.accuracy,
            "balanced_accuracy": self.balanced_accuracy,
            "f1": self.f1,
            "mcc": self.mcc,
            "true_negative": self.true_negative,
            "false_positive": self.false_positive,
            "false_negative": self.false_negative,
            "true_positive": self.true_positive,
        }


def binary_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    prediction: Sequence[int] | np.ndarray,
) -> BinaryMetrics:
    """Compute deterministic binary metrics, requiring both true classes."""

    truth = _binary_vector(y_true, "y_true")
    predicted = _binary_vector(prediction, "prediction", expected_length=len(truth))
    negative = int((truth == 0).sum())
    positive = int((truth == 1).sum())
    if negative < 1 or positive < 1:
        raise DataValidationError("Balanced accuracy requires both true classes.")

    true_negative = int(((truth == 0) & (predicted == 0)).sum())
    false_positive = int(((truth == 0) & (predicted == 1)).sum())
    false_negative = int(((truth == 1) & (predicted == 0)).sum())
    true_positive = int(((truth == 1) & (predicted == 1)).sum())
    total = len(truth)
    accuracy = (true_negative + true_positive) / total
    balanced_accuracy = 0.5 * (
        true_negative / negative + true_positive / positive
    )
    f1_denominator = 2 * true_positive + false_positive + false_negative
    f1 = 2 * true_positive / f1_denominator if f1_denominator else 0.0
    mcc_denominator = math.sqrt(
        float(
            (true_positive + false_positive)
            * (true_positive + false_negative)
            * (true_negative + false_positive)
            * (true_negative + false_negative)
        )
    )
    mcc = (
        (true_positive * true_negative - false_positive * false_negative)
        / mcc_denominator
        if mcc_denominator
        else 0.0
    )
    return BinaryMetrics(
        accuracy=float(accuracy),
        balanced_accuracy=float(balanced_accuracy),
        f1=float(f1),
        mcc=float(mcc),
        true_negative=true_negative,
        false_positive=false_positive,
        false_negative=false_negative,
        true_positive=true_positive,
    )


@dataclass(frozen=True, slots=True)
class VoteStatistics:
    p_increase: np.ndarray = field(repr=False, compare=False)
    instability_u: np.ndarray = field(repr=False, compare=False)
    majority_prediction: np.ndarray = field(repr=False, compare=False)
    unanimous: np.ndarray = field(repr=False, compare=False)
    unstable: np.ndarray = field(repr=False, compare=False)
    tree_or_function_count: int
    instability_threshold: float = INSTABILITY_THRESHOLD
    majority_tie_rule: str = "positive_on_exact_half"
    instability_rule: str = "strictly_greater_than_0.50"


def vote_statistics(predictions: Any) -> VoteStatistics:
    """Compute equal-weight votes and ``U=4p(1-p)`` with strict ``U > .5``."""

    matrix = _binary_matrix(predictions, "predictions")
    p_increase = matrix.mean(axis=0, dtype=float)
    instability = 4.0 * p_increase * (1.0 - p_increase)
    majority = (p_increase >= 0.5).astype(np.uint8)
    unanimous = (p_increase == 0.0) | (p_increase == 1.0)
    unstable = instability > INSTABILITY_THRESHOLD
    result = VoteStatistics(
        p_increase=_readonly(p_increase, dtype=float),
        instability_u=_readonly(instability, dtype=float),
        majority_prediction=_readonly(majority, dtype=np.uint8),
        unanimous=_readonly(unanimous, dtype=bool),
        unstable=_readonly(unstable, dtype=bool),
        tree_or_function_count=int(matrix.shape[0]),
    )
    assert_vote_invariants(result)
    return result


def assert_vote_invariants(vote: VoteStatistics, *, tolerance: float = 1e-12) -> None:
    """Raise if U, unanimity, balance, or strict-threshold invariants fail."""

    arrays = (
        vote.p_increase,
        vote.instability_u,
        vote.majority_prediction,
        vote.unanimous,
        vote.unstable,
    )
    lengths = {len(value) for value in arrays}
    if len(lengths) != 1 or next(iter(lengths), 0) < 1:
        raise DataValidationError("Vote-statistic arrays are not aligned and non-empty.")
    if not np.isfinite(vote.instability_u).all() or np.any(
        (vote.instability_u < -tolerance) | (vote.instability_u > 1.0 + tolerance)
    ):
        raise DataValidationError("Instability U must remain in [0, 1].")
    if not np.allclose(vote.instability_u[vote.unanimous], 0.0, atol=tolerance):
        raise DataValidationError("Unanimous dates must have U=0.")
    balanced = np.isclose(vote.p_increase, 0.5, atol=tolerance, rtol=0.0)
    if balanced.any() and not np.allclose(
        vote.instability_u[balanced], 1.0, atol=tolerance
    ):
        raise DataValidationError("Exactly balanced votes must have U=1.")
    if not np.array_equal(vote.unstable, vote.instability_u > INSTABILITY_THRESHOLD):
        raise DataValidationError("The robustness protocol requires strict U > 0.50.")


@dataclass(frozen=True, slots=True)
class SignatureGroup:
    signature_sha256: str
    representative_position: int
    representative_tree_id: int
    member_positions: tuple[int, ...]
    member_tree_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class SignatureGrouping:
    scheme: str
    scheme_label: str
    tree_ids: tuple[int, ...]
    groups: tuple[SignatureGroup, ...]
    extracted_tree_count: int
    unique_function_count: int | None
    largest_equivalence_group_size: int
    validation_date_count: int | None
    test_date_count: int
    signature_input_sha256: str

    @property
    def representative_positions(self) -> tuple[int, ...]:
        return tuple(group.representative_position for group in self.groups)


def group_prediction_signatures(
    scheme: str,
    *,
    test_predictions: Any,
    validation_predictions: Any | None = None,
    tree_ids: Sequence[int] | None = None,
) -> SignatureGrouping:
    """Apply fixed prediction-only grouping scheme A, B, or C.

    Scheme A groups concatenated validation and test predictions.  Scheme B
    groups test predictions only.  Scheme C creates one singleton group per
    extracted tree.  This API deliberately accepts no labels.
    """

    normalized_scheme = str(scheme).upper()
    if normalized_scheme not in SIGNATURE_SCHEMES:
        raise DataValidationError(f"Unknown weighting scheme {scheme!r}.")
    test_matrix = _binary_matrix(test_predictions, "test_predictions")
    ids = _tree_id_tuple(tree_ids, test_matrix.shape[0])

    if normalized_scheme == COMBINED_SIGNATURE_SCHEME:
        if validation_predictions is None:
            raise DataValidationError("Scheme A requires validation predictions.")
        validation_matrix = _binary_matrix(
            validation_predictions, "validation_predictions"
        )
        if validation_matrix.shape[0] != test_matrix.shape[0]:
            raise DataValidationError(
                "Validation and test prediction matrices contain different trees."
            )
        signature_matrix = np.concatenate(
            (validation_matrix, test_matrix), axis=1, dtype=np.uint8
        )
        validation_count: int | None = int(validation_matrix.shape[1])
    else:
        if validation_predictions is not None:
            raise DataValidationError(
                f"Scheme {normalized_scheme} must not inspect validation predictions."
            )
        signature_matrix = test_matrix
        validation_count = None

    groups: list[SignatureGroup] = []
    if normalized_scheme == EQUAL_TREE_SCHEME:
        for position, tree_id in enumerate(ids):
            signature = (
                b"C"
                + int(position).to_bytes(8, "little", signed=False)
                + np.ascontiguousarray(signature_matrix[position]).tobytes()
            )
            groups.append(
                SignatureGroup(
                    signature_sha256=hashlib.sha256(signature).hexdigest(),
                    representative_position=position,
                    representative_tree_id=tree_id,
                    member_positions=(position,),
                    member_tree_ids=(tree_id,),
                )
            )
    else:
        grouped_positions: OrderedDict[bytes, list[int]] = OrderedDict()
        for position, prediction in enumerate(signature_matrix):
            signature = np.ascontiguousarray(prediction, dtype=np.uint8).tobytes()
            grouped_positions.setdefault(signature, []).append(position)
        for signature, positions in grouped_positions.items():
            members = tuple(int(value) for value in positions)
            groups.append(
                SignatureGroup(
                    signature_sha256=hashlib.sha256(signature).hexdigest(),
                    representative_position=members[0],
                    representative_tree_id=ids[members[0]],
                    member_positions=members,
                    member_tree_ids=tuple(ids[position] for position in members),
                )
            )

    result = SignatureGrouping(
        scheme=normalized_scheme,
        scheme_label=SIGNATURE_SCHEME_LABELS[normalized_scheme],
        tree_ids=ids,
        groups=tuple(groups),
        extracted_tree_count=len(ids),
        unique_function_count=(
            None if normalized_scheme == EQUAL_TREE_SCHEME else len(groups)
        ),
        largest_equivalence_group_size=max(len(group.member_positions) for group in groups),
        validation_date_count=validation_count,
        test_date_count=int(test_matrix.shape[1]),
        signature_input_sha256=array_sha256(signature_matrix),
    )
    assert_grouping_invariants(result)
    return result


def assert_grouping_invariants(grouping: SignatureGrouping) -> None:
    """Verify deterministic complete, non-overlapping row membership."""

    if grouping.scheme not in SIGNATURE_SCHEMES or not grouping.groups:
        raise DataValidationError("A signature grouping must use a known non-empty scheme.")
    observed_positions: list[int] = []
    observed_ids: list[int] = []
    for group in grouping.groups:
        if not group.member_positions or len(group.member_positions) != len(
            group.member_tree_ids
        ):
            raise DataValidationError("A signature group has invalid membership.")
        if group.representative_position != group.member_positions[0]:
            raise DataValidationError("A representative must be the first group position.")
        if group.representative_tree_id != group.member_tree_ids[0]:
            raise DataValidationError("A representative tree ID must be the first member.")
        observed_positions.extend(group.member_positions)
        observed_ids.extend(group.member_tree_ids)
    if sorted(observed_positions) != list(range(grouping.extracted_tree_count)):
        raise DataValidationError("Grouping does not partition every prediction row exactly once.")
    if sorted(observed_ids) != sorted(grouping.tree_ids):
        raise DataValidationError("Grouping tree IDs do not match the supplied tree IDs.")
    if grouping.largest_equivalence_group_size != max(
        len(group.member_positions) for group in grouping.groups
    ):
        raise DataValidationError("Largest equivalence-group size is inconsistent.")
    if grouping.scheme == EQUAL_TREE_SCHEME and any(
        len(group.member_positions) != 1 for group in grouping.groups
    ):
        raise DataValidationError("Equal-tree weighting requires singleton groups.")


def assert_grouping_alignment(
    grouping: SignatureGrouping,
    *,
    test_predictions: Any,
    validation_predictions: Any | None = None,
    tree_ids: Sequence[int] | None = None,
) -> None:
    """Recreate a grouping to verify prediction-row and date-domain alignment."""

    recreated = group_prediction_signatures(
        grouping.scheme,
        test_predictions=test_predictions,
        validation_predictions=validation_predictions,
        tree_ids=tree_ids,
    )
    if recreated != grouping:
        raise DataValidationError("Signature grouping does not recreate exactly.")


def representative_test_predictions(
    grouping: SignatureGrouping,
    test_predictions: Any,
    *,
    tree_ids: Sequence[int] | None = None,
) -> np.ndarray:
    """Return one aligned test prediction per signature group (or tree)."""

    matrix = _binary_matrix(test_predictions, "test_predictions")
    ids = _tree_id_tuple(tree_ids, matrix.shape[0])
    if ids != grouping.tree_ids or matrix.shape[1] != grouping.test_date_count:
        raise DataValidationError("Grouping and test prediction rows/dates do not align.")
    representatives = np.asarray(grouping.representative_positions, dtype=int)
    return _readonly(matrix[representatives], dtype=np.uint8)


def weighting_vote(
    grouping: SignatureGrouping,
    test_predictions: Any,
    *,
    tree_ids: Sequence[int] | None = None,
) -> VoteStatistics:
    """Compute the scheme's equal-group vote without accepting labels."""

    return vote_statistics(
        representative_test_predictions(
            grouping, test_predictions, tree_ids=tree_ids
        )
    )


@dataclass(frozen=True, slots=True)
class CompetenceSubset:
    delta: float
    validation_ba_cutoff: float
    member_positions: tuple[int, ...]
    member_tree_ids: tuple[int, ...]
    retained_tree_count: int
    minimum_retained_validation_ba: float
    mean_retained_validation_ba: float


@dataclass(frozen=True, slots=True)
class ValidationCompetenceFreeze:
    """Immutable validation-only membership; no test-derived field exists."""

    series_id: str
    tree_ids: tuple[int, ...]
    deltas: tuple[float, ...]
    best_validation_balanced_accuracy: float
    tree_validation_balanced_accuracy: tuple[float, ...]
    subsets: tuple[CompetenceSubset, ...]
    validation_labels_sha256: str
    validation_predictions_sha256: str
    membership_rule: str = "BA_val >= best_BA_val - delta; tolerance=1e-12"


def freeze_validation_competence(
    validation_labels: Sequence[int] | np.ndarray,
    validation_predictions: Any,
    *,
    tree_ids: Sequence[int] | None = None,
    series_id: str = "",
    deltas: Iterable[float] = COMPETENCE_DELTAS,
) -> ValidationCompetenceFreeze:
    """Freeze individual-tree competence using validation inputs only.

    There is intentionally no test-prediction or test-label parameter.  Passing
    either as a keyword is rejected by Python before this function can run.
    """

    labels = _binary_vector(validation_labels, "validation_labels")
    if set(np.unique(labels).tolist()) != {0, 1}:
        raise DataValidationError("Validation competence requires both classes.")
    predictions = _binary_matrix(
        validation_predictions, "validation_predictions"
    )
    if predictions.shape[1] != len(labels):
        raise DataValidationError("Validation prediction dates and labels do not align.")
    ids = _tree_id_tuple(tree_ids, predictions.shape[0])
    frozen_deltas = tuple(float(value) for value in deltas)
    if frozen_deltas != COMPETENCE_DELTAS:
        raise DataValidationError(
            f"The robustness protocol requires deltas {COMPETENCE_DELTAS}."
        )

    balanced_accuracy = np.asarray(
        [
            binary_classification_metrics(labels, prediction).balanced_accuracy
            for prediction in predictions
        ],
        dtype=float,
    )
    best = float(np.max(balanced_accuracy))
    subsets: list[CompetenceSubset] = []
    for delta in frozen_deltas:
        cutoff = best - delta
        member_positions = tuple(
            int(position)
            for position in np.flatnonzero(balanced_accuracy >= cutoff - 1e-12)
        )
        if not member_positions:
            raise AssertionError("A validation competence subset is unexpectedly empty.")
        retained = balanced_accuracy[np.asarray(member_positions, dtype=int)]
        subsets.append(
            CompetenceSubset(
                delta=delta,
                validation_ba_cutoff=float(cutoff),
                member_positions=member_positions,
                member_tree_ids=tuple(ids[position] for position in member_positions),
                retained_tree_count=len(member_positions),
                minimum_retained_validation_ba=float(np.min(retained)),
                mean_retained_validation_ba=float(np.mean(retained)),
            )
        )
    result = ValidationCompetenceFreeze(
        series_id=str(series_id),
        tree_ids=ids,
        deltas=frozen_deltas,
        best_validation_balanced_accuracy=best,
        tree_validation_balanced_accuracy=tuple(
            float(value) for value in balanced_accuracy
        ),
        subsets=tuple(subsets),
        validation_labels_sha256=array_sha256(labels),
        validation_predictions_sha256=array_sha256(predictions),
    )
    assert_nested_competence_subsets(result)
    return result


def assert_nested_competence_subsets(freeze: ValidationCompetenceFreeze) -> None:
    """Verify that each wider delta contains every narrower-delta tree."""

    if freeze.deltas != tuple(subset.delta for subset in freeze.subsets):
        raise DataValidationError("Competence delta metadata and subsets differ.")
    previous: set[int] | None = None
    previous_delta = -math.inf
    for subset in freeze.subsets:
        if subset.delta <= previous_delta:
            raise DataValidationError("Competence deltas must be strictly increasing.")
        members = set(subset.member_tree_ids)
        if subset.retained_tree_count != len(members) or not members:
            raise DataValidationError("Competence subset membership is invalid.")
        if previous is not None and not previous.issubset(members):
            raise DataValidationError("Competence subsets are not correctly nested.")
        previous = members
        previous_delta = subset.delta


@dataclass(frozen=True, slots=True)
class CompetenceTestSubset:
    delta: float
    retained_tree_count: int
    test_signature_grouping: SignatureGrouping
    vote: VoteStatistics


@dataclass(frozen=True, slots=True)
class FrozenCompetenceTestApplication:
    """Test predictions processed only after validation membership was frozen."""

    series_id: str
    freeze_validation_predictions_sha256: str
    test_predictions_sha256: str
    test_date_count: int
    subsets: tuple[CompetenceTestSubset, ...]


def apply_frozen_competence_to_test_predictions(
    freeze: ValidationCompetenceFreeze,
    test_predictions: Any,
    *,
    tree_ids: Sequence[int] | None = None,
) -> FrozenCompetenceTestApplication:
    """After freezing, test-deduplicate each retained set and compute its vote.

    This function accepts no labels.  Membership is read verbatim from the
    immutable validation freeze and cannot be revised from test information.
    """

    if not isinstance(freeze, ValidationCompetenceFreeze):
        raise TypeError("freeze must be a ValidationCompetenceFreeze.")
    assert_nested_competence_subsets(freeze)
    predictions = _binary_matrix(test_predictions, "test_predictions")
    ids = _tree_id_tuple(tree_ids, predictions.shape[0])
    if ids != freeze.tree_ids:
        raise DataValidationError("Frozen and test tree IDs/order differ.")

    applied: list[CompetenceTestSubset] = []
    for subset in freeze.subsets:
        positions = np.asarray(subset.member_positions, dtype=int)
        retained_predictions = predictions[positions]
        grouping = group_prediction_signatures(
            TEST_ONLY_SIGNATURE_SCHEME,
            test_predictions=retained_predictions,
            tree_ids=subset.member_tree_ids,
        )
        applied.append(
            CompetenceTestSubset(
                delta=subset.delta,
                retained_tree_count=subset.retained_tree_count,
                test_signature_grouping=grouping,
                vote=weighting_vote(
                    grouping,
                    retained_predictions,
                    tree_ids=subset.member_tree_ids,
                ),
            )
        )
    return FrozenCompetenceTestApplication(
        series_id=freeze.series_id,
        freeze_validation_predictions_sha256=freeze.validation_predictions_sha256,
        test_predictions_sha256=array_sha256(predictions),
        test_date_count=int(predictions.shape[1]),
        subsets=tuple(applied),
    )


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1) + 1.0
        start = stop
    return ranks


def spearman_rank_correlation(left: Any, right: Any) -> float:
    """Compute Spearman correlation with average ranks and deterministic NaN."""

    left_values = np.asarray(left, dtype=float)
    right_values = np.asarray(right, dtype=float)
    if (
        left_values.ndim != 1
        or right_values.ndim != 1
        or len(left_values) != len(right_values)
        or len(left_values) < 2
        or not np.isfinite(left_values).all()
        or not np.isfinite(right_values).all()
    ):
        raise DataValidationError("Spearman inputs must be aligned finite vectors.")
    left_ranks = _average_ranks(left_values)
    right_ranks = _average_ranks(right_values)
    left_centered = left_ranks - left_ranks.mean()
    right_centered = right_ranks - right_ranks.mean()
    denominator = math.sqrt(
        float(np.dot(left_centered, left_centered))
        * float(np.dot(right_centered, right_centered))
    )
    if denominator == 0.0:
        return math.nan
    return float(np.dot(left_centered, right_centered) / denominator)


def jaccard_overlap(left: Any, right: Any) -> tuple[float, int, int]:
    """Return Jaccard overlap and intersection/union counts; empty/empty is 1."""

    left_values = np.asarray(left)
    right_values = np.asarray(right)
    if left_values.ndim != 1 or right_values.ndim != 1 or len(left_values) != len(
        right_values
    ):
        raise DataValidationError("Jaccard inputs must be aligned vectors.")
    left_bool = left_values.astype(bool)
    right_bool = right_values.astype(bool)
    intersection = int(np.logical_and(left_bool, right_bool).sum())
    union = int(np.logical_or(left_bool, right_bool).sum())
    return (1.0 if union == 0 else intersection / union, intersection, union)


@dataclass(frozen=True, slots=True)
class VoteComparison:
    spearman_u: float
    unstable_date_jaccard: float
    unstable_intersection_count: int
    unstable_union_count: int
    majority_prediction_agreement: float
    mean_absolute_u_difference: float
    maximum_absolute_u_difference: float


def compare_vote_statistics(
    candidate: VoteStatistics, reference: VoteStatistics
) -> VoteComparison:
    """Compare aligned date-level multiplicity against a reference weighting."""

    if len(candidate.instability_u) != len(reference.instability_u):
        raise DataValidationError("Vote comparisons require identical date alignment.")
    jaccard, intersection, union = jaccard_overlap(
        candidate.unstable, reference.unstable
    )
    difference = np.abs(candidate.instability_u - reference.instability_u)
    return VoteComparison(
        spearman_u=spearman_rank_correlation(
            candidate.instability_u, reference.instability_u
        ),
        unstable_date_jaccard=float(jaccard),
        unstable_intersection_count=intersection,
        unstable_union_count=union,
        majority_prediction_agreement=float(
            np.mean(candidate.majority_prediction == reference.majority_prediction)
        ),
        mean_absolute_u_difference=float(np.mean(difference)),
        maximum_absolute_u_difference=float(np.max(difference)),
    )


def calendar_moving_blocks(
    dates: Sequence[Any] | pd.Index,
    *,
    block_days: int = BOOTSTRAP_BLOCK_DAYS,
) -> tuple[np.ndarray, ...]:
    """Construct all forward, half-open calendar blocks from observed dates."""

    if int(block_days) != block_days or block_days < 1:
        raise DataValidationError("block_days must be a positive integer.")
    index = _datetime_index(dates)
    delta = pd.to_timedelta(int(block_days), unit="D")
    blocks: list[np.ndarray] = []
    for start in index:
        positions = np.flatnonzero((index >= start) & (index < start + delta))
        if not len(positions):
            raise AssertionError("Calendar moving-block construction returned no rows.")
        blocks.append(_readonly(positions, dtype=np.int64))
    return tuple(blocks)


def _sample_indices_sha256(indices: Sequence[np.ndarray]) -> str:
    if not indices:
        raise DataValidationError("A bootstrap index collection cannot be empty.")
    return array_sha256(np.vstack(indices).astype(np.int64, copy=False))


@dataclass(frozen=True, slots=True)
class MovingBlockPlan:
    n_dates: int
    date_sha256: str
    block_days: int
    replicates: int
    seed: int
    sampled_indices_sha256: str
    sampled_indices: tuple[np.ndarray, ...] = field(repr=False, compare=False)


def make_moving_block_plan(
    dates: Sequence[Any] | pd.Index,
    *,
    block_days: int = BOOTSTRAP_BLOCK_DAYS,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_RANDOM_SEED,
) -> MovingBlockPlan:
    """Generate one deterministic index plan to be shared by paired models."""

    index = _datetime_index(dates)
    if int(replicates) != replicates or replicates < 1:
        raise DataValidationError("replicates must be a positive integer.")
    blocks = calendar_moving_blocks(index, block_days=int(block_days))
    rng = np.random.default_rng(int(seed))
    samples: list[np.ndarray] = []
    for _ in range(int(replicates)):
        pieces: list[np.ndarray] = []
        sampled_count = 0
        while sampled_count < len(index):
            block = blocks[int(rng.integers(0, len(blocks)))]
            pieces.append(block)
            sampled_count += len(block)
        sample = np.concatenate(pieces)[: len(index)]
        samples.append(_readonly(sample, dtype=np.int64))
    plan = MovingBlockPlan(
        n_dates=len(index),
        date_sha256=dates_sha256(index),
        block_days=int(block_days),
        replicates=int(replicates),
        seed=int(seed),
        sampled_indices_sha256=_sample_indices_sha256(samples),
        sampled_indices=tuple(samples),
    )
    assert_moving_block_plan(plan, index)
    return plan


def assert_moving_block_plan(
    plan: MovingBlockPlan, dates: Sequence[Any] | pd.Index
) -> None:
    """Verify date identity, sizes, bounds, and the complete index-plan hash."""

    index = _datetime_index(dates)
    if plan.n_dates != len(index) or plan.date_sha256 != dates_sha256(index):
        raise DataValidationError("Bootstrap plan and chronological dates differ.")
    if plan.replicates != len(plan.sampled_indices):
        raise DataValidationError("Bootstrap replicate metadata and indices differ.")
    for sample in plan.sampled_indices:
        values = np.asarray(sample)
        if values.ndim != 1 or len(values) != plan.n_dates:
            raise DataValidationError("Every bootstrap replicate must contain n_dates rows.")
        if not np.issubdtype(values.dtype, np.integer):
            raise DataValidationError("Bootstrap indices must be integers.")
        if np.any((values < 0) | (values >= plan.n_dates)):
            raise DataValidationError("Bootstrap indices fall outside the date range.")
    if _sample_indices_sha256(plan.sampled_indices) != plan.sampled_indices_sha256:
        raise DataValidationError("Bootstrap sampled-index hash changed.")


def assert_identical_bootstrap_indices(
    left: MovingBlockPlan, right: MovingBlockPlan
) -> None:
    """Require exact replicate-by-replicate index identity."""

    if (
        left.n_dates != right.n_dates
        or left.replicates != right.replicates
        or left.sampled_indices_sha256 != right.sampled_indices_sha256
        or any(
            not np.array_equal(left_values, right_values)
            for left_values, right_values in zip(
                left.sampled_indices, right.sampled_indices, strict=True
            )
        )
    ):
        raise DataValidationError("Paired bootstrap index plans are not identical.")


@dataclass(frozen=True, slots=True)
class PairedBootstrapDraws:
    delta_balanced_accuracy: np.ndarray = field(repr=False, compare=False)
    valid_replicate_positions: tuple[int, ...]
    invalid_replicate_positions: tuple[int, ...]
    invalid_class_policy: str = SINGLE_CLASS_BOOTSTRAP_POLICY


def paired_balanced_accuracy_draws(
    y_true: Sequence[int] | np.ndarray,
    prediction_a: Sequence[int] | np.ndarray,
    prediction_b: Sequence[int] | np.ndarray,
    sampled_indices: Sequence[np.ndarray],
) -> PairedBootstrapDraws:
    """Score both models on each identical index vector, excluding invalid classes."""

    truth = _binary_vector(y_true, "y_true")
    first = _binary_vector(prediction_a, "prediction_a", expected_length=len(truth))
    second = _binary_vector(prediction_b, "prediction_b", expected_length=len(truth))
    if not sampled_indices:
        raise DataValidationError("At least one bootstrap replicate is required.")

    valid_positions: list[int] = []
    invalid_positions: list[int] = []
    differences: list[float] = []
    for replicate, raw_indices in enumerate(sampled_indices):
        indices = np.asarray(raw_indices)
        if (
            indices.ndim != 1
            or len(indices) != len(truth)
            or not np.issubdtype(indices.dtype, np.integer)
            or np.any((indices < 0) | (indices >= len(truth)))
        ):
            raise DataValidationError(
                f"Bootstrap replicate {replicate} contains invalid indices."
            )
        sampled_truth = truth[indices]
        if len(np.unique(sampled_truth)) != 2:
            invalid_positions.append(replicate)
            continue
        metrics_a = binary_classification_metrics(sampled_truth, first[indices])
        metrics_b = binary_classification_metrics(sampled_truth, second[indices])
        differences.append(
            metrics_a.balanced_accuracy - metrics_b.balanced_accuracy
        )
        valid_positions.append(replicate)
    return PairedBootstrapDraws(
        delta_balanced_accuracy=_readonly(differences, dtype=float),
        valid_replicate_positions=tuple(valid_positions),
        invalid_replicate_positions=tuple(invalid_positions),
    )


@dataclass(frozen=True, slots=True)
class PairedBootstrapBAResult:
    observed_model_a_metrics: BinaryMetrics
    observed_model_b_metrics: BinaryMetrics
    observed_delta_balanced_accuracy: float
    bootstrap_mean_delta_balanced_accuracy: float
    confidence_interval_2_5: float
    confidence_interval_97_5: float
    proportion_differences_above_zero: float
    valid_bootstrap_replicates: int
    invalid_bootstrap_replicates: int
    requested_bootstrap_replicates: int
    block_days: int
    seed: int
    invalid_class_policy: str
    sampled_indices_sha256: str
    valid_replicate_positions: tuple[int, ...]
    invalid_replicate_positions: tuple[int, ...]
    delta_balanced_accuracy_draws: np.ndarray = field(repr=False, compare=False)

    def as_record(
        self, *, series: str, model_a: str, model_b: str
    ) -> dict[str, Any]:
        return {
            "series": str(series),
            "model_a": str(model_a),
            "model_b": str(model_b),
            "observed_delta_balanced_accuracy": self.observed_delta_balanced_accuracy,
            "bootstrap_mean_delta_balanced_accuracy": (
                self.bootstrap_mean_delta_balanced_accuracy
            ),
            "confidence_interval_2_5": self.confidence_interval_2_5,
            "confidence_interval_97_5": self.confidence_interval_97_5,
            "proportion_differences_above_zero": (
                self.proportion_differences_above_zero
            ),
            "valid_bootstrap_replicates": self.valid_bootstrap_replicates,
            "invalid_bootstrap_replicates": self.invalid_bootstrap_replicates,
            "requested_bootstrap_replicates": self.requested_bootstrap_replicates,
            "block_days": self.block_days,
            "seed": self.seed,
            "invalid_class_policy": self.invalid_class_policy,
            "sampled_indices_sha256": self.sampled_indices_sha256,
            "paired_same_indices_for_both_models": True,
        }


def paired_moving_block_bootstrap_ba(
    y_true: Sequence[int] | np.ndarray,
    prediction_a: Sequence[int] | np.ndarray,
    prediction_b: Sequence[int] | np.ndarray,
    dates: Sequence[Any] | pd.Index,
    *,
    plan: MovingBlockPlan | None = None,
    block_days: int = BOOTSTRAP_BLOCK_DAYS,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_RANDOM_SEED,
) -> PairedBootstrapBAResult:
    """Paired calendar moving-block bootstrap for ``BA(A) - BA(B)``.

    One sampled-index vector is applied to truth and both prediction vectors.
    Replicates whose sampled truth has only one class are recorded as invalid
    and excluded without resampling; they are never assigned BA=0.5.
    """

    index = _datetime_index(dates)
    truth = _binary_vector(y_true, "y_true", expected_length=len(index))
    first = _binary_vector(prediction_a, "prediction_a", expected_length=len(index))
    second = _binary_vector(prediction_b, "prediction_b", expected_length=len(index))
    observed_a = binary_classification_metrics(truth, first)
    observed_b = binary_classification_metrics(truth, second)
    if plan is None:
        plan = make_moving_block_plan(
            index,
            block_days=block_days,
            replicates=replicates,
            seed=seed,
        )
    else:
        assert_moving_block_plan(plan, index)

    draws = paired_balanced_accuracy_draws(
        truth, first, second, plan.sampled_indices
    )
    values = draws.delta_balanced_accuracy
    if not len(values):
        raise DataValidationError(
            "Every paired bootstrap replicate lacked both classes; no interval is defined."
        )
    lower, upper = np.quantile(values, [0.025, 0.975])
    return PairedBootstrapBAResult(
        observed_model_a_metrics=observed_a,
        observed_model_b_metrics=observed_b,
        observed_delta_balanced_accuracy=(
            observed_a.balanced_accuracy - observed_b.balanced_accuracy
        ),
        bootstrap_mean_delta_balanced_accuracy=float(np.mean(values)),
        confidence_interval_2_5=float(lower),
        confidence_interval_97_5=float(upper),
        proportion_differences_above_zero=float(np.mean(values > 0.0)),
        valid_bootstrap_replicates=len(draws.valid_replicate_positions),
        invalid_bootstrap_replicates=len(draws.invalid_replicate_positions),
        requested_bootstrap_replicates=plan.replicates,
        block_days=plan.block_days,
        seed=plan.seed,
        invalid_class_policy=draws.invalid_class_policy,
        sampled_indices_sha256=plan.sampled_indices_sha256,
        valid_replicate_positions=draws.valid_replicate_positions,
        invalid_replicate_positions=draws.invalid_replicate_positions,
        delta_balanced_accuracy_draws=_readonly(values, dtype=float),
    )


def assert_prediction_date_alignment(predictions: Any, dates: Sequence[Any] | pd.Index) -> None:
    """Require every prediction row to cover the exact supplied date count."""

    matrix = _binary_matrix(predictions, "predictions")
    index = _datetime_index(dates)
    if matrix.shape[1] != len(index):
        raise DataValidationError("Prediction columns and chronological dates differ.")


def assert_dates_unchanged(
    observed: Sequence[Any] | pd.Index,
    expected: Sequence[Any] | pd.Index,
    *,
    label: str = "dates",
) -> None:
    """Require exact timestamp identity and ordering."""

    observed_index = _datetime_index(observed, f"observed {label}")
    expected_index = _datetime_index(expected, f"expected {label}")
    if not observed_index.equals(expected_index):
        raise DataValidationError(f"Original {label} changed.")


def assert_hash_unchanged(observed: str, expected: str, *, label: str) -> None:
    """Require an exact lowercase SHA-256 match for frozen artifacts."""

    values = (str(observed), str(expected))
    if any(len(value) != 64 or any(character not in "0123456789abcdef" for character in value) for value in values):
        raise DataValidationError(f"{label} hashes must be lowercase SHA-256 strings.")
    if values[0] != values[1]:
        raise DataValidationError(f"Frozen {label} hash changed: {values[0]} != {values[1]}.")


def invariant_summary(
    *,
    freeze: ValidationCompetenceFreeze,
    groupings: Mapping[str, SignatureGrouping],
    votes: Mapping[str, VoteStatistics],
) -> dict[str, bool]:
    """Run the core in-memory invariants and return explicit pass flags."""

    assert_nested_competence_subsets(freeze)
    for grouping in groupings.values():
        assert_grouping_invariants(grouping)
    for vote in votes.values():
        assert_vote_invariants(vote)
    return {
        "validation_competence_subsets_nested": True,
        "signature_groupings_partition_rows": True,
        "instability_u_in_range": True,
        "unanimous_u_equals_zero": True,
        "balanced_vote_u_equals_one": True,
        "strict_u_greater_than_0_50_rule": True,
    }
