"""Staged, leakage-safe PRAXIS helpers for the predictive revision.

This module intentionally has no CLI and performs no file I/O.  It separates
training/validation selection from test prediction at the function-signature
level:

1. :class:`PraxisSelectionSession` fits the pinned PRAXIS implementation on
   training data and exposes exact count and validation-only helpers.
2. :func:`freeze_validation_selection` ranks every eligible tree using only
   validation balanced accuracy, freezes original PRAXIS tree IDs, and only
   then derives validation-signature groups and votes.
3. :func:`refit_verify_and_predict_test` refits the frozen configuration,
   verifies all frozen counts, objectives, and validation hashes, and only
   after those checks obtains predictions on a supplied test matrix.

Capacity screening is deliberately smaller.  :func:`capacity_screen_worker`
materializes exactly one tree (the deterministic first minimum-objective
tree).  Its caller must execute it in a separately terminable process using
the declared 180-second guard; the native PRAXIS fit cannot be interrupted
reliably from another Python thread.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

from co2_rashomon.errors import DataValidationError, PraxisUnavailableError


PINNED_PRAXIS_DISTRIBUTION = "tree-praxis"
PINNED_PRAXIS_VERSION = "0.0.30"
PROTOCOL_EPSILON = 0.03
PROTOCOL_DEPTHS = (3, 4)
PROTOCOL_LAMBDAS = (0.0025, 0.005, 0.01, 0.02)
TOP_K_VALUES = (1, 3, 5, 10, 20, 50, 100)
CAPACITY_SCREEN_PROCESS_TIMEOUT_SECONDS = 180


def _close(left: float, right: float) -> bool:
    return bool(np.isclose(left, right, rtol=0.0, atol=1e-12))


def _as_binary_matrix(values: Any, name: str, *, n_features: int | None = None) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] < 1:
        raise DataValidationError(f"{name} must be a non-empty two-dimensional matrix.")
    if n_features is not None and array.shape[1] != n_features:
        raise DataValidationError(
            f"{name} has {array.shape[1]} features; the fitted model expects {n_features}."
        )
    try:
        numeric = array.astype(float)
    except (TypeError, ValueError) as error:
        raise DataValidationError(f"{name} contains non-numeric values.") from error
    if not np.isfinite(numeric).all():
        raise DataValidationError(f"{name} contains NaN or infinite values.")
    if not set(np.unique(numeric).tolist()).issubset({0.0, 1.0}):
        raise DataValidationError(f"{name} must contain only binary 0/1 values.")
    return np.ascontiguousarray(numeric, dtype=np.uint8)


def _as_binary_labels(values: Any, name: str, *, expected_rows: int) -> np.ndarray:
    array = np.asarray(values).reshape(-1)
    if len(array) != expected_rows:
        raise DataValidationError(
            f"{name} has {len(array)} labels for {expected_rows} feature rows."
        )
    try:
        numeric = array.astype(float)
    except (TypeError, ValueError) as error:
        raise DataValidationError(f"{name} contains non-numeric labels.") from error
    if not np.isfinite(numeric).all():
        raise DataValidationError(f"{name} contains NaN or infinite labels.")
    if not set(np.unique(numeric).tolist()).issubset({0.0, 1.0}):
        raise DataValidationError(f"{name} must contain only binary 0/1 labels.")
    return np.ascontiguousarray(numeric, dtype=np.uint8)


def _validated_prediction(raw: Any, expected_rows: int, label: str) -> np.ndarray:
    prediction = np.asarray(raw).reshape(-1)
    if len(prediction) != expected_rows:
        raise DataValidationError(
            f"{label} returned {len(prediction)} predictions for {expected_rows} rows."
        )
    try:
        numeric = prediction.astype(float)
    except (TypeError, ValueError) as error:
        raise DataValidationError(f"{label} returned non-numeric predictions.") from error
    if not np.isfinite(numeric).all():
        raise DataValidationError(f"{label} returned NaN or infinite predictions.")
    if not set(np.unique(numeric).tolist()).issubset({0.0, 1.0}):
        raise DataValidationError(f"{label} returned predictions outside binary 0/1 values.")
    return np.ascontiguousarray(numeric, dtype=np.uint8)


def prediction_sha256(prediction: Any) -> str:
    """Hash an exact finite binary prediction vector using the frozen convention."""

    values = np.ascontiguousarray(np.asarray(prediction).reshape(-1), dtype=np.uint8)
    if not set(np.unique(values).tolist()).issubset({0, 1}):
        raise DataValidationError("Prediction hashes require binary 0/1 values.")
    return hashlib.sha256(values.tobytes()).hexdigest()


def array_sha256(values: Any) -> str:
    """Hash array shape, dtype, and exact contiguous bytes for input verification."""

    array = np.ascontiguousarray(np.asarray(values))
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("utf-8"))
    digest.update(b"\0")
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class PraxisSpec:
    """The prespecified PRAXIS capacity-grid configuration."""

    depth: int
    lambda_reg: float
    epsilon: float = PROTOCOL_EPSILON
    lookahead_k: int = 1
    key_mode: str = "hash"

    def __post_init__(self) -> None:
        if self.depth not in PROTOCOL_DEPTHS:
            raise DataValidationError(
                f"Protocol depth must be one of {PROTOCOL_DEPTHS}; got {self.depth}."
            )
        if not any(_close(self.lambda_reg, allowed) for allowed in PROTOCOL_LAMBDAS):
            raise DataValidationError(
                f"Protocol lambda must be one of {PROTOCOL_LAMBDAS}; got {self.lambda_reg}."
            )
        if not _close(self.epsilon, PROTOCOL_EPSILON):
            raise DataValidationError(
                f"This helper is locked to epsilon={PROTOCOL_EPSILON}; got {self.epsilon}."
            )
        if self.lookahead_k != 1:
            raise DataValidationError("The predictive-revision protocol locks lookahead_k=1.")
        if self.key_mode != "hash":
            raise DataValidationError("The predictive-revision protocol locks key_mode='hash'.")


@dataclass(frozen=True)
class PraxisCountSummary:
    minimum_objective: int
    eligible_objective_bound: int
    internal_objective_bound: int
    represented_tree_count: int
    eligible_tree_count: int
    minimum_objective_tree_count: int
    root_objective_histogram: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class ValidationMetrics:
    accuracy: float
    balanced_accuracy: float
    f1: float
    mcc: float
    true_negative: int
    false_positive: int
    false_negative: int
    true_positive: int


@dataclass(frozen=True)
class TreeValidationScore:
    tree_id: int
    objective: int
    normalized_objective: float
    metrics: ValidationMetrics


@dataclass(frozen=True)
class ValidationSpotCheck:
    tree_id: int
    packed_false_positive: int
    direct_false_positive: int
    packed_false_negative: int
    direct_false_negative: int
    exact_match: bool


@dataclass(frozen=True)
class AllTreeValidationScores:
    records: tuple[TreeValidationScore, ...]
    ranked_tree_ids: tuple[int, ...]
    spot_checks: tuple[ValidationSpotCheck, ...]


@dataclass(frozen=True)
class TreeValidationRecord:
    tree_id: int
    objective: int
    normalized_objective: float
    metrics: ValidationMetrics
    validation_prediction_sha256: str


@dataclass(frozen=True)
class PredictionSignatureGroup:
    signature_sha256: str
    representative_tree_id: int
    member_tree_ids: tuple[int, ...]


@dataclass(frozen=True)
class FrozenTopK:
    requested_k: int
    available: bool
    tree_ids: tuple[int, ...]
    validation_tree_vote_sha256: str | None
    validation_tree_vote_metrics: ValidationMetrics | None
    validation_signature_groups: tuple[PredictionSignatureGroup, ...]
    validation_signature_vote_sha256: str | None
    validation_signature_vote_metrics: ValidationMetrics | None


@dataclass(frozen=True)
class FrozenPraxisSelection:
    """Validation-complete selection manifest with no test-derived information."""

    series_id: str
    praxis_version: str
    spec: PraxisSpec
    counts: PraxisCountSummary
    training_matrix_sha256: str
    training_labels_sha256: str
    validation_matrix_sha256: str
    validation_labels_sha256: str
    ranking_rule: str
    original_tree_ids: tuple[int, ...]
    ranked_tree_ids: tuple[int, ...]
    tree_records: tuple[TreeValidationRecord, ...]
    top_k: tuple[FrozenTopK, ...]
    full_validation_signature_groups: tuple[PredictionSignatureGroup, ...]
    full_validation_signature_vote_sha256: str
    full_validation_signature_vote_metrics: ValidationMetrics
    validation_spot_checks: tuple[ValidationSpotCheck, ...]


@dataclass(frozen=True)
class CapacityScreenPayload:
    """Pickle-safe input for one externally guarded capacity-screen process."""

    series_id: str
    spec: PraxisSpec
    x_train: Any
    y_train: Any
    x_validation: Any
    y_validation: Any
    process_timeout_seconds: int = CAPACITY_SCREEN_PROCESS_TIMEOUT_SECONDS
    max_materialized_trees: int = 1

    def __post_init__(self) -> None:
        if self.process_timeout_seconds != CAPACITY_SCREEN_PROCESS_TIMEOUT_SECONDS:
            raise DataValidationError(
                "Capacity-screen workers are locked to the caller-enforced 180-second guard."
            )
        if self.max_materialized_trees != 1:
            raise DataValidationError(
                "Capacity-screen workers may materialize only one minimum-objective tree."
            )


@dataclass(frozen=True)
class CapacityScreenResult:
    series_id: str
    praxis_version: str
    spec: PraxisSpec
    counts: PraxisCountSummary
    minimum_tree: TreeValidationRecord
    fit_runtime_seconds: float
    count_runtime_seconds: float
    materialized_tree_count: int
    caller_process_timeout_seconds: int


@dataclass(frozen=True)
class TopKTestPrediction:
    requested_k: int
    available: bool
    tree_ids: tuple[int, ...]
    tree_prediction_sha256: tuple[tuple[int, str], ...]
    tree_vote: np.ndarray | None = field(repr=False, compare=False)
    test_signature_groups: tuple[PredictionSignatureGroup, ...] = ()
    test_signature_vote: np.ndarray | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class FrozenTestPredictionResult:
    """Predictions made only after a frozen selection was fully reverified."""

    series_id: str
    spec: PraxisSpec
    counts: PraxisCountSummary
    original_tree_ids: tuple[int, ...]
    test_matrix_sha256: str
    tree_prediction_sha256: tuple[tuple[int, str], ...]
    tree_predictions: np.ndarray = field(repr=False, compare=False)
    full_tree_vote: np.ndarray = field(repr=False, compare=False)
    full_test_signature_groups: tuple[PredictionSignatureGroup, ...] = ()
    full_test_signature_vote: np.ndarray = field(repr=False, compare=False, default_factory=lambda: np.empty(0, dtype=np.uint8))
    top_k: tuple[TopKTestPrediction, ...] = ()


def _load_praxis_class() -> tuple[type[Any], str]:
    try:
        version = importlib.metadata.version(PINNED_PRAXIS_DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError as error:
        raise PraxisUnavailableError(
            "tree-praxis is not installed; install the pinned project optional dependency."
        ) from error
    if version != PINNED_PRAXIS_VERSION:
        raise PraxisUnavailableError(
            f"Installed tree-praxis version is {version!r}; expected {PINNED_PRAXIS_VERSION}."
        )
    module = importlib.import_module("praxis")
    praxis_class = getattr(module, "PRAXIS", None)
    if praxis_class is None:
        raise PraxisUnavailableError("The installed praxis module does not export PRAXIS.")
    return praxis_class, version


def _metrics_from_confusion(tn: int, fp: int, fn: int, tp: int) -> ValidationMetrics:
    values = (tn, fp, fn, tp)
    if any(value < 0 for value in values):
        raise DataValidationError(f"Invalid negative confusion count: {values}.")
    negative = tn + fp
    positive = tp + fn
    total = negative + positive
    if negative < 1 or positive < 1 or total < 1:
        raise DataValidationError("Balanced accuracy requires both validation classes.")
    accuracy = (tn + tp) / total
    balanced = 0.5 * (tn / negative + tp / positive)
    f1_denominator = 2 * tp + fp + fn
    f1 = 2 * tp / f1_denominator if f1_denominator else 0.0
    mcc_denominator = math.sqrt(
        float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    )
    mcc = ((tp * tn) - (fp * fn)) / mcc_denominator if mcc_denominator else 0.0
    return ValidationMetrics(
        accuracy=float(accuracy),
        balanced_accuracy=float(balanced),
        f1=float(f1),
        mcc=float(mcc),
        true_negative=int(tn),
        false_positive=int(fp),
        false_negative=int(fn),
        true_positive=int(tp),
    )


def _metrics_from_prediction(truth: np.ndarray, prediction: np.ndarray) -> ValidationMetrics:
    truth_values = np.asarray(truth, dtype=np.uint8)
    prediction_values = np.asarray(prediction, dtype=np.uint8)
    tn = int(((truth_values == 0) & (prediction_values == 0)).sum())
    fp = int(((truth_values == 0) & (prediction_values == 1)).sum())
    fn = int(((truth_values == 1) & (prediction_values == 0)).sum())
    tp = int(((truth_values == 1) & (prediction_values == 1)).sum())
    return _metrics_from_confusion(tn, fp, fn, tp)


def _expand_eligible_objectives(counts: PraxisCountSummary, n_train: int) -> tuple[tuple[int, float], ...]:
    values: list[tuple[int, float]] = []
    for objective, count in counts.root_objective_histogram:
        if objective > counts.eligible_objective_bound:
            break
        values.extend((objective, objective / n_train) for _ in range(count))
    if len(values) != counts.eligible_tree_count:
        raise DataValidationError("Eligible objective expansion does not match eligible count.")
    return tuple(values)


def _vote(predictions: np.ndarray) -> np.ndarray:
    matrix = np.asarray(predictions, dtype=np.uint8)
    if matrix.ndim != 2 or matrix.shape[0] < 1:
        raise DataValidationError("A vote requires at least one prediction vector.")
    return np.ascontiguousarray((matrix.mean(axis=0) >= 0.5).astype(np.uint8))


def _signature_groups(
    tree_ids: Sequence[int], predictions: np.ndarray
) -> tuple[PredictionSignatureGroup, ...]:
    matrix = np.asarray(predictions, dtype=np.uint8)
    if matrix.ndim != 2 or matrix.shape[0] != len(tree_ids):
        raise DataValidationError("Signature tree IDs and prediction rows do not align.")
    groups: OrderedDict[bytes, list[int]] = OrderedDict()
    for tree_id, prediction in zip(tree_ids, matrix, strict=True):
        signature = np.ascontiguousarray(prediction, dtype=np.uint8).tobytes()
        groups.setdefault(signature, []).append(int(tree_id))
    return tuple(
        PredictionSignatureGroup(
            signature_sha256=hashlib.sha256(signature).hexdigest(),
            representative_tree_id=members[0],
            member_tree_ids=tuple(members),
        )
        for signature, members in groups.items()
    )


def _signature_vote(
    groups: Sequence[PredictionSignatureGroup],
    tree_ids: Sequence[int],
    predictions: np.ndarray,
) -> np.ndarray:
    positions = {int(tree_id): position for position, tree_id in enumerate(tree_ids)}
    representative_rows = [positions[group.representative_tree_id] for group in groups]
    return _vote(np.asarray(predictions, dtype=np.uint8)[representative_rows])


def _spot_check_ids(tree_count: int, requested: int) -> tuple[int, ...]:
    if tree_count < 1:
        return ()
    count = min(tree_count, max(1, requested))
    return tuple(
        int(value)
        for value in np.unique(
            np.linspace(0, tree_count - 1, num=count, dtype=np.int64)
        )
    )


class PraxisSelectionSession:
    """A fitted training/validation-only PRAXIS session.

    The public methods deliberately refer only to validation data.  Test
    prediction is implemented solely by :func:`refit_verify_and_predict_test`.
    """

    def __init__(
        self,
        *,
        model: Any,
        praxis_version: str,
        spec: PraxisSpec,
        x_train: np.ndarray,
        y_train: np.ndarray,
        counts: PraxisCountSummary,
        fit_runtime_seconds: float,
        count_runtime_seconds: float,
    ) -> None:
        self._model = model
        self.praxis_version = praxis_version
        self.spec = spec
        self.x_train = x_train
        self.y_train = y_train
        self.counts = counts
        self.fit_runtime_seconds = fit_runtime_seconds
        self.count_runtime_seconds = count_runtime_seconds

    @classmethod
    def fit(cls, x_train: Any, y_train: Any, spec: PraxisSpec) -> "PraxisSelectionSession":
        x_array = _as_binary_matrix(x_train, "x_train")
        y_array = _as_binary_labels(y_train, "y_train", expected_rows=len(x_array))
        if set(np.unique(y_array).tolist()) != {0, 1}:
            raise DataValidationError("PRAXIS training labels must contain both classes.")
        praxis_class, version = _load_praxis_class()
        model = praxis_class()
        fit_started = time.perf_counter()
        model.fit(
            x_array,
            y_array,
            lambda_reg=spec.lambda_reg,
            depth_budget=spec.depth,
            rashomon_mult=spec.epsilon,
            lookahead_k=spec.lookahead_k,
            key_mode=spec.key_mode,
        )
        fit_runtime = time.perf_counter() - fit_started

        count_started = time.perf_counter()
        represented = int(model.count_trees())
        minimum_raw = float(model.get_min_objective())
        if not minimum_raw.is_integer():
            raise DataValidationError(
                f"PRAXIS minimum objective is unexpectedly non-integral: {minimum_raw}."
            )
        minimum = int(minimum_raw)
        histogram = tuple(
            (int(objective), int(count))
            for objective, count in model.get_root_histogram()
        )
        if not histogram or any(count < 1 for _, count in histogram):
            raise DataValidationError("PRAXIS returned an empty or invalid objective histogram.")
        if tuple(objective for objective, _ in histogram) != tuple(
            sorted({objective for objective, _ in histogram})
        ):
            raise DataValidationError("PRAXIS objective histogram is not strictly increasing.")
        if histogram[0][0] != minimum:
            raise DataValidationError("Histogram minimum differs from get_min_objective().")
        if sum(count for _, count in histogram) != represented:
            raise DataValidationError("Histogram count does not equal count_trees().")
        eligible_bound = round((1.0 + spec.epsilon) * minimum)
        eligible_from_histogram = sum(
            count for objective, count in histogram if objective <= eligible_bound
        )
        eligible = int(model.count_trees_within_mult(spec.epsilon))
        if eligible != eligible_from_histogram or not 1 <= eligible <= represented:
            raise DataValidationError(
                "PRAXIS eligible counts do not reconcile across the official API and histogram."
            )
        counts = PraxisCountSummary(
            minimum_objective=minimum,
            eligible_objective_bound=eligible_bound,
            internal_objective_bound=max(objective for objective, _ in histogram),
            represented_tree_count=represented,
            eligible_tree_count=eligible,
            minimum_objective_tree_count=histogram[0][1],
            root_objective_histogram=histogram,
        )
        count_runtime = time.perf_counter() - count_started
        return cls(
            model=model,
            praxis_version=version,
            spec=spec,
            x_train=x_array,
            y_train=y_array,
            counts=counts,
            fit_runtime_seconds=float(fit_runtime),
            count_runtime_seconds=float(count_runtime),
        )

    def _validation_prediction(self, tree_id: int, x_validation: np.ndarray) -> np.ndarray:
        if not 0 <= tree_id < self.counts.eligible_tree_count:
            raise DataValidationError(
                f"Tree ID {tree_id} is outside the eligible range "
                f"0..{self.counts.eligible_tree_count - 1}."
            )
        return _validated_prediction(
            self._model.get_predictions(tree_id, x_validation),
            len(x_validation),
            f"PRAXIS tree {tree_id} validation prediction",
        )

    def minimum_tree_validation_record(
        self, x_validation: Any, y_validation: Any
    ) -> TreeValidationRecord:
        x_array = _as_binary_matrix(
            x_validation, "x_validation", n_features=self.x_train.shape[1]
        )
        y_array = _as_binary_labels(
            y_validation, "y_validation", expected_rows=len(x_array)
        )
        if set(np.unique(y_array).tolist()) != {0, 1}:
            raise DataValidationError("Validation labels must contain both classes.")
        objective, normalized = self._model.get_tree_objective(0)
        if int(objective) != self.counts.minimum_objective:
            raise DataValidationError("PRAXIS tree 0 is not a minimum-objective tree.")
        prediction = self._validation_prediction(0, x_array)
        return TreeValidationRecord(
            tree_id=0,
            objective=int(objective),
            normalized_objective=float(normalized),
            metrics=_metrics_from_prediction(y_array, prediction),
            validation_prediction_sha256=prediction_sha256(prediction),
        )

    def score_all_validation_trees(
        self,
        x_validation: Any,
        y_validation: Any,
        *,
        max_eligible_trees: int,
        spot_check_count: int = 7,
    ) -> AllTreeValidationScores:
        """Rank all eligible trees without materializing all prediction vectors.

        ``get_all_misclassifications`` rejects an all-one label slice.  We
        therefore request errors on the complete validation set and on its
        class-zero subset; false negatives are complete errors minus false
        positives.
        """

        eligible = self.counts.eligible_tree_count
        if max_eligible_trees < 1 or eligible > max_eligible_trees:
            raise DataValidationError(
                f"Eligible tree count {eligible} exceeds the declared validation cap "
                f"{max_eligible_trees}; refusing partial extraction."
            )
        x_array = _as_binary_matrix(
            x_validation, "x_validation", n_features=self.x_train.shape[1]
        )
        y_array = _as_binary_labels(
            y_validation, "y_validation", expected_rows=len(x_array)
        )
        negative_mask = y_array == 0
        positive_mask = y_array == 1
        n_negative = int(negative_mask.sum())
        n_positive = int(positive_mask.sum())
        if n_negative < 1 or n_positive < 1:
            raise DataValidationError("Validation labels must contain both classes.")

        all_errors = np.asarray(
            self._model.get_all_misclassifications(
                x_array,
                y_array,
                budget_override=self.counts.eligible_objective_bound,
            ),
            dtype=np.int64,
        )
        false_positive = np.asarray(
            self._model.get_all_misclassifications(
                x_array[negative_mask],
                y_array[negative_mask],
                budget_override=self.counts.eligible_objective_bound,
            ),
            dtype=np.int64,
        )
        if all_errors.shape != (eligible,) or false_positive.shape != (eligible,):
            raise DataValidationError(
                "Packed validation score arrays do not match the exact eligible tree count."
            )
        false_negative = all_errors - false_positive
        if (
            (false_positive < 0).any()
            or (false_positive > n_negative).any()
            or (false_negative < 0).any()
            or (false_negative > n_positive).any()
        ):
            raise DataValidationError("Packed validation confusion counts are invalid.")

        objectives = _expand_eligible_objectives(self.counts, len(self.x_train))
        records: list[TreeValidationScore] = []
        for tree_id in range(eligible):
            fp = int(false_positive[tree_id])
            fn = int(false_negative[tree_id])
            objective, normalized = objectives[tree_id]
            records.append(
                TreeValidationScore(
                    tree_id=tree_id,
                    objective=objective,
                    normalized_objective=normalized,
                    metrics=_metrics_from_confusion(
                        n_negative - fp,
                        fp,
                        fn,
                        n_positive - fn,
                    ),
                )
            )

        # Protocol ranking: validation BA descending, then original PRAXIS tree
        # index ascending.  Objective is recorded but is not a separate tie-break.
        ranked = tuple(
            record.tree_id
            for record in sorted(
                records,
                key=lambda item: (-item.metrics.balanced_accuracy, item.tree_id),
            )
        )
        checks: list[ValidationSpotCheck] = []
        for tree_id in _spot_check_ids(eligible, spot_check_count):
            prediction = self._validation_prediction(tree_id, x_array)
            direct = _metrics_from_prediction(y_array, prediction)
            check = ValidationSpotCheck(
                tree_id=tree_id,
                packed_false_positive=int(false_positive[tree_id]),
                direct_false_positive=direct.false_positive,
                packed_false_negative=int(false_negative[tree_id]),
                direct_false_negative=direct.false_negative,
                exact_match=(
                    int(false_positive[tree_id]) == direct.false_positive
                    and int(false_negative[tree_id]) == direct.false_negative
                ),
            )
            checks.append(check)
        if not checks or not all(check.exact_match for check in checks):
            raise DataValidationError(
                "Packed all-tree validation ordering failed direct prediction spot checks."
            )
        return AllTreeValidationScores(
            records=tuple(records),
            ranked_tree_ids=ranked,
            spot_checks=tuple(checks),
        )


def freeze_validation_selection(
    *,
    series_id: str,
    session: PraxisSelectionSession,
    x_validation: Any,
    y_validation: Any,
    max_eligible_trees: int,
    top_k_values: Iterable[int] = TOP_K_VALUES,
    spot_check_count: int = 7,
) -> FrozenPraxisSelection:
    """Freeze validation-ranked tree IDs before any signature deduplication."""

    if not series_id:
        raise DataValidationError("series_id must be non-empty.")
    requested_k = tuple(int(value) for value in top_k_values)
    if requested_k != TOP_K_VALUES:
        raise DataValidationError(f"Top-k protocol is locked to {TOP_K_VALUES}.")
    x_array = _as_binary_matrix(
        x_validation, "x_validation", n_features=session.x_train.shape[1]
    )
    y_array = _as_binary_labels(
        y_validation, "y_validation", expected_rows=len(x_array)
    )
    scores = session.score_all_validation_trees(
        x_array,
        y_array,
        max_eligible_trees=max_eligible_trees,
        spot_check_count=spot_check_count,
    )
    eligible = session.counts.eligible_tree_count

    # Freeze every original eligible ID before inspecting empirical signatures.
    original_tree_ids = tuple(range(eligible))
    predictions = np.empty((eligible, len(x_array)), dtype=np.uint8)
    score_by_id = {record.tree_id: record for record in scores.records}
    records: list[TreeValidationRecord] = []
    for tree_id in original_tree_ids:
        prediction = session._validation_prediction(tree_id, x_array)
        predictions[tree_id] = prediction
        direct_metrics = _metrics_from_prediction(y_array, prediction)
        packed = score_by_id[tree_id]
        if direct_metrics != packed.metrics:
            raise DataValidationError(
                f"Tree {tree_id} direct validation metrics differ from packed metrics."
            )
        records.append(
            TreeValidationRecord(
                tree_id=tree_id,
                objective=packed.objective,
                normalized_objective=packed.normalized_objective,
                metrics=packed.metrics,
                validation_prediction_sha256=prediction_sha256(prediction),
            )
        )

    full_groups = _signature_groups(original_tree_ids, predictions)
    full_signature_vote = _signature_vote(full_groups, original_tree_ids, predictions)
    frozen_top_k: list[FrozenTopK] = []
    for k in requested_k:
        if k > eligible:
            frozen_top_k.append(
                FrozenTopK(
                    requested_k=k,
                    available=False,
                    tree_ids=(),
                    validation_tree_vote_sha256=None,
                    validation_tree_vote_metrics=None,
                    validation_signature_groups=(),
                    validation_signature_vote_sha256=None,
                    validation_signature_vote_metrics=None,
                )
            )
            continue
        # Membership is fixed here, before the signature groups below exist.
        tree_ids = tuple(scores.ranked_tree_ids[:k])
        subset = predictions[np.asarray(tree_ids, dtype=int)]
        tree_vote = _vote(subset)
        groups = _signature_groups(tree_ids, subset)
        signature_vote = _signature_vote(groups, tree_ids, subset)
        frozen_top_k.append(
            FrozenTopK(
                requested_k=k,
                available=True,
                tree_ids=tree_ids,
                validation_tree_vote_sha256=prediction_sha256(tree_vote),
                validation_tree_vote_metrics=_metrics_from_prediction(y_array, tree_vote),
                validation_signature_groups=groups,
                validation_signature_vote_sha256=prediction_sha256(signature_vote),
                validation_signature_vote_metrics=_metrics_from_prediction(
                    y_array, signature_vote
                ),
            )
        )

    return FrozenPraxisSelection(
        series_id=series_id,
        praxis_version=session.praxis_version,
        spec=session.spec,
        counts=session.counts,
        training_matrix_sha256=array_sha256(session.x_train),
        training_labels_sha256=array_sha256(session.y_train),
        validation_matrix_sha256=array_sha256(x_array),
        validation_labels_sha256=array_sha256(y_array),
        ranking_rule="validation_balanced_accuracy_desc_then_praxis_tree_index_asc",
        original_tree_ids=original_tree_ids,
        ranked_tree_ids=scores.ranked_tree_ids,
        tree_records=tuple(records),
        top_k=tuple(frozen_top_k),
        full_validation_signature_groups=full_groups,
        full_validation_signature_vote_sha256=prediction_sha256(full_signature_vote),
        full_validation_signature_vote_metrics=_metrics_from_prediction(
            y_array, full_signature_vote
        ),
        validation_spot_checks=scores.spot_checks,
    )


def capacity_screen_worker(payload: CapacityScreenPayload) -> CapacityScreenResult:
    """Fit/count one capacity configuration and materialize exactly tree ID 0.

    The caller must run this function in a child process and terminate that
    process if it exceeds ``CAPACITY_SCREEN_PROCESS_TIMEOUT_SECONDS``.  This
    worker never performs all-tree extraction and has no test-data argument.
    """

    if not isinstance(payload, CapacityScreenPayload):
        raise TypeError("capacity_screen_worker requires CapacityScreenPayload.")
    session = PraxisSelectionSession.fit(payload.x_train, payload.y_train, payload.spec)
    minimum_tree = session.minimum_tree_validation_record(
        payload.x_validation, payload.y_validation
    )
    return CapacityScreenResult(
        series_id=payload.series_id,
        praxis_version=session.praxis_version,
        spec=payload.spec,
        counts=session.counts,
        minimum_tree=minimum_tree,
        fit_runtime_seconds=session.fit_runtime_seconds,
        count_runtime_seconds=session.count_runtime_seconds,
        materialized_tree_count=1,
        caller_process_timeout_seconds=payload.process_timeout_seconds,
    )


def _verify_frozen_inputs(
    frozen: FrozenPraxisSelection,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
) -> None:
    observed = {
        "training_matrix": array_sha256(x_train),
        "training_labels": array_sha256(y_train),
        "validation_matrix": array_sha256(x_validation),
        "validation_labels": array_sha256(y_validation),
    }
    expected = {
        "training_matrix": frozen.training_matrix_sha256,
        "training_labels": frozen.training_labels_sha256,
        "validation_matrix": frozen.validation_matrix_sha256,
        "validation_labels": frozen.validation_labels_sha256,
    }
    differences = [name for name in expected if observed[name] != expected[name]]
    if differences:
        raise DataValidationError(f"Frozen PRAXIS input hashes changed for: {differences}.")


def refit_verify_and_predict_test(
    *,
    frozen: FrozenPraxisSelection,
    x_train: Any,
    y_train: Any,
    x_validation: Any,
    y_validation: Any,
    x_test: Any,
    max_frozen_trees: int,
) -> FrozenTestPredictionResult:
    """Refit and verify validation state before making any frozen test prediction."""

    x_train_array = _as_binary_matrix(x_train, "x_train")
    y_train_array = _as_binary_labels(
        y_train, "y_train", expected_rows=len(x_train_array)
    )
    x_validation_array = _as_binary_matrix(
        x_validation, "x_validation", n_features=x_train_array.shape[1]
    )
    y_validation_array = _as_binary_labels(
        y_validation, "y_validation", expected_rows=len(x_validation_array)
    )
    _verify_frozen_inputs(
        frozen,
        x_train_array,
        y_train_array,
        x_validation_array,
        y_validation_array,
    )
    if max_frozen_trees < 1 or len(frozen.original_tree_ids) > max_frozen_trees:
        raise DataValidationError(
            f"Frozen tree count {len(frozen.original_tree_ids)} exceeds the declared test cap "
            f"{max_frozen_trees}."
        )

    session = PraxisSelectionSession.fit(x_train_array, y_train_array, frozen.spec)
    if session.praxis_version != frozen.praxis_version:
        raise DataValidationError("PRAXIS version changed between freeze and test refit.")
    if session.counts != frozen.counts:
        raise DataValidationError("PRAXIS count/objective state changed after refit.")
    record_by_id = {record.tree_id: record for record in frozen.tree_records}
    if tuple(sorted(record_by_id)) != frozen.original_tree_ids:
        raise DataValidationError("Frozen tree records do not cover every original tree ID.")

    # Finish every objective and validation-hash check before inspecting x_test.
    validation_predictions = np.empty(
        (len(frozen.original_tree_ids), len(x_validation_array)), dtype=np.uint8
    )
    for position, tree_id in enumerate(frozen.original_tree_ids):
        objective, normalized = session._model.get_tree_objective(tree_id)
        expected = record_by_id[tree_id]
        if int(objective) != expected.objective or not _close(
            float(normalized), expected.normalized_objective
        ):
            raise DataValidationError(f"Frozen objective changed for tree {tree_id}.")
        prediction = session._validation_prediction(tree_id, x_validation_array)
        if prediction_sha256(prediction) != expected.validation_prediction_sha256:
            raise DataValidationError(
                f"Frozen validation prediction hash changed for tree {tree_id}."
            )
        validation_predictions[position] = prediction

    full_validation_groups = _signature_groups(
        frozen.original_tree_ids, validation_predictions
    )
    if full_validation_groups != frozen.full_validation_signature_groups:
        raise DataValidationError("Full validation signature groups changed after refit.")
    full_validation_vote = _signature_vote(
        full_validation_groups,
        frozen.original_tree_ids,
        validation_predictions,
    )
    if prediction_sha256(full_validation_vote) != frozen.full_validation_signature_vote_sha256:
        raise DataValidationError("Full validation signature vote changed after refit.")
    if (
        _metrics_from_prediction(y_validation_array, full_validation_vote)
        != frozen.full_validation_signature_vote_metrics
    ):
        raise DataValidationError("Full validation signature-vote metrics changed after refit.")

    direct_metrics = {
        tree_id: _metrics_from_prediction(y_validation_array, validation_predictions[position])
        for position, tree_id in enumerate(frozen.original_tree_ids)
    }
    ranked_after_refit = tuple(
        sorted(
            frozen.original_tree_ids,
            key=lambda tree_id: (
                -direct_metrics[tree_id].balanced_accuracy,
                tree_id,
            ),
        )
    )
    if ranked_after_refit != frozen.ranked_tree_ids:
        raise DataValidationError("Validation ranking changed after refit.")
    validation_positions = {
        tree_id: position for position, tree_id in enumerate(frozen.original_tree_ids)
    }
    for selection in frozen.top_k:
        if not selection.available:
            if selection.requested_k <= len(frozen.original_tree_ids):
                raise DataValidationError(
                    f"Frozen top-{selection.requested_k} is incorrectly marked unavailable."
                )
            continue
        expected_ids = tuple(ranked_after_refit[: selection.requested_k])
        if selection.tree_ids != expected_ids:
            raise DataValidationError(
                f"Frozen top-{selection.requested_k} tree membership changed after refit."
            )
        rows = [validation_positions[tree_id] for tree_id in selection.tree_ids]
        subset = validation_predictions[rows]
        tree_vote = _vote(subset)
        if (
            prediction_sha256(tree_vote) != selection.validation_tree_vote_sha256
            or _metrics_from_prediction(y_validation_array, tree_vote)
            != selection.validation_tree_vote_metrics
        ):
            raise DataValidationError(
                f"Frozen top-{selection.requested_k} validation tree vote changed after refit."
            )
        groups = _signature_groups(selection.tree_ids, subset)
        signature_vote = _signature_vote(groups, selection.tree_ids, subset)
        if (
            groups != selection.validation_signature_groups
            or prediction_sha256(signature_vote)
            != selection.validation_signature_vote_sha256
            or _metrics_from_prediction(y_validation_array, signature_vote)
            != selection.validation_signature_vote_metrics
        ):
            raise DataValidationError(
                f"Frozen top-{selection.requested_k} validation signature vote changed after refit."
            )

    # Test input is intentionally validated and passed to PRAXIS only after the
    # complete frozen validation verification above succeeds.
    x_test_array = _as_binary_matrix(
        x_test, "x_test", n_features=x_train_array.shape[1]
    )
    test_predictions = np.empty(
        (len(frozen.original_tree_ids), len(x_test_array)), dtype=np.uint8
    )
    for position, tree_id in enumerate(frozen.original_tree_ids):
        test_predictions[position] = _validated_prediction(
            session._model.get_predictions(tree_id, x_test_array),
            len(x_test_array),
            f"PRAXIS frozen tree {tree_id} test prediction",
        )
    prediction_hashes = tuple(
        (tree_id, prediction_sha256(test_predictions[position]))
        for position, tree_id in enumerate(frozen.original_tree_ids)
    )
    full_test_groups = _signature_groups(frozen.original_tree_ids, test_predictions)
    full_test_signature_vote = _signature_vote(
        full_test_groups, frozen.original_tree_ids, test_predictions
    )
    positions = {
        tree_id: position for position, tree_id in enumerate(frozen.original_tree_ids)
    }
    top_k_results: list[TopKTestPrediction] = []
    for selection in frozen.top_k:
        if not selection.available:
            top_k_results.append(
                TopKTestPrediction(
                    requested_k=selection.requested_k,
                    available=False,
                    tree_ids=(),
                    tree_prediction_sha256=(),
                    tree_vote=None,
                    test_signature_groups=(),
                    test_signature_vote=None,
                )
            )
            continue
        rows = [positions[tree_id] for tree_id in selection.tree_ids]
        subset = test_predictions[rows]
        groups = _signature_groups(selection.tree_ids, subset)
        top_k_results.append(
            TopKTestPrediction(
                requested_k=selection.requested_k,
                available=True,
                tree_ids=selection.tree_ids,
                tree_prediction_sha256=tuple(
                    (tree_id, prediction_sha256(prediction))
                    for tree_id, prediction in zip(selection.tree_ids, subset, strict=True)
                ),
                tree_vote=_vote(subset),
                test_signature_groups=groups,
                test_signature_vote=_signature_vote(
                    groups, selection.tree_ids, subset
                ),
            )
        )

    return FrozenTestPredictionResult(
        series_id=frozen.series_id,
        spec=frozen.spec,
        counts=session.counts,
        original_tree_ids=frozen.original_tree_ids,
        test_matrix_sha256=array_sha256(x_test_array),
        tree_prediction_sha256=prediction_hashes,
        tree_predictions=test_predictions,
        full_tree_vote=_vote(test_predictions),
        full_test_signature_groups=full_test_groups,
        full_test_signature_vote=full_test_signature_vote,
        top_k=tuple(top_k_results),
    )


__all__ = [
    "CAPACITY_SCREEN_PROCESS_TIMEOUT_SECONDS",
    "PINNED_PRAXIS_VERSION",
    "PROTOCOL_DEPTHS",
    "PROTOCOL_EPSILON",
    "PROTOCOL_LAMBDAS",
    "TOP_K_VALUES",
    "AllTreeValidationScores",
    "CapacityScreenPayload",
    "CapacityScreenResult",
    "FrozenPraxisSelection",
    "FrozenTestPredictionResult",
    "FrozenTopK",
    "PredictionSignatureGroup",
    "PraxisCountSummary",
    "PraxisSelectionSession",
    "PraxisSpec",
    "TopKTestPrediction",
    "TreeValidationRecord",
    "TreeValidationScore",
    "ValidationMetrics",
    "ValidationSpotCheck",
    "array_sha256",
    "capacity_screen_worker",
    "freeze_validation_selection",
    "prediction_sha256",
    "refit_verify_and_predict_test",
]
