"""Leakage-safe PRAXIS materialisation for the locked PAL robustness extension.

This module is an in-memory helper and performs no file I/O.  It deliberately
separates the PAL work into three calls:

1. :func:`freeze_pal_validation_state` accepts training and validation inputs
   only.  It fits the original PAL PRAXIS configuration, verifies the exact
   deterministic 10,000-tree distributed extraction against the historical
   objectives and validation-prediction hashes, computes validation metrics,
   and returns a JSON/YAML-serializable validation freeze.
2. :func:`refit_verify_pal_validation` again accepts training and validation
   inputs only.  It refits PRAXIS and recreates every field of the frozen
   validation state.  Its result is a live, non-serializable verification
   token.
3. :func:`predict_frozen_pal_test` is the only API that accepts a test matrix.
   It first verifies the live token and protocol guard, then predicts exactly
   the frozen 10,000 original PRAXIS tree IDs.  No API in this module accepts
   test labels.

The historical ``extracted_model_summary.csv`` contains test hashes as well as
validation hashes.  :func:`historical_validation_records_from_rows` reads only
the five validation-safe columns named in that function; test-derived columns
are intentionally ignored and never enter the validation freeze.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from co2_rashomon.errors import DataValidationError
from co2_rashomon.praxis_adapter import _distributed_indices

try:
    from scripts import predictive_revision_praxis as _base
    from scripts import robustness_revision_metrics as _metrics
except ModuleNotFoundError as error:  # Support direct imports from scripts/.
    if error.name not in {
        "scripts",
        "scripts.predictive_revision_praxis",
        "scripts.robustness_revision_metrics",
    }:
        raise
    import predictive_revision_praxis as _base  # type: ignore[no-redef]
    import robustness_revision_metrics as _metrics  # type: ignore[no-redef]


PAL_PROTOCOL_SCHEMA = "robustness-revision-pal-v2"
PAL_FREEZE_SCHEMA = "pal-validation-praxis-freeze-v1"
PAL_SERIES_ID = "pal_12m"

PAL_PRAXIS_DEPTH = 3
PAL_PRAXIS_LAMBDA = 0.01
PAL_PRAXIS_EPSILON = 0.03
PAL_PRAXIS_LOOKAHEAD_K = 1
PAL_PRAXIS_KEY_MODE = "hash"
PAL_SPEC = _base.PraxisSpec(
    depth=PAL_PRAXIS_DEPTH,
    lambda_reg=PAL_PRAXIS_LAMBDA,
    epsilon=PAL_PRAXIS_EPSILON,
    lookahead_k=PAL_PRAXIS_LOOKAHEAD_K,
    key_mode=PAL_PRAXIS_KEY_MODE,
)

PAL_EXPECTED_TRAIN_ROWS = 3_138
PAL_EXPECTED_VALIDATION_ROWS = 1_020
PAL_EXPECTED_TEST_ROWS = 1_016
PAL_EXPECTED_BINARY_FEATURES = 112
PAL_EXPECTED_TRAIN_CLASS_COUNTS = (1_542, 1_596)
PAL_EXPECTED_VALIDATION_CLASS_COUNTS = (510, 510)

PAL_EXPECTED_MINIMUM_OBJECTIVE = 1_392
PAL_EXPECTED_ELIGIBLE_BOUND = 1_434
PAL_EXPECTED_REPRESENTED_TREES = 13_839
PAL_EXPECTED_ELIGIBLE_TREES = 13_839
PAL_EXPECTED_MINIMUM_TREE_COUNT = 2
PAL_EXTRACTED_TREE_COUNT = 10_000


def _close(left: float, right: float) -> bool:
    return bool(np.isclose(left, right, rtol=0.0, atol=1e-12))


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _require_sha256(value: str, name: str) -> None:
    if not _is_sha256(value):
        raise DataValidationError(f"{name} must be a lowercase 64-character SHA-256 value.")


def _normalise(value: Any) -> Any:
    if is_dataclass(value):
        return {item.name: _normalise(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _normalise(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_normalise(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(
        _normalise(value),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _exact_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise DataValidationError(f"{name} must be an integer, not a boolean.")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as error:
        raise DataValidationError(f"{name} must be integer-like.") from error
    if not np.isfinite(numeric) or not numeric.is_integer():
        raise DataValidationError(f"{name} must be a finite integer-like value.")
    return int(numeric)


def distributed_pal_tree_indices() -> tuple[int, ...]:
    """Return the original deterministic index-distributed PAL extraction."""

    indices = _distributed_indices(
        PAL_EXPECTED_ELIGIBLE_TREES,
        PAL_EXTRACTED_TREE_COUNT,
    )
    independently_recreated = tuple(
        int(value)
        for value in np.unique(
            np.linspace(
                0,
                PAL_EXPECTED_ELIGIBLE_TREES - 1,
                num=PAL_EXTRACTED_TREE_COUNT,
                dtype=np.int64,
            )
        )
    )
    if indices != independently_recreated:
        raise DataValidationError(
            "Repository and independent PAL distributed-index calculations differ."
        )
    if (
        len(indices) != PAL_EXTRACTED_TREE_COUNT
        or indices[0] != 0
        or indices[-1] != PAL_EXPECTED_ELIGIBLE_TREES - 1
        or indices != tuple(sorted(set(indices)))
    ):
        raise DataValidationError("The PAL distributed extraction is not exact and unique.")
    return indices


PAL_DISTRIBUTED_TREE_IDS = distributed_pal_tree_indices()


@dataclass(frozen=True, slots=True)
class PALHistoricalValidationRecord:
    """Validation-safe columns frozen from the restored model summary."""

    sample_position: int
    praxis_tree_index: int
    objective: int
    normalized_objective: float
    validation_prediction_sha256: str


@dataclass(frozen=True, slots=True)
class PALTreeValidationRecord:
    sample_position: int
    praxis_tree_index: int
    objective: int
    normalized_objective: float
    validation_prediction_sha256: str
    validation_metrics: _metrics.BinaryMetrics


@dataclass(frozen=True, slots=True)
class FrozenPALValidationState:
    """Complete serializable PAL state fixed before any new test access."""

    schema: str
    series_id: str
    praxis_distribution: str
    praxis_version: str
    spec: _base.PraxisSpec
    counts: _base.PraxisCountSummary
    historical_artifact_sha256: str
    historical_validation_records_sha256: str
    training_row_count: int
    validation_row_count: int
    binary_feature_count: int
    training_matrix_sha256: str
    training_labels_sha256: str
    validation_matrix_sha256: str
    validation_labels_sha256: str
    selected_tree_ids: tuple[int, ...]
    tree_records: tuple[PALTreeValidationRecord, ...]
    validation_signature_groups: tuple[_base.PredictionSignatureGroup, ...]
    competence: _metrics.ValidationCompetenceFreeze
    validation_prediction_matrix_sha256: str
    extraction_statement: str = (
        "deterministic distributed extraction of 10000 model indices from 13839 "
        "eligible trees; not a uniform sample and not a complete extraction"
    )

    def as_serializable_dict(self) -> dict[str, Any]:
        """Return a JSON/YAML-safe mapping with no arrays or live model object."""

        result = _normalise(self)
        if not isinstance(result, dict):  # Defensive; dataclass normalization is a mapping.
            raise AssertionError("PAL validation freeze did not normalize to a mapping.")
        json.dumps(result, sort_keys=True, allow_nan=False)
        return result

    @property
    def freeze_sha256(self) -> str:
        return _sha256_json(self)


@dataclass(frozen=True, slots=True)
class PALTestAccessGuard:
    """Bind the only test-prediction call to frozen protocol and membership."""

    protocol_schema: str
    protocol_sha256: str
    historical_artifact_sha256: str
    validation_freeze_sha256: str
    expected_test_matrix_sha256: str
    fixed_tree_ids: tuple[int, ...]
    protocol_frozen_before_test: bool
    membership_frozen_before_test: bool
    test_calculation_authorized: bool

    def __post_init__(self) -> None:
        if self.protocol_schema != PAL_PROTOCOL_SCHEMA:
            raise DataValidationError(
                f"Expected PAL protocol schema {PAL_PROTOCOL_SCHEMA!r}; "
                f"got {self.protocol_schema!r}."
            )
        for name in (
            "protocol_sha256",
            "historical_artifact_sha256",
            "validation_freeze_sha256",
            "expected_test_matrix_sha256",
        ):
            _require_sha256(str(getattr(self, name)), name)
        if self.fixed_tree_ids != PAL_DISTRIBUTED_TREE_IDS:
            raise DataValidationError(
                "The PAL test guard must freeze the exact deterministic 10,000 tree IDs."
            )
        if not self.protocol_frozen_before_test:
            raise DataValidationError("The PAL protocol must be frozen before test access.")
        if not self.membership_frozen_before_test:
            raise DataValidationError(
                "PAL validation competence membership must be frozen before test access."
            )
        if not self.test_calculation_authorized:
            raise DataValidationError("The PAL protocol has not authorized test calculation.")

    @property
    def guard_sha256(self) -> str:
        return _sha256_json(self)


@dataclass(frozen=True, slots=True)
class VerifiedPALRefit:
    """Live capability produced only after complete validation-state refitting."""

    freeze_sha256: str
    selected_tree_ids: tuple[int, ...]
    validation_prediction_matrix_sha256: str
    fit_runtime_seconds: float
    count_runtime_seconds: float
    validation_predictions: np.ndarray = field(repr=False, compare=False)
    _session: _base.PraxisSelectionSession = field(repr=False, compare=False)
    _frozen: FrozenPALValidationState = field(repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class PALTreePredictionRecord:
    sample_position: int
    praxis_tree_index: int
    validation_prediction_sha256: str
    test_prediction_sha256: str


@dataclass(frozen=True, slots=True)
class PALTestPredictionMetadata:
    series_id: str
    praxis_version: str
    spec: _base.PraxisSpec
    counts: _base.PraxisCountSummary
    guard_sha256: str
    validation_freeze_sha256: str
    selected_tree_ids: tuple[int, ...]
    validation_input_array_sha256: str
    test_input_array_sha256: str
    validation_prediction_matrix_sha256: str
    test_prediction_matrix_sha256: str
    tree_records: tuple[PALTreePredictionRecord, ...]
    metadata_sha256: str


@dataclass(frozen=True, slots=True)
class PALPredictionMatrices:
    """Pre-label validation/test predictions for the frozen PAL subset."""

    metadata: PALTestPredictionMetadata
    validation_predictions: np.ndarray = field(repr=False, compare=False)
    test_predictions: np.ndarray = field(repr=False, compare=False)


def historical_validation_records_from_rows(
    rows: Iterable[Mapping[str, Any]],
) -> tuple[PALHistoricalValidationRecord, ...]:
    """Extract and validate only validation-safe historical summary columns.

    Required columns are ``sample_position``, ``praxis_tree_index``,
    ``objective``, ``normalized_objective``, and
    ``validation_prediction_hash``.  Any test-prediction column in the source
    mapping is deliberately neither read nor copied.
    """

    records: list[PALHistoricalValidationRecord] = []
    for row_number, row in enumerate(rows):
        try:
            sample_position = _exact_int(row["sample_position"], "sample_position")
            tree_index = _exact_int(row["praxis_tree_index"], "praxis_tree_index")
            objective = _exact_int(row["objective"], "objective")
            normalized = float(row["normalized_objective"])
            validation_hash = str(row["validation_prediction_hash"])
        except KeyError as error:
            raise DataValidationError(
                f"Historical PAL row {row_number} lacks required column {error.args[0]!r}."
            ) from error
        if not np.isfinite(normalized):
            raise DataValidationError("Historical normalized objectives must be finite.")
        _require_sha256(validation_hash, "validation_prediction_hash")
        if "within_formal_eligible_bound" in row and row[
            "within_formal_eligible_bound"
        ] not in (True, 1, 1.0):
            raise DataValidationError(
                f"Historical PAL tree {tree_index} is not marked within the formal bound."
            )
        if "extraction_scope" in row and str(row["extraction_scope"]) != "extracted_subset":
            raise DataValidationError(
                f"Historical PAL tree {tree_index} has the wrong extraction scope."
            )
        records.append(
            PALHistoricalValidationRecord(
                sample_position=sample_position,
                praxis_tree_index=tree_index,
                objective=objective,
                normalized_objective=normalized,
                validation_prediction_sha256=validation_hash,
            )
        )
    result = tuple(records)
    _validate_historical_records(result)
    return result


def _validate_historical_records(
    records: Sequence[PALHistoricalValidationRecord],
) -> None:
    if len(records) != PAL_EXTRACTED_TREE_COUNT:
        raise DataValidationError(
            f"Expected {PAL_EXTRACTED_TREE_COUNT} historical PAL rows; got {len(records)}."
        )
    positions = tuple(record.sample_position for record in records)
    if positions != tuple(range(PAL_EXTRACTED_TREE_COUNT)):
        raise DataValidationError("Historical PAL sample positions are not exact and ordered.")
    tree_ids = tuple(record.praxis_tree_index for record in records)
    if tree_ids != PAL_DISTRIBUTED_TREE_IDS:
        raise DataValidationError(
            "Historical PAL tree IDs do not match the deterministic distributed extraction."
        )
    for record in records:
        if not PAL_EXPECTED_MINIMUM_OBJECTIVE <= record.objective <= PAL_EXPECTED_ELIGIBLE_BOUND:
            raise DataValidationError(
                f"Historical PAL objective {record.objective} is outside the frozen bound."
            )
        expected_normalized = record.objective / PAL_EXPECTED_TRAIN_ROWS
        if not _close(record.normalized_objective, expected_normalized):
            raise DataValidationError(
                f"Historical PAL tree {record.praxis_tree_index} has an inconsistent "
                "normalized objective."
            )
        _require_sha256(
            record.validation_prediction_sha256,
            "validation_prediction_sha256",
        )
    if records[0].objective != PAL_EXPECTED_MINIMUM_OBJECTIVE:
        raise DataValidationError("The distributed PAL subset does not begin at the minimum.")
    if records[-1].objective != PAL_EXPECTED_ELIGIBLE_BOUND:
        raise DataValidationError("The distributed PAL subset does not reach the eligible bound.")


def _validate_partition_identity(
    x_train: Any,
    y_train: Any,
    x_validation: Any,
    y_validation: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_train_array = _base._as_binary_matrix(x_train, "x_train")  # noqa: SLF001
    y_train_array = _base._as_binary_labels(  # noqa: SLF001
        y_train, "y_train", expected_rows=len(x_train_array)
    )
    x_validation_array = _base._as_binary_matrix(  # noqa: SLF001
        x_validation,
        "x_validation",
        n_features=x_train_array.shape[1],
    )
    y_validation_array = _base._as_binary_labels(  # noqa: SLF001
        y_validation,
        "y_validation",
        expected_rows=len(x_validation_array),
    )
    expected_shapes = (
        (PAL_EXPECTED_TRAIN_ROWS, PAL_EXPECTED_BINARY_FEATURES),
        (PAL_EXPECTED_VALIDATION_ROWS, PAL_EXPECTED_BINARY_FEATURES),
    )
    if (x_train_array.shape, x_validation_array.shape) != expected_shapes:
        raise DataValidationError(
            "PAL binary partitions differ from the frozen train/validation shapes: "
            f"got {x_train_array.shape} and {x_validation_array.shape}."
        )
    train_counts = tuple(int((y_train_array == value).sum()) for value in (0, 1))
    validation_counts = tuple(
        int((y_validation_array == value).sum()) for value in (0, 1)
    )
    if train_counts != PAL_EXPECTED_TRAIN_CLASS_COUNTS:
        raise DataValidationError(
            f"PAL training class counts changed: got {train_counts}."
        )
    if validation_counts != PAL_EXPECTED_VALIDATION_CLASS_COUNTS:
        raise DataValidationError(
            f"PAL validation class counts changed: got {validation_counts}."
        )
    return x_train_array, y_train_array, x_validation_array, y_validation_array


def _validate_counts(counts: _base.PraxisCountSummary) -> None:
    expected = {
        "minimum_objective": PAL_EXPECTED_MINIMUM_OBJECTIVE,
        "eligible_objective_bound": PAL_EXPECTED_ELIGIBLE_BOUND,
        "internal_objective_bound": PAL_EXPECTED_ELIGIBLE_BOUND,
        "represented_tree_count": PAL_EXPECTED_REPRESENTED_TREES,
        "eligible_tree_count": PAL_EXPECTED_ELIGIBLE_TREES,
        "minimum_objective_tree_count": PAL_EXPECTED_MINIMUM_TREE_COUNT,
    }
    changed = [name for name, value in expected.items() if getattr(counts, name) != value]
    if changed:
        raise DataValidationError(f"PAL PRAXIS count/objective state changed for: {changed}.")
    histogram = counts.root_objective_histogram
    if (
        not histogram
        or histogram[0][0] != PAL_EXPECTED_MINIMUM_OBJECTIVE
        or histogram[-1][0] != PAL_EXPECTED_ELIGIBLE_BOUND
        or sum(count for _, count in histogram) != PAL_EXPECTED_REPRESENTED_TREES
    ):
        raise DataValidationError("PAL PRAXIS root histogram does not reconcile exactly.")


def _fit_exact_pal(
    x_train: np.ndarray,
    y_train: np.ndarray,
) -> _base.PraxisSelectionSession:
    session = _base.PraxisSelectionSession.fit(x_train, y_train, PAL_SPEC)
    if session.praxis_version != _base.PINNED_PRAXIS_VERSION:
        raise DataValidationError(
            f"PAL requires tree-praxis {_base.PINNED_PRAXIS_VERSION}; "
            f"got {session.praxis_version}."
        )
    if session.spec != PAL_SPEC:
        raise DataValidationError("PAL PRAXIS fitted with a non-frozen specification.")
    _validate_counts(session.counts)
    return session


def _materialise_validation(
    *,
    session: _base.PraxisSelectionSession,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    historical_records: Sequence[PALHistoricalValidationRecord],
) -> tuple[
    np.ndarray,
    tuple[PALTreeValidationRecord, ...],
    tuple[_base.PredictionSignatureGroup, ...],
    _metrics.ValidationCompetenceFreeze,
]:
    _validate_historical_records(historical_records)
    predictions = np.empty(
        (PAL_EXTRACTED_TREE_COUNT, PAL_EXPECTED_VALIDATION_ROWS),
        dtype=np.uint8,
    )
    records: list[PALTreeValidationRecord] = []
    for position, expected in enumerate(historical_records):
        tree_id = expected.praxis_tree_index
        objective, normalized = session._model.get_tree_objective(tree_id)  # noqa: SLF001
        prediction = session._validation_prediction(  # noqa: SLF001
            tree_id, x_validation
        )
        prediction_hash = _base.prediction_sha256(prediction)
        predictions[position] = prediction
        records.append(
            _verified_tree_validation_record(
                expected=expected,
                live_objective=int(objective),
                live_normalized_objective=float(normalized),
                validation_prediction_sha256=prediction_hash,
                validation_metrics=_metrics.binary_classification_metrics(
                    y_validation, prediction
                ),
            )
        )
    groups = _base._signature_groups(  # noqa: SLF001
        PAL_DISTRIBUTED_TREE_IDS,
        predictions,
    )
    competence = _metrics.freeze_validation_competence(
        y_validation,
        predictions,
        tree_ids=PAL_DISTRIBUTED_TREE_IDS,
        series_id=PAL_SERIES_ID,
    )
    return predictions, tuple(records), groups, competence


def _verified_tree_validation_record(
    *,
    expected: PALHistoricalValidationRecord,
    live_objective: int,
    live_normalized_objective: float,
    validation_prediction_sha256: str,
    validation_metrics: _metrics.BinaryMetrics,
) -> PALTreeValidationRecord:
    """Bind verified live output to the exact historical CSV representation.

    The upstream normalized objective is mathematically ``objective / n``.
    Historical CSV serialization can differ from the live binary float by one
    ULP.  We verify the live value with the predeclared numerical tolerance,
    then retain the authoritative historical representation so the source-row
    digest round-trips exactly.
    """

    if live_objective != expected.objective or not _close(
        live_normalized_objective, expected.normalized_objective
    ):
        raise DataValidationError(
            f"Restored PAL objective changed for PRAXIS tree "
            f"{expected.praxis_tree_index}."
        )
    if validation_prediction_sha256 != expected.validation_prediction_sha256:
        raise DataValidationError(
            f"Restored PAL validation prediction changed for PRAXIS tree "
            f"{expected.praxis_tree_index}."
        )
    return PALTreeValidationRecord(
        sample_position=expected.sample_position,
        praxis_tree_index=expected.praxis_tree_index,
        objective=expected.objective,
        normalized_objective=expected.normalized_objective,
        validation_prediction_sha256=expected.validation_prediction_sha256,
        validation_metrics=validation_metrics,
    )


def freeze_pal_validation_state(
    *,
    x_train: Any,
    y_train: Any,
    x_validation: Any,
    y_validation: Any,
    historical_records: Sequence[PALHistoricalValidationRecord],
    historical_artifact_sha256: str,
) -> FrozenPALValidationState:
    """Stage A: fit and freeze PAL using training and validation inputs only."""

    _require_sha256(historical_artifact_sha256, "historical_artifact_sha256")
    historical = tuple(historical_records)
    _validate_historical_records(historical)
    (
        x_train_array,
        y_train_array,
        x_validation_array,
        y_validation_array,
    ) = _validate_partition_identity(
        x_train,
        y_train,
        x_validation,
        y_validation,
    )
    session = _fit_exact_pal(x_train_array, y_train_array)
    predictions, records, groups, competence = _materialise_validation(
        session=session,
        x_validation=x_validation_array,
        y_validation=y_validation_array,
        historical_records=historical,
    )
    frozen = FrozenPALValidationState(
        schema=PAL_FREEZE_SCHEMA,
        series_id=PAL_SERIES_ID,
        praxis_distribution=_base.PINNED_PRAXIS_DISTRIBUTION,
        praxis_version=session.praxis_version,
        spec=session.spec,
        counts=session.counts,
        historical_artifact_sha256=historical_artifact_sha256,
        historical_validation_records_sha256=_sha256_json(historical),
        training_row_count=len(x_train_array),
        validation_row_count=len(x_validation_array),
        binary_feature_count=x_train_array.shape[1],
        training_matrix_sha256=_base.array_sha256(x_train_array),
        training_labels_sha256=_base.array_sha256(y_train_array),
        validation_matrix_sha256=_base.array_sha256(x_validation_array),
        validation_labels_sha256=_base.array_sha256(y_validation_array),
        selected_tree_ids=PAL_DISTRIBUTED_TREE_IDS,
        tree_records=records,
        validation_signature_groups=groups,
        competence=competence,
        validation_prediction_matrix_sha256=_base.array_sha256(predictions),
    )
    _validate_frozen_state(frozen)
    frozen.as_serializable_dict()
    return frozen


def _validate_frozen_state(frozen: FrozenPALValidationState) -> None:
    if not isinstance(frozen, FrozenPALValidationState):
        raise TypeError("frozen must be a FrozenPALValidationState.")
    if frozen.schema != PAL_FREEZE_SCHEMA or frozen.series_id != PAL_SERIES_ID:
        raise DataValidationError("PAL validation freeze schema/series is incorrect.")
    if (
        frozen.praxis_distribution != _base.PINNED_PRAXIS_DISTRIBUTION
        or frozen.praxis_version != _base.PINNED_PRAXIS_VERSION
        or frozen.spec != PAL_SPEC
    ):
        raise DataValidationError("PAL validation freeze does not use the pinned PRAXIS setup.")
    _validate_counts(frozen.counts)
    _require_sha256(frozen.historical_artifact_sha256, "historical_artifact_sha256")
    for name in (
        "historical_validation_records_sha256",
        "training_matrix_sha256",
        "training_labels_sha256",
        "validation_matrix_sha256",
        "validation_labels_sha256",
        "validation_prediction_matrix_sha256",
    ):
        _require_sha256(str(getattr(frozen, name)), name)
    if (
        frozen.training_row_count != PAL_EXPECTED_TRAIN_ROWS
        or frozen.validation_row_count != PAL_EXPECTED_VALIDATION_ROWS
        or frozen.binary_feature_count != PAL_EXPECTED_BINARY_FEATURES
    ):
        raise DataValidationError("PAL validation freeze partition dimensions changed.")
    if frozen.selected_tree_ids != PAL_DISTRIBUTED_TREE_IDS:
        raise DataValidationError("PAL validation freeze tree IDs/order changed.")
    historical = tuple(
        PALHistoricalValidationRecord(
            sample_position=record.sample_position,
            praxis_tree_index=record.praxis_tree_index,
            objective=record.objective,
            normalized_objective=record.normalized_objective,
            validation_prediction_sha256=record.validation_prediction_sha256,
        )
        for record in frozen.tree_records
    )
    _validate_historical_records(historical)
    if _sha256_json(historical) != frozen.historical_validation_records_sha256:
        raise DataValidationError("Historical PAL validation-record digest changed.")
    for record in frozen.tree_records:
        if not np.isfinite(record.validation_metrics.balanced_accuracy):
            raise DataValidationError("PAL validation metrics contain a non-finite value.")
    group_ids = tuple(
        tree_id
        for group in frozen.validation_signature_groups
        for tree_id in group.member_tree_ids
    )
    if sorted(group_ids) != list(PAL_DISTRIBUTED_TREE_IDS):
        raise DataValidationError("PAL validation signature groups do not partition tree IDs.")
    if any(
        group.representative_tree_id != group.member_tree_ids[0]
        or not group.member_tree_ids
        or not _is_sha256(group.signature_sha256)
        for group in frozen.validation_signature_groups
    ):
        raise DataValidationError("PAL validation signature group metadata is invalid.")
    _metrics.assert_nested_competence_subsets(frozen.competence)
    if frozen.competence.series_id != PAL_SERIES_ID:
        raise DataValidationError("PAL competence freeze has the wrong series ID.")
    if frozen.competence.tree_ids != PAL_DISTRIBUTED_TREE_IDS:
        raise DataValidationError("PAL competence freeze tree IDs/order changed.")
    record_ba = tuple(
        record.validation_metrics.balanced_accuracy for record in frozen.tree_records
    )
    if record_ba != frozen.competence.tree_validation_balanced_accuracy:
        raise DataValidationError("PAL competence BA values differ from tree records.")


def frozen_pal_validation_state_from_dict(
    payload: Mapping[str, Any],
) -> FrozenPALValidationState:
    """Reconstruct and validate a persisted Stage-A freeze mapping."""

    expected_keys = {item.name for item in fields(FrozenPALValidationState)}
    if set(payload) != expected_keys:
        raise DataValidationError(
            "Persisted PAL validation freeze fields differ from the frozen schema."
        )
    spec_raw = payload["spec"]
    counts_raw = payload["counts"]
    if not isinstance(spec_raw, Mapping) or not isinstance(counts_raw, Mapping):
        raise DataValidationError("Persisted PAL spec/counts must be mappings.")
    spec = _base.PraxisSpec(**dict(spec_raw))
    counts = _base.PraxisCountSummary(
        minimum_objective=int(counts_raw["minimum_objective"]),
        eligible_objective_bound=int(counts_raw["eligible_objective_bound"]),
        internal_objective_bound=int(counts_raw["internal_objective_bound"]),
        represented_tree_count=int(counts_raw["represented_tree_count"]),
        eligible_tree_count=int(counts_raw["eligible_tree_count"]),
        minimum_objective_tree_count=int(counts_raw["minimum_objective_tree_count"]),
        root_objective_histogram=tuple(
            (int(item[0]), int(item[1]))
            for item in counts_raw["root_objective_histogram"]
        ),
    )
    records = tuple(
        PALTreeValidationRecord(
            sample_position=int(record["sample_position"]),
            praxis_tree_index=int(record["praxis_tree_index"]),
            objective=int(record["objective"]),
            normalized_objective=float(record["normalized_objective"]),
            validation_prediction_sha256=str(
                record["validation_prediction_sha256"]
            ),
            validation_metrics=_metrics.BinaryMetrics(
                **dict(record["validation_metrics"])
            ),
        )
        for record in payload["tree_records"]
    )
    groups = tuple(
        _base.PredictionSignatureGroup(
            signature_sha256=str(group["signature_sha256"]),
            representative_tree_id=int(group["representative_tree_id"]),
            member_tree_ids=tuple(int(value) for value in group["member_tree_ids"]),
        )
        for group in payload["validation_signature_groups"]
    )
    competence_raw = payload["competence"]
    competence = _metrics.ValidationCompetenceFreeze(
        series_id=str(competence_raw["series_id"]),
        tree_ids=tuple(int(value) for value in competence_raw["tree_ids"]),
        deltas=tuple(float(value) for value in competence_raw["deltas"]),
        best_validation_balanced_accuracy=float(
            competence_raw["best_validation_balanced_accuracy"]
        ),
        tree_validation_balanced_accuracy=tuple(
            float(value)
            for value in competence_raw["tree_validation_balanced_accuracy"]
        ),
        subsets=tuple(
            _metrics.CompetenceSubset(
                delta=float(subset["delta"]),
                validation_ba_cutoff=float(subset["validation_ba_cutoff"]),
                member_positions=tuple(
                    int(value) for value in subset["member_positions"]
                ),
                member_tree_ids=tuple(
                    int(value) for value in subset["member_tree_ids"]
                ),
                retained_tree_count=int(subset["retained_tree_count"]),
                minimum_retained_validation_ba=float(
                    subset["minimum_retained_validation_ba"]
                ),
                mean_retained_validation_ba=float(
                    subset["mean_retained_validation_ba"]
                ),
            )
            for subset in competence_raw["subsets"]
        ),
        validation_labels_sha256=str(competence_raw["validation_labels_sha256"]),
        validation_predictions_sha256=str(
            competence_raw["validation_predictions_sha256"]
        ),
        membership_rule=str(competence_raw["membership_rule"]),
    )
    frozen = FrozenPALValidationState(
        schema=str(payload["schema"]),
        series_id=str(payload["series_id"]),
        praxis_distribution=str(payload["praxis_distribution"]),
        praxis_version=str(payload["praxis_version"]),
        spec=spec,
        counts=counts,
        historical_artifact_sha256=str(payload["historical_artifact_sha256"]),
        historical_validation_records_sha256=str(
            payload["historical_validation_records_sha256"]
        ),
        training_row_count=int(payload["training_row_count"]),
        validation_row_count=int(payload["validation_row_count"]),
        binary_feature_count=int(payload["binary_feature_count"]),
        training_matrix_sha256=str(payload["training_matrix_sha256"]),
        training_labels_sha256=str(payload["training_labels_sha256"]),
        validation_matrix_sha256=str(payload["validation_matrix_sha256"]),
        validation_labels_sha256=str(payload["validation_labels_sha256"]),
        selected_tree_ids=tuple(int(value) for value in payload["selected_tree_ids"]),
        tree_records=records,
        validation_signature_groups=groups,
        competence=competence,
        validation_prediction_matrix_sha256=str(
            payload["validation_prediction_matrix_sha256"]
        ),
        extraction_statement=str(payload["extraction_statement"]),
    )
    _validate_frozen_state(frozen)
    return frozen


def refit_verify_pal_validation(
    *,
    frozen: FrozenPALValidationState,
    x_train: Any,
    y_train: Any,
    x_validation: Any,
    y_validation: Any,
) -> VerifiedPALRefit:
    """Stage B gate: refit and verify every frozen field without test input."""

    _validate_frozen_state(frozen)
    (
        x_train_array,
        y_train_array,
        x_validation_array,
        y_validation_array,
    ) = _validate_partition_identity(
        x_train,
        y_train,
        x_validation,
        y_validation,
    )
    observed_inputs = {
        "training_matrix_sha256": _base.array_sha256(x_train_array),
        "training_labels_sha256": _base.array_sha256(y_train_array),
        "validation_matrix_sha256": _base.array_sha256(x_validation_array),
        "validation_labels_sha256": _base.array_sha256(y_validation_array),
    }
    changed = [
        name for name, value in observed_inputs.items() if value != getattr(frozen, name)
    ]
    if changed:
        raise DataValidationError(f"Frozen PAL input hashes changed for: {changed}.")

    session = _fit_exact_pal(x_train_array, y_train_array)
    if session.counts != frozen.counts:
        raise DataValidationError("PAL PRAXIS histogram/count state changed after refit.")
    historical = tuple(
        PALHistoricalValidationRecord(
            sample_position=record.sample_position,
            praxis_tree_index=record.praxis_tree_index,
            objective=record.objective,
            normalized_objective=record.normalized_objective,
            validation_prediction_sha256=record.validation_prediction_sha256,
        )
        for record in frozen.tree_records
    )
    predictions, records, groups, competence = _materialise_validation(
        session=session,
        x_validation=x_validation_array,
        y_validation=y_validation_array,
        historical_records=historical,
    )
    if records != frozen.tree_records:
        raise DataValidationError("PAL validation tree records changed after refit.")
    if groups != frozen.validation_signature_groups:
        raise DataValidationError("PAL validation signature groups changed after refit.")
    if competence != frozen.competence:
        raise DataValidationError("PAL validation competence membership changed after refit.")
    prediction_matrix_hash = _base.array_sha256(predictions)
    if prediction_matrix_hash != frozen.validation_prediction_matrix_sha256:
        raise DataValidationError("PAL validation prediction matrix changed after refit.")
    return VerifiedPALRefit(
        freeze_sha256=frozen.freeze_sha256,
        selected_tree_ids=frozen.selected_tree_ids,
        validation_prediction_matrix_sha256=prediction_matrix_hash,
        fit_runtime_seconds=session.fit_runtime_seconds,
        count_runtime_seconds=session.count_runtime_seconds,
        validation_predictions=predictions,
        _session=session,
        _frozen=frozen,
    )


def _validate_verified_refit(verified: VerifiedPALRefit) -> None:
    if not isinstance(verified, VerifiedPALRefit):
        raise TypeError(
            "verified must be a VerifiedPALRefit produced by "
            "refit_verify_pal_validation()."
        )
    _validate_frozen_state(verified._frozen)
    if verified.freeze_sha256 != verified._frozen.freeze_sha256:
        raise DataValidationError("The PAL validation freeze changed after verification.")
    if verified.selected_tree_ids != PAL_DISTRIBUTED_TREE_IDS:
        raise DataValidationError("Verified PAL tree IDs/order changed.")
    matrix = _base._as_binary_matrix(  # noqa: SLF001
        verified.validation_predictions,
        "verified_validation_predictions",
    )
    if matrix.shape != (PAL_EXTRACTED_TREE_COUNT, PAL_EXPECTED_VALIDATION_ROWS):
        raise DataValidationError("Verified PAL validation prediction shape changed.")
    if _base.array_sha256(matrix) != verified.validation_prediction_matrix_sha256:
        raise DataValidationError("Verified PAL validation predictions were mutated.")
    for record, prediction in zip(
        verified._frozen.tree_records, matrix, strict=True
    ):
        if _base.prediction_sha256(prediction) != record.validation_prediction_sha256:
            raise DataValidationError(
                f"Verified PAL prediction row changed for tree {record.praxis_tree_index}."
            )


def predict_frozen_pal_test(
    *,
    verified: VerifiedPALRefit,
    guard: PALTestAccessGuard,
    x_test: Any,
) -> PALPredictionMatrices:
    """Predict the exact frozen PAL subset only after validation re-verification."""

    # The capability and guard are checked before even converting/inspecting
    # x_test.  This ordering is exercised by a sentinel-array unit test.
    _validate_verified_refit(verified)
    if not isinstance(guard, PALTestAccessGuard):
        raise TypeError("guard must be a PALTestAccessGuard.")
    if guard.validation_freeze_sha256 != verified.freeze_sha256:
        raise DataValidationError("PAL test guard names a different validation freeze.")
    if (
        guard.historical_artifact_sha256
        != verified._frozen.historical_artifact_sha256
    ):
        raise DataValidationError("PAL test guard names a different historical artifact.")
    if guard.fixed_tree_ids != verified.selected_tree_ids:
        raise DataValidationError("PAL test guard tree IDs/order differ from the refit.")

    x_test_array = _base._as_binary_matrix(  # noqa: SLF001
        x_test,
        "x_test",
        n_features=PAL_EXPECTED_BINARY_FEATURES,
    )
    if x_test_array.shape != (PAL_EXPECTED_TEST_ROWS, PAL_EXPECTED_BINARY_FEATURES):
        raise DataValidationError(
            f"PAL binary test shape changed: got {x_test_array.shape}."
        )
    test_input_hash = _base.array_sha256(x_test_array)
    if test_input_hash != guard.expected_test_matrix_sha256:
        raise DataValidationError("PAL test matrix hash differs from the frozen protocol.")

    predictions = np.empty(
        (PAL_EXTRACTED_TREE_COUNT, PAL_EXPECTED_TEST_ROWS),
        dtype=np.uint8,
    )
    tree_records: list[PALTreePredictionRecord] = []
    for position, validation_record in enumerate(verified._frozen.tree_records):
        tree_id = validation_record.praxis_tree_index
        prediction = _base._validated_prediction(  # noqa: SLF001
            verified._session._model.get_predictions(  # noqa: SLF001
                tree_id, x_test_array
            ),
            PAL_EXPECTED_TEST_ROWS,
            f"PAL PRAXIS tree {tree_id} test prediction",
        )
        predictions[position] = prediction
        tree_records.append(
            PALTreePredictionRecord(
                sample_position=position,
                praxis_tree_index=tree_id,
                validation_prediction_sha256=(
                    validation_record.validation_prediction_sha256
                ),
                test_prediction_sha256=_base.prediction_sha256(prediction),
            )
        )
    metadata_without_hash = {
        "series_id": PAL_SERIES_ID,
        "praxis_version": verified._session.praxis_version,
        "spec": verified._session.spec,
        "counts": verified._session.counts,
        "guard_sha256": guard.guard_sha256,
        "validation_freeze_sha256": verified.freeze_sha256,
        "selected_tree_ids": verified.selected_tree_ids,
        "validation_input_array_sha256": verified._frozen.validation_matrix_sha256,
        "test_input_array_sha256": test_input_hash,
        "validation_prediction_matrix_sha256": (
            verified.validation_prediction_matrix_sha256
        ),
        "test_prediction_matrix_sha256": _base.array_sha256(predictions),
        "tree_records": tuple(tree_records),
    }
    metadata = PALTestPredictionMetadata(
        **metadata_without_hash,
        metadata_sha256=_sha256_json(metadata_without_hash),
    )
    validation_copy = np.array(
        verified.validation_predictions,
        dtype=np.uint8,
        copy=True,
        order="C",
    )
    test_copy = np.array(predictions, dtype=np.uint8, copy=True, order="C")
    validation_copy.setflags(write=False)
    test_copy.setflags(write=False)
    return PALPredictionMatrices(
        metadata=metadata,
        validation_predictions=validation_copy,
        test_predictions=test_copy,
    )


__all__ = [
    "PAL_DISTRIBUTED_TREE_IDS",
    "PAL_EXPECTED_BINARY_FEATURES",
    "PAL_EXPECTED_ELIGIBLE_TREES",
    "PAL_EXPECTED_TEST_ROWS",
    "PAL_EXPECTED_TRAIN_ROWS",
    "PAL_EXPECTED_VALIDATION_ROWS",
    "PAL_EXTRACTED_TREE_COUNT",
    "PAL_FREEZE_SCHEMA",
    "PAL_PROTOCOL_SCHEMA",
    "PAL_SERIES_ID",
    "PAL_SPEC",
    "FrozenPALValidationState",
    "PALHistoricalValidationRecord",
    "PALPredictionMatrices",
    "PALTestAccessGuard",
    "PALTestPredictionMetadata",
    "PALTreePredictionRecord",
    "PALTreeValidationRecord",
    "VerifiedPALRefit",
    "distributed_pal_tree_indices",
    "freeze_pal_validation_state",
    "frozen_pal_validation_state_from_dict",
    "historical_validation_records_from_rows",
    "predict_frozen_pal_test",
    "refit_verify_pal_validation",
]
