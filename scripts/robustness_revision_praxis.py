"""Guarded PRAXIS refits for the robustness revision.

This module is deliberately an in-memory orchestration layer.  It has no CLI,
performs no file I/O, and never accepts test labels.  The intended call order
is:

1. Create a :class:`ProtocolFreezeGuard` from hashes already recorded in the
   frozen robustness protocol.
2. Call :func:`refit_verify_fixed_mhd_validation`.  This refits the pinned
   PRAXIS configuration and verifies the complete fixed MHD tree set against
   every frozen objective and validation-prediction record.
3. Only after step 2 returns a :class:`VerifiedMHDRefit`, call
   :func:`predict_fixed_mhd_test`.  Test predictions cannot be requested from
   the first-stage API.

The returned metadata contains deterministic validation-only, test-only, and
combined validation+test prediction-signature groupings.  Equality groups are
formed from exact prediction bytes; SHA-256 values describe those exact bytes
but are never used as the grouping key.

``tree-praxis==0.0.30`` does not expose a seed in ``PRAXIS.fit`` and its native
fit implementation contains no random-number generator.  Seeds 7, 42, and 101
therefore cannot alter the represented tree set or fit feasibility.  The
repository's legacy seed affects only an optional capped extraction policy,
not PRAXIS representation.  The fixed MHD sets used here are complete and this
module performs no sampling.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from co2_rashomon.errors import DataValidationError

try:
    from scripts import predictive_revision_praxis as _base
except ModuleNotFoundError as error:  # Support direct imports from scripts/.
    if error.name not in {"scripts", "scripts.predictive_revision_praxis"}:
        raise
    import predictive_revision_praxis as _base  # type: ignore[no-redef]


ROBUSTNESS_PROTOCOL_SCHEMA = "robustness-revision-v1"
FIXED_MHD_SERIES = ("mhd_15m", "mhd_24m")
FIXED_PRAXIS_DEPTH = 3
FIXED_PRAXIS_LAMBDA = 0.01
FIXED_PRAXIS_EPSILON = 0.03
OPTIONAL_SEED_VALUES = (7, 42, 101)


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _require_sha256(value: str, name: str) -> None:
    if not _is_sha256(value):
        raise DataValidationError(f"{name} must be a lowercase 64-character SHA-256 value.")


def _close(left: float, right: float) -> bool:
    return bool(np.isclose(left, right, rtol=0.0, atol=1e-12))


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
    return value


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(
        _normalise(value),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def frozen_validation_state_sha256(frozen: _base.FrozenPraxisSelection) -> str:
    """Return a canonical digest of the complete validation-only PRAXIS freeze."""

    return _sha256_json(frozen)


@dataclass(frozen=True)
class PraxisSeedSemantics:
    """Audited seed behavior for the pinned PRAXIS and repository paths."""

    praxis_distribution: str = _base.PINNED_PRAXIS_DISTRIBUTION
    praxis_version: str = _base.PINNED_PRAXIS_VERSION
    audited_seeds: tuple[int, ...] = OPTIONAL_SEED_VALUES
    fit_exposes_seed: bool = False
    native_fit_uses_rng: bool = False
    global_python_numpy_seed_affects_native_fit: bool = False
    rid_bootstrap_has_separate_seed: bool = True
    legacy_capped_extractor_can_use_seed: bool = True
    formal_distributed_or_complete_extraction_uses_seed: bool = False
    fixed_mhd_refit_performs_sampling: bool = False
    representation_seed_sensitivity_applicable: bool = False
    feasibility_can_change_with_audited_seed: bool = False
    decision: str = "not_run_seed_does_not_affect_praxis_representation"


PRAXIS_SEED_SEMANTICS = PraxisSeedSemantics()


@dataclass(frozen=True)
class ProtocolFreezeGuard:
    """Cryptographically bind a permitted test materialisation to its freeze.

    The caller is responsible for persisting and hashing the protocol and
    source freeze before constructing this value.  ``membership_freeze_sha256``
    binds the separately persisted validation-only competence freeze into the
    authorization digest.  ``expected_test_array_sha256`` uses
    :func:`predictive_revision_praxis.array_sha256`, not a file-byte hash.
    """

    series_id: str
    protocol_schema: str
    protocol_sha256: str
    frozen_artifact_sha256: str
    membership_freeze_sha256: str
    frozen_validation_state_sha256: str
    expected_test_array_sha256: str
    fixed_tree_ids: tuple[int, ...]
    protocol_frozen_before_test: bool
    fixed_membership_before_test: bool
    test_calculation_authorized: bool

    def __post_init__(self) -> None:
        if self.series_id not in FIXED_MHD_SERIES:
            raise DataValidationError(
                f"Robustness PRAXIS refits are limited to {FIXED_MHD_SERIES}; "
                f"got {self.series_id!r}."
            )
        if self.protocol_schema != ROBUSTNESS_PROTOCOL_SCHEMA:
            raise DataValidationError(
                f"Expected protocol schema {ROBUSTNESS_PROTOCOL_SCHEMA!r}; "
                f"got {self.protocol_schema!r}."
            )
        for name in (
            "protocol_sha256",
            "frozen_artifact_sha256",
            "membership_freeze_sha256",
            "frozen_validation_state_sha256",
            "expected_test_array_sha256",
        ):
            _require_sha256(str(getattr(self, name)), name)
        if not self.fixed_tree_ids:
            raise DataValidationError("The protocol guard must freeze at least one tree ID.")
        if self.fixed_tree_ids != tuple(sorted(set(self.fixed_tree_ids))):
            raise DataValidationError("Frozen tree IDs must be unique and strictly increasing.")
        if not self.protocol_frozen_before_test:
            raise DataValidationError("The protocol must be frozen before test calculations.")
        if not self.fixed_membership_before_test:
            raise DataValidationError("Tree membership must be frozen before test calculations.")
        if not self.test_calculation_authorized:
            raise DataValidationError("The protocol has not authorized test calculation.")

    @property
    def guard_sha256(self) -> str:
        return _sha256_json(self)


@dataclass(frozen=True)
class TreeObjectiveMetadata:
    tree_id: int
    objective: int
    normalized_objective: float
    validation_prediction_sha256: str
    test_prediction_sha256: str | None = None


@dataclass(frozen=True)
class ExactSignatureGroup:
    """One equality group formed from exact bytes, never from a digest."""

    signature_basis: str
    signature_sha256: str
    signature_length: int
    representative_tree_id: int
    member_tree_ids: tuple[int, ...]


@dataclass(frozen=True)
class ExactGroupingMetadata:
    signature_basis: str
    tree_count: int
    unique_function_count: int
    largest_equivalence_group_size: int
    groups: tuple[ExactSignatureGroup, ...]
    grouping_sha256: str


@dataclass(frozen=True)
class VerifiedMHDRefit:
    """A live refit whose complete frozen validation state has been verified."""

    series_id: str
    praxis_version: str
    spec: _base.PraxisSpec
    counts: _base.PraxisCountSummary
    guard_sha256: str
    frozen_validation_state_sha256: str
    fixed_tree_ids: tuple[int, ...]
    objective_metadata: tuple[TreeObjectiveMetadata, ...]
    validation_input_array_sha256: str
    validation_prediction_matrix_sha256: str
    validation_grouping: ExactGroupingMetadata
    fit_runtime_seconds: float
    count_runtime_seconds: float
    validation_predictions: np.ndarray = field(repr=False, compare=False)
    _session: _base.PraxisSelectionSession = field(repr=False, compare=False)
    _guard: ProtocolFreezeGuard = field(repr=False, compare=False)
    _frozen: _base.FrozenPraxisSelection = field(repr=False, compare=False)


@dataclass(frozen=True)
class FixedMHDPredictionMetadata:
    series_id: str
    praxis_version: str
    spec: _base.PraxisSpec
    counts: _base.PraxisCountSummary
    guard_sha256: str
    frozen_validation_state_sha256: str
    fixed_tree_ids: tuple[int, ...]
    objective_metadata: tuple[TreeObjectiveMetadata, ...]
    validation_input_array_sha256: str
    test_input_array_sha256: str
    validation_prediction_matrix_sha256: str
    test_prediction_matrix_sha256: str
    validation_grouping: ExactGroupingMetadata
    test_grouping: ExactGroupingMetadata
    combined_grouping: ExactGroupingMetadata
    representation_seed_sensitivity_applicable: bool
    nominal_seed: int | None
    metadata_sha256: str


@dataclass(frozen=True)
class FixedMHDPredictionMatrices:
    """Full fixed-set matrices returned without labels or output-side effects."""

    metadata: FixedMHDPredictionMetadata
    validation_predictions: np.ndarray = field(repr=False, compare=False)
    test_predictions: np.ndarray = field(repr=False, compare=False)


def _validate_fixed_mhd_freeze(
    frozen: _base.FrozenPraxisSelection,
    guard: ProtocolFreezeGuard,
) -> None:
    if frozen.series_id != guard.series_id:
        raise DataValidationError(
            f"Guard series {guard.series_id!r} does not match freeze {frozen.series_id!r}."
        )
    if frozen.praxis_version != _base.PINNED_PRAXIS_VERSION:
        raise DataValidationError(
            f"Frozen PRAXIS version {frozen.praxis_version!r} is not the pinned "
            f"{_base.PINNED_PRAXIS_VERSION!r}."
        )
    spec = frozen.spec
    if (
        spec.depth != FIXED_PRAXIS_DEPTH
        or not _close(spec.lambda_reg, FIXED_PRAXIS_LAMBDA)
        or not _close(spec.epsilon, FIXED_PRAXIS_EPSILON)
        or spec.lookahead_k != 1
        or spec.key_mode != "hash"
    ):
        raise DataValidationError(
            "The robustness refit must use the original fixed depth=3, lambda=0.01, "
            "epsilon=0.03, lookahead_k=1, key_mode='hash' configuration."
        )
    if guard.fixed_tree_ids != frozen.original_tree_ids:
        raise DataValidationError("Protocol tree IDs differ from the frozen validation tree IDs.")
    expected_ids = tuple(range(frozen.counts.eligible_tree_count))
    if frozen.original_tree_ids != expected_ids:
        raise DataValidationError(
            "Fixed MHD robustness analysis requires the complete eligible index range."
        )
    record_ids = tuple(record.tree_id for record in frozen.tree_records)
    if record_ids != frozen.original_tree_ids:
        raise DataValidationError("Frozen validation records do not align with fixed tree IDs.")
    observed_digest = frozen_validation_state_sha256(frozen)
    if observed_digest != guard.frozen_validation_state_sha256:
        raise DataValidationError(
            "The frozen validation state digest does not match the protocol guard."
        )


def _signature_payload(
    basis: str,
    validation_prediction: np.ndarray,
    test_prediction: np.ndarray | None,
) -> tuple[bytes, ...]:
    validation_bytes = np.ascontiguousarray(validation_prediction, dtype=np.uint8).tobytes()
    if basis == "validation_only":
        return (validation_bytes,)
    if test_prediction is None:
        raise DataValidationError(f"{basis} grouping requires test predictions.")
    test_bytes = np.ascontiguousarray(test_prediction, dtype=np.uint8).tobytes()
    if basis == "test_only":
        return (test_bytes,)
    if basis == "combined_validation_test":
        return (validation_bytes, test_bytes)
    raise DataValidationError(f"Unknown prediction-signature basis {basis!r}.")


def _signature_hash(parts: tuple[bytes, ...]) -> str:
    # This preserves the repository's raw-prediction convention.  Grouping is
    # still performed on the tuple of exact byte strings, not on this digest.
    return hashlib.sha256(b"".join(parts)).hexdigest()


def _exact_grouping(
    *,
    basis: str,
    tree_ids: Sequence[int],
    validation_predictions: np.ndarray,
    test_predictions: np.ndarray | None = None,
) -> ExactGroupingMetadata:
    validation = np.asarray(validation_predictions, dtype=np.uint8)
    if validation.ndim != 2 or validation.shape[0] != len(tree_ids):
        raise DataValidationError("Validation prediction rows do not align with tree IDs.")
    test: np.ndarray | None = None
    if test_predictions is not None:
        test = np.asarray(test_predictions, dtype=np.uint8)
        if test.ndim != 2 or test.shape[0] != len(tree_ids):
            raise DataValidationError("Test prediction rows do not align with tree IDs.")

    exact: OrderedDict[tuple[bytes, ...], list[int]] = OrderedDict()
    for position, tree_id in enumerate(tree_ids):
        key = _signature_payload(
            basis,
            validation[position],
            None if test is None else test[position],
        )
        exact.setdefault(key, []).append(int(tree_id))

    groups = tuple(
        ExactSignatureGroup(
            signature_basis=basis,
            signature_sha256=_signature_hash(signature),
            signature_length=sum(len(part) for part in signature),
            representative_tree_id=members[0],
            member_tree_ids=tuple(members),
        )
        for signature, members in exact.items()
    )
    grouping_payload = tuple(
        (
            group.signature_basis,
            group.signature_sha256,
            group.signature_length,
            group.representative_tree_id,
            group.member_tree_ids,
        )
        for group in groups
    )
    return ExactGroupingMetadata(
        signature_basis=basis,
        tree_count=len(tree_ids),
        unique_function_count=len(groups),
        largest_equivalence_group_size=max(len(group.member_tree_ids) for group in groups),
        groups=groups,
        grouping_sha256=_sha256_json(grouping_payload),
    )


def _group_membership(
    grouping: ExactGroupingMetadata,
) -> tuple[tuple[str, int, tuple[int, ...]], ...]:
    return tuple(
        (
            group.signature_sha256,
            group.representative_tree_id,
            group.member_tree_ids,
        )
        for group in grouping.groups
    )


def _validation_vote(
    grouping: ExactGroupingMetadata,
    tree_ids: Sequence[int],
    validation_predictions: np.ndarray,
) -> np.ndarray:
    positions = {int(tree_id): position for position, tree_id in enumerate(tree_ids)}
    rows = [positions[group.representative_tree_id] for group in grouping.groups]
    selected = np.asarray(validation_predictions, dtype=np.uint8)[rows]
    return np.ascontiguousarray((selected.mean(axis=0) >= 0.5).astype(np.uint8))


def _validated_test_prediction(
    session: _base.PraxisSelectionSession,
    tree_id: int,
    x_test: np.ndarray,
) -> np.ndarray:
    return _base._validated_prediction(  # noqa: SLF001 - sibling staged API.
        session._model.get_predictions(tree_id, x_test),  # noqa: SLF001
        len(x_test),
        f"PRAXIS fixed tree {tree_id} test prediction",
    )


def _validate_verified_refit(verified: VerifiedMHDRefit) -> None:
    if verified.guard_sha256 != verified._guard.guard_sha256:
        raise DataValidationError("The live protocol/freeze guard changed after verification.")
    if (
        frozen_validation_state_sha256(verified._frozen)
        != verified.frozen_validation_state_sha256
    ):
        raise DataValidationError("The frozen validation state changed after verification.")
    if (
        _base.array_sha256(verified.validation_predictions)
        != verified.validation_prediction_matrix_sha256
    ):
        raise DataValidationError("The verified validation prediction matrix was mutated.")
    grouping = _exact_grouping(
        basis="validation_only",
        tree_ids=verified.fixed_tree_ids,
        validation_predictions=verified.validation_predictions,
    )
    if grouping != verified.validation_grouping:
        raise DataValidationError("Validation signature groups changed after verification.")


def refit_verify_fixed_mhd_validation(
    *,
    frozen: _base.FrozenPraxisSelection,
    guard: ProtocolFreezeGuard,
    x_train: Any,
    y_train: Any,
    x_validation: Any,
    y_validation: Any,
    max_fixed_trees: int,
) -> VerifiedMHDRefit:
    """Refit and fully verify a fixed MHD set without accepting test input."""

    _validate_fixed_mhd_freeze(frozen, guard)
    if max_fixed_trees < 1 or len(frozen.original_tree_ids) > max_fixed_trees:
        raise DataValidationError(
            f"Fixed tree count {len(frozen.original_tree_ids)} exceeds the declared "
            f"materialisation cap {max_fixed_trees}."
        )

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
    observed_inputs = {
        "training_matrix": _base.array_sha256(x_train_array),
        "training_labels": _base.array_sha256(y_train_array),
        "validation_matrix": _base.array_sha256(x_validation_array),
        "validation_labels": _base.array_sha256(y_validation_array),
    }
    expected_inputs = {
        "training_matrix": frozen.training_matrix_sha256,
        "training_labels": frozen.training_labels_sha256,
        "validation_matrix": frozen.validation_matrix_sha256,
        "validation_labels": frozen.validation_labels_sha256,
    }
    changed = [name for name in expected_inputs if observed_inputs[name] != expected_inputs[name]]
    if changed:
        raise DataValidationError(f"Frozen MHD input hashes changed for: {changed}.")

    session = _base.PraxisSelectionSession.fit(x_train_array, y_train_array, frozen.spec)
    if session.praxis_version != frozen.praxis_version:
        raise DataValidationError("PRAXIS version changed between freeze and robustness refit.")
    if session.counts != frozen.counts:
        raise DataValidationError("PRAXIS represented/eligible counts changed after refit.")

    records = {record.tree_id: record for record in frozen.tree_records}
    validation_predictions = np.empty(
        (len(frozen.original_tree_ids), len(x_validation_array)), dtype=np.uint8
    )
    objective_metadata: list[TreeObjectiveMetadata] = []
    for position, tree_id in enumerate(frozen.original_tree_ids):
        objective, normalized = session._model.get_tree_objective(tree_id)  # noqa: SLF001
        expected = records[tree_id]
        if int(objective) != expected.objective or not _close(
            float(normalized), expected.normalized_objective
        ):
            raise DataValidationError(f"Frozen objective changed for tree {tree_id}.")
        prediction = session._validation_prediction(tree_id, x_validation_array)  # noqa: SLF001
        prediction_hash = _base.prediction_sha256(prediction)
        if prediction_hash != expected.validation_prediction_sha256:
            raise DataValidationError(
                f"Frozen validation prediction changed for tree {tree_id}."
            )
        metrics = _base._metrics_from_prediction(  # noqa: SLF001
            y_validation_array, prediction
        )
        if metrics != expected.metrics:
            raise DataValidationError(f"Frozen validation metrics changed for tree {tree_id}.")
        validation_predictions[position] = prediction
        objective_metadata.append(
            TreeObjectiveMetadata(
                tree_id=tree_id,
                objective=int(objective),
                normalized_objective=float(normalized),
                validation_prediction_sha256=prediction_hash,
            )
        )

    grouping = _exact_grouping(
        basis="validation_only",
        tree_ids=frozen.original_tree_ids,
        validation_predictions=validation_predictions,
    )
    expected_grouping = tuple(
        (
            group.signature_sha256,
            group.representative_tree_id,
            group.member_tree_ids,
        )
        for group in frozen.full_validation_signature_groups
    )
    if _group_membership(grouping) != expected_grouping:
        raise DataValidationError("Frozen full validation signature groups changed after refit.")
    validation_vote = _validation_vote(
        grouping, frozen.original_tree_ids, validation_predictions
    )
    if _base.prediction_sha256(validation_vote) != frozen.full_validation_signature_vote_sha256:
        raise DataValidationError("Frozen full validation signature vote changed after refit.")
    if (
        _base._metrics_from_prediction(y_validation_array, validation_vote)  # noqa: SLF001
        != frozen.full_validation_signature_vote_metrics
    ):
        raise DataValidationError("Frozen validation signature-vote metrics changed after refit.")

    return VerifiedMHDRefit(
        series_id=frozen.series_id,
        praxis_version=session.praxis_version,
        spec=frozen.spec,
        counts=session.counts,
        guard_sha256=guard.guard_sha256,
        frozen_validation_state_sha256=guard.frozen_validation_state_sha256,
        fixed_tree_ids=frozen.original_tree_ids,
        objective_metadata=tuple(objective_metadata),
        validation_input_array_sha256=_base.array_sha256(x_validation_array),
        validation_prediction_matrix_sha256=_base.array_sha256(validation_predictions),
        validation_grouping=grouping,
        fit_runtime_seconds=session.fit_runtime_seconds,
        count_runtime_seconds=session.count_runtime_seconds,
        validation_predictions=validation_predictions,
        _session=session,
        _guard=guard,
        _frozen=frozen,
    )


def predict_fixed_mhd_test(
    *,
    verified: VerifiedMHDRefit,
    x_test: Any,
) -> FixedMHDPredictionMatrices:
    """Predict the fixed IDs only after validation and protocol verification."""

    _validate_verified_refit(verified)
    guard = verified._guard

    # Test input is first inspected here, after the protocol/freeze and complete
    # frozen validation state have passed.  No test label is accepted anywhere.
    x_test_array = _base._as_binary_matrix(  # noqa: SLF001
        x_test,
        "x_test",
        n_features=verified._session.x_train.shape[1],
    )
    test_input_hash = _base.array_sha256(x_test_array)
    if test_input_hash != guard.expected_test_array_sha256:
        raise DataValidationError("Test matrix hash differs from the frozen protocol guard.")

    test_predictions = np.empty(
        (len(verified.fixed_tree_ids), len(x_test_array)), dtype=np.uint8
    )
    objective_metadata: list[TreeObjectiveMetadata] = []
    for position, (tree_id, objective) in enumerate(
        zip(verified.fixed_tree_ids, verified.objective_metadata, strict=True)
    ):
        prediction = _validated_test_prediction(verified._session, tree_id, x_test_array)
        prediction_hash = _base.prediction_sha256(prediction)
        test_predictions[position] = prediction
        objective_metadata.append(
            TreeObjectiveMetadata(
                tree_id=objective.tree_id,
                objective=objective.objective,
                normalized_objective=objective.normalized_objective,
                validation_prediction_sha256=objective.validation_prediction_sha256,
                test_prediction_sha256=prediction_hash,
            )
        )

    test_grouping = _exact_grouping(
        basis="test_only",
        tree_ids=verified.fixed_tree_ids,
        validation_predictions=verified.validation_predictions,
        test_predictions=test_predictions,
    )
    combined_grouping = _exact_grouping(
        basis="combined_validation_test",
        tree_ids=verified.fixed_tree_ids,
        validation_predictions=verified.validation_predictions,
        test_predictions=test_predictions,
    )
    metadata_without_hash = {
        "series_id": verified.series_id,
        "praxis_version": verified.praxis_version,
        "spec": verified.spec,
        "counts": verified.counts,
        "guard_sha256": verified.guard_sha256,
        "frozen_validation_state_sha256": verified.frozen_validation_state_sha256,
        "fixed_tree_ids": verified.fixed_tree_ids,
        "objective_metadata": tuple(objective_metadata),
        "validation_input_array_sha256": verified.validation_input_array_sha256,
        "test_input_array_sha256": test_input_hash,
        "validation_prediction_matrix_sha256": verified.validation_prediction_matrix_sha256,
        "test_prediction_matrix_sha256": _base.array_sha256(test_predictions),
        "validation_grouping": verified.validation_grouping,
        "test_grouping": test_grouping,
        "combined_grouping": combined_grouping,
        "representation_seed_sensitivity_applicable": False,
        "nominal_seed": None,
    }
    metadata = FixedMHDPredictionMetadata(
        **metadata_without_hash,
        metadata_sha256=_sha256_json(metadata_without_hash),
    )
    return FixedMHDPredictionMatrices(
        metadata=metadata,
        validation_predictions=verified.validation_predictions.copy(),
        test_predictions=test_predictions,
    )


def refit_verify_and_predict_fixed_mhd(
    *,
    frozen: _base.FrozenPraxisSelection,
    guard: ProtocolFreezeGuard,
    x_train: Any,
    y_train: Any,
    x_validation: Any,
    y_validation: Any,
    x_test: Any,
    max_fixed_trees: int,
) -> FixedMHDPredictionMatrices:
    """Convenience wrapper preserving the same validation-before-test order."""

    verified = refit_verify_fixed_mhd_validation(
        frozen=frozen,
        guard=guard,
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        max_fixed_trees=max_fixed_trees,
    )
    return predict_fixed_mhd_test(verified=verified, x_test=x_test)


__all__ = [
    "FIXED_MHD_SERIES",
    "FIXED_PRAXIS_DEPTH",
    "FIXED_PRAXIS_EPSILON",
    "FIXED_PRAXIS_LAMBDA",
    "OPTIONAL_SEED_VALUES",
    "PRAXIS_SEED_SEMANTICS",
    "ROBUSTNESS_PROTOCOL_SCHEMA",
    "ExactGroupingMetadata",
    "ExactSignatureGroup",
    "FixedMHDPredictionMatrices",
    "FixedMHDPredictionMetadata",
    "PraxisSeedSemantics",
    "ProtocolFreezeGuard",
    "TreeObjectiveMetadata",
    "VerifiedMHDRefit",
    "frozen_validation_state_sha256",
    "predict_fixed_mhd_test",
    "refit_verify_and_predict_fixed_mhd",
    "refit_verify_fixed_mhd_validation",
]
