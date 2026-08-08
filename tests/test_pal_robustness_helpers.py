from __future__ import annotations

import copy
import hashlib
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from co2_rashomon.errors import DataValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import pal_robustness_praxis as pal  # noqa: E402
import pal_robustness_models as pal_models  # noqa: E402


class _ForbiddenTestValue:
    def __str__(self) -> str:
        raise AssertionError("A validation-only parser inspected a test-derived value.")


class _ForbiddenTestArray:
    converted = False

    def __array__(self, *_args: object, **_kwargs: object) -> np.ndarray:
        self.converted = True
        raise AssertionError("The test matrix was inspected before verification.")


def _historical_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    final_position = pal.PAL_EXTRACTED_TREE_COUNT - 1
    for position, tree_id in enumerate(pal.PAL_DISTRIBUTED_TREE_IDS):
        objective = (
            pal.PAL_EXPECTED_MINIMUM_OBJECTIVE
            if position == 0
            else pal.PAL_EXPECTED_ELIGIBLE_BOUND
            if position == final_position
            else 1_420
        )
        rows.append(
            {
                "sample_position": position,
                "praxis_tree_index": tree_id,
                "objective": float(objective),
                "normalized_objective": objective / pal.PAL_EXPECTED_TRAIN_ROWS,
                "within_formal_eligible_bound": True,
                "validation_prediction_hash": "a" * 64,
                "test_prediction_hash": _ForbiddenTestValue(),
                "extraction_scope": "extracted_subset",
            }
        )
    return rows


def _metrics(value: float) -> dict[str, float]:
    return {
        "accuracy": value,
        "balanced_accuracy": value,
        "f1": value,
        "mcc": 0.0,
    }


def _tuned_record(
    model: str, representation: str, validation_ba: float
) -> dict[str, object]:
    grid = pal_models.frozen_models.model_grid(model)
    cv_ba = 0.55 if representation == "continuous" else 0.50
    candidate_results = []
    for position, parameters in enumerate(grid):
        scores = [cv_ba] * pal_models.CV_SPLITS
        candidate_results.append(
            {
                "candidate_position": position,
                "hyperparameters": dict(parameters),
                "full_parameters": pal_models.frozen_models.full_model_parameters(
                    model, parameters
                ),
                "fold_balanced_accuracy": scores,
                "fold_binary_feature_counts": [None] * pal_models.CV_SPLITS,
                "cv_mean_balanced_accuracy": cv_ba,
                "cv_std_balanced_accuracy": 0.0,
                "cv_runtime_seconds": 0.0,
            }
        )
    threshold_results = [
        {"threshold": threshold, **_metrics(validation_ba)}
        for threshold in pal_models.THRESHOLD_GRID
    ]
    selected = grid[0]
    return {
        "series": pal_models.PAL_SERIES_ID,
        "model": model,
        "representation": representation,
        "selected_candidate_position": 0,
        "selected_hyperparameters": dict(selected),
        "selected_full_parameters": pal_models.frozen_models.full_model_parameters(
            model, selected
        ),
        "cv_fold_balanced_accuracy": [cv_ba] * pal_models.CV_SPLITS,
        "cv_mean_balanced_accuracy": cv_ba,
        "cv_std_balanced_accuracy": 0.0,
        "candidate_results": candidate_results,
        "selected_threshold": 0.5,
        "validation_default_metrics": _metrics(validation_ba),
        "validation_metrics": _metrics(validation_ba),
        "threshold_candidate_results": threshold_results,
        "threshold_tied_best_count": len(pal_models.THRESHOLD_GRID),
        "validation_positive_probability_sha256": "a" * 64,
        "validation_prediction_sha256": "b" * 64,
        "feature_count": (
            pal_models.EXPECTED_CONTINUOUS_FEATURES
            if representation == "continuous"
            else pal_models.EXPECTED_BINARY_FEATURES
        ),
        "runtime_seconds": {},
        "selection_procedure": "frozen test fixture",
        "hyperparameter_selection_used_training_only": True,
        "threshold_selection_used_validation_only": True,
        "test_predictors_accessed": False,
        "test_labels_accessed": False,
    }


def _valid_stage_a_document(artifact_root: Path) -> dict[str, object]:
    continuous_columns = [f"continuous_{position}" for position in range(45)]
    binary_columns = [f"binary_{position}" for position in range(112)]
    candidates = [
        _tuned_record(model, representation, 0.60 if representation == "continuous" else 0.50)
        for representation in pal_models.REPRESENTATIONS
        for model in pal_models.TUNED_MODEL_NAMES
    ]
    selected = {
        model: copy.deepcopy(
            next(
                record
                for record in candidates
                if record["model"] == model
                and record["representation"] == "continuous"
            )
        )
        for model in pal_models.TUNED_MODEL_NAMES
    }
    fixed = {
        "majority_class": {
            "series": pal_models.PAL_SERIES_ID,
            "model": "majority_class",
            "representation": "none",
            "selected_hyperparameters": {"class": 1},
            "selected_full_parameters": {"class": 1},
            "selected_threshold": None,
            "validation_metrics": _metrics(0.5),
            "validation_prediction_sha256": "c" * 64,
            "selection_procedure": "fixed",
            "selection_status": "fixed_prespecified",
            "test_predictors_accessed": False,
            "test_labels_accessed": False,
        },
        "direction_persistence": {
            "series": pal_models.PAL_SERIES_ID,
            "model": "direction_persistence",
            "representation": "continuous",
            "selected_hyperparameters": {"rule": "co2_change_1 > 0"},
            "selected_full_parameters": {"rule": "co2_change_1 > 0"},
            "selected_threshold": 0.0,
            "validation_metrics": _metrics(0.5),
            "validation_prediction_sha256": "d" * 64,
            "selection_procedure": "fixed",
            "selection_status": "fixed_prespecified",
            "test_predictors_accessed": False,
            "test_labels_accessed": False,
        },
        "depth3_cart": {
            "series": pal_models.PAL_SERIES_ID,
            "model": "depth3_cart",
            "representation": "continuous",
            "selected_hyperparameters": {"max_depth": 3, "min_samples_leaf": 1},
            "selected_full_parameters": pal_models.frozen_models.full_model_parameters(
                "cart", {"max_depth": 3, "min_samples_leaf": 1}
            ),
            "selected_threshold": None,
            "validation_metrics": _metrics(0.5),
            "validation_prediction_sha256": "e" * 64,
            "selection_procedure": "fixed",
            "selection_status": "fixed_prespecified",
            "test_predictors_accessed": False,
            "test_labels_accessed": False,
        },
    }
    development = {
        "artifact_root": str(artifact_root.resolve()),
        "file_sha256": {
            relative: "f" * 64 for relative in pal_models.DEVELOPMENT_RELATIVE_PATHS
        },
        "continuous_columns": continuous_columns,
        "continuous_columns_sha256": pal_models._json_sha256(continuous_columns),
        "binary_columns": binary_columns,
        "binary_columns_sha256": pal_models._json_sha256(binary_columns),
        "train": {
            **pal_models.EXPECTED_SPLITS["train"],
            "date_sha256": "1" * 64,
            "label_sha256": "2" * 64,
            "continuous_matrix_sha256": "3" * 64,
            "binary_matrix_sha256": "4" * 64,
            "class_counts": pal_models.EXPECTED_CLASS_COUNTS["train"],
        },
        "validation": {
            **pal_models.EXPECTED_SPLITS["validation"],
            "date_sha256": "5" * 64,
            "label_sha256": "6" * 64,
            "continuous_matrix_sha256": "7" * 64,
            "binary_matrix_sha256": "8" * 64,
            "class_counts": pal_models.EXPECTED_CLASS_COUNTS["validation"],
        },
        "folds": [
            {
                "fold": number,
                "fit_n": 100 * number,
                "fit_start": "1998-09-06",
                "fit_end": "2000-01-01",
                "validation_n": 100,
                "validation_start": "2000-02-01",
                "validation_end": "2000-06-01",
                "calendar_gap_days": 31,
                "strictly_more_than_30_calendar_days": True,
            }
            for number in range(1, pal_models.CV_SPLITS + 1)
        ],
        "outer_binarization_manifest": {},
    }
    return {
        "schema_version": pal_models.SCHEMA_VERSION,
        "status": "frozen_pal_model_selection_pretest",
        "series": pal_models.PAL_SERIES_ID,
        "development": development,
        "locked_methodology": {
            "random_seed": pal_models.RANDOM_SEED,
            "cv_splits": pal_models.CV_SPLITS,
            "purge_days": pal_models.PURGE_DAYS,
            "representations": list(pal_models.REPRESENTATIONS),
            "binary_quantiles": list(pal_models.BINARY_QUANTILES),
            "tuned_models": list(pal_models.TUNED_MODEL_NAMES),
            "model_grids": {
                name: list(pal_models.frozen_models.model_grid(name))
                for name in pal_models.TUNED_MODEL_NAMES
            },
            "threshold_grid": list(pal_models.THRESHOLD_GRID),
            "fixed_models": list(pal_models.FIXED_MODEL_NAMES),
            "cart_rule": dict(pal_models.CART_RULE),
            "representation_tie_rule": pal_models.REPRESENTATION_TIE_RULE,
            "threshold_tie_rule": pal_models.THRESHOLD_TIE_RULE,
            "best_flexible_bootstrap_candidates": list(
                pal_models.BEST_FLEXIBLE_BOOTSTRAP_ORDER
            ),
            "best_flexible_tie_rule": pal_models.BEST_FLEXIBLE_TIE_RULE,
        },
        "tuned_candidate_records": candidates,
        "selected_tuned_models": selected,
        "fixed_validation_records": fixed,
        "best_validation_selected_flexible_for_bootstrap": "random_forest",
        "selection_used_training_and_validation_only": True,
        "test_predictors_accessed": False,
        "test_labels_accessed": False,
    }


def _write_test_predictors(root: Path) -> tuple[list[str], list[str]]:
    data_root = root / "data"
    data_root.mkdir(parents=True)
    date_values = np.linspace(
        pd.Timestamp("2023-01-21").value,
        pd.Timestamp("2026-04-07").value,
        num=pal_models.EXPECTED_SPLITS["test"]["n"],
        dtype=np.int64,
    )
    dates = pd.to_datetime(date_values)
    continuous_columns = [f"continuous_{position}" for position in range(45)]
    binary_columns = [f"binary_{position}" for position in range(112)]
    continuous = pd.DataFrame(
        np.arange(len(dates) * len(continuous_columns), dtype=float).reshape(
            len(dates), len(continuous_columns)
        ),
        columns=continuous_columns,
    )
    continuous.insert(0, "timestamp", dates)
    continuous["target"] = np.arange(len(dates)) % 2
    binary = pd.DataFrame(
        (
            np.arange(len(dates) * len(binary_columns), dtype=np.uint8).reshape(
                len(dates), len(binary_columns)
            )
            % 2
        ),
        columns=binary_columns,
    )
    binary.insert(0, "timestamp", dates)
    binary["target"] = np.arange(len(dates)) % 2
    continuous.to_csv(data_root / "features_test.csv", index=False)
    binary.to_csv(data_root / "binary_test.csv", index=False)
    return continuous_columns, binary_columns


def _model_guard(
    identity: pal_models.PalTestPredictorIdentity,
    stage_a_sha256: str,
) -> pal_models.PalModelTestAccessGuard:
    return pal_models.PalModelTestAccessGuard(
        protocol_schema=pal_models.PAL_PROTOCOL_SCHEMA,
        protocol_sha256="9" * 64,
        stage_a_selection_sha256=stage_a_sha256,
        expected_test_file_sha256=identity.input_file_sha256,
        expected_continuous_matrix_sha256=identity.continuous_matrix_sha256,
        expected_binary_matrix_sha256=identity.binary_matrix_sha256,
        expected_test_date_sha256=identity.test_date_sha256,
        protocol_frozen_before_test=True,
        stage_a_frozen_before_test=True,
        test_calculation_authorized=True,
    )


def test_pal_distributed_indices_are_exact_and_frozen() -> None:
    indices = pal.distributed_pal_tree_indices()
    independently_recreated = tuple(
        int(value)
        for value in np.linspace(
            0,
            pal.PAL_EXPECTED_ELIGIBLE_TREES - 1,
            num=pal.PAL_EXTRACTED_TREE_COUNT,
            dtype=np.int64,
        )
    )
    assert indices == independently_recreated
    assert len(indices) == 10_000
    assert indices[:10] == (0, 1, 2, 4, 5, 6, 8, 9, 11, 12)
    assert indices[-10:] == (
        13_825,
        13_826,
        13_828,
        13_829,
        13_831,
        13_832,
        13_833,
        13_835,
        13_836,
        13_838,
    )
    digest = hashlib.sha256(np.asarray(indices, dtype=np.int64).tobytes()).hexdigest()
    assert digest == "7e8f818442e66d6ad9c7840c94f07940252642d5f3788c50099f9ef6af4e3238"


def test_historical_parser_uses_only_validation_safe_columns() -> None:
    rows = _historical_rows()
    records = pal.historical_validation_records_from_rows(rows)
    assert len(records) == pal.PAL_EXTRACTED_TREE_COUNT
    assert tuple(record.praxis_tree_index for record in records) == (
        pal.PAL_DISTRIBUTED_TREE_IDS
    )
    assert records[0].objective == pal.PAL_EXPECTED_MINIMUM_OBJECTIVE
    assert records[-1].objective == pal.PAL_EXPECTED_ELIGIBLE_BOUND
    assert not hasattr(records[0], "test_prediction_sha256")

    rows[123] = {**rows[123], "praxis_tree_index": 13_838}
    with pytest.raises(DataValidationError, match="distributed extraction"):
        pal.historical_validation_records_from_rows(rows)


def test_validation_stages_expose_no_test_inputs() -> None:
    for function in (
        pal.freeze_pal_validation_state,
        pal.refit_verify_pal_validation,
    ):
        signature = inspect.signature(function)
        assert all("test" not in name for name in signature.parameters)

    with pytest.raises(TypeError):
        pal.freeze_pal_validation_state(
            x_train=None,
            y_train=None,
            x_validation=None,
            y_validation=None,
            historical_records=(),
            historical_artifact_sha256="b" * 64,
            x_test=None,  # type: ignore[call-arg]
        )


def test_verified_tree_record_preserves_historical_one_ulp_representation() -> None:
    historical_normalized = 0.4442319949012109
    live_normalized = 1_394 / pal.PAL_EXPECTED_TRAIN_ROWS
    assert live_normalized != historical_normalized
    assert abs(live_normalized - historical_normalized) < 1e-12
    expected = pal.PALHistoricalValidationRecord(
        sample_position=0,
        praxis_tree_index=0,
        objective=1_394,
        normalized_objective=historical_normalized,
        validation_prediction_sha256="a" * 64,
    )
    validation_metrics = pal._metrics.binary_classification_metrics(  # noqa: SLF001
        np.array([0, 1], dtype=np.uint8),
        np.array([0, 1], dtype=np.uint8),
    )
    record = pal._verified_tree_validation_record(  # noqa: SLF001
        expected=expected,
        live_objective=1_394,
        live_normalized_objective=live_normalized,
        validation_prediction_sha256="a" * 64,
        validation_metrics=validation_metrics,
    )
    assert record.normalized_objective == historical_normalized
    reconstructed = pal.PALHistoricalValidationRecord(
        sample_position=record.sample_position,
        praxis_tree_index=record.praxis_tree_index,
        objective=record.objective,
        normalized_objective=record.normalized_objective,
        validation_prediction_sha256=record.validation_prediction_sha256,
    )
    assert pal._sha256_json((reconstructed,)) == pal._sha256_json(  # noqa: SLF001
        (expected,)
    )


def test_prediction_requires_verified_capability_before_test_conversion() -> None:
    test_array = _ForbiddenTestArray()
    with pytest.raises(TypeError, match="VerifiedPALRefit"):
        pal.predict_frozen_pal_test(
            verified=object(),  # type: ignore[arg-type]
            guard=object(),  # type: ignore[arg-type]
            x_test=test_array,
        )
    assert not test_array.converted


def test_stage_a_rejects_nonbinary_input_before_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    x_train = np.zeros(
        (pal.PAL_EXPECTED_TRAIN_ROWS, pal.PAL_EXPECTED_BINARY_FEATURES),
        dtype=np.uint8,
    )
    x_train[0, 0] = 2
    y_train = np.concatenate(
        (
            np.zeros(pal.PAL_EXPECTED_TRAIN_CLASS_COUNTS[0], dtype=np.uint8),
            np.ones(pal.PAL_EXPECTED_TRAIN_CLASS_COUNTS[1], dtype=np.uint8),
        )
    )
    x_validation = np.zeros(
        (pal.PAL_EXPECTED_VALIDATION_ROWS, pal.PAL_EXPECTED_BINARY_FEATURES),
        dtype=np.uint8,
    )
    y_validation = np.concatenate(
        (
            np.zeros(pal.PAL_EXPECTED_VALIDATION_CLASS_COUNTS[0], dtype=np.uint8),
            np.ones(pal.PAL_EXPECTED_VALIDATION_CLASS_COUNTS[1], dtype=np.uint8),
        )
    )

    def forbidden_fit(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("PRAXIS fit was reached after invalid binary input.")

    monkeypatch.setattr(pal, "_fit_exact_pal", forbidden_fit)
    with pytest.raises(DataValidationError, match="binary 0/1"):
        pal.freeze_pal_validation_state(
            x_train=x_train,
            y_train=y_train,
            x_validation=x_validation,
            y_validation=y_validation,
            historical_records=pal.historical_validation_records_from_rows(
                _historical_rows()
            ),
            historical_artifact_sha256="b" * 64,
        )


def test_model_stage_a_canonical_freeze_roundtrip_and_tamper_rejection(
    tmp_path: Path,
) -> None:
    document = _valid_stage_a_document(tmp_path)
    pal_models.validate_stage_a_document(document)
    destination = tmp_path / "pal_stage_a.json"
    digest = pal_models.freeze_stage_a_selection(document, destination)
    loaded = pal_models.load_frozen_stage_a_selection(
        destination, expected_sha256=digest
    )
    assert loaded == json.loads(destination.read_text(encoding="utf-8"))
    assert pal_models.stage_a_selection_sha256(loaded) == digest

    threshold_tamper = copy.deepcopy(document)
    threshold_tamper["tuned_candidate_records"][0]["selected_threshold"] = 0.49
    with pytest.raises(DataValidationError, match="selected threshold"):
        pal_models.validate_stage_a_document(threshold_tamper)

    parameter_tamper = copy.deepcopy(document)
    parameter_tamper["tuned_candidate_records"][0]["selected_full_parameters"] = {}
    with pytest.raises(DataValidationError, match="full parameters"):
        pal_models.validate_stage_a_document(parameter_tamper)

    hash_tamper = copy.deepcopy(document)
    hash_tamper["tuned_candidate_records"][0][
        "validation_prediction_sha256"
    ] = "not-a-hash"
    with pytest.raises(DataValidationError, match="SHA-256"):
        pal_models.validate_stage_a_document(hash_tamper)


def test_model_test_loader_requires_protocol_frozen_file_and_matrix_identity(
    tmp_path: Path,
) -> None:
    continuous_columns, binary_columns = _write_test_predictors(tmp_path)
    identity = pal_models.inspect_pal_test_predictor_identity(
        tmp_path,
        continuous_columns=continuous_columns,
        binary_columns=binary_columns,
    )
    record = identity.as_protocol_record()
    assert record["test_target_column_requested"] is False
    guard = _model_guard(identity, "a" * 64)
    predictors = pal_models.load_pal_test_predictors(
        tmp_path,
        continuous_columns=continuous_columns,
        binary_columns=binary_columns,
        guard=guard,
    )
    assert predictors.continuous.shape == (1_016, 45)
    assert predictors.binary.shape == (1_016, 112)
    assert "target" not in predictors.continuous
    assert "target" not in predictors.binary
    assert dict(predictors.input_file_sha256) == dict(identity.input_file_sha256)
    assert len(guard.guard_sha256) == 64
    json.dumps(guard.as_serializable_dict(), sort_keys=True, allow_nan=False)

    bad_guard = pal_models.PalModelTestAccessGuard(
        protocol_schema=pal_models.PAL_PROTOCOL_SCHEMA,
        protocol_sha256="9" * 64,
        stage_a_selection_sha256="a" * 64,
        expected_test_file_sha256={
            **dict(identity.input_file_sha256),
            "data/features_test.csv": "0" * 64,
        },
        expected_continuous_matrix_sha256=identity.continuous_matrix_sha256,
        expected_binary_matrix_sha256=identity.binary_matrix_sha256,
        expected_test_date_sha256=identity.test_date_sha256,
        protocol_frozen_before_test=True,
        stage_a_frozen_before_test=True,
        test_calculation_authorized=True,
    )
    with pytest.raises(DataValidationError, match="frozen protocol"):
        pal_models.load_pal_test_predictors(
            tmp_path,
            continuous_columns=continuous_columns,
            binary_columns=binary_columns,
            guard=bad_guard,
        )


def test_model_stage_b_rechecks_in_memory_test_hash_before_fit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    continuous_columns, binary_columns = _write_test_predictors(tmp_path)
    document = _valid_stage_a_document(tmp_path)
    selection_sha256 = pal_models.stage_a_selection_sha256(document)
    identity = pal_models.inspect_pal_test_predictor_identity(
        tmp_path,
        continuous_columns=continuous_columns,
        binary_columns=binary_columns,
    )
    guard = _model_guard(identity, selection_sha256)
    predictors = pal_models.load_pal_test_predictors(
        tmp_path,
        continuous_columns=continuous_columns,
        binary_columns=binary_columns,
        guard=guard,
    )
    predictors.continuous.iloc[0, 0] += 1.0

    monkeypatch.setattr(
        pal_models,
        "_verify_development_against_freeze",
        lambda *_args, **_kwargs: None,
    )

    def forbidden_estimator(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("An estimator fit was reached after test-input mutation.")

    monkeypatch.setattr(pal_models.frozen_models, "make_estimator", forbidden_estimator)
    with pytest.raises(DataValidationError, match="in-memory test predictors"):
        pal_models.refit_stage_b_predictions(
            SimpleNamespace(artifact_root=tmp_path),
            predictors,
            document,
            guard=guard,
        )
