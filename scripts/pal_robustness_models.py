"""Leakage-safe PAL model-adequacy helpers.

This module applies the already frozen MHD benchmark procedure to the restored
PAL 12 m split artifacts.  It deliberately separates the workflow into two
stages:

``run_stage_a_selection``
    Reads and uses training and validation artifacts only.  The three tuned
    sklearn families reuse the exact grids, four expanding calendar-purged
    folds, fold-local binary preprocessing, probability-threshold grid, and
    tie rules in :mod:`scripts.predictive_revision_models`.  The majority,
    direction-persistence, and original depth-3 CART benchmarks are fixed.

``refit_stage_b_predictions``
    Requires a validated frozen Stage-A document and its SHA-256, then creates
    test predictions without accepting or reading test labels.  Test labels
    have a separate loader and are accepted only by the metric-only scoring
    helper.

No function in this module writes scientific results or performs PRAXIS
extraction.  In particular, importing the module never fits a model or reads a
test artifact.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from co2_rashomon.errors import DataValidationError

try:
    from scripts import predictive_revision_models as frozen_models
except ModuleNotFoundError as error:  # Support direct execution from scripts/.
    if error.name != "scripts":
        raise
    import predictive_revision_models as frozen_models  # type: ignore[no-redef]


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT_ROOT = ROOT / "outputs" / "pallas" / "praxis_epsilon003"
PAL_SERIES_ID = "pal_12m"
SCHEMA_VERSION = "pal-model-adequacy-stage-a-v1"
PAL_PROTOCOL_SCHEMA = "robustness-revision-pal-v2"

# These are aliases to the completed MHD implementation, not copied variants.
RANDOM_SEED = frozen_models.RANDOM_SEED
CV_SPLITS = frozen_models.CV_SPLITS
PURGE_DAYS = frozen_models.PURGE_DAYS
BINARY_QUANTILES = frozen_models.BINARY_QUANTILES
THRESHOLD_GRID = frozen_models.THRESHOLD_GRID
REPRESENTATIONS = frozen_models.REPRESENTATIONS
EXPECTED_CONTINUOUS_FEATURES = frozen_models.EXPECTED_CONTINUOUS_FEATURES
EXPECTED_BINARY_FEATURES = frozen_models.EXPECTED_BINARY_FEATURES

TUNED_MODEL_NAMES = (
    "logistic_regression",
    "random_forest",
    "gradient_boosting",
)
FIXED_MODEL_NAMES = (
    "majority_class",
    "direction_persistence",
    "depth3_cart",
)
STAGE_B_MODEL_NAMES = (
    "majority_class",
    "direction_persistence",
    "logistic_regression",
    "depth3_cart",
    "random_forest",
    "gradient_boosting",
)
BEST_FLEXIBLE_BOOTSTRAP_ORDER = ("random_forest", "gradient_boosting")
REPRESENTATION_TIE_RULE = (
    "validation BA; training-CV mean BA; continuous before binary"
)
THRESHOLD_TIE_RULE = "maximum validation BA; closest to 0.50; lower threshold"
BEST_FLEXIBLE_TIE_RULE = "Random Forest before gradient boosting"
CART_RULE = {
    "representation": "continuous",
    "max_depth": 3,
    "min_samples_leaf": 1,
    "prediction_rule": "estimator.predict; no threshold search",
}

EXPECTED_SPLITS: dict[str, dict[str, Any]] = {
    "train": {
        "n": 3_138,
        "start": "1998-09-06",
        "end": "2018-05-07",
    },
    "validation": {
        "n": 1_020,
        "start": "2018-07-04",
        "end": "2022-12-21",
    },
    "test": {
        "n": 1_016,
        "start": "2023-01-21",
        "end": "2026-04-07",
    },
}

DEVELOPMENT_RELATIVE_PATHS = (
    "data/features_train.csv",
    "data/features_validation.csv",
    "data/binary_train.csv",
    "data/binary_validation.csv",
)
TEST_PREDICTOR_RELATIVE_PATHS = (
    "data/features_test.csv",
    "data/binary_test.csv",
)

EXPECTED_CLASS_COUNTS = {
    "train": {"0": 1_542, "1": 1_596},
    "validation": {"0": 510, "1": 510},
}

METRIC_NAMES = ("accuracy", "balanced_accuracy", "f1", "mcc")


def _require_sha256(value: Any, name: str) -> str:
    digest = str(value)
    if len(digest) != 64 or any(
        character not in "0123456789abcdef" for character in digest
    ):
        raise DataValidationError(
            f"{name} must be a lowercase 64-character SHA-256 value."
        )
    return digest


@dataclass(frozen=True)
class PalModelTestAccessGuard:
    """Bind PAL benchmark prediction to frozen protocol and exact test inputs."""

    protocol_schema: str
    protocol_sha256: str
    stage_a_selection_sha256: str
    expected_test_file_sha256: Mapping[str, str]
    expected_continuous_matrix_sha256: str
    expected_binary_matrix_sha256: str
    expected_test_date_sha256: str
    protocol_frozen_before_test: bool
    stage_a_frozen_before_test: bool
    test_calculation_authorized: bool

    def __post_init__(self) -> None:
        if self.protocol_schema != PAL_PROTOCOL_SCHEMA:
            raise DataValidationError(
                f"Expected PAL protocol schema {PAL_PROTOCOL_SCHEMA!r}; "
                f"got {self.protocol_schema!r}."
            )
        for name in (
            "protocol_sha256",
            "stage_a_selection_sha256",
            "expected_continuous_matrix_sha256",
            "expected_binary_matrix_sha256",
            "expected_test_date_sha256",
        ):
            _require_sha256(getattr(self, name), name)
        hashes = {
            str(relative): _require_sha256(digest, f"test file {relative}")
            for relative, digest in self.expected_test_file_sha256.items()
        }
        if set(hashes) != set(TEST_PREDICTOR_RELATIVE_PATHS):
            raise DataValidationError(
                "The PAL model test guard must freeze both exact test predictor files."
            )
        object.__setattr__(
            self,
            "expected_test_file_sha256",
            MappingProxyType(dict(sorted(hashes.items()))),
        )
        if not self.protocol_frozen_before_test:
            raise DataValidationError("The PAL protocol must be frozen before test access.")
        if not self.stage_a_frozen_before_test:
            raise DataValidationError(
                "PAL model selection must be frozen before test access."
            )
        if not self.test_calculation_authorized:
            raise DataValidationError(
                "The PAL protocol has not authorized model test calculation."
            )

    @property
    def guard_sha256(self) -> str:
        return _json_sha256(self.as_serializable_dict())

    def as_serializable_dict(self) -> dict[str, Any]:
        return {
            "protocol_schema": self.protocol_schema,
            "protocol_sha256": self.protocol_sha256,
            "stage_a_selection_sha256": self.stage_a_selection_sha256,
            "expected_test_file_sha256": dict(self.expected_test_file_sha256),
            "expected_continuous_matrix_sha256": (
                self.expected_continuous_matrix_sha256
            ),
            "expected_binary_matrix_sha256": self.expected_binary_matrix_sha256,
            "expected_test_date_sha256": self.expected_test_date_sha256,
            "protocol_frozen_before_test": self.protocol_frozen_before_test,
            "stage_a_frozen_before_test": self.stage_a_frozen_before_test,
            "test_calculation_authorized": self.test_calculation_authorized,
        }


@dataclass(frozen=True)
class PalTestPredictorIdentity:
    """Protocol-ready hashes obtained without requesting either test target."""

    artifact_root: Path
    input_file_sha256: Mapping[str, str]
    continuous_matrix_sha256: str
    binary_matrix_sha256: str
    test_date_sha256: str
    n_test: int
    test_start: str
    test_end: str

    def as_protocol_record(self) -> dict[str, Any]:
        return {
            "artifact_root": str(self.artifact_root),
            "input_file_sha256": dict(self.input_file_sha256),
            "continuous_matrix_sha256": self.continuous_matrix_sha256,
            "binary_matrix_sha256": self.binary_matrix_sha256,
            "test_date_sha256": self.test_date_sha256,
            "n_test": self.n_test,
            "test_start": self.test_start,
            "test_end": self.test_end,
            "test_target_column_requested": False,
        }


@dataclass(frozen=True)
class PalTestPredictors:
    """PAL test predictors loaded without materializing the target column."""

    artifact_root: Path
    continuous: pd.DataFrame
    binary: pd.DataFrame
    input_file_sha256: Mapping[str, str]
    continuous_matrix_sha256: str
    binary_matrix_sha256: str
    test_date_sha256: str

    @property
    def index(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.continuous.index, name="timestamp")


@dataclass(frozen=True)
class StageBModelPrediction:
    """One frozen model's predictions, created before test labels are read."""

    model: str
    representation: str
    parameters: Mapping[str, Any]
    full_parameters: Mapping[str, Any]
    threshold: float | None
    selection_procedure: str
    validation_prediction: np.ndarray
    index: pd.DatetimeIndex
    test_prediction: np.ndarray
    validation_positive_probability: np.ndarray | None = None
    test_positive_probability: np.ndarray | None = None

    def as_prelabel_record(self) -> dict[str, Any]:
        """Return prediction metadata without exposing the prediction vector."""

        record: dict[str, Any] = {
            "series": PAL_SERIES_ID,
            "model": self.model,
            "representation": self.representation,
            "parameters": _normalise(self.parameters),
            "full_parameters": _normalise(self.full_parameters),
            "threshold": self.threshold,
            "selection_procedure": self.selection_procedure,
            "n_test": len(self.index),
            "test_start": str(self.index.min().date()),
            "test_end": str(self.index.max().date()),
            "test_date_sha256": _array_sha256(self.index.asi8, np.int64),
            "test_prediction_sha256": _array_sha256(
                self.test_prediction, np.uint8
            ),
            "test_labels_loaded": False,
        }
        if self.test_positive_probability is not None:
            record["test_positive_probability_sha256"] = _array_sha256(
                self.test_positive_probability, np.float64
            )
        return record


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 of one file without modifying it."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalise(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _normalise(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_normalise(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def _canonical_document_bytes(document: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(
            _normalise(document),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def stage_a_selection_sha256(document: Mapping[str, Any]) -> str:
    """Hash a Stage-A document using its deterministic on-disk encoding."""

    return hashlib.sha256(_canonical_document_bytes(document)).hexdigest()


def _array_sha256(values: Any, dtype: Any) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype=dtype))
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode("ascii"))
    digest.update(b"\0")
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(b"\0")
    digest.update(array.tobytes())
    return digest.hexdigest()


def _json_sha256(value: Any) -> str:
    payload = json.dumps(
        _normalise(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _finite_float(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise DataValidationError(f"{name} must be numeric.") from error
    if not np.isfinite(result):
        raise DataValidationError(f"{name} must be finite.")
    return result


def _validate_metric_mapping(value: Any, name: str) -> dict[str, float]:
    if not isinstance(value, Mapping) or set(value) != set(METRIC_NAMES):
        raise DataValidationError(
            f"{name} must contain exactly the four frozen binary metrics."
        )
    result = {
        metric: _finite_float(value[metric], f"{name}.{metric}")
        for metric in METRIC_NAMES
    }
    for metric in ("accuracy", "balanced_accuracy", "f1"):
        if not 0.0 <= result[metric] <= 1.0:
            raise DataValidationError(f"{name}.{metric} is outside [0, 1].")
    if not -1.0 <= result["mcc"] <= 1.0:
        raise DataValidationError(f"{name}.mcc is outside [-1, 1].")
    return result


def _same_float(left: Any, right: Any, *, tolerance: float = 1e-12) -> bool:
    return bool(
        np.isclose(
            _finite_float(left, "left comparison value"),
            _finite_float(right, "right comparison value"),
            rtol=0.0,
            atol=tolerance,
        )
    )


def _validate_development_document(development: Mapping[str, Any]) -> None:
    continuous_columns = development.get("continuous_columns")
    binary_columns = development.get("binary_columns")
    if (
        not isinstance(continuous_columns, list)
        or len(continuous_columns) != EXPECTED_CONTINUOUS_FEATURES
        or len(set(map(str, continuous_columns))) != len(continuous_columns)
    ):
        raise DataValidationError("PAL Stage-A continuous-column freeze is invalid.")
    if (
        not isinstance(binary_columns, list)
        or len(binary_columns) != EXPECTED_BINARY_FEATURES
        or len(set(map(str, binary_columns))) != len(binary_columns)
    ):
        raise DataValidationError("PAL Stage-A binary-column freeze is invalid.")
    if development.get("continuous_columns_sha256") != _json_sha256(
        continuous_columns
    ):
        raise DataValidationError("PAL Stage-A continuous-column digest changed.")
    if development.get("binary_columns_sha256") != _json_sha256(binary_columns):
        raise DataValidationError("PAL Stage-A binary-column digest changed.")

    file_hashes = development.get("file_sha256")
    if not isinstance(file_hashes, Mapping) or set(file_hashes) != set(
        DEVELOPMENT_RELATIVE_PATHS
    ):
        raise DataValidationError("PAL Stage-A development file hashes are incomplete.")
    for relative, digest in file_hashes.items():
        _require_sha256(digest, f"PAL Stage-A file hash for {relative}")

    for split in ("train", "validation"):
        record = development.get(split)
        if not isinstance(record, Mapping):
            raise DataValidationError(f"PAL Stage-A {split} state is missing.")
        expected = EXPECTED_SPLITS[split]
        for key in ("n", "start", "end"):
            if record.get(key) != expected[key]:
                raise DataValidationError(
                    f"PAL Stage-A {split} {key} differs from the frozen split."
                )
        if _normalise(record.get("class_counts")) != EXPECTED_CLASS_COUNTS[split]:
            raise DataValidationError(
                f"PAL Stage-A {split} class counts differ from the frozen split."
            )
        for name in (
            "date_sha256",
            "label_sha256",
            "continuous_matrix_sha256",
            "binary_matrix_sha256",
        ):
            _require_sha256(record.get(name), f"PAL Stage-A {split} {name}")

    folds = development.get("folds")
    if not isinstance(folds, list) or len(folds) != CV_SPLITS:
        raise DataValidationError("PAL Stage-A chronological fold audit is incomplete.")
    for expected_number, fold in enumerate(folds, 1):
        if not isinstance(fold, Mapping) or fold.get("fold") != expected_number:
            raise DataValidationError("PAL Stage-A chronological fold order changed.")
        if fold.get("strictly_more_than_30_calendar_days") is not True:
            raise DataValidationError("PAL Stage-A chronological purge assertion failed.")
        try:
            fit_n = int(fold.get("fit_n", 0))
            validation_n = int(fold.get("validation_n", 0))
            gap_days = int(fold.get("calendar_gap_days", 0))
        except (TypeError, ValueError) as error:
            raise DataValidationError("PAL Stage-A fold counts are invalid.") from error
        if fit_n < 1 or validation_n < 1 or gap_days <= PURGE_DAYS:
            raise DataValidationError("PAL Stage-A chronological fold geometry changed.")


def _validate_tuned_candidate_record(record: Mapping[str, Any]) -> None:
    model_name = str(record.get("model"))
    representation = str(record.get("representation"))
    if record.get("series") != PAL_SERIES_ID:
        raise DataValidationError(f"PAL Stage-A {model_name} has the wrong series.")
    if model_name not in TUNED_MODEL_NAMES or representation not in REPRESENTATIONS:
        raise DataValidationError("PAL Stage-A tuned model/representation is invalid.")

    grid = frozen_models.model_grid(model_name)
    try:
        position = int(record.get("selected_candidate_position", -1))
    except (TypeError, ValueError) as error:
        raise DataValidationError(
            f"PAL Stage-A selected grid position is invalid for {model_name}."
        ) from error
    if isinstance(record.get("selected_candidate_position"), (bool, np.bool_)) or not (
        0 <= position < len(grid)
    ):
        raise DataValidationError(
            f"PAL Stage-A selected grid position is invalid for {model_name}."
        )
    expected_parameters = grid[position]
    if _normalise(record.get("selected_hyperparameters")) != _normalise(
        expected_parameters
    ):
        raise DataValidationError(
            f"PAL Stage-A selected parameters left the frozen grid for {model_name}."
        )
    if _normalise(record.get("selected_full_parameters")) != _normalise(
        frozen_models.full_model_parameters(model_name, expected_parameters)
    ):
        raise DataValidationError(
            f"PAL Stage-A full parameters changed for {model_name}."
        )

    candidate_results = record.get("candidate_results")
    if not isinstance(candidate_results, list) or len(candidate_results) != len(grid):
        raise DataValidationError(
            f"PAL Stage-A CV candidate audit is incomplete for {model_name}."
        )
    for expected_position, (candidate, parameters) in enumerate(
        zip(candidate_results, grid, strict=True)
    ):
        if not isinstance(candidate, Mapping):
            raise DataValidationError(
                f"PAL Stage-A CV candidate is invalid for {model_name}."
            )
        if candidate.get("candidate_position") != expected_position:
            raise DataValidationError(
                f"PAL Stage-A CV candidate order changed for {model_name}."
            )
        if _normalise(candidate.get("hyperparameters")) != _normalise(parameters):
            raise DataValidationError(
                f"PAL Stage-A CV grid changed for {model_name}."
            )
        if _normalise(candidate.get("full_parameters")) != _normalise(
            frozen_models.full_model_parameters(model_name, parameters)
        ):
            raise DataValidationError(
                f"PAL Stage-A CV full parameters changed for {model_name}."
            )
        fold_scores = candidate.get("fold_balanced_accuracy")
        if not isinstance(fold_scores, list) or len(fold_scores) != CV_SPLITS:
            raise DataValidationError(
                f"PAL Stage-A CV fold scores are incomplete for {model_name}."
            )
        numeric_scores = [
            _finite_float(value, f"PAL Stage-A {model_name} fold BA")
            for value in fold_scores
        ]
        if any(not 0.0 <= value <= 1.0 for value in numeric_scores):
            raise DataValidationError(
                f"PAL Stage-A CV fold BA is outside [0, 1] for {model_name}."
            )
        if not _same_float(
            candidate.get("cv_mean_balanced_accuracy"), np.mean(numeric_scores)
        ) or not _same_float(
            candidate.get("cv_std_balanced_accuracy"),
            np.std(numeric_scores, ddof=0),
        ):
            raise DataValidationError(
                f"PAL Stage-A CV summary changed for {model_name}."
            )
    if frozen_models.select_best_mean_ba(candidate_results) != position:
        raise DataValidationError(
            f"PAL Stage-A CV winner changed for {model_name}."
        )
    selected_candidate = candidate_results[position]
    if _normalise(record.get("cv_fold_balanced_accuracy")) != _normalise(
        selected_candidate["fold_balanced_accuracy"]
    ) or not _same_float(
        record.get("cv_mean_balanced_accuracy"),
        selected_candidate["cv_mean_balanced_accuracy"],
    ) or not _same_float(
        record.get("cv_std_balanced_accuracy"),
        selected_candidate["cv_std_balanced_accuracy"],
    ):
        raise DataValidationError(
            f"PAL Stage-A selected CV audit changed for {model_name}."
        )

    threshold_candidates = record.get("threshold_candidate_results")
    if not isinstance(threshold_candidates, list) or len(threshold_candidates) != len(
        THRESHOLD_GRID
    ):
        raise DataValidationError(
            f"PAL Stage-A threshold audit is incomplete for {model_name}."
        )
    threshold_metrics: list[tuple[float, dict[str, float]]] = []
    for expected_threshold, candidate in zip(
        THRESHOLD_GRID, threshold_candidates, strict=True
    ):
        if not isinstance(candidate, Mapping) or not _same_float(
            candidate.get("threshold"), expected_threshold
        ):
            raise DataValidationError(
                f"PAL Stage-A threshold grid changed for {model_name}."
            )
        threshold_metrics.append(
            (
                expected_threshold,
                _validate_metric_mapping(
                    {metric: candidate.get(metric) for metric in METRIC_NAMES},
                    f"PAL Stage-A {model_name} threshold {expected_threshold:.2f}",
                ),
            )
        )
    maximum_ba = max(item[1]["balanced_accuracy"] for item in threshold_metrics)
    tied = [
        item
        for item in threshold_metrics
        if abs(item[1]["balanced_accuracy"] - maximum_ba) <= 1e-12
    ]
    selected_threshold, selected_metrics = min(
        tied, key=lambda item: (abs(item[0] - 0.5), item[0])
    )
    default_metrics = next(
        metrics for threshold, metrics in threshold_metrics if _same_float(threshold, 0.5)
    )
    if not _same_float(record.get("selected_threshold"), selected_threshold):
        raise DataValidationError(
            f"PAL Stage-A selected threshold changed for {model_name}."
        )
    if _validate_metric_mapping(
        record.get("validation_metrics"),
        f"PAL Stage-A selected validation metrics for {model_name}",
    ) != selected_metrics:
        raise DataValidationError(
            f"PAL Stage-A selected validation metrics changed for {model_name}."
        )
    if _validate_metric_mapping(
        record.get("validation_default_metrics"),
        f"PAL Stage-A default validation metrics for {model_name}",
    ) != default_metrics:
        raise DataValidationError(
            f"PAL Stage-A default validation metrics changed for {model_name}."
        )
    if record.get("threshold_tied_best_count") != len(tied):
        raise DataValidationError(
            f"PAL Stage-A threshold tie count changed for {model_name}."
        )
    _require_sha256(
        record.get("validation_positive_probability_sha256"),
        f"PAL Stage-A validation probability hash for {model_name}",
    )
    _require_sha256(
        record.get("validation_prediction_sha256"),
        f"PAL Stage-A validation prediction hash for {model_name}",
    )
    expected_feature_count = (
        EXPECTED_CONTINUOUS_FEATURES
        if representation == "continuous"
        else EXPECTED_BINARY_FEATURES
    )
    if record.get("feature_count") != expected_feature_count:
        raise DataValidationError(
            f"PAL Stage-A feature count changed for {model_name}/{representation}."
        )
    if record.get("hyperparameter_selection_used_training_only") is not True:
        raise DataValidationError(
            f"PAL Stage-A training-only assertion is missing for {model_name}."
        )
    if record.get("threshold_selection_used_validation_only") is not True:
        raise DataValidationError(
            f"PAL Stage-A validation-only assertion is missing for {model_name}."
        )
    if record.get("test_predictors_accessed") is not False:
        raise DataValidationError(
            f"PAL Stage-A {model_name} reports test-predictor access."
        )
    if record.get("test_labels_accessed") is not False:
        raise DataValidationError(f"PAL Stage-A {model_name} reports test-label access.")


def _validate_exact_split(frame: pd.DataFrame, split: str) -> None:
    expected = EXPECTED_SPLITS[split]
    if len(frame) != int(expected["n"]):
        raise DataValidationError(
            f"PAL {split} row count changed: {len(frame)} != {expected['n']}."
        )
    index = pd.DatetimeIndex(frame.index)
    observed_start = str(index.min().date())
    observed_end = str(index.max().date())
    if observed_start != expected["start"] or observed_end != expected["end"]:
        raise DataValidationError(
            f"PAL {split} date range changed: {observed_start}..{observed_end} != "
            f"{expected['start']}..{expected['end']}."
        )


def load_pal_development_data(
    artifact_root: str | Path = DEFAULT_ARTIFACT_ROOT,
) -> frozen_models.DevelopmentData:
    """Load exact PAL train/validation artifacts without opening a test file."""

    data = frozen_models.load_development_data(
        artifact_root,
        series_id=PAL_SERIES_ID,
        quantiles=BINARY_QUANTILES,
    )
    _validate_exact_split(data.train_frame, "train")
    _validate_exact_split(data.validation_frame, "validation")
    if data.continuous_train.shape[1] != EXPECTED_CONTINUOUS_FEATURES:
        raise DataValidationError("PAL training continuous feature count changed.")
    if data.binary_train.shape[1] != EXPECTED_BINARY_FEATURES:
        raise DataValidationError("PAL training binary feature count changed.")
    return data


def _fold_records(
    data: frozen_models.DevelopmentData,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for fold_number, (fit_positions, score_positions) in enumerate(data.folds, 1):
        fit_dates = data.train_frame.index[fit_positions]
        score_dates = data.train_frame.index[score_positions]
        records.append(
            {
                "fold": fold_number,
                "fit_n": len(fit_positions),
                "fit_start": str(fit_dates.min().date()),
                "fit_end": str(fit_dates.max().date()),
                "validation_n": len(score_positions),
                "validation_start": str(score_dates.min().date()),
                "validation_end": str(score_dates.max().date()),
                "calendar_gap_days": int((score_dates.min() - fit_dates.max()).days),
                "strictly_more_than_30_calendar_days": bool(
                    score_dates.min()
                    > fit_dates.max() + pd.Timedelta(PURGE_DAYS, unit="D")
                ),
            }
        )
    return records


def _development_state(
    data: frozen_models.DevelopmentData,
) -> dict[str, Any]:
    root = data.artifact_root.resolve()
    files: dict[str, str] = {}
    for relative in DEVELOPMENT_RELATIVE_PATHS:
        path = root / relative
        if not path.is_file():
            raise DataValidationError(f"Required PAL development artifact is missing: {path}")
        files[relative] = sha256_file(path)

    return {
        "artifact_root": str(root),
        "file_sha256": files,
        "continuous_columns": list(data.continuous_train.columns),
        "continuous_columns_sha256": _json_sha256(
            list(data.continuous_train.columns)
        ),
        "binary_columns": list(data.binary_train.columns),
        "binary_columns_sha256": _json_sha256(list(data.binary_train.columns)),
        "train": {
            "n": len(data.train_frame),
            "start": str(data.train_frame.index.min().date()),
            "end": str(data.train_frame.index.max().date()),
            "date_sha256": _array_sha256(data.train_frame.index.asi8, np.int64),
            "label_sha256": _array_sha256(data.y_train, np.uint8),
            "continuous_matrix_sha256": _array_sha256(
                data.continuous_train, np.float64
            ),
            "binary_matrix_sha256": _array_sha256(data.binary_train, np.uint8),
            "class_counts": _normalise(
                data.y_train.value_counts().sort_index().to_dict()
            ),
        },
        "validation": {
            "n": len(data.validation_frame),
            "start": str(data.validation_frame.index.min().date()),
            "end": str(data.validation_frame.index.max().date()),
            "date_sha256": _array_sha256(
                data.validation_frame.index.asi8, np.int64
            ),
            "label_sha256": _array_sha256(data.y_validation, np.uint8),
            "continuous_matrix_sha256": _array_sha256(
                data.continuous_validation, np.float64
            ),
            "binary_matrix_sha256": _array_sha256(
                data.binary_validation, np.uint8
            ),
            "class_counts": _normalise(
                data.y_validation.value_counts().sort_index().to_dict()
            ),
        },
        "folds": _fold_records(data),
        "outer_binarization_manifest": _normalise(
            data.outer_binarization_manifest
        ),
    }


def _tuned_candidate_record(
    result: frozen_models.TunedModelResult,
    threshold: frozen_models.ThresholdSelection,
) -> dict[str, Any]:
    selected_prediction = frozen_models.predict_at_threshold(
        result.validation_positive_probabilities,
        threshold.selected_threshold,
    )
    return {
        "series": result.series_id,
        "model": result.model,
        "representation": result.representation,
        "selected_candidate_position": result.selected_candidate_position,
        "selected_hyperparameters": _normalise(result.selected_hyperparameters),
        "selected_full_parameters": _normalise(result.selected_full_parameters),
        "cv_fold_balanced_accuracy": _normalise(
            result.cv_fold_balanced_accuracy
        ),
        "cv_mean_balanced_accuracy": result.cv_mean_balanced_accuracy,
        "cv_std_balanced_accuracy": result.cv_std_balanced_accuracy,
        "candidate_results": _normalise(result.candidate_results),
        "selected_threshold": threshold.selected_threshold,
        "validation_default_metrics": _normalise(threshold.default_metrics),
        "validation_metrics": _normalise(threshold.selected_metrics),
        "threshold_candidate_results": _normalise(threshold.candidate_results),
        "threshold_tied_best_count": threshold.tied_best_threshold_count,
        "validation_positive_probability_sha256": _array_sha256(
            result.validation_positive_probabilities, np.float64
        ),
        "validation_prediction_sha256": _array_sha256(
            selected_prediction, np.uint8
        ),
        "feature_count": result.feature_count,
        "runtime_seconds": {
            "cv_preprocessing": result.cv_preprocessing_runtime_seconds,
            "cv": result.cv_runtime_seconds,
            "outer_fit": result.outer_fit_runtime_seconds,
            "validation_probability": result.validation_probability_runtime_seconds,
            "total": result.total_runtime_seconds,
        },
        "selection_procedure": (
            "maximum mean BA over the frozen four-fold expanding chronological "
            "training CV; grid-order ties; then frozen outer-validation threshold"
        ),
        "hyperparameter_selection_used_training_only": True,
        "threshold_selection_used_validation_only": True,
        "test_predictors_accessed": False,
        "test_labels_accessed": False,
    }


def _select_representation(
    candidates: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if len(candidates) != len(REPRESENTATIONS):
        raise DataValidationError(
            "Each tuned PAL family must have one continuous and one binary candidate."
        )
    by_representation = {str(item["representation"]): item for item in candidates}
    if set(by_representation) != set(REPRESENTATIONS):
        raise DataValidationError("PAL representation candidates are incomplete.")
    rank = {"continuous": 0, "binary": 1}
    selected = sorted(
        candidates,
        key=lambda item: (
            -float(item["validation_metrics"]["balanced_accuracy"]),
            -float(item["cv_mean_balanced_accuracy"]),
            rank[str(item["representation"])],
        ),
    )[0]
    return dict(_normalise(selected))


def _fixed_development_records(
    data: frozen_models.DevelopmentData,
) -> list[dict[str, Any]]:
    majority_class = int(data.y_train.mode().iloc[0])
    majority_prediction = np.full(
        len(data.validation_frame), majority_class, dtype=np.uint8
    )
    persistence_prediction = (
        data.continuous_validation["co2_change_1"].to_numpy(dtype=float) > 0.0
    ).astype(np.uint8)

    cart_parameters = {"max_depth": 3, "min_samples_leaf": 1}
    cart = frozen_models.make_estimator("cart", cart_parameters)
    cart.fit(data.continuous_train, data.y_train.to_numpy(dtype=np.uint8))
    cart_prediction = cart.predict(data.continuous_validation).astype(np.uint8)

    values = (
        (
            "majority_class",
            "none",
            {"class": majority_class},
            {"class": majority_class},
            None,
            "fixed training-label mode",
            majority_prediction,
        ),
        (
            "direction_persistence",
            "continuous",
            {"rule": "co2_change_1 > 0"},
            {"rule": "co2_change_1 > 0"},
            0.0,
            "fixed original persistence rule",
            persistence_prediction,
        ),
        (
            "depth3_cart",
            "continuous",
            cart_parameters,
            frozen_models.full_model_parameters("cart", cart_parameters),
            None,
            "fixed original greedy depth-3 CART fit on training only",
            cart_prediction,
        ),
    )
    records: list[dict[str, Any]] = []
    for (
        name,
        representation,
        parameters,
        full_parameters,
        threshold,
        procedure,
        prediction,
    ) in values:
        records.append(
            {
                "series": PAL_SERIES_ID,
                "model": name,
                "representation": representation,
                "selected_hyperparameters": _normalise(parameters),
                "selected_full_parameters": _normalise(full_parameters),
                "selected_threshold": threshold,
                "validation_metrics": frozen_models.metric_record(
                    data.y_validation, prediction
                ),
                "validation_prediction_sha256": _array_sha256(
                    prediction, np.uint8
                ),
                "selection_procedure": procedure,
                "selection_status": "fixed_prespecified",
                "test_predictors_accessed": False,
                "test_labels_accessed": False,
            }
        )
    return records


def select_best_validation_flexible(
    selected_models: Mapping[str, Mapping[str, Any]],
) -> str:
    """Select RF versus GB by validation BA only, retaining RF for an exact tie."""

    missing = set(BEST_FLEXIBLE_BOOTSTRAP_ORDER).difference(selected_models)
    if missing:
        raise DataValidationError(
            f"Best-flexible selection lacks frozen families: {sorted(missing)}"
        )
    return sorted(
        BEST_FLEXIBLE_BOOTSTRAP_ORDER,
        key=lambda name: (
            -float(
                selected_models[name]["validation_metrics"]["balanced_accuracy"]
            ),
            BEST_FLEXIBLE_BOOTSTRAP_ORDER.index(name),
        ),
    )[0]


def run_stage_a_selection(
    data: frozen_models.DevelopmentData,
) -> dict[str, Any]:
    """Tune and freeze PAL model choices using training/validation data only.

    The returned mapping is serialization-ready.  It intentionally contains no
    estimator pickle and no test-derived value.
    """

    if data.series_id != PAL_SERIES_ID:
        raise DataValidationError(
            f"PAL Stage A received series {data.series_id!r}, not {PAL_SERIES_ID!r}."
        )
    _validate_exact_split(data.train_frame, "train")
    _validate_exact_split(data.validation_frame, "validation")

    candidate_records: list[dict[str, Any]] = []
    for representation in REPRESENTATIONS:
        folds, preprocessing_runtime = frozen_models.prepare_representation_folds(
            data, representation
        )
        for model_name in TUNED_MODEL_NAMES:
            result = frozen_models.tune_model(
                data,
                representation=representation,
                model=model_name,
                candidates=frozen_models.model_grid(model_name),
                prepared_folds=folds,
                cv_preprocessing_runtime_seconds=preprocessing_runtime,
            )
            threshold = frozen_models.select_validation_threshold(
                data.y_validation,
                result.validation_positive_probabilities,
                thresholds=THRESHOLD_GRID,
            )
            candidate_records.append(_tuned_candidate_record(result, threshold))

    selected_models: dict[str, dict[str, Any]] = {}
    for model_name in TUNED_MODEL_NAMES:
        family = [
            record
            for record in candidate_records
            if record["model"] == model_name
        ]
        selected_models[model_name] = _select_representation(family)

    fixed_records = _fixed_development_records(data)
    best_flexible = select_best_validation_flexible(selected_models)
    document: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "frozen_pal_model_selection_pretest",
        "series": PAL_SERIES_ID,
        "development": _development_state(data),
        "locked_methodology": {
            "random_seed": RANDOM_SEED,
            "cv_splits": CV_SPLITS,
            "purge_days": PURGE_DAYS,
            "representations": list(REPRESENTATIONS),
            "binary_quantiles": list(BINARY_QUANTILES),
            "tuned_models": list(TUNED_MODEL_NAMES),
            "model_grids": {
                name: _normalise(frozen_models.model_grid(name))
                for name in TUNED_MODEL_NAMES
            },
            "threshold_grid": list(THRESHOLD_GRID),
            "fixed_models": list(FIXED_MODEL_NAMES),
            "cart_rule": dict(CART_RULE),
            "representation_tie_rule": REPRESENTATION_TIE_RULE,
            "threshold_tie_rule": THRESHOLD_TIE_RULE,
            "best_flexible_bootstrap_candidates": list(
                BEST_FLEXIBLE_BOOTSTRAP_ORDER
            ),
            "best_flexible_tie_rule": BEST_FLEXIBLE_TIE_RULE,
        },
        "tuned_candidate_records": candidate_records,
        "selected_tuned_models": selected_models,
        "fixed_validation_records": {
            str(record["model"]): record for record in fixed_records
        },
        "best_validation_selected_flexible_for_bootstrap": best_flexible,
        "selection_used_training_and_validation_only": True,
        "test_predictors_accessed": False,
        "test_labels_accessed": False,
    }
    validate_stage_a_document(document)
    return document


def validate_stage_a_document(document: Mapping[str, Any]) -> None:
    """Fail closed if a Stage-A selection is incomplete or methodologically stale."""

    if document.get("schema_version") != SCHEMA_VERSION:
        raise DataValidationError("PAL Stage-A selection schema is missing or stale.")
    if document.get("status") != "frozen_pal_model_selection_pretest":
        raise DataValidationError("PAL Stage-A selection is not marked frozen pre-test.")
    if document.get("series") != PAL_SERIES_ID:
        raise DataValidationError("PAL Stage-A selection refers to another series.")
    if document.get("selection_used_training_and_validation_only") is not True:
        raise DataValidationError("PAL Stage-A selection lacks its development-only assertion.")
    if document.get("test_predictors_accessed") is not False:
        raise DataValidationError("PAL Stage-A selection reports test-predictor access.")
    if document.get("test_labels_accessed") is not False:
        raise DataValidationError("PAL Stage-A selection reports test-label access.")

    method = document.get("locked_methodology")
    if not isinstance(method, Mapping):
        raise DataValidationError("PAL Stage-A locked methodology is missing.")
    expected_method_values = {
        "random_seed": RANDOM_SEED,
        "cv_splits": CV_SPLITS,
        "purge_days": PURGE_DAYS,
        "representations": list(REPRESENTATIONS),
        "binary_quantiles": list(BINARY_QUANTILES),
        "tuned_models": list(TUNED_MODEL_NAMES),
        "threshold_grid": list(THRESHOLD_GRID),
        "fixed_models": list(FIXED_MODEL_NAMES),
        "cart_rule": CART_RULE,
        "representation_tie_rule": REPRESENTATION_TIE_RULE,
        "threshold_tie_rule": THRESHOLD_TIE_RULE,
        "best_flexible_bootstrap_candidates": list(
            BEST_FLEXIBLE_BOOTSTRAP_ORDER
        ),
        "best_flexible_tie_rule": BEST_FLEXIBLE_TIE_RULE,
    }
    for key, expected in expected_method_values.items():
        if _normalise(method.get(key)) != _normalise(expected):
            raise DataValidationError(f"PAL Stage-A method changed for {key}.")
    expected_grids = {
        name: _normalise(frozen_models.model_grid(name))
        for name in TUNED_MODEL_NAMES
    }
    if _normalise(method.get("model_grids")) != expected_grids:
        raise DataValidationError("PAL Stage-A model grids differ from the frozen MHD grids.")

    development = document.get("development")
    if not isinstance(development, Mapping):
        raise DataValidationError("PAL Stage-A development state is missing.")
    _validate_development_document(development)

    candidates = document.get("tuned_candidate_records")
    if not isinstance(candidates, list) or len(candidates) != (
        len(TUNED_MODEL_NAMES) * len(REPRESENTATIONS)
    ):
        raise DataValidationError("PAL Stage-A tuned candidate records are incomplete.")
    expected_pairs = {
        (model, representation)
        for model in TUNED_MODEL_NAMES
        for representation in REPRESENTATIONS
    }
    observed_pairs = {
        (str(record.get("model")), str(record.get("representation")))
        for record in candidates
        if isinstance(record, Mapping)
    }
    if observed_pairs != expected_pairs:
        raise DataValidationError("PAL Stage-A model/representation candidates changed.")
    for record in candidates:
        if not isinstance(record, Mapping):
            raise DataValidationError("PAL Stage-A candidate record is not a mapping.")
        _validate_tuned_candidate_record(record)

    selected = document.get("selected_tuned_models")
    fixed = document.get("fixed_validation_records")
    if not isinstance(selected, Mapping) or set(selected) != set(TUNED_MODEL_NAMES):
        raise DataValidationError("PAL Stage-A tuned-family selection is incomplete.")
    if not isinstance(fixed, Mapping) or set(fixed) != set(FIXED_MODEL_NAMES):
        raise DataValidationError("PAL Stage-A fixed-model records are incomplete.")
    for name, record in selected.items():
        if not isinstance(record, Mapping) or record.get("model") != name:
            raise DataValidationError(f"PAL Stage-A selected record is invalid for {name}.")
        if record.get("representation") not in REPRESENTATIONS:
            raise DataValidationError(f"PAL Stage-A representation is invalid for {name}.")
        if record.get("test_labels_accessed") is not False:
            raise DataValidationError(f"PAL Stage-A {name} reports test-label access.")
        family_candidates = [
            candidate for candidate in candidates if candidate["model"] == name
        ]
        if _normalise(record) != _normalise(_select_representation(family_candidates)):
            raise DataValidationError(
                f"PAL Stage-A representation selection changed for {name}."
            )
    for name, record in fixed.items():
        if not isinstance(record, Mapping) or record.get("model") != name:
            raise DataValidationError(f"PAL fixed record is invalid for {name}.")
        if record.get("series") != PAL_SERIES_ID:
            raise DataValidationError(f"PAL fixed {name} has the wrong series.")
        _validate_metric_mapping(
            record.get("validation_metrics"),
            f"PAL fixed validation metrics for {name}",
        )
        _require_sha256(
            record.get("validation_prediction_sha256"),
            f"PAL fixed validation prediction hash for {name}",
        )
        if record.get("selection_status") != "fixed_prespecified":
            raise DataValidationError(f"PAL fixed {name} selection status changed.")
        if record.get("test_predictors_accessed") is not False:
            raise DataValidationError(f"PAL fixed {name} reports test-predictor access.")
        if record.get("test_labels_accessed") is not False:
            raise DataValidationError(f"PAL fixed {name} reports test-label access.")

    cart_parameters = fixed["depth3_cart"].get("selected_hyperparameters")
    if _normalise(cart_parameters) != {"max_depth": 3, "min_samples_leaf": 1}:
        raise DataValidationError("PAL fixed CART is not depth 3 with leaf size 1.")
    if fixed["direction_persistence"].get("selected_hyperparameters") != {
        "rule": "co2_change_1 > 0"
    }:
        raise DataValidationError("PAL persistence rule changed.")
    if fixed["majority_class"].get("selected_hyperparameters") != {"class": 1}:
        raise DataValidationError("PAL training-majority class changed.")
    expected_fixed = {
        "majority_class": {
            "representation": "none",
            "threshold": None,
            "full_parameters": {"class": 1},
        },
        "direction_persistence": {
            "representation": "continuous",
            "threshold": 0.0,
            "full_parameters": {"rule": "co2_change_1 > 0"},
        },
        "depth3_cart": {
            "representation": "continuous",
            "threshold": None,
            "full_parameters": frozen_models.full_model_parameters(
                "cart", {"max_depth": 3, "min_samples_leaf": 1}
            ),
        },
    }
    for name, expected in expected_fixed.items():
        record = fixed[name]
        if record.get("representation") != expected["representation"]:
            raise DataValidationError(f"PAL fixed {name} representation changed.")
        if record.get("selected_threshold") != expected["threshold"]:
            raise DataValidationError(f"PAL fixed {name} threshold changed.")
        if _normalise(record.get("selected_full_parameters")) != _normalise(
            expected["full_parameters"]
        ):
            raise DataValidationError(f"PAL fixed {name} full parameters changed.")

    expected_best = select_best_validation_flexible(selected)  # type: ignore[arg-type]
    if document.get("best_validation_selected_flexible_for_bootstrap") != expected_best:
        raise DataValidationError("PAL best-flexible selection is stale or test-informed.")


def freeze_stage_a_selection(
    document: Mapping[str, Any], path: str | Path
) -> str:
    """Write one immutable, canonical Stage-A JSON document and return its SHA-256."""

    validate_stage_a_document(document)
    destination = Path(path)
    if destination.exists():
        raise DataValidationError(
            f"Refusing to overwrite frozen PAL Stage-A selection: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = _canonical_document_bytes(document)
    temporary = destination.with_name(f".{destination.name}.tmp")
    if temporary.exists():
        raise DataValidationError(f"Refusing to overwrite stale temporary file: {temporary}")
    temporary.write_bytes(payload)
    try:
        os.link(temporary, destination)
    except FileExistsError as error:
        raise DataValidationError(
            f"Refusing to overwrite frozen PAL Stage-A selection: {destination}"
        ) from error
    finally:
        temporary.unlink(missing_ok=True)
    return hashlib.sha256(payload).hexdigest()


def load_frozen_stage_a_selection(
    path: str | Path, *, expected_sha256: str
) -> dict[str, Any]:
    """Load a frozen Stage-A document only when its exact byte hash matches."""

    source = Path(path)
    observed_sha256 = sha256_file(source)
    if observed_sha256 != expected_sha256:
        raise DataValidationError(
            f"PAL Stage-A selection hash changed: {observed_sha256} != {expected_sha256}."
        )
    document = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise DataValidationError("PAL Stage-A selection root must be a mapping.")
    validate_stage_a_document(document)
    if stage_a_selection_sha256(document) != expected_sha256:
        raise DataValidationError("PAL Stage-A document is not canonically encoded.")
    return document


def _read_pal_test_predictors_without_target(
    artifact_root: str | Path,
    *,
    continuous_columns: Sequence[str],
    binary_columns: Sequence[str],
) -> PalTestPredictors:
    """Read and validate predictor columns; never request either target column."""

    root = Path(artifact_root).expanduser().resolve()
    continuous_names = [str(value) for value in continuous_columns]
    binary_names = [str(value) for value in binary_columns]
    if len(continuous_names) != EXPECTED_CONTINUOUS_FEATURES:
        raise DataValidationError("PAL test loader requires exactly 45 continuous columns.")
    if len(binary_names) != EXPECTED_BINARY_FEATURES:
        raise DataValidationError("PAL test loader requires exactly 112 binary columns.")

    paths = {
        "data/features_test.csv": root / "data" / "features_test.csv",
        "data/binary_test.csv": root / "data" / "binary_test.csv",
    }
    observed_hashes: dict[str, str] = {}
    for relative, path in paths.items():
        if not path.is_file():
            raise DataValidationError(f"Required PAL test predictor artifact is missing: {path}")
        observed = sha256_file(path)
        observed_hashes[relative] = observed

    continuous = pd.read_csv(
        paths["data/features_test.csv"],
        usecols=["timestamp", *continuous_names],
        parse_dates=["timestamp"],
    ).set_index("timestamp")
    binary = pd.read_csv(
        paths["data/binary_test.csv"],
        usecols=["timestamp", *binary_names],
        parse_dates=["timestamp"],
    ).set_index("timestamp")
    continuous.index = pd.DatetimeIndex(continuous.index, name="timestamp")
    binary.index = pd.DatetimeIndex(binary.index, name="timestamp")
    if not continuous.index.equals(binary.index):
        raise DataValidationError("PAL continuous and binary test predictor dates differ.")
    if continuous.index.has_duplicates or not continuous.index.is_monotonic_increasing:
        raise DataValidationError("PAL test predictor dates are not unique and chronological.")
    if list(continuous.columns) != continuous_names:
        raise DataValidationError("PAL continuous test columns changed.")
    if list(binary.columns) != binary_names:
        raise DataValidationError("PAL binary test columns changed.")
    if not np.isfinite(continuous.to_numpy(dtype=float)).all():
        raise DataValidationError("PAL continuous test predictors contain non-finite values.")
    binary_values = binary.to_numpy()
    if not np.isfinite(binary_values).all() or not set(
        np.unique(binary_values).tolist()
    ).issubset({0, 1}):
        raise DataValidationError("PAL binary test predictors contain invalid values.")
    _validate_exact_split(continuous, "test")
    continuous_hash = _array_sha256(continuous, np.float64)
    binary_frame = binary.astype(np.uint8)
    binary_hash = _array_sha256(binary_frame, np.uint8)
    date_hash = _array_sha256(continuous.index.asi8, np.int64)
    return PalTestPredictors(
        artifact_root=root,
        continuous=continuous,
        binary=binary_frame,
        input_file_sha256=MappingProxyType(dict(sorted(observed_hashes.items()))),
        continuous_matrix_sha256=continuous_hash,
        binary_matrix_sha256=binary_hash,
        test_date_sha256=date_hash,
    )


def inspect_pal_test_predictor_identity(
    artifact_root: str | Path,
    *,
    continuous_columns: Sequence[str],
    binary_columns: Sequence[str],
) -> PalTestPredictorIdentity:
    """Derive protocol hashes without parsing or materializing test labels.

    Matrix hashes use :func:`_array_sha256` over the values cast to float64 for
    continuous predictors and uint8 for binary predictors.  The date hash uses
    int64 nanosecond timestamps.  Both CSV calls request only ``timestamp`` and
    the supplied predictor columns; neither requests ``target``.
    """

    predictors = _read_pal_test_predictors_without_target(
        artifact_root,
        continuous_columns=continuous_columns,
        binary_columns=binary_columns,
    )
    return PalTestPredictorIdentity(
        artifact_root=predictors.artifact_root,
        input_file_sha256=predictors.input_file_sha256,
        continuous_matrix_sha256=predictors.continuous_matrix_sha256,
        binary_matrix_sha256=predictors.binary_matrix_sha256,
        test_date_sha256=predictors.test_date_sha256,
        n_test=len(predictors.index),
        test_start=str(predictors.index.min().date()),
        test_end=str(predictors.index.max().date()),
    )


def load_pal_test_predictors(
    artifact_root: str | Path,
    *,
    continuous_columns: Sequence[str],
    binary_columns: Sequence[str],
    guard: PalModelTestAccessGuard,
) -> PalTestPredictors:
    """Load exact protocol-frozen PAL predictors without requesting the target."""

    if not isinstance(guard, PalModelTestAccessGuard):
        raise TypeError("guard must be a PalModelTestAccessGuard.")
    predictors = _read_pal_test_predictors_without_target(
        artifact_root,
        continuous_columns=continuous_columns,
        binary_columns=binary_columns,
    )
    observed_hashes = {
        "files": dict(predictors.input_file_sha256),
        "continuous": predictors.continuous_matrix_sha256,
        "binary": predictors.binary_matrix_sha256,
        "date": predictors.test_date_sha256,
    }
    expected_hashes = {
        "files": dict(guard.expected_test_file_sha256),
        "continuous": guard.expected_continuous_matrix_sha256,
        "binary": guard.expected_binary_matrix_sha256,
        "date": guard.expected_test_date_sha256,
    }
    if observed_hashes != expected_hashes:
        raise DataValidationError(
            "PAL test predictor file/matrix identity differs from the frozen protocol."
        )
    return predictors


def _validate_test_predictors_against_guard(
    predictors: PalTestPredictors,
    guard: PalModelTestAccessGuard,
) -> None:
    """Recheck exact files and in-memory predictors immediately before fitting."""

    if not isinstance(predictors, PalTestPredictors):
        raise TypeError("predictors must be PalTestPredictors from the guarded loader.")
    if not isinstance(guard, PalModelTestAccessGuard):
        raise TypeError("guard must be a PalModelTestAccessGuard.")
    observed_files: dict[str, str] = {}
    for relative in TEST_PREDICTOR_RELATIVE_PATHS:
        path = predictors.artifact_root / relative
        if not path.is_file():
            raise DataValidationError(f"Required PAL test predictor artifact is missing: {path}")
        observed_files[relative] = sha256_file(path)
    expected_files = dict(guard.expected_test_file_sha256)
    if observed_files != expected_files or dict(predictors.input_file_sha256) != expected_files:
        raise DataValidationError(
            "PAL test predictor files differ from the frozen protocol guard."
        )

    if not predictors.continuous.index.equals(predictors.binary.index):
        raise DataValidationError("PAL continuous and binary test predictor dates differ.")
    _validate_exact_split(predictors.continuous, "test")
    observed_hashes = {
        "continuous": _array_sha256(predictors.continuous, np.float64),
        "binary": _array_sha256(predictors.binary, np.uint8),
        "date": _array_sha256(predictors.index.asi8, np.int64),
    }
    frozen_at_load = {
        "continuous": predictors.continuous_matrix_sha256,
        "binary": predictors.binary_matrix_sha256,
        "date": predictors.test_date_sha256,
    }
    expected_hashes = {
        "continuous": guard.expected_continuous_matrix_sha256,
        "binary": guard.expected_binary_matrix_sha256,
        "date": guard.expected_test_date_sha256,
    }
    if observed_hashes != frozen_at_load or observed_hashes != expected_hashes:
        raise DataValidationError(
            "PAL in-memory test predictors differ from the frozen protocol guard."
        )


def _verify_development_against_freeze(
    data: frozen_models.DevelopmentData,
    document: Mapping[str, Any],
) -> None:
    expected = document.get("development")
    if not isinstance(expected, Mapping):
        raise DataValidationError("PAL Stage-A development freeze is missing.")
    observed = _development_state(data)
    if _normalise(observed) != _normalise(expected):
        raise DataValidationError("PAL development inputs changed after Stage-A freezing.")


def _assert_validation_prediction(
    *,
    name: str,
    observed: np.ndarray,
    record: Mapping[str, Any],
) -> None:
    observed_hash = _array_sha256(observed, np.uint8)
    expected_hash = str(record.get("validation_prediction_sha256", ""))
    if observed_hash != expected_hash:
        raise DataValidationError(
            f"Frozen PAL validation prediction changed for {name}: "
            f"{observed_hash} != {expected_hash}."
        )


def refit_stage_b_predictions(
    data: frozen_models.DevelopmentData,
    predictors: PalTestPredictors,
    frozen_selection: Mapping[str, Any],
    *,
    guard: PalModelTestAccessGuard,
) -> dict[str, StageBModelPrediction]:
    """Refit frozen choices and predict PAL test predictors without test labels."""

    validate_stage_a_document(frozen_selection)
    if not isinstance(guard, PalModelTestAccessGuard):
        raise TypeError("guard must be a PalModelTestAccessGuard.")
    if not isinstance(predictors, PalTestPredictors):
        raise TypeError("predictors must be PalTestPredictors from the guarded loader.")
    observed_selection_sha = stage_a_selection_sha256(frozen_selection)
    if observed_selection_sha != guard.stage_a_selection_sha256:
        raise DataValidationError(
            "PAL Stage-A selection document does not match the required SHA-256."
        )
    _verify_development_against_freeze(data, frozen_selection)
    development = frozen_selection["development"]
    if predictors.artifact_root != data.artifact_root.resolve():
        raise DataValidationError("PAL development and test predictor roots differ.")
    if list(predictors.continuous.columns) != list(
        development["continuous_columns"]
    ):
        raise DataValidationError("PAL continuous test columns differ from Stage A.")
    if list(predictors.binary.columns) != list(development["binary_columns"]):
        raise DataValidationError("PAL binary test columns differ from Stage A.")
    _validate_test_predictors_against_guard(predictors, guard)

    output: dict[str, StageBModelPrediction] = {}
    selected = frozen_selection["selected_tuned_models"]
    for name in TUNED_MODEL_NAMES:
        record = selected[name]
        representation = str(record["representation"])
        parameters = dict(record["selected_hyperparameters"])
        x_train, x_validation = frozen_models.representation_outer_matrices(
            data, representation
        )
        x_test = (
            predictors.continuous
            if representation == "continuous"
            else predictors.binary
        )
        estimator = frozen_models.make_estimator(name, parameters)
        estimator.fit(x_train, data.y_train.to_numpy(dtype=np.uint8))
        validation_probability = frozen_models.positive_class_probability(
            estimator, x_validation
        )
        expected_probability_hash = str(
            record.get("validation_positive_probability_sha256", "")
        )
        observed_probability_hash = _array_sha256(
            validation_probability, np.float64
        )
        if observed_probability_hash != expected_probability_hash:
            raise DataValidationError(
                f"Frozen PAL validation scores changed for {name}: "
                f"{observed_probability_hash} != {expected_probability_hash}."
            )
        threshold = float(record["selected_threshold"])
        validation_prediction = frozen_models.predict_at_threshold(
            validation_probability, threshold
        )
        _assert_validation_prediction(
            name=name, observed=validation_prediction, record=record
        )
        test_probability = frozen_models.positive_class_probability(estimator, x_test)
        test_prediction = frozen_models.predict_at_threshold(
            test_probability, threshold
        )
        output[name] = StageBModelPrediction(
            model=name,
            representation=representation,
            parameters=parameters,
            full_parameters=dict(record["selected_full_parameters"]),
            threshold=threshold,
            selection_procedure=(
                "frozen four-fold expanding chronological training-CV winner per "
                "representation; frozen validation threshold; representation selected "
                "by validation BA"
            ),
            validation_prediction=validation_prediction,
            index=predictors.index,
            test_prediction=test_prediction,
            validation_positive_probability=validation_probability,
            test_positive_probability=test_probability,
        )

    fixed = frozen_selection["fixed_validation_records"]
    majority_record = fixed["majority_class"]
    majority_class = int(majority_record["selected_hyperparameters"]["class"])
    majority_validation = np.full(
        len(data.validation_frame), majority_class, dtype=np.uint8
    )
    _assert_validation_prediction(
        name="majority_class", observed=majority_validation, record=majority_record
    )
    output["majority_class"] = StageBModelPrediction(
        model="majority_class",
        representation="none",
        parameters={"class": majority_class},
        full_parameters={"class": majority_class},
        threshold=None,
        selection_procedure="fixed training-label mode",
        validation_prediction=majority_validation,
        index=predictors.index,
        test_prediction=np.full(len(predictors.index), majority_class, dtype=np.uint8),
    )

    persistence_record = fixed["direction_persistence"]
    persistence_validation = (
        data.continuous_validation["co2_change_1"].to_numpy(dtype=float) > 0.0
    ).astype(np.uint8)
    _assert_validation_prediction(
        name="direction_persistence",
        observed=persistence_validation,
        record=persistence_record,
    )
    output["direction_persistence"] = StageBModelPrediction(
        model="direction_persistence",
        representation="continuous",
        parameters={"rule": "co2_change_1 > 0"},
        full_parameters={"rule": "co2_change_1 > 0"},
        threshold=0.0,
        selection_procedure="fixed original persistence rule",
        validation_prediction=persistence_validation,
        index=predictors.index,
        test_prediction=(
            predictors.continuous["co2_change_1"].to_numpy(dtype=float) > 0.0
        ).astype(np.uint8),
    )

    cart_record = fixed["depth3_cart"]
    cart_parameters = dict(cart_record["selected_hyperparameters"])
    cart = frozen_models.make_estimator("cart", cart_parameters)
    cart.fit(data.continuous_train, data.y_train.to_numpy(dtype=np.uint8))
    cart_validation = cart.predict(data.continuous_validation).astype(np.uint8)
    _assert_validation_prediction(
        name="depth3_cart", observed=cart_validation, record=cart_record
    )
    output["depth3_cart"] = StageBModelPrediction(
        model="depth3_cart",
        representation="continuous",
        parameters=cart_parameters,
        full_parameters=dict(cart_record["selected_full_parameters"]),
        threshold=None,
        selection_procedure="fixed original greedy depth-3 CART; training only",
        validation_prediction=cart_validation,
        index=predictors.index,
        test_prediction=cart.predict(predictors.continuous).astype(np.uint8),
    )

    if set(output) != set(STAGE_B_MODEL_NAMES):
        raise AssertionError("PAL Stage-B model predictions are incomplete.")
    return {name: output[name] for name in STAGE_B_MODEL_NAMES}


def load_pal_test_labels(
    artifact_root: str | Path,
    *,
    expected_index: pd.DatetimeIndex,
    expected_file_sha256: str | None = None,
) -> pd.Series:
    """Load PAL test labels after all pre-label predictions have been frozen."""

    path = Path(artifact_root).expanduser().resolve() / "data" / "features_test.csv"
    if not path.is_file():
        raise DataValidationError(f"Required PAL test-label artifact is missing: {path}")
    if expected_file_sha256 is not None:
        observed = sha256_file(path)
        if observed != expected_file_sha256:
            raise DataValidationError(
                f"PAL test-label file hash changed: {observed} != {expected_file_sha256}."
            )
    frame = pd.read_csv(
        path,
        usecols=["timestamp", "target"],
        parse_dates=["timestamp"],
    ).set_index("timestamp")
    frame.index = pd.DatetimeIndex(frame.index, name="timestamp")
    expected = pd.DatetimeIndex(expected_index, name="timestamp")
    if not frame.index.equals(expected):
        raise DataValidationError("PAL test labels and frozen predictions are misaligned.")
    raw = frame["target"].to_numpy()
    if not np.isfinite(raw).all() or set(np.unique(raw).tolist()) != {0, 1}:
        raise DataValidationError("PAL test labels are not a complete binary outcome.")
    labels = frame["target"].astype(np.uint8)
    _validate_exact_split(frame, "test")
    return labels


def score_stage_b_predictions(
    y_test: pd.Series,
    predictions: Mapping[str, StageBModelPrediction | Sequence[int] | np.ndarray],
) -> list[dict[str, Any]]:
    """Score already frozen predictions without ranking or selecting any model."""

    if not isinstance(y_test.index, pd.DatetimeIndex):
        raise DataValidationError("PAL test labels require a DatetimeIndex.")
    raw_truth = y_test.to_numpy()
    if (
        raw_truth.ndim != 1
        or not np.isfinite(raw_truth).all()
        or set(np.unique(raw_truth).tolist()) != {0, 1}
    ):
        raise DataValidationError("PAL test labels must contain both binary classes.")
    truth = raw_truth.astype(np.uint8)
    rows: list[dict[str, Any]] = []
    for name, value in predictions.items():
        if isinstance(value, StageBModelPrediction):
            if not value.index.equals(y_test.index):
                raise DataValidationError(f"PAL test dates are misaligned for {name}.")
            prediction = value.test_prediction
            representation = value.representation
            parameters = _normalise(value.parameters)
            full_parameters = _normalise(value.full_parameters)
            threshold = value.threshold
            procedure = value.selection_procedure
        else:
            prediction = np.asarray(value)
            representation = "external_frozen_prediction"
            parameters = {}
            full_parameters = {}
            threshold = None
            procedure = "externally frozen before label loading"
        raw_prediction = np.asarray(prediction)
        if (
            raw_prediction.ndim != 1
            or len(raw_prediction) != len(truth)
            or not np.isfinite(raw_prediction).all()
            or not set(np.unique(raw_prediction).tolist()).issubset({0, 1})
        ):
            raise DataValidationError(f"PAL frozen prediction is invalid for {name}.")
        predicted = raw_prediction.astype(np.uint8)
        metrics = frozen_models.metric_record(truth, predicted)
        rows.append(
            {
                "series": PAL_SERIES_ID,
                "model": str(name),
                "representation": representation,
                "selected_hyperparameters": parameters,
                "selected_full_parameters": full_parameters,
                "selected_threshold": threshold,
                "selection_procedure": procedure,
                **{f"test_{key}": value for key, value in metrics.items()},
                "test_prediction_sha256": _array_sha256(predicted, np.uint8),
                "test_labels_used_for_selection": False,
            }
        )
    return rows
