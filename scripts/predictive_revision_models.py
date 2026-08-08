"""Leakage-safe model helpers for the predictive-performance revision.

This module is intentionally development-only.  It reads the frozen training
and validation artifacts, performs chronological model selection, and returns
in-memory results.  It has no final-test reader, command-line entry point, or
file-writing code.  A separate driver must freeze its selection before final
evaluation.

The continuous representation consists of the 45 original engineered
features.  For binary cross-validation, :class:`TrainingQuantileBinarizer` is
fitted independently on every fold's fitting rows.  The binarizer fitted on
the complete outer training partition is used only for the final refit, after
being checked against the frozen 112-column artifacts.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from co2_rashomon.baselines import binary_metrics
from co2_rashomon.binarization import TrainingQuantileBinarizer
from co2_rashomon.errors import DataValidationError

try:
    from scripts.run_model_adequacy_mhd24 import (
        feature_columns as _safe_feature_columns,
        read_binary_frame as _safe_read_binary_frame,
        read_feature_frame as _safe_read_feature_frame,
    )
except ModuleNotFoundError as error:  # Support imports from a directly-run sibling driver.
    if error.name not in {"scripts", "scripts.run_model_adequacy_mhd24"}:
        raise
    from run_model_adequacy_mhd24 import (  # type: ignore[no-redef]
        feature_columns as _safe_feature_columns,
        read_binary_frame as _safe_read_binary_frame,
        read_feature_frame as _safe_read_feature_frame,
    )


RANDOM_SEED = 42
CV_SPLITS = 4
PURGE_DAYS = 30
BINARY_QUANTILES = (0.2, 0.4, 0.6, 0.8)
EXPECTED_CONTINUOUS_FEATURES = 45
EXPECTED_BINARY_FEATURES = 112
REPRESENTATIONS = ("continuous", "binary")
MODEL_NAMES = (
    "logistic_regression",
    "random_forest",
    "extra_trees",
    "hist_gradient_boosting",
    "gradient_boosting",
    "cart",
)
THRESHOLD_GRID = tuple(value / 100.0 for value in range(20, 81))


# Candidate order is also the deterministic exact-tie order.  Simpler or more
# regularized candidates are deliberately listed before more flexible ones.
MODEL_GRIDS: dict[str, tuple[dict[str, Any], ...]] = {
    "logistic_regression": tuple(
        {"C": c_value, "class_weight": class_weight}
        for c_value in (0.01, 0.1, 1.0, 10.0)
        for class_weight in (None, "balanced")
    ),
    "random_forest": tuple(
        {"max_features": max_features, "min_samples_leaf": minimum_leaf}
        for max_features in ("sqrt", 0.5)
        for minimum_leaf in (20, 10, 1)
    ),
    "extra_trees": tuple(
        {"max_features": max_features, "min_samples_leaf": minimum_leaf}
        for max_features in ("sqrt", 0.5)
        for minimum_leaf in (20, 10, 1)
    ),
    "hist_gradient_boosting": tuple(
        {
            "learning_rate": learning_rate,
            "max_iter": maximum_iterations,
            "max_leaf_nodes": maximum_leaves,
            "min_samples_leaf": minimum_leaf,
        }
        for learning_rate, maximum_iterations in ((0.1, 100), (0.03, 300))
        for maximum_leaves in (7, 15)
        for minimum_leaf in (30, 10)
    ),
    "gradient_boosting": tuple(
        {
            "learning_rate": learning_rate,
            "n_estimators": estimator_count,
            "max_depth": maximum_depth,
            "min_samples_leaf": minimum_leaf,
        }
        for learning_rate, estimator_count in ((0.1, 100), (0.03, 300))
        for maximum_depth in (1, 3)
        for minimum_leaf in (20, 5)
    ),
    "cart": tuple(
        {"max_depth": 3, "min_samples_leaf": minimum_leaf}
        for minimum_leaf in (20, 5, 1)
    ),
}

CART_CAPACITY_GRID = tuple(
    {"max_depth": maximum_depth, "min_samples_leaf": minimum_leaf}
    for maximum_depth in (3, 4, 5, 6)
    for minimum_leaf in (30, 20, 10, 5)
)


@dataclass(frozen=True)
class DevelopmentData:
    """Frozen training/validation data for one MHD series."""

    series_id: str
    artifact_root: Path
    train_frame: pd.DataFrame
    validation_frame: pd.DataFrame
    continuous_train: pd.DataFrame
    continuous_validation: pd.DataFrame
    binary_train: pd.DataFrame
    binary_validation: pd.DataFrame
    y_train: pd.Series
    y_validation: pd.Series
    folds: tuple[tuple[np.ndarray, np.ndarray], ...]
    outer_binarization_manifest: dict[str, Any]


@dataclass(frozen=True)
class PreparedFold:
    """One representation-specific inner chronological fold."""

    fold_number: int
    fit_positions: np.ndarray
    validation_positions: np.ndarray
    x_fit: pd.DataFrame
    x_validation: pd.DataFrame
    y_fit: pd.Series
    y_validation: pd.Series
    binary_feature_count: int | None


@dataclass(frozen=True)
class TunedModelResult:
    """Selected CV model and its untouched outer-validation evaluation."""

    series_id: str
    representation: str
    model: str
    estimator: Any
    selected_candidate_position: int
    selected_hyperparameters: dict[str, Any]
    selected_full_parameters: dict[str, Any]
    cv_fold_balanced_accuracy: tuple[float, ...]
    cv_mean_balanced_accuracy: float
    cv_std_balanced_accuracy: float
    validation_positive_probabilities: np.ndarray
    validation_default_prediction: np.ndarray
    validation_metrics: dict[str, float]
    candidate_results: tuple[dict[str, Any], ...]
    cv_preprocessing_runtime_seconds: float
    cv_runtime_seconds: float
    outer_fit_runtime_seconds: float
    validation_probability_runtime_seconds: float
    total_runtime_seconds: float
    feature_count: int

    def as_record(self, *, include_validation_probabilities: bool = True) -> dict[str, Any]:
        """Return a CSV-friendly record without writing it."""

        record: dict[str, Any] = {
            "series": self.series_id,
            "representation": self.representation,
            "model": self.model,
            "feature_count": self.feature_count,
            "selected_candidate_position": self.selected_candidate_position,
            "selected_hyperparameters_json": _json_dumps(self.selected_hyperparameters),
            "selected_full_parameters_json": _json_dumps(self.selected_full_parameters),
            "cv_fold_balanced_accuracy_json": _json_dumps(
                self.cv_fold_balanced_accuracy
            ),
            "cv_mean_balanced_accuracy": self.cv_mean_balanced_accuracy,
            "cv_std_balanced_accuracy": self.cv_std_balanced_accuracy,
            "validation_default_threshold": 0.5,
            **{
                f"validation_{name}": value
                for name, value in self.validation_metrics.items()
            },
            "candidate_results_json": _json_dumps(self.candidate_results),
            "cv_preprocessing_runtime_seconds": self.cv_preprocessing_runtime_seconds,
            "cv_runtime_seconds": self.cv_runtime_seconds,
            "outer_fit_runtime_seconds": self.outer_fit_runtime_seconds,
            "validation_probability_runtime_seconds": (
                self.validation_probability_runtime_seconds
            ),
            "total_runtime_seconds": self.total_runtime_seconds,
            "selection_used_training_cv_only": True,
            "final_test_accessed": False,
        }
        if include_validation_probabilities:
            record["validation_positive_probabilities_json"] = _json_dumps(
                self.validation_positive_probabilities
            )
        return record


@dataclass(frozen=True)
class ThresholdSelection:
    """Validation-only decision-threshold search result."""

    selected_threshold: float
    default_metrics: dict[str, float]
    selected_metrics: dict[str, float]
    candidate_results: tuple[dict[str, Any], ...]
    tied_best_threshold_count: int

    def as_record(self) -> dict[str, Any]:
        return {
            "threshold_grid_start": THRESHOLD_GRID[0],
            "threshold_grid_end": THRESHOLD_GRID[-1],
            "threshold_grid_step": 0.01,
            "default_threshold": 0.5,
            **{f"default_validation_{key}": value for key, value in self.default_metrics.items()},
            "selected_threshold": self.selected_threshold,
            **{f"tuned_validation_{key}": value for key, value in self.selected_metrics.items()},
            "validation_balanced_accuracy_gain": (
                self.selected_metrics["balanced_accuracy"]
                - self.default_metrics["balanced_accuracy"]
            ),
            "tied_best_threshold_count": self.tied_best_threshold_count,
            "threshold_tie_rule": "maximum BA; closest to 0.50; lower threshold",
            "candidate_results_json": _json_dumps(self.candidate_results),
            "selection_used_validation_only": True,
            "final_test_accessed": False,
        }


@dataclass(frozen=True)
class CartCapacityScreeningResult:
    """All 16 prespecified CART-capacity candidates for one representation."""

    series_id: str
    representation: str
    selected_candidate_position_by_cv: int
    candidate_results: tuple[dict[str, Any], ...]
    cv_preprocessing_runtime_seconds: float
    total_runtime_seconds: float

    def as_records(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for candidate in self.candidate_results:
            record = dict(candidate)
            record.update(
                {
                    "series": self.series_id,
                    "representation": self.representation,
                    "candidate_family": "cart",
                    "selected_by_training_cv": (
                        int(candidate["candidate_position"])
                        == self.selected_candidate_position_by_cv
                    ),
                    "cv_preprocessing_runtime_seconds": (
                        self.cv_preprocessing_runtime_seconds
                    ),
                    "screening_total_runtime_seconds": self.total_runtime_seconds,
                    "final_test_accessed": False,
                }
            )
            records.append(record)
        return records


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable.")


def _json_dumps(value: Any) -> str:
    return json.dumps(
        value,
        default=_json_default,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def metric_record(
    y_true: pd.Series | np.ndarray, prediction: pd.Series | np.ndarray
) -> dict[str, float]:
    """Return the study's four binary metrics without side effects."""

    truth = np.asarray(y_true, dtype=np.uint8)
    predicted = np.asarray(prediction, dtype=np.uint8)
    if truth.ndim != 1 or predicted.ndim != 1 or len(truth) != len(predicted):
        raise DataValidationError("Metric inputs must be aligned one-dimensional arrays.")
    if not set(np.unique(truth).tolist()).issubset({0, 1}):
        raise DataValidationError("Metric truth contains values outside 0/1.")
    if not set(np.unique(predicted).tolist()).issubset({0, 1}):
        raise DataValidationError("Metric predictions contain values outside 0/1.")
    return binary_metrics(truth, predicted)


def predict_at_threshold(scores: Sequence[float] | np.ndarray, threshold: float) -> np.ndarray:
    """Classify a positive-class score with a documented positive tie."""

    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise DataValidationError("Prediction scores must be a finite one-dimensional array.")
    if not 0.0 <= threshold <= 1.0:
        raise DataValidationError("A probability threshold must lie in [0, 1].")
    return (values >= float(threshold)).astype(np.uint8)


def positive_class_probability(estimator: Any, frame: pd.DataFrame) -> np.ndarray:
    """Extract the class-1 probability from a fitted sklearn classifier."""

    if not hasattr(estimator, "predict_proba"):
        raise DataValidationError(
            f"{type(estimator).__name__} does not expose predict_proba()."
        )
    probabilities = np.asarray(estimator.predict_proba(frame), dtype=float)
    classes = np.asarray(estimator.classes_)
    positive_positions = np.flatnonzero(classes == 1)
    if probabilities.ndim != 2 or len(positive_positions) != 1:
        raise DataValidationError("Classifier does not expose a unique positive class.")
    scores = probabilities[:, int(positive_positions[0])]
    if len(scores) != len(frame) or not np.isfinite(scores).all():
        raise DataValidationError("Classifier returned invalid positive-class probabilities.")
    if np.any((scores < 0.0) | (scores > 1.0)):
        raise DataValidationError("Classifier returned probabilities outside [0, 1].")
    return scores


def expanding_purged_folds(
    index: pd.DatetimeIndex,
    *,
    n_splits: int = CV_SPLITS,
    purge_days: int = PURGE_DAYS,
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Build expanding folds with a dynamic block and a calendar-day purge."""

    if not isinstance(index, pd.DatetimeIndex):
        raise DataValidationError("Chronological CV requires a DatetimeIndex.")
    if index.has_duplicates or not index.is_monotonic_increasing:
        raise DataValidationError("Chronological CV dates must be unique and increasing.")
    if n_splits != 4:
        raise DataValidationError("The frozen revision protocol requires exactly four folds.")
    if purge_days != 30:
        raise DataValidationError("The frozen revision protocol requires a 30-day purge.")
    block = len(index) // (n_splits + 1)
    first_validation = len(index) - n_splits * block
    if block < 1 or first_validation < 1:
        raise DataValidationError("Training data are too short for four expanding folds.")

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    purge = pd.Timedelta(days=purge_days)
    for fold_number in range(n_splits):
        validation_start = first_validation + fold_number * block
        validation_stop = validation_start + block
        fit_positions = np.arange(validation_start, dtype=int)
        raw_validation = np.arange(validation_start, validation_stop, dtype=int)
        fit_end = index[fit_positions[-1]]
        validation_positions = raw_validation[index[raw_validation] > fit_end + purge]
        if not len(validation_positions):
            raise DataValidationError(
                f"Chronological fold {fold_number + 1} is empty after the purge."
            )
        if not index[validation_positions[0]] > fit_end + purge:
            raise AssertionError("The strict calendar purge was not enforced.")
        folds.append((fit_positions, validation_positions))
    return tuple(folds)


def load_development_data(
    artifact_root: str | Path,
    *,
    series_id: str,
    quantiles: tuple[float, ...] = BINARY_QUANTILES,
) -> DevelopmentData:
    """Load only frozen training/validation artifacts and verify both representations."""

    if tuple(float(value) for value in quantiles) != BINARY_QUANTILES:
        raise DataValidationError(
            "The frozen binary representation requires quantiles (0.2, 0.4, 0.6, 0.8)."
        )
    root = Path(artifact_root).expanduser().resolve()
    train = _safe_read_feature_frame(root, "train")
    validation = _safe_read_feature_frame(root, "validation")
    columns = _safe_feature_columns(train)
    if len(columns) != EXPECTED_CONTINUOUS_FEATURES:
        raise DataValidationError(
            f"Expected {EXPECTED_CONTINUOUS_FEATURES} continuous features; found {len(columns)}."
        )
    if _safe_feature_columns(validation) != columns:
        raise DataValidationError("Training and validation continuous columns differ.")

    continuous_train = train.loc[:, columns].copy()
    continuous_validation = validation.loc[:, columns].copy()
    binary_train = _safe_read_binary_frame(root, "train", train.index)
    binary_validation = _safe_read_binary_frame(root, "validation", validation.index)
    if list(binary_train.columns) != list(binary_validation.columns):
        raise DataValidationError("Training and validation binary columns differ.")
    if binary_train.shape[1] != EXPECTED_BINARY_FEATURES:
        raise DataValidationError(
            f"Expected {EXPECTED_BINARY_FEATURES} frozen binary features; "
            f"found {binary_train.shape[1]}."
        )

    outer_binarizer = TrainingQuantileBinarizer(quantiles)
    rebuilt_train = outer_binarizer.fit_transform(continuous_train)
    rebuilt_validation = outer_binarizer.transform(continuous_validation)
    if not rebuilt_train.equals(binary_train):
        raise DataValidationError(
            "A full-outer-training binarizer does not exactly recreate binary_train.csv."
        )
    if not rebuilt_validation.equals(binary_validation):
        raise DataValidationError(
            "The verified full-outer-training binarizer does not recreate binary_validation.csv."
        )

    y_train = train["target"].astype(np.uint8).copy()
    y_validation = validation["target"].astype(np.uint8).copy()
    folds = expanding_purged_folds(pd.DatetimeIndex(train.index))
    for fold_number, (fit_positions, score_positions) in enumerate(folds, 1):
        if y_train.iloc[fit_positions].nunique() != 2:
            raise DataValidationError(f"Fold {fold_number} fitting rows lack both classes.")
        if y_train.iloc[score_positions].nunique() != 2:
            raise DataValidationError(f"Fold {fold_number} validation rows lack both classes.")

    return DevelopmentData(
        series_id=str(series_id),
        artifact_root=root,
        train_frame=train,
        validation_frame=validation,
        continuous_train=continuous_train,
        continuous_validation=continuous_validation,
        binary_train=binary_train,
        binary_validation=binary_validation,
        y_train=y_train,
        y_validation=y_validation,
        folds=folds,
        outer_binarization_manifest=outer_binarizer.manifest(),
    )


def prepare_representation_folds(
    data: DevelopmentData, representation: str
) -> tuple[tuple[PreparedFold, ...], float]:
    """Create fold matrices, fitting binary preprocessing within each fold."""

    _validate_representation(representation)
    started = time.perf_counter()
    folds: list[PreparedFold] = []
    for fold_number, (fit_positions, validation_positions) in enumerate(data.folds, 1):
        if representation == "continuous":
            x_fit = data.continuous_train.iloc[fit_positions].copy()
            x_validation = data.continuous_train.iloc[validation_positions].copy()
            binary_feature_count = None
        else:
            binarizer = TrainingQuantileBinarizer(BINARY_QUANTILES)
            x_fit = binarizer.fit_transform(
                data.continuous_train.iloc[fit_positions]
            )
            x_validation = binarizer.transform(
                data.continuous_train.iloc[validation_positions]
            )
            binary_feature_count = x_fit.shape[1]
            if list(x_fit.columns) != list(x_validation.columns):
                raise AssertionError("Fold-local binary columns are not aligned.")
        folds.append(
            PreparedFold(
                fold_number=fold_number,
                fit_positions=fit_positions,
                validation_positions=validation_positions,
                x_fit=x_fit,
                x_validation=x_validation,
                y_fit=data.y_train.iloc[fit_positions],
                y_validation=data.y_train.iloc[validation_positions],
                binary_feature_count=binary_feature_count,
            )
        )
    return tuple(folds), float(time.perf_counter() - started)


def representation_outer_matrices(
    data: DevelopmentData, representation: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return verified final-refit matrices for one representation."""

    _validate_representation(representation)
    if representation == "continuous":
        return data.continuous_train, data.continuous_validation
    return data.binary_train, data.binary_validation


def _validate_representation(representation: str) -> None:
    if representation not in REPRESENTATIONS:
        raise DataValidationError(
            f"Unknown representation {representation!r}; expected {REPRESENTATIONS}."
        )


def model_grid(model: str) -> tuple[dict[str, Any], ...]:
    """Return a defensive copy of a frozen compact model grid."""

    if model not in MODEL_GRIDS:
        raise DataValidationError(f"Unknown predictive benchmark model: {model}")
    return tuple(dict(parameters) for parameters in MODEL_GRIDS[model])


def full_model_parameters(model: str, parameters: Mapping[str, Any]) -> dict[str, Any]:
    """Expand searched parameters with fixed estimator settings for reporting."""

    searched = dict(parameters)
    fixed: dict[str, Any]
    if model == "logistic_regression":
        fixed = {
            "standard_scaler": True,
            "solver": "lbfgs",
            "max_iter": 2_000,
            "random_state": RANDOM_SEED,
        }
    elif model == "random_forest":
        fixed = {
            "n_estimators": 300,
            "criterion": "gini",
            "max_depth": None,
            "min_samples_split": 2,
            "bootstrap": True,
            "class_weight": None,
            "random_state": RANDOM_SEED,
            "n_jobs": 1,
        }
    elif model == "extra_trees":
        fixed = {
            "n_estimators": 300,
            "criterion": "gini",
            "max_depth": None,
            "min_samples_split": 2,
            "bootstrap": False,
            "class_weight": None,
            "random_state": RANDOM_SEED,
            "n_jobs": 1,
        }
    elif model == "hist_gradient_boosting":
        fixed = {
            "l2_regularization": 0.0,
            "early_stopping": False,
            "random_state": RANDOM_SEED,
        }
    elif model == "gradient_boosting":
        fixed = {
            "loss": "log_loss",
            "subsample": 1.0,
            "random_state": RANDOM_SEED,
        }
    elif model == "cart":
        fixed = {
            "criterion": "gini",
            "min_samples_split": 2,
            "ccp_alpha": 0.0,
            "random_state": RANDOM_SEED,
        }
    else:
        raise DataValidationError(f"Unknown predictive benchmark model: {model}")
    return {**fixed, **searched}


def make_estimator(model: str, parameters: Mapping[str, Any]) -> Any:
    """Instantiate one deterministic estimator from a frozen candidate."""

    values = dict(parameters)
    if model == "logistic_regression":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=float(values["C"]),
                class_weight=values["class_weight"],
                solver="lbfgs",
                max_iter=2_000,
                random_state=RANDOM_SEED,
            ),
        )
    if model == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            criterion="gini",
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=int(values["min_samples_leaf"]),
            max_features=values["max_features"],
            bootstrap=True,
            class_weight=None,
            random_state=RANDOM_SEED,
            n_jobs=1,
        )
    if model == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=300,
            criterion="gini",
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=int(values["min_samples_leaf"]),
            max_features=values["max_features"],
            bootstrap=False,
            class_weight=None,
            random_state=RANDOM_SEED,
            n_jobs=1,
        )
    if model == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            learning_rate=float(values["learning_rate"]),
            max_iter=int(values["max_iter"]),
            max_leaf_nodes=int(values["max_leaf_nodes"]),
            min_samples_leaf=int(values["min_samples_leaf"]),
            l2_regularization=0.0,
            early_stopping=False,
            random_state=RANDOM_SEED,
        )
    if model == "gradient_boosting":
        return GradientBoostingClassifier(
            loss="log_loss",
            learning_rate=float(values["learning_rate"]),
            n_estimators=int(values["n_estimators"]),
            subsample=1.0,
            max_depth=int(values["max_depth"]),
            min_samples_leaf=int(values["min_samples_leaf"]),
            random_state=RANDOM_SEED,
        )
    if model == "cart":
        return DecisionTreeClassifier(
            criterion="gini",
            max_depth=int(values["max_depth"]),
            min_samples_split=2,
            min_samples_leaf=int(values["min_samples_leaf"]),
            ccp_alpha=0.0,
            random_state=RANDOM_SEED,
        )
    raise DataValidationError(f"Unknown predictive benchmark model: {model}")


def _evaluate_candidate_cv(
    model: str,
    parameters: Mapping[str, Any],
    folds: Sequence[PreparedFold],
) -> tuple[tuple[float, ...], float]:
    started = time.perf_counter()
    scores: list[float] = []
    for fold in folds:
        estimator = make_estimator(model, parameters)
        estimator.fit(fold.x_fit, fold.y_fit.to_numpy(dtype=np.uint8))
        probabilities = positive_class_probability(estimator, fold.x_validation)
        prediction = predict_at_threshold(probabilities, 0.5)
        scores.append(
            metric_record(fold.y_validation, prediction)["balanced_accuracy"]
        )
    return tuple(scores), float(time.perf_counter() - started)


def select_best_mean_ba(
    candidate_results: Sequence[Mapping[str, Any]], *, tolerance: float = 1e-12
) -> int:
    """Select maximum mean CV BA, retaining grid order for numerical ties."""

    if not candidate_results:
        raise DataValidationError("Cannot select from an empty candidate set.")
    best_position = 0
    best_score = float(candidate_results[0]["cv_mean_balanced_accuracy"])
    for position, candidate in enumerate(candidate_results[1:], start=1):
        score = float(candidate["cv_mean_balanced_accuracy"])
        if score > best_score + tolerance:
            best_position = position
            best_score = score
    return best_position


def tune_model(
    data: DevelopmentData,
    *,
    representation: str,
    model: str,
    candidates: Iterable[Mapping[str, Any]] | None = None,
    prepared_folds: Sequence[PreparedFold] | None = None,
    cv_preprocessing_runtime_seconds: float | None = None,
) -> TunedModelResult:
    """Tune one model by inner-CV BA and evaluate outer validation once."""

    _validate_representation(representation)
    if model not in MODEL_NAMES:
        raise DataValidationError(f"Unknown predictive benchmark model: {model}")
    total_started = time.perf_counter()
    if prepared_folds is None:
        prepared_folds, preprocessing_runtime = prepare_representation_folds(
            data, representation
        )
    else:
        preprocessing_runtime = float(cv_preprocessing_runtime_seconds or 0.0)
    grid = tuple(dict(item) for item in (candidates or model_grid(model)))
    if not grid:
        raise DataValidationError(f"The {model} candidate grid is empty.")

    candidate_results: list[dict[str, Any]] = []
    cv_started = time.perf_counter()
    for candidate_position, parameters in enumerate(grid):
        fold_scores, candidate_runtime = _evaluate_candidate_cv(
            model, parameters, prepared_folds
        )
        candidate_results.append(
            {
                "candidate_position": candidate_position,
                "hyperparameters": dict(parameters),
                "full_parameters": full_model_parameters(model, parameters),
                "fold_balanced_accuracy": fold_scores,
                "fold_binary_feature_counts": tuple(
                    fold.binary_feature_count for fold in prepared_folds
                ),
                "cv_mean_balanced_accuracy": float(np.mean(fold_scores)),
                "cv_std_balanced_accuracy": float(np.std(fold_scores, ddof=0)),
                "cv_runtime_seconds": candidate_runtime,
            }
        )
    cv_runtime = float(time.perf_counter() - cv_started)
    selected_position = select_best_mean_ba(candidate_results)
    selected = candidate_results[selected_position]
    selected_parameters = dict(selected["hyperparameters"])

    x_train, x_validation = representation_outer_matrices(data, representation)
    estimator = make_estimator(model, selected_parameters)
    fit_started = time.perf_counter()
    estimator.fit(x_train, data.y_train.to_numpy(dtype=np.uint8))
    fit_runtime = float(time.perf_counter() - fit_started)
    probability_started = time.perf_counter()
    validation_probabilities = positive_class_probability(estimator, x_validation)
    probability_runtime = float(time.perf_counter() - probability_started)
    validation_prediction = predict_at_threshold(validation_probabilities, 0.5)
    validation_metrics = metric_record(data.y_validation, validation_prediction)

    return TunedModelResult(
        series_id=data.series_id,
        representation=representation,
        model=model,
        estimator=estimator,
        selected_candidate_position=selected_position,
        selected_hyperparameters=selected_parameters,
        selected_full_parameters=full_model_parameters(model, selected_parameters),
        cv_fold_balanced_accuracy=tuple(selected["fold_balanced_accuracy"]),
        cv_mean_balanced_accuracy=float(selected["cv_mean_balanced_accuracy"]),
        cv_std_balanced_accuracy=float(selected["cv_std_balanced_accuracy"]),
        validation_positive_probabilities=validation_probabilities,
        validation_default_prediction=validation_prediction,
        validation_metrics=validation_metrics,
        candidate_results=tuple(candidate_results),
        cv_preprocessing_runtime_seconds=preprocessing_runtime,
        cv_runtime_seconds=cv_runtime,
        outer_fit_runtime_seconds=fit_runtime,
        validation_probability_runtime_seconds=probability_runtime,
        total_runtime_seconds=float(time.perf_counter() - total_started),
        feature_count=x_train.shape[1],
    )


def tune_all_models(data: DevelopmentData) -> tuple[TunedModelResult, ...]:
    """Run every frozen model grid on both representations, without final-test access."""

    results: list[TunedModelResult] = []
    for representation in REPRESENTATIONS:
        folds, preprocessing_runtime = prepare_representation_folds(data, representation)
        for model in MODEL_NAMES:
            results.append(
                tune_model(
                    data,
                    representation=representation,
                    model=model,
                    prepared_folds=folds,
                    cv_preprocessing_runtime_seconds=preprocessing_runtime,
                )
            )
    return tuple(results)


def select_validation_threshold(
    y_validation: pd.Series | np.ndarray,
    positive_probabilities: Sequence[float] | np.ndarray,
    *,
    thresholds: Sequence[float] = THRESHOLD_GRID,
    tolerance: float = 1e-12,
) -> ThresholdSelection:
    """Select a restrained validation threshold with the frozen tie rules."""

    truth = np.asarray(y_validation, dtype=np.uint8)
    scores = np.asarray(positive_probabilities, dtype=float)
    if len(truth) != len(scores):
        raise DataValidationError("Validation labels and probabilities are misaligned.")
    ordered_thresholds = tuple(float(value) for value in thresholds)
    if ordered_thresholds != THRESHOLD_GRID:
        raise DataValidationError(
            "The frozen threshold grid must be 0.20 through 0.80 by 0.01."
        )

    candidates: list[dict[str, Any]] = []
    for threshold in ordered_thresholds:
        metrics = metric_record(truth, predict_at_threshold(scores, threshold))
        candidates.append({"threshold": threshold, **metrics})
    maximum_ba = max(float(item["balanced_accuracy"]) for item in candidates)
    tied = [
        item
        for item in candidates
        if abs(float(item["balanced_accuracy"]) - maximum_ba) <= tolerance
    ]
    selected = min(
        tied,
        key=lambda item: (abs(float(item["threshold"]) - 0.5), float(item["threshold"])),
    )
    default = next(item for item in candidates if np.isclose(item["threshold"], 0.5))
    return ThresholdSelection(
        selected_threshold=float(selected["threshold"]),
        default_metrics={
            key: float(default[key])
            for key in ("accuracy", "balanced_accuracy", "f1", "mcc")
        },
        selected_metrics={
            key: float(selected[key])
            for key in ("accuracy", "balanced_accuracy", "f1", "mcc")
        },
        candidate_results=tuple(candidates),
        tied_best_threshold_count=len(tied),
    )


def screen_cart_capacity(
    data: DevelopmentData,
    *,
    representation: str,
) -> CartCapacityScreeningResult:
    """Evaluate the prespecified 4x4 CART capacity grid without final-test access."""

    _validate_representation(representation)
    total_started = time.perf_counter()
    folds, preprocessing_runtime = prepare_representation_folds(data, representation)
    x_train, x_validation = representation_outer_matrices(data, representation)
    records: list[dict[str, Any]] = []
    for candidate_position, parameters in enumerate(CART_CAPACITY_GRID):
        fold_scores, cv_runtime = _evaluate_candidate_cv("cart", parameters, folds)
        estimator = make_estimator("cart", parameters)
        fit_started = time.perf_counter()
        estimator.fit(x_train, data.y_train.to_numpy(dtype=np.uint8))
        fit_runtime = float(time.perf_counter() - fit_started)
        probability_started = time.perf_counter()
        probabilities = positive_class_probability(estimator, x_validation)
        probability_runtime = float(time.perf_counter() - probability_started)
        validation_metrics = metric_record(
            data.y_validation, predict_at_threshold(probabilities, 0.5)
        )
        records.append(
            {
                "candidate_position": candidate_position,
                "max_depth": int(parameters["max_depth"]),
                "min_samples_leaf": int(parameters["min_samples_leaf"]),
                "full_parameters_json": _json_dumps(
                    full_model_parameters("cart", parameters)
                ),
                "cv_fold_balanced_accuracy_json": _json_dumps(fold_scores),
                "cv_mean_balanced_accuracy": float(np.mean(fold_scores)),
                "cv_std_balanced_accuracy": float(np.std(fold_scores, ddof=0)),
                **{
                    f"validation_{key}": value
                    for key, value in validation_metrics.items()
                },
                "cv_runtime_seconds": cv_runtime,
                "outer_fit_runtime_seconds": fit_runtime,
                "validation_probability_runtime_seconds": probability_runtime,
                "selection_used_training_and_validation_only": True,
            }
        )
    selected_position = select_best_mean_ba(records)
    return CartCapacityScreeningResult(
        series_id=data.series_id,
        representation=representation,
        selected_candidate_position_by_cv=selected_position,
        candidate_results=tuple(records),
        cv_preprocessing_runtime_seconds=preprocessing_runtime,
        total_runtime_seconds=float(time.perf_counter() - total_started),
    )
