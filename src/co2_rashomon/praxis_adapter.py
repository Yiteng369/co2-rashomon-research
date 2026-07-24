"""Version-checked adapter for the official ``tree-praxis`` package.

The adapter only calls methods documented by the upstream repository. Keeping
these calls in one module prevents the rest of the research pipeline from being
coupled to a rapidly evolving external API.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import random
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd

from .config import PraxisConfig
from .errors import DataValidationError, PraxisUnavailableError


UPSTREAM_PACKAGE = "tree-praxis"
VERIFIED_VERSION = "0.0.30"
# TODO(praxis-runtime): before producing paper results, run the full integration
# path against this pinned binary on the target workstation and archive the
# inspect-praxis output with the experiment metadata.
REQUIRED_METHODS = (
    "fit",
    "count_trees",
    "count_trees_within_mult",
    "get_min_objective",
    "get_tree_objective",
    "get_predictions",
)


@dataclass(frozen=True)
class PraxisRunResult:
    upstream_version: str
    total_enumerated_trees: int
    eligible_trees: int
    evaluated_tree_indices: tuple[int, ...]
    objectives: np.ndarray
    normalized_objectives: np.ndarray
    train_predictions: np.ndarray
    validation_predictions: np.ndarray
    test_predictions: np.ndarray
    minimum_objective: float
    root_objective_histogram: tuple[tuple[int, int], ...]
    internal_objective_bound: int
    leaf_counts: np.ndarray
    used_feature_indices: tuple[tuple[int, ...], ...]
    feature_split_counts: tuple[dict[int, int], ...]
    fit_runtime_seconds: float
    counting_runtime_seconds: float
    extraction_runtime_seconds: float
    training_prediction_runtime_seconds: float
    validation_prediction_runtime_seconds: float
    test_prediction_runtime_seconds: float
    materialization_and_prediction_runtime_seconds: float
    extraction_scope: str
    extraction_selection_mode: str
    path_prediction_checks: tuple[dict[str, Any], ...]
    tree_paths_available: bool
    direct_tree_object_available: bool


def inspect_praxis_installation() -> dict[str, Any]:
    spec = importlib.util.find_spec("praxis")
    if spec is None:
        return {
            "installed": False,
            "distribution": UPSTREAM_PACKAGE,
            "verified_version": VERIFIED_VERSION,
            "install_command": "python -m pip install -e '.[praxis]'",
        }
    try:
        version = importlib.metadata.version(UPSTREAM_PACKAGE)
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"
    return {
        "installed": True,
        "distribution": UPSTREAM_PACKAGE,
        "version": version,
        "verified_version": VERIFIED_VERSION,
        "module_path": spec.origin,
    }


def _as_binary_array(frame: pd.DataFrame, name: str) -> np.ndarray:
    values = frame.to_numpy()
    if values.ndim != 2 or values.shape[1] == 0:
        raise DataValidationError(f"{name} must be a non-empty 2D matrix.")
    if not set(np.unique(values).tolist()).issubset({0, 1}):
        raise DataValidationError(f"{name} must contain only 0/1 values for PRAXIS.")
    return np.ascontiguousarray(values, dtype=np.uint8)


def _selected_indices(total: int, maximum: int, seed: int) -> tuple[int, ...]:
    if total <= maximum:
        return tuple(range(total))
    generator = random.Random(seed)
    sampled = generator.sample(range(1, total), maximum - 1)
    return tuple([0, *sorted(sampled)])


def _distributed_indices(total: int, maximum: int) -> tuple[int, ...]:
    """Select deterministic indices spanning the complete eligible enumeration."""

    if total <= maximum:
        return tuple(range(total))
    indices = np.linspace(0, total - 1, num=maximum, dtype=np.int64)
    unique = tuple(int(value) for value in np.unique(indices))
    if len(unique) != maximum:
        raise DataValidationError(
            "Distributed PRAXIS extraction did not produce the requested unique indices."
        )
    return unique


def describe_extraction_scope(eligible_trees: int, extracted_trees: int) -> str:
    """Label bounded materialisation without overstating subset completeness."""

    if eligible_trees < 1 or extracted_trees < 1:
        raise DataValidationError("Tree counts must be positive when describing extraction scope.")
    if extracted_trees > eligible_trees:
        raise DataValidationError("Extracted tree count cannot exceed the eligible tree count.")
    return "complete_eligible_set" if extracted_trees == eligible_trees else "extracted_subset"


def _validated_predictions(raw: Any, expected_rows: int, label: str) -> np.ndarray:
    array = np.asarray(raw).reshape(-1)
    if len(array) != expected_rows:
        raise DataValidationError(
            f"{label} returned {len(array)} predictions for {expected_rows} rows."
        )
    try:
        numeric = array.astype(float)
    except (TypeError, ValueError) as error:
        raise DataValidationError(f"{label} returned non-numeric predictions.") from error
    if not np.isfinite(numeric).all():
        raise DataValidationError(f"{label} returned NaN or infinite predictions.")
    if not set(np.unique(numeric).tolist()).issubset({0.0, 1.0}):
        raise DataValidationError(f"{label} returned predictions outside binary 0/1 values.")
    return numeric.astype(np.uint8)


def _predict_from_paths(paths: Any, leaf_predictions: Any, x: np.ndarray) -> np.ndarray:
    """Independently reconstruct predictions from PRAXIS root-to-leaf paths."""

    if len(paths) != len(leaf_predictions):
        raise DataValidationError("PRAXIS tree paths and leaf predictions have different lengths.")
    output = np.full(x.shape[0], -1, dtype=np.int16)
    for path, prediction in zip(paths, leaf_predictions, strict=True):
        mask = np.ones(x.shape[0], dtype=bool)
        for signed_feature in path:
            encoded = int(signed_feature)
            if encoded == 0:
                raise DataValidationError("PRAXIS returned an invalid zero signed feature index.")
            feature_index = abs(encoded) - 1
            if feature_index >= x.shape[1]:
                raise DataValidationError(
                    f"PRAXIS path references feature {feature_index}, but X has {x.shape[1]} columns."
                )
            expected = 1 if encoded > 0 else 0
            mask &= x[:, feature_index] == expected
        overlap = mask & (output != -1)
        if overlap.any():
            raise DataValidationError("PRAXIS tree paths overlap for at least one sample.")
        output[mask] = int(prediction)
    if (output == -1).any():
        raise DataValidationError("PRAXIS tree paths do not cover every sample.")
    return _validated_predictions(output, x.shape[0], "path-reconstructed tree")


def _split_counts_from_paths(paths: Any) -> dict[int, int]:
    nodes: dict[tuple[int, ...], int] = {}
    for path in paths:
        encoded_path = tuple(int(value) for value in path)
        for depth, signed_feature in enumerate(encoded_path):
            feature_index = abs(signed_feature) - 1
            prefix = encoded_path[:depth]
            previous = nodes.setdefault(prefix, feature_index)
            if previous != feature_index:
                raise DataValidationError(
                    "PRAXIS paths assign different split features to the same tree node."
                )
    counts: dict[int, int] = {}
    for feature_index in nodes.values():
        counts[feature_index] = counts.get(feature_index, 0) + 1
    return counts


def _path_check_positions(model_count: int, mode: str) -> set[int]:
    if mode == "first_five":
        return set(range(min(5, model_count)))
    if mode == "formal_first_middle_last":
        if model_count < 60:
            return set(range(model_count))
        middle = np.linspace(20, model_count - 21, num=20, dtype=int)
        return set(range(20)) | set(int(value) for value in middle) | set(
            range(model_count - 20, model_count)
        )
    if mode == "formal_full_first_middle_last":
        if model_count < 90:
            return set(range(model_count))
        middle = np.linspace(30, model_count - 31, num=30, dtype=int)
        return set(range(30)) | set(int(value) for value in middle) | set(
            range(model_count - 30, model_count)
        )
    if mode != "first_middle_last":
        raise DataValidationError(f"Unknown path-check mode: {mode}")
    if model_count < 30:
        return set(range(model_count))
    middle = np.linspace(10, model_count - 11, num=10, dtype=int)
    return set(range(10)) | set(int(value) for value in middle) | set(
        range(model_count - 10, model_count)
    )


class PraxisAdapter:
    """Fit PRAXIS and materialize a deterministic, bounded model sample."""

    def __init__(
        self,
        config: PraxisConfig,
        random_seed: int,
        progress_callback: Callable[[str], None] | None = None,
        path_check_mode: str = "first_five",
        selection_mode: str = "seeded_random_with_reference",
    ) -> None:
        self.config = config
        self.random_seed = random_seed
        self.progress_callback = progress_callback
        self.path_check_mode = path_check_mode
        self.selection_mode = selection_mode

    def _progress(self, message: str) -> None:
        if self.progress_callback is not None:
            self.progress_callback(message)

    def _load_class(self) -> tuple[type[Any], str]:
        status = inspect_praxis_installation()
        if not status["installed"]:
            raise PraxisUnavailableError(
                "PRAXIS is not installed. Install the verified optional dependency with "
                "`python -m pip install -e '.[praxis]'`, then rerun."
            )
        module = importlib.import_module("praxis")
        praxis_class = getattr(module, "PRAXIS", None)
        if praxis_class is None:
            raise PraxisUnavailableError(
                "The installed 'praxis' module does not export PRAXIS. "
                "Its API may differ from the verified tree-praxis release."
            )
        version = str(status.get("version", "unknown"))
        if version != VERIFIED_VERSION:
            raise PraxisUnavailableError(
                f"Installed {UPSTREAM_PACKAGE} version is {version!r}; this adapter is pinned and "
                f"verified against {VERIFIED_VERSION}. Install the pinned optional dependency or "
                "review and update the adapter before running research experiments."
            )
        return praxis_class, version

    def fit_generate(
        self,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        x_validation: pd.DataFrame,
        x_test: pd.DataFrame,
        *,
        expected_minimum_objective: float | None = None,
        expected_eligible_bound: int | None = None,
        expected_eligible_trees: int | None = None,
    ) -> PraxisRunResult:
        x_train_array = _as_binary_array(x_train, "x_train")
        x_validation_array = _as_binary_array(x_validation, "x_validation")
        x_test_array = _as_binary_array(x_test, "x_test")
        y_array = np.ascontiguousarray(y_train.to_numpy(), dtype=np.uint8)
        if not set(np.unique(y_array).tolist()).issubset({0, 1}):
            raise DataValidationError("PRAXIS pilot labels must be binary 0/1 values.")

        praxis_class, version = self._load_class()
        model = praxis_class()
        missing_methods = [method for method in REQUIRED_METHODS if not hasattr(model, method)]
        if missing_methods:
            raise PraxisUnavailableError(
                f"Installed PRAXIS is missing required methods {missing_methods}. "
                f"This adapter was verified against tree-praxis=={VERIFIED_VERSION}."
            )

        self._progress(
            f"Starting PRAXIS fit: rows={x_train_array.shape[0]}, "
            f"binary_features={x_train_array.shape[1]}, depth={self.config.depth}, "
            f"lambda={self.config.lambda_reg}, epsilon={self.config.epsilon}."
        )
        fit_started = time.perf_counter()
        model.fit(
            x_train_array,
            y_array,
            lambda_reg=self.config.lambda_reg,
            depth_budget=self.config.depth,
            rashomon_mult=self.config.epsilon,
            lookahead_k=self.config.lookahead_k,
            key_mode=self.config.key_mode,
        )
        fit_runtime = time.perf_counter() - fit_started
        counting_started = time.perf_counter()
        total_trees = int(model.count_trees())
        minimum_objective = float(model.get_min_objective())
        if not hasattr(model, "get_root_histogram"):
            raise PraxisUnavailableError(
                "tree-praxis does not expose get_root_histogram(), which is required to "
                "separate internal and study-defined Rashomon bounds."
            )
        root_histogram = tuple(
            (int(objective), int(count))
            for objective, count in model.get_root_histogram()
        )
        if not root_histogram or sum(count for _, count in root_histogram) != total_trees:
            raise DataValidationError(
                "PRAXIS root objective histogram does not reconcile with count_trees()."
            )
        eligible_trees = int(model.count_trees_within_mult(self.config.epsilon))
        counting_runtime = time.perf_counter() - counting_started
        eligible_bound = round((1.0 + self.config.epsilon) * minimum_objective)
        preflight_differences: list[str] = []
        if (
            expected_minimum_objective is not None
            and minimum_objective != float(expected_minimum_objective)
        ):
            preflight_differences.append(
                f"minimum objective {minimum_objective} != {expected_minimum_objective}"
            )
        if expected_eligible_bound is not None and eligible_bound != expected_eligible_bound:
            preflight_differences.append(
                f"eligible bound {eligible_bound} != {expected_eligible_bound}"
            )
        if expected_eligible_trees is not None and eligible_trees != expected_eligible_trees:
            preflight_differences.append(
                f"eligible tree count {eligible_trees} != {expected_eligible_trees}"
            )
        if preflight_differences:
            raise DataValidationError(
                "PRAXIS count-only reproducibility preflight failed before model "
                f"materialisation: {preflight_differences}"
            )
        if eligible_trees < 1:
            raise PraxisUnavailableError("PRAXIS returned no trees within the requested epsilon.")
        if self.selection_mode == "seeded_random_with_reference":
            indices = _selected_indices(
                eligible_trees, self.config.max_extracted_trees, self.random_seed
            )
        elif self.selection_mode == "distributed_indices":
            indices = _distributed_indices(
                eligible_trees, self.config.max_extracted_trees
            )
        else:
            raise DataValidationError(
                f"Unknown PRAXIS extraction selection mode: {self.selection_mode}"
            )
        scope = describe_extraction_scope(eligible_trees, len(indices))
        self._progress(
            f"PRAXIS fit completed in {fit_runtime:.3f}s; represented={total_trees}, "
            f"eligible={eligible_trees}, extracting={len(indices)}, scope={scope}."
        )

        objectives: list[float] = []
        normalized: list[float] = []
        train_predictions: list[np.ndarray] = []
        validation_predictions: list[np.ndarray] = []
        test_predictions: list[np.ndarray] = []
        leaf_counts: list[int] = []
        used_feature_indices: list[tuple[int, ...]] = []
        path_prediction_checks: list[dict[str, Any]] = []
        feature_split_counts: list[dict[int, int]] = []
        tree_paths_available = hasattr(model, "get_tree_paths")
        positions_to_check = _path_check_positions(len(indices), self.path_check_mode)
        materialization_started = time.perf_counter()
        extraction_runtime = 0.0
        training_prediction_runtime = 0.0
        validation_prediction_runtime = 0.0
        test_prediction_runtime = 0.0
        for sample_position, index in enumerate(indices):
            step_started = time.perf_counter()
            objective, normalized_objective = model.get_tree_objective(index)
            extraction_runtime += time.perf_counter() - step_started
            objectives.append(float(objective))
            normalized.append(float(normalized_objective))
            step_started = time.perf_counter()
            train_prediction = _validated_predictions(
                model.get_predictions(index, x_train_array),
                x_train_array.shape[0],
                f"tree {index} training prediction",
            )
            training_prediction_runtime += time.perf_counter() - step_started
            step_started = time.perf_counter()
            validation_prediction = _validated_predictions(
                model.get_predictions(index, x_validation_array),
                x_validation_array.shape[0],
                f"tree {index} validation prediction",
            )
            validation_prediction_runtime += time.perf_counter() - step_started
            step_started = time.perf_counter()
            test_prediction = _validated_predictions(
                model.get_predictions(index, x_test_array),
                x_test_array.shape[0],
                f"tree {index} test prediction",
            )
            test_prediction_runtime += time.perf_counter() - step_started
            train_predictions.append(train_prediction)
            validation_predictions.append(validation_prediction)
            test_predictions.append(test_prediction)

            if tree_paths_available:
                step_started = time.perf_counter()
                paths, leaf_predictions = model.get_tree_paths(index)
                leaf_counts.append(len(paths))
                used_feature_indices.append(
                    tuple(sorted({abs(int(value)) - 1 for path in paths for value in path}))
                )
                feature_split_counts.append(_split_counts_from_paths(paths))
                if sample_position in positions_to_check:
                    validation_from_paths = _predict_from_paths(
                        paths, leaf_predictions, x_validation_array
                    )
                    test_from_paths = _predict_from_paths(paths, leaf_predictions, x_test_array)
                    path_prediction_checks.append(
                        {
                            "sample_position": sample_position,
                            "praxis_tree_index": index,
                            "validation_exact_match": bool(
                                np.array_equal(validation_from_paths, validation_prediction)
                            ),
                            "test_exact_match": bool(
                                np.array_equal(test_from_paths, test_prediction)
                            ),
                        }
                    )
                extraction_runtime += time.perf_counter() - step_started
            else:
                leaf_counts.append(-1)
                used_feature_indices.append(())
                feature_split_counts.append({})
            if (sample_position + 1) % 100 == 0 or sample_position + 1 == len(indices):
                self._progress(f"Extracted {sample_position + 1}/{len(indices)} PRAXIS trees.")
        materialization_runtime = time.perf_counter() - materialization_started

        if path_prediction_checks and not all(
            item["validation_exact_match"] and item["test_exact_match"]
            for item in path_prediction_checks
        ):
            raise DataValidationError(
                "Adapter predictions do not match independent PRAXIS path reconstruction."
            )

        return PraxisRunResult(
            upstream_version=version,
            total_enumerated_trees=total_trees,
            eligible_trees=eligible_trees,
            evaluated_tree_indices=indices,
            objectives=np.asarray(objectives, dtype=float),
            normalized_objectives=np.asarray(normalized, dtype=float),
            train_predictions=np.vstack(train_predictions),
            validation_predictions=np.vstack(validation_predictions),
            test_predictions=np.vstack(test_predictions),
            minimum_objective=minimum_objective,
            root_objective_histogram=root_histogram,
            internal_objective_bound=max(objective for objective, _ in root_histogram),
            leaf_counts=np.asarray(leaf_counts, dtype=int),
            used_feature_indices=tuple(used_feature_indices),
            feature_split_counts=tuple(feature_split_counts),
            fit_runtime_seconds=float(fit_runtime),
            counting_runtime_seconds=float(counting_runtime),
            extraction_runtime_seconds=float(extraction_runtime),
            training_prediction_runtime_seconds=float(training_prediction_runtime),
            validation_prediction_runtime_seconds=float(validation_prediction_runtime),
            test_prediction_runtime_seconds=float(test_prediction_runtime),
            materialization_and_prediction_runtime_seconds=float(materialization_runtime),
            extraction_scope=scope,
            extraction_selection_mode=self.selection_mode,
            path_prediction_checks=tuple(path_prediction_checks),
            tree_paths_available=tree_paths_available,
            direct_tree_object_available=False,
        )
