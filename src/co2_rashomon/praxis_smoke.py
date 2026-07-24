"""Safety-focused reporting for the authorised depth-2 PRAXIS smoke run."""

from __future__ import annotations

import hashlib
import json
import resource
import sys
import time
import traceback
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .baselines import BaselineResult, binary_metrics
from .config import ExperimentConfig
from .errors import DataValidationError
from .instability import functional_deduplicate, point_instability
from .praxis_adapter import PraxisAdapter
from .utils import write_json


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _append_progress(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"{_utc_now()} {message}\n")


def _peak_rss_bytes() -> int:
    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return raw if sys.platform == "darwin" else raw * 1024


def _prediction_hash(prediction: np.ndarray) -> str:
    values = np.ascontiguousarray(prediction, dtype=np.uint8)
    return hashlib.sha256(values.tobytes()).hexdigest()


def _validate_alignment(
    frame: pd.DataFrame,
    target: pd.Series,
    binary: pd.DataFrame,
    split_name: str,
) -> None:
    if not frame.index.equals(target.index) or not frame.index.equals(binary.index):
        raise DataValidationError(
            f"{split_name} frame, target, and binary feature dates do not align exactly."
        )
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise DataValidationError(f"{split_name} dates must be unique and chronological.")


def _instability_summary(points: pd.DataFrame) -> dict[str, Any]:
    categories = (
        "stable_correct",
        "stable_incorrect",
        "unstable_majority_correct",
        "unstable_majority_incorrect",
    )
    return {
        "mean_instability": float(points["instability"].mean()),
        "median_instability": float(points["instability"].median()),
        "maximum_instability": float(points["instability"].max()),
        "unanimous_test_point_percentage": float(points["unanimous"].mean() * 100.0),
        "percentage_instability_above_0_25": float(
            (points["instability"] > 0.25).mean() * 100.0
        ),
        "percentage_instability_above_0_50": float(
            (points["instability"] > 0.50).mean() * 100.0
        ),
        "percentage_instability_above_0_75": float(
            (points["instability"] > 0.75).mean() * 100.0
        ),
        "category_counts": {
            category: int((points["point_type"] == category).sum()) for category in categories
        },
    }


def _format_point_output(
    points: pd.DataFrame,
    reference_prediction: np.ndarray,
    split_test: pd.DataFrame,
    prepared_daily: pd.DataFrame,
) -> pd.DataFrame:
    if not points.index.equals(split_test.index):
        raise DataValidationError("Point-instability rows do not align with test sample dates.")
    if len(reference_prediction) != len(points):
        raise DataValidationError("Reference-tree predictions do not align with test dates.")

    context = pd.DataFrame(index=split_test.index)
    context["date"] = split_test.index.strftime("%Y-%m-%d")
    context["true_label"] = points["true_class"].astype(np.uint8)
    context["reference_tree_prediction"] = np.asarray(
        reference_prediction, dtype=np.uint8
    )
    context["majority_prediction"] = points["majority_prediction"].astype(np.uint8)
    context["positive_vote_fraction"] = points["p_increase"].astype(float)
    context["instability_score"] = points["instability"].astype(float)
    context["correct_model_fraction"] = points["correct_model_ratio"].astype(float)
    context["majority_correct_indicator"] = points["majority_correct"].astype(bool)
    context["unanimous_indicator"] = points["unanimous"].astype(bool)
    context["instability_category"] = points["point_type"].astype(str)
    context["co2"] = prepared_daily.loc[split_test.index, "co2"].astype(float)
    context["recent_one_day_co2_change"] = split_test["co2_change_1"].astype(float)
    for column in split_test.columns:
        if column.startswith("co2_std_") or column.startswith("co2_slope_"):
            context[column] = split_test[column].astype(float)
    context["valid_hours"] = prepared_daily.loc[split_test.index, "valid_hours"].astype(int)
    if "coverage_ratio" in prepared_daily.columns:
        context["coverage_ratio"] = prepared_daily.loc[
            split_test.index, "coverage_ratio"
        ].astype(float)
    else:
        context["coverage_ratio"] = np.nan
    if not context.index.equals(split_test.index) or context["date"].duplicated().any():
        raise DataValidationError("Formatted test output lost exact date alignment.")
    return context.reset_index(drop=True)


def _feature_names(indices: tuple[int, ...], columns: pd.Index) -> list[str]:
    names = []
    for index in indices:
        if index < 0 or index >= len(columns):
            raise DataValidationError(
                f"PRAXIS tree reports feature index {index}, outside the binary matrix."
            )
        names.append(str(columns[index]))
    return names


def run_praxis_smoke_analysis(
    *,
    config: ExperimentConfig,
    output_dir: Path,
    x_train_binary: pd.DataFrame,
    x_validation_binary: pd.DataFrame,
    x_test_binary: pd.DataFrame,
    split_train: pd.DataFrame,
    split_validation: pd.DataFrame,
    split_test: pd.DataFrame,
    y_train: pd.Series,
    y_validation: pd.Series,
    y_test: pd.Series,
    prepared_daily: pd.DataFrame,
    baseline_result: BaselineResult,
    preexisting_cautions: list[str],
) -> dict[str, Any]:
    """Execute and report one bounded real-PRAXIS smoke analysis."""

    progress_path = output_dir / "progress.log"
    error_path = output_dir / "error.log"
    runtime_path = output_dir / "runtime_and_memory.json"
    output_dir.mkdir(parents=True, exist_ok=True)

    rss_before = _peak_rss_bytes()
    total_started = time.perf_counter()
    tracemalloc.start()
    _append_progress(progress_path, "Smoke analysis started; real PRAXIS backend required.")
    try:
        for name, frame, target, binary in (
            ("train", split_train, y_train, x_train_binary),
            ("validation", split_validation, y_validation, x_validation_binary),
            ("test", split_test, y_test, x_test_binary),
        ):
            _validate_alignment(frame, target, binary, name)
        if split_test["target_is_imputed"].astype(bool).any():
            raise DataValidationError("The test split contains an imputed target.")

        adapter = PraxisAdapter(
            config.praxis,
            config.project.random_seed,
            progress_callback=lambda message: _append_progress(progress_path, message),
        )
        result = adapter.fit_generate(
            x_train_binary,
            y_train,
            x_validation_binary,
            x_test_binary,
        )
        expected_shapes = {
            "train": (len(result.evaluated_tree_indices), len(split_train)),
            "validation": (len(result.evaluated_tree_indices), len(split_validation)),
            "test": (len(result.evaluated_tree_indices), len(split_test)),
        }
        actual_shapes = {
            "train": result.train_predictions.shape,
            "validation": result.validation_predictions.shape,
            "test": result.test_predictions.shape,
        }
        if actual_shapes != expected_shapes:
            raise DataValidationError(
                f"Extracted prediction shapes {actual_shapes} do not match {expected_shapes}."
            )

        deduplication = functional_deduplicate(
            result.validation_predictions, result.test_predictions
        )
        representative_positions = np.asarray(
            deduplication.representative_indices, dtype=int
        )
        function_predictions = result.test_predictions[representative_positions]
        if len(function_predictions) < 1:
            raise DataValidationError("Functional deduplication returned no prediction functions.")

        reference_position = int(np.argmin(result.objectives))
        if not np.isclose(result.objectives[reference_position], result.minimum_objective):
            raise DataValidationError(
                "The bounded extraction did not include a minimum-objective reference tree."
            )
        reference_prediction = result.test_predictions[reference_position]

        tree_points = point_instability(
            result.test_predictions,
            y_test,
            threshold=config.analysis.instability_threshold,
            timestamps=split_test.index,
        )
        function_points = point_instability(
            function_predictions,
            y_test,
            threshold=config.analysis.instability_threshold,
            timestamps=split_test.index,
        )
        if not (
            np.isfinite(tree_points["instability"]).all()
            and np.isfinite(function_points["instability"]).all()
        ):
            raise DataValidationError("Point-instability scores contain NaN or infinity.")

        tree_output = _format_point_output(
            tree_points, reference_prediction, split_test, prepared_daily
        )
        function_output = _format_point_output(
            function_points, reference_prediction, split_test, prepared_daily
        )
        tree_output.to_csv(
            output_dir / "test_point_instability_tree_weighted.csv", index=False
        )
        function_output.to_csv(
            output_dir / "test_point_instability_function_weighted.csv", index=False
        )

        model_rows = []
        for sample_position, praxis_tree_index in enumerate(result.evaluated_tree_indices):
            used = _feature_names(
                result.used_feature_indices[sample_position], x_train_binary.columns
            )
            model_rows.append(
                {
                    "sample_position": sample_position,
                    "praxis_tree_index": praxis_tree_index,
                    "objective": result.objectives[sample_position],
                    "normalized_objective": result.normalized_objectives[sample_position],
                    "is_reference_tree": sample_position == reference_position,
                    "leaf_count": (
                        result.leaf_counts[sample_position]
                        if result.leaf_counts[sample_position] >= 0
                        else np.nan
                    ),
                    "used_binary_features": json.dumps(used),
                    "validation_prediction_hash": _prediction_hash(
                        result.validation_predictions[sample_position]
                    ),
                    "test_prediction_hash": _prediction_hash(
                        result.test_predictions[sample_position]
                    ),
                    "extraction_scope": result.extraction_scope,
                }
            )
        model_table = pd.DataFrame(model_rows)
        model_table.to_csv(output_dir / "extracted_model_summary.csv", index=False)

        group_rows = []
        for function_number, members in enumerate(deduplication.groups, start=1):
            representative = members[0]
            member_tree_ids = [int(result.evaluated_tree_indices[position]) for position in members]
            representative_features = _feature_names(
                result.used_feature_indices[representative], x_train_binary.columns
            )
            group_rows.append(
                {
                    "empirical_function_id": f"function_{function_number:04d}",
                    "tree_structure_count": len(members),
                    "representative_sample_position": representative,
                    "representative_tree_id": int(
                        result.evaluated_tree_indices[representative]
                    ),
                    "member_sample_positions": json.dumps(list(members)),
                    "member_tree_ids": json.dumps(member_tree_ids),
                    "validation_prediction_hash": _prediction_hash(
                        result.validation_predictions[representative]
                    ),
                    "test_prediction_hash": _prediction_hash(
                        result.test_predictions[representative]
                    ),
                    "representative_leaf_count": (
                        result.leaf_counts[representative]
                        if result.leaf_counts[representative] >= 0
                        else np.nan
                    ),
                    "representative_used_binary_features": json.dumps(
                        representative_features
                    ),
                }
            )
        group_table = pd.DataFrame(group_rows)
        group_table.to_csv(
            output_dir / "functional_equivalence_groups.csv", index=False
        )
        group_sizes = np.asarray(deduplication.group_sizes, dtype=int)
        equivalence_summary = {
            "equivalence_domain": "combined_validation_and_test_prediction_vectors",
            "weighting_for_primary_instability_result": "equal_weight_per_unique_empirical_function",
            "extracted_tree_count": int(len(result.evaluated_tree_indices)),
            "unique_empirical_prediction_function_count": int(len(group_sizes)),
            "functional_deduplication_ratio_unique_over_extracted": float(
                len(group_sizes) / len(result.evaluated_tree_indices)
            ),
            "functional_deduplication_reduction_fraction": float(
                1.0 - len(group_sizes) / len(result.evaluated_tree_indices)
            ),
            "largest_equivalence_group_size": int(group_sizes.max()),
            "median_equivalence_group_size": float(np.median(group_sizes)),
        }
        write_json(
            equivalence_summary,
            output_dir / "functional_equivalence_summary.json",
        )

        y_test_array = y_test.to_numpy(dtype=np.uint8)
        tree_vote = (result.test_predictions.mean(axis=0) >= 0.5).astype(np.uint8)
        function_vote = (function_predictions.mean(axis=0) >= 0.5).astype(np.uint8)
        metrics_rows = []
        metrics_inputs = {
            "greedy_cart": baseline_result.predictions["greedy_cart"],
            "praxis_reference_tree": reference_prediction,
            "rashomon_tree_weighted_majority_vote": tree_vote,
            "rashomon_function_weighted_majority_vote": function_vote,
        }
        for model_name, prediction in metrics_inputs.items():
            metrics_rows.append(
                {"model": model_name, **binary_metrics(y_test_array, prediction)}
            )
        metrics_table = pd.DataFrame(metrics_rows)
        metrics_table.to_csv(
            output_dir / "baseline_and_rashomon_metrics.csv", index=False
        )

        feature_use_counts = {str(column): 0 for column in x_train_binary.columns}
        for used_indices in result.used_feature_indices:
            for feature_name in _feature_names(used_indices, x_train_binary.columns):
                feature_use_counts[feature_name] += 1
        feature_use_frequency = [
            {
                "binary_feature": feature,
                "tree_count": count,
                "tree_fraction": count / len(result.evaluated_tree_indices),
            }
            for feature, count in feature_use_counts.items()
            if count > 0
        ]
        feature_use_frequency.sort(key=lambda item: (-item["tree_count"], item["binary_feature"]))

        current_python_bytes, peak_python_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        total_runtime = time.perf_counter() - total_started
        rss_after = _peak_rss_bytes()
        runtime = {
            "status": "complete",
            "wall_clock_seconds": {
                "praxis_fit": result.fit_runtime_seconds,
                "model_extraction_and_prediction": result.extraction_runtime_seconds,
                "smoke_analysis_total": total_runtime,
            },
            "memory": {
                "process_peak_rss_before_bytes": rss_before,
                "process_peak_rss_after_bytes": rss_after,
                "process_peak_rss_after_mib": rss_after / (1024.0**2),
                "python_tracemalloc_current_bytes": current_python_bytes,
                "python_tracemalloc_peak_bytes": peak_python_bytes,
                "measurement_note": (
                    "ru_maxrss is a process-lifetime peak and includes native PRAXIS memory; "
                    "tracemalloc covers Python-managed allocations only."
                ),
            },
        }
        write_json(runtime, runtime_path)

        warnings = list(preexisting_cautions)
        if result.extraction_scope == "extracted_subset":
            warnings.append(
                "Downstream summaries use a deterministic extracted subset, not the complete eligible set."
            )
        if not result.direct_tree_object_available:
            warnings.append(
                "tree-praxis exposes paths and predictions but not an independent tree object; "
                "five-tree checks used independent path reconstruction."
            )
        decision = "SMOKE TEST PASSED WITH CAUTIONS" if warnings else "SMOKE TEST PASSED"
        leaf_values = result.leaf_counts[result.leaf_counts >= 0]
        run_summary: dict[str, Any] = {
            "decision": decision,
            "praxis_fit_completed": True,
            "praxis_version": result.upstream_version,
            "adapter_method": "PraxisAdapter.fit_generate",
            "fit_parameters": {
                "max_depth": config.praxis.depth,
                "lambda_reg": config.praxis.lambda_reg,
                "epsilon": config.praxis.epsilon,
                "lookahead_k": config.praxis.lookahead_k,
                "key_mode": config.praxis.key_mode,
            },
            "training_input": {
                "matrix_shape": [int(value) for value in x_train_binary.shape],
                "matrix_dtype": str(x_train_binary.to_numpy().dtype),
                "label_shape": [int(value) for value in y_train.shape],
                "label_class_counts": {
                    str(key): int(value)
                    for key, value in y_train.value_counts().sort_index().items()
                },
            },
            "set_diagnostics": {
                "minimum_objective": result.minimum_objective,
                "rashomon_bound": round(
                    (1.0 + config.praxis.epsilon) * result.minimum_objective
                ),
                "rashomon_bound_rule": "round((1 + epsilon) * minimum_objective), matching tree-praxis 0.0.30 count_trees_within_mult",
                "total_represented_tree_count": result.total_enumerated_trees,
                "eligible_tree_count_within_epsilon": result.eligible_trees,
                "requested_extraction_limit": config.praxis.max_extracted_trees,
                "actual_extracted_tree_count": len(result.evaluated_tree_indices),
                "extraction_scope": result.extraction_scope,
                "all_eligible_trees_extracted": result.extraction_scope
                == "complete_eligible_set",
                "extraction_seed": config.project.random_seed,
                "extraction_rule": (
                    "all eligible indices in ascending order when within the limit; otherwise "
                    "tree 0 plus a seeded sample of remaining indices, sorted for deterministic evaluation"
                ),
                "unique_empirical_prediction_function_count": len(group_sizes),
                "functional_deduplication_ratio_unique_over_extracted": equivalence_summary[
                    "functional_deduplication_ratio_unique_over_extracted"
                ],
                "leaf_count_distribution": (
                    {
                        "minimum": int(leaf_values.min()),
                        "median": float(np.median(leaf_values)),
                        "mean": float(leaf_values.mean()),
                        "maximum": int(leaf_values.max()),
                    }
                    if len(leaf_values)
                    else "unavailable"
                ),
                "feature_use_frequency": feature_use_frequency,
            },
            "prediction_verification": {
                "validation_and_test_shapes_valid": True,
                "binary_finite_predictions": True,
                "exact_date_alignment": True,
                "tree_paths_available": result.tree_paths_available,
                "direct_tree_object_available": result.direct_tree_object_available,
                "path_reconstruction_checks": list(result.path_prediction_checks),
            },
            "performance_metrics": metrics_table.to_dict(orient="records"),
            "instability": {
                "primary_function_weighted": _instability_summary(function_points),
                "sensitivity_tree_weighted": _instability_summary(tree_points),
                "provisional_category_threshold": config.analysis.instability_threshold,
                "continuous_instability_is_primary": True,
            },
            "runtime_and_memory": runtime,
            "warnings": warnings,
            "error_reporting": {
                "status": "no_error",
                "error_log_created": False,
                "progress_log": "progress.log",
            },
            "readiness_for_depth_3_controlled_run": True,
            "experiments_not_run": ["depth_3_controlled", "epsilon_0_03"],
        }
        write_json(run_summary, output_dir / "run_summary.json")
        _append_progress(progress_path, f"Smoke analysis completed: {decision}.")
        return run_summary
    except Exception:
        if tracemalloc.is_tracing():
            current_python_bytes, peak_python_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        else:
            current_python_bytes = peak_python_bytes = 0
        total_runtime = time.perf_counter() - total_started
        rss_after = _peak_rss_bytes()
        error_path.write_text(traceback.format_exc(), encoding="utf-8")
        write_json(
            {
                "status": "failed",
                "wall_clock_seconds": {"smoke_analysis_total": total_runtime},
                "memory": {
                    "process_peak_rss_before_bytes": rss_before,
                    "process_peak_rss_after_bytes": rss_after,
                    "process_peak_rss_after_mib": rss_after / (1024.0**2),
                    "python_tracemalloc_current_bytes": current_python_bytes,
                    "python_tracemalloc_peak_bytes": peak_python_bytes,
                },
                "complete_error_log": "error.log",
            },
            runtime_path,
        )
        write_json(
            {
                "decision": "SMOKE TEST FAILED",
                "praxis_fit_completed": False,
                "complete_error_log": "error.log",
                "runtime_and_memory": "runtime_and_memory.json",
                "readiness_for_depth_3_controlled_run": False,
                "experiments_not_run": ["depth_3_controlled", "epsilon_0_03"],
            },
            output_dir / "run_summary.json",
        )
        _append_progress(progress_path, "Smoke analysis failed; see error.log.")
        raise
