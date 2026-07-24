"""Preregistered depth-3, epsilon=0.03 formal MHD PRAXIS analysis."""

from __future__ import annotations

import json
import time
import traceback
import tracemalloc
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

from .baselines import BaselineResult, binary_metrics
from .config import ExperimentConfig
from .errors import DataValidationError
from .instability import FunctionalDeduplication, functional_deduplicate, point_instability
from .praxis_adapter import PraxisAdapter, PraxisRunResult
from .praxis_controlled import (
    _feature_family,
    _frame_fingerprint,
    _read_split_csv,
    _safe_correlation,
    _top_fraction_indices,
    build_representative_time_points,
    sha256_file,
    validate_objectives_within_bound,
)
from .praxis_smoke import (
    _append_progress,
    _feature_names,
    _format_point_output,
    _instability_summary,
    _peak_rss_bytes,
    _prediction_hash,
    _validate_alignment,
)
from .utils import write_json


def _check(name: str, passed: bool, **details: Any) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), **details}


def perform_formal_reproducibility_check(
    *,
    config: ExperimentConfig,
    output_dir: Path,
    controlled_output_dir: Path,
    prepared_daily: pd.DataFrame,
    split_frames: dict[str, pd.DataFrame],
    targets: dict[str, pd.Series],
    feature_columns: tuple[str, ...],
    binary_frames: dict[str, pd.DataFrame],
    binarization_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Lock every scientific input to a completed epsilon=0.01 reference run."""

    required = [
        controlled_output_dir / "run_config.yaml",
        controlled_output_dir / "data" / "prepared_daily.csv",
        controlled_output_dir / "metadata" / "binarization_manifest.json",
        controlled_output_dir / "metadata" / "split_summary.json",
    ]
    required.extend(
        controlled_output_dir / "data" / f"features_{name}.csv"
        for name in ("train", "validation", "test")
    )
    required.extend(
        controlled_output_dir / "data" / f"binary_{name}.csv"
        for name in ("train", "validation", "test")
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise DataValidationError(f"Controlled reproducibility artifacts are missing: {missing}")

    controlled_config = yaml.safe_load(
        (controlled_output_dir / "run_config.yaml").read_text(encoding="utf-8")
    )
    formal_config = yaml.safe_load(yaml.safe_dump(config.as_serializable_dict()))
    checks: list[dict[str, Any]] = []

    controlled_data_path = Path(controlled_config["data"]["path"]).resolve()
    raw_controlled = sha256_file(controlled_data_path)
    raw_formal = sha256_file(config.data.path.resolve())
    checks.append(
        _check(
            "raw_daily_data_checksum",
            raw_controlled == raw_formal,
            controlled_checksum=raw_controlled,
            formal_checksum=raw_formal,
            controlled_path=str(controlled_data_path),
            formal_path=str(config.data.path.resolve()),
        )
    )

    controlled_prepared_path = controlled_output_dir / "data" / "prepared_daily.csv"
    formal_prepared_path = output_dir / "data" / "prepared_daily.csv"
    controlled_prepared = pd.read_csv(controlled_prepared_path, parse_dates=[0]).set_index(
        "timestamp"
    )
    formal_prepared = pd.read_csv(formal_prepared_path, parse_dates=[0]).set_index(
        "timestamp"
    )
    checks.append(
        _check(
            "processed_data_checksum_rows_values_and_retained_dates",
            controlled_prepared.equals(formal_prepared),
            controlled_checksum=sha256_file(controlled_prepared_path),
            formal_checksum=sha256_file(formal_prepared_path),
            controlled_rows=len(controlled_prepared),
            formal_rows=len(formal_prepared),
            retained_date_fingerprint=_frame_fingerprint(
                formal_prepared.loc[:, ["co2", "is_imputed"]]
            ),
        )
    )

    observed_heights = sorted(
        float(value) for value in prepared_daily["intake_height"].dropna().unique()
    )
    expected_height = config.data.expected_intake_height
    controlled_height = controlled_config["data"].get("expected_intake_height")
    checks.append(
        _check(
            "selected_height",
            expected_height is not None
            and observed_heights == [float(expected_height)]
            and controlled_height is not None
            and float(controlled_height) == float(expected_height),
            observed_heights=observed_heights,
            expected_height=expected_height,
        )
    )

    for section in ("data", "features", "target", "split", "binarization", "baselines"):
        checks.append(
            _check(
                f"configuration_section_{section}",
                controlled_config[section] == formal_config[section],
                controlled=controlled_config[section],
                formal=formal_config[section],
            )
        )

    controlled_praxis = dict(controlled_config["praxis"])
    formal_praxis = dict(formal_config["praxis"])
    controlled_epsilon = controlled_praxis.pop("epsilon")
    formal_epsilon = formal_praxis.pop("epsilon")
    checks.append(
        _check(
            "praxis_parameters_except_epsilon",
            controlled_praxis == formal_praxis,
            controlled=controlled_praxis,
            formal=formal_praxis,
        )
    )
    checks.append(
        _check(
            "only_intended_experimental_difference_is_epsilon",
            controlled_epsilon == 0.01
            and formal_epsilon == 0.03
            and config.analysis.instability_threshold
            == float(controlled_config["analysis"]["instability_threshold"]),
            controlled_epsilon=controlled_epsilon,
            formal_epsilon=formal_epsilon,
            operational_differences=["project.name", "project.output_dir", "analysis.run_mode"],
        )
    )
    checks.append(
        _check(
            "random_seed",
            config.project.random_seed == controlled_config["project"]["random_seed"] == 42,
            value=config.project.random_seed,
        )
    )

    controlled_manifest = json.loads(
        (controlled_output_dir / "metadata" / "binarization_manifest.json").read_text()
    )
    checks.append(
        _check(
            "training_only_binary_thresholds_names_and_order",
            controlled_manifest == binarization_manifest,
            controlled_feature_count=controlled_manifest["n_output_features"],
            formal_feature_count=binarization_manifest["n_output_features"],
            fitting_partition="training_only",
        )
    )

    for name in ("train", "validation", "test"):
        controlled_features = _read_split_csv(
            controlled_output_dir / "data" / f"features_{name}.csv"
        )
        formal_features = _read_split_csv(output_dir / "data" / f"features_{name}.csv")
        for frame in (controlled_features, formal_features):
            frame["target_timestamp"] = pd.to_datetime(frame["target_timestamp"])
        controlled_features.index.name = formal_features.index.name
        frame_equal = controlled_features.equals(formal_features)
        labels_equal = np.array_equal(
            controlled_features["target"].to_numpy(dtype=np.uint8),
            targets[name].to_numpy(dtype=np.uint8),
        )
        checks.append(
            _check(
                f"{name}_dates_targets_class_counts_features_and_purge",
                frame_equal and labels_equal,
                rows=len(formal_features),
                start=str(formal_features.index.min().date()),
                end=str(formal_features.index.max().date()),
                class_counts={
                    str(key): int(value)
                    for key, value in targets[name].value_counts().sort_index().items()
                },
                controlled_fingerprint=_frame_fingerprint(controlled_features),
                formal_fingerprint=_frame_fingerprint(formal_features),
            )
        )
        controlled_binary = _read_split_csv(
            controlled_output_dir / "data" / f"binary_{name}.csv"
        ).astype(np.uint8)
        formal_binary = binary_frames[name].astype(np.uint8).copy()
        controlled_binary.index.name = formal_binary.index.name
        checks.append(
            _check(
                f"{name}_binary_matrix_exact",
                controlled_binary.equals(formal_binary),
                controlled_shape=list(controlled_binary.shape),
                formal_shape=list(formal_binary.shape),
                controlled_fingerprint=_frame_fingerprint(controlled_binary),
                formal_fingerprint=_frame_fingerprint(formal_binary),
            )
        )

    controlled_train_columns = tuple(
        _read_split_csv(controlled_output_dir / "data" / "features_train.csv").columns[
            : len(feature_columns)
        ]
    )
    checks.append(
        _check(
            "original_feature_names_and_order",
            controlled_train_columns == feature_columns,
            feature_count=len(feature_columns),
            controlled_features=list(controlled_train_columns),
            formal_features=list(feature_columns),
            note=(
                "The manifest records emitted binary features and removed constants; the "
                "original feature order is therefore locked from the controlled feature matrix."
            ),
        )
    )
    passed = all(item["passed"] for item in checks)
    report = {
        "status": "passed" if passed else "failed",
        "reference_controlled_output": str(controlled_output_dir.resolve()),
        "formal_output": str(output_dir.resolve()),
        "checks": checks,
        "unexplained_difference_count": int(sum(not item["passed"] for item in checks)),
        "permitted_experimental_difference": {"praxis.epsilon": {"from": 0.01, "to": 0.03}},
    }
    write_json(report, output_dir / "reproducibility_check.json")
    if not passed:
        failed = [item["name"] for item in checks if not item["passed"]]
        raise DataValidationError(f"Formal reproducibility lock failed for: {failed}")
    return report


def perform_independent_reproducibility_check(
    *,
    config: ExperimentConfig,
    output_dir: Path,
    prepared_daily: pd.DataFrame,
    split_frames: dict[str, pd.DataFrame],
    targets: dict[str, pd.Series],
    feature_columns: tuple[str, ...],
    binary_frames: dict[str, pd.DataFrame],
    binarization_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Record and validate a self-contained input lock for an independent series."""

    checks: list[dict[str, Any]] = []
    expected_height = config.data.expected_intake_height
    observed_heights = sorted(
        float(value) for value in prepared_daily["intake_height"].dropna().unique()
    )
    checks.append(
        _check(
            "independent_single_height",
            expected_height is not None
            and observed_heights == [float(expected_height)],
            observed_heights=observed_heights,
            expected_height=expected_height,
        )
    )
    checks.append(
        _check(
            "no_interpolation",
            config.data.interpolation_method == "none"
            and config.data.max_interpolation_gap_days == 0
            and not prepared_daily["is_imputed"].astype(bool).any(),
        )
    )
    checks.append(
        _check(
            "training_only_threshold_fit",
            binarization_manifest.get("method") == "training_quantiles"
            and binarization_manifest.get("n_output_features")
            == binary_frames["train"].shape[1],
            binary_feature_count=binary_frames["train"].shape[1],
        )
    )
    split_fingerprints: dict[str, Any] = {}
    for name in ("train", "validation", "test"):
        frame = split_frames[name]
        target_dates = pd.to_datetime(frame["target_timestamp"])
        expected_dates = frame.index + pd.Timedelta(days=1)
        aligned = (
            frame.index.equals(targets[name].index)
            and frame.index.equals(binary_frames[name].index)
            and np.array_equal(target_dates.to_numpy(), expected_dates.to_numpy())
        )
        checks.append(
            _check(
                f"{name}_dates_labels_features_binary_alignment",
                aligned
                and targets[name].nunique() == 2
                and not frame["target_is_imputed"].astype(bool).any(),
                rows=len(frame),
                class_counts={
                    str(key): int(value)
                    for key, value in targets[name].value_counts().sort_index().items()
                },
                start=str(frame.index.min().date()),
                end=str(frame.index.max().date()),
            )
        )
        split_fingerprints[name] = {
            "features_and_target": _frame_fingerprint(
                pd.concat([frame, targets[name]], axis=1)
            ),
            "binary_matrix": _frame_fingerprint(binary_frames[name].astype(np.uint8)),
        }
    passed = all(item["passed"] for item in checks)
    report = {
        "status": "passed" if passed else "failed",
        "lock_type": "independent_series_self_contained_prefit_lock",
        "raw_daily_data_path": str(config.data.path.resolve()),
        "raw_daily_data_sha256": sha256_file(config.data.path.resolve()),
        "prepared_data_sha256": sha256_file(output_dir / "data" / "prepared_daily.csv"),
        "feature_names_and_order": list(feature_columns),
        "binary_feature_names_and_order": list(binary_frames["train"].columns.astype(str)),
        "binarization_manifest": binarization_manifest,
        "split_fingerprints": split_fingerprints,
        "checks": checks,
        "unexplained_difference_count": int(sum(not item["passed"] for item in checks)),
    }
    write_json(report, output_dir / "reproducibility_check.json")
    if not passed:
        failed = [item["name"] for item in checks if not item["passed"]]
        raise DataValidationError(f"Independent-series input lock failed for: {failed}")
    return report


def perform_full_reproducibility_check(
    *,
    config: ExperimentConfig,
    output_dir: Path,
    reference_output_dir: Path,
    targets: dict[str, pd.Series],
    feature_columns: tuple[str, ...],
    binary_frames: dict[str, pd.DataFrame],
    binarization_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Lock the complete extraction to the existing 5000-tree formal run."""

    required = [
        reference_output_dir / "run_config.yaml",
        reference_output_dir / "run_summary.json",
        reference_output_dir / "data" / "prepared_daily.csv",
        reference_output_dir / "metadata" / "binarization_manifest.json",
    ]
    required.extend(
        reference_output_dir / "data" / f"features_{name}.csv"
        for name in ("train", "validation", "test")
    )
    required.extend(
        reference_output_dir / "data" / f"binary_{name}.csv"
        for name in ("train", "validation", "test")
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise DataValidationError(f"Formal reference artifacts are missing: {missing}")

    reference_config = yaml.safe_load(
        (reference_output_dir / "run_config.yaml").read_text(encoding="utf-8")
    )
    full_config = yaml.safe_load(yaml.safe_dump(config.as_serializable_dict()))
    checks: list[dict[str, Any]] = []
    raw_reference = sha256_file(Path(reference_config["data"]["path"]).resolve())
    raw_full = sha256_file(config.data.path.resolve())
    checks.append(
        _check(
            "raw_dataset_checksum",
            raw_reference == raw_full,
            reference_checksum=raw_reference,
            full_checksum=raw_full,
        )
    )
    reference_prepared = reference_output_dir / "data" / "prepared_daily.csv"
    full_prepared = output_dir / "data" / "prepared_daily.csv"
    checks.append(
        _check(
            "processed_data_checksum",
            sha256_file(reference_prepared) == sha256_file(full_prepared),
            reference_checksum=sha256_file(reference_prepared),
            full_checksum=sha256_file(full_prepared),
        )
    )
    for section in ("data", "features", "target", "split", "binarization", "baselines"):
        checks.append(
            _check(
                f"configuration_section_{section}",
                reference_config[section] == full_config[section],
                reference=reference_config[section],
                full=full_config[section],
            )
        )
    reference_praxis = dict(reference_config["praxis"])
    full_praxis = dict(full_config["praxis"])
    reference_limit = reference_praxis.pop("max_extracted_trees")
    full_limit = full_praxis.pop("max_extracted_trees")
    checks.append(
        _check(
            "praxis_parameters_except_extraction_limit",
            reference_praxis == full_praxis,
            reference=reference_praxis,
            full=full_praxis,
        )
    )
    checks.append(
        _check(
            "only_intended_configuration_difference_is_extraction_limit",
            reference_limit == 5000
            and full_limit == 10000
            and reference_config["project"]["random_seed"]
            == config.project.random_seed
            == 42
            and float(reference_config["analysis"]["instability_threshold"])
            == config.analysis.instability_threshold,
            reference_limit=reference_limit,
            full_limit=full_limit,
            operational_differences=["project.name", "project.output_dir", "analysis.run_mode"],
        )
    )
    reference_manifest = json.loads(
        (reference_output_dir / "metadata" / "binarization_manifest.json").read_text()
    )
    checks.append(
        _check(
            "binary_thresholds_names_and_order",
            reference_manifest == binarization_manifest,
            binary_feature_count=binarization_manifest["n_output_features"],
        )
    )
    reference_train = _read_split_csv(
        reference_output_dir / "data" / "features_train.csv"
    )
    checks.append(
        _check(
            "original_feature_names_and_order",
            tuple(reference_train.columns[: len(feature_columns)]) == feature_columns,
            feature_count=len(feature_columns),
        )
    )
    for name in ("train", "validation", "test"):
        reference_features = _read_split_csv(
            reference_output_dir / "data" / f"features_{name}.csv"
        )
        full_features = _read_split_csv(output_dir / "data" / f"features_{name}.csv")
        for frame in (reference_features, full_features):
            frame["target_timestamp"] = pd.to_datetime(frame["target_timestamp"])
        reference_features.index.name = full_features.index.name
        checks.append(
            _check(
                f"{name}_supervised_dates_labels_class_counts_and_feature_matrix",
                reference_features.equals(full_features)
                and np.array_equal(
                    full_features["target"].to_numpy(dtype=np.uint8),
                    targets[name].to_numpy(dtype=np.uint8),
                ),
                rows=len(full_features),
                class_counts={
                    str(key): int(value)
                    for key, value in targets[name].value_counts().sort_index().items()
                },
                reference_fingerprint=_frame_fingerprint(reference_features),
                full_fingerprint=_frame_fingerprint(full_features),
            )
        )
        reference_binary = _read_split_csv(
            reference_output_dir / "data" / f"binary_{name}.csv"
        ).astype(np.uint8)
        full_binary = binary_frames[name].astype(np.uint8).copy()
        reference_binary.index.name = full_binary.index.name
        checks.append(
            _check(
                f"{name}_binary_matrix",
                reference_binary.equals(full_binary),
                shape=list(full_binary.shape),
                reference_fingerprint=_frame_fingerprint(reference_binary),
                full_fingerprint=_frame_fingerprint(full_binary),
            )
        )

    reference_summary = json.loads(
        (reference_output_dir / "run_summary.json").read_text()
    )
    expected = {
        "minimum_objective": reference_summary["set_diagnostics"]["minimum_objective"],
        "eligible_bound": reference_summary["set_diagnostics"]["eligible_rashomon_bound"],
        "eligible_tree_count": reference_summary["set_diagnostics"][
            "eligible_tree_count_within_epsilon"
        ],
    }
    passed = all(item["passed"] for item in checks)
    report = {
        "status": "prefit_passed_pending_count_lock" if passed else "failed",
        "reference_formal_output": str(reference_output_dir.resolve()),
        "full_output": str(output_dir.resolve()),
        "checks": checks,
        "unexplained_difference_count": int(sum(not item["passed"] for item in checks)),
        "only_intended_difference": {
            "praxis.max_extracted_trees": {"from": 5000, "to": 10000}
        },
        "expected_count_lock": expected,
    }
    write_json(report, output_dir / "reproducibility_check.json")
    if not passed:
        failed = [item["name"] for item in checks if not item["passed"]]
        raise DataValidationError(f"Complete-set reproducibility lock failed for: {failed}")
    return report


def build_boundary_semantics(result: PraxisRunResult, epsilon: float) -> dict[str, Any]:
    raw_threshold = (1.0 + epsilon) * result.minimum_objective
    eligible_bound = round(raw_threshold)
    histogram_eligible = sum(
        count for objective, count in result.root_objective_histogram if objective <= eligible_bound
    )
    if histogram_eligible != result.eligible_trees:
        raise DataValidationError(
            "Histogram-derived eligible count differs from count_trees_within_mult()."
        )
    return {
        "minimum_objective": result.minimum_objective,
        "epsilon": epsilon,
        "raw_relative_threshold_calculation": {
            "formula": "(1 + epsilon) * minimum_objective",
            "expression": f"(1 + {epsilon}) * {result.minimum_objective}",
            "value": raw_threshold,
        },
        "exact_rounding_rule": (
            "Python built-in round applied by tree-praxis 0.0.30 "
            "count_trees_within_mult()"
        ),
        "study_defined_eligible_objective_bound": eligible_bound,
        "praxis_internal_objective_bound": result.internal_objective_bound,
        "praxis_root_objective_histogram": [
            {"objective": objective, "tree_count": count}
            for objective, count in result.root_objective_histogram
        ],
        "praxis_internal_represented_tree_count": result.total_enumerated_trees,
        "formal_eligible_tree_count": result.eligible_trees,
        "histogram_eligible_tree_count_crosscheck": histogram_eligible,
        "counts_are_not_conflated": True,
    }


def _distributed_positions(total: int, level: int) -> np.ndarray:
    if level > total or level < 1:
        raise DataValidationError("Distributed convergence level is outside extracted models.")
    if level == total:
        return np.arange(total, dtype=int)
    positions = np.linspace(0, total - 1, num=level, dtype=np.int64)
    if len(np.unique(positions)) != level:
        raise DataValidationError("Convergence positions are not unique.")
    return positions.astype(int)


def compute_formal_extraction_convergence(
    validation_predictions: np.ndarray,
    test_predictions: np.ndarray,
    y_test: pd.Series,
    timestamps: pd.Index,
    *,
    threshold: float,
    requested_levels: tuple[int, ...] = (100, 250, 500, 1000, 2500, 5000),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    model_count = test_predictions.shape[0]
    if model_count < 1 or validation_predictions.shape[0] != model_count:
        raise DataValidationError("Formal convergence inputs contain inconsistent model counts.")
    levels = [level for level in requested_levels if level <= model_count]
    if model_count not in levels:
        levels.append(model_count)
    levels = sorted(set(levels))
    estimates: dict[int, dict[str, Any]] = {}
    for level in levels:
        positions = _distributed_positions(model_count, level)
        dedup = functional_deduplicate(
            validation_predictions[positions], test_predictions[positions]
        )
        representatives = positions[np.asarray(dedup.representative_indices, dtype=int)]
        function_predictions = test_predictions[representatives]
        points = point_instability(
            function_predictions, y_test, threshold=threshold, timestamps=timestamps
        )
        majority = (function_predictions.mean(axis=0) >= 0.5).astype(np.uint8)
        estimates[level] = {
            "u": points["instability"].to_numpy(dtype=float),
            "functions": len(representatives),
            "balanced_accuracy": float(
                balanced_accuracy_score(y_test.to_numpy(dtype=np.uint8), majority)
            ),
        }

    reference_level = max(levels)
    reference = estimates[reference_level]
    reference_top = _top_fraction_indices(reference["u"])
    reference_high = set(np.flatnonzero(reference["u"] > 0.50).tolist())
    rows: list[dict[str, Any]] = []
    for level in levels:
        estimate = estimates[level]
        values = estimate["u"]
        top = _top_fraction_indices(values)
        high = set(np.flatnonzero(values > 0.50).tolist())
        union_high = high | reference_high
        rows.append(
            {
                "extraction_level": level,
                "is_largest_extracted_reference": level == reference_level,
                "sampling_procedure": (
                    "deterministic index-distributed selection spanning the extracted "
                    "eligible-index range; no random sampling"
                ),
                "functional_groups_recomputed": True,
                "unique_empirical_functions": estimate["functions"],
                "spearman_correlation_u": _safe_correlation(values, reference["u"], rank=True),
                "pearson_correlation_u": _safe_correlation(values, reference["u"], rank=False),
                "mean_absolute_difference_u": float(np.mean(np.abs(values - reference["u"]))),
                "maximum_absolute_difference_u": float(np.max(np.abs(values - reference["u"]))),
                "top_10_percent_overlap_fraction": len(top & reference_top) / len(reference_top),
                "u_above_0_50_count": len(high),
                "u_above_0_50_reference_count": len(reference_high),
                "u_above_0_50_intersection_count": len(high & reference_high),
                "u_above_0_50_jaccard": (
                    len(high & reference_high) / len(union_high) if union_high else 1.0
                ),
                "difference_in_mean_u": float(np.mean(values) - np.mean(reference["u"])),
                "function_vote_balanced_accuracy": estimate["balanced_accuracy"],
                "difference_in_function_vote_balanced_accuracy": float(
                    estimate["balanced_accuracy"] - reference["balanced_accuracy"]
                ),
            }
        )
    table = pd.DataFrame(rows)
    non_reference = table.loc[~table["is_largest_extracted_reference"]]
    if non_reference.empty:
        verdict = "insufficient_available_levels"
    else:
        largest_non_reference = non_reference.iloc[-1]
        strong = (
            pd.notna(largest_non_reference["spearman_correlation_u"])
            and float(largest_non_reference["spearman_correlation_u"]) >= 0.98
            and pd.notna(largest_non_reference["pearson_correlation_u"])
            and float(largest_non_reference["pearson_correlation_u"]) >= 0.98
            and float(largest_non_reference["mean_absolute_difference_u"]) <= 0.02
            and float(largest_non_reference["maximum_absolute_difference_u"]) <= 0.10
            and float(largest_non_reference["top_10_percent_overlap_fraction"]) >= 0.90
            and float(largest_non_reference["u_above_0_50_jaccard"]) >= 0.90
            and abs(
                float(largest_non_reference["difference_in_function_vote_balanced_accuracy"])
            )
            <= 0.01
        )
        verdict = "strong" if strong else "not_strong"
    return table, {
        "requested_levels": list(requested_levels),
        "evaluated_levels": levels,
        "largest_extracted_reference": reference_level,
        "unavailable_levels": [level for level in requested_levels if level > model_count],
        "sampling_design": "deterministic_index_distributed",
        "random_seed_repeats_applicable": False,
        "functional_groups_recomputed_at_every_level": True,
        "convergence_verdict": verdict,
    }


def _metric(table: pd.DataFrame, model: str, metric: str) -> float:
    values = table.loc[table["model"] == model, metric]
    if len(values) != 1:
        raise DataValidationError(f"Missing unique metric {model}/{metric}.")
    return float(values.iloc[0])


def compare_epsilon_runs(
    *,
    controlled_output_dir: Path,
    formal_summary: dict[str, Any],
    formal_metrics: pd.DataFrame,
    formal_points: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    controlled_summary = json.loads(
        (controlled_output_dir / "run_summary.json").read_text()
    )
    controlled_metrics = pd.read_csv(
        controlled_output_dir / "baseline_and_rashomon_metrics.csv"
    )
    controlled_points = pd.read_csv(
        controlled_output_dir / "test_point_instability_function_weighted.csv"
    )
    left = controlled_points.loc[
        :, ["date", "instability_score", "instability_category", "positive_vote_fraction"]
    ].copy()
    right = formal_points.loc[
        :, ["date", "instability_score", "instability_category", "positive_vote_fraction"]
    ].copy()
    if left["date"].duplicated().any() or right["date"].duplicated().any():
        raise DataValidationError("Epsilon comparison contains duplicate test dates.")
    aligned = left.merge(
        right,
        on="date",
        how="inner",
        validate="one_to_one",
        suffixes=("_epsilon_0_01", "_epsilon_0_03"),
        sort=True,
    )
    if len(aligned) != len(left) or len(aligned) != len(right):
        raise DataValidationError("Epsilon comparison test dates do not align exactly.")
    u01 = aligned["instability_score_epsilon_0_01"].to_numpy(dtype=float)
    u03 = aligned["instability_score_epsilon_0_03"].to_numpy(dtype=float)
    dates = aligned["date"].astype(str).to_numpy()
    high01 = set(dates[u01 > 0.50].tolist())
    high03 = set(dates[u03 > 0.50].tolist())
    high_union = high01 | high03
    top01 = {dates[index] for index in _top_fraction_indices(u01)}
    top03 = {dates[index] for index in _top_fraction_indices(u03)}
    aligned["stability_transition"] = (
        aligned["instability_category_epsilon_0_01"].astype(str)
        + " -> "
        + aligned["instability_category_epsilon_0_03"].astype(str)
    )
    transitions = {
        str(key): int(value)
        for key, value in aligned["stability_transition"].value_counts().sort_index().items()
    }

    controlled_set = controlled_summary["set_diagnostics"]
    formal_set = formal_summary["set_diagnostics"]
    controlled_instability = controlled_summary["instability"]["primary_function_weighted"]
    formal_instability = formal_summary["instability"]["primary_function_weighted"]
    model_names = (
        "praxis_reference_tree",
        "rashomon_tree_weighted_majority_vote",
        "rashomon_function_weighted_majority_vote",
    )
    performance = {
        model: {
            "epsilon_0_01_balanced_accuracy": _metric(
                controlled_metrics, model, "balanced_accuracy"
            ),
            "epsilon_0_03_balanced_accuracy": _metric(
                formal_metrics, model, "balanced_accuracy"
            ),
        }
        for model in model_names
    }
    report = {
        "date_alignment": "exact_one_to_one",
        "n_aligned_test_dates": len(aligned),
        "set_comparison": {
            "epsilon_0_01": {
                "eligible_tree_count": controlled_set["eligible_tree_count_within_epsilon"],
                "extracted_tree_count": controlled_set["actual_extracted_tree_count"],
                "extraction_complete": controlled_set["all_eligible_trees_extracted"],
                "unique_empirical_functions": controlled_set[
                    "unique_empirical_prediction_function_count"
                ],
                "functional_uniqueness_ratio": controlled_set["functional_uniqueness_ratio"],
            },
            "epsilon_0_03": {
                "eligible_tree_count": formal_set["eligible_tree_count_within_epsilon"],
                "extracted_tree_count": formal_set["actual_extracted_tree_count"],
                "extraction_complete": formal_set["all_eligible_trees_extracted"],
                "unique_empirical_functions": formal_set[
                    "unique_empirical_prediction_function_count"
                ],
                "functional_uniqueness_ratio": formal_set["functional_uniqueness_ratio"],
            },
        },
        "performance": performance,
        "instability": {
            "epsilon_0_01": controlled_instability,
            "epsilon_0_03": formal_instability,
            "spearman_correlation_u": _safe_correlation(u01, u03, rank=True),
            "pearson_correlation_u": _safe_correlation(u01, u03, rank=False),
            "mean_absolute_difference_u": float(np.mean(np.abs(u03 - u01))),
            "top_10_percent_overlap": {
                "intersection_count": len(top01 & top03),
                "set_size": len(top01),
                "overlap_fraction": len(top01 & top03) / len(top01),
            },
            "u_above_0_50": {
                "epsilon_0_01_count": len(high01),
                "epsilon_0_03_count": len(high03),
                "intersection_count": len(high01 & high03),
                    "union_count": len(high_union),
                    "jaccard": (
                        len(high01 & high03) / len(high_union) if high_union else 1.0
                    ),
            },
            "stable_at_0_01_unstable_at_0_03": int(
                ((u01 < 0.50) & (u03 >= 0.50)).sum()
            ),
            "unstable_at_both": int(((u01 >= 0.50) & (u03 >= 0.50)).sum()),
            "unstable_at_0_01_stable_at_0_03": int(
                ((u01 >= 0.50) & (u03 < 0.50)).sum()
            ),
            "four_category_transitions": transitions,
        },
        "interpretation_note": (
            "Expansion of the eligible model set does not require every thresholded point "
            "category to change monotonically."
        ),
    }
    return aligned, report


def compare_subset_with_complete(
    *,
    subset_output_dir: Path,
    complete_summary: dict[str, Any],
    complete_metrics: pd.DataFrame,
    complete_function_points: pd.DataFrame,
    complete_feature_tree: pd.DataFrame,
    complete_feature_function: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compare the prior deterministic 5000-tree subset with all eligible trees."""

    subset_summary = json.loads((subset_output_dir / "run_summary.json").read_text())
    subset_metrics = pd.read_csv(subset_output_dir / "baseline_and_rashomon_metrics.csv")
    subset_points = pd.read_csv(
        subset_output_dir / "test_point_instability_function_weighted.csv"
    )
    left = subset_points.loc[
        :, ["date", "instability_score", "instability_category", "positive_vote_fraction"]
    ]
    right = complete_function_points.loc[
        :, ["date", "instability_score", "instability_category", "positive_vote_fraction"]
    ]
    aligned = left.merge(
        right,
        on="date",
        how="inner",
        validate="one_to_one",
        suffixes=("_subset_5000", "_complete_9542"),
        sort=True,
    )
    if len(aligned) != len(left) or len(aligned) != len(right):
        raise DataValidationError("Subset and complete-set test dates do not align exactly.")
    subset_u = aligned["instability_score_subset_5000"].to_numpy(dtype=float)
    complete_u = aligned["instability_score_complete_9542"].to_numpy(dtype=float)
    dates = aligned["date"].astype(str).to_numpy()
    subset_top = {dates[index] for index in _top_fraction_indices(subset_u)}
    complete_top = {dates[index] for index in _top_fraction_indices(complete_u)}
    subset_high = set(dates[subset_u > 0.50].tolist())
    complete_high = set(dates[complete_u > 0.50].tolist())
    high_union = subset_high | complete_high
    aligned["instability_category_transition"] = (
        aligned["instability_category_subset_5000"].astype(str)
        + " -> "
        + aligned["instability_category_complete_9542"].astype(str)
    )
    transitions = {
        str(key): int(value)
        for key, value in aligned["instability_category_transition"]
        .value_counts()
        .sort_index()
        .items()
    }

    metric_names = ("accuracy", "balanced_accuracy", "f1", "mcc")
    performance: dict[str, Any] = {}
    for model in complete_metrics["model"]:
        performance[str(model)] = {
            metric: {
                "subset_5000": _metric(subset_metrics, str(model), metric),
                "complete_9542": _metric(complete_metrics, str(model), metric),
                "complete_minus_subset": _metric(complete_metrics, str(model), metric)
                - _metric(subset_metrics, str(model), metric),
            }
            for metric in metric_names
        }

    def ranking_correlation(
        subset_path: Path, complete_table: pd.DataFrame, value_column: str
    ) -> dict[str, Any]:
        subset_table = pd.read_csv(subset_path)
        subset_original = subset_table.loc[
            subset_table["aggregation_level"] == "original", ["feature", value_column]
        ]
        complete_original = complete_table.loc[
            complete_table["aggregation_level"] == "original", ["feature", value_column]
        ]
        merged = subset_original.merge(
            complete_original,
            on="feature",
            validate="one_to_one",
            suffixes=("_subset", "_complete"),
        )
        if len(merged) != len(subset_original) or len(merged) != len(complete_original):
            raise DataValidationError("Feature-use rankings do not contain identical features.")
        return {
            "feature_count": len(merged),
            "spearman": _safe_correlation(
                merged[f"{value_column}_subset"].to_numpy(dtype=float),
                merged[f"{value_column}_complete"].to_numpy(dtype=float),
                rank=True,
            ),
            "pearson": _safe_correlation(
                merged[f"{value_column}_subset"].to_numpy(dtype=float),
                merged[f"{value_column}_complete"].to_numpy(dtype=float),
                rank=False,
            ),
        }

    subset_set = subset_summary["set_diagnostics"]
    complete_set = complete_summary["set_diagnostics"]
    report = {
        "date_alignment": "exact_one_to_one",
        "n_aligned_test_dates": len(aligned),
        "set_comparison": {
            "subset_5000": {
                "eligible_tree_count": subset_set["eligible_tree_count_within_epsilon"],
                "extracted_tree_count": subset_set["actual_extracted_tree_count"],
                "extraction_complete": subset_set["all_eligible_trees_extracted"],
                "unique_empirical_functions": subset_set[
                    "unique_empirical_prediction_function_count"
                ],
                "functional_uniqueness_ratio": subset_set["functional_uniqueness_ratio"],
            },
            "complete_9542": {
                "eligible_tree_count": complete_set["eligible_tree_count_within_epsilon"],
                "extracted_tree_count": complete_set["actual_extracted_tree_count"],
                "extraction_complete": complete_set["all_eligible_trees_extracted"],
                "unique_empirical_functions": complete_set[
                    "unique_empirical_prediction_function_count"
                ],
                "functional_uniqueness_ratio": complete_set["functional_uniqueness_ratio"],
            },
        },
        "performance": performance,
        "function_weighted_instability": {
            "subset_5000": subset_summary["instability"]["primary_function_weighted"],
            "complete_9542": complete_summary["instability"]["primary_function_weighted"],
            "spearman_correlation_u": _safe_correlation(subset_u, complete_u, rank=True),
            "pearson_correlation_u": _safe_correlation(subset_u, complete_u, rank=False),
            "mean_absolute_difference_u": float(np.mean(np.abs(subset_u - complete_u))),
            "maximum_absolute_difference_u": float(np.max(np.abs(subset_u - complete_u))),
            "top_10_percent_overlap": {
                "intersection_count": len(subset_top & complete_top),
                "set_size": len(subset_top),
                "overlap_fraction": len(subset_top & complete_top) / len(subset_top),
            },
            "u_above_0_50_overlap": {
                "subset_count": len(subset_high),
                "complete_count": len(complete_high),
                "intersection_count": len(subset_high & complete_high),
                "union_count": len(high_union),
                "jaccard": (
                    len(subset_high & complete_high) / len(high_union)
                    if high_union
                    else 1.0
                ),
            },
            "instability_category_transitions": transitions,
        },
        "feature_use_ranking_correlation": {
            "tree_weighted_original_features": ranking_correlation(
                subset_output_dir / "feature_use_tree_weighted.csv",
                complete_feature_tree,
                "percentage_models_using_feature",
            ),
            "function_weighted_original_features": ranking_correlation(
                subset_output_dir / "feature_use_function_weighted.csv",
                complete_feature_function,
                "percentage_empirical_functions_with_any_member_using_feature",
            ),
        },
        "interpretation": (
            "The complete eligible set is the definitive descriptive result for this fixed "
            "MHD 15 m configuration; the previous 5000-tree run remains an extraction-"
            "sensitivity analysis."
        ),
    }
    return aligned, report


def enrich_point_output(
    points: pd.DataFrame,
    reference_prediction: np.ndarray,
    split_test: pd.DataFrame,
    prepared_daily: pd.DataFrame,
    feature_columns: tuple[str, ...],
) -> pd.DataFrame:
    output = _format_point_output(
        points, reference_prediction, split_test, prepared_daily
    )
    for feature in feature_columns:
        output[feature] = split_test[feature].to_numpy()
    output["previous_day_co2"] = split_test["co2_lag_1"].to_numpy(dtype=float)
    output["actual_next_day_co2_change"] = split_test["target_delta"].to_numpy(
        dtype=float
    )
    output["actual_next_day_co2"] = (
        output["co2"].to_numpy(dtype=float)
        + output["actual_next_day_co2_change"].to_numpy(dtype=float)
    )
    output["actual_next_day_direction"] = np.where(
        output["true_label"].to_numpy(dtype=np.uint8) == 1,
        "increase",
        "not_increase",
    )
    output["target_date"] = pd.to_datetime(
        split_test["target_timestamp"]
    ).dt.strftime("%Y-%m-%d").to_numpy()
    if output["date"].duplicated().any() or len(output) != len(split_test):
        raise DataValidationError("Formal point output lost exact test-date alignment.")
    return output


def build_instability_error_analysis(
    function_output: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    columns = [
        "date",
        "instability_score",
        "majority_correct_indicator",
        "reference_tree_prediction",
        "true_label",
        "correct_model_fraction",
        "actual_next_day_co2_change",
        "co2_std_7",
        "co2_std_30",
        "co2_slope_7",
        "co2_slope_30",
        "valid_hours",
        "coverage_ratio",
        "instability_category",
    ]
    table = function_output.loc[:, columns].copy()
    table["reference_tree_correct"] = (
        table["reference_tree_prediction"].to_numpy(dtype=np.uint8)
        == table["true_label"].to_numpy(dtype=np.uint8)
    )
    table["absolute_next_day_co2_change"] = table[
        "actual_next_day_co2_change"
    ].abs()
    table["high_instability"] = table["instability_score"] > 0.50
    high = table.loc[table["high_instability"]]
    low = table.loc[~table["high_instability"]]
    correct = table.loc[table["majority_correct_indicator"]]
    incorrect = table.loc[~table["majority_correct_indicator"]]
    u = table["instability_score"].to_numpy(dtype=float)
    correct_fraction = table["correct_model_fraction"].to_numpy(dtype=float)
    summary = {
        "definition": {
            "high_instability": "U > 0.50",
            "low_instability": "U <= 0.50",
            "error": "function-weighted majority vote is incorrect",
        },
        "high_instability_date_count": len(high),
        "low_instability_date_count": len(low),
        "error_rate_high_instability": float(
            (~high["majority_correct_indicator"]).mean()
        ),
        "error_rate_low_instability": float(
            (~low["majority_correct_indicator"]).mean()
        ),
        "median_u_majority_correct": float(correct["instability_score"].median()),
        "median_u_majority_incorrect": float(incorrect["instability_score"].median()),
        "association_u_correct_model_fraction": {
            "spearman": _safe_correlation(u, correct_fraction, rank=True),
            "pearson": _safe_correlation(u, correct_fraction, rank=False),
        },
        "category_counts": {
            str(key): int(value)
            for key, value in table["instability_category"].value_counts().items()
        },
        "interpretation_warning": (
            "These are descriptive associations; predictive instability is not claimed "
            "to cause prediction error."
        ),
    }
    return table, summary


def _groups_from_manifest(
    binary_columns: pd.Index,
    manifest: dict[str, Any],
    original_feature_names: tuple[str, ...],
) -> tuple[dict[str, str], dict[str, list[int]], dict[str, list[int]]]:
    mapping = {
        item["output_feature"]: item["source_feature"] for item in manifest["features"]
    }
    original: dict[str, list[int]] = {}
    family: dict[str, list[int]] = {}
    for index, binary_name in enumerate(binary_columns.astype(str)):
        source = mapping[binary_name]
        original.setdefault(source, []).append(index)
        family.setdefault(_feature_family(source), []).append(index)
    for source in original_feature_names:
        original.setdefault(source, [])
        family.setdefault(_feature_family(source), [])
    return mapping, original, family


def _feature_usage_sets(
    result: PraxisRunResult,
    feature_indices: Iterable[int],
) -> tuple[set[int], int]:
    index_set = set(int(value) for value in feature_indices)
    users = {
        position
        for position, used in enumerate(result.used_feature_indices)
        if index_set.intersection(used)
    }
    split_count = int(
        sum(
            count
            for counts in result.feature_split_counts
            for feature, count in counts.items()
            if feature in index_set
        )
    )
    return users, split_count


def build_formal_feature_tables(
    *,
    result: PraxisRunResult,
    binary_columns: pd.Index,
    manifest: dict[str, Any],
    original_feature_names: tuple[str, ...],
    deduplication: FunctionalDeduplication,
    function_points: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    mapping, original_groups, family_groups = _groups_from_manifest(
        binary_columns, manifest, original_feature_names
    )
    tree_count = len(result.evaluated_tree_indices)
    function_representatives = np.asarray(deduplication.representative_indices, dtype=int)
    function_count = len(function_representatives)
    minimum_positions = set(
        np.flatnonzero(np.isclose(result.objectives, result.minimum_objective)).tolist()
    )
    high_mask = function_points["instability"].to_numpy(dtype=float) > 0.50
    function_predictions = result.test_predictions[function_representatives]
    majority = (function_predictions.mean(axis=0) >= 0.5).astype(np.uint8)
    disagreeing_trees = {
        position
        for position in range(tree_count)
        if high_mask.any()
        and np.any(result.test_predictions[position, high_mask] != majority[high_mask])
    }
    disagreeing_functions = {
        function_position
        for function_position, representative in enumerate(function_representatives)
        if high_mask.any()
        and np.any(result.test_predictions[representative, high_mask] != majority[high_mask])
    }

    def rows_for_groups(
        groups: dict[str, list[int]], aggregation_level: str
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        tree_rows: list[dict[str, Any]] = []
        function_rows: list[dict[str, Any]] = []
        for label, indices in groups.items():
            tree_users, split_count = _feature_usage_sets(result, indices)
            functions_any_member = {
                function_position
                for function_position, members in enumerate(deduplication.groups)
                if any(member in tree_users for member in members)
            }
            functions_representative = {
                function_position
                for function_position, representative in enumerate(function_representatives)
                if representative in tree_users
            }
            representative_split_count = int(
                sum(
                    count
                    for representative in function_representatives
                    for feature, count in result.feature_split_counts[representative].items()
                    if feature in set(indices)
                )
            )
            family = label if aggregation_level == "family" else _feature_family(
                mapping[label] if aggregation_level == "binary" else label
            )
            tree_rows.append(
                {
                    "aggregation_level": aggregation_level,
                    "feature": label,
                    "original_feature": (
                        mapping[label] if aggregation_level == "binary" else label
                    ),
                    "feature_family": family,
                    "split_frequency": split_count,
                    "model_count_using_feature": len(tree_users),
                    "percentage_models_using_feature": len(tree_users) / tree_count * 100.0,
                    "minimum_objective_model_count_using_feature": len(
                        tree_users & minimum_positions
                    ),
                    "minimum_objective_model_percentage_using_feature": (
                        len(tree_users & minimum_positions) / len(minimum_positions) * 100.0
                    ),
                    "high_u_disagreeing_model_count_using_feature": len(
                        tree_users & disagreeing_trees
                    ),
                    "high_u_disagreeing_model_percentage_using_feature": (
                        len(tree_users & disagreeing_trees) / len(disagreeing_trees) * 100.0
                        if disagreeing_trees
                        else np.nan
                    ),
                }
            )
            function_rows.append(
                {
                    "aggregation_level": aggregation_level,
                    "feature": label,
                    "original_feature": (
                        mapping[label] if aggregation_level == "binary" else label
                    ),
                    "feature_family": family,
                    "representative_split_frequency": representative_split_count,
                    "empirical_function_count_with_any_member_using_feature": len(
                        functions_any_member
                    ),
                    "percentage_empirical_functions_with_any_member_using_feature": (
                        len(functions_any_member) / function_count * 100.0
                    ),
                    "empirical_function_count_with_representative_using_feature": len(
                        functions_representative
                    ),
                    "percentage_empirical_functions_with_representative_using_feature": (
                        len(functions_representative) / function_count * 100.0
                    ),
                    "high_u_disagreeing_function_count_using_feature": len(
                        functions_any_member & disagreeing_functions
                    ),
                    "high_u_disagreeing_function_percentage_using_feature": (
                        len(functions_any_member & disagreeing_functions)
                        / len(disagreeing_functions)
                        * 100.0
                        if disagreeing_functions
                        else np.nan
                    ),
                }
            )
        return tree_rows, function_rows

    binary_groups = {name: [index] for index, name in enumerate(binary_columns.astype(str))}
    binary_tree, binary_function = rows_for_groups(binary_groups, "binary")
    original_tree, original_function = rows_for_groups(original_groups, "original")
    family_tree, family_function = rows_for_groups(family_groups, "family")
    tree_table = pd.DataFrame(binary_tree + original_tree).sort_values(
        ["aggregation_level", "split_frequency", "feature"],
        ascending=[True, False, True],
    )
    function_table = pd.DataFrame(binary_function + original_function).sort_values(
        [
            "aggregation_level",
            "percentage_empirical_functions_with_any_member_using_feature",
            "feature",
        ],
        ascending=[True, False, True],
    )
    family_tree_table = pd.DataFrame(family_tree).add_prefix("tree_")
    family_function_table = pd.DataFrame(family_function).add_prefix("function_")
    family_table = family_tree_table.merge(
        family_function_table,
        left_on="tree_feature",
        right_on="function_feature",
        validate="one_to_one",
    )
    summary = {
        "tree_count": tree_count,
        "empirical_function_count": function_count,
        "minimum_objective_tree_count": len(minimum_positions),
        "high_instability_point_count": int(high_mask.sum()),
        "trees_disagreeing_on_high_u_dates": len(disagreeing_trees),
        "functions_disagreeing_on_high_u_dates": len(disagreeing_functions),
        "interpretation_warning": (
            "Split frequency and feature use are descriptive; they are not causal or "
            "physical importance measures."
        ),
    }
    return tree_table, function_table, family_table, summary


def build_representative_dates(
    *,
    function_output: pd.DataFrame,
    function_predictions: np.ndarray,
    function_ids: list[str],
    x_test_binary: pd.DataFrame,
    prepared_daily: pd.DataFrame,
    epsilon_comparison: pd.DataFrame,
) -> pd.DataFrame:
    points = function_output.copy()
    points["date"] = points["date"].astype(str)
    changed_dates = set(
        epsilon_comparison.loc[
            epsilon_comparison["instability_category_epsilon_0_01"]
            != epsilon_comparison["instability_category_epsilon_0_03"],
            "date",
        ].astype(str)
    )
    selections = (
        (
            points.sort_values(
                ["instability_score", "date"], ascending=[False, True], kind="stable"
            ).head(10),
            "top_10_highest_function_weighted_u",
        ),
        (
            points.loc[points["instability_category"] == "stable_correct"]
            .sort_values("date")
            .head(10),
            "stable_correct_descriptive_sample",
        ),
        (
            points.loc[points["instability_category"] == "stable_incorrect"]
            .sort_values("date")
            .head(10),
            "stable_incorrect_descriptive_sample",
        ),
        (
            points.loc[np.isclose(points["instability_score"], 1.0)]
            .sort_values("date")
            .head(20),
            "u_equals_1_up_to_20",
        ),
        (
            points.loc[points["date"].isin(changed_dates)].sort_values("date"),
            "category_changed_between_epsilon_0_01_and_0_03",
        ),
    )
    reasons: dict[str, set[str]] = {}
    for frame, reason in selections:
        for date in frame["date"]:
            reasons.setdefault(str(date), set()).add(reason)
    position_by_date = {
        date.strftime("%Y-%m-%d"): position
        for position, date in enumerate(x_test_binary.index)
    }
    rows: list[dict[str, Any]] = []
    for date_string, selected_reasons in reasons.items():
        point = points.loc[points["date"] == date_string].iloc[0].to_dict()
        position = position_by_date[date_string]
        timestamp = pd.Timestamp(date_string)
        active = x_test_binary.columns[
            x_test_binary.iloc[position].to_numpy(dtype=np.uint8) == 1
        ].astype(str).tolist()
        trajectory = prepared_daily.loc[
            timestamp - pd.Timedelta(days=6) : timestamp, "co2"
        ]
        point.update(
            {
                "selection_reason": ";".join(sorted(selected_reasons)),
                "active_binary_conditions": json.dumps(active),
                "recent_7_day_co2_trajectory": json.dumps(
                    {
                        date.strftime("%Y-%m-%d"): (
                            None if pd.isna(value) else float(value)
                        )
                        for date, value in trajectory.items()
                    }
                ),
            }
        )
        for function_position, function_id in enumerate(function_ids):
            point[f"{function_id}_prediction"] = int(
                function_predictions[function_position, position]
            )
        rows.append(point)
    return pd.DataFrame(rows).sort_values(
        ["instability_score", "date"], ascending=[False, True], kind="stable"
    )


def create_diagnostic_figures(
    *,
    output_dir: Path,
    function_output: pd.DataFrame,
    controlled_points: pd.DataFrame,
    feature_family: pd.DataFrame,
    prepared_daily: pd.DataFrame,
    result_scope_label: str,
    series_label: str = "MHD",
) -> list[str]:
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.to_datetime(function_output["date"])
    u = function_output["instability_score"].to_numpy(dtype=float)
    p = function_output["positive_vote_fraction"].to_numpy(dtype=float)
    created: list[str] = []

    def save(name: str) -> None:
        path = figure_dir / name
        plt.tight_layout()
        plt.savefig(path, dpi=160, bbox_inches="tight")
        plt.close()
        created.append(str(path.relative_to(output_dir)))

    plt.figure(figsize=(12, 4))
    plt.plot(dates, u, color="#285f8f", linewidth=1)
    plt.axhline(0.50, color="#b03a2e", linestyle="--", linewidth=1)
    plt.ylabel("Instability U")
    plt.xlabel("Test date")
    plt.title(f"{series_label} test-period predictive instability ({result_scope_label})")
    save("01_instability_timeline.png")

    plt.figure(figsize=(12, 4))
    plt.plot(dates, p, color="#148f77", linewidth=1)
    plt.axhline(0.5, color="#666666", linestyle="--", linewidth=1)
    plt.ylim(-0.03, 1.03)
    plt.ylabel("Positive-vote fraction")
    plt.xlabel("Test date")
    plt.title(f"{series_label} positive-vote fraction ({result_scope_label})")
    save("02_positive_vote_fraction.png")

    plt.figure(figsize=(7, 4))
    plt.hist(u, bins=np.linspace(0, 1, 21), color="#5b8db8", edgecolor="white")
    plt.xlabel("Instability U")
    plt.ylabel("Test-date count")
    plt.title(f"Distribution of point instability ({result_scope_label})")
    save("03_instability_histogram.png")

    comparison = controlled_points.loc[:, ["date", "instability_score"]].merge(
        function_output.loc[:, ["date", "instability_score"]],
        on="date",
        validate="one_to_one",
        suffixes=("_epsilon_0_01", "_epsilon_0_03"),
    )
    plt.figure(figsize=(6, 6))
    plt.scatter(
        comparison["instability_score_epsilon_0_01"],
        comparison["instability_score_epsilon_0_03"],
        s=18,
        alpha=0.65,
        color="#7d3c98",
    )
    plt.plot([0, 1], [0, 1], color="#555555", linestyle="--", linewidth=1)
    plt.xlabel("U at epsilon=0.01")
    plt.ylabel("U at epsilon=0.03")
    plt.title(f"Tolerance sensitivity ({result_scope_label})")
    save("04_epsilon_instability_scatter.png")

    family = feature_family.sort_values(
        "function_percentage_empirical_functions_with_any_member_using_feature",
        ascending=True,
    )
    plt.figure(figsize=(8, 5))
    plt.barh(
        family["tree_feature"],
        family["function_percentage_empirical_functions_with_any_member_using_feature"],
        color="#c47f17",
    )
    plt.xlabel("Empirical functions using family (%)")
    plt.title(f"Feature-family use ({result_scope_label}; descriptive only)")
    save("05_feature_family_usage.png")

    top_dates = function_output.sort_values(
        ["instability_score", "date"], ascending=[False, True]
    ).head(10)
    plt.figure(figsize=(9, 5))
    for _, row in top_dates.iterrows():
        timestamp = pd.Timestamp(row["date"])
        trajectory = prepared_daily.loc[
            timestamp - pd.Timedelta(days=6) : timestamp, "co2"
        ].to_numpy(dtype=float)
        if len(trajectory) == 7:
            plt.plot(range(-6, 1), trajectory, marker="o", markersize=2, alpha=0.65)
    plt.xlabel("Days relative to prediction origin")
    plt.ylabel("Daily CO2 (ppm)")
    plt.title(f"Recent trajectories around highest-U dates ({result_scope_label})")
    save("06_high_u_recent_trajectories.png")
    return created


def _formal_instability_summary(points: pd.DataFrame) -> dict[str, Any]:
    summary = _instability_summary(points)
    summary["standard_deviation_instability"] = float(
        points["instability"].std(ddof=0)
    )
    summary["test_point_count"] = len(points)
    return summary


def run_praxis_formal_analysis(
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
    feature_columns: tuple[str, ...],
    binarization_manifest: dict[str, Any],
    baseline_result: BaselineResult,
    preexisting_cautions: list[str],
) -> dict[str, Any]:
    """Execute a locked MHD depth-3 PRAXIS experiment."""

    output_dir.mkdir(parents=True, exist_ok=True)
    run_mode = config.analysis.run_mode
    is_full_extraction = run_mode == "formal_full"
    is_mhd24 = run_mode in {"mhd24_strict", "mhd24_formal"}
    is_mhd24_strict = run_mode == "mhd24_strict"
    is_pallas_primary = run_mode == "pallas"
    is_pallas_strict_qc = run_mode == "pallas_strict_qc"
    is_pallas = is_pallas_primary or is_pallas_strict_qc
    is_pallas_epsilon001 = is_pallas and np.isclose(config.praxis.epsilon, 0.01)
    is_independent = is_mhd24 or is_pallas
    is_independent_strict = is_mhd24_strict or is_pallas_epsilon001
    requires_90_path_checks = is_full_extraction or is_independent
    controlled_output_dir = (
        output_dir.parent / "praxis_epsilon001"
        if is_independent
        else output_dir.parent / "praxis_controlled"
    )
    formal_subset_output_dir = output_dir.parent / "praxis_formal"
    run_log_path = output_dir / "run_log.txt"
    error_path = output_dir / "error.log"
    runtime_path = output_dir / "runtime_and_memory.json"
    rss_before = _peak_rss_bytes()
    total_started = time.perf_counter()
    tracemalloc.start()
    _append_progress(
        run_log_path,
        (
            f"Pallas strict-QC epsilon={config.praxis.epsilon:.2f} analysis started."
            if is_pallas_strict_qc
            else
            f"Independent Pallas epsilon={config.praxis.epsilon:.2f} analysis started."
            if is_pallas
            else
            f"Independent MHD 24 m epsilon={config.praxis.epsilon:.2f} analysis started."
            if is_mhd24
            else
            "Complete formal MHD epsilon=0.03 eligible-set extraction started."
            if is_full_extraction
            else "Formal MHD epsilon=0.03 analysis started."
        ),
    )
    try:
        split_frames = {
            "train": split_train,
            "validation": split_validation,
            "test": split_test,
        }
        targets = {"train": y_train, "validation": y_validation, "test": y_test}
        binary_frames = {
            "train": x_train_binary,
            "validation": x_validation_binary,
            "test": x_test_binary,
        }
        for name in split_frames:
            _validate_alignment(
                split_frames[name], targets[name], binary_frames[name], name
            )
            if split_frames[name]["target_is_imputed"].astype(bool).any():
                raise DataValidationError(f"The formal {name} split contains an imputed target.")
            target_dates = pd.to_datetime(split_frames[name]["target_timestamp"])
            expected_dates = split_frames[name].index + pd.Timedelta(days=1)
            if not np.array_equal(target_dates.to_numpy(), expected_dates.to_numpy()):
                raise DataValidationError(
                    f"The formal {name} split bridges at least one calendar gap."
                )

        if is_independent_strict:
            reproducibility = perform_independent_reproducibility_check(
                config=config,
                output_dir=output_dir,
                prepared_daily=prepared_daily,
                split_frames=split_frames,
                targets=targets,
                feature_columns=feature_columns,
                binary_frames=binary_frames,
                binarization_manifest=binarization_manifest,
            )
        elif is_full_extraction:
            reproducibility = perform_full_reproducibility_check(
                config=config,
                output_dir=output_dir,
                reference_output_dir=formal_subset_output_dir,
                targets=targets,
                feature_columns=feature_columns,
                binary_frames=binary_frames,
                binarization_manifest=binarization_manifest,
            )
        else:
            reproducibility = perform_formal_reproducibility_check(
                config=config,
                output_dir=output_dir,
                controlled_output_dir=controlled_output_dir,
                prepared_daily=prepared_daily,
                split_frames=split_frames,
                targets=targets,
                feature_columns=feature_columns,
                binary_frames=binary_frames,
                binarization_manifest=binarization_manifest,
            )
        _append_progress(
            run_log_path,
            (
                "Complete-set pre-fit reproducibility lock passed; extraction limit is the "
                "only intended configuration difference."
                if is_independent_strict
                else "Complete-set pre-fit reproducibility lock passed; extraction limit is the "
                "only intended configuration difference."
                if is_full_extraction
                else "Formal reproducibility lock passed; epsilon is the only experimental difference."
            ),
        )

        adapter = PraxisAdapter(
            config.praxis,
            config.project.random_seed,
            progress_callback=lambda message: _append_progress(run_log_path, message),
            path_check_mode=(
                "formal_full_first_middle_last"
                if requires_90_path_checks
                else "formal_first_middle_last"
            ),
            selection_mode="distributed_indices",
        )
        expected = reproducibility.get("expected_count_lock", {})
        result = adapter.fit_generate(
            x_train_binary,
            y_train,
            x_validation_binary,
            x_test_binary,
            expected_minimum_objective=expected.get("minimum_objective"),
            expected_eligible_bound=expected.get("eligible_bound"),
            expected_eligible_trees=expected.get("eligible_tree_count"),
        )
        if is_full_extraction:
            count_checks = [
                _check(
                    "minimum_objective",
                    result.minimum_objective == expected["minimum_objective"],
                    reference=expected["minimum_objective"],
                    full=result.minimum_objective,
                ),
                _check(
                    "formal_eligible_bound",
                    round((1.0 + config.praxis.epsilon) * result.minimum_objective)
                    == expected["eligible_bound"],
                    reference=expected["eligible_bound"],
                    full=round((1.0 + config.praxis.epsilon) * result.minimum_objective),
                ),
                _check(
                    "formal_eligible_tree_count",
                    result.eligible_trees == expected["eligible_tree_count"],
                    reference=expected["eligible_tree_count"],
                    full=result.eligible_trees,
                ),
            ]
            reproducibility["checks"].extend(count_checks)
            reproducibility["unexplained_difference_count"] = int(
                sum(not item["passed"] for item in reproducibility["checks"])
            )
            reproducibility["status"] = (
                "passed"
                if reproducibility["unexplained_difference_count"] == 0
                else "failed"
            )
            write_json(reproducibility, output_dir / "reproducibility_check.json")
            if reproducibility["status"] != "passed":
                raise DataValidationError("Complete-set count reproducibility lock failed.")
        boundary = build_boundary_semantics(result, config.praxis.epsilon)
        write_json(boundary, output_dir / "boundary_semantics.json")
        complete = result.extraction_scope == "complete_eligible_set"
        if complete:
            selection_description = (
                "Complete enumeration of every eligible model index from 0 through "
                f"{result.eligible_trees - 1}."
            )
            limitation = None
        else:
            selection_description = (
                f"Exactly {len(result.evaluated_tree_indices)} deterministic, evenly "
                "distributed model indices spanning "
                f"0 through {result.eligible_trees - 1}; indices include both endpoints."
            )
            limitation = (
                "The extracted subset is not a uniform random sample. Tree- and function-"
                "weighted vote proportions describe the observed index-distributed subset "
                "and do not estimate a uniform distribution over the complete eligible set."
            )
        extraction_semantics = {
            "tree_praxis_version": result.upstream_version,
            "upstream_index_order": (
                "Objective-ordered: tree-praxis 0.0.30 constructs the root histogram in "
                "ascending objective order; indices are deterministic within each objective bucket."
            ),
            "evidence": (
                "Installed package source get_ith_tree_objective/get_ith_tree first locates "
                "the ascending root-histogram objective bucket, then traverses deterministic "
                "leaf and split storage order within that bucket."
            ),
            "api_access": "deterministic direct model-index access",
            "primary_selection_method": result.extraction_selection_mode,
            "selection_description": selection_description,
            "random_sampling_used": False,
            "random_sampling_sensitivity_seeds_applicable": False,
            "selection_limitation": limitation,
            "count_only_preflight": {
                "performed_after_fit_before_model_materialisation": True,
                "internal_represented_tree_count": result.total_enumerated_trees,
                "formal_eligible_tree_count": result.eligible_trees,
                "requested_extraction_limit": config.praxis.max_extracted_trees,
                "expected_complete_extraction": complete,
                "will_reach_requested_extraction_limit": (
                    result.eligible_trees > config.praxis.max_extracted_trees
                ),
                "counting_runtime_seconds": result.counting_runtime_seconds,
            },
            "extraction_status": (
                "complete eligible set" if complete else "index-distributed extracted subset"
            ),
        }
        write_json(extraction_semantics, output_dir / "extraction_semantics.json")
        _append_progress(
            run_log_path,
            f"Boundary resolved: internal={result.internal_objective_bound}, "
            f"formal={boundary['study_defined_eligible_objective_bound']}; "
            f"represented={result.total_enumerated_trees}, eligible={result.eligible_trees}, "
            f"extracted={len(result.evaluated_tree_indices)}.",
        )

        eligible_bound, objectives_valid = validate_objectives_within_bound(
            result.objectives, result.minimum_objective, config.praxis.epsilon
        )
        if eligible_bound != boundary["study_defined_eligible_objective_bound"]:
            raise DataValidationError("Formal eligible bounds were conflated or inconsistent.")
        model_count = len(result.evaluated_tree_indices)
        expected_shapes = {
            "train": (model_count, len(split_train)),
            "validation": (model_count, len(split_validation)),
            "test": (model_count, len(split_test)),
        }
        actual_shapes = {
            "train": result.train_predictions.shape,
            "validation": result.validation_predictions.shape,
            "test": result.test_predictions.shape,
        }
        binary_finite = all(
            np.isfinite(matrix).all()
            and set(np.unique(matrix).tolist()).issubset({0, 1})
            for matrix in (
                result.train_predictions,
                result.validation_predictions,
                result.test_predictions,
            )
        )
        paths_recoverable = (
            result.tree_paths_available
            and len(result.leaf_counts) == model_count
            and np.all(result.leaf_counts >= 1)
            and len(result.feature_split_counts) == model_count
        )
        path_checks_valid = bool(result.path_prediction_checks) and all(
            item["validation_exact_match"] and item["test_exact_match"]
            for item in result.path_prediction_checks
        )
        validation_passed = bool(
            objectives_valid
            and actual_shapes == expected_shapes
            and binary_finite
            and x_validation_binary.index.equals(split_validation.index)
            and x_test_binary.index.equals(split_test.index)
            and paths_recoverable
            and path_checks_valid
        )
        model_validation = {
            "status": "passed" if validation_passed else "failed",
            "extracted_model_count": model_count,
            "prediction_shapes_expected": {
                key: list(value) for key, value in expected_shapes.items()
            },
            "prediction_shapes_actual": {
                key: list(value) for key, value in actual_shapes.items()
            },
            "binary_finite_predictions": binary_finite,
            "exact_validation_date_alignment": x_validation_binary.index.equals(
                split_validation.index
            ),
            "exact_test_date_alignment": x_test_binary.index.equals(split_test.index),
            "formal_eligible_bound": eligible_bound,
            "internal_bound_recorded_separately": result.internal_objective_bound,
            "bounds_not_conflated": eligible_bound
            == boundary["study_defined_eligible_objective_bound"],
            "all_extracted_objectives_within_formal_eligible_bound": objectives_valid,
            "minimum_extracted_objective": float(result.objectives.min()),
            "maximum_extracted_objective": float(result.objectives.max()),
            "paths_leaf_counts_and_feature_usage_recoverable": bool(paths_recoverable),
            "independent_path_reconstruction": {
                "selection_rule": (
                    "every tree if fewer than 90; otherwise first 30, 30 deterministic "
                    "middle positions, and final 30"
                    if requires_90_path_checks
                    else "every tree if fewer than 60; otherwise first 20, 20 deterministic "
                    "middle positions, and final 20"
                ),
                "checked_tree_count": len(result.path_prediction_checks),
                "checks": list(result.path_prediction_checks),
                "all_exact_matches": path_checks_valid,
            },
        }
        write_json(model_validation, output_dir / "model_validation.json")
        if not validation_passed:
            raise DataValidationError("Formal model correctness validation failed.")
        _append_progress(
            run_log_path,
            f"Validated {model_count} models and {len(result.path_prediction_checks)} "
            "independent path reconstructions.",
        )

        deduplication = functional_deduplicate(
            result.validation_predictions, result.test_predictions
        )
        representatives = np.asarray(deduplication.representative_indices, dtype=int)
        function_validation_predictions = result.validation_predictions[representatives]
        function_test_predictions = result.test_predictions[representatives]
        reference_position = int(np.argmin(result.objectives))
        if not np.isclose(result.objectives[reference_position], result.minimum_objective):
            raise DataValidationError("The formal extraction does not contain a minimum tree.")
        reference_prediction = result.test_predictions[reference_position]

        model_rows: list[dict[str, Any]] = []
        for position, tree_id in enumerate(result.evaluated_tree_indices):
            model_rows.append(
                {
                    "sample_position": position,
                    "praxis_tree_index": tree_id,
                    "objective": result.objectives[position],
                    "normalized_objective": result.normalized_objectives[position],
                    "within_formal_eligible_bound": result.objectives[position]
                    <= eligible_bound,
                    "is_reference_tree": position == reference_position,
                    "leaf_count": result.leaf_counts[position],
                    "used_binary_features": json.dumps(
                        _feature_names(
                            result.used_feature_indices[position], x_train_binary.columns
                        )
                    ),
                    "validation_prediction_hash": _prediction_hash(
                        result.validation_predictions[position]
                    ),
                    "test_prediction_hash": _prediction_hash(
                        result.test_predictions[position]
                    ),
                    "extraction_scope": result.extraction_scope,
                }
            )
        pd.DataFrame(model_rows).to_csv(
            output_dir / "extracted_model_summary.csv", index=False
        )

        group_rows: list[dict[str, Any]] = []
        for function_number, members in enumerate(deduplication.groups, start=1):
            representative = members[0]
            group_rows.append(
                {
                    "empirical_function_id": f"function_{function_number:04d}",
                    "group_size": len(members),
                    "representative_tree_id": int(
                        result.evaluated_tree_indices[representative]
                    ),
                    "representative_objective": result.objectives[representative],
                    "leaf_count": result.leaf_counts[representative],
                    "used_features": json.dumps(
                        _feature_names(
                            result.used_feature_indices[representative],
                            x_train_binary.columns,
                        )
                    ),
                    "validation_prediction_hash": _prediction_hash(
                        result.validation_predictions[representative]
                    ),
                    "test_prediction_hash": _prediction_hash(
                        result.test_predictions[representative]
                    ),
                    "structurally_distinct_member_count": len(members),
                    "member_tree_ids": json.dumps(
                        [int(result.evaluated_tree_indices[position]) for position in members]
                    ),
                    "scope_label": (
                        "complete eligible set"
                        if complete
                        else "functions observed in the extracted subset"
                    ),
                }
            )
        group_table = pd.DataFrame(group_rows)
        group_table.to_csv(
            output_dir / "functional_equivalence_groups.csv", index=False
        )
        group_sizes = np.asarray(deduplication.group_sizes, dtype=int)
        objective_function_counts = Counter(
            float(result.objectives[position]) for position in representatives
        )
        equivalence_summary = {
            "equivalence_domain": "combined_validation_and_test_prediction_vectors",
            "scope_label": (
                "complete eligible set"
                if complete
                else "functions observed in the extracted subset"
            ),
            "eligible_tree_count": result.eligible_trees,
            "extracted_tree_count": model_count,
            "unique_empirical_prediction_function_count": len(representatives),
            "functional_uniqueness_ratio": len(representatives) / model_count,
            "proportion_removed_by_deduplication": 1.0
            - len(representatives) / model_count,
            "largest_equivalence_group": int(group_sizes.max()),
            "median_equivalence_group_size": float(np.median(group_sizes)),
            "mean_equivalence_group_size": float(np.mean(group_sizes)),
            "group_size_distribution": {
                str(size): int(count)
                for size, count in sorted(Counter(group_sizes).items())
            },
            "objective_values_associated_with_multiple_prediction_functions": {
                str(objective): count
                for objective, count in sorted(objective_function_counts.items())
                if count > 1
            },
            "primary_weighting": "equal weight per observed empirical prediction function",
        }
        write_json(
            equivalence_summary,
            output_dir / "functional_equivalence_summary.json",
        )

        tree_points = point_instability(
            result.test_predictions,
            y_test,
            threshold=config.analysis.instability_threshold,
            timestamps=split_test.index,
        )
        function_points = point_instability(
            function_test_predictions,
            y_test,
            threshold=config.analysis.instability_threshold,
            timestamps=split_test.index,
        )
        tree_output = enrich_point_output(
            tree_points,
            reference_prediction,
            split_test,
            prepared_daily,
            feature_columns,
        )
        function_output = enrich_point_output(
            function_points,
            reference_prediction,
            split_test,
            prepared_daily,
            feature_columns,
        )
        tree_output.to_csv(
            output_dir / "test_point_instability_tree_weighted.csv", index=False
        )
        function_output.to_csv(
            output_dir / "test_point_instability_function_weighted.csv", index=False
        )

        y_test_array = y_test.to_numpy(dtype=np.uint8)
        tree_vote = (result.test_predictions.mean(axis=0) >= 0.5).astype(np.uint8)
        function_vote = (function_test_predictions.mean(axis=0) >= 0.5).astype(
            np.uint8
        )
        metrics_rows: list[dict[str, Any]] = []
        for model_name, prediction in {
            "greedy_cart": baseline_result.predictions["greedy_cart"],
            "praxis_reference_tree": reference_prediction,
            "rashomon_tree_weighted_majority_vote": tree_vote,
            "rashomon_function_weighted_majority_vote": function_vote,
        }.items():
            tn, fp, fn, tp = confusion_matrix(
                y_test_array, prediction, labels=[0, 1]
            ).ravel()
            if model_name == "greedy_cart":
                result_scope = "independent greedy CART baseline"
            elif model_name == "praxis_reference_tree":
                result_scope = "single minimum-objective eligible PRAXIS tree"
            elif complete:
                result_scope = "complete eligible set"
            else:
                result_scope = "index-distributed extracted subset"
            metrics_rows.append(
                {
                    "model": model_name,
                    **binary_metrics(y_test_array, prediction),
                    "true_positive": int(tp),
                    "true_negative": int(tn),
                    "false_positive": int(fp),
                    "false_negative": int(fn),
                    "result_scope": result_scope,
                }
            )
        metrics_table = pd.DataFrame(metrics_rows)
        metrics_table.to_csv(
            output_dir / "baseline_and_rashomon_metrics.csv", index=False
        )

        convergence_table, convergence_summary = compute_formal_extraction_convergence(
            result.validation_predictions,
            result.test_predictions,
            y_test,
            split_test.index,
            threshold=config.analysis.instability_threshold,
        )
        convergence_table.to_csv(
            output_dir / "extraction_convergence.csv", index=False
        )
        write_json(
            convergence_summary,
            output_dir / "extraction_convergence_summary.json",
        )

        feature_tree, feature_function, feature_family, feature_summary = (
            build_formal_feature_tables(
                result=result,
                binary_columns=x_train_binary.columns,
                manifest=binarization_manifest,
                original_feature_names=feature_columns,
                deduplication=deduplication,
                function_points=function_points,
            )
        )
        feature_tree.to_csv(
            output_dir / "feature_use_tree_weighted.csv", index=False
        )
        feature_function.to_csv(
            output_dir / "feature_use_function_weighted.csv", index=False
        )
        feature_family.to_csv(
            output_dir / "feature_family_summary.csv", index=False
        )

        core_summary: dict[str, Any] = {
            "formal_experiment_status": "analysis_complete_pending_final_classification",
            "praxis_version": result.upstream_version,
            "fit_parameters": {
                "max_depth": config.praxis.depth,
                "lambda_reg": config.praxis.lambda_reg,
                "epsilon": config.praxis.epsilon,
                "lookahead_k": config.praxis.lookahead_k,
                "key_mode": config.praxis.key_mode,
                "max_extracted_trees": config.praxis.max_extracted_trees,
                "random_seed": config.project.random_seed,
            },
            "training_input": {
                "matrix_shape": list(x_train_binary.shape),
                "matrix_dtype": str(x_train_binary.to_numpy().dtype),
                "class_counts": {
                    str(key): int(value)
                    for key, value in y_train.value_counts().sort_index().items()
                },
                "binary_feature_count": x_train_binary.shape[1],
            },
            "set_diagnostics": {
                "minimum_objective": result.minimum_objective,
                "internal_objective_bound": result.internal_objective_bound,
                "eligible_rashomon_bound": eligible_bound,
                "total_represented_tree_count": result.total_enumerated_trees,
                "eligible_tree_count_within_epsilon": result.eligible_trees,
                "requested_extraction_limit": config.praxis.max_extracted_trees,
                "actual_extracted_tree_count": model_count,
                "extraction_scope": result.extraction_scope,
                "all_eligible_trees_extracted": complete,
                "unique_empirical_prediction_function_count": len(representatives),
                "functional_uniqueness_ratio": len(representatives) / model_count,
            },
            "performance_metrics": metrics_table.to_dict(orient="records"),
            "instability": {
                "primary_function_weighted": _formal_instability_summary(function_points),
                "sensitivity_tree_weighted": _formal_instability_summary(tree_points),
                "category_threshold": config.analysis.instability_threshold,
                "continuous_instability_is_primary": True,
            },
            "functional_equivalence": equivalence_summary,
            "extraction_convergence": convergence_summary,
            "feature_use": feature_summary,
            "model_validation": model_validation,
            "reproducibility": reproducibility,
            "boundary_semantics": boundary,
            "extraction_semantics": extraction_semantics,
        }

        epsilon_table = pd.DataFrame()
        if not is_independent_strict:
            epsilon_table, epsilon_report = compare_epsilon_runs(
                controlled_output_dir=controlled_output_dir,
                formal_summary=core_summary,
                formal_metrics=metrics_table,
                formal_points=function_output,
            )
            epsilon_table.to_csv(output_dir / "epsilon_comparison.csv", index=False)
            write_json(epsilon_report, output_dir / "epsilon_comparison.json")
            core_summary["epsilon_0_01_comparison"] = epsilon_report

        if is_full_extraction:
            subset_table, subset_report = compare_subset_with_complete(
                subset_output_dir=formal_subset_output_dir,
                complete_summary=core_summary,
                complete_metrics=metrics_table,
                complete_function_points=function_output,
                complete_feature_tree=feature_tree,
                complete_feature_function=feature_function,
            )
            subset_table.to_csv(
                output_dir / "subset_vs_complete_comparison.csv", index=False
            )
            write_json(
                subset_report,
                output_dir / "subset_vs_complete_comparison.json",
            )
            core_summary["subset_vs_complete_comparison"] = subset_report

        error_table, error_summary = build_instability_error_analysis(function_output)
        error_table.to_csv(
            output_dir / "instability_error_relationship.csv", index=False
        )
        write_json(
            error_summary, output_dir / "instability_error_summary.json"
        )
        core_summary["instability_error_relationship"] = error_summary

        function_ids = group_table["empirical_function_id"].astype(str).tolist()
        if is_independent_strict:
            representative_dates = build_representative_time_points(
                function_output=function_output,
                function_predictions=function_test_predictions,
                function_ids=function_ids,
                x_test_binary=x_test_binary,
                prepared_daily=prepared_daily,
            )
        else:
            representative_dates = build_representative_dates(
                function_output=function_output,
                function_predictions=function_test_predictions,
                function_ids=function_ids,
                x_test_binary=x_test_binary,
                prepared_daily=prepared_daily,
                epsilon_comparison=epsilon_table,
            )
        representative_dates.to_csv(
            output_dir / "representative_time_points.csv", index=False
        )

        scope_label = (
            f"complete eligible set, n={model_count} trees"
            if complete
            else f"index-distributed subset, n={model_count} of {result.eligible_trees} trees"
        )
        if is_independent_strict:
            figures = []
        else:
            controlled_points = pd.read_csv(
                controlled_output_dir / "test_point_instability_function_weighted.csv"
            )
            figures = create_diagnostic_figures(
                output_dir=output_dir,
                function_output=function_output,
                controlled_points=controlled_points,
                feature_family=feature_family,
                prepared_daily=prepared_daily,
                result_scope_label=scope_label,
                series_label=(
                    "Pallas strict QC"
                    if is_pallas_strict_qc
                    else "Pallas"
                    if is_pallas
                    else "MHD"
                ),
            )

        warning_records: list[dict[str, str]] = []
        if error_path.exists():
            warning_records.append(
                {
                    "category": "pre_fit_implementation_recovery",
                    "message": (
                        "The first command attempt stopped before PRAXIS fitting because the "
                        "reproducibility checker referenced a manifest key absent from the "
                        "existing artifact. The lookup was corrected without changing data or "
                        "experimental parameters; the original traceback is preserved."
                    ),
                }
            )
        for caution in preexisting_cautions:
            category = (
                "data_coverage"
                if "coverage" in caution
                else "missing_run_length"
            )
            warning_records.append({"category": category, "message": caution})
        if not complete:
            warning_records.append(
                {
                    "category": "incomplete_extraction",
                    "message": (
                        "Model-level, vote, functional-equivalence, and point-instability "
                        "results are based on a deterministic index-distributed subset."
                    ),
                }
            )
            warning_records.append(
                {
                    "category": "subset_weighting",
                    "message": str(extraction_semantics["selection_limitation"]),
                }
            )
        if result.total_enumerated_trees != result.eligible_trees:
            warning_records.append(
                {
                    "category": "boundary_semantics",
                    "message": (
                        "PRAXIS internal represented count is broader than the formal "
                        "eligible-set count; the formal analyses use only the eligible bound."
                    ),
                }
            )
        if not result.direct_tree_object_available:
            warning_records.append(
                {
                    "category": "path_based_validation",
                    "message": (
                        "tree-praxis exposes public path representations rather than an "
                        "independent tree object; predictions were independently reconstructed "
                        f"from those paths for all {len(result.path_prediction_checks)} selected "
                        "audit trees (every tree was checked when fewer than the requested audit size)."
                    ),
                }
            )
        if (
            not complete
            and convergence_summary["convergence_verdict"] != "strong"
        ):
            warning_records.append(
                {
                    "category": "extraction_convergence",
                    "message": (
                        "Extraction convergence did not satisfy the preregistered strong rule."
                    ),
                }
            )

        if is_pallas_strict_qc:
            decision = (
                f"PALLAS STRICT-QC EPSILON {config.praxis.epsilon:.2f} "
                "SUCCESSFUL WITH CAUTIONS"
                if warning_records
                else f"PALLAS STRICT-QC EPSILON {config.praxis.epsilon:.2f} SUCCESSFUL"
            )
        elif is_pallas:
            decision = (
                f"PALLAS EPSILON {config.praxis.epsilon:.2f} SUCCESSFUL WITH CAUTIONS"
                if warning_records
                else f"PALLAS EPSILON {config.praxis.epsilon:.2f} SUCCESSFUL"
            )
        elif is_mhd24:
            decision = (
                f"MHD 24 M EPSILON {config.praxis.epsilon:.2f} SUCCESSFUL WITH CAUTIONS"
                if warning_records
                else f"MHD 24 M EPSILON {config.praxis.epsilon:.2f} SUCCESSFUL"
            )
        elif is_full_extraction:
            decision = (
                "COMPLETE FORMAL SET SUCCESSFUL WITH CAUTIONS"
                if warning_records
                else "COMPLETE FORMAL SET SUCCESSFUL"
            )
        else:
            decision = (
                "FORMAL MHD EXPERIMENT SUCCESSFUL WITH CAUTIONS"
                if warning_records
                else "FORMAL MHD EXPERIMENT SUCCESSFUL"
            )
        current_python_bytes, peak_python_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        total_runtime = time.perf_counter() - total_started
        rss_after = _peak_rss_bytes()
        runtime = {
            "status": "complete",
            "wall_clock_seconds": {
                "praxis_fit": result.fit_runtime_seconds,
                "count_only_preflight": result.counting_runtime_seconds,
                "model_extraction": result.extraction_runtime_seconds,
                "training_prediction": result.training_prediction_runtime_seconds,
                "validation_prediction": result.validation_prediction_runtime_seconds,
                "test_prediction": result.test_prediction_runtime_seconds,
                "materialisation_and_all_prediction": (
                    result.materialization_and_prediction_runtime_seconds
                ),
                "formal_analysis_total": total_runtime,
            },
            "memory": {
                "process_peak_rss_before_bytes": rss_before,
                "process_peak_rss_after_bytes": rss_after,
                "process_peak_rss_after_mib": rss_after / (1024.0**2),
                "observed_incremental_peak_rss_bytes": max(0, rss_after - rss_before),
                "observed_incremental_peak_rss_mib": max(0, rss_after - rss_before)
                / (1024.0**2),
                "python_tracemalloc_current_bytes": current_python_bytes,
                "python_tracemalloc_peak_bytes": peak_python_bytes,
                "measurement_note": (
                    "ru_maxrss is a process-lifetime peak including native PRAXIS allocations; "
                    "increment is the post-analysis minus pre-fit process peak."
                ),
            },
            "warnings": warning_records,
            "warning_count": len(warning_records),
            "warning_categories": sorted(
                {record["category"] for record in warning_records}
            ),
        }
        write_json(runtime, runtime_path)
        core_summary.update(
            {
                "decision": decision,
                "formal_run_success": True,
                "complete_eligible_set_run": complete,
                "series_role": (
                    "Pallas 12 m R/O-only strict-QC sensitivity"
                    if is_pallas_strict_qc
                    else "independent Pallas 12 m cross-station replication"
                    if is_pallas
                    else "independent MHD 24 m alternative-series replication"
                    if is_mhd24
                    else "frozen MHD 15 m primary series"
                ),
                "runtime_and_memory": runtime,
                "warnings": warning_records,
                "warning_count": len(warning_records),
                "diagnostic_figures": figures,
                "representative_date_count": len(representative_dates),
                "epsilon_0_03_executed": not is_independent_strict,
                "next_step_recommendation": (
                    "Proceed to the locked strict-QC Pallas epsilon=0.03 run."
                    if is_pallas_strict_qc and is_pallas_epsilon001
                    else "Complete the preregistered primary-versus-strict comparison."
                    if is_pallas_strict_qc
                    else "Proceed to the locked Pallas epsilon=0.03 run."
                    if is_pallas_epsilon001
                    else "Complete the preregistered Pallas cross-station analyses."
                    if is_pallas
                    else "Proceed to the locked MHD 24 m epsilon=0.03 run."
                    if is_mhd24_strict
                    else "Complete the MHD 15 m versus 24 m descriptive replication comparison."
                    if is_mhd24
                    else "Proceed to the preregistered MHD 24 m height-sensitivity experiment "
                    "before extending to another station, so height sensitivity is separated "
                    "from between-station variation."
                ),
                "manuscript_primary_result_recommendation": (
                    "Replace the deterministic 5000-tree subset with this complete 9542-tree "
                    "eligible-set analysis as the primary MHD 15 m manuscript result; retain "
                    "the 5000-tree analysis as an extraction-sensitivity comparison."
                    if is_full_extraction
                    else None
                ),
                "error_log_created": error_path.exists(),
                "pre_fit_recovery_note": (
                    "A first attempt stopped before PRAXIS fitting because the reproducibility "
                    "checker expected a non-existent manifest key. The implementation-only "
                    "field lookup was corrected without changing data or experimental parameters; "
                    "the original traceback remains in error.log."
                    if error_path.exists()
                    else None
                ),
            }
        )
        write_json(core_summary, output_dir / "run_summary.json")
        _append_progress(run_log_path, f"Formal analysis completed: {decision}.")
        return core_summary
    except Exception as error:
        if tracemalloc.is_tracing():
            current_python_bytes, peak_python_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        else:
            current_python_bytes = peak_python_bytes = 0
        failure = {
            "status": "failed",
                "decision": (
                    "PALLAS STRICT-QC SENSITIVITY FAILED"
                    if is_pallas_strict_qc
                    else "CROSS-STATION EXPERIMENT FAILED"
                    if is_pallas
                    else "MHD 24 M REPLICATION FAILED"
                    if is_mhd24
                    else
                    "COMPLETE FORMAL SET FAILED"
                    if is_full_extraction
                    else "FORMAL MHD EXPERIMENT FAILED"
            ),
            "exception_type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
            "formal_analysis_elapsed_seconds": time.perf_counter() - total_started,
            "process_peak_rss_bytes": _peak_rss_bytes(),
            "python_tracemalloc_current_bytes": current_python_bytes,
            "python_tracemalloc_peak_bytes": peak_python_bytes,
        }
        error_path.write_text(
            failure["traceback"] + "\n", encoding="utf-8"
        )
        write_json(failure, runtime_path)
        write_json(failure, output_dir / "run_summary.json")
        _append_progress(
            run_log_path,
            f"MHD experiment failed: {type(error).__name__}: {error}",
        )
        raise
