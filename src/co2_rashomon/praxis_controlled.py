"""Depth-3 controlled PRAXIS analysis with reproducibility and convergence checks."""

from __future__ import annotations

import hashlib
import json
import time
import traceback
import tracemalloc
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

from .baselines import BaselineResult, binary_metrics
from .config import ExperimentConfig
from .errors import DataValidationError
from .instability import FunctionalDeduplication, functional_deduplicate, point_instability
from .praxis_adapter import PraxisAdapter, PraxisRunResult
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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_split_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=[0])
    return frame.set_index(frame.columns[0])


def _frame_fingerprint(frame: pd.DataFrame) -> str:
    normalized = frame.copy()
    normalized.index = normalized.index.astype(str)
    hashed = pd.util.hash_pandas_object(normalized, index=True).to_numpy(dtype=np.uint64)
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def _check(name: str, passed: bool, **details: Any) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), **details}


def perform_reproducibility_check(
    *,
    config: ExperimentConfig,
    controlled_output_dir: Path,
    smoke_output_dir: Path,
    prepared_daily: pd.DataFrame,
    split_frames: dict[str, pd.DataFrame],
    targets: dict[str, pd.Series],
    feature_columns: tuple[str, ...],
    binary_frames: dict[str, pd.DataFrame],
    binarization_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Compare controlled inputs with saved smoke artifacts before PRAXIS fitting."""

    required = [
        smoke_output_dir / "run_config.yaml",
        smoke_output_dir / "data" / "prepared_daily.csv",
        smoke_output_dir / "metadata" / "binarization_manifest.json",
    ]
    required.extend(
        smoke_output_dir / "data" / f"features_{name}.csv"
        for name in ("train", "validation", "test")
    )
    required.extend(
        smoke_output_dir / "data" / f"binary_{name}.csv"
        for name in ("train", "validation", "test")
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise DataValidationError(f"Smoke reproducibility artifacts are missing: {missing}")

    smoke_config = yaml.safe_load((smoke_output_dir / "run_config.yaml").read_text())
    controlled_config = yaml.safe_load(yaml.safe_dump(config.as_serializable_dict()))
    checks: list[dict[str, Any]] = []

    smoke_data_path = Path(smoke_config["data"]["path"]).resolve()
    controlled_data_path = config.data.path.resolve()
    smoke_raw_checksum = sha256_file(smoke_data_path)
    controlled_raw_checksum = sha256_file(controlled_data_path)
    checks.append(
        _check(
            "raw_mhd_daily_dataset_checksum",
            smoke_raw_checksum == controlled_raw_checksum,
            smoke_checksum=smoke_raw_checksum,
            controlled_checksum=controlled_raw_checksum,
            smoke_path=str(smoke_data_path),
            controlled_path=str(controlled_data_path),
            note=(
                "The original smoke run did not archive a raw checksum; this comparison re-reads "
                "its resolved source path and is reinforced by the saved prepared-data snapshot."
            ),
        )
    )

    smoke_prepared = pd.read_csv(
        smoke_output_dir / "data" / "prepared_daily.csv", parse_dates=[0]
    ).set_index("timestamp")
    controlled_prepared_path = controlled_output_dir / "data" / "prepared_daily.csv"
    controlled_prepared = pd.read_csv(controlled_prepared_path, parse_dates=[0]).set_index(
        "timestamp"
    )
    checks.append(
        _check(
            "retained_daily_rows_and_values",
            smoke_prepared.equals(controlled_prepared),
            smoke_total_rows=len(smoke_prepared),
            controlled_total_rows=len(controlled_prepared),
            smoke_retained_co2_rows=int(smoke_prepared["co2"].notna().sum()),
            controlled_retained_co2_rows=int(controlled_prepared["co2"].notna().sum()),
            smoke_snapshot_sha256=sha256_file(
                smoke_output_dir / "data" / "prepared_daily.csv"
            ),
            controlled_snapshot_sha256=sha256_file(controlled_prepared_path),
        )
    )
    observed_heights = sorted(
        float(value) for value in prepared_daily["intake_height"].dropna().unique()
    )
    checks.append(
        _check(
            "selected_height",
            observed_heights == [15.0]
            and config.data.expected_intake_height == 15.0
            and float(smoke_config["data"]["expected_intake_height"]) == 15.0,
            observed_heights=observed_heights,
            expected_height=15.0,
        )
    )

    comparable_sections = ("data", "features", "target", "split", "binarization")
    for section in comparable_sections:
        smoke_section = smoke_config[section]
        controlled_section = controlled_config[section]
        checks.append(
            _check(
                f"configuration_section_{section}",
                smoke_section == controlled_section,
                smoke=smoke_section,
                controlled=controlled_section,
            )
        )

    smoke_manifest = json.loads(
        (smoke_output_dir / "metadata" / "binarization_manifest.json").read_text()
    )
    checks.append(
        _check(
            "training_only_binarisation_manifest_and_thresholds",
            smoke_manifest == binarization_manifest,
            implementation="TrainingQuantileBinarizer",
            fitting_partition="training_only",
            smoke_binary_features=smoke_manifest["n_output_features"],
            controlled_binary_features=binarization_manifest["n_output_features"],
        )
    )

    for name in ("train", "validation", "test"):
        smoke_features = _read_split_csv(
            smoke_output_dir / "data" / f"features_{name}.csv"
        )
        smoke_features["target_timestamp"] = pd.to_datetime(
            smoke_features["target_timestamp"]
        )
        controlled_with_target = _read_split_csv(
            controlled_output_dir / "data" / f"features_{name}.csv"
        )
        controlled_with_target["target_timestamp"] = pd.to_datetime(
            controlled_with_target["target_timestamp"]
        )
        smoke_features.index.name = controlled_with_target.index.name
        checks.append(
            _check(
                f"{name}_supervised_dates_labels_features_and_gap_handling",
                smoke_features.equals(controlled_with_target),
                smoke_rows=len(smoke_features),
                controlled_rows=len(controlled_with_target),
                smoke_start=str(smoke_features.index.min().date()),
                controlled_start=str(controlled_with_target.index.min().date()),
                smoke_end=str(smoke_features.index.max().date()),
                controlled_end=str(controlled_with_target.index.max().date()),
                smoke_fingerprint=_frame_fingerprint(smoke_features),
                controlled_fingerprint=_frame_fingerprint(controlled_with_target),
            )
        )
        smoke_binary = _read_split_csv(
            smoke_output_dir / "data" / f"binary_{name}.csv"
        ).astype(np.uint8)
        controlled_binary = binary_frames[name].copy().astype(np.uint8)
        smoke_binary.index.name = controlled_binary.index.name
        checks.append(
            _check(
                f"{name}_binary_matrix",
                smoke_binary.equals(controlled_binary),
                smoke_shape=list(smoke_binary.shape),
                controlled_shape=list(controlled_binary.shape),
                smoke_fingerprint=_frame_fingerprint(smoke_binary),
                controlled_fingerprint=_frame_fingerprint(controlled_binary),
            )
        )

    passed = all(item["passed"] for item in checks)
    report = {
        "status": "passed" if passed else "failed",
        "reference_smoke_output": str(smoke_output_dir.resolve()),
        "controlled_output": str(controlled_output_dir.resolve()),
        "checks": checks,
        "unexplained_difference_count": int(sum(not item["passed"] for item in checks)),
        "praxis_parameters_intentionally_different": {
            "smoke": smoke_config["praxis"],
            "controlled": controlled_config["praxis"],
        },
    }
    write_json(report, controlled_output_dir / "reproducibility_check.json")
    if not passed:
        failed = [item["name"] for item in checks if not item["passed"]]
        raise DataValidationError(
            f"Controlled-run reproducibility check failed for: {failed}"
        )
    return report


def validate_objectives_within_bound(
    objectives: np.ndarray, minimum_objective: float, epsilon: float
) -> tuple[int, bool]:
    bound = round((1.0 + epsilon) * minimum_objective)
    return bound, bool(np.all(np.asarray(objectives, dtype=float) <= bound))


def align_instability_by_date(
    depth2: pd.DataFrame, depth3: pd.DataFrame
) -> pd.DataFrame:
    if depth2["date"].duplicated().any() or depth3["date"].duplicated().any():
        raise DataValidationError("Depth comparison contains duplicate dates.")
    merged = depth2.loc[:, ["date", "instability_score"]].merge(
        depth3.loc[:, ["date", "instability_score"]],
        on="date",
        how="inner",
        suffixes=("_depth2", "_depth3"),
        validate="one_to_one",
        sort=True,
    )
    if len(merged) != len(depth2) or len(merged) != len(depth3):
        raise DataValidationError("Depth-2 and depth-3 instability dates do not align exactly.")
    return merged


def _safe_correlation(left: np.ndarray, right: np.ndarray, *, rank: bool) -> float | None:
    left_values = np.asarray(left, dtype=float)
    right_values = np.asarray(right, dtype=float)
    if rank:
        left_values = pd.Series(left_values).rank(method="average").to_numpy()
        right_values = pd.Series(right_values).rank(method="average").to_numpy()
    if np.array_equal(left_values, right_values):
        return 1.0
    if np.std(left_values) == 0 or np.std(right_values) == 0:
        return None
    return float(np.corrcoef(left_values, right_values)[0, 1])


def _top_fraction_indices(values: np.ndarray, fraction: float = 0.10) -> set[int]:
    count = max(1, int(np.ceil(len(values) * fraction)))
    order = np.argsort(-np.asarray(values, dtype=float), kind="stable")
    return set(int(value) for value in order[:count])


def compute_extraction_convergence(
    validation_predictions: np.ndarray,
    test_predictions: np.ndarray,
    y_test: pd.Series,
    timestamps: pd.Index,
    *,
    threshold: float,
    seed: int,
    requested_levels: tuple[int, ...] = (100, 500, 1000, 2500, 5000),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Recompute functional groups for nested deterministic model subsamples."""

    model_count = test_predictions.shape[0]
    if validation_predictions.shape[0] != model_count or model_count < 1:
        raise DataValidationError("Convergence inputs must contain matching extracted models.")
    rng = np.random.default_rng(seed)
    deterministic_order = rng.permutation(model_count)
    levels = [level for level in requested_levels if level <= model_count]
    if model_count not in levels:
        levels.append(model_count)
    levels = sorted(set(levels))

    estimates: dict[int, dict[str, Any]] = {}
    for level in levels:
        positions = deterministic_order[:level]
        dedup = functional_deduplicate(
            validation_predictions[positions], test_predictions[positions]
        )
        representatives = positions[np.asarray(dedup.representative_indices, dtype=int)]
        function_predictions = test_predictions[representatives]
        points = point_instability(
            function_predictions,
            y_test,
            threshold=threshold,
            timestamps=timestamps,
        )
        majority = (function_predictions.mean(axis=0) >= 0.5).astype(np.uint8)
        estimates[level] = {
            "instability": points["instability"].to_numpy(dtype=float),
            "unique_functions": len(dedup.representative_indices),
            "balanced_accuracy": float(
                balanced_accuracy_score(y_test.to_numpy(dtype=np.uint8), majority)
            ),
        }

    reference_level = max(levels)
    reference = estimates[reference_level]
    reference_u = reference["instability"]
    reference_top = _top_fraction_indices(reference_u)
    reference_high = set(np.flatnonzero(reference_u > 0.50).tolist())
    rows = []
    for level in levels:
        estimate = estimates[level]
        values = estimate["instability"]
        top = _top_fraction_indices(values)
        high = set(np.flatnonzero(values > 0.50).tolist())
        union_high = high | reference_high
        rows.append(
            {
                "extraction_level": level,
                "is_largest_extracted_reference": level == reference_level,
                "sampling_procedure": (
                    f"nested prefixes of NumPy default_rng(seed={seed}) permutation of "
                    "extracted sample positions"
                ),
                "functional_groups_recomputed": True,
                "unique_empirical_functions": estimate["unique_functions"],
                "spearman_correlation_u": _safe_correlation(values, reference_u, rank=True),
                "pearson_correlation_u": _safe_correlation(values, reference_u, rank=False),
                "mean_absolute_difference_u": float(np.mean(np.abs(values - reference_u))),
                "maximum_absolute_difference_u": float(np.max(np.abs(values - reference_u))),
                "top_10_percent_overlap_fraction": float(
                    len(top & reference_top) / len(reference_top)
                ),
                "u_above_0_50_count": len(high),
                "u_above_0_50_reference_count": len(reference_high),
                "u_above_0_50_intersection_count": len(high & reference_high),
                "u_above_0_50_jaccard": (
                    float(len(high & reference_high) / len(union_high))
                    if union_high
                    else 1.0
                ),
                "difference_in_mean_u": float(np.mean(values) - np.mean(reference_u)),
                "majority_vote_balanced_accuracy": estimate["balanced_accuracy"],
                "difference_in_majority_vote_balanced_accuracy": float(
                    estimate["balanced_accuracy"] - reference["balanced_accuracy"]
                ),
            }
        )
    table = pd.DataFrame(rows)
    comparison_rows = table.loc[~table["is_largest_extracted_reference"]]
    if comparison_rows.empty:
        verdict = "insufficient_available_levels"
    else:
        last = comparison_rows.iloc[-1]
        strong = (
            pd.notna(last["spearman_correlation_u"])
            and float(last["spearman_correlation_u"]) >= 0.98
            and pd.notna(last["pearson_correlation_u"])
            and float(last["pearson_correlation_u"]) >= 0.98
            and float(last["mean_absolute_difference_u"]) <= 0.02
            and float(last["maximum_absolute_difference_u"]) <= 0.10
            and float(last["top_10_percent_overlap_fraction"]) >= 0.90
            and float(last["u_above_0_50_jaccard"]) >= 0.90
            and abs(float(last["difference_in_majority_vote_balanced_accuracy"])) <= 0.01
        )
        verdict = "strong" if strong else "not_strong"
    summary = {
        "requested_levels": list(requested_levels),
        "evaluated_levels": levels,
        "largest_extracted_reference": reference_level,
        "unavailable_levels": [level for level in requested_levels if level > model_count],
        "functional_groups_recomputed_at_every_level": True,
        "convergence_verdict": verdict,
        "strong_definition": (
            "At the largest non-reference level: Spearman and Pearson >=0.98, mean absolute "
            "U difference <=0.02, maximum difference <=0.10, top-10% and U>0.50 overlap "
            ">=0.90, and balanced-accuracy difference <=0.01."
        ),
    }
    return table, summary


def _feature_family(source_feature: str) -> str:
    if source_feature.startswith("co2_lag_"):
        return "lag"
    if source_feature.startswith("co2_change_"):
        return "difference"
    if source_feature.startswith("co2_mean_"):
        return "rolling_mean"
    if source_feature.startswith("co2_std_"):
        return "rolling_standard_deviation"
    if source_feature.startswith("co2_slope_"):
        return "slope"
    if source_feature.startswith("co2_range_"):
        return "range"
    if source_feature.startswith(("month_", "season_")):
        return "calendar"
    if source_feature.startswith(
        ("valid_hours", "is_imputed", "imputed_days", "imputed_ratio", "max_imputed")
    ):
        return "data_quality"
    return "other"


def build_feature_use_tables(
    *,
    result: PraxisRunResult,
    binary_columns: pd.Index,
    binarization_manifest: dict[str, Any],
    deduplication: FunctionalDeduplication,
    function_points: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    mapping = {
        item["output_feature"]: item["source_feature"]
        for item in binarization_manifest["features"]
    }
    tree_count = len(result.evaluated_tree_indices)
    minimum_positions = set(
        np.flatnonzero(np.isclose(result.objectives, result.minimum_objective)).tolist()
    )
    high_mask = function_points["instability"].to_numpy(dtype=float) > 0.50
    function_representatives = np.asarray(deduplication.representative_indices, dtype=int)
    function_predictions = result.test_predictions[function_representatives]
    function_majority = (function_predictions.mean(axis=0) >= 0.5).astype(np.uint8)
    disagreeing_trees = {
        position
        for position in range(tree_count)
        if high_mask.any()
        and np.any(result.test_predictions[position, high_mask] != function_majority[high_mask])
    }
    disagreeing_functions = {
        function_position
        for function_position, tree_position in enumerate(function_representatives)
        if high_mask.any()
        and np.any(
            result.test_predictions[tree_position, high_mask] != function_majority[high_mask]
        )
    }

    tree_rows = []
    function_rows = []
    for feature_index, binary_feature in enumerate(binary_columns):
        binary_name = str(binary_feature)
        source = mapping[binary_name]
        trees_using = {
            position
            for position, indices in enumerate(result.used_feature_indices)
            if feature_index in indices
        }
        split_count = int(
            sum(counts.get(feature_index, 0) for counts in result.feature_split_counts)
        )
        minimum_using = trees_using & minimum_positions
        disagreeing_using = trees_using & disagreeing_trees
        tree_rows.append(
            {
                "binary_feature": binary_name,
                "original_feature": source,
                "feature_family": _feature_family(source),
                "split_count_across_extracted_trees": split_count,
                "tree_count_using_feature": len(trees_using),
                "percentage_trees_using_feature": len(trees_using) / tree_count * 100.0,
                "minimum_objective_tree_count_using_feature": len(minimum_using),
                "minimum_objective_tree_percentage_using_feature": (
                    len(minimum_using) / len(minimum_positions) * 100.0
                    if minimum_positions
                    else np.nan
                ),
                "high_instability_disagreeing_tree_count_using_feature": len(
                    disagreeing_using
                ),
                "high_instability_disagreeing_tree_percentage_using_feature": (
                    len(disagreeing_using) / len(disagreeing_trees) * 100.0
                    if disagreeing_trees
                    else np.nan
                ),
            }
        )

        functions_any_member = {
            function_position
            for function_position, members in enumerate(deduplication.groups)
            if any(member in trees_using for member in members)
        }
        functions_representative = {
            function_position
            for function_position, representative in enumerate(function_representatives)
            if representative in trees_using
        }
        disagreeing_function_using = functions_any_member & disagreeing_functions
        representative_split_count = int(
            sum(
                result.feature_split_counts[representative].get(feature_index, 0)
                for representative in function_representatives
            )
        )
        function_rows.append(
            {
                "binary_feature": binary_name,
                "original_feature": source,
                "feature_family": _feature_family(source),
                "representative_tree_split_count": representative_split_count,
                "empirical_function_count_with_any_member_using_feature": len(
                    functions_any_member
                ),
                "percentage_empirical_functions_with_any_member_using_feature": (
                    len(functions_any_member) / len(deduplication.groups) * 100.0
                ),
                "empirical_function_count_with_representative_using_feature": len(
                    functions_representative
                ),
                "percentage_empirical_functions_with_representative_using_feature": (
                    len(functions_representative) / len(deduplication.groups) * 100.0
                ),
                "high_instability_disagreeing_function_count_using_feature": len(
                    disagreeing_function_using
                ),
                "high_instability_disagreeing_function_percentage_using_feature": (
                    len(disagreeing_function_using) / len(disagreeing_functions) * 100.0
                    if disagreeing_functions
                    else np.nan
                ),
            }
        )
    tree_table = pd.DataFrame(tree_rows).sort_values(
        ["split_count_across_extracted_trees", "binary_feature"],
        ascending=[False, True],
    )
    function_table = pd.DataFrame(function_rows).sort_values(
        ["percentage_empirical_functions_with_any_member_using_feature", "binary_feature"],
        ascending=[False, True],
    )
    summary = {
        "minimum_objective_tree_count": len(minimum_positions),
        "high_instability_point_count": int(high_mask.sum()),
        "tree_count_disagreeing_on_at_least_one_high_instability_point": len(
            disagreeing_trees
        ),
        "empirical_function_count_disagreeing_on_at_least_one_high_instability_point": len(
            disagreeing_functions
        ),
        "interpretation_warning": "Split frequency is descriptive and is not causal importance.",
    }
    return tree_table, function_table, summary


def compare_with_depth2(
    *,
    smoke_output_dir: Path,
    controlled_summary: dict[str, Any],
    controlled_metrics: pd.DataFrame,
    controlled_function_points: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    smoke_summary = json.loads((smoke_output_dir / "run_summary.json").read_text())
    smoke_metrics = pd.read_csv(smoke_output_dir / "baseline_and_rashomon_metrics.csv")
    smoke_points = pd.read_csv(
        smoke_output_dir / "test_point_instability_function_weighted.csv"
    )
    aligned = align_instability_by_date(smoke_points, controlled_function_points)
    depth2_u = aligned["instability_score_depth2"].to_numpy(dtype=float)
    depth3_u = aligned["instability_score_depth3"].to_numpy(dtype=float)
    dates = aligned["date"].astype(str).to_numpy()
    depth2_high = set(dates[depth2_u > 0.50].tolist())
    depth3_high = set(dates[depth3_u > 0.50].tolist())
    depth2_top = {dates[index] for index in _top_fraction_indices(depth2_u)}
    depth3_top = {dates[index] for index in _top_fraction_indices(depth3_u)}

    def _metric(table: pd.DataFrame, model: str, metric: str) -> float:
        row = table.loc[table["model"] == model, metric]
        if len(row) != 1:
            raise DataValidationError(f"Missing unique {model}/{metric} metric for depth comparison.")
        return float(row.iloc[0])

    smoke_set = smoke_summary["set_diagnostics"]
    controlled_set = controlled_summary["set_diagnostics"]
    smoke_instability = smoke_summary["instability"]["primary_function_weighted"]
    controlled_instability = controlled_summary["instability"]["primary_function_weighted"]
    rows = [
        (
            "represented_tree_count",
            smoke_set["total_represented_tree_count"],
            controlled_set["total_represented_tree_count"],
        ),
        (
            "extracted_tree_count",
            smoke_set["actual_extracted_tree_count"],
            controlled_set["actual_extracted_tree_count"],
        ),
        (
            "unique_empirical_function_count",
            smoke_set["unique_empirical_prediction_function_count"],
            controlled_set["unique_empirical_prediction_function_count"],
        ),
        (
            "functional_uniqueness_ratio",
            smoke_set["functional_deduplication_ratio_unique_over_extracted"],
            controlled_set["functional_uniqueness_ratio"],
        ),
        (
            "reference_tree_balanced_accuracy",
            _metric(smoke_metrics, "praxis_reference_tree", "balanced_accuracy"),
            _metric(controlled_metrics, "praxis_reference_tree", "balanced_accuracy"),
        ),
        (
            "function_weighted_vote_balanced_accuracy",
            _metric(
                smoke_metrics,
                "rashomon_function_weighted_majority_vote",
                "balanced_accuracy",
            ),
            _metric(
                controlled_metrics,
                "rashomon_function_weighted_majority_vote",
                "balanced_accuracy",
            ),
        ),
        (
            "mean_instability_u",
            smoke_instability["mean_instability"],
            controlled_instability["mean_instability"],
        ),
        (
            "maximum_instability_u",
            smoke_instability["maximum_instability"],
            controlled_instability["maximum_instability"],
        ),
        (
            "unanimous_test_point_percentage",
            smoke_instability["unanimous_test_point_percentage"],
            controlled_instability["unanimous_test_point_percentage"],
        ),
        ("test_points_u_above_0_50", len(depth2_high), len(depth3_high)),
    ]
    table = pd.DataFrame(rows, columns=["metric", "depth2", "depth3"])
    table["depth3_minus_depth2"] = table["depth3"] - table["depth2"]
    union_high = depth2_high | depth3_high
    report = {
        "date_alignment": "exact_one_to_one",
        "n_aligned_test_dates": len(aligned),
        "spearman_correlation_u": _safe_correlation(depth2_u, depth3_u, rank=True),
        "pearson_correlation_u": _safe_correlation(depth2_u, depth3_u, rank=False),
        "u_above_0_50": {
            "depth2_count": len(depth2_high),
            "depth3_count": len(depth3_high),
            "intersection_count": len(depth2_high & depth3_high),
            "jaccard": (
                len(depth2_high & depth3_high) / len(union_high) if union_high else 1.0
            ),
            "depth2_dates_remaining_unstable_at_depth3": sorted(depth2_high & depth3_high),
            "depth2_dates_no_longer_above_0_50": sorted(depth2_high - depth3_high),
            "new_depth3_dates_above_0_50": sorted(depth3_high - depth2_high),
            "original_depth2_unstable_dates_all_remain_unstable": depth2_high.issubset(
                depth3_high
            ),
        },
        "top_10_percent_unstable_date_overlap": {
            "intersection_count": len(depth2_top & depth3_top),
            "set_size": len(depth2_top),
            "overlap_fraction": len(depth2_top & depth3_top) / len(depth2_top),
        },
        "interpretation_note": (
            "Low overlap is not treated as a software failure when reproducibility and date "
            "alignment checks pass; it can reflect model-class complexity."
        ),
        "metrics": table.to_dict(orient="records"),
    }
    return table, report


def build_representative_time_points(
    *,
    function_output: pd.DataFrame,
    function_predictions: np.ndarray,
    function_ids: list[str],
    x_test_binary: pd.DataFrame,
    prepared_daily: pd.DataFrame,
) -> pd.DataFrame:
    points = function_output.copy()
    points["date"] = points["date"].astype(str)
    top = points.sort_values(
        ["instability_score", "date"], ascending=[False, True], kind="stable"
    ).head(10)
    above_075 = points.loc[points["instability_score"] > 0.75]
    if len(above_075) >= 10:
        above_075 = above_075.iloc[0:0]
    stable_correct = points.loc[
        points["instability_category"] == "stable_correct"
    ].sort_values("date").head(5)
    stable_incorrect = points.loc[
        points["instability_category"] == "stable_incorrect"
    ].sort_values("date").head(5)

    reasons: dict[str, set[str]] = {}
    for frame, reason in (
        (top, "top_10_highest_u"),
        (above_075, "u_above_0_75"),
        (stable_correct, "stable_correct_descriptive_sample"),
        (stable_incorrect, "stable_incorrect_descriptive_sample"),
    ):
        for date in frame["date"]:
            reasons.setdefault(str(date), set()).add(reason)

    test_position = {date.strftime("%Y-%m-%d"): position for position, date in enumerate(x_test_binary.index)}
    rows = []
    for date_string, selected_reasons in reasons.items():
        point = points.loc[points["date"] == date_string].iloc[0].to_dict()
        position = test_position[date_string]
        timestamp = pd.Timestamp(date_string)
        previous_timestamp = timestamp - pd.Timedelta(days=1)
        previous_co2 = (
            prepared_daily.loc[previous_timestamp, "co2"]
            if previous_timestamp in prepared_daily.index
            else np.nan
        )
        active = x_test_binary.columns[
            x_test_binary.iloc[position].to_numpy(dtype=np.uint8) == 1
        ].astype(str).tolist()
        trajectory = prepared_daily.loc[
            timestamp - pd.Timedelta(days=6) : timestamp, "co2"
        ]
        trajectory_payload = {
            date.strftime("%Y-%m-%d"): (None if pd.isna(value) else float(value))
            for date, value in trajectory.items()
        }
        point.update(
            {
                "selection_reason": ";".join(sorted(selected_reasons)),
                "previous_day_co2": (
                    np.nan if pd.isna(previous_co2) else float(previous_co2)
                ),
                "actual_next_day_direction": (
                    "increase" if int(point["true_label"]) == 1 else "not_increase"
                ),
                "active_binary_conditions": json.dumps(active),
                "recent_7_day_co2_trajectory": json.dumps(trajectory_payload),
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


def run_praxis_controlled_analysis(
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
    """Run the one authorised depth-3, epsilon=0.01 controlled analysis."""

    output_dir.mkdir(parents=True, exist_ok=True)
    smoke_output_dir = output_dir.parent / "praxis_smoke"
    run_log_path = output_dir / "run_log.txt"
    error_path = output_dir / "error.log"
    runtime_path = output_dir / "runtime_and_memory.json"
    rss_before = _peak_rss_bytes()
    total_started = time.perf_counter()
    tracemalloc.start()
    _append_progress(run_log_path, "Depth-3 controlled analysis started.")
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
        if split_test["target_is_imputed"].astype(bool).any():
            raise DataValidationError("The controlled test split contains an imputed target.")

        reproducibility = perform_reproducibility_check(
            config=config,
            controlled_output_dir=output_dir,
            smoke_output_dir=smoke_output_dir,
            prepared_daily=prepared_daily,
            split_frames=split_frames,
            targets=targets,
            feature_columns=feature_columns,
            binary_frames=binary_frames,
            binarization_manifest=binarization_manifest,
        )
        _append_progress(run_log_path, "All pre-fit reproducibility checks passed.")

        adapter = PraxisAdapter(
            config.praxis,
            config.project.random_seed,
            progress_callback=lambda message: _append_progress(run_log_path, message),
            path_check_mode="first_middle_last",
        )
        result = adapter.fit_generate(
            x_train_binary,
            y_train,
            x_validation_binary,
            x_test_binary,
        )
        bound, objectives_valid = validate_objectives_within_bound(
            result.objectives, result.minimum_objective, config.praxis.epsilon
        )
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
        predictions_valid = all(
            np.isfinite(matrix).all()
            and set(np.unique(matrix).tolist()).issubset({0, 1})
            for matrix in (
                result.train_predictions,
                result.validation_predictions,
                result.test_predictions,
            )
        )
        paths_valid = (
            result.tree_paths_available
            and len(result.leaf_counts) == model_count
            and bool(np.all(result.leaf_counts >= 1))
            and len(result.feature_split_counts) == model_count
        )
        path_checks_valid = bool(result.path_prediction_checks) and all(
            item["validation_exact_match"] and item["test_exact_match"]
            for item in result.path_prediction_checks
        )
        validation_passed = (
            objectives_valid
            and actual_shapes == expected_shapes
            and predictions_valid
            and paths_valid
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
            "binary_finite_predictions": predictions_valid,
            "exact_validation_date_alignment": x_validation_binary.index.equals(
                split_validation.index
            ),
            "exact_test_date_alignment": x_test_binary.index.equals(split_test.index),
            "minimum_objective": result.minimum_objective,
            "rashomon_bound": bound,
            "all_extracted_objectives_within_bound": objectives_valid,
            "maximum_extracted_objective": float(result.objectives.max()),
            "tree_paths_recoverable_for_every_model": result.tree_paths_available,
            "leaf_counts_and_feature_usage_recoverable": paths_valid,
            "independent_path_reconstruction": {
                "selection_rule": (
                    "all trees when fewer than 30; otherwise first 10, 10 deterministic "
                    "middle positions, and final 10"
                ),
                "checked_tree_count": len(result.path_prediction_checks),
                "checks": list(result.path_prediction_checks),
                "all_exact_matches": path_checks_valid,
            },
            "underlying_independent_tree_object_available": result.direct_tree_object_available,
        }
        write_json(model_validation, output_dir / "model_validation.json")
        if not validation_passed:
            raise DataValidationError("Controlled extracted-model validation failed.")
        _append_progress(
            run_log_path,
            f"Validated {model_count} extracted models and {len(result.path_prediction_checks)} path reconstructions.",
        )

        deduplication = functional_deduplicate(
            result.validation_predictions, result.test_predictions
        )
        representatives = np.asarray(deduplication.representative_indices, dtype=int)
        function_validation_predictions = result.validation_predictions[representatives]
        function_test_predictions = result.test_predictions[representatives]
        reference_position = int(np.argmin(result.objectives))
        if not np.isclose(result.objectives[reference_position], result.minimum_objective):
            raise DataValidationError("Minimum-objective reference tree was not extracted.")
        reference_prediction = result.test_predictions[reference_position]

        model_rows = []
        for position, tree_id in enumerate(result.evaluated_tree_indices):
            model_rows.append(
                {
                    "sample_position": position,
                    "praxis_tree_index": tree_id,
                    "objective": result.objectives[position],
                    "normalized_objective": result.normalized_objectives[position],
                    "inside_rashomon_bound": result.objectives[position] <= bound,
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

        group_rows = []
        for function_number, members in enumerate(deduplication.groups, start=1):
            representative = members[0]
            group_rows.append(
                {
                    "empirical_function_id": f"function_{function_number:04d}",
                    "group_size": len(members),
                    "structurally_distinct_member_count": len(members),
                    "representative_tree_id": int(
                        result.evaluated_tree_indices[representative]
                    ),
                    "representative_sample_position": representative,
                    "representative_objective": result.objectives[representative],
                    "leaf_count": result.leaf_counts[representative],
                    "validation_prediction_hash": _prediction_hash(
                        result.validation_predictions[representative]
                    ),
                    "test_prediction_hash": _prediction_hash(
                        result.test_predictions[representative]
                    ),
                    "used_binary_features": json.dumps(
                        _feature_names(
                            result.used_feature_indices[representative],
                            x_train_binary.columns,
                        )
                    ),
                    "member_sample_positions": json.dumps(list(members)),
                    "member_tree_ids": json.dumps(
                        [int(result.evaluated_tree_indices[position]) for position in members]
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
            "primary_weighting": "equal_weight_per_unique_empirical_function",
            "extracted_tree_count": model_count,
            "unique_empirical_prediction_functions": len(representatives),
            "functional_uniqueness_ratio": len(representatives) / model_count,
            "proportion_removed_by_deduplication": 1.0 - len(representatives) / model_count,
            "largest_equivalence_group": int(group_sizes.max()),
            "median_equivalence_group_size": float(np.median(group_sizes)),
            "group_size_distribution": {
                str(size): int(count) for size, count in sorted(Counter(group_sizes).items())
            },
            "objective_values_represented_by_more_than_one_empirical_function": int(
                sum(count > 1 for count in objective_function_counts.values())
            ),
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
        tree_output = _format_point_output(
            tree_points, reference_prediction, split_test, prepared_daily
        )
        function_output = _format_point_output(
            function_points, reference_prediction, split_test, prepared_daily
        )
        for feature in feature_columns:
            if feature not in tree_output.columns:
                tree_output[feature] = split_test[feature].to_numpy()
                function_output[feature] = split_test[feature].to_numpy()
        tree_output.to_csv(
            output_dir / "test_point_instability_tree_weighted.csv", index=False
        )
        function_output.to_csv(
            output_dir / "test_point_instability_function_weighted.csv", index=False
        )

        y_test_array = y_test.to_numpy(dtype=np.uint8)
        tree_vote = (result.test_predictions.mean(axis=0) >= 0.5).astype(np.uint8)
        function_vote = (function_test_predictions.mean(axis=0) >= 0.5).astype(np.uint8)
        metrics_rows = []
        for model_name, prediction in {
            "greedy_cart": baseline_result.predictions["greedy_cart"],
            "praxis_reference_tree": reference_prediction,
            "rashomon_tree_weighted_majority_vote": tree_vote,
            "rashomon_function_weighted_majority_vote": function_vote,
        }.items():
            tn, fp, fn, tp = confusion_matrix(
                y_test_array, prediction, labels=[0, 1]
            ).ravel()
            metrics_rows.append(
                {
                    "model": model_name,
                    **binary_metrics(y_test_array, prediction),
                    "true_negative": int(tn),
                    "false_positive": int(fp),
                    "false_negative": int(fn),
                    "true_positive": int(tp),
                }
            )
        metrics_table = pd.DataFrame(metrics_rows)
        metrics_table.to_csv(
            output_dir / "baseline_and_rashomon_metrics.csv", index=False
        )

        convergence_table, convergence_summary = compute_extraction_convergence(
            result.validation_predictions,
            result.test_predictions,
            y_test,
            split_test.index,
            threshold=config.analysis.instability_threshold,
            seed=config.project.random_seed,
        )
        convergence_table.to_csv(
            output_dir / "extraction_convergence.csv", index=False
        )

        feature_tree, feature_function, feature_summary = build_feature_use_tables(
            result=result,
            binary_columns=x_train_binary.columns,
            binarization_manifest=binarization_manifest,
            deduplication=deduplication,
            function_points=function_points,
        )
        feature_tree.to_csv(
            output_dir / "feature_use_tree_weighted.csv", index=False
        )
        feature_function.to_csv(
            output_dir / "feature_use_function_weighted.csv", index=False
        )

        leaf_values = result.leaf_counts[result.leaf_counts >= 0]
        controlled_core: dict[str, Any] = {
            "praxis_fit_completed": True,
            "praxis_version": result.upstream_version,
            "fit_parameters": {
                "max_depth": config.praxis.depth,
                "lambda_reg": config.praxis.lambda_reg,
                "epsilon": config.praxis.epsilon,
                "lookahead_k": config.praxis.lookahead_k,
                "key_mode": config.praxis.key_mode,
            },
            "training_input": {
                "matrix_shape": list(x_train_binary.shape),
                "matrix_dtype": str(x_train_binary.to_numpy().dtype),
                "label_shape": list(y_train.shape),
                "label_class_counts": {
                    str(key): int(value)
                    for key, value in y_train.value_counts().sort_index().items()
                },
                "original_feature_count": len(feature_columns),
                "binary_feature_count": x_train_binary.shape[1],
            },
            "set_diagnostics": {
                "minimum_objective": result.minimum_objective,
                "rashomon_bound": bound,
                "eligible_rashomon_bound": bound,
                "eligible_bound_rule": "round((1 + epsilon) * minimum_objective), as used by count_trees_within_mult",
                "total_represented_tree_count": result.total_enumerated_trees,
                "eligible_tree_count_within_epsilon": result.eligible_trees,
                "represented_count_scope_note": (
                    "count_trees() reports every tree retained under PRAXIS's internal fit bound; "
                    "count_trees_within_mult(epsilon) filters that representation using the "
                    "minimum-objective eligible bound used for extraction."
                ),
                "requested_extraction_limit": config.praxis.max_extracted_trees,
                "actual_extracted_tree_count": model_count,
                "extraction_scope": result.extraction_scope,
                "all_eligible_trees_extracted": result.extraction_scope
                == "complete_eligible_set",
                "deterministic_extraction_procedure": (
                    "all eligible indices in order if within limit; otherwise tree 0 plus "
                    "random.Random(seed=42) sample of remaining indices, sorted before evaluation"
                ),
                "unique_empirical_prediction_function_count": len(representatives),
                "functional_uniqueness_ratio": len(representatives) / model_count,
                "leaf_count_distribution": {
                    "minimum": int(leaf_values.min()),
                    "median": float(np.median(leaf_values)),
                    "mean": float(leaf_values.mean()),
                    "maximum": int(leaf_values.max()),
                },
            },
            "performance_metrics": metrics_table.to_dict(orient="records"),
            "instability": {
                "primary_function_weighted": _instability_summary(function_points),
                "sensitivity_tree_weighted": _instability_summary(tree_points),
                "provisional_category_threshold": config.analysis.instability_threshold,
                "continuous_instability_is_primary": True,
            },
            "functional_equivalence": equivalence_summary,
            "extraction_convergence": convergence_summary,
            "feature_use": feature_summary,
            "model_validation": model_validation,
            "reproducibility": reproducibility,
        }

        comparison_table, comparison_report = compare_with_depth2(
            smoke_output_dir=smoke_output_dir,
            controlled_summary=controlled_core,
            controlled_metrics=metrics_table,
            controlled_function_points=function_output,
        )
        comparison_table.to_csv(
            output_dir / "depth2_depth3_comparison.csv", index=False
        )
        write_json(
            comparison_report, output_dir / "depth2_depth3_comparison.json"
        )
        controlled_core["depth2_comparison"] = comparison_report

        function_ids = group_table["empirical_function_id"].astype(str).tolist()
        representative_points = build_representative_time_points(
            function_output=function_output,
            function_predictions=function_test_predictions,
            function_ids=function_ids,
            x_test_binary=x_test_binary,
            prepared_daily=prepared_daily,
        )
        representative_points.to_csv(
            output_dir / "representative_time_points.csv", index=False
        )

        current_python_bytes, peak_python_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        total_runtime = time.perf_counter() - total_started
        rss_after = _peak_rss_bytes()

        warnings = list(preexisting_cautions)
        if result.extraction_scope == "extracted_subset":
            warnings.append(
                "Model-level and instability summaries are subset-based because the eligible set exceeds 5000."
            )
        if not result.direct_tree_object_available:
            warnings.append(
                "tree-praxis exposes paths but not an independent tree object; controlled validation used path reconstruction."
            )
        if result.total_enumerated_trees != result.eligible_trees:
            warnings.append(
                "PRAXIS count_trees() includes its broader internal fit-bound representation; "
                "only count_trees_within_mult(epsilon) trees satisfy the reported minimum-objective eligible bound."
            )
        if convergence_summary["convergence_verdict"] != "strong":
            warnings.append(
                "Extraction convergence was not classified as strong under the preregistered multi-criterion rule."
            )
        meaningful_disagreement = bool((function_points["instability"] > 0.50).any())
        enough_functions = len(representatives) >= 10
        if not enough_functions:
            warnings.append(
                "Fewer than 10 unique empirical functions were recovered; model-class multiplicity may be scientifically limited."
            )
        if not meaningful_disagreement or len(representatives) < 2:
            decision = "NOT READY"
        elif warnings:
            decision = "READY WITH COMPUTATIONAL OR SCIENTIFIC CAUTIONS"
        else:
            decision = "READY FOR FORMAL EPSILON=0.03 RUN"
        recommend_epsilon_003 = decision != "NOT READY" and (
            result.extraction_scope == "complete_eligible_set"
            or convergence_summary["convergence_verdict"] == "strong"
        )

        runtime = {
            "status": "complete",
            "wall_clock_seconds": {
                "praxis_fit": result.fit_runtime_seconds,
                "model_extraction_and_prediction": result.extraction_runtime_seconds,
                "controlled_analysis_total": total_runtime,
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
                    "the observed increment is the difference between pre-fit and post-analysis peaks."
                ),
            },
            "warnings": warnings,
            "warning_count": len(warnings),
        }
        write_json(runtime, runtime_path)
        controlled_core.update(
            {
                "decision": decision,
                "controlled_run_success": True,
                "runtime_and_memory": runtime,
                "warnings": warnings,
                "warning_count": len(warnings),
                "meaningful_point_level_disagreement": meaningful_disagreement,
                "model_class_has_at_least_10_unique_functions": enough_functions,
                "ready_for_formal_epsilon_0_03": recommend_epsilon_003,
                "epsilon_0_03_executed": False,
                "run_log": "run_log.txt",
                "error_log_created": False,
            }
        )
        write_json(controlled_core, output_dir / "run_summary.json")
        _append_progress(run_log_path, f"Controlled analysis completed: {decision}.")
        return controlled_core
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
                "wall_clock_seconds": {"controlled_analysis_total": total_runtime},
                "memory": {
                    "process_peak_rss_before_bytes": rss_before,
                    "process_peak_rss_after_bytes": rss_after,
                    "process_peak_rss_after_mib": rss_after / (1024.0**2),
                    "observed_incremental_peak_rss_bytes": max(0, rss_after - rss_before),
                    "python_tracemalloc_current_bytes": current_python_bytes,
                    "python_tracemalloc_peak_bytes": peak_python_bytes,
                },
                "complete_error_log": "error.log",
            },
            runtime_path,
        )
        write_json(
            {
                "decision": "NOT READY",
                "controlled_run_success": False,
                "complete_error_log": "error.log",
                "ready_for_formal_epsilon_0_03": False,
                "epsilon_0_03_executed": False,
            },
            output_dir / "run_summary.json",
        )
        _append_progress(run_log_path, "Controlled analysis failed; see error.log.")
        raise
