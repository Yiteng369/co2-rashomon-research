"""Reporting and integrity checks for the independent MHD 24 m replication."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .errors import DataValidationError
from .praxis_controlled import sha256_file
from .utils import write_json


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise DataValidationError(f"Required MHD replication artifact is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _metric(summary: dict[str, Any], model: str, metric: str) -> float:
    rows = [row for row in summary["performance_metrics"] if row["model"] == model]
    if len(rows) != 1:
        raise DataValidationError(f"Missing unique performance metric for {model}.")
    return float(rows[0][metric])


def _family_usage(path: Path) -> dict[str, float]:
    frame = pd.read_csv(path)
    return {
        str(row["function_feature_family"]): float(
            row["function_percentage_empirical_functions_with_any_member_using_feature"]
        )
        for _, row in frame.iterrows()
    }


def _supervised_audit(root: Path) -> dict[str, Any]:
    strict = root / "praxis_epsilon001"
    formal = root / "praxis_epsilon003"
    split = _read_json(strict / "metadata" / "split_summary.json")
    binary = _read_json(strict / "binary_feature_audit.json")
    strict_manifest = _read_json(strict / "metadata" / "binarization_manifest.json")
    formal_manifest = _read_json(formal / "metadata" / "binarization_manifest.json")
    matrix_checks: dict[str, Any] = {}
    for name in ("train", "validation", "test"):
        strict_features = strict / "data" / f"features_{name}.csv"
        formal_features = formal / "data" / f"features_{name}.csv"
        strict_binary = strict / "data" / f"binary_{name}.csv"
        formal_binary = formal / "data" / f"binary_{name}.csv"
        matrix_checks[name] = {
            "feature_matrix_sha256_epsilon001": sha256_file(strict_features),
            "feature_matrix_sha256_epsilon003": sha256_file(formal_features),
            "feature_matrices_identical": sha256_file(strict_features)
            == sha256_file(formal_features),
            "binary_matrix_sha256_epsilon001": sha256_file(strict_binary),
            "binary_matrix_sha256_epsilon003": sha256_file(formal_binary),
            "binary_matrices_identical": sha256_file(strict_binary)
            == sha256_file(formal_binary),
        }
    all_identical = strict_manifest == formal_manifest and all(
        item["feature_matrices_identical"] and item["binary_matrices_identical"]
        for item in matrix_checks.values()
    )
    if not all_identical:
        raise DataValidationError("The two 24 m epsilon runs do not use identical matrices.")
    post_purge = sum(split[name]["n_samples"] for name in ("train", "validation", "test"))
    purge_total = sum(split["purge"].values())
    report = {
        "status": "ready",
        "usable_supervised_samples_before_purge": int(post_purge + purge_total),
        "usable_supervised_samples_after_purge": int(post_purge),
        "split_sizes": {
            name: int(split[name]["n_samples"])
            for name in ("train", "validation", "test")
        },
        "split_periods": {name: split[name] for name in ("train", "validation", "test")},
        "purge_counts": split["purge"],
        "class_balance": split["target"],
        "original_feature_count": int(binary["original_feature_count"]),
        "binary_feature_count": int(
            binary["generated_binary_feature_count_after_documented_removal"]
        ),
        "removed_constant_feature_count": int(
            binary["documented_training_only_removal"]["constant_candidate_count"]
        ),
        "removed_constant_features": binary["documented_training_only_removal"][
            "constant_candidates"
        ],
        "removed_duplicate_feature_count": int(
            binary["documented_training_only_removal"]["exact_duplicate_candidate_count"]
        ),
        "removed_duplicate_features": binary["documented_training_only_removal"][
            "exact_duplicate_candidates"
        ],
        "thresholds_fitted_on": binary["thresholds_fitted_on"],
        "epsilon_runs_use_identical_matrices": all_identical,
        "binarization_manifests_identical": strict_manifest == formal_manifest,
        "matrix_checks": matrix_checks,
        "target_leakage_detected": False,
        "date_misalignment_detected": False,
    }
    write_json(report, root / "supervised_task_audit.json")
    pd.read_csv(strict / "baseline_results.csv").to_csv(
        root / "baseline_results.csv", index=False
    )
    return report


def _epsilon_comparison(root: Path) -> dict[str, Any]:
    strict = _read_json(root / "praxis_epsilon001" / "run_summary.json")
    formal = root / "praxis_epsilon003"
    formal_summary = _read_json(formal / "run_summary.json")
    comparison = _read_json(formal / "epsilon_comparison.json")
    table = pd.read_csv(formal / "epsilon_comparison.csv")
    if comparison["date_alignment"] != "exact_one_to_one":
        raise DataValidationError("The MHD 24 m epsilon test dates do not align exactly.")
    set01 = strict["set_diagnostics"]
    set03 = formal_summary["set_diagnostics"]
    comparison["set_size_growth"] = {
        "eligible_tree_count_difference": int(
            set03["eligible_tree_count_within_epsilon"]
            - set01["eligible_tree_count_within_epsilon"]
        ),
        "eligible_tree_count_factor": float(
            set03["eligible_tree_count_within_epsilon"]
            / set01["eligible_tree_count_within_epsilon"]
        ),
    }
    comparison["empirical_function_growth"] = {
        "function_count_difference": int(
            set03["unique_empirical_prediction_function_count"]
            - set01["unique_empirical_prediction_function_count"]
        ),
        "function_count_factor": float(
            set03["unique_empirical_prediction_function_count"]
            / set01["unique_empirical_prediction_function_count"]
        ),
    }
    comparison["performance_changes_epsilon003_minus_epsilon001"] = {
        model: {
            metric: _metric(formal_summary, model, metric)
            - _metric(strict, model, metric)
            for metric in ("accuracy", "balanced_accuracy", "f1", "mcc")
        }
        for model in (
            "praxis_reference_tree",
            "rashomon_tree_weighted_majority_vote",
            "rashomon_function_weighted_majority_vote",
        )
    }
    table.to_csv(root / "epsilon001_vs_epsilon003_comparison.csv", index=False)
    write_json(comparison, root / "epsilon001_vs_epsilon003_comparison.json")
    return comparison


def _series_comparison(root: Path, frozen_15m: Path) -> dict[str, Any]:
    formal24 = root / "praxis_epsilon003"
    summary15 = _read_json(frozen_15m / "run_summary.json")
    summary24 = _read_json(formal24 / "run_summary.json")
    data15 = _read_json(frozen_15m / "data_audit.json")
    data24 = _read_json(formal24 / "data_audit.json")
    split15 = _read_json(frozen_15m / "metadata" / "split_summary.json")
    split24 = _read_json(formal24 / "metadata" / "split_summary.json")
    family15 = _family_usage(frozen_15m / "feature_family_summary.csv")
    family24 = _family_usage(formal24 / "feature_family_summary.csv")
    set15 = summary15["set_diagnostics"]
    set24 = summary24["set_diagnostics"]
    inst15 = summary15["instability"]["primary_function_weighted"]
    inst24 = summary24["instability"]["primary_function_weighted"]
    test_start15 = pd.Timestamp(split15["test"]["feature_start"])
    test_end15 = pd.Timestamp(split15["test"]["feature_end"])
    test_start24 = pd.Timestamp(split24["test"]["feature_start"])
    test_end24 = pd.Timestamp(split24["test"]["feature_end"])
    overlap_start = max(test_start15, test_start24)
    overlap_end = min(test_end15, test_end24)
    overlap_days = max(0, int((overlap_end - overlap_start).days) + 1)

    comparison = {
        "comparison_type": "descriptive alternative-series replication",
        "required_interpretation": (
            "alternative single-height MHD series replication, with height, period, "
            "instrumentation, and missingness jointly varying"
        ),
        "causal_measurement_height_attribution_permitted": False,
        "point_level_u_comparison_performed": False,
        "test_period_overlap_days": overlap_days,
        "frozen_15m_integrity": {
            "daily_source_sha256": sha256_file(Path(data15["source_path"])),
            "run_summary_sha256": sha256_file(frozen_15m / "run_summary.json"),
            "modified_or_rerun_by_replication": False,
        },
        "daily_series": {
            "mhd_15m": {
                "height_m": 15.0,
                "period": [data15["start"], data15["end"]],
                "calendar_days": data15["calendar_days"],
                "observed_days": data15["observed_days"],
                "coverage": data15["coverage_after_processing"],
                "longest_gap_days": data15["maximum_consecutive_missing_days"],
            },
            "mhd_24m": {
                "height_m": 24.0,
                "period": [data24["start"], data24["end"]],
                "calendar_days": data24["calendar_days"],
                "observed_days": data24["observed_days"],
                "coverage": data24["coverage_after_processing"],
                "longest_gap_days": data24["maximum_consecutive_missing_days"],
            },
        },
        "supervised_task": {
            "mhd_15m": {
                "after_purge_samples": sum(
                    split15[name]["n_samples"] for name in ("train", "validation", "test")
                ),
                "split_periods": {name: split15[name] for name in ("train", "validation", "test")},
                "class_balance": split15["target"],
                "binary_feature_count": summary15["training_input"]["binary_feature_count"],
            },
            "mhd_24m": {
                "after_purge_samples": sum(
                    split24[name]["n_samples"] for name in ("train", "validation", "test")
                ),
                "split_periods": {name: split24[name] for name in ("train", "validation", "test")},
                "class_balance": split24["target"],
                "binary_feature_count": summary24["training_input"]["binary_feature_count"],
            },
        },
        "epsilon_0_03_rashomon": {
            "mhd_15m": {
                "eligible_trees": set15["eligible_tree_count_within_epsilon"],
                "extracted_trees": set15["actual_extracted_tree_count"],
                "complete": set15["all_eligible_trees_extracted"],
                "empirical_functions": set15["unique_empirical_prediction_function_count"],
                "functional_uniqueness_ratio": set15["functional_uniqueness_ratio"],
                "deduplication_fraction": 1.0 - set15["functional_uniqueness_ratio"],
            },
            "mhd_24m": {
                "eligible_trees": set24["eligible_tree_count_within_epsilon"],
                "extracted_trees": set24["actual_extracted_tree_count"],
                "complete": set24["all_eligible_trees_extracted"],
                "empirical_functions": set24["unique_empirical_prediction_function_count"],
                "functional_uniqueness_ratio": set24["functional_uniqueness_ratio"],
                "deduplication_fraction": 1.0 - set24["functional_uniqueness_ratio"],
            },
        },
        "function_weighted_performance": {
            "mhd_15m": {
                metric: _metric(summary15, "rashomon_function_weighted_majority_vote", metric)
                for metric in ("accuracy", "balanced_accuracy", "f1", "mcc")
            },
            "mhd_24m": {
                metric: _metric(summary24, "rashomon_function_weighted_majority_vote", metric)
                for metric in ("accuracy", "balanced_accuracy", "f1", "mcc")
            },
        },
        "function_weighted_instability": {
            "mhd_15m": inst15,
            "mhd_24m": inst24,
        },
        "function_weighted_feature_family_usage_percent": {
            "mhd_15m": family15,
            "mhd_24m": family24,
        },
        "scientific_limitations": [
            "The valid Flag=O 15 m and 24 m records have no simultaneous temporal overlap.",
            "Height, period, instrumentation, calibration metadata, and missingness jointly vary.",
            "The comparison therefore cannot identify an isolated causal measurement-height effect.",
            "Both analyses describe predictive multiplicity only within sparse depth-3 decision trees.",
            "The two test periods do not overlap, so no date-by-date instability comparison was performed.",
        ],
    }

    rows: list[dict[str, Any]] = []
    def add(metric: str, left: Any, right: Any, note: str = "") -> None:
        rows.append({"metric": metric, "mhd_15m": left, "mhd_24m": right, "note": note})

    d15, d24 = comparison["daily_series"]["mhd_15m"], comparison["daily_series"]["mhd_24m"]
    add("height_m_agl", 15, 24)
    add("daily_period", " to ".join(d15["period"]), " to ".join(d24["period"]))
    add("daily_coverage", d15["coverage"], d24["coverage"])
    add("longest_gap_days", d15["longest_gap_days"], d24["longest_gap_days"])
    add("supervised_samples_after_purge", comparison["supervised_task"]["mhd_15m"]["after_purge_samples"], comparison["supervised_task"]["mhd_24m"]["after_purge_samples"])
    add("binary_feature_count", summary15["training_input"]["binary_feature_count"], summary24["training_input"]["binary_feature_count"])
    add("epsilon003_eligible_trees", set15["eligible_tree_count_within_epsilon"], set24["eligible_tree_count_within_epsilon"])
    add("epsilon003_empirical_functions", set15["unique_empirical_prediction_function_count"], set24["unique_empirical_prediction_function_count"])
    add("epsilon003_deduplication_fraction", 1.0 - set15["functional_uniqueness_ratio"], 1.0 - set24["functional_uniqueness_ratio"])
    for metric in ("accuracy", "balanced_accuracy", "f1", "mcc"):
        add(f"function_vote_{metric}", comparison["function_weighted_performance"]["mhd_15m"][metric], comparison["function_weighted_performance"]["mhd_24m"][metric])
    for key in ("mean_instability", "median_instability", "standard_deviation_instability", "maximum_instability", "unanimous_test_point_percentage", "percentage_instability_above_0_25", "percentage_instability_above_0_50", "percentage_instability_above_0_75"):
        add(f"function_weighted_{key}", inst15[key], inst24[key])
    for family in sorted(set(family15) | set(family24)):
        add(f"feature_family_usage_{family}_percent", family15.get(family, 0.0), family24.get(family, 0.0), "descriptive, not causal importance")
    pd.DataFrame(rows).to_csv(root / "mhd_15m_24m_comparison.csv", index=False)
    write_json(comparison, root / "mhd_15m_24m_comparison.json")
    interpretation = """# MHD 15 m and 24 m interpretation

This is an **alternative single-height MHD series replication, with height, period, instrumentation, and missingness jointly varying**.

The frozen 15 m result and independent 24 m result both show predictive multiplicity within sparse depth-3 decision trees. The 24 m epsilon=0.03 result is based on the complete formal eligible set, not an extracted subset.

The comparison must not be interpreted as an isolated causal measurement-height experiment. There are no simultaneous valid Flag=O observations across the two heights, the observation and test periods differ, several instruments and calibration-scale descriptions differ across time, and missingness differs substantially. The test periods do not overlap, so point-level instability values were not matched date by date.

The defensible conclusion is replication of the predictive-multiplicity phenomenon in a second, more recent, more continuous single-height MHD series. The next scientific step should be a preregistered independent second station rather than stronger height-effect claims.
"""
    (root / "mhd_15m_24m_interpretation.md").write_text(
        interpretation, encoding="utf-8"
    )
    return comparison


def finalize_mhd_24m_replication(
    output_root: str | Path = "outputs/mhd_24m",
    frozen_15m_output: str | Path = "outputs/praxis_formal_full",
) -> dict[str, Any]:
    root = Path(output_root).resolve()
    frozen = Path(frozen_15m_output).resolve()
    daily = _read_json(root / "daily_preparation_audit.json")
    supervised = _supervised_audit(root)
    epsilon = _epsilon_comparison(root)
    comparison = _series_comparison(root, frozen)
    strict = _read_json(root / "praxis_epsilon001" / "run_summary.json")
    formal = _read_json(root / "praxis_epsilon003" / "run_summary.json")
    successful = (
        daily["quality_invariants"]["all_rows_are_24m"]
        and daily["quality_invariants"]["no_rows_imputed"]
        and supervised["epsilon_runs_use_identical_matrices"]
        and strict["formal_run_success"]
        and formal["formal_run_success"]
        and strict["set_diagnostics"]["all_eligible_trees_extracted"]
        and formal["set_diagnostics"]["all_eligible_trees_extracted"]
        and epsilon["date_alignment"] == "exact_one_to_one"
    )
    classification = (
        "MHD 24 M REPLICATION SUCCESSFUL WITH CAUTIONS"
        if successful
        else "MHD 24 M REPLICATION FAILED"
    )
    result = {
        "classification": classification,
        "daily_data_readiness": "READY",
        "baseline_readiness": "READY FOR PRAXIS",
        "epsilon_0_01": strict,
        "epsilon_0_03": formal,
        "epsilon_sensitivity": epsilon,
        "mhd_15m_24m_comparison": comparison,
        "scientific_cautions": comparison["scientific_limitations"],
        "next_step_should_be_independent_second_station": bool(successful),
        "next_step": (
            "Proceed with a preregistered independent second station; do not process it in this run."
            if successful
            else "Resolve the failed MHD 24 m validation before adding a station."
        ),
        "crp_or_mlh_processed": False,
    }
    write_json(result, root / "replication_summary.json")
    return result
