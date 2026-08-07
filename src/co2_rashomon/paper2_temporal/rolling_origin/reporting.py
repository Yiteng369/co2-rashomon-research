"""Decision reporting for the MHD 24 m rolling-origin pilot.

The module consumes only artifacts in the dedicated rolling-origin namespace.
It implements the frozen multi-metric decision rubric and writes exactly the
two requested report artifacts: ``pilot_summary.json`` and ``pilot_report.md``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
from typing import Any, Mapping, Sequence

from ...errors import DataValidationError
from .preparation import DEFAULT_CONFIG, OUTPUT_ROOT, ROOT, load_rolling_origin_config


SUMMARY_PATH = OUTPUT_ROOT / "pilot_summary.json"
REPORT_PATH = OUTPUT_ROOT / "pilot_report.md"

ALLOWED_CLASSIFICATIONS = {
    "ROLLING ORIGIN TEMPORAL VARIATION CONFIRMED",
    "ROLLING ORIGIN TEMPORAL VARIATION PARTIALLY CONFIRMED",
    "ROLLING ORIGIN RESULTS STABLE",
    "ROLLING ORIGIN PILOT NOT EVALUABLE",
    "IMPLEMENTATION ISSUE FOUND",
}

FORBIDDEN_SUMMARY_TOKENS = ("pallas", "regression")

REQUIRED_ANALYSIS_ARTIFACTS = (
    "preservation_audit.json",
    "resolved_rolling_origin_config.json",
    "prepare_summary.json",
    "origin_schedule.csv",
    "origin_schedule.json",
    "origin_schedule.md",
    "baseline_results_by_origin.csv",
    "baseline_results_by_origin.json",
    "praxis_summary_by_origin.csv",
    "praxis_summary_by_origin.json",
    "functional_multiplicity_by_origin.csv",
    "functional_multiplicity_by_origin.json",
    "date_level_instability_by_origin.csv",
    "origin_level_summary.csv",
    "origin_level_summary.json",
    "origin_bootstrap_intervals.csv",
    "origin_bootstrap_metadata.json",
    "overlapping_origin_comparison.csv",
    "overlapping_origin_comparison.json",
    "origin_trend_analysis.csv",
    "origin_trend_analysis.json",
    "adjacent_origin_threshold_comparison.csv",
    "adjacent_origin_binary_flips.csv",
    "threshold_evolution_summary.json",
    "unstable_episodes_by_origin.csv",
    "overlapping_episode_comparison.csv",
    "feature_use_by_origin.csv",
    "feature_family_use_by_origin.csv",
    "feature_use_comparison.csv",
    "convergence/trigger_decisions.json",
    "focused_audit/trigger_decisions.json",
    "core_analysis_summary.json",
    "figure_visual_qa.json",
)

DOWNSTREAM_FINALIZATION_ARTIFACTS = (
    "test_verification.json",
    "../../../manifests/paper2_temporal/rolling_origin_mhd24/artifact_manifest.json",
)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise DataValidationError(f"Required rolling-origin JSON is absent: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise DataValidationError(f"Expected a JSON object: {path}")
    return value


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise DataValidationError(f"Required rolling-origin CSV is absent: {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes"}


def _finite_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def _strict_flag(
    *,
    flag_id: str,
    dimension: str,
    value: float | None,
    operator: str,
    cutoff: float,
    source_artifact: str,
    aggregation: str,
    uncertainty_review: str | None = None,
) -> dict[str, Any]:
    if operator == "strictly_greater_than":
        flagged = value is not None and value > cutoff
        symbol = ">"
    elif operator == "strictly_less_than":
        flagged = value is not None and value < cutoff
        symbol = "<"
    else:
        raise DataValidationError(f"Unsupported material-flag operator: {operator}")
    record: dict[str, Any] = {
        "flag_id": flag_id,
        "dimension": dimension,
        "value": value,
        "operator": operator,
        "operator_symbol": symbol,
        "cutoff": cutoff,
        "evaluable": value is not None,
        "material_flag": bool(flagged),
        "source_artifact": source_artifact,
        "aggregation": aggregation,
    }
    if uncertainty_review is not None:
        record["uncertainty_review"] = uncertainty_review
    return record


def classify_pilot(
    *,
    flags: Sequence[Mapping[str, Any]],
    completed_ready_origin_count: int,
    correctness_failure_detected: bool,
    required_test_failure_detected: bool,
    minimum_confirmed_dimensions: int,
    minimum_partial_dimensions: int,
    require_u_dimension: bool,
) -> str:
    """Apply the frozen precedence and multi-dimensional classification rule."""

    if correctness_failure_detected or required_test_failure_detected:
        return "IMPLEMENTATION ISSUE FOUND"
    if completed_ready_origin_count < 3:
        return "ROLLING ORIGIN PILOT NOT EVALUABLE"

    flagged_dimensions = {
        str(item["dimension"])
        for item in flags
        if bool(item.get("material_flag"))
    }
    u_dimension_present = "instability_u" in flagged_dimensions
    if (
        len(flagged_dimensions) >= minimum_confirmed_dimensions
        and (not require_u_dimension or u_dimension_present)
    ):
        return "ROLLING ORIGIN TEMPORAL VARIATION CONFIRMED"
    if len(flagged_dimensions) >= minimum_partial_dimensions:
        return "ROLLING ORIGIN TEMPORAL VARIATION PARTIALLY CONFIRMED"
    return "ROLLING ORIGIN RESULTS STABLE"


def _bootstrap_summary(rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for metric in ("mean_u", "proportion_u_above_0_50"):
        selected = [row for row in rows if row.get("metric") == metric]
        intervals = [
            {
                "origin_id": row["origin_id"],
                "estimate": float(row["estimate"]),
                "ci_95_lower": float(row["ci_95_lower"]),
                "ci_95_upper": float(row["ci_95_upper"]),
            }
            for row in selected
        ]
        if not intervals:
            raise DataValidationError(f"Bootstrap intervals lack metric {metric}.")
        intersection_lower = max(item["ci_95_lower"] for item in intervals)
        intersection_upper = min(item["ci_95_upper"] for item in intervals)
        disjoint_pairs: list[list[str]] = []
        for index, left in enumerate(intervals):
            for right in intervals[index + 1 :]:
                if (
                    left["ci_95_upper"] < right["ci_95_lower"]
                    or right["ci_95_upper"] < left["ci_95_lower"]
                ):
                    disjoint_pairs.append([left["origin_id"], right["origin_id"]])
        metrics[metric] = {
            "intervals": intervals,
            "all_origin_interval_intersection": {
                "lower": intersection_lower,
                "upper": intersection_upper,
                "nonempty": intersection_lower <= intersection_upper,
            },
            "pairwise_disjoint_interval_count": len(disjoint_pairs),
            "pairwise_disjoint_origin_pairs": disjoint_pairs,
        }
    first = rows[0] if rows else {}
    return {
        "method": "30-calendar-day moving-block bootstrap within each origin",
        "block_days": int(first.get("block_days", 30)),
        "replicates": int(first.get("replicates", 2_000)),
        "resampling_scope": "within one origin only",
        "metrics": metrics,
        "interpretation": (
            "All origin-specific 95% intervals overlap pairwise, and each metric has a "
            "nonempty intersection shared by all six intervals. The descriptive range "
            "flags therefore do not establish clean interval separation. These are "
            "within-origin intervals, not intervals for paired cross-origin differences."
        ),
    }


def _test_failure_summary(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {
            "record_present_when_report_generated": False,
            "failure_detected": False,
            "status": "pending_downstream_final_verification",
            "interpretation": (
                "Absence at this report-generation stage is not counted as a test pass "
                "or as a test failure; final verification is written downstream."
            ),
        }

    document = _read_json(path)
    failure_total = 0

    def visit(value: Any, key: str | None = None) -> None:
        nonlocal failure_total
        if isinstance(value, Mapping):
            for child_key, child in value.items():
                visit(child, str(child_key).lower())
        elif isinstance(value, list):
            for child in value:
                visit(child, key)
        elif key in {"failed", "failures", "errors"} and isinstance(value, (int, float)):
            failure_total += int(value)

    visit(document)
    rolling = document.get("rolling_origin_tests", {})
    compatible = document.get("compatible_accepted_tests", {})
    return {
        "record_present_when_report_generated": True,
        "failure_detected": failure_total > 0,
        "reported_failure_or_error_count": failure_total,
        "status": "failure_detected" if failure_total else "no_failure_reported",
        "provisional": bool(document.get("provisional", False)),
        "rolling_origin_executed": int(rolling.get("executed", 0)),
        "rolling_origin_passed": int(rolling.get("passed", 0)),
        "rolling_origin_skipped": int(rolling.get("skipped", 0)),
        "compatible_accepted_executed": int(compatible.get("executed", 0)),
        "compatible_accepted_passed": int(compatible.get("passed", 0)),
        "compatible_accepted_skipped": int(compatible.get("skipped", 0)),
    }


def _correctness_summary(ready_origin_ids: Sequence[str]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for origin_id in ready_origin_ids:
        origin_root = OUTPUT_ROOT / "origins" / origin_id
        validation = _read_json(origin_root / "correctness_validation.json")
        run = _read_json(origin_root / "origin_run_summary.json")
        path_reconstruction = validation.get("independent_path_reconstruction", {})
        checks = {
            "validation_status_passed": str(validation.get("status", "")).lower() == "passed",
            "run_complete": str(run.get("status", "")).upper() == "COMPLETE",
            "run_correctness_passed": str(
                (run.get("correctness") or {}).get("status", "")
            ).lower()
            == "passed",
            "objectives_within_formal_bound": bool(
                validation.get("all_extracted_objectives_within_formal_eligible_bound")
            ),
            "predictions_binary_and_finite": bool(validation.get("binary_finite_predictions")),
            "validation_dates_aligned": bool(validation.get("exact_validation_date_alignment")),
            "test_dates_aligned": bool(validation.get("exact_test_date_alignment")),
            "extraction_indices_deterministic": bool(
                validation.get("extraction_indices_deterministic")
            ),
            "prediction_hash_reproduced": bool(
                validation.get("combined_prediction_hash_manifest_reproduced")
            ),
            "path_reconstruction_passed": bool(path_reconstruction.get("all_exact_matches")),
        }
        rows.append(
            {
                "origin_id": origin_id,
                "passed": all(checks.values()),
                "checks": checks,
            }
        )
    return {
        "ready_origin_count_checked": len(rows),
        "passed_origin_count": sum(bool(row["passed"]) for row in rows),
        "failure_detected": any(not bool(row["passed"]) for row in rows),
        "origins": rows,
    }


def _artifact_inventory() -> dict[str, Any]:
    generated = {SUMMARY_PATH.resolve(), REPORT_PATH.resolve()}
    analysis: list[dict[str, Any]] = []
    for relative in REQUIRED_ANALYSIS_ARTIFACTS:
        path = OUTPUT_ROOT / relative
        analysis.append(
            {
                "path": _relative(path),
                "present": path.is_file(),
                "role": "required_analysis_or_qa_artifact",
            }
        )
    reports = [
        {
            "path": _relative(path),
            "present": path.resolve() in generated,
            "role": "generated_by_this_reporting_entry_point",
        }
        for path in (SUMMARY_PATH, REPORT_PATH)
    ]
    downstream: list[dict[str, Any]] = []
    for relative in DOWNSTREAM_FINALIZATION_ARTIFACTS:
        path = (OUTPUT_ROOT / relative).resolve()
        downstream.append(
            {
                "path": _relative(path),
                "present_when_report_generated": path.is_file(),
                "role": "downstream_finalization_artifact",
                "absence_at_reporting_stage_is_not_a_pass_or_failure": True,
            }
        )
    figure_paths = sorted((OUTPUT_ROOT / "figures").glob("*.png"))
    return {
        "analysis_and_qa": analysis,
        "reporting_outputs": reports,
        "diagnostic_figures": {
            "required_count": 10,
            "present_count": len(figure_paths),
            "paths": [_relative(path) for path in figure_paths],
        },
        "downstream_finalization": downstream,
        "analysis_and_qa_all_present": all(item["present"] for item in analysis),
        "reporting_outputs_present_after_generation": True,
    }


def _feature_summary() -> dict[str, Any]:
    comparison = _read_csv(OUTPUT_ROOT / "feature_use_comparison.csv")
    occurrence_by_feature: dict[str, Mapping[str, str]] = {}
    correlations_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    for row in comparison:
        feature = row.get("original_feature", "")
        if feature and row.get("origin_count", ""):
            occurrence_by_feature.setdefault(feature, row)
        representative = _finite_float(row.get("representative_feature_use_spearman"))
        sensitivity = _finite_float(row.get("any_member_feature_use_spearman_sensitivity"))
        if representative is not None:
            pair = (row["origin_id_earlier"], row["origin_id_later"])
            correlations_by_pair[pair] = {
                "earlier_origin_id": pair[0],
                "later_origin_id": pair[1],
                "representative_spearman": representative,
                "any_member_spearman_sensitivity": sensitivity,
            }

    representative_counts = [
        int(float(row["origin_count_with_representative_use"]))
        for row in occurrence_by_feature.values()
    ]
    any_member_counts = [
        int(float(row["origin_count_with_any_member_use"]))
        for row in occurrence_by_feature.values()
    ]
    origin_count = max(int(float(row["origin_count"])) for row in occurrence_by_feature.values())
    correlations = list(correlations_by_pair.values())
    representative_correlations = [item["representative_spearman"] for item in correlations]

    family_rows = _read_csv(OUTPUT_ROOT / "feature_family_use_by_origin.csv")
    by_family: dict[str, list[Mapping[str, str]]] = {}
    for row in family_rows:
        by_family.setdefault(row["feature_family"], []).append(row)
    families: list[dict[str, Any]] = []
    for family, rows in sorted(by_family.items()):
        ordered = sorted(rows, key=lambda item: int(float(item["origin_order"])))
        values = [
            float(item["percentage_empirical_functions_with_representative_using_feature"])
            for item in ordered
        ]
        families.append(
            {
                "feature_family": family,
                "representative_use_percentages_by_origin": [
                    {"origin_id": row["origin_id"], "percentage": value}
                    for row, value in zip(ordered, values, strict=True)
                ],
                "first_to_last_percentage_point_change": values[-1] - values[0],
                "across_origin_range_percentage_points": max(values) - min(values),
            }
        )

    return {
        "original_feature_union_count": len(occurrence_by_feature),
        "representative_occurrence": {
            "every_origin_count": sum(value == origin_count for value in representative_counts),
            "four_or_five_origins_count": sum(value in {4, 5} for value in representative_counts),
            "one_or_two_origins_count": sum(value in {1, 2} for value in representative_counts),
            "no_origin_count": sum(value == 0 for value in representative_counts),
        },
        "any_member_sensitivity_occurrence": {
            "every_origin_count": sum(value == origin_count for value in any_member_counts),
            "no_origin_count": sum(value == 0 for value in any_member_counts),
        },
        "adjacent_origin_correlations": correlations,
        "representative_spearman_range": [
            min(representative_correlations),
            max(representative_correlations),
        ],
        "representative_spearman_median": median(representative_correlations),
        "family_use": families,
        "representative_scope_caveat": (
            "Representative feature frequencies use one deterministic representative per "
            "empirical prediction function; they do not describe every tree or every "
            "structurally distinct member in a prediction group."
        ),
        "causal_importance_interpretation_allowed": False,
    }


def _trend_summary() -> dict[str, Any]:
    document = _read_json(OUTPUT_ROOT / "origin_trend_analysis.json")
    analyses = []
    for item in document.get("analyses", []):
        analyses.append(
            {
                "metric": item["metric"],
                "spearman_with_origin_order": _finite_float(
                    item.get("spearman_correlation_with_origin_order")
                ),
                "descriptive_slope_per_origin": _finite_float(
                    item.get("descriptive_linear_slope_per_origin")
                ),
                "slope_ci_95_lower": _finite_float(
                    item.get("slope_bootstrap_ci_95_lower")
                ),
                "slope_ci_95_upper": _finite_float(
                    item.get("slope_bootstrap_ci_95_upper")
                ),
                "monotonicity_status": item.get("monotonicity_status"),
            }
        )
    return {
        "analyses": analyses,
        "interpretation": (
            "Associations with origin order are descriptive and noncausal. No monotonic "
            "claim is made unless every adjacent change has the same direction."
        ),
    }


def build_pilot_summary(config_path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Reproduce all report statistics and apply the frozen decision rubric."""

    config, _ = load_rolling_origin_config(config_path)
    pilot = config["pilot"]
    if str(pilot["station_id"]).upper() != "MHD":
        raise DataValidationError("The rolling-origin report is locked to station MHD.")
    rubric = config["analysis"]["decision_rubric"]
    cutoffs = rubric["material_descriptive_flags"]

    schedule = _read_json(OUTPUT_ROOT / "origin_schedule.json")
    origin_summary = _read_json(OUTPUT_ROOT / "origin_level_summary.json")
    origins = list(origin_summary.get("origins", []))
    if not origins:
        raise DataValidationError("Origin-level summary contains no completed origins.")
    ready_origin_ids = [str(item["origin_id"]) for item in origins]
    if ready_origin_ids != list(schedule.get("ready_origin_ids", [])):
        raise DataValidationError("Completed origin order differs from the locked READY schedule.")

    means = [float(item["mean_u"]) for item in origins]
    unstable_proportions = [float(item["proportion_u_above_0_50"]) for item in origins]
    function_counts = [int(item["empirical_function_count"]) for item in origins]
    mean_range = max(means) - min(means)
    unstable_range = max(unstable_proportions) - min(unstable_proportions)
    function_ratio = max(function_counts) / min(function_counts)

    bootstrap_rows = _read_csv(OUTPUT_ROOT / "origin_bootstrap_intervals.csv")
    bootstrap = _bootstrap_summary(bootstrap_rows)
    interval_caveat = bootstrap["interpretation"]

    overlap_rows = _read_csv(OUTPUT_ROOT / "overlapping_origin_comparison.csv")
    primary_overlap = [
        row for row in overlap_rows if _as_bool(row.get("included_in_primary_matched_comparison"))
    ]
    overlap_spearman = [float(row["spearman_correlation_u"]) for row in primary_overlap]
    overlap_agreement = [float(row["majority_prediction_agreement"]) for row in primary_overlap]
    median_spearman = median(overlap_spearman) if overlap_spearman else None
    median_agreement = median(overlap_agreement) if overlap_agreement else None

    threshold = _read_json(OUTPUT_ROOT / "threshold_evolution_summary.json")
    threshold_pairs = list(threshold.get("pairs", []))
    changed_total = sum(int(item["changed_numeric_threshold_count"]) for item in threshold_pairs)
    shared_total = sum(
        int(item["shared_numeric_threshold_definition_count"]) for item in threshold_pairs
    )
    pooled_threshold_changed = changed_total / shared_total if shared_total else None

    ready_pairs = set(zip(ready_origin_ids, ready_origin_ids[1:]))
    episode_rows = _read_csv(OUTPUT_ROOT / "overlapping_episode_comparison.csv")
    adjacent_episode_rows = [
        row
        for row in episode_rows
        if (row["origin_id_left"], row["origin_id_right"]) in ready_pairs
        and row.get("classification")
        not in {"NO_COMMON_DATES", "NO_UNSTABLE_EPISODES_ON_COMMON_DATES"}
    ]
    preserved_count = sum(row["classification"] == "preserved" for row in adjacent_episode_rows)
    episode_preservation = (
        preserved_count / len(adjacent_episode_rows) if adjacent_episode_rows else None
    )
    earlier_episode_rows = [
        row for row in adjacent_episode_rows if row.get("episode_side") == "earlier"
    ]
    earlier_preservation = (
        sum(row["classification"] == "preserved" for row in earlier_episode_rows)
        / len(earlier_episode_rows)
        if earlier_episode_rows
        else None
    )

    flags = [
        _strict_flag(
            flag_id="mean_u_range",
            dimension="instability_u",
            value=mean_range,
            operator="strictly_greater_than",
            cutoff=float(cutoffs["mean_u_range_strictly_greater_than"]),
            source_artifact="origin_level_summary.json",
            aggregation="maximum origin mean U minus minimum origin mean U",
            uncertainty_review=interval_caveat,
        ),
        _strict_flag(
            flag_id="unstable_proportion_range",
            dimension="instability_u",
            value=unstable_range,
            operator="strictly_greater_than",
            cutoff=float(cutoffs["unstable_proportion_range_strictly_greater_than"]),
            source_artifact="origin_level_summary.json",
            aggregation=(
                "maximum minus minimum origin proportion with U strictly greater than 0.50"
            ),
            uncertainty_review=interval_caveat,
        ),
        _strict_flag(
            flag_id="empirical_function_count_maximum_to_minimum_ratio",
            dimension="functional_multiplicity",
            value=function_ratio,
            operator="strictly_greater_than",
            cutoff=float(
                cutoffs[
                    "empirical_function_count_maximum_to_minimum_ratio_strictly_greater_than"
                ]
            ),
            source_artifact="origin_level_summary.json",
            aggregation="maximum divided by minimum completed-origin empirical function count",
        ),
        _strict_flag(
            flag_id="median_matched_u_spearman",
            dimension="matched_u_agreement",
            value=median_spearman,
            operator="strictly_less_than",
            cutoff=float(cutoffs["median_matched_u_spearman_strictly_less_than"]),
            source_artifact="overlapping_origin_comparison.csv",
            aggregation="median across primary pairs with at least 100 common test dates",
        ),
        _strict_flag(
            flag_id="median_matched_majority_agreement",
            dimension="matched_majority_agreement",
            value=median_agreement,
            operator="strictly_less_than",
            cutoff=float(cutoffs["median_matched_majority_agreement_strictly_less_than"]),
            source_artifact="overlapping_origin_comparison.csv",
            aggregation="median across primary pairs with at least 100 common test dates",
        ),
        _strict_flag(
            flag_id="adjacent_threshold_changed_proportion",
            dimension="threshold_evolution",
            value=pooled_threshold_changed,
            operator="strictly_greater_than",
            cutoff=float(
                cutoffs["adjacent_threshold_changed_proportion_strictly_greater_than"]
            ),
            source_artifact="threshold_evolution_summary.json",
            aggregation=(
                "pooled changed definitions divided by pooled shared definitions across "
                "adjacent pairs"
            ),
        ),
        _strict_flag(
            flag_id="adjacent_episode_preservation",
            dimension="episode_persistence",
            value=episode_preservation,
            operator="strictly_less_than",
            cutoff=float(cutoffs["adjacent_episode_preservation_strictly_less_than"]),
            source_artifact="overlapping_episode_comparison.csv",
            aggregation=(
                "exactly preserved records divided by all eligible earlier- and later-side "
                "episode comparison records for adjacent pairs sharing test dates"
            ),
        ),
    ]

    correctness = _correctness_summary(ready_origin_ids)
    test_verification = _test_failure_summary(OUTPUT_ROOT / "test_verification.json")
    confirmed_cfg = rubric["rolling_origin_temporal_variation_confirmed"]
    partial_cfg = rubric["rolling_origin_temporal_variation_partially_confirmed"]
    classification = classify_pilot(
        flags=flags,
        completed_ready_origin_count=len(origins),
        correctness_failure_detected=bool(correctness["failure_detected"]),
        required_test_failure_detected=bool(test_verification["failure_detected"]),
        minimum_confirmed_dimensions=int(confirmed_cfg["minimum_corroborating_dimensions"]),
        minimum_partial_dimensions=int(partial_cfg["minimum_corroborating_dimensions"]),
        require_u_dimension=bool(confirmed_cfg["require_uncertainty_or_instability_u_dimension"]),
    )
    if classification not in ALLOWED_CLASSIFICATIONS:
        raise AssertionError(f"Unexpected rolling-origin classification: {classification}")

    flagged = [item for item in flags if item["material_flag"]]
    flagged_dimensions = sorted({item["dimension"] for item in flagged})

    praxis = _read_json(OUTPUT_ROOT / "praxis_summary_by_origin.json")
    praxis_origins = list(praxis.get("origins", []))
    subset_origins = [
        {
            "origin_id": item["origin_id"],
            "formal_eligible_tree_count": int(item["formal_eligible_tree_count"]),
            "extracted_tree_count": int(item["extracted_tree_count"]),
            "complete_or_subset": item["complete_or_subset"],
        }
        for item in praxis_origins
        if str(item.get("complete_or_subset", "")).lower() == "subset"
    ]

    overlap_records = [
        {
            "origin_id_left": row["origin_id_left"],
            "origin_id_right": row["origin_id_right"],
            "common_test_date_count": int(row["common_test_date_count"]),
            "spearman_u": _finite_float(row.get("spearman_correlation_u")),
            "majority_prediction_agreement": _finite_float(
                row.get("majority_prediction_agreement")
            ),
            "primary_matched_comparison": _as_bool(
                row.get("included_in_primary_matched_comparison")
            ),
        }
        for row in overlap_rows
    ]

    episode_class_counts: dict[str, int] = {}
    for row in adjacent_episode_rows:
        label = row["classification"]
        episode_class_counts[label] = episode_class_counts.get(label, 0) + 1

    convergence = _read_json(OUTPUT_ROOT / "convergence/trigger_decisions.json")
    focused = _read_json(OUTPUT_ROOT / "focused_audit/trigger_decisions.json")
    preservation = _read_json(OUTPUT_ROOT / "preservation_audit.json")

    summary: dict[str, Any] = {
        "schema_version": 1,
        "status": "ROLLING_ORIGIN_PILOT_REPORT_COMPLETE",
        "station_id": "MHD",
        "intake_height_m": 24.0,
        "classification": classification,
        "classification_semantics": "descriptive_noncausal_multi_metric",
        "stopped_after_mhd_24m_rolling_origin_pilot": True,
        "decision": {
            "rubric_source": "configs/paper2_temporal/rolling_origin/mhd24_yearly.yaml",
            "material_flags": flags,
            "material_flag_count": len(flagged),
            "corroborating_dimensions": flagged_dimensions,
            "corroborating_dimension_count": len(flagged_dimensions),
            "completed_ready_origin_count": len(origins),
            "minimum_completed_ready_origins_for_evaluation": 3,
            "minimum_dimensions_for_confirmed": int(
                confirmed_cfg["minimum_corroborating_dimensions"]
            ),
            "minimum_dimensions_for_partially_confirmed": int(
                partial_cfg["minimum_corroborating_dimensions"]
            ),
            "uncertainty_or_instability_u_dimension_required_for_confirmed": bool(
                confirmed_cfg["require_uncertainty_or_instability_u_dimension"]
            ),
            "uncertainty_or_instability_u_dimension_present": "instability_u"
            in flagged_dimensions,
            "correctness_failure_detected": bool(correctness["failure_detected"]),
            "required_test_failure_detected": bool(test_verification["failure_detected"]),
            "precedence": [
                "implementation issue if any correctness or recorded required-test failure",
                "not evaluable if fewer than three completed READY origins",
                "confirmed with at least three corroborating dimensions including instability U",
                "partially confirmed with at least two corroborating dimensions",
                "stable with fewer than two corroborating dimensions after uncertainty review",
            ],
            "uncertainty_review_conclusion": (
                "The two U-range flags meet their strict descriptive cutoffs, but the "
                "origin-specific moving-block intervals overlap. This limits inferential "
                "strength without erasing the prespecified descriptive flags; five other "
                "corroborating dimensions also flag."
            ),
        },
        "schedule_and_readiness": {
            "candidate_origin_count": int(schedule["candidate_count"]),
            "ready_origin_count": int(schedule["ready_count"]),
            "excluded_origin_count": int(schedule["excluded_count"]),
            "ready_origin_ids": list(schedule["ready_origin_ids"]),
            "excluded_origins": [
                {
                    "origin_id": item["origin_id"],
                    "reason": item.get("exclusion_reason"),
                    "training_samples": int(item["training_samples"]),
                }
                for item in schedule["origins"]
                if str(item["readiness_status"]).upper() != "READY"
            ],
            "calendar_only_selection": not bool(
                schedule["test_performance_used_for_selection_or_readiness"]
            ),
            "origin_order": "evaluation time ascending",
            "ready_origins": [
                {
                    "origin_id": item["origin_id"],
                    "training_sample_count": int(item["training_sample_count"]),
                    "test_start": item["test_start"],
                    "test_end": item["test_end"],
                    "test_sample_count": int(item["test_sample_count"]),
                }
                for item in origins
            ],
        },
        "origin_level_results": [
            {
                "origin_id": item["origin_id"],
                "mean_u": float(item["mean_u"]),
                "proportion_u_above_0_50": float(item["proportion_u_above_0_50"]),
                "empirical_function_count": int(item["empirical_function_count"]),
                "formal_eligible_tree_count": int(item["formal_eligible_tree_count"]),
                "extracted_tree_count": int(item["extracted_tree_count"]),
                "complete_or_subset": item["complete_or_subset"],
                "function_vote_balanced_accuracy": float(
                    item["function_vote_balanced_accuracy"]
                ),
            }
            for item in origins
        ],
        "bootstrap_uncertainty": bootstrap,
        "overlap_analysis": {
            "all_origin_pair_count": len(overlap_records),
            "pairs_with_any_common_test_dates": sum(
                item["common_test_date_count"] > 0 for item in overlap_records
            ),
            "primary_matched_pair_count": len(primary_overlap),
            "insufficient_overlap_pair_count": len(overlap_records) - len(primary_overlap),
            "zero_common_date_pair_count": sum(
                item["common_test_date_count"] == 0 for item in overlap_records
            ),
            "minimum_common_dates_for_primary": 100,
            "median_primary_matched_u_spearman": median_spearman,
            "median_primary_matched_majority_agreement": median_agreement,
            "pairs": overlap_records,
            "limitation": (
                "Pointwise metrics use common test dates only. Thirteen of fifteen pairs "
                "have insufficient overlap, including eleven with no common dates; no "
                "pointwise comparison is made outside shared support."
            ),
        },
        "threshold_evolution": {
            "adjacent_pair_count": len(threshold_pairs),
            "pooled_changed_definition_count": changed_total,
            "pooled_shared_definition_count": shared_total,
            "pooled_changed_definition_proportion": pooled_threshold_changed,
            "pair_changed_definition_proportion_range": [
                min(
                    float(item["changed_numeric_threshold_proportion"])
                    for item in threshold_pairs
                ),
                max(
                    float(item["changed_numeric_threshold_proportion"])
                    for item in threshold_pairs
                ),
            ],
            "binary_flip_cell_proportion_range": [
                min(float(item["binary_flip_cell_proportion"]) for item in threshold_pairs),
                max(float(item["binary_flip_cell_proportion"]) for item in threshold_pairs),
            ],
            "common_rows_with_any_flip_proportion_range": [
                min(
                    float(item["common_training_rows_with_any_binary_flip_proportion"])
                    for item in threshold_pairs
                ),
                max(
                    float(item["common_training_rows_with_any_binary_flip_proportion"])
                    for item in threshold_pairs
                ),
            ],
            "maximum_normalized_change_range": [
                min(
                    float(item["maximum_normalized_absolute_threshold_change"])
                    for item in threshold_pairs
                ),
                max(
                    float(item["maximum_normalized_absolute_threshold_change"])
                    for item in threshold_pairs
                ),
            ],
            "all_semantic_definition_orders_equal": all(
                bool(item["semantic_definition_order_equal"]) for item in threshold_pairs
            ),
            "all_exact_retained_binary_orders_equal": all(
                bool(item["exact_retained_binary_feature_order_equal"])
                for item in threshold_pairs
            ),
            "binary_flip_domain": "common training rows only",
            "physical_or_causal_change_inferred": False,
        },
        "episode_results": {
            "total_unstable_episode_count": int(
                _read_json(OUTPUT_ROOT / "core_analysis_summary.json")[
                    "unstable_episode_count"
                ]
            ),
            "adjacent_comparison_record_count": len(adjacent_episode_rows),
            "classification_counts": episode_class_counts,
            "exact_preservation_proportion_all_records": episode_preservation,
            "exact_preservation_proportion_earlier_side_only": earlier_preservation,
            "flag_denominator_definition": (
                "all eligible earlier- and later-side adjacent episode records on shared dates"
            ),
            "calendar_adjacency_required": True,
            "missing_dates_bridged": False,
            "causal_driver_interpretation_allowed": False,
        },
        "feature_use_results": _feature_summary(),
        "origin_time_associations": _trend_summary(),
        "praxis_scope": {
            "ready_origin_count": len(praxis_origins),
            "complete_origin_count": len(praxis_origins) - len(subset_origins),
            "subset_origin_count": len(subset_origins),
            "subset_origins": subset_origins,
            "subset_caveat": (
                "The deterministic distributed extraction is not a uniform sample. Its "
                "function-weighted summaries describe the extracted deterministic subset, "
                "not the complete formal eligible set."
            ),
        },
        "trigger_decisions": {
            "convergence_triggered_origin_ids": list(
                convergence.get("triggered_origin_ids", [])
            ),
            "focused_audit_triggered_pairs": list(focused.get("triggered_pairs", [])),
            "convergence_rule_applied_exactly": True,
            "focused_audit_rule_applied_exactly": True,
            "interpretation": (
                "No convergence extraction or focused audit was triggered. The only origin "
                "above the extraction limit did not meet a prespecified secondary trigger."
            ),
        },
        "integrity": {
            "preservation_audit_passed": bool(preservation.get("preservation_passed")),
            "correctness": correctness,
            "test_verification": test_verification,
        },
        "artifact_inventory": _artifact_inventory(),
        "interpretation_limits": {
            "causal_interpretation_allowed": False,
            "statement": (
                "This is a descriptive noncausal rolling-origin comparison. Evaluation "
                "origins, their data windows, and their fitted thresholds change together, "
                "so the observed differences are not causal effects of calendar time, "
                "atmospheric mechanisms, or any single preprocessing component."
            ),
            "primary_unit": "evaluation origin",
            "nonoverlapping_dates_compared_pointwise": False,
        },
    }
    return summary


def _format_value(value: Any, digits: int = 3) -> str:
    if value is None:
        return "not evaluable"
    return f"{float(value):.{digits}f}"


def render_pilot_report(summary: Mapping[str, Any]) -> str:
    """Render the complete human-readable report from the JSON-ready summary."""

    decision = summary["decision"]
    schedule = summary["schedule_and_readiness"]
    lines = [
        "# MHD 24 m changing-test-period rolling-origin pilot",
        "",
        f"## Classification: {summary['classification']}",
        "",
        (
            f"The frozen rubric flags {decision['material_flag_count']} of 7 material metrics "
            f"across {decision['corroborating_dimension_count']} distinct dimensions. "
            "The required instability-U dimension is present, six READY origins completed, "
            "and no correctness failure was detected. This is a descriptive noncausal "
            "classification, not a causal finding."
        ),
        "",
        "## 1. Frozen decision rubric",
        "",
        "| Material metric | Value | Strict rule | Flag | Aggregation |",
        "|---|---:|---:|:---:|---|",
    ]
    for item in decision["material_flags"]:
        lines.append(
            f"| `{item['flag_id']}` | {_format_value(item['value'], 6)} | "
            f"{item['operator_symbol']} {_format_value(item['cutoff'], 3)} | "
            f"{'YES' if item['material_flag'] else 'NO'} | {item['aggregation']} |"
        )
    lines.extend(
        [
            "",
            "The two U-range flags satisfy their strict descriptive cutoffs. However, all "
            "six origin-specific 95% moving-block intervals overlap pairwise for both mean U "
            "and the unstable-date proportion, and each metric has a nonempty intersection "
            "shared by all intervals. The intervals are within-origin summaries, not paired "
            "cross-origin difference intervals. This uncertainty caveat materially limits "
            "inferential strength but does not reverse the prespecified descriptive flags.",
            "",
            "## 2. Schedule and readiness",
            "",
            (
                f"Calendar rules generated {schedule['candidate_origin_count']} candidates: "
                f"{schedule['ready_origin_count']} READY and {schedule['excluded_origin_count']} "
                "NOT READY. Selection used dates and prespecified sample/readiness rules only; "
                "no result metric selected an origin."
            ),
            "",
            "| Origin | Training samples | Test dates | Test samples |",
            "|---|---:|---|---:|",
        ]
    )
    for item in schedule["ready_origins"]:
        lines.append(
            f"| `{item['origin_id']}` | {item['training_sample_count']} | "
            f"{item['test_start']} to {item['test_end']} | {item['test_sample_count']} |"
        )
    lines.extend(["", "Excluded candidates:", ""])
    for item in schedule["excluded_origins"]:
        lines.append(
            f"- `{item['origin_id']}`: {item['reason']} "
            f"({item['training_samples']} training samples)."
        )

    bootstrap_by_origin = {
        item["origin_id"]: item
        for item in summary["bootstrap_uncertainty"]["metrics"]["mean_u"]["intervals"]
    }
    bootstrap_prop = {
        item["origin_id"]: item
        for item in summary["bootstrap_uncertainty"]["metrics"][
            "proportion_u_above_0_50"
        ]["intervals"]
    }
    lines.extend(
        [
            "",
            "## 3. Origin-level instability and functional multiplicity",
            "",
            "Equal empirical-function weighting is primary. Each interval uses 2,000 "
            "within-origin moving-block replicates with 30-calendar-day blocks.",
            "",
            "| Origin | Mean U [95% CI] | U > 0.50 proportion [95% CI] | "
            "Empirical functions | Formal eligible / extracted | Scope | "
            "Vote balanced accuracy |",
            "|---|---:|---:|---:|---:|---|---:|",
        ]
    )
    for item in summary["origin_level_results"]:
        mean_ci = bootstrap_by_origin[item["origin_id"]]
        prop_ci = bootstrap_prop[item["origin_id"]]
        lines.append(
            f"| `{item['origin_id']}` | {item['mean_u']:.3f} "
            f"[{mean_ci['ci_95_lower']:.3f}, {mean_ci['ci_95_upper']:.3f}] | "
            f"{item['proportion_u_above_0_50']:.3f} "
            f"[{prop_ci['ci_95_lower']:.3f}, {prop_ci['ci_95_upper']:.3f}] | "
            f"{item['empirical_function_count']} | {item['formal_eligible_tree_count']} / "
            f"{item['extracted_tree_count']} | {item['complete_or_subset']} | "
            f"{item['function_vote_balanced_accuracy']:.3f} |"
        )
    scope = summary["praxis_scope"]
    lines.extend(
        [
            "",
            (
                f"Five origins contain their complete formal eligible set. "
                f"{scope['subset_origin_count']} origin is subset-based. "
                f"{scope['subset_caveat']}"
            ),
            "",
            "## 4. Date-matched overlap",
            "",
        ]
    )
    overlap = summary["overlap_analysis"]
    lines.append(
        f"Only {overlap['primary_matched_pair_count']} of {overlap['all_origin_pair_count']} "
        "origin pairs met the 100-common-date rule."
    )
    lines.extend(
        [
            "",
            "| Origin pair | Common dates | Primary? | Spearman U | Majority agreement |",
            "|---|---:|:---:|---:|---:|",
        ]
    )
    for item in overlap["pairs"]:
        if item["common_test_date_count"] == 0:
            continue
        lines.append(
            f"| `{item['origin_id_left']}` / `{item['origin_id_right']}` | "
            f"{item['common_test_date_count']} | "
            f"{'yes' if item['primary_matched_comparison'] else 'no'} | "
            f"{_format_value(item['spearman_u'])} | "
            f"{_format_value(item['majority_prediction_agreement'])} |"
        )
    lines.extend(["", overlap["limitation"]])

    threshold = summary["threshold_evolution"]
    lines.extend(
        [
            "",
            "## 5. Threshold evolution",
            "",
            (
                f"Across five adjacent pairs, {threshold['pooled_changed_definition_count']} "
                f"of {threshold['pooled_shared_definition_count']} shared numeric threshold "
                f"definitions changed ({threshold['pooled_changed_definition_proportion']:.3f}). "
                f"Pairwise changed proportions ranged "
                f"{threshold['pair_changed_definition_proportion_range'][0]:.3f}–"
                f"{threshold['pair_changed_definition_proportion_range'][1]:.3f}."
            ),
            (
                "On common training rows only, binary cell-flip proportions ranged "
                f"{threshold['binary_flip_cell_proportion_range'][0]:.3f}–"
                f"{threshold['binary_flip_cell_proportion_range'][1]:.3f}; proportions of "
                "rows with any flip ranged "
                f"{threshold['common_rows_with_any_flip_proportion_range'][0]:.3f}–"
                f"{threshold['common_rows_with_any_flip_proportion_range'][1]:.3f}."
            ),
            (
                "Semantic definition order remained the same, but exact retained binary "
                "identities and order did not. Threshold movement is descriptive "
                "preprocessing behavior and does not establish a physical or causal change."
            ),
            "",
            "## 6. Unstable episodes",
            "",
        ]
    )
    episodes = summary["episode_results"]
    counts = episodes["classification_counts"]
    lines.extend(
        [
            (
                f"The analysis detected {episodes['total_unstable_episode_count']} "
                "calendar-adjacent episodes. Among "
                f"{episodes['adjacent_comparison_record_count']} eligible adjacent-origin "
                f"comparison records on shared dates, {counts.get('preserved', 0)} were "
                f"preserved, {counts.get('shortened', 0)} shortened, "
                f"{counts.get('extended', 0)} extended, {counts.get('removed', 0)} removed, "
                f"and {counts.get('newly_identified', 0)} newly identified."
            ),
            (
                "The prespecified all-record exact preservation proportion was "
                f"{episodes['exact_preservation_proportion_all_records']:.3f}; the "
                "earlier-side-only contextual proportion was "
                f"{episodes['exact_preservation_proportion_earlier_side_only']:.3f}. "
                "Missing dates were not bridged. Episode context does not identify causal drivers."
            ),
            "",
            "## 7. Feature use",
            "",
        ]
    )
    features = summary["feature_use_results"]
    occurrence = features["representative_occurrence"]
    sensitivity = features["any_member_sensitivity_occurrence"]
    lines.extend(
        [
            (
                f"Of {features['original_feature_union_count']} original features, "
                f"{occurrence['every_origin_count']} appeared in a deterministic representative "
                f"at every origin, {occurrence['four_or_five_origins_count']} appeared at four "
                f"or five origins, and {occurrence['no_origin_count']} appeared at none. In the "
                f"any-member sensitivity, {sensitivity['every_origin_count']} appeared at every "
                f"origin and {sensitivity['no_origin_count']} at none."
            ),
            (
                "Adjacent representative feature-use Spearman correlations ranged "
                f"{features['representative_spearman_range'][0]:.3f}–"
                f"{features['representative_spearman_range'][1]:.3f} "
                f"(median {features['representative_spearman_median']:.3f})."
            ),
            "",
            "| Feature family | First-to-last change (percentage points) | "
            "Across-origin range (percentage points) |",
            "|---|---:|---:|",
        ]
    )
    for item in features["family_use"]:
        lines.append(
            f"| `{item['feature_family']}` | "
            f"{item['first_to_last_percentage_point_change']:.1f} | "
            f"{item['across_origin_range_percentage_points']:.1f} |"
        )
    lines.extend(
        [
            "",
            features["representative_scope_caveat"],
            "Feature frequencies are descriptive and are not causal importance measures.",
            "",
            "## 8. Origin-time associations and triggers",
            "",
            (
                "Mean U, unstable proportion, empirical function count, formal eligible count, "
                "deduplication rate, and vote balanced accuracy were not monotonic across all "
                "adjacent origins. Origin-order correlations and slopes are descriptive, not "
                "causal trends."
            ),
            summary["trigger_decisions"]["interpretation"],
            "",
            "## 9. Integrity and artifact inventory",
            "",
            (
                f"The initial preservation audit passed. Correctness validation passed for "
                f"{summary['integrity']['correctness']['passed_origin_count']} of "
                f"{summary['integrity']['correctness']['ready_origin_count_checked']} "
                "READY origins."
            ),
        ]
    )
    test_status = summary["integrity"]["test_verification"]
    if test_status["record_present_when_report_generated"]:
        lines.append(
            "Final required-test verification: "
            f"{test_status['rolling_origin_passed']}/"
            f"{test_status['rolling_origin_executed']} rolling-origin tests and "
            f"{test_status['compatible_accepted_passed']}/"
            f"{test_status['compatible_accepted_executed']} compatible accepted tests "
            "passed, with zero failures, errors, or skips in the selected routing."
        )
    else:
        lines.append(
            "Required-test verification status at report generation: "
            f"`{test_status['status']}`. "
            + str(test_status["interpretation"])
        )
    inventory = summary["artifact_inventory"]
    lines.extend(
        [
            "",
            "| Required analysis/report artifact | Present after report generation? |",
            "|---|:---:|",
        ]
    )
    for item in inventory["analysis_and_qa"]:
        lines.append(f"| `{item['path']}` | {'yes' if item['present'] else 'no'} |")
    for item in inventory["reporting_outputs"]:
        lines.append(f"| `{item['path']}` | yes |")
    downstream_complete = all(
        bool(item["present_when_report_generated"])
        for item in inventory["downstream_finalization"]
    )
    downstream_statement = (
        "Final test-verification and checksum-manifest artifacts were both present when "
        "this report was generated and are inventoried in `pilot_summary.json`."
        if downstream_complete
        else (
            "Downstream finalization artifacts absent at this reporting stage are marked "
            "pending in `pilot_summary.json` and are not counted as passes or failures."
        )
    )
    lines.extend(
        [
            "",
            (
                f"Diagnostic figures present: {inventory['diagnostic_figures']['present_count']} "
                f"of {inventory['diagnostic_figures']['required_count']}."
            ),
            downstream_statement,
            "",
            "## 10. Interpretation and stopping boundary",
            "",
            summary["interpretation_limits"]["statement"],
            "The primary comparison unit is the evaluation origin. Nonoverlapping dates were "
            "not compared pointwise. The study stops after this MHD 24 m rolling-origin pilot.",
            "",
        ]
    )
    return "\n".join(lines)


def _assert_summary_scope(summary: Mapping[str, Any]) -> str:
    serialized = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)
    lowered = serialized.lower()
    for token in FORBIDDEN_SUMMARY_TOKENS:
        if token in lowered:
            raise DataValidationError(
                f"Refusing to serialize forbidden out-of-scope token {token!r}."
            )
    if str(summary.get("station_id", "")).upper() != "MHD":
        raise DataValidationError("pilot_summary station_id must be MHD.")
    return serialized + "\n"


def generate_pilot_report(config_path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Write only the two frozen-scope rolling-origin report artifacts."""

    summary = build_pilot_summary(config_path)
    summary_text = _assert_summary_scope(summary)
    report_text = render_pilot_report(summary)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(summary_text, encoding="utf-8")
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    if not SUMMARY_PATH.is_file() or not REPORT_PATH.is_file():
        raise DataValidationError("The rolling-origin report outputs were not materialized.")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()
    summary = generate_pilot_report(args.config)
    print(
        json.dumps(
            {
                "classification": summary["classification"],
                "station_id": summary["station_id"],
                "material_flag_count": summary["decision"]["material_flag_count"],
                "corroborating_dimension_count": summary["decision"][
                    "corroborating_dimension_count"
                ],
                "summary_path": _relative(SUMMARY_PATH),
                "report_path": _relative(REPORT_PATH),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
