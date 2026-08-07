"""PAL 12 m rolling-origin analysis and prespecified trigger decisions.

The writer consumes only PAL rolling-origin preparation and PRAXIS artifacts.
Scientific comparison kernels are reused from the accepted rolling-origin
implementation, but every read and write is routed through the PAL namespace.
The preliminary analysis records convergence and focused-audit decisions and
never executes either triggered audit.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from itertools import combinations, pairwise
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ....errors import DataValidationError
from ..comparisons import (
    aggregate_feature_family_use_by_origin,
    aggregate_feature_use_by_origin,
    compare_adjacent_threshold_sequence,
    feature_use_comparison_table,
)
from ..post_analysis import (
    SEVEN_METRIC_CONVERGENCE_RULE,
    TriggerDecision,
    calendar_moving_blocks,
    compare_overlapping_episodes,
    detect_unstable_episodes,
    evaluate_seven_metric_convergence,
    moving_block_bootstrap,
    route_overlap_pair,
)
from .context import (
    DEFAULT_CONFIG,
    MANIFEST_ROOT,
    OUTPUT_ROOT,
    ROOT,
    _sha256_file,
    _write_csv,
    _write_json,
    load_rolling_origin_config,
)


DATE_LEVEL_COLUMNS = [
    "origin_id",
    "test_date",
    "U",
    "positive_vote_fraction",
    "correct_function_fraction",
    "majority_prediction",
    "majority_correct",
    "unanimous",
    "stability_category",
    "outcome_category",
]


def _validated_ready_origin_ids(summary: Mapping[str, Any]) -> list[str]:
    raw_ids = summary.get("ready_origin_ids")
    if not isinstance(raw_ids, list):
        raise DataValidationError(
            "Preparation summary must declare ready_origin_ids as a list."
        )
    ready_ids = [str(value) for value in raw_ids]
    declared_count = summary.get("ready_origin_count")
    if (
        not ready_ids
        or len(set(ready_ids)) != len(ready_ids)
        or isinstance(declared_count, bool)
        or not isinstance(declared_count, int)
        or declared_count != len(ready_ids)
    ):
        raise DataValidationError(
            "Preparation summary has an invalid or inconsistent READY set."
        )
    record_ids = [
        str(item.get("origin_id"))
        for item in summary.get("origins", [])
        if isinstance(item, Mapping) and item.get("ready") is True
    ]
    if record_ids != ready_ids:
        raise DataValidationError(
            "Preparation origin records do not match the declared READY set."
        )
    return ready_ids


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise DataValidationError(f"Required rolling-origin artifact is absent: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise DataValidationError(f"Expected JSON object: {path}")
    return value


def _read_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    if not path.is_file():
        raise DataValidationError(f"Required rolling-origin artifact is absent: {path}")
    return pd.read_csv(path, **kwargs)


def _first(record: Mapping[str, Any], *names: str) -> Any:
    for name in names:
        if name in record:
            return record[name]
    raise DataValidationError(
        f"Record lacks required aliases {names}: {sorted(record)}"
    )


def _ready_schedule() -> pd.DataFrame:
    schedule = _read_csv(OUTPUT_ROOT / "origin_schedule.csv")
    status = schedule["readiness_status"].astype(str).str.upper()
    ready = schedule.loc[status.eq("READY")].copy()
    if len(ready) < 1 or not ready["origin_id"].is_unique:
        raise DataValidationError("The rolling schedule has no unique READY origins.")
    return ready.sort_values("origin_order", kind="stable").reset_index(drop=True)


def _require_all_ready_praxis_complete(
    document: Mapping[str, Any],
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Fail before any analysis write unless the full READY set is complete."""

    prepare = _read_json(OUTPUT_ROOT / "prepare_summary.json")
    if (
        prepare.get("status") != "PREPARED_FOR_PRAXIS"
        or prepare.get("praxis_executed") is not False
    ):
        raise DataValidationError(
            "PAL preparation is not in its locked PREPARED_FOR_PRAXIS state."
        )
    ready_ids = _validated_ready_origin_ids(prepare)
    expected = document.get("expected_schedule", {}).get("ready_count")
    if expected is not None and int(expected) != len(ready_ids):
        raise DataValidationError(
            "Prepared READY count differs from the prespecified PAL schedule count."
        )

    schedule_ids = _ready_schedule()["origin_id"].astype(str).tolist()
    if schedule_ids != ready_ids:
        raise DataValidationError(
            "PAL schedule and preparation summary disagree on READY origin order."
        )

    praxis_aggregate = _read_json(OUTPUT_ROOT / "praxis_summary_by_origin.json")
    function_aggregate = _read_json(
        OUTPUT_ROOT / "functional_multiplicity_by_origin.json"
    )
    for name, aggregate in (
        ("PRAXIS", praxis_aggregate),
        ("functional multiplicity", function_aggregate),
    ):
        if aggregate.get("status") != "COMPLETE_FOR_ALL_READY_ORIGINS":
            raise DataValidationError(f"PAL {name} aggregate is not complete.")
        aggregate_ids = [str(value) for value in aggregate.get("ready_origin_ids", [])]
        if aggregate_ids != ready_ids:
            raise DataValidationError(
                f"PAL {name} aggregate does not cover the exact READY set."
            )
        aggregate_count = aggregate.get("ready_origin_count", len(aggregate_ids))
        if int(aggregate_count) != len(ready_ids):
            raise DataValidationError(f"PAL {name} aggregate READY count changed.")

    summaries: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for origin_id in ready_ids:
        origin_dir = OUTPUT_ROOT / "origins" / origin_id
        summary_path = origin_dir / "origin_run_summary.json"
        correctness_path = origin_dir / "correctness_validation.json"
        manifest_path = MANIFEST_ROOT / f"{origin_id}_run_artifacts.json"
        for path in (summary_path, correctness_path, manifest_path):
            if not path.is_file():
                missing.append(path.relative_to(ROOT).as_posix())
        if not summary_path.is_file() or not correctness_path.is_file():
            continue
        summary = _read_json(summary_path)
        correctness = _read_json(correctness_path)
        if summary.get("origin_id") != origin_id or summary.get("status") != "COMPLETE":
            raise DataValidationError(f"PAL PRAXIS run is incomplete for {origin_id}.")
        if (
            summary.get("correctness", {}).get("status") != "passed"
            or correctness.get("status") != "passed"
        ):
            raise DataValidationError(
                f"PAL PRAXIS correctness did not pass for {origin_id}."
            )
        summaries[origin_id] = summary
    if missing:
        raise DataValidationError(
            "PAL analysis requires every READY PRAXIS origin and run manifest; missing: "
            + ", ".join(missing)
        )
    return ready_ids, summaries


def _binary_truth_and_metrics(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    prediction = frame["majority_prediction"].to_numpy(dtype=np.uint8)
    correct = frame["majority_correct"].astype(bool).to_numpy()
    truth = np.where(correct, prediction, 1 - prediction).astype(np.uint8)
    return truth, prediction


def _balanced_accuracy(truth: np.ndarray, prediction: np.ndarray) -> float:
    recalls = [
        float((prediction[truth == label] == label).mean())
        for label in (0, 1)
        if (truth == label).any()
    ]
    if len(recalls) != 2:
        raise DataValidationError(
            "Both target classes are required for balanced accuracy."
        )
    return float(np.mean(recalls))


def build_date_level_instability() -> pd.DataFrame:
    """Reconstruct the prescribed ten-column primary date table."""

    parts: list[pd.DataFrame] = []
    for origin_id in _ready_schedule()["origin_id"].astype(str):
        origin_dir = OUTPUT_ROOT / "origins" / origin_id
        matrices_path = origin_dir / "prediction_matrices.npz"
        if not matrices_path.is_file():
            raise DataValidationError(
                f"Prediction matrices are absent for {origin_id}."
            )
        with np.load(matrices_path, allow_pickle=False) as matrices:
            predictions = matrices["function_test_predictions"].astype(np.uint8)
        if predictions.ndim != 2 or predictions.shape[0] < 1:
            raise DataValidationError(
                f"Invalid function prediction matrix for {origin_id}."
            )
        if not np.isfinite(predictions).all() or not np.isin(predictions, (0, 1)).all():
            raise DataValidationError(
                f"Nonfinite/nonbinary predictions for {origin_id}."
            )
        test = _read_csv(origin_dir / "features_test.csv", parse_dates=["date"])
        test = test.sort_values("date", kind="stable").reset_index(drop=True)
        if predictions.shape[1] != len(test):
            raise DataValidationError(
                f"Prediction/date count mismatch for {origin_id}."
            )
        truth = test["target"].to_numpy(dtype=np.uint8)
        positive = predictions.mean(axis=0)
        u = 4.0 * positive * (1.0 - positive)
        majority = (positive >= 0.5).astype(np.uint8)
        majority_correct = majority == truth
        correct_fraction = (predictions == truth[np.newaxis, :]).mean(axis=0)
        unstable = u > 0.50
        outcomes = np.select(
            (
                ~unstable & majority_correct,
                ~unstable & ~majority_correct,
                unstable & majority_correct,
                unstable & ~majority_correct,
            ),
            (
                "stable_correct",
                "stable_incorrect",
                "unstable_majority_correct",
                "unstable_majority_incorrect",
            ),
            default="invalid",
        )
        part = pd.DataFrame(
            {
                "origin_id": origin_id,
                "test_date": test["date"],
                "U": u,
                "positive_vote_fraction": positive,
                "correct_function_fraction": correct_fraction,
                "majority_prediction": majority,
                "majority_correct": majority_correct,
                "unanimous": np.isin(positive, (0.0, 1.0)),
                "stability_category": np.where(unstable, "unstable", "stable"),
                "outcome_category": outcomes,
            }
        )
        if part["outcome_category"].eq("invalid").any():
            raise AssertionError(
                "An instability row did not receive an outcome category."
            )
        parts.append(part)
    result = pd.concat(parts, ignore_index=True).loc[:, DATE_LEVEL_COLUMNS]
    if result.duplicated(["origin_id", "test_date"]).any():
        raise DataValidationError("Duplicate origin/date in long instability table.")
    _write_csv(result, OUTPUT_ROOT / "date_level_instability_by_origin.csv")
    return result


def _lookup_by_origin(table: pd.DataFrame) -> dict[str, Mapping[str, Any]]:
    if "origin_id" not in table or table["origin_id"].duplicated().any():
        raise DataValidationError("Expected one row per origin.")
    return {str(row["origin_id"]): row.to_dict() for _, row in table.iterrows()}


def build_origin_summaries(
    date_level: pd.DataFrame,
    *,
    bootstrap_block_days: int = 30,
    bootstrap_replicates: int = 2_000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    praxis = _lookup_by_origin(_read_csv(OUTPUT_ROOT / "praxis_summary_by_origin.csv"))
    functions = _lookup_by_origin(
        _read_csv(OUTPUT_ROOT / "functional_multiplicity_by_origin.csv")
    )
    schedule = _ready_schedule().set_index("origin_id")
    rows: list[dict[str, Any]] = []
    interval_parts: list[pd.DataFrame] = []
    bootstrap_metadata: dict[str, Any] = {}
    for origin_id in schedule.index.astype(str):
        points = date_level.loc[date_level["origin_id"].astype(str) == origin_id].copy()
        u = points["U"].to_numpy(dtype=float)
        truth, prediction = _binary_truth_and_metrics(points)
        function_row = functions[origin_id]
        praxis_row = praxis[origin_id]
        preparation = _read_json(
            OUTPUT_ROOT / "origins" / origin_id / "origin_preparation.json"
        )
        row = {
            "origin_id": origin_id,
            "origin_order": int(schedule.loc[origin_id, "origin_order"]),
            "nominal_evaluation_end": schedule.loc[origin_id, "nominal_evaluation_end"],
            "test_start": schedule.loc[origin_id, "test_start"],
            "test_end": schedule.loc[origin_id, "test_end"],
            "test_sample_count": len(points),
            "training_sample_count": int(schedule.loc[origin_id, "training_samples"]),
            "retained_binary_feature_count": int(
                preparation["retained_binary_feature_count"]
            ),
            "mean_u": float(np.mean(u)),
            "median_u": float(np.median(u)),
            "standard_deviation_u": float(np.std(u, ddof=0)),
            "u_25th_percentile": float(np.quantile(u, 0.25)),
            "u_75th_percentile": float(np.quantile(u, 0.75)),
            "interquartile_range_u": float(np.quantile(u, 0.75) - np.quantile(u, 0.25)),
            "proportion_u_above_0_50": float(np.mean(u > 0.50)),
            "proportion_u_above_0_75": float(np.mean(u > 0.75)),
            "unanimous_proportion": float(points["unanimous"].astype(bool).mean()),
            "stable_correct_proportion": float(
                points["outcome_category"].eq("stable_correct").mean()
            ),
            "stable_incorrect_proportion": float(
                points["outcome_category"].eq("stable_incorrect").mean()
            ),
            "unstable_majority_correct_proportion": float(
                points["outcome_category"].eq("unstable_majority_correct").mean()
            ),
            "unstable_majority_incorrect_proportion": float(
                points["outcome_category"].eq("unstable_majority_incorrect").mean()
            ),
            "function_vote_accuracy": float(np.mean(prediction == truth)),
            "function_vote_balanced_accuracy": _balanced_accuracy(truth, prediction),
            "empirical_function_count": int(
                _first(
                    function_row,
                    "empirical_function_count",
                    "empirical_prediction_function_count",
                )
            ),
            "formal_eligible_tree_count": int(
                _first(praxis_row, "formal_eligible_tree_count")
            ),
            "extracted_tree_count": int(_first(praxis_row, "extracted_tree_count")),
            "complete_or_subset": str(
                _first(praxis_row, "complete_or_subset", "status_label")
            ),
            "run_status": str(
                praxis_row.get("run_status", praxis_row.get("status", "COMPLETE"))
            ),
            "functional_deduplication_rate": float(
                _first(
                    function_row, "functional_deduplication_rate", "deduplication_rate"
                )
            ),
        }
        rows.append(row)
        intervals, metadata = moving_block_bootstrap(
            points,
            block_days=bootstrap_block_days,
            replicates=bootstrap_replicates,
            seed=seed,
        )
        rename = {
            "mean_U": "mean_u",
            "proportion_U_gt_0_50": "proportion_u_above_0_50",
        }
        intervals["metric"] = intervals["metric"].replace(rename)
        intervals = intervals.rename(
            columns={"lower_95": "ci_95_lower", "upper_95": "ci_95_upper"}
        )
        intervals.insert(0, "origin_id", origin_id)
        intervals["replicates"] = bootstrap_replicates
        intervals["seed"] = seed
        intervals["resampling_scope"] = "within_origin_only"
        intervals["dates_treated_as_independent"] = False
        interval_parts.append(intervals)
        bootstrap_metadata[origin_id] = metadata

    summary = (
        pd.DataFrame(rows)
        .sort_values("origin_order", kind="stable")
        .reset_index(drop=True)
    )
    saved_summary = summary.drop(columns="origin_order")
    intervals = pd.concat(interval_parts, ignore_index=True)
    _write_csv(saved_summary, OUTPUT_ROOT / "origin_level_summary.csv")
    _write_json(
        {
            "schema_version": 1,
            "status": "COMPLETE_FOR_ALL_READY_ORIGINS",
            "instability_rule": "U = 4 p (1-p); unstable iff U > 0.50",
            "weighting": "equal empirical prediction function",
            "origins": saved_summary.to_dict(orient="records"),
            "causal_interpretation": False,
        },
        OUTPUT_ROOT / "origin_level_summary.json",
    )
    _write_csv(intervals, OUTPUT_ROOT / "origin_bootstrap_intervals.csv")
    _write_json(
        {
            "schema_version": 1,
            "method": "30-calendar-day moving-block bootstrap within each origin",
            "origins": bootstrap_metadata,
        },
        OUTPUT_ROOT / "origin_bootstrap_metadata.json",
    )
    return summary, intervals


def build_overlap_analysis(date_level: pd.DataFrame) -> pd.DataFrame:
    ready_ids = _ready_schedule()["origin_id"].astype(str).tolist()
    csv_rows: list[dict[str, Any]] = []
    json_rows: list[dict[str, Any]] = []
    for origin_a, origin_b in combinations(ready_ids, 2):
        left = date_level.loc[date_level["origin_id"].astype(str) == origin_a]
        right = date_level.loc[date_level["origin_id"].astype(str) == origin_b]
        result = route_overlap_pair(
            left,
            right,
            min_common_dates=100,
            left_origin_id=origin_a,
            right_origin_id=origin_b,
        )
        json_rows.append(dict(result))
        csv_row = dict(result)
        csv_row["stability_category_transitions_json"] = json.dumps(
            csv_row.pop("stability_category_transitions", {}),
            sort_keys=True,
            separators=(",", ":"),
        )
        csv_row["correctness_transitions_json"] = json.dumps(
            csv_row.pop("correctness_transitions", {}),
            sort_keys=True,
            separators=(",", ":"),
        )
        csv_rows.append(csv_row)
    table = pd.DataFrame(csv_rows)
    _write_csv(table, OUTPUT_ROOT / "overlapping_origin_comparison.csv")
    _write_json(
        {
            "schema_version": 1,
            "minimum_common_test_dates": 100,
            "pointwise_domain": "common dates only; nonoverlapping dates never compared pointwise",
            "matched_comparisons": [
                row
                for row in json_rows
                if row["included_in_primary_matched_comparison"]
            ],
            "insufficient_overlap_pairs": [
                row
                for row in json_rows
                if not row["included_in_primary_matched_comparison"]
            ],
        },
        OUTPUT_ROOT / "overlapping_origin_comparison.json",
    )
    return table


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2:
        return None
    xr = pd.Series(x).rank(method="average").to_numpy(dtype=float)
    yr = pd.Series(y).rank(method="average").to_numpy(dtype=float)
    if np.std(xr) == 0.0 or np.std(yr) == 0.0:
        return None
    return float(np.corrcoef(xr, yr)[0, 1])


def build_trend_analysis(
    summary: pd.DataFrame,
    *,
    replicates: int = 2_000,
    seed: int = 42,
) -> pd.DataFrame:
    metrics = [
        "mean_u",
        "proportion_u_above_0_50",
        "empirical_function_count",
        "formal_eligible_tree_count",
        "functional_deduplication_rate",
        "function_vote_balanced_accuracy",
        "training_sample_count",
        "retained_binary_feature_count",
    ]
    ordered = summary.sort_values("origin_order", kind="stable").reset_index(drop=True)
    x = ordered["origin_order"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for metric in metrics:
        y = ordered[metric].to_numpy(dtype=float)
        slope = float(np.polyfit(x, y, 1)[0])
        differences = np.diff(y)
        if len(differences) and np.all(differences > 0):
            monotonicity = "strictly_increasing_every_adjacent_change"
        elif len(differences) and np.all(differences < 0):
            monotonicity = "strictly_decreasing_every_adjacent_change"
        elif len(differences) and np.all(differences == 0):
            monotonicity = "constant"
        else:
            monotonicity = "not_monotonic"
        boot: list[float] = []
        for _ in range(replicates):
            positions = rng.integers(0, len(x), size=len(x))
            xb = x[positions]
            yb = y[positions]
            if np.unique(xb).size >= 2:
                boot.append(float(np.polyfit(xb, yb, 1)[0]))
        lower, upper = (float(value) for value in np.quantile(boot, (0.025, 0.975)))
        rows.append(
            {
                "metric": metric,
                "origin_count": len(ordered),
                "spearman_correlation_with_origin_order": _spearman(x, y),
                "descriptive_linear_slope_per_origin": slope,
                "slope_bootstrap_ci_95_lower": lower,
                "slope_bootstrap_ci_95_upper": upper,
                "bootstrap_replicates": replicates,
                "bootstrap_seed": seed,
                "monotonicity_status": monotonicity,
                "every_adjacent_change_same_direction": monotonicity.startswith(
                    "strictly_"
                ),
                "adjacent_changes_json": json.dumps(
                    differences.tolist(), separators=(",", ":")
                ),
                "interpretation": "descriptive association; not a causal trend",
            }
        )
    table = pd.DataFrame(rows)
    _write_csv(table, OUTPUT_ROOT / "origin_trend_analysis.csv")
    _write_json(
        {
            "schema_version": 1,
            "status": "DESCRIPTIVE_NONCAUSAL",
            "origin_order_definition": "evaluation time ascending",
            "monotonicity_claim_rule": "only when every adjacent change has the same nonzero direction",
            "origin_level_values": ordered[
                ["origin_id", "origin_order", *metrics]
            ].to_dict(orient="records"),
            "analyses": table.to_dict(orient="records"),
        },
        OUTPUT_ROOT / "origin_trend_analysis.json",
    )
    return table


def build_episode_analysis(
    date_level: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ready_ids = _ready_schedule()["origin_id"].astype(str).tolist()
    episode_parts: list[pd.DataFrame] = []
    for origin_id in ready_ids:
        points = date_level.loc[date_level["origin_id"].astype(str) == origin_id]
        context = _read_csv(
            OUTPUT_ROOT / "origins" / origin_id / "features_test.csv",
            parse_dates=["date"],
        ).rename(columns={"date": "test_date"})
        episode_parts.append(detect_unstable_episodes(points, context))
    episodes = (
        pd.concat(episode_parts, ignore_index=True) if episode_parts else pd.DataFrame()
    )
    _write_csv(episodes, OUTPUT_ROOT / "unstable_episodes_by_origin.csv")

    comparisons: list[pd.DataFrame] = []
    for origin_a, origin_b in combinations(ready_ids, 2):
        left = date_level.loc[date_level["origin_id"].astype(str) == origin_a]
        right = date_level.loc[date_level["origin_id"].astype(str) == origin_b]
        if set(pd.to_datetime(left["test_date"])) & set(
            pd.to_datetime(right["test_date"])
        ):
            comparisons.append(
                compare_overlapping_episodes(
                    left, right, left_origin_id=origin_a, right_origin_id=origin_b
                )
            )
    overlap = (
        pd.concat(comparisons, ignore_index=True) if comparisons else pd.DataFrame()
    )
    _write_csv(overlap, OUTPUT_ROOT / "overlapping_episode_comparison.csv")
    return episodes, overlap


def _read_indexed_training_frame(path: Path) -> pd.DataFrame:
    frame = _read_csv(path, parse_dates=["date"], float_precision="round_trip")
    frame = frame.set_index("date")
    frame.index = pd.DatetimeIndex(frame.index, name="date")
    if frame.empty or frame.index.hasnans or frame.index.has_duplicates:
        raise DataValidationError(f"Invalid continuous training frame: {path}")
    return frame.sort_index(kind="stable")


def build_threshold_and_feature_analysis(
    document: Mapping[str, Any],
) -> dict[str, Any]:
    """Write PAL Stage 13 artifacts with accepted pure comparison kernels."""

    origin_order = _ready_schedule()["origin_id"].astype(str).tolist()
    if len(origin_order) < 2:
        raise DataValidationError(
            "At least two READY PAL origins are required for adjacent comparisons."
        )
    normalization = document["analysis"]["adjacent_threshold_normalized_change"]
    if (
        int(normalization["standard_deviation_ddof"]) != 0
        or normalization["zero_difference_and_zero_sd"] != 0
        or normalization["nonzero_difference_and_zero_sd"] is not None
    ):
        raise DataValidationError(
            "PAL threshold normalization differs from the accepted population-SD rule."
        )

    manifests: dict[str, dict[str, Any]] = {}
    training: dict[str, pd.DataFrame] = {}
    feature_tables: dict[str, pd.DataFrame] = {}
    family_tables: dict[str, pd.DataFrame] = {}
    missing: list[str] = []
    for origin_id in origin_order:
        origin_dir = OUTPUT_ROOT / "origins" / origin_id
        paths = {
            "manifest": origin_dir / "binarization_manifest.json",
            "train": origin_dir / "features_train.csv",
            "feature": origin_dir / "feature_use_function_weighted.csv",
            "family": origin_dir / "feature_family_summary.csv",
        }
        absent = [path for path in paths.values() if not path.is_file()]
        if absent:
            missing.extend(path.relative_to(ROOT).as_posix() for path in absent)
            continue
        manifests[origin_id] = _read_json(paths["manifest"])
        training[origin_id] = _read_indexed_training_frame(paths["train"])
        feature_tables[origin_id] = _read_csv(
            paths["feature"], float_precision="round_trip"
        )
        family_tables[origin_id] = _read_csv(
            paths["family"], float_precision="round_trip"
        )
    if missing:
        raise DataValidationError(
            "PAL threshold/feature analysis requires every READY origin artifact; "
            "missing: " + ", ".join(missing)
        )

    threshold_table, flip_table, threshold_summary = (
        compare_adjacent_threshold_sequence(origin_order, manifests, training)
    )
    feature_long = aggregate_feature_use_by_origin(feature_tables, origin_order)
    family_long = aggregate_feature_family_use_by_origin(family_tables, origin_order)
    feature_comparison = feature_use_comparison_table(
        feature_long, family_long, origin_order
    )
    paths = {
        "adjacent_origin_threshold_comparison": (
            OUTPUT_ROOT / "adjacent_origin_threshold_comparison.csv"
        ),
        "adjacent_origin_binary_flips": (
            OUTPUT_ROOT / "adjacent_origin_binary_flips.csv"
        ),
        "threshold_evolution_summary": (
            OUTPUT_ROOT / "threshold_evolution_summary.json"
        ),
        "feature_use_by_origin": OUTPUT_ROOT / "feature_use_by_origin.csv",
        "feature_family_use_by_origin": (
            OUTPUT_ROOT / "feature_family_use_by_origin.csv"
        ),
        "feature_use_comparison": OUTPUT_ROOT / "feature_use_comparison.csv",
    }
    _write_csv(threshold_table, paths["adjacent_origin_threshold_comparison"])
    _write_csv(flip_table, paths["adjacent_origin_binary_flips"])
    _write_json(threshold_summary, paths["threshold_evolution_summary"])
    _write_csv(feature_long, paths["feature_use_by_origin"])
    _write_csv(family_long, paths["feature_family_use_by_origin"])
    _write_csv(feature_comparison, paths["feature_use_comparison"])
    return {
        "status": "COMPLETE",
        "origin_order": origin_order,
        "adjacent_pair_count": len(origin_order) - 1,
        "threshold_comparison_row_count": len(threshold_table),
        "binary_flip_feature_row_count": len(flip_table),
        "feature_use_row_count": len(feature_long),
        "feature_family_use_row_count": len(family_long),
        "feature_use_comparison_row_count": len(feature_comparison),
        "artifacts": {
            name: path.relative_to(ROOT).as_posix() for name, path in paths.items()
        },
        "representative_frequency_scope_caveat": (
            "Representative frequencies describe deterministic representatives of "
            "empirical prediction functions, not every tree or every member, and "
            "are not causal importance."
        ),
    }


def _config_document(
    document: Mapping[str, Any] | None,
) -> Mapping[str, Any]:
    return (
        load_rolling_origin_config(DEFAULT_CONFIG)[0] if document is None else document
    )


def symmetric_count_factor(left: Any, right: Any) -> float:
    """Return max/min for two strictly positive counts."""

    first, second = int(left), int(right)
    if first < 1 or second < 1:
        raise DataValidationError("Symmetric count factors require positive counts.")
    return float(max(first, second) / min(first, second))


def pal_extraction_convergence_trigger_details(
    current: Mapping[str, Any],
    adjacent_rows: Sequence[Mapping[str, Any]],
    document: Mapping[str, Any] | None = None,
    *,
    limit_may_materially_affect_interpretation: bool = False,
) -> dict[str, Any]:
    """Apply the PAL trigger with symmetric adjacent function-count factors."""

    resolved = _config_document(document)
    config = resolved["analysis"]["convergence_audit"]
    if config["function_count_factor_definition"] != (
        "symmetric_maximum_divided_by_minimum"
    ):
        raise DataValidationError(
            "PAL convergence requires symmetric maximum/minimum function factors."
        )
    if not adjacent_rows:
        raise DataValidationError(
            "A PAL convergence trigger requires at least one adjacent origin."
        )
    eligible = int(current["formal_eligible_tree_count"])
    functions = int(current["empirical_function_count"])
    mean_u = float(current.get("mean_U", current.get("mean_u")))
    if functions < 1 or not np.isfinite(mean_u):
        raise DataValidationError(
            "PAL convergence inputs require positive function counts and finite mean U."
        )
    function_factors = [
        symmetric_count_factor(functions, row["empirical_function_count"])
        for row in adjacent_rows
    ]
    mean_u_differences = [
        abs(mean_u - float(row.get("mean_U", row.get("mean_u"))))
        for row in adjacent_rows
    ]
    function_cutoff = float(config["function_count_factor_strictly_greater_than"])
    mean_u_cutoff = float(config["mean_u_difference_strictly_greater_than"])
    eligible_cutoff = int(config["formal_eligible_count_strictly_greater_than"])
    count_trigger = eligible > eligible_cutoff
    function_trigger = any(value > function_cutoff for value in function_factors)
    mean_u_trigger = any(value > mean_u_cutoff for value in mean_u_differences)
    limit_flag = bool(
        limit_may_materially_affect_interpretation
        or current.get("extraction_limit_materially_affects_interpretation", False)
    )
    return {
        "formal_eligible_count_cutoff": eligible_cutoff,
        "formal_eligible_count_exceeds_cutoff": count_trigger,
        "formal_eligible_count_exceeds_10000": bool(
            eligible_cutoff == 10_000 and count_trigger
        ),
        "empirical_function_count_factor_definition": (
            "symmetric_maximum_divided_by_minimum"
        ),
        "empirical_function_count_factor_cutoff": function_cutoff,
        "empirical_function_count_differs_from_adjacent_by_more_than_factor": (
            function_trigger
        ),
        "empirical_function_count_more_than_three_times_adjacent": bool(
            function_cutoff == 3.0 and function_trigger
        ),
        "mean_u_difference_cutoff": mean_u_cutoff,
        "mean_U_differs_from_adjacent_by_more_than_cutoff": mean_u_trigger,
        "mean_U_differs_from_adjacent_by_more_than_0_08": bool(
            mean_u_cutoff == 0.08 and mean_u_trigger
        ),
        "extracted_limit_may_materially_affect_interpretation": limit_flag,
        "adjacent_empirical_function_symmetric_factors": function_factors,
        "adjacent_absolute_mean_U_differences": mean_u_differences,
        "triggered": bool(
            count_trigger and (function_trigger or mean_u_trigger or limit_flag)
        ),
    }


def should_run_pal_extraction_convergence(
    current: Mapping[str, Any],
    adjacent_rows: Sequence[Mapping[str, Any]],
    document: Mapping[str, Any] | None = None,
    *,
    limit_may_materially_affect_interpretation: bool = False,
) -> TriggerDecision:
    return TriggerDecision(
        pal_extraction_convergence_trigger_details(
            current,
            adjacent_rows,
            document,
            limit_may_materially_affect_interpretation=(
                limit_may_materially_affect_interpretation
            ),
        )
    )


def _preliminary_material_flags(
    summary: pd.DataFrame, document: Mapping[str, Any]
) -> dict[str, Any]:
    if summary.empty:
        raise DataValidationError("Material-flag sensitivity requires PAL origins.")
    required = {
        "mean_u",
        "proportion_u_above_0_50",
        "empirical_function_count",
    }
    missing = required.difference(summary.columns)
    if missing:
        raise DataValidationError(
            f"Material-flag sensitivity lacks columns: {sorted(missing)}"
        )
    cutoffs = document["analysis"]["decision_rubric"]["material_descriptive_flags"]
    mean_values = pd.to_numeric(summary["mean_u"], errors="raise").to_numpy(dtype=float)
    unstable_values = pd.to_numeric(
        summary["proportion_u_above_0_50"], errors="raise"
    ).to_numpy(dtype=float)
    function_values = pd.to_numeric(
        summary["empirical_function_count"], errors="raise"
    ).to_numpy(dtype=float)
    if (
        not np.isfinite(mean_values).all()
        or not np.isfinite(unstable_values).all()
        or not np.isfinite(function_values).all()
        or np.any(function_values <= 0)
    ):
        raise DataValidationError("Material-flag sensitivity inputs are invalid.")
    mean_range = float(mean_values.max() - mean_values.min())
    unstable_range = float(unstable_values.max() - unstable_values.min())
    function_ratio = float(function_values.max() / function_values.min())
    flags = {
        "mean_u_range": mean_range
        > float(cutoffs["mean_u_range_strictly_greater_than"]),
        "unstable_proportion_range": unstable_range
        > float(cutoffs["unstable_proportion_range_strictly_greater_than"]),
        "empirical_function_count_ratio": function_ratio
        > float(
            cutoffs[
                "empirical_function_count_maximum_to_minimum_ratio_strictly_greater_than"
            ]
        ),
    }
    return {
        "origin_count": len(summary),
        "metrics": {
            "mean_u_range": mean_range,
            "unstable_proportion_range": unstable_range,
            "empirical_function_count_maximum_to_minimum_ratio": function_ratio,
        },
        "flags": flags,
    }


def classification_sensitivity_to_subset_origins(
    summary: pd.DataFrame,
    document: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate the config-frozen interpretation-limit dependency rule."""

    resolved = _config_document(document)
    config = resolved["analysis"]["convergence_audit"]
    expected_rule = (
        "true_only_if_excluding_a_subset_origin_toggles_any_preliminary_material_flag"
    )
    if config["interpretation_limit_rule"] != expected_rule:
        raise DataValidationError("PAL interpretation-limit sensitivity rule changed.")
    expected_flags = [
        "mean_u_range",
        "unstable_proportion_range",
        "empirical_function_count_ratio",
    ]
    if list(config["interpretation_limit_preliminary_flags"]) != expected_flags:
        raise DataValidationError(
            "PAL interpretation-limit preliminary flag set or order changed."
        )
    ordered = summary.sort_values("origin_order", kind="stable").reset_index(drop=True)
    full = _preliminary_material_flags(ordered, resolved)
    limit = int(config["formal_eligible_count_strictly_greater_than"])
    rows: list[dict[str, Any]] = []
    limit_flags = {str(origin_id): False for origin_id in ordered["origin_id"]}
    for index, row in ordered.iterrows():
        status = str(row["complete_or_subset"]).strip().lower()
        eligible = int(row["formal_eligible_tree_count"])
        expected_subset = eligible > limit
        if (
            status not in {"complete", "subset"}
            or (status == "subset") != expected_subset
        ):
            raise DataValidationError(
                f"PAL extraction status/count disagree for {row['origin_id']}."
            )
        if not expected_subset:
            continue
        reduced = ordered.drop(index=index).reset_index(drop=True)
        without = _preliminary_material_flags(reduced, resolved)
        toggled = [
            name
            for name in expected_flags
            if bool(full["flags"][name]) != bool(without["flags"][name])
        ]
        material = bool(toggled)
        origin_id = str(row["origin_id"])
        limit_flags[origin_id] = material
        rows.append(
            {
                "origin_id": origin_id,
                "formal_eligible_tree_count": eligible,
                "full_preliminary_flags": full["flags"],
                "without_origin_preliminary_flags": without["flags"],
                "without_origin_metrics": without["metrics"],
                "toggled_preliminary_flags": toggled,
                "extraction_limit_materially_affects_interpretation": material,
            }
        )
    return {
        "schema_version": 1,
        "status": "COMPLETE",
        "rule": expected_rule,
        "scope": config["interpretation_limit_scope"],
        "preliminary_flag_names": expected_flags,
        "full_origin_set": full,
        "subset_origin_sensitivity": rows,
        "limit_flags_by_origin": limit_flags,
        "any_subset_origin_materially_affects_interpretation": any(
            limit_flags.values()
        ),
    }


def origin_adequacy_details(
    row: Mapping[str, Any],
    document: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve complete-or-adequately-converged status with provenance."""

    resolved = _config_document(document)
    config = resolved["analysis"]["convergence_audit"]
    if config["subset_adequacy_rule"] != "all_seven_accepted_metrics_pass":
        raise DataValidationError("PAL subset adequacy rule changed.")
    failed = (
        bool(row.get("failed", False))
        or str(row.get("run_status", "COMPLETE")).upper() != "COMPLETE"
    )
    if str(row.get("correctness_status", "passed")).lower() != "passed":
        failed = True
    status = str(row.get("complete_or_subset", "")).strip().lower()
    if not status and "complete" in row:
        status = "complete" if bool(row["complete"]) else "subset"
    complete = bool(status == "complete" and not failed)
    if complete:
        if not bool(config["complete_formal_eligible_sets_adequately_converged"]):
            raise DataValidationError(
                "PAL config no longer accepts complete formal sets as adequate."
            )
        return {
            "complete_formal_eligible_set": True,
            "seven_metric_convergence_passed": None,
            "adequately_converged": True,
            "adequacy_basis": "complete_formal_eligible_set",
            "failed": False,
        }

    claimed_adequate = row.get("adequately_converged") is True
    passed = row.get("seven_metric_convergence_passed")
    provenance = row.get("convergence_rule")
    comparison = row.get("seven_metric_convergence_comparison")
    evaluated: dict[str, Any] | None = None
    if isinstance(comparison, Mapping):
        evaluated = evaluate_seven_metric_convergence(comparison)
        passed = bool(evaluated["passed"])
        provenance = "accepted_seven_metric_rule"
    if claimed_adequate and (
        passed is not True or provenance != "accepted_seven_metric_rule"
    ):
        raise DataValidationError(
            "A PAL subset cannot claim adequate convergence without accepted "
            "seven-metric pass provenance."
        )
    adequate = bool(
        not failed
        and passed is True
        and provenance == "accepted_seven_metric_rule"
        and (claimed_adequate or evaluated is not None)
    )
    return {
        "complete_formal_eligible_set": False,
        "seven_metric_convergence_passed": None if passed is None else bool(passed),
        "adequately_converged": adequate,
        "adequacy_basis": (
            "accepted_seven_metric_rule"
            if adequate
            else "subset_without_proven_accepted_seven_metric_pass"
        ),
        "failed": failed,
        "evaluated_seven_metric_rule": evaluated,
    }


def pal_focused_audit_trigger_details(
    earlier: Mapping[str, Any],
    later: Mapping[str, Any],
    document: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply the config-frozen PAL focused-audit trigger exactly."""

    resolved = _config_document(document)
    config = resolved["analysis"]["focused_audit"]
    if config["eligibility_rule"] != "both_complete_or_adequately_converged":
        raise DataValidationError("PAL focused-audit eligibility rule changed.")
    earlier_n = int(earlier["training_sample_count"])
    later_n = int(later["training_sample_count"])
    if earlier_n < 1:
        raise DataValidationError("Earlier PAL training count must be positive.")
    added = later_n - earlier_n
    added_fraction = added / earlier_n
    training_cutoff = float(
        config["later_training_addition_fraction_strictly_less_than"]
    )
    small_addition = added >= 0 and added_fraction < training_cutoff
    mean_u_change = abs(
        float(later.get("mean_U", later.get("mean_u")))
        - float(earlier.get("mean_U", earlier.get("mean_u")))
    )
    function_factor = symmetric_count_factor(
        earlier["empirical_function_count"], later["empirical_function_count"]
    )
    eligible_factor = symmetric_count_factor(
        earlier["formal_eligible_tree_count"],
        later["formal_eligible_tree_count"],
    )
    mean_cutoff = float(config["mean_u_difference_strictly_greater_than"])
    function_cutoff = float(
        config["empirical_function_count_symmetric_factor_strictly_greater_than"]
    )
    eligible_cutoff = float(
        config["formal_eligible_count_symmetric_factor_strictly_greater_than"]
    )
    change_trigger = bool(
        mean_u_change > mean_cutoff
        or function_factor > function_cutoff
        or eligible_factor > eligible_cutoff
    )
    earlier_adequacy = origin_adequacy_details(earlier, resolved)
    later_adequacy = origin_adequacy_details(later, resolved)
    both_eligible = bool(
        earlier_adequacy["adequately_converged"]
        and later_adequacy["adequately_converged"]
    )
    return {
        "added_training_samples": added,
        "added_training_fraction_of_earlier": added_fraction,
        "later_training_addition_fraction_cutoff": training_cutoff,
        "later_adds_fewer_than_10_percent": bool(
            training_cutoff == 0.10 and small_addition
        ),
        "later_adds_fewer_than_configured_fraction": small_addition,
        "absolute_mean_U_change": mean_u_change,
        "mean_u_difference_cutoff": mean_cutoff,
        "empirical_function_count_factor": function_factor,
        "empirical_function_count_factor_definition": (
            "symmetric_maximum_divided_by_minimum"
        ),
        "empirical_function_count_factor_cutoff": function_cutoff,
        "formal_eligible_tree_count_factor": eligible_factor,
        "formal_eligible_tree_count_factor_definition": (
            "symmetric_maximum_divided_by_minimum"
        ),
        "formal_eligible_tree_count_factor_cutoff": eligible_cutoff,
        "change_trigger": change_trigger,
        "earlier_origin_adequacy": earlier_adequacy,
        "later_origin_adequacy": later_adequacy,
        "both_origins_complete_or_adequately_converged": both_eligible,
        "both_runs_complete_formal_sets": bool(
            earlier_adequacy["complete_formal_eligible_set"]
            and later_adequacy["complete_formal_eligible_set"]
        ),
        "pending_adequate_convergence": bool(
            small_addition and change_trigger and not both_eligible
        ),
        "triggered": bool(small_addition and change_trigger and both_eligible),
    }


def should_run_pal_focused_audit(
    earlier: Mapping[str, Any],
    later: Mapping[str, Any],
    document: Mapping[str, Any] | None = None,
) -> TriggerDecision:
    return TriggerDecision(pal_focused_audit_trigger_details(earlier, later, document))


def build_trigger_decisions(
    summary: pd.DataFrame,
    document: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    resolved = _config_document(document)
    ordered = summary.sort_values("origin_order", kind="stable").reset_index(drop=True)
    sensitivity = classification_sensitivity_to_subset_origins(ordered, resolved)
    _write_json(
        sensitivity,
        OUTPUT_ROOT / "convergence" / "classification_sensitivity.json",
    )
    convergence_rows: list[dict[str, Any]] = []
    for index, row in ordered.iterrows():
        adjacent = []
        if index > 0:
            adjacent.append(ordered.iloc[index - 1].to_dict())
        if index + 1 < len(ordered):
            adjacent.append(ordered.iloc[index + 1].to_dict())
        current = {
            **row.to_dict(),
            "mean_U": row["mean_u"],
            "extraction_limit_materially_affects_interpretation": bool(
                sensitivity["limit_flags_by_origin"][str(row["origin_id"])]
            ),
        }
        neighbors = [{**item, "mean_U": item["mean_u"]} for item in adjacent]
        decision = dict(
            should_run_pal_extraction_convergence(current, neighbors, resolved)
        )
        convergence_rows.append(
            {
                "origin_id": row["origin_id"],
                "adjacent_origin_ids": [item["origin_id"] for item in adjacent],
                **decision,
                "convergence_audit_executed": False,
            }
        )
    convergence = {
        "schema_version": 1,
        "status": "PRELIMINARY_TRIGGER_DECISIONS_ONLY",
        "trigger_rule": (
            "formal eligible count above the configured limit AND (symmetric "
            "maximum/minimum empirical-function factor above cutoff OR absolute "
            "mean-U difference above cutoff OR classification-sensitivity "
            "interpretation-limit flag)"
        ),
        "trigger_config": dict(resolved["analysis"]["convergence_audit"]),
        "accepted_seven_metric_rule": dict(SEVEN_METRIC_CONVERGENCE_RULE),
        "seven_metric_rule_applies_only_if_triggered": True,
        "classification_sensitivity_artifact": (
            OUTPUT_ROOT / "convergence" / "classification_sensitivity.json"
        )
        .relative_to(ROOT)
        .as_posix(),
        "origins": convergence_rows,
        "triggered_origin_ids": [
            row["origin_id"] for row in convergence_rows if row["triggered"]
        ],
        "triggered_audits_executed_by_this_stage": False,
    }
    _write_json(convergence, OUTPUT_ROOT / "convergence" / "trigger_decisions.json")

    focused_rows: list[dict[str, Any]] = []
    for earlier_index, later_index in pairwise(range(len(ordered))):
        earlier = {
            **ordered.iloc[earlier_index].to_dict(),
            "mean_U": ordered.iloc[earlier_index]["mean_u"],
        }
        later = {
            **ordered.iloc[later_index].to_dict(),
            "mean_U": ordered.iloc[later_index]["mean_u"],
        }
        decision = dict(should_run_pal_focused_audit(earlier, later, resolved))
        focused_rows.append(
            {
                "earlier_origin_id": earlier["origin_id"],
                "later_origin_id": later["origin_id"],
                **decision,
                "focused_audit_executed": False,
            }
        )
    focused = {
        "schema_version": 1,
        "status": "PRELIMINARY_TRIGGER_DECISIONS_ONLY",
        "trigger_rule": (
            "later adds less than the configured training fraction AND a prescribed "
            "mean-U or symmetric count-factor change occurs AND both origins are "
            "complete formal sets or have accepted seven-metric convergence passes"
        ),
        "trigger_config": dict(resolved["analysis"]["focused_audit"]),
        "adjacent_pairs": focused_rows,
        "triggered_pairs": [
            [row["earlier_origin_id"], row["later_origin_id"]]
            for row in focused_rows
            if row["triggered"]
        ],
        "pending_convergence_pairs": [
            [row["earlier_origin_id"], row["later_origin_id"]]
            for row in focused_rows
            if row["pending_adequate_convergence"]
        ],
        "triggered_audits_executed_by_this_stage": False,
    }
    _write_json(focused, OUTPUT_ROOT / "focused_audit" / "trigger_decisions.json")
    return convergence, focused


def _analysis_hashes(paths: Sequence[Path]) -> None:
    records = [
        {
            "path": path.relative_to(ROOT).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
        for path in sorted(set(paths))
        if path.is_file()
    ]
    _write_json(
        {
            "schema_version": 1,
            "hash_algorithm": "SHA-256",
            "artifacts": records,
            "artifact_count": len(records),
            "intentional_omission": "analysis_hashes.json cannot hash itself",
        },
        MANIFEST_ROOT / "analysis_hashes.json",
    )


def finalize_core_analysis(config_path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    document, _ = load_rolling_origin_config(config_path)
    ready_ids, _ = _require_all_ready_praxis_complete(document)
    analysis = document["analysis"]
    bootstrap = analysis["moving_block_bootstrap"]
    date_level = build_date_level_instability()
    summary, intervals = build_origin_summaries(
        date_level,
        bootstrap_block_days=int(bootstrap["block_length_calendar_days"]),
        bootstrap_replicates=int(bootstrap["replicates"]),
        seed=int(document["pilot"]["random_seed"]),
    )
    overlap = build_overlap_analysis(date_level)
    trend_cfg = analysis["origin_trend_bootstrap"]
    trends = build_trend_analysis(
        summary,
        replicates=int(trend_cfg["replicates"]),
        seed=int(document["pilot"]["random_seed"]),
    )
    episodes, episode_overlap = build_episode_analysis(date_level)
    threshold_and_feature = build_threshold_and_feature_analysis(document)
    convergence, focused = build_trigger_decisions(summary, document)
    paths = [
        OUTPUT_ROOT / name
        for name in (
            "date_level_instability_by_origin.csv",
            "origin_level_summary.csv",
            "origin_level_summary.json",
            "origin_bootstrap_intervals.csv",
            "origin_bootstrap_metadata.json",
            "overlapping_origin_comparison.csv",
            "overlapping_origin_comparison.json",
            "origin_trend_analysis.csv",
            "origin_trend_analysis.json",
            "unstable_episodes_by_origin.csv",
            "overlapping_episode_comparison.csv",
            "adjacent_origin_threshold_comparison.csv",
            "adjacent_origin_binary_flips.csv",
            "threshold_evolution_summary.json",
            "feature_use_by_origin.csv",
            "feature_family_use_by_origin.csv",
            "feature_use_comparison.csv",
            "convergence/classification_sensitivity.json",
            "convergence/trigger_decisions.json",
            "focused_audit/trigger_decisions.json",
        )
    ]
    _analysis_hashes(paths)
    payload = {
        "status": "PRELIMINARY_ANALYSIS_COMPLETE_TRIGGERS_NOT_EXECUTED",
        "ready_origin_ids": ready_ids,
        "ready_origin_count": len(summary),
        "date_level_row_count": len(date_level),
        "overlap_pair_count": len(overlap),
        "trend_metric_count": len(trends),
        "unstable_episode_count": len(episodes),
        "overlapping_episode_comparison_row_count": len(episode_overlap),
        "threshold_and_feature_analysis": threshold_and_feature,
        "convergence_triggered_origin_ids": convergence["triggered_origin_ids"],
        "focused_audit_triggered_pairs": focused["triggered_pairs"],
        "focused_audit_pending_convergence_pairs": focused["pending_convergence_pairs"],
        "triggered_audits_executed": False,
    }
    _write_json(payload, OUTPUT_ROOT / "core_analysis_summary.json")
    return payload


run_analysis = finalize_core_analysis


__all__ = [
    "build_date_level_instability",
    "build_episode_analysis",
    "build_origin_summaries",
    "build_overlap_analysis",
    "build_threshold_and_feature_analysis",
    "build_trend_analysis",
    "build_trigger_decisions",
    "calendar_moving_blocks",
    "classification_sensitivity_to_subset_origins",
    "finalize_core_analysis",
    "origin_adequacy_details",
    "pal_extraction_convergence_trigger_details",
    "pal_focused_audit_trigger_details",
    "run_analysis",
    "should_run_pal_extraction_convergence",
    "should_run_pal_focused_audit",
    "symmetric_count_factor",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()
    print(json.dumps(finalize_core_analysis(args.config), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
