"""Aggregate and report the MHD 24 m rolling-origin pilot.

All reads of earlier studies are prohibited here.  The finalizer consumes only
the rolling-origin preparation and PRAXIS artifacts, and writes only beneath
the dedicated rolling-origin output/manifest namespaces.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
from itertools import combinations, pairwise
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ...errors import DataValidationError
from .post_analysis import (
    SEVEN_METRIC_CONVERGENCE_RULE,
    compare_overlapping_episodes,
    detect_unstable_episodes,
    moving_block_bootstrap,
    route_overlap_pair,
    should_run_extraction_convergence,
    should_run_focused_audit,
)
from .preparation import (
    DEFAULT_CONFIG,
    MANIFEST_ROOT,
    OUTPUT_ROOT,
    ROOT,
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


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if pd.isna(value):
        return None
    raise TypeError(f"Cannot serialize {type(value).__name__}.")


def _write_json(payload: Any, path: Path) -> None:
    resolved = path.resolve()
    if not (resolved == OUTPUT_ROOT or OUTPUT_ROOT in resolved.parents or resolved == MANIFEST_ROOT or MANIFEST_ROOT in resolved.parents):
        raise DataValidationError(f"Refusing finalizer write outside rolling namespace: {resolved}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    resolved = path.resolve()
    if not (resolved == OUTPUT_ROOT or OUTPUT_ROOT in resolved.parents):
        raise DataValidationError(f"Refusing finalizer write outside rolling output: {resolved}")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, date_format="%Y-%m-%d")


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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _first(record: Mapping[str, Any], *names: str) -> Any:
    for name in names:
        if name in record:
            return record[name]
    raise DataValidationError(f"Record lacks required aliases {names}: {sorted(record)}")


def _ready_schedule() -> pd.DataFrame:
    schedule = _read_csv(OUTPUT_ROOT / "origin_schedule.csv")
    status = schedule["readiness_status"].astype(str).str.upper()
    ready = schedule.loc[status.eq("READY")].copy()
    if len(ready) < 1 or not ready["origin_id"].is_unique:
        raise DataValidationError("The rolling schedule has no unique READY origins.")
    return ready.sort_values("origin_order", kind="stable").reset_index(drop=True)


def _binary_truth_and_metrics(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    prediction = frame["majority_prediction"].to_numpy(dtype=np.uint8)
    correct = frame["majority_correct"].astype(bool).to_numpy()
    truth = np.where(correct, prediction, 1 - prediction).astype(np.uint8)
    return truth, prediction


def _balanced_accuracy(truth: np.ndarray, prediction: np.ndarray) -> float:
    recalls = [float((prediction[truth == label] == label).mean()) for label in (0, 1) if (truth == label).any()]
    if len(recalls) != 2:
        raise DataValidationError("Both target classes are required for balanced accuracy.")
    return float(np.mean(recalls))


def build_date_level_instability() -> pd.DataFrame:
    """Reconstruct the prescribed ten-column primary date table."""

    parts: list[pd.DataFrame] = []
    for origin_id in _ready_schedule()["origin_id"].astype(str):
        origin_dir = OUTPUT_ROOT / "origins" / origin_id
        matrices_path = origin_dir / "prediction_matrices.npz"
        if not matrices_path.is_file():
            raise DataValidationError(f"Prediction matrices are absent for {origin_id}.")
        with np.load(matrices_path, allow_pickle=False) as matrices:
            predictions = matrices["function_test_predictions"].astype(np.uint8)
        if predictions.ndim != 2 or predictions.shape[0] < 1:
            raise DataValidationError(f"Invalid function prediction matrix for {origin_id}.")
        if not np.isfinite(predictions).all() or not np.isin(predictions, (0, 1)).all():
            raise DataValidationError(f"Nonfinite/nonbinary predictions for {origin_id}.")
        test = _read_csv(origin_dir / "features_test.csv", parse_dates=["date"])
        test = test.sort_values("date", kind="stable").reset_index(drop=True)
        if predictions.shape[1] != len(test):
            raise DataValidationError(f"Prediction/date count mismatch for {origin_id}.")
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
            raise AssertionError("An instability row did not receive an outcome category.")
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
    functions = _lookup_by_origin(_read_csv(OUTPUT_ROOT / "functional_multiplicity_by_origin.csv"))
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
        preparation = _read_json(OUTPUT_ROOT / "origins" / origin_id / "origin_preparation.json")
        row = {
            "origin_id": origin_id,
            "origin_order": int(schedule.loc[origin_id, "origin_order"]),
            "nominal_evaluation_end": schedule.loc[origin_id, "nominal_evaluation_end"],
            "test_start": schedule.loc[origin_id, "test_start"],
            "test_end": schedule.loc[origin_id, "test_end"],
            "test_sample_count": len(points),
            "training_sample_count": int(schedule.loc[origin_id, "training_samples"]),
            "retained_binary_feature_count": int(preparation["retained_binary_feature_count"]),
            "mean_u": float(np.mean(u)),
            "median_u": float(np.median(u)),
            "standard_deviation_u": float(np.std(u, ddof=0)),
            "u_25th_percentile": float(np.quantile(u, 0.25)),
            "u_75th_percentile": float(np.quantile(u, 0.75)),
            "proportion_u_above_0_50": float(np.mean(u > 0.50)),
            "proportion_u_above_0_75": float(np.mean(u > 0.75)),
            "unanimous_proportion": float(points["unanimous"].astype(bool).mean()),
            "stable_correct_proportion": float(points["outcome_category"].eq("stable_correct").mean()),
            "stable_incorrect_proportion": float(points["outcome_category"].eq("stable_incorrect").mean()),
            "unstable_majority_correct_proportion": float(points["outcome_category"].eq("unstable_majority_correct").mean()),
            "unstable_majority_incorrect_proportion": float(points["outcome_category"].eq("unstable_majority_incorrect").mean()),
            "function_vote_accuracy": float(np.mean(prediction == truth)),
            "function_vote_balanced_accuracy": _balanced_accuracy(truth, prediction),
            "empirical_function_count": int(_first(function_row, "empirical_function_count", "empirical_prediction_function_count")),
            "formal_eligible_tree_count": int(_first(praxis_row, "formal_eligible_tree_count")),
            "extracted_tree_count": int(_first(praxis_row, "extracted_tree_count")),
            "complete_or_subset": str(_first(praxis_row, "complete_or_subset", "status_label")),
            "run_status": str(praxis_row.get("run_status", praxis_row.get("status", "COMPLETE"))),
            "functional_deduplication_rate": float(_first(function_row, "functional_deduplication_rate", "deduplication_rate")),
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
        intervals = intervals.rename(columns={"lower_95": "ci_95_lower", "upper_95": "ci_95_upper"})
        intervals.insert(0, "origin_id", origin_id)
        intervals["replicates"] = bootstrap_replicates
        intervals["seed"] = seed
        intervals["resampling_scope"] = "within_origin_only"
        intervals["dates_treated_as_independent"] = False
        interval_parts.append(intervals)
        bootstrap_metadata[origin_id] = metadata

    summary = pd.DataFrame(rows).sort_values("origin_order", kind="stable").reset_index(drop=True)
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
            csv_row.pop("stability_category_transitions", {}), sort_keys=True, separators=(",", ":")
        )
        csv_row["correctness_transitions_json"] = json.dumps(
            csv_row.pop("correctness_transitions", {}), sort_keys=True, separators=(",", ":")
        )
        csv_rows.append(csv_row)
    table = pd.DataFrame(csv_rows)
    _write_csv(table, OUTPUT_ROOT / "overlapping_origin_comparison.csv")
    _write_json(
        {
            "schema_version": 1,
            "minimum_common_test_dates": 100,
            "pointwise_domain": "common dates only; nonoverlapping dates never compared pointwise",
            "matched_comparisons": [row for row in json_rows if row["included_in_primary_matched_comparison"]],
            "insufficient_overlap_pairs": [row for row in json_rows if not row["included_in_primary_matched_comparison"]],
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
                "every_adjacent_change_same_direction": monotonicity.startswith("strictly_"),
                "adjacent_changes_json": json.dumps(differences.tolist(), separators=(",", ":")),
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
            "origin_level_values": ordered[["origin_id", "origin_order", *metrics]].to_dict(orient="records"),
            "analyses": table.to_dict(orient="records"),
        },
        OUTPUT_ROOT / "origin_trend_analysis.json",
    )
    return table


def build_episode_analysis(date_level: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ready_ids = _ready_schedule()["origin_id"].astype(str).tolist()
    episode_parts: list[pd.DataFrame] = []
    for origin_id in ready_ids:
        points = date_level.loc[date_level["origin_id"].astype(str) == origin_id]
        context = _read_csv(
            OUTPUT_ROOT / "origins" / origin_id / "features_test.csv",
            parse_dates=["date"],
        ).rename(columns={"date": "test_date"})
        episode_parts.append(detect_unstable_episodes(points, context))
    episodes = pd.concat(episode_parts, ignore_index=True) if episode_parts else pd.DataFrame()
    _write_csv(episodes, OUTPUT_ROOT / "unstable_episodes_by_origin.csv")

    comparisons: list[pd.DataFrame] = []
    for origin_a, origin_b in combinations(ready_ids, 2):
        left = date_level.loc[date_level["origin_id"].astype(str) == origin_a]
        right = date_level.loc[date_level["origin_id"].astype(str) == origin_b]
        if set(pd.to_datetime(left["test_date"])) & set(pd.to_datetime(right["test_date"])):
            comparisons.append(
                compare_overlapping_episodes(
                    left, right, left_origin_id=origin_a, right_origin_id=origin_b
                )
            )
    overlap = pd.concat(comparisons, ignore_index=True) if comparisons else pd.DataFrame()
    _write_csv(overlap, OUTPUT_ROOT / "overlapping_episode_comparison.csv")
    return episodes, overlap


def build_trigger_decisions(summary: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    ordered = summary.sort_values("origin_order", kind="stable").reset_index(drop=True)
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
            "extraction_limit_materially_affects_interpretation": False,
        }
        neighbors = [{**item, "mean_U": item["mean_u"]} for item in adjacent]
        decision = dict(should_run_extraction_convergence(current, neighbors))
        convergence_rows.append(
            {
                "origin_id": row["origin_id"],
                "adjacent_origin_ids": [item["origin_id"] for item in adjacent],
                **decision,
            }
        )
    convergence = {
        "schema_version": 1,
        "trigger_rule": "formal eligible count >10000 AND (function count >3x adjacent OR |mean U difference| >0.08 OR explicit interpretation-limit flag)",
        "accepted_seven_metric_rule": dict(SEVEN_METRIC_CONVERGENCE_RULE),
        "seven_metric_rule_applies_only_if_triggered": True,
        "interpretation_limit_flag_policy": "false unless a separate prespecified classification dependency is documented; none asserted at this stage",
        "origins": convergence_rows,
        "triggered_origin_ids": [row["origin_id"] for row in convergence_rows if row["triggered"]],
    }
    _write_json(convergence, OUTPUT_ROOT / "convergence" / "trigger_decisions.json")

    focused_rows: list[dict[str, Any]] = []
    for earlier_index, later_index in pairwise(range(len(ordered))):
        earlier = {**ordered.iloc[earlier_index].to_dict(), "mean_U": ordered.iloc[earlier_index]["mean_u"]}
        later = {**ordered.iloc[later_index].to_dict(), "mean_U": ordered.iloc[later_index]["mean_u"]}
        decision = dict(should_run_focused_audit(earlier, later))
        focused_rows.append(
            {
                "earlier_origin_id": earlier["origin_id"],
                "later_origin_id": later["origin_id"],
                **decision,
            }
        )
    focused = {
        "schema_version": 1,
        "trigger_rule": "later adds <10% training AND prescribed >0.08/>3x change AND both formal sets complete",
        "adjacent_pairs": focused_rows,
        "triggered_pairs": [
            [row["earlier_origin_id"], row["later_origin_id"]]
            for row in focused_rows
            if row["triggered"]
        ],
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
    convergence, focused = build_trigger_decisions(summary)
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
            "convergence/trigger_decisions.json",
            "focused_audit/trigger_decisions.json",
        )
    ]
    _analysis_hashes(paths)
    payload = {
        "status": "CORE_ANALYSIS_COMPLETE",
        "ready_origin_count": len(summary),
        "date_level_row_count": len(date_level),
        "overlap_pair_count": len(overlap),
        "trend_metric_count": len(trends),
        "unstable_episode_count": len(episodes),
        "overlapping_episode_comparison_row_count": len(episode_overlap),
        "convergence_triggered_origin_ids": convergence["triggered_origin_ids"],
        "focused_audit_triggered_pairs": focused["triggered_pairs"],
    }
    _write_json(payload, OUTPUT_ROOT / "core_analysis_summary.json")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()
    print(json.dumps(finalize_core_analysis(args.config), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
