"""Locked PRAXIS execution for the prepared PAL 12 m rolling origins."""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import shutil
import sys
import time
import traceback
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from ....baselines import binary_metrics
from ....config import PraxisConfig
from ....errors import DataValidationError
from ....instability import functional_deduplicate
from ....praxis_adapter import PraxisAdapter, describe_extraction_scope
from ....praxis_controlled import validate_objectives_within_bound
from ....praxis_formal import build_boundary_semantics, build_formal_feature_tables
from ....utils import set_global_seed
from ...analysis import combined_function_hash_manifest, point_instability_table
from .context import (
    DEFAULT_CONFIG,
    ROOT,
    _assert_write_path,
    _canonical_hash,
    _date_hash,
    _label_hash,
    _require_preservation_gate,
    _sha256_file,
    _write_csv,
    _write_indexed,
    _write_json,
    load_rolling_origin_config,
)


PATH_CHECK_MODE = "formal_full_first_middle_last"


def _validated_ready_origin_ids(
    summary: Mapping[str, Any], *, expected_count: int | None = None
) -> list[str]:
    """Return the preparation-declared READY set after consistency checks."""

    raw_ids = summary.get("ready_origin_ids")
    if not isinstance(raw_ids, list):
        raise DataValidationError(
            "Preparation summary must declare ready_origin_ids as a list."
        )
    ready_ids = [str(value) for value in raw_ids]
    if not ready_ids:
        raise DataValidationError("Preparation summary declares no READY origins.")
    if any(not value.strip() for value in ready_ids) or len(set(ready_ids)) != len(
        ready_ids
    ):
        raise DataValidationError(
            "Preparation summary READY origin identifiers are blank or duplicated."
        )

    declared_count = summary.get("ready_origin_count")
    if (
        isinstance(declared_count, bool)
        or not isinstance(declared_count, int)
        or declared_count != len(ready_ids)
    ):
        raise DataValidationError(
            "Preparation ready_origin_count does not match ready_origin_ids."
        )

    records = summary.get("origins")
    if not isinstance(records, list):
        raise DataValidationError("Preparation summary must contain origin records.")
    record_ready_ids = [
        str(item.get("origin_id"))
        for item in records
        if isinstance(item, Mapping) and item.get("ready") is True
    ]
    if record_ready_ids != ready_ids:
        raise DataValidationError(
            "Preparation origin records do not match the declared READY set and order."
        )
    if expected_count is not None and len(ready_ids) != int(expected_count):
        raise DataValidationError(
            "Preparation READY count differs from the prespecified schedule count."
        )
    return ready_ids


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _append_log(path: Path, message: str) -> None:
    _assert_write_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"{_utc_now()} {message}\n")


def _peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * 1024


def _prediction_hash(values: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(values, dtype=np.uint8).tobytes()
    ).hexdigest()


def _index_hash(values: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(values, dtype=np.int64).tobytes()
    ).hexdigest()


def _expected_distributed_indices(total: int, maximum: int) -> np.ndarray:
    if total < 1 or maximum < 1:
        raise DataValidationError("PRAXIS tree counts must be positive.")
    if total <= maximum:
        return np.arange(total, dtype=np.int64)
    values = np.unique(np.linspace(0, total - 1, num=maximum, dtype=np.int64))
    if len(values) != maximum:
        raise DataValidationError("Distributed extraction indices are not unique.")
    return values


def _read_indexed(path: Path, *, feature_frame: bool = False) -> pd.DataFrame:
    if not path.is_file():
        raise DataValidationError(f"Prepared origin input is absent: {path}")
    parse_dates = ["date", "target_timestamp"] if feature_frame else ["date"]
    frame = pd.read_csv(path, parse_dates=parse_dates, float_precision="round_trip")
    if "date" not in frame:
        raise DataValidationError(f"Prepared origin input has no date column: {path}")
    frame = frame.set_index("date")
    frame.index = pd.DatetimeIndex(frame.index, name="date")
    if frame.index.hasnans or frame.index.has_duplicates:
        raise DataValidationError(f"Prepared origin dates are invalid: {path}")
    if not frame.index.is_monotonic_increasing:
        raise DataValidationError(f"Prepared origin dates are not ordered: {path}")
    return frame


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise DataValidationError(f"Required rolling-origin artifact is absent: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise DataValidationError(f"Expected a JSON object: {path}")
    return payload


def _verify_preparation_hashes(
    document: Mapping[str, Any], summary: Mapping[str, Any]
) -> dict[str, Any]:
    manifest_path = (
        Path(str(document["pilot"]["manifest_dir"])) / "preparation_hashes.json"
    )
    manifest = _load_json(manifest_path)
    records = manifest.get("artifacts", [])
    if not isinstance(records, list) or not records:
        raise DataValidationError("Preparation hash manifest has no artifacts.")
    failures: list[str] = []
    for item in records:
        path = ROOT / str(item["path"])
        if (
            not path.is_file()
            or path.stat().st_size != int(item["bytes"])
            or _sha256_file(path) != str(item["sha256"])
        ):
            failures.append(str(item["path"]))
    aggregate = _canonical_hash(records)
    expected = str(summary["preparation_aggregate_sha256"])
    if aggregate != expected or aggregate != str(manifest.get("aggregate_sha256")):
        failures.append("preparation_aggregate_sha256")
    carrier = manifest.get("embedded_aggregate_carrier", {})
    carrier_path = ROOT / str(carrier.get("path", ""))
    if (
        not carrier_path.is_file()
        or carrier_path.stat().st_size != int(carrier.get("bytes", -1))
        or _sha256_file(carrier_path) != str(carrier.get("sha256"))
    ):
        failures.append(str(carrier.get("path", "embedded_aggregate_carrier")))
    if failures:
        raise DataValidationError(
            f"Prepared rolling-origin artifact hashes changed: {sorted(set(failures))}"
        )
    return {
        "manifest_path": manifest_path.relative_to(ROOT).as_posix(),
        "verified_artifact_count": len(records),
        "aggregate_sha256": aggregate,
        "embedded_aggregate_carrier_verified": True,
    }


def _load_contract(
    document: Mapping[str, Any], origin_id: str
) -> tuple[
    dict[str, Any],
    tuple[str, ...],
    dict[str, pd.DataFrame],
    dict[str, pd.Series],
    dict[str, pd.DataFrame],
    dict[str, Any],
    dict[str, Any],
]:
    output_root = Path(str(document["pilot"]["output_dir"]))
    summary = _load_json(output_root / "prepare_summary.json")
    if (
        summary.get("status") != "PREPARED_FOR_PRAXIS"
        or summary.get("praxis_executed") is not False
    ):
        raise DataValidationError(
            "Rolling-origin preparation is not locked for PRAXIS."
        )
    ready_ids = _validated_ready_origin_ids(
        summary, expected_count=document.get("expected_schedule", {}).get("ready_count")
    )
    if origin_id not in ready_ids:
        raise DataValidationError(
            f"Origin is not in the preparation-declared READY set: {origin_id}"
        )
    preparation_hashes = _verify_preparation_hashes(document, summary)
    records = {str(item["origin_id"]): item for item in summary.get("origins", [])}
    preparation = dict(records[origin_id])
    if (
        not bool(preparation.get("ready"))
        or preparation.get("preparation_status") != "PREPARED_FOR_PRAXIS"
    ):
        raise DataValidationError(f"Origin is not prepared and READY: {origin_id}")

    origin_dir = output_root / "origins" / origin_id
    feature_frames = {
        split: _read_indexed(origin_dir / f"features_{split}.csv", feature_frame=True)
        for split in ("train", "validation", "test")
    }
    binary = {
        split: _read_indexed(origin_dir / f"binary_{split}.csv").astype(np.uint8)
        for split in ("train", "validation", "test")
    }
    feature_names = tuple(str(value) for value in summary["feature_names"])
    context_columns = {
        "target_timestamp",
        "target_delta",
        "target_is_imputed",
        "target",
        "daily_co2",
        "daily_valid_hours",
        "coverage_ratio",
    }
    for split, frame in feature_frames.items():
        observed_features = tuple(
            str(column) for column in frame.columns if column not in context_columns
        )
        if observed_features != feature_names:
            raise DataValidationError(f"{origin_id} {split} feature order changed.")
    if len(feature_names) != 45:
        raise DataValidationError(
            "The rolling-origin contract no longer has 45 features."
        )
    if not (
        list(binary["train"].columns)
        == list(binary["validation"].columns)
        == list(binary["test"].columns)
    ):
        raise DataValidationError(f"{origin_id} binary feature orders differ by split.")

    targets: dict[str, pd.Series] = {}
    for split, frame in feature_frames.items():
        target = pd.to_numeric(frame["target"], errors="raise").astype(np.uint8)
        target.name = "target"
        targets[split] = target
        if not frame.index.equals(binary[split].index) or not frame.index.equals(
            target.index
        ):
            raise DataValidationError(
                f"{origin_id} {split} inputs are date-misaligned."
            )
        values = binary[split].to_numpy()
        if not np.isfinite(values).all() or not np.isin(values, (0, 1)).all():
            raise DataValidationError(f"{origin_id} {split} binary input is invalid.")
        if _date_hash(frame.index) != preparation["date_sha256"][split]:
            raise DataValidationError(f"{origin_id} {split} date hash changed.")
        if _label_hash(target) != preparation["label_sha256"][split]:
            raise DataValidationError(f"{origin_id} {split} label hash changed.")

    manifest = _load_json(origin_dir / "binarization_manifest.json")
    if (
        manifest.get("origin_id") != origin_id
        or manifest.get("fit_scope") != "this_origin_training_partition_only"
        or manifest.get(
            "thresholds_copied_from_another_origin_or_fixed_period_experiment"
        )
        is not False
    ):
        raise DataValidationError(f"{origin_id} binarization provenance changed.")
    manifest_order = [str(item["output_feature"]) for item in manifest["features"]]
    if manifest_order != list(binary["train"].columns.astype(str)):
        raise DataValidationError(f"{origin_id} manifest feature order changed.")
    if (
        _canonical_hash(manifest_order)
        != preparation["retained_binary_feature_order_sha256"]
    ):
        raise DataValidationError(f"{origin_id} binary feature order hash changed.")
    if (
        _canonical_hash(list(feature_names))
        != preparation["original_feature_order_sha256"]
    ):
        raise DataValidationError(f"{origin_id} original feature order hash changed.")
    return (
        preparation,
        feature_names,
        feature_frames,
        targets,
        binary,
        manifest,
        preparation_hashes,
    )


def _metric_row(
    name: str, truth: np.ndarray, prediction: np.ndarray, scope: str
) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(truth, prediction, labels=[0, 1]).ravel()
    return {
        "model": name,
        **binary_metrics(truth, prediction),
        "true_positive": int(tp),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "result_scope": scope,
    }


def _point_summary(points: pd.DataFrame) -> dict[str, Any]:
    return {
        "test_date_count": len(points),
        "mean_instability_u": float(points["instability_u"].mean()),
        "median_instability_u": float(points["instability_u"].median()),
        "standard_deviation_instability_u": float(points["instability_u"].std(ddof=0)),
        "instability_u_25th_percentile": float(points["instability_u"].quantile(0.25)),
        "instability_u_75th_percentile": float(points["instability_u"].quantile(0.75)),
        "maximum_instability_u": float(points["instability_u"].max()),
        "instability_above_0_50_count": int(points["instability_above_0_50"].sum()),
        "instability_above_0_50_proportion": float(
            points["instability_above_0_50"].mean()
        ),
        "instability_above_0_75_proportion": float(
            points["instability_u"].gt(0.75).mean()
        ),
        "unanimous_count": int(points["unanimous"].sum()),
        "unanimous_proportion": float(points["unanimous"].mean()),
        "majority_accuracy": float(points["majority_correct"].mean()),
        "outcome_category_counts": {
            str(key): int(value)
            for key, value in points["instability_category"]
            .value_counts()
            .sort_index()
            .items()
        },
        "threshold_rule": "U > 0.50",
    }


def _date_level_table(origin_id: str, points: pd.DataFrame) -> pd.DataFrame:
    output = points.reset_index().rename(
        columns={
            "date": "test_date",
            "instability_u": "U",
            "correct_model_fraction": "correct_function_fraction",
            "instability_category": "outcome_category",
        }
    )
    output.insert(0, "origin_id", origin_id)
    output["stability_category"] = np.where(output["U"] > 0.50, "unstable", "stable")
    columns = [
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
    return output.loc[:, columns]


def _hash_manifest_reproduces(path: Path, expected: pd.DataFrame) -> bool:
    observed = pd.read_csv(path)
    if list(observed.columns) != list(expected.columns) or len(observed) != len(
        expected
    ):
        return False
    return all(
        observed[column].astype(str).tolist() == expected[column].astype(str).tolist()
        for column in expected.columns
    )


def run_origin(
    origin_id: str, config_path: str | Path = DEFAULT_CONFIG
) -> dict[str, Any]:
    """Run one READY origin with the frozen formal PRAXIS semantics."""

    document, _ = load_rolling_origin_config(config_path)
    _, audit_sha = _require_preservation_gate(document)
    (
        preparation,
        feature_names,
        feature_frames,
        targets,
        binary,
        binarization_manifest,
        preparation_hashes,
    ) = _load_contract(document, origin_id)
    output_dir = Path(str(document["pilot"]["output_dir"])) / "origins" / origin_id
    result_dir = Path(str(document["pilot"]["result_dir"])) / "origins" / origin_id
    log_path = Path(str(document["pilot"]["log_dir"])) / f"{origin_id}.log"
    _append_log(log_path, f"Locked PRAXIS origin {origin_id} started.")

    raw = document["praxis"]
    config = PraxisConfig(
        enabled=True,
        depth=int(raw["maximum_depth"]),
        lambda_reg=float(raw["lambda_reg"]),
        epsilon=float(raw["epsilon"]),
        lookahead_k=int(raw["lookahead_k"]),
        key_mode=str(raw["key_mode"]),
        max_extracted_trees=int(raw["maximum_extraction"]),
    )
    seed = int(raw["seed"])
    set_global_seed(seed)
    adapter = PraxisAdapter(
        config,
        seed,
        progress_callback=lambda message: _append_log(log_path, message),
        path_check_mode=PATH_CHECK_MODE,
        selection_mode=str(raw["selection_mode"]),
    )
    rss_before = _peak_rss_bytes()
    started = time.perf_counter()
    tracemalloc.start()
    try:
        result = adapter.fit_generate(
            binary["train"],
            targets["train"],
            binary["validation"],
            binary["test"],
        )
    except Exception as error:
        current_python, peak_python = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        failure = {
            "status": "FAILED",
            "origin_id": origin_id,
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "runtime_seconds": time.perf_counter() - started,
            "process_peak_rss_before_bytes": rss_before,
            "process_peak_rss_after_bytes": _peak_rss_bytes(),
            "python_tracemalloc_current_bytes": current_python,
            "python_tracemalloc_peak_bytes": peak_python,
        }
        _write_json(failure, output_dir / "praxis_failure.json")
        _append_log(log_path, f"PRAXIS failed: {type(error).__name__}: {error}")
        raise

    boundary = build_boundary_semantics(result, config.epsilon)
    formal_bound, objectives_valid = validate_objectives_within_bound(
        result.objectives, result.minimum_objective, config.epsilon
    )
    model_count = len(result.evaluated_tree_indices)
    actual_indices = np.asarray(result.evaluated_tree_indices, dtype=np.int64)
    expected_indices = _expected_distributed_indices(
        result.eligible_trees, config.max_extracted_trees
    )
    complete = result.eligible_trees <= config.max_extracted_trees
    expected_scope = describe_extraction_scope(result.eligible_trees, model_count)
    expected_shapes = {
        "train": (model_count, len(binary["train"])),
        "validation": (model_count, len(binary["validation"])),
        "test": (model_count, len(binary["test"])),
    }
    actual_shapes = {
        "train": result.train_predictions.shape,
        "validation": result.validation_predictions.shape,
        "test": result.test_predictions.shape,
    }
    binary_finite = all(
        np.isfinite(values).all() and np.isin(values, (0, 1)).all()
        for values in (
            result.train_predictions,
            result.validation_predictions,
            result.test_predictions,
        )
    )
    path_checks_valid = bool(result.path_prediction_checks) and all(
        bool(item["validation_exact_match"]) and bool(item["test_exact_match"])
        for item in result.path_prediction_checks
    )
    scope_valid = bool(
        result.extraction_scope == expected_scope
        and complete == (result.extraction_scope == "complete_eligible_set")
    )
    indices_valid = bool(np.array_equal(actual_indices, expected_indices))

    deduplication = functional_deduplicate(
        result.validation_predictions, result.test_predictions
    )
    hash_manifest = combined_function_hash_manifest(
        result.validation_predictions, result.test_predictions
    )
    representatives = np.asarray(deduplication.representative_indices, dtype=np.int64)
    hash_representatives = hash_manifest.loc[
        hash_manifest["is_representative"], "model_index"
    ].to_numpy(dtype=np.int64)
    if not np.array_equal(representatives, hash_representatives):
        raise DataValidationError(
            f"{origin_id} byte signatures and functional deduplication disagree."
        )
    function_validation = result.validation_predictions[representatives]
    function_test = result.test_predictions[representatives]

    output_matrix_path = output_dir / "prediction_matrices.npz"
    result_matrix_path = result_dir / "prediction_matrices.npz"
    _assert_write_path(output_matrix_path)
    _assert_write_path(result_matrix_path)
    output_matrix_path.parent.mkdir(parents=True, exist_ok=True)
    result_matrix_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_matrix_path,
        evaluated_tree_indices=actual_indices,
        objectives=np.asarray(result.objectives, dtype=float),
        normalized_objectives=np.asarray(result.normalized_objectives, dtype=float),
        train_predictions=np.asarray(result.train_predictions, dtype=np.uint8),
        validation_predictions=np.asarray(
            result.validation_predictions, dtype=np.uint8
        ),
        test_predictions=np.asarray(result.test_predictions, dtype=np.uint8),
        function_representative_positions=representatives,
        function_validation_predictions=np.asarray(function_validation, dtype=np.uint8),
        function_test_predictions=np.asarray(function_test, dtype=np.uint8),
    )
    shutil.copyfile(output_matrix_path, result_matrix_path)
    matrix_sha = _sha256_file(output_matrix_path)
    if _sha256_file(result_matrix_path) != matrix_sha:
        raise DataValidationError(f"{origin_id} result/output matrix copies differ.")

    hash_path = output_dir / "empirical_function_hash_manifest.csv"
    _write_csv(hash_manifest, hash_path)
    hash_manifest_reproduced = _hash_manifest_reproduces(hash_path, hash_manifest)

    group_rows: list[dict[str, Any]] = []
    for function_number, members in enumerate(deduplication.groups, start=1):
        representative = int(members[0])
        hash_row = hash_manifest.iloc[representative]
        group_rows.append(
            {
                "empirical_function_id": f"function_{function_number:04d}",
                "combined_validation_test_prediction_sha256": hash_row[
                    "combined_validation_test_prediction_sha256"
                ],
                "group_size": len(members),
                "representative_sample_position": representative,
                "representative_tree_id": int(
                    result.evaluated_tree_indices[representative]
                ),
                "representative_objective": float(result.objectives[representative]),
                "member_sample_positions": json.dumps(list(members)),
                "member_tree_ids": json.dumps(
                    [
                        int(result.evaluated_tree_indices[position])
                        for position in members
                    ]
                ),
                "representative_rule": (
                    "first extracted member of combined validation-test signature"
                ),
                "scope": (
                    "complete formal eligible set"
                    if complete
                    else "functions observed in deterministic distributed subset"
                ),
                "identical_predictions_can_have_structurally_different_members": True,
            }
        )
    group_table = pd.DataFrame(group_rows)
    _write_csv(group_table, output_dir / "functional_equivalence_groups.csv")

    function_points = point_instability_table(
        function_test, targets["test"], feature_frames["test"].index
    )
    tree_points = point_instability_table(
        result.test_predictions, targets["test"], feature_frames["test"].index
    )
    _write_indexed(
        function_points, output_dir / "test_point_instability_function_weighted.csv"
    )
    _write_indexed(tree_points, output_dir / "test_point_instability_tree_weighted.csv")
    date_level = _date_level_table(origin_id, function_points)
    _write_csv(date_level, output_dir / "date_level_instability.csv")

    truth = targets["test"].to_numpy(dtype=np.uint8)
    reference_position = int(np.argmin(result.objectives))
    if not np.isclose(result.objectives[reference_position], result.minimum_objective):
        raise DataValidationError(f"{origin_id} extraction omitted a minimum tree.")
    tree_vote = (result.test_predictions.mean(axis=0) >= 0.5).astype(np.uint8)
    function_vote = (function_test.mean(axis=0) >= 0.5).astype(np.uint8)
    scope = (
        "complete formal eligible set"
        if complete
        else "deterministic distributed subset"
    )
    metrics = pd.DataFrame(
        [
            _metric_row(
                "praxis_reference_tree",
                truth,
                result.test_predictions[reference_position],
                "single minimum-objective tree",
            ),
            _metric_row(
                "rashomon_tree_weighted_majority_vote", truth, tree_vote, scope
            ),
            _metric_row(
                "rashomon_function_weighted_majority_vote", truth, function_vote, scope
            ),
        ]
    )
    _write_csv(metrics, output_dir / "praxis_vote_performance.csv")

    feature_tree, feature_function, feature_family, feature_summary = (
        build_formal_feature_tables(
            result=result,
            binary_columns=binary["train"].columns,
            manifest=binarization_manifest,
            original_feature_names=feature_names,
            deduplication=deduplication,
            function_points=function_points.rename(
                columns={"instability_u": "instability"}
            ),
        )
    )
    for table, filename in (
        (feature_tree, "feature_use_tree_weighted.csv"),
        (feature_function, "feature_use_function_weighted.csv"),
        (feature_family, "feature_family_summary.csv"),
    ):
        _write_csv(table, output_dir / filename)
    _write_json(feature_summary, output_dir / "feature_use_summary.json")

    function_id_by_model = hash_manifest.set_index("model_index")[
        "empirical_function_id"
    ].to_dict()
    binary_names = list(binary["train"].columns.astype(str))
    model_rows: list[dict[str, Any]] = []
    for position, tree_index in enumerate(result.evaluated_tree_indices):
        model_rows.append(
            {
                "sample_position": position,
                "praxis_tree_index": int(tree_index),
                "objective": float(result.objectives[position]),
                "normalized_objective": float(result.normalized_objectives[position]),
                "within_formal_eligible_bound": bool(
                    result.objectives[position] <= formal_bound
                ),
                "leaf_count": int(result.leaf_counts[position]),
                "used_binary_features": json.dumps(
                    [
                        binary_names[index]
                        for index in result.used_feature_indices[position]
                    ]
                ),
                "empirical_function_id": function_id_by_model[position],
                "validation_prediction_sha256": _prediction_hash(
                    result.validation_predictions[position]
                ),
                "test_prediction_sha256": _prediction_hash(
                    result.test_predictions[position]
                ),
            }
        )
    _write_csv(pd.DataFrame(model_rows), output_dir / "extracted_model_summary.csv")

    extraction_semantics = {
        "origin_id": origin_id,
        "tree_praxis_version": result.upstream_version,
        "internal_represented_tree_count": result.total_enumerated_trees,
        "formal_eligible_tree_count": result.eligible_trees,
        "maximum_extraction": config.max_extracted_trees,
        "extracted_tree_count": model_count,
        "selection_mode": result.extraction_selection_mode,
        "evaluated_tree_index_first": int(actual_indices[0]),
        "evaluated_tree_index_last": int(actual_indices[-1]),
        "evaluated_tree_indices_sha256": _index_hash(actual_indices),
        "expected_evaluated_tree_indices_sha256": _index_hash(expected_indices),
        "evaluated_tree_indices_deterministic": indices_valid,
        "extraction_scope": result.extraction_scope,
        "status_label": "complete" if complete else "subset",
        "complete_formal_eligible_set": complete,
        "subset_based": not complete,
        "random_sampling_used": False,
        "uniform_sampling_claimed": False,
        "selection_description": (
            "all formal eligible indices in ascending order"
            if complete
            else (
                f"{model_count} deterministic index-distributed positions spanning "
                "both eligible endpoints"
            )
        ),
        "subset_limitation": (
            None
            if complete
            else (
                "Votes and empirical functions describe the deterministic distributed "
                "subset, not a uniform sample of the complete eligible set."
            )
        ),
    }
    _write_json(boundary, output_dir / "boundary_semantics.json")
    _write_json(extraction_semantics, output_dir / "extraction_semantics.json")

    correctness = {
        "status": "passed",
        "origin_id": origin_id,
        "extracted_model_count": model_count,
        "prediction_shapes_expected": {
            key: list(value) for key, value in expected_shapes.items()
        },
        "prediction_shapes_actual": {
            key: list(value) for key, value in actual_shapes.items()
        },
        "binary_finite_predictions": bool(binary_finite),
        "exact_training_date_alignment": binary["train"].index.equals(
            feature_frames["train"].index
        ),
        "exact_validation_date_alignment": binary["validation"].index.equals(
            feature_frames["validation"].index
        ),
        "exact_test_date_alignment": binary["test"].index.equals(
            feature_frames["test"].index
        ),
        "training_date_sha256": _date_hash(binary["train"].index),
        "validation_date_sha256": _date_hash(binary["validation"].index),
        "test_date_sha256": _date_hash(binary["test"].index),
        "formal_eligible_bound": formal_bound,
        "bounds_not_conflated": formal_bound
        == boundary["study_defined_eligible_objective_bound"],
        "all_extracted_objectives_within_formal_eligible_bound": objectives_valid,
        "extraction_scope_correct": scope_valid,
        "extraction_indices_deterministic": indices_valid,
        "extraction_indices_sha256": _index_hash(actual_indices),
        "expected_extraction_indices_sha256": _index_hash(expected_indices),
        "combined_prediction_hash_manifest_reproduced": hash_manifest_reproduced,
        "prediction_matrices_sha256": matrix_sha,
        "result_prediction_matrices_sha256": _sha256_file(result_matrix_path),
        "independent_path_reconstruction": {
            "path_check_mode": PATH_CHECK_MODE,
            "checked_tree_count": len(result.path_prediction_checks),
            "checks": list(result.path_prediction_checks),
            "all_exact_matches": path_checks_valid,
        },
    }
    correctness_passed = bool(
        objectives_valid
        and actual_shapes == expected_shapes
        and binary_finite
        and correctness["exact_training_date_alignment"]
        and correctness["exact_validation_date_alignment"]
        and correctness["exact_test_date_alignment"]
        and formal_bound == boundary["study_defined_eligible_objective_bound"]
        and scope_valid
        and indices_valid
        and path_checks_valid
        and hash_manifest_reproduced
    )
    correctness["status"] = "passed" if correctness_passed else "failed"
    _write_json(correctness, output_dir / "correctness_validation.json")
    if not correctness_passed:
        raise DataValidationError(f"Correctness validation failed for {origin_id}.")

    current_python, peak_python = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = _peak_rss_bytes()
    runtime = {
        "status": "complete",
        "origin_id": origin_id,
        "wall_clock_seconds": {
            "praxis_fit": result.fit_runtime_seconds,
            "counting": result.counting_runtime_seconds,
            "model_extraction": result.extraction_runtime_seconds,
            "training_prediction": result.training_prediction_runtime_seconds,
            "validation_prediction": result.validation_prediction_runtime_seconds,
            "test_prediction": result.test_prediction_runtime_seconds,
            "materialization_and_prediction": (
                result.materialization_and_prediction_runtime_seconds
            ),
            "origin_total": time.perf_counter() - started,
        },
        "memory": {
            "process_peak_rss_before_bytes": rss_before,
            "process_peak_rss_after_bytes": rss_after,
            "process_peak_rss_after_mib": rss_after / (1024.0**2),
            "observed_incremental_process_peak_rss_bytes": max(
                0, rss_after - rss_before
            ),
            "python_tracemalloc_current_bytes": current_python,
            "python_tracemalloc_peak_bytes": peak_python,
            "measurement_limitation": (
                "ru_maxrss is a process-lifetime peak and tracemalloc excludes native "
                "PRAXIS allocations"
            ),
        },
    }
    _write_json(runtime, output_dir / "runtime_and_memory.json")

    group_sizes = np.asarray(deduplication.group_sizes, dtype=int)
    functional_summary = {
        "domain": "combined origin-specific validation and test prediction vectors",
        "extracted_tree_count": model_count,
        "empirical_prediction_function_count": len(representatives),
        "functional_deduplication_rate": 1.0 - len(representatives) / model_count,
        "functional_uniqueness_ratio": len(representatives) / model_count,
        "largest_equivalence_group": int(group_sizes.max()),
        "median_equivalence_group_size": float(np.median(group_sizes)),
        "mean_equivalence_group_size": float(np.mean(group_sizes)),
        "primary_weighting": "equal empirical function weighting",
        "sensitivity_weighting": "equal tree weighting",
        "deterministic_representative_rule": "first extracted group member",
        "structural_heterogeneity_warning": (
            "Representative feature frequencies do not describe every tree in an "
            "empirical prediction group and are not causal importance measures."
        ),
    }
    _write_json(functional_summary, output_dir / "functional_equivalence_summary.json")
    run_summary = {
        "schema_version": 1,
        "status": "COMPLETE",
        "origin_id": origin_id,
        "origin_preparation": preparation,
        "preparation_hash_verification": preparation_hashes,
        "preservation_audit_sha256_at_run": audit_sha,
        "praxis": {
            "distribution": "tree-praxis",
            "version": result.upstream_version,
            "maximum_depth": config.depth,
            "lambda_reg": config.lambda_reg,
            "epsilon": config.epsilon,
            "lookahead_k": config.lookahead_k,
            "key_mode": config.key_mode,
            "seed": seed,
            "selection_mode": result.extraction_selection_mode,
            "maximum_extraction": config.max_extracted_trees,
        },
        "set_diagnostics": {
            "minimum_objective": result.minimum_objective,
            "raw_tolerance_threshold": (1.0 + config.epsilon)
            * result.minimum_objective,
            "formal_eligible_bound": formal_bound,
            "praxis_internal_bound": result.internal_objective_bound,
            "internal_represented_tree_count": result.total_enumerated_trees,
            "formal_eligible_tree_count": result.eligible_trees,
            "extracted_tree_count": model_count,
            "complete_or_subset": "complete" if complete else "subset",
            "extraction_scope": result.extraction_scope,
            "extraction_index_sha256": _index_hash(actual_indices),
        },
        "functional_equivalence": functional_summary,
        "performance": metrics.to_dict(orient="records"),
        "instability": {
            "function_weighted_primary": _point_summary(function_points),
            "tree_weighted_sensitivity": _point_summary(tree_points),
        },
        "correctness": correctness,
        "feature_use": feature_summary,
        "runtime_and_memory": runtime,
        "prediction_matrices": {
            "output_path": output_matrix_path.relative_to(ROOT).as_posix(),
            "result_path": result_matrix_path.relative_to(ROOT).as_posix(),
            "sha256": matrix_sha,
        },
    }
    _write_json(run_summary, output_dir / "origin_run_summary.json")
    _append_log(
        log_path,
        (
            f"Origin complete: eligible={result.eligible_trees}, "
            f"extracted={model_count}, functions={len(representatives)}."
        ),
    )
    return run_summary


def _performance_record(summary: Mapping[str, Any], model: str) -> Mapping[str, Any]:
    matches = [item for item in summary["performance"] if item["model"] == model]
    if len(matches) != 1:
        raise DataValidationError(
            f"{summary['origin_id']} has no unique {model} performance record."
        )
    return matches[0]


def _write_origin_run_manifest(document: Mapping[str, Any], origin_id: str) -> Path:
    output_dir = Path(str(document["pilot"]["output_dir"])) / "origins" / origin_id
    result_dir = Path(str(document["pilot"]["result_dir"])) / "origins" / origin_id
    log_path = Path(str(document["pilot"]["log_dir"])) / f"{origin_id}.log"
    paths = sorted(
        {
            *[path for path in output_dir.rglob("*") if path.is_file()],
            *[path for path in result_dir.rglob("*") if path.is_file()],
            *([log_path] if log_path.is_file() else []),
        }
    )
    artifacts = [
        {
            "path": path.relative_to(ROOT).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
        for path in paths
    ]
    manifest_path = (
        Path(str(document["pilot"]["manifest_dir"])) / f"{origin_id}_run_artifacts.json"
    )
    _write_json(
        {
            "schema_version": 1,
            "status": "verified",
            "origin_id": origin_id,
            "hash_algorithm": "SHA-256",
            "aggregate_hash_algorithm": "canonical_json_sha256",
            "artifact_count": len(artifacts),
            "aggregate_sha256": _canonical_hash(artifacts),
            "artifacts": artifacts,
            "intentional_omission": {
                "path": manifest_path.relative_to(ROOT).as_posix(),
                "reason": "a run artifact manifest cannot embed a stable checksum for itself",
            },
        },
        manifest_path,
    )
    return manifest_path


def aggregate_completed_runs(
    config_path: str | Path = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Aggregate every preparation-declared READY origin without rerunning PRAXIS."""

    document, _ = load_rolling_origin_config(config_path)
    output_root = Path(str(document["pilot"]["output_dir"]))
    prepare = _load_json(output_root / "prepare_summary.json")
    ready_ids = _validated_ready_origin_ids(
        prepare, expected_count=document.get("expected_schedule", {}).get("ready_count")
    )
    summaries = [
        _load_json(output_root / "origins" / origin_id / "origin_run_summary.json")
        for origin_id in ready_ids
    ]
    if any(item.get("status") != "COMPLETE" for item in summaries):
        raise DataValidationError("Not every READY origin has a complete PRAXIS run.")

    praxis_rows: list[dict[str, Any]] = []
    functional_rows: list[dict[str, Any]] = []
    date_parts: list[pd.DataFrame] = []
    for summary in summaries:
        origin_id = str(summary["origin_id"])
        preparation = summary["origin_preparation"]
        diagnostics = summary["set_diagnostics"]
        functional = summary["functional_equivalence"]
        primary = summary["instability"]["function_weighted_primary"]
        tree = summary["instability"]["tree_weighted_sensitivity"]
        function_vote = _performance_record(
            summary, "rashomon_function_weighted_majority_vote"
        )
        tree_vote = _performance_record(summary, "rashomon_tree_weighted_majority_vote")
        praxis_rows.append(
            {
                "origin_id": origin_id,
                "origin_order": int(preparation["origin_order"]),
                "candidate_anchor_date": preparation["candidate_anchor_date"],
                "training_sample_count": int(preparation["training_samples"]),
                "validation_sample_count": int(preparation["validation_samples"]),
                "test_sample_count": int(preparation["test_samples"]),
                "retained_binary_feature_count": int(
                    preparation["retained_binary_feature_count"]
                ),
                "minimum_objective": diagnostics["minimum_objective"],
                "raw_tolerance_threshold": diagnostics["raw_tolerance_threshold"],
                "formal_eligible_bound": diagnostics["formal_eligible_bound"],
                "praxis_internal_bound": diagnostics["praxis_internal_bound"],
                "internal_represented_tree_count": diagnostics[
                    "internal_represented_tree_count"
                ],
                "formal_eligible_tree_count": diagnostics["formal_eligible_tree_count"],
                "extracted_tree_count": diagnostics["extracted_tree_count"],
                "complete_or_subset": diagnostics["complete_or_subset"],
                "extraction_scope": diagnostics["extraction_scope"],
                "extraction_index_sha256": diagnostics["extraction_index_sha256"],
                "runtime_seconds": summary["runtime_and_memory"]["wall_clock_seconds"][
                    "origin_total"
                ],
                "peak_memory_bytes": summary["runtime_and_memory"]["memory"][
                    "process_peak_rss_after_bytes"
                ],
                "tree_praxis_version": summary["praxis"]["version"],
                "correctness_status": summary["correctness"]["status"],
                "mean_U": primary["mean_instability_u"],
                "empirical_function_count": functional[
                    "empirical_prediction_function_count"
                ],
                "run_status": summary["status"],
            }
        )
        functional_rows.append(
            {
                "origin_id": origin_id,
                "origin_order": int(preparation["origin_order"]),
                "extracted_tree_count": functional["extracted_tree_count"],
                "empirical_function_count": functional[
                    "empirical_prediction_function_count"
                ],
                "functional_deduplication_rate": functional[
                    "functional_deduplication_rate"
                ],
                "functional_uniqueness_ratio": functional[
                    "functional_uniqueness_ratio"
                ],
                "largest_equivalence_group": functional["largest_equivalence_group"],
                "median_equivalence_group_size": functional[
                    "median_equivalence_group_size"
                ],
                "mean_equivalence_group_size": functional[
                    "mean_equivalence_group_size"
                ],
                "function_vote_accuracy": function_vote["accuracy"],
                "function_vote_balanced_accuracy": function_vote["balanced_accuracy"],
                "function_vote_f1": function_vote["f1"],
                "function_vote_mcc": function_vote["mcc"],
                "tree_vote_accuracy": tree_vote["accuracy"],
                "tree_vote_balanced_accuracy": tree_vote["balanced_accuracy"],
                "tree_vote_f1": tree_vote["f1"],
                "tree_vote_mcc": tree_vote["mcc"],
                "function_weighted_mean_U": primary["mean_instability_u"],
                "function_weighted_median_U": primary["median_instability_u"],
                "tree_weighted_mean_U": tree["mean_instability_u"],
                "tree_weighted_median_U": tree["median_instability_u"],
            }
        )
        date_part = pd.read_csv(
            output_root / "origins" / origin_id / "date_level_instability.csv",
            float_precision="round_trip",
        )
        date_parts.append(
            date_part.loc[
                :,
                [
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
                ],
            ]
        )

    praxis_table = pd.DataFrame(praxis_rows).sort_values("origin_order", kind="stable")
    functional_table = pd.DataFrame(functional_rows).sort_values(
        "origin_order", kind="stable"
    )
    date_table = pd.concat(date_parts, ignore_index=True).sort_values(
        ["origin_id", "test_date"], kind="stable"
    )
    _write_csv(praxis_table, output_root / "praxis_summary_by_origin.csv")
    _write_json(
        {
            "schema_version": 1,
            "status": "COMPLETE_FOR_ALL_READY_ORIGINS",
            "ready_origin_count": len(ready_ids),
            "ready_origin_ids": ready_ids,
            "settings": dict(document["praxis"]),
            "origins": praxis_rows,
            "formal_bound_and_internal_bound_reported_separately": True,
            "deterministic_subset_is_not_a_uniform_sample": True,
        },
        output_root / "praxis_summary_by_origin.json",
    )
    _write_csv(functional_table, output_root / "functional_multiplicity_by_origin.csv")
    _write_json(
        {
            "schema_version": 1,
            "status": "COMPLETE_FOR_ALL_READY_ORIGINS",
            "ready_origin_count": len(ready_ids),
            "ready_origin_ids": ready_ids,
            "primary_weighting": "equal empirical function weighting",
            "sensitivity_weighting": "equal tree weighting",
            "equivalence_domain": (
                "combined validation and test predictions within each origin"
            ),
            "origins": functional_rows,
        },
        output_root / "functional_multiplicity_by_origin.json",
    )
    _write_csv(date_table, output_root / "date_level_instability_by_origin.csv")
    run_manifests = [
        _write_origin_run_manifest(document, origin_id) for origin_id in ready_ids
    ]
    return {
        "status": "COMPLETE_FOR_ALL_READY_ORIGINS",
        "ready_origin_count": len(ready_ids),
        "ready_origin_ids": ready_ids,
        "praxis_rows": praxis_rows,
        "functional_rows": functional_rows,
        "date_level_row_count": len(date_table),
        "run_artifact_manifests": [
            path.relative_to(ROOT).as_posix() for path in run_manifests
        ],
    }


def run_all(
    config_path: str | Path = DEFAULT_CONFIG,
    *,
    reuse_verified: bool = False,
) -> dict[str, Any]:
    """Run every READY origin in chronological order, then aggregate them."""

    document, _ = load_rolling_origin_config(config_path)
    output_root = Path(str(document["pilot"]["output_dir"]))
    prepare = _load_json(output_root / "prepare_summary.json")
    ready_ids = _validated_ready_origin_ids(
        prepare, expected_count=document.get("expected_schedule", {}).get("ready_count")
    )
    for origin_id in ready_ids:
        summary_path = output_root / "origins" / origin_id / "origin_run_summary.json"
        if reuse_verified and summary_path.is_file():
            summary = _load_json(summary_path)
            if (
                summary.get("status") == "COMPLETE"
                and summary.get("correctness", {}).get("status") == "passed"
            ):
                continue
        run_origin(origin_id, config_path)
    return aggregate_completed_runs(config_path)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    one = subparsers.add_parser("run-origin")
    one.add_argument("origin_id")
    one.add_argument("--config", default=str(DEFAULT_CONFIG))
    all_origins = subparsers.add_parser("run-all")
    all_origins.add_argument("--config", default=str(DEFAULT_CONFIG))
    all_origins.add_argument("--reuse-verified", action="store_true")
    aggregate = subparsers.add_parser("aggregate")
    aggregate.add_argument("--config", default=str(DEFAULT_CONFIG))
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "run-origin":
        result = run_origin(args.origin_id, args.config)
    elif args.command == "run-all":
        result = run_all(args.config, reuse_verified=args.reuse_verified)
    else:
        result = aggregate_completed_runs(args.config)
    print(
        json.dumps(
            result,
            indent=2,
            sort_keys=True,
            default=lambda value: value.item()
            if isinstance(value, (np.integer, np.floating))
            else str(value),
        )
    )


if __name__ == "__main__":
    main()
