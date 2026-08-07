"""Independent preparation and baselines for PAL 12 m rolling origins.

Only station-neutral scheduling and scientific helpers are composed from the
accepted implementation.  All configuration checks and all writers are local
to the dedicated PAL rolling-origin namespace.  PRAXIS is never invoked here.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ....baselines import binary_metrics
from ....binarization import (
    TrainingQuantileBinarizer,
    build_binary_feature_audit,
)
from ....errors import DataValidationError
from ....features import build_feature_dataset
from ....splitting import apply_target_threshold, fit_target_threshold

from ..schedule import OriginCandidate, OriginSchedule, generate_origin_schedule
from .context import (
    ALLOWED_WRITE_ROOTS,
    DEFAULT_CONFIG,
    EXPECTED_FEATURE_ORDER_SHA256,
    INDEPENDENT_RECONSTRUCTION_ATOL,
    LOG_ROOT,
    MANIFEST_ROOT,
    OUTPUT_ROOT,
    RESULT_ROOT,
    ROOT,
    WORK_ROOT,
    _assert_write_path,
    _canonical_hash,
    _date_hash,
    _feature_config,
    _frame_fingerprint,
    _label_hash,
    _require_preservation_gate,
    _sha256_file,
    _write_csv,
    _write_indexed,
    _write_json,
    _write_text,
    load_rolling_origin_config,
    read_locked_daily,
)


def _flatten_schedule_record(record: Mapping[str, Any]) -> dict[str, Any]:
    output = {
        key: value
        for key, value in record.items()
        if key
        not in {
            "class_counts",
            "date_sha256",
            "label_sha256",
            "gap_safe_by_partition",
            "date_label_alignment_by_partition",
            "unique_dates_by_partition",
            "calendar_selection_rationale",
            "exclusion_reasons",
        }
    }
    for split in ("train", "validation", "test"):
        output[f"{split}_class_0_count"] = record["class_counts"][split]["0"]
        output[f"{split}_class_1_count"] = record["class_counts"][split]["1"]
        output[f"{split}_date_sha256"] = record["date_sha256"][split]
        output[f"{split}_label_sha256"] = record["label_sha256"][split]
        output[f"{split}_gap_safe"] = record["gap_safe_by_partition"][split]
        output[f"{split}_date_label_aligned"] = record[
            "date_label_alignment_by_partition"
        ][split]
        output[f"{split}_dates_unique"] = record["unique_dates_by_partition"][split]
    return output


def _schedule_markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# PAL 12 m yearly rolling-origin schedule",
        "",
        "Origins were generated from calendar dates and requested sample counts only. No baseline, PRAXIS, functional-count, or instability result was used for selection.",
        "",
        "The nominal test endpoint is the last valid supervised date. Exact calendar years are subtracted backward. At each endpoint, the final 365 valid test dates and the final 365 valid validation dates satisfying strict >30-day purges are selected. Generation stops before the first older endpoint lacking both complete blocks.",
        "",
        "The authoritative complete per-candidate records are `origin_schedule.csv` and `origin_schedule.json`. They contain every candidate's partition date ranges, sample and class counts, both purge durations, partition date and label SHA256s, readiness status, and exclusion reason.",
        "",
        "| order | origin | nominal end | train | validation | test | purges (days) | status | exclusion |",
        "|---:|---|---|---:|---:|---:|---|---|---|",
    ]
    for item in payload["origins"]:
        lines.append(
            f"| {item['origin_order']} | `{item['origin_id']}` | "
            f"{item['nominal_evaluation_end']} | {item['training_samples']} | "
            f"{item['validation_samples']} | {item['test_samples']} | "
            f"{item['training_validation_purge_calendar_days']}/"
            f"{item['validation_test_purge_calendar_days']} | "
            f"{item['readiness_status']} | {item['exclusion_reason'] or '—'} |"
        )
    termination = payload["termination"]
    lines.extend(
        [
            "",
            "First incomplete prior endpoint (not retained): "
            f"{termination['first_incomplete_prior_nominal_evaluation_end']} "
            f"({termination['available_validation_valid_supervised_dates']}/365 "
            "validation dates; "
            f"{termination['available_test_valid_supervised_dates']}/365 test dates).",
            "",
            "Excluded complete candidates remain in every schedule representation. Test performance is not a readiness criterion.",
            "",
        ]
    )
    return "\n".join(lines)


def _with_context(
    frame: pd.DataFrame,
    target: pd.Series,
    daily: pd.DataFrame,
    feature_columns: Iterable[str],
) -> pd.DataFrame:
    output = frame.loc[
        :, [*feature_columns, "target_timestamp", "target_delta", "target_is_imputed"]
    ].copy()
    output["target"] = target.astype(np.uint8)
    output["daily_co2"] = daily.loc[output.index, "co2"].astype(float)
    output["daily_valid_hours"] = daily.loc[output.index, "valid_hours"].astype(int)
    output["coverage_ratio"] = daily.loc[output.index, "coverage_ratio"].astype(float)
    return output


def _maximum_numeric_difference(left: pd.DataFrame, right: pd.DataFrame) -> float:
    if not left.index.equals(right.index) or list(left.columns) != list(right.columns):
        return float("inf")
    return float(
        np.max(
            np.abs(left.to_numpy(dtype=float) - right.to_numpy(dtype=float)),
            initial=0.0,
        )
    )


def _baseline_analysis(
    origin_id: str,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    seed: int,
    logistic_max_iter: int,
    cart_depth: int,
) -> tuple[pd.DataFrame, list[dict[str, Any]], pd.DataFrame]:
    truth = y_test.to_numpy(dtype=np.uint8)
    majority = int(y_train.mode().iloc[0])
    predictions: dict[str, np.ndarray] = {
        "majority_class": np.full(len(x_test), majority, dtype=np.uint8),
        "direction_persistence": (
            x_test["co2_change_1"].to_numpy(dtype=float) > 0
        ).astype(np.uint8),
    }
    models = {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=logistic_max_iter, random_state=seed),
        ),
        "greedy_cart": DecisionTreeClassifier(
            max_depth=cart_depth, random_state=seed
        ),
    }
    for name, model in models.items():
        model.fit(x_train, y_train.to_numpy(dtype=np.uint8))
        predictions[name] = model.predict(x_test).astype(np.uint8)

    csv_rows: list[dict[str, Any]] = []
    json_rows: list[dict[str, Any]] = []
    prediction_table = pd.DataFrame(index=x_test.index)
    prediction_table.index.name = "date"
    prediction_table["true_class"] = truth
    for name in sorted(predictions):
        prediction = predictions[name]
        tn, fp, fn, tp = confusion_matrix(truth, prediction, labels=[0, 1]).ravel()
        metrics = binary_metrics(truth, prediction)
        matrix = [[int(tn), int(fp)], [int(fn), int(tp)]]
        row = {
            "origin_id": origin_id,
            "model": name,
            **metrics,
            "matthews_correlation_coefficient": metrics["mcc"],
            "true_positive": int(tp),
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "confusion_matrix_json": json.dumps(matrix, separators=(",", ":")),
            "evaluation_partition": "test",
            "test_performance_used_for_origin_retention": False,
            "prediction_sha256": hashlib.sha256(
                np.ascontiguousarray(prediction, dtype=np.uint8).tobytes()
            ).hexdigest(),
        }
        csv_rows.append(row)
        json_row = dict(row)
        json_row.pop("confusion_matrix_json")
        json_row["confusion_matrix"] = matrix
        json_rows.append(json_row)
        prediction_table[name] = prediction
    return pd.DataFrame(csv_rows), json_rows, prediction_table


def _continuous_definitions(
    origin_id: str,
    document: Mapping[str, Any],
    feature_columns: tuple[str, ...],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "origin_id": origin_id,
        "station_id": "PAL",
        "station_name": "Pallas",
        "intake_height_m": 12.0,
        "construction": "same_locked_45_original_feature_definitions_as_accepted_mhd_pilot_and_pal_primary_replication",
        "feature_config": dict(document["features"]),
        "feature_names_in_order": list(feature_columns),
        "original_feature_count": len(feature_columns),
        "feature_order_sha256": _canonical_hash(list(feature_columns)),
        "maximum_calendar_lookback_days": 30,
        "no_feature_crosses_calendar_gap": True,
        "no_interpolation_smoothing_detrending_or_missing_date_fill": True,
        "target": dict(document["target"]),
    }


def _prepare_one_origin(
    candidate: OriginCandidate,
    daily: pd.DataFrame,
    reference_frame: pd.DataFrame,
    feature_columns: tuple[str, ...],
    document: Mapping[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame, list[dict[str, Any]], list[Path]]:
    origin_dir = Path(document["pilot"]["output_dir"]) / "origins" / candidate.origin_id
    target_daily_end = pd.Timestamp(candidate.test["target_timestamp"].max())
    independent_dataset = build_feature_dataset(
        daily.loc[daily.index <= target_daily_end].copy(), _feature_config(document)
    )
    if independent_dataset.feature_columns != feature_columns:
        raise DataValidationError(
            f"{candidate.origin_id} independently reconstructed feature order changed."
        )

    frames: dict[str, pd.DataFrame] = {}
    for name, scheduled in (
        ("train", candidate.train),
        ("validation", candidate.validation),
        ("test", candidate.test),
    ):
        missing = scheduled.index.difference(independent_dataset.frame.index)
        if len(missing):
            raise DataValidationError(
                f"{candidate.origin_id} independent reconstruction misses "
                f"{len(missing)} {name} dates."
            )
        frames[name] = independent_dataset.frame.loc[scheduled.index].copy()
    differences = {
        name: _maximum_numeric_difference(
            frame.loc[:, feature_columns],
            reference_frame.loc[frame.index, feature_columns],
        )
        for name, frame in frames.items()
    }
    if any(
        not np.isfinite(value) or value > INDEPENDENT_RECONSTRUCTION_ATOL
        for value in differences.values()
    ):
        raise DataValidationError(
            f"{candidate.origin_id} independent feature reconstruction differs "
            f"materially: {differences}."
        )

    target_threshold = fit_target_threshold(
        frames["train"]["target_delta"], str(document["target"]["method"])
    )
    targets = {
        name: apply_target_threshold(frame, target_threshold)
        for name, frame in frames.items()
    }
    for name, target in targets.items():
        frame_index = frames[name].index
        if _date_hash(frame_index) != candidate.record["date_sha256"][name]:
            raise DataValidationError(
                f"{candidate.origin_id} {name} date hash changed during preparation."
            )
        if _label_hash(target) != candidate.record["label_sha256"][name]:
            raise DataValidationError(
                f"{candidate.origin_id} {name} label hash changed during preparation."
            )
        if not target.index.equals(frame_index):
            raise DataValidationError(
                f"{candidate.origin_id} {name} dates and labels do not align."
            )

    x_frames = {
        name: frame.loc[:, feature_columns].copy() for name, frame in frames.items()
    }
    binarizer = TrainingQuantileBinarizer(
        tuple(float(value) for value in document["binarization"]["quantiles"])
    )
    binary = {
        "train": binarizer.fit_transform(x_frames["train"]),
        "validation": binarizer.transform(x_frames["validation"]),
        "test": binarizer.transform(x_frames["test"]),
    }
    if not (
        list(binary["train"].columns)
        == list(binary["validation"].columns)
        == list(binary["test"].columns)
    ):
        raise DataValidationError(
            f"{candidate.origin_id} binary feature order does not align."
        )
    binary_audit, binary_summary = build_binary_feature_audit(
        x_frames["train"],
        binary["train"],
        binary["validation"],
        binary["test"],
        binarizer,
    )
    manifest = binarizer.manifest()
    threshold_definitions = list(manifest["features"])
    manifest.update(
        {
            "schema_version": 1,
            "origin_id": candidate.origin_id,
            "station_id": "PAL",
            "intake_height_m": 12.0,
            "fit_scope": "this_origin_training_partition_only",
            "fresh_binarizer_instance_for_origin": True,
            "thresholds_copied_from_another_origin_or_fixed_period_experiment": False,
            "training_frame_fingerprint": _frame_fingerprint(x_frames["train"]),
            "training_date_sha256": _date_hash(frames["train"].index),
            "training_label_sha256": _label_hash(targets["train"]),
            "threshold_definition_sha256": _canonical_hash(threshold_definitions),
            "retained_binary_feature_order_sha256": _canonical_hash(
                list(binary["train"].columns)
            ),
            "original_feature_order_sha256": _canonical_hash(list(feature_columns)),
            "target_threshold_ppm": float(target_threshold),
            "target_threshold_fit_scope": "this_origin_training_partition_only",
        }
    )

    written: list[Path] = []
    for name in ("train", "validation", "test"):
        feature_path = origin_dir / f"features_{name}.csv"
        binary_path = origin_dir / f"binary_{name}.csv"
        _write_indexed(
            _with_context(frames[name], targets[name], daily, feature_columns),
            feature_path,
        )
        _write_indexed(binary[name], binary_path)
        written.extend([feature_path, binary_path])

    training_labels = pd.DataFrame(
        {
            "date": frames["train"].index,
            "target_date": pd.to_datetime(
                frames["train"]["target_timestamp"]
            ).to_numpy(),
            "target_delta": frames["train"]["target_delta"].to_numpy(dtype=float),
            "target": targets["train"].to_numpy(dtype=np.uint8),
        }
    )
    training_path = origin_dir / "training_dates_and_labels.csv"
    _write_csv(training_labels, training_path)
    written.append(training_path)

    manifest_path = origin_dir / "binarization_manifest.json"
    audit_csv_path = origin_dir / "binary_feature_audit.csv"
    audit_json_path = origin_dir / "binary_feature_audit.json"
    definitions_path = origin_dir / "continuous_feature_definitions.json"
    _write_json(manifest, manifest_path)
    _write_csv(binary_audit, audit_csv_path)
    _write_json(binary_summary, audit_json_path)
    _write_json(
        _continuous_definitions(candidate.origin_id, document, feature_columns),
        definitions_path,
    )
    written.extend(
        [manifest_path, audit_csv_path, audit_json_path, definitions_path]
    )

    baseline_csv, baseline_json, baseline_predictions = _baseline_analysis(
        candidate.origin_id,
        x_frames["train"],
        targets["train"],
        x_frames["test"],
        targets["test"],
        seed=int(document["pilot"]["random_seed"]),
        logistic_max_iter=int(document["baselines"]["logistic_max_iter"]),
        cart_depth=int(document["baselines"]["cart_max_depth"]),
    )
    baseline_path = origin_dir / "baseline_results.csv"
    predictions_path = origin_dir / "baseline_test_predictions.csv"
    _write_csv(baseline_csv, baseline_path)
    _write_indexed(baseline_predictions, predictions_path)
    written.extend([baseline_path, predictions_path])

    record = {
        **dict(candidate.record),
        "station_id": "PAL",
        "intake_height_m": 12.0,
        "preparation_status": "PREPARED_FOR_PRAXIS",
        "independent_feature_reconstruction_maximum_absolute_difference_by_partition": differences,
        "independent_feature_reconstruction_tolerance": INDEPENDENT_RECONSTRUCTION_ATOL,
        "original_feature_count": len(feature_columns),
        "retained_binary_feature_count": int(binary["train"].shape[1]),
        "threshold_definition_sha256": manifest["threshold_definition_sha256"],
        "retained_binary_feature_order_sha256": manifest[
            "retained_binary_feature_order_sha256"
        ],
        "original_feature_order_sha256": manifest["original_feature_order_sha256"],
        "feature_order_sha256": manifest["original_feature_order_sha256"],
        "binary_feature_order_sha256": manifest[
            "retained_binary_feature_order_sha256"
        ],
        "binarization_manifest_sha256": _sha256_file(manifest_path),
        "fresh_origin_specific_binarizer": True,
        "thresholds_independently_fitted": True,
        "continuous_training_frame_fingerprint": _frame_fingerprint(
            x_frames["train"]
        ),
        "binary_training_frame_fingerprint": _frame_fingerprint(binary["train"]),
        "date_alignment_exact": True,
        "label_alignment_exact": True,
        "partitions_disjoint": bool(candidate.record["partitions_pairwise_disjoint"]),
        "calendar_gap_safe": bool(candidate.record["no_feature_crosses_calendar_gap"]),
        "purges_valid": bool(
            candidate.record["both_purges_strictly_greater_than_30_days"]
        ),
        "baseline_models_evaluated": [item["model"] for item in baseline_json],
        "test_performance_used_for_origin_retention": False,
        "test_results_used_for_readiness": False,
        "praxis_executed": False,
    }
    preparation_path = origin_dir / "origin_preparation.json"
    _write_json(record, preparation_path)
    written.append(preparation_path)
    return record, baseline_csv, baseline_json, written


def _verify_schedule_expectations(
    schedule: OriginSchedule, document: Mapping[str, Any]
) -> dict[str, Any]:
    expected = document["expected_schedule"]
    observed_counts = {
        "candidate_count": len(schedule.candidates),
        "ready_count": len(schedule.ready),
        "excluded_count": len(schedule.excluded),
    }
    for key, observed in observed_counts.items():
        if observed != int(expected[key]):
            raise DataValidationError(
                f"PAL {key} changed: expected {expected[key]}, found {observed}."
            )
    ready_ids = [item.origin_id for item in schedule.ready]
    if ready_ids[0] != expected["first_ready_origin_id"] or ready_ids[-1] != expected[
        "last_ready_origin_id"
    ]:
        raise DataValidationError("The accepted PAL READY-origin range changed.")
    expected_excluded = {
        str(key): int(value)
        for key, value in expected["excluded_training_samples"].items()
    }
    actual_excluded = {
        item.origin_id: int(item.record["training_samples"])
        for item in schedule.excluded
    }
    if actual_excluded != expected_excluded:
        raise DataValidationError(
            f"PAL excluded candidates changed: {actual_excluded}."
        )
    for item in schedule.excluded:
        if item.record["exclusion_reasons"] != ["training_samples_below_500"]:
            raise DataValidationError(
                f"{item.origin_id} has an unexpected exclusion: "
                f"{item.record['exclusion_reasons']}."
            )
    termination = schedule.termination
    if (
        termination["first_incomplete_prior_nominal_evaluation_end"]
        != expected["termination_nominal_evaluation_end"]
        or int(termination["available_validation_valid_supervised_dates"])
        != int(expected["termination_available_validation_dates"])
        or int(termination["available_test_valid_supervised_dates"])
        != int(expected["termination_available_test_dates"])
    ):
        raise DataValidationError("The PAL schedule termination boundary changed.")

    cross = document["accepted_primary_cross_check"]
    latest = schedule.candidates[-1]
    if latest.origin_id != cross["origin_id"]:
        raise DataValidationError("Latest PAL origin no longer matches the accepted primary run.")
    comparisons = {
        "training_samples": int(latest.record["training_samples"]),
        "training_end": latest.record["training_end"],
        "training_date_sha256": latest.record["date_sha256"]["train"],
        "training_label_sha256": latest.record["label_sha256"]["train"],
        "validation_start": latest.record["validation_start"],
        "validation_end": latest.record["validation_end"],
        "validation_date_sha256": latest.record["date_sha256"]["validation"],
        "validation_label_sha256": latest.record["label_sha256"]["validation"],
        "test_start": latest.record["test_start"],
        "test_end": latest.record["test_end"],
        "test_date_sha256": latest.record["date_sha256"]["test"],
        "test_label_sha256": latest.record["label_sha256"]["test"],
        "train_validation_purge_calendar_days": int(
            latest.record["training_validation_purge_calendar_days"]
        ),
        "validation_test_purge_calendar_days": int(
            latest.record["validation_test_purge_calendar_days"]
        ),
    }
    for key, observed in comparisons.items():
        expected_value = int(cross[key]) if isinstance(observed, int) else str(cross[key])
        if observed != expected_value:
            raise DataValidationError(
                f"Latest PAL cross-check {key} changed: expected "
                f"{expected_value!r}, found {observed!r}."
            )
    return {
        "status": "MATCHES_ACCEPTED_PRIMARY_PAL_ALL_AVAILABLE_HISTORY",
        "origin_id": latest.origin_id,
        "checks": comparisons,
    }


def prepare_pal_rolling_origins(
    config_path: str | Path = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Write PAL schedule, independent origin inputs, and baseline results only."""

    document, resolved_config_path = load_rolling_origin_config(config_path)
    audit, audit_sha = _require_preservation_gate(document)
    daily, input_sha = read_locked_daily(document)
    feature_dataset = build_feature_dataset(daily, _feature_config(document))
    supervised = feature_dataset.frame
    feature_columns = feature_dataset.feature_columns
    feature_order_sha = _canonical_hash(list(feature_columns))
    if len(feature_columns) != int(document["features"]["expected_original_feature_count"]):
        raise DataValidationError(
            f"Expected 45 original PAL features; reconstructed {len(feature_columns)}."
        )
    if feature_order_sha != EXPECTED_FEATURE_ORDER_SHA256:
        raise DataValidationError(
            f"PAL original feature order changed: {feature_order_sha}."
        )
    if supervised.index.has_duplicates or not supervised.index.is_monotonic_increasing:
        raise DataValidationError("The locked PAL supervised dates are not unique and ordered.")

    schedule_cfg = document["origin_schedule"]
    ready_cfg = document["readiness"]
    schedule = generate_origin_schedule(
        supervised,
        daily,
        validation_count=int(
            schedule_cfg["validation_target_valid_supervised_dates"]
        ),
        test_count=int(schedule_cfg["test_target_valid_supervised_dates"]),
        purge_days=int(schedule_cfg["purge_gap_days"]),
        step_calendar_years=int(schedule_cfg["step_calendar_years"]),
        minimum_training_samples=int(ready_cfg["minimum_training_samples"]),
        minimum_validation_samples=int(ready_cfg["minimum_validation_samples"]),
        minimum_test_samples=int(ready_cfg["minimum_test_samples"]),
        target_method=str(document["target"]["method"]),
    )
    accepted_primary_cross_check = _verify_schedule_expectations(schedule, document)
    records = [dict(item.record) for item in schedule.candidates]
    schedule_payload = {
        "schema_version": 1,
        "status": "CALENDAR_SCHEDULE_LOCKED",
        "station_id": "PAL",
        "station_name": "Pallas",
        "intake_height_m": 12.0,
        "provider_quality_rule": "accepted_R_U_O",
        "strict_qc_sensitivity_run": False,
        "input_prepared_daily_sha256": input_sha,
        "daily_input_lock_sha256": document["pilot"]["daily_input_lock_sha256"],
        "source_audit_sha256": document["pilot"]["source_audit_sha256"],
        "initial_preservation_audit_sha256": audit_sha,
        "preservation_audit_stage_at_preparation": audit["audit_stage"],
        "preservation_passed": True,
        "calendar_rules": dict(schedule.rules),
        "readiness_rules": dict(ready_cfg),
        "candidate_count": len(records),
        "ready_count": len(schedule.ready),
        "excluded_count": len(schedule.excluded),
        "ready_origin_ids": [item.origin_id for item in schedule.ready],
        "excluded_origin_ids": [item.origin_id for item in schedule.excluded],
        "termination": dict(schedule.termination),
        "accepted_primary_cross_check": accepted_primary_cross_check,
        "origins": records,
        "test_performance_used_for_selection_or_readiness": False,
    }
    output_dir = Path(document["pilot"]["output_dir"])
    written_paths: list[Path] = []
    schedule_csv_path = output_dir / "origin_schedule.csv"
    schedule_json_path = output_dir / "origin_schedule.json"
    schedule_md_path = output_dir / "origin_schedule.md"
    _write_csv(
        pd.DataFrame([_flatten_schedule_record(item) for item in records]),
        schedule_csv_path,
    )
    _write_json(schedule_payload, schedule_json_path)
    _write_text(_schedule_markdown(schedule_payload), schedule_md_path)
    written_paths.extend([schedule_csv_path, schedule_json_path, schedule_md_path])

    preparation_records: list[dict[str, Any]] = []
    baseline_frames: list[pd.DataFrame] = []
    baseline_json_rows: list[dict[str, Any]] = []
    for candidate in schedule.candidates:
        if not candidate.record["ready"]:
            preparation_records.append(
                {
                    **dict(candidate.record),
                    "station_id": "PAL",
                    "intake_height_m": 12.0,
                    "preparation_status": "NOT_PREPARED_NOT_READY",
                    "praxis_executed": False,
                }
            )
            continue
        record, baseline_frame, baseline_rows, origin_paths = _prepare_one_origin(
            candidate, daily, supervised, feature_columns, document
        )
        preparation_records.append(record)
        baseline_frames.append(baseline_frame)
        baseline_json_rows.extend(baseline_rows)
        written_paths.extend(origin_paths)

    baseline_table = pd.concat(baseline_frames, ignore_index=True)
    baseline_csv_path = output_dir / "baseline_results_by_origin.csv"
    baseline_json_path = output_dir / "baseline_results_by_origin.json"
    _write_csv(baseline_table, baseline_csv_path)
    _write_json(
        {
            "schema_version": 1,
            "status": "COMPLETE_FOR_ALL_READY_ORIGINS",
            "station_id": "PAL",
            "ready_origin_ids": [item.origin_id for item in schedule.ready],
            "excluded_origins": [
                {
                    "origin_id": item.origin_id,
                    "readiness_status": item.record["readiness_status"],
                    "exclusion_reasons": item.record["exclusion_reasons"],
                }
                for item in schedule.excluded
            ],
            "models": list(document["baselines"]["models"]),
            "evaluation_partition": "test",
            "test_performance_used_for_origin_retention": False,
            "selection_note": "test performance was not used for origin selection or readiness",
            "results": baseline_json_rows,
        },
        baseline_json_path,
    )
    written_paths.extend([baseline_csv_path, baseline_json_path])

    resolved_config_path_out = output_dir / "resolved_rolling_origin_config.json"
    _write_json(document, resolved_config_path_out)
    written_paths.append(resolved_config_path_out)
    prepare_summary = {
        "schema_version": 1,
        "status": "PREPARED_FOR_PRAXIS",
        "praxis_executed": False,
        "station_id": "PAL",
        "station_name": "Pallas",
        "intake_height_m": 12.0,
        "config_path": str(resolved_config_path),
        "config_sha256": _sha256_file(resolved_config_path),
        "initial_preservation_audit_sha256": audit_sha,
        "preservation_audit_stage_at_preparation": audit["audit_stage"],
        "input_prepared_daily": str(document["pilot"]["input_prepared_daily"]),
        "input_prepared_daily_sha256": input_sha,
        "daily_input_lock_sha256": document["pilot"]["daily_input_lock_sha256"],
        "source_audit_sha256": document["pilot"]["source_audit_sha256"],
        "source_identifier": document["source_rules"]["source_identifier"],
        "source_pid": document["source_rules"]["source_pid"],
        "provider_quality_rule": document["source_rules"]["provider_quality_rule"],
        "accepted_provider_flags": document["source_rules"]["accepted_provider_flags"],
        "strict_qc_sensitivity_run": False,
        "prepared_daily_rows": len(daily),
        "valid_supervised_rows": len(supervised),
        "first_valid_supervised_date": supervised.index.min().date().isoformat(),
        "last_valid_supervised_date": supervised.index.max().date().isoformat(),
        "feature_names": list(feature_columns),
        "original_feature_count": len(feature_columns),
        "original_feature_order_sha256": feature_order_sha,
        "candidate_origin_count": len(schedule.candidates),
        "ready_origin_count": len(schedule.ready),
        "excluded_origin_count": len(schedule.excluded),
        "ready_origin_ids": [item.origin_id for item in schedule.ready],
        "excluded_origin_ids": [item.origin_id for item in schedule.excluded],
        "accepted_primary_cross_check": accepted_primary_cross_check,
        "origins": preparation_records,
        "next_stage": "run_locked_praxis_independently_for_each_ready_origin",
        "selection_used_model_or_instability_results": False,
        "determinism_verification": "recorded_separately_after_two_complete_preparation_runs",
    }
    log_path = Path(document["pilot"]["log_dir"]) / "prepare.log"
    _write_text(
        "PAL 12 m rolling-origin calendar schedule and independent preparation complete.\n"
        f"candidate_origins={len(schedule.candidates)} "
        f"ready_origins={len(schedule.ready)} "
        f"excluded_origins={len(schedule.excluded)}\n"
        "Accepted provider flags are R/U/O; strict-QC sensitivity was not run.\n"
        "PRAXIS was not executed by this preparation stage.\n",
        log_path,
    )
    written_paths.append(log_path)

    hash_items = [
        {
            "path": path.relative_to(ROOT).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
        for path in sorted(set(written_paths))
    ]
    aggregate_sha256 = _canonical_hash(hash_items)
    hash_path = Path(document["pilot"]["manifest_dir"]) / "preparation_hashes.json"
    prepare_summary["preparation_hash_manifest"] = str(hash_path.relative_to(ROOT))
    prepare_summary["preparation_aggregate_sha256"] = aggregate_sha256
    prepare_summary["preparation_aggregate_scope"] = (
        "all generated schedule, per-origin preparation, baseline, resolved-config, "
        "and prepare-log artifacts; excludes this aggregate-carrying summary, the "
        "hash manifest itself, the immutable preservation audit, and the separate "
        "two-run determinism verification"
    )
    summary_path = output_dir / "prepare_summary.json"
    _write_json(prepare_summary, summary_path)
    summary_item = {
        "path": summary_path.relative_to(ROOT).as_posix(),
        "bytes": summary_path.stat().st_size,
        "sha256": _sha256_file(summary_path),
    }
    hash_payload = {
        "schema_version": 1,
        "hash_algorithm": "SHA-256",
        "artifact_count": len(hash_items),
        "artifacts": hash_items,
        "aggregate_sha256": aggregate_sha256,
        "aggregate_scope": "artifacts list only",
        "embedded_aggregate_carrier": summary_item,
        "intentional_omissions": [
            {
                "path": "outputs/paper2_temporal/rolling_origin_pal12/prepare_summary.json",
                "reason": "the summary embeds aggregate_sha256; its independently recorded checksum is stored as embedded_aggregate_carrier",
            },
            {
                "path": "manifests/paper2_temporal/rolling_origin_pal12/preparation_hashes.json",
                "reason": "a hash manifest cannot contain a stable checksum for itself",
            },
            {
                "path": "manifests/paper2_temporal/rolling_origin_pal12/preparation_determinism.json",
                "reason": "written only after two complete preparation runs and scoped as a separate verification manifest",
            },
        ],
    }
    _write_json(hash_payload, hash_path)
    return prepare_summary


def verify_preparation_determinism(
    config_path: str | Path = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Run PAL preparation twice and require byte-identical preparation manifests."""

    first_summary = prepare_pal_rolling_origins(config_path)
    document, _ = load_rolling_origin_config(config_path)
    hash_path = Path(document["pilot"]["manifest_dir"]) / "preparation_hashes.json"
    summary_path = Path(document["pilot"]["output_dir"]) / "prepare_summary.json"
    first_manifest_bytes = hash_path.read_bytes()
    first_manifest_sha = hashlib.sha256(first_manifest_bytes).hexdigest()
    first_summary_sha = _sha256_file(summary_path)

    second_summary = prepare_pal_rolling_origins(config_path)
    second_manifest_bytes = hash_path.read_bytes()
    second_manifest_sha = hashlib.sha256(second_manifest_bytes).hexdigest()
    second_summary_sha = _sha256_file(summary_path)
    exact = bool(
        first_manifest_bytes == second_manifest_bytes
        and first_summary["preparation_aggregate_sha256"]
        == second_summary["preparation_aggregate_sha256"]
        and first_summary_sha == second_summary_sha
    )
    payload = {
        "schema_version": 1,
        "status": "DETERMINISTIC" if exact else "NONDETERMINISTIC",
        "preparation_runs_completed": 2,
        "praxis_executed": False,
        "manifest_bytes_identical": first_manifest_bytes == second_manifest_bytes,
        "aggregate_sha256_identical": first_summary[
            "preparation_aggregate_sha256"
        ]
        == second_summary["preparation_aggregate_sha256"],
        "prepare_summary_sha256_identical": first_summary_sha == second_summary_sha,
        "run_1": {
            "preparation_aggregate_sha256": first_summary[
                "preparation_aggregate_sha256"
            ],
            "preparation_hash_manifest_sha256": first_manifest_sha,
            "prepare_summary_sha256": first_summary_sha,
        },
        "run_2": {
            "preparation_aggregate_sha256": second_summary[
                "preparation_aggregate_sha256"
            ],
            "preparation_hash_manifest_sha256": second_manifest_sha,
            "prepare_summary_sha256": second_summary_sha,
        },
    }
    verification_path = (
        Path(document["pilot"]["manifest_dir"])
        / "preparation_determinism.json"
    )
    _write_json(payload, verification_path)
    if not exact:
        raise DataValidationError(
            "PAL preparation was not byte-identical across two complete runs."
        )
    return {**second_summary, "preparation_determinism": payload}


# Drop-in name for PAL-local runners; this does not call the accepted MHD writer.
prepare_rolling_origins = prepare_pal_rolling_origins


__all__ = [
    "ALLOWED_WRITE_ROOTS",
    "DEFAULT_CONFIG",
    "prepare_pal_rolling_origins",
    "prepare_rolling_origins",
    "verify_preparation_determinism",
]
