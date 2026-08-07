"""Independent preparation and baselines for MHD rolling origins.

This module never invokes PRAXIS.  It reads the accepted MHD 24 m prepared
daily series and writes only beneath the dedicated rolling-origin namespaces.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ...baselines import binary_metrics
from ...binarization import TrainingQuantileBinarizer, build_binary_feature_audit
from ...config import FeatureConfig
from ...errors import DataValidationError
from ...features import build_feature_dataset
from ...splitting import apply_target_threshold, fit_target_threshold
from .schedule import OriginCandidate, OriginSchedule, generate_origin_schedule


ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CONFIG = ROOT / "configs/paper2_temporal/rolling_origin/mhd24_yearly.yaml"
OUTPUT_ROOT = ROOT / "outputs/paper2_temporal/rolling_origin_mhd24"
RESULT_ROOT = ROOT / "results/paper2_temporal/rolling_origin_mhd24"
WORK_ROOT = ROOT / "work/paper2_temporal/rolling_origin_mhd24"
LOG_ROOT = ROOT / "logs/paper2_temporal/rolling_origin_mhd24"
MANIFEST_ROOT = ROOT / "manifests/paper2_temporal/rolling_origin_mhd24"
ALLOWED_WRITE_ROOTS = (OUTPUT_ROOT, RESULT_ROOT, WORK_ROOT, LOG_ROOT, MANIFEST_ROOT)
EXPECTED_INPUT_SHA256 = "e912985fe3084d2fd4f1777a847a4021b664a1370ec9807761225c1f59f160fe"
INDEPENDENT_RECONSTRUCTION_ATOL = 1e-9


def _assert_write_path(path: Path) -> None:
    resolved = path.expanduser().resolve()
    if not any(resolved == root or root in resolved.parents for root in ALLOWED_WRITE_ROOTS):
        raise DataValidationError(f"Refusing write outside rolling-origin namespace: {resolved}")


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if pd.isna(value):
        return None
    raise TypeError(f"Cannot serialize {type(value).__name__} to JSON.")


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=_json_default
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _date_hash(index: pd.DatetimeIndex) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(index.asi8, dtype=np.int64).tobytes()
    ).hexdigest()


def _label_hash(target: pd.Series) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(target.to_numpy(dtype=np.uint8)).tobytes()
    ).hexdigest()


def _frame_fingerprint(frame: pd.DataFrame) -> str:
    normalized = frame.copy()
    normalized.index = normalized.index.astype(str)
    values = pd.util.hash_pandas_object(normalized, index=True).to_numpy(dtype=np.uint64)
    return hashlib.sha256(values.tobytes()).hexdigest()


def _write_json(payload: Any, path: Path) -> None:
    _assert_write_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )


def _write_text(text: str, path: Path) -> None:
    _assert_write_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_csv(frame: pd.DataFrame, path: Path, *, index: bool = False) -> None:
    _assert_write_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=index, date_format="%Y-%m-%d")


def _write_indexed(frame: pd.DataFrame, path: Path) -> None:
    output = frame.copy()
    output.index.name = "date"
    _write_csv(output, path, index=True)


def _resolve_config_path(config_path: Path, value: str) -> Path:
    candidate = Path(value).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (config_path.parent / candidate).resolve()


def _feature_config(document: Mapping[str, Any]) -> FeatureConfig:
    raw = document["features"]
    return FeatureConfig(
        lags=tuple(int(value) for value in raw["lags"]),
        change_lags=tuple(int(value) for value in raw["change_lags"]),
        rolling_windows=tuple(int(value) for value in raw["rolling_windows"]),
        slope_windows=tuple(int(value) for value in raw["slope_windows"]),
        include_calendar=bool(raw["include_calendar"]),
        include_quality=bool(raw["include_quality"]),
    )


def _require_equal(actual: Any, expected: Any, description: str) -> None:
    if actual != expected:
        raise DataValidationError(
            f"Locked rolling-origin setting {description} must be {expected!r}; found {actual!r}."
        )


def load_rolling_origin_config(
    path: str | Path = DEFAULT_CONFIG,
) -> tuple[dict[str, Any], Path]:
    """Load, resolve, and enforce the prespecified rolling-origin settings."""

    config_path = Path(path).expanduser().resolve()
    document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema_version") != 1:
        raise DataValidationError("Rolling-origin configuration must use schema_version 1.")
    required_sections = {
        "pilot", "source_rules", "origin_schedule", "readiness", "features",
        "target", "binarization", "baselines", "praxis", "analysis",
    }
    missing = required_sections.difference(document)
    if missing:
        raise DataValidationError(f"Rolling-origin configuration lacks: {sorted(missing)}")

    pilot = document["pilot"]
    for key in (
        "input_prepared_daily", "preservation_audit", "output_dir", "result_dir",
        "work_dir", "log_dir", "manifest_dir",
    ):
        pilot[key] = str(_resolve_config_path(config_path, str(pilot[key])))

    _require_equal(pilot["station_id"], "MHD", "pilot.station_id")
    _require_equal(float(pilot["intake_height_m"]), 24.0, "pilot.intake_height_m")
    _require_equal(int(pilot["random_seed"]), 42, "pilot.random_seed")
    _require_equal(
        str(pilot["input_prepared_daily_sha256"]), EXPECTED_INPUT_SHA256,
        "pilot.input_prepared_daily_sha256",
    )
    expected_paths = {
        "output_dir": OUTPUT_ROOT,
        "result_dir": RESULT_ROOT,
        "work_dir": WORK_ROOT,
        "log_dir": LOG_ROOT,
        "manifest_dir": MANIFEST_ROOT,
    }
    for key, expected in expected_paths.items():
        _require_equal(Path(pilot[key]), expected, f"pilot.{key}")

    schedule = document["origin_schedule"]
    _require_equal(schedule["direction"], "backward_from_last_valid_supervised_date", "origin_schedule.direction")
    _require_equal(int(schedule["step_calendar_years"]), 1, "origin_schedule.step_calendar_years")
    _require_equal(int(schedule["validation_target_valid_supervised_dates"]), 365, "origin_schedule.validation_target_valid_supervised_dates")
    _require_equal(int(schedule["test_target_valid_supervised_dates"]), 365, "origin_schedule.test_target_valid_supervised_dates")
    _require_equal(int(schedule["purge_gap_days"]), 30, "origin_schedule.purge_gap_days")
    _require_equal(schedule["selection_basis"], "calendar_dates_and_requested_sample_counts_only", "origin_schedule.selection_basis")

    readiness = document["readiness"]
    _require_equal(int(readiness["minimum_training_samples"]), 500, "readiness.minimum_training_samples")
    _require_equal(int(readiness["minimum_validation_samples"]), 250, "readiness.minimum_validation_samples")
    _require_equal(int(readiness["minimum_test_samples"]), 250, "readiness.minimum_test_samples")
    _require_equal(str(document["target"]["method"]), "zero", "target.method")
    _require_equal(tuple(float(x) for x in document["binarization"]["quantiles"]), (0.2, 0.4, 0.6, 0.8), "binarization.quantiles")
    _require_equal(int(document["features"]["expected_original_feature_count"]), 45, "features.expected_original_feature_count")

    praxis = document["praxis"]
    for key, expected in (
        ("version", "0.0.30"), ("maximum_depth", 3), ("lambda_reg", 0.01),
        ("epsilon", 0.03), ("seed", 42), ("maximum_extraction", 10_000),
    ):
        value = float(praxis[key]) if isinstance(expected, float) else praxis[key]
        _require_equal(value, expected, f"praxis.{key}")
    _require_equal(bool(praxis["execution_in_preparation_stage"]), False, "praxis.execution_in_preparation_stage")
    return document, config_path


def _require_preservation_gate(document: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    path = Path(str(document["pilot"]["preservation_audit"]))
    if not path.is_file():
        raise DataValidationError("The rolling-origin preservation audit is absent.")
    audit = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(audit, dict) or audit.get("preservation_passed") is not True:
        raise DataValidationError("The rolling-origin preservation gate did not pass.")
    if audit.get("audit_stage") != "before_rolling_origin_pilot":
        raise DataValidationError("Expected a before_rolling_origin_pilot preservation audit.")
    return audit, _sha256_file(path)


def read_locked_daily(document: Mapping[str, Any]) -> tuple[pd.DataFrame, str]:
    """Read and validate the accepted MHD 24 m daily series without writing."""

    path = Path(str(document["pilot"]["input_prepared_daily"]))
    if not path.is_file():
        raise DataValidationError(f"Locked MHD prepared daily series is absent: {path}")
    actual_sha = _sha256_file(path)
    expected_sha = str(document["pilot"]["input_prepared_daily_sha256"])
    if actual_sha != expected_sha or actual_sha != EXPECTED_INPUT_SHA256:
        raise DataValidationError(
            f"Locked MHD prepared daily checksum mismatch: expected {expected_sha}, found {actual_sha}."
        )
    daily = pd.read_csv(path, parse_dates=["timestamp"])
    if daily["timestamp"].isna().any() or daily["timestamp"].duplicated().any():
        raise DataValidationError("Locked MHD daily timestamps must be present and unique.")
    daily = daily.sort_values("timestamp", kind="stable").set_index("timestamp")
    expected_index = pd.date_range(
        daily.index.min(), daily.index.max(), freq="D", name="timestamp"
    )
    if not daily.index.equals(expected_index):
        raise DataValidationError("Locked MHD daily input omits calendar rows.")
    required = {
        "co2", "valid_hours", "is_imputed", "coverage_ratio", "intake_height", "station_id"
    }
    missing = required.difference(daily.columns)
    if missing:
        raise DataValidationError(f"Locked MHD daily input lacks: {sorted(missing)}")
    observed = daily["co2"].notna()
    imputed = daily["is_imputed"].astype(str).str.lower().map({"true": True, "false": False})
    if imputed.isna().any() or imputed.loc[observed].any():
        raise DataValidationError("Locked MHD daily input violates the no-interpolation rule.")
    daily["is_imputed"] = imputed.astype(bool)
    valid_hours = pd.to_numeric(daily["valid_hours"], errors="coerce")
    if valid_hours.loc[observed].isna().any() or (valid_hours.loc[observed] < 18).any():
        raise DataValidationError("An observed MHD day violates the 18-hour rule.")
    daily["valid_hours"] = valid_hours.fillna(0).astype(int)
    heights = pd.to_numeric(daily.loc[observed, "intake_height"], errors="coerce")
    if heights.isna().any() or not np.allclose(heights, 24.0):
        raise DataValidationError("Locked MHD daily input contains a non-24 m observation.")
    if set(daily.loc[observed, "station_id"].dropna().astype(str)) != {"MHD"}:
        raise DataValidationError("Locked MHD daily input is not station MHD only.")
    return daily, actual_sha


def _flatten_schedule_record(record: Mapping[str, Any]) -> dict[str, Any]:
    output = {
        key: value
        for key, value in record.items()
        if key not in {
            "class_counts", "date_sha256", "label_sha256", "gap_safe_by_partition",
            "date_label_alignment_by_partition", "unique_dates_by_partition",
            "calendar_selection_rationale", "exclusion_reasons",
        }
    }
    for split in ("train", "validation", "test"):
        output[f"{split}_class_0_count"] = record["class_counts"][split]["0"]
        output[f"{split}_class_1_count"] = record["class_counts"][split]["1"]
        output[f"{split}_date_sha256"] = record["date_sha256"][split]
        output[f"{split}_label_sha256"] = record["label_sha256"][split]
        output[f"{split}_gap_safe"] = record["gap_safe_by_partition"][split]
        output[f"{split}_date_label_aligned"] = record["date_label_alignment_by_partition"][split]
        output[f"{split}_dates_unique"] = record["unique_dates_by_partition"][split]
    return output


def _schedule_markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# MHD 24 m yearly rolling-origin schedule", "",
        "Origins were generated from calendar dates and requested sample counts only. No baseline, PRAXIS, functional-count, or instability result was used for selection.", "",
        "The nominal test endpoint is the last valid supervised date. Exact calendar years are subtracted backward. At each endpoint, the final 365 valid test dates and the final 365 valid validation dates satisfying strict >30-day purges are selected. Generation stops before the first older endpoint lacking both complete blocks.", "",
        "| order | origin | nominal end | train | validation | test | purges (days) | status | exclusion |",
        "|---:|---|---|---:|---:|---:|---|---|---|",
    ]
    for item in payload["origins"]:
        lines.append(
            f"| {item['origin_order']} | `{item['origin_id']}` | {item['nominal_evaluation_end']} | "
            f"{item['training_samples']} | {item['validation_samples']} | {item['test_samples']} | "
            f"{item['training_validation_purge_calendar_days']}/{item['validation_test_purge_calendar_days']} | "
            f"{item['readiness_status']} | {item['exclusion_reason'] or '—'} |"
        )
    termination = payload["termination"]
    lines.extend(
        ["", f"First incomplete prior endpoint (not retained): {termination['first_incomplete_prior_nominal_evaluation_end']} "
         f"({termination['available_validation_valid_supervised_dates']}/365 validation dates; "
         f"{termination['available_test_valid_supervised_dates']}/365 test dates).", "",
         "Excluded complete candidates remain in every schedule representation. Test performance is not a readiness criterion.", ""]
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
            np.abs(left.to_numpy(dtype=float) - right.to_numpy(dtype=float)), initial=0.0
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
        "greedy_cart": DecisionTreeClassifier(max_depth=cart_depth, random_state=seed),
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
            "true_positive": int(tp), "true_negative": int(tn),
            "false_positive": int(fp), "false_negative": int(fn),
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
    origin_id: str, document: Mapping[str, Any], feature_columns: tuple[str, ...]
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "origin_id": origin_id,
        "construction": "same_locked_45_original_feature_definitions_as_accepted_mhd_pilot",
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
        raise DataValidationError(f"{candidate.origin_id} independently reconstructed feature order changed.")
    frames: dict[str, pd.DataFrame] = {}
    for name, scheduled in (
        ("train", candidate.train), ("validation", candidate.validation), ("test", candidate.test)
    ):
        missing = scheduled.index.difference(independent_dataset.frame.index)
        if len(missing):
            raise DataValidationError(
                f"{candidate.origin_id} independent reconstruction misses {len(missing)} {name} dates."
            )
        frames[name] = independent_dataset.frame.loc[scheduled.index].copy()
    differences = {
        name: _maximum_numeric_difference(
            frame.loc[:, feature_columns], reference_frame.loc[frame.index, feature_columns]
        )
        for name, frame in frames.items()
    }
    if any(not np.isfinite(value) or value > INDEPENDENT_RECONSTRUCTION_ATOL for value in differences.values()):
        raise DataValidationError(
            f"{candidate.origin_id} independent feature reconstruction differs materially: {differences}."
        )

    target_threshold = fit_target_threshold(frames["train"]["target_delta"], str(document["target"]["method"]))
    targets = {
        name: apply_target_threshold(frame, target_threshold) for name, frame in frames.items()
    }
    for name, target in targets.items():
        if _date_hash(frame_index := frames[name].index) != candidate.record["date_sha256"][name]:
            raise DataValidationError(f"{candidate.origin_id} {name} date hash changed during preparation.")
        if _label_hash(target) != candidate.record["label_sha256"][name]:
            raise DataValidationError(f"{candidate.origin_id} {name} label hash changed during preparation.")
        if not target.index.equals(frame_index):
            raise DataValidationError(f"{candidate.origin_id} {name} dates and labels do not align.")

    x_frames = {name: frame.loc[:, feature_columns].copy() for name, frame in frames.items()}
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
        raise DataValidationError(f"{candidate.origin_id} binary feature order does not align.")
    binary_audit, binary_summary = build_binary_feature_audit(
        x_frames["train"], binary["train"], binary["validation"], binary["test"], binarizer
    )
    manifest = binarizer.manifest()
    threshold_definitions = list(manifest["features"])
    manifest.update(
        {
            "schema_version": 1,
            "origin_id": candidate.origin_id,
            "fit_scope": "this_origin_training_partition_only",
            "fresh_binarizer_instance_for_origin": True,
            "thresholds_copied_from_another_origin_or_fixed_period_experiment": False,
            "training_frame_fingerprint": _frame_fingerprint(x_frames["train"]),
            "training_date_sha256": _date_hash(frames["train"].index),
            "training_label_sha256": _label_hash(targets["train"]),
            "threshold_definition_sha256": _canonical_hash(threshold_definitions),
            "retained_binary_feature_order_sha256": _canonical_hash(list(binary["train"].columns)),
            "original_feature_order_sha256": _canonical_hash(list(feature_columns)),
            "target_threshold_ppm": float(target_threshold),
            "target_threshold_fit_scope": "this_origin_training_partition_only",
        }
    )

    written: list[Path] = []
    for name in ("train", "validation", "test"):
        feature_path = origin_dir / f"features_{name}.csv"
        binary_path = origin_dir / f"binary_{name}.csv"
        _write_indexed(_with_context(frames[name], targets[name], daily, feature_columns), feature_path)
        _write_indexed(binary[name], binary_path)
        written.extend([feature_path, binary_path])
    training_labels = pd.DataFrame(
        {
            "date": frames["train"].index,
            "target_date": pd.to_datetime(frames["train"]["target_timestamp"]).to_numpy(),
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
    _write_json(_continuous_definitions(candidate.origin_id, document, feature_columns), definitions_path)
    written.extend([manifest_path, audit_csv_path, audit_json_path, definitions_path])

    baseline_csv, baseline_json, baseline_predictions = _baseline_analysis(
        candidate.origin_id, x_frames["train"], targets["train"],
        x_frames["test"], targets["test"],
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
        "preparation_status": "PREPARED_FOR_PRAXIS",
        "independent_feature_reconstruction_maximum_absolute_difference_by_partition": differences,
        "independent_feature_reconstruction_tolerance": INDEPENDENT_RECONSTRUCTION_ATOL,
        "original_feature_count": len(feature_columns),
        "retained_binary_feature_count": int(binary["train"].shape[1]),
        "threshold_definition_sha256": manifest["threshold_definition_sha256"],
        "retained_binary_feature_order_sha256": manifest["retained_binary_feature_order_sha256"],
        "original_feature_order_sha256": manifest["original_feature_order_sha256"],
        "feature_order_sha256": manifest["original_feature_order_sha256"],
        "binary_feature_order_sha256": manifest["retained_binary_feature_order_sha256"],
        "binarization_manifest_sha256": _sha256_file(manifest_path),
        "fresh_origin_specific_binarizer": True,
        "thresholds_independently_fitted": True,
        "continuous_training_frame_fingerprint": _frame_fingerprint(x_frames["train"]),
        "binary_training_frame_fingerprint": _frame_fingerprint(binary["train"]),
        "date_alignment_exact": True,
        "label_alignment_exact": True,
        "partitions_disjoint": bool(candidate.record["partitions_pairwise_disjoint"]),
        "calendar_gap_safe": bool(candidate.record["no_feature_crosses_calendar_gap"]),
        "purges_valid": bool(candidate.record["both_purges_strictly_greater_than_30_days"]),
        "baseline_models_evaluated": [item["model"] for item in baseline_json],
        "test_performance_used_for_origin_retention": False,
        "test_results_used_for_readiness": False,
        "praxis_executed": False,
    }
    preparation_path = origin_dir / "origin_preparation.json"
    _write_json(record, preparation_path)
    written.append(preparation_path)
    return record, baseline_csv, baseline_json, written


def prepare_rolling_origins(
    config_path: str | Path = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Write the yearly schedule, independent origin inputs, and baselines."""

    document, resolved_config_path = load_rolling_origin_config(config_path)
    audit, audit_sha = _require_preservation_gate(document)
    daily, input_sha = read_locked_daily(document)
    feature_dataset = build_feature_dataset(daily, _feature_config(document))
    supervised = feature_dataset.frame
    feature_columns = feature_dataset.feature_columns
    if len(feature_columns) != int(document["features"]["expected_original_feature_count"]):
        raise DataValidationError(
            f"Expected 45 original features; reconstructed {len(feature_columns)}."
        )
    if supervised.index.has_duplicates or not supervised.index.is_monotonic_increasing:
        raise DataValidationError("The locked supervised dates are not unique and ordered.")

    schedule_cfg = document["origin_schedule"]
    ready_cfg = document["readiness"]
    schedule = generate_origin_schedule(
        supervised,
        daily,
        validation_count=int(schedule_cfg["validation_target_valid_supervised_dates"]),
        test_count=int(schedule_cfg["test_target_valid_supervised_dates"]),
        purge_days=int(schedule_cfg["purge_gap_days"]),
        step_calendar_years=int(schedule_cfg["step_calendar_years"]),
        minimum_training_samples=int(ready_cfg["minimum_training_samples"]),
        minimum_validation_samples=int(ready_cfg["minimum_validation_samples"]),
        minimum_test_samples=int(ready_cfg["minimum_test_samples"]),
        target_method=str(document["target"]["method"]),
    )
    records = [dict(item.record) for item in schedule.candidates]
    schedule_payload = {
        "schema_version": 1,
        "status": "CALENDAR_SCHEDULE_LOCKED",
        "station_id": "MHD",
        "intake_height_m": 24.0,
        "input_prepared_daily_sha256": input_sha,
        "preservation_audit_sha256": audit_sha,
        "preservation_audit_stage": audit["audit_stage"],
        "preservation_passed": True,
        "calendar_rules": dict(schedule.rules),
        "readiness_rules": dict(ready_cfg),
        "candidate_count": len(records),
        "ready_count": len(schedule.ready),
        "excluded_count": len(schedule.excluded),
        "ready_origin_ids": [item.origin_id for item in schedule.ready],
        "excluded_origin_ids": [item.origin_id for item in schedule.excluded],
        "termination": dict(schedule.termination),
        "origins": records,
        "test_performance_used_for_selection_or_readiness": False,
    }
    output_dir = Path(document["pilot"]["output_dir"])
    written_paths: list[Path] = []
    schedule_csv_path = output_dir / "origin_schedule.csv"
    schedule_json_path = output_dir / "origin_schedule.json"
    schedule_md_path = output_dir / "origin_schedule.md"
    _write_csv(pd.DataFrame([_flatten_schedule_record(item) for item in records]), schedule_csv_path)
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
        "config_path": str(resolved_config_path),
        "config_sha256": _sha256_file(resolved_config_path),
        "preservation_audit_sha256": audit_sha,
        "input_prepared_daily_sha256": input_sha,
        "prepared_daily_rows": len(daily),
        "valid_supervised_rows": len(supervised),
        "first_valid_supervised_date": supervised.index.min().date().isoformat(),
        "last_valid_supervised_date": supervised.index.max().date().isoformat(),
        "feature_names": list(feature_columns),
        "original_feature_count": len(feature_columns),
        "original_feature_order_sha256": _canonical_hash(list(feature_columns)),
        "candidate_origin_count": len(schedule.candidates),
        "ready_origin_count": len(schedule.ready),
        "excluded_origin_count": len(schedule.excluded),
        "ready_origin_ids": [item.origin_id for item in schedule.ready],
        "excluded_origin_ids": [item.origin_id for item in schedule.excluded],
        "origins": preparation_records,
        "next_stage": "run_locked_praxis_independently_for_each_ready_origin",
        "selection_used_model_or_instability_results": False,
    }
    log_path = Path(document["pilot"]["log_dir"]) / "prepare.log"
    _write_text(
        "MHD 24 m rolling-origin calendar schedule and independent preparation complete.\n"
        f"candidate_origins={len(schedule.candidates)} ready_origins={len(schedule.ready)} "
        f"excluded_origins={len(schedule.excluded)}\n"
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
        "and prepare-log artifacts; excludes this aggregate-carrying summary and the "
        "hash manifest itself"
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
                "path": "outputs/paper2_temporal/rolling_origin_mhd24/prepare_summary.json",
                "reason": "the summary embeds aggregate_sha256; its independently recorded checksum is stored as embedded_aggregate_carrier",
            },
            {
                "path": "manifests/paper2_temporal/rolling_origin_mhd24/preparation_hashes.json",
                "reason": "a hash manifest cannot contain a stable checksum for itself",
            },
        ],
    }
    _write_json(hash_payload, hash_path)
    return prepare_summary


__all__ = [
    "ALLOWED_WRITE_ROOTS",
    "DEFAULT_CONFIG",
    "load_rolling_origin_config",
    "prepare_rolling_origins",
    "read_locked_daily",
]
