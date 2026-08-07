"""Locked PAL 12 m context for the yearly rolling-origin replication.

The accepted MHD rolling-origin implementation is intentionally left untouched.
This module provides PAL-local configuration validation, read-only input gates,
and writers that refuse every path outside ``rolling_origin_pal12``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import yaml

from ....config import FeatureConfig
from ....errors import DataValidationError


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_CONFIG = (
    ROOT / "configs/paper2_temporal/rolling_origin/pal/pal12_yearly.yaml"
)
OUTPUT_ROOT = ROOT / "outputs/paper2_temporal/rolling_origin_pal12"
RESULT_ROOT = ROOT / "results/paper2_temporal/rolling_origin_pal12"
WORK_ROOT = ROOT / "work/paper2_temporal/rolling_origin_pal12"
LOG_ROOT = ROOT / "logs/paper2_temporal/rolling_origin_pal12"
MANIFEST_ROOT = ROOT / "manifests/paper2_temporal/rolling_origin_pal12"
ALLOWED_WRITE_ROOTS = (OUTPUT_ROOT, RESULT_ROOT, WORK_ROOT, LOG_ROOT, MANIFEST_ROOT)

EXPECTED_INPUT_SHA256 = (
    "e8216a0de9ee8dad33758659992b166d09b3462774277243b4f0b14dd2cb1042"
)
EXPECTED_DAILY_LOCK_SHA256 = (
    "5519beea3e347e224eb88c7cd2369a103fdb98d47bee52f674c47b3e46b0674d"
)
EXPECTED_SOURCE_AUDIT_SHA256 = (
    "73fdd9018787aa6607a96610f434ea9b9f2f7518669622a108f3cad44d3d75f3"
)
EXPECTED_SOURCE_SHA256 = (
    "9d226e3a6f96f9a22defdcf341cd0c7f3900fbd2bb90369daaf92bc0a35cd9b8"
)
EXPECTED_SOURCE_PID = "11676/nSJuOm-W-aIt79zzQc0MfzkA"
EXPECTED_PRESERVATION_AUDIT_SHA256 = (
    "a1c44d75acd3619dfc7101310f1840073a8f1ece785cf18e41915cbd004c3634"
)
EXPECTED_PRESERVATION_AUDIT_STAGE = "before_pal_rolling_origin_replication"
EXPECTED_FEATURE_ORDER_SHA256 = (
    "5b45dc65e5edce2990d1b196aa04c175e82f06713d5bcb8584bde70f6252866c"
)
INDEPENDENT_RECONSTRUCTION_ATOL = 1e-9


def _assert_write_path(path: Path) -> None:
    """Reject writes outside the five dedicated PAL rolling namespaces."""

    resolved = path.expanduser().resolve()
    if not any(resolved == root or root in resolved.parents for root in ALLOWED_WRITE_ROOTS):
        raise DataValidationError(
            f"Refusing write outside PAL rolling-origin namespace: {resolved}"
        )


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


def _write_text(value: str, path: Path) -> None:
    _assert_write_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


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
    if candidate.is_absolute():
        return candidate.resolve()
    return (config_path.parent / candidate).resolve()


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
            f"Locked PAL rolling-origin setting {description} must be "
            f"{expected!r}; found {actual!r}."
        )


def load_rolling_origin_config(
    path: str | Path = DEFAULT_CONFIG,
) -> tuple[dict[str, Any], Path]:
    """Load and fail closed on every prespecified PAL replication setting."""

    config_path = Path(path).expanduser().resolve()
    document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema_version") != 1:
        raise DataValidationError("PAL rolling-origin config must use schema_version 1.")
    required_sections = {
        "pilot",
        "source_rules",
        "origin_schedule",
        "readiness",
        "features",
        "target",
        "binarization",
        "baselines",
        "praxis",
        "accepted_primary_cross_check",
        "expected_schedule",
        "analysis",
    }
    missing = required_sections.difference(document)
    if missing:
        raise DataValidationError(f"PAL rolling-origin config lacks: {sorted(missing)}")

    pilot = document["pilot"]
    for key in (
        "input_prepared_daily",
        "daily_input_lock",
        "source_audit",
        "preservation_audit",
        "output_dir",
        "result_dir",
        "work_dir",
        "log_dir",
        "manifest_dir",
    ):
        pilot[key] = str(_resolve_config_path(config_path, str(pilot[key])))

    _require_equal(pilot["station_id"], "PAL", "pilot.station_id")
    _require_equal(pilot["station_name"], "Pallas", "pilot.station_name")
    _require_equal(float(pilot["intake_height_m"]), 12.0, "pilot.intake_height_m")
    _require_equal(int(pilot["random_seed"]), 42, "pilot.random_seed")
    _require_equal(
        str(pilot["input_prepared_daily_sha256"]),
        EXPECTED_INPUT_SHA256,
        "pilot.input_prepared_daily_sha256",
    )
    _require_equal(
        str(pilot["daily_input_lock_sha256"]),
        EXPECTED_DAILY_LOCK_SHA256,
        "pilot.daily_input_lock_sha256",
    )
    _require_equal(
        str(pilot["source_audit_sha256"]),
        EXPECTED_SOURCE_AUDIT_SHA256,
        "pilot.source_audit_sha256",
    )
    _require_equal(
        str(pilot["initial_preservation_audit_sha256"]),
        EXPECTED_PRESERVATION_AUDIT_SHA256,
        "pilot.initial_preservation_audit_sha256",
    )
    _require_equal(
        pilot["required_initial_preservation_audit_stage"],
        EXPECTED_PRESERVATION_AUDIT_STAGE,
        "pilot.required_initial_preservation_audit_stage",
    )
    expected_paths = {
        "input_prepared_daily": ROOT
        / "work/paper2_temporal/pallas_replication/data/prepared_daily.csv",
        "daily_input_lock": ROOT
        / "manifests/paper2_temporal/pallas_replication/daily_input_lock.json",
        "source_audit": ROOT
        / "outputs/paper2_temporal/pallas_replication/daily_source_audit.json",
        "preservation_audit": OUTPUT_ROOT / "preservation_audit.json",
        "output_dir": OUTPUT_ROOT,
        "result_dir": RESULT_ROOT,
        "work_dir": WORK_ROOT,
        "log_dir": LOG_ROOT,
        "manifest_dir": MANIFEST_ROOT,
    }
    for key, expected in expected_paths.items():
        _require_equal(Path(pilot[key]), expected, f"pilot.{key}")

    source = document["source_rules"]
    _require_equal(source["source_identifier"], "co2_pal_surface-insitu_30_allvalid", "source_rules.source_identifier")
    _require_equal(source["source_pid"], EXPECTED_SOURCE_PID, "source_rules.source_pid")
    _require_equal(source["source_sha256"], EXPECTED_SOURCE_SHA256, "source_rules.source_sha256")
    _require_equal(float(source["measurement_height_m"]), 12.0, "source_rules.measurement_height_m")
    _require_equal(list(source["accepted_provider_flags"]), ["R", "U", "O"], "source_rules.accepted_provider_flags")
    _require_equal(bool(source["strict_qc_sensitivity_run"]), False, "source_rules.strict_qc_sensitivity_run")
    _require_equal(int(source["minimum_valid_hours"]), 18, "source_rules.minimum_valid_hours")
    _require_equal(source["interpolation"], "none", "source_rules.interpolation")
    _require_equal(source["smoothing"], "none", "source_rules.smoothing")
    _require_equal(source["detrending"], "none", "source_rules.detrending")
    _require_equal(bool(source["fill_missing_calendar_dates"]), False, "source_rules.fill_missing_calendar_dates")
    _require_equal(bool(source["cross_calendar_gap_features"]), False, "source_rules.cross_calendar_gap_features")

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
    _require_equal(
        tuple(float(value) for value in document["binarization"]["quantiles"]),
        (0.2, 0.4, 0.6, 0.8),
        "binarization.quantiles",
    )
    _require_equal(int(document["features"]["expected_original_feature_count"]), 45, "features.expected_original_feature_count")
    _require_equal(document["features"]["expected_original_feature_order_sha256"], EXPECTED_FEATURE_ORDER_SHA256, "features.expected_original_feature_order_sha256")

    praxis = document["praxis"]
    for key, expected in (
        ("version", "0.0.30"),
        ("maximum_depth", 3),
        ("lambda_reg", 0.01),
        ("epsilon", 0.03),
        ("seed", 42),
        ("maximum_extraction", 10_000),
    ):
        value = float(praxis[key]) if isinstance(expected, float) else praxis[key]
        _require_equal(value, expected, f"praxis.{key}")
    _require_equal(bool(praxis["execution_in_preparation_stage"]), False, "praxis.execution_in_preparation_stage")

    cutoffs = document["analysis"]["decision_rubric"]["material_descriptive_flags"]
    expected_cutoffs = {
        "mean_u_range_strictly_greater_than": 0.08,
        "unstable_proportion_range_strictly_greater_than": 0.10,
        "empirical_function_count_maximum_to_minimum_ratio_strictly_greater_than": 3.0,
        "median_matched_u_spearman_strictly_less_than": 0.80,
        "median_matched_majority_agreement_strictly_less_than": 0.90,
        "adjacent_threshold_changed_proportion_strictly_greater_than": 0.25,
        "adjacent_episode_preservation_strictly_less_than": 0.50,
    }
    for key, expected in expected_cutoffs.items():
        _require_equal(float(cutoffs[key]), expected, f"analysis decision cutoff {key}")
    convergence = document["analysis"]["convergence_audit"]
    _require_equal(list(convergence["deterministic_distributed_extraction_sizes"]), [2500, 5000, 7500, 10000], "analysis.convergence_audit.deterministic_distributed_extraction_sizes")
    _require_equal(list(convergence["subset_comparison_extraction_sizes"]), [7500, 10000], "analysis.convergence_audit.subset_comparison_extraction_sizes")
    _require_equal(convergence["function_count_factor_definition"], "symmetric_maximum_divided_by_minimum", "analysis.convergence_audit.function_count_factor_definition")
    _require_equal(float(convergence["function_count_factor_strictly_greater_than"]), 3.0, "analysis.convergence_audit.function_count_factor_strictly_greater_than")
    _require_equal(bool(convergence["failed_subset_adequacy_primary_decision_eligible"]), False, "analysis.convergence_audit.failed_subset_adequacy_primary_decision_eligible")
    _require_equal(bool(convergence["failed_subset_adequacy_is_implementation_failure"]), False, "analysis.convergence_audit.failed_subset_adequacy_is_implementation_failure")
    _require_equal(int(convergence["minimum_primary_decision_eligible_origins"]), 3, "analysis.convergence_audit.minimum_primary_decision_eligible_origins")
    return document, config_path


# Explicit name for callers that want to emphasize station locality.
load_pal_rolling_origin_config = load_rolling_origin_config


def _require_preservation_gate(document: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    """Require the accepted immutable pre-PAL preservation audit."""

    path = Path(str(document["pilot"]["preservation_audit"]))
    if not path.is_file():
        raise DataValidationError("The PAL rolling-origin preservation audit is absent.")
    actual_sha = _sha256_file(path)
    audit = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(audit, dict) or audit.get("preservation_passed") is not True:
        raise DataValidationError("The PAL rolling-origin preservation gate did not pass.")
    if audit.get("audit_type") != "pal12_rolling_origin_preservation":
        raise DataValidationError("Unexpected PAL rolling-origin preservation audit type.")
    required_stage = str(document["pilot"]["required_initial_preservation_audit_stage"])
    stage = audit.get("audit_stage")
    if stage not in {required_stage, "after_pal_rolling_origin_replication"}:
        raise DataValidationError(
            f"Expected initial or terminal PAL preservation stage; found {stage!r}."
        )
    if stage == required_stage:
        expected_sha = str(document["pilot"]["initial_preservation_audit_sha256"])
        if actual_sha != expected_sha or actual_sha != EXPECTED_PRESERVATION_AUDIT_SHA256:
            raise DataValidationError(
                "The accepted initial PAL rolling-origin preservation audit checksum "
                f"changed: expected {expected_sha}, found {actual_sha}."
            )
    elif audit.get("accepted_artifacts_unchanged") is not True:
        raise DataValidationError("The terminal PAL preservation audit did not preserve accepted artifacts.")
    repository = audit.get("repository", {})
    if not all(
        repository.get(key) is True
        for key in (
            "active_branch_correct",
            "head_matches_accepted",
            "tracked_working_tree_clean",
        )
    ):
        raise DataValidationError("The accepted PAL preservation repository gate is incomplete.")
    return audit, actual_sha


def _strict_boolean(series: pd.Series, description: str) -> pd.Series:
    values = series.astype(str).str.strip().str.lower().map({"true": True, "false": False})
    if values.isna().any():
        raise DataValidationError(f"{description} must contain only explicit booleans.")
    return values.astype(bool)


def read_locked_daily(document: Mapping[str, Any]) -> tuple[pd.DataFrame, str]:
    """Read the checksum-locked accepted PAL full-calendar daily series."""

    path = Path(str(document["pilot"]["input_prepared_daily"]))
    lock_path = Path(str(document["pilot"]["daily_input_lock"]))
    audit_path = Path(str(document["pilot"]["source_audit"]))
    for required, description in (
        (path, "prepared daily series"),
        (lock_path, "daily input lock"),
        (audit_path, "daily source audit"),
    ):
        if not required.is_file():
            raise DataValidationError(f"Locked PAL {description} is absent: {required}")

    actual_sha = _sha256_file(path)
    expected_sha = str(document["pilot"]["input_prepared_daily_sha256"])
    if actual_sha != expected_sha or actual_sha != EXPECTED_INPUT_SHA256:
        raise DataValidationError(
            f"Locked PAL prepared daily checksum mismatch: expected {expected_sha}, "
            f"found {actual_sha}."
        )
    actual_lock_sha = _sha256_file(lock_path)
    if actual_lock_sha != EXPECTED_DAILY_LOCK_SHA256 or actual_lock_sha != str(
        document["pilot"]["daily_input_lock_sha256"]
    ):
        raise DataValidationError("The accepted PAL daily input lock checksum changed.")
    actual_audit_sha = _sha256_file(audit_path)
    if actual_audit_sha != EXPECTED_SOURCE_AUDIT_SHA256 or actual_audit_sha != str(
        document["pilot"]["source_audit_sha256"]
    ):
        raise DataValidationError("The accepted PAL daily source audit checksum changed.")

    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    locked_expectations = {
        "station_code": "PAL",
        "fixed_height_m": 12.0,
        "prepared_daily_rows": 10144,
        "prepared_daily_sha256": EXPECTED_INPUT_SHA256,
        "source_pid": EXPECTED_SOURCE_PID,
        "source_sha256": EXPECTED_SOURCE_SHA256,
        "source_audit_sha256": EXPECTED_SOURCE_AUDIT_SHA256,
    }
    for key, expected in locked_expectations.items():
        _require_equal(lock.get(key), expected, f"daily_input_lock.{key}")
    if Path(str(lock["prepared_daily_path"])).resolve() != path:
        raise DataValidationError("The PAL lock points to a different prepared daily path.")
    if Path(str(lock["source_audit_path"])).resolve() != audit_path:
        raise DataValidationError("The PAL lock points to a different source audit path.")
    source_path = Path(str(lock["source_path"])).resolve()
    if not source_path.is_file() or _sha256_file(source_path) != EXPECTED_SOURCE_SHA256:
        raise DataValidationError("The accepted PAL source object is absent or changed.")

    daily = pd.read_csv(path, parse_dates=["timestamp"])
    if daily["timestamp"].isna().any() or daily["timestamp"].duplicated().any():
        raise DataValidationError("Locked PAL daily timestamps must be present and unique.")
    daily = daily.sort_values("timestamp", kind="stable").set_index("timestamp")
    expected_index = pd.date_range(
        daily.index.min(), daily.index.max(), freq="D", name="timestamp"
    )
    if not daily.index.equals(expected_index):
        raise DataValidationError("Locked PAL daily input omits calendar rows.")
    if len(daily) != 10144 or daily.index.min() != pd.Timestamp("1998-07-01") or daily.index.max() != pd.Timestamp("2026-04-08"):
        raise DataValidationError("Locked PAL full-calendar row count or date range changed.")

    required_columns = {
        "co2",
        "valid_hours",
        "coverage_ratio",
        "intake_height",
        "station_id",
        "is_observed",
        "is_imputed",
        "qc_source_flags",
        "daily_r_count",
        "daily_u_count",
        "daily_o_count",
    }
    missing = required_columns.difference(daily.columns)
    if missing:
        raise DataValidationError(f"Locked PAL daily input lacks: {sorted(missing)}")

    daily["co2"] = pd.to_numeric(daily["co2"], errors="coerce")
    observed = daily["co2"].notna()
    is_observed = _strict_boolean(daily["is_observed"], "PAL is_observed")
    is_imputed = _strict_boolean(daily["is_imputed"], "PAL is_imputed")
    if not observed.equals(is_observed) or is_imputed.any():
        raise DataValidationError("Locked PAL daily input violates observed/no-imputation semantics.")
    daily["is_observed"] = is_observed
    daily["is_imputed"] = is_imputed

    valid_hours = pd.to_numeric(daily["valid_hours"], errors="coerce")
    if valid_hours.isna().any() or not np.equal(valid_hours, np.floor(valid_hours)).all():
        raise DataValidationError("PAL valid_hours must be finite integer counts.")
    if (valid_hours.loc[observed] < 18).any() or (valid_hours.loc[~observed] >= 18).any():
        raise DataValidationError("A PAL day violates the locked 18-hour retention rule.")
    if (valid_hours < 0).any() or (valid_hours > 24).any():
        raise DataValidationError("PAL valid_hours falls outside 0 through 24.")
    daily["valid_hours"] = valid_hours.astype(int)
    coverage = pd.to_numeric(daily["coverage_ratio"], errors="coerce")
    if coverage.isna().any() or not np.allclose(coverage, valid_hours / 24.0, atol=1e-12):
        raise DataValidationError("PAL daily coverage no longer equals valid_hours / 24.")
    daily["coverage_ratio"] = coverage.astype(float)

    heights = pd.to_numeric(daily["intake_height"], errors="coerce")
    if heights.isna().any() or not np.allclose(heights, 12.0):
        raise DataValidationError("Locked PAL daily input contains a non-12 m row.")
    if set(daily["station_id"].dropna().astype(str)) != {"PAL"}:
        raise DataValidationError("Locked PAL daily input is not station PAL only.")
    accepted_flags = set(str(value) for value in document["source_rules"]["accepted_provider_flags"])
    observed_flags = set(daily.loc[observed, "qc_source_flags"].dropna().astype(str))
    if not observed_flags or not observed_flags.issubset(accepted_flags):
        raise DataValidationError(
            f"PAL daily provider flags {sorted(observed_flags)} violate accepted R/U/O."
        )
    final_flags = daily.loc[pd.date_range("2026-04-05", "2026-04-08"), "qc_source_flags"]
    if set(final_flags.astype(str)) != {"U"}:
        raise DataValidationError("The accepted U-flagged PAL endpoint changed.")
    return daily, actual_sha


read_locked_pal_daily = read_locked_daily
require_initial_preservation_gate = _require_preservation_gate


__all__ = [
    "ALLOWED_WRITE_ROOTS",
    "DEFAULT_CONFIG",
    "EXPECTED_FEATURE_ORDER_SHA256",
    "EXPECTED_INPUT_SHA256",
    "EXPECTED_PRESERVATION_AUDIT_SHA256",
    "INDEPENDENT_RECONSTRUCTION_ATOL",
    "LOG_ROOT",
    "MANIFEST_ROOT",
    "OUTPUT_ROOT",
    "RESULT_ROOT",
    "ROOT",
    "WORK_ROOT",
    "load_pal_rolling_origin_config",
    "load_rolling_origin_config",
    "read_locked_daily",
    "read_locked_pal_daily",
    "require_initial_preservation_gate",
]
