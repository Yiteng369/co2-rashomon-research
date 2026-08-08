#!/usr/bin/env python3
"""Isolated robustness revision for the three primary CO2 series.

The workflow is intentionally staged:

``freeze-protocol``
    Inventories and hashes the immutable inputs and analysis rules.  It does
    not parse labels or generate predictions.

``develop-freeze``
    Uses only the already-frozen per-tree validation records to write the
    validation audit and freeze individual-tree competence membership.

``evaluate``
    Verifies both preceding hashes, deterministically refits each available
    MHD PRAXIS set, re-verifies every validation prediction, and only then
    materializes test predictions.  All pre-label predictions are persisted
    and hashed before test labels are loaded.

``report``
    Reads completed tables and both required JUnit XML files and writes the final
    scientific report.  The protocol YAML is never rewritten.

All outputs are isolated under ``results/robustness_revision``.  Existing
baseline and predictive-revision artifacts are read-only and protected by a
recursive SHA-256 snapshot stored in the protocol.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, fields, is_dataclass
from datetime import UTC, datetime
from importlib.metadata import version as distribution_version
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/robustness-revision-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/robustness-revision-cache")

import numpy as np
import pandas as pd
import yaml

from co2_rashomon.errors import DataValidationError

try:
    from scripts import predictive_revision_models as model_helpers
    from scripts import predictive_revision_praxis as predictive_praxis
    from scripts import robustness_revision_metrics as metrics
    from scripts import robustness_revision_praxis as robustness_praxis
    from scripts import run_predictive_performance_revision as predictive_runner
except ModuleNotFoundError as error:  # Direct execution from scripts/.
    if error.name != "scripts":
        raise
    import predictive_revision_models as model_helpers  # type: ignore[no-redef]
    import predictive_revision_praxis as predictive_praxis  # type: ignore[no-redef]
    import robustness_revision_metrics as metrics  # type: ignore[no-redef]
    import robustness_revision_praxis as robustness_praxis  # type: ignore[no-redef]
    import run_predictive_performance_revision as predictive_runner  # type: ignore[no-redef]


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = ROOT / "results" / "robustness_revision"
PROTOCOL_NAME = "robustness_revision_protocol.yaml"
PROTOCOL_HASH_NAME = "robustness_revision_protocol.sha256"
MEMBERSHIP_NAME = "validation_competence_membership_freeze.yaml"
MEMBERSHIP_HASH_NAME = "validation_competence_membership_freeze.sha256"
EVALUATION_MANIFEST_NAME = "evaluation_result_manifest.json"
EVALUATION_MANIFEST_HASH_NAME = "evaluation_result_manifest.sha256"
SCHEMA_VERSION = "robustness-revision-v1"
ATTACHMENT_SHA256 = "eb387f8c8bebb6063b8cd6d30317d3bacf530d2d39a725ed0d1a9acf30a6e3fb"
PREDICTIVE_FREEZE_SHA256 = (
    "0d561e5c9228b649a320c504325c65dcd272aae49373006264bf9bb02f6896e3"
)
RANDOM_SEED = 42
EXPECTED_COMBINED_FUNCTIONS = {"mhd_15m": 920, "mhd_24m": 840}
MATERIAL_BA = 0.020
SUBSTANTIAL_MEAN_U = 0.10
SUBSTANTIAL_UNSTABLE_FRACTION = 0.05
SUBSTANTIAL_MAX_UNANIMOUS = 0.90
COLLAPSE_MEAN_U = 0.05
COLLAPSE_UNSTABLE_FRACTION = 0.01
COLLAPSE_MIN_UNANIMOUS = 0.95
MATERIAL_U_CHANGE = 0.10
MATERIAL_UNSTABLE_CHANGE = 0.10
MIN_MAJORITY_AGREEMENT = 0.90
# Exact nodes observed in the pre-protocol baseline run to fail only because
# their ignored data/generated artifacts are absent.  Never classify an entire
# module as unavailable: a new failure elsewhere in one of these modules must
# remain a real failure.
ARTIFACT_BOUND_TEST_NODES = frozenset(
    {
        "tests.test_external_station::test_external_config_keeps_exact_candidates_and_preregistered_rules",
        "tests.test_external_station::test_current_netcdf_metadata_and_checksums_revalidate_when_dependency_available",
        "tests.test_external_station::test_screening_selects_pallas_only_from_locked_data_criteria",
        "tests.test_external_station::test_pallas_daily_and_supervised_outputs_preserve_locked_rules",
        "tests.test_external_station::test_pallas_binarization_reconstructs_from_training_features_only",
        "tests.test_external_station::test_external_stage_has_no_praxis_outputs",
        "tests.test_mhd_24m_replication::test_epsilon_runs_use_identical_24m_inputs_and_matrices",
        "tests.test_mhd_24m_replication::test_formal_internal_bounds_and_complete_labels_are_explicit",
        "tests.test_mhd_24m_replication::test_prediction_dates_and_path_reconstruction_align",
        "tests.test_pallas_replication::test_primary_daily_series_is_only_pal_12m_and_official_good_flags",
        "tests.test_pallas_replication::test_eighteen_hour_rule_and_no_interpolation",
        "tests.test_pallas_replication::test_calendar_gaps_break_temporal_features",
        "tests.test_pallas_replication::test_binarisation_is_reconstructable_from_pallas_training_only",
        "tests.test_pallas_replication::test_epsilon_runs_use_identical_data_and_matrices",
        "tests.test_pallas_replication::test_bounds_objectives_and_prediction_alignment[run_root0]",
        "tests.test_pallas_replication::test_bounds_objectives_and_prediction_alignment[run_root1]",
        "tests.test_pallas_replication::test_functional_hashes_are_valid_unique_and_deterministically_ordered[run_root0]",
        "tests.test_pallas_replication::test_functional_hashes_are_valid_unique_and_deterministically_ordered[run_root1]",
        "tests.test_pallas_replication::test_pallas_prediction_dates_are_exact_and_point_context_is_complete",
        "tests.test_pallas_replication::test_primary_classification_and_strict_qc_execution_lock",
        "tests.test_pallas_replication::test_frozen_prior_artifacts_were_unchanged",
        "tests.test_pallas_replication::test_primary_freeze_hashes_match_current_files",
        "tests.test_pallas_strict_qc::test_strict_daily_uses_only_r_o_and_records_all_excluded_u",
        "tests.test_pallas_strict_qc::test_eighteen_hour_rule_and_no_imputation_or_gap_filling",
        "tests.test_pallas_strict_qc::test_calendar_gaps_break_features_and_targets_are_observed",
        "tests.test_pallas_strict_qc::test_strict_thresholds_reconstruct_from_strict_training_only",
        "tests.test_pallas_strict_qc::test_epsilon_runs_share_inputs_and_differ_only_as_preregistered",
        "tests.test_pallas_strict_qc::test_bounds_objectives_dates_predictions_and_paths_are_valid[run0]",
        "tests.test_pallas_strict_qc::test_bounds_objectives_dates_predictions_and_paths_are_valid[run1]",
        "tests.test_pallas_strict_qc::test_empirical_function_hashes_are_unique_and_deterministic[run0]",
        "tests.test_pallas_strict_qc::test_empirical_function_hashes_are_unique_and_deterministic[run1]",
        "tests.test_pallas_strict_qc::test_readiness_robustness_and_bootstrap_outputs_are_frozen",
        "tests.test_pallas_strict_qc::test_primary_and_mhd_protected_artifacts_are_unchanged",
        "tests.test_pallas_strict_qc::test_strict_qc_freeze_hashes_match_all_current_artifacts",
        "tests.test_praxis_formal::test_saved_controlled_samples_have_observed_next_calendar_day_targets",
        "tests.test_second_station::test_exact_product_metadata_documents_u_as_a_good_flag",
        "tests.test_second_station::test_selected_daily_file_uses_only_mlh_5m_u_and_no_imputation",
        "tests.test_second_station::test_daily_statistics_reconstruct_exactly_from_valid_hourly_u_rows",
        "tests.test_second_station::test_missing_dates_break_all_lag_and_rolling_windows",
        "tests.test_second_station::test_thresholds_reproduce_from_mlh_training_data_only",
        "tests.test_second_station::test_supervised_dates_labels_and_splits_align_exactly",
        "tests.test_second_station::test_readiness_gate_stopped_before_both_praxis_runs",
        "tests.test_second_station::test_frozen_mhd_outputs_match_the_pre_screening_manifest",
    }
)
ARTIFACT_MISSING_EVIDENCE = (
    "FileNotFoundError",
    "No such file or directory",
    "object is missing:",
)
ARTIFACT_BOUND_TEST_PATHS = {
    "tests.test_external_station::test_external_config_keeps_exact_candidates_and_preregistered_rules": "data/raw/external_station/CBW_127m/co2_cbw_tower-insitu_445_allvalid-127magl.nc",
    "tests.test_external_station::test_current_netcdf_metadata_and_checksums_revalidate_when_dependency_available": "data/raw/external_station/CBW_127m/co2_cbw_tower-insitu_445_allvalid-127magl.nc",
    "tests.test_external_station::test_screening_selects_pallas_only_from_locked_data_criteria": "outputs/external_station/candidate_screening.json",
    "tests.test_external_station::test_pallas_daily_and_supervised_outputs_preserve_locked_rules": "outputs/external_station/PAL_12m/data/daily.csv",
    "tests.test_external_station::test_pallas_binarization_reconstructs_from_training_features_only": "outputs/external_station/PAL_12m/data/features_train.csv",
    "tests.test_external_station::test_external_stage_has_no_praxis_outputs": "outputs/external_station/selection_decision.md",
    "tests.test_mhd_24m_replication::test_epsilon_runs_use_identical_24m_inputs_and_matrices": "outputs/mhd_24m/praxis_epsilon003/data/prepared_daily.csv",
    "tests.test_mhd_24m_replication::test_formal_internal_bounds_and_complete_labels_are_explicit": "outputs/mhd_24m/praxis_epsilon001/boundary_semantics.json",
    "tests.test_mhd_24m_replication::test_prediction_dates_and_path_reconstruction_align": "outputs/mhd_24m/praxis_epsilon001/model_validation.json",
    "tests.test_pallas_replication::test_primary_daily_series_is_only_pal_12m_and_official_good_flags": "data/processed/PAL_12m_daily_replication.csv",
    "tests.test_pallas_replication::test_eighteen_hour_rule_and_no_interpolation": "data/processed/PAL_12m_daily_replication.csv",
    "tests.test_pallas_replication::test_calendar_gaps_break_temporal_features": "outputs/pallas/praxis_epsilon001/data/prepared_daily.csv",
    "tests.test_pallas_replication::test_binarisation_is_reconstructable_from_pallas_training_only": "outputs/pallas/praxis_epsilon001/data/features_train.csv",
    "tests.test_pallas_replication::test_epsilon_runs_use_identical_data_and_matrices": "outputs/pallas/praxis_epsilon001/data/prepared_daily.csv",
    "tests.test_pallas_replication::test_bounds_objectives_and_prediction_alignment[run_root0]": "outputs/pallas/praxis_epsilon001/boundary_semantics.json",
    "tests.test_pallas_replication::test_bounds_objectives_and_prediction_alignment[run_root1]": "outputs/pallas/praxis_epsilon003/boundary_semantics.json",
    "tests.test_pallas_replication::test_functional_hashes_are_valid_unique_and_deterministically_ordered[run_root0]": "outputs/pallas/praxis_epsilon001/functional_equivalence_groups.csv",
    "tests.test_pallas_replication::test_functional_hashes_are_valid_unique_and_deterministically_ordered[run_root1]": "outputs/pallas/praxis_epsilon003/functional_equivalence_groups.csv",
    "tests.test_pallas_replication::test_pallas_prediction_dates_are_exact_and_point_context_is_complete": "outputs/pallas/praxis_epsilon003/data/features_test.csv",
    "tests.test_pallas_replication::test_primary_classification_and_strict_qc_execution_lock": "outputs/pallas/replication_summary.json",
    "tests.test_pallas_replication::test_frozen_prior_artifacts_were_unchanged": "outputs/pallas/frozen_prior_artifact_verification.json",
    "tests.test_pallas_replication::test_primary_freeze_hashes_match_current_files": "outputs/pallas/primary_result_freeze.json",
    "tests.test_pallas_strict_qc::test_strict_daily_uses_only_r_o_and_records_all_excluded_u": "data/processed/PAL_12m_daily_strict_qc.csv",
    "tests.test_pallas_strict_qc::test_eighteen_hour_rule_and_no_imputation_or_gap_filling": "data/processed/PAL_12m_daily_strict_qc.csv",
    "tests.test_pallas_strict_qc::test_calendar_gaps_break_features_and_targets_are_observed": "outputs/pallas_strict_qc/praxis_epsilon001/data/prepared_daily.csv",
    "tests.test_pallas_strict_qc::test_strict_thresholds_reconstruct_from_strict_training_only": "outputs/pallas_strict_qc/praxis_epsilon001/data/features_train.csv",
    "tests.test_pallas_strict_qc::test_epsilon_runs_share_inputs_and_differ_only_as_preregistered": "outputs/pallas_strict_qc/praxis_epsilon001/data/prepared_daily.csv",
    "tests.test_pallas_strict_qc::test_bounds_objectives_dates_predictions_and_paths_are_valid[run0]": "outputs/pallas_strict_qc/praxis_epsilon001/boundary_semantics.json",
    "tests.test_pallas_strict_qc::test_bounds_objectives_dates_predictions_and_paths_are_valid[run1]": "outputs/pallas_strict_qc/praxis_epsilon003/boundary_semantics.json",
    "tests.test_pallas_strict_qc::test_empirical_function_hashes_are_unique_and_deterministic[run0]": "outputs/pallas_strict_qc/praxis_epsilon001/functional_equivalence_groups.csv",
    "tests.test_pallas_strict_qc::test_empirical_function_hashes_are_unique_and_deterministic[run1]": "outputs/pallas_strict_qc/praxis_epsilon003/functional_equivalence_groups.csv",
    "tests.test_pallas_strict_qc::test_readiness_robustness_and_bootstrap_outputs_are_frozen": "outputs/pallas_strict_qc/readiness_audit.json",
    "tests.test_pallas_strict_qc::test_primary_and_mhd_protected_artifacts_are_unchanged": "outputs/pallas_strict_qc/primary_freeze_audit.json",
    "tests.test_pallas_strict_qc::test_strict_qc_freeze_hashes_match_all_current_artifacts": "outputs/pallas_strict_qc/strict_qc_result_freeze.json",
    "tests.test_praxis_formal::test_saved_controlled_samples_have_observed_next_calendar_day_targets": "outputs/praxis_controlled/data/features_train.csv",
    "tests.test_second_station::test_exact_product_metadata_documents_u_as_a_good_flag": "outputs/second_station/flag_semantics_report.json",
    "tests.test_second_station::test_selected_daily_file_uses_only_mlh_5m_u_and_no_imputation": "data/processed/MLH_5m_daily_replication.csv",
    "tests.test_second_station::test_daily_statistics_reconstruct_exactly_from_valid_hourly_u_rows": "data/processed/MLH_5m_daily_replication.csv",
    "tests.test_second_station::test_missing_dates_break_all_lag_and_rolling_windows": "outputs/second_station/MLH_5m/praxis_epsilon001/data/prepared_daily.csv",
    "tests.test_second_station::test_thresholds_reproduce_from_mlh_training_data_only": "outputs/second_station/MLH_5m/praxis_epsilon001/data/features_train.csv",
    "tests.test_second_station::test_supervised_dates_labels_and_splits_align_exactly": "outputs/second_station/MLH_5m/praxis_epsilon001/data/features_train.csv",
    "tests.test_second_station::test_readiness_gate_stopped_before_both_praxis_runs": "outputs/second_station/MLH_5m/praxis_epsilon001/pipeline_summary.json",
    "tests.test_second_station::test_frozen_mhd_outputs_match_the_pre_screening_manifest": "outputs/second_station/frozen_mhd_manifest.json",
}
PAL_UNAVAILABLE_TEST_NODE = (
    "tests.test_robustness_revision_outputs::test_pal_primary_robustness_outputs"
)
if frozenset(ARTIFACT_BOUND_TEST_PATHS) != ARTIFACT_BOUND_TEST_NODES:
    raise RuntimeError("Artifact-bound test-node and path manifests differ.")


@dataclass(frozen=True)
class SeriesSpec:
    series_id: str
    label: str
    height_m: int
    artifact_root: Path
    config_path: Path
    daily_path: Path
    expected_eligible_trees: int
    expected_combined_functions: int
    expected_test_binary_array_sha256: str
    original_reference_model: str


SERIES = (
    SeriesSpec(
        series_id="mhd_15m",
        label="MHD 15 m",
        height_m=15,
        artifact_root=ROOT / "outputs" / "pilot",
        config_path=ROOT / "configs" / "pilot_praxis_formal_full.yaml",
        daily_path=ROOT / "data" / "processed" / "MHD_daily_pilot.csv",
        expected_eligible_trees=9_542,
        expected_combined_functions=920,
        expected_test_binary_array_sha256=(
            "9d8a9bf6f90390252276bca71760a76cc742e220e17b88b6c8c3ad0cf17f767d"
        ),
        original_reference_model="original_greedy_cart_depth3",
    ),
    SeriesSpec(
        series_id="mhd_24m",
        label="MHD 24 m",
        height_m=24,
        artifact_root=ROOT / "outputs" / "mhd_24m" / "praxis_epsilon001",
        config_path=ROOT / "configs" / "mhd_24m_praxis_epsilon003.yaml",
        daily_path=ROOT / "data" / "processed" / "MHD_24m_daily_sensitivity.csv",
        expected_eligible_trees=5_978,
        expected_combined_functions=840,
        expected_test_binary_array_sha256=(
            "cb9342e84d1e7aa165c8443b3438fbcf06fd5e65e19c016b483185b4c7af6e12"
        ),
        original_reference_model="previous_praxis_minimum_objective_tree",
    ),
)


INPUT_ARTIFACTS = {
    "paper1_freeze": ROOT / "manifests" / "paper1_freeze.yaml",
    "mhd_raw": ROOT
    / "data"
    / "raw"
    / "ICOS_ATC_OBSPACK-Europe-L2-2025_MHD_24.0_CTS_CO2.txt",
    "predictive_freeze": ROOT
    / "results"
    / "predictive_performance_revision"
    / "frozen_final_pipeline.yaml",
    "representation_benchmark": ROOT
    / "results"
    / "predictive_performance_revision"
    / "representation_benchmark.csv",
    "threshold_tuning": ROOT
    / "results"
    / "predictive_performance_revision"
    / "threshold_tuning.csv",
    "predictive_final_summary": ROOT
    / "results"
    / "predictive_performance_revision"
    / "final_performance_summary.csv",
    "mhd24_model_adequacy": ROOT
    / "results"
    / "model_adequacy_mhd24"
    / "benchmark_model_performance.csv",
}


PROTECTED_ROOTS = {
    "processed_data": ROOT / "data" / "processed",
    "mhd15_outputs": ROOT / "outputs" / "pilot",
    "mhd24_outputs": ROOT / "outputs" / "mhd_24m",
    "model_adequacy_mhd24": ROOT / "results" / "model_adequacy_mhd24",
    "predictive_performance_revision": ROOT
    / "results"
    / "predictive_performance_revision",
    "manifests": ROOT / "manifests",
}


CODE_PATHS = (
    ROOT / "scripts" / "predictive_revision_models.py",
    ROOT / "scripts" / "predictive_revision_praxis.py",
    ROOT / "scripts" / "run_predictive_performance_revision.py",
    ROOT / "scripts" / "robustness_revision_metrics.py",
    ROOT / "scripts" / "robustness_revision_praxis.py",
    ROOT / "scripts" / "run_robustness_revision.py",
    ROOT / "tests" / "test_robustness_revision_metrics.py",
    ROOT / "tests" / "test_robustness_revision_outputs.py",
)


PAL_REQUIRED = (
    {
        "path": "data/raw/external_station/PAL_12m/co2_pal_surface-insitu_30_allvalid.nc",
        "expected_sha256": (
            "9d226e3a6f96f9a22defdcf341cd0c7f3900fbd2bb90369daaf92bc0a35cd9b8"
        ),
        "required_by": "configs/external_station_screening.yaml:candidates[PAL].netcdf_path",
        "purpose": "authoritative PAL 12 m source object",
    },
    {
        "path": "outputs/external_station/PAL_12m/data/daily.csv",
        "expected_sha256": None,
        "required_by": "configs/pallas_daily.yaml:frozen_screening_daily",
        "purpose": "locked selected-station daily screening product",
    },
    {
        "path": "data/processed/PAL_12m_daily_replication.csv",
        "expected_sha256": (
            "6a82f7da7f4effbadb3720162fabba926569d40ef0a978421e4b8a740d32b72a"
        ),
        "required_by": "configs/pallas_praxis_epsilon003.yaml:data.path",
        "purpose": "prepared primary PAL daily series",
    },
    {
        "path": "outputs/pallas/praxis_epsilon003",
        "expected_sha256": None,
        "required_by": "manifests/paper1_freeze.yaml:local_detailed_freeze_manifests",
        "purpose": "tree predictions, objectives, U, and empirical functions",
    },
    {
        "path": "outputs/pallas/primary_result_freeze.json",
        "expected_sha256": (
            "1ec3dce8d574da9d68ceeaf332aac026453781ee3ce89be6e2d940ab875d25ad"
        ),
        "required_by": "manifests/paper1_freeze.yaml:pallas_primary_manifest_sha256",
        "purpose": "detailed local PAL freeze manifest",
    },
)


def _normalise(value: Any) -> Any:
    if is_dataclass(value):
        return {item.name: _normalise(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _normalise(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_normalise(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _json(value: Any) -> str:
    return json.dumps(
        _normalise(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def relative(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT.resolve()))


def git_value(*arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments], cwd=ROOT, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def tracked_worktree_manifest() -> dict[str, str]:
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    paths = [value for value in result.stdout.decode("utf-8").split("\0") if value]
    manifest: dict[str, str] = {}
    for path_text in paths:
        path = ROOT / path_text
        if not path.is_file():
            raise DataValidationError(f"Tracked repository file is absent: {path_text}")
        manifest[path_text] = sha256_file(path)
    return manifest


def _collect_pytest_node_ids(paths: Sequence[str]) -> list[str]:
    environment = dict(os.environ)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", *paths],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )
    nodes: list[str] = []
    for line in result.stdout.splitlines():
        candidate = line.strip()
        if "::" not in candidate or not candidate.startswith("tests/"):
            continue
        module, suffix = candidate.split("::", maxsplit=1)
        classname = module.removesuffix(".py").replace("/", ".")
        nodes.append(f"{classname}::{suffix}")
    if not nodes or len(nodes) != len(set(nodes)):
        raise DataValidationError("Pytest collection produced no nodes or duplicate nodes.")
    return sorted(nodes)


def directory_manifest(path: Path) -> dict[str, str]:
    if not path.is_dir():
        raise DataValidationError(f"Protected artifact directory is missing: {path}")
    return {
        relative(item): sha256_file(item)
        for item in sorted(path.rglob("*"))
        if item.is_file() and "__pycache__" not in item.parts
    }


def protected_manifests() -> dict[str, dict[str, str]]:
    return {name: directory_manifest(path) for name, path in PROTECTED_ROOTS.items()}


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _atomic_yaml(path: Path, value: Mapping[str, Any]) -> None:
    _atomic_text(
        path,
        yaml.safe_dump(_normalise(value), sort_keys=False, width=120),
    )


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_text(path, json.dumps(_normalise(value), indent=2, sort_keys=True) + "\n")


def _atomic_csv(path: Path, rows: Sequence[Mapping[str, Any]] | pd.DataFrame) -> None:
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    temporary = path.with_name(f".{path.name}.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _hash_sidecar(path: Path, hash_path: Path) -> str:
    digest = sha256_file(path)
    _atomic_text(hash_path, f"{digest}  {path.name}\n")
    return digest


def _read_sidecar(path: Path, hash_path: Path) -> str:
    if not path.is_file() or not hash_path.is_file():
        raise DataValidationError(f"Frozen artifact or hash sidecar is absent: {path}")
    fields_value = hash_path.read_text(encoding="utf-8").strip().split()
    if len(fields_value) < 1 or len(fields_value[0]) != 64:
        raise DataValidationError(f"Malformed SHA-256 sidecar: {hash_path}")
    expected = fields_value[0]
    observed = sha256_file(path)
    if observed != expected:
        raise DataValidationError(f"Immutable artifact changed: {path}")
    return observed


def _predictive_document() -> dict[str, Any]:
    path = INPUT_ARTIFACTS["predictive_freeze"]
    if sha256_file(path) != PREDICTIVE_FREEZE_SHA256:
        raise DataValidationError("The predictive-performance freeze hash changed.")
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if document.get("status") != "frozen_pretest":
        raise DataValidationError("Predictive selection is not a frozen pre-test artifact.")
    return document


def _input_artifact_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, path in INPUT_ARTIFACTS.items():
        if not path.is_file():
            raise DataValidationError(f"Required input artifact is missing: {path}")
        rows.append(
            {
                "name": name,
                "path": relative(path),
                "sha256": sha256_file(path),
                "status": "available_and_hashed",
            }
        )
    for spec in SERIES:
        paths = {
            "config": spec.config_path,
            "daily": spec.daily_path,
            "prepared_daily": spec.artifact_root / "data" / "prepared_daily.csv",
            "features_train": spec.artifact_root / "data" / "features_train.csv",
            "features_validation": spec.artifact_root / "data" / "features_validation.csv",
            "features_test": spec.artifact_root / "data" / "features_test.csv",
            "binary_train": spec.artifact_root / "data" / "binary_train.csv",
            "binary_validation": spec.artifact_root / "data" / "binary_validation.csv",
            "binary_test": spec.artifact_root / "data" / "binary_test.csv",
            "binarization_manifest": spec.artifact_root
            / "metadata"
            / "binarization_manifest.json",
            "split_summary": spec.artifact_root / "metadata" / "split_summary.json",
        }
        for role, path in paths.items():
            if not path.is_file():
                raise DataValidationError(f"Required {spec.label} artifact is missing: {path}")
            rows.append(
                {
                    "name": f"{spec.series_id}_{role}",
                    "path": relative(path),
                    "sha256": sha256_file(path),
                    "status": "available_and_hashed",
                }
            )
    return rows


def _pal_inventory() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in PAL_REQUIRED:
        path = ROOT / str(item["path"])
        status = "present" if path.exists() else "not_present_in_this_checkout_not_verified"
        observed = sha256_file(path) if path.is_file() else None
        rows.append({**item, "status": status, "observed_sha256": observed})
    return rows


def freeze_protocol(output_root: Path) -> str:
    protocol_path = output_root / PROTOCOL_NAME
    hash_path = output_root / PROTOCOL_HASH_NAME
    if protocol_path.exists() or hash_path.exists():
        raise DataValidationError(
            "A robustness protocol already exists; create a versioned output directory "
            "instead of modifying it."
        )
    _predictive_document()
    missing_code = [path for path in CODE_PATHS if not path.is_file()]
    if missing_code:
        raise DataValidationError(f"Protocol code files are missing: {missing_code}")
    pal_rows = _pal_inventory()
    pal_available = all(row["status"] == "present" for row in pal_rows)
    if pal_available:
        raise DataValidationError(
            "PAL artifacts unexpectedly became available. This locked MHD-only implementation "
            "must be versioned and reviewed before PAL calculations are authorized."
        )
    tracked_manifest = tracked_worktree_manifest()
    focused_nodes = _collect_pytest_node_ids(
        (
            "tests/test_robustness_revision_metrics.py",
            "tests/test_robustness_revision_outputs.py",
        )
    )
    full_nodes = _collect_pytest_node_ids(("tests",))
    original_nodes = sorted(set(full_nodes).difference(focused_nodes))
    if not set(focused_nodes).issubset(full_nodes) or len(original_nodes) != 79:
        raise DataValidationError(
            "Frozen pytest collection does not contain the expected 79 original nodes."
        )
    if not ARTIFACT_BOUND_TEST_NODES.issubset(original_nodes):
        raise DataValidationError(
            "Artifact-bound node manifest is not contained in original test collection."
        )

    protocol: dict[str, Any] = {
        "status": "frozen_pretest",
        "schema_version": SCHEMA_VERSION,
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "request_attachment_sha256": ATTACHMENT_SHA256,
        "repository": {
            "absolute_path": str(ROOT.resolve()),
            "branch": git_value("branch", "--show-current"),
            "head": git_value("rev-parse", "HEAD"),
            "origin_main_divergence": git_value(
                "rev-list", "--left-right", "--count", "origin/main...HEAD"
            ),
            "working_tree_porcelain": git_value(
                "status", "--porcelain=v1", "--untracked-files=all"
            ).splitlines(),
            "tracked_worktree_sha256": tracked_manifest,
        },
        "scope": {
            "primary_series": ["MHD 15 m", "MHD 24 m", "PAL 12 m"],
            "available_for_calculation": ["MHD 15 m", "MHD 24 m"],
            "unavailable": ["PAL 12 m"],
            "excluded_stations": ["CRP", "MLH", "CBW", "ZSF", "all other stations"],
            "target": "next-day CO2 increase; unchanged",
            "external_predictors": "none",
        },
        "software": {
            "python": sys.version.split()[0],
            "tree_praxis": predictive_praxis.PINNED_PRAXIS_VERSION,
            "numpy": distribution_version("numpy"),
            "pandas": distribution_version("pandas"),
            "scikit_learn": distribution_version("scikit-learn"),
            "scipy": distribution_version("scipy"),
            "random_seed": RANDOM_SEED,
            "code_sha256": {
                relative(path): sha256_file(path) for path in CODE_PATHS
            },
        },
        "input_artifacts": _input_artifact_rows(),
        "protected_original_artifact_manifests": protected_manifests(),
        "prediction_artifact_reuse": {
            "validation_objectives_and_metrics": (
                "reused from results/predictive_performance_revision/"
                "frozen_final_pipeline.yaml"
            ),
            "complete_tree_prediction_matrices": (
                "not present in this checkout and therefore not verified; one deterministic "
                "fixed PRAXIS refit per available MHD series is authorized after competence "
                "membership is frozen"
            ),
            "predictive_freeze_sha256": PREDICTIVE_FREEZE_SHA256,
        },
        "datasets": {
            spec.series_id: {
                "label": spec.label,
                "height_m": spec.height_m,
                "artifact_root": relative(spec.artifact_root),
                "config": relative(spec.config_path),
                "prepared_daily": relative(
                    spec.artifact_root / "data" / "prepared_daily.csv"
                ),
                "eligible_and_extracted_tree_count_expected": spec.expected_eligible_trees,
                "combined_empirical_function_count_historical": (
                    spec.expected_combined_functions
                ),
                "test_binary_array_sha256_from_prior_freeze": (
                    spec.expected_test_binary_array_sha256
                ),
                "extraction_scope": "complete eligible set",
            }
            for spec in SERIES
        },
        "pal_handling": {
            "status": "NOT RUN — PAL INPUT/ARTIFACT MISSING",
            "required_components": pal_rows,
            "rule": (
                "Do not substitute another station or source. Continue MHD analyses and count "
                "PAL checks as unavailable_artifact_bound, never passed."
            ),
        },
        "competence": {
            "selection_unit": "individual eligible/extracted tree",
            "deltas": list(metrics.COMPETENCE_DELTAS),
            "membership": "BA_val >= best_BA_val - delta; inclusive; tolerance 1e-12",
            "membership_inputs": "validation labels and validation predictions only",
            "post_freeze_test_deduplication": "exact complete test prediction bytes",
            "weighting": "one equal vote per retained unique test prediction function",
        },
        "weighting_schemes": {
            "A": "exact concatenated validation+test signature; equal function weight",
            "B": "exact test-only signature; equal function weight",
            "C": "one equal vote per extracted tree; no functional deduplication",
            "grouping_inputs": "predictions only; never labels",
            "representative": "first tree in original PRAXIS index order",
        },
        "vote_metrics": {
            "p_i": "arithmetic fraction of voting units predicting class 1",
            "u_i": "4*p_i*(1-p_i)",
            "majority": "class 1 when p_i >= 0.5",
            "unstable": "strict U > 0.50",
            "unanimous": "p_i exactly 0 or 1",
            "balanced_accuracy": "mean of class-0 specificity and class-1 sensitivity",
            "f1": "positive class; zero when denominator is zero",
            "mcc": "zero when its denominator is zero",
            "spearman": "average ranks; NA when either vector is constant",
            "jaccard": "intersection/union; 1.0 when both unstable sets are empty",
        },
        "model_adequacy": {
            "majority": "training-label mode",
            "persistence": "co2_change_1 > 0",
            "logistic_random_forest_gradient_boosting": (
                "reuse predictive-revision CV winners, validation thresholds, and the "
                "validation-selected representation; deterministic refit only, with no new "
                "search or test-based selection"
            ),
            "existing_mhd24_adequacy_artifact": (
                "results/model_adequacy_mhd24/benchmark_model_performance.csv is retained "
                "as contextual prior evidence; it used a different continuous-only benchmark "
                "configuration and is not silently mixed into the standardized two-series table"
            ),
            "gradient_boosting_family": "sklearn GradientBoostingClassifier only",
            "cart": (
                "original continuous greedy CART, depth=3, min_samples_leaf=1, threshold/predict "
                "rule unchanged"
            ),
            "praxis_minimum": "tree ID 0; smallest ID among minimum-objective ties",
            "full_vote": "scheme A equal-function vote over the full epsilon=0.03 tree set",
            "test_selection": "none",
        },
        "bootstrap": {
            "method": (
                "paired forward moving calendar blocks; blocks start at every observed test date "
                "and contain dates in [start,start+30 days); concatenate sampled blocks and "
                "truncate to n test dates"
            ),
            "block_days": metrics.BOOTSTRAP_BLOCK_DAYS,
            "requested_replicates": metrics.BOOTSTRAP_REPLICATES,
            "seed": metrics.DEFAULT_RANDOM_SEED,
            "pairing": "one pre-generated sampled-index plan per series shared by all model pairs",
            "one_class_policy": metrics.SINGLE_CLASS_BOOTSTRAP_POLICY,
            "interval": "2.5th and 97.5th percentiles of valid paired BA differences",
            "clear_material_advantage": (
                "observed BA(A)-BA(B) >= 0.020 and paired 2.5th percentile > 0"
            ),
        },
        "optional_seed_sensitivity": {
            **asdict(robustness_praxis.PRAXIS_SEED_SEMANTICS),
            "series": "MHD 24 m only",
            "expected_runtime_if_redundantly_run": (
                "about 0.2 minutes per MHD24 refit based on the prior verified local run; "
                "not executed because the seed is outside PRAXIS.fit"
            ),
            "resource_guard_if_applicable": {
                "peak_memory_budget_gib": 2,
                "available_machine_memory_gib_at_freeze": 24,
                "new_storage_budget_mib": 100,
                "available_disk_gib_at_freeze": 83,
            },
            "existing_arrays_reusable": False,
            "decision": "NOT RUN — SEED DOES NOT AFFECT PRAXIS REPRESENTATION",
        },
        "classification_rules": {
            "material_ba": MATERIAL_BA,
            "substantial_multiplicity": (
                "at least 2 voting functions, mean U >= 0.10, and either fraction U>0.50 "
                ">=0.05 or unanimous fraction <=0.90"
            ),
            "multiplicity_collapse": (
                "one voting function, or jointly mean U<0.05, fraction U>0.50<0.01, "
                "and unanimous fraction>0.95"
            ),
            "material_sensitivity": (
                "absolute mean-U change >=0.10, absolute unstable-fraction change >=0.10, "
                "or majority agreement <0.90"
            ),
            "A": (
                "no clear flexible-model advantage; substantial multiplicity at every delta "
                "and weighting; no material competence/weighting sensitivity in any available "
                "series"
            ),
            "C": (
                "a clear flexible-model advantage over the primary full equal-function vote, "
                "or multiplicity collapse at delta 0.02/0.03 or under test-only/equal-tree "
                "weighting in any available series; flexible versus one minimum-objective tree "
                "alone is supporting evidence and cannot trigger C"
            ),
            "B": "all remaining cases, including narrow-delta or weighting sensitivity",
        },
        "stopping_rules": [
            "No new hyperparameter grids or models.",
            "No selection using MHD test labels or metrics.",
            "No target, feature, preprocessing, split, or 30-day purge change.",
            "No PAL calculation while any exact PAL component is missing.",
            "No PRAXIS seed runs when the audited seed is inoperative.",
            "No depth-4 Rashomon construction, rolling origin, manuscript rewrite, merge, or push.",
            "Do not overwrite original baseline or completed revision outputs.",
        ],
        "test_access_barrier": {
            "protocol_first": True,
            "validation_membership_freeze_required_before_test_prediction": True,
            "test_labels_loaded_only_after_all_prelabel_predictions_are_persisted_and_hashed": True,
            "historical_test_exposure_acknowledged": True,
        },
        "test_accounting": {
            "focused_node_ids": focused_nodes,
            "full_node_ids": full_nodes,
            "original_node_ids": original_nodes,
            "artifact_bound_node_to_missing_path": dict(
                sorted(ARTIFACT_BOUND_TEST_PATHS.items())
            ),
            "explicit_pal_unavailable_node": PAL_UNAVAILABLE_TEST_NODE,
            "classification_rule": (
                "exact frozen node ID plus its exact frozen absent path in the failure/error; "
                "only the exact PAL unavailable node may use the explicit tagged skip; all "
                "other failures, errors, and skips remain unadjusted"
            ),
            "prefreeze_original_suite": {
                "tests": 79,
                "passed": 36,
                "missing_artifact_failures": 39,
                "missing_artifact_errors": 4,
                "command": (
                    ".venv/bin/pytest tests --ignore=tests/test_robustness_revision_metrics.py "
                    "--ignore=tests/test_robustness_revision_outputs.py"
                ),
            },
        },
    }
    _atomic_yaml(protocol_path, protocol)
    digest = _hash_sidecar(protocol_path, hash_path)
    print(f"Frozen robustness protocol: {protocol_path}")
    print(f"Protocol SHA-256: {digest}")
    return digest


def verify_protocol(output_root: Path) -> tuple[dict[str, Any], str]:
    protocol_path = output_root / PROTOCOL_NAME
    digest = _read_sidecar(protocol_path, output_root / PROTOCOL_HASH_NAME)
    document = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
    if document.get("status") != "frozen_pretest" or document.get(
        "schema_version"
    ) != SCHEMA_VERSION:
        raise DataValidationError("Robustness protocol status/schema is invalid.")
    if document["repository"]["head"] != git_value("rev-parse", "HEAD"):
        raise DataValidationError("Git HEAD differs from the frozen robustness protocol.")
    if document["repository"]["tracked_worktree_sha256"] != tracked_worktree_manifest():
        raise DataValidationError("A tracked repository file changed after protocol freeze.")
    if document["software"]["python"] != sys.version.split()[0] or document[
        "software"
    ]["tree_praxis"] != distribution_version("tree-praxis"):
        raise DataValidationError("Python or tree-praxis changed after protocol freeze.")
    for protocol_name, distribution_name in (
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("scikit_learn", "scikit-learn"),
        ("scipy", "scipy"),
    ):
        if document["software"][protocol_name] != distribution_version(
            distribution_name
        ):
            raise DataValidationError(
                f"Scientific dependency changed after freeze: {distribution_name}."
            )
    for path_text, expected in document["software"]["code_sha256"].items():
        path = ROOT / path_text
        if not path.is_file() or sha256_file(path) != expected:
            raise DataValidationError(f"Frozen analysis code changed: {path_text}")
    for row in document["input_artifacts"]:
        path = ROOT / row["path"]
        if not path.is_file() or sha256_file(path) != row["sha256"]:
            raise DataValidationError(f"Frozen input artifact changed: {row['path']}")
    if document["pal_handling"]["required_components"] != _pal_inventory():
        raise DataValidationError("PAL availability changed after protocol freeze.")
    verify_protected_artifacts(document)
    return document, digest


def verify_protected_artifacts(protocol: Mapping[str, Any]) -> None:
    observed = protected_manifests()
    expected = protocol["protected_original_artifact_manifests"]
    if observed != expected:
        changed = [name for name in sorted(set(observed) | set(expected)) if observed.get(name) != expected.get(name)]
        raise DataValidationError(
            f"Original baseline/revision artifact manifests changed: {changed}"
        )


def _tree_rows_and_membership(
    spec: SeriesSpec, station_freeze: Mapping[str, Any], protocol_sha: str
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    frozen = predictive_runner._frozen_praxis_from_dict(  # noqa: SLF001
        station_freeze["selected_sparse_full_validation_state"]
    )
    if not frozen.tree_records:
        raise DataValidationError(f"{spec.label} has no frozen validation tree records.")
    scores = np.asarray(
        [record.metrics.balanced_accuracy for record in frozen.tree_records], dtype=float
    )
    objectives = np.asarray([record.objective for record in frozen.tree_records], dtype=float)
    minimum_objective = float(np.min(objectives))
    minimum_records = [
        record for record in frozen.tree_records if record.objective == minimum_objective
    ]
    minimum_record = min(minimum_records, key=lambda record: record.tree_id)
    best_position = int(np.argmax(scores))
    best_record = frozen.tree_records[best_position]
    tree_rows = [
        {
            "schema_version": SCHEMA_VERSION,
            "protocol_sha256": protocol_sha,
            "series": spec.series_id,
            "series_label": spec.label,
            "height_m": spec.height_m,
            "availability_status": "available",
            "extraction_scope": "complete eligible set",
            "tree_id": record.tree_id,
            "objective": record.objective,
            "normalized_objective": record.normalized_objective,
            "validation_accuracy": record.metrics.accuracy,
            "validation_balanced_accuracy": record.metrics.balanced_accuracy,
            "validation_f1": record.metrics.f1,
            "validation_mcc": record.metrics.mcc,
            "validation_true_negative": record.metrics.true_negative,
            "validation_false_positive": record.metrics.false_positive,
            "validation_false_negative": record.metrics.false_negative,
            "validation_true_positive": record.metrics.true_positive,
            "validation_prediction_sha256": record.validation_prediction_sha256,
        }
        for record in frozen.tree_records
    ]
    quantiles = np.quantile(scores, [0.05, 0.25, 0.75, 0.95], method="linear")
    summary = {
        "schema_version": SCHEMA_VERSION,
        "protocol_sha256": protocol_sha,
        "series": spec.series_id,
        "series_label": spec.label,
        "height_m": spec.height_m,
        "availability_status": "available",
        "extraction_scope": "complete eligible set",
        "represented_tree_count": frozen.counts.represented_tree_count,
        "eligible_tree_count": frozen.counts.eligible_tree_count,
        "extracted_tree_count": len(frozen.tree_records),
        "historical_expected_eligible_extracted_tree_count": (
            spec.expected_eligible_trees
        ),
        "historical_tree_count_discrepancy": (
            len(frozen.tree_records) != spec.expected_eligible_trees
            or frozen.counts.eligible_tree_count != spec.expected_eligible_trees
        ),
        "validation_distinct_prediction_signatures": len(
            frozen.full_validation_signature_groups
        ),
        "validation_ba_mean": float(np.mean(scores)),
        "validation_ba_median": float(np.median(scores)),
        "validation_ba_population_sd": float(np.std(scores, ddof=0)),
        "validation_ba_minimum": float(np.min(scores)),
        "validation_ba_p05": float(quantiles[0]),
        "validation_ba_p25": float(quantiles[1]),
        "validation_ba_p75": float(quantiles[2]),
        "validation_ba_p95": float(quantiles[3]),
        "validation_ba_maximum": float(np.max(scores)),
        "spearman_objective_vs_validation_ba": metrics.spearman_rank_correlation(
            objectives, scores
        ),
        "minimum_objective": frozen.counts.minimum_objective,
        "minimum_objective_tree_count": frozen.counts.minimum_objective_tree_count,
        "reported_minimum_tree_id": minimum_record.tree_id,
        "minimum_objective_tree_validation_ba": (
            minimum_record.metrics.balanced_accuracy
        ),
        "best_validation_tree_id": best_record.tree_id,
        "best_validation_ba": float(np.max(scores)),
        "quantile_method": "linear",
    }
    best = float(np.max(scores))
    subsets = []
    for delta in metrics.COMPETENCE_DELTAS:
        positions = tuple(
            int(value) for value in np.flatnonzero(scores >= best - delta - 1e-12)
        )
        ids = tuple(frozen.tree_records[position].tree_id for position in positions)
        retained = scores[np.asarray(positions, dtype=int)]
        subsets.append(
            {
                "delta": delta,
                "validation_ba_cutoff": best - delta,
                "member_positions": list(positions),
                "member_tree_ids": list(ids),
                "member_tree_ids_sha256": sha256_json(ids),
                "retained_tree_count": len(ids),
                "minimum_retained_validation_ba": float(np.min(retained)),
                "mean_retained_validation_ba": float(np.mean(retained)),
            }
        )
    for narrower, wider in zip(subsets, subsets[1:], strict=False):
        if not set(narrower["member_tree_ids"]).issubset(wider["member_tree_ids"]):
            raise DataValidationError("Validation competence subsets are not nested.")
    membership = {
        "series": spec.series_id,
        "series_label": spec.label,
        "height_m": spec.height_m,
        "protocol_sha256": protocol_sha,
        "predictive_freeze_sha256": PREDICTIVE_FREEZE_SHA256,
        "frozen_validation_state_sha256": (
            robustness_praxis.frozen_validation_state_sha256(frozen)
        ),
        "tree_ids": list(frozen.original_tree_ids),
        "tree_ids_sha256": sha256_json(frozen.original_tree_ids),
        "tree_validation_balanced_accuracy_sha256": sha256_json(scores.tolist()),
        "validation_labels_array_sha256": frozen.validation_labels_sha256,
        "validation_prediction_hashes_sha256": sha256_json(
            [record.validation_prediction_sha256 for record in frozen.tree_records]
        ),
        "best_validation_balanced_accuracy": best,
        "membership_rule": "BA_val >= best_BA_val - delta; tolerance=1e-12",
        "subsets": subsets,
        "test_predictions_accessed": False,
        "test_labels_accessed": False,
    }
    return tree_rows, summary, membership


def _timestamp_span(path: Path) -> tuple[int, str, str]:
    """Read only split timestamps; never inspect the target column."""

    frame = pd.read_csv(path, usecols=["timestamp"], parse_dates=["timestamp"])
    index = pd.DatetimeIndex(frame["timestamp"])
    if len(index) < 1 or index.hasnans or index.has_duplicates:
        raise DataValidationError(f"Invalid timestamp inventory source: {path}")
    if not index.is_monotonic_increasing:
        raise DataValidationError(f"Non-chronological timestamp inventory source: {path}")
    return len(index), index.min().date().isoformat(), index.max().date().isoformat()


def _primary_series_inventory(
    *,
    protocol_sha: str,
    predictive: Mapping[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in SERIES:
        station = predictive["stations"][spec.series_id]
        frozen = predictive_runner._frozen_praxis_from_dict(  # noqa: SLF001
            station["selected_sparse_full_validation_state"]
        )
        spans = {
            split: _timestamp_span(
                spec.artifact_root / "data" / f"features_{split}.csv"
            )
            for split in ("train", "validation", "test")
        }
        prior_adequacy = (
            "results/model_adequacy_mhd24/benchmark_model_performance.csv"
            if spec.series_id == "mhd_24m"
            else "outputs/pilot/tables/model_performance.csv"
        )
        prior_u = (
            "aggregate only: results/model_adequacy_mhd24/competence_subset_summary.csv; "
            "complete date-level original U absent"
            if spec.series_id == "mhd_24m"
            else "not present in this checkout and therefore not verified"
        )
        rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "protocol_sha256": protocol_sha,
                "series": spec.series_id,
                "series_label": spec.label,
                "height_m": spec.height_m,
                "availability_status": "available",
                "prepared_dataset": relative(
                    spec.artifact_root / "data" / "prepared_daily.csv"
                ),
                "prepared_dataset_sha256": sha256_file(
                    spec.artifact_root / "data" / "prepared_daily.csv"
                ),
                "train_date_source": relative(
                    spec.artifact_root / "data" / "features_train.csv"
                ),
                "train_label_source": (
                    relative(spec.artifact_root / "data" / "features_train.csv")
                    + ":target"
                ),
                "train_count": spans["train"][0],
                "train_start": spans["train"][1],
                "train_end": spans["train"][2],
                "validation_date_source": relative(
                    spec.artifact_root / "data" / "features_validation.csv"
                ),
                "validation_label_source": (
                    relative(spec.artifact_root / "data" / "features_validation.csv")
                    + ":target"
                ),
                "validation_count": spans["validation"][0],
                "validation_start": spans["validation"][1],
                "validation_end": spans["validation"][2],
                "test_date_source": relative(
                    spec.artifact_root / "data" / "features_test.csv"
                ),
                "test_label_source": (
                    relative(spec.artifact_root / "data" / "features_test.csv")
                    + ":target (path inventoried; values not read during develop-freeze)"
                ),
                "test_count": spans["test"][0],
                "test_start": spans["test"][1],
                "test_end": spans["test"][2],
                "eligible_extracted_metadata_source": (
                    "results/predictive_performance_revision/frozen_final_pipeline.yaml:"
                    f"stations.{spec.series_id}.selected_sparse_full_validation_state"
                ),
                "objective_values_source": (
                    "results/predictive_performance_revision/frozen_final_pipeline.yaml:"
                    f"stations.{spec.series_id}.selected_sparse_full_validation_state.tree_records"
                ),
                "represented_tree_count": frozen.counts.represented_tree_count,
                "eligible_tree_count": frozen.counts.eligible_tree_count,
                "extracted_tree_count": len(frozen.tree_records),
                "historical_expected_eligible_extracted_tree_count": (
                    spec.expected_eligible_trees
                ),
                "historical_tree_count_discrepancy": (
                    frozen.counts.eligible_tree_count != spec.expected_eligible_trees
                    or len(frozen.tree_records) != spec.expected_eligible_trees
                ),
                "extraction_scope": "complete eligible set",
                "validation_prediction_arrays": (
                    "complete arrays not present in this checkout and therefore not verified; "
                    "per-tree validation hashes and metrics are frozen in the metadata source"
                ),
                "test_prediction_arrays": (
                    "not present in this checkout and therefore not verified before evaluation; "
                    "one fixed deterministic refit is authorized after membership freeze"
                ),
                "original_combined_function_signatures": (
                    "complete signatures/member lists not present in this checkout and therefore "
                    "not verified; historical count is reference scale only"
                ),
                "historical_expected_combined_function_count": (
                    spec.expected_combined_functions
                ),
                "original_full_set_u": prior_u,
                "original_majority_predictions": (
                    "complete date-level vector not present in this checkout and therefore not "
                    "verified"
                ),
                "original_reported_metrics": (
                    prior_adequacy
                    + "; results/predictive_performance_revision/"
                    "final_performance_summary.csv"
                ),
            }
        )
    rows.append(
        {
            "schema_version": SCHEMA_VERSION,
            "protocol_sha256": protocol_sha,
            "series": "pal_12m",
            "series_label": "PAL 12 m",
            "height_m": 12,
            "availability_status": "NOT RUN — PAL INPUT/ARTIFACT MISSING",
            "prepared_dataset": "data/processed/PAL_12m_daily_replication.csv",
            "historical_expected_eligible_extracted_tree_count": 10_000,
            "historical_expected_combined_function_count": 2_171,
            "historical_tree_count_discrepancy": np.nan,
            "extraction_scope": "deterministic distributed extraction; unavailable",
            "eligible_extracted_metadata_source": (
                "outputs/pallas/praxis_epsilon003 (not present in this checkout and "
                "therefore not verified)"
            ),
            "validation_prediction_arrays": "NOT RUN — PAL INPUT/ARTIFACT MISSING",
            "test_prediction_arrays": "NOT RUN — PAL INPUT/ARTIFACT MISSING",
            "objective_values_source": "NOT RUN — PAL INPUT/ARTIFACT MISSING",
            "original_combined_function_signatures": (
                "NOT RUN — PAL INPUT/ARTIFACT MISSING"
            ),
            "original_full_set_u": "NOT RUN — PAL INPUT/ARTIFACT MISSING",
            "original_majority_predictions": "NOT RUN — PAL INPUT/ARTIFACT MISSING",
            "original_reported_metrics": "NOT RUN — PAL INPUT/ARTIFACT MISSING",
            "required_components_json": _json(_pal_inventory()),
        }
    )
    return rows


def develop_and_freeze(output_root: Path) -> str:
    protocol, protocol_sha = verify_protocol(output_root)
    membership_path = output_root / MEMBERSHIP_NAME
    membership_hash_path = output_root / MEMBERSHIP_HASH_NAME
    output_paths = (
        output_root / "tree_validation_performance.csv",
        output_root / "validation_performance_summary.csv",
        output_root / "primary_series_artifact_inventory.csv",
        membership_path,
        membership_hash_path,
    )
    if any(path.exists() for path in output_paths):
        raise DataValidationError(
            "Validation audit/membership freeze already exists; refusing an overwrite."
        )
    predictive = _predictive_document()
    all_tree_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    membership_series: dict[str, Any] = {}
    for spec in SERIES:
        station = predictive["stations"][spec.series_id]
        tree_rows, summary, membership = _tree_rows_and_membership(
            spec, station, protocol_sha
        )
        all_tree_rows.extend(tree_rows)
        summary_rows.append(summary)
        membership_series[spec.series_id] = membership
    summary_rows.append(
        {
            "schema_version": SCHEMA_VERSION,
            "protocol_sha256": protocol_sha,
            "series": "pal_12m",
            "series_label": "PAL 12 m",
            "height_m": 12,
            "availability_status": "NOT RUN — PAL INPUT/ARTIFACT MISSING",
            "extraction_scope": "unavailable",
        }
    )
    tree_path = output_root / "tree_validation_performance.csv"
    summary_path = output_root / "validation_performance_summary.csv"
    inventory_path = output_root / "primary_series_artifact_inventory.csv"
    _atomic_csv(tree_path, all_tree_rows)
    _atomic_csv(summary_path, summary_rows)
    _atomic_csv(
        inventory_path,
        _primary_series_inventory(protocol_sha=protocol_sha, predictive=predictive),
    )
    membership_document = {
        "status": "frozen_validation_only_before_test_prediction",
        "schema_version": SCHEMA_VERSION,
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "protocol_sha256": protocol_sha,
        "source_tree_validation_csv": relative(tree_path),
        "source_tree_validation_csv_sha256": sha256_file(tree_path),
        "source_artifact_inventory_csv": relative(inventory_path),
        "source_artifact_inventory_csv_sha256": sha256_file(inventory_path),
        "selection_has_test_parameter": False,
        "test_predictions_accessed": False,
        "test_labels_accessed": False,
        "series": membership_series,
        "pal_status": protocol["pal_handling"]["status"],
    }
    _atomic_yaml(membership_path, membership_document)
    digest = _hash_sidecar(membership_path, membership_hash_path)
    print(f"Frozen validation-only membership: {membership_path}")
    print(f"Membership SHA-256: {digest}")
    return digest


def verify_membership(
    output_root: Path, protocol_sha: str
) -> tuple[dict[str, Any], str]:
    path = output_root / MEMBERSHIP_NAME
    digest = _read_sidecar(path, output_root / MEMBERSHIP_HASH_NAME)
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if document.get("status") != "frozen_validation_only_before_test_prediction":
        raise DataValidationError("Competence membership is not frozen.")
    if document.get("protocol_sha256") != protocol_sha:
        raise DataValidationError("Competence membership references another protocol.")
    if document.get("test_predictions_accessed") is not False or document.get(
        "test_labels_accessed"
    ) is not False:
        raise DataValidationError("Competence membership contains pre-freeze test access.")
    tree_path = ROOT / document["source_tree_validation_csv"]
    if sha256_file(tree_path) != document["source_tree_validation_csv_sha256"]:
        raise DataValidationError("The pre-test tree validation table changed.")
    inventory_path = ROOT / document["source_artifact_inventory_csv"]
    if sha256_file(inventory_path) != document["source_artifact_inventory_csv_sha256"]:
        raise DataValidationError("The pre-test primary-series inventory changed.")
    return document, digest


def _read_test_predictors(
    spec: SeriesSpec, station_freeze: Mapping[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    continuous_columns = [str(value) for value in station_freeze["continuous_columns"]]
    binary_columns = [str(value) for value in station_freeze["binary_columns"]]
    continuous = pd.read_csv(
        spec.artifact_root / "data" / "features_test.csv",
        usecols=["timestamp", *continuous_columns],
        parse_dates=["timestamp"],
    ).set_index("timestamp")
    binary = pd.read_csv(
        spec.artifact_root / "data" / "binary_test.csv",
        usecols=["timestamp", *binary_columns],
        parse_dates=["timestamp"],
    ).set_index("timestamp")
    continuous.index = pd.DatetimeIndex(continuous.index, name="timestamp")
    binary.index = pd.DatetimeIndex(binary.index, name="timestamp")
    if not continuous.index.equals(binary.index):
        raise DataValidationError(f"{spec.label} test predictor dates are misaligned.")
    if list(continuous.columns) != continuous_columns or list(binary.columns) != binary_columns:
        raise DataValidationError(f"{spec.label} test predictor columns changed.")
    if not set(np.unique(binary.to_numpy()).tolist()).issubset({0, 1}):
        raise DataValidationError(f"{spec.label} binary test predictors are invalid.")
    return continuous, binary.astype(np.uint8)


def _read_test_labels(spec: SeriesSpec, expected_index: pd.DatetimeIndex) -> pd.Series:
    frame = pd.read_csv(
        spec.artifact_root / "data" / "features_test.csv",
        usecols=["timestamp", "target"],
        parse_dates=["timestamp"],
    ).set_index("timestamp")
    frame.index = pd.DatetimeIndex(frame.index, name="timestamp")
    if not frame.index.equals(expected_index):
        raise DataValidationError(f"{spec.label} test label dates changed.")
    labels = frame["target"].astype(np.uint8)
    if set(labels.unique()) != {0, 1}:
        raise DataValidationError(f"{spec.label} test labels lack both classes.")
    return labels


def _metric_dict(truth: Sequence[int], prediction: Sequence[int]) -> dict[str, Any]:
    return metrics.binary_classification_metrics(truth, prediction).as_dict()


def _selected_family_row(
    series_id: str,
    family: str,
    representation: pd.DataFrame,
    thresholds: pd.DataFrame,
) -> dict[str, Any]:
    base = representation[
        (representation["series"] == series_id) & (representation["model"] == family)
    ].copy()
    tuned = thresholds[
        (thresholds["series"] == series_id) & (thresholds["model"] == family)
    ].copy()
    joined = base.merge(
        tuned[
            [
                "series",
                "representation",
                "model",
                "selected_threshold",
                "tuned_validation_accuracy",
                "tuned_validation_balanced_accuracy",
                "tuned_validation_f1",
                "tuned_validation_mcc",
            ]
        ],
        on=["series", "representation", "model"],
        validate="one_to_one",
    )
    if len(joined) != 2:
        raise DataValidationError(f"Expected two frozen representations for {series_id}/{family}.")
    joined["representation_tie_rank"] = joined["representation"].map(
        {"continuous": 0, "binary": 1}
    )
    selected = joined.sort_values(
        [
            "tuned_validation_balanced_accuracy",
            "cv_mean_balanced_accuracy",
            "representation_tie_rank",
        ],
        ascending=[False, False, True],
        kind="mergesort",
    ).iloc[0]
    return selected.to_dict()


def _fit_frozen_family(
    *,
    row: Mapping[str, Any],
    data: model_helpers.DevelopmentData,
    continuous_test: pd.DataFrame,
    binary_test: pd.DataFrame,
) -> dict[str, Any]:
    family = str(row["model"])
    representation = str(row["representation"])
    parameters = json.loads(str(row["selected_hyperparameters_json"]))
    x_train, x_validation = model_helpers.representation_outer_matrices(
        data, representation
    )
    x_test = continuous_test if representation == "continuous" else binary_test
    estimator = model_helpers.make_estimator(family, parameters)
    estimator.fit(x_train, data.y_train.to_numpy(dtype=np.uint8))
    validation_scores = model_helpers.positive_class_probability(estimator, x_validation)
    test_scores = model_helpers.positive_class_probability(estimator, x_test)
    threshold = float(row["selected_threshold"])
    validation_prediction = model_helpers.predict_at_threshold(validation_scores, threshold)
    test_prediction = model_helpers.predict_at_threshold(test_scores, threshold)
    observed_validation = _metric_dict(data.y_validation, validation_prediction)
    expected_validation = {
        "accuracy": float(row["tuned_validation_accuracy"]),
        "balanced_accuracy": float(row["tuned_validation_balanced_accuracy"]),
        "f1": float(row["tuned_validation_f1"]),
        "mcc": float(row["tuned_validation_mcc"]),
    }
    for name, expected in expected_validation.items():
        if not np.isclose(observed_validation[name], expected, rtol=0.0, atol=1e-12):
            raise DataValidationError(
                f"Frozen {data.series_id}/{family} validation metric changed: {name}."
            )
    return {
        "model": family,
        "representation": representation,
        "parameters": parameters,
        "full_parameters": json.loads(str(row["selected_full_parameters_json"])),
        "threshold": threshold,
        "cv_mean_ba": float(row["cv_mean_balanced_accuracy"]),
        "selection_procedure": (
            "frozen four-fold expanding chronological training CV winner per representation; "
            "frozen validation threshold; representation selected by validation BA"
        ),
        "validation_scores": validation_scores,
        "test_scores": test_scores,
        "validation_prediction": validation_prediction,
        "test_prediction": test_prediction,
    }


def _groups_for_tree_ids(
    tree_ids: Sequence[int], test_predictions: np.ndarray
) -> tuple[np.ndarray, metrics.SignatureGrouping]:
    all_ids = tuple(range(test_predictions.shape[0]))
    positions = np.asarray([all_ids.index(int(tree_id)) for tree_id in tree_ids], dtype=int)
    subset = test_predictions[positions]
    grouping = metrics.group_prediction_signatures(
        metrics.TEST_ONLY_SIGNATURE_SCHEME,
        test_predictions=subset,
        tree_ids=tree_ids,
    )
    representatives = metrics.representative_test_predictions(
        grouping, subset, tree_ids=tree_ids
    )
    return representatives.mean(axis=0), grouping


def _prelabel_model_predictions(
    *,
    spec: SeriesSpec,
    station_freeze: Mapping[str, Any],
    data: model_helpers.DevelopmentData,
    continuous_test: pd.DataFrame,
    binary_test: pd.DataFrame,
    validation_tree_predictions: np.ndarray,
    test_tree_predictions: np.ndarray,
    full_grouping_a: metrics.SignatureGrouping,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    representation = pd.read_csv(INPUT_ARTIFACTS["representation_benchmark"])
    thresholds = pd.read_csv(INPUT_ARTIFACTS["threshold_tuning"])
    states: dict[str, dict[str, Any]] = {}
    for family in ("logistic_regression", "random_forest", "gradient_boosting"):
        row = _selected_family_row(spec.series_id, family, representation, thresholds)
        states[family] = _fit_frozen_family(
            row=row,
            data=data,
            continuous_test=continuous_test,
            binary_test=binary_test,
        )

    majority_class = int(data.y_train.mode().iloc[0])
    states["majority_class"] = {
        "model": "majority_class",
        "representation": "none",
        "parameters": {"class": majority_class},
        "full_parameters": {"class": majority_class},
        "threshold": np.nan,
        "cv_mean_ba": np.nan,
        "selection_procedure": "fixed training-label mode",
        "validation_prediction": np.full(
            len(data.validation_frame), majority_class, dtype=np.uint8
        ),
        "test_prediction": np.full(len(continuous_test), majority_class, dtype=np.uint8),
    }
    states["direction_persistence"] = {
        "model": "direction_persistence",
        "representation": "continuous",
        "parameters": {"rule": "co2_change_1 > 0"},
        "full_parameters": {"rule": "co2_change_1 > 0"},
        "threshold": 0.0,
        "cv_mean_ba": np.nan,
        "selection_procedure": "fixed original persistence rule",
        "validation_prediction": (
            data.continuous_validation["co2_change_1"].to_numpy() > 0
        ).astype(np.uint8),
        "test_prediction": (
            continuous_test["co2_change_1"].to_numpy() > 0
        ).astype(np.uint8),
    }
    cart = model_helpers.make_estimator(
        "cart", {"max_depth": 3, "min_samples_leaf": 1}
    )
    cart.fit(data.continuous_train, data.y_train.to_numpy(dtype=np.uint8))
    states["depth3_cart"] = {
        "model": "depth3_cart",
        "representation": "continuous",
        "parameters": {"max_depth": 3, "min_samples_leaf": 1},
        "full_parameters": model_helpers.full_model_parameters(
            "cart", {"max_depth": 3, "min_samples_leaf": 1}
        ),
        "threshold": np.nan,
        "cv_mean_ba": np.nan,
        "selection_procedure": "fixed original greedy depth-3 CART; training only",
        "validation_prediction": cart.predict(data.continuous_validation).astype(np.uint8),
        "test_prediction": cart.predict(continuous_test).astype(np.uint8),
    }
    states["praxis_minimum_objective_tree"] = {
        "model": "praxis_minimum_objective_tree",
        "representation": "binary",
        "parameters": {
            "depth": 3,
            "lambda_reg": 0.01,
            "epsilon": 0.03,
            "tree_id": 0,
        },
        "full_parameters": {
            "depth": 3,
            "lambda_reg": 0.01,
            "epsilon": 0.03,
            "tree_id": 0,
        },
        "threshold": 0.5,
        "cv_mean_ba": np.nan,
        "selection_procedure": "fixed smallest-ID minimum-objective PRAXIS tree",
        "validation_prediction": validation_tree_predictions[0],
        "test_prediction": test_tree_predictions[0],
    }
    full_representatives_test = metrics.representative_test_predictions(
        full_grouping_a,
        test_tree_predictions,
        tree_ids=tuple(range(test_tree_predictions.shape[0])),
    )
    representative_positions = np.asarray(
        full_grouping_a.representative_positions, dtype=int
    )
    full_representatives_validation = validation_tree_predictions[
        representative_positions
    ]
    states["full_equal_function_vote"] = {
        "model": "full_equal_function_vote",
        "representation": "binary",
        "parameters": {
            "scheme": "A",
            "tree_count": test_tree_predictions.shape[0],
            "combined_function_count": len(full_grouping_a.groups),
        },
        "full_parameters": {
            "scheme": "A combined validation+test exact signature",
            "tie": "positive",
        },
        "threshold": 0.5,
        "cv_mean_ba": np.nan,
        "selection_procedure": "fixed full epsilon=0.03 combined-signature equal-function vote",
        "validation_prediction": metrics.vote_statistics(
            full_representatives_validation
        ).majority_prediction,
        "test_prediction": metrics.vote_statistics(
            full_representatives_test
        ).majority_prediction,
    }

    strongest = station_freeze["strongest_continuous"]
    strongest_model = str(strongest["model"])
    if (
        strongest_model in states
        and states[strongest_model]["representation"] == strongest["representation"]
        and states[strongest_model]["parameters"] == strongest["hyperparameters"]
    ):
        strongest_validation_score = states[strongest_model]["validation_scores"]
        strongest_test_score = states[strongest_model]["test_scores"]
    else:
        x_train, x_validation = model_helpers.representation_outer_matrices(
            data, strongest["representation"]
        )
        x_test = (
            continuous_test
            if strongest["representation"] == "continuous"
            else binary_test
        )
        estimator = model_helpers.make_estimator(
            strongest_model, strongest["hyperparameters"]
        )
        estimator.fit(x_train, data.y_train.to_numpy(dtype=np.uint8))
        strongest_validation_score = model_helpers.positive_class_probability(
            estimator, x_validation
        )
        strongest_test_score = model_helpers.positive_class_probability(estimator, x_test)

    sparse = station_freeze["selected_sparse"]
    selected_k = int(sparse["k"])
    top_k_state = next(
        item
        for item in station_freeze["selected_sparse_full_validation_state"]["top_k"]
        if int(item["requested_k"]) == selected_k
    )
    selected_ids = tuple(int(value) for value in top_k_state["tree_ids"])
    sparse_test_score, sparse_test_grouping = _groups_for_tree_ids(
        selected_ids, test_tree_predictions
    )
    validation_positions = {tree_id: tree_id for tree_id in range(len(validation_tree_predictions))}
    validation_representatives = [
        int(group["representative_tree_id"])
        for group in top_k_state["validation_signature_groups"]
    ]
    sparse_validation_score = validation_tree_predictions[
        [validation_positions[value] for value in validation_representatives]
    ].mean(axis=0)
    final = station_freeze["final_pipeline"]
    alpha = float(final["alpha"])
    final_validation_score = (
        alpha * strongest_validation_score + (1.0 - alpha) * sparse_validation_score
    )
    final_test_score = alpha * strongest_test_score + (1.0 - alpha) * sparse_test_score
    final_threshold = float(final["selected_threshold"])
    final_validation_prediction = model_helpers.predict_at_threshold(
        final_validation_score, final_threshold
    )
    final_test_prediction = model_helpers.predict_at_threshold(
        final_test_score, final_threshold
    )
    frozen_state = {
        "model": "frozen_predictive_revision_pipeline",
        "representation": "mixed_or_sparse",
        "parameters": {
            "pipeline_id": final["candidate_id"],
            "alpha": alpha,
            "threshold": final_threshold,
            "sparse_k": selected_k,
        },
        "full_parameters": final,
        "threshold": final_threshold,
        "cv_mean_ba": float(final["cv_mean_balanced_accuracy"]),
        "selection_procedure": (
            "previous predictive revision pipeline frozen before its test evaluation; contextual only"
        ),
        "validation_prediction": final_validation_prediction,
        "test_prediction": final_test_prediction,
    }
    expected_final_validation = final["validation_metrics"]
    observed_final_validation = _metric_dict(data.y_validation, final_validation_prediction)
    for name, expected in expected_final_validation.items():
        if not np.isclose(observed_final_validation[name], expected, rtol=0.0, atol=1e-12):
            raise DataValidationError(
                f"Frozen final validation prediction changed for {spec.label}: {name}."
            )
    states["frozen_predictive_revision_pipeline"] = frozen_state
    final_meta = {
        "selected_sparse_tree_ids": selected_ids,
        "selected_sparse_test_function_count": len(sparse_test_grouping.groups),
        "selected_sparse_test_grouping_sha256": sparse_test_grouping.signature_input_sha256,
        "final_pipeline_id": final["candidate_id"],
    }
    return states, final_meta


def _write_prelabel_cache(
    path: Path,
    *,
    test_index: pd.DatetimeIndex,
    validation_tree_predictions: np.ndarray,
    test_tree_predictions: np.ndarray,
    model_states: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    arrays: dict[str, np.ndarray] = {
        "test_dates_ns": test_index.asi8.astype(np.int64),
        "validation_tree_predictions": validation_tree_predictions.astype(np.uint8),
        "test_tree_predictions": test_tree_predictions.astype(np.uint8),
    }
    for model_name, state in model_states.items():
        arrays[f"validation_model__{model_name}"] = np.asarray(
            state["validation_prediction"], dtype=np.uint8
        )
        arrays[f"test_model__{model_name}"] = np.asarray(
            state["test_prediction"], dtype=np.uint8
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)
    return {
        "path": relative(path),
        "file_sha256": sha256_file(path),
        "contains_test_labels": False,
        "array_sha256": {
            key: metrics.array_sha256(value) for key, value in arrays.items()
        },
        "array_shapes": {key: list(value.shape) for key, value in arrays.items()},
    }


def _vote_summary(
    vote: metrics.VoteStatistics,
    y_test: np.ndarray,
) -> dict[str, Any]:
    scored = metrics.binary_classification_metrics(y_test, vote.majority_prediction)
    return {
        "mean_u": float(np.mean(vote.instability_u)),
        "median_u": float(np.median(vote.instability_u)),
        "fraction_u_gt_0_50": float(np.mean(vote.unstable)),
        "unanimous_date_fraction": float(np.mean(vote.unanimous)),
        "unstable_date_count": int(np.sum(vote.unstable)),
        "unanimous_date_count": int(np.sum(vote.unanimous)),
        "majority_vote_accuracy": scored.accuracy,
        "majority_vote_balanced_accuracy": scored.balanced_accuracy,
        "majority_vote_f1": scored.f1,
        "majority_vote_mcc": scored.mcc,
    }


def _substantial_multiplicity(functions: int, summary: Mapping[str, Any]) -> bool:
    return bool(
        functions >= 2
        and float(summary["mean_u"]) >= SUBSTANTIAL_MEAN_U
        and (
            float(summary["fraction_u_gt_0_50"]) >= SUBSTANTIAL_UNSTABLE_FRACTION
            or float(summary["unanimous_date_fraction"]) <= SUBSTANTIAL_MAX_UNANIMOUS
        )
    )


def _multiplicity_collapsed(functions: int, summary: Mapping[str, Any]) -> bool:
    return bool(
        functions <= 1
        or (
            float(summary["mean_u"]) < COLLAPSE_MEAN_U
            and float(summary["fraction_u_gt_0_50"])
            < COLLAPSE_UNSTABLE_FRACTION
            and float(summary["unanimous_date_fraction"]) > COLLAPSE_MIN_UNANIMOUS
        )
    )


def _material_vote_change(
    candidate: Mapping[str, Any], reference: Mapping[str, Any], agreement: float
) -> bool:
    return bool(
        abs(float(candidate["mean_u"]) - float(reference["mean_u"]))
        >= MATERIAL_U_CHANGE
        or abs(
            float(candidate["fraction_u_gt_0_50"])
            - float(reference["fraction_u_gt_0_50"])
        )
        >= MATERIAL_UNSTABLE_CHANGE
        or agreement < MIN_MAJORITY_AGREEMENT
    )


def _canonical_group_records(grouping: Any) -> tuple[tuple[str, int, tuple[int, ...]], ...]:
    """Canonical exact grouping membership for independent implementation checks."""

    return tuple(
        (
            str(group.signature_sha256),
            int(group.representative_tree_id),
            tuple(int(value) for value in group.member_tree_ids),
        )
        for group in grouping.groups
    )


def _write_evaluation_manifest(
    output_root: Path,
    *,
    protocol_sha: str,
    membership_sha: str,
) -> str:
    paths = [
        output_root / "tree_validation_performance.csv",
        output_root / "validation_performance_summary.csv",
        output_root / "primary_series_artifact_inventory.csv",
        output_root / "model_adequacy_summary.csv",
        output_root / "validation_only_competence_curve.csv",
        output_root / "validation_only_date_metrics.csv",
        output_root / "weighting_sensitivity_summary.csv",
        output_root / "weighting_sensitivity_date_metrics.csv",
        output_root / "paired_block_bootstrap_ba_differences.csv",
        output_root / "praxis_seed_sensitivity.csv",
        output_root / "prelabel_prediction_manifest.json",
        output_root / "prelabel_prediction_manifest.sha256",
    ]
    for spec in SERIES:
        paths.extend(
            [
                output_root / "cache" / f"{spec.series_id}_prelabel_predictions.npz",
                output_root / "cache" / f"{spec.series_id}_praxis_metadata.json",
            ]
        )
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise DataValidationError(f"Evaluation manifest inputs are missing: {missing}")
    manifest = {
        "status": "evaluation_complete_before_report",
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "protocol_sha256": protocol_sha,
        "membership_freeze_sha256": membership_sha,
        "artifacts": [
            {"path": relative(path), "sha256": sha256_file(path)} for path in paths
        ],
    }
    path = output_root / EVALUATION_MANIFEST_NAME
    hash_path = output_root / EVALUATION_MANIFEST_HASH_NAME
    _atomic_json(path, manifest)
    return _hash_sidecar(path, hash_path)


def verify_evaluation_manifest(
    output_root: Path,
    *,
    protocol_sha: str,
    membership_sha: str,
) -> tuple[dict[str, Any], str]:
    path = output_root / EVALUATION_MANIFEST_NAME
    digest = _read_sidecar(path, output_root / EVALUATION_MANIFEST_HASH_NAME)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("status") != "evaluation_complete_before_report":
        raise DataValidationError("Evaluation result manifest status is invalid.")
    if manifest.get("protocol_sha256") != protocol_sha or manifest.get(
        "membership_freeze_sha256"
    ) != membership_sha:
        raise DataValidationError("Evaluation result manifest references another freeze.")
    for row in manifest.get("artifacts", []):
        artifact = ROOT / row["path"]
        if not artifact.is_file() or sha256_file(artifact) != row["sha256"]:
            raise DataValidationError(f"Frozen evaluation artifact changed: {row['path']}")
    return manifest, digest


def evaluate(output_root: Path) -> None:
    protocol, protocol_sha = verify_protocol(output_root)
    membership, membership_sha = verify_membership(output_root, protocol_sha)
    required_outputs = (
        "model_adequacy_summary.csv",
        "validation_only_competence_curve.csv",
        "validation_only_date_metrics.csv",
        "weighting_sensitivity_summary.csv",
        "weighting_sensitivity_date_metrics.csv",
        "paired_block_bootstrap_ba_differences.csv",
        "praxis_seed_sensitivity.csv",
        "prelabel_prediction_manifest.json",
        EVALUATION_MANIFEST_NAME,
    )
    if any((output_root / name).exists() for name in required_outputs) or (
        output_root / "cache"
    ).exists():
        raise DataValidationError("Robustness evaluation outputs already exist; refusing overwrite.")
    predictive = _predictive_document()

    # Stage A: complete all validation checks, then materialize and persist every
    # test prediction without loading a single test label.
    prelabel_states: dict[str, dict[str, Any]] = {}
    cache_manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "protocol_sha256": protocol_sha,
        "membership_freeze_sha256": membership_sha,
        "test_labels_loaded_before_manifest": False,
        "series": {},
    }
    for spec in SERIES:
        station_freeze = predictive["stations"][spec.series_id]
        data = model_helpers.load_development_data(
            spec.artifact_root, series_id=spec.series_id
        )
        frozen = predictive_runner._frozen_praxis_from_dict(  # noqa: SLF001
            station_freeze["selected_sparse_full_validation_state"]
        )
        frozen_state_sha = robustness_praxis.frozen_validation_state_sha256(frozen)
        frozen_membership = membership["series"][spec.series_id]
        if frozen_state_sha != frozen_membership["frozen_validation_state_sha256"]:
            raise DataValidationError(f"{spec.label} validation freeze changed.")
        guard = robustness_praxis.ProtocolFreezeGuard(
            series_id=spec.series_id,
            protocol_schema=SCHEMA_VERSION,
            protocol_sha256=protocol_sha,
            frozen_artifact_sha256=PREDICTIVE_FREEZE_SHA256,
            membership_freeze_sha256=membership_sha,
            frozen_validation_state_sha256=frozen_state_sha,
            expected_test_array_sha256=spec.expected_test_binary_array_sha256,
            fixed_tree_ids=frozen.original_tree_ids,
            protocol_frozen_before_test=True,
            fixed_membership_before_test=True,
            test_calculation_authorized=True,
        )
        verified = robustness_praxis.refit_verify_fixed_mhd_validation(
            frozen=frozen,
            guard=guard,
            x_train=data.binary_train,
            y_train=data.y_train,
            x_validation=data.binary_validation,
            y_validation=data.y_validation,
            max_fixed_trees=10_000,
        )
        recreated = metrics.freeze_validation_competence(
            data.y_validation,
            verified.validation_predictions,
            tree_ids=frozen.original_tree_ids,
            series_id=spec.series_id,
        )
        frozen_validation_ba = [
            record.metrics.balanced_accuracy for record in frozen.tree_records
        ]
        if sha256_json(frozen_validation_ba) != frozen_membership[
            "tree_validation_balanced_accuracy_sha256"
        ] or not np.allclose(
            recreated.tree_validation_balanced_accuracy,
            frozen_validation_ba,
            rtol=0.0,
            atol=1e-12,
        ):
            raise DataValidationError(f"{spec.label} validation BA records changed.")
        for recreated_subset, saved_subset in zip(
            recreated.subsets, frozen_membership["subsets"], strict=True
        ):
            if tuple(saved_subset["member_tree_ids"]) != recreated_subset.member_tree_ids:
                raise DataValidationError(
                    f"{spec.label} frozen competence membership changed at "
                    f"delta={recreated_subset.delta}."
                )

        # Test predictors are first parsed only after the complete validation
        # refit and membership verification above.
        continuous_test, binary_test = _read_test_predictors(spec, station_freeze)
        prediction_matrices = robustness_praxis.predict_fixed_mhd_test(
            verified=verified, x_test=binary_test
        )
        tree_ids = prediction_matrices.metadata.fixed_tree_ids
        full_grouping_a = metrics.group_prediction_signatures(
            metrics.COMBINED_SIGNATURE_SCHEME,
            validation_predictions=prediction_matrices.validation_predictions,
            test_predictions=prediction_matrices.test_predictions,
            tree_ids=tree_ids,
        )
        full_grouping_b = metrics.group_prediction_signatures(
            metrics.TEST_ONLY_SIGNATURE_SCHEME,
            test_predictions=prediction_matrices.test_predictions,
            tree_ids=tree_ids,
        )
        full_grouping_c = metrics.group_prediction_signatures(
            metrics.EQUAL_TREE_SCHEME,
            test_predictions=prediction_matrices.test_predictions,
            tree_ids=tree_ids,
        )
        if _canonical_group_records(full_grouping_a) != _canonical_group_records(
            prediction_matrices.metadata.combined_grouping
        ) or _canonical_group_records(full_grouping_b) != _canonical_group_records(
            prediction_matrices.metadata.test_grouping
        ):
            raise DataValidationError(f"{spec.label} grouping implementations disagree.")
        if len(full_grouping_c.groups) != len(tree_ids) or any(
            group.member_tree_ids != (tree_id,)
            or group.representative_tree_id != tree_id
            for tree_id, group in zip(tree_ids, full_grouping_c.groups, strict=True)
        ):
            raise DataValidationError(f"{spec.label} equal-tree grouping is not singleton.")
        competence_applied = metrics.apply_frozen_competence_to_test_predictions(
            recreated,
            prediction_matrices.test_predictions,
            tree_ids=tree_ids,
        )
        model_states, final_meta = _prelabel_model_predictions(
            spec=spec,
            station_freeze=station_freeze,
            data=data,
            continuous_test=continuous_test,
            binary_test=binary_test,
            validation_tree_predictions=prediction_matrices.validation_predictions,
            test_tree_predictions=prediction_matrices.test_predictions,
            full_grouping_a=full_grouping_a,
        )
        cache_path = output_root / "cache" / f"{spec.series_id}_prelabel_predictions.npz"
        cache_entry = _write_prelabel_cache(
            cache_path,
            test_index=pd.DatetimeIndex(continuous_test.index),
            validation_tree_predictions=prediction_matrices.validation_predictions,
            test_tree_predictions=prediction_matrices.test_predictions,
            model_states=model_states,
        )
        metadata_record = _normalise(prediction_matrices.metadata)
        internal_metadata_sha = str(metadata_record.pop("metadata_sha256"))
        if sha256_json(metadata_record) != internal_metadata_sha:
            raise DataValidationError(f"{spec.label} PRAXIS metadata digest is invalid.")
        metadata_record["metadata_sha256"] = internal_metadata_sha
        metadata_path = output_root / "cache" / f"{spec.series_id}_praxis_metadata.json"
        _atomic_json(metadata_path, metadata_record)
        cache_entry.update(
            {
                "praxis_metadata_path": relative(metadata_path),
                "praxis_metadata_file_sha256": sha256_file(metadata_path),
                "praxis_metadata_sha256": internal_metadata_sha,
                "praxis_array_hash_convention": (
                    "scripts.predictive_revision_praxis.array_sha256"
                ),
                "cache_array_hash_convention": (
                    "scripts.robustness_revision_metrics.array_sha256"
                ),
                "protocol_guard_sha256": prediction_matrices.metadata.guard_sha256,
                "praxis_fit_runtime_seconds": verified.fit_runtime_seconds,
                "praxis_count_runtime_seconds": verified.count_runtime_seconds,
                "combined_function_count": len(full_grouping_a.groups),
                "test_only_function_count": len(full_grouping_b.groups),
                "historical_combined_function_count": spec.expected_combined_functions,
                "historical_count_discrepancy": (
                    len(full_grouping_a.groups) != spec.expected_combined_functions
                ),
                "final_pipeline": final_meta,
            }
        )
        cache_manifest["series"][spec.series_id] = cache_entry
        prelabel_states[spec.series_id] = {
            "spec": spec,
            "data": data,
            "test_index": pd.DatetimeIndex(continuous_test.index),
            "tree_ids": tree_ids,
            "validation_tree_predictions": prediction_matrices.validation_predictions,
            "test_tree_predictions": prediction_matrices.test_predictions,
            "groupings": {
                "A": full_grouping_a,
                "B": full_grouping_b,
                "C": full_grouping_c,
            },
            "competence_freeze": recreated,
            "competence_applied": competence_applied,
            "model_states": model_states,
            "station_freeze": station_freeze,
        }
    cache_manifest_path = output_root / "prelabel_prediction_manifest.json"
    _atomic_json(cache_manifest_path, cache_manifest)
    _hash_sidecar(
        cache_manifest_path, output_root / "prelabel_prediction_manifest.sha256"
    )

    # Stage B: every test prediction now exists in a hashed label-free cache.
    # Only this second loop loads test labels and calculates reported metrics.
    model_rows: list[dict[str, Any]] = []
    competence_rows: list[dict[str, Any]] = []
    competence_date_rows: list[dict[str, Any]] = []
    weighting_rows: list[dict[str, Any]] = []
    weighting_date_rows: list[dict[str, Any]] = []
    bootstrap_rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []
    for spec in SERIES:
        state = prelabel_states[spec.series_id]
        test_index = state["test_index"]
        y_test_series = _read_test_labels(spec, test_index)
        y_test = y_test_series.to_numpy(dtype=np.uint8)
        data = state["data"]
        model_states = state["model_states"]

        for model_name in (
            "majority_class",
            "direction_persistence",
            "logistic_regression",
            "depth3_cart",
            "random_forest",
            "gradient_boosting",
            "praxis_minimum_objective_tree",
            "full_equal_function_vote",
        ):
            model_state = model_states[model_name]
            validation_metrics = _metric_dict(
                data.y_validation, model_state["validation_prediction"]
            )
            test_metrics = _metric_dict(y_test, model_state["test_prediction"])
            model_rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "protocol_sha256": protocol_sha,
                    "series": spec.series_id,
                    "series_label": spec.label,
                    "height_m": spec.height_m,
                    "availability_status": "available",
                    "model": model_name,
                    "training_selection_procedure": model_state["selection_procedure"],
                    "representation": model_state["representation"],
                    "selected_hyperparameters_json": _json(
                        model_state["full_parameters"]
                    ),
                    "selected_threshold": model_state["threshold"],
                    "inherited_training_cv_ba": model_state["cv_mean_ba"],
                    **{
                        f"validation_{key}": value
                        for key, value in validation_metrics.items()
                    },
                    **{f"test_{key}": value for key, value in test_metrics.items()},
                    "test_labels_used_for_selection": False,
                    "theoretical_ceiling_claim": False,
                }
            )
        frozen_model = model_states["frozen_predictive_revision_pipeline"]
        frozen_metrics = _metric_dict(y_test, frozen_model["test_prediction"])
        expected_final = pd.read_csv(INPUT_ARTIFACTS["predictive_final_summary"])
        expected_row = expected_final[expected_final["series"] == spec.series_id].iloc[0]
        for metric_name in ("accuracy", "balanced_accuracy", "f1", "mcc"):
            if not np.isclose(
                frozen_metrics[metric_name],
                expected_row[f"test_{metric_name}"],
                rtol=0.0,
                atol=1e-12,
            ):
                raise DataValidationError(
                    f"{spec.label} frozen final test metric did not reproduce: "
                    f"{metric_name}."
                )

        groupings = state["groupings"]
        votes = {
            scheme: metrics.weighting_vote(
                grouping,
                state["test_tree_predictions"],
                tree_ids=state["tree_ids"],
            )
            for scheme, grouping in groupings.items()
        }
        reference_vote = votes["A"]
        reference_summary = _vote_summary(reference_vote, y_test)
        for scheme in ("A", "B", "C"):
            grouping = groupings[scheme]
            vote = votes[scheme]
            summary = _vote_summary(vote, y_test)
            comparison = metrics.compare_vote_statistics(vote, reference_vote)
            voting_units = (
                grouping.extracted_tree_count
                if scheme == "C"
                else int(grouping.unique_function_count or 0)
            )
            weighting_rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "protocol_sha256": protocol_sha,
                    "series": spec.series_id,
                    "series_label": spec.label,
                    "height_m": spec.height_m,
                    "availability_status": "available",
                    "scheme": scheme,
                    "scheme_label": grouping.scheme_label,
                    "extracted_tree_count": grouping.extracted_tree_count,
                    "unique_function_count": grouping.unique_function_count,
                    "voting_unit_count": voting_units,
                    "largest_equivalence_group_size": grouping.largest_equivalence_group_size,
                    "historical_expected_combined_functions": (
                        spec.expected_combined_functions if scheme == "A" else np.nan
                    ),
                    "historical_combined_count_discrepancy": (
                        scheme == "A"
                        and len(grouping.groups) != spec.expected_combined_functions
                    ),
                    **summary,
                    "spearman_u_vs_scheme_a": comparison.spearman_u,
                    "unstable_date_jaccard_vs_scheme_a": (
                        comparison.unstable_date_jaccard
                    ),
                    "unstable_intersection_count_vs_scheme_a": (
                        comparison.unstable_intersection_count
                    ),
                    "unstable_union_count_vs_scheme_a": comparison.unstable_union_count,
                    "majority_prediction_agreement_vs_scheme_a": (
                        comparison.majority_prediction_agreement
                    ),
                    "mean_absolute_u_difference_vs_scheme_a": (
                        comparison.mean_absolute_u_difference
                    ),
                    "maximum_absolute_u_difference_vs_scheme_a": (
                        comparison.maximum_absolute_u_difference
                    ),
                    "substantial_multiplicity": _substantial_multiplicity(
                        voting_units, summary
                    ),
                    "multiplicity_collapsed": _multiplicity_collapsed(
                        voting_units, summary
                    ),
                    "material_change_vs_scheme_a": _material_vote_change(
                        summary,
                        reference_summary,
                        comparison.majority_prediction_agreement,
                    ),
                    "pal_subset_caveat": False,
                }
            )
            for position, timestamp in enumerate(test_index):
                weighting_date_rows.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "protocol_sha256": protocol_sha,
                        "series": spec.series_id,
                        "series_label": spec.label,
                        "height_m": spec.height_m,
                        "scheme": scheme,
                        "date": timestamp.date().isoformat(),
                        "true_label": int(y_test[position]),
                        "p_increase": vote.p_increase[position],
                        "u": vote.instability_u[position],
                        "majority_prediction": int(vote.majority_prediction[position]),
                        "unstable_u_gt_0_50": bool(vote.unstable[position]),
                        "unanimous": bool(vote.unanimous[position]),
                    }
                )

        competence_freeze = state["competence_freeze"]
        competence_applied = state["competence_applied"]
        for subset, applied in zip(
            competence_freeze.subsets, competence_applied.subsets, strict=True
        ):
            vote = applied.vote
            summary = _vote_summary(vote, y_test)
            comparison = metrics.compare_vote_statistics(vote, reference_vote)
            functions = int(applied.test_signature_grouping.unique_function_count or 0)
            competence_rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "protocol_sha256": protocol_sha,
                    "membership_freeze_sha256": membership_sha,
                    "series": spec.series_id,
                    "series_label": spec.label,
                    "height_m": spec.height_m,
                    "availability_status": "available",
                    "delta": subset.delta,
                    "retained_tree_count": subset.retained_tree_count,
                    "unique_test_function_count": functions,
                    "largest_test_equivalence_group_size": (
                        applied.test_signature_grouping.largest_equivalence_group_size
                    ),
                    "best_validation_ba": competence_freeze.best_validation_balanced_accuracy,
                    "minimum_retained_validation_ba": (
                        subset.minimum_retained_validation_ba
                    ),
                    "mean_retained_validation_ba": subset.mean_retained_validation_ba,
                    **summary,
                    "spearman_u_vs_original_full_scheme_a": comparison.spearman_u,
                    "unstable_date_jaccard_vs_original_full_scheme_a": (
                        comparison.unstable_date_jaccard
                    ),
                    "unstable_intersection_count_vs_original_full_scheme_a": (
                        comparison.unstable_intersection_count
                    ),
                    "unstable_union_count_vs_original_full_scheme_a": (
                        comparison.unstable_union_count
                    ),
                    "majority_prediction_agreement_vs_original_full_scheme_a": (
                        comparison.majority_prediction_agreement
                    ),
                    "mean_absolute_u_change_vs_original_full_scheme_a": (
                        comparison.mean_absolute_u_difference
                    ),
                    "maximum_absolute_u_change_vs_original_full_scheme_a": (
                        comparison.maximum_absolute_u_difference
                    ),
                    "substantial_multiplicity": _substantial_multiplicity(
                        functions, summary
                    ),
                    "multiplicity_collapsed": _multiplicity_collapsed(
                        functions, summary
                    ),
                    "material_change_vs_original_full_scheme_a": _material_vote_change(
                        summary,
                        reference_summary,
                        comparison.majority_prediction_agreement,
                    ),
                    "subsets_nested_verified": True,
                    "membership_used_test_information": False,
                }
            )
            for position, timestamp in enumerate(test_index):
                competence_date_rows.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "protocol_sha256": protocol_sha,
                        "membership_freeze_sha256": membership_sha,
                        "series": spec.series_id,
                        "series_label": spec.label,
                        "height_m": spec.height_m,
                        "delta": subset.delta,
                        "date": timestamp.date().isoformat(),
                        "true_label": int(y_test[position]),
                        "p_increase": vote.p_increase[position],
                        "u": vote.instability_u[position],
                        "majority_prediction": int(vote.majority_prediction[position]),
                        "unstable_u_gt_0_50": bool(vote.unstable[position]),
                        "unanimous": bool(vote.unanimous[position]),
                        "original_full_scheme_a_u": reference_vote.instability_u[position],
                        "original_full_scheme_a_majority_prediction": int(
                            reference_vote.majority_prediction[position]
                        ),
                    }
                )

        validation_ba = {
            row["model"]: row["validation_balanced_accuracy"]
            for row in model_rows
            if row["series"] == spec.series_id
        }
        best_flexible = max(
            ("random_forest", "gradient_boosting"),
            key=lambda name: (validation_ba[name], name == "random_forest"),
        )
        prediction = {
            name: np.asarray(value["test_prediction"], dtype=np.uint8)
            for name, value in model_states.items()
        }
        reference_name = (
            "depth3_cart"
            if spec.series_id == "mhd_15m"
            else "praxis_minimum_objective_tree"
        )
        comparisons = (
            ("01_rf_vs_full_vote", "random_forest", "full_equal_function_vote"),
            ("02_gb_vs_full_vote", "gradient_boosting", "full_equal_function_vote"),
            ("03_logistic_vs_full_vote", "logistic_regression", "full_equal_function_vote"),
            ("04_cart_vs_full_vote", "depth3_cart", "full_equal_function_vote"),
            (
                "05_praxis_min_vs_full_vote",
                "praxis_minimum_objective_tree",
                "full_equal_function_vote",
            ),
            (
                "06_best_flexible_vs_praxis_min",
                best_flexible,
                "praxis_minimum_objective_tree",
            ),
            (
                "07_frozen_revision_vs_original_reference",
                "frozen_predictive_revision_pipeline",
                reference_name,
            ),
        )
        plan = metrics.make_moving_block_plan(
            test_index,
            block_days=30,
            replicates=2_000,
            seed=RANDOM_SEED,
        )
        for comparison_id, model_a, model_b in comparisons:
            result = metrics.paired_moving_block_bootstrap_ba(
                y_test,
                prediction[model_a],
                prediction[model_b],
                test_index,
                plan=plan,
            )
            record = result.as_record(
                series=spec.series_id, model_a=model_a, model_b=model_b
            )
            record.update(
                {
                    "schema_version": SCHEMA_VERSION,
                    "protocol_sha256": protocol_sha,
                    "series_label": spec.label,
                    "height_m": spec.height_m,
                    "availability_status": "available",
                    "comparison_id": comparison_id,
                    "observed_model_a_balanced_accuracy": (
                        result.observed_model_a_metrics.balanced_accuracy
                    ),
                    "observed_model_b_balanced_accuracy": (
                        result.observed_model_b_metrics.balanced_accuracy
                    ),
                    "clear_material_advantage": bool(
                        result.observed_delta_balanced_accuracy >= MATERIAL_BA
                        and result.confidence_interval_2_5 > 0.0
                    ),
                    "best_flexible_selected_on_validation": (
                        best_flexible if comparison_id.startswith("06_") else ""
                    ),
                }
            )
            bootstrap_rows.append(record)

        scheme_a_row = next(
            row
            for row in weighting_rows
            if row["series"] == spec.series_id and row["scheme"] == "A"
        )
        if spec.series_id != "mhd_24m":
            continue
        for seed in robustness_praxis.OPTIONAL_SEED_VALUES:
            reference = seed == RANDOM_SEED
            seed_rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "protocol_sha256": protocol_sha,
                    "series": spec.series_id,
                    "series_label": spec.label,
                    "height_m": spec.height_m,
                    "seed": seed,
                    "status": (
                        "REFERENCE REUSED — COMPLETE SEED-INDEPENDENT EXTRACTION"
                        if reference
                        else "NOT RUN — SEED DOES NOT AFFECT PRAXIS REPRESENTATION"
                    ),
                    "formal_eligible_tree_count": (
                        scheme_a_row["extracted_tree_count"] if reference else np.nan
                    ),
                    "extracted_tree_count": (
                        scheme_a_row["extracted_tree_count"] if reference else np.nan
                    ),
                    "historical_expected_eligible_tree_count": (
                        spec.expected_eligible_trees if reference else np.nan
                    ),
                    "historical_tree_count_discrepancy": (
                        bool(
                            scheme_a_row["extracted_tree_count"]
                            != spec.expected_eligible_trees
                        )
                        if reference
                        else np.nan
                    ),
                    "combined_empirical_function_count": (
                        scheme_a_row["unique_function_count"] if reference else np.nan
                    ),
                    "test_only_empirical_function_count": (
                        next(
                            row["unique_function_count"]
                            for row in weighting_rows
                            if row["series"] == spec.series_id and row["scheme"] == "B"
                        )
                        if reference
                        else np.nan
                    ),
                    "mean_u": scheme_a_row["mean_u"] if reference else np.nan,
                    "fraction_u_gt_0_50": (
                        scheme_a_row["fraction_u_gt_0_50"] if reference else np.nan
                    ),
                    "vote_balanced_accuracy": (
                        scheme_a_row["majority_vote_balanced_accuracy"]
                        if reference
                        else np.nan
                    ),
                    "u_spearman_vs_seed_42": 1.0 if reference else np.nan,
                    "unstable_date_jaccard_vs_seed_42": 1.0 if reference else np.nan,
                    "majority_prediction_agreement_vs_seed_42": (
                        1.0 if reference else np.nan
                    ),
                    "fit_exposes_seed": False,
                    "legacy_seed_only_affects_capped_random_extraction": True,
                    "complete_extraction_below_cap": True,
                    "expected_runtime_if_redundantly_run_minutes": 0.2,
                    "peak_memory_budget_gib": 2,
                    "new_storage_budget_mib": 100,
                    "existing_complete_prediction_arrays_reused": False,
                    "sensitivity_interpretation": "algorithmic; not temporal or sampling",
                }
            )

    pal_placeholder = {
        "schema_version": SCHEMA_VERSION,
        "protocol_sha256": protocol_sha,
        "series": "pal_12m",
        "series_label": "PAL 12 m",
        "height_m": 12,
        "availability_status": "NOT RUN — PAL INPUT/ARTIFACT MISSING",
    }
    model_rows.append({**pal_placeholder, "model": "all_requested_models_not_run"})
    competence_rows.append(
        {
            **pal_placeholder,
            "delta": np.nan,
            "substantial_multiplicity": False,
            "multiplicity_collapsed": False,
            "material_change_vs_original_full_scheme_a": False,
        }
    )
    weighting_rows.append(
        {
            **pal_placeholder,
            "scheme": "not_run",
            "substantial_multiplicity": False,
            "multiplicity_collapsed": False,
            "material_change_vs_scheme_a": False,
        }
    )
    bootstrap_rows.append(
        {
            **pal_placeholder,
            "comparison_id": "all_requested_comparisons_not_run",
            "model_a": "not_run",
            "model_b": "not_run",
            "clear_material_advantage": False,
        }
    )

    _atomic_csv(output_root / "model_adequacy_summary.csv", model_rows)
    _atomic_csv(
        output_root / "validation_only_competence_curve.csv", competence_rows
    )
    _atomic_csv(
        output_root / "validation_only_date_metrics.csv", competence_date_rows
    )
    _atomic_csv(
        output_root / "weighting_sensitivity_summary.csv", weighting_rows
    )
    _atomic_csv(
        output_root / "weighting_sensitivity_date_metrics.csv", weighting_date_rows
    )
    _atomic_csv(
        output_root / "paired_block_bootstrap_ba_differences.csv", bootstrap_rows
    )
    _atomic_csv(output_root / "praxis_seed_sensitivity.csv", seed_rows)
    evaluation_sha = _write_evaluation_manifest(
        output_root,
        protocol_sha=protocol_sha,
        membership_sha=membership_sha,
    )
    verify_protected_artifacts(protocol)
    if sha256_file(output_root / PROTOCOL_NAME) != protocol_sha:
        raise DataValidationError("Immutable protocol changed during evaluation.")
    if sha256_file(output_root / MEMBERSHIP_NAME) != membership_sha:
        raise DataValidationError("Immutable competence membership changed during evaluation.")
    print(
        "Robustness evaluation complete; protocol and membership hashes unchanged. "
        f"Evaluation manifest SHA-256: {evaluation_sha}"
    )


def _read_junit(
    path: Path,
    *,
    expected_node_ids: Sequence[str],
    suite_label: str,
) -> dict[str, int]:
    if not path.is_file():
        raise DataValidationError(f"Required JUnit XML is absent: {path}")
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    tests = sum(int(suite.attrib.get("tests", 0)) for suite in suites)
    raw_failed = sum(int(suite.attrib.get("failures", 0)) for suite in suites)
    raw_errors = sum(int(suite.attrib.get("errors", 0)) for suite in suites)
    raw_skipped = sum(int(suite.attrib.get("skipped", 0)) for suite in suites)
    unavailable_failed = 0
    unavailable_errors = 0
    unavailable_skipped = 0
    cases = list(root.iter("testcase"))
    observed_node_ids = [
        f"{case.attrib.get('classname', '')}::{case.attrib.get('name', '')}"
        for case in cases
    ]
    if len(cases) != tests or len(observed_node_ids) != len(set(observed_node_ids)):
        raise DataValidationError(f"{suite_label} JUnit totals/nodes are inconsistent.")
    if sorted(observed_node_ids) != sorted(str(value) for value in expected_node_ids):
        missing = sorted(set(expected_node_ids).difference(observed_node_ids))
        extra = sorted(set(observed_node_ids).difference(expected_node_ids))
        raise DataValidationError(
            f"{suite_label} JUnit node set differs from protocol; "
            f"missing={missing[:5]}, extra={extra[:5]}."
        )
    for case, node_id in zip(cases, observed_node_ids, strict=True):
        failure = case.find("failure")
        error = case.find("error")
        skipped = case.find("skipped")
        nonpass = failure if failure is not None else error
        nonpass_text = "" if nonpass is None else " ".join(
            [nonpass.attrib.get("message", ""), nonpass.text or ""]
        )
        expected_missing_path = ARTIFACT_BOUND_TEST_PATHS.get(node_id)
        frozen_missing_artifact_case = (
            expected_missing_path is not None
            and not (ROOT / expected_missing_path).exists()
            and expected_missing_path in nonpass_text
            and any(token in nonpass_text for token in ARTIFACT_MISSING_EVIDENCE)
        )
        skip_text = "" if skipped is None else " ".join(
            [skipped.attrib.get("message", ""), skipped.text or ""]
        )
        explicitly_unavailable = (
            node_id == PAL_UNAVAILABLE_TEST_NODE
            and "UNAVAILABLE_ARTIFACT_BOUND" in skip_text
        )
        if failure is not None and frozen_missing_artifact_case:
            unavailable_failed += 1
        elif error is not None and frozen_missing_artifact_case:
            unavailable_errors += 1
        elif skipped is not None and explicitly_unavailable:
            unavailable_skipped += 1
    unavailable = unavailable_failed + unavailable_errors + unavailable_skipped
    failed = raw_failed - unavailable_failed
    errors = raw_errors - unavailable_errors
    skipped = raw_skipped - unavailable_skipped
    return {
        "tests": tests,
        "passed": tests - raw_failed - raw_errors - raw_skipped,
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
        "unavailable_artifact_bound": unavailable,
        "raw_pytest_failures": raw_failed,
        "raw_pytest_errors": raw_errors,
        "raw_pytest_skipped": raw_skipped,
    }


def _markdown_table(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    values = frame.loc[:, columns].copy()
    for column in values.columns:
        values[column] = values[column].map(
            lambda value: "—"
            if pd.isna(value)
            else f"{value:.4f}"
            if isinstance(value, (float, np.floating))
            else str(value)
        )
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = [
        "| " + " | ".join(str(row[column]) for column in columns) + " |"
        for _, row in values.iterrows()
    ]
    return "\n".join([header, divider, *rows])


def _boolean_series(values: pd.Series) -> pd.Series:
    return values.map(
        lambda value: bool(value)
        if isinstance(value, (bool, np.bool_))
        else str(value).strip().lower() == "true"
    )


def _overall_classification(
    competence: pd.DataFrame,
    weighting: pd.DataFrame,
    bootstrap: pd.DataFrame,
) -> tuple[str, str]:
    mhd_competence = competence[competence["availability_status"] == "available"]
    mhd_weighting = weighting[weighting["availability_status"] == "available"]
    mhd_bootstrap = bootstrap[bootstrap["availability_status"] == "available"]
    clear_advantage = bool(
        mhd_bootstrap[
            mhd_bootstrap["comparison_id"].isin(
                [
                    "01_rf_vs_full_vote",
                    "02_gb_vs_full_vote",
                ]
            )
        ]["clear_material_advantage"].pipe(_boolean_series).any()
    )
    wide_collapse = bool(
        mhd_competence[mhd_competence["delta"].isin([0.02, 0.03])][
            "multiplicity_collapsed"
        ].pipe(_boolean_series).any()
    )
    weighting_collapse = bool(
        mhd_weighting[mhd_weighting["scheme"].isin(["B", "C"])][
            "multiplicity_collapsed"
        ].pipe(_boolean_series).any()
    )
    if clear_advantage or wide_collapse or weighting_collapse:
        return (
            "C. SUBSTANTIAL METHODOLOGICAL CONCERN",
            "clear flexible advantage and/or multiplicity collapse under a prespecified sensitivity",
        )
    all_substantial = bool(
        mhd_competence["substantial_multiplicity"].pipe(_boolean_series).all()
        and mhd_weighting["substantial_multiplicity"].pipe(_boolean_series).all()
    )
    no_material_change = bool(
        not mhd_competence["material_change_vs_original_full_scheme_a"]
        .pipe(_boolean_series)
        .any()
        and not mhd_weighting[mhd_weighting["scheme"].isin(["B", "C"])][
            "material_change_vs_scheme_a"
        ]
        .pipe(_boolean_series)
        .any()
    )
    if all_substantial and no_material_change:
        return (
            "A. ROBUST SUPPORT",
            "no clear flexible advantage and stable substantial multiplicity in every available sensitivity",
        )
    return (
        "B. QUALIFIED SUPPORT",
        "no gross model-adequacy failure, but a narrow competence or weighting sensitivity changed multiplicity materially",
    )


def write_report(
    output_root: Path,
    *,
    focused_junit: Path | None = None,
    full_junit: Path | None = None,
) -> None:
    if focused_junit is None or full_junit is None:
        raise DataValidationError(
            "Both --focused-junit and --full-junit are required for exact test accounting."
        )
    for path in (
        output_root / "test_accounting.csv",
        output_root / "robustness_revision_report.md",
    ):
        if path.exists():
            raise DataValidationError(f"Report output already exists; refusing overwrite: {path}")
    protocol, protocol_sha = verify_protocol(output_root)
    _, membership_sha = verify_membership(output_root, protocol_sha)
    evaluation_manifest, evaluation_sha = verify_evaluation_manifest(
        output_root,
        protocol_sha=protocol_sha,
        membership_sha=membership_sha,
    )
    model = pd.read_csv(output_root / "model_adequacy_summary.csv")
    validation = pd.read_csv(output_root / "validation_performance_summary.csv")
    competence = pd.read_csv(output_root / "validation_only_competence_curve.csv")
    weighting = pd.read_csv(output_root / "weighting_sensitivity_summary.csv")
    bootstrap = pd.read_csv(output_root / "paired_block_bootstrap_ba_differences.csv")
    seed = pd.read_csv(output_root / "praxis_seed_sensitivity.csv")
    classification, classification_reason = _overall_classification(
        competence, weighting, bootstrap
    )
    focused = _read_junit(
        focused_junit,
        expected_node_ids=protocol["test_accounting"]["focused_node_ids"],
        suite_label="focused robustness suite",
    )
    full = _read_junit(
        full_junit,
        expected_node_ids=protocol["test_accounting"]["full_node_ids"],
        suite_label="full repository suite",
    )
    for suite_label, accounting in (
        ("focused robustness suite", focused),
        ("full repository suite", full),
    ):
        if accounting["failed"] or accounting["errors"] or accounting["skipped"]:
            raise DataValidationError(
                f"{suite_label} has a real failure/error/skip; refusing report publication."
            )
    test_accounting = [
        {"suite": "focused_robustness", **focused},
        {"suite": "full_existing_plus_robustness", **full},
    ]
    _atomic_csv(output_root / "test_accounting.csv", test_accounting)

    mhd_model = model[model["availability_status"] == "available"]
    model_table = mhd_model[
        mhd_model["model"].isin(
            [
                "logistic_regression",
                "majority_class",
                "direction_persistence",
                "depth3_cart",
                "random_forest",
                "gradient_boosting",
                "praxis_minimum_objective_tree",
                "full_equal_function_vote",
            ]
        )
    ]
    validation_table = validation[validation["availability_status"] == "available"]
    competence_table = competence[competence["availability_status"] == "available"]
    weighting_table = weighting[weighting["availability_status"] == "available"]
    bootstrap_table = bootstrap[bootstrap["availability_status"] == "available"]
    primary_clear = bootstrap_table[
        bootstrap_table["comparison_id"].isin(
            ["01_rf_vs_full_vote", "02_gb_vs_full_vote"]
        )
        & _boolean_series(bootstrap_table["clear_material_advantage"])
    ]
    minimum_tree_clear = bootstrap_table[
        (bootstrap_table["comparison_id"] == "06_best_flexible_vs_praxis_min")
        & _boolean_series(bootstrap_table["clear_material_advantage"])
    ]
    inventory = pd.read_csv(output_root / "primary_series_artifact_inventory.csv")
    inventory_table = inventory[
        [
            "series",
            "availability_status",
            "train_count",
            "train_start",
            "train_end",
            "validation_count",
            "validation_start",
            "validation_end",
            "test_count",
            "test_start",
            "test_end",
            "eligible_tree_count",
            "extracted_tree_count",
            "historical_tree_count_discrepancy",
        ]
    ]
    important_input_names = {
        "paper1_freeze",
        "mhd_raw",
        "predictive_freeze",
        "predictive_final_summary",
        "mhd_15m_config",
        "mhd_15m_daily",
        "mhd_15m_binary_train",
        "mhd_15m_binary_validation",
        "mhd_15m_binary_test",
        "mhd_15m_binarization_manifest",
        "mhd_15m_split_summary",
        "mhd_24m_config",
        "mhd_24m_daily",
        "mhd_24m_binary_train",
        "mhd_24m_binary_validation",
        "mhd_24m_binary_test",
        "mhd_24m_binarization_manifest",
        "mhd_24m_split_summary",
    }
    input_hashes = pd.DataFrame(
        [
            row
            for row in protocol["input_artifacts"]
            if row["name"] in important_input_names
        ]
    )
    pal_missing_lines = "\n".join(
        f"- `{row['path']}` — required by `{row['required_by']}` for {row['purpose']}."
        for row in protocol["pal_handling"]["required_components"]
        if row["status"] != "present"
    )
    competence_change_lines: list[str] = []
    weighting_change_lines: list[str] = []
    for series_id in sorted(competence_table["series"].unique()):
        series_curve = competence_table[competence_table["series"] == series_id]
        narrow = series_curve[np.isclose(series_curve["delta"], 0.01)].iloc[0]
        wide = series_curve[np.isclose(series_curve["delta"], 0.03)].iloc[0]
        competence_change_lines.append(
            f"- `{series_id}`: delta 0.03 to 0.01 changed retained trees "
            f"{int(wide['retained_tree_count'])} to {int(narrow['retained_tree_count'])}, "
            f"test functions {int(wide['unique_test_function_count'])} to "
            f"{int(narrow['unique_test_function_count'])}, mean U "
            f"{float(wide['mean_u']):.4f} to {float(narrow['mean_u']):.4f}, and "
            f"fraction U>0.50 {float(wide['fraction_u_gt_0_50']):.4f} to "
            f"{float(narrow['fraction_u_gt_0_50']):.4f}."
        )
        series_weighting = weighting_table[weighting_table["series"] == series_id]
        scheme_a = series_weighting[series_weighting["scheme"] == "A"].iloc[0]
        for scheme in ("B", "C"):
            candidate = series_weighting[series_weighting["scheme"] == scheme].iloc[0]
            weighting_change_lines.append(
                f"- `{series_id}` scheme {scheme} versus A: mean U "
                f"{float(candidate['mean_u']):.4f} versus {float(scheme_a['mean_u']):.4f}; "
                f"fraction U>0.50 {float(candidate['fraction_u_gt_0_50']):.4f} versus "
                f"{float(scheme_a['fraction_u_gt_0_50']):.4f}; majority agreement "
                f"{float(candidate['majority_prediction_agreement_vs_scheme_a']):.4f}; "
                "material change="
                f"{str(candidate['material_change_vs_scheme_a']).lower() == 'true'}."
            )
    competence_change_text = "\n".join(competence_change_lines)
    weighting_change_text = "\n".join(weighting_change_lines)
    result_paths = [row["path"] for row in evaluation_manifest["artifacts"]]
    created_lines = "\n".join(
        f"- `{path}`"
        for path in [
            relative(output_root / PROTOCOL_NAME),
            relative(output_root / PROTOCOL_HASH_NAME),
            relative(output_root / MEMBERSHIP_NAME),
            relative(output_root / MEMBERSHIP_HASH_NAME),
            *result_paths,
            relative(output_root / EVALUATION_MANIFEST_NAME),
            relative(output_root / EVALUATION_MANIFEST_HASH_NAME),
            relative(output_root / "test_accounting.csv"),
            relative(output_root / "robustness_revision_report.md"),
        ]
    )
    readiness = (
        "No. The MHD robustness package is complete, but the exact PAL input and formal "
        "artifacts are absent, so the three-primary-series package is not ready for final "
        "manuscript revision."
    )
    report = f"""# Robustness revision report

## Protocol and scope

- Protocol SHA-256: `{protocol_sha}`
- Validation-membership freeze SHA-256: `{membership_sha}`
- Evaluation-result manifest SHA-256: `{evaluation_sha}`
- Git HEAD: `{protocol['repository']['head']}` on `{protocol['repository']['branch']}`
- Available primary series: MHD 15 m and MHD 24 m
- PAL status: **NOT RUN — PAL INPUT/ARTIFACT MISSING**
- Instability uses strict `U > 0.50`; moving-block bootstrap uses 30 calendar days, 2,000 attempted paired replicates, and seed 42.

The MHD tests were historically exposed. This analysis prevents further test-driven selection, but it is not pristine holdout confirmation. All original baseline and completed predictive-revision artifacts remained byte-identical to the protocol snapshot.

The standardized flexible-model rows reuse the completed predictive-revision CV winners, validation thresholds, and validation-selected representations, followed by deterministic refits. No new grid was searched. The older continuous-only MHD 24 m adequacy table remains unchanged as contextual evidence and is not silently combined with this two-series summary.

### Primary-series artifact inventory

{_markdown_table(inventory_table, list(inventory_table.columns))}

### Concise input-hash inventory

{_markdown_table(input_hashes, ['name', 'path', 'sha256'])}

## 1. Do flexible models show a clear material advantage?

{_markdown_table(model_table, ['series', 'model', 'validation_balanced_accuracy', 'test_balanced_accuracy', 'test_accuracy', 'test_f1', 'test_mcc'])}

Under the frozen definition, a clear material advantage requires an observed BA gain of at least 0.020 and a paired block-bootstrap 2.5th percentile above zero. **{len(primary_clear)} primary flexible-versus-full-vote comparison(s) met that rule.** The best-flexible-versus-single-minimum-tree comparison met it in **{len(minimum_tree_clear)}** case(s), but that supporting comparator cannot by itself trigger classification C. These finite benchmark results do not establish a theoretical performance ceiling.

## 2–3. Validation performance within the objective-defined sets

{_markdown_table(validation_table, ['series', 'historical_expected_eligible_extracted_tree_count', 'eligible_tree_count', 'extracted_tree_count', 'historical_tree_count_discrepancy', 'validation_distinct_prediction_signatures', 'validation_ba_mean', 'validation_ba_population_sd', 'validation_ba_minimum', 'validation_ba_maximum', 'spearman_objective_vs_validation_ba', 'minimum_objective_tree_validation_ba'])}

The table reports individual trees, not empirical-function representatives. Objective-near-optimality does not imply identical held-out performance; the observed ranges and tied-rank correlations quantify the relationship directly.

## 4–5. Validation-only competence multiplicity

{_markdown_table(competence_table, ['series', 'delta', 'retained_tree_count', 'unique_test_function_count', 'mean_u', 'fraction_u_gt_0_50', 'unanimous_date_fraction', 'majority_vote_balanced_accuracy', 'mean_absolute_u_change_vs_original_full_scheme_a', 'material_change_vs_original_full_scheme_a'])}

Membership was frozen at the individual-tree level from validation BA only. Test-signature deduplication and equal-function voting occurred afterward. The full curve is reported; a small delta and its smaller function set are not hidden.

Observed delta 0.03-to-0.01 changes:

{competence_change_text}

## 6–7. Deduplication and weighting sensitivity

{_markdown_table(weighting_table, ['series', 'scheme', 'extracted_tree_count', 'unique_function_count', 'historical_expected_combined_functions', 'historical_combined_count_discrepancy', 'voting_unit_count', 'largest_equivalence_group_size', 'mean_u', 'fraction_u_gt_0_50', 'majority_vote_balanced_accuracy', 'spearman_u_vs_scheme_a', 'majority_prediction_agreement_vs_scheme_a', 'material_change_vs_scheme_a'])}

Scheme A is the original combined validation+test empirical-function definition; scheme B uses test-only functions; scheme C weights every extracted tree. Grouping uses prediction bytes only, never labels.

Observed weighting changes:

{weighting_change_text}

## 8. Paired moving-block bootstrap

{_markdown_table(bootstrap_table, ['series', 'comparison_id', 'model_a', 'model_b', 'observed_delta_balanced_accuracy', 'bootstrap_mean_delta_balanced_accuracy', 'confidence_interval_2_5', 'confidence_interval_97_5', 'proportion_differences_above_zero', 'valid_bootstrap_replicates', 'invalid_bootstrap_replicates', 'clear_material_advantage'])}

Each comparison applies the identical sampled dates to both models. One-class draws are excluded and counted rather than assigned BA=0.5. Conclusions are based on paired differences, not overlap between marginal intervals.

## 9. PAL availability

PAL is not evaluated. The authoritative NetCDF, locked screening daily series, processed daily series, formal PRAXIS output, and detailed local freeze are not present in this checkout and therefore not verified. No substitute station or dataset was used.

Exact unavailable PAL components:

{pal_missing_lines}

## 10. PRAXIS seed sensitivity

{_markdown_table(seed, ['series', 'seed', 'status', 'formal_eligible_tree_count', 'combined_empirical_function_count', 'mean_u', 'fraction_u_gt_0_50', 'vote_balanced_accuracy'])}

`tree-praxis==0.0.30` exposes no fitting seed. The repository seed can affect only capped random index selection, while both MHD sets are complete and below the 10,000-tree cap. Seeds 7 and 101 were therefore not run; this is an audited inapplicability result, not empirical evidence of temporal or sampling stability.

## Overall classification

**{classification}**

Reason: {classification_reason}.

This classification is descriptive and applies only to the two available MHD height series under the frozen definitions. It does not use causal, universal, or theoretical-ceiling language.

## Tests and preservation audit

{_markdown_table(pd.DataFrame(test_accounting), ['suite', 'passed', 'failed', 'skipped', 'errors', 'unavailable_artifact_bound', 'raw_pytest_failures', 'raw_pytest_errors', 'raw_pytest_skipped'])}

Unavailable artifact-bound checks are not counted as passes. The PAL absence check is explicitly unavailable. The full repository suite may also contain historical artifact-bound failures; its raw JUnit accounting is retained separately.

The adjusted unavailable count is restricted to the exact node IDs frozen in the protocol and explicit missing-file evidence. Any other failure or error remains a failure or error.

## Remaining methodological risks

- Both MHD test partitions were observed before this revision, so the performance comparison remains post-exposure and exploratory.
- Reusing one fixed validation partition for competence and frozen threshold/model choices can produce optimistic validation estimates.
- MHD 15 m and 24 m are two heights at one station, not independent station replication.
- Empirical functions are equal only on the specified finite prediction domains; this is not structural equality over all possible inputs.
- PRAXIS uses the locked lookahead-1 approximation, and no claim of globally optimal predictive performance is made.
- PAL cannot adjudicate cross-station robustness until its exact artifacts are restored.

## Readiness for manuscript revision

{readiness}

## Reproduction commands

Run these in order from the repository root in a checkout with the same frozen inputs:

```bash
.venv/bin/python scripts/run_robustness_revision.py freeze-protocol
.venv/bin/python scripts/run_robustness_revision.py develop-freeze
.venv/bin/python scripts/run_robustness_revision.py evaluate
.venv/bin/pytest tests/test_robustness_revision_metrics.py tests/test_robustness_revision_outputs.py --junitxml=results/robustness_revision/focused_tests.xml
.venv/bin/pytest --junitxml=results/robustness_revision/full_tests.xml
.venv/bin/python scripts/run_robustness_revision.py report --focused-junit results/robustness_revision/focused_tests.xml --full-junit results/robustness_revision/full_tests.xml
```

The first three commands are fail-closed and refuse to overwrite an existing freeze or evaluation. Use a new versioned output directory for a genuine correction.

## Files created by this revision

{created_lines}
"""
    _atomic_text(output_root / "robustness_revision_report.md", report)
    verify_protected_artifacts(protocol)
    if sha256_file(output_root / PROTOCOL_NAME) != protocol_sha:
        raise DataValidationError("Immutable protocol changed while writing the report.")
    if sha256_file(output_root / MEMBERSHIP_NAME) != membership_sha:
        raise DataValidationError("Immutable membership changed while writing the report.")
    verify_evaluation_manifest(
        output_root,
        protocol_sha=protocol_sha,
        membership_sha=membership_sha,
    )
    print(f"Wrote report with classification: {classification}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("freeze-protocol", "develop-freeze", "evaluate", "report"),
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--focused-junit", type=Path)
    parser.add_argument("--full-junit", type=Path)
    return parser.parse_args()


def main() -> int:
    arguments = parse_args()
    output_root = arguments.output_root.expanduser().resolve()
    if arguments.command == "freeze-protocol":
        freeze_protocol(output_root)
    elif arguments.command == "develop-freeze":
        develop_and_freeze(output_root)
    elif arguments.command == "evaluate":
        evaluate(output_root)
    else:
        write_report(
            output_root,
            focused_junit=(
                None
                if arguments.focused_junit is None
                else arguments.focused_junit.expanduser().resolve()
            ),
            full_junit=(
                None
                if arguments.full_junit is None
                else arguments.full_junit.expanduser().resolve()
            ),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
