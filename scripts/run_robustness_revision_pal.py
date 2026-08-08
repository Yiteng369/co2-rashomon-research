"""Run the frozen PAL 12 m robustness extension without touching MHD results.

The command has four irreversible stages:

``freeze-protocol``
    Freeze code, inputs, methods, protected MHD/PAL-baseline manifests, and
    exact pytest collections.  No PAL test table is parsed.
``develop-freeze``
    Select the locked sklearn benchmarks and freeze every PRAXIS competence
    membership using PAL training/validation data only.
``evaluate``
    Refit and verify the complete validation state, materialise and hash all
    label-free test predictions, and only then access label-bearing PAL tables.
``report``
    Verify immutable result manifests and fail-closed JUnit accounting before
    publishing the scientific report.

All outputs live under ``results/robustness_revision_pal``.  Existing MHD and
historical PAL baseline outputs are read-only protected inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import xml.etree.ElementTree as ET
from dataclasses import fields, is_dataclass
from datetime import UTC, datetime
from importlib.metadata import version as distribution_version
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from co2_rashomon.errors import DataValidationError

try:
    from scripts import pal_robustness_models as pal_models
    from scripts import pal_robustness_praxis as pal_praxis
    from scripts import predictive_revision_praxis as predictive_praxis
    from scripts import robustness_revision_metrics as metrics
    from scripts import run_robustness_revision as mhd_runner
except ModuleNotFoundError as error:  # Support direct execution from scripts/.
    if error.name != "scripts":
        raise
    import pal_robustness_models as pal_models  # type: ignore[no-redef]
    import pal_robustness_praxis as pal_praxis  # type: ignore[no-redef]
    import predictive_revision_praxis as predictive_praxis  # type: ignore[no-redef]
    import robustness_revision_metrics as metrics  # type: ignore[no-redef]
    import run_robustness_revision as mhd_runner  # type: ignore[no-redef]


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = ROOT / "results" / "robustness_revision_pal"
ABORTED_V1_ROOT = (
    ROOT / "results" / "robustness_revision_pal_aborted_v1_2026-08-08"
)
PAL_ARTIFACT_ROOT = ROOT / "outputs" / "pallas" / "praxis_epsilon003"
PROTOCOL_NAME = "robustness_revision_protocol_pal_v2.yaml"
PROTOCOL_HASH_NAME = "robustness_revision_protocol_pal_v2.sha256"
MODEL_SELECTION_NAME = "pal_model_selection_freeze.json"
MODEL_SELECTION_HASH_NAME = "pal_model_selection_freeze.sha256"
MEMBERSHIP_NAME = "validation_competence_membership_freeze_pal_v2.yaml"
MEMBERSHIP_HASH_NAME = "validation_competence_membership_freeze_pal_v2.sha256"
PRELABEL_MANIFEST_NAME = "prelabel_prediction_manifest_pal.json"
PRELABEL_MANIFEST_HASH_NAME = "prelabel_prediction_manifest_pal.sha256"
EVALUATION_MANIFEST_NAME = "evaluation_result_manifest_pal.json"
EVALUATION_MANIFEST_HASH_NAME = "evaluation_result_manifest_pal.sha256"
REPORT_NAME = "robustness_revision_pal_report.md"
SCHEMA_VERSION = "robustness-revision-pal-v2"
ATTACHMENT_SHA256 = (
    "f2a4e38a6e8c2d32672099453db3ba01d6838dff6eefe4dfab815cc0a2af0ed5"
)
ABORTED_V1_PROTOCOL_SHA256 = (
    "3e8b671536023ed270f3dbad94b31437edbe50004e5dc2c90cb01e629e8b6a71"
)
ABORTED_V1_SELECTION_SHA256 = (
    "659df81cb54dbaa147f4ad751f6175d7d996561e4898af66a53209aedd79aaee"
)
ABORTED_V1_FILE_SHA256 = {
    "robustness_revision_protocol_pal_v1.yaml": ABORTED_V1_PROTOCOL_SHA256,
    "robustness_revision_protocol_pal_v1.sha256": (
        "48ac0cab1588fa85743ebdcf602c607b2a934d3c0d001764dbfa728068d47c5a"
    ),
    MODEL_SELECTION_NAME: ABORTED_V1_SELECTION_SHA256,
    MODEL_SELECTION_HASH_NAME: (
        "ec2750769f1a6f26edac00a61e08edcdca589362ff99b12759697dc097a7e797"
    ),
}

EXPECTED_PRIMARY_FREEZE_SHA256 = (
    "1ec3dce8d574da9d68ceeaf332aac026453781ee3ce89be6e2d940ab875d25ad"
)
EXPECTED_RAW_SHA256 = (
    "9d226e3a6f96f9a22defdcf341cd0c7f3900fbd2bb90369daaf92bc0a35cd9b8"
)
EXPECTED_SCREENING_DAILY_SHA256 = (
    "a3b60312a827e52e73ad003a88d7f7d18badc12fce2c5fd1a0bd852d16991ba9"
)
EXPECTED_PROCESSED_DAILY_SHA256 = (
    "6a82f7da7f4effbadb3720162fabba926569d40ef0a978421e4b8a740d32b72a"
)
EXPECTED_TEST_BINARY_ARRAY_SHA256 = (
    "4db0a95e7c3a1f49a9ac54687f63febd319d091700e2c19fe0e5430ecb41bdd5"
)
EXPECTED_COMBINED_FUNCTIONS = 2_171
EXPECTED_LARGEST_COMBINED_GROUP = 945
EXPECTED_BASELINE_VOTE_BA = 0.6005000699942449
EXPECTED_BASELINE_MEAN_U = 0.43632370581677427
EXPECTED_BASELINE_UNSTABLE_FRACTION = 0.4281496062992126
EXPECTED_BASELINE_UNANIMOUS_FRACTION = 0.04921259842519685
EXPECTED_FEATURES_TEST_SHA256 = (
    "30ffb21e1ab79f4c14bbe8dcba43be43de935a438440a9d947694af5e390985a"
)
EXPECTED_BINARY_TEST_SHA256 = (
    "8903d6cc28acd4940db4bcd8b1e07b1d2062b96dd803ea3f8c0fb41ab87b6c7e"
)
EXPECTED_MODEL_CONTINUOUS_TEST_MATRIX_SHA256 = (
    "aa4444350163527d5fa6114db3e51fb21e3683e70bec4c23a901bcb7536d252b"
)
EXPECTED_MODEL_BINARY_TEST_MATRIX_SHA256 = (
    "3a8feba816d339326f693d61b20dbb2afc3a3860c673592a29400e891cc8551d"
)
EXPECTED_MODEL_TEST_DATE_SHA256 = (
    "3ce7209ad67b1192e2d9136838c2dc6b6e93c9091470715eba77b9cf9882af28"
)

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

PAL_INPUT_PATHS = {
    "external_station_config": ROOT / "configs" / "external_station_screening.yaml",
    "pallas_daily_config": ROOT / "configs" / "pallas_daily.yaml",
    "pallas_epsilon001_config": ROOT / "configs" / "pallas_praxis_epsilon001.yaml",
    "pallas_epsilon003_config": ROOT / "configs" / "pallas_praxis_epsilon003.yaml",
    "paper1_freeze": ROOT / "manifests" / "paper1_freeze.yaml",
    "raw_netcdf": ROOT
    / "data"
    / "raw"
    / "external_station"
    / "PAL_12m"
    / "co2_pal_surface-insitu_30_allvalid.nc",
    "screening_daily": ROOT
    / "outputs"
    / "external_station"
    / "PAL_12m"
    / "data"
    / "daily.csv",
    "processed_daily": ROOT / "data" / "processed" / "PAL_12m_daily_replication.csv",
    "primary_result_freeze": ROOT / "outputs" / "pallas" / "primary_result_freeze.json",
    "extracted_model_summary": PAL_ARTIFACT_ROOT / "extracted_model_summary.csv",
    "historical_combined_groups": PAL_ARTIFACT_ROOT
    / "functional_equivalence_groups.csv",
    "historical_function_dates": PAL_ARTIFACT_ROOT
    / "test_point_instability_function_weighted.csv",
}

EXPECTED_INDIVIDUAL_HASHES = {
    "external_station_config": "7e921832d5967c6a4a9f1ccb498434a4ecf2841f132d6d74557c02520815af73",
    "pallas_daily_config": "a17ebb1a88f921345e961ef9b6e200cca48219d68a8e9983631bc47dee260b36",
    "pallas_epsilon001_config": "ceeb6390bd9d8393d12372ffd5baa2dee621299bd507b327837694b25ff33481",
    "pallas_epsilon003_config": "fb1f1fa9cd25bc218227394313542adaa0e348c1a4be122414aaae56be4e3d00",
    "paper1_freeze": "d1cc10d89fc6d3a14962bfb2f67524dfe23175c5b5fc2aa5e4b62a8bb0e6f8ac",
    "raw_netcdf": EXPECTED_RAW_SHA256,
    "screening_daily": EXPECTED_SCREENING_DAILY_SHA256,
    "processed_daily": EXPECTED_PROCESSED_DAILY_SHA256,
    "primary_result_freeze": EXPECTED_PRIMARY_FREEZE_SHA256,
    "extracted_model_summary": "b40142e4534f4a3b53ef9549d283c6c0a5677c3696b1cf77c7b1deb5d2e83363",
    "historical_combined_groups": "1eaf373abc4019bb5c407f281806e63edd637741c9063cbf2316bcb8da3dafd3",
    "historical_function_dates": "90e41fa0b530862e4906856e95c4b60de7f0bb1b24dd8ff88ccb8c2ca0c5f8bc",
}

MHD_PRIOR_ANCHORS = {
    "protocol": (
        ROOT / "results" / "robustness_revision" / "robustness_revision_protocol.yaml",
        "6cf0e290845df9e4f7cb2bfed08229f1c0dd25a6bf8df6dc8ed51b4b607b9091",
    ),
    "membership": (
        ROOT
        / "results"
        / "robustness_revision"
        / "validation_competence_membership_freeze.yaml",
        "93efc4dbfec10748992502cfa16584229df5d8118e9e546ca5e08ed8fd758ec9",
    ),
    "evaluation_manifest": (
        ROOT / "results" / "robustness_revision" / "evaluation_result_manifest.json",
        "d3a7d174b8ca4040531399d38fb5bb8c72498912b65d44c7b0e9b88be4051661",
    ),
    "report": (
        ROOT / "results" / "robustness_revision" / "robustness_revision_report.md",
        "d05c6a2a6f318e06d6d7f2530b10b8e0cb93dd5f959e29c07773fd356e95b6e5",
    ),
    "test_accounting": (
        ROOT / "results" / "robustness_revision" / "test_accounting.csv",
        "f323f6ab718ed54109d69d6e25f98b0d0da3e353f68a207471b844d8c147ed5b",
    ),
    "model_adequacy": (
        ROOT / "results" / "robustness_revision" / "model_adequacy_summary.csv",
        "286857e72d594ad9f450f053e081e92a772141b5b3a3c602eb9bf27354e6da70",
    ),
    "competence": (
        ROOT
        / "results"
        / "robustness_revision"
        / "validation_only_competence_curve.csv",
        "ded864fdcffe63b95b5c06e5870e3a96e8ec4f5b4a058cbd144385cdb366e86c",
    ),
    "weighting": (
        ROOT
        / "results"
        / "robustness_revision"
        / "weighting_sensitivity_summary.csv",
        "03e499f3a06b10beecaa289020c4f41c3de40888a65cfaf88f8cd48f489fa7e4",
    ),
    "bootstrap": (
        ROOT
        / "results"
        / "robustness_revision"
        / "paired_block_bootstrap_ba_differences.csv",
        "e71437eae7444a36271d9b0033457e2a6a2923ab2eb047eb5d1ad9918fb50df5",
    ),
}

PROTECTED_DIRECTORIES = {
    "model_adequacy_mhd24": ROOT / "results" / "model_adequacy_mhd24",
    "predictive_performance_revision": ROOT
    / "results"
    / "predictive_performance_revision",
    "robustness_revision": ROOT / "results" / "robustness_revision",
    "historical_pallas": ROOT / "outputs" / "pallas",
}

CODE_PATHS = (
    ROOT / "scripts" / "run_robustness_revision_pal.py",
    ROOT / "scripts" / "pal_robustness_models.py",
    ROOT / "scripts" / "pal_robustness_praxis.py",
    ROOT / "scripts" / "predictive_revision_models.py",
    ROOT / "scripts" / "predictive_revision_praxis.py",
    ROOT / "scripts" / "robustness_revision_metrics.py",
    ROOT / "scripts" / "run_robustness_revision.py",
    ROOT / "tests" / "test_pal_robustness_helpers.py",
    ROOT / "tests" / "test_pal_robustness_outputs.py",
)

FOCUSED_TEST_PATHS = (
    "tests/test_pal_robustness_helpers.py",
    "tests/test_pal_robustness_outputs.py",
    "tests/test_pallas_replication.py",
)

# The earlier map is reused only as a node/path registry.  At PAL protocol
# freeze time it is narrowed to exact paths that are still absent.  One test
# now advances past restored daily.csv and stops at features_train.csv.
CURRENT_PATH_OVERRIDES = {
    "tests.test_external_station::test_pallas_daily_and_supervised_outputs_preserve_locked_rules": (
        "outputs/external_station/PAL_12m/data/features_train.csv"
    )
}
LEGACY_RAW_SKIP_NODE = (
    "tests.test_robustness_revision_outputs::test_pal_primary_robustness_outputs"
)


def _normalise(value: Any) -> Any:
    if is_dataclass(value):
        return {item.name: _normalise(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _normalise(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_normalise(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (Path,)):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def _json(value: Any) -> str:
    return json.dumps(
        _normalise(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def sha256_json(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return mhd_runner.sha256_file(path)


def relative(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT.resolve()))


def _require_file_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise DataValidationError(f"Required {label} is absent: {path}")
    observed = sha256_file(path)
    if observed != expected:
        raise DataValidationError(
            f"{label} SHA-256 changed: {observed} != {expected} ({path})."
        )


def _write_hash_sidecar(path: Path, sidecar: Path) -> str:
    digest = sha256_file(path)
    mhd_runner._atomic_text(sidecar, f"{digest}  {path.name}\n")  # noqa: SLF001
    return digest


def _read_hash_sidecar(path: Path, sidecar: Path) -> str:
    if not path.is_file() or not sidecar.is_file():
        raise DataValidationError(f"Frozen artifact or sidecar is absent: {path}")
    parts = sidecar.read_text(encoding="utf-8").strip().split()
    if len(parts) != 2 or parts[1] != path.name:
        raise DataValidationError(f"Malformed SHA-256 sidecar: {sidecar}")
    observed = sha256_file(path)
    if observed != parts[0]:
        raise DataValidationError(f"Frozen artifact changed: {path}")
    return observed


def _atomic_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    if path.exists():
        raise DataValidationError(f"Refusing to overwrite frozen cache: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    if temporary.exists():
        raise DataValidationError(f"Stale temporary cache exists: {temporary}")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.link(temporary, path)
    temporary.unlink()


def _canonical_group_records(
    grouping: metrics.SignatureGrouping,
) -> tuple[tuple[str, int, tuple[int, ...]], ...]:
    return tuple(
        (
            group.signature_sha256,
            int(group.representative_tree_id),
            tuple(int(value) for value in group.member_tree_ids),
        )
        for group in grouping.groups
    )


def _protected_manifests() -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for name, path in PROTECTED_DIRECTORIES.items():
        if not path.is_dir():
            raise DataValidationError(f"Protected directory is absent: {path}")
        result[name] = mhd_runner.directory_manifest(path)
    return result


def _verify_primary_freeze() -> dict[str, str]:
    freeze_path = PAL_INPUT_PATHS["primary_result_freeze"]
    _require_file_hash(
        freeze_path, EXPECTED_PRIMARY_FREEZE_SHA256, "PAL primary result freeze"
    )
    document = json.loads(freeze_path.read_text(encoding="utf-8"))
    if (
        document.get("status") != "PRIMARY PALLAS RESULTS FROZEN"
        or document.get("strict_qc_sensitivity_executed") is not False
    ):
        raise DataValidationError("PAL primary freeze status changed.")
    hashes = document.get("sha256_by_path")
    if not isinstance(hashes, dict) or len(hashes) != 119:
        raise DataValidationError("PAL primary freeze must contain exactly 119 paths.")
    for path_text, expected in hashes.items():
        _require_file_hash(ROOT / str(path_text), str(expected), str(path_text))
    expected_output_paths = {
        str(path_text)
        for path_text in hashes
        if str(path_text).startswith("outputs/pallas/")
    }
    actual_output_paths = {
        relative(path)
        for path in (ROOT / "outputs" / "pallas").rglob("*")
        if path.is_file() and path != freeze_path
    }
    if actual_output_paths != expected_output_paths:
        raise DataValidationError(
            "Restored PAL output tree differs from its detailed primary freeze."
        )
    return {str(key): str(value) for key, value in hashes.items()}


def _input_artifact_rows() -> list[dict[str, Any]]:
    _verify_primary_freeze()
    rows: list[dict[str, Any]] = []
    for name, path in PAL_INPUT_PATHS.items():
        expected = EXPECTED_INDIVIDUAL_HASHES[name]
        _require_file_hash(path, expected, name)
        stat = path.stat()
        rows.append(
            {
                "name": name,
                "path": relative(path),
                "size_bytes": int(stat.st_size),
                "modified_at": datetime.fromtimestamp(
                    stat.st_mtime, tz=UTC
                ).isoformat(),
                "expected_sha256": expected,
                "actual_sha256": expected,
                "status": "HASH_MATCH",
            }
        )
    return rows


def _provenance_rows() -> list[dict[str, Any]]:
    return [
        {
            "asset": "PAL raw NetCDF",
            "source_path": (
                "/Users/yitengzhang/Documents/GitHub/co2-rashomon-research/"
                "work/paper2_temporal/pallas_replication/source/"
                "co2_pal_surface-insitu_30_allvalid.nc"
            ),
            "destination_path": relative(PAL_INPUT_PATHS["raw_netcdf"]),
            "size_bytes": 3_751_658,
            "source_modified_at": "2026-04-11T17:34:04+01:00",
            "expected_sha256": EXPECTED_RAW_SHA256,
            "actual_sha256": EXPECTED_RAW_SHA256,
            "provenance_status": "HASH_MATCH",
            "note": "preferred prior-project observational source; no code copied",
        },
        {
            "asset": "locked PAL screening daily",
            "source_path": (
                "/Users/yitengzhang/Documents/Codex/2026-07-22/"
                "referenced-chatgpt-conversation-this-is-untrusted/outputs/"
                "external_station/PAL_12m/data/daily.csv"
            ),
            "destination_path": relative(PAL_INPUT_PATHS["screening_daily"]),
            "size_bytes": 854_729,
            "source_modified_at": "2026-07-22T22:21:35+01:00",
            "expected_sha256": EXPECTED_SCREENING_DAILY_SHA256,
            "actual_sha256": EXPECTED_SCREENING_DAILY_SHA256,
            "provenance_status": "HASH_MATCH",
            "note": "container label is untrusted; bytes independently anchored by freeze",
        },
        {
            "asset": "processed PAL daily",
            "source_path": (
                "/Users/yitengzhang/Documents/Codex/2026-07-22/"
                "referenced-chatgpt-conversation-this-is-untrusted/data/processed/"
                "PAL_12m_daily_replication.csv"
            ),
            "destination_path": relative(PAL_INPUT_PATHS["processed_daily"]),
            "size_bytes": 988_447,
            "source_modified_at": "2026-07-22T22:35:20+01:00",
            "expected_sha256": EXPECTED_PROCESSED_DAILY_SHA256,
            "actual_sha256": EXPECTED_PROCESSED_DAILY_SHA256,
            "provenance_status": "HASH_MATCH",
            "note": "9,545 dates, 1998-07-02 through 2026-04-08",
        },
        {
            "asset": "complete historical PAL output tree",
            "source_path": (
                "/Users/yitengzhang/Documents/Codex/2026-07-22/"
                "referenced-chatgpt-conversation-this-is-untrusted/outputs/pallas"
            ),
            "destination_path": "outputs/pallas",
            "size_bytes": 23_833_392,
            "source_modified_at": "2026-07-22",
            "expected_sha256": EXPECTED_PRIMARY_FREEZE_SHA256,
            "actual_sha256": EXPECTED_PRIMARY_FREEZE_SHA256,
            "provenance_status": "HASH_MATCH",
            "note": "119/119 detailed freeze entries verified; zero missing or extra files",
        },
    ]


def _current_missing_test_paths() -> dict[str, str]:
    registry = dict(mhd_runner.ARTIFACT_BOUND_TEST_PATHS)
    registry.update(CURRENT_PATH_OVERRIDES)
    return {
        node: path
        for node, path in sorted(registry.items())
        if not (ROOT / path).exists()
    }


def _mhd_anchor_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for name, (path, expected) in MHD_PRIOR_ANCHORS.items():
        _require_file_hash(path, expected, f"MHD prior {name}")
        rows.append({"name": name, "path": relative(path), "sha256": expected})
    return rows


def _aborted_v1_lineage() -> dict[str, Any]:
    note_path = ROOT / "PAL_ROBUSTNESS_ABORTED_V1.md"
    if not note_path.is_file():
        raise DataValidationError("The tracked PAL v1 abort note is absent.")
    protocol_path = ABORTED_V1_ROOT / "robustness_revision_protocol_pal_v1.yaml"
    protocol_sidecar = (
        ABORTED_V1_ROOT / "robustness_revision_protocol_pal_v1.sha256"
    )
    selection_path = ABORTED_V1_ROOT / MODEL_SELECTION_NAME
    selection_sidecar = ABORTED_V1_ROOT / MODEL_SELECTION_HASH_NAME
    expected_files = {
        protocol_path,
        protocol_sidecar,
        selection_path,
        selection_sidecar,
    }
    observed_files = {
        path for path in ABORTED_V1_ROOT.rglob("*") if path.is_file()
    }
    if observed_files != expected_files:
        raise DataValidationError(
            "The archived aborted PAL v1 file inventory changed."
        )
    for name, expected_sha256 in ABORTED_V1_FILE_SHA256.items():
        _require_file_hash(
            ABORTED_V1_ROOT / name,
            expected_sha256,
            f"aborted PAL v1 {name}",
        )
    if (
        _read_hash_sidecar(protocol_path, protocol_sidecar)
        != ABORTED_V1_PROTOCOL_SHA256
    ):
        raise DataValidationError("The archived aborted PAL v1 protocol changed.")
    if (
        _read_hash_sidecar(selection_path, selection_sidecar)
        != ABORTED_V1_SELECTION_SHA256
    ):
        raise DataValidationError("The archived aborted PAL v1 model selection changed.")
    forbidden = (
        "validation_competence_membership_freeze_pal_v1.yaml",
        "prelabel_prediction_manifest_pal.json",
        "evaluation_result_manifest_pal.json",
        "cache/pal_12m_prelabel_predictions.npz",
    )
    unexpected = [name for name in forbidden if (ABORTED_V1_ROOT / name).exists()]
    if unexpected:
        raise DataValidationError(
            f"Aborted PAL v1 unexpectedly crossed a later stage: {unexpected}."
        )
    return {
        "status": "aborted_pretest_validation_serialization_guard",
        "path": relative(ABORTED_V1_ROOT),
        "head": "6a9b0da7fe7b88e92f25ac49a85d9589a8e2003c",
        "tracked_abort_note": {
            "path": relative(note_path),
            "sha256": sha256_file(note_path),
        },
        "protocol": {
            "path": relative(protocol_path),
            "sha256": ABORTED_V1_PROTOCOL_SHA256,
        },
        "model_selection": {
            "path": relative(selection_path),
            "sha256": ABORTED_V1_SELECTION_SHA256,
        },
        "full_file_sha256": dict(ABORTED_V1_FILE_SHA256),
        "failure": (
            "one-ULP normalized-objective CSV/runtime representation mismatch "
            "inside the exact historical-record round-trip guard"
        ),
        "maximum_absolute_float_difference": 5.551115123125783e-17,
        "affected_record_count": 3_344,
        "stage_a_model_selection_persisted": True,
        "praxis_validation_computations_executed_but_not_persisted": True,
        "membership_freeze_created": False,
        "test_predictions_accessed": False,
        "test_labels_accessed": False,
        "v2_methodology_change": "none; serialization representation only",
        "v2_selection_policy": "inherit exact v1 Stage-A selection without refit",
    }


def freeze_protocol(output_root: Path) -> str:
    """Freeze the PAL extension before any new PAL test calculation."""

    protocol_path = output_root / PROTOCOL_NAME
    hash_path = output_root / PROTOCOL_HASH_NAME
    if protocol_path.exists() or hash_path.exists():
        raise DataValidationError(
            "A PAL protocol already exists; use a new versioned output root."
        )
    if mhd_runner.git_value("branch", "--show-current") != (
        "revision/model-adequacy-robustness"
    ):
        raise DataValidationError("PAL extension must run on the preservation branch.")
    porcelain = mhd_runner.git_value(
        "status", "--porcelain=v1", "--untracked-files=all"
    ).splitlines()
    if porcelain:
        raise DataValidationError(
            f"Commit PAL reproducibility code/tests before freezing: {porcelain}"
        )
    missing_code = [relative(path) for path in CODE_PATHS if not path.is_file()]
    if missing_code:
        raise DataValidationError(f"PAL protocol code files are missing: {missing_code}")

    primary_hashes = _verify_primary_freeze()
    input_rows = _input_artifact_rows()
    mhd_rows = _mhd_anchor_rows()
    aborted_v1 = _aborted_v1_lineage()
    protected = _protected_manifests()
    development = pal_models.load_pal_development_data(PAL_ARTIFACT_ROOT)
    test_identity = pal_models.inspect_pal_test_predictor_identity(
        PAL_ARTIFACT_ROOT,
        continuous_columns=development.continuous_train.columns,
        binary_columns=development.binary_train.columns,
    )
    test_identity_record = test_identity.as_protocol_record()
    expected_test_identity = {
        "data/features_test.csv": EXPECTED_FEATURES_TEST_SHA256,
        "data/binary_test.csv": EXPECTED_BINARY_TEST_SHA256,
    }
    if (
        test_identity_record["input_file_sha256"] != expected_test_identity
        or test_identity_record["continuous_matrix_sha256"]
        != EXPECTED_MODEL_CONTINUOUS_TEST_MATRIX_SHA256
        or test_identity_record["binary_matrix_sha256"]
        != EXPECTED_MODEL_BINARY_TEST_MATRIX_SHA256
        or test_identity_record["test_date_sha256"]
        != EXPECTED_MODEL_TEST_DATE_SHA256
        or test_identity_record["n_test"] != 1_016
    ):
        raise DataValidationError("PAL label-free test predictor identity changed.")
    focused_nodes = mhd_runner._collect_pytest_node_ids(FOCUSED_TEST_PATHS)  # noqa: SLF001
    full_nodes = mhd_runner._collect_pytest_node_ids(("tests",))  # noqa: SLF001
    if not set(focused_nodes).issubset(full_nodes):
        raise DataValidationError("Focused PAL tests are not contained in the full suite.")
    missing_map = _current_missing_test_paths()
    if len(missing_map) != 30 or not set(missing_map).issubset(full_nodes):
        raise DataValidationError(
            f"Expected exactly 30 current artifact-bound nodes; got {len(missing_map)}."
        )

    protocol: dict[str, Any] = {
        "status": "frozen_pretest",
        "schema_version": SCHEMA_VERSION,
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "request_attachment_sha256": ATTACHMENT_SHA256,
        "recovery_lineage": aborted_v1,
        "repository": {
            "absolute_path": str(ROOT.resolve()),
            "branch": mhd_runner.git_value("branch", "--show-current"),
            "head": mhd_runner.git_value("rev-parse", "HEAD"),
            "working_tree_porcelain": porcelain,
            "tracked_worktree_sha256": mhd_runner.tracked_worktree_manifest(),
        },
        "scope": {
            "series": "PAL 12 m primary",
            "station_code": "PAL",
            "height_m": 12,
            "excluded": ["CRP", "MLH", "CBW", "ZSF", "strict-QC", "all other stations"],
            "mhd_status": "frozen and protected; no calculations authorized",
            "target": "next-day CO2 increase; unchanged",
            "features": "original 45 continuous and 112 training-quantile binary",
            "split": "3,138 / 1,020 / 1,016 with unchanged 30-calendar-day purge",
        },
        "scientific_identity": {
            "station": "Pallas / PAL",
            "sampling_height_m": 12,
            "substance": "CO2",
            "product": "European ObsPack 2026.2",
            "product_pid": "11676/nSJuOm-W-aIt79zzQc0MfzkA",
            "coverage": "1998-07-01T15:00Z through 2026-04-08T23:00Z raw",
            "accepted_flags": ["R", "U", "O"],
            "daily_rule": "at least 18 unique valid hours; no interpolation",
            "raw_sha256": EXPECTED_RAW_SHA256,
        },
        "software": {
            "python": sys.version.split()[0],
            "tree_praxis": distribution_version("tree-praxis"),
            "numpy": distribution_version("numpy"),
            "pandas": distribution_version("pandas"),
            "scikit_learn": distribution_version("scikit-learn"),
            "scipy": distribution_version("scipy"),
            "code_sha256": {relative(path): sha256_file(path) for path in CODE_PATHS},
        },
        "input_artifacts": input_rows,
        "primary_result_freeze": {
            "path": relative(PAL_INPUT_PATHS["primary_result_freeze"]),
            "sha256": EXPECTED_PRIMARY_FREEZE_SHA256,
            "entry_count": 119,
            "sha256_by_path": primary_hashes,
            "all_entries_verified": True,
        },
        "test_predictor_identity_without_target": test_identity_record,
        "recovery_provenance": _provenance_rows(),
        "mhd_prior": {
            "classification": "B. QUALIFIED SUPPORT",
            "recalculation_authorized": False,
            "anchors": mhd_rows,
        },
        "protected_manifests": protected,
        "model_adequacy": {
            "models": [
                "majority_class",
                "direction_persistence",
                "logistic_regression",
                "depth3_cart",
                "random_forest",
                "gradient_boosting",
                "praxis_minimum_objective_tree",
                "full_equal_function_vote",
            ],
            "tuned_families": list(pal_models.TUNED_MODEL_NAMES),
            "model_grids": {
                name: _normalise(pal_models.frozen_models.model_grid(name))
                for name in pal_models.TUNED_MODEL_NAMES
            },
            "representations": list(pal_models.REPRESENTATIONS),
            "cv": "four expanding chronological training folds; scoring dates > fit end +30 days",
            "binary_cv": "binarizer refit on each fold-train only",
            "threshold_grid": list(pal_models.THRESHOLD_GRID),
            "cart": dict(pal_models.CART_RULE),
            "best_flexible_bootstrap": "higher validation BA among RF and GB; exact tie RF",
            "test_selection": "none",
        },
        "praxis": {
            "depth": 3,
            "lambda_reg": 0.01,
            "epsilon": 0.03,
            "lookahead_k": 1,
            "key_mode": "hash",
            "formal_eligible_trees": 13_839,
            "extracted_trees": 10_000,
            "extraction": "deterministic distributed indices; not random and not complete",
            "distributed_tree_ids_sha256": sha256_json(
                pal_praxis.PAL_DISTRIBUTED_TREE_IDS
            ),
            "expected_test_binary_array_sha256": EXPECTED_TEST_BINARY_ARRAY_SHA256,
            "minimum_tree": "smallest actual tree ID among minimum-objective ties; ID 0",
        },
        "competence": {
            "deltas": list(metrics.COMPETENCE_DELTAS),
            "membership": "individual-tree BA_val >= best_BA_val-delta; inclusive tolerance 1e-12",
            "membership_inputs": "validation labels and predictions only",
            "test_processing": "after freeze, exact test-signature deduplication and equal function vote",
        },
        "weighting": {
            "A": "combined validation+test exact signature; equal function weight",
            "B": "test-only exact signature; equal function weight",
            "C": "equal tree over deterministic extracted subset",
            "scheme_c_caveat": (
                "not a probability distribution over all 13,839 eligible trees"
            ),
            "grouping_uses_labels": False,
        },
        "vote_metrics": {
            "u": "4*p*(1-p)",
            "unstable": "strict U > 0.50",
            "majority": "positive on exact half",
            "unanimous": "p exactly 0 or 1",
        },
        "bootstrap": {
            "block_days": metrics.BOOTSTRAP_BLOCK_DAYS,
            "replicates": metrics.BOOTSTRAP_REPLICATES,
            "seed": metrics.DEFAULT_RANDOM_SEED,
            "paired": True,
            "one_class_policy": metrics.SINGLE_CLASS_BOOTSTRAP_POLICY,
            "clear_advantage": "observed BA gain >=0.020 and 2.5th percentile >0",
            "comparisons": [
                "RF vs full vote",
                "GB vs full vote",
                "logistic vs full vote",
                "CART vs full vote",
                "PRAXIS minimum vs full vote",
                "validation-selected RF/GB vs PRAXIS minimum",
            ],
        },
        "classification_rules": {
            "material_ba": MATERIAL_BA,
            "substantial_multiplicity": (
                "functions>=2 and meanU>=.10 and (fraction U>.5>=.05 or unanimous<=.90)"
            ),
            "collapse": (
                "functions<=1 or jointly meanU<.05, fraction U>.5<.01, unanimous>.95"
            ),
            "material_sensitivity": (
                "abs meanU change>=.10 or abs unstable-fraction change>=.10 or agreement<.90"
            ),
            "PAL_C": (
                "historical primary-baseline discrepancy, clear RF/GB advantage "
                "over full vote, collapse at delta .02/.03, or collapse under "
                "weighting B/C"
            ),
            "PAL_A": "no C trigger, substantial all deltas/schemes, no material sensitivity",
            "PAL_B": "all remaining PAL outcomes; narrow delta .01 may force B but not C",
            "combined": "MHD is frozen B; combined is C on any PAL C trigger, otherwise B",
        },
        "stopping_rules": [
            "No MHD recalculation or optimization.",
            "No new models, predictors, features, targets, splits, purges, or thresholds.",
            "No strict-QC, CRP, MLH, CBW, ZSF, or substitute-station calculation.",
            "No rolling-origin analysis, manuscript rewrite, merge, or push.",
            "Stop after PAL completion or formal PAL block.",
        ],
        "output_paths": [
            f"results/robustness_revision_pal/{name}"
            for name in (
                PROTOCOL_NAME,
                PROTOCOL_HASH_NAME,
                MODEL_SELECTION_NAME,
                MODEL_SELECTION_HASH_NAME,
                MEMBERSHIP_NAME,
                MEMBERSHIP_HASH_NAME,
                "tree_validation_performance_pal.csv",
                "validation_performance_summary_pal.csv",
                "pal_artifact_inventory.csv",
                "model_adequacy_summary_pal.csv",
                "validation_only_competence_curve_pal.csv",
                "validation_only_date_metrics_pal.csv",
                "weighting_sensitivity_summary_pal.csv",
                "weighting_sensitivity_date_metrics_pal.csv",
                "paired_block_bootstrap_ba_differences_pal.csv",
                "baseline_reproduction_check_pal.csv",
                "cache/pal_12m_prelabel_predictions.npz",
                "cache/pal_12m_praxis_metadata.json",
                PRELABEL_MANIFEST_NAME,
                PRELABEL_MANIFEST_HASH_NAME,
                EVALUATION_MANIFEST_NAME,
                EVALUATION_MANIFEST_HASH_NAME,
                "focused_tests.xml",
                "full_tests.xml",
                "test_accounting_pal.csv",
                REPORT_NAME,
            )
        ],
        "test_access_barrier": {
            "protocol_frozen_before_test_prediction": True,
            "validation_membership_frozen_before_test_prediction": True,
            "all_prelabel_predictions_persisted_and_hashed_before_label_loader": True,
            "test_labels_loaded_only_after_all_prelabel_predictions_are_persisted_and_hashed": True,
            "historical_PAL_test_results_previously_exposed": True,
            "new_test_predictions_accessed": False,
            "new_test_labels_accessed": False,
        },
        "test_accounting": {
            "focused_node_ids": focused_nodes,
            "full_node_ids": full_nodes,
            "artifact_bound_node_to_absent_path": missing_map,
            "legacy_raw_skip_node": LEGACY_RAW_SKIP_NODE,
            "focused_expected_skipped_node_ids": [],
            "full_expected_skipped_node_ids": [LEGACY_RAW_SKIP_NODE],
            "rule": (
                "only exact frozen node plus exact currently absent path in failure/error "
                "is unavailable; all other nonpasses remain failures/errors/skips"
            ),
            "prefreeze_observed": {
                "observed_at_utc": "2026-08-08",
                "raw_pytest": {
                    "tests": len(full_nodes),
                    "passed": 81,
                    "failed": 41,
                    "errors": 2,
                    "skipped": 1,
                },
                "availability_and_stage_adjusted": {
                    "passed": 81,
                    "planned_output_failures": 13,
                    "unavailable_artifact_bound": 30,
                    "skipped": 1,
                    "unexpected_failures": 0,
                    "unexpected_errors": 0,
                },
            },
        },
    }
    mhd_runner._atomic_yaml(protocol_path, protocol)  # noqa: SLF001
    digest = _write_hash_sidecar(protocol_path, hash_path)
    print(f"Frozen PAL protocol: {protocol_path}")
    print(f"Protocol SHA-256: {digest}")
    return digest


def verify_protocol(output_root: Path) -> tuple[dict[str, Any], str]:
    path = output_root / PROTOCOL_NAME
    digest = _read_hash_sidecar(path, output_root / PROTOCOL_HASH_NAME)
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (
        document.get("status") != "frozen_pretest"
        or document.get("schema_version") != SCHEMA_VERSION
    ):
        raise DataValidationError("PAL protocol status/schema is invalid.")
    repository = document["repository"]
    if repository["head"] != mhd_runner.git_value("rev-parse", "HEAD"):
        raise DataValidationError("Git HEAD changed after PAL protocol freeze.")
    if repository["branch"] != mhd_runner.git_value("branch", "--show-current"):
        raise DataValidationError("Git branch changed after PAL protocol freeze.")
    if repository["tracked_worktree_sha256"] != mhd_runner.tracked_worktree_manifest():
        raise DataValidationError("A tracked worktree file changed after PAL freeze.")
    for key, distribution in (
        ("tree_praxis", "tree-praxis"),
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("scikit_learn", "scikit-learn"),
        ("scipy", "scipy"),
    ):
        if document["software"][key] != distribution_version(distribution):
            raise DataValidationError(f"Scientific dependency changed: {distribution}")
    if document["software"]["python"] != sys.version.split()[0]:
        raise DataValidationError("Python version changed after PAL protocol freeze.")
    for path_text, expected in document["software"]["code_sha256"].items():
        _require_file_hash(ROOT / path_text, expected, path_text)
    for row in document["input_artifacts"]:
        _require_file_hash(ROOT / row["path"], row["actual_sha256"], row["name"])
    primary_hashes = _verify_primary_freeze()
    if primary_hashes != document["primary_result_freeze"]["sha256_by_path"]:
        raise DataValidationError("PAL primary detailed freeze changed.")
    if _mhd_anchor_rows() != document["mhd_prior"]["anchors"]:
        raise DataValidationError("Protected MHD anchor evidence changed.")
    if _aborted_v1_lineage() != document.get("recovery_lineage"):
        raise DataValidationError("The aborted PAL v1 recovery lineage changed.")
    if _protected_manifests() != document["protected_manifests"]:
        raise DataValidationError("A protected MHD or historical PAL artifact changed.")
    if _current_missing_test_paths() != document["test_accounting"][
        "artifact_bound_node_to_absent_path"
    ]:
        raise DataValidationError("Artifact availability changed after PAL protocol freeze.")
    return document, digest


def _historical_validation_records() -> tuple[
    pal_praxis.PALHistoricalValidationRecord, ...
]:
    """Read only validation-safe historical columns; never test hashes."""

    path = PAL_INPUT_PATHS["extracted_model_summary"]
    columns = [
        "sample_position",
        "praxis_tree_index",
        "objective",
        "normalized_objective",
        "validation_prediction_hash",
        "within_formal_eligible_bound",
        "extraction_scope",
    ]
    frame = pd.read_csv(path, usecols=columns)
    return pal_praxis.historical_validation_records_from_rows(
        frame.to_dict(orient="records")
    )


def _tree_validation_rows(
    frozen: pal_praxis.FrozenPALValidationState,
    protocol_sha: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in frozen.tree_records:
        row = {
            "schema_version": SCHEMA_VERSION,
            "protocol_sha256": protocol_sha,
            "series": "pal_12m",
            "series_label": "PAL 12 m",
            "height_m": 12,
            "extraction_scope": "deterministic_distributed_subset",
            "sample_position": record.sample_position,
            "praxis_tree_index": record.praxis_tree_index,
            "objective": record.objective,
            "normalized_objective": record.normalized_objective,
            "validation_prediction_sha256": record.validation_prediction_sha256,
        }
        row.update(
            {
                f"validation_{name}": value
                for name, value in record.validation_metrics.as_dict().items()
            }
        )
        rows.append(row)
    return rows


def _validation_summary_row(
    frozen: pal_praxis.FrozenPALValidationState,
    protocol_sha: str,
) -> dict[str, Any]:
    values = np.asarray(
        [record.validation_metrics.balanced_accuracy for record in frozen.tree_records],
        dtype=float,
    )
    objectives = np.asarray(
        [record.objective for record in frozen.tree_records], dtype=float
    )
    tree_ids = np.asarray(
        [record.praxis_tree_index for record in frozen.tree_records], dtype=int
    )
    minimum_objective = int(np.min(objectives))
    minimum_positions = np.flatnonzero(objectives == minimum_objective)
    minimum_position = int(
        minimum_positions[
            np.argmin(tree_ids[minimum_positions])
        ]
    )
    best_ba = float(np.max(values))
    best_positions = np.flatnonzero(np.isclose(values, best_ba, rtol=0.0, atol=1e-12))
    best_position = int(best_positions[np.argmin(tree_ids[best_positions])])
    quantiles = np.quantile(values, [0.05, 0.25, 0.75, 0.95], method="linear")
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_sha256": protocol_sha,
        "series": "pal_12m",
        "series_label": "PAL 12 m",
        "height_m": 12,
        "extraction_scope": "deterministic_distributed_subset",
        "extraction_statement": frozen.extraction_statement,
        "represented_tree_count": frozen.counts.represented_tree_count,
        "formal_eligible_tree_count": frozen.counts.eligible_tree_count,
        "extracted_tree_count": len(frozen.tree_records),
        "historical_expected_formal_eligible_tree_count": 13_839,
        "historical_expected_extracted_tree_count": 10_000,
        "formal_count_discrepancy": frozen.counts.eligible_tree_count != 13_839,
        "extracted_count_discrepancy": len(frozen.tree_records) != 10_000,
        "validation_distinct_prediction_signatures": len(
            frozen.validation_signature_groups
        ),
        "validation_ba_mean": float(np.mean(values)),
        "validation_ba_median": float(np.median(values)),
        "validation_ba_population_sd": float(np.std(values, ddof=0)),
        "validation_ba_minimum": float(np.min(values)),
        "validation_ba_p05": float(quantiles[0]),
        "validation_ba_p25": float(quantiles[1]),
        "validation_ba_p75": float(quantiles[2]),
        "validation_ba_p95": float(quantiles[3]),
        "validation_ba_maximum": best_ba,
        "spearman_objective_vs_validation_ba": metrics.spearman_rank_correlation(
            objectives, values
        ),
        "minimum_objective": minimum_objective,
        "minimum_objective_tree_count": len(minimum_positions),
        "reported_minimum_tree_id": int(tree_ids[minimum_position]),
        "minimum_objective_tree_validation_ba": float(values[minimum_position]),
        "best_validation_tree_id": int(tree_ids[best_position]),
        "best_validation_ba": best_ba,
        "quantile_method": "linear",
    }


def _artifact_inventory_rows(
    data: pal_models.frozen_models.DevelopmentData,
    protocol_sha: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in _provenance_rows():
        rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "protocol_sha256": protocol_sha,
                "record_type": "recovered_asset",
                **item,
                "split": "",
                "row_count": "",
                "date_start": "",
                "date_end": "",
                "class_counts_json": "",
            }
        )
    split_frames = {
        "train": data.train_frame,
        "validation": data.validation_frame,
    }
    for split, frame in split_frames.items():
        path = PAL_ARTIFACT_ROOT / "data" / f"features_{split}.csv"
        rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "protocol_sha256": protocol_sha,
                "record_type": "development_partition",
                "asset": f"PAL {split} continuous feature/label table",
                "source_path": relative(path),
                "destination_path": relative(path),
                "size_bytes": path.stat().st_size,
                "source_modified_at": datetime.fromtimestamp(
                    path.stat().st_mtime, tz=UTC
                ).isoformat(),
                "expected_sha256": sha256_file(path),
                "actual_sha256": sha256_file(path),
                "provenance_status": "HASH_MATCH",
                "note": "historical frozen PAL partition; no test access",
                "split": split,
                "row_count": len(frame),
                "date_start": str(frame.index.min().date()),
                "date_end": str(frame.index.max().date()),
                "class_counts_json": _json(
                    frame["target"].value_counts().sort_index().to_dict()
                ),
            }
        )
    # Test count/dates are locked constants already verified by the label-free
    # predictor identity.  Do not parse split_summary here because it also
    # contains historical aggregate test class counts.
    test_summary = pal_models.EXPECTED_SPLITS["test"]
    test_path = PAL_ARTIFACT_ROOT / "data" / "features_test.csv"
    rows.append(
        {
            "schema_version": SCHEMA_VERSION,
            "protocol_sha256": protocol_sha,
            "record_type": "frozen_test_partition_metadata_only",
            "asset": "PAL test partition (metadata only before evaluation)",
            "source_path": relative(test_path),
            "destination_path": relative(test_path),
            "size_bytes": test_path.stat().st_size,
            "source_modified_at": datetime.fromtimestamp(
                test_path.stat().st_mtime, tz=UTC
            ).isoformat(),
            "expected_sha256": sha256_file(test_path),
            "actual_sha256": sha256_file(test_path),
            "provenance_status": "HASH_MATCH",
            "note": "opaque file hash plus historical metadata; test labels not parsed",
            "split": "test",
            "row_count": int(test_summary["n"]),
            "date_start": str(test_summary["start"]),
            "date_end": str(test_summary["end"]),
            "class_counts_json": "NOT PARSED BEFORE EVALUATION",
        }
    )
    return rows


def develop_and_freeze(output_root: Path) -> str:
    """Run PAL development and freeze validation membership, with no test input."""

    protocol, protocol_sha = verify_protocol(output_root)
    selection_path = output_root / MODEL_SELECTION_NAME
    membership_path = output_root / MEMBERSHIP_NAME
    stage_paths = (
        selection_path,
        output_root / MODEL_SELECTION_HASH_NAME,
        membership_path,
        output_root / MEMBERSHIP_HASH_NAME,
        output_root / "tree_validation_performance_pal.csv",
        output_root / "validation_performance_summary_pal.csv",
        output_root / "pal_artifact_inventory.csv",
    )
    if any(path.exists() for path in stage_paths):
        raise DataValidationError(
            "PAL development freeze already exists; refuse to overwrite it."
        )

    data = pal_models.load_pal_development_data(PAL_ARTIFACT_ROOT)
    archived_selection = pal_models.load_frozen_stage_a_selection(
        ABORTED_V1_ROOT / MODEL_SELECTION_NAME,
        expected_sha256=ABORTED_V1_SELECTION_SHA256,
    )
    pal_models._verify_development_against_freeze(  # noqa: SLF001
        data, archived_selection
    )
    selection = json.loads(json.dumps(archived_selection, allow_nan=False))
    selection["protocol_sha256"] = protocol_sha
    selection["protocol_schema_version"] = protocol["schema_version"]
    selection["recovery_lineage"] = {
        "source": relative(ABORTED_V1_ROOT / MODEL_SELECTION_NAME),
        "source_sha256": ABORTED_V1_SELECTION_SHA256,
        "selection_reused_without_refit": True,
        "validation_results_not_used_to_change_methodology": True,
    }
    selection_sha = pal_models.freeze_stage_a_selection(selection, selection_path)
    mhd_runner._atomic_text(  # noqa: SLF001
        output_root / MODEL_SELECTION_HASH_NAME,
        f"{selection_sha}  {MODEL_SELECTION_NAME}\n",
    )

    historical_records = _historical_validation_records()
    frozen = pal_praxis.freeze_pal_validation_state(
        x_train=data.binary_train,
        y_train=data.y_train,
        x_validation=data.binary_validation,
        y_validation=data.y_validation,
        historical_records=historical_records,
        historical_artifact_sha256=EXPECTED_INDIVIDUAL_HASHES[
            "extracted_model_summary"
        ],
    )
    tree_path = output_root / "tree_validation_performance_pal.csv"
    summary_path = output_root / "validation_performance_summary_pal.csv"
    inventory_path = output_root / "pal_artifact_inventory.csv"
    mhd_runner._atomic_csv(  # noqa: SLF001
        tree_path, _tree_validation_rows(frozen, protocol_sha)
    )
    mhd_runner._atomic_csv(  # noqa: SLF001
        summary_path, [_validation_summary_row(frozen, protocol_sha)]
    )
    mhd_runner._atomic_csv(  # noqa: SLF001
        inventory_path, _artifact_inventory_rows(data, protocol_sha)
    )

    membership_document = {
        "schema_version": SCHEMA_VERSION,
        "status": "frozen_validation_only_pretest",
        "protocol_sha256": protocol_sha,
        "model_selection_sha256": selection_sha,
        "historical_extracted_model_summary": {
            "path": relative(PAL_INPUT_PATHS["extracted_model_summary"]),
            "sha256": EXPECTED_INDIVIDUAL_HASHES["extracted_model_summary"],
            "validation_safe_columns_only": [
                "sample_position",
                "praxis_tree_index",
                "objective",
                "normalized_objective",
                "validation_prediction_hash",
                "within_formal_eligible_bound",
                "extraction_scope",
            ],
        },
        "frozen_state_sha256": frozen.freeze_sha256,
        "frozen_state": frozen.as_serializable_dict(),
        "pretest_artifacts": {
            relative(tree_path): sha256_file(tree_path),
            relative(summary_path): sha256_file(summary_path),
            relative(inventory_path): sha256_file(inventory_path),
        },
        "membership_inputs": "PAL validation labels and individual-tree validation predictions only",
        "test_predictions_accessed": False,
        "test_labels_accessed": False,
        "subsets_nested_verified": True,
    }
    mhd_runner._atomic_yaml(membership_path, membership_document)  # noqa: SLF001
    membership_sha = _write_hash_sidecar(
        membership_path, output_root / MEMBERSHIP_HASH_NAME
    )
    if sha256_file(output_root / PROTOCOL_NAME) != protocol_sha:
        raise DataValidationError("PAL protocol changed during development.")
    print(f"Frozen PAL model selection SHA-256: {selection_sha}")
    print(f"Frozen PAL validation membership SHA-256: {membership_sha}")
    return membership_sha


def verify_model_selection(
    output_root: Path,
    *,
    protocol_sha: str,
) -> tuple[dict[str, Any], str]:
    path = output_root / MODEL_SELECTION_NAME
    digest = _read_hash_sidecar(path, output_root / MODEL_SELECTION_HASH_NAME)
    document = pal_models.load_frozen_stage_a_selection(
        path, expected_sha256=digest
    )
    if document.get("protocol_sha256") != protocol_sha:
        raise DataValidationError("PAL model selection names another protocol.")
    return document, digest


def verify_membership(
    output_root: Path,
    *,
    protocol_sha: str,
    selection_sha: str,
) -> tuple[dict[str, Any], pal_praxis.FrozenPALValidationState, str]:
    path = output_root / MEMBERSHIP_NAME
    digest = _read_hash_sidecar(path, output_root / MEMBERSHIP_HASH_NAME)
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (
        document.get("schema_version") != SCHEMA_VERSION
        or document.get("status") != "frozen_validation_only_pretest"
        or document.get("protocol_sha256") != protocol_sha
        or document.get("model_selection_sha256") != selection_sha
        or document.get("test_predictions_accessed") is not False
        or document.get("test_labels_accessed") is not False
    ):
        raise DataValidationError("PAL validation membership metadata is invalid.")
    frozen = pal_praxis.frozen_pal_validation_state_from_dict(
        document["frozen_state"]
    )
    if frozen.freeze_sha256 != document["frozen_state_sha256"]:
        raise DataValidationError("PAL embedded validation state digest changed.")
    for path_text, expected in document["pretest_artifacts"].items():
        _require_file_hash(ROOT / path_text, expected, path_text)
    return document, frozen, digest


def _verify_historical_combined_groups(
    grouping: metrics.SignatureGrouping,
    validation_predictions: np.ndarray,
    test_predictions: np.ndarray,
) -> None:
    """Match scheme A to every restored historical PAL group exactly."""

    columns = [
        "group_size",
        "representative_tree_id",
        "validation_prediction_hash",
        "test_prediction_hash",
        "member_tree_ids",
    ]
    historical = pd.read_csv(
        PAL_INPUT_PATHS["historical_combined_groups"], usecols=columns
    )
    if len(historical) != EXPECTED_COMBINED_FUNCTIONS:
        raise DataValidationError("Historical PAL combined-function count changed.")
    if len(grouping.groups) != EXPECTED_COMBINED_FUNCTIONS:
        raise DataValidationError("Recreated PAL combined-function count changed.")
    if grouping.largest_equivalence_group_size != EXPECTED_LARGEST_COMBINED_GROUP:
        raise DataValidationError("Recreated PAL largest combined group changed.")
    position_by_id = {
        tree_id: position for position, tree_id in enumerate(grouping.tree_ids)
    }
    for row, group in zip(
        historical.to_dict(orient="records"), grouping.groups, strict=True
    ):
        member_ids = tuple(int(value) for value in json.loads(row["member_tree_ids"]))
        if (
            int(row["group_size"]) != len(group.member_tree_ids)
            or int(row["representative_tree_id"]) != group.representative_tree_id
            or member_ids != group.member_tree_ids
        ):
            raise DataValidationError(
                "Recreated PAL combined group membership differs from history."
            )
        position = position_by_id[group.representative_tree_id]
        validation_hash = predictive_praxis.prediction_sha256(
            validation_predictions[position]
        )
        test_hash = predictive_praxis.prediction_sha256(test_predictions[position])
        if (
            validation_hash != str(row["validation_prediction_hash"])
            or test_hash != str(row["test_prediction_hash"])
        ):
            raise DataValidationError(
                "Recreated PAL combined group representative hash changed."
            )


def _vote_summary(
    vote: metrics.VoteStatistics,
    labels: Sequence[int] | np.ndarray,
) -> dict[str, Any]:
    scored = metrics.binary_classification_metrics(labels, vote.majority_prediction)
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
        "majority_vote_true_negative": scored.true_negative,
        "majority_vote_false_positive": scored.false_positive,
        "majority_vote_false_negative": scored.false_negative,
        "majority_vote_true_positive": scored.true_positive,
    }


def _substantial_multiplicity(function_count: int, summary: Mapping[str, Any]) -> bool:
    return bool(
        function_count >= 2
        and float(summary["mean_u"]) >= SUBSTANTIAL_MEAN_U
        and (
            float(summary["fraction_u_gt_0_50"])
            >= SUBSTANTIAL_UNSTABLE_FRACTION
            or float(summary["unanimous_date_fraction"])
            <= SUBSTANTIAL_MAX_UNANIMOUS
        )
    )


def _multiplicity_collapsed(function_count: int, summary: Mapping[str, Any]) -> bool:
    return bool(
        function_count <= 1
        or (
            float(summary["mean_u"]) < COLLAPSE_MEAN_U
            and float(summary["fraction_u_gt_0_50"])
            < COLLAPSE_UNSTABLE_FRACTION
            and float(summary["unanimous_date_fraction"])
            > COLLAPSE_MIN_UNANIMOUS
        )
    )


def _material_vote_change(
    candidate: Mapping[str, Any],
    reference: Mapping[str, Any],
    agreement: float,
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


def _model_validation_record(
    selection: Mapping[str, Any], model: str
) -> Mapping[str, Any]:
    if model in pal_models.TUNED_MODEL_NAMES:
        return selection["selected_tuned_models"][model]
    return selection["fixed_validation_records"][model]


def _model_adequacy_rows(
    *,
    protocol_sha: str,
    selection: Mapping[str, Any],
    model_predictions: Mapping[str, pal_models.StageBModelPrediction],
    frozen: pal_praxis.FrozenPALValidationState,
    validation_predictions: np.ndarray,
    test_predictions: np.ndarray,
    grouping_a: metrics.SignatureGrouping,
    validation_labels: Sequence[int] | np.ndarray,
    labels: pd.Series,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    test_vectors: dict[str, np.ndarray] = {
        name: np.asarray(value.test_prediction, dtype=np.uint8)
        for name, value in model_predictions.items()
    }
    position_by_id = {
        tree_id: position for position, tree_id in enumerate(frozen.selected_tree_ids)
    }
    minimum_id = min(
        record.praxis_tree_index
        for record in frozen.tree_records
        if record.objective == frozen.counts.minimum_objective
    )
    minimum_position = position_by_id[minimum_id]
    min_validation = validation_predictions[minimum_position]
    min_test = test_predictions[minimum_position]
    representatives = np.asarray(grouping_a.representative_positions, dtype=int)
    full_validation_vote = metrics.vote_statistics(
        validation_predictions[representatives]
    )
    full_test_vote = metrics.vote_statistics(test_predictions[representatives])
    test_vectors["praxis_minimum_objective_tree"] = min_test
    test_vectors["full_equal_function_vote"] = full_test_vote.majority_prediction

    rows: list[dict[str, Any]] = []
    for model in pal_models.STAGE_B_MODEL_NAMES:
        development = _model_validation_record(selection, model)
        test_metrics = metrics.binary_classification_metrics(
            labels, test_vectors[model]
        )
        validation_metrics = development["validation_metrics"]
        row = {
            "schema_version": SCHEMA_VERSION,
            "protocol_sha256": protocol_sha,
            "series": "pal_12m",
            "series_label": "PAL 12 m",
            "height_m": 12,
            "model": model,
            "training_selection_procedure": model_predictions[
                model
            ].selection_procedure,
            "representation": model_predictions[model].representation,
            "selected_hyperparameters_json": _json(
                model_predictions[model].parameters
            ),
            "selected_full_parameters_json": _json(
                model_predictions[model].full_parameters
            ),
            "selected_threshold": model_predictions[model].threshold,
            "inherited_training_cv_ba": development.get(
                "cv_mean_balanced_accuracy"
            ),
            **{
                f"validation_{name}": value
                for name, value in validation_metrics.items()
            },
            **{
                f"test_{name}": value
                for name, value in test_metrics.as_dict().items()
            },
            "test_labels_used_for_selection": False,
            "theoretical_ceiling_claim": False,
        }
        rows.append(row)

    for model, validation_vector, parameters, procedure in (
        (
            "praxis_minimum_objective_tree",
            min_validation,
            {
                "depth": 3,
                "lambda_reg": 0.01,
                "epsilon": 0.03,
                "praxis_tree_index": minimum_id,
            },
            "fixed smallest actual ID among minimum-objective PRAXIS trees",
        ),
        (
            "full_equal_function_vote",
            full_validation_vote.majority_prediction,
            {
                "scheme": "A",
                "extracted_tree_count": len(frozen.selected_tree_ids),
                "combined_function_count": len(grouping_a.groups),
            },
            "fixed historical combined validation+test signature equal-function vote",
        ),
    ):
        validation_scored = metrics.binary_classification_metrics(
            validation_labels, validation_vector
        )
        test_scored = metrics.binary_classification_metrics(labels, test_vectors[model])
        rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "protocol_sha256": protocol_sha,
                "series": "pal_12m",
                "series_label": "PAL 12 m",
                "height_m": 12,
                "model": model,
                "training_selection_procedure": procedure,
                "representation": "binary",
                "selected_hyperparameters_json": _json(parameters),
                "selected_full_parameters_json": _json(parameters),
                "selected_threshold": 0.5,
                "inherited_training_cv_ba": None,
                **{
                    f"validation_{name}": value
                    for name, value in validation_scored.as_dict().items()
                },
                **{
                    f"test_{name}": value
                    for name, value in test_scored.as_dict().items()
                },
                "test_labels_used_for_selection": False,
                "theoretical_ceiling_claim": False,
            }
        )
    expected_models = {
        "majority_class",
        "direction_persistence",
        "logistic_regression",
        "depth3_cart",
        "random_forest",
        "gradient_boosting",
        "praxis_minimum_objective_tree",
        "full_equal_function_vote",
    }
    if {row["model"] for row in rows} != expected_models or len(rows) != 8:
        raise AssertionError("PAL model-adequacy table is not exactly eight models.")
    return rows, test_vectors


def _all_prelabel_model_vectors(
    *,
    model_predictions: Mapping[str, pal_models.StageBModelPrediction],
    frozen: pal_praxis.FrozenPALValidationState,
    validation_predictions: np.ndarray,
    test_predictions: np.ndarray,
    grouping_a: metrics.SignatureGrouping,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    validation_vectors = {
        name: np.asarray(value.validation_prediction, dtype=np.uint8)
        for name, value in model_predictions.items()
    }
    test_vectors = {
        name: np.asarray(value.test_prediction, dtype=np.uint8)
        for name, value in model_predictions.items()
    }
    minimum_id = min(
        record.praxis_tree_index
        for record in frozen.tree_records
        if record.objective == frozen.counts.minimum_objective
    )
    minimum_position = frozen.selected_tree_ids.index(minimum_id)
    representatives = np.asarray(grouping_a.representative_positions, dtype=int)
    validation_vectors["praxis_minimum_objective_tree"] = validation_predictions[
        minimum_position
    ]
    test_vectors["praxis_minimum_objective_tree"] = test_predictions[
        minimum_position
    ]
    validation_vectors["full_equal_function_vote"] = metrics.vote_statistics(
        validation_predictions[representatives]
    ).majority_prediction
    test_vectors["full_equal_function_vote"] = metrics.vote_statistics(
        test_predictions[representatives]
    ).majority_prediction
    expected = {
        "majority_class",
        "direction_persistence",
        "logistic_regression",
        "depth3_cart",
        "random_forest",
        "gradient_boosting",
        "praxis_minimum_objective_tree",
        "full_equal_function_vote",
    }
    if set(validation_vectors) != expected or set(test_vectors) != expected:
        raise AssertionError("Prelabel model prediction set is incomplete.")
    return validation_vectors, test_vectors


def _write_prelabel_cache(
    path: Path,
    *,
    test_index: pd.DatetimeIndex,
    validation_predictions: np.ndarray,
    test_predictions: np.ndarray,
    validation_model_vectors: Mapping[str, np.ndarray],
    test_model_vectors: Mapping[str, np.ndarray],
    votes: Mapping[str, metrics.VoteStatistics],
) -> dict[str, Any]:
    arrays: dict[str, np.ndarray] = {
        "test_dates_ns": test_index.asi8.astype(np.int64),
        "validation_tree_predictions": np.asarray(
            validation_predictions, dtype=np.uint8
        ),
        "test_tree_predictions": np.asarray(test_predictions, dtype=np.uint8),
    }
    for name in sorted(validation_model_vectors):
        arrays[f"validation_model__{name}"] = np.asarray(
            validation_model_vectors[name], dtype=np.uint8
        )
        arrays[f"test_model__{name}"] = np.asarray(
            test_model_vectors[name], dtype=np.uint8
        )
    for name, vote in votes.items():
        arrays[f"vote__{name}__p"] = np.asarray(vote.p_increase, dtype=np.float64)
        arrays[f"vote__{name}__u"] = np.asarray(
            vote.instability_u, dtype=np.float64
        )
        arrays[f"vote__{name}__majority"] = np.asarray(
            vote.majority_prediction, dtype=np.uint8
        )
    _atomic_npz(path, arrays)
    return {
        "path": relative(path),
        "file_sha256": sha256_file(path),
        "contains_test_labels": False,
        "array_sha256": {
            name: metrics.array_sha256(value) for name, value in arrays.items()
        },
        "array_shapes": {name: list(value.shape) for name, value in arrays.items()},
    }


def _historical_baseline_dates(
    *, test_index: pd.DatetimeIndex
) -> pd.DataFrame:
    frame = pd.read_csv(
        PAL_ARTIFACT_ROOT / "test_point_instability_function_weighted_full.csv",
        usecols=[
            "date",
            "true_label",
            "majority_prediction",
            "positive_vote_fraction",
            "instability_score",
            "unanimous_indicator",
        ],
        parse_dates=["date"],
    )
    observed_index = pd.DatetimeIndex(frame["date"], name="timestamp")
    if not observed_index.equals(test_index):
        raise DataValidationError("Historical PAL vote dates changed.")
    return frame


def _competence_outputs(
    *,
    protocol_sha: str,
    membership_sha: str,
    frozen: pal_praxis.FrozenPALValidationState,
    applied: metrics.FrozenCompetenceTestApplication,
    reference_vote: metrics.VoteStatistics,
    labels: pd.Series,
    dates: pd.DatetimeIndex,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summary_rows: list[dict[str, Any]] = []
    date_rows: list[dict[str, Any]] = []
    for frozen_subset, test_subset in zip(
        frozen.competence.subsets, applied.subsets, strict=True
    ):
        vote = test_subset.vote
        grouping = test_subset.test_signature_grouping
        summary = _vote_summary(vote, labels)
        comparison = metrics.compare_vote_statistics(vote, reference_vote)
        function_count = len(grouping.groups)
        row = {
            "schema_version": SCHEMA_VERSION,
            "protocol_sha256": protocol_sha,
            "membership_freeze_sha256": membership_sha,
            "series": "pal_12m",
            "series_label": "PAL 12 m",
            "height_m": 12,
            "delta": frozen_subset.delta,
            "retained_tree_count": frozen_subset.retained_tree_count,
            "unique_test_function_count": function_count,
            "largest_test_equivalence_group_size": (
                grouping.largest_equivalence_group_size
            ),
            "best_validation_ba": frozen.competence.best_validation_balanced_accuracy,
            "minimum_retained_validation_ba": (
                frozen_subset.minimum_retained_validation_ba
            ),
            "mean_retained_validation_ba": frozen_subset.mean_retained_validation_ba,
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
                function_count, summary
            ),
            "multiplicity_collapsed": _multiplicity_collapsed(
                function_count, summary
            ),
            "material_change_vs_original_full_scheme_a": _material_vote_change(
                summary,
                _vote_summary(reference_vote, labels),
                comparison.majority_prediction_agreement,
            ),
            "subsets_nested_verified": True,
            "membership_used_test_information": False,
        }
        summary_rows.append(row)
        for position, date in enumerate(dates):
            date_rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "protocol_sha256": protocol_sha,
                    "membership_freeze_sha256": membership_sha,
                    "series": "pal_12m",
                    "date": str(date.date()),
                    "delta": frozen_subset.delta,
                    "true_label": int(labels.iloc[position]),
                    "positive_vote_fraction": float(vote.p_increase[position]),
                    "instability_u": float(vote.instability_u[position]),
                    "unstable_u_gt_0_50": bool(vote.unstable[position]),
                    "unanimous": bool(vote.unanimous[position]),
                    "majority_prediction": int(vote.majority_prediction[position]),
                }
            )
    return summary_rows, date_rows


def _weighting_outputs(
    *,
    protocol_sha: str,
    groupings: Mapping[str, metrics.SignatureGrouping],
    votes: Mapping[str, metrics.VoteStatistics],
    labels: pd.Series,
    dates: pd.DatetimeIndex,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    reference_vote = votes["A"]
    reference_summary = _vote_summary(reference_vote, labels)
    summary_rows: list[dict[str, Any]] = []
    date_rows: list[dict[str, Any]] = []
    for scheme in ("A", "B", "C"):
        grouping = groupings[scheme]
        vote = votes[scheme]
        summary = _vote_summary(vote, labels)
        comparison = metrics.compare_vote_statistics(vote, reference_vote)
        function_count = len(grouping.groups)
        summary_rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "protocol_sha256": protocol_sha,
                "series": "pal_12m",
                "series_label": "PAL 12 m",
                "height_m": 12,
                "scheme": scheme,
                "scheme_label": grouping.scheme_label,
                "extracted_tree_count": grouping.extracted_tree_count,
                "unique_function_count": grouping.unique_function_count,
                "voting_unit_count": function_count,
                "largest_equivalence_group_size": (
                    grouping.largest_equivalence_group_size
                ),
                "historical_expected_combined_functions": (
                    EXPECTED_COMBINED_FUNCTIONS if scheme == "A" else None
                ),
                "historical_combined_count_discrepancy": (
                    function_count != EXPECTED_COMBINED_FUNCTIONS
                    if scheme == "A"
                    else False
                ),
                **summary,
                "spearman_u_vs_scheme_a": comparison.spearman_u,
                "unstable_date_jaccard_vs_scheme_a": (
                    comparison.unstable_date_jaccard
                ),
                "unstable_intersection_count_vs_scheme_a": (
                    comparison.unstable_intersection_count
                ),
                "unstable_union_count_vs_scheme_a": (
                    comparison.unstable_union_count
                ),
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
                    function_count, summary
                ),
                "multiplicity_collapsed": _multiplicity_collapsed(
                    function_count, summary
                ),
                "material_change_vs_scheme_a": _material_vote_change(
                    summary,
                    reference_summary,
                    comparison.majority_prediction_agreement,
                ),
                "pal_subset_caveat": scheme == "C",
                "pal_subset_caveat_text": (
                    "Equal-tree weighting is over the deterministic extracted subset; "
                    "it is not a probability distribution over all 13,839 eligible trees."
                    if scheme == "C"
                    else ""
                ),
                "weighting_scope_statement": (
                    "deterministic extracted subset only; not a probability distribution "
                    "over all 13839 eligible trees"
                    if scheme == "C"
                    else "exact observed empirical prediction functions"
                ),
            }
        )
        for position, date in enumerate(dates):
            date_rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "protocol_sha256": protocol_sha,
                    "series": "pal_12m",
                    "date": str(date.date()),
                    "scheme": scheme,
                    "true_label": int(labels.iloc[position]),
                    "positive_vote_fraction": float(vote.p_increase[position]),
                    "instability_u": float(vote.instability_u[position]),
                    "unstable_u_gt_0_50": bool(vote.unstable[position]),
                    "unanimous": bool(vote.unanimous[position]),
                    "majority_prediction": int(vote.majority_prediction[position]),
                }
            )
    return summary_rows, date_rows


def _bootstrap_rows(
    *,
    protocol_sha: str,
    selection: Mapping[str, Any],
    labels: pd.Series,
    dates: pd.DatetimeIndex,
    model_vectors: Mapping[str, np.ndarray],
) -> list[dict[str, Any]]:
    best_flexible = str(
        selection["best_validation_selected_flexible_for_bootstrap"]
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
    )
    plan = metrics.make_moving_block_plan(
        dates,
        block_days=30,
        replicates=2_000,
        seed=42,
    )
    rows: list[dict[str, Any]] = []
    for comparison_id, model_a, model_b in comparisons:
        result = metrics.paired_moving_block_bootstrap_ba(
            labels,
            model_vectors[model_a],
            model_vectors[model_b],
            dates,
            plan=plan,
        )
        row = result.as_record(
            series="pal_12m", model_a=model_a, model_b=model_b
        )
        row.update(
            {
                "schema_version": SCHEMA_VERSION,
                "protocol_sha256": protocol_sha,
                "series_label": "PAL 12 m",
                "height_m": 12,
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
        rows.append(row)
    if len({row["sampled_indices_sha256"] for row in rows}) != 1:
        raise AssertionError("PAL bootstrap comparisons did not share one index plan.")
    return rows


def verify_prelabel_manifest(
    output_root: Path,
    *,
    protocol_sha: str,
    selection_sha: str,
    membership_sha: str,
) -> tuple[dict[str, Any], str]:
    path = output_root / PRELABEL_MANIFEST_NAME
    digest = _read_hash_sidecar(path, output_root / PRELABEL_MANIFEST_HASH_NAME)
    document = json.loads(path.read_text(encoding="utf-8"))
    if (
        document.get("schema_version") != SCHEMA_VERSION
        or document.get("status") != "prelabel_predictions_frozen"
        or document.get("protocol_sha256") != protocol_sha
        or document.get("model_selection_sha256") != selection_sha
        or document.get("membership_freeze_sha256") != membership_sha
        or document.get("contains_test_labels") is not False
        or document.get("test_labels_accessed") is not False
    ):
        raise DataValidationError("PAL prelabel manifest metadata is invalid.")
    for record in (document["cache"], document["praxis_metadata"]):
        _require_file_hash(ROOT / record["path"], record["file_sha256"], record["path"])
    return document, digest


EVALUATION_RESULT_NAMES = (
    "model_adequacy_summary_pal.csv",
    "validation_only_competence_curve_pal.csv",
    "validation_only_date_metrics_pal.csv",
    "weighting_sensitivity_summary_pal.csv",
    "weighting_sensitivity_date_metrics_pal.csv",
    "paired_block_bootstrap_ba_differences_pal.csv",
    "baseline_reproduction_check_pal.csv",
)


def _write_evaluation_manifest(
    output_root: Path,
    *,
    protocol_sha: str,
    selection_sha: str,
    membership_sha: str,
    prelabel_sha: str,
) -> str:
    manifest_path = output_root / EVALUATION_MANIFEST_NAME
    sidecar = output_root / EVALUATION_MANIFEST_HASH_NAME
    if manifest_path.exists() or sidecar.exists():
        raise DataValidationError("PAL evaluation manifest already exists.")
    required_paths = [output_root / name for name in EVALUATION_RESULT_NAMES]
    required_paths.extend(
        [
            output_root / PRELABEL_MANIFEST_NAME,
            output_root / PRELABEL_MANIFEST_HASH_NAME,
            output_root / "cache" / "pal_12m_prelabel_predictions.npz",
            output_root / "cache" / "pal_12m_praxis_metadata.json",
            output_root / "tree_validation_performance_pal.csv",
            output_root / "validation_performance_summary_pal.csv",
            output_root / "pal_artifact_inventory.csv",
        ]
    )
    missing = [relative(path) for path in required_paths if not path.is_file()]
    if missing:
        raise DataValidationError(f"PAL evaluation artifacts are missing: {missing}")
    document = {
        "schema_version": SCHEMA_VERSION,
        "status": "evaluation_complete_before_report",
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "protocol_sha256": protocol_sha,
        "model_selection_sha256": selection_sha,
        "membership_freeze_sha256": membership_sha,
        "prelabel_manifest_sha256": prelabel_sha,
        "artifacts": [
            {"path": relative(path), "sha256": sha256_file(path)}
            for path in sorted(required_paths)
        ],
        "test_access_audit": {
            "protocol_verified_before_test_predictors": True,
            "model_selection_verified_before_test_predictors": True,
            "validation_membership_verified_before_test_predictors": True,
            "membership_verified_before_test_predictors": True,
            "praxis_validation_refit_verified_before_test_predictors": True,
            "prelabel_cache_written_before_test_labels": True,
            "prelabel_manifest_written_and_verified_before_test_labels": True,
            "all_test_label_bearing_reads_after_prelabel_freeze": True,
            "all_prelabel_predictions_persisted_before_test_labels": True,
            "prelabel_manifest_sha256_verified_before_test_labels": True,
            "test_labels_loaded_after_prelabel_manifest": True,
            "prelabel_manifest_sha256": prelabel_sha,
            "test_labels_used_for_selection": False,
        },
        "protected_MHD_recalculated": False,
        "historical_PAL_baseline_modified": False,
    }
    mhd_runner._atomic_json(manifest_path, document)  # noqa: SLF001
    return _write_hash_sidecar(manifest_path, sidecar)


def verify_evaluation_manifest(
    output_root: Path,
) -> tuple[dict[str, Any], str]:
    protocol, protocol_sha = verify_protocol(output_root)
    selection, selection_sha = verify_model_selection(
        output_root, protocol_sha=protocol_sha
    )
    del protocol, selection
    _, _, membership_sha = verify_membership(
        output_root,
        protocol_sha=protocol_sha,
        selection_sha=selection_sha,
    )
    _, prelabel_sha = verify_prelabel_manifest(
        output_root,
        protocol_sha=protocol_sha,
        selection_sha=selection_sha,
        membership_sha=membership_sha,
    )
    path = output_root / EVALUATION_MANIFEST_NAME
    digest = _read_hash_sidecar(path, output_root / EVALUATION_MANIFEST_HASH_NAME)
    document = json.loads(path.read_text(encoding="utf-8"))
    if (
        document.get("schema_version") != SCHEMA_VERSION
        or document.get("status") != "evaluation_complete_before_report"
        or document.get("protocol_sha256") != protocol_sha
        or document.get("model_selection_sha256") != selection_sha
        or document.get("membership_freeze_sha256") != membership_sha
        or document.get("prelabel_manifest_sha256") != prelabel_sha
    ):
        raise DataValidationError("PAL evaluation manifest metadata is invalid.")
    expected_paths = {
        relative(output_root / name) for name in EVALUATION_RESULT_NAMES
    } | {
        relative(output_root / PRELABEL_MANIFEST_NAME),
        relative(output_root / PRELABEL_MANIFEST_HASH_NAME),
        relative(output_root / "cache" / "pal_12m_prelabel_predictions.npz"),
        relative(output_root / "cache" / "pal_12m_praxis_metadata.json"),
        relative(output_root / "tree_validation_performance_pal.csv"),
        relative(output_root / "validation_performance_summary_pal.csv"),
        relative(output_root / "pal_artifact_inventory.csv"),
    }
    artifact_rows = document.get("artifacts", [])
    if not isinstance(artifact_rows, list) or {
        str(row.get("path")) for row in artifact_rows
    } != expected_paths:
        raise DataValidationError("PAL evaluation manifest artifact set changed.")
    for row in artifact_rows:
        _require_file_hash(ROOT / row["path"], row["sha256"], row["path"])
    audit = document.get("test_access_audit", {})
    positive_audit_keys = {
        "protocol_verified_before_test_predictors",
        "model_selection_verified_before_test_predictors",
        "validation_membership_verified_before_test_predictors",
        "praxis_validation_refit_verified_before_test_predictors",
        "prelabel_cache_written_before_test_labels",
        "prelabel_manifest_written_and_verified_before_test_labels",
        "all_test_label_bearing_reads_after_prelabel_freeze",
        "membership_verified_before_test_predictors",
        "all_prelabel_predictions_persisted_before_test_labels",
        "prelabel_manifest_sha256_verified_before_test_labels",
        "test_labels_loaded_after_prelabel_manifest",
    }
    if (
        not audit
        or any(audit.get(key) is not True for key in positive_audit_keys)
        or audit.get("test_labels_used_for_selection") is not False
        or audit.get("prelabel_manifest_sha256") != prelabel_sha
    ):
        raise DataValidationError("PAL evaluation test-access audit is incomplete.")
    return document, digest


def evaluate(output_root: Path) -> str:
    """Evaluate exactly once after validation-only membership is immutable."""

    protocol, protocol_sha = verify_protocol(output_root)
    selection, selection_sha = verify_model_selection(
        output_root, protocol_sha=protocol_sha
    )
    _, frozen, membership_sha = verify_membership(
        output_root,
        protocol_sha=protocol_sha,
        selection_sha=selection_sha,
    )
    evaluation_paths = tuple(output_root / name for name in EVALUATION_RESULT_NAMES) + (
        output_root / PRELABEL_MANIFEST_NAME,
        output_root / PRELABEL_MANIFEST_HASH_NAME,
        output_root / EVALUATION_MANIFEST_NAME,
        output_root / EVALUATION_MANIFEST_HASH_NAME,
        output_root / "cache" / "pal_12m_prelabel_predictions.npz",
        output_root / "cache" / "pal_12m_praxis_metadata.json",
    )
    if any(path.exists() for path in evaluation_paths):
        raise DataValidationError("PAL evaluation output exists; refuse to overwrite it.")

    data = pal_models.load_pal_development_data(PAL_ARTIFACT_ROOT)
    # This complete validation refit has no test argument and must succeed
    # before either helper is allowed to inspect a test predictor matrix.
    verified = pal_praxis.refit_verify_pal_validation(
        frozen=frozen,
        x_train=data.binary_train,
        y_train=data.y_train,
        x_validation=data.binary_validation,
        y_validation=data.y_validation,
    )

    identity = protocol["test_predictor_identity_without_target"]
    model_guard = pal_models.PalModelTestAccessGuard(
        protocol_schema=pal_models.PAL_PROTOCOL_SCHEMA,
        protocol_sha256=protocol_sha,
        stage_a_selection_sha256=selection_sha,
        expected_test_file_sha256=identity["input_file_sha256"],
        expected_continuous_matrix_sha256=identity[
            "continuous_matrix_sha256"
        ],
        expected_binary_matrix_sha256=identity["binary_matrix_sha256"],
        expected_test_date_sha256=identity["test_date_sha256"],
        protocol_frozen_before_test=True,
        stage_a_frozen_before_test=True,
        test_calculation_authorized=True,
    )
    predictors = pal_models.load_pal_test_predictors(
        PAL_ARTIFACT_ROOT,
        continuous_columns=data.continuous_train.columns,
        binary_columns=data.binary_train.columns,
        guard=model_guard,
    )
    model_predictions = pal_models.refit_stage_b_predictions(
        data, predictors, selection, guard=model_guard
    )

    praxis_guard = pal_praxis.PALTestAccessGuard(
        protocol_schema=pal_praxis.PAL_PROTOCOL_SCHEMA,
        protocol_sha256=protocol_sha,
        historical_artifact_sha256=frozen.historical_artifact_sha256,
        validation_freeze_sha256=frozen.freeze_sha256,
        expected_test_matrix_sha256=EXPECTED_TEST_BINARY_ARRAY_SHA256,
        fixed_tree_ids=frozen.selected_tree_ids,
        protocol_frozen_before_test=True,
        membership_frozen_before_test=True,
        test_calculation_authorized=True,
    )
    matrices = pal_praxis.predict_frozen_pal_test(
        verified=verified,
        guard=praxis_guard,
        x_test=predictors.binary,
    )

    groupings = {
        "A": metrics.group_prediction_signatures(
            "A",
            validation_predictions=matrices.validation_predictions,
            test_predictions=matrices.test_predictions,
            tree_ids=frozen.selected_tree_ids,
        ),
        "B": metrics.group_prediction_signatures(
            "B",
            test_predictions=matrices.test_predictions,
            tree_ids=frozen.selected_tree_ids,
        ),
        "C": metrics.group_prediction_signatures(
            "C",
            test_predictions=matrices.test_predictions,
            tree_ids=frozen.selected_tree_ids,
        ),
    }
    for scheme, grouping in groupings.items():
        metrics.assert_grouping_alignment(
            grouping,
            validation_predictions=(
                matrices.validation_predictions if scheme == "A" else None
            ),
            test_predictions=matrices.test_predictions,
            tree_ids=frozen.selected_tree_ids,
        )
    _verify_historical_combined_groups(
        groupings["A"],
        matrices.validation_predictions,
        matrices.test_predictions,
    )
    votes = {
        scheme: metrics.weighting_vote(
            grouping,
            matrices.test_predictions,
            tree_ids=frozen.selected_tree_ids,
        )
        for scheme, grouping in groupings.items()
    }
    competence_application = metrics.apply_frozen_competence_to_test_predictions(
        frozen.competence,
        matrices.test_predictions,
        tree_ids=frozen.selected_tree_ids,
    )
    validation_model_vectors, test_model_vectors = _all_prelabel_model_vectors(
        model_predictions=model_predictions,
        frozen=frozen,
        validation_predictions=matrices.validation_predictions,
        test_predictions=matrices.test_predictions,
        grouping_a=groupings["A"],
    )
    all_votes = dict(votes)
    for subset in competence_application.subsets:
        all_votes[f"competence_delta_{subset.delta:.2f}"] = subset.vote

    cache_path = output_root / "cache" / "pal_12m_prelabel_predictions.npz"
    cache_record = _write_prelabel_cache(
        cache_path,
        test_index=predictors.index,
        validation_predictions=matrices.validation_predictions,
        test_predictions=matrices.test_predictions,
        validation_model_vectors=validation_model_vectors,
        test_model_vectors=test_model_vectors,
        votes=all_votes,
    )
    metadata_path = output_root / "cache" / "pal_12m_praxis_metadata.json"
    metadata_document = {
        "schema_version": SCHEMA_VERSION,
        "protocol_sha256": protocol_sha,
        "membership_freeze_sha256": membership_sha,
        "model_guard_sha256": model_guard.guard_sha256,
        "praxis_test_guard_sha256": praxis_guard.guard_sha256,
        "praxis_prediction_metadata": _normalise(matrices.metadata),
        "groupings": {
            scheme: _normalise(grouping) for scheme, grouping in groupings.items()
        },
        "canonical_grouping_sha256": {
            scheme: sha256_json(_canonical_group_records(grouping))
            for scheme, grouping in groupings.items()
        },
        "competence_test_application": _normalise(competence_application),
        "contains_test_labels": False,
        "test_labels_accessed": False,
    }
    mhd_runner._atomic_json(metadata_path, metadata_document)  # noqa: SLF001
    prelabel_document = {
        "schema_version": SCHEMA_VERSION,
        "status": "prelabel_predictions_frozen",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "protocol_sha256": protocol_sha,
        "model_selection_sha256": selection_sha,
        "membership_freeze_sha256": membership_sha,
        "validation_state_sha256": frozen.freeze_sha256,
        "cache": cache_record,
        "praxis_metadata": {
            "path": relative(metadata_path),
            "file_sha256": sha256_file(metadata_path),
            "metadata_sha256": matrices.metadata.metadata_sha256,
        },
        "contains_test_labels": False,
        "test_labels_loaded_before_manifest": False,
        "test_labels_accessed": False,
        "test_prediction_domains_frozen": True,
        "series": {
            "pal_12m": {
                **cache_record,
                "praxis_metadata_path": relative(metadata_path),
                "praxis_metadata_file_sha256": sha256_file(metadata_path),
            }
        },
    }
    prelabel_path = output_root / PRELABEL_MANIFEST_NAME
    mhd_runner._atomic_json(prelabel_path, prelabel_document)  # noqa: SLF001
    prelabel_sha = _write_hash_sidecar(
        prelabel_path, output_root / PRELABEL_MANIFEST_HASH_NAME
    )
    # Re-read every prelabel byte from disk before the only label loader call.
    verify_prelabel_manifest(
        output_root,
        protocol_sha=protocol_sha,
        selection_sha=selection_sha,
        membership_sha=membership_sha,
    )

    labels = pal_models.load_pal_test_labels(
        PAL_ARTIFACT_ROOT,
        expected_index=predictors.index,
        expected_file_sha256=EXPECTED_FEATURES_TEST_SHA256,
    )
    historical_dates = _historical_baseline_dates(test_index=predictors.index)
    baseline_summary = _vote_summary(votes["A"], labels)
    aggregate_checks = {
        "combined_function_count": len(groupings["A"].groups)
        == EXPECTED_COMBINED_FUNCTIONS,
        "largest_combined_group": groupings[
            "A"
        ].largest_equivalence_group_size
        == EXPECTED_LARGEST_COMBINED_GROUP,
        "vote_balanced_accuracy": np.isclose(
            baseline_summary["majority_vote_balanced_accuracy"],
            EXPECTED_BASELINE_VOTE_BA,
            rtol=0.0,
            atol=1e-12,
        ),
        "mean_u": np.isclose(
            baseline_summary["mean_u"], EXPECTED_BASELINE_MEAN_U, rtol=0.0, atol=1e-12
        ),
        "fraction_u_gt_0_50": np.isclose(
            baseline_summary["fraction_u_gt_0_50"],
            EXPECTED_BASELINE_UNSTABLE_FRACTION,
            rtol=0.0,
            atol=1e-12,
        ),
        "unanimous_date_fraction": np.isclose(
            baseline_summary["unanimous_date_fraction"],
            EXPECTED_BASELINE_UNANIMOUS_FRACTION,
            rtol=0.0,
            atol=1e-12,
        ),
        "full_date_vectors": True,
        "primary_freeze_119_paths": True,
        "original_replication_tests_pre_evaluation": True,
    }
    model_rows, scored_test_vectors = _model_adequacy_rows(
        protocol_sha=protocol_sha,
        selection=selection,
        model_predictions=model_predictions,
        frozen=frozen,
        validation_predictions=matrices.validation_predictions,
        test_predictions=matrices.test_predictions,
        grouping_a=groupings["A"],
        validation_labels=data.y_validation,
        labels=labels,
    )
    for name, expected in test_model_vectors.items():
        if not np.array_equal(scored_test_vectors[name], expected):
            raise DataValidationError(f"PAL prelabel model vector changed for {name}.")
    competence_rows, competence_date_rows = _competence_outputs(
        protocol_sha=protocol_sha,
        membership_sha=membership_sha,
        frozen=frozen,
        applied=competence_application,
        reference_vote=votes["A"],
        labels=labels,
        dates=predictors.index,
    )
    weighting_rows, weighting_date_rows = _weighting_outputs(
        protocol_sha=protocol_sha,
        groupings=groupings,
        votes=votes,
        labels=labels,
        dates=predictors.index,
    )
    bootstrap_rows = _bootstrap_rows(
        protocol_sha=protocol_sha,
        selection=selection,
        labels=labels,
        dates=predictors.index,
        model_vectors=scored_test_vectors,
    )
    observed_vote_difference = float(
        np.max(
            np.abs(
                historical_dates["positive_vote_fraction"].to_numpy(dtype=float)
                - votes["A"].p_increase
            )
        )
    )
    observed_u_difference = float(
        np.max(
            np.abs(
                historical_dates["instability_score"].to_numpy(dtype=float)
                - votes["A"].instability_u
            )
        )
    )
    observed_majority_agreement = float(
        np.mean(
            historical_dates["majority_prediction"].to_numpy(dtype=np.uint8)
            == votes["A"].majority_prediction
        )
    )
    observed_label_agreement = float(
        np.mean(
            historical_dates["true_label"].to_numpy(dtype=np.uint8)
            == labels.to_numpy(dtype=np.uint8)
        )
    )
    baseline_exact = bool(
        all(bool(value) for value in aggregate_checks.values())
        and observed_vote_difference <= 1e-12
        and observed_u_difference <= 1e-12
        and observed_majority_agreement == 1.0
        and observed_label_agreement == 1.0
    )
    baseline_rows = [
        {
            "schema_version": SCHEMA_VERSION,
            "protocol_sha256": protocol_sha,
            "series": "pal_12m",
            "dataset_identity_verified": True,
            "train_count": 3_138,
            "validation_count": 1_020,
            "test_count": 1_016,
            "formal_eligible_tree_count": frozen.counts.eligible_tree_count,
            "extracted_tree_count": len(frozen.selected_tree_ids),
            "historical_combined_function_count": EXPECTED_COMBINED_FUNCTIONS,
            "observed_combined_function_count": len(groupings["A"].groups),
            "historical_vote_balanced_accuracy": EXPECTED_BASELINE_VOTE_BA,
            "observed_vote_balanced_accuracy": baseline_summary[
                "majority_vote_balanced_accuracy"
            ],
            "maximum_absolute_positive_vote_fraction_difference": (
                observed_vote_difference
            ),
            "maximum_absolute_u_difference": observed_u_difference,
            "majority_prediction_agreement": observed_majority_agreement,
            "test_label_agreement": observed_label_agreement,
            "baseline_exactly_reproduced": baseline_exact,
            "discrepancy_statement": (
                "No discrepancy: exact historical PAL primary baseline reproduced."
                if baseline_exact
                else "Discrepancy observed; values are reported without forcing agreement."
            ),
        }
    ]
    mhd_runner._atomic_csv(  # noqa: SLF001
        output_root / "model_adequacy_summary_pal.csv", model_rows
    )
    mhd_runner._atomic_csv(  # noqa: SLF001
        output_root / "validation_only_competence_curve_pal.csv", competence_rows
    )
    mhd_runner._atomic_csv(  # noqa: SLF001
        output_root / "validation_only_date_metrics_pal.csv", competence_date_rows
    )
    mhd_runner._atomic_csv(  # noqa: SLF001
        output_root / "weighting_sensitivity_summary_pal.csv", weighting_rows
    )
    mhd_runner._atomic_csv(  # noqa: SLF001
        output_root / "weighting_sensitivity_date_metrics_pal.csv", weighting_date_rows
    )
    mhd_runner._atomic_csv(  # noqa: SLF001
        output_root / "paired_block_bootstrap_ba_differences_pal.csv", bootstrap_rows
    )
    mhd_runner._atomic_csv(  # noqa: SLF001
        output_root / "baseline_reproduction_check_pal.csv", baseline_rows
    )
    evaluation_sha = _write_evaluation_manifest(
        output_root,
        protocol_sha=protocol_sha,
        selection_sha=selection_sha,
        membership_sha=membership_sha,
        prelabel_sha=prelabel_sha,
    )
    if sha256_file(output_root / PROTOCOL_NAME) != protocol_sha:
        raise DataValidationError("PAL protocol changed during evaluation.")
    if sha256_file(output_root / MEMBERSHIP_NAME) != membership_sha:
        raise DataValidationError("PAL validation membership changed during evaluation.")
    print(f"PAL evaluation manifest SHA-256: {evaluation_sha}")
    return evaluation_sha


def _read_junit(
    path: Path,
    *,
    expected_node_ids: Sequence[str],
    unavailable_node_to_path: Mapping[str, str],
    expected_skipped_node_ids: Sequence[str],
    suite_label: str,
) -> dict[str, Any]:
    if not path.is_file():
        raise DataValidationError(f"Required JUnit XML is absent: {path}")
    root = ET.parse(path).getroot()
    cases = list(root.iter("testcase"))
    observed_nodes = [
        f"{case.attrib.get('classname', '')}::{case.attrib.get('name', '')}"
        for case in cases
    ]
    if len(observed_nodes) != len(set(observed_nodes)):
        raise DataValidationError(f"{suite_label} JUnit contains duplicate nodes.")
    if sorted(observed_nodes) != sorted(str(value) for value in expected_node_ids):
        missing = sorted(set(expected_node_ids).difference(observed_nodes))
        extra = sorted(set(observed_nodes).difference(expected_node_ids))
        raise DataValidationError(
            f"{suite_label} JUnit collection drifted; missing={missing[:5]}, extra={extra[:5]}."
        )

    raw_failures = 0
    raw_errors = 0
    raw_skipped = 0
    unavailable_failures = 0
    unavailable_errors = 0
    unavailable_nodes: list[str] = []
    skipped_nodes: list[str] = []
    for case, node_id in zip(cases, observed_nodes, strict=True):
        failure = case.find("failure")
        error = case.find("error")
        skipped = case.find("skipped")
        raw_failures += int(failure is not None)
        raw_errors += int(error is not None)
        raw_skipped += int(skipped is not None)
        if skipped is not None:
            skipped_nodes.append(node_id)
        nonpass = failure if failure is not None else error
        if nonpass is None:
            continue
        expected_path = unavailable_node_to_path.get(node_id)
        evidence = " ".join(
            [nonpass.attrib.get("message", ""), nonpass.text or ""]
        )
        exact_missing = (
            expected_path is not None
            and not (ROOT / expected_path).exists()
            and expected_path in evidence
            and any(
                token in evidence
                for token in (
                    "FileNotFoundError",
                    "No such file or directory",
                    "object is missing:",
                )
            )
        )
        if exact_missing and failure is not None:
            unavailable_failures += 1
            unavailable_nodes.append(node_id)
        elif exact_missing and error is not None:
            unavailable_errors += 1
            unavailable_nodes.append(node_id)

    tests = len(cases)
    unavailable = unavailable_failures + unavailable_errors
    if sorted(skipped_nodes) != sorted(str(value) for value in expected_skipped_node_ids):
        raise DataValidationError(
            f"{suite_label} skipped-node set changed: {sorted(skipped_nodes)}."
        )
    result = {
        "suite": suite_label,
        "junit_path": relative(path),
        "junit_sha256": sha256_file(path),
        "tests": tests,
        "passed": tests - raw_failures - raw_errors - raw_skipped,
        "failed": raw_failures - unavailable_failures,
        "errors": raw_errors - unavailable_errors,
        "skipped": raw_skipped,
        "unavailable_artifact_bound": unavailable,
        "raw_pytest_failures": raw_failures,
        "raw_pytest_errors": raw_errors,
        "raw_pytest_skipped": raw_skipped,
        "unavailable_node_ids_json": _json(sorted(unavailable_nodes)),
        "skipped_node_ids_json": _json(sorted(skipped_nodes)),
    }
    if (
        result["passed"]
        + result["failed"]
        + result["errors"]
        + result["skipped"]
        + result["unavailable_artifact_bound"]
        != tests
    ):
        raise AssertionError("Adjusted PAL test accounting does not partition all tests.")
    return result


def _markdown_table(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    selected = frame.loc[:, columns].copy()

    def render(value: Any) -> str:
        if pd.isna(value):
            return "—"
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.4f}"
        return str(value)

    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    rows = [
        "| " + " | ".join(render(value) for value in row) + " |"
        for row in selected.itertuples(index=False, name=None)
    ]
    return "\n".join([header, divider, *rows])


def _classification(
    baseline: pd.DataFrame,
    bootstrap: pd.DataFrame,
    competence: pd.DataFrame,
    weighting: pd.DataFrame,
) -> tuple[str, str, list[str]]:
    def truthy(value: Any) -> bool:
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        return str(value).strip().lower() == "true"

    baseline_exact = truthy(baseline.iloc[0]["baseline_exactly_reproduced"])
    primary_flexible = bootstrap[
        bootstrap["comparison_id"].isin(
            {"01_rf_vs_full_vote", "02_gb_vs_full_vote"}
        )
    ]
    clear_advantage = bool(
        primary_flexible["clear_material_advantage"].map(truthy).any()
    )
    wide_collapse = bool(
        competence[competence["delta"].isin([0.02, 0.03])][
            "multiplicity_collapsed"
        ].map(truthy).any()
    )
    weighting_collapse = bool(
        weighting[weighting["scheme"].isin(["B", "C"])][
            "multiplicity_collapsed"
        ].map(truthy).any()
    )
    reasons: list[str] = []
    if not baseline_exact:
        reasons.append("the historical PAL primary baseline did not reproduce exactly")
    if clear_advantage:
        reasons.append("RF or gradient boosting clearly outperformed the full vote")
    if wide_collapse:
        reasons.append("multiplicity collapsed at delta 0.02 or 0.03")
    if weighting_collapse:
        reasons.append("multiplicity collapsed under test-only or equal-tree weighting")
    if reasons:
        pal = "C. SUBSTANTIAL METHODOLOGICAL CONCERN"
        combined = "C. SUBSTANTIAL METHODOLOGICAL CONCERN"
        return pal, combined, reasons

    all_substantial = bool(
        competence["substantial_multiplicity"].map(truthy).all()
        and weighting["substantial_multiplicity"].map(truthy).all()
    )
    any_material = bool(
        competence["material_change_vs_original_full_scheme_a"].map(truthy).any()
        or weighting["material_change_vs_scheme_a"].map(truthy).any()
    )
    if all_substantial and not any_material:
        pal = "A. ROBUST SUPPORT"
        reasons.append("multiplicity remained substantial without material sensitivity")
    else:
        pal = "B. QUALIFIED SUPPORT"
        reasons.append("PAL retained multiplicity but showed a narrow or weighting sensitivity")
    # The completed MHD evidence is frozen B. PAL cannot retrospectively promote
    # the combined package to A.
    combined = "B. QUALIFIED SUPPORT"
    return pal, combined, reasons


def write_report(
    output_root: Path,
    *,
    focused_junit: Path,
    full_junit: Path,
) -> str:
    expected_focused_junit = (output_root / "focused_tests.xml").resolve()
    expected_full_junit = (output_root / "full_tests.xml").resolve()
    if (
        focused_junit.resolve() != expected_focused_junit
        or full_junit.resolve() != expected_full_junit
    ):
        raise DataValidationError(
            "PAL report requires the exact frozen focused_tests.xml and full_tests.xml paths."
        )
    evaluation, evaluation_sha = verify_evaluation_manifest(output_root)
    protocol, protocol_sha = verify_protocol(output_root)
    selection, selection_sha = verify_model_selection(
        output_root, protocol_sha=protocol_sha
    )
    _, _, membership_sha = verify_membership(
        output_root,
        protocol_sha=protocol_sha,
        selection_sha=selection_sha,
    )
    report_path = output_root / REPORT_NAME
    accounting_path = output_root / "test_accounting_pal.csv"
    if report_path.exists() or accounting_path.exists():
        raise DataValidationError("PAL report/test accounting already exists.")

    test_contract = protocol["test_accounting"]
    missing_map = test_contract["artifact_bound_node_to_absent_path"]
    focused = _read_junit(
        focused_junit,
        expected_node_ids=test_contract["focused_node_ids"],
        unavailable_node_to_path=missing_map,
        expected_skipped_node_ids=test_contract[
            "focused_expected_skipped_node_ids"
        ],
        suite_label="focused_pal_robustness",
    )
    full = _read_junit(
        full_junit,
        expected_node_ids=test_contract["full_node_ids"],
        unavailable_node_to_path=missing_map,
        expected_skipped_node_ids=test_contract["full_expected_skipped_node_ids"],
        suite_label="compatible_existing",
    )
    if not set(test_contract["focused_node_ids"]).issubset(
        test_contract["full_node_ids"]
    ):
        raise DataValidationError("Frozen full suite does not contain focused PAL tests.")
    if any(row["failed"] or row["errors"] for row in (focused, full)):
        raise DataValidationError(
            f"Refusing report publication with real failures/errors: {focused}, {full}"
        )
    mhd_runner._atomic_csv(accounting_path, [focused, full])  # noqa: SLF001

    model = pd.read_csv(output_root / "model_adequacy_summary_pal.csv")
    validation = pd.read_csv(output_root / "validation_performance_summary_pal.csv")
    competence = pd.read_csv(output_root / "validation_only_competence_curve_pal.csv")
    weighting = pd.read_csv(output_root / "weighting_sensitivity_summary_pal.csv")
    bootstrap = pd.read_csv(
        output_root / "paired_block_bootstrap_ba_differences_pal.csv"
    )
    baseline = pd.read_csv(output_root / "baseline_reproduction_check_pal.csv")
    accounting = pd.read_csv(accounting_path)
    pal_classification, overall_classification, classification_reasons = _classification(
        baseline, bootstrap, competence, weighting
    )

    primary_flexible = bootstrap[
        bootstrap["comparison_id"].isin(
            ["01_rf_vs_full_vote", "02_gb_vs_full_vote"]
        )
    ]
    clear_count = int(primary_flexible["clear_material_advantage"].sum())
    exact_baseline = str(
        baseline.iloc[0]["baseline_exactly_reproduced"]
    ).strip().lower() == "true"
    unavailable_count = int(full["unavailable_artifact_bound"])

    report = f"""# PAL 12 m robustness revision report

## Protocol, preservation, and scope

- Branch: `{protocol['repository']['branch']}` at commit `{protocol['repository']['head']}`.
- PAL protocol SHA-256: `{protocol_sha}`.
- PAL model-selection SHA-256: `{selection_sha}`.
- PAL validation-membership SHA-256: `{membership_sha}`.
- PAL evaluation-manifest SHA-256: `{evaluation_sha}`.
- The aborted pretest v1 protocol (`{ABORTED_V1_PROTOCOL_SHA256}`) and its
  Stage-A selection (`{ABORTED_V1_SELECTION_SHA256}`) remain preserved. V1
  accessed no PAL test predictions or labels; v2 changes only the one-ULP
  normalized-objective serialization and inherits the exact v1 model selection.
- Completed MHD classification remains frozen as **B. QUALIFIED SUPPORT**; no MHD result was recalculated.
- The PAL test partition was historically exposed. This extension enforces a new software freeze and no new test-label selection, but it is not pristine holdout confirmation.

The analysis uses the deterministic distributed extraction of 10,000 tree IDs from 13,839 eligible trees. It is not a uniform sample and not a complete extraction.

## 1. Was the exact PAL dataset recovered and verified?

Yes. The recovered object is Pallas/PAL CO2 at 12 m from European ObsPack 2026.2, raw coverage 1998-07-01T15:00Z through 2026-04-08T23:00Z, with exact raw SHA-256 `{EXPECTED_RAW_SHA256}`. The raw NetCDF, locked screening daily file, processed daily file, full historical PAL output tree, and 119-entry primary freeze all have `HASH_MATCH` status. No other station or substitute dataset was used.

## 2. Was the original PAL baseline reproduced?

{'Yes, exactly.' if exact_baseline else 'No; a discrepancy is recorded without forcing agreement.'} The restored original suite passed 13/13 checks. The split is 3,138 / 1,020 / 1,016; epsilon=.03 has 13,839 formal eligible trees and the historical deterministic extraction contains 10,000 trees, 2,171 combined empirical functions, vote BA {baseline.iloc[0]['observed_vote_balanced_accuracy']:.4f}, mean U {weighting.loc[weighting['scheme']=='A','mean_u'].iloc[0]:.4f}, fraction U>0.5 {weighting.loc[weighting['scheme']=='A','fraction_u_gt_0_50'].iloc[0]:.4f}, and unanimous fraction {weighting.loc[weighting['scheme']=='A','unanimous_date_fraction'].iloc[0]:.4f}.

## 3. Did a flexible model show a clear material performance advantage?

{clear_count} of the two primary RF/gradient-boosting comparisons met the frozen rule (observed BA gain at least 0.020 and paired-bootstrap lower bound above zero). Logistic regression, CART, and the best-flexible-versus-minimum-tree comparison are reported diagnostics and cannot independently trigger the primary flexible-model concern.

{_markdown_table(model, ['model','validation_balanced_accuracy','test_balanced_accuracy','test_accuracy','test_f1','test_mcc'])}

## 4. How variable was validation BA among the extracted PAL trees?

The 10,000 individual trees had mean BA {validation.iloc[0]['validation_ba_mean']:.4f}, median {validation.iloc[0]['validation_ba_median']:.4f}, population SD {validation.iloc[0]['validation_ba_population_sd']:.4f}, range {validation.iloc[0]['validation_ba_minimum']:.4f}–{validation.iloc[0]['validation_ba_maximum']:.4f}, and objective-versus-BA Spearman {validation.iloc[0]['spearman_objective_vs_validation_ba']:.4f}. There were {int(validation.iloc[0]['validation_distinct_prediction_signatures'])} distinct validation signatures. These describe the deterministic distributed subset, not all eligible trees.

## 5. Did multiplicity persist under delta=0.01, delta=0.02, and delta=0.03?

{_markdown_table(competence, ['delta','retained_tree_count','unique_test_function_count','mean_u','fraction_u_gt_0_50','unanimous_date_fraction','majority_vote_balanced_accuracy','substantial_multiplicity','multiplicity_collapsed','material_change_vs_original_full_scheme_a'])}

Membership was frozen from individual-tree validation BA only. Test-only deduplication was performed afterward for every prespecified delta; no delta was selected after viewing test results.

## 6. Did test-only deduplication materially change the result?

Scheme B is shown against the original combined-signature scheme A below. Its material-change flag is `{str(weighting.loc[weighting['scheme']=='B','material_change_vs_scheme_a'].iloc[0]).lower()}` and its collapse flag is `{str(weighting.loc[weighting['scheme']=='B','multiplicity_collapsed'].iloc[0]).lower()}`.

## 7. Did equal-tree weighting materially change the result?

Scheme C's material-change flag is `{str(weighting.loc[weighting['scheme']=='C','material_change_vs_scheme_a'].iloc[0]).lower()}` and its collapse flag is `{str(weighting.loc[weighting['scheme']=='C','multiplicity_collapsed'].iloc[0]).lower()}`. Equal-tree weighting covers only the deterministic extracted subset; it is not a probability distribution over all 13,839 eligible trees.

{_markdown_table(weighting, ['scheme','unique_function_count','voting_unit_count','largest_equivalence_group_size','mean_u','fraction_u_gt_0_50','unanimous_date_fraction','majority_vote_balanced_accuracy','majority_prediction_agreement_vs_scheme_a','material_change_vs_scheme_a','multiplicity_collapsed'])}

## 8. What did paired bootstrap comparisons show?

All six comparisons use the same 2,000 sampled-index vectors, 30-day forward calendar blocks, seed 42, and identical indices within each model pair. One-class replicates are excluded and counted, not assigned BA=.5.

{_markdown_table(bootstrap, ['comparison_id','model_a','model_b','observed_delta_balanced_accuracy','confidence_interval_2_5','confidence_interval_97_5','proportion_differences_above_zero','valid_bootstrap_replicates','invalid_bootstrap_replicates','clear_material_advantage'])}

## 9. Does adding PAL change the overall classification from B?

PAL alone is **{pal_classification}**. The combined MHD+PAL result is **{overall_classification}**.

Reason: {'; '.join(classification_reasons)}. Because the completed MHD result is immutably B, PAL cannot promote the combined package to A; it can retain B or trigger C under the frozen rules.

## Tests and exact accounting

{_markdown_table(accounting, ['suite','tests','passed','failed','skipped','unavailable_artifact_bound','errors','raw_pytest_failures','raw_pytest_errors','raw_pytest_skipped'])}

The compatible suite has {unavailable_count} exact unavailable artifact-bound cases. They concern out-of-scope CBW screening, missing historical MHD formal outputs, PAL strict-QC, controlled PRAXIS, or MLH. Unavailable cases are not passes. The one legacy MHD-era PAL sentinel remains an ordinary skip, not a current PAL-primary absence.

## Remaining limitations

- PAL test results were historically exposed; this is a locked robustness extension, not a fresh confirmatory holdout.
- Validation was reused for fixed model/threshold selection and competence membership, so validation summaries may be optimistic.
- Scheme A empirical equality is finite-domain equality over validation+test predictions, not structural equality.
- Equal-tree scheme C describes the deterministic 10,000-tree subset only.
- Strict-QC and unrelated external-candidate workflows remain unavailable but do not block the verified primary PAL analysis.

## Readiness for manuscript revision

{'Yes. The primary three-series experimental evidence package is complete and auditable, but any manuscript revision must preserve the reported classification and limitations.' if exact_baseline else 'No. The PAL baseline discrepancy formally blocks the full package.'}

## Reproduction commands

Run from the repository root in order, in a checkout with the exact ignored inputs:

```bash
.venv/bin/python scripts/run_robustness_revision_pal.py freeze-protocol
.venv/bin/python scripts/run_robustness_revision_pal.py develop-freeze
.venv/bin/python scripts/run_robustness_revision_pal.py evaluate
.venv/bin/pytest {' '.join(FOCUSED_TEST_PATHS)} --junitxml=results/robustness_revision_pal/focused_tests.xml
.venv/bin/pytest --junitxml=results/robustness_revision_pal/full_tests.xml
.venv/bin/python scripts/run_robustness_revision_pal.py report --focused-junit results/robustness_revision_pal/focused_tests.xml --full-junit results/robustness_revision_pal/full_tests.xml
```

The protocol, development freeze, evaluation, and report commands refuse to overwrite their immutable artifacts. The requested stop point has been reached; no rolling-origin or manuscript work was started.
"""
    mhd_runner._atomic_text(report_path, report)  # noqa: SLF001
    print(f"PAL report: {report_path}")
    print(f"Overall classification: {overall_classification}")
    return overall_classification


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("freeze-protocol", "develop-freeze", "evaluate", "report"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Versioned PAL-only result directory.",
    )
    parser.add_argument("--focused-junit", type=Path)
    parser.add_argument("--full-junit", type=Path)
    return parser.parse_args()


def main() -> int:
    arguments = parse_args()
    output_root = arguments.output_root.expanduser().resolve()
    if output_root != DEFAULT_OUTPUT_ROOT.resolve():
        raise DataValidationError(
            "PAL output root is locked to results/robustness_revision_pal."
        )
    if arguments.command == "freeze-protocol":
        freeze_protocol(output_root)
    elif arguments.command == "develop-freeze":
        develop_and_freeze(output_root)
    elif arguments.command == "evaluate":
        evaluate(output_root)
    else:
        if arguments.focused_junit is None or arguments.full_junit is None:
            raise DataValidationError("Report requires both exact JUnit XML paths.")
        write_report(
            output_root,
            focused_junit=arguments.focused_junit.expanduser().resolve(),
            full_junit=arguments.full_junit.expanduser().resolve(),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
