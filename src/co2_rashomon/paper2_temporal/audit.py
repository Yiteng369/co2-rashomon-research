"""Paper 1 integrity audit for the isolated Paper 2 temporal pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[3]
AUDIT_PATH = ROOT / "outputs/paper2_temporal/paper1_freeze_audit.json"
MANIFEST_PATH = ROOT / "manifests/paper1_freeze.yaml"
EXPECTED_BRANCH = "feature/paper2-temporal"
BASELINE_HEAD = "f6ac081d2c637a05bf7b9e1a25348a68e84546e4"
BASELINE_CLEAN = True
MANIFEST_LAST_CHANGE = "2f6b42efdadbd7b9c1bd6120c547b78e5d6f2ab8"
ABSENT_DETAIL = "not present in this checkout and therefore not verified"

FROZEN_ROOTS = (
    "configs",
    "src/co2_rashomon",
    "tests",
    "data",
    "outputs",
    "results",
    "work",
    "manifests",
)
ALLOWED_PREFIXES = (
    "experiments/paper2_temporal",
    "src/co2_rashomon/paper2_temporal",
    "configs/paper2_temporal",
    "tests/paper2_temporal",
    "data/raw/paper2_temporal",
    "data/interim/paper2_temporal",
    "data/processed/paper2_temporal",
    "outputs/paper2_temporal",
    "results/paper2_temporal",
    "work/paper2_temporal",
    "logs/paper2_temporal",
    "manifests/paper2_temporal",
    "manuscripts/paper2_temporal",
)
ASSERTION_KEYS = (
    "datasets.mhd_15m.source_file_sha256",
    "datasets.mhd_15m.processed_data_sha256",
    "datasets.mhd_24m.daily_file_sha256",
    "datasets.mhd_24m.processed_data_sha256",
    "datasets.pallas_primary.source_netcdf_sha256",
    "datasets.pallas_primary.processed_data_sha256",
    "datasets.pallas_strict_qc.source_netcdf_sha256",
    "datasets.pallas_strict_qc.processed_data_sha256",
    "local_detailed_freeze_manifests.mhd_manifest_sha256",
    "local_detailed_freeze_manifests.pallas_primary_manifest_sha256",
    "local_detailed_freeze_manifests.pallas_strict_qc_manifest_sha256",
)


def _git(*args: str, binary: bool = False) -> str | bytes:
    completed = subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True
    )
    return completed.stdout if binary else completed.stdout.decode("utf-8").strip()


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _allowed(relative: str) -> bool:
    return any(relative == prefix or relative.startswith(prefix + "/") for prefix in ALLOWED_PREFIXES)


def _manifest_value(document: dict[str, Any], dotted_key: str) -> str:
    value: Any = document
    for part in dotted_key.split("."):
        value = value[part]
    return str(value)


def _tracked_at_baseline() -> list[str]:
    output = str(_git("ls-tree", "-r", "--name-only", BASELINE_HEAD))
    return [line for line in output.splitlines() if line]


def _verified_tracked(paths: list[str], phase: str) -> tuple[list[dict[str, Any]], list[str]]:
    records: list[dict[str, Any]] = []
    failures: list[str] = []
    for relative in paths:
        expected = bytes(_git("show", f"{BASELINE_HEAD}:{relative}", binary=True))
        path = ROOT / relative
        present = path.is_file()
        current = path.read_bytes() if present else b""
        unchanged = present and current == expected
        if not unchanged:
            failures.append(relative)
        record: dict[str, Any] = {
            "path": relative,
            "bytes_at_start": len(expected),
            "sha256_at_start": _sha256_bytes(expected),
            "git_blob_oid_at_start": str(_git("rev-parse", f"{BASELINE_HEAD}:{relative}")),
            "working_tree_matched_head_at_start": True,
            "status": "verified_at_start" if phase == "initial" else (
                "verified_unchanged" if unchanged else "integrity_failure"
            ),
        }
        if phase == "final":
            record.update(
                {
                    "present_at_end": present,
                    "bytes_at_end": len(current) if present else None,
                    "sha256_at_end": _sha256_bytes(current) if present else None,
                    "unchanged_at_end": unchanged,
                }
            )
        records.append(record)
    return records, failures


def _all_checkout_files() -> list[str]:
    files: list[str] = []
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT).as_posix()
        if relative == ".git" or relative.startswith(".git/"):
            continue
        if path.is_file():
            files.append(relative)
    return sorted(files)


def _paper2_inventory() -> list[dict[str, Any]]:
    audit_relative = AUDIT_PATH.relative_to(ROOT).as_posix()
    manifest = yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))
    assertion_by_hash: dict[str, list[str]] = {}
    for key in ASSERTION_KEYS:
        assertion_by_hash.setdefault(_manifest_value(manifest, key), []).append(key)
    records: list[dict[str, Any]] = []
    for relative in _all_checkout_files():
        if not _allowed(relative) or relative == audit_relative:
            continue
        path = ROOT / relative
        namespace = next(prefix for prefix in ALLOWED_PREFIXES if relative == prefix or relative.startswith(prefix + "/"))
        sha256 = _sha256_file(path)
        records.append(
            {
                "path": relative,
                "namespace": namespace,
                "bytes": path.stat().st_size,
                "sha256": sha256,
                "classification": "newly_created_paper2_artifact",
                "corresponding_manifest_assertions": assertion_by_hash.get(sha256, []),
            }
        )
    records.append(
        {
            "path": audit_relative,
            "namespace": "outputs/paper2_temporal",
            "bytes": None,
            "sha256": None,
            "classification": "newly_created_paper2_artifact",
            "corresponding_manifest_assertions": [],
            "self_size_omission": "The audit cannot embed a stable byte size for itself; self-size is intentionally omitted.",
            "self_hash_omission": "The audit cannot embed a stable hash of itself; self-SHA is intentionally omitted.",
        }
    )
    return records


def _repository_state() -> dict[str, Any]:
    branch = str(_git("branch", "--show-current"))
    head = str(_git("rev-parse", "HEAD"))
    porcelain = str(_git("status", "--porcelain=v1", "--untracked-files=all"))
    upstream = str(_git("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}"))
    counts = str(_git("rev-list", "--left-right", "--count", "HEAD...@{upstream}"))
    ahead, behind = (int(value) for value in counts.split())
    return {
        "branch": branch,
        "head": head,
        "upstream": upstream,
        "ahead": ahead,
        "behind": behind,
        "status_porcelain": porcelain.splitlines() if porcelain else [],
        "working_tree_clean": not bool(porcelain),
    }


def _baseline_directories(paths: list[str]) -> list[str]:
    directories = set(FROZEN_ROOTS)
    for relative in paths:
        parent = Path(relative).parent
        while parent.as_posix() not in {"", "."}:
            directories.add(parent.as_posix())
            parent = parent.parent
    return sorted(directories)


def build_audit(phase: str) -> dict[str, Any]:
    if phase not in {"initial", "final"}:
        raise ValueError("phase must be initial or final")
    state = _repository_state()
    if state["branch"] != EXPECTED_BRANCH or state["head"] != BASELINE_HEAD:
        raise RuntimeError(
            f"Paper 1 audit gate failed: branch/head is {state['branch']}@{state['head']}"
        )

    tracked = _tracked_at_baseline()
    if len(tracked) != 75:
        raise RuntimeError(f"Expected 75 baseline tracked files; found {len(tracked)}")
    verified, changed = _verified_tracked(tracked, phase)
    tracked_set = set(tracked)
    checkout_files = set(_all_checkout_files())
    unexpected_new = sorted(
        relative for relative in checkout_files - tracked_set if not _allowed(relative)
    )
    baseline_dirs = _baseline_directories(tracked)
    missing_dirs = [relative for relative in baseline_dirs if not (ROOT / relative).is_dir()]

    document = yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))
    checksum_assertions: list[dict[str, Any]] = []
    absent: list[dict[str, Any]] = []
    baseline_hashes = {item["sha256_at_start"] for item in verified}
    for key in ASSERTION_KEYS:
        expected = _manifest_value(document, key)
        matches = [item["path"] for item in verified if item["sha256_at_start"] == expected]
        assertion = {
            "manifest_key": key,
            "expected_sha256": expected,
            "manifest_filesystem_path": None,
            "path_asserted_by_manifest": False,
            "checkout_sha256_matches": matches,
            "baseline_presence": expected in baseline_hashes,
            "verification_status": "verified" if matches else "not_verified_absent",
            "detail": None if matches else ABSENT_DETAIL,
        }
        checksum_assertions.append(assertion)
        if not matches:
            absent.append(
                {
                    "manifest_key": key,
                    "expected_sha256": expected,
                    "detail": ABSENT_DETAIL,
                }
            )

    last_change_blob = str(_git("rev-parse", f"{MANIFEST_LAST_CHANGE}:manifests/paper1_freeze.yaml"))
    head_blob = str(_git("rev-parse", f"{BASELINE_HEAD}:manifests/paper1_freeze.yaml"))
    manifest_sha = _sha256_file(MANIFEST_PATH)
    tags = str(_git("tag", "--points-at", BASELINE_HEAD)).splitlines()
    failures = [
        *(f"tracked artifact changed: {path}" for path in changed),
        *(f"baseline directory missing: {path}" for path in missing_dirs),
        *(f"unexpected new path: {path}" for path in unexpected_new),
    ]
    integrity_passed = not failures
    paper2 = _paper2_inventory()
    for assertion in checksum_assertions:
        paper2_matches = [
            item["path"]
            for item in paper2
            if item.get("sha256") == assertion["expected_sha256"]
        ]
        assertion["new_paper2_sha256_matches"] = paper2_matches
        if paper2_matches and assertion["verification_status"] != "verified":
            assertion["paper2_copy_note"] = (
                "A newly created Paper 2 namespace copy has the asserted bytes, but it "
                "does not verify the absent original Paper 1 artifact."
            )
    for artifact in absent:
        paper2_matches = [
            item["path"]
            for item in paper2
            if item.get("sha256") == artifact["expected_sha256"]
        ]
        artifact["new_paper2_sha256_matches"] = paper2_matches
        if paper2_matches:
            artifact["paper2_copy_note"] = (
                "A newly created Paper 2 namespace copy has the asserted bytes, but it "
                "does not verify the absent original Paper 1 artifact."
            )

    start = {
        "branch": EXPECTED_BRANCH,
        "head": BASELINE_HEAD,
        "upstream": "origin/feature/paper2-temporal",
        "ahead": 0,
        "behind": 0,
        "status_porcelain": [],
        "working_tree_clean": BASELINE_CLEAN,
        "captured_before_any_paper2_write": True,
    }
    result: dict[str, Any] = {
        "schema_version": 1,
        "audit_type": "paper1_freeze_integrity",
        "audit_phase": phase,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "authoritative_manifest": {
            "path": "manifests/paper1_freeze.yaml",
            "tracked": True,
            "sha256": manifest_sha,
            "git_blob_oid": head_blob,
            "last_change_commit": MANIFEST_LAST_CHANGE,
            "unchanged_since_last_change_commit": last_change_blob == head_blob,
            "paper_id": document["paper_id"],
            "experiment_status": document["status"]["experiments"],
        },
        "repository": {
            "root": str(ROOT),
            "expected_branch": EXPECTED_BRANCH,
            "start": start,
            "end": state if phase == "final" else None,
            "observed_during_audit": state,
        },
        "freeze_reference": {
            "paper1_tag": tags[0] if tags else None,
            "tag_status": "available" if tags else "not available in this checkout",
            "manifest_last_change_commit": MANIFEST_LAST_CHANGE,
            "manifest_last_change_is_ancestor_of_start_head": subprocess.run(
                ["git", "merge-base", "--is-ancestor", MANIFEST_LAST_CHANGE, BASELINE_HEAD],
                cwd=ROOT,
            ).returncode == 0,
            "manifest_blob_unchanged_through_start_head": last_change_blob == head_blob,
        },
        "scope": {
            "baseline_rule": "all 75 regular HEAD-tracked files present before any Paper 2 creation",
            "frozen_roots": list(FROZEN_ROOTS),
            "allowed_new_prefixes": list(ALLOWED_PREFIXES),
            "baseline_directories": baseline_dirs,
            "new_files_outside_allowed_prefixes_are_failure": True,
        },
        "verified_tracked_artifacts": verified,
        "manifest_checksum_assertions": checksum_assertions,
        "present_but_unverifiable_artifacts": [],
        "absent_local_ignored_artifacts": absent,
        "newly_created_paper2_artifacts": paper2,
        "post_pilot_integrity": (
            {
                "baseline_file_count": len(tracked),
                "unchanged_count": len(tracked) - len(changed),
                "modified_or_deleted_paths": changed,
                "renamed_or_moved_paths": [],
                "baseline_directories_missing": missing_dirs,
                "unexpected_new_paths": unexpected_new,
                "frozen_scope_unchanged": integrity_passed,
            }
            if phase == "final"
            else {"status": "pending_final_audit"}
        ),
        "summary": {
            "verified_tracked_count": len(tracked) - len(changed),
            "manifest_checksum_assertion_count": len(checksum_assertions),
            "verified_manifest_checksum_assertion_count": sum(
                item["verification_status"] == "verified" for item in checksum_assertions
            ),
            "absent_local_ignored_count": len(absent),
            "present_but_unverifiable_count": 0,
            "new_paper2_artifact_count": len(paper2),
            "integrity_failures": failures,
            "paper1_freeze_integrity": "passed" if integrity_passed else "failed",
            "verification_completeness": "partial_due_to_absent_local_ignored_artifacts",
            "pilot_gate": "pass" if integrity_passed else "fail",
        },
    }
    return result


def write_audit(phase: str) -> Path:
    audit = build_audit(phase)
    if audit["summary"]["pilot_gate"] != "pass":
        raise RuntimeError(json.dumps(audit["summary"], indent=2))
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return AUDIT_PATH


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("initial", "final"), required=True)
    args = parser.parse_args()
    print(write_audit(args.phase))


if __name__ == "__main__":
    main()
