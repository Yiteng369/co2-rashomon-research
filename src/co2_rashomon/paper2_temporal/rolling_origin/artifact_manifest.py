"""Build the final checksum inventory for the MHD rolling-origin pilot."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[4]
PREFIXES = (
    "src/co2_rashomon/paper2_temporal/rolling_origin",
    "configs/paper2_temporal/rolling_origin",
    "tests/paper2_temporal/rolling_origin",
    "outputs/paper2_temporal/rolling_origin_mhd24",
    "results/paper2_temporal/rolling_origin_mhd24",
    "work/paper2_temporal/rolling_origin_mhd24",
    "logs/paper2_temporal/rolling_origin_mhd24",
    "manifests/paper2_temporal/rolling_origin_mhd24",
)
MANIFEST_PATH = (
    ROOT / "manifests/paper2_temporal/rolling_origin_mhd24/artifact_manifest.json"
)
FINAL_AUDIT_PATH = (
    ROOT / "outputs/paper2_temporal/rolling_origin_mhd24/preservation_audit.json"
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def _aggregate(records: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for item in records:
        digest.update(str(item["path"]).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(item["bytes"]).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(item["sha256"]).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def build() -> dict[str, Any]:
    manifest_relative = MANIFEST_PATH.relative_to(ROOT).as_posix()
    final_audit_relative = FINAL_AUDIT_PATH.relative_to(ROOT).as_posix()
    excluded = {manifest_relative, final_audit_relative}
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for prefix in PREFIXES:
        base = ROOT / prefix
        if not base.exists():
            continue
        for path in sorted(item for item in base.rglob("*") if item.is_file()):
            relative = path.relative_to(ROOT).as_posix()
            if relative in excluded or relative in seen:
                continue
            seen.add(relative)
            records.append(
                {
                    "path": relative,
                    "namespace": prefix,
                    "bytes": path.stat().st_size,
                    "sha256": _sha256_file(path),
                    "classification": "newly_created_rolling_origin_artifact",
                }
            )
    records.sort(key=lambda item: str(item["path"]))
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository": {
            "root": str(ROOT),
            "branch": _git("branch", "--show-current"),
            "head": _git("rev-parse", "HEAD"),
        },
        "scope": list(PREFIXES),
        "artifacts": records,
        "intentional_hash_omissions": [
            {
                "path": manifest_relative,
                "reason": "A manifest cannot embed a stable checksum for itself.",
            },
            {
                "path": final_audit_relative,
                "reason": (
                    "The final preservation audit is written after this manifest "
                    "as the last filesystem mutation."
                ),
            },
        ],
        "summary": {
            "checksummed_artifact_count": len(records),
            "checksummed_total_bytes": sum(int(item["bytes"]) for item in records),
            "aggregate_sha256": _aggregate(records),
            "intentional_hash_omission_count": 2,
        },
    }


def main() -> None:
    resolved = MANIFEST_PATH.resolve()
    allowed = (ROOT / PREFIXES[-1]).resolve()
    if resolved != allowed and allowed not in resolved.parents:
        raise RuntimeError(
            f"Refusing write outside rolling-origin manifest namespace: {resolved}"
        )
    payload = build()
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload["summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
