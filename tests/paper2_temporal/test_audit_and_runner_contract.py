from __future__ import annotations

import copy
from pathlib import Path

import pandas as pd
import pytest
import yaml

from co2_rashomon.errors import DataValidationError
from co2_rashomon.paper2_temporal import audit
from co2_rashomon.paper2_temporal import pilot
from co2_rashomon.praxis_adapter import describe_extraction_scope


def test_freeze_audit_verifies_every_baseline_file_and_classifies_absence() -> None:
    report = audit.build_audit("initial")

    verified = report["verified_tracked_artifacts"]
    assert len(verified) == 75
    assert report["summary"]["verified_tracked_count"] == len(verified)
    assert all(item["status"] == "verified_at_start" for item in verified)
    assert all(len(item["sha256_at_start"]) == 64 for item in verified)
    assert report["summary"]["paper1_freeze_integrity"] == "passed"
    assert report["summary"]["pilot_gate"] == "pass"
    assert report["present_but_unverifiable_artifacts"] == []

    absent = report["absent_local_ignored_artifacts"]
    assert absent
    assert report["summary"]["absent_local_ignored_count"] == len(absent)
    assert all(item["detail"] == audit.ABSENT_DETAIL for item in absent)
    absent_keys = {item["manifest_key"] for item in absent}
    for assertion in report["manifest_checksum_assertions"]:
        if assertion["manifest_key"] in absent_keys:
            assert assertion["verification_status"] == "not_verified_absent"
            assert assertion["detail"] == audit.ABSENT_DETAIL

    baseline_tests = {
        item["path"] for item in verified if item["path"].startswith("tests/")
    }
    assert baseline_tests
    assert not any(path.startswith("tests/paper2_temporal/") for path in baseline_tests)


def test_runner_write_guard_accepts_only_paper2_namespaces(tmp_path: Path) -> None:
    accepted = pilot.ROOT / "outputs/paper2_temporal/synthetic/result.json"
    pilot._assert_write_path(accepted)

    with pytest.raises(DataValidationError, match="outside Paper 2 namespace"):
        pilot._assert_write_path(pilot.ROOT / "outputs/paper1_result.json")
    with pytest.raises(DataValidationError, match="outside Paper 2 namespace"):
        pilot._assert_write_path(tmp_path / "escaped-result.json")


def _temporary_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[dict, Path]:
    document = yaml.safe_load(pilot.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    document["pilot"]["input_prepared_daily"] = "data/locked.csv"
    document["pilot"]["output_dir"] = "outputs"
    document["pilot"]["log_dir"] = "logs"
    config_path = tmp_path / "pilot.yaml"
    config_path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    monkeypatch.setattr(pilot, "PAPER2_PREFIXES", (tmp_path.resolve(),))
    return document, config_path


def test_runner_config_resolves_paths_and_enforces_locked_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, config_path = _temporary_config(tmp_path, monkeypatch)
    loaded, resolved_path = pilot.load_pilot_config(config_path)

    assert resolved_path == config_path.resolve()
    assert Path(loaded["pilot"]["input_prepared_daily"]) == (
        tmp_path / "data/locked.csv"
    ).resolve()
    assert Path(loaded["pilot"]["output_dir"]) == (tmp_path / "outputs").resolve()
    assert loaded["pilot"]["random_seed"] == 42
    assert loaded["praxis"]["version"] == "0.0.30"
    assert loaded["praxis"]["maximum_extraction"] == 10_000

    invalid = copy.deepcopy(source)
    invalid["praxis"]["epsilon"] = 0.04
    invalid_path = tmp_path / "invalid.yaml"
    invalid_path.write_text(yaml.safe_dump(invalid, sort_keys=False), encoding="utf-8")
    with pytest.raises(DataValidationError, match="Locked PRAXIS value epsilon"):
        pilot.load_pilot_config(invalid_path)


def test_runner_rejects_checksum_mismatch_before_using_daily_data(tmp_path: Path) -> None:
    path = tmp_path / "locked.csv"
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    pd.DataFrame(
        {
            "timestamp": dates,
            "co2": [420.0, 421.0, 419.0, 422.0],
            "valid_hours": [24, 24, 23, 24],
            "is_imputed": [False, False, False, False],
            "coverage_ratio": [1.0, 1.0, 23 / 24, 1.0],
            "intake_height": [24.0, 24.0, 24.0, 24.0],
            "is_observed": [True, True, True, True],
            "station_id": ["MHD", "MHD", "MHD", "MHD"],
        }
    ).to_csv(path, index=False)
    config = {
        "pilot": {
            "input_prepared_daily": str(path),
            "input_prepared_daily_sha256": "0" * 64,
            "intake_height_m": 24.0,
            "station_id": "MHD",
        }
    }

    with pytest.raises(DataValidationError, match="checksum mismatch"):
        pilot._read_locked_daily(config)

    expected_sha = pilot._sha256_file(path)
    config["pilot"]["input_prepared_daily_sha256"] = expected_sha
    daily, observed_sha = pilot._read_locked_daily(config)
    assert observed_sha == expected_sha
    assert daily.index.equals(pd.DatetimeIndex(dates, name="timestamp"))
    assert set(daily["station_id"]) == {"MHD"}
    assert not daily["is_imputed"].any()


def test_extraction_scope_uses_complete_and_subset_terminology() -> None:
    assert describe_extraction_scope(9_542, 9_542) == "complete_eligible_set"
    assert describe_extraction_scope(10_081, 10_000) == "extracted_subset"

    with pytest.raises(DataValidationError, match="cannot exceed"):
        describe_extraction_scope(100, 101)
    with pytest.raises(DataValidationError, match="must be positive"):
        describe_extraction_scope(0, 0)
