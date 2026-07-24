"""Preregistered checks for the Pallas R/O-only strict-QC sensitivity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from co2_rashomon.binarization import TrainingQuantileBinarizer


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/pallas_strict_qc"
RUNS = [OUTPUT / "praxis_epsilon001", OUTPUT / "praxis_epsilon003"]


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def daily() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/PAL_12m_daily_strict_qc.csv")


def test_strict_daily_uses_only_r_o_and_records_all_excluded_u(
    daily: pd.DataFrame,
) -> None:
    audit = _json(OUTPUT / "daily_preparation_audit.json")
    assert audit["accepted_flags"] == ["R", "O"]
    assert audit["excluded_flag"] == "U"
    assert audit["excluded_u_hourly_count"] == 1847
    assert daily["daily_u_count"].eq(0).all()
    assert set("".join(daily["qc_source_flags"].astype(str))) <= {"R", "O"}
    assert (
        daily[["daily_r_count", "daily_o_count"]].sum(axis=1)
        == daily["daily_strict_good_flag_count"]
    ).all()


def test_eighteen_hour_rule_and_no_imputation_or_gap_filling(
    daily: pd.DataFrame,
) -> None:
    audit = _json(OUTPUT / "daily_preparation_audit.json")
    assert daily["valid_hours"].between(18, 24).all()
    assert np.allclose(daily["coverage_ratio"], daily["valid_hours"] / 24.0)
    assert daily["is_observed"].eq(1).all()
    assert daily["is_imputed"].eq(0).all()
    assert sum(audit["valid_hours_distribution"]["counts"].values()) == len(daily)
    for key in (
        "interpolation",
        "date_filling",
        "smoothing",
        "detrending",
        "height_stitching",
        "calendar_gap_bridging",
    ):
        assert audit["daily_rule"][key] is False


def test_calendar_gaps_break_features_and_targets_are_observed() -> None:
    run = RUNS[0]
    prepared = pd.read_csv(run / "data/prepared_daily.csv", parse_dates=["timestamp"])
    frames = []
    for split in ("train", "validation", "test"):
        frame = pd.read_csv(
            run / f"data/features_{split}.csv",
            parse_dates=["timestamp", "target_timestamp"],
        )
        assert frame["target_is_imputed"].astype(bool).eq(False).all()
        assert (frame["target_timestamp"] - frame["timestamp"]).dt.days.eq(1).all()
        assert np.array_equal(
            frame["target"].to_numpy(dtype=np.uint8),
            (frame["target_delta"] > 0).to_numpy(dtype=np.uint8),
        )
        frames.append(frame)
    feature_dates = set(pd.concat(frames)["timestamp"])
    for missing_date in prepared.loc[prepared["co2"].isna(), "timestamp"]:
        assert feature_dates.isdisjoint(pd.date_range(missing_date, periods=30, freq="D"))


def test_strict_thresholds_reconstruct_from_strict_training_only() -> None:
    run = RUNS[0]
    train = pd.read_csv(run / "data/features_train.csv")
    columns = train.columns[
        train.columns.get_loc("timestamp") + 1 : train.columns.get_loc("target_timestamp")
    ]
    observed = TrainingQuantileBinarizer((0.2, 0.4, 0.6, 0.8)).fit(
        train.loc[:, columns]
    ).manifest()
    expected = _json(run / "metadata/binarization_manifest.json")
    assert observed["removed"] == expected["removed"]
    assert observed["n_output_features"] == expected["n_output_features"] == 112
    for left, right in zip(observed["features"], expected["features"], strict=True):
        assert left["output_feature"] == right["output_feature"]
        assert left["source_feature"] == right["source_feature"]
        assert left["kind"] == right["kind"]
        if left["threshold"] is None:
            assert right["threshold"] is None
        else:
            assert left["threshold"] == pytest.approx(right["threshold"], abs=1e-12)
    readiness = _json(OUTPUT / "readiness_audit.json")
    assert readiness["strict_thresholds_copied_from_primary"] is False


def test_epsilon_runs_share_inputs_and_differ_only_as_preregistered() -> None:
    for relative in (
        "data/prepared_daily.csv",
        "data/features_train.csv",
        "data/features_validation.csv",
        "data/features_test.csv",
        "data/binary_train.csv",
        "data/binary_validation.csv",
        "data/binary_test.csv",
        "metadata/binarization_manifest.json",
        "metadata/split_summary.json",
    ):
        assert (RUNS[0] / relative).read_bytes() == (RUNS[1] / relative).read_bytes()
    configs = [yaml.safe_load((run / "run_config.yaml").read_text()) for run in RUNS]
    configs[0]["praxis"]["epsilon"] = configs[1]["praxis"]["epsilon"]
    configs[0]["project"]["output_dir"] = configs[1]["project"]["output_dir"]
    assert configs[0] == configs[1]


@pytest.mark.parametrize("run", RUNS)
def test_bounds_objectives_dates_predictions_and_paths_are_valid(run: Path) -> None:
    boundary = _json(run / "boundary_semantics.json")
    validation = _json(run / "model_validation.json")
    models = pd.read_csv(run / "extracted_model_summary.csv")
    expected_dates = pd.read_csv(run / "data/features_test.csv")["timestamp"]
    points = pd.read_csv(run / "test_point_instability_function_weighted.csv")
    assert boundary["counts_are_not_conflated"] is True
    assert "study_defined_eligible_objective_bound" in boundary
    assert "praxis_internal_objective_bound" in boundary
    assert models["objective"].le(
        boundary["study_defined_eligible_objective_bound"]
    ).all()
    assert validation["all_extracted_objectives_within_formal_eligible_bound"] is True
    assert validation["bounds_not_conflated"] is True
    assert validation["binary_finite_predictions"] is True
    assert validation["exact_validation_date_alignment"] is True
    assert validation["exact_test_date_alignment"] is True
    assert validation["independent_path_reconstruction"]["all_exact_matches"] is True
    assert points["date"].astype(str).tolist() == expected_dates.astype(str).tolist()
    assert points["majority_prediction"].isin([0, 1]).all()
    assert np.isfinite(points["instability_score"]).all()


@pytest.mark.parametrize("run", RUNS)
def test_empirical_function_hashes_are_unique_and_deterministic(run: Path) -> None:
    groups = pd.read_csv(run / "functional_equivalence_groups.csv")
    combined = groups["validation_prediction_hash"] + groups["test_prediction_hash"]
    assert combined.is_unique
    assert groups["empirical_function_id"].tolist() == [
        f"function_{index:04d}" for index in range(1, len(groups) + 1)
    ]
    for value in pd.concat(
        [groups["validation_prediction_hash"], groups["test_prediction_hash"]]
    ):
        assert len(value) == 64
        int(value, 16)


def test_readiness_robustness_and_bootstrap_outputs_are_frozen() -> None:
    readiness = _json(OUTPUT / "readiness_audit.json")
    summary = _json(OUTPUT / "sensitivity_summary.json")
    comparison = _json(OUTPUT / "primary_vs_strict_comparison.json")
    bootstrap = _json(OUTPUT / "block_bootstrap_details.json")
    assert readiness["status"] == "READY FOR STRICT-QC PRAXIS"
    assert readiness["readiness_passed"] is True
    assert readiness["failures"] == []
    assert summary["robustness"]["classification"] == "ROBUST TO STRICT QC"
    assert summary["robustness"]["all_robustness_checks_passed"] is True
    assert comparison["common_test_dates"]["true_label_agreement_on_common_dates"] == 1.0
    assert bootstrap["replicates"] == 2000
    assert bootstrap["seed"] == 42
    assert bootstrap["dates_treated_as_independent"] is False


def test_primary_and_mhd_protected_artifacts_are_unchanged() -> None:
    initial = _json(OUTPUT / "primary_freeze_audit.json")
    final = _json(OUTPUT / "protected_artifact_final_audit.json")
    assert initial["status"] == "passed"
    assert initial["checked_primary_artifact_count"] == 119
    assert initial["missing_primary_artifacts"] == []
    assert initial["changed_primary_artifacts"] == []
    assert final["status"] == "passed"
    assert final["primary_missing"] == final["primary_changed"] == []
    assert final["mhd_missing"] == final["mhd_changed"] == []
    assert final["primary_freeze_manifest_changed"] is False


def test_strict_qc_freeze_hashes_match_all_current_artifacts() -> None:
    freeze = _json(OUTPUT / "strict_qc_result_freeze.json")
    assert freeze["status"] == "PALLAS STRICT-QC SENSITIVITY FROZEN"
    assert freeze["classification"] == "ROBUST TO STRICT QC"
    for relative, expected in freeze["sha256_by_path"].items():
        assert _sha256(ROOT / relative) == expected
