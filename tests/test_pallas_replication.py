"""Locked scientific checks for the primary PAL 12 m replication."""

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
OUTPUT = ROOT / "outputs/pallas"
RUNS = [OUTPUT / "praxis_epsilon001", OUTPUT / "praxis_epsilon003"]


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def daily() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/PAL_12m_daily_replication.csv")


def test_primary_daily_series_is_only_pal_12m_and_official_good_flags(
    daily: pd.DataFrame,
) -> None:
    assert set(daily["station_code"]) == {"PAL"}
    assert set(daily["source_height"]) == {12.0}
    observed_flags = set("".join(daily["qc_source_flags"].dropna().astype(str)))
    assert observed_flags <= {"R", "U", "O"}
    assert (daily[["daily_r_count", "daily_u_count", "daily_o_count"]].sum(axis=1)
            == daily["daily_good_flag_count"]).all()


def test_eighteen_hour_rule_and_no_interpolation(daily: pd.DataFrame) -> None:
    assert daily["valid_hours"].between(18, 24).all()
    assert np.allclose(daily["coverage_ratio"], daily["valid_hours"] / 24.0)
    assert daily["is_observed"].eq(1).all()
    assert daily["is_imputed"].eq(0).all()
    audit = _json(OUTPUT / "daily_preparation_audit.json")
    assert audit["daily_rule"]["interpolation"] is False
    assert audit["daily_rule"]["calendar_gap_bridging"] is False


def test_calendar_gaps_break_temporal_features() -> None:
    prepared = pd.read_csv(
        RUNS[0] / "data/prepared_daily.csv", parse_dates=["timestamp"]
    )
    feature_dates = set()
    for split in ("train", "validation", "test"):
        frame = pd.read_csv(
            RUNS[0] / f"data/features_{split}.csv", parse_dates=["timestamp"]
        )
        feature_dates.update(frame["timestamp"])
    for missing_date in prepared.loc[prepared["co2"].isna(), "timestamp"]:
        blocked = pd.date_range(missing_date, periods=30, freq="D")
        assert feature_dates.isdisjoint(blocked)


def test_binarisation_is_reconstructable_from_pallas_training_only() -> None:
    train = pd.read_csv(RUNS[0] / "data/features_train.csv")
    columns = train.columns[
        train.columns.get_loc("timestamp") + 1 : train.columns.get_loc("target_timestamp")
    ]
    observed = TrainingQuantileBinarizer((0.2, 0.4, 0.6, 0.8)).fit(
        train.loc[:, columns]
    ).manifest()
    expected = _json(RUNS[0] / "metadata/binarization_manifest.json")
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


def test_epsilon_runs_use_identical_data_and_matrices() -> None:
    relative_files = [
        "data/prepared_daily.csv",
        "data/features_train.csv",
        "data/features_validation.csv",
        "data/features_test.csv",
        "data/binary_train.csv",
        "data/binary_validation.csv",
        "data/binary_test.csv",
        "metadata/binarization_manifest.json",
    ]
    for relative in relative_files:
        contents = [(run / relative).read_bytes() for run in RUNS]
        assert contents[0] == contents[1]
    configs = [yaml.safe_load((run / "run_config.yaml").read_text()) for run in RUNS]
    configs[0]["praxis"]["epsilon"] = configs[1]["praxis"]["epsilon"]
    for config in configs:
        config["project"]["name"] = "operational"
        config["project"]["output_dir"] = "operational"
    assert configs[0] == configs[1]


@pytest.mark.parametrize("run_root", RUNS)
def test_bounds_objectives_and_prediction_alignment(run_root: Path) -> None:
    boundary = _json(run_root / "boundary_semantics.json")
    validation = _json(run_root / "model_validation.json")
    models = pd.read_csv(run_root / "extracted_model_summary.csv")
    assert boundary["counts_are_not_conflated"] is True
    assert "study_defined_eligible_objective_bound" in boundary
    assert "praxis_internal_objective_bound" in boundary
    assert validation["internal_bound_recorded_separately"] == boundary[
        "praxis_internal_objective_bound"
    ]
    assert validation["bounds_not_conflated"] is True
    assert models["objective"].le(boundary["study_defined_eligible_objective_bound"]).all()
    assert validation["all_extracted_objectives_within_formal_eligible_bound"] is True
    assert validation["binary_finite_predictions"] is True
    assert validation["exact_validation_date_alignment"] is True
    assert validation["exact_test_date_alignment"] is True
    assert validation["independent_path_reconstruction"]["all_exact_matches"] is True


@pytest.mark.parametrize("run_root", RUNS)
def test_functional_hashes_are_valid_unique_and_deterministically_ordered(
    run_root: Path,
) -> None:
    groups = pd.read_csv(run_root / "functional_equivalence_groups.csv")
    combined = (
        groups["validation_prediction_hash"] + groups["test_prediction_hash"]
    )
    assert combined.is_unique
    assert groups["empirical_function_id"].tolist() == [
        f"function_{index:04d}" for index in range(1, len(groups) + 1)
    ]
    for value in pd.concat(
        [groups["validation_prediction_hash"], groups["test_prediction_hash"]]
    ):
        assert len(value) == 64
        int(value, 16)


def test_pallas_prediction_dates_are_exact_and_point_context_is_complete() -> None:
    expected = pd.read_csv(RUNS[1] / "data/features_test.csv")["timestamp"]
    for weighting in ("function_weighted", "tree_weighted"):
        points = pd.read_csv(
            RUNS[1] / f"test_point_instability_{weighting}_full.csv"
        )
        assert points["date"].tolist() == expected.tolist()
        assert points["daily_u_flag_proportion"].notna().all()
        assert np.isfinite(points["positive_vote_fraction"]).all()
        assert points["majority_prediction"].isin([0, 1]).all()


def test_primary_classification_and_strict_qc_execution_lock() -> None:
    summary = _json(OUTPUT / "replication_summary.json")
    assert summary["classification"] == "SUBSTANTIAL CROSS-STATION REPLICATION"
    assert all(summary["criteria"].values())
    assert summary["strict_qc_sensitivity"] == "PREREGISTERED — NOT RUN"
    assert not (OUTPUT / "strict_qc_sensitivity").exists()
    text = (OUTPUT / "strict_qc_sensitivity_preregistration.md").read_text()
    assert "PREREGISTERED — NOT RUN" in text


def test_frozen_prior_artifacts_were_unchanged() -> None:
    result = _json(OUTPUT / "frozen_prior_artifact_verification.json")
    assert result["status"] == "passed"
    assert result["checked_file_count"] == 228
    assert result["missing_files"] == []
    assert result["changed_files"] == []


def test_primary_freeze_hashes_match_current_files() -> None:
    freeze = _json(OUTPUT / "primary_result_freeze.json")
    assert freeze["strict_qc_sensitivity_executed"] is False
    for relative, expected in freeze["sha256_by_path"].items():
        digest = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        assert digest == expected
