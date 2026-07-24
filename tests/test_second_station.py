from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from co2_rashomon.binarization import TrainingQuantileBinarizer
from co2_rashomon.mhd_daily import MhdPreparationConfig, read_mhd_hourly
from co2_rashomon.praxis_controlled import sha256_file


ROOT = Path(__file__).resolve().parents[1]
SECOND = ROOT / "outputs" / "second_station"
RUN = SECOND / "MLH_5m" / "praxis_epsilon001"
RAW = ROOT / "data" / "raw" / "ICOS_ATC_OBSPACK-Europe-L2-2025_MLH_5.0_CTS_CO2.txt"
DAILY = ROOT / "data" / "processed" / "MLH_5m_daily_replication.csv"


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_exact_product_metadata_documents_u_as_a_good_flag() -> None:
    report = _json(SECOND / "flag_semantics_report.json")
    assert report["all_candidate_flags_verified_usable"] is True
    assert report["standard_flag_semantics"]["U"] == "data correct before manual quality control"
    assert {station["station_code"] for station in report["stations"]} == {"CRP", "MLH"}
    for station in report["stations"]:
        assert station["flag_status"] == "VERIFIED USABLE"
        exact_object_evidence = [
            item
            for item in station["evidence"]
            if item["field"] == "specification.format.goodFlagValues"
        ]
        assert len(exact_object_evidence) == 1
        assert exact_object_evidence[0]["value"] == ["R", "U", "O"]
        assert station["manual_qc_caution"] == "U is valid but precedes manual quality control."


def test_selected_daily_file_uses_only_mlh_5m_u_and_no_imputation() -> None:
    daily = pd.read_csv(DAILY, parse_dates=["date"])
    assert set(daily["station_code"]) == {"MLH"}
    assert set(daily["source_height"]) == {5.0}
    assert set(daily["qc_source_flag"]) == {"U"}
    assert (daily["valid_hours"] >= 18).all()
    assert (daily["valid_hours"] <= 24).all()
    assert np.allclose(daily["coverage_ratio"], daily["valid_hours"] / 24.0)
    assert (daily["is_observed"] == 1).all()
    assert (daily["is_imputed"] == 0).all()
    assert daily["date"].is_monotonic_increasing
    assert daily["date"].is_unique
    assert len(daily) == 2932


def test_daily_statistics_reconstruct_exactly_from_valid_hourly_u_rows() -> None:
    config = MhdPreparationConfig(
        source_path=RAW,
        daily_output_path=Path("/dev/null"),
        output_dir=Path("/dev/null"),
        station_code="MLH",
        candidate_heights=(5.0, 6.0),
        accepted_flag="U",
        minimum_valid_hours=18,
        selected_height=5.0,
    )
    hourly, _ = read_mhd_hourly(config)
    nonmissing = hourly["co2"].notna() & ~hourly["co2"].isin((-999.99,))
    assert set(hourly.loc[nonmissing, "flag"]) == {"U"}

    valid = hourly.loc[
        nonmissing
        & np.isclose(hourly["sampling_height"].to_numpy(dtype=float), 5.0)
        & hourly["flag"].eq("U")
    ].copy()
    valid["date"] = valid["timestamp"].dt.floor("D")
    grouped = valid.groupby("date", sort=True)["co2"]
    reconstructed = pd.DataFrame(
        {
            "co2": grouped.mean(),
            "daily_co2_median": grouped.median(),
            "daily_co2_std": grouped.std(ddof=0),
            "valid_hours": valid.groupby("date")["timestamp"].nunique(),
        }
    )
    reconstructed = reconstructed.loc[reconstructed["valid_hours"] >= 18].reset_index()
    reconstructed["date"] = reconstructed["date"].dt.tz_localize(None)

    saved = pd.read_csv(DAILY, parse_dates=["date"])
    assert reconstructed["date"].tolist() == saved["date"].tolist()
    assert reconstructed["valid_hours"].tolist() == saved["valid_hours"].tolist()
    for column in ("co2", "daily_co2_median", "daily_co2_std"):
        assert np.allclose(reconstructed[column], saved[column], rtol=0, atol=1e-12)


def test_missing_dates_break_all_lag_and_rolling_windows() -> None:
    prepared = pd.read_csv(RUN / "data" / "prepared_daily.csv", parse_dates=[0])
    prepared = prepared.set_index(prepared.columns[0])
    feature_dates: set[pd.Timestamp] = set()
    for split in ("train", "validation", "test"):
        frame = pd.read_csv(RUN / "data" / f"features_{split}.csv", parse_dates=[0])
        feature_dates.update(pd.to_datetime(frame.iloc[:, 0]).tolist())
    missing_dates = prepared.index[prepared["co2"].isna()]
    assert len(missing_dates) == 1020
    for missing in missing_dates:
        blocked = pd.date_range(missing, missing + pd.offsets.Day(29), freq="D")
        assert not feature_dates.intersection(blocked)


def test_thresholds_reproduce_from_mlh_training_data_only() -> None:
    train = pd.read_csv(RUN / "data" / "features_train.csv", index_col=0)
    validation = pd.read_csv(RUN / "data" / "features_validation.csv", index_col=0)
    manifest = _json(RUN / "metadata" / "binarization_manifest.json")
    original = train.loc[:, :"max_imputed_run_30"]
    fitted = TrainingQuantileBinarizer((0.2, 0.4, 0.6, 0.8)).fit(original).manifest()

    assert fitted["removed"] == manifest["removed"]
    assert fitted["n_output_features"] == manifest["n_output_features"]
    assert len(fitted["features"]) == len(manifest["features"])
    for observed, expected in zip(fitted["features"], manifest["features"], strict=True):
        assert observed["output_feature"] == expected["output_feature"]
        assert observed["source_feature"] == expected["source_feature"]
        assert observed["kind"] == expected["kind"]
        if observed["threshold"] is None:
            assert expected["threshold"] is None
        else:
            assert np.isclose(observed["threshold"], expected["threshold"], atol=1e-12)
    assert any(
        validation[column].max() > original[column].max()
        or validation[column].min() < original[column].min()
        for column in original.select_dtypes(include=[np.number]).columns
    )


def test_supervised_dates_labels_and_splits_align_exactly() -> None:
    expected_sizes = {"train": 321, "validation": 77, "test": 98}
    for split, expected_size in expected_sizes.items():
        frame = pd.read_csv(
            RUN / "data" / f"features_{split}.csv",
            parse_dates=["timestamp", "target_timestamp"],
        )
        assert len(frame) == expected_size
        assert set(frame["split"]) == {split}
        assert (frame["target_timestamp"] - frame["timestamp"]).dt.days.eq(1).all()
        assert np.array_equal(frame["target"].to_numpy(), (frame["target_delta"] > 0).astype(int))
        assert not frame["target_is_imputed"].astype(bool).any()


def test_readiness_gate_stopped_before_both_praxis_runs() -> None:
    pipeline = _json(RUN / "pipeline_summary.json")
    decision = _json(SECOND / "stopping_decision.json")
    assert pipeline["readiness_assessment"]["decision"] == "NOT READY"
    assert "at least one split has fewer than 100 samples" in pipeline["readiness_assessment"]["hard_failures"]
    assert pipeline["praxis_requested"] is False
    assert pipeline["praxis_status"] == "skipped"
    assert decision["praxis_allowed"] is False
    assert decision["praxis_executed"] is False
    assert decision["evidence_classification"] == (
        "REPLICATED ACROSS TWO MHD SERIES; CROSS-STATION REPLICATION NOT EVALUABLE "
        "UNDER THE PREREGISTERED SAMPLE-SIZE CRITERION"
    )
    assert not (SECOND / "MLH_5m" / "praxis_epsilon003").exists()
    assert not (RUN / "evaluated_trees.csv").exists()
    assert not (RUN / "boundary_semantics.json").exists()


def test_preregistered_epsilon_configs_differ_only_as_declared() -> None:
    epsilon001 = yaml.safe_load((ROOT / "configs" / "mlh_5m_praxis_epsilon001.yaml").read_text())
    epsilon003 = yaml.safe_load((ROOT / "configs" / "mlh_5m_praxis_epsilon003.yaml").read_text())
    for section in ("data", "features", "target", "split", "binarization", "baselines"):
        assert epsilon001[section] == epsilon003[section]
    praxis001 = dict(epsilon001["praxis"])
    praxis003 = dict(epsilon003["praxis"])
    assert praxis001.pop("epsilon") == 0.01
    assert praxis003.pop("epsilon") == 0.03
    assert praxis001 == praxis003
    assert epsilon001["project"]["random_seed"] == epsilon003["project"]["random_seed"] == 42


def test_frozen_mhd_outputs_match_the_pre_screening_manifest() -> None:
    manifest = _json(SECOND / "frozen_mhd_manifest.json")
    recorded = manifest["sha256_by_relative_path"]
    assert manifest["file_count"] == len(recorded) == 150
    current = {relative: sha256_file(ROOT / relative) for relative in recorded}
    assert current == recorded
