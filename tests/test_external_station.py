from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from co2_rashomon.binarization import TrainingQuantileBinarizer
from co2_rashomon.external_station import aggregate_external_daily
from co2_rashomon.praxis_controlled import sha256_file


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "external_station"
CONFIG = ROOT / "configs" / "external_station_screening.yaml"


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_external_config_keeps_exact_candidates_and_preregistered_rules() -> None:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    assert config["minimum_valid_hours"] == 18
    assert config["minimum_split_samples"] == 100
    assert config["good_flags"] == ["R", "U", "O"]
    assert config["random_seed"] == 42
    assert (
        config["train_fraction"],
        config["validation_fraction"],
        config["test_fraction"],
        config["purge_gap_days"],
    ) == (0.60, 0.20, 0.20, 30)
    assert config["official_collection"]["version"] == "2026.2"
    observed = {
        (candidate["station_code"], float(candidate["height_m"]))
        for candidate in config["candidates"]
    }
    assert observed == {("CBW", 127.0), ("PAL", 12.0), ("ZSF", 3.0)}
    for candidate in config["candidates"]:
        assert candidate["current_object_verified"] is True
        path = (CONFIG.parent / candidate["netcdf_path"]).resolve()
        assert sha256_file(path) == candidate["netcdf_sha256"]


def test_daily_aggregation_filters_good_flags_and_keeps_calendar_gap() -> None:
    day_one = pd.Timestamp("2020-01-01", tz="UTC")
    rows = []
    for hour in range(18):
        rows.append(
            {
                "timestamp": day_one + pd.Timedelta(hours=hour),
                "co2": 400.0 + hour,
                "flag": "O" if hour < 10 else "U",
                "sampling_height": 12.0,
            }
        )
    for hour in range(17):
        rows.append(
            {
                "timestamp": day_one + pd.Timedelta(days=1, hours=hour),
                "co2": 500.0 + hour,
                "flag": "O",
                "sampling_height": 12.0,
            }
        )
    for hour in range(24):
        rows.append(
            {
                "timestamp": day_one + pd.Timedelta(days=3, hours=hour),
                "co2": 600.0 + hour,
                "flag": "O",
                "sampling_height": 12.0,
            }
        )
    daily, summary = aggregate_external_daily(
        pd.DataFrame(rows),
        station_code="PAL",
        height_m=12.0,
        minimum_valid_hours=18,
    )
    assert daily["date"].tolist() == [
        pd.Timestamp("2020-01-01"),
        pd.Timestamp("2020-01-04"),
    ]
    assert daily["valid_hours"].tolist() == [18, 24]
    assert daily["qc_source_flags"].tolist() == ["O|U", "O"]
    assert np.isclose(daily.loc[0, "co2"], np.mean([400.0 + h for h in range(18)]))
    assert np.isclose(daily.loc[0, "daily_co2_std"], np.std(np.arange(400.0, 418.0)))
    assert not daily["is_imputed"].astype(bool).any()
    assert summary["days_excluded_1_to_17_valid_hours"] == 1
    assert summary["missing_calendar_days_zero_valid_hours"] == 1
    assert summary["longest_nonretained_calendar_gap_days"] == 2
    assert summary["calendar_gaps_bridged"] is False


def test_current_netcdf_metadata_and_checksums_revalidate_when_dependency_available() -> None:
    pytest.importorskip("netCDF4")
    from co2_rashomon.external_station import (
        load_external_screening_config,
        read_current_obspack_netcdf,
    )

    config = load_external_screening_config(CONFIG)
    for candidate in config.candidates:
        hourly, metadata = read_current_obspack_netcdf(candidate, config)
        assert metadata["obspack_name"] == "obspack_co2_466_ICOSFT2026.2_20260410"
        assert metadata["calibration_scale"] == "WMO CO2 X2019"
        assert metadata["metadata_good_flag_values"] == ["R", "U", "O"]
        assert set(metadata["retained_flag_values"]).issubset({"R", "U", "O"})
        assert np.allclose(hourly["sampling_height"], candidate.height_m)
        reconstructed, _ = aggregate_external_daily(
            hourly,
            station_code=candidate.station_code,
            height_m=candidate.height_m,
            minimum_valid_hours=18,
        )
        saved = pd.read_csv(
            OUTPUT
            / f"{candidate.station_code}_{candidate.height_m:g}m"
            / "data"
            / "daily.csv",
            parse_dates=["date"],
        )
        assert reconstructed["date"].tolist() == saved["date"].tolist()
        assert reconstructed["valid_hours"].tolist() == saved["valid_hours"].tolist()
        for column in ("co2", "daily_co2_median", "daily_co2_std"):
            assert np.allclose(reconstructed[column], saved[column], rtol=0, atol=1e-12)


def test_screening_selects_pallas_only_from_locked_data_criteria() -> None:
    screening = _json(OUTPUT / "candidate_screening.json")
    lock = _json(OUTPUT / "data_only_selection_lock.json")
    decision = _json(OUTPUT / "selection_decision.json")
    assert screening["selection_completed_before_baselines"] is True
    assert screening["selection_used_model_results"] is False
    assert lock["selected_station"] == "PAL"
    assert lock["selection_completed_before_baselines"] is True
    assert lock["selection_used_model_results"] is False
    assert decision["selected_station"] == "PAL"
    assert decision["selected_height_m"] == 12.0
    assert decision["status"] == "READY WITH CAUTIONS"
    assert decision["minimum_split_rule_relaxed"] is False
    assert decision["praxis_executed"] is False

    candidates = screening["candidates"]
    assert {row["station_code"] for row in candidates} == {"CBW", "PAL", "ZSF"}
    for row in candidates:
        assert row["selection_eligible"] is True
        assert row["all_splits_at_least_100_samples"] is True
        assert row["both_target_classes_in_every_split"] is True
        assert min(row["train_size"], row["validation_size"], row["test_size"]) >= 100
        assert row["selection_used_baseline_performance"] is False
        assert row["praxis_executed"] is False


def test_pallas_daily_and_supervised_outputs_preserve_locked_rules() -> None:
    root = OUTPUT / "PAL_12m"
    daily = pd.read_csv(root / "data" / "daily.csv", parse_dates=["date"])
    assert set(daily["station_code"]) == {"PAL"}
    assert set(daily["source_height"]) == {12.0}
    assert (daily["valid_hours"] >= 18).all()
    assert (daily["valid_hours"] <= 24).all()
    assert np.allclose(daily["coverage_ratio"], daily["valid_hours"] / 24.0)
    assert (daily["is_observed"] == 1).all()
    assert (daily["is_imputed"] == 0).all()
    assert daily["date"].is_monotonic_increasing
    assert daily["date"].is_unique

    expected_sizes = {"train": 3138, "validation": 1020, "test": 1016}
    feature_dates: set[pd.Timestamp] = set()
    for name, expected in expected_sizes.items():
        features = pd.read_csv(
            root / "data" / f"features_{name}.csv",
            parse_dates=["timestamp", "target_timestamp"],
        )
        assert len(features) == expected
        assert (features["target_timestamp"] - features["timestamp"]).dt.days.eq(1).all()
        assert np.array_equal(
            features["target"].to_numpy(),
            (features["target_delta"] > 0).astype(np.uint8).to_numpy(),
        )
        assert not features["target_is_imputed"].astype(bool).any()
        feature_dates.update(features["timestamp"].tolist())

    complete_calendar = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")
    missing_dates = complete_calendar.difference(pd.DatetimeIndex(daily["date"]))
    for missing in missing_dates:
        blocked = pd.date_range(missing, missing + pd.offsets.Day(29), freq="D")
        assert not feature_dates.intersection(blocked)


def test_pallas_binarization_reconstructs_from_training_features_only() -> None:
    root = OUTPUT / "PAL_12m"
    train = pd.read_csv(root / "data" / "features_train.csv", index_col=0)
    manifest = _json(root / "metadata" / "binarization_manifest.json")
    feature_columns = train.columns[: train.columns.get_loc("target_timestamp")]
    reconstructed = TrainingQuantileBinarizer((0.2, 0.4, 0.6, 0.8)).fit(
        train.loc[:, feature_columns]
    ).manifest()
    assert reconstructed["removed"] == manifest["removed"]
    assert reconstructed["n_output_features"] == manifest["n_output_features"]
    for observed, expected in zip(
        reconstructed["features"], manifest["features"], strict=True
    ):
        assert observed["output_feature"] == expected["output_feature"]
        assert observed["source_feature"] == expected["source_feature"]
        assert observed["kind"] == expected["kind"]
        if observed["threshold"] is None:
            assert expected["threshold"] is None
        else:
            assert np.isclose(observed["threshold"], expected["threshold"], atol=1e-12)
    assert manifest["method"] == "training_quantiles"


def test_external_stage_has_no_praxis_outputs() -> None:
    forbidden_names = {"evaluated_trees.csv", "boundary_semantics.json"}
    assert not any(path.name in forbidden_names for path in OUTPUT.rglob("*"))
    assert not any("praxis_epsilon" in str(path) for path in OUTPUT.rglob("*"))
    assert "No PRAXIS experiment was run" in (
        OUTPUT / "selection_decision.md"
    ).read_text(encoding="utf-8")
