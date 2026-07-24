from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from co2_rashomon.binarization import TrainingQuantileBinarizer
from co2_rashomon.praxis_controlled import sha256_file


ROOT = Path(__file__).resolve().parents[1]
MHD24 = ROOT / "outputs" / "mhd_24m"
STRICT = MHD24 / "praxis_epsilon001"
FORMAL = MHD24 / "praxis_epsilon003"


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def test_actual_daily_dataset_is_only_observed_24m_and_meets_18_hour_rule() -> None:
    daily = pd.read_csv(ROOT / "data" / "processed" / "MHD_24m_daily_sensitivity.csv")
    assert set(daily["source_height"]) == {24.0}
    assert set(daily["station_code"]) == {"MHD"}
    assert (daily["valid_hours"] >= 18).all()
    assert (daily["is_observed"] == 1).all()
    assert (daily["is_imputed"] == 0).all()
    assert len(daily) == 4613


def test_actual_daily_means_use_only_flag_o_24m_rows() -> None:
    from co2_rashomon.mhd_daily import load_mhd_preparation_config, prepare_daily_for_height, read_mhd_hourly

    config = load_mhd_preparation_config(ROOT / "configs" / "mhd_24m_daily.yaml")
    hourly, _ = read_mhd_hourly(config)
    rebuilt, _ = prepare_daily_for_height(
        hourly,
        station_code="MHD",
        height=24,
        accepted_flag="O",
        minimum_valid_hours=18,
    )
    saved = pd.read_csv(config.daily_output_path, parse_dates=["date"])
    pd.testing.assert_frame_equal(rebuilt.reset_index(drop=True), saved, check_dtype=False)


def test_actual_gaps_break_lag_and_rolling_windows() -> None:
    prepared = pd.read_csv(STRICT / "data" / "prepared_daily.csv", parse_dates=[0])
    prepared = prepared.set_index(prepared.columns[0])
    features = pd.read_csv(STRICT / "data" / "features_train.csv", parse_dates=[0])
    feature_dates = set(features.iloc[:, 0])
    missing_dates = prepared.index[prepared["co2"].isna()]
    for missing in missing_dates[:10]:
        blocked = pd.date_range(missing, missing + pd.Timedelta(days=29), freq="D")
        assert not feature_dates.intersection(blocked)


def test_15m_and_24m_are_never_mixed() -> None:
    frozen = pd.read_csv(ROOT / "data" / "processed" / "MHD_daily_pilot.csv")
    alternative = pd.read_csv(ROOT / "data" / "processed" / "MHD_24m_daily_sensitivity.csv")
    assert set(frozen["source_height"]) == {15.0}
    assert set(alternative["source_height"]) == {24.0}
    for config_name, height in (
        ("mhd_24m_praxis_epsilon001.yaml", 24),
        ("mhd_24m_praxis_epsilon003.yaml", 24),
    ):
        config = yaml.safe_load((ROOT / "configs" / config_name).read_text())
        assert config["data"]["expected_intake_height"] == height


def test_thresholds_are_reproducible_from_24m_training_data_only() -> None:
    train = pd.read_csv(STRICT / "data" / "features_train.csv", index_col=0)
    manifest = _json(STRICT / "metadata" / "binarization_manifest.json")
    feature_names = [item["source_feature"] for item in manifest["features"]]
    ordered_original = list(dict.fromkeys(feature_names))
    # Include removed candidates by taking all feature columns before target metadata.
    original = train.loc[:, : "max_imputed_run_30"]
    fitted = TrainingQuantileBinarizer((0.2, 0.4, 0.6, 0.8)).fit(original).manifest()
    assert ordered_original == list(dict.fromkeys(item["source_feature"] for item in fitted["features"]))
    assert fitted["removed"] == manifest["removed"]
    assert fitted["n_output_features"] == manifest["n_output_features"]
    for observed, expected in zip(fitted["features"], manifest["features"], strict=True):
        assert observed["output_feature"] == expected["output_feature"]
        assert observed["source_feature"] == expected["source_feature"]
        assert observed["kind"] == expected["kind"]
        if observed["threshold"] is None:
            assert expected["threshold"] is None
        else:
            assert np.isclose(observed["threshold"], expected["threshold"], atol=1e-12)


def test_epsilon_runs_use_identical_24m_inputs_and_matrices() -> None:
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
        assert sha256_file(STRICT / relative) == sha256_file(FORMAL / relative)


def test_formal_internal_bounds_and_complete_labels_are_explicit() -> None:
    for output in (STRICT, FORMAL):
        boundary = _json(output / "boundary_semantics.json")
        extraction = _json(output / "extraction_semantics.json")
        summary = _json(output / "run_summary.json")
        assert boundary["counts_are_not_conflated"] is True
        assert "study_defined_eligible_objective_bound" in boundary
        assert "praxis_internal_objective_bound" in boundary
        assert extraction["extraction_status"] == "complete eligible set"
        assert summary["set_diagnostics"]["all_eligible_trees_extracted"] is True
        assert "subset" not in summary["functional_equivalence"]["scope_label"].lower()


def test_prediction_dates_and_path_reconstruction_align() -> None:
    for output, expected_models in ((STRICT, 28), (FORMAL, 5978)):
        validation = _json(output / "model_validation.json")
        points = pd.read_csv(output / "test_point_instability_function_weighted.csv")
        test = pd.read_csv(output / "data" / "features_test.csv")
        assert validation["status"] == "passed"
        assert validation["extracted_model_count"] == expected_models
        assert validation["exact_validation_date_alignment"] is True
        assert validation["exact_test_date_alignment"] is True
        assert validation["binary_finite_predictions"] is True
        assert validation["independent_path_reconstruction"]["all_exact_matches"] is True
        assert points["date"].astype(str).tolist() == test.iloc[:, 0].astype(str).tolist()
