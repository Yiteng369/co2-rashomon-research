from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import run_stable_unstable_properties as runner  # noqa: E402


OUTPUT = ROOT / "results" / "stable_unstable_properties"
EXPECTED_COUNTS = {
    "MHD 15 m": (352, 219, 133),
    "MHD 24 m": (533, 339, 194),
    "PAL 12 m": (1_016, 581, 435),
}
EXPECTED_PLAN_HASHES = {
    "MHD 15 m": "4d5d7db56f258a506edeb4dfe201b826648d83bf127560339299234f6cf5dcaa",
    "MHD 24 m": "67d7e2df64b298fa04e37e7087511fdef63ce11805f1507131892f6feb150bc0",
    "PAL 12 m": "55f46f6be237dfa0f37bd1dbefd0413579622ad95297c2386d0b444b0afa546d",
}
EXPECTED_ABSOLUTE_CHANGE = {
    "MHD 15 m": (2.1206951685325355, 1.5741192886354938, -0.9749855168288266, -0.03823376273853367),
    "MHD 24 m": (1.7788978980066641, 1.5018153718704017, -0.5014234615641215, 0.12294094665924579),
    "PAL 12 m": (1.7145247052456098, 1.5567995342359913, -0.37398968653464176, 0.06023900138574117),
}
PRIOR_HASH_LOCKS = {
    "manifests/paper1_freeze.yaml": "d1cc10d89fc6d3a14962bfb2f67524dfe23175c5b5fc2aa5e4b62a8bb0e6f8ac",
    "results/robustness_revision/cache/mhd_15m_prelabel_predictions.npz": "fdd6b1e9ed6064dbe5cf3e145b7e9110f35b4fa0c325ef4fdf859a400e576293",
    "results/robustness_revision/cache/mhd_24m_prelabel_predictions.npz": "0d57119254c8af8e1a314fe2d5ec6300dab26395a3cbd0725924fa7414bedb94",
    "results/robustness_revision_pal/cache/pal_12m_prelabel_predictions.npz": "350ce7427ad3d1860f1d96c367b36c6522ccbaee3cd0d6d18dbb55c6e4f422c4",
    "results/classical_multiplicity/classical_multiplicity_summary.csv": "f6fcff1757e5b68eaa6557f506963147739203bcad76526320a8a45aba25bdea",
    "results/classical_multiplicity/classical_multiplicity_date_details.csv": "f75fc65ecf8b10ccbb535bdd732ac02910af05e9c3625fc0c735159da3e388e5",
    "results/classical_multiplicity/classical_multiplicity_report.md": "75f2c1fd50dd731f01b4d78fcf155fe48156aef3b484448654821b4e695d5641",
    "results/weighting_rule_comparison/weighting_rule_comparison.csv": "8a743afeec3a98569290530418d0f87a0172f21414ec079f2b257a6550410acf",
    "results/weighting_rule_comparison/weighting_rule_date_metrics.csv": "e015698a7939c39a5601bacef630c6af41faea1ca48a2efac547fa40963718cb",
    "results/weighting_rule_comparison/weighting_rule_comparison_report.md": "b30a50166a54ed142d71877856672b62557e1cf8bf80cde56551338918b82df2",
    "results/weighting_rule_comparison/manuscript_weighting_table.tex": "29c516e43bba10a4b659bc73e07815b0e7d6513549b5f45c3ce1ed572867619b",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@pytest.fixture(scope="module")
def built() -> runner.BuiltOutputs:
    before = runner.snapshot_protected_hashes()
    result = runner.build_outputs()
    assert runner.snapshot_protected_hashes() == before
    return result


def test_protocol_and_code_freezes_precede_build(monkeypatch: pytest.MonkeyPatch) -> None:
    state = {"protocol": False, "code": False}
    real_protocol = runner.verify_protocol
    real_code = runner.verify_code_freeze
    real_load = runner._load_dataset  # noqa: SLF001

    def protocol() -> Any:
        state["protocol"] = True
        return real_protocol()

    def code() -> Any:
        assert state["protocol"]
        state["code"] = True
        return real_code()

    def load(spec: runner.DatasetSpec) -> pd.DataFrame:
        assert state == {"protocol": True, "code": True}
        return real_load(spec)

    monkeypatch.setattr(runner, "verify_protocol", protocol)
    monkeypatch.setattr(runner, "verify_code_freeze", code)
    monkeypatch.setattr(runner, "_load_dataset", load)
    runner.build_outputs()


def test_exact_schemas_counts_thresholds_and_date_order(
    built: runner.BuiltOutputs,
) -> None:
    assert tuple(built.details.columns) == runner.DATE_DETAIL_COLUMNS
    assert tuple(built.monthly.columns) == runner.CALENDAR_COLUMNS
    assert tuple(built.seasonal.columns) == runner.SEASON_COLUMNS
    assert tuple(built.properties.columns) == runner.PROPERTY_COLUMNS
    assert tuple(built.bootstrap.columns) == runner.BOOTSTRAP_COLUMNS
    assert tuple(built.four_category.columns) == runner.FOUR_CATEGORY_COLUMNS
    assert len(built.details) == 1_901
    assert len(built.monthly) == 36
    assert len(built.seasonal) == 12
    assert len(built.properties) == 24
    assert len(built.bootstrap) == 21
    assert len(built.four_category) == 12
    for dataset, (total, stable, unstable) in EXPECTED_COUNTS.items():
        rows = built.details.loc[built.details["dataset"].eq(dataset)]
        dates = pd.DatetimeIndex(pd.to_datetime(rows["date"]))
        assert len(rows) == total
        assert dates.is_monotonic_increasing and not dates.has_duplicates
        assert int(rows["stable_status"].eq("stable").sum()) == stable
        assert int(rows["stable_status"].eq("unstable").sum()) == unstable
        np.testing.assert_array_equal(
            rows["stable_status"].eq("unstable"), rows["U"].to_numpy() > 0.5
        )
        np.testing.assert_array_equal(
            rows["stable_status"].eq("stable"), rows["U"].to_numpy() <= 0.5
        )
        assert int(built.monthly.loc[built.monthly.dataset.eq(dataset), "total_available_test_dates"].sum()) == total
        assert int(built.seasonal.loc[built.seasonal.dataset.eq(dataset), "total_available_test_dates"].sum()) == total


def test_dates_labels_and_all_prediction_time_features_reconstruct(
    built: runner.BuiltOutputs,
) -> None:
    for spec in runner.DATASETS:
        reconstructed = runner._load_dataset(spec)  # noqa: SLF001
        observed = built.details.loc[built.details["dataset"].eq(spec.dataset)].reset_index(drop=True)
        pd.testing.assert_frame_equal(reconstructed, observed, check_exact=True)
        np.testing.assert_array_equal(
            observed["true_direction"], observed["delta_CO2"].to_numpy() > 0.0
        )
        np.testing.assert_array_equal(
            observed["majority_correct"],
            observed["majority_prediction"].eq(observed["true_direction"]),
        )


def test_exact_absolute_change_results_and_bootstrap_plan_identity(
    built: runner.BuiltOutputs,
) -> None:
    for dataset, expected in EXPECTED_ABSOLUTE_CHANGE.items():
        prop = built.properties.loc[
            built.properties.dataset.eq(dataset)
            & built.properties.property.eq("absolute_delta_CO2")
        ].iloc[0]
        boot = built.bootstrap.loc[
            built.bootstrap.dataset.eq(dataset)
            & built.bootstrap.property.eq("absolute_delta_CO2")
        ].iloc[0]
        assert float(prop.stable_mean) == pytest.approx(expected[0], abs=1e-14)
        assert float(prop.unstable_mean) == pytest.approx(expected[1], abs=1e-14)
        assert float(boot.confidence_interval_2_5) == pytest.approx(expected[2], abs=1e-14)
        assert float(boot.confidence_interval_97_5) == pytest.approx(expected[3], abs=1e-14)
        rows = built.bootstrap.loc[built.bootstrap.dataset.eq(dataset)]
        assert len(rows) == 7
        assert rows["sampled_indices_sha256"].nunique() == 1
        assert rows["sampled_indices_sha256"].iloc[0] == EXPECTED_PLAN_HASHES[dataset]
        assert rows["date_sha256"].nunique() == 1
        assert rows["valid_replicate_count"].eq(2_000).all()
        assert rows["invalid_replicate_count"].eq(0).all()
        assert (
            rows["valid_replicate_count"] + rows["invalid_replicate_count"]
        ).eq(rows["requested_replicate_count"]).all()


def test_quartile_and_four_category_accounting(built: runner.BuiltOutputs) -> None:
    for dataset, (total, stable, unstable) in EXPECTED_COUNTS.items():
        prop = built.properties.loc[
            built.properties.dataset.eq(dataset)
            & built.properties.property.eq("absolute_delta_CO2")
        ].iloc[0]
        details = built.details.loc[built.details.dataset.eq(dataset)]
        threshold = float(np.quantile(details["absolute_delta_CO2"], 0.25, method="linear"))
        assert float(prop.lowest_quartile_threshold) == pytest.approx(threshold)
        categories = built.four_category.loc[built.four_category.dataset.eq(dataset)]
        assert int(categories.date_count.sum()) == total
        assert int(categories.loc[categories.category.str.startswith("stable_"), "date_count"].sum()) == stable
        assert int(categories.loc[categories.category.str.startswith("unstable_"), "date_count"].sum()) == unstable
        assert np.array_equal(
            categories[[f"{season}_count" for season in runner.SEASON_ORDER]].sum(axis=1),
            categories["date_count"],
        )


def test_report_tex_and_pdf_contracts(built: runner.BuiltOutputs) -> None:
    normalized = " ".join(built.report.split())
    for phrase in (
        "exploratory descriptive sensitivity analysis",
        "not external validation",
        "do not predict a numeric CO2 concentration",
        "lower in all three frozen test periods",
        "slope and current level share a negative mean-difference direction",
        "not causes, drivers, or feature importance",
        "Plausible alternative sources of disagreement",
        "probability distribution over the complete Rashomon set",
    ):
        assert phrase in normalized
    assert "Dataset & Property & Stable & Unstable & Difference" in built.tex
    assert built.tex.count("Median $|\\Delta CO_2|$ (ppm)") == 3
    assert built.tex.count("7-day CO$_2$ SD (ppm)") == 3
    assert built.tex.count("Valid observations (hours)") == 3
    assert "median difference; every block bootstrap interval estimates the mean difference" in built.tex
    assert built.seasonal_pdf.startswith(b"%PDF")
    assert built.absolute_change_pdf.startswith(b"%PDF")
    assert b"CreationDate" not in built.seasonal_pdf
    assert b"CreationDate" not in built.absolute_change_pdf


def test_saved_outputs_are_exact_byte_regeneration(built: runner.BuiltOutputs) -> None:
    expected = runner.serialize_outputs(built)
    assert set(path.name for path in OUTPUT.iterdir() if path.name in runner.OUTPUT_NAMES) == set(runner.OUTPUT_NAMES)
    for name, payload in expected.items():
        assert (OUTPUT / name).read_bytes() == payload
    assert runner.verify_regeneration() == {
        name: hashlib.sha256(payload).hexdigest() for name, payload in expected.items()
    }


def test_prior_hashes_unchanged_and_manuscript_unavailable() -> None:
    for relative_path, expected in PRIOR_HASH_LOCKS.items():
        assert _sha256(ROOT / relative_path) == expected
    assert not (ROOT / "manuscript" / "main.tex").exists()
    main_tex = [
        path
        for path in ROOT.rglob("main.tex")
        if ".git" not in path.parts and ".venv" not in path.parts
    ]
    if not main_tex:
        pytest.skip(
            "UNAVAILABLE_ARTIFACT_BOUND: manuscript/main.tex is absent in this checkout; no manuscript hash can be verified."
        )
    pytest.fail(f"Unexpected manuscript source exists: {main_tex[0]}")


def test_artifact_tool_unavailable_is_not_a_pass() -> None:
    if importlib.util.find_spec("artifact_tool") is None:
        pytest.skip(
            "UNAVAILABLE_TOOL_BOUND: artifact_tool is not installed/exposed; CSVs were independently parsed and schema-checked."
        )
