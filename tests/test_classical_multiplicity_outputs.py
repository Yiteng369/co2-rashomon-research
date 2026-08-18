from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_classical_multiplicity as runner  # noqa: E402


OUTPUT_ROOT = ROOT / "results" / "classical_multiplicity"
SUMMARY_PATH = OUTPUT_ROOT / "classical_multiplicity_summary.csv"
DETAILS_PATH = OUTPUT_ROOT / "classical_multiplicity_date_details.csv"
REPORT_PATH = OUTPUT_ROOT / "classical_multiplicity_report.md"

EXPECTED_PRIMARY = {
    ("MHD 15 m", "0.03"): {
        "dates": 352,
        "trees": 9542,
        "unique": 615,
        "ambiguity_count": 345,
        "ambiguity": 345 / 352,
        "discrepancy_count": 160,
        "discrepancy": 160 / 352,
        "maximum_tree": 8409,
    },
    ("MHD 15 m", "0.01"): {
        "dates": 352,
        "trees": 46,
        "unique": 11,
        "ambiguity_count": 202,
        "ambiguity": 202 / 352,
        "discrepancy_count": 106,
        "discrepancy": 106 / 352,
        "maximum_tree": 14,
    },
    ("MHD 24 m", "0.03"): {
        "dates": 533,
        "trees": 5978,
        "unique": 687,
        "ambiguity_count": 491,
        "ambiguity": 491 / 533,
        "discrepancy_count": 198,
        "discrepancy": 198 / 533,
        "maximum_tree": 5916,
    },
    ("MHD 24 m", "0.01"): {
        "dates": 533,
        "trees": 28,
        "unique": 7,
        "ambiguity_count": 193,
        "ambiguity": 193 / 533,
        "discrepancy_count": 133,
        "discrepancy": 133 / 533,
        "maximum_tree": 6,
    },
    ("PAL 12 m", "0.03"): {
        "dates": 1016,
        "trees": 10000,
        "unique": 2011,
        "ambiguity_count": 966,
        "ambiguity": 966 / 1016,
        "discrepancy_count": 434,
        "discrepancy": 434 / 1016,
        "maximum_tree": 5984,
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@pytest.fixture(scope="module")
def sources() -> dict[str, runner.FrozenSeries]:
    return {
        spec.series_id: runner.load_frozen_series(spec)
        for spec in runner.SERIES_SPECS
    }


def _summary() -> pd.DataFrame:
    return pd.read_csv(SUMMARY_PATH, dtype={"epsilon": str}, keep_default_na=False)


def _details() -> pd.DataFrame:
    return pd.read_csv(DETAILS_PATH, dtype={"epsilon": str})


def _summary_row(dataset: str, epsilon: str) -> pd.Series:
    table = _summary()
    rows = table.loc[table["dataset"].eq(dataset) & table["epsilon"].eq(epsilon)]
    assert len(rows) == 1
    return rows.iloc[0]


def _source_for_dataset(
    sources: dict[str, runner.FrozenSeries], dataset: str
) -> runner.FrozenSeries:
    return next(value for value in sources.values() if value.spec.dataset == dataset)


def test_required_outputs_columns_rows_and_exact_frozen_values() -> None:
    assert SUMMARY_PATH.is_file()
    assert DETAILS_PATH.is_file()
    assert REPORT_PATH.is_file()
    summary = _summary()
    details = _details()
    assert tuple(summary.columns) == runner.SUMMARY_COLUMNS
    assert tuple(details.columns) == runner.DATE_DETAIL_COLUMNS
    assert len(summary) == 6
    assert len(details) == 2 * 352 + 2 * 533 + 1016 == 2786

    for key, expected in EXPECTED_PRIMARY.items():
        row = _summary_row(*key)
        assert int(row["test_date_count"]) == expected["dates"]
        assert int(row["analyzed_tree_count"]) == expected["trees"]
        assert int(row["unique_test_prediction_count"]) == expected["unique"]
        assert int(row["ambiguity_count"]) == expected["ambiguity_count"]
        assert float(row["test_ambiguity"]) == pytest.approx(expected["ambiguity"])
        assert int(row["discrepancy_count"]) == expected["discrepancy_count"]
        assert float(row["test_discrepancy"]) == pytest.approx(
            expected["discrepancy"]
        )
        assert int(row["maximum_discrepancy_tree_id"]) == expected["maximum_tree"]


def test_real_data_bounds_count_definitions_and_discrepancy_order(
    sources: dict[str, runner.FrozenSeries],
) -> None:
    summary = _summary()
    details = _details()
    for (dataset, epsilon_text), expected in EXPECTED_PRIMARY.items():
        row = _summary_row(dataset, epsilon_text)
        source = _source_for_dataset(sources, dataset)
        epsilon = float(epsilon_text)
        bound = round((1.0 + epsilon) * source.minimum_objective)
        positions = np.flatnonzero(source.objectives <= bound)
        predictions = source.test_predictions[positions]
        tree_ids = np.asarray(source.tree_ids)[positions]
        baseline_position = int(np.flatnonzero(tree_ids == int(row["baseline_tree_id"]))[0])
        conflicts = predictions != predictions[baseline_position]

        assert 0.0 <= float(row["test_ambiguity"]) <= 1.0
        assert 0.0 <= float(row["test_discrepancy"]) <= 1.0
        assert float(row["test_discrepancy"]) <= float(row["test_ambiguity"])
        assert int(row["ambiguity_count"]) == int(conflicts.any(axis=0).sum())
        assert int(row["discrepancy_count"]) == int(conflicts.sum(axis=1).max())
        assert int(conflicts[baseline_position].sum()) == 0
        assert int(row["ambiguity_count"]) == expected["ambiguity_count"]

        date_rows = details.loc[
            details["dataset"].eq(dataset) & details["epsilon"].eq(epsilon_text)
        ]
        observed_any = date_rows["any_competing_tree_conflicts"].astype(bool).to_numpy()
        assert np.array_equal(observed_any, conflicts.any(axis=0))
        assert int(observed_any.sum()) == int(row["ambiguity_count"])


def test_baseline_identity_membership_ties_and_named_vectors(
    sources: dict[str, runner.FrozenSeries],
) -> None:
    expected_ties = {"MHD 15 m": 4, "MHD 24 m": 2, "PAL 12 m": 2}
    for source in sources.values():
        assert source.baseline_tree_id == 0
        baseline_position = source.tree_ids.index(0)
        assert baseline_position == 0
        assert source.minimum_loss_ties == expected_ties[source.spec.dataset]
        assert int((source.objectives == source.minimum_objective).sum()) == expected_ties[
            source.spec.dataset
        ]
        with np.load(source.spec.cache_path, allow_pickle=False) as cache:
            assert np.array_equal(
                source.test_predictions[baseline_position],
                cache["test_model__praxis_minimum_objective_tree"],
            )
        for epsilon in (0.03, 0.01):
            if source.spec.series_id == "pal_12m" and epsilon == 0.01:
                continue
            bound = round((1.0 + epsilon) * source.minimum_objective)
            selected_ids = np.asarray(source.tree_ids)[source.objectives <= bound]
            assert 0 in selected_ids
            row = _summary_row(source.spec.dataset, f"{epsilon:.2f}")
            assert int(row["baseline_tree_id"]) == 0
            assert int(row["baseline_extraction_index"]) == 0


def test_tree_and_test_prediction_deduplication_are_invariant(
    sources: dict[str, runner.FrozenSeries],
) -> None:
    details = _details()
    for (dataset, epsilon_text), expected in EXPECTED_PRIMARY.items():
        source = _source_for_dataset(sources, dataset)
        epsilon = float(epsilon_text)
        positions = np.flatnonzero(
            source.objectives <= round((1.0 + epsilon) * source.minimum_objective)
        )
        predictions = source.test_predictions[positions]
        selected_ids = np.asarray(source.tree_ids)[positions]
        baseline_position = int(np.flatnonzero(selected_ids == 0)[0])
        baseline = predictions[baseline_position]
        tree_conflicts = predictions != baseline
        unique_predictions = np.unique(predictions, axis=0)
        unique_conflicts = unique_predictions != baseline
        assert len(unique_predictions) == expected["unique"]
        assert int(tree_conflicts.any(axis=0).sum()) == int(
            unique_conflicts.any(axis=0).sum()
        )
        assert int(tree_conflicts.sum(axis=1).max()) == int(
            unique_conflicts.sum(axis=1).max()
        )
        date_rows = details.loc[
            details["dataset"].eq(dataset) & details["epsilon"].eq(epsilon_text)
        ]
        assert np.array_equal(
            date_rows["number_of_unique_conflicting_test_predictions"].to_numpy(),
            unique_conflicts.sum(axis=0),
        )


def test_label_loader_runs_only_after_label_free_metric(
    monkeypatch: pytest.MonkeyPatch,
    sources: dict[str, runner.FrozenSeries],
) -> None:
    state = {"metric_complete": False}
    real_compute = runner.compute_test_ambiguity_discrepancy
    real_load = runner._load_aligned_test_labels  # noqa: SLF001

    def guarded_compute(*args: Any, **kwargs: Any) -> Any:
        result = real_compute(*args, **kwargs)
        state["metric_complete"] = True
        return result

    def guarded_label_load(source: runner.FrozenSeries) -> np.ndarray:
        assert state["metric_complete"]
        return real_load(source)

    monkeypatch.setattr(runner, "compute_test_ambiguity_discrepancy", guarded_compute)
    monkeypatch.setattr(runner, "_load_aligned_test_labels", guarded_label_load)
    analysis = runner.analyze_available_tolerance(sources["mhd_15m"], 0.03)
    assert state["metric_complete"]
    assert analysis.result.ambiguity_count == 345


def test_date_order_prediction_alignment_and_no_label_column(
    sources: dict[str, runner.FrozenSeries],
) -> None:
    details = _details()
    assert "test_label" not in details.columns
    assert "target" not in details.columns
    for (dataset, epsilon_text) in EXPECTED_PRIMARY:
        source = _source_for_dataset(sources, dataset)
        rows = details.loc[
            details["dataset"].eq(dataset) & details["epsilon"].eq(epsilon_text)
        ]
        observed_dates = pd.DatetimeIndex(pd.to_datetime(rows["date"]))
        assert observed_dates.equals(source.test_dates)
        assert observed_dates.is_monotonic_increasing
        assert not observed_dates.has_duplicates
        assert np.array_equal(
            rows["baseline_prediction"].to_numpy(dtype=np.uint8),
            source.test_predictions[source.tree_ids.index(0)],
        )


def test_existing_input_and_prediction_hashes_remain_unchanged() -> None:
    expected = {
        "manifests/paper1_freeze.yaml": (
            "d1cc10d89fc6d3a14962bfb2f67524dfe23175c5b5fc2aa5e4b62a8bb0e6f8ac"
        ),
        "results/robustness_revision/cache/mhd_15m_prelabel_predictions.npz": (
            "fdd6b1e9ed6064dbe5cf3e145b7e9110f35b4fa0c325ef4fdf859a400e576293"
        ),
        "results/robustness_revision/cache/mhd_15m_praxis_metadata.json": (
            "316f016d4d19ef0e1d7ac84a7d76b1733ac608abc8dc8401a85c5fc470e2980c"
        ),
        "results/robustness_revision/cache/mhd_24m_prelabel_predictions.npz": (
            "0d57119254c8af8e1a314fe2d5ec6300dab26395a3cbd0725924fa7414bedb94"
        ),
        "results/robustness_revision/cache/mhd_24m_praxis_metadata.json": (
            "b9a26cfea7250283c5536cfb1a986f9793ab6c981d057010d8f741f76a461cf7"
        ),
        "results/robustness_revision_pal/cache/pal_12m_prelabel_predictions.npz": (
            "350ce7427ad3d1860f1d96c367b36c6522ccbaee3cd0d6d18dbb55c6e4f422c4"
        ),
        "results/robustness_revision_pal/cache/pal_12m_praxis_metadata.json": (
            "456aa16b2e3b4c187fd8894121dd78baf063d4b1b4955f74dad585fd63086767"
        ),
        "outputs/pilot/data/features_test.csv": (
            "0c74b4feea0d9c8741ea61c874f86a55c3ca47bf3688966b9c2c4af0a689ad91"
        ),
        "outputs/mhd_24m/praxis_epsilon001/data/features_test.csv": (
            "3cba16aa1be9fac5e41f14411cc7fb5e9337330e3cf548f71b73102acd3bce23"
        ),
        "outputs/pallas/praxis_epsilon003/data/features_test.csv": (
            "30ffb21e1ab79f4c14bbe8dcba43be43de935a438440a9d947694af5e390985a"
        ),
    }
    assert {path: _sha256(ROOT / path) for path in expected} == expected

    for spec in runner.SERIES_SPECS:
        sidecar_expected = spec.prelabel_sidecar_path.read_text().split()[0]
        assert _sha256(spec.prelabel_manifest_path) == sidecar_expected
        manifest = json.loads(spec.prelabel_manifest_path.read_text())
        cache_record = (
            manifest["series"][spec.series_id]
            if spec.metadata_style == "mhd"
            else manifest["cache"]
        )
        with np.load(spec.cache_path, allow_pickle=False) as cache:
            for name, expected_array_hash in cache_record["array_sha256"].items():
                assert runner.array_sha256(cache[name]) == expected_array_hash


def test_pal_scope_is_deterministic_subset_and_explicit_lower_bound() -> None:
    primary = _summary_row("PAL 12 m", "0.03")
    assert primary["extraction_status"] == runner.PAL_SUBSET_STATUS
    assert int(primary["analyzed_tree_count"]) == 10_000
    assert "10,000 of 13,839" in primary["interpretation_scope"]
    assert "lower bounds" in primary["interpretation_scope"]
    report = REPORT_PATH.read_text(encoding="utf-8")
    assert "deterministic distributed extraction of 10,000 trees" in report
    assert "lower bounds on the corresponding values over" in report
    assert "not random, uniform, or complete" in report


def test_epsilon001_availability_is_honest_and_mhd_uses_nested_arrays() -> None:
    summary = _summary()
    pal = _summary_row("PAL 12 m", "0.01")
    assert pal["extraction_status"] == runner.UNAVAILABLE_STATUS
    for column in (
        "test_date_count",
        "analyzed_tree_count",
        "test_ambiguity",
        "test_discrepancy",
        "maximum_discrepancy_tree_id",
    ):
        assert pal[column] == ""
    assert "only 47 of those 64" in pal["interpretation_scope"]
    assert "not substituted" in pal["interpretation_scope"]
    assert not ((_details()["dataset"] == "PAL 12 m") & (_details()["epsilon"] == "0.01")).any()

    for dataset, trees in (("MHD 15 m", 46), ("MHD 24 m", 28)):
        row = summary.loc[
            summary["dataset"].eq(dataset) & summary["epsilon"].eq("0.01")
        ].iloc[0]
        assert row["extraction_status"] == runner.COMPLETE_STATUS
        assert int(row["analyzed_tree_count"]) == trees
        assert "no predictions were regenerated" in row["interpretation_scope"]


def test_report_contains_required_scientific_explanations_and_preview() -> None:
    report = REPORT_PATH.read_text(encoding="utf-8")
    normalized_report = " ".join(report.split())
    required = (
        "minimum-penalized-training-loss PRAXIS tree",
        "A vote is not used as h0",
        "Test ambiguity",
        "Test discrepancy",
        "frozen test dates",
        "adaptations of the classical classification definitions",
        "Duplicates cannot change",
        "weighting can change vote fractions and U",
        "exact for every extracted eligible tree",
        "deterministic distributed extraction",
        "lower bounds",
        "Compact manuscript table preview (epsilon = 0.03)",
        "Prediction functions",
        "no LaTeX or manuscript file was edited",
    )
    for text in required:
        assert text in normalized_report


def test_pal_epsilon001_individual_tree_prediction_matrix_is_unavailable() -> None:
    candidates = tuple(
        (ROOT / "outputs" / "pallas" / "praxis_epsilon001").rglob("*.npz")
    )
    if not candidates:
        pytest.skip(
            "UNAVAILABLE_ARTIFACT_BOUND: PAL epsilon=0.01 retains no individual-tree "
            "prediction matrix; this is not a passed availability check."
        )
    pytest.fail(f"Unexpected PAL epsilon=0.01 prediction cache(s): {candidates}")
