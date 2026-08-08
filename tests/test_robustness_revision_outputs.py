from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from co2_rashomon.errors import DataValidationError

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "robustness_revision"
sys.path.insert(0, str(ROOT / "scripts"))

import robustness_revision_metrics as metric_helpers  # noqa: E402
import robustness_revision_praxis as praxis_helpers  # noqa: E402
import predictive_revision_praxis as predictive_helpers  # noqa: E402


MHD_SERIES = ("mhd_15m", "mhd_24m")
EXPECTED_MODELS = {
    "majority_class",
    "direction_persistence",
    "logistic_regression",
    "depth3_cart",
    "random_forest",
    "gradient_boosting",
    "praxis_minimum_objective_tree",
    "full_equal_function_vote",
}
ARTIFACT_DATA_ROOTS = {
    "mhd_15m": ROOT / "outputs" / "pilot" / "data",
    "mhd_24m": ROOT / "outputs" / "mhd_24m" / "praxis_epsilon001" / "data",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sidecar(path: Path) -> str:
    return path.read_text(encoding="utf-8").split()[0]


def _json_sha256(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _prelabel_manifest() -> dict:
    path = OUTPUT / "prelabel_prediction_manifest.json"
    assert path.is_file()
    assert _sha256(path) == _sidecar(OUTPUT / "prelabel_prediction_manifest.sha256")
    return json.loads(path.read_text(encoding="utf-8"))


def _manual_exact_groups(*prediction_matrices: np.ndarray) -> tuple[tuple[int, ...], ...]:
    assert prediction_matrices
    matrices = tuple(
        np.ascontiguousarray(matrix, dtype=np.uint8)
        for matrix in prediction_matrices
    )
    assert all(matrix.ndim == 2 for matrix in matrices)
    assert len({matrix.shape[0] for matrix in matrices}) == 1
    groups: dict[tuple[bytes, ...], list[int]] = {}
    for position in range(matrices[0].shape[0]):
        signature = tuple(matrix[position].tobytes() for matrix in matrices)
        groups.setdefault(signature, []).append(position)
    return tuple(tuple(positions) for positions in groups.values())


def _protocol() -> dict:
    path = OUTPUT / "robustness_revision_protocol.yaml"
    assert path.is_file()
    assert _sha256(path) == _sidecar(OUTPUT / "robustness_revision_protocol.sha256")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _membership() -> dict:
    path = OUTPUT / "validation_competence_membership_freeze.yaml"
    assert path.is_file()
    assert _sha256(path) == _sidecar(
        OUTPUT / "validation_competence_membership_freeze.sha256"
    )
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _evaluation_manifest() -> dict:
    path = OUTPUT / "evaluation_result_manifest.json"
    assert path.is_file()
    assert _sha256(path) == _sidecar(OUTPUT / "evaluation_result_manifest.sha256")
    return json.loads(path.read_text(encoding="utf-8"))


def test_protocol_and_membership_are_immutable_and_pretest() -> None:
    protocol = _protocol()
    membership = _membership()
    assert protocol["status"] == "frozen_pretest"
    assert protocol["test_access_barrier"][
        "validation_membership_freeze_required_before_test_prediction"
    ]
    assert membership["status"] == "frozen_validation_only_before_test_prediction"
    assert membership["test_predictions_accessed"] is False
    assert membership["test_labels_accessed"] is False
    assert membership["protocol_sha256"] == _sidecar(
        OUTPUT / "robustness_revision_protocol.sha256"
    )
    accounting = protocol["test_accounting"]
    focused = set(accounting["focused_node_ids"])
    full = set(accounting["full_node_ids"])
    original = set(accounting["original_node_ids"])
    assert len(focused) == 23
    assert len(original) == 79
    assert full == focused | original
    assert set(accounting["artifact_bound_node_to_missing_path"]).issubset(original)
    assert accounting["explicit_pal_unavailable_node"] in focused


def test_protocol_hashes_complete_tracked_worktree() -> None:
    protocol = _protocol()
    tracked = protocol["repository"]["tracked_worktree_sha256"]
    assert "src/co2_rashomon/binarization.py" in tracked
    assert "src/co2_rashomon/errors.py" in tracked
    assert "tests/test_pipeline.py" in tracked
    for path, expected in tracked.items():
        assert _sha256(ROOT / path) == expected


def test_test_prediction_guard_rejects_unfrozen_membership() -> None:
    with pytest.raises(DataValidationError, match="membership must be frozen"):
        praxis_helpers.ProtocolFreezeGuard(
            series_id="mhd_24m",
            protocol_schema="robustness-revision-v1",
            protocol_sha256="0" * 64,
            frozen_artifact_sha256="1" * 64,
            membership_freeze_sha256="4" * 64,
            frozen_validation_state_sha256="2" * 64,
            expected_test_array_sha256="3" * 64,
            fixed_tree_ids=(0,),
            protocol_frozen_before_test=True,
            fixed_membership_before_test=False,
            test_calculation_authorized=True,
        )


def test_competence_memberships_and_hashes_recreate_from_validation_only() -> None:
    membership = _membership()
    tree_table = pd.read_csv(OUTPUT / "tree_validation_performance.csv")
    manifest = _prelabel_manifest()
    for series in MHD_SERIES:
        state = membership["series"][series]
        assert state["test_predictions_accessed"] is False
        assert state["test_labels_accessed"] is False
        rows = tree_table[tree_table["series"] == series].reset_index(drop=True)
        tree_ids = tuple(int(value) for value in rows["tree_id"])
        scores = [float(value) for value in rows["validation_balanced_accuracy"]]
        prediction_hashes = rows["validation_prediction_sha256"].astype(str).tolist()
        assert tree_ids == tuple(int(value) for value in state["tree_ids"])
        assert state["tree_ids_sha256"] == _json_sha256(list(tree_ids))
        assert state["tree_validation_balanced_accuracy_sha256"] == _json_sha256(
            scores
        )
        assert state["validation_prediction_hashes_sha256"] == _json_sha256(
            prediction_hashes
        )

        validation_labels = pd.read_csv(
            ARTIFACT_DATA_ROOTS[series] / "features_validation.csv",
            usecols=["target"],
        )["target"].to_numpy(dtype=np.uint8)
        assert state["validation_labels_array_sha256"] == (
            predictive_helpers.array_sha256(validation_labels)
        )
        cache_path = ROOT / manifest["series"][series]["path"]
        with np.load(cache_path, allow_pickle=False) as cache:
            validation_predictions = cache["validation_tree_predictions"]
        assert validation_predictions.shape == (len(tree_ids), len(validation_labels))
        assert manifest["series"][series]["array_sha256"][
            "validation_tree_predictions"
        ] == metric_helpers.array_sha256(validation_predictions)
        recreated_prediction_hashes = [
            predictive_helpers.prediction_sha256(prediction)
            for prediction in validation_predictions
        ]
        assert recreated_prediction_hashes == prediction_hashes

        recreated = metric_helpers.freeze_validation_competence(
            validation_labels,
            validation_predictions,
            tree_ids=tree_ids,
            series_id=series,
        )
        assert np.array_equal(recreated.tree_validation_balanced_accuracy, scores)
        assert recreated.best_validation_balanced_accuracy == pytest.approx(
            state["best_validation_balanced_accuracy"], abs=1e-12
        )
        assert [subset.delta for subset in recreated.subsets] == [0.01, 0.02, 0.03]
        metric_helpers.assert_nested_competence_subsets(recreated)
        for observed, expected in zip(recreated.subsets, state["subsets"], strict=True):
            assert list(observed.member_positions) == expected["member_positions"]
            assert list(observed.member_tree_ids) == expected["member_tree_ids"]
            assert expected["member_tree_ids_sha256"] == _json_sha256(
                list(observed.member_tree_ids)
            )
            assert observed.retained_tree_count == expected["retained_tree_count"]
            assert observed.validation_ba_cutoff == pytest.approx(
                expected["validation_ba_cutoff"], abs=1e-12
            )
            assert observed.minimum_retained_validation_ba == pytest.approx(
                expected["minimum_retained_validation_ba"], abs=1e-12
            )
            assert observed.mean_retained_validation_ba == pytest.approx(
                expected["mean_retained_validation_ba"], abs=1e-12
            )


def test_model_adequacy_has_exactly_eight_unique_models_per_mhd_series() -> None:
    frame = pd.read_csv(OUTPUT / "model_adequacy_summary.csv")
    required_columns = {
        "series",
        "availability_status",
        "model",
        "training_selection_procedure",
        "representation",
        "selected_hyperparameters_json",
        "validation_accuracy",
        "validation_balanced_accuracy",
        "validation_f1",
        "validation_mcc",
        "test_accuracy",
        "test_balanced_accuracy",
        "test_f1",
        "test_mcc",
        "test_labels_used_for_selection",
        "theoretical_ceiling_claim",
    }
    assert required_columns.issubset(frame.columns)
    available = frame[frame["availability_status"] == "available"].copy()
    assert not available.duplicated(["series", "model"]).any()
    assert set(available["series"]) == set(MHD_SERIES)
    metric_columns = [
        f"{split}_{metric}"
        for split in ("validation", "test")
        for metric in ("accuracy", "balanced_accuracy", "f1", "mcc")
    ]
    for series in MHD_SERIES:
        rows = available[available["series"] == series]
        assert len(rows) == 8
        assert set(rows["model"]) == EXPECTED_MODELS
        assert rows[metric_columns].notna().all().all()
        assert rows["training_selection_procedure"].astype(str).str.len().gt(0).all()
        assert rows["selected_hyperparameters_json"].map(
            lambda value: isinstance(json.loads(value), dict)
        ).all()
        assert set(rows["test_labels_used_for_selection"].astype(str).str.lower()) == {
            "false"
        }
        assert set(rows["theoretical_ceiling_claim"].astype(str).str.lower()) == {
            "false"
        }


def test_requested_output_column_contracts_are_present() -> None:
    required_by_file = {
        "tree_validation_performance.csv": {
            "series",
            "tree_id",
            "objective",
            "normalized_objective",
            "validation_accuracy",
            "validation_balanced_accuracy",
            "validation_f1",
            "validation_mcc",
            "validation_prediction_sha256",
        },
        "validation_performance_summary.csv": {
            "series",
            "availability_status",
            "eligible_tree_count",
            "extracted_tree_count",
            "historical_expected_eligible_extracted_tree_count",
            "historical_tree_count_discrepancy",
            "validation_distinct_prediction_signatures",
            "validation_ba_mean",
            "validation_ba_median",
            "validation_ba_population_sd",
            "validation_ba_minimum",
            "validation_ba_p05",
            "validation_ba_p25",
            "validation_ba_p75",
            "validation_ba_p95",
            "validation_ba_maximum",
            "spearman_objective_vs_validation_ba",
            "minimum_objective_tree_validation_ba",
            "best_validation_ba",
        },
        "validation_only_competence_curve.csv": {
            "series",
            "delta",
            "retained_tree_count",
            "unique_test_function_count",
            "best_validation_ba",
            "minimum_retained_validation_ba",
            "mean_retained_validation_ba",
            "mean_u",
            "median_u",
            "fraction_u_gt_0_50",
            "unanimous_date_fraction",
            "majority_vote_accuracy",
            "majority_vote_balanced_accuracy",
            "majority_vote_f1",
            "majority_vote_mcc",
            "spearman_u_vs_original_full_scheme_a",
            "unstable_date_jaccard_vs_original_full_scheme_a",
            "majority_prediction_agreement_vs_original_full_scheme_a",
            "mean_absolute_u_change_vs_original_full_scheme_a",
            "maximum_absolute_u_change_vs_original_full_scheme_a",
            "membership_used_test_information",
        },
        "weighting_sensitivity_summary.csv": {
            "series",
            "scheme",
            "extracted_tree_count",
            "unique_function_count",
            "largest_equivalence_group_size",
            "mean_u",
            "median_u",
            "fraction_u_gt_0_50",
            "unanimous_date_fraction",
            "majority_vote_accuracy",
            "majority_vote_balanced_accuracy",
            "majority_vote_f1",
            "majority_vote_mcc",
            "spearman_u_vs_scheme_a",
            "unstable_date_jaccard_vs_scheme_a",
            "majority_prediction_agreement_vs_scheme_a",
            "mean_absolute_u_difference_vs_scheme_a",
            "maximum_absolute_u_difference_vs_scheme_a",
        },
        "paired_block_bootstrap_ba_differences.csv": {
            "series",
            "comparison_id",
            "model_a",
            "model_b",
            "observed_delta_balanced_accuracy",
            "bootstrap_mean_delta_balanced_accuracy",
            "confidence_interval_2_5",
            "confidence_interval_97_5",
            "proportion_differences_above_zero",
            "valid_bootstrap_replicates",
            "invalid_bootstrap_replicates",
            "paired_same_indices_for_both_models",
            "sampled_indices_sha256",
        },
    }
    for filename, required in required_by_file.items():
        frame = pd.read_csv(OUTPUT / filename)
        assert required.issubset(frame.columns), (
            filename,
            sorted(required.difference(frame.columns)),
        )


def test_evaluation_manifest_freezes_every_report_input() -> None:
    manifest = _evaluation_manifest()
    assert manifest["status"] == "evaluation_complete_before_report"
    assert manifest["protocol_sha256"] == _sidecar(
        OUTPUT / "robustness_revision_protocol.sha256"
    )
    assert manifest["membership_freeze_sha256"] == _sidecar(
        OUTPUT / "validation_competence_membership_freeze.sha256"
    )
    paths = {row["path"] for row in manifest["artifacts"]}
    for required in (
        "results/robustness_revision/model_adequacy_summary.csv",
        "results/robustness_revision/validation_only_competence_curve.csv",
        "results/robustness_revision/weighting_sensitivity_summary.csv",
        "results/robustness_revision/paired_block_bootstrap_ba_differences.csv",
        "results/robustness_revision/primary_series_artifact_inventory.csv",
        "results/robustness_revision/prelabel_prediction_manifest.json",
    ):
        assert required in paths
    for row in manifest["artifacts"]:
        assert _sha256(ROOT / row["path"]) == row["sha256"]


def test_tree_count_discrepancy_flags_report_instead_of_forcing_agreement() -> None:
    frame = pd.read_csv(OUTPUT / "validation_performance_summary.csv")
    available = frame[frame["availability_status"] == "available"]
    historical = {"mhd_15m": 9_542, "mhd_24m": 5_978}
    for series, expected in historical.items():
        row = available[available["series"] == series].iloc[0]
        observed_discrepancy = (
            int(row["eligible_tree_count"]) != expected
            or int(row["extracted_tree_count"]) != expected
        )
        assert int(row["historical_expected_eligible_extracted_tree_count"]) == expected
        assert bool(row["historical_tree_count_discrepancy"]) == observed_discrepancy


def test_u_and_unanimity_invariants_hold_for_all_date_outputs() -> None:
    for filename in (
        "validation_only_date_metrics.csv",
        "weighting_sensitivity_date_metrics.csv",
    ):
        frame = pd.read_csv(OUTPUT / filename)
        assert frame["u"].between(0.0, 1.0, inclusive="both").all()
        assert (frame.loc[frame["unanimous"].astype(bool), "u"] == 0.0).all()
        assert np.array_equal(
            frame["unstable_u_gt_0_50"].astype(bool).to_numpy(),
            (frame["u"] > 0.50).to_numpy(),
        )


def test_weighting_counts_and_discrepancy_flags_are_internally_consistent() -> None:
    summary = pd.read_csv(OUTPUT / "weighting_sensitivity_summary.csv")
    available = summary[summary["availability_status"] == "available"]
    expected = {"mhd_15m": 920, "mhd_24m": 840}
    for series, count in expected.items():
        rows = available[available["series"] == series]
        assert set(rows["scheme"]) == {"A", "B", "C"}
        combined = rows[rows["scheme"] == "A"].iloc[0]
        equal_tree = rows[rows["scheme"] == "C"].iloc[0]
        observed = int(combined["unique_function_count"])
        assert int(combined["historical_expected_combined_functions"]) == count
        assert bool(combined["historical_combined_count_discrepancy"]) == (
            observed != count
        )
        assert int(equal_tree["voting_unit_count"]) == int(
            equal_tree["extracted_tree_count"]
        )
        assert int(equal_tree["largest_equivalence_group_size"]) == 1


def test_a_b_group_memberships_are_exact_deterministic_and_date_aligned() -> None:
    manifest = _prelabel_manifest()
    assert manifest["test_labels_loaded_before_manifest"] is False
    membership = _membership()
    summary = pd.read_csv(OUTPUT / "weighting_sensitivity_summary.csv")
    date_metrics = pd.read_csv(OUTPUT / "weighting_sensitivity_date_metrics.csv")
    for series in MHD_SERIES:
        entry = manifest["series"][series]
        cache_path = ROOT / entry["path"]
        assert _sha256(cache_path) == entry["file_sha256"]
        with np.load(cache_path, allow_pickle=False) as cache:
            dates = pd.to_datetime(cache["test_dates_ns"])
            validation_predictions = cache["validation_tree_predictions"]
            test_predictions = cache["test_tree_predictions"]
        tree_ids = tuple(int(value) for value in membership["series"][series]["tree_ids"])
        assert validation_predictions.shape[0] == test_predictions.shape[0] == len(
            tree_ids
        )
        groupings = {
            "A": metric_helpers.group_prediction_signatures(
                metric_helpers.COMBINED_SIGNATURE_SCHEME,
                validation_predictions=validation_predictions,
                test_predictions=test_predictions,
                tree_ids=tree_ids,
            ),
            "B": metric_helpers.group_prediction_signatures(
                metric_helpers.TEST_ONLY_SIGNATURE_SCHEME,
                test_predictions=test_predictions,
                tree_ids=tree_ids,
            ),
        }
        metadata_path = ROOT / entry["praxis_metadata_path"]
        assert _sha256(metadata_path) == entry["praxis_metadata_file_sha256"]
        persisted_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata_digest = persisted_metadata.pop("metadata_sha256")
        assert _json_sha256(persisted_metadata) == metadata_digest
        assert metadata_digest == entry["praxis_metadata_sha256"]
        expected_positions = {
            "A": _manual_exact_groups(validation_predictions, test_predictions),
            "B": _manual_exact_groups(test_predictions),
        }
        for scheme, grouping in groupings.items():
            observed_positions = tuple(
                group.member_positions for group in grouping.groups
            )
            assert observed_positions == expected_positions[scheme]
            assert tuple(group.member_tree_ids for group in grouping.groups) == tuple(
                tuple(tree_ids[position] for position in positions)
                for positions in expected_positions[scheme]
            )
            persisted_key = (
                "combined_grouping" if scheme == "A" else "test_grouping"
            )
            persisted_groups = persisted_metadata[persisted_key]["groups"]
            assert [group["signature_sha256"] for group in persisted_groups] == [
                group.signature_sha256 for group in grouping.groups
            ]
            assert [group["representative_tree_id"] for group in persisted_groups] == [
                group.representative_tree_id for group in grouping.groups
            ]
            assert [group["member_tree_ids"] for group in persisted_groups] == [
                list(group.member_tree_ids) for group in grouping.groups
            ]
            recreated = metric_helpers.group_prediction_signatures(
                grouping.scheme,
                test_predictions=test_predictions,
                validation_predictions=(
                    validation_predictions if scheme == "A" else None
                ),
                tree_ids=tree_ids,
            )
            assert recreated == grouping
            metric_helpers.assert_grouping_alignment(
                grouping,
                test_predictions=test_predictions,
                validation_predictions=(
                    validation_predictions if scheme == "A" else None
                ),
                tree_ids=tree_ids,
            )

            summary_row = summary[
                (summary["series"] == series) & (summary["scheme"] == scheme)
            ].iloc[0]
            assert int(summary_row["unique_function_count"]) == len(grouping.groups)
            assert int(summary_row["largest_equivalence_group_size"]) == max(
                len(group.member_positions) for group in grouping.groups
            )
            vote = metric_helpers.weighting_vote(
                grouping, test_predictions, tree_ids=tree_ids
            )
            scheme_dates = date_metrics[
                (date_metrics["series"] == series)
                & (date_metrics["scheme"] == scheme)
            ].reset_index(drop=True)
            assert len(scheme_dates) == test_predictions.shape[1]
            observed_dates = pd.DatetimeIndex(pd.to_datetime(scheme_dates["date"]))
            metric_helpers.assert_dates_unchanged(
                observed_dates, dates, label=f"{series} scheme {scheme} test dates"
            )
            np.testing.assert_allclose(
                scheme_dates["p_increase"].to_numpy(dtype=float),
                vote.p_increase,
                rtol=0.0,
                atol=1e-15,
            )
            np.testing.assert_allclose(
                scheme_dates["u"].to_numpy(dtype=float),
                vote.instability_u,
                rtol=0.0,
                atol=1e-15,
            )
            assert np.array_equal(
                scheme_dates["majority_prediction"].to_numpy(dtype=np.uint8),
                vote.majority_prediction,
            )
            assert np.array_equal(
                scheme_dates["unstable_u_gt_0_50"].astype(bool).to_numpy(),
                vote.unstable,
            )
            assert np.array_equal(
                scheme_dates["unanimous"].astype(bool).to_numpy(),
                vote.unanimous,
            )


def test_bootstrap_is_paired_and_accounts_for_every_requested_draw() -> None:
    frame = pd.read_csv(OUTPUT / "paired_block_bootstrap_ba_differences.csv")
    available = frame[frame["availability_status"] == "available"]
    assert (available["paired_same_indices_for_both_models"].astype(bool)).all()
    assert (available["requested_bootstrap_replicates"] == 2000).all()
    assert (
        available["valid_bootstrap_replicates"]
        + available["invalid_bootstrap_replicates"]
        == 2000
    ).all()
    for _, group in available.groupby("series"):
        assert group["sampled_indices_sha256"].nunique() == 1


def test_original_inputs_and_baseline_outputs_match_protocol_hashes() -> None:
    protocol = _protocol()
    for row in protocol["input_artifacts"]:
        assert _sha256(ROOT / row["path"]) == row["sha256"]
    for manifest in protocol["protected_original_artifact_manifests"].values():
        for path, expected in manifest.items():
            assert _sha256(ROOT / path) == expected


def test_original_split_dates_and_counts_remain_unchanged() -> None:
    expected = {
        "mhd_15m": {
            "root": ROOT / "outputs" / "pilot" / "data",
            "counts": (1145, 360, 352),
            "starts": ("1992-09-01", "2003-12-18", "2008-03-26"),
            "ends": ("2003-10-24", "2008-02-24", "2010-01-05"),
        },
        "mhd_24m": {
            "root": ROOT / "outputs" / "mhd_24m" / "praxis_epsilon001" / "data",
            "counts": (1688, 533, 533),
            "starts": ("2010-03-20", "2019-06-02", "2021-08-13"),
            "ends": ("2019-05-02", "2021-07-13", "2023-03-15"),
        },
    }
    for state in expected.values():
        for position, split in enumerate(("train", "validation", "test")):
            frame = pd.read_csv(state["root"] / f"features_{split}.csv", usecols=["timestamp"])
            dates = pd.to_datetime(frame["timestamp"])
            assert len(dates) == state["counts"][position]
            assert str(dates.iloc[0].date()) == state["starts"][position]
            assert str(dates.iloc[-1].date()) == state["ends"][position]


def test_primary_series_inventory_records_ranges_sources_and_absences() -> None:
    frame = pd.read_csv(OUTPUT / "primary_series_artifact_inventory.csv")
    required = {
        "prepared_dataset",
        "train_label_source",
        "validation_label_source",
        "test_label_source",
        "train_count",
        "train_start",
        "train_end",
        "validation_count",
        "validation_start",
        "validation_end",
        "test_count",
        "test_start",
        "test_end",
        "eligible_extracted_metadata_source",
        "objective_values_source",
        "validation_prediction_arrays",
        "test_prediction_arrays",
        "original_combined_function_signatures",
        "original_full_set_u",
        "original_majority_predictions",
        "original_reported_metrics",
    }
    assert required.issubset(frame.columns)
    available = frame[frame["availability_status"] == "available"]
    assert set(available["series"]) == set(MHD_SERIES)
    assert available["test_label_source"].str.contains(
        "values not read during develop-freeze", regex=False
    ).all()
    assert available["validation_prediction_arrays"].str.contains(
        "not present in this checkout", regex=False
    ).all()


def test_seed_sensitivity_is_not_misreported_as_an_experiment() -> None:
    frame = pd.read_csv(OUTPUT / "praxis_seed_sensitivity.csv")
    assert set(frame["series"]) == {"mhd_24m"}
    assert set(frame["seed"]) == {7, 42, 101}
    assert (frame["fit_exposes_seed"] == False).all()  # noqa: E712
    assert frame.loc[frame["seed"] != 42, "status"].str.startswith("NOT RUN").all()


def test_pal_absence_is_explicit_and_not_a_pass() -> None:
    inventory = pd.read_csv(OUTPUT / "primary_series_artifact_inventory.csv")
    row = inventory[inventory["series"] == "pal_12m"].iloc[0]
    assert row["availability_status"] == "NOT RUN — PAL INPUT/ARTIFACT MISSING"


@pytest.mark.skip(reason="UNAVAILABLE_ARTIFACT_BOUND: exact PAL input/artifacts absent")
def test_pal_primary_robustness_outputs() -> None:
    """Unavailable by design; this skipped node must never be counted as passed."""
