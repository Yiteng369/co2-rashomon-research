from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "robustness_revision_pal"
PAL_ARTIFACT = ROOT / "outputs" / "pallas" / "praxis_epsilon003"

PROTOCOL = OUTPUT / "robustness_revision_protocol_pal_v2.yaml"
PROTOCOL_SHA = OUTPUT / "robustness_revision_protocol_pal_v2.sha256"
MEMBERSHIP = OUTPUT / "validation_competence_membership_freeze_pal_v2.yaml"
MEMBERSHIP_SHA = OUTPUT / "validation_competence_membership_freeze_pal_v2.sha256"
MODEL_SELECTION = OUTPUT / "pal_model_selection_freeze.json"
MODEL_SELECTION_SHA = OUTPUT / "pal_model_selection_freeze.sha256"
PRELABEL_MANIFEST = OUTPUT / "prelabel_prediction_manifest_pal.json"
PRELABEL_MANIFEST_SHA = OUTPUT / "prelabel_prediction_manifest_pal.sha256"
EVALUATION_MANIFEST = OUTPUT / "evaluation_result_manifest_pal.json"
EVALUATION_MANIFEST_SHA = OUTPUT / "evaluation_result_manifest_pal.sha256"
CACHE = OUTPUT / "cache" / "pal_12m_prelabel_predictions.npz"
PRAXIS_METADATA = OUTPUT / "cache" / "pal_12m_praxis_metadata.json"

TREE_PERFORMANCE = OUTPUT / "tree_validation_performance_pal.csv"
VALIDATION_SUMMARY = OUTPUT / "validation_performance_summary_pal.csv"
MODEL_ADEQUACY = OUTPUT / "model_adequacy_summary_pal.csv"
COMPETENCE_SUMMARY = OUTPUT / "validation_only_competence_curve_pal.csv"
COMPETENCE_DATES = OUTPUT / "validation_only_date_metrics_pal.csv"
WEIGHTING_SUMMARY = OUTPUT / "weighting_sensitivity_summary_pal.csv"
WEIGHTING_DATES = OUTPUT / "weighting_sensitivity_date_metrics_pal.csv"
BOOTSTRAP = OUTPUT / "paired_block_bootstrap_ba_differences_pal.csv"
BASELINE_CHECK = OUTPUT / "baseline_reproduction_check_pal.csv"
ARTIFACT_INVENTORY = OUTPUT / "pal_artifact_inventory.csv"
TEST_ACCOUNTING = OUTPUT / "test_accounting_pal.csv"
REPORT = OUTPUT / "robustness_revision_pal_report.md"

sys.path.insert(0, str(ROOT / "scripts"))

import pal_robustness_models as model_helpers  # noqa: E402
import pal_robustness_praxis as praxis_helpers  # noqa: E402
import robustness_revision_metrics as metric_helpers  # noqa: E402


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
EXPECTED_COMPARISONS = {
    "01_rf_vs_full_vote",
    "02_gb_vs_full_vote",
    "03_logistic_vs_full_vote",
    "04_cart_vs_full_vote",
    "05_praxis_min_vs_full_vote",
    "06_best_flexible_vs_praxis_min",
}
EXPECTED_RESULT_FILES = {
    "results/robustness_revision_pal/tree_validation_performance_pal.csv",
    "results/robustness_revision_pal/validation_performance_summary_pal.csv",
    "results/robustness_revision_pal/pal_artifact_inventory.csv",
    "results/robustness_revision_pal/model_adequacy_summary_pal.csv",
    "results/robustness_revision_pal/validation_only_competence_curve_pal.csv",
    "results/robustness_revision_pal/validation_only_date_metrics_pal.csv",
    "results/robustness_revision_pal/weighting_sensitivity_summary_pal.csv",
    "results/robustness_revision_pal/weighting_sensitivity_date_metrics_pal.csv",
    "results/robustness_revision_pal/paired_block_bootstrap_ba_differences_pal.csv",
    "results/robustness_revision_pal/baseline_reproduction_check_pal.csv",
    "results/robustness_revision_pal/prelabel_prediction_manifest_pal.json",
    "results/robustness_revision_pal/prelabel_prediction_manifest_pal.sha256",
    "results/robustness_revision_pal/cache/pal_12m_prelabel_predictions.npz",
    "results/robustness_revision_pal/cache/pal_12m_praxis_metadata.json",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sidecar(path: Path) -> str:
    fields = path.read_text(encoding="utf-8").strip().split()
    assert fields and len(fields[0]) == 64
    return fields[0]


def _as_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() == "true"


def _assert_close(observed: Any, expected: Any, *, atol: float = 1e-12) -> None:
    assert float(observed) == pytest.approx(float(expected), rel=0.0, abs=atol)


def _protocol() -> dict[str, Any]:
    assert PROTOCOL.is_file()
    assert PROTOCOL_SHA.is_file()
    assert _sha256(PROTOCOL) == _sidecar(PROTOCOL_SHA)
    document = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    return document


def _membership() -> dict[str, Any]:
    assert MEMBERSHIP.is_file()
    assert MEMBERSHIP_SHA.is_file()
    assert _sha256(MEMBERSHIP) == _sidecar(MEMBERSHIP_SHA)
    document = yaml.safe_load(MEMBERSHIP.read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    return document


def _validation_state() -> praxis_helpers.FrozenPALValidationState:
    membership = _membership()
    payload = membership["frozen_state"]
    assert isinstance(payload, dict)
    state = praxis_helpers.frozen_pal_validation_state_from_dict(payload)
    assert membership["frozen_state_sha256"] == state.freeze_sha256
    return state


def _prelabel_manifest() -> dict[str, Any]:
    assert PRELABEL_MANIFEST.is_file()
    assert PRELABEL_MANIFEST_SHA.is_file()
    assert _sha256(PRELABEL_MANIFEST) == _sidecar(PRELABEL_MANIFEST_SHA)
    document = json.loads(PRELABEL_MANIFEST.read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    return document


def _evaluation_manifest() -> dict[str, Any]:
    assert EVALUATION_MANIFEST.is_file()
    assert EVALUATION_MANIFEST_SHA.is_file()
    assert _sha256(EVALUATION_MANIFEST) == _sidecar(EVALUATION_MANIFEST_SHA)
    document = json.loads(EVALUATION_MANIFEST.read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    return document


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
        key = tuple(matrix[position].tobytes() for matrix in matrices)
        groups.setdefault(key, []).append(position)
    return tuple(tuple(group) for group in groups.values())


def _vote_summary(vote: metric_helpers.VoteStatistics) -> dict[str, float]:
    return {
        "mean_u": float(np.mean(vote.instability_u)),
        "median_u": float(np.median(vote.instability_u)),
        "fraction_u_gt_0_50": float(np.mean(vote.instability_u > 0.50)),
        "unanimous_date_fraction": float(np.mean(vote.unanimous)),
    }


def test_pal_protocol_is_hashed_pretest_and_locks_the_completed_methodology() -> None:
    protocol = _protocol()
    assert protocol["status"] == "frozen_pretest"
    assert protocol["schema_version"] == "robustness-revision-pal-v2"
    assert protocol["scope"]["series"] == "PAL 12 m primary"
    assert protocol["mhd_prior"]["classification"] == "B. QUALIFIED SUPPORT"
    assert protocol["mhd_prior"]["recalculation_authorized"] is False
    assert set(protocol["scope"]["excluded"]) >= {
        "CRP",
        "MLH",
        "CBW",
        "ZSF",
    }

    competence = protocol["competence"]
    assert competence["deltas"] == [0.01, 0.02, 0.03]
    assert "validation" in competence["membership_inputs"].lower()
    assert "test" not in competence["membership_inputs"].lower()
    assert protocol["vote_metrics"]["unstable"] == "strict U > 0.50"
    assert protocol["bootstrap"]["block_days"] == 30
    assert protocol["bootstrap"]["replicates"] == 2_000
    assert protocol["bootstrap"]["seed"] == 42
    assert protocol["classification_rules"]["material_ba"] == 0.020
    lineage = protocol["recovery_lineage"]
    assert lineage["status"] == "aborted_pretest_validation_serialization_guard"
    assert lineage["stage_a_model_selection_persisted"] is True
    assert lineage[
        "praxis_validation_computations_executed_but_not_persisted"
    ] is True
    assert lineage["membership_freeze_created"] is False
    assert lineage["test_predictions_accessed"] is False
    assert lineage["test_labels_accessed"] is False
    abort_note = ROOT / lineage["tracked_abort_note"]["path"]
    assert abort_note.is_file()
    assert _sha256(abort_note) == lineage["tracked_abort_note"]["sha256"]
    aborted_root = ROOT / lineage["path"]
    for name, expected in lineage["full_file_sha256"].items():
        assert _sha256(aborted_root / name) == expected
    assert lineage["v2_methodology_change"] == "none; serialization representation only"
    assert lineage["v2_selection_policy"] == (
        "inherit exact v1 Stage-A selection without refit"
    )

    barrier = protocol["test_access_barrier"]
    assert barrier["protocol_frozen_before_test_prediction"] is True
    assert barrier["validation_membership_frozen_before_test_prediction"] is True
    assert barrier["all_prelabel_predictions_persisted_and_hashed_before_label_loader"] is True
    assert protocol["praxis"]["extraction"] == (
        "deterministic distributed indices; not random and not complete"
    )
    assert protocol["praxis"]["formal_eligible_trees"] == 13_839
    assert protocol["praxis"]["extracted_trees"] == 10_000


def test_exact_pal_provenance_and_recursive_primary_freeze_are_verified() -> None:
    protocol = _protocol()
    identity = protocol["scientific_identity"]
    assert identity["station"] == "Pallas / PAL"
    assert float(identity["sampling_height_m"]) == 12.0
    assert identity["substance"] == "CO2"
    assert identity["product"] == "European ObsPack 2026.2"
    assert identity["accepted_flags"] == ["R", "U", "O"]
    assert "1998-07-01T15:00Z" in identity["coverage"]
    assert "2026-04-08T23:00Z" in identity["coverage"]
    assert identity["raw_sha256"] == (
        "9d226e3a6f96f9a22defdcf341cd0c7f3900fbd2bb90369daaf92bc0a35cd9b8"
    )
    assert all(row["provenance_status"] == "HASH_MATCH" for row in protocol["recovery_provenance"])

    freeze_path = ROOT / "outputs" / "pallas" / "primary_result_freeze.json"
    source_freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    verification = protocol["primary_result_freeze"]
    assert verification["path"] == "outputs/pallas/primary_result_freeze.json"
    assert verification["sha256"] == _sha256(freeze_path)
    assert verification["sha256_by_path"] == source_freeze["sha256_by_path"]
    assert verification["entry_count"] == len(source_freeze["sha256_by_path"])
    assert verification["all_entries_verified"] is True
    for relative, expected in verification["sha256_by_path"].items():
        path = ROOT / relative
        assert path.is_file(), relative
        assert _sha256(path) == expected

    inventory = pd.read_csv(ARTIFACT_INVENTORY)
    required = {
        "record_type",
        "asset",
        "source_path",
        "destination_path",
        "expected_sha256",
        "actual_sha256",
        "provenance_status",
        "split",
        "row_count",
        "date_start",
        "date_end",
        "class_counts_json",
    }
    assert required.issubset(inventory.columns)
    recovered = inventory[inventory["record_type"] == "recovered_asset"]
    assert len(recovered) == 4
    assert set(recovered["provenance_status"]) == {"HASH_MATCH"}
    assert (recovered["actual_sha256"] == recovered["expected_sha256"]).all()
    partitions = inventory[inventory["split"].isin(["train", "validation", "test"])]
    expected_partitions = {
        "train": (3_138, "1998-09-06", "2018-05-07"),
        "validation": (1_020, "2018-07-04", "2022-12-21"),
        "test": (1_016, "2023-01-21", "2026-04-07"),
    }
    for split, (count, start, end) in expected_partitions.items():
        row = partitions[partitions["split"] == split].iloc[0]
        assert int(row["row_count"]) == count
        assert row["date_start"] == start
        assert row["date_end"] == end
        if split == "test":
            assert row["record_type"] == "frozen_test_partition_metadata_only"
            assert row["class_counts_json"] == "NOT PARSED BEFORE EVALUATION"


def test_protocol_freezes_every_input_code_file_and_completed_mhd_result() -> None:
    protocol = _protocol()
    for row in protocol["input_artifacts"]:
        path = ROOT / row["path"]
        assert path.is_file(), row["path"]
        assert _sha256(path) == row["actual_sha256"] == row["expected_sha256"]
    for relative, expected in protocol["software"]["code_sha256"].items():
        assert _sha256(ROOT / relative) == expected
    protected = protocol["protected_manifests"]
    assert set(protected) == {
        "model_adequacy_mhd24",
        "predictive_performance_revision",
        "robustness_revision",
        "historical_pallas",
    }
    for manifest in protected.values():
        for relative, expected in manifest.items():
            assert _sha256(ROOT / relative) == expected


def test_validation_membership_and_model_selection_are_immutable_and_pretest() -> None:
    protocol = _protocol()
    membership = _membership()
    state = _validation_state()

    assert membership["status"] == "frozen_validation_only_pretest"
    assert membership["schema_version"] == "robustness-revision-pal-v2"
    assert membership["protocol_sha256"] == _sidecar(PROTOCOL_SHA)
    assert membership["test_predictions_accessed"] is False
    assert membership["test_labels_accessed"] is False
    assert membership["membership_inputs"] == (
        "PAL validation labels and individual-tree validation predictions only"
    )
    assert membership["frozen_state_sha256"] == state.freeze_sha256

    selection_sha = _sidecar(MODEL_SELECTION_SHA)
    assert _sha256(MODEL_SELECTION) == selection_sha
    selection = model_helpers.load_frozen_stage_a_selection(
        MODEL_SELECTION,
        expected_sha256=selection_sha,
    )
    assert selection["selection_used_training_and_validation_only"] is True
    assert selection["test_predictors_accessed"] is False
    assert selection["test_labels_accessed"] is False
    assert selection["recovery_lineage"]["selection_reused_without_refit"] is True
    assert selection["recovery_lineage"][
        "validation_results_not_used_to_change_methodology"
    ] is True
    assert membership["model_selection_sha256"] == selection_sha

    assert state.selected_tree_ids == praxis_helpers.PAL_DISTRIBUTED_TREE_IDS
    assert len(state.selected_tree_ids) == 10_000
    assert state.counts.eligible_tree_count == 13_839
    assert state.extraction_statement == (
        "deterministic distributed extraction of 10000 model indices from 13839 "
        "eligible trees; not a uniform sample and not a complete extraction"
    )


def test_tree_validation_table_summary_and_membership_reconstruct_exactly() -> None:
    membership = _membership()
    state = _validation_state()
    table = pd.read_csv(TREE_PERFORMANCE)
    summary = pd.read_csv(VALIDATION_SUMMARY)

    assert len(table) == 10_000
    assert set(table["series"]) == {"pal_12m"}
    assert table["sample_position"].tolist() == list(range(10_000))
    assert tuple(table["praxis_tree_index"].astype(int)) == state.selected_tree_ids
    assert tuple(table["objective"].astype(int)) == tuple(
        record.objective for record in state.tree_records
    )
    assert table["validation_prediction_sha256"].tolist() == [
        record.validation_prediction_sha256 for record in state.tree_records
    ]
    scores = np.asarray(table["validation_balanced_accuracy"], dtype=float)
    np.testing.assert_allclose(
        scores,
        state.competence.tree_validation_balanced_accuracy,
        rtol=0.0,
        atol=1e-15,
    )

    row = summary.iloc[0]
    assert row["series"] == "pal_12m"
    assert int(row["formal_eligible_tree_count"]) == 13_839
    assert int(row["extracted_tree_count"]) == 10_000
    assert int(row["validation_distinct_prediction_signatures"]) == len(
        state.validation_signature_groups
    )
    _assert_close(row["validation_ba_mean"], np.mean(scores))
    _assert_close(row["validation_ba_median"], np.median(scores))
    _assert_close(row["validation_ba_population_sd"], np.std(scores, ddof=0))
    _assert_close(row["validation_ba_minimum"], np.min(scores))
    _assert_close(row["validation_ba_maximum"], np.max(scores))
    quantiles = np.quantile(scores, [0.05, 0.25, 0.75, 0.95], method="linear")
    for name, value in zip(("p05", "p25", "p75", "p95"), quantiles, strict=True):
        _assert_close(row[f"validation_ba_{name}"], value)

    assert membership["frozen_state_sha256"] == state.freeze_sha256
    assert state.competence.tree_ids == state.selected_tree_ids
    assert state.competence.deltas == (0.01, 0.02, 0.03)
    metric_helpers.assert_nested_competence_subsets(state.competence)
    for frozen in state.competence.subsets:
        positions = tuple(
            position
            for position, score in enumerate(scores)
            if score >= state.competence.best_validation_balanced_accuracy - frozen.delta - 1e-12
        )
        assert frozen.member_positions == positions
        assert frozen.member_tree_ids == tuple(state.selected_tree_ids[pos] for pos in positions)
        assert frozen.retained_tree_count == len(positions)


def test_prelabel_cache_is_hashed_contains_no_labels_and_precedes_label_access() -> None:
    protocol = _protocol()
    membership = _membership()
    manifest = _prelabel_manifest()
    evaluation = _evaluation_manifest()

    assert manifest["schema_version"] == "robustness-revision-pal-v2"
    assert manifest["protocol_sha256"] == _sidecar(PROTOCOL_SHA)
    assert manifest["membership_freeze_sha256"] == _sidecar(MEMBERSHIP_SHA)
    assert manifest["test_labels_loaded_before_manifest"] is False
    assert manifest["contains_test_labels"] is False
    entry = manifest["series"]["pal_12m"]
    assert ROOT / entry["path"] == CACHE
    assert _sha256(CACHE) == entry["file_sha256"]
    assert ROOT / entry["praxis_metadata_path"] == PRAXIS_METADATA
    assert _sha256(PRAXIS_METADATA) == entry["praxis_metadata_file_sha256"]

    with np.load(CACHE, allow_pickle=False) as cache:
        names = set(cache.files)
        forbidden = ("label", "target", "truth", "y_test")
        assert not any(token in name.lower() for token in forbidden for name in names)
        assert {
            "test_dates_ns",
            "validation_tree_predictions",
            "test_tree_predictions",
        }.issubset(names)
        assert cache["validation_tree_predictions"].shape == (10_000, 1_020)
        assert cache["test_tree_predictions"].shape == (10_000, 1_016)
        for name in names:
            assert entry["array_sha256"][name] == metric_helpers.array_sha256(cache[name])
            assert entry["array_shapes"][name] == list(cache[name].shape)

    access = evaluation["test_access_audit"]
    assert access["protocol_verified_before_test_predictors"] is True
    assert access["membership_verified_before_test_predictors"] is True
    assert access["all_prelabel_predictions_persisted_before_test_labels"] is True
    assert access["prelabel_manifest_sha256_verified_before_test_labels"] is True
    assert access["test_labels_loaded_after_prelabel_manifest"] is True
    assert access["prelabel_manifest_sha256"] == _sidecar(PRELABEL_MANIFEST_SHA)
    assert protocol["test_access_barrier"][
        "test_labels_loaded_only_after_all_prelabel_predictions_are_persisted_and_hashed"
    ]
    assert membership["test_labels_accessed"] is False


def test_model_adequacy_has_exactly_eight_locked_models_and_no_test_selection() -> None:
    frame = pd.read_csv(MODEL_ADEQUACY)
    required = {
        "series",
        "model",
        "training_selection_procedure",
        "representation",
        "selected_hyperparameters_json",
        "selected_threshold",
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
    assert required.issubset(frame.columns)
    assert len(frame) == 8
    assert set(frame["series"]) == {"pal_12m"}
    assert set(frame["model"]) == EXPECTED_MODELS
    assert not frame.duplicated(["series", "model"]).any()
    metric_columns = [
        f"{split}_{name}"
        for split in ("validation", "test")
        for name in ("accuracy", "balanced_accuracy", "f1", "mcc")
    ]
    assert frame[metric_columns].notna().all().all()
    assert frame["training_selection_procedure"].astype(str).str.len().gt(0).all()
    assert frame["selected_hyperparameters_json"].map(
        lambda value: isinstance(json.loads(value), dict)
    ).all()
    assert not frame["test_labels_used_for_selection"].map(_as_bool).any()
    assert not frame["theoretical_ceiling_claim"].map(_as_bool).any()

    selection = json.loads(MODEL_SELECTION.read_text(encoding="utf-8"))
    best = selection["best_validation_selected_flexible_for_bootstrap"]
    assert best in {"random_forest", "gradient_boosting"}
    validation_ba = frame.set_index("model")["validation_balanced_accuracy"]
    expected_best = max(
        ("random_forest", "gradient_boosting"),
        key=lambda name: (
            float(validation_ba[name]),
            name == "random_forest",
        ),
    )
    assert best == expected_best


def test_weighting_a_b_c_reconstructs_exact_groups_votes_and_historical_a() -> None:
    state = _validation_state()
    summary = pd.read_csv(WEIGHTING_SUMMARY)
    dates = pd.read_csv(WEIGHTING_DATES)
    with np.load(CACHE, allow_pickle=False) as cache:
        validation_predictions = cache["validation_tree_predictions"]
        test_predictions = cache["test_tree_predictions"]
        test_dates = pd.to_datetime(cache["test_dates_ns"])
    tree_ids = state.selected_tree_ids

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
        "C": metric_helpers.group_prediction_signatures(
            metric_helpers.EQUAL_TREE_SCHEME,
            test_predictions=test_predictions,
            tree_ids=tree_ids,
        ),
    }
    assert set(summary["scheme"]) == {"A", "B", "C"}
    assert len(summary) == 3

    manual = {
        "A": _manual_exact_groups(validation_predictions, test_predictions),
        "B": _manual_exact_groups(test_predictions),
        "C": tuple((position,) for position in range(10_000)),
    }
    for scheme, grouping in groupings.items():
        assert tuple(group.member_positions for group in grouping.groups) == manual[scheme]
        metric_helpers.assert_grouping_alignment(
            grouping,
            validation_predictions=(validation_predictions if scheme == "A" else None),
            test_predictions=test_predictions,
            tree_ids=tree_ids,
        )
        row = summary[summary["scheme"] == scheme].iloc[0]
        assert int(row["extracted_tree_count"]) == 10_000
        expected_units = 10_000 if scheme == "C" else len(grouping.groups)
        assert int(row["voting_unit_count"]) == expected_units
        assert int(row["largest_equivalence_group_size"]) == max(
            len(group.member_positions) for group in grouping.groups
        )
        vote = metric_helpers.weighting_vote(grouping, test_predictions, tree_ids=tree_ids)
        values = _vote_summary(vote)
        for name, value in values.items():
            _assert_close(row[name], value, atol=1e-15)
        observed = dates[dates["scheme"] == scheme].reset_index(drop=True)
        assert len(observed) == 1_016
        assert pd.DatetimeIndex(pd.to_datetime(observed["date"])).equals(
            pd.DatetimeIndex(test_dates).normalize()
        )
        np.testing.assert_allclose(
            observed["positive_vote_fraction"], vote.p_increase, atol=1e-15
        )
        np.testing.assert_allclose(
            observed["instability_u"], vote.instability_u, atol=1e-15
        )
        assert np.array_equal(
            observed["majority_prediction"].to_numpy(dtype=np.uint8),
            vote.majority_prediction,
        )

    scheme_c = summary[summary["scheme"] == "C"].iloc[0]
    assert _as_bool(scheme_c["pal_subset_caveat"])
    assert "not a probability distribution over all 13839 eligible trees" in str(
        scheme_c["weighting_scope_statement"]
    ).lower()

    historical = pd.read_csv(
        PAL_ARTIFACT / "functional_equivalence_groups.csv",
        usecols=["representative_tree_id", "member_tree_ids"],
    )
    historical_groups = tuple(
        tuple(int(value) for value in json.loads(value))
        for value in historical["member_tree_ids"]
    )
    recreated_groups = tuple(group.member_tree_ids for group in groupings["A"].groups)
    assert recreated_groups == historical_groups
    assert len(recreated_groups) == 2_171
    assert max(map(len, recreated_groups)) == 945


def test_validation_only_competence_curve_reconstructs_exactly_after_freeze() -> None:
    state = _validation_state()
    summary = pd.read_csv(COMPETENCE_SUMMARY)
    dates = pd.read_csv(COMPETENCE_DATES)
    y_validation = pd.read_csv(
        PAL_ARTIFACT / "data" / "features_validation.csv",
        usecols=["target"],
    )["target"].to_numpy(dtype=np.uint8)
    with np.load(CACHE, allow_pickle=False) as cache:
        validation_predictions = cache["validation_tree_predictions"]
        test_predictions = cache["test_tree_predictions"]
        test_dates = pd.to_datetime(cache["test_dates_ns"])

    recreated = metric_helpers.freeze_validation_competence(
        y_validation,
        validation_predictions,
        tree_ids=state.selected_tree_ids,
        series_id="pal_12m",
    )
    metric_helpers.assert_nested_competence_subsets(recreated)
    assert recreated == state.competence
    assert set(summary["delta"].astype(float)) == {0.01, 0.02, 0.03}
    assert len(summary) == 3
    applied = metric_helpers.apply_frozen_competence_to_test_predictions(
        recreated,
        test_predictions,
        tree_ids=state.selected_tree_ids,
    )
    for subset, result in zip(
        recreated.subsets,
        applied.subsets,
        strict=True,
    ):
        row = summary[np.isclose(summary["delta"], subset.delta)].iloc[0]
        assert int(row["retained_tree_count"]) == subset.retained_tree_count
        assert int(row["unique_test_function_count"]) == len(
            result.test_signature_grouping.groups
        )
        values = _vote_summary(result.vote)
        for name, value in values.items():
            _assert_close(row[name], value, atol=1e-15)
        assert not _as_bool(row["membership_used_test_information"])
        observed = dates[np.isclose(dates["delta"], subset.delta)].reset_index(drop=True)
        assert len(observed) == 1_016
        assert pd.DatetimeIndex(pd.to_datetime(observed["date"])).equals(
            pd.DatetimeIndex(test_dates).normalize()
        )
        np.testing.assert_allclose(
            observed["instability_u"], result.vote.instability_u, atol=1e-15
        )
        assert np.array_equal(
            observed["majority_prediction"].to_numpy(dtype=np.uint8),
            result.vote.majority_prediction,
        )


def test_u_threshold_unanimity_and_date_alignment_hold_for_all_outputs() -> None:
    expected_dates = pd.read_csv(
        PAL_ARTIFACT / "data" / "features_test.csv",
        usecols=["timestamp"],
        parse_dates=["timestamp"],
    )["timestamp"]
    for path, keys in (
        (WEIGHTING_DATES, ("scheme",)),
        (COMPETENCE_DATES, ("delta",)),
    ):
        frame = pd.read_csv(path)
        assert frame["instability_u"].between(0.0, 1.0, inclusive="both").all()
        unanimous = frame["unanimous"].map(_as_bool)
        assert np.allclose(
            frame.loc[unanimous, "instability_u"], 0.0, rtol=0.0, atol=1e-15
        )
        unstable = frame["unstable_u_gt_0_50"].map(_as_bool)
        assert np.array_equal(
            unstable.to_numpy(), (frame["instability_u"] > 0.50).to_numpy()
        )
        for _, group in frame.groupby(list(keys)):
            assert pd.DatetimeIndex(pd.to_datetime(group["date"])).equals(
                pd.DatetimeIndex(expected_dates).normalize()
            )


def test_original_pal_baseline_is_compared_exactly_not_forced_to_match() -> None:
    check = pd.read_csv(BASELINE_CHECK)
    assert len(check) == 1
    row = check.iloc[0]
    required = {
        "dataset_identity_verified",
        "train_count",
        "validation_count",
        "test_count",
        "formal_eligible_tree_count",
        "extracted_tree_count",
        "historical_combined_function_count",
        "observed_combined_function_count",
        "historical_vote_balanced_accuracy",
        "observed_vote_balanced_accuracy",
        "maximum_absolute_positive_vote_fraction_difference",
        "maximum_absolute_u_difference",
        "majority_prediction_agreement",
        "test_label_agreement",
        "baseline_exactly_reproduced",
        "discrepancy_statement",
    }
    assert required.issubset(check.columns)
    assert _as_bool(row["dataset_identity_verified"])
    assert (int(row["train_count"]), int(row["validation_count"]), int(row["test_count"])) == (
        3_138,
        1_020,
        1_016,
    )
    assert int(row["formal_eligible_tree_count"]) == 13_839
    assert int(row["extracted_tree_count"]) == 10_000
    assert int(row["historical_combined_function_count"]) == 2_171

    historical = pd.read_csv(
        PAL_ARTIFACT / "test_point_instability_function_weighted_full.csv",
        usecols=[
            "date",
            "true_label",
            "majority_prediction",
            "positive_vote_fraction",
            "instability_score",
        ],
    )
    observed = pd.read_csv(WEIGHTING_DATES)
    observed = observed[observed["scheme"] == "A"].reset_index(drop=True)
    assert historical["date"].tolist() == observed["date"].tolist()
    vote_difference = np.max(
        np.abs(
            historical["positive_vote_fraction"]
            - observed["positive_vote_fraction"]
        )
    )
    u_difference = np.max(
        np.abs(historical["instability_score"] - observed["instability_u"])
    )
    agreement = np.mean(
        historical["majority_prediction"].to_numpy(dtype=np.uint8)
        == observed["majority_prediction"].to_numpy(dtype=np.uint8)
    )
    label_agreement = np.mean(
        historical["true_label"].to_numpy(dtype=np.uint8)
        == observed["true_label"].to_numpy(dtype=np.uint8)
    )
    _assert_close(row["maximum_absolute_positive_vote_fraction_difference"], vote_difference)
    _assert_close(row["maximum_absolute_u_difference"], u_difference)
    _assert_close(row["majority_prediction_agreement"], agreement)
    _assert_close(row["test_label_agreement"], label_agreement)
    expected_exact = bool(
        int(row["observed_combined_function_count"]) == 2_171
        and vote_difference <= 1e-12
        and u_difference <= 1e-12
        and agreement == 1.0
        and label_agreement == 1.0
    )
    assert _as_bool(row["baseline_exactly_reproduced"]) == expected_exact
    assert str(row["discrepancy_statement"]).strip()


def test_paired_bootstrap_has_six_fixed_pairs_one_plan_and_exact_accounting() -> None:
    frame = pd.read_csv(BOOTSTRAP)
    assert len(frame) == 6
    assert set(frame["series"]) == {"pal_12m"}
    assert set(frame["comparison_id"]) == EXPECTED_COMPARISONS
    assert frame["paired_same_indices_for_both_models"].map(_as_bool).all()
    assert (frame["block_days"] == 30).all()
    assert (frame["requested_bootstrap_replicates"] == 2_000).all()
    assert (
        frame["valid_bootstrap_replicates"]
        + frame["invalid_bootstrap_replicates"]
        == 2_000
    ).all()
    assert frame["sampled_indices_sha256"].nunique() == 1
    assert frame["seed"].nunique() == 1
    assert int(frame["seed"].iloc[0]) == 42
    for row in frame.to_dict(orient="records"):
        expected_clear = bool(
            float(row["observed_delta_balanced_accuracy"]) >= 0.020
            and float(row["confidence_interval_2_5"]) > 0.0
        )
        assert _as_bool(row["clear_material_advantage"]) == expected_clear
    best_row = frame[frame["comparison_id"] == "06_best_flexible_vs_praxis_min"].iloc[0]
    selection = json.loads(MODEL_SELECTION.read_text(encoding="utf-8"))
    assert best_row["model_a"] == selection[
        "best_validation_selected_flexible_for_bootstrap"
    ]


def test_evaluation_manifest_freezes_every_scientific_report_input() -> None:
    manifest = _evaluation_manifest()
    assert manifest["status"] == "evaluation_complete_before_report"
    assert manifest["schema_version"] == "robustness-revision-pal-v2"
    assert manifest["protocol_sha256"] == _sidecar(PROTOCOL_SHA)
    assert manifest["membership_freeze_sha256"] == _sidecar(MEMBERSHIP_SHA)
    paths = {row["path"] for row in manifest["artifacts"]}
    assert EXPECTED_RESULT_FILES.issubset(paths)
    for row in manifest["artifacts"]:
        path = ROOT / row["path"]
        assert path.is_file(), row["path"]
        assert _sha256(path) == row["sha256"]


def _expected_overall_classification() -> str:
    baseline = pd.read_csv(BASELINE_CHECK).iloc[0]
    bootstrap = pd.read_csv(BOOTSTRAP)
    competence = pd.read_csv(COMPETENCE_SUMMARY)
    weighting = pd.read_csv(WEIGHTING_SUMMARY)
    primary_flexible = bootstrap[
        bootstrap["comparison_id"].isin(
            {"01_rf_vs_full_vote", "02_gb_vs_full_vote"}
        )
    ]
    clear_advantage = primary_flexible["clear_material_advantage"].map(_as_bool).any()
    wide_collapse = competence[competence["delta"].isin([0.02, 0.03])][
        "multiplicity_collapsed"
    ].map(_as_bool).any()
    weighting_collapse = weighting[weighting["scheme"].isin(["B", "C"])][
        "multiplicity_collapsed"
    ].map(_as_bool).any()
    if (
        not _as_bool(baseline["baseline_exactly_reproduced"])
        or clear_advantage
        or wide_collapse
        or weighting_collapse
    ):
        return "C. SUBSTANTIAL METHODOLOGICAL CONCERN"
    # The completed MHD package is immutably B, so PAL cannot promote the
    # combined classification to A.
    return "B. QUALIFIED SUPPORT"


def test_final_report_classification_and_test_accounting_when_published() -> None:
    # The focused suite is intentionally run before the report command so its
    # JUnit XML can be an input to the report.  In that valid intermediate
    # state both final files must be absent.  A post-report rerun validates them.
    if not REPORT.exists() and not TEST_ACCOUNTING.exists():
        return
    assert REPORT.is_file()
    assert TEST_ACCOUNTING.is_file()
    report = REPORT.read_text(encoding="utf-8")
    expected = _expected_overall_classification()
    assert f"**{expected}**" in report
    for question in (
        "exact PAL dataset",
        "original PAL baseline",
        "flexible model",
        "validation BA",
        "delta=0.01",
        "test-only deduplication",
        "equal-tree weighting",
        "paired bootstrap",
        "overall classification",
    ):
        assert question.lower() in report.lower()
    assert "deterministic distributed extraction" in report.lower()
    assert "not a uniform sample" in report.lower()
    assert "not a probability distribution over all 13,839 eligible trees" in report.lower()
    assert "merge into main" not in report.lower()

    accounting = pd.read_csv(TEST_ACCOUNTING)
    assert set(accounting["suite"]) == {"focused_pal_robustness", "compatible_existing"}
    required = {
        "tests",
        "passed",
        "failed",
        "skipped",
        "unavailable_artifact_bound",
        "errors",
        "raw_pytest_failures",
        "raw_pytest_errors",
        "raw_pytest_skipped",
    }
    assert required.issubset(accounting.columns)
    assert (accounting["failed"] == 0).all()
    assert (accounting["errors"] == 0).all()
    assert (
        accounting["passed"]
        + accounting["failed"]
        + accounting["skipped"]
        + accounting["unavailable_artifact_bound"]
        + accounting["errors"]
        == accounting["tests"]
    ).all()
    assert (accounting["unavailable_artifact_bound"] >= 0).all()
