from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from co2_rashomon.errors import DataValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from robustness_revision_metrics import (  # noqa: E402
    COMBINED_SIGNATURE_SCHEME,
    EQUAL_TREE_SCHEME,
    TEST_ONLY_SIGNATURE_SCHEME,
    apply_frozen_competence_to_test_predictions,
    array_sha256,
    assert_dates_unchanged,
    assert_grouping_alignment,
    assert_identical_bootstrap_indices,
    assert_nested_competence_subsets,
    binary_classification_metrics,
    freeze_validation_competence,
    group_prediction_signatures,
    make_moving_block_plan,
    paired_balanced_accuracy_draws,
    paired_moving_block_bootstrap_ba,
    vote_statistics,
    weighting_vote,
)


def test_binary_metrics_and_vote_u_invariants() -> None:
    metrics = binary_classification_metrics(
        np.array([0, 0, 1, 1], dtype=np.uint8),
        np.array([0, 1, 1, 1], dtype=np.uint8),
    )
    assert metrics.accuracy == pytest.approx(0.75)
    assert metrics.balanced_accuracy == pytest.approx(0.75)
    assert metrics.f1 == pytest.approx(0.8)
    assert metrics.true_negative == 1
    assert metrics.false_positive == 1
    assert metrics.false_negative == 0
    assert metrics.true_positive == 2

    vote = vote_statistics(
        np.array(
            [
                [0, 0, 1, 1],
                [0, 1, 0, 1],
            ],
            dtype=np.uint8,
        )
    )
    assert np.array_equal(vote.p_increase, [0.0, 0.5, 0.5, 1.0])
    assert np.array_equal(vote.instability_u, [0.0, 1.0, 1.0, 0.0])
    assert np.array_equal(vote.majority_prediction, [0, 1, 1, 1])
    assert np.array_equal(vote.unanimous, [True, False, False, True])
    assert np.array_equal(vote.unstable, [False, True, True, False])
    assert not vote.instability_u.flags.writeable


def test_signature_schemes_are_deterministic_and_aligned() -> None:
    tree_ids = (10, 11, 12, 13)
    validation = np.array(
        [[0, 0], [0, 0], [0, 1], [1, 1]], dtype=np.uint8
    )
    test = np.array(
        [[0, 1, 0], [0, 1, 0], [1, 0, 1], [1, 0, 1]], dtype=np.uint8
    )

    combined = group_prediction_signatures(
        COMBINED_SIGNATURE_SCHEME,
        validation_predictions=validation,
        test_predictions=test,
        tree_ids=tree_ids,
    )
    test_only = group_prediction_signatures(
        TEST_ONLY_SIGNATURE_SCHEME,
        test_predictions=test,
        tree_ids=tree_ids,
    )
    equal_tree = group_prediction_signatures(
        EQUAL_TREE_SCHEME,
        test_predictions=test,
        tree_ids=tree_ids,
    )
    assert tuple(len(group.member_tree_ids) for group in combined.groups) == (2, 1, 1)
    assert tuple(len(group.member_tree_ids) for group in test_only.groups) == (2, 2)
    assert tuple(len(group.member_tree_ids) for group in equal_tree.groups) == (1, 1, 1, 1)
    assert tuple(group.member_positions for group in combined.groups) == (
        (0, 1),
        (2,),
        (3,),
    )
    assert tuple(group.member_tree_ids for group in combined.groups) == (
        (10, 11),
        (12,),
        (13,),
    )
    assert tuple(group.member_positions for group in test_only.groups) == (
        (0, 1),
        (2, 3),
    )
    assert combined.representative_positions == (0, 2, 3)
    assert test_only.representative_positions == (0, 2)
    assert combined.unique_function_count == 3
    assert test_only.unique_function_count == 2
    assert equal_tree.unique_function_count is None

    assert combined == group_prediction_signatures(
        COMBINED_SIGNATURE_SCHEME,
        validation_predictions=validation,
        test_predictions=test,
        tree_ids=tree_ids,
    )
    assert test_only == group_prediction_signatures(
        TEST_ONLY_SIGNATURE_SCHEME,
        test_predictions=test.copy(),
        tree_ids=tree_ids,
    )
    assert equal_tree == group_prediction_signatures(
        EQUAL_TREE_SCHEME,
        test_predictions=test.copy(),
        tree_ids=tree_ids,
    )
    assert_grouping_alignment(
        combined,
        validation_predictions=validation,
        test_predictions=test,
        tree_ids=tree_ids,
    )
    assert_grouping_alignment(test_only, test_predictions=test, tree_ids=tree_ids)
    assert_grouping_alignment(equal_tree, test_predictions=test, tree_ids=tree_ids)
    changed_test = test.copy()
    changed_test[3, 0] = 0
    with pytest.raises(DataValidationError, match="does not recreate"):
        assert_grouping_alignment(
            test_only, test_predictions=changed_test, tree_ids=tree_ids
        )

    combined_vote = weighting_vote(combined, test, tree_ids=tree_ids)
    test_only_vote = weighting_vote(test_only, test, tree_ids=tree_ids)
    assert np.array_equal(combined_vote.majority_prediction, [1, 0, 1])
    assert np.array_equal(test_only_vote.instability_u, [1.0, 1.0, 1.0])
    with pytest.raises(DataValidationError, match="must not inspect validation"):
        group_prediction_signatures(
            TEST_ONLY_SIGNATURE_SCHEME,
            validation_predictions=validation,
            test_predictions=test,
            tree_ids=tree_ids,
        )


def test_competence_freeze_is_validation_only_and_nested() -> None:
    validation_labels = np.concatenate(
        (np.zeros(50, dtype=np.uint8), np.ones(50, dtype=np.uint8))
    )
    validation_predictions = np.tile(validation_labels, (4, 1))
    validation_predictions[1, 0] = 1
    validation_predictions[2, :2] = 1
    validation_predictions[3, :4] = 1
    tree_ids = (100, 101, 102, 103)

    signature = inspect.signature(freeze_validation_competence)
    assert all("test" not in name for name in signature.parameters)
    with pytest.raises(TypeError):
        freeze_validation_competence(
            validation_labels,
            validation_predictions,
            tree_ids=tree_ids,
            test_predictions=np.zeros((4, 3), dtype=np.uint8),  # type: ignore[call-arg]
        )

    frozen = freeze_validation_competence(
        validation_labels,
        validation_predictions,
        tree_ids=tree_ids,
        series_id="synthetic",
    )
    assert not hasattr(frozen, "test_predictions")
    assert frozen.validation_labels_sha256 == array_sha256(validation_labels)
    assert frozen.validation_predictions_sha256 == array_sha256(
        validation_predictions
    )
    assert frozen.best_validation_balanced_accuracy == pytest.approx(1.0)
    assert tuple(subset.member_tree_ids for subset in frozen.subsets) == (
        (100, 101),
        (100, 101, 102),
        (100, 101, 102),
    )
    assert_nested_competence_subsets(frozen)

    test_predictions = np.array(
        [
            [0, 0, 1, 1, 0, 1],
            [0, 0, 1, 1, 0, 1],
            [1, 0, 1, 0, 1, 0],
            [1, 1, 0, 0, 1, 0],
        ],
        dtype=np.uint8,
    )
    applied = apply_frozen_competence_to_test_predictions(
        frozen, test_predictions, tree_ids=tree_ids
    )
    assert applied.series_id == "synthetic"
    assert applied.subsets[0].retained_tree_count == 2
    assert applied.subsets[0].test_signature_grouping.unique_function_count == 1
    assert tuple(
        group.member_tree_ids
        for group in applied.subsets[0].test_signature_grouping.groups
    ) == ((100, 101),)
    assert applied.subsets[1].test_signature_grouping.unique_function_count == 2
    with pytest.raises(DataValidationError, match="tree IDs/order differ"):
        apply_frozen_competence_to_test_predictions(
            frozen, test_predictions, tree_ids=(103, 102, 101, 100)
        )


def test_paired_bootstrap_reuses_indices_and_reports_invalid_classes() -> None:
    dates = pd.date_range("2020-01-01", periods=60, freq="D")
    truth = (np.arange(60) % 2).astype(np.uint8)
    prediction_a = truth.copy()
    prediction_b = 1 - truth
    first_plan = make_moving_block_plan(dates, replicates=50, seed=17)
    second_plan = make_moving_block_plan(dates, replicates=50, seed=17)
    assert_identical_bootstrap_indices(first_plan, second_plan)

    result = paired_moving_block_bootstrap_ba(
        truth,
        prediction_a,
        prediction_b,
        dates,
        plan=first_plan,
    )
    assert result.observed_delta_balanced_accuracy == pytest.approx(1.0)
    assert result.valid_bootstrap_replicates == 50
    assert result.invalid_bootstrap_replicates == 0
    assert np.allclose(result.delta_balanced_accuracy_draws, 1.0)
    assert result.as_record(series="x", model_a="a", model_b="b")[
        "paired_same_indices_for_both_models"
    ]

    invalid_indices = np.resize(np.arange(0, 60, 2, dtype=np.int64), 60)
    valid_indices = np.arange(60, dtype=np.int64)
    draws = paired_balanced_accuracy_draws(
        truth,
        prediction_a,
        prediction_b,
        (invalid_indices, valid_indices),
    )
    assert draws.invalid_replicate_positions == (0,)
    assert draws.valid_replicate_positions == (1,)
    assert np.array_equal(draws.delta_balanced_accuracy, [1.0])
    assert draws.invalid_class_policy == "exclude_invalid_replicate_without_resampling"


def test_date_invariant_is_exact() -> None:
    dates = pd.date_range("2021-01-01", periods=4, freq="D")
    assert_dates_unchanged(dates, dates.copy(), label="test dates")
    changed = dates.to_numpy(copy=True)
    changed[-1] = changed[-1] + np.timedelta64(1, "D")
    with pytest.raises(DataValidationError, match="changed"):
        assert_dates_unchanged(changed, dates, label="test dates")
