from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pandas.testing as pdt

from co2_rashomon.config import load_config
from co2_rashomon.praxis_adapter import _distributed_indices, describe_extraction_scope
from co2_rashomon.praxis_controlled import validate_objectives_within_bound
from co2_rashomon.praxis_formal import (
    build_boundary_semantics,
    compare_epsilon_runs,
    compute_formal_extraction_convergence,
)


def test_formal_configuration_and_only_scientific_difference_is_epsilon() -> None:
    root = Path(__file__).resolve().parents[1]
    controlled = load_config(root / "configs" / "pilot_praxis_controlled.yaml")
    formal = load_config(root / "configs" / "pilot_praxis_formal.yaml")
    assert formal.praxis.depth == 3
    assert formal.praxis.lambda_reg == 0.01
    assert formal.praxis.epsilon == 0.03
    assert formal.praxis.max_extracted_trees == 5000
    assert formal.analysis.run_mode == "formal"
    assert formal.project.random_seed == 42
    for section in ("data", "features", "target", "split", "binarization", "baselines"):
        assert getattr(formal, section) == getattr(controlled, section)
    controlled_praxis = asdict(controlled.praxis)
    formal_praxis = asdict(formal.praxis)
    assert controlled_praxis.pop("epsilon") == 0.01
    assert formal_praxis.pop("epsilon") == 0.03
    assert formal_praxis == controlled_praxis
    assert formal.analysis.instability_threshold == controlled.analysis.instability_threshold


def test_formal_full_configuration_only_changes_extraction_limit() -> None:
    root = Path(__file__).resolve().parents[1]
    subset = load_config(root / "configs" / "pilot_praxis_formal.yaml")
    complete = load_config(root / "configs" / "pilot_praxis_formal_full.yaml")
    assert complete.praxis.depth == 3
    assert complete.praxis.lambda_reg == 0.01
    assert complete.praxis.epsilon == 0.03
    assert complete.praxis.max_extracted_trees == 10_000
    assert complete.project.random_seed == 42
    assert complete.analysis.run_mode == "formal_full"
    for section in ("data", "features", "target", "split", "binarization", "baselines"):
        assert getattr(complete, section) == getattr(subset, section)
    subset_praxis = asdict(subset.praxis)
    complete_praxis = asdict(complete.praxis)
    assert subset_praxis.pop("max_extracted_trees") == 5000
    assert complete_praxis.pop("max_extracted_trees") == 10_000
    assert subset_praxis == complete_praxis
    assert complete.analysis.instability_threshold == subset.analysis.instability_threshold


def test_formal_boundary_semantics_keep_internal_and_eligible_bounds_separate() -> None:
    result = SimpleNamespace(
        minimum_objective=478.0,
        root_objective_histogram=((478, 2), (492, 3), (495, 7)),
        eligible_trees=5,
        internal_objective_bound=495,
        total_enumerated_trees=12,
    )
    report = build_boundary_semantics(result, 0.03)
    assert report["study_defined_eligible_objective_bound"] == 492
    assert report["praxis_internal_objective_bound"] == 495
    assert report["formal_eligible_tree_count"] == 5
    assert report["praxis_internal_represented_tree_count"] == 12


def test_formal_eligible_bound_filtering_and_scope_labels() -> None:
    bound, valid = validate_objectives_within_bound(
        np.array([478.0, 490.0, 492.0]), 478.0, 0.03
    )
    assert bound == 492
    assert valid
    _, invalid = validate_objectives_within_bound(
        np.array([478.0, 493.0]), 478.0, 0.03
    )
    assert not invalid
    assert describe_extraction_scope(5000, 5000) == "complete_eligible_set"
    assert describe_extraction_scope(5001, 5000) == "extracted_subset"


def test_index_distributed_subset_is_deterministic_and_spans_full_range() -> None:
    first = _distributed_indices(10_001, 5_000)
    second = _distributed_indices(10_001, 5_000)
    assert first == second
    assert len(first) == len(set(first)) == 5_000
    assert first[0] == 0
    assert first[-1] == 10_000


def test_formal_convergence_recomputes_functions_at_every_level() -> None:
    validation = np.array(
        [[index % 2, (index // 2) % 2, (index // 3) % 2] for index in range(6)],
        dtype=np.uint8,
    )
    test = np.array(
        [
            [index % 2, (index // 2) % 2, (index // 3) % 2, (index // 4) % 2]
            for index in range(6)
        ],
        dtype=np.uint8,
    )
    truth = pd.Series([0, 1, 0, 1], dtype=np.uint8)
    dates = pd.date_range("2020-01-01", periods=4)
    first, summary = compute_formal_extraction_convergence(
        validation,
        test,
        truth,
        dates,
        threshold=0.5,
        requested_levels=(2, 4, 6),
    )
    second, second_summary = compute_formal_extraction_convergence(
        validation,
        test,
        truth,
        dates,
        threshold=0.5,
        requested_levels=(2, 4, 6),
    )
    pdt.assert_frame_equal(first, second)
    assert summary == second_summary
    assert first["functional_groups_recomputed"].all()
    assert summary["sampling_design"] == "deterministic_index_distributed"


def test_epsilon_comparison_aligns_by_date(tmp_path: Path) -> None:
    controlled = tmp_path / "controlled"
    controlled.mkdir()
    set_diagnostics = {
        "eligible_tree_count_within_epsilon": 2,
        "actual_extracted_tree_count": 2,
        "all_eligible_trees_extracted": True,
        "unique_empirical_prediction_function_count": 2,
        "functional_uniqueness_ratio": 1.0,
    }
    instability = {
        "mean_instability": 0.2,
        "median_instability": 0.2,
        "maximum_instability": 0.4,
        "unanimous_test_point_percentage": 50.0,
        "percentage_instability_above_0_50": 0.0,
        "percentage_instability_above_0_75": 0.0,
    }
    (controlled / "run_summary.json").write_text(
        json.dumps(
            {
                "set_diagnostics": set_diagnostics,
                "instability": {"primary_function_weighted": instability},
            }
        )
    )
    models = [
        "praxis_reference_tree",
        "rashomon_tree_weighted_majority_vote",
        "rashomon_function_weighted_majority_vote",
    ]
    pd.DataFrame(
        {"model": models, "balanced_accuracy": [0.6, 0.6, 0.6]}
    ).to_csv(controlled / "baseline_and_rashomon_metrics.csv", index=False)
    dates = ["2020-01-01", "2020-01-02", "2020-01-03"]
    pd.DataFrame(
        {
            "date": dates,
            "instability_score": [0.0, 0.4, 0.2],
            "instability_category": ["stable_correct"] * 3,
            "positive_vote_fraction": [0.0, 0.1, 0.2],
        }
    ).to_csv(controlled / "test_point_instability_function_weighted.csv", index=False)
    formal_points = pd.DataFrame(
        {
            "date": dates[::-1],
            "instability_score": [0.3, 0.5, 0.1],
            "instability_category": ["stable_correct"] * 3,
            "positive_vote_fraction": [0.2, 0.3, 0.1],
        }
    )
    formal_summary = {
        "set_diagnostics": set_diagnostics,
        "instability": {"primary_function_weighted": instability},
    }
    formal_metrics = pd.DataFrame(
        {"model": models, "balanced_accuracy": [0.61, 0.62, 0.63]}
    )
    aligned, report = compare_epsilon_runs(
        controlled_output_dir=controlled,
        formal_summary=formal_summary,
        formal_metrics=formal_metrics,
        formal_points=formal_points,
    )
    assert aligned["date"].tolist() == dates
    assert report["date_alignment"] == "exact_one_to_one"


def test_saved_controlled_samples_have_observed_next_calendar_day_targets() -> None:
    root = Path(__file__).resolve().parents[1]
    for split in ("train", "validation", "test"):
        frame = pd.read_csv(
            root / "outputs" / "praxis_controlled" / "data" / f"features_{split}.csv",
            parse_dates=["timestamp", "target_timestamp"],
        )
        assert not frame["target_is_imputed"].astype(bool).any()
        assert (
            frame["target_timestamp"] - frame["timestamp"] == pd.Timedelta(days=1)
        ).all()
