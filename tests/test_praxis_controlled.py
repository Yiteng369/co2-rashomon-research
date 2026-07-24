from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pandas.testing as pdt

from co2_rashomon.config import load_config
from co2_rashomon.praxis_controlled import (
    align_instability_by_date,
    compute_extraction_convergence,
    validate_objectives_within_bound,
)
from co2_rashomon.praxis_smoke import _prediction_hash


def test_controlled_configuration_and_smoke_inputs_match() -> None:
    root = Path(__file__).resolve().parents[1]
    smoke = load_config(root / "configs" / "pilot_praxis_smoke.yaml")
    controlled = load_config(root / "configs" / "pilot_praxis_controlled.yaml")

    assert controlled.praxis.depth == 3
    assert controlled.praxis.lambda_reg == 0.01
    assert controlled.praxis.epsilon == 0.01
    assert controlled.praxis.max_extracted_trees == 5000
    assert controlled.analysis.run_mode == "controlled"
    assert controlled.project.random_seed == 42
    assert controlled.data == smoke.data
    assert controlled.features == smoke.features
    assert controlled.target == smoke.target
    assert controlled.split == smoke.split
    assert controlled.binarization == smoke.binarization


def test_objective_bound_validation() -> None:
    bound, valid = validate_objectives_within_bound(
        np.array([515.0, 520.0]), 515.0, 0.01
    )
    assert bound == 520
    assert valid
    _, invalid = validate_objectives_within_bound(
        np.array([515.0, 521.0]), 515.0, 0.01
    )
    assert not invalid


def test_function_hash_is_deterministic() -> None:
    prediction = np.array([0, 1, 1, 0], dtype=np.uint8)
    assert _prediction_hash(prediction) == _prediction_hash(prediction.copy())
    assert _prediction_hash(prediction) != _prediction_hash(1 - prediction)


def test_depth_comparison_aligns_by_date_not_row_position() -> None:
    dates = pd.date_range("2020-01-01", periods=4).strftime("%Y-%m-%d")
    depth2 = pd.DataFrame({"date": dates, "instability_score": [0.0, 0.2, 0.8, 1.0]})
    depth3 = pd.DataFrame(
        {"date": dates[::-1], "instability_score": [0.9, 0.7, 0.3, 0.1]}
    )
    aligned = align_instability_by_date(depth2, depth3)
    assert aligned["date"].tolist() == sorted(dates.tolist())
    assert aligned.loc[0, "instability_score_depth2"] == 0.0
    assert aligned.loc[0, "instability_score_depth3"] == 0.1


def test_convergence_is_reproducible_and_recomputes_function_groups() -> None:
    validation = np.array(
        [
            [0, 0, 1],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 0],
        ],
        dtype=np.uint8,
    )
    test = np.array(
        [
            [0, 1, 0, 1],
            [0, 1, 0, 1],
            [1, 1, 0, 0],
            [1, 0, 1, 0],
        ],
        dtype=np.uint8,
    )
    truth = pd.Series([0, 1, 0, 1], dtype=np.uint8)
    dates = pd.date_range("2022-01-01", periods=4)

    first, first_summary = compute_extraction_convergence(
        validation,
        test,
        truth,
        dates,
        threshold=0.5,
        seed=42,
        requested_levels=(2, 3, 4),
    )
    second, second_summary = compute_extraction_convergence(
        validation,
        test,
        truth,
        dates,
        threshold=0.5,
        seed=42,
        requested_levels=(2, 3, 4),
    )
    pdt.assert_frame_equal(first, second)
    assert first_summary == second_summary
    assert first["functional_groups_recomputed"].all()
    assert first["unique_empirical_functions"].nunique() > 1
