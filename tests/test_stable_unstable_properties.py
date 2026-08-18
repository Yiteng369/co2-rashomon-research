from __future__ import annotations

import itertools

import numpy as np
import pytest

from co2_rashomon.errors import DataValidationError
from co2_rashomon.stable_unstable_properties import (
    classify_unstable,
    meteorological_season,
    moving_block_mean_difference,
    rank_biserial_correlation,
    standardized_mean_difference,
    summarize_two_groups,
)


def test_strict_instability_boundary_and_bounds() -> None:
    np.testing.assert_array_equal(
        classify_unstable([0.0, 0.5, np.nextafter(0.5, 1.0), 1.0]),
        [False, False, True, True],
    )
    with pytest.raises(DataValidationError):
        classify_unstable([-0.01, 0.5])
    with pytest.raises(DataValidationError):
        classify_unstable([0.5, 1.01])


def test_meteorological_seasons_and_invalid_months() -> None:
    assert [meteorological_season(month) for month in range(1, 13)] == [
        "DJF",
        "DJF",
        "MAM",
        "MAM",
        "MAM",
        "JJA",
        "JJA",
        "JJA",
        "SON",
        "SON",
        "SON",
        "DJF",
    ]
    for invalid in (0, 13, 1.5, np.nan, "January"):
        with pytest.raises(DataValidationError):
            meteorological_season(invalid)  # type: ignore[arg-type]


def test_two_group_summary_direction_and_binary_validation() -> None:
    summary = summarize_two_groups([1.0, 3.0, 5.0, 7.0], [0, 0, 1, 1])
    assert summary.stable_count == 2
    assert summary.unstable_count == 2
    assert summary.stable_mean == 2.0
    assert summary.unstable_mean == 6.0
    assert summary.observed_mean_difference == 4.0
    for invalid in ([0, 2, 1, 0], [0, np.nan, 1, 0], ["", "x", "", "x"]):
        with pytest.raises(DataValidationError):
            summarize_two_groups([1.0, 2.0, 3.0, 4.0], invalid)


def test_standardized_mean_difference_signed_symmetry_and_constants() -> None:
    stable = np.asarray([0.0, 1.0, 2.0])
    unstable = np.asarray([2.0, 3.0, 4.0])
    forward = standardized_mean_difference(stable, unstable)
    reverse = standardized_mean_difference(unstable, stable)
    assert forward == pytest.approx(2.0)
    assert reverse == pytest.approx(-forward)
    assert standardized_mean_difference([2, 2], [2, 2]) == 0.0
    with pytest.raises(DataValidationError):
        standardized_mean_difference([1, 1], [2, 2])


def _brute_rank_biserial(stable: np.ndarray, unstable: np.ndarray) -> float:
    pairs = list(itertools.product(unstable, stable))
    return sum(np.sign(left - right) for left, right in pairs) / len(pairs)


@pytest.mark.parametrize(
    ("stable", "unstable"),
    [
        ([1, 2, 3], [4, 5]),
        ([1, 2, 2, 5], [2, 2, 3]),
        ([3, 3], [3, 3, 3]),
        ([-2, 0, 9], [-3, 0, 10]),
    ],
)
def test_rank_biserial_matches_brute_force_with_ties(
    stable: list[float], unstable: list[float]
) -> None:
    observed = rank_biserial_correlation(stable, unstable)
    expected = _brute_rank_biserial(np.asarray(stable), np.asarray(unstable))
    assert observed == pytest.approx(expected)
    assert -1.0 <= observed <= 1.0
    assert rank_biserial_correlation(unstable, stable) == pytest.approx(-observed)


def test_block_bootstrap_uses_fixed_samples_and_skips_missing_group() -> None:
    values = [1.0, 2.0, 10.0, 20.0]
    membership = [False, False, True, True]
    samples = (
        np.asarray([0, 1, 2, 3]),
        np.asarray([0, 0, 2, 2]),
        np.asarray([0, 0, 0, 0]),
    )
    result = moving_block_mean_difference(values, membership, samples)
    assert result.observed_difference == 13.5
    np.testing.assert_allclose(result.differences, [13.5, 9.0])
    assert result.valid_replicate_count == 2
    assert result.invalid_replicate_count == 1
    assert result.requested_replicate_count == 3


def test_block_bootstrap_rejects_empty_or_invalid_plan() -> None:
    with pytest.raises(DataValidationError):
        moving_block_mean_difference([1.0, 2.0], [False, True], ())
    with pytest.raises(DataValidationError):
        moving_block_mean_difference(
            [1.0, 2.0], [False, True], (np.asarray([0, 2]),)
        )
