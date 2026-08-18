"""Pure descriptive helpers for frozen stable-versus-unstable test dates."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .errors import DataValidationError


INSTABILITY_THRESHOLD = 0.50
SEASON_ORDER = ("DJF", "MAM", "JJA", "SON")


def _finite_vector(values: Any, name: str) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != 1 or raw.size < 1:
        raise DataValidationError(f"{name} must be a non-empty vector.")
    try:
        numeric = raw.astype(float, copy=False)
    except (TypeError, ValueError) as error:
        raise DataValidationError(f"{name} must contain numeric values.") from error
    if not np.isfinite(numeric).all():
        raise DataValidationError(f"{name} must contain only finite values.")
    return np.ascontiguousarray(numeric, dtype=float)


def classify_unstable(instability_u: Any) -> np.ndarray:
    """Return the frozen strict ``U > 0.50`` classification."""

    values = _finite_vector(instability_u, "instability_u")
    if np.any((values < 0.0) | (values > 1.0)):
        raise DataValidationError("Instability U must remain within [0, 1].")
    result = np.asarray(values > INSTABILITY_THRESHOLD, dtype=bool)
    result.setflags(write=False)
    return result


def meteorological_season(month: int) -> str:
    """Map a calendar month to DJF, MAM, JJA, or SON."""

    try:
        normalized = int(month)
    except (TypeError, ValueError, OverflowError) as error:
        raise DataValidationError("Month must be an integer from 1 through 12.") from error
    if normalized != month or not 1 <= normalized <= 12:
        raise DataValidationError("Month must be an integer from 1 through 12.")
    if normalized in (12, 1, 2):
        return "DJF"
    if normalized in (3, 4, 5):
        return "MAM"
    if normalized in (6, 7, 8):
        return "JJA"
    return "SON"


@dataclass(frozen=True, slots=True)
class TwoGroupSummary:
    stable_count: int
    unstable_count: int
    stable_mean: float
    unstable_mean: float
    stable_median: float
    unstable_median: float
    observed_mean_difference: float


def summarize_two_groups(values: Any, unstable: Any) -> TwoGroupSummary:
    """Summarize finite values with the difference defined as unstable-stable."""

    numeric = _finite_vector(values, "values")
    membership = _group_membership(unstable, len(numeric))
    if len(membership) != len(numeric):
        raise DataValidationError("Group membership and values must be aligned vectors.")
    stable_values = numeric[~membership]
    unstable_values = numeric[membership]
    if not len(stable_values) or not len(unstable_values):
        raise DataValidationError("Both stable and unstable groups must be non-empty.")
    stable_mean = float(np.mean(stable_values))
    unstable_mean = float(np.mean(unstable_values))
    return TwoGroupSummary(
        stable_count=len(stable_values),
        unstable_count=len(unstable_values),
        stable_mean=stable_mean,
        unstable_mean=unstable_mean,
        stable_median=float(np.median(stable_values)),
        unstable_median=float(np.median(unstable_values)),
        observed_mean_difference=unstable_mean - stable_mean,
    )


def standardized_mean_difference(stable: Any, unstable: Any) -> float:
    """Return signed Cohen's d using the pooled sample standard deviation."""

    stable_values = _finite_vector(stable, "stable")
    unstable_values = _finite_vector(unstable, "unstable")
    if len(stable_values) < 2 or len(unstable_values) < 2:
        raise DataValidationError("Standardized mean difference needs two rows per group.")
    numerator = float(np.mean(unstable_values) - np.mean(stable_values))
    pooled_variance = (
        (len(stable_values) - 1) * float(np.var(stable_values, ddof=1))
        + (len(unstable_values) - 1) * float(np.var(unstable_values, ddof=1))
    ) / (len(stable_values) + len(unstable_values) - 2)
    if pooled_variance < 0.0 or not np.isfinite(pooled_variance):
        raise DataValidationError("Pooled variance is invalid.")
    if pooled_variance == 0.0:
        if numerator == 0.0:
            return 0.0
        raise DataValidationError(
            "Standardized mean difference is undefined with zero pooled variance."
        )
    return float(numerator / np.sqrt(pooled_variance))


def rank_biserial_correlation(stable: Any, unstable: Any) -> float:
    """Return signed Cliff's delta, positive for larger unstable values."""

    stable_values = np.sort(_finite_vector(stable, "stable"), kind="mergesort")
    unstable_values = _finite_vector(unstable, "unstable")
    less = np.searchsorted(stable_values, unstable_values, side="left")
    greater = len(stable_values) - np.searchsorted(
        stable_values, unstable_values, side="right"
    )
    numerator = int(np.sum(less, dtype=np.int64) - np.sum(greater, dtype=np.int64))
    result = numerator / (len(stable_values) * len(unstable_values))
    if not -1.0 <= result <= 1.0:
        raise AssertionError("Rank-biserial correlation left its mathematical bounds.")
    return float(result)


@dataclass(frozen=True, slots=True)
class BlockBootstrapDifference:
    observed_difference: float
    bootstrap_mean_difference: float
    confidence_interval_2_5: float
    confidence_interval_97_5: float
    valid_replicate_count: int
    invalid_replicate_count: int
    requested_replicate_count: int
    differences: np.ndarray = field(repr=False, compare=False)


def moving_block_mean_difference(
    values: Any,
    unstable: Any,
    sampled_indices: Sequence[np.ndarray],
) -> BlockBootstrapDifference:
    """Estimate unstable-stable mean differences for a fixed block plan."""

    numeric = _finite_vector(values, "values")
    membership = _group_membership(unstable, len(numeric))
    if not sampled_indices:
        raise DataValidationError("At least one bootstrap replicate is required.")
    observed = summarize_two_groups(numeric, membership).observed_mean_difference
    differences: list[float] = []
    invalid = 0
    for replicate, sample in enumerate(sampled_indices):
        indices = np.asarray(sample)
        if (
            indices.ndim != 1
            or len(indices) != len(numeric)
            or not np.issubdtype(indices.dtype, np.integer)
            or np.any((indices < 0) | (indices >= len(numeric)))
        ):
            raise DataValidationError(
                f"Bootstrap replicate {replicate} contains invalid indices."
            )
        sampled_membership = membership[indices]
        if sampled_membership.all() or not sampled_membership.any():
            invalid += 1
            continue
        sampled_values = numeric[indices]
        differences.append(
            float(
                np.mean(sampled_values[sampled_membership])
                - np.mean(sampled_values[~sampled_membership])
            )
        )
    if not differences:
        raise DataValidationError(
            "Every bootstrap replicate omitted one group; no interval is defined."
        )
    result_values = np.asarray(differences, dtype=float)
    result_values.setflags(write=False)
    lower, upper = np.quantile(
        result_values, (0.025, 0.975), method="linear"
    )
    return BlockBootstrapDifference(
        observed_difference=observed,
        bootstrap_mean_difference=float(np.mean(result_values)),
        confidence_interval_2_5=float(lower),
        confidence_interval_97_5=float(upper),
        valid_replicate_count=len(result_values),
        invalid_replicate_count=invalid,
        requested_replicate_count=len(sampled_indices),
        differences=result_values,
    )


def _group_membership(values: Any, expected_length: int) -> np.ndarray:
    """Validate exact boolean or binary membership without truthy coercion."""

    raw = np.asarray(values)
    if raw.ndim != 1 or len(raw) != expected_length:
        raise DataValidationError("Group membership and values must be aligned vectors.")
    if raw.dtype == np.dtype(bool):
        result = raw.astype(bool, copy=True)
    else:
        try:
            numeric = raw.astype(float, copy=False)
        except (TypeError, ValueError) as error:
            raise DataValidationError("Group membership must be boolean or binary.") from error
        if not np.isfinite(numeric).all() or not np.all((numeric == 0) | (numeric == 1)):
            raise DataValidationError("Group membership must be boolean or binary.")
        result = numeric.astype(bool)
    result = np.ascontiguousarray(result, dtype=bool)
    result.setflags(write=False)
    return result
