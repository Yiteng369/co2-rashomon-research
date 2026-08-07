"""Pure helpers for the MHD 24 m rolling-origin post-analysis.

The functions in this module do not write files.  In particular, bootstrap
draws, date matching, trigger decisions, and episode construction are kept
small enough to test against synthetic boundary cases before they are used by
the artifact-producing finalizer.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any

import numpy as np
import pandas as pd

from ...errors import DataValidationError


DAY = pd.Timedelta(days=1)
INSTABILITY_THRESHOLD = 0.50
SEVEN_METRIC_CONVERGENCE_RULE: dict[str, float] = {
    "minimum_spearman_u": 0.98,
    "minimum_pearson_u": 0.98,
    "maximum_mean_absolute_u_difference": 0.02,
    "maximum_absolute_u_difference": 0.10,
    "minimum_top_10_percent_overlap_fraction": 0.90,
    "minimum_u_greater_than_0_50_jaccard": 0.90,
    "maximum_absolute_function_vote_balanced_accuracy_difference": 0.01,
}


class TriggerDecision(dict[str, Any]):
    """Mapping whose truth value is its explicit ``triggered`` decision."""

    def __bool__(self) -> bool:
        return bool(self.get("triggered", False))


def evaluate_seven_metric_convergence(
    comparison: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply the accepted MHD boundary-audit seven-metric rule exactly."""

    aliases = {
        "spearman_u": ("spearman_correlation_u_vs_10000", "spearman_correlation_u"),
        "pearson_u": ("pearson_correlation_u_vs_10000", "pearson_correlation_u"),
        "mean_abs": ("mean_absolute_u_difference_vs_10000", "mean_absolute_u_difference"),
        "max_abs": ("maximum_absolute_u_difference_vs_10000", "maximum_absolute_u_difference"),
        "top_overlap": ("top_10_percent_overlap_fraction_vs_10000", "top_10_percent_overlap_fraction", "top_10_percent_overlap"),
        "high_jaccard": ("u_greater_than_0_50_jaccard_vs_10000", "u_above_0_50_jaccard", "U_gt_0_50_jaccard"),
        "bacc_difference": ("function_vote_balanced_accuracy_difference_vs_10000", "function_vote_balanced_accuracy_difference"),
    }

    def value(name: str) -> float:
        for key in aliases[name]:
            if key in comparison and comparison[key] is not None:
                return float(comparison[key])
        raise DataValidationError(f"Seven-metric comparison lacks {aliases[name]}.")

    checks = {
        "spearman_u": value("spearman_u") >= SEVEN_METRIC_CONVERGENCE_RULE["minimum_spearman_u"],
        "pearson_u": value("pearson_u") >= SEVEN_METRIC_CONVERGENCE_RULE["minimum_pearson_u"],
        "mean_absolute_u_difference": value("mean_abs") <= SEVEN_METRIC_CONVERGENCE_RULE["maximum_mean_absolute_u_difference"],
        "maximum_absolute_u_difference": value("max_abs") <= SEVEN_METRIC_CONVERGENCE_RULE["maximum_absolute_u_difference"],
        "top_10_percent_overlap_fraction": value("top_overlap") >= SEVEN_METRIC_CONVERGENCE_RULE["minimum_top_10_percent_overlap_fraction"],
        "u_greater_than_0_50_jaccard": value("high_jaccard") >= SEVEN_METRIC_CONVERGENCE_RULE["minimum_u_greater_than_0_50_jaccard"],
        "absolute_function_vote_balanced_accuracy_difference": abs(value("bacc_difference")) <= SEVEN_METRIC_CONVERGENCE_RULE["maximum_absolute_function_vote_balanced_accuracy_difference"],
    }
    return {
        "source": "accepted MHD history-boundary audit seven-metric strong-convergence rule",
        "criteria": dict(SEVEN_METRIC_CONVERGENCE_RULE),
        "checks": checks,
        "violations": [name for name, passed in checks.items() if not passed],
        "passed": all(checks.values()),
    }


def canonical_array_hash(values: object, *, protocol: str = "rolling-origin-array-v1") -> str:
    """Hash an array with an explicit protocol, shape, dtype, and byte order."""

    array = np.asarray(values)
    if array.dtype.kind in "iu":
        canonical = np.ascontiguousarray(array.astype("<i8", copy=False))
    elif array.dtype.kind == "b":
        canonical = np.ascontiguousarray(array.astype(np.uint8, copy=False))
    elif array.dtype.kind == "f":
        canonical = np.ascontiguousarray(array.astype("<f8", copy=False))
    else:
        encoded = json.dumps(array.tolist(), ensure_ascii=False, separators=(",", ":"))
        canonical = np.frombuffer(encoded.encode("utf-8"), dtype=np.uint8)
    header = json.dumps(
        {"protocol": protocol, "shape": list(array.shape), "dtype": str(canonical.dtype)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(header + b"\0" + canonical.tobytes()).hexdigest()


def _dates(values: object, *, name: str = "dates") -> pd.DatetimeIndex:
    try:
        result = pd.DatetimeIndex(pd.to_datetime(values, errors="raise"))
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"{name} contains invalid dates.") from exc
    if result.hasnans or result.has_duplicates or not result.is_monotonic_increasing:
        raise DataValidationError(f"{name} must be nonmissing, unique, and increasing.")
    if not result.equals(result.normalize()):
        raise DataValidationError(f"{name} must contain normalized calendar dates.")
    return result


def calendar_moving_blocks(dates: object, block_days: int = 30) -> tuple[np.ndarray, ...]:
    """Return every forward block spanning at most ``block_days`` calendar days.

    A block beginning on date *d* contains observed positions in the closed
    calendar interval ``[d, d + block_days - 1]``.  Missing dates are never
    invented, so a 30-day block can contain fewer than 30 supervised rows.
    """

    index = _dates(dates)
    if isinstance(block_days, bool) or int(block_days) < 1:
        raise DataValidationError("block_days must be a positive integer.")
    width = pd.Timedelta(days=int(block_days) - 1)
    blocks: list[np.ndarray] = []
    for start in range(len(index)):
        stop = int(index.searchsorted(index[start] + width, side="right"))
        blocks.append(np.arange(start, stop, dtype=np.int64))
    if not blocks:
        raise DataValidationError("At least one date is required for moving blocks.")
    return tuple(blocks)


def moving_block_bootstrap_indices(
    dates: object,
    sample_size: int,
    block_days: int,
    rng: np.random.Generator,
    *,
    return_block_starts: bool = False,
) -> np.ndarray | tuple[np.ndarray, tuple[int, ...]]:
    """Draw one calendar moving-block bootstrap sample within one origin."""

    index = _dates(dates)
    if isinstance(sample_size, bool) or int(sample_size) < 1:
        raise DataValidationError("sample_size must be a positive integer.")
    if not isinstance(rng, np.random.Generator):
        raise DataValidationError("rng must be a numpy.random.Generator.")
    blocks = calendar_moving_blocks(index, block_days)
    selected: list[int] = []
    starts: list[int] = []
    while len(selected) < int(sample_size):
        start = int(rng.integers(0, len(blocks)))
        starts.append(start)
        selected.extend(int(value) for value in blocks[start])
    draw = np.asarray(selected[: int(sample_size)], dtype=np.int64)
    if np.any(draw < 0) or np.any(draw >= len(index)):
        raise AssertionError("A moving-block draw escaped its origin.")
    return (draw, tuple(starts)) if return_block_starts else draw


def _binary(values: object, name: str) -> np.ndarray:
    result = np.asarray(values)
    if result.ndim != 1 or not np.isfinite(result.astype(float)).all():
        raise DataValidationError(f"{name} must be a finite vector.")
    if not np.isin(result, (0, 1, False, True)).all():
        raise DataValidationError(f"{name} must be binary.")
    return result.astype(np.uint8)


def _balanced_accuracy(truth: np.ndarray, prediction: np.ndarray) -> float:
    recalls: list[float] = []
    for target_class in (0, 1):
        selected = truth == target_class
        if selected.any():
            recalls.append(float((prediction[selected] == target_class).mean()))
    return float(np.mean(recalls)) if len(recalls) == 2 else float("nan")


def _bootstrap_metrics(frame: pd.DataFrame, positions: np.ndarray) -> dict[str, float]:
    sample = frame.iloc[positions]
    prediction = _binary(sample["majority_prediction"], "majority_prediction")
    correct = _binary(sample["majority_correct"], "majority_correct").astype(bool)
    truth = np.where(correct, prediction, 1 - prediction).astype(np.uint8)
    u = pd.to_numeric(sample["U"], errors="raise").to_numpy(dtype=float)
    return {
        "mean_U": float(np.mean(u)),
        "proportion_U_gt_0_50": float(np.mean(u > 0.50)),
        "function_vote_balanced_accuracy": _balanced_accuracy(truth, prediction),
        "majority_error_rate": float(np.mean(~correct)),
    }


def moving_block_bootstrap(
    date_level: pd.DataFrame,
    *,
    block_days: int = 30,
    replicates: int = 2_000,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Bootstrap the four prescribed metrics within exactly one origin."""

    required = {"test_date", "U", "majority_prediction", "majority_correct"}
    missing = required.difference(date_level.columns)
    if missing:
        raise DataValidationError(f"date_level is missing columns: {sorted(missing)}")
    if "origin_id" in date_level and date_level["origin_id"].nunique(dropna=False) != 1:
        raise DataValidationError("A bootstrap call must contain exactly one origin.")
    frame = date_level.copy()
    frame["test_date"] = pd.to_datetime(frame["test_date"], errors="raise")
    frame = frame.sort_values("test_date", kind="stable").reset_index(drop=True)
    dates = _dates(frame["test_date"], name="test_date")
    if isinstance(replicates, bool) or int(replicates) < 1:
        raise DataValidationError("replicates must be a positive integer.")
    rng = np.random.default_rng(int(seed))
    values: dict[str, list[float]] = {
        "mean_U": [],
        "proportion_U_gt_0_50": [],
        "function_vote_balanced_accuracy": [],
        "majority_error_rate": [],
    }
    first_draw_starts: tuple[int, ...] = ()
    for replicate in range(int(replicates)):
        draw, starts = moving_block_bootstrap_indices(
            dates, len(frame), block_days, rng, return_block_starts=True
        )
        if replicate == 0:
            first_draw_starts = starts
        metrics = _bootstrap_metrics(frame, draw)
        for metric, value in metrics.items():
            values[metric].append(value)
    point = _bootstrap_metrics(frame, np.arange(len(frame), dtype=np.int64))
    rows: list[dict[str, Any]] = []
    for metric, estimates in values.items():
        vector = np.asarray(estimates, dtype=float)
        finite = vector[np.isfinite(vector)]
        if finite.size == 0:
            lower = upper = None
        else:
            lower, upper = (float(value) for value in np.quantile(finite, (0.025, 0.975)))
        rows.append(
            {
                "metric": metric,
                "estimate": point[metric],
                "lower_95": lower,
                "upper_95": upper,
                "bootstrap_replicates_requested": int(replicates),
                "bootstrap_replicates_finite": int(finite.size),
                "block_days": int(block_days),
            }
        )
    metadata = {
        "method": "calendar moving-block bootstrap",
        "calendar_block_interval": "[start_date, start_date + 29 calendar days]"
        if int(block_days) == 30
        else f"[start_date, start_date + {int(block_days) - 1} calendar days]",
        "block_days": int(block_days),
        "replicates": int(replicates),
        "seed": int(seed),
        "sample_size_per_replicate": len(frame),
        "origin_confined": True,
        "missing_dates_not_filled": True,
        "first_draw_block_start_dates": [dates[position].date().isoformat() for position in first_draw_starts],
    }
    return pd.DataFrame(rows), metadata


def _safe_correlation(left: np.ndarray, right: np.ndarray, *, rank: bool) -> float | None:
    if len(left) < 2:
        return None
    x = pd.Series(left).rank(method="average").to_numpy() if rank else left
    y = pd.Series(right).rank(method="average").to_numpy() if rank else right
    if np.std(x) == 0.0 or np.std(y) == 0.0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _transition_counts(left: pd.Series, right: pd.Series) -> dict[str, int]:
    labels = left.astype(str) + " -> " + right.astype(str)
    return {str(key): int(value) for key, value in labels.value_counts().sort_index().items()}


def _jaccard(left: set[pd.Timestamp], right: set[pd.Timestamp]) -> float:
    union = left | right
    return 1.0 if not union else len(left & right) / len(union)


def route_overlap_pair(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    min_common_dates: int = 100,
    left_origin_id: str | None = None,
    right_origin_id: str | None = None,
) -> dict[str, Any]:
    """Route one pair and compute pointwise metrics on common dates only."""

    required = {"test_date", "U"}
    for name, frame in (("left", left), ("right", right)):
        missing = required.difference(frame.columns)
        if missing:
            raise DataValidationError(f"{name} overlap frame is missing {sorted(missing)}")
    a = left.copy()
    b = right.copy()
    a["test_date"] = pd.to_datetime(a["test_date"], errors="raise")
    b["test_date"] = pd.to_datetime(b["test_date"], errors="raise")
    if a["test_date"].duplicated().any() or b["test_date"].duplicated().any():
        raise DataValidationError("Overlap inputs contain duplicate test dates.")
    common = a.merge(b, on="test_date", how="inner", suffixes=("_left", "_right"), validate="one_to_one")
    common = common.sort_values("test_date", kind="stable").reset_index(drop=True)
    base: dict[str, Any] = {
        "origin_id_a": left_origin_id,
        "origin_id_b": right_origin_id,
        "origin_id_left": left_origin_id,
        "origin_id_right": right_origin_id,
        "left_test_date_count": len(a),
        "right_test_date_count": len(b),
        "common_test_date_count": len(common),
        "common_date_count": len(common),
        "left_noncommon_date_count": len(a) - len(common),
        "right_noncommon_date_count": len(b) - len(common),
        "minimum_common_dates": int(min_common_dates),
        "pointwise_domain": "intersection_of_test_dates_only",
    }
    if len(common) < int(min_common_dates):
        return {
            **base,
            "comparison_status": "INSUFFICIENT_OVERLAP",
            "exclusion_reason": f"insufficient_overlap_fewer_than_{int(min_common_dates)}_common_test_dates",
            "pointwise_metrics_computed": False,
            "included_in_primary_matched_comparison": False,
            "sufficient_overlap": False,
            "spearman_correlation_u": None,
            "pearson_correlation_u": None,
            "mean_absolute_u_difference": None,
            "maximum_absolute_u_difference": None,
            "top_10_percent_overlap": None,
            "u_above_0_50_jaccard": None,
            "majority_prediction_agreement": None,
        }

    u_left = pd.to_numeric(common["U_left"], errors="raise").to_numpy(dtype=float)
    u_right = pd.to_numeric(common["U_right"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(u_left).all() or not np.isfinite(u_right).all():
        raise DataValidationError("Overlap U values must be finite.")
    count = max(1, int(math.ceil(0.10 * len(common))))
    ordered_left = common.sort_values(["U_left", "test_date"], ascending=[False, True], kind="stable").head(count)
    ordered_right = common.sort_values(["U_right", "test_date"], ascending=[False, True], kind="stable").head(count)
    top_left = set(pd.to_datetime(ordered_left["test_date"]))
    top_right = set(pd.to_datetime(ordered_right["test_date"]))
    high_left = set(pd.to_datetime(common.loc[u_left > 0.50, "test_date"]))
    high_right = set(pd.to_datetime(common.loc[u_right > 0.50, "test_date"]))
    majority_agreement = None
    if {"majority_prediction_left", "majority_prediction_right"}.issubset(common):
        majority_agreement = float(
            np.mean(common["majority_prediction_left"].to_numpy() == common["majority_prediction_right"].to_numpy())
        )
    stability_transitions: dict[str, int] = {}
    if {"stability_category_left", "stability_category_right"}.issubset(common):
        stability_transitions = _transition_counts(
            common["stability_category_left"], common["stability_category_right"]
        )
    correctness_transitions: dict[str, int] = {}
    if {"majority_correct_left", "majority_correct_right"}.issubset(common):
        correctness_transitions = _transition_counts(
            common["majority_correct_left"], common["majority_correct_right"]
        )
    spearman = _safe_correlation(u_left, u_right, rank=True)
    pearson = _safe_correlation(u_left, u_right, rank=False)
    mean_difference = float(np.mean(np.abs(u_left - u_right)))
    maximum_difference = float(np.max(np.abs(u_left - u_right)))
    top_overlap = len(top_left & top_right) / count
    high_jaccard = _jaccard(high_left, high_right)
    return {
        **base,
        "comparison_status": "PRIMARY_MATCHED_COMPARISON",
        "exclusion_reason": None,
        "pointwise_metrics_computed": True,
        "included_in_primary_matched_comparison": True,
        "sufficient_overlap": True,
        "spearman_correlation_u": spearman,
        "pearson_correlation_u": pearson,
        "mean_absolute_u_difference": mean_difference,
        "maximum_absolute_u_difference": maximum_difference,
        "top_10_percent_count_each": count,
        "top_10_percent_intersection_count": len(top_left & top_right),
        "top_10_percent_overlap": top_overlap,
        "top_10_percent_overlap_fraction": top_overlap,
        "top_10_percent_jaccard": _jaccard(top_left, top_right),
        "u_above_0_50_jaccard": high_jaccard,
        "U_gt_0_50_jaccard": high_jaccard,
        "majority_prediction_agreement": majority_agreement,
        "stability_category_transitions": stability_transitions,
        "correctness_transitions": correctness_transitions,
    }


def extraction_convergence_trigger_details(
    current: Mapping[str, Any],
    adjacent_rows: Sequence[Mapping[str, Any]],
    *,
    limit_may_materially_affect_interpretation: bool = False,
) -> dict[str, Any]:
    """Apply the prespecified Stage 16 trigger with strict inequalities."""

    eligible = int(current["formal_eligible_tree_count"])
    functions = int(current["empirical_function_count"])
    mean_u = float(current.get("mean_U", current.get("mean_u")))
    function_ratios = [
        functions / max(1, int(row["empirical_function_count"])) for row in adjacent_rows
    ]
    mean_u_differences = [
        abs(mean_u - float(row.get("mean_U", row.get("mean_u"))))
        for row in adjacent_rows
    ]
    function_trigger = any(value > 3.0 for value in function_ratios)
    mean_u_trigger = any(value > 0.08 for value in mean_u_differences)
    count_trigger = eligible > 10_000
    limit_flag = bool(
        limit_may_materially_affect_interpretation
        or current.get("extraction_limit_materially_affects_interpretation", False)
    )
    triggered = count_trigger and (
        function_trigger or mean_u_trigger or limit_flag
    )
    return {
        "formal_eligible_count_exceeds_10000": count_trigger,
        "empirical_function_count_more_than_three_times_adjacent": function_trigger,
        "mean_U_differs_from_adjacent_by_more_than_0_08": mean_u_trigger,
        "extracted_limit_may_materially_affect_interpretation": limit_flag,
        "adjacent_empirical_function_ratios": function_ratios,
        "adjacent_absolute_mean_U_differences": mean_u_differences,
        "triggered": triggered,
    }


def should_run_extraction_convergence(
    current: Mapping[str, Any],
    adjacent_rows: Sequence[Mapping[str, Any]],
    *,
    limit_may_materially_affect_interpretation: bool = False,
) -> TriggerDecision:
    """Return the Stage 16 decision and its auditable component tests."""

    return TriggerDecision(
        extraction_convergence_trigger_details(
            current,
            adjacent_rows,
            limit_may_materially_affect_interpretation=limit_may_materially_affect_interpretation,
        )
    )


def focused_audit_trigger_details(
    earlier: Mapping[str, Any], later: Mapping[str, Any]
) -> dict[str, Any]:
    """Apply the exact Stage 17 adjacent-pair trigger."""

    earlier_n = int(earlier["training_sample_count"])
    later_n = int(later["training_sample_count"])
    added = later_n - earlier_n
    added_fraction = added / earlier_n if earlier_n else float("inf")
    small_addition = added >= 0 and added_fraction < 0.10
    mean_u_change = abs(
        float(later.get("mean_U", later.get("mean_u")))
        - float(earlier.get("mean_U", earlier.get("mean_u")))
    )
    f_left = max(1, int(earlier["empirical_function_count"]))
    f_right = max(1, int(later["empirical_function_count"]))
    e_left = max(1, int(earlier["formal_eligible_tree_count"]))
    e_right = max(1, int(later["formal_eligible_tree_count"]))
    function_factor = max(f_left, f_right) / min(f_left, f_right)
    eligible_factor = max(e_left, e_right) / min(e_left, e_right)
    change_trigger = mean_u_change > 0.08 or function_factor > 3.0 or eligible_factor > 3.0
    def complete_and_not_failed(row: Mapping[str, Any]) -> bool:
        if bool(row.get("failed", False)):
            return False
        if "complete" in row:
            return bool(row["complete"])
        return bool(
            str(row.get("run_status", "COMPLETE")).upper() == "COMPLETE"
            and str(row.get("complete_or_subset", "")).lower() == "complete"
        )

    both_complete = all(complete_and_not_failed(row) for row in (earlier, later))
    return {
        "added_training_samples": added,
        "added_training_fraction_of_earlier": added_fraction,
        "later_adds_fewer_than_10_percent": small_addition,
        "absolute_mean_U_change": mean_u_change,
        "empirical_function_count_factor": function_factor,
        "formal_eligible_tree_count_factor": eligible_factor,
        "change_trigger": change_trigger,
        "both_runs_complete_formal_sets": both_complete,
        "triggered": bool(small_addition and change_trigger and both_complete),
    }


def should_run_focused_audit(
    earlier: Mapping[str, Any], later: Mapping[str, Any]
) -> TriggerDecision:
    """Return the Stage 17 decision and its auditable component tests."""

    return TriggerDecision(focused_audit_trigger_details(earlier, later))


def detect_unstable_episodes(
    date_level: pd.DataFrame,
    context: pd.DataFrame | None = None,
    *,
    threshold: float = INSTABILITY_THRESHOLD,
) -> pd.DataFrame:
    """Identify maximal high-U runs without bridging a missing calendar date."""

    required = {"test_date", "U", "majority_correct"}
    missing = required.difference(date_level.columns)
    if missing:
        raise DataValidationError(f"date_level is missing {sorted(missing)}")
    frame = date_level.copy()
    frame["test_date"] = pd.to_datetime(frame["test_date"], errors="raise")
    frame = frame.sort_values("test_date", kind="stable").reset_index(drop=True)
    _dates(frame["test_date"], name="test_date")
    if context is not None:
        extra = context.copy()
        if "test_date" not in extra and "date" in extra:
            extra = extra.rename(columns={"date": "test_date"})
        if "test_date" not in extra:
            raise DataValidationError("episode context needs a test_date/date column.")
        extra["test_date"] = pd.to_datetime(extra["test_date"], errors="raise")
        if extra["test_date"].duplicated().any():
            raise DataValidationError("episode context contains duplicate dates.")
        frame = frame.merge(extra, on="test_date", how="left", validate="one_to_one")

    unstable = frame.loc[pd.to_numeric(frame["U"], errors="raise") > float(threshold)].copy()
    columns = [
        "origin_id", "episode_id", "start_date", "end_date", "number_calendar_days",
        "number_valid_supervised_dates", "mean_U", "maximum_U", "majority_error_rate",
        "mean_absolute_next_day_co2_change", "mean_recent_co2_variability", "mean_recent_slope",
        "mean_coverage_ratio", "minimum_coverage_ratio", "mean_valid_hours",
    ]
    if unstable.empty:
        return pd.DataFrame(columns=columns)
    breaks = unstable["test_date"].diff().ne(DAY).cumsum()
    origin_id = str(frame["origin_id"].iloc[0]) if "origin_id" in frame else None
    rows: list[dict[str, Any]] = []
    for number, (_, group) in enumerate(unstable.groupby(breaks, sort=False), start=1):
        start = pd.Timestamp(group["test_date"].min())
        end = pd.Timestamp(group["test_date"].max())

        def mean_column(*names: str, absolute: bool = False) -> float | None:
            for name in names:
                if name in group:
                    values = pd.to_numeric(group[name], errors="coerce")
                    values = values.abs() if absolute else values
                    return float(values.mean()) if values.notna().any() else None
            return None

        def min_column(*names: str) -> float | None:
            for name in names:
                if name in group:
                    values = pd.to_numeric(group[name], errors="coerce")
                    return float(values.min()) if values.notna().any() else None
            return None

        rows.append(
            {
                "origin_id": origin_id,
                "episode_id": f"{origin_id or 'origin'}_episode_{number:03d}",
                "start_date": start.date().isoformat(),
                "end_date": end.date().isoformat(),
                "number_calendar_days": int((end - start) / DAY) + 1,
                "number_valid_supervised_dates": len(group),
                "mean_U": float(pd.to_numeric(group["U"]).mean()),
                "maximum_U": float(pd.to_numeric(group["U"]).max()),
                "majority_error_rate": float(1.0 - group["majority_correct"].astype(bool).mean()),
                "mean_absolute_next_day_co2_change": mean_column("target_delta", absolute=True),
                "mean_recent_co2_variability": mean_column("co2_std_30", "recent_co2_variability"),
                "mean_recent_slope": mean_column("co2_slope_30", "recent_slope"),
                "mean_coverage_ratio": mean_column("coverage_ratio"),
                "minimum_coverage_ratio": min_column("coverage_ratio"),
                "mean_valid_hours": mean_column("daily_valid_hours", "valid_hours_t"),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def compare_overlapping_episodes(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    left_origin_id: str,
    right_origin_id: str,
) -> pd.DataFrame:
    """Classify high-U runs on the common-date domain of an origin pair."""

    a = left.loc[:, ["test_date", "U"]].copy()
    b = right.loc[:, ["test_date", "U"]].copy()
    a["test_date"] = pd.to_datetime(a["test_date"], errors="raise")
    b["test_date"] = pd.to_datetime(b["test_date"], errors="raise")
    common = a.merge(b, on="test_date", suffixes=("_left", "_right"), validate="one_to_one")
    common = common.sort_values("test_date", kind="stable").reset_index(drop=True)
    if common.empty:
        return pd.DataFrame(
            [{
                "origin_id_left": left_origin_id, "origin_id_right": right_origin_id,
                "common_test_date_count": 0, "episode_side": None, "episode_number": None,
                "start_date": None, "end_date": None, "classification": "NO_COMMON_DATES",
                "overlap_date_count": 0,
            }]
        )

    left_high = set(common.loc[common["U_left"] > 0.50, "test_date"])
    right_high = set(common.loc[common["U_right"] > 0.50, "test_date"])

    def runs(dates: set[pd.Timestamp]) -> list[set[pd.Timestamp]]:
        ordered = sorted(dates)
        result: list[set[pd.Timestamp]] = []
        for date in ordered:
            if not result or date - max(result[-1]) != DAY:
                result.append({date})
            else:
                result[-1].add(date)
        return result

    left_runs = runs(left_high)
    right_runs = runs(right_high)
    rows: list[dict[str, Any]] = []
    matched_right: set[int] = set()
    for number, episode in enumerate(left_runs, start=1):
        matches = [(index, other, len(episode & other)) for index, other in enumerate(right_runs) if episode & other]
        if not matches:
            classification = "removed"
            overlap_count = 0
        else:
            index, other, overlap_count = max(matches, key=lambda item: (item[2], -item[0]))
            matched_right.add(index)
            if episode == other:
                classification = "preserved"
            elif other < episode:
                classification = "shortened"
            elif episode < other:
                classification = "extended"
            else:
                # Partial overlaps can move both boundaries.  The protocol's
                # allowed vocabulary has no "reshaped" category, so route
                # deterministically by common-support episode size.
                classification = "shortened" if len(other) <= len(episode) else "extended"
        rows.append(
            {
                "origin_id_left": left_origin_id, "origin_id_right": right_origin_id,
                "common_test_date_count": len(common), "episode_side": "earlier",
                "episode_number": number, "start_date": min(episode).date().isoformat(),
                "end_date": max(episode).date().isoformat(), "classification": classification,
                "overlap_date_count": overlap_count,
            }
        )
    for index, episode in enumerate(right_runs):
        if index not in matched_right:
            rows.append(
                {
                    "origin_id_left": left_origin_id, "origin_id_right": right_origin_id,
                    "common_test_date_count": len(common), "episode_side": "later",
                    "episode_number": index + 1, "start_date": min(episode).date().isoformat(),
                    "end_date": max(episode).date().isoformat(), "classification": "newly_identified",
                    "overlap_date_count": 0,
                }
            )
    if not rows:
        rows.append(
            {
                "origin_id_left": left_origin_id, "origin_id_right": right_origin_id,
                "common_test_date_count": len(common), "episode_side": None,
                "episode_number": None, "start_date": None, "end_date": None,
                "classification": "NO_UNSTABLE_EPISODES_ON_COMMON_DATES", "overlap_date_count": 0,
            }
        )
    return pd.DataFrame(rows)
