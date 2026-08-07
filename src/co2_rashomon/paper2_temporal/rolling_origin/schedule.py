"""Pure calendar scheduling for yearly MHD rolling origins.

Origin selection in this module uses dates and requested sample counts only.
Targets are computed only after each partition has been selected and are used
solely for the prespecified readiness checks.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ...errors import DataValidationError
from ...splitting import apply_target_threshold, fit_target_threshold
from ..analysis import select_common_periods


_DAY = pd.Timedelta(days=1)


def _date_hash(index: pd.DatetimeIndex) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(index.asi8, dtype=np.int64).tobytes()
    ).hexdigest()


def _label_hash(target: pd.Series) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(target.to_numpy(dtype=np.uint8)).tobytes()
    ).hexdigest()


def _class_counts(target: pd.Series) -> dict[str, int]:
    counts = target.value_counts().to_dict()
    return {"0": int(counts.get(0, 0)), "1": int(counts.get(1, 0))}


def _require_dated_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise DataValidationError("supervised must be a non-empty pandas DataFrame.")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise DataValidationError("supervised must use a DatetimeIndex.")
    if frame.index.hasnans or frame.index.has_duplicates:
        raise DataValidationError("supervised dates must be present and unique.")
    if not frame.index.is_monotonic_increasing:
        raise DataValidationError("supervised dates must be strictly increasing.")
    if not frame.index.equals(frame.index.normalize()):
        raise DataValidationError("supervised dates must be normalized calendar days.")
    required = {"target_timestamp", "target_delta", "target_is_imputed"}
    missing = required.difference(frame.columns)
    if missing:
        raise DataValidationError(f"supervised is missing columns: {sorted(missing)}")
    return frame.copy()


def partition_is_gap_safe(frame: pd.DataFrame, daily: pd.DataFrame) -> bool:
    """Return whether every feature and target uses a complete calendar history."""

    if frame.empty or not isinstance(daily.index, pd.DatetimeIndex):
        return False
    expected_daily = pd.date_range(
        daily.index.min(), daily.index.max(), freq="D", name=daily.index.name
    )
    if not daily.index.equals(expected_daily):
        return False
    target_dates = pd.DatetimeIndex(pd.to_datetime(frame["target_timestamp"]))
    exact_target = np.array_equal(
        target_dates.to_numpy(),
        (frame.index + pd.Timedelta(days=1)).to_numpy(),
    )
    available = daily["co2"].notna()
    complete_history = available.astype(int).rolling(30, min_periods=30).sum().eq(30)
    observed_next_day = available.shift(-1, fill_value=False)
    eligible = complete_history & observed_next_day
    return bool(exact_target and frame.index.isin(eligible.index[eligible]).all())


@dataclass(frozen=True)
class OriginCandidate:
    """One complete validation/test candidate on the annual lattice."""

    origin_id: str
    nominal_evaluation_end: pd.Timestamp
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    targets: Mapping[str, pd.Series]
    record: Mapping[str, Any]


@dataclass(frozen=True)
class OriginSchedule:
    """Complete retained candidates and the first incomplete prior anchor."""

    candidates: tuple[OriginCandidate, ...]
    termination: Mapping[str, Any]
    rules: Mapping[str, Any]

    @property
    def ready(self) -> tuple[OriginCandidate, ...]:
        return tuple(item for item in self.candidates if bool(item.record["ready"]))

    @property
    def excluded(self) -> tuple[OriginCandidate, ...]:
        return tuple(item for item in self.candidates if not bool(item.record["ready"]))


def _candidate_record(
    *,
    origin_id: str,
    nominal_end: pd.Timestamp,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    targets: Mapping[str, pd.Series],
    daily: pd.DataFrame,
    rationale: Mapping[str, Any],
    minimum_training_samples: int,
    minimum_validation_samples: int,
    minimum_test_samples: int,
) -> dict[str, Any]:
    frames = {"train": train, "validation": validation, "test": test}
    train_validation_purge = int((validation.index.min() - train.index.max()) / _DAY)
    validation_test_purge = int((test.index.min() - validation.index.max()) / _DAY)
    gap_safe = {name: partition_is_gap_safe(frame, daily) for name, frame in frames.items()}
    label_alignment = {
        name: target.index.equals(frames[name].index) and len(target) == len(frames[name])
        for name, target in targets.items()
    }
    unique_dates = {name: not frame.index.has_duplicates for name, frame in frames.items()}
    pairwise_disjoint = bool(
        train.index.intersection(validation.index).empty
        and train.index.intersection(test.index).empty
        and validation.index.intersection(test.index).empty
    )

    failures: list[str] = []
    if len(train) < minimum_training_samples:
        failures.append(f"training_samples_below_{minimum_training_samples}")
    if len(validation) < minimum_validation_samples:
        failures.append(f"validation_samples_below_{minimum_validation_samples}")
    if len(test) < minimum_test_samples:
        failures.append(f"test_samples_below_{minimum_test_samples}")
    for name, target in targets.items():
        if target.nunique() != 2:
            failures.append(f"both_target_classes_not_present_in_{name}")
    if train_validation_purge <= 30:
        failures.append("training_validation_purge_not_strictly_greater_than_30_days")
    if validation_test_purge <= 30:
        failures.append("validation_test_purge_not_strictly_greater_than_30_days")
    if not all(gap_safe.values()):
        failures.append("feature_crosses_calendar_gap")
    if not all(label_alignment.values()):
        failures.append("dates_and_labels_not_exactly_aligned")
    if not all(unique_dates.values()):
        failures.append("duplicate_supervised_date")
    if not pairwise_disjoint:
        failures.append("date_present_in_multiple_partitions")

    record: dict[str, Any] = {
        "origin_id": origin_id,
        "nominal_evaluation_end": nominal_end.date().isoformat(),
        "candidate_anchor_date": nominal_end.date().isoformat(),
        "actual_evaluation_end": test.index.max().date().isoformat(),
        "training_start": train.index.min().date().isoformat(),
        "training_end": train.index.max().date().isoformat(),
        "validation_start": validation.index.min().date().isoformat(),
        "validation_end": validation.index.max().date().isoformat(),
        "test_start": test.index.min().date().isoformat(),
        "test_end": test.index.max().date().isoformat(),
        "training_samples": int(len(train)),
        "train_samples": int(len(train)),
        "train_sample_count": int(len(train)),
        "validation_samples": int(len(validation)),
        "validation_sample_count": int(len(validation)),
        "test_samples": int(len(test)),
        "test_sample_count": int(len(test)),
        "training_validation_purge_calendar_days": train_validation_purge,
        "training_to_validation_purge_days": train_validation_purge,
        "train_validation_purge_days": train_validation_purge,
        "validation_test_purge_calendar_days": validation_test_purge,
        "validation_to_test_purge_days": validation_test_purge,
        "validation_test_purge_days": validation_test_purge,
        "class_counts": {name: _class_counts(target) for name, target in targets.items()},
        "date_sha256": {name: _date_hash(frame.index) for name, frame in frames.items()},
        "label_sha256": {name: _label_hash(target) for name, target in targets.items()},
        "target_threshold_ppm": float(fit_target_threshold(train["target_delta"], "zero")),
        "target_threshold_fit_scope": "this_origin_training_partition_only",
        "gap_safe_by_partition": gap_safe,
        "no_feature_crosses_calendar_gap": bool(all(gap_safe.values())),
        "date_label_alignment_by_partition": label_alignment,
        "all_dates_and_labels_align_exactly": bool(all(label_alignment.values())),
        "unique_dates_by_partition": unique_dates,
        "no_duplicate_supervised_dates": bool(all(unique_dates.values())),
        "partitions_pairwise_disjoint": pairwise_disjoint,
        "partition_order_valid": bool(
            train.index.max() < validation.index.min() < test.index.min()
        ),
        "both_purges_strictly_greater_than_30_days": bool(
            train_validation_purge > 30 and validation_test_purge > 30
        ),
        "complete_validation_block": len(validation) == 365,
        "complete_test_block": len(test) == 365,
        "ready": not failures,
        "readiness_status": "READY" if not failures else "NOT READY",
        "exclusion_reasons": failures,
        "exclusion_reason": ";".join(failures),
        "calendar_selection_rationale": dict(rationale),
        "performance_or_instability_used_for_selection": False,
        "performance_used_for_selection": False,
        "praxis_results_used_for_selection": False,
        "instability_used_for_selection": False,
        "model_results_used_for_selection": False,
        "test_performance_used_for_readiness": False,
        "test_results_used_for_readiness": False,
        "labels_computed_after_calendar_partition_selection": True,
    }
    return record


def generate_origin_schedule(
    supervised: pd.DataFrame,
    daily: pd.DataFrame,
    *,
    validation_count: int = 365,
    test_count: int = 365,
    purge_days: int = 30,
    step_calendar_years: int = 1,
    minimum_training_samples: int = 500,
    minimum_validation_samples: int = 250,
    minimum_test_samples: int = 250,
    target_method: str = "zero",
) -> OriginSchedule:
    """Generate every complete backward yearly origin and retain exclusions.

    The last valid supervised date is the nominal endpoint of the most recent
    test block.  Exact calendar years are subtracted from that endpoint.  At
    each nominal endpoint, the accepted fixed-period date/count-only selector
    chooses the final test block, the final validation block strictly more than
    the purge before it, and the last eligible training date strictly more than
    the purge before validation.  Generation stops before the first older
    endpoint without complete validation and test blocks.
    """

    frame = _require_dated_frame(supervised)
    if target_method != "zero":
        raise DataValidationError("The rolling-origin next-day direction target is locked to zero.")
    for value, name in (
        (validation_count, "validation_count"),
        (test_count, "test_count"),
        (purge_days, "purge_days"),
        (step_calendar_years, "step_calendar_years"),
        (minimum_training_samples, "minimum_training_samples"),
        (minimum_validation_samples, "minimum_validation_samples"),
        (minimum_test_samples, "minimum_test_samples"),
    ):
        if isinstance(value, bool) or int(value) < 1:
            raise DataValidationError(f"{name} must be a positive integer.")
    if purge_days != 30:
        raise DataValidationError("The rolling-origin purge is locked to 30 days.")
    if step_calendar_years != 1:
        raise DataValidationError("The rolling-origin step is locked to one calendar year.")

    last_valid = pd.Timestamp(frame.index.max())
    reverse_candidates: list[OriginCandidate] = []
    offset = 0
    termination: dict[str, Any] | None = None
    while True:
        nominal_end = last_valid - pd.DateOffset(years=offset * step_calendar_years)
        truncated = frame.loc[frame.index <= nominal_end]
        available_test = min(len(truncated), test_count)
        if len(truncated) >= test_count:
            provisional_test = truncated.iloc[-test_count:]
            validation_candidates = truncated.loc[
                truncated.index < provisional_test.index.min() - pd.Timedelta(days=purge_days)
            ]
            available_validation = min(len(validation_candidates), validation_count)
        else:
            available_validation = 0
        if len(truncated) < test_count or available_validation < validation_count:
            termination = {
                "first_incomplete_prior_nominal_evaluation_end": nominal_end.date().isoformat(),
                "available_test_valid_supervised_dates": int(available_test),
                "required_test_valid_supervised_dates": int(test_count),
                "available_validation_valid_supervised_dates": int(available_validation),
                "required_validation_valid_supervised_dates": int(validation_count),
                "candidate_retained": False,
                "reason": "first_prior_anchor_without_complete_validation_and_test_blocks",
            }
            break

        train_end, validation, test, rationale = select_common_periods(
            truncated,
            test_count=test_count,
            validation_count=validation_count,
            purge_days=purge_days,
        )
        train = frame.loc[frame.index <= train_end].copy()
        threshold = fit_target_threshold(train["target_delta"], target_method)
        targets = {
            "train": apply_target_threshold(train, threshold),
            "validation": apply_target_threshold(validation, threshold),
            "test": apply_target_threshold(test, threshold),
        }
        origin_id = f"origin_{nominal_end:%Y%m%d}"
        record = _candidate_record(
            origin_id=origin_id,
            nominal_end=nominal_end,
            train=train,
            validation=validation,
            test=test,
            targets=targets,
            daily=daily,
            rationale=rationale,
            minimum_training_samples=minimum_training_samples,
            minimum_validation_samples=minimum_validation_samples,
            minimum_test_samples=minimum_test_samples,
        )
        reverse_candidates.append(
            OriginCandidate(
                origin_id=origin_id,
                nominal_evaluation_end=nominal_end,
                train=train,
                validation=validation,
                test=test,
                targets=targets,
                record=record,
            )
        )
        offset += 1

    candidates: list[OriginCandidate] = []
    for order, item in enumerate(reversed(reverse_candidates), start=1):
        record = dict(item.record)
        record["origin_order"] = order
        candidates.append(
            OriginCandidate(
                origin_id=item.origin_id,
                nominal_evaluation_end=item.nominal_evaluation_end,
                train=item.train,
                validation=item.validation,
                test=item.test,
                targets=item.targets,
                record=record,
            )
        )

    if not candidates or termination is None:
        raise DataValidationError("The calendar lattice produced no complete origin candidates.")
    rules = {
        "selection_basis": "calendar_dates_and_requested_sample_counts_only",
        "performance_baseline_praxis_function_count_instability_used": False,
        "nominal_anchor": "last_valid_supervised_date",
        "last_valid_supervised_date": last_valid.date().isoformat(),
        "direction": "backward",
        "step_calendar_years": int(step_calendar_years),
        "validation_valid_supervised_dates": int(validation_count),
        "test_valid_supervised_dates": int(test_count),
        "purge_days": int(purge_days),
        "purge_comparison": "strictly_greater_than",
        "termination_rule": "stop_before_first_prior_anchor_without_complete_validation_and_test_blocks",
        "output_order": "evaluation_time_ascending",
    }
    return OriginSchedule(tuple(candidates), termination, rules)


__all__ = [
    "OriginCandidate",
    "OriginSchedule",
    "generate_origin_schedule",
    "partition_is_gap_safe",
]
