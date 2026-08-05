"""Pure analysis helpers for the Paper 2 temporal-persistence pilot.

The functions in this module intentionally perform no file I/O.  They keep the
new temporal experiment independent of the frozen Paper 1 implementation while
retaining its basic data contracts (daily timestamps, binary predictions, and
calendar-time purge gaps).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
from typing import Any

import numpy as np
import pandas as pd

from ..errors import DataValidationError


_DAY = pd.Timedelta(days=1)
_WARMUP_DAYS = 29
_INSTABILITY_THRESHOLD = 0.50
_FUNCTION_HASH_PROTOCOL = "paper2-temporal-combined-predictions-v1"


@dataclass(frozen=True)
class TrainingFrameSelection:
    """One independently sliced training-history condition.

    ``daily`` includes the 29 calendar days before ``history_start`` and the
    target day after the last selected origin.  ``supervised`` contains only
    eligible training origins from ``history_start`` through ``train_end``;
    consequently, no warm-up date is a training origin.  Callers should build
    the condition's features afresh from ``daily`` and use ``supervised.index``
    as the required origin-date alignment.
    """

    daily: pd.DataFrame
    supervised: pd.DataFrame
    history_years: int | None
    history_start: pd.Timestamp
    first_training_origin: pd.Timestamp
    train_end: pd.Timestamp
    warmup_start: pd.Timestamp
    warmup_days: int
    raw_daily_end: pd.Timestamp


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise DataValidationError(f"{name} must be a positive integer.")
    integer = int(value)
    if integer < 1:
        raise DataValidationError(f"{name} must be a positive integer.")
    return integer


def _nonnegative_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise DataValidationError(f"{name} must be a non-negative integer.")
    integer = int(value)
    if integer < 0:
        raise DataValidationError(f"{name} must be a non-negative integer.")
    return integer


def _timestamp(value: object, name: str) -> pd.Timestamp:
    try:
        result = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"{name} is not a valid timestamp: {value!r}.") from exc
    if pd.isna(result):
        raise DataValidationError(f"{name} must not be missing.")
    if result != result.normalize():
        raise DataValidationError(f"{name} must identify a UTC/local calendar day at midnight.")
    return result


def _dated_frame(
    frame: pd.DataFrame,
    name: str,
    *,
    require_nonempty: bool = True,
    require_sorted: bool = True,
) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise DataValidationError(f"{name} must be a pandas DataFrame.")
    if require_nonempty and frame.empty:
        raise DataValidationError(f"{name} must not be empty.")

    result = frame.copy()
    if isinstance(result.index, pd.DatetimeIndex):
        dates = result.index
    elif "date" in result.columns:
        try:
            dates = pd.DatetimeIndex(pd.to_datetime(result["date"], errors="raise"))
        except (TypeError, ValueError) as exc:
            raise DataValidationError(f"{name}.date contains invalid timestamps.") from exc
        result = result.drop(columns="date")
    elif "timestamp" in result.columns:
        try:
            dates = pd.DatetimeIndex(pd.to_datetime(result["timestamp"], errors="raise"))
        except (TypeError, ValueError) as exc:
            raise DataValidationError(f"{name}.timestamp contains invalid timestamps.") from exc
        result = result.drop(columns="timestamp")
    else:
        raise DataValidationError(
            f"{name} must have a DatetimeIndex or a date/timestamp column."
        )

    if dates.hasnans:
        raise DataValidationError(f"{name} contains missing dates.")
    if dates.has_duplicates:
        raise DataValidationError(f"{name} contains duplicate dates.")
    if len(dates) and not dates.equals(dates.normalize()):
        raise DataValidationError(f"{name} dates must be normalized calendar days.")
    if require_sorted and not dates.is_monotonic_increasing:
        raise DataValidationError(f"{name} dates must be strictly increasing.")

    result.index = pd.DatetimeIndex(dates, name="date")
    if not require_sorted:
        result = result.sort_index(kind="stable")
    return result


def _same_timezone(index: pd.DatetimeIndex, value: pd.Timestamp, name: str) -> None:
    if (index.tz is None) != (value.tz is None):
        raise DataValidationError(f"{name} timezone does not match the frame index.")


def select_common_periods(
    supervised: pd.DataFrame,
    test_count: int = 365,
    validation_count: int = 365,
    purge_days: int = 30,
) -> tuple[pd.Timestamp, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Select fixed validation and test samples without consulting outcomes.

    The final ``test_count`` valid supervised origins are the common test set.
    The common validation set is the last ``validation_count`` origins that are
    strictly more than ``purge_days`` before the first test origin.  ``train_end``
    is then the last origin strictly more than ``purge_days`` before the first
    validation origin.  Thus a 30-day request always produces calendar
    differences greater than 30 days, never greater-than-or-equal semantics.

    Returns ``(train_end, common_validation, common_test, rationale)``.
    """

    frame = _dated_frame(supervised, "supervised")
    n_test = _positive_integer(test_count, "test_count")
    n_validation = _positive_integer(validation_count, "validation_count")
    purge = _nonnegative_integer(purge_days, "purge_days")
    dates = frame.index

    if len(frame) < n_test:
        raise DataValidationError(
            f"Only {len(frame)} supervised samples are available; {n_test} test samples "
            "were requested."
        )
    common_test = frame.iloc[-n_test:].copy()
    test_start = common_test.index.min()
    validation_candidates = frame.loc[frame.index < test_start - pd.Timedelta(days=purge)]
    if len(validation_candidates) < n_validation:
        raise DataValidationError(
            "Insufficient supervised samples for the requested validation set after "
            f"the strict >{purge}-day validation/test purge."
        )
    common_validation = validation_candidates.iloc[-n_validation:].copy()
    validation_start = common_validation.index.min()
    training_candidates = frame.loc[
        frame.index < validation_start - pd.Timedelta(days=purge)
    ]
    if training_candidates.empty:
        raise DataValidationError(
            "No training origin remains after the strict training/validation purge."
        )
    train_end = pd.Timestamp(training_candidates.index.max())

    train_validation_difference = validation_start - train_end
    validation_test_difference = test_start - common_validation.index.max()
    minimum_difference = pd.Timedelta(days=purge)
    if not (
        train_validation_difference > minimum_difference
        and validation_test_difference > minimum_difference
    ):
        raise AssertionError("Common-period selection violated strict purge semantics.")

    rationale: dict[str, Any] = {
        "selection_basis": "date_and_requested_sample_counts_only",
        "model_performance_or_instability_consulted": False,
        "test_rule": f"final {n_test} valid supervised origin dates",
        "validation_rule": (
            f"final {n_validation} valid supervised origin dates strictly more than "
            f"{purge} calendar days before the first common test origin"
        ),
        "train_end_rule": (
            f"last valid supervised origin strictly more than {purge} calendar days "
            "before the first common validation origin"
        ),
        "purge_comparison": "strict_greater_than",
        "purge_days": purge,
        "train_end": train_end.date().isoformat(),
        "validation_start": validation_start.date().isoformat(),
        "validation_end": common_validation.index.max().date().isoformat(),
        "validation_sample_count": len(common_validation),
        "test_start": test_start.date().isoformat(),
        "test_end": common_test.index.max().date().isoformat(),
        "test_sample_count": len(common_test),
        "train_to_validation_calendar_difference_days": int(
            train_validation_difference / _DAY
        ),
        "validation_to_test_calendar_difference_days": int(
            validation_test_difference / _DAY
        ),
        "excluded_supervised_origins_between_train_and_validation": int(
            ((dates > train_end) & (dates < validation_start)).sum()
        ),
        "excluded_supervised_origins_between_validation_and_test": int(
            (
                (dates > common_validation.index.max())
                & (dates < common_test.index.min())
            ).sum()
        ),
    }
    return train_end, common_validation, common_test, rationale


def select_training_frame(
    full_daily: pd.DataFrame,
    full_supervised: pd.DataFrame,
    train_end: object,
    years: int | None,
) -> TrainingFrameSelection:
    """Slice one history condition from raw daily data and supervised origins.

    Finite histories start at ``train_end - DateOffset(years=years)``.  The raw
    daily slice begins 29 calendar days earlier, which supplies the pilot's
    maximum 30-day feature lookback without admitting warm-up dates as training
    origins.  The slice ends on the final selected target day.  Calendar gaps
    must already be represented by rows (normally with missing CO2); absent
    calendar rows are rejected because rolling features could otherwise bridge
    them.
    """

    daily = _dated_frame(full_daily, "full_daily")
    supervised = _dated_frame(full_supervised, "full_supervised")
    cutoff = _timestamp(train_end, "train_end")
    _same_timezone(daily.index, cutoff, "train_end")
    _same_timezone(supervised.index, cutoff, "train_end")
    if cutoff not in supervised.index:
        raise DataValidationError("train_end must be an available supervised origin date.")

    if years is None:
        history_years = None
        eligible_through_cutoff = supervised.loc[supervised.index <= cutoff]
        if eligible_through_cutoff.empty:
            raise DataValidationError("No supervised origins occur on or before train_end.")
        history_start = pd.Timestamp(eligible_through_cutoff.index.min())
    else:
        history_years = _positive_integer(years, "years")
        history_start = cutoff - pd.DateOffset(years=history_years)
        history_start = _timestamp(history_start, "history_start")

    warmup_start = history_start - pd.Timedelta(days=_WARMUP_DAYS)
    if warmup_start < daily.index.min():
        raise DataValidationError(
            f"The {history_years or 'all-available'} history lacks the required "
            f"{_WARMUP_DAYS}-day raw-daily warm-up."
        )

    selected_supervised = supervised.loc[
        (supervised.index >= history_start) & (supervised.index <= cutoff)
    ].copy()
    if selected_supervised.empty:
        raise DataValidationError("The requested history contains no supervised origins.")
    if selected_supervised.index.min() < history_start:
        raise AssertionError("A warm-up origin leaked into the training frame.")

    if "target_timestamp" in selected_supervised.columns:
        try:
            target_dates = pd.DatetimeIndex(
                pd.to_datetime(selected_supervised["target_timestamp"], errors="raise")
            )
        except (TypeError, ValueError) as exc:
            raise DataValidationError(
                "full_supervised.target_timestamp contains invalid dates."
            ) from exc
        if target_dates.hasnans:
            raise DataValidationError("Training target timestamps must not be missing.")
        expected_targets = selected_supervised.index + _DAY
        if not target_dates.equals(expected_targets):
            raise DataValidationError(
                "Every supervised target must be exactly one calendar day after its origin."
            )
        raw_daily_end = pd.Timestamp(target_dates.max())
    else:
        raw_daily_end = cutoff + _DAY

    if raw_daily_end > daily.index.max():
        raise DataValidationError("full_daily does not contain the last training target day.")
    selected_daily = daily.loc[
        (daily.index >= warmup_start) & (daily.index <= raw_daily_end)
    ].copy()
    expected_daily_index = pd.date_range(
        warmup_start,
        raw_daily_end,
        freq="D",
        tz=daily.index.tz,
        name="date",
    )
    if not selected_daily.index.equals(expected_daily_index):
        missing = expected_daily_index.difference(selected_daily.index)
        preview = [value.date().isoformat() for value in missing[:5]]
        raise DataValidationError(
            "The raw-daily history omits calendar rows and could bridge a gap; "
            f"first missing dates: {preview}."
        )
    if selected_daily.index[:_WARMUP_DAYS].max() >= history_start:
        raise AssertionError("The raw-daily warm-up is not exactly 29 prior days.")

    return TrainingFrameSelection(
        daily=selected_daily,
        supervised=selected_supervised,
        history_years=history_years,
        history_start=history_start,
        first_training_origin=pd.Timestamp(selected_supervised.index.min()),
        train_end=cutoff,
        warmup_start=warmup_start,
        warmup_days=_WARMUP_DAYS,
        raw_daily_end=raw_daily_end,
    )


def _binary_matrix(values: object, name: str) -> np.ndarray:
    matrix = np.asarray(values)
    if matrix.ndim != 2 or matrix.shape[0] < 1 or matrix.shape[1] < 1:
        raise DataValidationError(
            f"{name} must have shape (at least one model, at least one sample)."
        )
    try:
        numeric = matrix.astype(float)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"{name} must contain numeric binary predictions.") from exc
    if not np.isfinite(numeric).all() or not np.isin(numeric, (0.0, 1.0)).all():
        raise DataValidationError(f"{name} must contain only finite binary predictions.")
    return np.ascontiguousarray(numeric.astype(np.uint8))


def _binary_vector(values: object, expected_length: int, name: str) -> np.ndarray:
    vector = np.asarray(values)
    if vector.ndim != 1 or len(vector) != expected_length:
        raise DataValidationError(f"{name} must be a one-dimensional aligned vector.")
    try:
        numeric = vector.astype(float)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"{name} must contain numeric binary values.") from exc
    if not np.isfinite(numeric).all() or not np.isin(numeric, (0.0, 1.0)).all():
        raise DataValidationError(f"{name} must contain only finite binary values.")
    return numeric.astype(np.uint8)


def _validated_dates(values: object, expected_length: int, name: str) -> pd.DatetimeIndex:
    try:
        dates = pd.DatetimeIndex(pd.to_datetime(values, errors="raise"), name="date")
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"{name} contains invalid timestamps.") from exc
    if len(dates) != expected_length:
        raise DataValidationError(f"{name} length does not match the samples.")
    if dates.hasnans or dates.has_duplicates:
        raise DataValidationError(f"{name} must contain unique, non-missing dates.")
    if not dates.equals(dates.normalize()):
        raise DataValidationError(f"{name} must contain normalized calendar dates.")
    if not dates.is_monotonic_increasing:
        raise DataValidationError(f"{name} must be strictly increasing.")
    return dates


def point_instability_table(
    predictions: object,
    y_true: object,
    timestamps: object,
) -> pd.DataFrame:
    """Compute function-weighted point instability using exact ``U > 0.50``.

    Tied binary votes use the frozen pilot convention of predicting class one.
    Unlike the older configurable Paper 1 helper, this function deliberately
    treats ``U == 0.50`` as stable, as required by the Paper 2 pilot protocol.
    """

    binary = _binary_matrix(predictions, "predictions")
    truth = _binary_vector(y_true, binary.shape[1], "y_true")
    dates = _validated_dates(timestamps, binary.shape[1], "timestamps")

    if isinstance(y_true, pd.Series) and isinstance(y_true.index, pd.DatetimeIndex):
        truth_dates = pd.DatetimeIndex(y_true.index, name="date")
        if not truth_dates.equals(dates):
            raise DataValidationError("y_true and timestamps are not exactly date-aligned.")

    positive_vote_fraction = binary.mean(axis=0)
    instability_u = 4.0 * positive_vote_fraction * (1.0 - positive_vote_fraction)
    majority_prediction = (positive_vote_fraction >= 0.5).astype(np.uint8)
    majority_correct = majority_prediction == truth
    correct_model_fraction = (binary == truth[np.newaxis, :]).mean(axis=0)
    unanimous = (positive_vote_fraction == 0.0) | (positive_vote_fraction == 1.0)
    above = instability_u > _INSTABILITY_THRESHOLD
    category = np.select(
        (
            ~above & majority_correct,
            ~above & ~majority_correct,
            above & majority_correct,
            above & ~majority_correct,
        ),
        (
            "stable_correct",
            "stable_incorrect",
            "unstable_majority_correct",
            "unstable_majority_incorrect",
        ),
        default="invalid",
    )

    return pd.DataFrame(
        {
            "true_class": truth,
            "positive_vote_fraction": positive_vote_fraction,
            "instability_u": instability_u,
            "correct_model_fraction": correct_model_fraction,
            "majority_prediction": majority_prediction,
            "majority_correct": majority_correct,
            "unanimous": unanimous,
            "instability_above_0_50": above,
            "instability_category": category,
        },
        index=dates,
    )


def combined_function_hash_manifest(
    validation_predictions: object,
    test_predictions: object,
) -> pd.DataFrame:
    """Return deterministic hashes and groups for validation+test functions.

    Inputs are canonicalized to C-contiguous ``uint8`` arrays before hashing, so
    hashes do not depend on the caller's integer width, boolean representation,
    or memory layout.  The representative is always the first extracted model
    with a signature, matching Paper 1's deterministic representative rule.
    """

    validation = _binary_matrix(validation_predictions, "validation_predictions")
    test = _binary_matrix(test_predictions, "test_predictions")
    if validation.shape[0] != test.shape[0]:
        raise DataValidationError(
            "Validation and test prediction matrices must contain the same models."
        )

    header = (
        _FUNCTION_HASH_PROTOCOL.encode("ascii")
        + validation.shape[1].to_bytes(8, "big")
        + test.shape[1].to_bytes(8, "big")
    )
    combined = np.concatenate((validation, test), axis=1)
    hashes: list[str] = []
    groups_by_hash: dict[str, list[int]] = {}
    bytes_by_hash: dict[str, bytes] = {}
    for model_index, signature in enumerate(combined):
        signature_bytes = np.ascontiguousarray(signature, dtype=np.uint8).tobytes()
        digest = hashlib.sha256(header + signature_bytes).hexdigest()
        if digest in bytes_by_hash and bytes_by_hash[digest] != signature_bytes:
            raise RuntimeError("A SHA-256 collision occurred between prediction functions.")
        bytes_by_hash.setdefault(digest, signature_bytes)
        groups_by_hash.setdefault(digest, []).append(model_index)
        hashes.append(digest)

    function_id_by_hash = {
        digest: f"function_{position:04d}"
        for position, digest in enumerate(groups_by_hash, start=1)
    }
    rows: list[dict[str, Any]] = []
    for model_index, digest in enumerate(hashes):
        members = groups_by_hash[digest]
        representative = members[0]
        rows.append(
            {
                "model_index": model_index,
                "empirical_function_id": function_id_by_hash[digest],
                "combined_validation_test_prediction_sha256": digest,
                "representative_model_index": representative,
                "is_representative": model_index == representative,
                "equivalence_group_size": len(members),
                "validation_sample_count": validation.shape[1],
                "test_sample_count": test.shape[1],
                "hash_protocol": _FUNCTION_HASH_PROTOCOL,
            }
        )
    return pd.DataFrame(rows)


_POINT_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "true_class": ("true_label", "target"),
    "positive_vote_fraction": ("p_increase",),
    "instability_u": ("instability_score", "instability"),
    "correct_model_fraction": ("correct_model_ratio",),
    "majority_prediction": (),
    "majority_correct": ("majority_correct_indicator",),
    "unanimous": ("unanimous_indicator",),
    "instability_above_0_50": ("high_instability",),
    "instability_category": ("point_type",),
}


def _normalise_point_table(frame: pd.DataFrame, condition: str) -> pd.DataFrame:
    points = _dated_frame(frame, f"point_tables[{condition!r}]", require_sorted=False)
    rename: dict[str, str] = {}
    for canonical, aliases in _POINT_COLUMN_ALIASES.items():
        if canonical in points.columns:
            continue
        matches = [alias for alias in aliases if alias in points.columns]
        if len(matches) != 1:
            raise DataValidationError(
                f"Point table {condition!r} is missing the unambiguous {canonical!r} column."
            )
        rename[matches[0]] = canonical
    points = points.rename(columns=rename).loc[:, list(_POINT_COLUMN_ALIASES)].copy()

    for column in ("instability_u", "positive_vote_fraction", "correct_model_fraction"):
        try:
            values = points[column].to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise DataValidationError(
                f"Point table {condition!r} has non-numeric {column}."
            ) from exc
        if not np.isfinite(values).all() or ((values < 0.0) | (values > 1.0)).any():
            raise DataValidationError(
                f"Point table {condition!r} requires finite {column} values in [0, 1]."
            )
        points[column] = values

    for column in ("true_class", "majority_prediction"):
        points[column] = _binary_vector(points[column], len(points), column)
    for column in ("majority_correct", "unanimous", "instability_above_0_50"):
        if points[column].isna().any():
            raise DataValidationError(f"Point table {condition!r} has missing {column} values.")
        points[column] = points[column].astype(bool)

    expected_above = points["instability_u"].to_numpy() > _INSTABILITY_THRESHOLD
    if not np.array_equal(
        points["instability_above_0_50"].to_numpy(dtype=bool), expected_above
    ):
        raise DataValidationError(
            f"Point table {condition!r} does not use exact U > 0.50 threshold semantics."
        )
    expected_correct = (
        points["majority_prediction"].to_numpy(dtype=np.uint8)
        == points["true_class"].to_numpy(dtype=np.uint8)
    )
    if not np.array_equal(points["majority_correct"].to_numpy(dtype=bool), expected_correct):
        raise DataValidationError(
            f"Point table {condition!r} has inconsistent majority correctness."
        )
    if points["instability_category"].isna().any():
        raise DataValidationError(
            f"Point table {condition!r} has missing instability categories."
        )
    points["instability_category"] = points["instability_category"].astype(str)
    return points


def _aligned_point_tables(
    point_tables: Mapping[str, pd.DataFrame], *, minimum_conditions: int
) -> tuple[list[str], dict[str, pd.DataFrame], pd.DatetimeIndex]:
    if not isinstance(point_tables, Mapping) or len(point_tables) < minimum_conditions:
        raise DataValidationError(
            f"At least {minimum_conditions} named condition point tables are required."
        )
    conditions = sorted(point_tables)
    if any(not isinstance(condition, str) or not condition.strip() for condition in conditions):
        raise DataValidationError("Every condition name must be a non-empty string.")
    normalised = {
        condition: _normalise_point_table(point_tables[condition], condition)
        for condition in conditions
    }
    reference = normalised[conditions[0]].index
    for condition in conditions[1:]:
        candidate = normalised[condition].index
        if not candidate.equals(reference):
            missing = reference.difference(candidate)
            extra = candidate.difference(reference)
            raise DataValidationError(
                f"Condition {condition!r} does not align exactly by common test date "
                f"(missing={len(missing)}, extra={len(extra)})."
            )
    return conditions, normalised, reference


def _safe_correlation(left: np.ndarray, right: np.ndarray, *, rank: bool) -> float | None:
    left_values = np.asarray(left, dtype=float)
    right_values = np.asarray(right, dtype=float)
    if rank:
        left_values = pd.Series(left_values).rank(method="average").to_numpy(dtype=float)
        right_values = pd.Series(right_values).rank(method="average").to_numpy(dtype=float)
    if np.array_equal(left_values, right_values):
        return 1.0
    if np.std(left_values) == 0.0 or np.std(right_values) == 0.0:
        return None
    return float(np.corrcoef(left_values, right_values)[0, 1])


def _top_fraction_dates(
    dates: pd.DatetimeIndex, values: np.ndarray, fraction: float
) -> tuple[set[pd.Timestamp], int]:
    if not 0.0 < fraction <= 1.0:
        raise DataValidationError("top_fraction must lie in (0, 1].")
    count = max(1, int(np.ceil(len(dates) * fraction)))
    ranking = pd.DataFrame({"date": dates, "u": values}).sort_values(
        ["u", "date"], ascending=[False, True], kind="stable"
    )
    return set(pd.DatetimeIndex(ranking.iloc[:count]["date"])), count


def compare_training_histories(
    point_tables: Mapping[str, pd.DataFrame],
    *,
    top_fraction: float = 0.10,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compare U for every exactly date-aligned pair of ready histories.

    Top-fraction selection is deterministic: dates are ordered by descending U,
    with earlier calendar dates breaking ties.  Both top-set and ``U > 0.50``
    overlap use Jaccard similarity, with two empty sets defined as 1.0.
    """

    conditions, points, dates = _aligned_point_tables(
        point_tables, minimum_conditions=2
    )
    if not isinstance(top_fraction, (int, float, np.integer, np.floating)):
        raise DataValidationError("top_fraction must be numeric.")
    fraction = float(top_fraction)
    if not np.isfinite(fraction) or not 0.0 < fraction <= 1.0:
        raise DataValidationError("top_fraction must lie in (0, 1].")

    table_rows: list[dict[str, Any]] = []
    report_rows: list[dict[str, Any]] = []
    for condition_a, condition_b in combinations(conditions, 2):
        left = points[condition_a]
        right = points[condition_b]
        u_a = left["instability_u"].to_numpy(dtype=float)
        u_b = right["instability_u"].to_numpy(dtype=float)
        top_a, top_count = _top_fraction_dates(dates, u_a, fraction)
        top_b, top_count_b = _top_fraction_dates(dates, u_b, fraction)
        if top_count != top_count_b:
            raise AssertionError("Aligned top-fraction sets received unequal sizes.")
        top_intersection = top_a & top_b
        top_union = top_a | top_b
        high_a = set(dates[u_a > _INSTABILITY_THRESHOLD])
        high_b = set(dates[u_b > _INSTABILITY_THRESHOLD])
        high_intersection = high_a & high_b
        high_union = high_a | high_b
        transitions = (
            left["instability_category"].astype(str)
            + " -> "
            + right["instability_category"].astype(str)
        ).value_counts().sort_index()
        transition_counts = {str(key): int(value) for key, value in transitions.items()}

        common: dict[str, Any] = {
            "condition_a": condition_a,
            "condition_b": condition_b,
            "aligned_date_count": len(dates),
            "spearman_correlation_u": _safe_correlation(u_a, u_b, rank=True),
            "pearson_correlation_u": _safe_correlation(u_a, u_b, rank=False),
            "mean_absolute_u_difference": float(np.mean(np.abs(u_a - u_b))),
            "maximum_absolute_u_difference": float(np.max(np.abs(u_a - u_b))),
            "top_fraction": fraction,
            "top_fraction_count_each": top_count,
            "top_fraction_intersection_count": len(top_intersection),
            "top_fraction_union_count": len(top_union),
            "top_fraction_jaccard": float(len(top_intersection) / len(top_union)),
            "u_above_0_50_condition_a_count": len(high_a),
            "u_above_0_50_condition_b_count": len(high_b),
            "u_above_0_50_intersection_count": len(high_intersection),
            "u_above_0_50_union_count": len(high_union),
            "u_above_0_50_jaccard": (
                float(len(high_intersection) / len(high_union)) if high_union else 1.0
            ),
            "majority_prediction_agreement": float(
                np.mean(
                    left["majority_prediction"].to_numpy(dtype=np.uint8)
                    == right["majority_prediction"].to_numpy(dtype=np.uint8)
                )
            ),
        }
        report_rows.append(
            {**common, "instability_category_transition_counts": transition_counts}
        )
        table_rows.append(
            {
                **common,
                "instability_category_transition_counts": json.dumps(
                    transition_counts, sort_keys=True, separators=(",", ":")
                ),
            }
        )

    report: dict[str, Any] = {
        "date_alignment": "exact_one_to_one_common_test_dates",
        "aligned_date_count": len(dates),
        "conditions": conditions,
        "pair_count": len(report_rows),
        "instability_threshold_rule": "U > 0.50",
        "top_fraction": fraction,
        "top_fraction_count": max(1, int(np.ceil(len(dates) * fraction))),
        "top_fraction_tie_break": "descending U then ascending date",
        "empty_set_jaccard": 1.0,
        "pairs": report_rows,
    }
    return pd.DataFrame(table_rows), report


def persistent_instability_by_date(
    point_tables: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Summarize persistence descriptively across all ready conditions by date."""

    conditions, points, dates = _aligned_point_tables(
        point_tables, minimum_conditions=1
    )
    u = np.column_stack(
        [points[condition]["instability_u"].to_numpy(dtype=float) for condition in conditions]
    )
    majority = np.column_stack(
        [
            points[condition]["majority_prediction"].to_numpy(dtype=np.uint8)
            for condition in conditions
        ]
    )
    unanimous = np.column_stack(
        [points[condition]["unanimous"].to_numpy(dtype=bool) for condition in conditions]
    )
    high_count = (u > _INSTABILITY_THRESHOLD).sum(axis=1)
    condition_count = len(conditions)
    positive_majority_count = majority.sum(axis=1)
    modal_count = np.maximum(positive_majority_count, condition_count - positive_majority_count)
    all_majorities_agree = modal_count == condition_count
    if condition_count == 1:
        pairwise_agreement = np.ones(len(dates), dtype=float)
    else:
        agreeing_pairs = (
            positive_majority_count * (positive_majority_count - 1) / 2
            + (condition_count - positive_majority_count)
            * (condition_count - positive_majority_count - 1)
            / 2
        )
        pairwise_agreement = agreeing_pairs / (condition_count * (condition_count - 1) / 2)
    classification = np.select(
        (high_count == 0, high_count == condition_count),
        ("persistently_stable", "persistently_unstable"),
        default="training_history_sensitive",
    )

    return pd.DataFrame(
        {
            "ready_condition_count": condition_count,
            "instability_above_0_50_condition_count": high_count,
            "instability_above_0_50_condition_proportion": high_count / condition_count,
            "mean_instability_u": np.mean(u, axis=1),
            "median_instability_u": np.median(u, axis=1),
            "minimum_instability_u": np.min(u, axis=1),
            "maximum_instability_u": np.max(u, axis=1),
            "standard_deviation_instability_u": np.std(u, axis=1, ddof=0),
            "unanimous_condition_count": unanimous.sum(axis=1),
            "all_conditions_majority_predictions_agree": all_majorities_agree,
            "proportion_of_conditions_with_modal_majority_prediction": (
                modal_count / condition_count
            ),
            "proportion_of_condition_pairs_with_same_majority_prediction": (
                pairwise_agreement
            ),
            "descriptive_classification": classification,
        },
        index=dates,
    )


_EPISODE_COLUMNS = (
    "condition",
    "episode_id",
    "start_date",
    "end_date",
    "calendar_duration_days",
    "valid_test_date_count",
    "mean_instability_u",
    "maximum_instability_u",
    "majority_error_rate",
    "mean_absolute_next_day_co2_change",
    "recent_rolling_variability",
    "recent_slope",
    "coverage_summary",
    "next_day_co2_change_source_column",
    "recent_rolling_variability_source_column",
    "recent_slope_source_column",
)


def _context_column(
    context: pd.DataFrame,
    explicit: str | None,
    candidates: Sequence[str],
    description: str,
) -> str:
    if explicit is not None:
        if not isinstance(explicit, str) or not explicit:
            raise DataValidationError(f"The {description} column name must be non-empty.")
        if explicit not in context.columns:
            raise DataValidationError(
                f"Episode context lacks requested {description} column {explicit!r}."
            )
        return explicit
    found = [column for column in candidates if column in context.columns]
    if not found:
        raise DataValidationError(
            f"Episode context lacks a supported {description} column: {list(candidates)}."
        )
    return found[0]


def _finite_context_values(context: pd.DataFrame, column: str) -> np.ndarray:
    try:
        values = context[column].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"Episode context column {column!r} must be numeric.") from exc
    if not np.isfinite(values).all():
        raise DataValidationError(f"Episode context column {column!r} must be finite.")
    return values


def detect_unstable_episodes(
    condition: str,
    point_table: pd.DataFrame,
    context: pd.DataFrame,
    *,
    next_day_co2_change_column: str | None = None,
    recent_rolling_variability_column: str | None = None,
    recent_slope_column: str | None = None,
    coverage_columns: Sequence[str] = ("coverage_ratio", "valid_hours"),
) -> pd.DataFrame:
    """Find maximal calendar-adjacent runs where ``U > 0.50``.

    Runs split whenever successive unstable test dates differ by anything other
    than one calendar day.  Consequently neither a stable intervening test date
    nor a missing test date can be bridged.  Context statistics are descriptive
    episode summaries and carry no causal interpretation.
    """

    if not isinstance(condition, str) or not condition.strip():
        raise DataValidationError("condition must be a non-empty string.")
    points = _normalise_point_table(point_table, condition)
    episode_context = _dated_frame(
        context, f"episode_context[{condition!r}]", require_sorted=False
    )
    if not episode_context.index.equals(points.index):
        missing = points.index.difference(episode_context.index)
        extra = episode_context.index.difference(points.index)
        raise DataValidationError(
            "Episode context must align exactly with the condition's common test dates "
            f"(missing={len(missing)}, extra={len(extra)})."
        )

    change_column = _context_column(
        episode_context,
        next_day_co2_change_column,
        ("actual_next_day_co2_change", "target_delta"),
        "next-day CO2 change",
    )
    variability_column = _context_column(
        episode_context,
        recent_rolling_variability_column,
        ("recent_rolling_variability", "co2_std_30"),
        "recent rolling variability",
    )
    slope_column = _context_column(
        episode_context,
        recent_slope_column,
        ("recent_slope", "co2_slope_30"),
        "recent slope",
    )
    if isinstance(coverage_columns, str) or not isinstance(coverage_columns, Sequence):
        raise DataValidationError("coverage_columns must be a sequence of column names.")
    selected_coverage = [column for column in coverage_columns if column in episode_context]
    if not selected_coverage:
        raise DataValidationError(
            "Episode context must include at least one requested coverage column."
        )
    change = _finite_context_values(episode_context, change_column)
    variability = _finite_context_values(episode_context, variability_column)
    slope = _finite_context_values(episode_context, slope_column)
    coverage_values = {
        column: _finite_context_values(episode_context, column)
        for column in selected_coverage
    }

    high_positions = np.flatnonzero(
        points["instability_u"].to_numpy(dtype=float) > _INSTABILITY_THRESHOLD
    )
    if len(high_positions) == 0:
        return pd.DataFrame(columns=_EPISODE_COLUMNS)
    breaks = np.flatnonzero(
        np.diff(points.index[high_positions].asi8) != int(_DAY.value)
    ) + 1
    runs = np.split(high_positions, breaks)

    rows: list[dict[str, Any]] = []
    for number, positions in enumerate(runs, start=1):
        start_date = pd.Timestamp(points.index[positions[0]])
        end_date = pd.Timestamp(points.index[positions[-1]])
        duration = int((end_date - start_date) / _DAY) + 1
        if duration != len(positions):
            raise AssertionError("Episode construction bridged a missing calendar date.")
        coverage_summary = {
            column: {
                "valid_test_date_count": len(positions),
                "mean": float(np.mean(values[positions])),
                "minimum": float(np.min(values[positions])),
                "maximum": float(np.max(values[positions])),
            }
            for column, values in coverage_values.items()
        }
        rows.append(
            {
                "condition": condition,
                "episode_id": f"{condition}_episode_{number:03d}",
                "start_date": start_date,
                "end_date": end_date,
                "calendar_duration_days": duration,
                "valid_test_date_count": len(positions),
                "mean_instability_u": float(
                    points["instability_u"].to_numpy(dtype=float)[positions].mean()
                ),
                "maximum_instability_u": float(
                    points["instability_u"].to_numpy(dtype=float)[positions].max()
                ),
                "majority_error_rate": float(
                    (~points["majority_correct"].to_numpy(dtype=bool)[positions]).mean()
                ),
                "mean_absolute_next_day_co2_change": float(
                    np.mean(np.abs(change[positions]))
                ),
                "recent_rolling_variability": float(np.mean(variability[positions])),
                "recent_slope": float(np.mean(slope[positions])),
                "coverage_summary": json.dumps(
                    coverage_summary, sort_keys=True, separators=(",", ":")
                ),
                "next_day_co2_change_source_column": change_column,
                "recent_rolling_variability_source_column": variability_column,
                "recent_slope_source_column": slope_column,
            }
        )
    return pd.DataFrame(rows, columns=_EPISODE_COLUMNS)


_OVERLAP_COLUMNS = (
    "condition_a",
    "condition_b",
    "episode_id_a",
    "episode_id_b",
    "episode_start_date_a",
    "episode_end_date_a",
    "episode_start_date_b",
    "episode_end_date_b",
    "overlap_start_date",
    "overlap_end_date",
    "overlap_calendar_duration_days",
    "episode_a_calendar_duration_days",
    "episode_b_calendar_duration_days",
    "overlap_fraction_of_shorter_episode",
    "episode_calendar_jaccard",
)


def cross_condition_episode_overlaps(episodes: pd.DataFrame) -> pd.DataFrame:
    """Return deterministic pairwise calendar overlaps between condition episodes."""

    if not isinstance(episodes, pd.DataFrame):
        raise DataValidationError("episodes must be a pandas DataFrame.")
    if episodes.empty:
        return pd.DataFrame(columns=_OVERLAP_COLUMNS)
    required = {
        "condition",
        "episode_id",
        "start_date",
        "end_date",
        "calendar_duration_days",
    }
    missing = required.difference(episodes.columns)
    if missing:
        raise DataValidationError(f"Episode table is missing columns: {sorted(missing)}.")

    table = episodes.copy()
    if table.loc[:, ["condition", "episode_id"]].isna().any().any():
        raise DataValidationError("Episode condition and ID values must not be missing.")
    table["condition"] = table["condition"].astype(str)
    table["episode_id"] = table["episode_id"].astype(str)
    if (table["condition"].str.len() == 0).any() or (table["episode_id"].str.len() == 0).any():
        raise DataValidationError("Episode condition and ID values must be non-empty.")
    if table.duplicated(["condition", "episode_id"]).any():
        raise DataValidationError("Episode IDs must be unique within each condition.")
    try:
        table["start_date"] = pd.to_datetime(table["start_date"], errors="raise")
        table["end_date"] = pd.to_datetime(table["end_date"], errors="raise")
    except (TypeError, ValueError) as exc:
        raise DataValidationError("Episode boundaries contain invalid dates.") from exc
    if table[["start_date", "end_date"]].isna().any().any():
        raise DataValidationError("Episode boundaries must not be missing.")
    if (table["start_date"] != table["start_date"].dt.normalize()).any() or (
        table["end_date"] != table["end_date"].dt.normalize()
    ).any():
        raise DataValidationError("Episode boundaries must be normalized calendar dates.")
    if (table["end_date"] < table["start_date"]).any():
        raise DataValidationError("Episode end dates must not precede start dates.")
    derived_duration = (table["end_date"] - table["start_date"]).dt.days + 1
    try:
        reported_duration = table["calendar_duration_days"].to_numpy(dtype=int)
    except (TypeError, ValueError) as exc:
        raise DataValidationError("Episode calendar durations must be integers.") from exc
    if not np.array_equal(reported_duration, derived_duration.to_numpy(dtype=int)):
        raise DataValidationError("Episode calendar durations do not match their boundaries.")

    table = table.sort_values(
        ["condition", "start_date", "end_date", "episode_id"], kind="stable"
    ).reset_index(drop=True)
    rows: list[dict[str, Any]] = []
    for left_position, right_position in combinations(range(len(table)), 2):
        left = table.iloc[left_position]
        right = table.iloc[right_position]
        if left["condition"] == right["condition"]:
            continue
        overlap_start = max(left["start_date"], right["start_date"])
        overlap_end = min(left["end_date"], right["end_date"])
        if overlap_start > overlap_end:
            continue
        overlap_duration = int((overlap_end - overlap_start) / _DAY) + 1
        duration_a = int(left["calendar_duration_days"])
        duration_b = int(right["calendar_duration_days"])
        union_duration = duration_a + duration_b - overlap_duration
        rows.append(
            {
                "condition_a": str(left["condition"]),
                "condition_b": str(right["condition"]),
                "episode_id_a": str(left["episode_id"]),
                "episode_id_b": str(right["episode_id"]),
                "episode_start_date_a": left["start_date"],
                "episode_end_date_a": left["end_date"],
                "episode_start_date_b": right["start_date"],
                "episode_end_date_b": right["end_date"],
                "overlap_start_date": overlap_start,
                "overlap_end_date": overlap_end,
                "overlap_calendar_duration_days": overlap_duration,
                "episode_a_calendar_duration_days": duration_a,
                "episode_b_calendar_duration_days": duration_b,
                "overlap_fraction_of_shorter_episode": float(
                    overlap_duration / min(duration_a, duration_b)
                ),
                "episode_calendar_jaccard": float(overlap_duration / union_duration),
            }
        )
    return pd.DataFrame(rows, columns=_OVERLAP_COLUMNS)


__all__ = [
    "TrainingFrameSelection",
    "combined_function_hash_manifest",
    "compare_training_histories",
    "cross_condition_episode_overlaps",
    "detect_unstable_episodes",
    "persistent_instability_by_date",
    "point_instability_table",
    "select_common_periods",
    "select_training_frame",
]
