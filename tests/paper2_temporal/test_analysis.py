from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from co2_rashomon.binarization import TrainingQuantileBinarizer
from co2_rashomon.config import FeatureConfig
from co2_rashomon.errors import DataValidationError
from co2_rashomon.features import build_feature_dataset
from co2_rashomon.paper2_temporal.analysis import (
    combined_function_hash_manifest,
    compare_training_histories,
    cross_condition_episode_overlaps,
    detect_unstable_episodes,
    persistent_instability_by_date,
    point_instability_table,
    select_common_periods,
    select_training_frame,
)
from co2_rashomon.paper2_temporal.pilot import _gap_safe


def _history_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.date_range("2000-01-01", "2012-12-31", freq="D", name="date")
    daily = pd.DataFrame(
        {
            "co2": np.arange(len(dates), dtype=float),
            "valid_hours": 24,
            "is_imputed": False,
        },
        index=dates,
    )
    origins = dates[29:-1]
    supervised = pd.DataFrame(
        {
            "target_timestamp": origins + pd.Timedelta(days=1),
            "target_delta": 1.0,
        },
        index=origins,
    )
    return daily, supervised


def _two_model_points(
    dates: pd.DatetimeIndex, predictions: np.ndarray | None = None
) -> pd.DataFrame:
    if predictions is None:
        predictions = np.vstack(
            [np.zeros(len(dates), dtype=np.uint8), np.ones(len(dates), dtype=np.uint8)]
        )
    truth = pd.Series(np.zeros(len(dates), dtype=np.uint8), index=dates)
    return point_instability_table(predictions, truth, dates)


def _episode_context(dates: pd.DatetimeIndex) -> pd.DataFrame:
    size = len(dates)
    return pd.DataFrame(
        {
            "target_delta": np.linspace(-2.0, 2.0, size),
            "co2_std_30": np.linspace(1.0, 2.0, size),
            "co2_slope_30": np.linspace(-0.2, 0.2, size),
            "coverage_ratio": np.linspace(0.80, 1.00, size),
            "valid_hours": np.linspace(19, 24, size).astype(int),
        },
        index=dates,
    )


def test_every_history_reuses_exact_common_validation_and_test_dates() -> None:
    daily, supervised = _history_frames()
    train_end, validation, test, rationale = select_common_periods(
        supervised,
        test_count=60,
        validation_count=60,
        purge_days=30,
    )

    validation_dates: dict[str, pd.DatetimeIndex] = {}
    test_dates: dict[str, pd.DatetimeIndex] = {}
    for condition, years in (
        ("recent_3_calendar_years", 3),
        ("recent_5_calendar_years", 5),
        ("recent_8_calendar_years", 8),
        ("all_available_history", None),
    ):
        selection = select_training_frame(daily, supervised, train_end, years)
        assert selection.train_end == train_end
        assert selection.warmup_days == 29
        assert selection.supervised.index.max() == train_end
        validation_dates[condition] = validation.index.copy()
        test_dates[condition] = test.index.copy()

    reference_validation = validation.index
    reference_test = test.index
    assert all(index.equals(reference_validation) for index in validation_dates.values())
    assert all(index.equals(reference_test) for index in test_dates.values())
    assert rationale["model_performance_or_instability_consulted"] is False


def test_common_period_purges_are_strictly_greater_than_requested_days() -> None:
    _, supervised = _history_frames()
    train_end, validation, test, rationale = select_common_periods(
        supervised,
        test_count=40,
        validation_count=45,
        purge_days=30,
    )

    assert validation.index.min() > train_end + pd.Timedelta(days=30)
    assert test.index.min() > validation.index.max() + pd.Timedelta(days=30)
    assert validation.index.min() - train_end == pd.Timedelta(days=31)
    assert test.index.min() - validation.index.max() == pd.Timedelta(days=31)
    assert rationale["purge_comparison"] == "strict_greater_than"


def test_feature_thresholds_are_fitted_independently_by_history() -> None:
    older_history = pd.DataFrame({"co2_level": np.arange(100, dtype=float)})
    recent_history = pd.DataFrame({"co2_level": np.arange(100, 200, dtype=float)})
    evaluation = pd.DataFrame({"co2_level": [75.0, 125.0]})

    older = TrainingQuantileBinarizer((0.5,))
    recent = TrainingQuantileBinarizer((0.5,))
    older.fit(older_history)
    recent.fit(recent_history)
    older_threshold = older.manifest()["features"][0]["threshold"]
    recent_threshold = recent.manifest()["features"][0]["threshold"]

    assert older_threshold == pytest.approx(49.5)
    assert recent_threshold == pytest.approx(149.5)
    assert older_threshold != recent_threshold
    assert older.transform(evaluation).iloc[:, 0].tolist() == [1, 1]
    assert recent.transform(evaluation).iloc[:, 0].tolist() == [0, 0]


def test_feature_construction_does_not_cross_an_explicit_calendar_gap() -> None:
    dates = pd.date_range("2020-01-01", periods=100, freq="D", name="date")
    daily = pd.DataFrame(
        {
            "co2": np.arange(len(dates), dtype=float),
            "valid_hours": 24,
            "is_imputed": False,
        },
        index=dates,
    )
    gap_date = dates[40]
    daily.loc[gap_date, "co2"] = np.nan
    daily.loc[gap_date, "valid_hours"] = 0

    dataset = build_feature_dataset(daily, FeatureConfig())
    affected_origins = pd.date_range(gap_date, periods=30, freq="D")
    assert dataset.frame.index.intersection(affected_origins).empty
    assert _gap_safe(dataset.frame, daily)

    absent_row_daily = daily.drop(index=dates[10])
    full_origins = dates[29:-1]
    synthetic_supervised = pd.DataFrame(
        {"target_timestamp": full_origins + pd.Timedelta(days=1)}, index=full_origins
    )
    with pytest.raises(DataValidationError, match="omits calendar rows"):
        select_training_frame(
            absent_row_daily,
            synthetic_supervised,
            synthetic_supervised.index.max(),
            None,
        )


def test_combined_function_hashes_are_deterministic_and_dtype_independent() -> None:
    validation = np.array(
        [[0, 1, 0], [0, 1, 0], [1, 1, 1]], dtype=np.uint8
    )
    test = np.array([[1, 0], [1, 0], [0, 0]], dtype=np.uint8)

    first = combined_function_hash_manifest(validation, test)
    second = combined_function_hash_manifest(
        np.asfortranarray(validation, dtype=bool),
        np.asfortranarray(test, dtype=float),
    )

    pd.testing.assert_frame_equal(first, second)
    assert first.loc[0, "empirical_function_id"] == first.loc[1, "empirical_function_id"]
    assert first.loc[0, "representative_model_index"] == 0
    assert first.loc[1, "representative_model_index"] == 0
    assert first.loc[0, "equivalence_group_size"] == 2
    assert first["combined_validation_test_prediction_sha256"].str.fullmatch(
        r"[0-9a-f]{64}"
    ).all()


def test_point_targets_and_dates_must_align_exactly() -> None:
    dates = pd.date_range("2022-01-01", periods=4, freq="D")
    predictions = np.zeros((2, 4), dtype=np.uint8)
    shifted_truth = pd.Series(
        np.zeros(4, dtype=np.uint8), index=dates + pd.Timedelta(days=1)
    )

    with pytest.raises(DataValidationError, match="not exactly date-aligned"):
        point_instability_table(predictions, shifted_truth, dates)


def test_pairwise_comparison_aligns_by_date_and_rejects_date_loss() -> None:
    dates = pd.date_range("2022-04-01", periods=12, freq="D")
    predictions = np.vstack(
        [
            np.zeros(len(dates), dtype=np.uint8),
            np.arange(len(dates), dtype=np.uint8) % 2,
            np.ones(len(dates), dtype=np.uint8),
        ]
    )
    left = _two_model_points(dates, predictions)
    right_in_reverse_order = left.iloc[::-1].copy()

    table, report = compare_training_histories(
        {"recent_3": left, "recent_5": right_in_reverse_order}
    )
    assert table.loc[0, "aligned_date_count"] == len(dates)
    assert table.loc[0, "spearman_correlation_u"] == pytest.approx(1.0)
    assert table.loc[0, "pearson_correlation_u"] == pytest.approx(1.0)
    assert table.loc[0, "majority_prediction_agreement"] == pytest.approx(1.0)
    assert report["date_alignment"] == "exact_one_to_one_common_test_dates"

    with pytest.raises(DataValidationError, match="does not align exactly"):
        compare_training_histories(
            {"recent_3": left, "recent_5": right_in_reverse_order.iloc[:-1]}
        )


def test_persistent_date_classification_retains_continuous_values() -> None:
    dates = pd.date_range("2023-01-01", periods=3, freq="D")
    condition_a = _two_model_points(
        dates,
        np.array([[0, 0, 0], [0, 0, 1]], dtype=np.uint8),
    )
    condition_b = _two_model_points(
        dates,
        np.array([[1, 0, 0], [1, 1, 1]], dtype=np.uint8),
    )

    persistent = persistent_instability_by_date(
        {"condition_a": condition_a, "condition_b": condition_b}
    )

    assert persistent["descriptive_classification"].tolist() == [
        "persistently_stable",
        "training_history_sensitive",
        "persistently_unstable",
    ]
    assert persistent["instability_above_0_50_condition_count"].tolist() == [0, 1, 2]
    assert persistent["mean_instability_u"].tolist() == pytest.approx([0.0, 0.5, 1.0])


def test_episode_detection_splits_at_missing_calendar_dates_and_reports_overlaps() -> None:
    dates = pd.DatetimeIndex(
        pd.to_datetime(
            ["2023-06-01", "2023-06-02", "2023-06-04", "2023-06-05"]
        ),
        name="date",
    )
    points = _two_model_points(dates)
    episodes_a = detect_unstable_episodes(
        "recent_3", points, _episode_context(dates)
    )

    assert episodes_a["start_date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2023-06-01",
        "2023-06-04",
    ]
    assert episodes_a["end_date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2023-06-02",
        "2023-06-05",
    ]
    assert episodes_a["calendar_duration_days"].tolist() == [2, 2]
    assert episodes_a["valid_test_date_count"].tolist() == [2, 2]

    episodes_b = episodes_a.copy()
    episodes_b["condition"] = "recent_5"
    episodes_b["episode_id"] = ["recent_5_episode_001", "recent_5_episode_002"]
    overlaps = cross_condition_episode_overlaps(
        pd.concat([episodes_a, episodes_b], ignore_index=True)
    )
    assert len(overlaps) == 2
    assert overlaps["overlap_calendar_duration_days"].tolist() == [2, 2]
    assert overlaps["episode_calendar_jaccard"].tolist() == pytest.approx([1.0, 1.0])


def test_episode_detection_does_not_bridge_a_stable_test_date() -> None:
    dates = pd.date_range("2023-07-01", periods=3, freq="D", name="date")
    predictions = np.array([[0, 0, 0], [1, 0, 1]], dtype=np.uint8)
    points = _two_model_points(dates, predictions)

    episodes = detect_unstable_episodes(
        "recent_8", points, _episode_context(dates)
    )
    assert len(episodes) == 2
    assert episodes["valid_test_date_count"].tolist() == [1, 1]
