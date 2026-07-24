from __future__ import annotations

import numpy as np
import pandas as pd

from co2_rashomon.config import FeatureConfig
from co2_rashomon.features import build_feature_dataset
from co2_rashomon.mhd_daily import _full_daily_frame, prepare_daily_for_height


def _row(timestamp: pd.Timestamp, *, height: float, co2: float, flag: str) -> dict[str, object]:
    return {
        "timestamp": timestamp,
        "station_code": "MHD",
        "sampling_height": height,
        "co2": co2,
        "flag": flag,
    }


def test_daily_threshold_qc_height_and_coverage_rules() -> None:
    rows = []
    day_17 = pd.Timestamp("2020-01-01", tz="UTC")
    day_18 = pd.Timestamp("2020-01-02", tz="UTC")
    for hour in range(17):
        rows.append(_row(day_17 + pd.Timedelta(hours=hour), height=15, co2=400 + hour, flag="O"))
    for hour in range(18):
        rows.append(_row(day_18 + pd.Timedelta(hours=hour), height=15, co2=410 + hour, flag="O"))
    # Invalid QC and the other height must never contribute to the selected daily mean.
    rows.append(_row(day_18 + pd.Timedelta(hours=18), height=15, co2=999, flag="N"))
    rows.append(_row(day_18 + pd.Timedelta(hours=19), height=24, co2=999, flag="O"))
    hourly = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)

    daily, summary = prepare_daily_for_height(
        hourly, station_code="MHD", height=15, minimum_valid_hours=18
    )
    assert list(daily["date"]) == [pd.Timestamp("2020-01-02")]
    assert daily.loc[0, "valid_hours"] == 18
    assert daily.loc[0, "coverage_ratio"] == 18 / 24
    assert daily.loc[0, "co2"] == np.mean([410 + hour for hour in range(18)])
    assert daily.loc[0, "source_height"] == 15
    assert daily.loc[0, "is_observed"] == 1
    assert daily.loc[0, "is_imputed"] == 0
    assert summary["excluded_days_1_to_17_valid_hours"] == 1


def test_calendar_gap_breaks_lag_and_rolling_features() -> None:
    rows = []
    start = pd.Timestamp("2020-01-01", tz="UTC")
    for day in range(100):
        if day == 40:
            continue
        for hour in range(24):
            rows.append(
                _row(
                    start + pd.Timedelta(days=day, hours=hour),
                    height=15,
                    co2=400 + day * 0.1 + hour * 0.001,
                    flag="O",
                )
            )
    daily, summary = prepare_daily_for_height(
        pd.DataFrame(rows), station_code="MHD", height=15, minimum_valid_hours=18
    )
    assert pd.Timestamp("2020-02-10") not in set(daily["date"])
    assert summary["missing_days_zero_valid_hours"] == 1
    assert not daily["is_imputed"].any()

    feature_dataset = build_feature_dataset(_full_daily_frame(daily), FeatureConfig())
    blocked = pd.date_range("2020-02-09", "2020-03-10", freq="D")
    assert feature_dataset.frame.index.intersection(blocked).empty
    assert pd.Timestamp("2020-02-08") in feature_dataset.frame.index
    assert pd.Timestamp("2020-03-11") in feature_dataset.frame.index


def test_independent_24m_series_never_mixes_height_flag_or_imputation() -> None:
    start = pd.Timestamp("2021-01-01", tz="UTC")
    rows = []
    for day in range(2):
        for hour in range(24):
            timestamp = start + pd.Timedelta(days=day, hours=hour)
            rows.append(_row(timestamp, height=24, co2=410 + day, flag="O"))
            rows.append(_row(timestamp, height=15, co2=999, flag="O"))
        rows.append(_row(start + pd.Timedelta(days=day, hours=23), height=24, co2=999, flag="N"))
    hourly = pd.DataFrame(rows).sort_values(["timestamp", "sampling_height"]).reset_index(drop=True)

    daily, _ = prepare_daily_for_height(
        hourly,
        station_code="MHD",
        height=24,
        accepted_flag="O",
        minimum_valid_hours=18,
    )
    assert set(daily["source_height"]) == {24.0}
    assert daily["co2"].tolist() == [410.0, 411.0]
    assert (daily["is_observed"] == 1).all()
    assert (daily["is_imputed"] == 0).all()
    assert (daily["valid_hours"] == 24).all()
