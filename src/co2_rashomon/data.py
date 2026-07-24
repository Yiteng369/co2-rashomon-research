"""Single-station loading, quality filtering, and causal daily preparation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import DataConfig
from .errors import DataValidationError


@dataclass(frozen=True)
class PreparedSeries:
    station_id: str
    frame: pd.DataFrame
    source_path: Path


def _parse_bool(series: pd.Series, column_name: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(series):
        invalid = ~series.dropna().isin([0, 1])
        if invalid.any():
            raise DataValidationError(f"{column_name} must contain booleans or 0/1 values.")
        return series.fillna(0).astype(int).astype(bool)
    normalized = series.astype("string").str.strip().str.lower()
    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "yes": True,
        "no": False,
        "y": True,
        "n": False,
    }
    invalid = normalized.dropna()[~normalized.dropna().isin(mapping)]
    if not invalid.empty:
        examples = ", ".join(sorted(invalid.unique())[:3])
        raise DataValidationError(f"Cannot parse {column_name} as boolean; examples: {examples}")
    return normalized.map(mapping).fillna(False).astype(bool)


def _parse_timestamps(series: pd.Series, column_name: str) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce", utc=True)
    if parsed.isna().any():
        count = int(parsed.isna().sum())
        raise DataValidationError(f"{column_name} contains {count} invalid timestamp(s).")
    return parsed.dt.tz_convert(None)


def _select_station(raw: pd.DataFrame, config: DataConfig) -> tuple[pd.DataFrame, str]:
    if config.station_column is None or config.station_column not in raw.columns:
        return raw.copy(), config.station_id or config.path.stem

    values = raw[config.station_column].dropna().astype(str)
    if config.station_id is not None:
        selected = raw.loc[raw[config.station_column].astype(str) == config.station_id].copy()
        if selected.empty:
            available = sorted(values.unique())[:10]
            raise DataValidationError(
                f"station_id={config.station_id!r} was not found. Available values include {available}."
            )
        return selected, config.station_id

    unique = sorted(values.unique())
    if len(unique) != 1:
        raise DataValidationError(
            "The pilot accepts exactly one station. Set data.station_id; "
            f"found {len(unique)} station values."
        )
    return raw.loc[raw[config.station_column].astype(str) == unique[0]].copy(), unique[0]


def _quality_filter(raw: pd.DataFrame, config: DataConfig) -> pd.DataFrame:
    if config.quality_column is None:
        return raw
    if config.quality_column not in raw.columns:
        raise DataValidationError(f"Missing configured quality column: {config.quality_column}")
    if not config.accepted_quality_values:
        raise DataValidationError(
            "A quality_column was configured but accepted_quality_values is empty."
        )
    return raw.loc[raw[config.quality_column].isin(config.accepted_quality_values)].copy()


def _aggregate_hourly(raw: pd.DataFrame, config: DataConfig) -> pd.DataFrame:
    raw = raw.copy()
    raw["date"] = raw["timestamp"].dt.floor("D")
    raw["valid_hour"] = raw["timestamp"].dt.floor("h").where(raw["co2"].notna())
    if config.is_imputed_column and config.is_imputed_column in raw.columns:
        raw["source_is_imputed"] = _parse_bool(raw[config.is_imputed_column], config.is_imputed_column)
    else:
        raw["source_is_imputed"] = False

    grouped = raw.groupby("date", sort=True)
    daily = pd.DataFrame(
        {
            "co2": grouped["co2"].mean(),
            "valid_hours": grouped["valid_hour"].nunique().clip(upper=24),
            "is_imputed": grouped["source_is_imputed"].any(),
        }
    )
    return daily


def _aggregate_daily(raw: pd.DataFrame, config: DataConfig) -> pd.DataFrame:
    raw = raw.copy()
    raw["date"] = raw["timestamp"].dt.floor("D")
    if config.is_imputed_column and config.is_imputed_column in raw.columns:
        raw["source_is_imputed"] = _parse_bool(raw[config.is_imputed_column], config.is_imputed_column)
    else:
        raw["source_is_imputed"] = False

    if config.valid_hours_column and config.valid_hours_column in raw.columns:
        raw["source_valid_hours"] = pd.to_numeric(raw[config.valid_hours_column], errors="coerce")
        if raw["source_valid_hours"].isna().any():
            raise DataValidationError(f"{config.valid_hours_column} contains non-numeric values.")
    else:
        # Daily products without provenance are treated as complete observed days.
        raw["source_valid_hours"] = np.where(raw["co2"].notna(), 24, 0)

    if config.coverage_ratio_column and config.coverage_ratio_column in raw.columns:
        raw["source_coverage_ratio"] = pd.to_numeric(
            raw[config.coverage_ratio_column], errors="coerce"
        )
        if raw["source_coverage_ratio"].isna().any():
            raise DataValidationError(
                f"{config.coverage_ratio_column} contains non-numeric values."
            )
    else:
        raw["source_coverage_ratio"] = np.nan

    if config.intake_height_column and config.intake_height_column in raw.columns:
        raw["source_height"] = pd.to_numeric(raw[config.intake_height_column], errors="coerce")
        if raw["source_height"].isna().any():
            raise DataValidationError(f"{config.intake_height_column} contains non-numeric values.")
    else:
        raw["source_height"] = np.nan

    grouped = raw.groupby("date", sort=True)
    daily = pd.DataFrame(
        {
            "co2": grouped["co2"].mean(),
            "valid_hours": grouped["source_valid_hours"].max().clip(0, 24),
            "is_imputed": grouped["source_is_imputed"].any(),
            "coverage_ratio": grouped["source_coverage_ratio"].median(),
            "intake_height": grouped["source_height"].median(),
        }
    )
    return daily


def prepare_daily_series(config: DataConfig) -> PreparedSeries:
    """Create a complete daily index and optionally fill only from the past.

    Days with insufficient observed hours are treated as missing. Forward filling
    is capped at ``max_interpolation_gap_days`` and cannot use future observations.
    """

    if not config.path.exists():
        raise DataValidationError(f"Input data file does not exist: {config.path}")
    raw = pd.read_csv(config.path)
    required = {config.timestamp_column, config.co2_column}
    missing = required.difference(raw.columns)
    if missing:
        raise DataValidationError(f"Input CSV is missing required columns: {sorted(missing)}")
    if raw.empty:
        raise DataValidationError("Input CSV is empty.")

    raw, station_id = _select_station(raw, config)
    raw = _quality_filter(raw, config)
    if raw.empty:
        raise DataValidationError("No observations remain after station and quality filtering.")
    raw["timestamp"] = _parse_timestamps(raw[config.timestamp_column], config.timestamp_column)
    raw["co2"] = pd.to_numeric(raw[config.co2_column], errors="coerce")
    if raw["co2"].notna().sum() == 0:
        raise DataValidationError("The configured CO2 column contains no numeric observations.")
    out_of_order = int((raw["timestamp"].diff() < pd.Timedelta(0)).sum())
    if out_of_order:
        raise DataValidationError(
            f"Input contains {out_of_order} out-of-order timestamp transitions; "
            "the pipeline will not sort observations silently."
        )

    if config.frequency == "hourly":
        duplicate_timestamps = raw["timestamp"].duplicated(keep="first")
        if duplicate_timestamps.any():
            raise DataValidationError(
                f"Hourly input contains {int(duplicate_timestamps.sum())} duplicate timestamps; "
                "no automatic aggregation rule is defined."
            )
        daily = _aggregate_hourly(raw, config)
    else:
        duplicate_dates = raw["timestamp"].dt.floor("D").duplicated(keep="first")
        if duplicate_dates.any():
            raise DataValidationError(
                f"Daily input contains {int(duplicate_dates.sum())} duplicate dates; "
                "resolve them explicitly before running the pilot."
            )
        daily = _aggregate_daily(raw, config)

    if config.expected_intake_height is not None:
        observed_heights = daily["intake_height"].dropna().unique()
        if len(observed_heights) != 1 or not np.isclose(
            float(observed_heights[0]), config.expected_intake_height
        ):
            raise DataValidationError(
                "Prepared daily input does not match expected_intake_height="
                f"{config.expected_intake_height}; observed heights are "
                f"{sorted(float(value) for value in observed_heights)}."
            )

    complete_index = pd.date_range(daily.index.min(), daily.index.max(), freq="D", name="timestamp")
    daily = daily.reindex(complete_index)
    daily["valid_hours"] = daily["valid_hours"].fillna(0).astype(int)
    daily["is_imputed"] = daily["is_imputed"].astype("boolean").fillna(False).astype(bool)

    low_coverage = (daily["valid_hours"] < config.min_valid_hours) & ~daily["is_imputed"]
    daily.loc[low_coverage, "co2"] = np.nan
    originally_missing = daily["co2"].isna()

    if config.interpolation_method == "forward" and config.max_interpolation_gap_days > 0:
        daily["co2"] = daily["co2"].ffill(limit=config.max_interpolation_gap_days)
        newly_imputed = originally_missing & daily["co2"].notna()
        daily["is_imputed"] = daily["is_imputed"] | newly_imputed

    daily["is_observed"] = daily["co2"].notna() & ~daily["is_imputed"]
    daily["station_id"] = station_id
    daily.index.name = "timestamp"
    return PreparedSeries(station_id=station_id, frame=daily, source_path=config.path)


def summarize_prepared_series(prepared: PreparedSeries) -> dict[str, Any]:
    frame = prepared.frame
    longest_missing_run = current_missing_run = 0
    for is_missing in frame["co2"].isna().to_numpy():
        current_missing_run = current_missing_run + 1 if is_missing else 0
        longest_missing_run = max(longest_missing_run, current_missing_run)
    summary = {
        "station_id": prepared.station_id,
        "source_path": str(prepared.source_path),
        "start": str(frame.index.min().date()),
        "end": str(frame.index.max().date()),
        "calendar_days": int(len(frame)),
        "observed_days": int(frame["is_observed"].sum()),
        "imputed_days": int(frame["is_imputed"].sum()),
        "remaining_missing_days": int(frame["co2"].isna().sum()),
        "maximum_consecutive_missing_days": int(longest_missing_run),
        "coverage_after_processing": float(frame["co2"].notna().mean()),
    }
    summary["median_valid_hours"] = float(
        frame.loc[frame["co2"].notna(), "valid_hours"].median()
    )
    if "coverage_ratio" in frame.columns and frame["coverage_ratio"].notna().any():
        summary["median_coverage_ratio"] = float(frame["coverage_ratio"].median())
    else:
        summary["median_coverage_ratio"] = None
    if "intake_height" in frame.columns and frame["intake_height"].notna().any():
        summary["intake_heights"] = sorted(
            float(value) for value in frame["intake_height"].dropna().unique()
        )
    else:
        summary["intake_heights"] = []
    return summary
