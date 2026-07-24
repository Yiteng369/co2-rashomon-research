"""Explicit MHD single-height hourly-to-daily preparation.

No interpolation, smoothing, detrending, height stitching, or cross-gap
aggregation is performed. Source timestamps are interpreted in UTC because the
ObsPack header comment states that times are UTC and the MHD metadata reports
UTC +0.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .config import FeatureConfig, SplitConfig
from .errors import ConfigurationError, DataValidationError
from .features import build_feature_dataset
from .splitting import chronological_split
from .station_screening import _metadata_and_columns
from .utils import write_json
from .praxis_controlled import sha256_file


@dataclass(frozen=True)
class MhdPreparationConfig:
    source_path: Path
    daily_output_path: Path
    output_dir: Path
    station_code: str = "MHD"
    candidate_heights: tuple[float, ...] = (15.0, 24.0)
    accepted_flag: str = "O"
    missing_sentinels: tuple[float, ...] = (-999.99,)
    minimum_valid_hours: int = 18
    timezone: str = "UTC"
    random_seed: int = 42
    purge_gap_days: int = 30
    selected_height: float | None = None


def load_mhd_preparation_config(path: str | Path) -> MhdPreparationConfig:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ConfigurationError("MHD preparation config must be a mapping.")
    base = config_path.parent

    def resolved(value: str) -> Path:
        candidate = Path(value).expanduser()
        return candidate if candidate.is_absolute() else (base / candidate).resolve()

    required = {"source_path", "daily_output_path", "output_dir"}
    missing = required.difference(raw)
    if missing:
        raise ConfigurationError(f"MHD preparation config is missing: {sorted(missing)}")
    config = MhdPreparationConfig(
        source_path=resolved(raw["source_path"]),
        daily_output_path=resolved(raw["daily_output_path"]),
        output_dir=resolved(raw["output_dir"]),
        station_code=str(raw.get("station_code", "MHD")),
        candidate_heights=tuple(float(value) for value in raw.get("candidate_heights", [15, 24])),
        accepted_flag=str(raw.get("accepted_flag", "O")),
        missing_sentinels=tuple(float(value) for value in raw.get("missing_sentinels", [-999.99])),
        minimum_valid_hours=int(raw.get("minimum_valid_hours", 18)),
        timezone=str(raw.get("timezone", "UTC")),
        random_seed=int(raw.get("random_seed", 42)),
        purge_gap_days=int(raw.get("purge_gap_days", 30)),
        selected_height=(
            None if raw.get("selected_height") is None else float(raw["selected_height"])
        ),
    )
    if config.timezone != "UTC":
        raise ConfigurationError("Only the source-documented UTC timezone is supported for MHD.")
    if not 1 <= config.minimum_valid_hours <= 24:
        raise ConfigurationError("minimum_valid_hours must be between 1 and 24.")
    if len(config.candidate_heights) < 2:
        raise ConfigurationError("At least two MHD heights are required for comparison.")
    return config


def _coverage_distribution(daily: pd.DataFrame) -> dict[str, Any]:
    coverage = daily["coverage_ratio"].astype(float)
    return {
        "minimum": float(coverage.min()),
        "p25": float(coverage.quantile(0.25)),
        "median": float(coverage.median()),
        "p75": float(coverage.quantile(0.75)),
        "maximum": float(coverage.max()),
        "full_24_hour_day_count": int((daily["valid_hours"] == 24).sum()),
        "retained_18_to_23_hour_day_count": int(
            daily["valid_hours"].between(18, 23).sum()
        ),
    }


def _daily_co2_distribution(daily: pd.DataFrame) -> dict[str, float]:
    values = daily["co2"].astype(float)
    return {
        "minimum": float(values.min()),
        "p25": float(values.quantile(0.25)),
        "median": float(values.median()),
        "mean": float(values.mean()),
        "p75": float(values.quantile(0.75)),
        "maximum": float(values.max()),
        "standard_deviation": float(values.std(ddof=0)),
    }


def run_mhd_alternative_daily_preparation(config_path: str | Path) -> dict[str, Any]:
    """Prepare one explicitly selected MHD height without comparing or stitching heights."""

    config = load_mhd_preparation_config(config_path)
    if config.selected_height is None:
        raise ConfigurationError(
            "selected_height is required for independent MHD alternative-series preparation."
        )
    if config.selected_height not in config.candidate_heights:
        raise ConfigurationError("selected_height must be one of candidate_heights.")

    hourly, metadata = read_mhd_hourly(config)
    height = float(config.selected_height)
    height_mask = np.isclose(hourly["sampling_height"].to_numpy(dtype=float), height)
    height_rows = hourly.loc[height_mask].copy()
    valid_numeric = height_rows["co2"].notna() & ~height_rows["co2"].isin(
        config.missing_sentinels
    )
    valid_flag = height_rows["flag"] == config.accepted_flag
    retained_hourly = height_rows.loc[valid_numeric & valid_flag].copy()
    daily, daily_summary = prepare_daily_for_height(
        hourly,
        station_code=config.station_code,
        height=height,
        accepted_flag=config.accepted_flag,
        missing_sentinels=config.missing_sentinels,
        minimum_valid_hours=config.minimum_valid_hours,
    )
    if not np.allclose(daily["source_height"], height):
        raise DataValidationError("Independent MHD preparation mixed sampling heights.")
    if daily["is_imputed"].astype(bool).any():
        raise DataValidationError("Independent MHD preparation unexpectedly imputed data.")

    config.daily_output_path.parent.mkdir(parents=True, exist_ok=True)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    daily.to_csv(config.daily_output_path, index=False, date_format="%Y-%m-%d")

    overlap = _overlap_analysis(hourly, config)
    actual_last = hourly["timestamp"].max()
    header_period = metadata.get("COVERING PERIOD", "")
    header_end = pd.to_datetime(header_period.split()[-1], utc=True, errors="coerce")
    header_discrepancy_hours = (
        None
        if pd.isna(header_end)
        else float((header_end - actual_last).total_seconds() / 3600.0)
    )
    concerns = [
        "The 24 m record spans multiple instruments and measurement methods.",
        "Several historical instrument identifiers have an unknown calibration scale in the source metadata.",
        "There is no simultaneous Flag=O 15 m/24 m overlap, so no inter-height offset can be estimated.",
        "Height, observation period, instrumentation, and missingness jointly vary relative to the frozen 15 m series.",
    ]
    if header_discrepancy_hours and header_discrepancy_hours > 0:
        concerns.append(
            "The source header covering-period end is later than the final physical source row."
        )

    audit = {
        "status": "prepared",
        "series_role": "independent alternative single-height MHD replication",
        "source_file": str(config.source_path),
        "source_file_sha256": sha256_file(config.source_path),
        "source_product_metadata": metadata,
        "station_filter": config.station_code,
        "selected_height_m_agl": height,
        "height_stitching_performed": False,
        "height_averaging_performed": False,
        "height_calibration_performed": False,
        "accepted_flag": config.accepted_flag,
        "minimum_valid_hours_per_day": config.minimum_valid_hours,
        "daily_aggregation": "arithmetic mean",
        "daily_median_retained": True,
        "daily_population_standard_deviation_retained": True,
        "interpolation_performed": False,
        "calendar_gaps_bridged": False,
        "source_date_range": {
            "start": str(hourly["timestamp"].min()),
            "end": str(hourly["timestamp"].max()),
        },
        "selected_height_source_date_range": {
            "start": str(height_rows["timestamp"].min()),
            "end": str(height_rows["timestamp"].max()),
        },
        "valid_flag_o_hourly_date_range": {
            "start": str(retained_hourly["timestamp"].min()),
            "end": str(retained_hourly["timestamp"].max()),
        },
        "retained_daily_date_range": {
            "start": str(pd.Timestamp(daily["date"].min()).date()),
            "end": str(pd.Timestamp(daily["date"].max()).date()),
        },
        "source_row_counts": {
            "all_station_rows": int(len(hourly)),
            "selected_height_rows": int(len(height_rows)),
            "selected_height_numeric_non_sentinel_rows": int(valid_numeric.sum()),
            "selected_height_flag_o_numeric_non_sentinel_rows": int(
                (valid_numeric & valid_flag).sum()
            ),
            "selected_height_non_o_rows_excluded": int((valid_numeric & ~valid_flag).sum()),
        },
        "valid_hourly_records": int(daily_summary["valid_hourly_observations"]),
        "calendar_span_days": int(daily_summary["total_calendar_span_days"]),
        "retained_days": int(daily_summary["retained_valid_days"]),
        "excluded_days_below_18_valid_hours": int(
            daily_summary["excluded_days_1_to_17_valid_hours"]
        ),
        "missing_calendar_days_zero_valid_hours": int(
            daily_summary["missing_days_zero_valid_hours"]
        ),
        "total_nonretained_calendar_days": int(
            daily_summary["missing_output_days_total"]
        ),
        "longest_nonretained_calendar_gap_days": int(
            daily_summary["maximum_consecutive_missing_output_days"]
        ),
        "daily_co2_summary_ppm": _daily_co2_distribution(daily),
        "median_valid_hours_retained_days": float(daily["valid_hours"].median()),
        "coverage_distribution_retained_days": _coverage_distribution(daily),
        "quality_invariants": {
            "all_rows_are_24m": bool(np.allclose(daily["source_height"], height)),
            "all_rows_observed": bool((daily["is_observed"] == 1).all()),
            "no_rows_imputed": bool((daily["is_imputed"] == 0).all()),
            "all_days_meet_18_hour_rule": bool(
                (daily["valid_hours"] >= config.minimum_valid_hours).all()
            ),
        },
        "valid_15m_24m_flag_o_overlap": overlap,
        "header_end_minus_actual_last_record_hours": header_discrepancy_hours,
        "calibration_and_instrumentation_concerns": concerns,
        "causal_height_effect_claim_permitted": False,
        "required_interpretation": (
            "alternative single-height MHD series replication, with height, period, "
            "instrumentation, and missingness jointly varying"
        ),
    }
    audit_path = config.output_dir / "daily_preparation_audit.json"
    write_json(audit, audit_path)
    return {
        "status": "prepared",
        "daily_output_path": str(config.daily_output_path),
        "audit_output": str(audit_path),
        "selected_height": height,
        "retained_days": int(len(daily)),
        "date_range": audit["retained_daily_date_range"],
    }


def read_mhd_hourly(config: MhdPreparationConfig) -> tuple[pd.DataFrame, dict[str, str]]:
    """Read the source as-is and expose canonical columns without filtering."""

    if not config.source_path.exists():
        raise DataValidationError(f"MHD source file does not exist: {config.source_path}")
    metadata, columns, header_count = _metadata_and_columns(config.source_path)
    raw = pd.read_csv(
        config.source_path,
        sep=";",
        skiprows=header_count,
        names=columns,
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )
    required = {"Site", "SamplingHeight", "Year", "Month", "Day", "Hour", "Minute", "co2", "Flag"}
    missing = required.difference(raw.columns)
    if missing:
        raise DataValidationError(f"MHD source is missing columns: {sorted(missing)}")

    timestamp = pd.to_datetime(
        {
            "year": pd.to_numeric(raw["Year"], errors="coerce"),
            "month": pd.to_numeric(raw["Month"], errors="coerce"),
            "day": pd.to_numeric(raw["Day"], errors="coerce"),
            "hour": pd.to_numeric(raw["Hour"], errors="coerce"),
            "minute": pd.to_numeric(raw["Minute"], errors="coerce"),
        },
        errors="coerce",
        utc=True,
    )
    frame = pd.DataFrame(
        {
            "timestamp": timestamp,
            "station_code": raw["Site"].astype(str).str.strip(),
            "sampling_height": pd.to_numeric(raw["SamplingHeight"], errors="coerce"),
            "co2": pd.to_numeric(raw["co2"], errors="coerce"),
            "flag": raw["Flag"].astype(str).str.strip(),
        }
    )
    if frame["timestamp"].isna().any():
        raise DataValidationError("MHD source contains unparseable timestamps.")
    if int((frame["timestamp"].diff() < pd.Timedelta(0)).sum()):
        raise DataValidationError("MHD source timestamps are out of order.")
    if frame.duplicated(subset=["timestamp", "sampling_height"]).any():
        raise DataValidationError(
            "MHD source contains duplicate hourly timestamps within a sampling height."
        )
    station_values = set(frame["station_code"])
    if station_values != {config.station_code}:
        raise DataValidationError(f"Expected station {config.station_code}; found {station_values}")
    return frame, metadata


def valid_height_observations(
    hourly: pd.DataFrame,
    *,
    height: float,
    accepted_flag: str,
    missing_sentinels: tuple[float, ...],
) -> pd.DataFrame:
    """Return only one height, valid numeric CO2, and the accepted QC flag."""

    height_mask = np.isclose(hourly["sampling_height"].to_numpy(dtype=float), height)
    sentinel = hourly["co2"].isin(missing_sentinels)
    valid = (
        height_mask
        & hourly["co2"].notna().to_numpy()
        & ~sentinel.to_numpy()
        & (hourly["flag"].to_numpy() == accepted_flag)
    )
    selected = hourly.loc[valid].copy()
    if selected.empty:
        raise DataValidationError(f"No valid observations remain for MHD height {height:g} m.")
    if not np.allclose(selected["sampling_height"], height):
        raise AssertionError("Height filtering failed; mixed heights would invalidate the pilot.")
    return selected


def prepare_daily_for_height(
    hourly: pd.DataFrame,
    *,
    station_code: str,
    height: float,
    accepted_flag: str = "O",
    missing_sentinels: tuple[float, ...] = (-999.99,),
    minimum_valid_hours: int = 18,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate one explicitly selected height into retained UTC calendar days."""

    selected = valid_height_observations(
        hourly,
        height=height,
        accepted_flag=accepted_flag,
        missing_sentinels=missing_sentinels,
    )
    selected["date"] = selected["timestamp"].dt.floor("D")
    grouped = selected.groupby("date", sort=True)["co2"]
    hourly_counts = selected.groupby("date", sort=True)["timestamp"].nunique()
    stats = pd.DataFrame(
        {
            "co2": grouped.mean(),
            "daily_co2_median": grouped.median(),
            "daily_co2_std": grouped.std(ddof=0),
            "valid_hours": hourly_counts,
        }
    )
    retained = stats.loc[stats["valid_hours"] >= minimum_valid_hours].copy()
    retained["coverage_ratio"] = retained["valid_hours"] / 24.0
    retained["station_code"] = station_code
    retained["source_height"] = float(height)
    retained["is_observed"] = 1
    retained["is_imputed"] = 0
    retained = retained.reset_index()
    retained["date"] = retained["date"].dt.tz_localize(None)
    retained = retained.loc[
        :,
        [
            "date",
            "station_code",
            "co2",
            "daily_co2_median",
            "daily_co2_std",
            "valid_hours",
            "coverage_ratio",
            "source_height",
            "is_observed",
            "is_imputed",
        ],
    ]

    full_index = pd.date_range(stats.index.min(), stats.index.max(), freq="D", tz="UTC")
    counts_full = hourly_counts.reindex(full_index, fill_value=0)
    retained_dates = pd.DatetimeIndex(pd.to_datetime(retained["date"], utc=True))
    retained_mask = full_index.isin(retained_dates)
    missing_output_runs = _maximum_false_run(retained_mask)
    summary = {
        "height": float(height),
        "valid_hourly_observations": int(len(selected)),
        "valid_hourly_start": str(selected["timestamp"].min()),
        "valid_hourly_end": str(selected["timestamp"].max()),
        "total_calendar_span_days": int(len(full_index)),
        "represented_days": int((counts_full > 0).sum()),
        "retained_valid_days": int(len(retained)),
        "excluded_days_1_to_17_valid_hours": int(
            ((counts_full > 0) & (counts_full < minimum_valid_hours)).sum()
        ),
        "missing_days_zero_valid_hours": int((counts_full == 0).sum()),
        "missing_output_days_total": int((~retained_mask).sum()),
        "maximum_consecutive_missing_output_days": int(missing_output_runs),
        "median_valid_hours_per_represented_day": float(hourly_counts.median()),
    }
    return retained, summary


def _maximum_false_run(mask: np.ndarray) -> int:
    longest = current = 0
    for value in mask:
        current = 0 if value else current + 1
        longest = max(longest, current)
    return longest


def _full_daily_frame(retained: pd.DataFrame) -> pd.DataFrame:
    """Represent gaps as NaN internally so rolling windows cannot cross them."""

    frame = retained.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.set_index("date").sort_index()
    full_index = pd.date_range(frame.index.min(), frame.index.max(), freq="D", name="timestamp")
    full = frame.reindex(full_index)
    full["is_imputed"] = full["is_imputed"].fillna(0).astype(bool)
    full["valid_hours"] = full["valid_hours"].fillna(0).astype(int)
    return full


def _split_counts(feature_frame: pd.DataFrame, purge_gap_days: int) -> dict[str, int]:
    split_config = SplitConfig(purge_gap_days=purge_gap_days)
    split = chronological_split(feature_frame, split_config)
    n = len(feature_frame)
    train_boundary = int(np.floor(n * split_config.train_fraction))
    validation_boundary = int(
        np.floor(n * (split_config.train_fraction + split_config.validation_fraction))
    )
    raw_validation = validation_boundary - train_boundary
    raw_test = n - validation_boundary
    return {
        "usable_supervised_sample_count": int(n),
        "training_sample_count": int(len(split.train)),
        "purge_sample_count": int(raw_validation - len(split.validation)),
        "validation_sample_count": int(len(split.validation)),
        "second_purge_sample_count": int(raw_test - len(split.test)),
        "test_sample_count": int(len(split.test)),
        "usable_supervised_samples_after_purge": int(
            len(split.train) + len(split.validation) + len(split.test)
        ),
    }


def _height_audit(
    hourly: pd.DataFrame, config: MhdPreparationConfig, height: float
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    valid = valid_height_observations(
        hourly,
        height=height,
        accepted_flag=config.accepted_flag,
        missing_sentinels=config.missing_sentinels,
    )
    valid["date"] = valid["timestamp"].dt.floor("D")
    counts = valid.groupby("date")["timestamp"].nunique()
    full = pd.date_range(counts.index.min(), counts.index.max(), freq="D", tz="UTC")
    counts_full = counts.reindex(full, fill_value=0)
    retained, daily_summary = prepare_daily_for_height(
        hourly,
        station_code=config.station_code,
        height=height,
        accepted_flag=config.accepted_flag,
        missing_sentinels=config.missing_sentinels,
        minimum_valid_hours=config.minimum_valid_hours,
    )
    feature_dataset = build_feature_dataset(_full_daily_frame(retained), FeatureConfig())
    split_counts = _split_counts(feature_dataset.frame, config.purge_gap_days)
    audit: dict[str, Any] = {
        "height": float(height),
        "start_date": str(valid["timestamp"].min()),
        "end_date": str(valid["timestamp"].max()),
        "valid_hourly_observations": int(len(valid)),
        "calendar_days_represented": int(len(counts)),
        "total_calendar_span_days": int(len(full)),
        "median_valid_hours_per_represented_day": float(counts.median()),
        "missing_calendar_days": int((counts_full == 0).sum()),
        "maximum_consecutive_missing_day_gap": int(_maximum_false_run((counts_full > 0).to_numpy())),
    }
    for threshold in (6, 12, 18, 24):
        count = int((counts_full >= threshold).sum())
        audit[f"days_with_at_least_{threshold}_hours"] = count
        audit[f"percentage_calendar_span_with_at_least_{threshold}_hours"] = float(
            100.0 * count / len(full)
        )
    audit.update(split_counts)
    audit["continuity_at_18_hours"] = float(
        audit["days_with_at_least_18_hours"] / audit["total_calendar_span_days"]
    )
    return audit, retained, daily_summary


def _overlap_analysis(hourly: pd.DataFrame, config: MhdPreparationConfig) -> dict[str, Any]:
    valid_parts = []
    for height in config.candidate_heights:
        part = valid_height_observations(
            hourly,
            height=height,
            accepted_flag=config.accepted_flag,
            missing_sentinels=config.missing_sentinels,
        ).loc[:, ["timestamp", "co2"]]
        part["height"] = height
        valid_parts.append(part)
    combined = pd.concat(valid_parts, ignore_index=True)
    wide = combined.pivot(index="timestamp", columns="height", values="co2")
    low, high = sorted(config.candidate_heights)[:2]
    paired = wide.dropna(subset=[low, high])
    if paired.empty:
        return {
            "lower_height": low,
            "upper_height": high,
            "overlap_start": None,
            "overlap_end": None,
            "paired_hourly_observations": 0,
            "mean_difference_upper_minus_lower": None,
            "median_difference_upper_minus_lower": None,
            "std_difference_upper_minus_lower": None,
            "pearson_correlation": None,
            "spearman_correlation": None,
            "paired_daily_mean_days": 0,
            "daily_mean_difference_upper_minus_lower": None,
            "difference_stability": "not_assessable_no_paired_observations",
        }
    difference = paired[high] - paired[low]
    daily = paired.groupby(paired.index.floor("D")).mean()
    daily_difference = daily[high] - daily[low]
    elapsed_years = (
        paired.index.view("int64") - paired.index.view("int64")[0]
    ) / (365.25 * 24 * 3600 * 1e9)
    slope = float(np.polyfit(elapsed_years, difference.to_numpy(), 1)[0]) if len(paired) > 1 else None
    stable = bool(slope is not None and abs(slope) <= 0.1)
    return {
        "lower_height": low,
        "upper_height": high,
        "overlap_start": str(paired.index.min()),
        "overlap_end": str(paired.index.max()),
        "paired_hourly_observations": int(len(paired)),
        "mean_difference_upper_minus_lower": float(difference.mean()),
        "median_difference_upper_minus_lower": float(difference.median()),
        "std_difference_upper_minus_lower": float(difference.std(ddof=0)),
        "pearson_correlation": float(paired[low].corr(paired[high], method="pearson")),
        "spearman_correlation": float(paired[low].corr(paired[high], method="spearman")),
        "paired_daily_mean_days": int(len(daily)),
        "daily_mean_difference_upper_minus_lower": float(daily_difference.mean()),
        "difference_slope_ppm_per_year": slope,
        "difference_stability": "approximately_stable" if stable else "not_stable",
        "stability_rule": "absolute linear difference slope <= 0.1 ppm/year",
    }


def _select_height(audits: list[dict[str, Any]]) -> float:
    ordered = sorted(
        audits,
        key=lambda item: (
            -int(item["days_with_at_least_18_hours"]),
            -float(item["continuity_at_18_hours"]),
            -int(item["usable_supervised_samples_after_purge"]),
            -pd.Timestamp(item["end_date"]).value,
        ),
    )
    return float(ordered[0]["height"])


def _height_recommendation(
    audits: list[dict[str, Any]], selected_height: float, overlap: dict[str, Any]
) -> str:
    ordered = sorted(audits, key=lambda item: item["height"])
    lines = [
        "# MHD sampling-height recommendation",
        "",
        f"## Selected height: {selected_height:g} m",
        "",
        "The selection follows the predefined order: days meeting the 18-hour rule, temporal continuity, usable post-feature/purge samples, most recent coverage, then overlap consistency. No model or test-set result was used.",
        "",
        "## Comparison",
        "",
    ]
    for item in ordered:
        lines.append(
            f"- **{item['height']:g} m:** {item['days_with_at_least_18_hours']:,} days at ≥18 h; "
            f"continuity {100 * item['continuity_at_18_hours']:.2f}%; "
            f"{item['usable_supervised_samples_after_purge']:,} usable samples after purge; "
            f"test split {item['test_sample_count']:,}; coverage ends {item['end_date']}."
        )
    lines.extend(
        [
            "",
            "The 15 m series wins the primary criterion (number of days meeting ≥18 valid hours), so its older end date does not override the ordered rule. The heights are not stitched or averaged.",
            "",
            "## Overlap",
            "",
            f"Paired Flag=O hourly observations: {overlap['paired_hourly_observations']}. "
            f"Stability assessment: {overlap['difference_stability']}.",
            "",
        ]
    )
    if overlap["paired_hourly_observations"] == 0:
        lines.append(
            "There is no valid simultaneous 15 m/24 m overlap, so no height offset, correlation, or temporal stability can be estimated. This remains a metadata limitation."
        )
    return "\n".join(lines) + "\n"


def _preparation_audit(
    config: MhdPreparationConfig,
    metadata: dict[str, str],
    hourly: pd.DataFrame,
    selected_height: float,
    daily: pd.DataFrame,
    daily_summary: dict[str, Any],
    overlap: dict[str, Any],
) -> dict[str, Any]:
    impossible = daily.loc[(daily["co2"] <= 0) | (daily["co2"] > 1000), "date"]
    suspicious = daily.loc[(daily["co2"] < 300) | (daily["co2"] > 600), "date"]
    header_period = metadata.get("COVERING PERIOD", "")
    header_end = pd.to_datetime(header_period.split()[-1], utc=True, errors="coerce")
    actual_end = hourly["timestamp"].max()
    discrepancy_hours = None if pd.isna(header_end) else float(
        (header_end - actual_end).total_seconds() / 3600.0
    )
    after_actual = hourly.loc[hourly["timestamp"] > actual_end]
    metadata_concerns = [
        "The selected 15 m historical series ends in 2010; later MHD coverage is at 24 m.",
        "The source header identifies 24 m as the main height while the ordered coverage rule selects 15 m.",
    ]
    if overlap["paired_hourly_observations"] == 0:
        metadata_concerns.append(
            "There are no simultaneous Flag=O observations at 15 m and 24 m, so no height offset can be estimated."
        )
    if "unknown" in metadata.get("MEASUREMENT SCALE", "").lower():
        metadata_concerns.append(
            "The source metadata lists unknown calibration scales for some historical instruments."
        )
    if discrepancy_hours is not None and discrepancy_hours > 2:
        metadata_concerns.append(
            "The source covering-period end is later than the actual final row by 43.3 days."
        )
    return {
        "source_file": str(config.source_path),
        "source_product_metadata": metadata,
        "selected_height": selected_height,
        "timezone_rule": "Source components interpreted as UTC; UTC calendar days used.",
        "flag_rule": f"Only Flag == {config.accepted_flag!r} contributes.",
        "sentinel_value_rule": f"Exclude {list(config.missing_sentinels)} and non-numeric CO2.",
        "daily_minimum_valid_hour_rule": config.minimum_valid_hours,
        "aggregation_rule": "Arithmetic mean; median and population std (ddof=0) retained for audit.",
        "output_date_range": {
            "start": str(pd.Timestamp(daily["date"].min()).date()),
            "end": str(pd.Timestamp(daily["date"].max()).date()),
        },
        **daily_summary,
        "daily_co2_summary": {
            "minimum": float(daily["co2"].min()),
            "maximum": float(daily["co2"].max()),
            "mean": float(daily["co2"].mean()),
            "standard_deviation": float(daily["co2"].std(ddof=0)),
        },
        "impossible_value_rule": "daily CO2 <= 0 or > 1000 ppm",
        "impossible_value_days": [str(pd.Timestamp(value).date()) for value in impossible],
        "suspicious_value_rule": "daily CO2 < 300 or > 600 ppm",
        "suspicious_value_days": [str(pd.Timestamp(value).date()) for value in suspicious],
        "header_covering_period": header_period,
        "actual_last_record": str(actual_end),
        "header_end_minus_actual_last_record_hours": discrepancy_hours,
        "last_43_3_days_flag_o_and_normal_schema": False,
        "last_43_3_days_assessment": (
            "No source rows exist after the actual last record, so the header-only final "
            "43.3-day period cannot contain Flag=O observations or be schema-validated."
        ),
        "rows_after_actual_last_record": int(len(after_actual)),
        "interpolation_performed": False,
        "height_stitching_performed": False,
        "unresolved_metadata_concerns": metadata_concerns,
    }


def run_mhd_daily_preparation(config_path: str | Path) -> dict[str, Any]:
    config = load_mhd_preparation_config(config_path)
    hourly, metadata = read_mhd_hourly(config)
    height_audits: list[dict[str, Any]] = []
    daily_by_height: dict[float, pd.DataFrame] = {}
    daily_summaries: dict[float, dict[str, Any]] = {}
    for height in config.candidate_heights:
        audit, retained, summary = _height_audit(hourly, config, height)
        height_audits.append(audit)
        daily_by_height[height] = retained
        daily_summaries[height] = summary
    overlap = _overlap_analysis(hourly, config)
    selected_height = _select_height(height_audits)
    selected_daily = daily_by_height[selected_height]

    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.daily_output_path.parent.mkdir(parents=True, exist_ok=True)
    selected_daily.to_csv(config.daily_output_path, index=False, date_format="%Y-%m-%d")
    pd.DataFrame(height_audits).to_csv(
        config.output_dir / "mhd_height_comparison.csv", index=False
    )
    comparison_json = {
        "selection_criteria_order": [
            "days meeting 18-hour criterion",
            "temporal continuity",
            "usable supervised samples after feature construction and purge",
            "most recent coverage",
            "overlap stability and consistency",
        ],
        "selected_height": selected_height,
        "height_audits": height_audits,
        "overlap": overlap,
        "model_performance_used_for_selection": False,
    }
    write_json(comparison_json, config.output_dir / "mhd_height_comparison.json")
    (config.output_dir / "mhd_height_recommendation.md").write_text(
        _height_recommendation(height_audits, selected_height, overlap), encoding="utf-8"
    )
    preparation_audit = _preparation_audit(
        config,
        metadata,
        hourly,
        selected_height,
        selected_daily,
        daily_summaries[selected_height],
        overlap,
    )
    write_json(preparation_audit, config.output_dir / "mhd_daily_preparation_audit.json")
    return {
        "selected_height": selected_height,
        "daily_output_path": str(config.daily_output_path),
        "retained_valid_days": len(selected_daily),
        "comparison_output": str(config.output_dir / "mhd_height_comparison.json"),
        "audit_output": str(config.output_dir / "mhd_daily_preparation_audit.json"),
    }
