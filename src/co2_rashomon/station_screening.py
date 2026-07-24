"""Read-only source-file audit for candidate pilot stations.

This module intentionally does not aggregate, interpolate, sort, deduplicate,
or otherwise alter observations. Incompatible source frequency is reported as
a blocker rather than silently converted into a daily product.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .errors import ConfigurationError, DataValidationError
from .utils import write_json


@dataclass(frozen=True)
class ScreeningSpec:
    path: Path
    station_code_column: str
    timestamp_components: tuple[str, ...]
    co2_column: str
    quality_column: str | None
    accepted_quality_values: tuple[Any, ...]
    intake_height_column: str | None
    missing_sentinels: tuple[float, ...]


def _metadata_and_columns(path: Path) -> tuple[dict[str, str], list[str], int]:
    metadata: dict[str, str] = {}
    header_lines: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith("#"):
                break
            header_lines.append(line.rstrip("\n"))
            match = re.match(r"^# ([A-Z][A-Z /-]+):\s*(.*)$", line.rstrip("\n"))
            if match:
                metadata[match.group(1).strip()] = match.group(2).strip()
    if not header_lines:
        raise DataValidationError(f"Expected an ICOS comment header in {path}")
    column_line = next(
        (line for line in reversed(header_lines) if ";" in line and line.startswith("#")), None
    )
    if column_line is None:
        raise DataValidationError(f"Could not detect the semicolon column header in {path}")
    columns = [value.strip() for value in column_line[1:].split(";")]
    return metadata, columns, len(header_lines)


def _parse_timestamp(frame: pd.DataFrame, components: tuple[str, ...]) -> pd.Series:
    required = ("Year", "Month", "Day")
    if not all(column in components and column in frame.columns for column in required):
        return pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    mapping: dict[str, pd.Series] = {
        "year": pd.to_numeric(frame["Year"], errors="coerce"),
        "month": pd.to_numeric(frame["Month"], errors="coerce"),
        "day": pd.to_numeric(frame["Day"], errors="coerce"),
    }
    if "Hour" in components and "Hour" in frame.columns:
        mapping["hour"] = pd.to_numeric(frame["Hour"], errors="coerce")
    if "Minute" in components and "Minute" in frame.columns:
        mapping["minute"] = pd.to_numeric(frame["Minute"], errors="coerce")
    return pd.to_datetime(mapping, errors="coerce")


def _calendar_gap_metrics(
    dates: pd.DatetimeIndex,
) -> tuple[int | None, int | None, float | None]:
    unique = pd.DatetimeIndex(dates.dropna().normalize().unique()).sort_values()
    if len(unique) == 0:
        return None, None, None
    full = pd.date_range(unique.min(), unique.max(), freq="D")
    missing = len(full.difference(unique))
    if len(unique) == 1:
        return missing, missing, None
    differences = np.diff(unique.values).astype("timedelta64[D]").astype(int)
    absent_runs = np.maximum(differences - 1, 0)
    return int(missing), int(absent_runs.max(initial=0)), float(np.median(differences))


def _nullable_median(frame: pd.DataFrame, column: str | None) -> float | None:
    if column is None or column not in frame.columns:
        return None
    values = pd.to_numeric(frame[column], errors="coerce")
    return None if values.notna().sum() == 0 else float(values.median())


def audit_icos_file(spec: ScreeningSpec) -> dict[str, Any]:
    metadata, columns, header_count = _metadata_and_columns(spec.path)
    frame = pd.read_csv(
        spec.path,
        sep=";",
        skiprows=header_count,
        names=columns,
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )
    missing_columns = {
        spec.station_code_column,
        spec.co2_column,
        *spec.timestamp_components,
    }.difference(frame.columns)
    if missing_columns:
        raise DataValidationError(f"{spec.path.name} is missing mapped columns: {missing_columns}")

    timestamp = _parse_timestamp(frame, spec.timestamp_components)
    co2 = pd.to_numeric(frame[spec.co2_column], errors="coerce")
    sentinel_missing = co2.isin(spec.missing_sentinels)
    missing_co2 = co2.isna() | sentinel_missing
    quality_distribution: dict[str, int] = {}
    if spec.quality_column and spec.quality_column in frame.columns:
        quality_values = frame[spec.quality_column].astype(str).str.strip()
        quality_distribution = {
            str(key): int(value) for key, value in quality_values.value_counts().items()
        }
        quality_valid = quality_values.isin(spec.accepted_quality_values)
    else:
        quality_valid = pd.Series(True, index=frame.index)
    valid_co2 = ~missing_co2
    qc_valid_co2 = valid_co2 & quality_valid

    parsed = timestamp.dropna()
    timestamp_differences = parsed.diff()
    duplicate_timestamps = int(parsed.duplicated(keep="first").sum())
    out_of_order = int((timestamp_differences < pd.Timedelta(0)).sum())
    missing_days, max_calendar_gap, median_calendar_gap = _calendar_gap_metrics(
        pd.DatetimeIndex(parsed)
    )
    valid_dates = pd.DatetimeIndex(timestamp.loc[qc_valid_co2 & timestamp.notna()])
    missing_valid_days, max_valid_gap, median_valid_gap = _calendar_gap_metrics(valid_dates)

    station_values = sorted(
        value for value in frame[spec.station_code_column].astype(str).str.strip().unique() if value
    )
    station_code = station_values[0] if len(station_values) == 1 else spec.path.stem
    heights: list[float] = []
    if spec.intake_height_column and spec.intake_height_column in frame.columns:
        heights = sorted(
            float(value)
            for value in pd.to_numeric(frame[spec.intake_height_column], errors="coerce")
            .dropna()
            .unique()
        )

    time_interval = metadata.get("TIME INTERVAL", "unknown").lower()
    detected_date = "+".join(spec.timestamp_components) + f" (composite; {time_interval})"
    optional_available = [
        column
        for column in (
            spec.station_code_column,
            spec.intake_height_column,
        )
        if column and column in frame.columns
    ]
    concerns = []
    if time_interval != "daily":
        concerns.append(f"source frequency is {time_interval}, not daily")
    if duplicate_timestamps:
        concerns.append(f"{duplicate_timestamps} duplicate composite timestamps")
    if out_of_order:
        concerns.append(f"{out_of_order} out-of-order timestamp transitions")
    if len(heights) > 1:
        concerns.append(f"multiple sampling heights present: {heights}")
    if timestamp.isna().any():
        concerns.append(f"{int(timestamp.isna().sum())} timestamps failed to parse")
    header_period_end: pd.Timestamp | None = None
    header_end_difference_hours: float | None = None
    covering_period = metadata.get("COVERING PERIOD")
    if covering_period and not parsed.empty:
        period_parts = covering_period.split()
        if len(period_parts) >= 2:
            header_period_end = pd.to_datetime(period_parts[-1], errors="coerce")
            if not pd.isna(header_period_end):
                header_end_difference_hours = float(
                    abs((header_period_end - parsed.max()).total_seconds()) / 3600.0
                )
                if header_end_difference_hours > 2:
                    concerns.append(
                        "header covering-period end differs from final row by "
                        f"{header_end_difference_hours / 24.0:.1f} days"
                    )
    nonmissing_quality_values = sorted(
        set(frame.loc[valid_co2, spec.quality_column].astype(str).str.strip())
    ) if spec.quality_column and spec.quality_column in frame.columns else []
    unaccepted_nonmissing_flags = [
        value for value in nonmissing_quality_values if value not in spec.accepted_quality_values
    ]
    if unaccepted_nonmissing_flags:
        concerns.append(
            "non-missing CO2 uses quality flags not accepted by the explicit mapping: "
            f"{unaccepted_nonmissing_flags}"
        )
    calendar_dates = timestamp.dropna().dt.normalize()

    audit: dict[str, Any] = {
        "station_code": station_code,
        "source_file_path": str(spec.path),
        "source_format": "ICOS/ObsPack semicolon text",
        "source_time_interval": time_interval,
        "detected_date_column": detected_date,
        "detected_co2_column": spec.co2_column,
        "available_optional_columns": optional_available,
        "start_date": None if parsed.empty else str(parsed.min()),
        "end_date": None if parsed.empty else str(parsed.max()),
        "total_row_count": int(len(frame)),
        "valid_co2_row_count": int(valid_co2.sum()),
        "qc_valid_co2_row_count": int(qc_valid_co2.sum()),
        "duplicate_date_count": duplicate_timestamps,
        "duplicate_dates_exist": bool(duplicate_timestamps > 0),
        "duplicate_timestamp_definition": "duplicate full composite source timestamp",
        "duplicate_calendar_date_row_count": int(calendar_dates.duplicated(keep="first").sum()),
        "duplicate_calendar_dates_exist": bool(calendar_dates.duplicated(keep="first").any()),
        "out_of_order_timestamp_count": out_of_order,
        "dates_parse_successfully": bool(timestamp.notna().all()),
        "series_sorted": bool(out_of_order == 0),
        "missing_co2_count": int(missing_co2.sum()),
        "missing_co2_percentage": float(100.0 * missing_co2.mean()),
        "missing_calendar_day_count": missing_days,
        "calendar_gaps_exist": bool(missing_days and missing_days > 0),
        "maximum_consecutive_calendar_gap": max_calendar_gap,
        "median_calendar_gap": median_calendar_gap,
        "missing_qc_valid_calendar_day_count": missing_valid_days,
        "maximum_consecutive_qc_valid_calendar_gap": max_valid_gap,
        "median_qc_valid_calendar_gap": median_valid_gap,
        "imputed_day_percentage": None,
        "median_valid_hours": None,
        "median_coverage_ratio": None,
        "intake_heights": heights,
        "median_intake_height": _nullable_median(frame, spec.intake_height_column),
        "header_covering_period": covering_period,
        "header_end_difference_hours": header_end_difference_hours,
        "usable_supervised_sample_count": None,
        "feature_construction_status": "not_attempted_incompatible_hourly_input",
        "training_sample_count": None,
        "purge_sample_count": None,
        "validation_sample_count": None,
        "second_purge_sample_count": None,
        "test_sample_count": None,
        "positive_class_proportion_training": None,
        "positive_class_proportion_validation": None,
        "positive_class_proportion_test": None,
        "split_class_representation_status": "not_assessed",
        "majority_class_accuracy": None,
        "majority_class_balanced_accuracy": None,
        "direction_persistence_accuracy": None,
        "direction_persistence_balanced_accuracy": None,
        "optional_quality_fields_available": {
            "is_imputed": False,
            "valid_hours": False,
            "coverage_ratio": False,
            "intake_height": bool(spec.intake_height_column in frame.columns),
        },
        "quality_flag_distribution": quality_distribution,
        "accepted_quality_values": list(spec.accepted_quality_values),
        "unaccepted_nonmissing_quality_flags": unaccepted_nonmissing_flags,
        "daily_pipeline_eligible_without_resampling": False,
        "suitable_for_current_co2_only_experiment": False,
        "blocking_concerns": concerns,
        "header_metadata": metadata,
    }
    return audit


def _load_screening_config(path: Path) -> tuple[Path, list[ScreeningSpec]]:
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict) or not isinstance(raw.get("stations"), list):
        raise ConfigurationError("Screening config requires a stations list.")
    base = path.parent
    output = Path(raw.get("output_dir", "../outputs"))
    output = output if output.is_absolute() else (base / output).resolve()
    specs = []
    for item in raw["stations"]:
        source = Path(item["path"])
        source = source if source.is_absolute() else (base / source).resolve()
        specs.append(
            ScreeningSpec(
                path=source,
                station_code_column=str(item["station_code_column"]),
                timestamp_components=tuple(item["timestamp_components"]),
                co2_column=str(item["co2_column"]),
                quality_column=item.get("quality_column"),
                accepted_quality_values=tuple(item.get("accepted_quality_values", [])),
                intake_height_column=item.get("intake_height_column"),
                missing_sentinels=tuple(float(v) for v in item.get("missing_sentinels", [])),
            )
        )
    return output, specs


def _screening_row(audit: dict[str, Any]) -> dict[str, Any]:
    excluded = {
        "header_metadata",
        "optional_quality_fields_available",
        "blocking_concerns",
        "intake_heights",
        "quality_flag_distribution",
        "accepted_quality_values",
        "unaccepted_nonmissing_quality_flags",
    }
    row = {key: value for key, value in audit.items() if key not in excluded}
    row["available_optional_columns"] = ";".join(audit["available_optional_columns"])
    row["intake_heights"] = ";".join(str(v) for v in audit["intake_heights"])
    row["blocking_concerns"] = "; ".join(audit["blocking_concerns"])
    row["quality_flag_distribution"] = ";".join(
        f"{key}:{value}" for key, value in audit["quality_flag_distribution"].items()
    )
    row["accepted_quality_values"] = ";".join(audit["accepted_quality_values"])
    row["unaccepted_nonmissing_quality_flags"] = ";".join(
        audit["unaccepted_nonmissing_quality_flags"]
    )
    return row


def _recommendation(audits: list[dict[str, Any]]) -> str:
    ordered = sorted(
        audits,
        key=lambda audit: (
            -int(audit["qc_valid_co2_row_count"]),
            float(audit["missing_co2_percentage"]),
            (
                10**9
                if audit["maximum_consecutive_qc_valid_calendar_gap"] is None
                else int(audit["maximum_consecutive_qc_valid_calendar_gap"])
            ),
        ),
    )
    lines = [
        "# Pilot station recommendation",
        "",
        "## Decision: NOT READY",
        "",
        "No pilot station can be selected for the current daily CO₂ experiment without violating the instruction not to resample the supplied series. All three supplied files declare `TIME INTERVAL: hourly`, use a composite timestamp, and contain sentinel missing values. Consequently, daily feature counts, chronological splits, class balance, and baselines are intentionally not computed.",
        "",
        "## Current source-file ranking (not a pilot selection)",
        "",
        "This provisional ordering uses QC-valid source observations first, then missingness and QC-valid calendar gaps. It must not be interpreted as a performance-based station choice.",
        "",
    ]
    for rank, audit in enumerate(ordered, start=1):
        qc_gap = audit["maximum_consecutive_qc_valid_calendar_gap"]
        qc_gap_text = "undefined" if qc_gap is None else f"{qc_gap} days"
        lines.extend(
            [
                f"{rank}. **{audit['station_code']}** — {audit['qc_valid_co2_row_count']:,} QC-valid hourly rows; "
                f"{audit['missing_co2_percentage']:.2f}% sentinel/missing CO₂; "
                f"maximum QC-valid calendar gap {qc_gap_text}. "
                f"Blockers: {', '.join(audit['blocking_concerns'])}.",
                "",
            ]
        )
    lines.extend(
        [
            "## Required manual action",
            "",
            "Provide the intended daily station files with a single `date` column and one CO₂ value per date, or explicitly authorize and define an hourly-to-daily aggregation rule (QC flags, minimum valid hours, aggregation statistic, and sampling-height policy). Until then, creating `configs/pilot.yaml` or running baseline validation would conceal a material preprocessing decision.",
            "",
            "No PRAXIS, TreeFARMS, epsilon sweep, regression experiment, or meteorological augmentation was run.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_station_screening(config_path: str | Path) -> list[dict[str, Any]]:
    config = Path(config_path).expanduser().resolve()
    output_dir, specs = _load_screening_config(config)
    audit_dir = output_dir / "station_audits"
    audit_dir.mkdir(parents=True, exist_ok=True)
    audits = [audit_icos_file(spec) for spec in specs]
    pd.DataFrame([_screening_row(audit) for audit in audits]).to_csv(
        output_dir / "station_screening.csv", index=False
    )
    for audit in audits:
        write_json(audit, audit_dir / f"{audit['station_code']}_data_audit.json")
    (output_dir / "pilot_station_recommendation.md").write_text(
        _recommendation(audits), encoding="utf-8"
    )
    pilot_dir = output_dir / "pilot"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    not_run_reason = (
        "All supplied station files are hourly; daily baseline validation would require "
        "a prohibited or not-yet-authorized resampling decision."
    )
    pd.DataFrame(
        {
            "model": [
                "majority_class",
                "direction_persistence",
                "logistic_regression",
                "greedy_cart",
            ],
            "accuracy": [None] * 4,
            "balanced_accuracy": [None] * 4,
            "f1": [None] * 4,
            "mcc": [None] * 4,
            "status": ["not_run_incompatible_hourly_input"] * 4,
        }
    ).to_csv(pilot_dir / "baseline_results.csv", index=False)
    write_json(
        {
            "decision": "NOT READY",
            "selected_station": None,
            "reason": not_run_reason,
            "candidate_audits": {
                audit["station_code"]: f"../station_audits/{audit['station_code']}_data_audit.json"
                for audit in audits
            },
        },
        pilot_dir / "data_audit.json",
    )
    write_json(
        {
            "status": "NOT READY",
            "baseline_run": False,
            "praxis_run": False,
            "selected_station": None,
            "usable_supervised_sample_count": None,
            "training_sample_count": None,
            "purge_sample_count": None,
            "validation_sample_count": None,
            "second_purge_sample_count": None,
            "test_sample_count": None,
            "class_balance": None,
            "feature_matrix_status": "not_constructed",
            "reason": not_run_reason,
            "required_manual_action": (
                "Provide daily files or approve and define hourly-to-daily aggregation, "
                "including QC, minimum-hours, statistic, and height rules."
            ),
        },
        pilot_dir / "pipeline_summary.json",
    )
    return audits
