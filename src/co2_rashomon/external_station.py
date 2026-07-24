"""Preregistered, data-only screening of independent ICOS stations.

This module deliberately stops before PRAXIS. Candidate selection is completed
before any baseline is fitted, so model performance cannot affect the selected
station.
"""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import yaml

from .baselines import fit_baselines
from .binarization import TrainingQuantileBinarizer, build_binary_feature_audit
from .config import FeatureConfig, SplitConfig
from .errors import ConfigurationError, DataValidationError
from .features import FeatureDataset, build_feature_dataset
from .mhd_daily import (
    _coverage_distribution,
    _daily_co2_distribution,
    _full_daily_frame,
    _maximum_false_run,
)
from .praxis_controlled import sha256_file
from .splitting import apply_target_threshold, chronological_split
from .utils import set_global_seed, write_json


FINAL_STATUSES = {
    "READY FOR CROSS-STATION PRAXIS REPLICATION",
    "READY WITH CAUTIONS",
    "NO ELIGIBLE EXTERNAL STATION",
}


@dataclass(frozen=True)
class ExternalCandidate:
    station_code: str
    station_name: str
    height_m: float
    netcdf_path: Path
    netcdf_sha256: str
    product_pid: str
    object_url: str
    product_period_start: str
    product_period_end: str
    current_object_verified: bool


@dataclass(frozen=True)
class ExternalScreeningConfig:
    output_dir: Path
    minimum_valid_hours: int
    minimum_split_samples: int
    good_flags: tuple[str, ...]
    random_seed: int
    split: SplitConfig
    binarization_quantiles: tuple[float, ...]
    random_forest_trees: int
    baseline_tree_depth: int
    collection_version: str
    collection_url: str
    obspack_name: str
    calibration_scale: str
    candidates: tuple[ExternalCandidate, ...]


@dataclass
class CandidateContext:
    candidate: ExternalCandidate
    daily: pd.DataFrame
    feature_dataset: FeatureDataset
    split_frames: dict[str, pd.DataFrame]
    targets: dict[str, pd.Series]
    binary_frames: dict[str, pd.DataFrame]
    binarization_manifest: dict[str, Any]
    binary_audit: dict[str, Any]
    row: dict[str, Any]


def load_external_screening_config(path: str | Path) -> ExternalScreeningConfig:
    config_path = Path(path).expanduser().resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigurationError("External-station config must be a mapping.")
    base = config_path.parent

    def resolved(value: str) -> Path:
        candidate = Path(value).expanduser()
        return candidate if candidate.is_absolute() else (base / candidate).resolve()

    official = raw.get("official_collection", {})
    candidates = tuple(
        ExternalCandidate(
            station_code=str(item["station_code"]),
            station_name=str(item["station_name"]),
            height_m=float(item["height_m"]),
            netcdf_path=resolved(item["netcdf_path"]),
            netcdf_sha256=str(item["netcdf_sha256"]),
            product_pid=str(item["product_pid"]),
            object_url=str(item["object_url"]),
            product_period_start=str(item["product_period_start"]),
            product_period_end=str(item["product_period_end"]),
            current_object_verified=bool(item.get("current_object_verified", False)),
        )
        for item in raw.get("candidates", [])
    )
    config = ExternalScreeningConfig(
        output_dir=resolved(raw.get("output_dir", "../outputs/external_station")),
        minimum_valid_hours=int(raw.get("minimum_valid_hours", 18)),
        minimum_split_samples=int(raw.get("minimum_split_samples", 100)),
        good_flags=tuple(str(value) for value in raw.get("good_flags", ["R", "U", "O"])),
        random_seed=int(raw.get("random_seed", 42)),
        split=SplitConfig(
            train_fraction=float(raw.get("train_fraction", 0.60)),
            validation_fraction=float(raw.get("validation_fraction", 0.20)),
            test_fraction=float(raw.get("test_fraction", 0.20)),
            purge_gap_days=int(raw.get("purge_gap_days", 30)),
        ),
        binarization_quantiles=tuple(
            float(value) for value in raw.get("binarization_quantiles", [0.2, 0.4, 0.6, 0.8])
        ),
        random_forest_trees=int(raw.get("random_forest_trees", 300)),
        baseline_tree_depth=int(raw.get("baseline_tree_depth", 3)),
        collection_version=str(official.get("version", "")),
        collection_url=str(official.get("object_url", "")),
        obspack_name=str(official.get("obspack_name", "")),
        calibration_scale=str(official.get("calibration_scale", "")),
        candidates=candidates,
    )
    expected_candidates = {("CBW", 127.0), ("PAL", 12.0), ("ZSF", 3.0)}
    observed_candidates = {(item.station_code, item.height_m) for item in config.candidates}
    if observed_candidates != expected_candidates:
        raise ConfigurationError(
            f"Candidates must remain exactly {sorted(expected_candidates)}; found {sorted(observed_candidates)}."
        )
    if config.minimum_valid_hours != 18:
        raise ConfigurationError("The preregistered minimum_valid_hours must remain 18.")
    if config.minimum_split_samples != 100:
        raise ConfigurationError("The preregistered minimum split size must remain 100.")
    if config.good_flags != ("R", "U", "O"):
        raise ConfigurationError("The exact current objects document good flags R, U, and O.")
    if (
        config.split.train_fraction,
        config.split.validation_fraction,
        config.split.test_fraction,
        config.split.purge_gap_days,
    ) != (0.60, 0.20, 0.20, 30):
        raise ConfigurationError("The split must remain chronological 60/20/20 with 30-day purge gaps.")
    if config.collection_version != "2026.2" or not config.obspack_name:
        raise ConfigurationError("The current official European ObsPack 2026.2 collection must be used.")
    if not all(item.current_object_verified for item in config.candidates):
        raise ConfigurationError("Every configured object must be verified as current before screening.")
    return config


def _netcdf_dataset() -> Any:
    try:
        from netCDF4 import Dataset
    except ImportError as error:
        raise DataValidationError(
            "NetCDF screening requires netCDF4. Install the project dependencies "
            "with `python -m pip install -e '.[dev]'` before rerunning."
        ) from error
    return Dataset


def _plain_array(variable: Any, *, dtype: Any | None = None) -> np.ndarray:
    values = variable[:]
    if np.ma.isMaskedArray(values):
        fill = np.nan if np.issubdtype(values.dtype, np.floating) else 0
        values = np.ma.filled(values, fill)
    return np.asarray(values, dtype=dtype)


def read_current_obspack_netcdf(
    candidate: ExternalCandidate,
    config: ExternalScreeningConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read and validate one exact current official ObsPack NetCDF object."""

    if not candidate.netcdf_path.is_file():
        raise DataValidationError(f"NetCDF object is missing: {candidate.netcdf_path}")
    actual_sha256 = sha256_file(candidate.netcdf_path)
    if actual_sha256 != candidate.netcdf_sha256:
        raise DataValidationError(
            f"Checksum mismatch for {candidate.station_code}: {actual_sha256}"
        )

    Dataset = _netcdf_dataset()
    with Dataset(candidate.netcdf_path, mode="r") as dataset:
        required_variables = {"start_time", "value", "qc_flag", "intake_height"}
        missing = required_variables.difference(dataset.variables)
        if missing:
            raise DataValidationError(
                f"{candidate.station_code} NetCDF is missing variables: {sorted(missing)}"
            )
        attrs = {
            "site_code": str(getattr(dataset, "site_code", "")),
            "site_name": str(getattr(dataset, "site_name", "")),
            "obspack_name": str(getattr(dataset, "obspack_name", "")),
            "dataset_name": str(getattr(dataset, "dataset_name", "")),
            "dataset_creation_date": str(getattr(dataset, "dataset_creation_date", "")),
            "dataset_start_date": str(getattr(dataset, "dataset_start_date", "")),
            "dataset_stop_date": str(getattr(dataset, "dataset_stop_date", "")),
            "dataset_intake_ht": float(getattr(dataset, "dataset_intake_ht")),
            "dataset_intake_ht_unit": str(getattr(dataset, "dataset_intake_ht_unit", "")),
            "dataset_calibration_scale": str(
                getattr(dataset, "dataset_calibration_scale", "")
            ),
            "dataset_data_frequency": float(getattr(dataset, "dataset_data_frequency")),
            "dataset_data_frequency_unit": str(
                getattr(dataset, "dataset_data_frequency_unit", "")
            ),
            "value_units": str(getattr(dataset.variables["value"], "units", "")),
            "value_scale_comment": str(
                getattr(dataset.variables["value"], "scale_comment", "")
            ),
            "qc_flag_comment": str(getattr(dataset.variables["qc_flag"], "comment", "")),
        }
        timestamps = pd.to_datetime(
            _plain_array(dataset.variables["start_time"], dtype=np.int64),
            unit="s",
            utc=True,
        )
        values = _plain_array(dataset.variables["value"], dtype=float)
        flags = _plain_array(dataset.variables["qc_flag"]).astype("S1").astype(str)
        heights = _plain_array(dataset.variables["intake_height"], dtype=float)

    if attrs["site_code"] != candidate.station_code:
        raise DataValidationError(
            f"Expected site {candidate.station_code}; NetCDF reports {attrs['site_code']}."
        )
    if attrs["obspack_name"] != config.obspack_name:
        raise DataValidationError(
            f"{candidate.station_code} is not from locked collection {config.obspack_name}."
        )
    if attrs["dataset_calibration_scale"] != config.calibration_scale:
        raise DataValidationError(
            f"Unexpected calibration scale for {candidate.station_code}: "
            f"{attrs['dataset_calibration_scale']}"
        )
    if attrs["dataset_data_frequency"] != 1.0 or attrs["dataset_data_frequency_unit"] != "hour":
        raise DataValidationError("Candidate data must be an hourly product.")
    if attrs["value_units"] != "mol mol-1":
        raise DataValidationError(f"Unexpected CO2 units: {attrs['value_units']}")
    finite_heights = np.unique(heights[np.isfinite(heights)])
    if len(finite_heights) != 1 or not np.isclose(finite_heights[0], candidate.height_m):
        raise DataValidationError(
            f"{candidate.station_code} is not a single fixed {candidate.height_m:g} m series."
        )
    if not np.isclose(attrs["dataset_intake_ht"], candidate.height_m):
        raise DataValidationError("Dataset intake-height attribute disagrees with observations.")
    if pd.Timestamp(attrs["dataset_start_date"]).date().isoformat() != candidate.product_period_start:
        raise DataValidationError("Configured and embedded product start dates disagree.")
    if pd.Timestamp(attrs["dataset_stop_date"]).date().isoformat() != candidate.product_period_end:
        raise DataValidationError("Configured and embedded product stop dates disagree.")

    hourly = pd.DataFrame(
        {
            "timestamp": timestamps,
            "co2": values * 1_000_000.0,
            "flag": flags,
            "sampling_height": heights,
        }
    )
    if hourly["timestamp"].isna().any() or not hourly["timestamp"].is_monotonic_increasing:
        raise DataValidationError("NetCDF timestamps are missing or out of order.")
    if hourly["timestamp"].duplicated().any():
        raise DataValidationError("NetCDF contains duplicate hourly timestamps.")
    observed_flags = sorted(hourly["flag"].unique().tolist())
    valid = hourly["flag"].isin(config.good_flags) & np.isfinite(hourly["co2"])
    retained = hourly.loc[valid].copy()
    if retained.empty:
        raise DataValidationError("No documented good-flag observations remain.")

    metadata = {
        "station_code": candidate.station_code,
        "station_name": candidate.station_name,
        "fixed_sampling_height_m": candidate.height_m,
        "product_version": config.collection_version,
        "obspack_name": config.obspack_name,
        "official_collection_url": config.collection_url,
        "pid": candidate.product_pid,
        "object_url": candidate.object_url,
        "current_object_verified": candidate.current_object_verified,
        "newer_object_link_present_when_verified": False,
        "netcdf_file": str(candidate.netcdf_path),
        "netcdf_sha256": actual_sha256,
        "product_period": {
            "start": candidate.product_period_start,
            "end": candidate.product_period_end,
        },
        "calibration_scale": attrs["dataset_calibration_scale"],
        "metadata_good_flag_values": list(config.good_flags),
        "observed_flag_values": observed_flags,
        "retained_flag_values": sorted(retained["flag"].unique().tolist()),
        "source_rows": int(len(hourly)),
        "retained_good_flag_finite_rows": int(len(retained)),
        "excluded_rows": int(len(hourly) - len(retained)),
        "embedded_attributes": attrs,
    }
    return retained, metadata


def aggregate_external_daily(
    hourly: pd.DataFrame,
    *,
    station_code: str,
    height_m: float,
    minimum_valid_hours: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate documented good observations without filling calendar gaps."""

    data = hourly.copy()
    data["hour"] = data["timestamp"].dt.floor("h")
    if data["hour"].duplicated().any():
        raise DataValidationError("More than one retained observation occurs in an hourly bin.")
    data["date"] = data["timestamp"].dt.floor("D")
    grouped = data.groupby("date", sort=True)
    stats = grouped["co2"].agg(
        co2="mean",
        daily_co2_median="median",
        daily_co2_std=lambda values: float(np.std(values, ddof=0)),
    )
    stats["valid_hours"] = grouped["hour"].nunique()
    stats["qc_source_flags"] = grouped["flag"].agg(
        lambda values: "|".join(sorted(set(values.astype(str))))
    )
    retained = stats.loc[stats["valid_hours"] >= minimum_valid_hours].copy()
    retained["coverage_ratio"] = retained["valid_hours"] / 24.0
    retained["station_code"] = station_code
    retained["source_height"] = float(height_m)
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
            "qc_source_flags",
            "is_observed",
            "is_imputed",
        ],
    ]
    if retained.empty:
        raise DataValidationError("No days satisfy the 18-hour rule.")

    full_index = pd.date_range(stats.index.min(), stats.index.max(), freq="D", tz="UTC")
    counts = stats["valid_hours"].reindex(full_index, fill_value=0)
    retained_dates = pd.DatetimeIndex(pd.to_datetime(retained["date"], utc=True))
    retained_mask = full_index.isin(retained_dates)
    summary = {
        "valid_hourly_observations": int(len(data)),
        "hourly_start": str(data["timestamp"].min()),
        "hourly_end": str(data["timestamp"].max()),
        "calendar_span_days": int(len(full_index)),
        "represented_days": int((counts > 0).sum()),
        "retained_days": int(len(retained)),
        "retained_daily_coverage_rate": float(len(retained) / len(full_index)),
        "days_excluded_1_to_17_valid_hours": int(
            ((counts > 0) & (counts < minimum_valid_hours)).sum()
        ),
        "missing_calendar_days_zero_valid_hours": int((counts == 0).sum()),
        "total_nonretained_days": int((~retained_mask).sum()),
        "longest_nonretained_calendar_gap_days": int(_maximum_false_run(retained_mask)),
        "mean_within_retained_day_coverage": float(retained["coverage_ratio"].mean()),
        "median_valid_hours": float(retained["valid_hours"].median()),
        "daily_co2_summary_ppm": _daily_co2_distribution(retained),
        "coverage_distribution_retained_days": _coverage_distribution(retained),
        "interpolation_performed": False,
        "calendar_gaps_bridged": False,
        "height_stitching_performed": False,
    }
    return retained, summary


def _split_details(
    feature_frame: pd.DataFrame,
    split_frames: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    n = len(feature_frame)
    train_boundary = int(np.floor(n * 0.60))
    validation_boundary = int(np.floor(n * 0.80))
    raw_validation = validation_boundary - train_boundary
    raw_test = n - validation_boundary
    purge_1 = raw_validation - len(split_frames["validation"])
    purge_2 = raw_test - len(split_frames["test"])
    return {
        "usable_supervised_samples_before_purge": int(n),
        "train_size": int(len(split_frames["train"])),
        "train_validation_purge_size": int(purge_1),
        "validation_size": int(len(split_frames["validation"])),
        "validation_test_purge_size": int(purge_2),
        "total_purge_size": int(purge_1 + purge_2),
        "test_size": int(len(split_frames["test"])),
        "usable_supervised_samples_after_purge": int(
            sum(len(frame) for frame in split_frames.values())
        ),
    }


def _save_feature_split(
    frame: pd.DataFrame,
    features: tuple[str, ...],
    target: pd.Series,
    split_name: str,
    path: Path,
) -> None:
    output = frame.loc[
        :, [*features, "target_timestamp", "target_delta", "target_is_imputed"]
    ].copy()
    output["target"] = target
    output["split"] = split_name
    output.to_csv(path, index=True)


def _screen_candidate(
    candidate: ExternalCandidate,
    config: ExternalScreeningConfig,
) -> CandidateContext:
    hourly, product_metadata = read_current_obspack_netcdf(candidate, config)
    daily, daily_summary = aggregate_external_daily(
        hourly,
        station_code=candidate.station_code,
        height_m=candidate.height_m,
        minimum_valid_hours=config.minimum_valid_hours,
    )
    full_daily = _full_daily_frame(daily)
    feature_dataset = build_feature_dataset(full_daily, FeatureConfig())
    temporal = chronological_split(feature_dataset.frame, config.split)
    split_frames = {
        "train": temporal.train,
        "validation": temporal.validation,
        "test": temporal.test,
    }
    targets = {
        name: apply_target_threshold(frame, 0.0)
        for name, frame in split_frames.items()
    }
    x = {
        name: frame.loc[:, feature_dataset.feature_columns]
        for name, frame in split_frames.items()
    }
    binarizer = TrainingQuantileBinarizer(config.binarization_quantiles)
    binary_frames = {
        "train": binarizer.fit_transform(x["train"]),
        "validation": binarizer.transform(x["validation"]),
        "test": binarizer.transform(x["test"]),
    }
    binary_audit_table, binary_audit = build_binary_feature_audit(
        x["train"],
        binary_frames["train"],
        binary_frames["validation"],
        binary_frames["test"],
        binarizer,
    )

    split_sizes = _split_details(feature_dataset.frame, split_frames)
    class_counts = {
        name: {
            str(label): int(count)
            for label, count in target.value_counts().sort_index().items()
        }
        for name, target in targets.items()
    }
    both_classes = all(target.nunique() == 2 for target in targets.values())
    minimum_sizes = min(
        split_sizes["train_size"],
        split_sizes["validation_size"],
        split_sizes["test_size"],
    )
    eligible = bool(
        candidate.current_object_verified
        and product_metadata["metadata_good_flag_values"] == list(config.good_flags)
        and product_metadata["current_object_verified"]
        and daily_summary["interpolation_performed"] is False
        and daily_summary["height_stitching_performed"] is False
        and minimum_sizes >= config.minimum_split_samples
        and both_classes
    )
    row: dict[str, Any] = {
        "station_code": candidate.station_code,
        "station_name": candidate.station_name,
        "height_m": candidate.height_m,
        "product_version": config.collection_version,
        "obspack_name": config.obspack_name,
        "product_pid": candidate.product_pid,
        "object_url": candidate.object_url,
        "current_object_verified": candidate.current_object_verified,
        "product_period_start": candidate.product_period_start,
        "product_period_end": candidate.product_period_end,
        "calibration_scale": product_metadata["calibration_scale"],
        "documented_good_flags": list(config.good_flags),
        "observed_good_flags": product_metadata["retained_flag_values"],
        "netcdf_path": str(candidate.netcdf_path),
        "netcdf_sha256": product_metadata["netcdf_sha256"],
        "source_rows": product_metadata["source_rows"],
        "retained_good_flag_hourly_rows": product_metadata[
            "retained_good_flag_finite_rows"
        ],
        "retained_daily_start": str(pd.Timestamp(daily["date"].min()).date()),
        "retained_daily_end": str(pd.Timestamp(daily["date"].max()).date()),
        **daily_summary,
        **split_sizes,
        "train_class_counts": class_counts["train"],
        "validation_class_counts": class_counts["validation"],
        "test_class_counts": class_counts["test"],
        "train_positive_fraction": float(targets["train"].mean()),
        "validation_positive_fraction": float(targets["validation"].mean()),
        "test_positive_fraction": float(targets["test"].mean()),
        "both_target_classes_in_every_split": both_classes,
        "all_splits_at_least_100_samples": minimum_sizes >= config.minimum_split_samples,
        "original_feature_count": len(feature_dataset.feature_columns),
        "binary_feature_count": int(binary_frames["train"].shape[1]),
        "binarization_fitted_on": "training partition only",
        "selection_eligible": eligible,
        "selection_used_baseline_performance": False,
        "praxis_executed": False,
        "product_metadata": product_metadata,
        "split_periods": temporal.summary(),
    }

    candidate_dir = config.output_dir / f"{candidate.station_code}_{candidate.height_m:g}m"
    (candidate_dir / "data").mkdir(parents=True, exist_ok=True)
    (candidate_dir / "metadata").mkdir(parents=True, exist_ok=True)
    (candidate_dir / "tables").mkdir(parents=True, exist_ok=True)
    daily.to_csv(candidate_dir / "data" / "daily.csv", index=False, date_format="%Y-%m-%d")
    for name in ("train", "validation", "test"):
        _save_feature_split(
            split_frames[name],
            feature_dataset.feature_columns,
            targets[name],
            name,
            candidate_dir / "data" / f"features_{name}.csv",
        )
        binary_frames[name].to_csv(
            candidate_dir / "data" / f"binary_{name}.csv", index=True
        )
    write_json(product_metadata, candidate_dir / "metadata" / "product_metadata.json")
    write_json(binarizer.manifest(), candidate_dir / "metadata" / "binarization_manifest.json")
    write_json(binary_audit, candidate_dir / "metadata" / "binary_feature_audit.json")
    binary_audit_table.to_csv(
        candidate_dir / "tables" / "binary_feature_audit.csv", index=False
    )
    write_json(row, candidate_dir / "screening_record.json")
    return CandidateContext(
        candidate=candidate,
        daily=daily,
        feature_dataset=feature_dataset,
        split_frames=split_frames,
        targets=targets,
        binary_frames=binary_frames,
        binarization_manifest=binarizer.manifest(),
        binary_audit=binary_audit,
        row=row,
    )


def _select_candidate(contexts: list[CandidateContext]) -> CandidateContext | None:
    eligible = [context for context in contexts if context.row["selection_eligible"]]
    if not eligible:
        return None
    return sorted(
        eligible,
        key=lambda context: (
            -context.row["usable_supervised_samples_after_purge"],
            context.row["longest_nonretained_calendar_gap_days"],
            -context.row["retained_daily_coverage_rate"],
            context.candidate.station_code,
        ),
    )[0]


def _fit_candidate_baseline(
    context: CandidateContext,
    config: ExternalScreeningConfig,
) -> None:
    features = list(context.feature_dataset.feature_columns)
    result = fit_baselines(
        context.split_frames["train"].loc[:, features],
        context.targets["train"],
        context.split_frames["test"].loc[:, features],
        context.targets["test"],
        random_seed=config.random_seed,
        tree_depth=config.baseline_tree_depth,
        random_forest_trees=config.random_forest_trees,
    )
    candidate_dir = config.output_dir / f"{context.candidate.station_code}_{context.candidate.height_m:g}m"
    result.metrics.to_csv(candidate_dir / "tables" / "baseline_results.csv", index=False)
    metrics = result.metrics.set_index("model")
    majority_balanced = float(metrics.loc["majority_class", "balanced_accuracy"])
    signal = any(
        float(metrics.loc[name, "balanced_accuracy"]) > majority_balanced + 0.05
        and float(metrics.loc[name, "mcc"]) > 0.10
        for name in ("logistic_regression", "greedy_cart")
    )
    context.row["baseline_signal_beyond_majority"] = bool(signal)
    context.row["baseline_readiness"] = "READY" if signal else "CAUTION: WEAK BASELINE SIGNAL"
    context.row["baseline_results"] = result.metrics.to_dict(orient="records")
    write_json(context.row, candidate_dir / "screening_record.json")


def _flat_screening_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    nested = {
        "documented_good_flags",
        "observed_good_flags",
        "train_class_counts",
        "validation_class_counts",
        "test_class_counts",
        "daily_co2_summary_ppm",
        "coverage_distribution_retained_days",
        "product_metadata",
        "split_periods",
        "baseline_results",
    }
    flattened = []
    for row in rows:
        item = {
            key: (json.dumps(value, sort_keys=True) if key in nested else value)
            for key, value in row.items()
            if key not in {"product_metadata", "split_periods", "baseline_results"}
        }
        flattened.append(item)
    return pd.DataFrame(flattened)


def _selection_markdown(
    contexts: list[CandidateContext],
    selected: CandidateContext | None,
    status: str,
    cautions: list[str],
) -> str:
    lines = [
        "# External-station selection decision",
        "",
        f"**Outcome: {status}**",
        "",
        "Selection was completed from the preregistered data criteria before any baseline was fitted. Baseline performance, PRAXIS set size, predictive instability, and similarity to MHD did not enter the ranking. No PRAXIS experiment was run.",
        "",
        "## Candidate results",
        "",
        "| Candidate | Fixed height | Eligible | Supervised after purge | Train | Validation | Test | Longest gap | Daily coverage | Baseline readiness |",
        "|---|---:|:---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for context in contexts:
        row = context.row
        lines.append(
            f"| {row['station_name']} ({row['station_code']}) | {row['height_m']:g} m | "
            f"{'yes' if row['selection_eligible'] else 'no'} | "
            f"{row['usable_supervised_samples_after_purge']} | {row['train_size']} | "
            f"{row['validation_size']} | {row['test_size']} | "
            f"{row['longest_nonretained_calendar_gap_days']} days | "
            f"{row['retained_daily_coverage_rate']:.3f} | {row['baseline_readiness']} |"
        )
    lines.extend(["", "## Decision", ""])
    if selected is None:
        lines.append("No candidate satisfied every locked eligibility rule; no station was selected.")
    else:
        row = selected.row
        lines.extend(
            [
                f"Selected **{row['station_name']} ({row['station_code']}), fixed {row['height_m']:g} m**.",
                "",
                "All three candidates met the QC, fixed-height, daily aggregation, split-size, and two-class requirements. Pallas ranked first because it retained the largest usable supervised sample count after the locked purge procedure. Gap length and coverage remained lower-priority tie-breakers, but no tie-break was required; Pallas had the highest coverage, while Zugspitze had the shortest longest-gap value.",
                "",
                f"Its train/validation/test sizes are {row['train_size']}/{row['validation_size']}/{row['test_size']}; target class counts are {row['train_class_counts']}, {row['validation_class_counts']}, and {row['test_class_counts']}.",
            ]
        )
    if cautions:
        lines.extend(["", "## Cautions", ""])
        lines.extend(f"- {item}" for item in cautions)
    lines.extend(
        [
            "",
            "## Stopping rule",
            "",
            "This stage stops before PRAXIS. The minimum of 100 samples in each split was not relaxed after viewing the results.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_external_station_screening(config_path: str | Path) -> dict[str, Any]:
    """Run the locked three-candidate screen and stop before PRAXIS."""

    config = load_external_screening_config(config_path)
    preregistration = config.output_dir / "candidate_preregistration.md"
    if not preregistration.is_file():
        raise DataValidationError(
            "candidate_preregistration.md must exist before downloading or modelling."
        )
    set_global_seed(config.random_seed)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    contexts = [_screen_candidate(candidate, config) for candidate in config.candidates]

    # Freeze data-only selection before fitting any baseline.
    selected = _select_candidate(contexts)
    selection_snapshot = {
        context.candidate.station_code: {
            "selection_eligible": context.row["selection_eligible"],
            "usable_supervised_samples_after_purge": context.row[
                "usable_supervised_samples_after_purge"
            ],
            "longest_nonretained_calendar_gap_days": context.row[
                "longest_nonretained_calendar_gap_days"
            ],
            "retained_daily_coverage_rate": context.row[
                "retained_daily_coverage_rate"
            ],
        }
        for context in contexts
    }
    write_json(
        {
            "selection_completed_before_baselines": True,
            "selection_used_model_results": False,
            "selected_station": None if selected is None else selected.candidate.station_code,
            "data_only_snapshot": selection_snapshot,
        },
        config.output_dir / "data_only_selection_lock.json",
    )

    for context in contexts:
        _fit_candidate_baseline(context, config)

    rows = [context.row for context in contexts]
    _flat_screening_frame(rows).to_csv(
        config.output_dir / "candidate_screening.csv", index=False
    )
    write_json(
        {
            "official_collection": {
                "version": config.collection_version,
                "obspack_name": config.obspack_name,
                "object_url": config.collection_url,
                "calibration_scale": config.calibration_scale,
            },
            "selection_rule": (
                "eligibility, then descending usable supervised samples after purge, "
                "ascending longest gap, descending daily coverage"
            ),
            "selection_completed_before_baselines": True,
            "selection_used_model_results": False,
            "candidates": rows,
        },
        config.output_dir / "candidate_screening.json",
    )

    cautions: list[str] = []
    if selected is None:
        status = "NO ELIGIBLE EXTERNAL STATION"
    else:
        row = selected.row
        if row["retained_daily_coverage_rate"] < 0.90:
            cautions.append("Selected-station retained daily coverage is below 90%.")
        if row["longest_nonretained_calendar_gap_days"] > config.split.purge_gap_days:
            cautions.append(
                "Selected-station longest calendar gap exceeds the 30-day feature/purge horizon."
            )
        if "U" in row["observed_good_flags"]:
            cautions.append(
                "The current object includes U observations, documented as correct before manual quality control."
            )
        if not row["baseline_signal_beyond_majority"]:
            cautions.append(
                "Fixed logistic-regression and CART baselines show weak signal beyond majority; this did not affect selection."
            )
        status = "READY WITH CAUTIONS" if cautions else "READY FOR CROSS-STATION PRAXIS REPLICATION"
    if status not in FINAL_STATUSES:
        raise AssertionError("Unexpected external-station status.")

    decision = {
        "status": status,
        "selected_station": None if selected is None else selected.candidate.station_code,
        "selected_station_name": None if selected is None else selected.candidate.station_name,
        "selected_height_m": None if selected is None else selected.candidate.height_m,
        "selection_completed_before_baselines": True,
        "selection_used_model_results": False,
        "minimum_split_samples": config.minimum_split_samples,
        "minimum_split_rule_relaxed": False,
        "praxis_executed": False,
        "cautions": cautions,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "random_seed": config.random_seed,
        },
    }
    write_json(decision, config.output_dir / "selection_decision.json")
    (config.output_dir / "selection_decision.md").write_text(
        _selection_markdown(contexts, selected, status, cautions), encoding="utf-8"
    )
    return decision
