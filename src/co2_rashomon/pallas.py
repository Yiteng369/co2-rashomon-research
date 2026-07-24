"""Preparation and pre-PRAXIS audit for the independent Pallas replication."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .binarization import TrainingQuantileBinarizer
from .errors import ConfigurationError, DataValidationError
from .external_station import (
    aggregate_external_daily,
    load_external_screening_config,
    read_current_obspack_netcdf,
)
from .praxis_controlled import sha256_file
from .utils import write_json


@dataclass(frozen=True)
class PallasPreparationConfig:
    external_screening_config: Path
    frozen_screening_daily: Path
    processed_daily_output: Path
    output_dir: Path
    station_code: str
    height_m: float
    minimum_valid_hours: int
    good_flags: tuple[str, ...]
    random_seed: int


def load_pallas_preparation_config(path: str | Path) -> PallasPreparationConfig:
    config_path = Path(path).expanduser().resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigurationError("Pallas preparation config must be a mapping.")
    base = config_path.parent

    def resolved(value: str) -> Path:
        candidate = Path(value).expanduser()
        return candidate if candidate.is_absolute() else (base / candidate).resolve()

    config = PallasPreparationConfig(
        external_screening_config=resolved(raw["external_screening_config"]),
        frozen_screening_daily=resolved(raw["frozen_screening_daily"]),
        processed_daily_output=resolved(raw["processed_daily_output"]),
        output_dir=resolved(raw.get("output_dir", "../outputs/pallas")),
        station_code=str(raw.get("station_code", "PAL")),
        height_m=float(raw.get("height_m", 12)),
        minimum_valid_hours=int(raw.get("minimum_valid_hours", 18)),
        good_flags=tuple(str(value) for value in raw.get("good_flags", ["R", "U", "O"])),
        random_seed=int(raw.get("random_seed", 42)),
    )
    if (
        config.station_code,
        config.height_m,
        config.minimum_valid_hours,
        config.good_flags,
        config.random_seed,
    ) != ("PAL", 12.0, 18, ("R", "U", "O"), 42):
        raise ConfigurationError("The locked Pallas primary preparation settings changed.")
    return config


def _flag_summary(frame: pd.DataFrame) -> dict[str, Any]:
    counts = frame["flag"].value_counts().reindex(["R", "U", "O"], fill_value=0)
    total = int(counts.sum())
    return {
        "total": total,
        "counts": {flag: int(counts.loc[flag]) for flag in ("R", "U", "O")},
        "proportions": {
            flag: (float(counts.loc[flag] / total) if total else 0.0)
            for flag in ("R", "U", "O")
        },
    }


def _assert_frozen_daily_match(current: pd.DataFrame, frozen_path: Path) -> None:
    if not frozen_path.is_file():
        raise DataValidationError(f"Frozen screening daily file is missing: {frozen_path}")
    frozen = pd.read_csv(frozen_path, parse_dates=["date"])
    common = [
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
    ]
    if current[common].shape != frozen[common].shape:
        raise DataValidationError("Pallas daily shape differs from the frozen screening result.")
    if current["date"].tolist() != frozen["date"].tolist():
        raise DataValidationError("Pallas retained dates differ from the frozen screening result.")
    exact_columns = [
        "station_code",
        "valid_hours",
        "source_height",
        "qc_source_flags",
        "is_observed",
        "is_imputed",
    ]
    for column in exact_columns:
        if not current[column].equals(frozen[column]):
            raise DataValidationError(f"Frozen Pallas daily column changed: {column}")
    for column in ("co2", "daily_co2_median", "daily_co2_std", "coverage_ratio"):
        if not np.allclose(current[column], frozen[column], rtol=0, atol=1e-12):
            raise DataValidationError(f"Frozen Pallas daily values changed: {column}")


def run_pallas_daily_preparation(config_path: str | Path) -> dict[str, Any]:
    """Reconstruct and freeze PAL 12 m daily data from the selected official object."""

    config = load_pallas_preparation_config(config_path)
    external = load_external_screening_config(config.external_screening_config)
    candidate = next(
        item
        for item in external.candidates
        if item.station_code == config.station_code and item.height_m == config.height_m
    )
    hourly, product = read_current_obspack_netcdf(candidate, external)
    if not set(hourly["flag"]).issubset(set(config.good_flags)):
        raise DataValidationError("A non-R/U/O observation entered the primary hourly series.")
    daily, summary = aggregate_external_daily(
        hourly,
        station_code=config.station_code,
        height_m=config.height_m,
        minimum_valid_hours=config.minimum_valid_hours,
    )

    hourly = hourly.copy()
    hourly["date"] = hourly["timestamp"].dt.floor("D").dt.tz_localize(None)
    daily_flags = (
        hourly.groupby(["date", "flag"], sort=True)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["R", "U", "O"], fill_value=0)
    )
    daily_flags.columns = ["daily_r_count", "daily_u_count", "daily_o_count"]
    daily_flags["daily_good_flag_count"] = daily_flags.sum(axis=1)
    daily_flags["daily_u_flag_proportion"] = (
        daily_flags["daily_u_count"] / daily_flags["daily_good_flag_count"]
    )
    daily = daily.merge(daily_flags.reset_index(), on="date", how="left", validate="one_to_one")
    if daily[["daily_r_count", "daily_u_count", "daily_o_count"]].isna().any().any():
        raise DataValidationError("Daily flag composition failed to align with retained days.")
    if not np.array_equal(
        daily["daily_good_flag_count"].to_numpy(dtype=int),
        daily["valid_hours"].to_numpy(dtype=int),
    ):
        raise DataValidationError("Daily flag totals and valid-hour counts disagree.")
    _assert_frozen_daily_match(daily, config.frozen_screening_daily)

    retained_dates = set(pd.to_datetime(daily["date"]))
    retained_hourly = hourly.loc[hourly["date"].isin(retained_dates)].copy()
    config.processed_daily_output.parent.mkdir(parents=True, exist_ok=True)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    daily.to_csv(config.processed_daily_output, index=False, date_format="%Y-%m-%d")

    valid_hours = daily["valid_hours"].astype(int)
    audit = {
        "status": "frozen_daily_ready",
        "station_code": config.station_code,
        "fixed_height_m": config.height_m,
        "source_pid": product["pid"],
        "source_object_url": product["object_url"],
        "product_version": product["product_version"],
        "obspack_name": product["obspack_name"],
        "source_netcdf_path": product["netcdf_file"],
        "source_netcdf_sha256": product["netcdf_sha256"],
        "calibration_scale": product["calibration_scale"],
        "official_good_flags": list(config.good_flags),
        "u_flag_interpretation": (
            "Officially usable; data correct before manual quality control."
        ),
        "source_date_range": {
            "start": product["product_period"]["start"],
            "end": product["product_period"]["end"],
        },
        "retained_date_range": {
            "start": str(pd.Timestamp(daily["date"].min()).date()),
            "end": str(pd.Timestamp(daily["date"].max()).date()),
        },
        "valid_hourly_count": int(len(hourly)),
        "retained_days": int(len(daily)),
        "retained_daily_coverage_rate": summary["retained_daily_coverage_rate"],
        "days_excluded_1_to_17_valid_hours": summary[
            "days_excluded_1_to_17_valid_hours"
        ],
        "missing_calendar_days_zero_valid_hours": summary[
            "missing_calendar_days_zero_valid_hours"
        ],
        "total_excluded_or_missing_days": summary["total_nonretained_days"],
        "longest_calendar_gap_days": summary[
            "longest_nonretained_calendar_gap_days"
        ],
        "all_accepted_hourly_flag_summary": _flag_summary(hourly),
        "retained_day_hourly_flag_summary": _flag_summary(retained_hourly),
        "retained_days_with_at_least_one_u": int((daily["daily_u_count"] > 0).sum()),
        "retained_day_u_prevalence": float((daily["daily_u_count"] > 0).mean()),
        "daily_co2_summary_ppm": summary["daily_co2_summary_ppm"],
        "valid_hours_distribution": {
            "minimum": int(valid_hours.min()),
            "p25": float(valid_hours.quantile(0.25)),
            "median": float(valid_hours.median()),
            "p75": float(valid_hours.quantile(0.75)),
            "maximum": int(valid_hours.max()),
            "mean": float(valid_hours.mean()),
            "counts": {
                str(key): int(value)
                for key, value in valid_hours.value_counts().sort_index().items()
            },
        },
        "daily_rule": {
            "minimum_valid_hours": config.minimum_valid_hours,
            "aggregation": "arithmetic mean",
            "population_standard_deviation": True,
            "interpolation": False,
            "missing_date_fill": False,
            "smoothing": False,
            "detrending": False,
            "height_stitching": False,
            "calendar_gap_bridging": False
        },
        "frozen_screening_daily_path": str(config.frozen_screening_daily),
        "frozen_screening_daily_sha256": sha256_file(config.frozen_screening_daily),
        "frozen_screening_result_exactly_reproduced": True,
        "processed_daily_path": str(config.processed_daily_output),
        "processed_daily_sha256": sha256_file(config.processed_daily_output),
    }
    write_json(audit, config.output_dir / "daily_preparation_audit.json")
    return audit


def _file_lock(paths: list[Path], base: Path) -> dict[str, str]:
    return {
        str(path.relative_to(base)): sha256_file(path)
        for path in paths
    }


def finalize_pallas_preflight(
    output_root: str | Path = "outputs/pallas",
    run_root: str | Path = "outputs/pallas/praxis_epsilon001",
) -> dict[str, Any]:
    """Apply the preregistered non-performance stopping gate before PRAXIS."""

    root = Path(output_root).resolve()
    run = Path(run_root).resolve()
    daily_audit = json.loads((root / "daily_preparation_audit.json").read_text())
    pipeline = json.loads((run / "pipeline_summary.json").read_text())
    split_summary = json.loads((run / "metadata" / "split_summary.json").read_text())
    binary_audit = json.loads((run / "binary_feature_audit.json").read_text())
    manifest = json.loads((run / "metadata" / "binarization_manifest.json").read_text())

    split_files = {
        name: pd.read_csv(
            run / "data" / f"features_{name}.csv",
            parse_dates=["timestamp", "target_timestamp"],
        )
        for name in ("train", "validation", "test")
    }
    hard_failures: list[str] = []
    for name, frame in split_files.items():
        if frame["target"].nunique() != 2:
            hard_failures.append(f"{name} contains one target class")
        if not (frame["target_timestamp"] - frame["timestamp"]).dt.days.eq(1).all():
            hard_failures.append(f"{name} date alignment or gap-breaking failed")
        if frame["target_is_imputed"].astype(bool).any():
            hard_failures.append(f"{name} contains an imputed target")
        if not np.array_equal(
            frame["target"].to_numpy(dtype=np.uint8),
            (frame["target_delta"] > 0).astype(np.uint8).to_numpy(),
        ):
            hard_failures.append(f"{name} target labels are misaligned")

    prepared = pd.read_csv(run / "data" / "prepared_daily.csv", parse_dates=["timestamp"])
    missing = prepared.loc[prepared["co2"].isna(), "timestamp"]
    feature_dates = set(
        pd.concat([frame["timestamp"] for frame in split_files.values()]).tolist()
    )
    for date in missing:
        if feature_dates.intersection(pd.date_range(date, date + pd.offsets.Day(29), freq="D")):
            hard_failures.append("calendar gaps are bridged by temporal features")
            break

    train = split_files["train"]
    feature_columns = train.columns[
        train.columns.get_loc("timestamp") + 1 : train.columns.get_loc("target_timestamp")
    ]
    reconstructed = TrainingQuantileBinarizer((0.2, 0.4, 0.6, 0.8)).fit(
        train.loc[:, feature_columns]
    ).manifest()
    # CSV round-tripping can change the final floating bit. Compare every manifest
    # field explicitly, while allowing only sub-picounit threshold differences.
    manifest_structure_matches = (
        reconstructed.get("quantiles") == manifest.get("quantiles")
        and reconstructed.get("method") == manifest.get("method")
        and reconstructed.get("removed") == manifest.get("removed")
        and reconstructed.get("n_input_features") == manifest.get("n_input_features")
        and reconstructed.get("n_output_features") == manifest.get("n_output_features")
        and len(reconstructed["features"]) == len(manifest["features"])
    )
    if not manifest_structure_matches:
        hard_failures.append("training-only binarisation manifest changed")
    else:
        for observed, expected in zip(
            reconstructed["features"], manifest["features"], strict=True
        ):
            observed_threshold = observed["threshold"]
            expected_threshold = expected["threshold"]
            thresholds_match = (
                observed_threshold is None
                and expected_threshold is None
            ) or (
                observed_threshold is not None
                and expected_threshold is not None
                and np.isclose(
                    observed_threshold,
                    expected_threshold,
                    rtol=0.0,
                    atol=1e-12,
                )
            )
            if (
                observed["output_feature"] != expected["output_feature"]
                or observed["source_feature"] != expected["source_feature"]
                or observed["kind"] != expected["kind"]
                or not thresholds_match
            ):
                hard_failures.append("training-only binarisation thresholds changed")
                break

    if not daily_audit["frozen_screening_result_exactly_reproduced"]:
        hard_failures.append("processed dataset differs from frozen screening")
    if not (root / "strict_qc_sensitivity_preregistration.md").is_file():
        hard_failures.append("strict-QC sensitivity was not preregistered")
    if (root / "strict_qc_sensitivity").exists():
        hard_failures.append("strict-QC sensitivity ran before primary freezing")

    shutil.copy2(run / "baseline_results.csv", root / "baseline_results.csv")
    shutil.copy2(run / "binary_feature_audit.csv", root / "binary_feature_audit.csv")
    shutil.copy2(run / "binary_feature_audit.json", root / "binary_feature_audit.json")
    baseline = pd.read_csv(root / "baseline_results.csv")
    input_files = [
        Path(daily_audit["processed_daily_path"]),
        run / "data" / "prepared_daily.csv",
        *(run / "data" / f"features_{name}.csv" for name in ("train", "validation", "test")),
        *(run / "data" / f"binary_{name}.csv" for name in ("train", "validation", "test")),
        run / "metadata" / "binarization_manifest.json",
    ]
    lock = {
        "status": "locked" if not hard_failures else "failed",
        "created_before_pallas_praxis": True,
        "sha256_by_path": _file_lock(input_files, Path(__file__).resolve().parents[2]),
    }
    write_json(lock, root / "preflight_input_lock.json")

    data_audit = {
        "status": "READY FOR PALLAS PRAXIS" if not hard_failures else "STOPPED",
        "hard_failures": hard_failures,
        "baseline_performance_used_as_gate": False,
        "daily_preparation": daily_audit,
        "usable_supervised_samples": int(sum(
            split_summary[name]["n_samples"] for name in ("train", "validation", "test")
        ) + split_summary["purge"]["between_train_and_validation"]
          + split_summary["purge"]["between_validation_and_test"]),
        "split_summary": split_summary,
        "original_feature_count": int(binary_audit["original_feature_count"]),
        "binary_feature_count": int(
            binary_audit["generated_binary_feature_count_after_documented_removal"]
        ),
        "constant_columns_removed": binary_audit[
            "documented_training_only_removal"
        ]["constant_candidate_count"],
        "duplicate_columns_removed": binary_audit[
            "documented_training_only_removal"
        ]["exact_duplicate_candidate_count"],
        "binary_prevalence_distribution": binary_audit["feature_prevalence_summary"],
        "baseline_results": baseline.to_dict(orient="records"),
        "pipeline_readiness_diagnostic_not_used_as_gate": pipeline[
            "readiness_assessment"
        ],
        "strict_qc_sensitivity_executed": False,
        "preflight_input_lock": lock,
    }
    write_json(data_audit, root / "data_audit.json")
    if hard_failures:
        raise DataValidationError(f"Pallas preflight stopped for: {hard_failures}")
    return data_audit
