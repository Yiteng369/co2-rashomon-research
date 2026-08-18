#!/usr/bin/env python3
"""Describe frozen Rule-A stable and unstable test dates without model fitting.

The protocol for this analysis was frozen before group comparisons.  This
runner verifies that protocol and every declared input, reconstructs the
observed next-day CO2 change from frozen daily measurements, applies the
predeclared strict ``U > 0.50`` rule, and produces only additive outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import robustness_revision_metrics as metrics  # noqa: E402
from co2_rashomon.errors import DataValidationError  # noqa: E402
from co2_rashomon.stable_unstable_properties import (  # noqa: E402
    SEASON_ORDER,
    classify_unstable,
    meteorological_season,
    moving_block_mean_difference,
    rank_biserial_correlation,
    standardized_mean_difference,
    summarize_two_groups,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "results" / "stable_unstable_properties"
PROTOCOL_PATH = OUTPUT_ROOT / "stable_unstable_protocol.yaml"
PROTOCOL_SIDECAR_PATH = OUTPUT_ROOT / "stable_unstable_protocol.sha256"
CODE_FREEZE_PATH = OUTPUT_ROOT / "stable_unstable_analysis_code_freeze.json"
CODE_FREEZE_SIDECAR_PATH = OUTPUT_ROOT / "stable_unstable_analysis_code_freeze.sha256"
EXPECTED_PROTOCOL_SHA256 = (
    "289d009b2f6111abc05d0b66798d8d897a8cedc32dbc59c69372ca7564d7a907"
)
EPSILON = 0.03
BLOCK_DAYS = 30
BOOTSTRAP_REPLICATES = 2_000
RANDOM_SEED = 42


DATE_DETAIL_COLUMNS = (
    "dataset",
    "date",
    "U",
    "stable_status",
    "majority_prediction",
    "true_direction",
    "majority_correct",
    "delta_CO2",
    "absolute_delta_CO2",
    "month",
    "season",
    "co2_change_1",
    "co2_std_7",
    "co2_range_7",
    "co2_slope_7",
    "co2_lag_0",
    "valid_hours_t",
)

CALENDAR_COLUMNS = (
    "dataset",
    "month",
    "total_available_test_dates",
    "stable_count",
    "unstable_count",
    "unstable_fraction",
)

SEASON_COLUMNS = (
    "dataset",
    "season",
    "total_available_test_dates",
    "stable_count",
    "unstable_count",
    "unstable_fraction",
)

PROPERTY_COLUMNS = (
    "dataset",
    "property",
    "property_label",
    "property_role",
    "unit",
    "stable_count",
    "unstable_count",
    "stable_mean",
    "unstable_mean",
    "stable_median",
    "unstable_median",
    "observed_mean_difference",
    "stable_q25",
    "stable_q75",
    "unstable_q25",
    "unstable_q75",
    "standardized_mean_difference",
    "rank_biserial_correlation",
    "lowest_quartile_threshold",
    "stable_lowest_quartile_proportion",
    "unstable_lowest_quartile_proportion",
)

BOOTSTRAP_COLUMNS = (
    "dataset",
    "property",
    "property_label",
    "property_role",
    "unit",
    "observed_mean_difference",
    "bootstrap_mean_difference",
    "confidence_interval_2_5",
    "confidence_interval_97_5",
    "valid_replicate_count",
    "invalid_replicate_count",
    "requested_replicate_count",
    "block_days",
    "seed",
    "date_sha256",
    "sampled_indices_sha256",
    "invalid_replicate_policy",
)

FOUR_CATEGORY_COLUMNS = (
    "dataset",
    "category",
    "date_count",
    "median_absolute_delta_CO2",
    "DJF_count",
    "DJF_fraction",
    "MAM_count",
    "MAM_fraction",
    "JJA_count",
    "JJA_fraction",
    "SON_count",
    "SON_fraction",
    "unit",
)

OUTPUT_NAMES = (
    "stable_unstable_date_details.csv",
    "monthly_instability_summary.csv",
    "seasonal_instability_summary.csv",
    "stable_unstable_property_summary.csv",
    "stable_unstable_block_bootstrap.csv",
    "four_category_summary.csv",
    "stable_unstable_properties_report.md",
    "seasonal_instability_preview.pdf",
    "absolute_change_preview.pdf",
    "stable_unstable_table_preview.tex",
)

PROTECTED_ROOTS = (
    ROOT / "results" / "robustness_revision",
    ROOT / "results" / "robustness_revision_pal",
    ROOT / "results" / "classical_multiplicity",
    ROOT / "results" / "weighting_rule_comparison",
    ROOT / "outputs" / "pilot",
    ROOT / "outputs" / "mhd_24m" / "praxis_epsilon001",
    ROOT / "outputs" / "pallas" / "praxis_epsilon003",
)

EXACT_GENERATING_METADATA = {
    "outputs/pilot/metadata/resolved_config.yaml": (
        "8a497c5774bc913ae7cf818be1f765226093983072a599725573bf4e3270b37f"
    ),
    "outputs/pilot/metadata/split_summary.json": (
        "e5a6ce6508ce9330cbeb28d86fbf528058027c04b5b598b9864e60c9e3e0c274"
    ),
    "outputs/mhd_24m/praxis_epsilon001/metadata/resolved_config.yaml": (
        "fe973afd175edd6cefc4ae546b208b1f7e3c9ab520c6b564dc6d5eaa6facca65"
    ),
    "outputs/mhd_24m/praxis_epsilon001/metadata/split_summary.json": (
        "3347230da0ad55b2384b59aac6646ccd8e4a1540877241cf35a015e226c39eb3"
    ),
    "outputs/pallas/praxis_epsilon003/metadata/resolved_config.yaml": (
        "834ced29c5ffef8e401ae4d438b2075107253448ca0d6ef31a0042b3522be5fc"
    ),
    "outputs/pallas/praxis_epsilon003/metadata/split_summary.json": (
        "6d7c992fa61a9d92720e28fe477ba4f506133d5580d40eca0fa6fba6488aee59"
    ),
}


@dataclass(frozen=True, slots=True)
class VariableSpec:
    column: str
    label: str
    role: str
    unit: str


VARIABLES = (
    VariableSpec("co2_change_1", "Most recent CO2 change", "recent_change", "ppm"),
    VariableSpec(
        "co2_std_7", "7-day CO2 standard deviation", "recent_variability", "ppm"
    ),
    VariableSpec("co2_range_7", "7-day CO2 range", "recent_range", "ppm"),
    VariableSpec("co2_slope_7", "7-day CO2 slope", "recent_slope", "ppm/day"),
    VariableSpec("co2_lag_0", "Current CO2 level", "recent_level", "ppm"),
    VariableSpec(
        "valid_hours_t", "Valid hourly observation count", "data_availability", "hours"
    ),
)

OUTCOMES = (
    VariableSpec("delta_CO2", "Observed next-day CO2 change", "observed_outcome", "ppm"),
    VariableSpec(
        "absolute_delta_CO2",
        "Absolute observed next-day CO2 change",
        "observed_outcome_magnitude",
        "ppm",
    ),
)


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    series: str
    dataset: str
    expected_dates: int
    expected_voting_units: int
    feature_path: Path
    prepared_daily_path: Path
    weighting_dates_path: Path
    weighting_summary_path: Path
    p_column: str
    u_column: str


MHD_RESULTS = ROOT / "results" / "robustness_revision"
PAL_RESULTS = ROOT / "results" / "robustness_revision_pal"
DATASETS = (
    DatasetSpec(
        series="mhd_15m",
        dataset="MHD 15 m",
        expected_dates=352,
        expected_voting_units=920,
        feature_path=ROOT / "outputs" / "pilot" / "data" / "features_test.csv",
        prepared_daily_path=ROOT / "outputs" / "pilot" / "data" / "prepared_daily.csv",
        weighting_dates_path=MHD_RESULTS / "weighting_sensitivity_date_metrics.csv",
        weighting_summary_path=MHD_RESULTS / "weighting_sensitivity_summary.csv",
        p_column="p_increase",
        u_column="u",
    ),
    DatasetSpec(
        series="mhd_24m",
        dataset="MHD 24 m",
        expected_dates=533,
        expected_voting_units=840,
        feature_path=ROOT
        / "outputs"
        / "mhd_24m"
        / "praxis_epsilon001"
        / "data"
        / "features_test.csv",
        prepared_daily_path=ROOT
        / "outputs"
        / "mhd_24m"
        / "praxis_epsilon001"
        / "data"
        / "prepared_daily.csv",
        weighting_dates_path=MHD_RESULTS / "weighting_sensitivity_date_metrics.csv",
        weighting_summary_path=MHD_RESULTS / "weighting_sensitivity_summary.csv",
        p_column="p_increase",
        u_column="u",
    ),
    DatasetSpec(
        series="pal_12m",
        dataset="PAL 12 m",
        expected_dates=1_016,
        expected_voting_units=2_171,
        feature_path=ROOT
        / "outputs"
        / "pallas"
        / "praxis_epsilon003"
        / "data"
        / "features_test.csv",
        prepared_daily_path=ROOT
        / "outputs"
        / "pallas"
        / "praxis_epsilon003"
        / "data"
        / "prepared_daily.csv",
        weighting_dates_path=PAL_RESULTS / "weighting_sensitivity_date_metrics_pal.csv",
        weighting_summary_path=PAL_RESULTS / "weighting_sensitivity_summary_pal.csv",
        p_column="positive_vote_fraction",
        u_column="instability_u",
    ),
)


@dataclass(frozen=True, slots=True, eq=False)
class BuiltOutputs:
    details: pd.DataFrame
    monthly: pd.DataFrame
    seasonal: pd.DataFrame
    properties: pd.DataFrame
    bootstrap: pd.DataFrame
    four_category: pd.DataFrame
    report: str
    seasonal_pdf: bytes
    absolute_change_pdf: bytes
    tex: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _verify_hash(path: Path, expected: str, context: str) -> None:
    if not path.is_file():
        raise DataValidationError(f"{context} is absent: {_relative(path)}")
    observed = sha256_file(path)
    if observed != expected:
        raise DataValidationError(
            f"{context} hash changed for {_relative(path)}: {observed} != {expected}."
        )


def _verify_optional_sidecar(path: Path) -> None:
    sidecar = path.with_suffix(".sha256")
    if not sidecar.is_file():
        return
    fields = sidecar.read_text(encoding="utf-8").strip().split()
    if len(fields) < 2 or fields[0] != sha256_file(path):
        raise DataValidationError(f"Hash sidecar is invalid for {_relative(path)}.")


def _verify_evaluation_manifest(path: Path) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise DataValidationError(f"Evaluation manifest has no artifacts: {_relative(path)}")
    for row in artifacts:
        artifact_path = ROOT / str(row["path"])
        _verify_hash(artifact_path, str(row["sha256"]), "Evaluation artifact")


def verify_protocol() -> Mapping[str, Any]:
    """Fail closed unless the pre-comparison protocol and sources are unchanged."""

    _verify_hash(PROTOCOL_PATH, EXPECTED_PROTOCOL_SHA256, "Frozen protocol")
    sidecar_fields = PROTOCOL_SIDECAR_PATH.read_text(encoding="utf-8").strip().split()
    if (
        len(sidecar_fields) != 2
        or sidecar_fields[0] != EXPECTED_PROTOCOL_SHA256
        or sidecar_fields[1] != PROTOCOL_PATH.name
    ):
        raise DataValidationError("The frozen protocol sidecar is invalid.")
    protocol = yaml.safe_load(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol.get("status") != "frozen_before_group_comparisons":
        raise DataValidationError("Protocol does not record the required pre-comparison freeze.")
    primary = protocol.get("primary_multiplicity_rule", {})
    if (
        float(primary.get("epsilon", -1)) != EPSILON
        or primary.get("unstable") != "U_strictly_greater_than_0.5"
        or primary.get("stable") != "U_less_than_or_equal_to_0.5"
    ):
        raise DataValidationError("Protocol primary-rule definitions changed.")
    bootstrap = protocol.get("moving_block_bootstrap", {})
    if (
        int(bootstrap.get("block_length_calendar_days", -1)) != BLOCK_DAYS
        or int(bootstrap.get("requested_replicates", -1)) != BOOTSTRAP_REPLICATES
        or int(bootstrap.get("random_seed", -1)) != RANDOM_SEED
    ):
        raise DataValidationError("Protocol bootstrap settings changed.")
    protocol_columns = tuple(
        item["column"] for item in protocol["prediction_time_variables"]["variables"]
    )
    if protocol_columns != tuple(item.column for item in VARIABLES):
        raise DataValidationError("Protocol prediction-time variable order changed.")
    for section in ("input_artifacts", "preservation_cross_checks"):
        for row in protocol.get(section, ()):
            path = ROOT / str(row["path"])
            _verify_hash(path, str(row["sha256"]), f"Protocol {section} artifact")
            _verify_optional_sidecar(path)
            if path.name in (
                "evaluation_result_manifest.json",
                "evaluation_result_manifest_pal.json",
            ):
                _verify_evaluation_manifest(path)
    for relative_path, expected in EXACT_GENERATING_METADATA.items():
        _verify_hash(ROOT / relative_path, expected, "Exact generating metadata")
    return protocol


def verify_code_freeze() -> Mapping[str, Any]:
    """Verify the code snapshot created before canonical analysis execution."""

    if not CODE_FREEZE_PATH.is_file() or not CODE_FREEZE_SIDECAR_PATH.is_file():
        raise DataValidationError("The pre-analysis code freeze is absent.")
    observed_manifest_sha = sha256_file(CODE_FREEZE_PATH)
    fields = CODE_FREEZE_SIDECAR_PATH.read_text(encoding="utf-8").strip().split()
    if len(fields) != 2 or fields != [observed_manifest_sha, CODE_FREEZE_PATH.name]:
        raise DataValidationError("The pre-analysis code-freeze sidecar is invalid.")
    manifest = json.loads(CODE_FREEZE_PATH.read_text(encoding="utf-8"))
    if manifest.get("status") != "frozen_before_canonical_output_creation":
        raise DataValidationError("The code freeze has an invalid status.")
    if manifest.get("protocol_sha256") != EXPECTED_PROTOCOL_SHA256:
        raise DataValidationError("The code freeze refers to another protocol.")
    for row in manifest.get("analysis_code", ()):
        _verify_hash(ROOT / str(row["path"]), str(row["sha256"]), "Frozen analysis code")
    for relative_path, expected in manifest.get("exact_generating_metadata", {}).items():
        _verify_hash(ROOT / relative_path, str(expected), "Frozen generating metadata")
    return manifest


def snapshot_protected_hashes() -> Mapping[str, str]:
    """Hash every pre-existing file in the protected frozen roots."""

    paths: set[Path] = {
        PROTOCOL_PATH,
        PROTOCOL_SIDECAR_PATH,
        CODE_FREEZE_PATH,
        CODE_FREEZE_SIDECAR_PATH,
    }
    for root in PROTECTED_ROOTS:
        if not root.is_dir():
            raise DataValidationError(f"Protected root is absent: {_relative(root)}")
        paths.update(path for path in root.rglob("*") if path.is_file())
    return {_relative(path): sha256_file(path) for path in sorted(paths)}


def _boolean(values: pd.Series, name: str) -> np.ndarray:
    normalized = values.map(
        {True: True, False: False, 1: True, 0: False, "True": True, "False": False}
    )
    if normalized.isna().any():
        raise DataValidationError(f"{name} contains a value outside the boolean domain.")
    return normalized.to_numpy(dtype=bool)


def _finite(values: Any, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.ndim != 1 or not len(result) or not np.isfinite(result).all():
        raise DataValidationError(f"{name} must be a non-empty finite vector.")
    return result


def _assert_close(observed: Any, expected: Any, name: str, atol: float = 1e-12) -> None:
    if not np.allclose(
        np.asarray(observed, dtype=float),
        np.asarray(expected, dtype=float),
        rtol=0.0,
        atol=atol,
    ):
        raise DataValidationError(f"{name} differs from its frozen source.")


def _load_primary_weighting(spec: DatasetSpec) -> pd.DataFrame:
    summary = pd.read_csv(spec.weighting_summary_path)
    primary_summary = summary.loc[
        summary["series"].eq(spec.series) & summary["scheme"].eq("A")
    ]
    if len(primary_summary) != 1:
        raise DataValidationError(f"{spec.dataset} lacks exactly one Rule-A summary row.")
    row = primary_summary.iloc[0]
    if int(row["voting_unit_count"]) != spec.expected_voting_units:
        raise DataValidationError(f"{spec.dataset} Rule-A voting-unit count changed.")

    source = pd.read_csv(spec.weighting_dates_path)
    source = source.loc[
        source["series"].eq(spec.series) & source["scheme"].eq("A")
    ].copy()
    if len(source) != spec.expected_dates:
        raise DataValidationError(f"{spec.dataset} Rule-A date count changed.")
    result = pd.DataFrame(
        {
            "date": pd.to_datetime(source["date"], errors="raise"),
            "p_increase": _finite(source[spec.p_column], "p_increase"),
            "U": _finite(source[spec.u_column], "U"),
            "majority_prediction": source["majority_prediction"].to_numpy(dtype=np.int8),
            "true_label": source["true_label"].to_numpy(dtype=np.int8),
            "frozen_unstable": _boolean(
                source["unstable_u_gt_0_50"], "unstable_u_gt_0_50"
            ),
        }
    )
    if result["date"].duplicated().any() or not result["date"].is_monotonic_increasing:
        raise DataValidationError(f"{spec.dataset} Rule-A dates are not unique and ordered.")
    p = result["p_increase"].to_numpy(dtype=float)
    u = result["U"].to_numpy(dtype=float)
    _assert_close(u, 4.0 * p * (1.0 - p), "Frozen Rule-A U", atol=5e-15)
    if not np.array_equal(result["majority_prediction"], (p >= 0.5).astype(np.int8)):
        raise DataValidationError("Frozen majority predictions violate the inclusive tie rule.")
    if not np.array_equal(result["frozen_unstable"], classify_unstable(u)):
        raise DataValidationError("Frozen instability labels violate the strict threshold.")
    return result


def _load_dataset(spec: DatasetSpec) -> pd.DataFrame:
    needed = [
        "timestamp",
        "target_timestamp",
        "target_delta",
        "target_is_imputed",
        "target",
        "split",
        "is_imputed_t",
        *(item.column for item in VARIABLES),
    ]
    features = pd.read_csv(spec.feature_path, usecols=needed)
    if len(features) != spec.expected_dates:
        raise DataValidationError(f"{spec.dataset} frozen feature count changed.")
    dates = pd.DatetimeIndex(pd.to_datetime(features["timestamp"], errors="raise"))
    target_dates = pd.DatetimeIndex(
        pd.to_datetime(features["target_timestamp"], errors="raise")
    )
    if dates.has_duplicates or not dates.is_monotonic_increasing:
        raise DataValidationError(f"{spec.dataset} feature dates are not unique and ordered.")
    if not target_dates.equals(dates + pd.Timedelta(days=1)):
        raise DataValidationError("Every target timestamp must be t + one calendar day.")
    if not features["split"].eq("test").all():
        raise DataValidationError("Frozen feature table contains a non-test row.")
    if _boolean(features["is_imputed_t"], "is_imputed_t").any() or _boolean(
        features["target_is_imputed"], "target_is_imputed"
    ).any():
        raise DataValidationError("Analyzed feature or target dates may not be imputed.")
    for variable in VARIABLES:
        _finite(features[variable.column], variable.column)
    valid_hours = features["valid_hours_t"].to_numpy(dtype=float)
    if np.any(valid_hours != np.floor(valid_hours)) or np.any(
        (valid_hours < 0) | (valid_hours > 24)
    ):
        raise DataValidationError("valid_hours_t must be an integral count from 0 to 24.")

    primary = _load_primary_weighting(spec)
    if not pd.DatetimeIndex(primary["date"]).equals(dates):
        raise DataValidationError("Feature and Rule-A test dates are not identically ordered.")
    labels = features["target"].to_numpy(dtype=np.int8)
    frozen_delta = _finite(features["target_delta"], "target_delta")
    if not np.array_equal(labels, (frozen_delta > 0.0).astype(np.int8)):
        raise DataValidationError("Frozen target is not 1[target_delta > 0].")
    if not np.array_equal(labels, primary["true_label"].to_numpy(dtype=np.int8)):
        raise DataValidationError("Feature labels differ from frozen Rule-A labels.")

    daily = pd.read_csv(
        spec.prepared_daily_path, usecols=["timestamp", "co2", "valid_hours"]
    )
    daily["timestamp"] = pd.to_datetime(daily["timestamp"], errors="raise")
    if daily["timestamp"].duplicated().any() or not daily["timestamp"].is_monotonic_increasing:
        raise DataValidationError("Prepared daily measurements are not unique and ordered.")
    indexed_co2 = daily.set_index("timestamp")["co2"]
    c_t = indexed_co2.reindex(dates).to_numpy(dtype=float)
    c_t_plus_one = indexed_co2.reindex(target_dates).to_numpy(dtype=float)
    if not np.isfinite(c_t).all() or not np.isfinite(c_t_plus_one).all():
        raise DataValidationError("A measured CO2 value is missing at t or t+1.")
    _assert_close(c_t, features["co2_lag_0"], "Measured c_t versus co2_lag_0")
    reconstructed_delta = c_t_plus_one - c_t
    _assert_close(reconstructed_delta, frozen_delta, "Measured next-day CO2 change")
    if not np.array_equal(labels, (reconstructed_delta > 0.0).astype(np.int8)):
        raise DataValidationError("Reconstructed measured changes differ in label sign.")
    # The requested descriptor is the measured subtraction itself.  The frozen
    # feature-table copy is an alignment invariant, not the numeric source used
    # in the output (the two differ only at CSV round-trip precision).
    delta = reconstructed_delta

    # Independently rebuild every selected predictor from the complete frozen
    # daily history.  Each formula ends at t, so this both checks numeric
    # provenance and makes the no-future-information boundary executable.
    indexed_daily = daily.set_index("timestamp")
    co2 = indexed_daily["co2"]
    rolling = co2.rolling(7, min_periods=7)
    x = np.arange(7, dtype=float)
    slope_weights = x - x.mean()
    slope_denominator = float(np.dot(slope_weights, slope_weights))
    rebuilt = {
        "co2_lag_0": co2,
        "co2_change_1": co2 - co2.shift(1),
        "co2_std_7": rolling.std(ddof=0),
        "co2_range_7": rolling.max() - rolling.min(),
        "co2_slope_7": co2.rolling(7, min_periods=7).apply(
            lambda values: float(np.dot(values, slope_weights) / slope_denominator),
            raw=True,
        ),
        "valid_hours_t": indexed_daily["valid_hours"].astype(float),
    }
    for column, series in rebuilt.items():
        expected = series.reindex(dates).to_numpy(dtype=float)
        if not np.isfinite(expected).all():
            raise DataValidationError(f"Reconstructed {column} is missing on a test date.")
        _assert_close(expected, features[column], f"Reconstructed prediction-time {column}")

    u = primary["U"].to_numpy(dtype=float)
    unstable = classify_unstable(u)
    majority = primary["majority_prediction"].to_numpy(dtype=np.int8)
    result = pd.DataFrame(
        {
            "dataset": spec.dataset,
            "date": dates.strftime("%Y-%m-%d"),
            "U": u,
            "stable_status": np.where(unstable, "unstable", "stable"),
            "majority_prediction": majority,
            "true_direction": labels,
            "majority_correct": majority == labels,
            "delta_CO2": delta,
            "absolute_delta_CO2": np.abs(delta),
            "month": dates.month.astype(np.int8),
            "season": [meteorological_season(month) for month in dates.month],
        }
    )
    for variable in VARIABLES:
        result[variable.column] = features[variable.column].to_numpy(dtype=float)
    result = result.loc[:, DATE_DETAIL_COLUMNS]
    if len(result) != spec.expected_dates:
        raise AssertionError("Date-detail row count changed during construction.")
    return result


def build_calendar_summaries(
    details: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    monthly_rows: list[Mapping[str, Any]] = []
    seasonal_rows: list[Mapping[str, Any]] = []
    for spec in DATASETS:
        data = details.loc[details["dataset"].eq(spec.dataset)]
        for month in range(1, 13):
            group = data.loc[data["month"].eq(month)]
            unstable = int(group["stable_status"].eq("unstable").sum())
            total = len(group)
            monthly_rows.append(
                {
                    "dataset": spec.dataset,
                    "month": month,
                    "total_available_test_dates": total,
                    "stable_count": total - unstable,
                    "unstable_count": unstable,
                    "unstable_fraction": unstable / total if total else np.nan,
                }
            )
        for season in SEASON_ORDER:
            group = data.loc[data["season"].eq(season)]
            unstable = int(group["stable_status"].eq("unstable").sum())
            total = len(group)
            seasonal_rows.append(
                {
                    "dataset": spec.dataset,
                    "season": season,
                    "total_available_test_dates": total,
                    "stable_count": total - unstable,
                    "unstable_count": unstable,
                    "unstable_fraction": unstable / total if total else np.nan,
                }
            )
    monthly = pd.DataFrame(monthly_rows, columns=CALENDAR_COLUMNS)
    seasonal = pd.DataFrame(seasonal_rows, columns=SEASON_COLUMNS)
    return monthly, seasonal


def build_property_summary(details: pd.DataFrame) -> pd.DataFrame:
    rows: list[Mapping[str, Any]] = []
    for dataset_spec in DATASETS:
        data = details.loc[details["dataset"].eq(dataset_spec.dataset)]
        membership = data["stable_status"].eq("unstable").to_numpy(dtype=bool)
        for variable in (*OUTCOMES, *VARIABLES):
            values = data[variable.column].to_numpy(dtype=float)
            summary = summarize_two_groups(values, membership)
            stable_values = values[~membership]
            unstable_values = values[membership]
            row: dict[str, Any] = {
                "dataset": dataset_spec.dataset,
                "property": variable.column,
                "property_label": variable.label,
                "property_role": variable.role,
                "unit": variable.unit,
                "stable_count": summary.stable_count,
                "unstable_count": summary.unstable_count,
                "stable_mean": summary.stable_mean,
                "unstable_mean": summary.unstable_mean,
                "stable_median": summary.stable_median,
                "unstable_median": summary.unstable_median,
                "observed_mean_difference": summary.observed_mean_difference,
                "stable_q25": np.nan,
                "stable_q75": np.nan,
                "unstable_q25": np.nan,
                "unstable_q75": np.nan,
                "standardized_mean_difference": np.nan,
                "rank_biserial_correlation": np.nan,
                "lowest_quartile_threshold": np.nan,
                "stable_lowest_quartile_proportion": np.nan,
                "unstable_lowest_quartile_proportion": np.nan,
            }
            if variable.column == "absolute_delta_CO2":
                row.update(
                    {
                        "stable_q25": float(np.quantile(stable_values, 0.25, method="linear")),
                        "stable_q75": float(np.quantile(stable_values, 0.75, method="linear")),
                        "unstable_q25": float(
                            np.quantile(unstable_values, 0.25, method="linear")
                        ),
                        "unstable_q75": float(
                            np.quantile(unstable_values, 0.75, method="linear")
                        ),
                    }
                )
                threshold = float(np.quantile(values, 0.25, method="linear"))
                row.update(
                    {
                        "lowest_quartile_threshold": threshold,
                        "stable_lowest_quartile_proportion": float(
                            np.mean(stable_values <= threshold)
                        ),
                        "unstable_lowest_quartile_proportion": float(
                            np.mean(unstable_values <= threshold)
                        ),
                    }
                )
            if variable in VARIABLES:
                row.update(
                    {
                        "standardized_mean_difference": standardized_mean_difference(
                            stable_values, unstable_values
                        ),
                        "rank_biserial_correlation": rank_biserial_correlation(
                            stable_values, unstable_values
                        ),
                    }
                )
            rows.append(row)
    return pd.DataFrame(rows, columns=PROPERTY_COLUMNS)


def build_bootstrap(details: pd.DataFrame) -> pd.DataFrame:
    rows: list[Mapping[str, Any]] = []
    bootstrap_variables = (OUTCOMES[1], *VARIABLES)
    for dataset_spec in DATASETS:
        data = details.loc[details["dataset"].eq(dataset_spec.dataset)].copy()
        dates = pd.DatetimeIndex(pd.to_datetime(data["date"], errors="raise"))
        membership = data["stable_status"].eq("unstable").to_numpy(dtype=bool)
        plan = metrics.make_moving_block_plan(
            dates,
            block_days=BLOCK_DAYS,
            replicates=BOOTSTRAP_REPLICATES,
            seed=RANDOM_SEED,
        )
        metrics.assert_moving_block_plan(plan, dates)
        for variable in bootstrap_variables:
            estimate = moving_block_mean_difference(
                data[variable.column].to_numpy(dtype=float),
                membership,
                plan.sampled_indices,
            )
            rows.append(
                {
                    "dataset": dataset_spec.dataset,
                    "property": variable.column,
                    "property_label": variable.label,
                    "property_role": variable.role,
                    "unit": variable.unit,
                    "observed_mean_difference": estimate.observed_difference,
                    "bootstrap_mean_difference": estimate.bootstrap_mean_difference,
                    "confidence_interval_2_5": estimate.confidence_interval_2_5,
                    "confidence_interval_97_5": estimate.confidence_interval_97_5,
                    "valid_replicate_count": estimate.valid_replicate_count,
                    "invalid_replicate_count": estimate.invalid_replicate_count,
                    "requested_replicate_count": estimate.requested_replicate_count,
                    "block_days": plan.block_days,
                    "seed": plan.seed,
                    "date_sha256": plan.date_sha256,
                    "sampled_indices_sha256": plan.sampled_indices_sha256,
                    "invalid_replicate_policy": (
                        "exclude_without_resampling_if_stable_or_unstable_absent"
                    ),
                }
            )
    return pd.DataFrame(rows, columns=BOOTSTRAP_COLUMNS)


def build_four_category(details: pd.DataFrame) -> pd.DataFrame:
    rows: list[Mapping[str, Any]] = []
    categories = (
        ("stable_correct", "stable", True),
        ("stable_incorrect", "stable", False),
        ("unstable_majority_correct", "unstable", True),
        ("unstable_majority_incorrect", "unstable", False),
    )
    for spec in DATASETS:
        data = details.loc[details["dataset"].eq(spec.dataset)]
        for category, status, correct in categories:
            group = data.loc[
                data["stable_status"].eq(status) & data["majority_correct"].eq(correct)
            ]
            if not len(group):
                raise DataValidationError(f"{spec.dataset} category {category} is empty.")
            row: dict[str, Any] = {
                "dataset": spec.dataset,
                "category": category,
                "date_count": len(group),
                "median_absolute_delta_CO2": float(
                    np.median(group["absolute_delta_CO2"].to_numpy(dtype=float))
                ),
                "unit": "ppm",
            }
            for season in SEASON_ORDER:
                count = int(group["season"].eq(season).sum())
                row[f"{season}_count"] = count
                row[f"{season}_fraction"] = count / len(group)
            rows.append(row)
    return pd.DataFrame(rows, columns=FOUR_CATEGORY_COLUMNS)


def _format(value: Any, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return "-"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    return f"{float(value):.{digits}f}"


def _markdown_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| "
        + " | ".join(str(value).replace("|", "\\|").replace("\n", " ") for value in row)
        + " |"
        for row in rows
    )
    return "\n".join(lines)


def _build_report(
    details: pd.DataFrame,
    monthly: pd.DataFrame,
    seasonal: pd.DataFrame,
    properties: pd.DataFrame,
    bootstrap: pd.DataFrame,
) -> str:
    seasonal_table = _markdown_table(
        ("Dataset", "Season", "Available", "Stable", "Unstable", "Unstable fraction"),
        (
            (
                row.dataset,
                row.season,
                int(row.total_available_test_dates),
                int(row.stable_count),
                int(row.unstable_count),
                _format(row.unstable_fraction),
            )
            for row in seasonal.itertuples(index=False)
        ),
    )
    count_table = _markdown_table(
        ("Dataset", "Stable", "Unstable", "Total", "Highest observed month fraction"),
        (
            (
                spec.dataset,
                int(details.loc[details.dataset.eq(spec.dataset), "stable_status"].eq("stable").sum()),
                int(
                    details.loc[details.dataset.eq(spec.dataset), "stable_status"]
                    .eq("unstable")
                    .sum()
                ),
                spec.expected_dates,
                (
                    f"{int(monthly.loc[monthly.dataset.eq(spec.dataset)].sort_values(['unstable_fraction', 'month'], ascending=[False, True]).iloc[0]['month'])}: "
                    f"{monthly.loc[monthly.dataset.eq(spec.dataset)].sort_values(['unstable_fraction', 'month'], ascending=[False, True]).iloc[0]['unstable_fraction']:.3f} "
                    f"(n={int(monthly.loc[monthly.dataset.eq(spec.dataset)].sort_values(['unstable_fraction', 'month'], ascending=[False, True]).iloc[0]['total_available_test_dates'])})"
                ),
            )
            for spec in DATASETS
        ),
    )
    outcome_rows = properties.loc[properties["property"].eq("absolute_delta_CO2")]
    outcome_table = _markdown_table(
        (
            "Dataset",
            "Stable mean",
            "Unstable mean",
            "Stable median",
            "Unstable median",
            "Low-quartile stable",
            "Low-quartile unstable",
            "Mean-difference 95% interval",
        ),
        (
            (
                row.dataset,
                _format(row.stable_mean),
                _format(row.unstable_mean),
                _format(row.stable_median),
                _format(row.unstable_median),
                _format(row.stable_lowest_quartile_proportion),
                _format(row.unstable_lowest_quartile_proportion),
                (
                    lambda b: f"[{_format(b.confidence_interval_2_5)}, {_format(b.confidence_interval_97_5)}]"
                )(
                    bootstrap.loc[
                        bootstrap.dataset.eq(row.dataset)
                        & bootstrap.property.eq("absolute_delta_CO2")
                    ].iloc[0]
                ),
            )
            for row in outcome_rows.itertuples(index=False)
        ),
    )
    feature_rows = properties.loc[properties["property"].isin([item.column for item in VARIABLES])]
    feature_table = _markdown_table(
        (
            "Dataset",
            "Prediction-time property",
            "Stable mean",
            "Unstable mean",
            "U-S mean difference",
            "Standardized difference",
            "Rank biserial",
            "Block 95% interval",
        ),
        (
            (
                row.dataset,
                row.property_label,
                _format(row.stable_mean),
                _format(row.unstable_mean),
                _format(row.observed_mean_difference),
                _format(row.standardized_mean_difference),
                _format(row.rank_biserial_correlation),
                (
                    lambda b: f"[{_format(b.confidence_interval_2_5)}, {_format(b.confidence_interval_97_5)}]"
                )(
                    bootstrap.loc[
                        bootstrap.dataset.eq(row.dataset)
                        & bootstrap.property.eq(row.property)
                    ].iloc[0]
                ),
            )
            for row in feature_rows.itertuples(index=False)
        ),
    )
    maxima: list[str] = []
    for spec in DATASETS:
        rows = seasonal.loc[seasonal["dataset"].eq(spec.dataset)].sort_values(
            ["unstable_fraction", "season"], ascending=[False, True]
        )
        top = rows.iloc[0]
        maxima.append(
            f"{spec.dataset}: {top['season']} ({top['unstable_fraction']:.3f}; "
            f"{int(top['unstable_count'])}/{int(top['total_available_test_dates'])})"
        )
    mean_directions = [
        float(row.observed_mean_difference) for row in outcome_rows.itertuples(index=False)
    ]
    median_directions = [
        float(row.unstable_median - row.stable_median)
        for row in outcome_rows.itertuples(index=False)
    ]
    if all(value < 0 for value in mean_directions):
        cross_dataset_mean_outcome = (
            "The unstable mean absolute change was lower in all three frozen test periods."
        )
    elif all(value > 0 for value in mean_directions):
        cross_dataset_mean_outcome = (
            "The unstable mean absolute change was higher in all three frozen test periods."
        )
    else:
        cross_dataset_mean_outcome = (
            "The direction of the unstable-versus-stable mean absolute change was not "
            "consistent across all three frozen test periods."
        )
    if all(value < 0 for value in median_directions):
        cross_dataset_outcome = (
            "The unstable median absolute change was lower in all three frozen test periods."
        )
    elif all(value > 0 for value in median_directions):
        cross_dataset_outcome = (
            "The unstable median absolute change was higher in all three frozen test periods."
        )
    else:
        cross_dataset_outcome = (
            "The direction of the unstable-versus-stable median absolute change was not "
            "consistent across all three frozen test periods."
        )
    direction_summaries: list[str] = []
    for variable in VARIABLES:
        rows = feature_rows.loc[feature_rows["property"].eq(variable.column)]
        differences = rows["observed_mean_difference"].to_numpy(dtype=float)
        if np.all(differences > 0.0):
            direction = "higher on unstable dates in all three test periods"
        elif np.all(differences < 0.0):
            direction = "lower on unstable dates in all three test periods"
        else:
            direction = "not directionally consistent across the three test periods"
        direction_summaries.append(f"{variable.label} was {direction}")
    runner_hash = sha256_file(Path(__file__))
    helper_hash = sha256_file(ROOT / "src" / "co2_rashomon" / "stable_unstable_properties.py")
    return f"""# Stable versus unstable date properties

## Scope and definitions

This is an exploratory descriptive sensitivity analysis of previously examined
test periods, performed separately for MHD 15 m, MHD 24 m, and PAL 12 m. It is
not external validation and supports neither causal language nor confirmatory
hypothesis-test claims. The fixed primary analysis is epsilon = 0.03 with one
equal vote per unique concatenated validation-and-test prediction signature.
Stable means U <= 0.50 and unstable means U > 0.50. The models classify the
direction of the next-day change; they do not predict a numeric CO2 concentration.

The protocol was frozen and hashed before group comparisons. Its SHA-256 is
`{EXPECTED_PROTOCOL_SHA256}`.

## Counts and calendar patterns

{count_table}

The highest observed seasonal fractions were {"; ".join(maxima)}. These maxima
are descriptive, depend on the available-date denominators shown below, and do
not constitute twelve month-by-month tests or evidence of a general seasonal
law.

{seasonal_table}

## Realized next-day concentration change

The observed outcome is measured c(t+1) - c(t), in ppm; it becomes available
after prediction date t and was used only as an outcome descriptor. Quartile
membership uses each dataset's pooled linear 25th percentile of absolute change
and includes ties.

{outcome_table}

{cross_dataset_mean_outcome} {cross_dataset_outcome} The mean-difference block intervals and the pooled
lowest-quartile proportions provide complementary descriptions; none is a
family-wise confirmatory test.

## Prediction-time properties

The six variables below were fixed before group comparisons because they share
definitions across datasets and use information available no later than the end
of date t. Positive differences and effect sizes mean larger values on unstable
dates. They are observable associations, not causes, drivers, or feature
importance.

{feature_table}

Across the three frozen periods, {"; ".join(direction_summaries)}. Thus slope
and current level share a negative mean-difference direction, while recent
change, variability, range, and availability do not all share one direction.
This directional consistency is descriptive and neither universal nor causal.
The bootstrap intervals quantify serially aware descriptive uncertainty using the same
30-calendar-day moving-block index plan for all seven estimands within a dataset
(2,000 replicates, seed 42); intervals were not used for variable selection.

## Secondary four-category summary

The separate four-category CSV describes stable correct, stable incorrect,
unstable majority correct, and unstable majority incorrect dates by count,
median absolute measured change, and seasonal distribution. It is secondary and
does not replace the stable-versus-unstable comparison.

## Plausible alternative sources of disagreement

Remaining explanations include finite-sample variation, autocorrelation,
seasonally changing atmospheric dynamics, unmeasured meteorological conditions,
near-boundary classification behavior, correlations among the fixed features,
data gaps outside the retained test dates, and the empirical representation and
weighting of prediction functions. PAL additionally uses the existing
deterministic 10,000-tree extraction rather than all 13,839 eligible trees. None
of these equal-function votes defines a probability distribution over the
complete Rashomon set.

## Integrity and regeneration

Dates are unique and chronological; every target date is t+1; frozen Rule-A
dates, labels, U values, strict stability labels, and inclusive majority rule
were rechecked. Measured c(t) and c(t+1) reconstruct every target delta. All
protocol inputs, evaluation-manifest artifacts, and protected prior results were
hash-checked before output construction and again during writing. The analysis
runner SHA-256 is `{runner_hash}` and the pure helper SHA-256 is `{helper_hash}`.
The verification command rebuilds every artifact in memory and requires exact
byte identity with the saved output.
"""


def _configure_matplotlib() -> Any:
    os.environ["MPLCONFIGDIR"] = "/tmp/stable-unstable-properties-mpl"
    os.environ["XDG_CACHE_HOME"] = "/tmp/stable-unstable-properties-xdg"
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    matplotlib.rcdefaults()
    matplotlib.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "text.usetex": False,
        }
    )
    return plt


PDF_METADATA = {
    "Creator": "co2-rashomon stable-unstable-properties-v1",
    "Producer": "Matplotlib deterministic PDF backend",
    "CreationDate": None,
    "ModDate": None,
}


def _seasonal_pdf(seasonal: pd.DataFrame) -> bytes:
    plt = _configure_matplotlib()
    figure, axes = plt.subplots(1, 3, figsize=(10.2, 3.3), sharey=True)
    colors = ("#4C78A8", "#72B7B2", "#F2CF5B", "#E45756")
    for axis, spec in zip(axes, DATASETS, strict=True):
        data = seasonal.loc[seasonal["dataset"].eq(spec.dataset)].set_index("season")
        fractions = data.loc[list(SEASON_ORDER), "unstable_fraction"].to_numpy(dtype=float)
        totals = data.loc[list(SEASON_ORDER), "total_available_test_dates"].to_numpy(dtype=int)
        bars = axis.bar(SEASON_ORDER, fractions, color=colors, width=0.72)
        axis.set_title(spec.dataset)
        axis.set_xlabel("Prediction-date season")
        axis.set_ylim(0.0, 1.0)
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.8)
        axis.set_axisbelow(True)
        for bar, fraction, total in zip(bars, fractions, totals, strict=True):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                min(0.96, fraction + 0.035),
                f"{fraction:.2f}\nn={total}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    axes[0].set_ylabel("Unstable fraction (U > 0.50)")
    figure.suptitle("Seasonal instability in available frozen test dates", y=1.01)
    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="pdf", bbox_inches="tight", metadata=PDF_METADATA)
    plt.close(figure)
    return buffer.getvalue()


def _absolute_change_pdf(details: pd.DataFrame) -> bytes:
    plt = _configure_matplotlib()
    figure, axes = plt.subplots(1, 3, figsize=(10.2, 3.4), sharey=False)
    for axis, spec in zip(axes, DATASETS, strict=True):
        data = details.loc[details["dataset"].eq(spec.dataset)]
        stable = data.loc[
            data["stable_status"].eq("stable"), "absolute_delta_CO2"
        ].to_numpy(dtype=float)
        unstable = data.loc[
            data["stable_status"].eq("unstable"), "absolute_delta_CO2"
        ].to_numpy(dtype=float)
        boxes = axis.boxplot(
            (stable, unstable),
            tick_labels=(f"Stable\nn={len(stable)}", f"Unstable\nn={len(unstable)}"),
            widths=0.58,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#222222", "linewidth": 1.4},
            whiskerprops={"color": "#555555"},
            capprops={"color": "#555555"},
        )
        for patch, color in zip(boxes["boxes"], ("#4C78A8", "#E45756"), strict=True):
            patch.set_facecolor(color)
            patch.set_alpha(0.78)
        axis.set_title(spec.dataset)
        axis.set_ylabel("Absolute next-day CO2 change (ppm)")
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.8)
        axis.set_axisbelow(True)
    figure.suptitle("Measured next-day change by frozen stability status", y=1.01)
    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="pdf", bbox_inches="tight", metadata=PDF_METADATA)
    plt.close(figure)
    return buffer.getvalue()


def _tex_escape(value: str) -> str:
    return value.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")


def _build_tex(properties: pd.DataFrame, bootstrap: pd.DataFrame) -> str:
    lines = [
        "% Additive preview only; main.tex was not edited.",
        "\\begin{tabular}{llrrrr}",
        "\\toprule",
        "Dataset & Property & Stable & Unstable & Difference & Block bootstrap 95\\% interval \\\\",
        "\\midrule",
    ]
    for spec in DATASETS:
        for property_name, table_label, statistic in (
            ("absolute_delta_CO2", "Median $|\\Delta CO_2|$ (ppm)", "median"),
            ("co2_std_7", "7-day CO$_2$ SD (ppm)", "mean"),
            ("valid_hours_t", "Valid observations (hours)", "mean"),
        ):
            row = properties.loc[
                properties["dataset"].eq(spec.dataset)
                & properties["property"].eq(property_name)
            ].iloc[0]
            boot = bootstrap.loc[
                bootstrap["dataset"].eq(spec.dataset)
                & bootstrap["property"].eq(property_name)
            ].iloc[0]
            if statistic == "median":
                stable = float(row["stable_median"])
                unstable = float(row["unstable_median"])
                difference = unstable - stable
                difference_text = f"{difference:.3f}$^{{\\dagger}}$"
            else:
                stable = float(row["stable_mean"])
                unstable = float(row["unstable_mean"])
                difference_text = f"{float(row['observed_mean_difference']):.3f}"
            interval = (
                f"[{float(boot['confidence_interval_2_5']):.3f}, "
                f"{float(boot['confidence_interval_97_5']):.3f}]"
            )
            lines.append(
                f"{_tex_escape(spec.dataset)} & {table_label} & {stable:.3f} & "
                f"{unstable:.3f} & {difference_text} & {interval} \\\\"
            )
        if spec is not DATASETS[-1]:
            lines.append("\\addlinespace")
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\par\\smallskip",
            "\\footnotesize Stable and unstable cells are means except the explicitly "
            "labelled median row. Differences are unstable minus stable. "
            "$^{\\dagger}$The displayed difference is a median difference; every block "
            "bootstrap interval estimates the mean difference.",
            "",
        ]
    )
    return "\n".join(lines)


def build_outputs() -> BuiltOutputs:
    """Verify the freeze first, then construct every deterministic output in memory."""

    verify_protocol()
    verify_code_freeze()
    details = pd.concat([_load_dataset(spec) for spec in DATASETS], ignore_index=True)
    if len(details) != sum(spec.expected_dates for spec in DATASETS):
        raise AssertionError("Combined detail count changed.")
    monthly, seasonal = build_calendar_summaries(details)
    properties = build_property_summary(details)
    bootstrap = build_bootstrap(details)
    four_category = build_four_category(details)
    report = _build_report(details, monthly, seasonal, properties, bootstrap)
    seasonal_pdf = _seasonal_pdf(seasonal)
    absolute_pdf = _absolute_change_pdf(details)
    tex = _build_tex(properties, bootstrap)
    verify_protocol()
    verify_code_freeze()
    return BuiltOutputs(
        details=details,
        monthly=monthly,
        seasonal=seasonal,
        properties=properties,
        bootstrap=bootstrap,
        four_category=four_category,
        report=report,
        seasonal_pdf=seasonal_pdf,
        absolute_change_pdf=absolute_pdf,
        tex=tex,
    )


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(
        None,
        index=False,
        lineterminator="\n",
        float_format="%.17g",
        na_rep="",
    ).encode("utf-8")


def serialize_outputs(outputs: BuiltOutputs) -> Mapping[str, bytes]:
    return {
        OUTPUT_NAMES[0]: _csv_bytes(outputs.details),
        OUTPUT_NAMES[1]: _csv_bytes(outputs.monthly),
        OUTPUT_NAMES[2]: _csv_bytes(outputs.seasonal),
        OUTPUT_NAMES[3]: _csv_bytes(outputs.properties),
        OUTPUT_NAMES[4]: _csv_bytes(outputs.bootstrap),
        OUTPUT_NAMES[5]: _csv_bytes(outputs.four_category),
        OUTPUT_NAMES[6]: outputs.report.encode("utf-8"),
        OUTPUT_NAMES[7]: outputs.seasonal_pdf,
        OUTPUT_NAMES[8]: outputs.absolute_change_pdf,
        OUTPUT_NAMES[9]: outputs.tex.encode("utf-8"),
    }


def _atomic_create(path: Path, payload: bytes) -> None:
    if path.exists():
        raise DataValidationError(f"Refusing to overwrite existing output: {_relative(path)}")
    temporary = path.with_name(f".{path.name}.tmp")
    if temporary.exists():
        raise DataValidationError(f"Refusing to overwrite temporary path: {_relative(temporary)}")
    temporary.write_bytes(payload)
    temporary.replace(path)


def write_outputs(output_root: Path = OUTPUT_ROOT) -> tuple[Path, ...]:
    if output_root.resolve() != OUTPUT_ROOT.resolve():
        raise DataValidationError("Canonical analyze mode writes only to the frozen output root.")
    verify_protocol()
    verify_code_freeze()
    paths = tuple(output_root / name for name in OUTPUT_NAMES)
    existing = [path for path in paths if path.exists()]
    if existing:
        raise DataValidationError(f"Refusing to overwrite existing output: {_relative(existing[0])}")
    before = snapshot_protected_hashes()
    outputs = build_outputs()
    payloads = serialize_outputs(outputs)
    output_root.mkdir(parents=True, exist_ok=True)
    for path in paths:
        _atomic_create(path, payloads[path.name])
        verify_protocol()
    after = snapshot_protected_hashes()
    if before != after:
        changed = sorted(
            name for name in set(before) | set(after) if before.get(name) != after.get(name)
        )
        raise DataValidationError(
            "A protected source changed during analysis: " + ", ".join(changed)
        )
    return paths


def verify_regeneration(output_root: Path = OUTPUT_ROOT) -> Mapping[str, str]:
    verify_protocol()
    verify_code_freeze()
    before = snapshot_protected_hashes()
    payloads = serialize_outputs(build_outputs())
    hashes: dict[str, str] = {}
    for name in OUTPUT_NAMES:
        path = output_root / name
        if not path.is_file():
            raise DataValidationError(f"Saved output is absent: {_relative(path)}")
        observed = path.read_bytes()
        if observed != payloads[name]:
            raise DataValidationError(f"Output is not byte-identical on regeneration: {name}")
        hashes[name] = hashlib.sha256(observed).hexdigest()
    if snapshot_protected_hashes() != before:
        raise DataValidationError("A protected source changed during regeneration verification.")
    return hashes


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("verify-protocol", "analyze", "verify-regeneration"),
        nargs="?",
        default="analyze",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "verify-protocol":
        verify_protocol()
        verify_code_freeze()
        payload: Mapping[str, Any] = {
            "status": "protocol_verified",
            "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        }
    elif args.command == "analyze":
        paths = write_outputs()
        payload = {
            "status": "ok",
            "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
            "outputs": [_relative(path) for path in paths],
            "protected_sources_unchanged": True,
        }
    else:
        payload = {
            "status": "byte_identical",
            "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
            "output_sha256": verify_regeneration(),
            "protected_sources_unchanged": True,
        }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
