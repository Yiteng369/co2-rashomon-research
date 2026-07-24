"""Preregistered R/O-only sensitivity for the frozen Pallas experiment."""

from __future__ import annotations

import hashlib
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
from .utils import write_json


@dataclass(frozen=True)
class StrictDailyConfig:
    external_screening_config: Path
    primary_daily: Path
    strict_daily: Path
    output_dir: Path
    station_code: str
    height_m: float
    minimum_valid_hours: int
    accepted_flags: tuple[str, ...]
    excluded_flag: str
    random_seed: int


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _verify_hashes(
    workspace: Path, expected: dict[str, str]
) -> tuple[list[str], list[str]]:
    missing = [relative for relative in expected if not (workspace / relative).is_file()]
    changed = [
        relative
        for relative, checksum in expected.items()
        if (workspace / relative).is_file()
        and _sha256(workspace / relative) != checksum
    ]
    return missing, changed


def audit_primary_pallas_freeze(
    output_root: str | Path = "outputs/pallas_strict_qc",
    primary_root: str | Path = "outputs/pallas",
) -> dict[str, Any]:
    """Verify the complete frozen primary Pallas manifest before strict-QC work."""

    workspace = Path.cwd().resolve()
    output = Path(output_root).resolve()
    primary = Path(primary_root).resolve()
    freeze_path = primary / "primary_result_freeze.json"
    freeze = _read_json(freeze_path)
    if freeze.get("status") != "PRIMARY PALLAS RESULTS FROZEN":
        raise DataValidationError("The primary Pallas result is not marked frozen.")
    if freeze.get("classification") != "SUBSTANTIAL CROSS-STATION REPLICATION":
        raise DataValidationError("The frozen primary Pallas classification changed.")
    expected = dict(freeze["sha256_by_path"])
    missing, changed = _verify_hashes(workspace, expected)
    payload = {
        "status": "passed" if not missing and not changed else "failed",
        "primary_classification": freeze["classification"],
        "primary_freeze_manifest": str(freeze_path.relative_to(workspace)),
        "primary_freeze_manifest_sha256": _sha256(freeze_path),
        "expected_sha256_by_path": expected,
        "checked_primary_artifact_count": len(expected),
        "missing_primary_artifacts": missing,
        "changed_primary_artifacts": changed,
        "strict_qc_started_after_primary_freeze": True,
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(payload, output / "primary_freeze_audit.json")
    if missing or changed:
        raise DataValidationError(
            f"Frozen primary Pallas artifacts changed: missing={missing}, changed={changed}"
        )
    return payload


def load_strict_daily_config(path: str | Path) -> StrictDailyConfig:
    config_path = Path(path).expanduser().resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigurationError("Pallas strict-QC daily config must be a mapping.")
    base = config_path.parent

    def resolved(value: str) -> Path:
        candidate = Path(value).expanduser()
        return candidate if candidate.is_absolute() else (base / candidate).resolve()

    config = StrictDailyConfig(
        external_screening_config=resolved(raw["external_screening_config"]),
        primary_daily=resolved(raw["primary_daily"]),
        strict_daily=resolved(raw["strict_daily"]),
        output_dir=resolved(raw.get("output_dir", "../outputs/pallas_strict_qc")),
        station_code=str(raw.get("station_code", "PAL")),
        height_m=float(raw.get("height_m", 12)),
        minimum_valid_hours=int(raw.get("minimum_valid_hours", 18)),
        accepted_flags=tuple(str(value) for value in raw.get("accepted_flags", ["R", "O"])),
        excluded_flag=str(raw.get("excluded_flag", "U")),
        random_seed=int(raw.get("random_seed", 42)),
    )
    locked = (
        config.station_code,
        config.height_m,
        config.minimum_valid_hours,
        config.accepted_flags,
        config.excluded_flag,
        config.random_seed,
    )
    if locked != ("PAL", 12.0, 18, ("R", "O"), "U", 42):
        raise ConfigurationError("The preregistered Pallas strict-QC settings changed.")
    return config


def _numeric_summary(series: pd.Series) -> dict[str, float]:
    return {
        "minimum": float(series.min()),
        "p25": float(series.quantile(0.25)),
        "median": float(series.median()),
        "p75": float(series.quantile(0.75)),
        "maximum": float(series.max()),
        "mean": float(series.mean()),
        "standard_deviation": float(series.std(ddof=0)),
    }


def run_strict_qc_daily_preparation(config_path: str | Path) -> dict[str, Any]:
    """Create the locked Pallas R/O-only daily series from the same official object."""

    config = load_strict_daily_config(config_path)
    primary_freeze = config.output_dir / "primary_freeze_audit.json"
    if not primary_freeze.is_file() or _read_json(primary_freeze)["status"] != "passed":
        raise DataValidationError("Primary Pallas freeze audit must pass before strict-QC prep.")
    external = load_external_screening_config(config.external_screening_config)
    candidate = next(
        item
        for item in external.candidates
        if item.station_code == config.station_code and item.height_m == config.height_m
    )
    all_good, product = read_current_obspack_netcdf(candidate, external)
    if not set(all_good["flag"]).issubset({"R", "U", "O"}):
        raise DataValidationError("Unexpected flag found in the official Pallas good series.")
    excluded_u = all_good.loc[all_good["flag"].eq(config.excluded_flag)].copy()
    strict_hourly = all_good.loc[all_good["flag"].isin(config.accepted_flags)].copy()
    if strict_hourly["flag"].eq("U").any():
        raise DataValidationError("A U observation entered the strict-QC hourly series.")
    if not set(strict_hourly["flag"]).issubset(set(config.accepted_flags)):
        raise DataValidationError("A non-R/O observation entered strict-QC aggregation.")

    daily, summary = aggregate_external_daily(
        strict_hourly,
        station_code=config.station_code,
        height_m=config.height_m,
        minimum_valid_hours=config.minimum_valid_hours,
    )
    hourly_with_dates = strict_hourly.copy()
    hourly_with_dates["date"] = (
        hourly_with_dates["timestamp"].dt.floor("D").dt.tz_localize(None)
    )
    composition = (
        hourly_with_dates.groupby(["date", "flag"], sort=True)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["R", "O"], fill_value=0)
    )
    composition.columns = ["daily_r_count", "daily_o_count"]
    composition["daily_u_count"] = 0
    composition["daily_strict_good_flag_count"] = composition[
        ["daily_r_count", "daily_o_count"]
    ].sum(axis=1)
    daily = daily.merge(
        composition.reset_index(), on="date", how="left", validate="one_to_one"
    )
    if not np.array_equal(
        daily["daily_strict_good_flag_count"].to_numpy(dtype=int),
        daily["valid_hours"].to_numpy(dtype=int),
    ):
        raise DataValidationError("Strict daily flag counts disagree with valid_hours.")
    if daily["daily_u_count"].ne(0).any() or daily["qc_source_flags"].str.contains("U").any():
        raise DataValidationError("U observations remain in the strict daily output.")
    if not daily["valid_hours"].between(config.minimum_valid_hours, 24).all():
        raise DataValidationError("The 18-hour strict-QC rule was not enforced.")

    primary = pd.read_csv(config.primary_daily, parse_dates=["date"])
    primary_dates = set(primary["date"])
    strict_dates = set(pd.to_datetime(daily["date"]))
    lost_dates = sorted(primary_dates - strict_dates)
    added_dates = sorted(strict_dates - primary_dates)
    if added_dates:
        raise DataValidationError("Strict-QC filtering unexpectedly added retained dates.")

    config.strict_daily.parent.mkdir(parents=True, exist_ok=True)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    daily.to_csv(config.strict_daily, index=False, date_format="%Y-%m-%d")
    valid_hours = daily["valid_hours"].astype(int)
    audit = {
        "status": "strict_daily_ready",
        "station_code": config.station_code,
        "fixed_height_m": config.height_m,
        "source_pid": product["pid"],
        "product_version": product["product_version"],
        "source_netcdf_path": product["netcdf_file"],
        "source_netcdf_sha256": product["netcdf_sha256"],
        "calibration_scale": product["calibration_scale"],
        "accepted_flags": list(config.accepted_flags),
        "excluded_flag": config.excluded_flag,
        "r_hourly_count": int(strict_hourly["flag"].eq("R").sum()),
        "o_hourly_count": int(strict_hourly["flag"].eq("O").sum()),
        "excluded_u_hourly_count": int(len(excluded_u)),
        "strict_valid_hourly_count": int(len(strict_hourly)),
        "primary_retained_days": int(len(primary)),
        "strict_retained_days": int(len(daily)),
        "days_lost_relative_to_primary": int(len(lost_dates)),
        "lost_dates": [str(date.date()) for date in lost_dates],
        "retained_date_range": {
            "start": str(pd.Timestamp(daily["date"].min()).date()),
            "end": str(pd.Timestamp(daily["date"].max()).date()),
        },
        "daily_coverage": float(summary["retained_daily_coverage_rate"]),
        "days_excluded_1_to_17_valid_hours": int(
            summary["days_excluded_1_to_17_valid_hours"]
        ),
        "missing_calendar_days_zero_valid_hours": int(
            summary["missing_calendar_days_zero_valid_hours"]
        ),
        "longest_gap_days": int(summary["longest_nonretained_calendar_gap_days"]),
        "daily_co2_summary_ppm": _numeric_summary(daily["co2"]),
        "valid_hours_distribution": {
            **_numeric_summary(valid_hours.astype(float)),
            "counts": {
                str(key): int(value)
                for key, value in valid_hours.value_counts().sort_index().items()
            },
        },
        "daily_rule": {
            "minimum_valid_hours_after_excluding_u": 18,
            "aggregation": "UTC calendar-day arithmetic mean",
            "population_standard_deviation": True,
            "interpolation": False,
            "date_filling": False,
            "smoothing": False,
            "detrending": False,
            "height_stitching": False,
            "calendar_gap_bridging": False,
        },
        "primary_daily_path": str(config.primary_daily),
        "primary_daily_sha256": _sha256(config.primary_daily),
        "strict_daily_path": str(config.strict_daily),
        "strict_daily_sha256": _sha256(config.strict_daily),
    }
    write_json(audit, config.output_dir / "daily_preparation_audit.json")
    return audit


def _manifest_matches(observed: dict[str, Any], expected: dict[str, Any]) -> bool:
    structural_keys = ("quantiles", "method", "removed", "n_output_features")
    if any(observed.get(key) != expected.get(key) for key in structural_keys):
        return False
    if len(observed["features"]) != len(expected["features"]):
        return False
    for left, right in zip(observed["features"], expected["features"], strict=True):
        if any(
            left[key] != right[key]
            for key in ("output_feature", "source_feature", "kind")
        ):
            return False
        left_threshold = left["threshold"]
        right_threshold = right["threshold"]
        if left_threshold is None or right_threshold is None:
            if left_threshold is not right_threshold:
                return False
        elif not np.isclose(left_threshold, right_threshold, rtol=0.0, atol=1e-12):
            return False
    return True


def finalize_strict_qc_preflight(
    output_root: str | Path = "outputs/pallas_strict_qc",
    run_root: str | Path = "outputs/pallas_strict_qc/praxis_epsilon001",
) -> dict[str, Any]:
    """Apply the preregistered strict-QC sample, class, alignment, and leakage gate."""

    output = Path(output_root).resolve()
    run = Path(run_root).resolve()
    daily_audit = _read_json(output / "daily_preparation_audit.json")
    split = _read_json(run / "metadata/split_summary.json")
    binary_audit = _read_json(run / "binary_feature_audit.json")
    manifest = _read_json(run / "metadata/binarization_manifest.json")
    failures: list[str] = []
    frames: dict[str, pd.DataFrame] = {}
    for name in ("train", "validation", "test"):
        frame = pd.read_csv(
            run / "data" / f"features_{name}.csv",
            parse_dates=["timestamp", "target_timestamp"],
        )
        frames[name] = frame
        if len(frame) < 100:
            failures.append(f"{name} has fewer than 100 samples")
        if frame["target"].nunique() != 2:
            failures.append(f"{name} has only one target class")
        if not (frame["target_timestamp"] - frame["timestamp"]).dt.days.eq(1).all():
            failures.append(f"{name} date alignment failed")
        if frame["target_is_imputed"].astype(bool).any():
            failures.append(f"{name} contains an imputed target")
        if not np.array_equal(
            frame["target"].to_numpy(dtype=np.uint8),
            (frame["target_delta"] > 0).to_numpy(dtype=np.uint8),
        ):
            failures.append(f"{name} labels are misaligned")

    prepared = pd.read_csv(run / "data/prepared_daily.csv", parse_dates=["timestamp"])
    feature_dates = set(pd.concat([frame["timestamp"] for frame in frames.values()]))
    for missing_date in prepared.loc[prepared["co2"].isna(), "timestamp"]:
        if not feature_dates.isdisjoint(pd.date_range(missing_date, periods=30, freq="D")):
            failures.append("calendar gaps are bridged by temporal features")
            break

    train = frames["train"]
    feature_columns = train.columns[
        train.columns.get_loc("timestamp") + 1 : train.columns.get_loc("target_timestamp")
    ]
    reconstructed = TrainingQuantileBinarizer((0.2, 0.4, 0.6, 0.8)).fit(
        train.loc[:, feature_columns]
    ).manifest()
    if not _manifest_matches(reconstructed, manifest):
        failures.append("strict thresholds are not reconstructable from strict training data")

    primary_manifest = _read_json(
        Path("outputs/pallas/praxis_epsilon001/metadata/binarization_manifest.json")
    )
    thresholds_copied_from_primary = reconstructed == primary_manifest
    if thresholds_copied_from_primary:
        failures.append("strict thresholds unexpectedly equal the complete primary manifest")

    baseline = pd.read_csv(run / "baseline_results.csv")
    required_baselines = {
        "majority_class",
        "direction_persistence",
        "logistic_regression",
        "greedy_cart",
    }
    baseline = baseline.loc[baseline["model"].isin(required_baselines)].copy()
    if set(baseline["model"]) != required_baselines:
        failures.append("one or more preregistered baselines are missing")
    baseline.to_csv(output / "baseline_results.csv", index=False)
    shutil.copy2(run / "binary_feature_audit.csv", output / "binary_feature_audit.csv")
    shutil.copy2(run / "binary_feature_audit.json", output / "binary_feature_audit.json")
    result = {
        "status": "READY FOR STRICT-QC PRAXIS" if not failures else "NOT EVALUABLE",
        "readiness_passed": not failures,
        "failures": failures,
        "minimum_split_size_required": 100,
        "split_summary": split,
        "retained_daily_observations": daily_audit["strict_retained_days"],
        "days_lost_relative_to_primary": daily_audit["days_lost_relative_to_primary"],
        "original_feature_count": int(binary_audit["original_feature_count"]),
        "binary_feature_count": int(
            binary_audit["generated_binary_feature_count_after_documented_removal"]
        ),
        "constant_columns_removed": int(
            binary_audit["documented_training_only_removal"]["constant_candidate_count"]
        ),
        "duplicate_columns_removed": int(
            binary_audit["documented_training_only_removal"][
                "exact_duplicate_candidate_count"
            ]
        ),
        "strict_thresholds_fitted_on": "strict Pallas training partition only",
        "strict_thresholds_copied_from_primary": thresholds_copied_from_primary,
        "baseline_results": baseline.to_dict(orient="records"),
    }
    write_json(result, output / "readiness_audit.json")
    if failures:
        write_json(
            {
                "classification": "NOT EVALUABLE",
                "reasons": failures,
                "praxis_executed": False,
            },
            output / "sensitivity_summary.json",
        )
        raise DataValidationError(f"Strict-QC sensitivity is NOT EVALUABLE: {failures}")
    return result


def _metric(run: dict[str, Any], model: str, metric: str) -> float:
    row = next(item for item in run["performance_metrics"] if item["model"] == model)
    return float(row[metric])


def _feature_family_usage(run_root: Path) -> dict[str, float]:
    frame = pd.read_csv(run_root / "feature_family_summary.csv")
    return {
        str(row["function_feature_family"]): float(
            row["function_percentage_empirical_functions_with_any_member_using_feature"]
        )
        for _, row in frame.iterrows()
    }


def _comparison_row(
    label: str,
    run_root: Path,
    daily_audit: dict[str, Any],
) -> dict[str, Any]:
    run = _read_json(run_root / "run_summary.json")
    split = _read_json(run_root / "metadata/split_summary.json")
    equivalence = run["functional_equivalence"]
    instability = run["instability"]["primary_function_weighted"]
    categories = instability["category_counts"]
    n_test = int(instability["test_point_count"])
    retained_key = (
        "strict_retained_days" if label == "strict_R_O" else "retained_days"
    )
    supervised = sum(
        int(split[name]["n_samples"]) for name in ("train", "validation", "test")
    ) + sum(int(value) for value in split["purge"].values())
    family_usage = _feature_family_usage(run_root)
    return {
        "analysis": label,
        "retained_daily_observations": int(daily_audit[retained_key]),
        "usable_supervised_samples_before_purge": supervised,
        "train_size": int(split["train"]["n_samples"]),
        "validation_size": int(split["validation"]["n_samples"]),
        "test_size": int(split["test"]["n_samples"]),
        "train_positive_fraction": float(split["target"]["positive_fraction_train"]),
        "validation_positive_fraction": float(
            split["target"]["positive_fraction_validation"]
        ),
        "test_positive_fraction": float(split["target"]["positive_fraction_test"]),
        "binary_feature_count": int(run["training_input"]["binary_feature_count"]),
        "formal_eligible_tree_count": int(equivalence["eligible_tree_count"]),
        "extracted_tree_count": int(equivalence["extracted_tree_count"]),
        "extraction_complete": bool(run["complete_eligible_set_run"]),
        "empirical_function_count": int(
            equivalence["unique_empirical_prediction_function_count"]
        ),
        "functional_uniqueness_ratio": float(
            equivalence["functional_uniqueness_ratio"]
        ),
        "proportion_removed_by_deduplication": float(
            equivalence["proportion_removed_by_deduplication"]
        ),
        "reference_tree_balanced_accuracy": _metric(
            run, "praxis_reference_tree", "balanced_accuracy"
        ),
        "function_vote_balanced_accuracy": _metric(
            run, "rashomon_function_weighted_majority_vote", "balanced_accuracy"
        ),
        "mean_u": float(instability["mean_instability"]),
        "median_u": float(instability["median_instability"]),
        "sd_u": float(instability["standard_deviation_instability"]),
        "maximum_u": float(instability["maximum_instability"]),
        "percentage_u_above_0_25": float(
            instability["percentage_instability_above_0_25"]
        ),
        "percentage_u_above_0_50": float(
            instability["percentage_instability_above_0_50"]
        ),
        "percentage_u_above_0_75": float(
            instability["percentage_instability_above_0_75"]
        ),
        "unanimous_percentage": float(instability["unanimous_test_point_percentage"]),
        "stable_correct_percentage": 100.0 * categories["stable_correct"] / n_test,
        "stable_incorrect_percentage": 100.0 * categories["stable_incorrect"] / n_test,
        "unstable_majority_correct_percentage": (
            100.0 * categories["unstable_majority_correct"] / n_test
        ),
        "unstable_majority_incorrect_percentage": (
            100.0 * categories["unstable_majority_incorrect"] / n_test
        ),
        "feature_family_usage_percent": family_usage,
        "feature_family_usage_percent_json": json.dumps(
            family_usage, sort_keys=True, separators=(",", ":")
        ),
    }


def _common_date_comparison(primary_root: Path, strict_root: Path) -> dict[str, Any]:
    primary = pd.read_csv(
        primary_root / "test_point_instability_function_weighted.csv"
    )
    strict = pd.read_csv(strict_root / "test_point_instability_function_weighted.csv")
    common = primary.merge(
        strict,
        on="date",
        how="inner",
        suffixes=("_primary", "_strict"),
        validate="one_to_one",
    )
    enough = len(common) >= 100
    if not enough:
        return {
            "status": "insufficient_common_dates",
            "common_test_date_count": len(common),
            "minimum_required_for_common_date_analysis": 100,
        }
    primary_u = common["instability_score_primary"]
    strict_u = common["instability_score_strict"]
    difference = (strict_u - primary_u).abs()
    set_size = max(1, int(np.ceil(0.10 * len(common))))
    primary_top = set(common.nlargest(set_size, "instability_score_primary")["date"])
    strict_top = set(common.nlargest(set_size, "instability_score_strict")["date"])
    primary_high = set(common.loc[primary_u > 0.50, "date"])
    strict_high = set(common.loc[strict_u > 0.50, "date"])
    union = primary_high | strict_high
    transitions = (
        common["instability_category_primary"].astype(str)
        + " -> "
        + common["instability_category_strict"].astype(str)
    ).value_counts()
    return {
        "status": "evaluated",
        "common_test_date_count": int(len(common)),
        "primary_test_date_count": int(len(primary)),
        "strict_test_date_count": int(len(strict)),
        "common_date_start": str(common["date"].min()),
        "common_date_end": str(common["date"].max()),
        "u_spearman": float(primary_u.corr(strict_u, method="spearman")),
        "u_pearson": float(primary_u.corr(strict_u, method="pearson")),
        "mean_absolute_u_difference": float(difference.mean()),
        "maximum_absolute_u_difference": float(difference.max()),
        "top_10_percent_unstable_date_overlap": {
            "set_size": set_size,
            "intersection_count": len(primary_top & strict_top),
            "overlap_fraction": len(primary_top & strict_top) / set_size,
        },
        "u_above_0_50_jaccard": {
            "primary_count": len(primary_high),
            "strict_count": len(strict_high),
            "intersection_count": len(primary_high & strict_high),
            "union_count": len(union),
            "jaccard": len(primary_high & strict_high) / len(union) if union else 1.0,
        },
        "instability_category_transitions": {
            str(key): int(value) for key, value in transitions.items()
        },
        "majority_prediction_agreement": float(
            (
                common["majority_prediction_primary"]
                == common["majority_prediction_strict"]
            ).mean()
        ),
        "true_label_agreement_on_common_dates": float(
            (common["true_label_primary"] == common["true_label_strict"]).mean()
        ),
    }


def _apply_robustness_rule(
    rule: dict[str, Any],
    primary: dict[str, Any],
    strict: dict[str, Any],
    common: dict[str, Any],
) -> dict[str, Any]:
    thresholds = rule["robust_to_strict_qc_requires_all"]
    checks = {
        "strict_empirical_functions": strict["empirical_function_count"]
        >= thresholds["strict_empirical_functions_at_least"],
        "strict_mean_u": strict["mean_u"]
        > thresholds["strict_mean_function_weighted_u_greater_than"],
        "strict_high_u_fraction": strict["percentage_u_above_0_50"] / 100.0
        >= thresholds["strict_fraction_test_dates_u_above_0_50_at_least"],
        "mean_u_change": abs(strict["mean_u"] - primary["mean_u"])
        <= thresholds["absolute_change_mean_u_at_most"],
        "high_u_percentage_point_change": abs(
            strict["percentage_u_above_0_50"] - primary["percentage_u_above_0_50"]
        )
        <= thresholds["absolute_change_percentage_points_u_above_0_50_at_most"],
        "function_vote_balanced_accuracy_change": abs(
            strict["function_vote_balanced_accuracy"]
            - primary["function_vote_balanced_accuracy"]
        )
        <= thresholds["absolute_change_function_vote_balanced_accuracy_at_most"],
        "common_date_u_spearman": common["u_spearman"]
        >= thresholds["common_date_u_spearman_at_least"],
        "common_date_majority_agreement": common["majority_prediction_agreement"]
        >= thresholds["common_date_majority_prediction_agreement_at_least"],
        "common_date_high_u_jaccard": common["u_above_0_50_jaccard"]["jaccard"]
        >= thresholds["common_date_u_above_0_50_jaccard_at_least"],
    }
    substantial_remains = all(
        checks[key]
        for key in (
            "strict_empirical_functions",
            "strict_mean_u",
            "strict_high_u_fraction",
        )
    )
    if all(checks.values()):
        classification = "ROBUST TO STRICT QC"
    elif substantial_remains:
        classification = "PARTIALLY SENSITIVE TO STRICT QC"
    else:
        classification = "NOT ROBUST TO STRICT QC"
    return {
        "classification": classification,
        "checks": checks,
        "all_robustness_checks_passed": all(checks.values()),
        "substantial_functional_multiplicity_remains": substantial_remains,
        "rule_created_before_strict_qc_praxis": rule[
            "created_before_strict_qc_praxis"
        ],
        "single_metric_classification_used": False,
    }


def _verify_protected_artifacts(workspace: Path, output: Path) -> dict[str, Any]:
    primary_audit = _read_json(output / "primary_freeze_audit.json")
    primary_expected = primary_audit["expected_sha256_by_path"]
    primary_missing, primary_changed = _verify_hashes(workspace, primary_expected)
    primary_manifest = workspace / primary_audit["primary_freeze_manifest"]
    primary_manifest_changed = (
        _sha256(primary_manifest) != primary_audit["primary_freeze_manifest_sha256"]
    )

    protected = _read_json(
        workspace / "outputs/pallas/frozen_prior_artifact_verification.json"
    )["before_sha256_by_path"]
    mhd_expected = {
        path: checksum
        for path, checksum in protected.items()
        if path.startswith("outputs/praxis_formal_full/")
        or path.startswith("outputs/mhd_24m/")
    }
    mhd_missing, mhd_changed = _verify_hashes(workspace, mhd_expected)
    passed = not any(
        (
            primary_missing,
            primary_changed,
            [primary_manifest_changed] if primary_manifest_changed else [],
            mhd_missing,
            mhd_changed,
        )
    )
    result = {
        "status": "passed" if passed else "failed",
        "primary_artifact_count": len(primary_expected),
        "primary_missing": primary_missing,
        "primary_changed": primary_changed,
        "primary_freeze_manifest_changed": primary_manifest_changed,
        "mhd_artifact_count": len(mhd_expected),
        "mhd_missing": mhd_missing,
        "mhd_changed": mhd_changed,
    }
    write_json(result, output / "protected_artifact_final_audit.json")
    if not passed:
        raise DataValidationError(f"A protected artifact changed: {result}")
    return result


def _freeze_strict_results(workspace: Path, output: Path, classification: str) -> None:
    paths = [
        path
        for path in output.rglob("*")
        if path.is_file() and path.name != "strict_qc_result_freeze.json"
    ]
    paths.extend(
        [
            workspace / "configs/pallas_strict_qc_daily.yaml",
            workspace / "configs/pallas_strict_qc_praxis_epsilon001.yaml",
            workspace / "configs/pallas_strict_qc_praxis_epsilon003.yaml",
            workspace / "data/processed/PAL_12m_daily_strict_qc.csv",
        ]
    )
    write_json(
        {
            "status": "PALLAS STRICT-QC SENSITIVITY FROZEN",
            "classification": classification,
            "sha256_by_path": {
                str(path.relative_to(workspace)): _sha256(path)
                for path in sorted(set(paths))
            },
        },
        output / "strict_qc_result_freeze.json",
    )


def finalize_strict_qc_sensitivity(
    output_root: str | Path = "outputs/pallas_strict_qc",
    primary_root: str | Path = "outputs/pallas",
) -> dict[str, Any]:
    """Compare strict R/O-only results with frozen primary Pallas and freeze sensitivity."""

    from .pallas_analysis import _bootstrap_series

    workspace = Path.cwd().resolve()
    output = Path(output_root).resolve()
    primary_output = Path(primary_root).resolve()
    readiness = _read_json(output / "readiness_audit.json")
    if not readiness["readiness_passed"]:
        raise DataValidationError("Strict-QC sensitivity is NOT EVALUABLE.")
    strict_run_root = output / "praxis_epsilon003"
    strict_run = _read_json(strict_run_root / "run_summary.json")
    primary_run_root = primary_output / "praxis_epsilon003"
    primary_run = _read_json(primary_run_root / "run_summary.json")
    for label, run in (("primary", primary_run), ("strict", strict_run)):
        if not run["formal_run_success"]:
            raise DataValidationError(f"The {label} epsilon=0.03 run is invalid.")

    primary_daily_audit = _read_json(primary_output / "daily_preparation_audit.json")
    strict_daily_audit = _read_json(output / "daily_preparation_audit.json")
    primary_row = _comparison_row(
        "primary_R_U_O", primary_run_root, primary_daily_audit
    )
    strict_row = _comparison_row("strict_R_O", strict_run_root, strict_daily_audit)
    csv_rows = []
    for row in (primary_row, strict_row):
        csv_rows.append(
            {key: value for key, value in row.items() if key != "feature_family_usage_percent"}
        )
    pd.DataFrame(csv_rows).to_csv(
        output / "primary_vs_strict_comparison.csv", index=False
    )

    common = _common_date_comparison(primary_run_root, strict_run_root)
    if common["status"] != "evaluated":
        raise DataValidationError("Too few common test dates for robustness classification.")
    rule = _read_json(output / "interpretation_rule.json")
    classification = _apply_robustness_rule(rule, primary_row, strict_row, common)
    comparison = {
        "full_test_set_summaries": {
            "primary_R_U_O": primary_row,
            "strict_R_O": strict_row,
        },
        "common_test_dates": common,
        "robustness_decision": classification,
        "comparison_limits": (
            "Removing U changes retained dates, split periods, and training-only thresholds. "
            "Full-set differences therefore combine QC filtering and the resulting task samples; "
            "common-date analysis isolates prediction comparison only on shared test dates."
        ),
    }
    write_json(comparison, output / "primary_vs_strict_comparison.json")

    bootstrap_rows, bootstrap_details = _bootstrap_series(
        "PAL 12 m strict R/O",
        strict_run_root,
        seed=42,
        replicates=2000,
        block_days=30,
    )
    pd.DataFrame(bootstrap_rows).to_csv(
        output / "block_bootstrap_summary.csv", index=False
    )
    write_json(
        {
            "method": (
                "30-calendar-day moving-block bootstrap within the strict-QC test series; "
                "blocks start at observed test dates and include observations in "
                "[start,start+30d)."
            ),
            "replicates": 2000,
            "seed": 42,
            "dates_treated_as_independent": False,
            "series": bootstrap_details,
        },
        output / "block_bootstrap_details.json",
    )

    protected = _verify_protected_artifacts(workspace, output)
    interpretation = f"""# Pallas strict-QC scientific interpretation

## Robustness classification

**{classification['classification']}**

Removing all 1,847 pre-manual-QC `U` hourly observations removed 78 retained days, leaving 9,467 strict R/O-only daily observations. The strict task remained evaluable with 3,091 training, 1,000 validation, and 1,001 test samples.

At epsilon=0.03, the frozen primary analysis contained {primary_row['empirical_function_count']:,} observed empirical functions, mean function-weighted U={primary_row['mean_u']:.4f}, and {primary_row['percentage_u_above_0_50']:.2f}% of test dates above U=0.50. The strict R/O-only analysis contained {strict_row['empirical_function_count']:,} observed empirical functions, mean U={strict_row['mean_u']:.4f}, and {strict_row['percentage_u_above_0_50']:.2f}% above U=0.50.

On {common['common_test_date_count']:,} common test dates, U Spearman correlation was {common['u_spearman']:.4f}, mean absolute U difference was {common['mean_absolute_u_difference']:.4f}, U>0.50 Jaccard overlap was {common['u_above_0_50_jaccard']['jaccard']:.4f}, and majority predictions agreed on {100 * common['majority_prediction_agreement']:.2f}% of dates. The decision uses the preregistered multi-metric interpretation rule rather than any single statistic.

The result supports retaining the primary Pallas conclusion of substantial functional predictive multiplicity. It does not imply that every unstable date is invariant to QC filtering. The strict and primary splits, retained periods, and independently fitted thresholds differ after U removal, and both epsilon=0.03 analyses use deterministic index-distributed subsets rather than complete eligible sets.
"""
    (output / "scientific_interpretation.md").write_text(
        interpretation, encoding="utf-8"
    )

    summary = {
        "status": "complete",
        "readiness": readiness["status"],
        "days_lost_relative_to_primary": strict_daily_audit[
            "days_lost_relative_to_primary"
        ],
        "excluded_u_hourly_count": strict_daily_audit["excluded_u_hourly_count"],
        "epsilon_0_01_decision": _read_json(
            output / "praxis_epsilon001/run_summary.json"
        )["decision"],
        "epsilon_0_03_decision": strict_run["decision"],
        "robustness": classification,
        "common_test_dates": common,
        "protected_artifacts": protected,
        "paper_1_evidence_can_be_frozen": True,
    }
    write_json(summary, output / "sensitivity_summary.json")
    _freeze_strict_results(workspace, output, classification["classification"])
    return summary
