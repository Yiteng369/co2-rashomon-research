"""End-to-end single-station experiment orchestration."""

from __future__ import annotations

import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import yaml

from .baselines import binary_metrics, fit_baselines
from .binarization import TrainingQuantileBinarizer, build_binary_feature_audit
from .config import ExperimentConfig
from .data import prepare_daily_series, summarize_prepared_series
from .errors import DataValidationError
from .features import build_feature_dataset
from .praxis_controlled import run_praxis_controlled_analysis
from .praxis_formal import run_praxis_formal_analysis
from .praxis_smoke import run_praxis_smoke_analysis
from .splitting import apply_target_threshold, chronological_split, fit_target_threshold
from .utils import set_global_seed, write_json


def _make_output_directories(root: Path) -> dict[str, Path]:
    directories = {
        "root": root,
        "data": root / "data",
        "tables": root / "tables",
        "figures": root / "figures",
        "metadata": root / "metadata",
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    return directories


def _save_split_frame(
    frame: pd.DataFrame,
    features: tuple[str, ...],
    target: pd.Series,
    split_name: str,
    path: Path,
) -> None:
    output = frame.loc[:, [*features, "target_timestamp", "target_delta", "target_is_imputed"]].copy()
    output["target"] = target
    output["split"] = split_name
    output.to_csv(path, index=True)


def _with_context(points: pd.DataFrame, split_frame: pd.DataFrame, feature_columns: tuple[str, ...]) -> pd.DataFrame:
    context_columns = [*feature_columns, "target_timestamp", "target_delta", "target_is_imputed"]
    return points.join(split_frame.loc[:, context_columns], how="left")


def _experiment_metadata(config: ExperimentConfig) -> dict[str, Any]:
    return {
        "project_version": "0.1.0",
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "random_seed": config.project.random_seed,
    }


def run_pilot(config: ExperimentConfig, *, skip_praxis: bool = False) -> dict[str, Any]:
    """Run preprocessing, baselines, and optional PRAXIS instability analysis."""

    set_global_seed(config.project.random_seed)
    paths = _make_output_directories(config.project.output_dir)
    with (paths["root"] / "run_config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config.as_serializable_dict(), handle, sort_keys=False)
    with (paths["metadata"] / "resolved_config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config.as_serializable_dict(), handle, sort_keys=False)
    write_json(_experiment_metadata(config), paths["metadata"] / "environment.json")

    prepared = prepare_daily_series(config.data)
    prepared.frame.to_csv(paths["data"] / "prepared_daily.csv", index=True)
    data_summary = summarize_prepared_series(prepared)
    write_json(data_summary, paths["metadata"] / "data_summary.json")
    write_json(data_summary, paths["root"] / "data_audit.json")

    feature_dataset = build_feature_dataset(prepared.frame, config.features)
    split = chronological_split(feature_dataset.frame, config.split)
    threshold = fit_target_threshold(split.train["target_delta"], config.target.method)
    targets = {
        "train": apply_target_threshold(split.train, threshold),
        "validation": apply_target_threshold(split.validation, threshold),
        "test": apply_target_threshold(split.test, threshold),
    }
    if targets["train"].nunique() != 2:
        raise DataValidationError(
            "The training partition does not contain both target classes. "
            "Review the station, date range, or target threshold definition."
        )
    split_frames = {
        "train": split.train,
        "validation": split.validation,
        "test": split.test,
    }
    for name, frame in split_frames.items():
        _save_split_frame(
            frame,
            feature_dataset.feature_columns,
            targets[name],
            name,
            paths["data"] / f"features_{name}.csv",
        )
    split_summary = split.summary()
    n_supervised = len(feature_dataset.frame)
    train_boundary = int(np.floor(n_supervised * config.split.train_fraction))
    validation_boundary = int(
        np.floor(
            n_supervised
            * (config.split.train_fraction + config.split.validation_fraction)
        )
    )
    split_summary["purge"] = {
        "between_train_and_validation": int(
            (validation_boundary - train_boundary) - len(split.validation)
        ),
        "between_validation_and_test": int(
            (n_supervised - validation_boundary) - len(split.test)
        ),
    }
    split_summary["target"] = {
        "method": config.target.method,
        "threshold_ppm": threshold,
        "positive_fraction_train": float(targets["train"].mean()),
        "positive_fraction_validation": float(targets["validation"].mean()),
        "positive_fraction_test": float(targets["test"].mean()),
        "class_counts_train": {
            str(key): int(value) for key, value in targets["train"].value_counts().sort_index().items()
        },
        "class_counts_validation": {
            str(key): int(value)
            for key, value in targets["validation"].value_counts().sort_index().items()
        },
        "class_counts_test": {
            str(key): int(value) for key, value in targets["test"].value_counts().sort_index().items()
        },
        "imputed_targets_included": 0,
    }
    write_json(split_summary, paths["metadata"] / "split_summary.json")

    feature_columns = list(feature_dataset.feature_columns)
    x_train = split.train.loc[:, feature_columns]
    x_validation = split.validation.loc[:, feature_columns]
    x_test = split.test.loc[:, feature_columns]

    binarizer = TrainingQuantileBinarizer(config.binarization.quantiles)
    x_train_binary = binarizer.fit_transform(x_train)
    x_validation_binary = binarizer.transform(x_validation)
    x_test_binary = binarizer.transform(x_test)
    binarization_manifest = binarizer.manifest()
    write_json(binarization_manifest, paths["metadata"] / "binarization_manifest.json")
    x_train_binary.to_csv(paths["data"] / "binary_train.csv", index=True)
    x_validation_binary.to_csv(paths["data"] / "binary_validation.csv", index=True)
    x_test_binary.to_csv(paths["data"] / "binary_test.csv", index=True)
    binary_audit_table, binary_audit_summary = build_binary_feature_audit(
        x_train,
        x_train_binary,
        x_validation_binary,
        x_test_binary,
        binarizer,
    )
    binary_audit_table.to_csv(paths["root"] / "binary_feature_audit.csv", index=False)
    write_json(binary_audit_summary, paths["root"] / "binary_feature_audit.json")

    baseline_result = fit_baselines(
        x_train,
        targets["train"],
        x_test,
        targets["test"],
        random_seed=config.project.random_seed,
        tree_depth=config.praxis.depth,
        random_forest_trees=config.baselines.random_forest_trees,
    )
    all_metrics = baseline_result.metrics.copy()
    all_metrics.to_csv(paths["tables"] / "model_performance.csv", index=False)
    requested_baselines = {
        "majority_class",
        "direction_persistence",
        "logistic_regression",
        "greedy_cart",
    }
    baseline_export = all_metrics.loc[all_metrics["model"].isin(requested_baselines)].copy()
    baseline_export.to_csv(paths["root"] / "baseline_results.csv", index=False)

    metrics_by_model = baseline_export.set_index("model")
    majority_balanced = float(metrics_by_model.loc["majority_class", "balanced_accuracy"])
    predictive_signal = any(
        float(metrics_by_model.loc[name, "balanced_accuracy"]) > majority_balanced + 0.05
        and float(metrics_by_model.loc[name, "mcc"]) > 0.10
        for name in ("logistic_regression", "greedy_cart")
        if name in metrics_by_model.index
    )
    both_classes = all(targets[name].nunique() == 2 for name in targets)
    hard_failures = []
    if min(len(split.train), len(split.validation), len(split.test)) < 100:
        hard_failures.append("at least one split has fewer than 100 samples")
    if not both_classes:
        hard_failures.append("at least one split does not contain both classes")
    if not predictive_signal:
        hard_failures.append("logistic regression and CART show no material signal beyond majority")
    cautions = []
    if data_summary["coverage_after_processing"] < 0.90:
        cautions.append("calendar coverage after preparation is below 90%")
    if data_summary["maximum_consecutive_missing_days"] > config.split.purge_gap_days:
        cautions.append("maximum missing-day run exceeds the 30-day feature/purge horizon")
    if hard_failures:
        readiness = "NOT READY"
    elif cautions:
        readiness = "READY WITH CAUTIONS"
    else:
        readiness = "READY FOR PRAXIS"

    summary: dict[str, Any] = {
        "status": "baselines_complete",
        "station_id": prepared.station_id,
        "output_dir": str(paths["root"]),
        "n_raw_features": len(feature_columns),
        "n_binary_features": x_train_binary.shape[1],
        "target_threshold_ppm": threshold,
        "praxis_requested": bool(config.praxis.enabled and not skip_praxis),
        "split_summary": split_summary,
        "baseline_results": baseline_export.to_dict(orient="records"),
        "readiness_assessment": {
            "decision": readiness,
            "both_classes_in_all_splits": both_classes,
            "predictive_signal_beyond_majority": predictive_signal,
            "hard_failures": hard_failures,
            "cautions": cautions,
        },
    }
    write_json(summary, paths["root"] / "pipeline_summary.json")
    if skip_praxis or not config.praxis.enabled:
        summary["praxis_status"] = "skipped"
        write_json(summary, paths["metadata"] / "run_summary.json")
        write_json(summary, paths["root"] / "pipeline_summary.json")
        return summary

    if config.analysis.run_mode == "controlled":
        praxis_summary = run_praxis_controlled_analysis(
            config=config,
            output_dir=paths["root"],
            x_train_binary=x_train_binary,
            x_validation_binary=x_validation_binary,
            x_test_binary=x_test_binary,
            split_train=split.train,
            split_validation=split.validation,
            split_test=split.test,
            y_train=targets["train"],
            y_validation=targets["validation"],
            y_test=targets["test"],
            prepared_daily=prepared.frame,
            feature_columns=feature_dataset.feature_columns,
            binarization_manifest=binarization_manifest,
            baseline_result=baseline_result,
            preexisting_cautions=cautions,
        )
    elif config.analysis.run_mode in {
        "formal",
        "formal_full",
        "mhd24_strict",
        "mhd24_formal",
        "pallas",
        "pallas_strict_qc",
    }:
        praxis_summary = run_praxis_formal_analysis(
            config=config,
            output_dir=paths["root"],
            x_train_binary=x_train_binary,
            x_validation_binary=x_validation_binary,
            x_test_binary=x_test_binary,
            split_train=split.train,
            split_validation=split.validation,
            split_test=split.test,
            y_train=targets["train"],
            y_validation=targets["validation"],
            y_test=targets["test"],
            prepared_daily=prepared.frame,
            feature_columns=feature_dataset.feature_columns,
            binarization_manifest=binarization_manifest,
            baseline_result=baseline_result,
            preexisting_cautions=cautions,
        )
    else:
        praxis_summary = run_praxis_smoke_analysis(
            config=config,
            output_dir=paths["root"],
            x_train_binary=x_train_binary,
            x_validation_binary=x_validation_binary,
            x_test_binary=x_test_binary,
            split_train=split.train,
            split_validation=split.validation,
            split_test=split.test,
            y_train=targets["train"],
            y_validation=targets["validation"],
            y_test=targets["test"],
            prepared_daily=prepared.frame,
            baseline_result=baseline_result,
            preexisting_cautions=cautions,
        )
    summary.update(
        {
            "status": "complete",
            "praxis_status": "complete",
            f"{config.analysis.run_mode}_test": praxis_summary,
        }
    )
    write_json(summary, paths["metadata"] / "run_summary.json")
    write_json(summary, paths["root"] / "pipeline_summary.json")
    return summary
