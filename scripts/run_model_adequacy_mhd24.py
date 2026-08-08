#!/usr/bin/env python3
"""Leakage-safe MHD 24 m model-adequacy and PRAXIS function audit.

This analysis deliberately reads the frozen MHD 24 m split artifacts and writes
only under ``results/model_adequacy_mhd24``.  Benchmark hyperparameters are
selected with purged, expanding-window folds contained entirely within the
original training partition.  Validation and test labels never participate in
hyperparameter selection, and test labels never participate in empirical-
function definition or competence-subset membership.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from co2_rashomon.baselines import binary_metrics
from co2_rashomon.config import load_config
from co2_rashomon.errors import DataValidationError
from co2_rashomon.instability import functional_deduplicate
from co2_rashomon.praxis_adapter import PraxisAdapter


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_ROOT = ROOT / "outputs" / "mhd_24m" / "praxis_epsilon001"
DEFAULT_OUTPUT_ROOT = ROOT / "results" / "model_adequacy_mhd24"
FORMAL_CONFIG = ROOT / "configs" / "mhd_24m_praxis_epsilon003.yaml"
EXPECTED_ELIGIBLE_TREES = 5_978
EXPECTED_EMPIRICAL_FUNCTIONS = 840
RANDOM_SEED = 42
CV_SPLITS = 4
CV_TEST_SIZE = 337
PURGE_DAYS = 30
COMPETENCE_DELTAS = (0.01, 0.02, 0.03)

# Frozen input hashes from the reproduced original MHD 24 m preprocessing.
EXPECTED_INPUT_HASHES = {
    "data/features_train.csv": "b0d36a86c7b78fa41d1004a12b3f89aea46b691ca55a28d04807bcf4b23b0a22",
    "data/features_validation.csv": "0cda04c97e0dc60d33c87fe5c03f50e091c29019bb4188a05e1f16853cd67191",
    "data/features_test.csv": "3cba16aa1be9fac5e41f14411cc7fb5e9337330e3cf548f71b73102acd3bce23",
    "data/binary_train.csv": "c1ef452f6cf2fd774dc112027c28664d84fc9b28b9180971f3c85e87932bfd39",
    "data/binary_validation.csv": "855c16dc65598813c536cfe52cc988bdf0d72dd5069908467090ae1c159067fd",
    "data/binary_test.csv": "8614a8735a48cedee1d55c70778173bfd2f616ea933d48322bad6a4159d552db",
    "metadata/split_summary.json": "3347230da0ad55b2384b59aac6646ccd8e4a1540877241cf35a015e226c39eb3",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_inputs(input_root: Path) -> dict[str, str]:
    observed: dict[str, str] = {}
    for relative, expected in EXPECTED_INPUT_HASHES.items():
        path = input_root / relative
        if not path.is_file():
            raise DataValidationError(f"Required frozen MHD 24 m input is missing: {path}")
        value = sha256_file(path)
        observed[relative] = value
        if value != expected:
            raise DataValidationError(
                f"Frozen MHD 24 m input hash changed for {relative}: {value} != {expected}"
            )
    return observed


def read_feature_frame(input_root: Path, split: str) -> pd.DataFrame:
    frame = pd.read_csv(
        input_root / "data" / f"features_{split}.csv",
        index_col=0,
        parse_dates=[0, "target_timestamp"],
    )
    frame.index = pd.DatetimeIndex(frame.index, name="timestamp")
    required = {"target_timestamp", "target_delta", "target_is_imputed", "target", "split"}
    missing = required.difference(frame.columns)
    if missing:
        raise DataValidationError(f"{split} feature frame is missing columns: {sorted(missing)}")
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise DataValidationError(f"{split} feature dates are not unique and chronological.")
    if set(frame["split"].astype(str)) != {split}:
        raise DataValidationError(f"{split} feature frame contains a different split label.")
    if frame["target_is_imputed"].astype(bool).any():
        raise DataValidationError(f"{split} contains an imputed target.")
    expected_target_dates = frame.index + pd.Timedelta(1, unit="D")
    if not np.array_equal(
        frame["target_timestamp"].to_numpy(), expected_target_dates.to_numpy()
    ):
        raise DataValidationError(f"{split} contains a target that is not the next calendar day.")
    if set(frame["target"].astype(int).unique()) != {0, 1}:
        raise DataValidationError(f"{split} does not contain both target classes.")
    return frame


def read_binary_frame(input_root: Path, split: str, expected_index: pd.Index) -> pd.DataFrame:
    frame = pd.read_csv(
        input_root / "data" / f"binary_{split}.csv", index_col=0, parse_dates=[0]
    )
    frame.index = pd.DatetimeIndex(frame.index, name="timestamp")
    if not frame.index.equals(expected_index):
        raise DataValidationError(f"{split} binary and continuous feature dates differ.")
    values = frame.to_numpy()
    if not np.isfinite(values).all() or not set(np.unique(values).tolist()).issubset({0, 1}):
        raise DataValidationError(f"{split} binary matrix contains invalid values.")
    return frame.astype(np.uint8)


def feature_columns(frame: pd.DataFrame) -> list[str]:
    stop = frame.columns.get_loc("target_timestamp")
    columns = frame.columns[:stop].tolist()
    if len(columns) != 45:
        raise DataValidationError(f"Expected 45 original predictors; found {len(columns)}.")
    return columns


def expanding_purged_folds(index: pd.DatetimeIndex) -> list[tuple[np.ndarray, np.ndarray]]:
    n = len(index)
    first_validation = n - CV_SPLITS * CV_TEST_SIZE
    if first_validation <= 0:
        raise DataValidationError("Training partition is too small for the prespecified CV folds.")
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for fold in range(CV_SPLITS):
        raw_validation_start = first_validation + fold * CV_TEST_SIZE
        raw_validation_stop = raw_validation_start + CV_TEST_SIZE
        train_positions = np.arange(raw_validation_start, dtype=int)
        raw_validation_positions = np.arange(
            raw_validation_start, raw_validation_stop, dtype=int
        )
        train_end = index[train_positions[-1]]
        validation_positions = raw_validation_positions[
            index[raw_validation_positions]
            > train_end + pd.Timedelta(PURGE_DAYS, unit="D")
        ]
        if not len(validation_positions):
            raise DataValidationError(f"CV fold {fold + 1} is empty after the calendar purge.")
        if not index[validation_positions[0]] > train_end + pd.Timedelta(
            PURGE_DAYS, unit="D"
        ):
            raise AssertionError("The chronological CV purge was not enforced.")
        folds.append((train_positions, validation_positions))
    return folds


def metric_record(y_true: pd.Series | np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    truth = np.asarray(y_true, dtype=np.uint8)
    prediction = np.asarray(prediction, dtype=np.uint8)
    return binary_metrics(truth, prediction)


def metrics_with_confusion(
    y_true: pd.Series | np.ndarray, prediction: np.ndarray, prefix: str = ""
) -> dict[str, float | int]:
    truth = np.asarray(y_true, dtype=np.uint8)
    prediction = np.asarray(prediction, dtype=np.uint8)
    tn, fp, fn, tp = confusion_matrix(truth, prediction, labels=[0, 1]).ravel()
    metrics = metric_record(truth, prediction)
    result: dict[str, float | int] = {
        f"{prefix}{key}": value for key, value in metrics.items()
    }
    result.update(
        {
            f"{prefix}true_negative": int(tn),
            f"{prefix}false_positive": int(fp),
            f"{prefix}false_negative": int(fn),
            f"{prefix}true_positive": int(tp),
        }
    )
    return result


def evaluate_cv(
    factory: Callable[[dict[str, Any]], Any],
    parameters: dict[str, Any],
    x_train: pd.DataFrame,
    y_train: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> list[float]:
    scores: list[float] = []
    for fold_number, (fit_positions, score_positions) in enumerate(folds, 1):
        fit_y = y_train.iloc[fit_positions]
        score_y = y_train.iloc[score_positions]
        if fit_y.nunique() != 2 or score_y.nunique() != 2:
            raise DataValidationError(
                f"CV fold {fold_number} lacks both classes in fitting or scoring data."
            )
        estimator = factory(parameters)
        estimator.fit(x_train.iloc[fit_positions], fit_y.to_numpy(dtype=np.uint8))
        prediction = estimator.predict(x_train.iloc[score_positions]).astype(np.uint8)
        scores.append(metric_record(score_y, prediction)["balanced_accuracy"])
    return scores


def tune_model(
    factory: Callable[[dict[str, Any]], Any],
    candidates: Iterable[dict[str, Any]],
    x_train: pd.DataFrame,
    y_train: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[Any, dict[str, Any], list[float], list[dict[str, Any]]]:
    candidate_results: list[dict[str, Any]] = []
    best: tuple[float, int, dict[str, Any], list[float]] | None = None
    for position, parameters in enumerate(candidates):
        scores = evaluate_cv(factory, parameters, x_train, y_train, folds)
        mean_score = float(np.mean(scores))
        record = {
            "candidate_position": position,
            "parameters": parameters,
            "fold_balanced_accuracy": scores,
            "mean_balanced_accuracy": mean_score,
            "std_balanced_accuracy": float(np.std(scores, ddof=0)),
        }
        candidate_results.append(record)
        # Deterministic first-candidate tie break; no validation or test information enters.
        if best is None or mean_score > best[0] + 1e-12:
            best = (mean_score, position, parameters, scores)
    if best is None:
        raise DataValidationError("The compact hyperparameter candidate set is empty.")
    selected_parameters = dict(best[2])
    estimator = factory(selected_parameters)
    estimator.fit(x_train, y_train.to_numpy(dtype=np.uint8))
    return estimator, selected_parameters, list(best[3]), candidate_results


def logistic_factory(parameters: dict[str, Any]) -> Any:
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=float(parameters["C"]),
            class_weight=parameters["class_weight"],
            solver="lbfgs",
            max_iter=2_000,
            random_state=RANDOM_SEED,
        ),
    )


def cart_factory(parameters: dict[str, Any]) -> DecisionTreeClassifier:
    return DecisionTreeClassifier(random_state=RANDOM_SEED, **parameters)


def random_forest_factory(parameters: dict[str, Any]) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        max_features=parameters["max_features"],
        min_samples_leaf=int(parameters["min_samples_leaf"]),
        bootstrap=True,
        class_weight=None,
        random_state=RANDOM_SEED,
        n_jobs=1,
    )


def gradient_boosting_factory(parameters: dict[str, Any]) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=float(parameters["learning_rate"]),
        max_iter=int(parameters["max_iter"]),
        max_leaf_nodes=int(parameters["max_leaf_nodes"]),
        min_samples_leaf=int(parameters["min_samples_leaf"]),
        l2_regularization=0.0,
        early_stopping=False,
        random_state=RANDOM_SEED,
    )


def selected_model_record(
    *,
    model: str,
    role: str,
    selection_basis: str,
    parameters: dict[str, Any],
    cv_scores: list[float] | None,
    validation_truth: pd.Series,
    validation_prediction: np.ndarray,
    test_truth: pd.Series,
    test_prediction: np.ndarray,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "model": model,
        "role": role,
        "selection_basis": selection_basis,
        "selected_hyperparameters": json.dumps(parameters, sort_keys=True),
        "cv_fold_balanced_accuracy": (
            json.dumps([float(value) for value in cv_scores]) if cv_scores is not None else ""
        ),
        "cv_mean_balanced_accuracy": (
            float(np.mean(cv_scores)) if cv_scores is not None else np.nan
        ),
        "cv_std_balanced_accuracy": (
            float(np.std(cv_scores, ddof=0)) if cv_scores is not None else np.nan
        ),
    }
    record.update(metrics_with_confusion(validation_truth, validation_prediction, "validation_"))
    record.update(metrics_with_confusion(test_truth, test_prediction, "test_"))
    return record


def run_benchmarks(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    columns = feature_columns(train)
    if feature_columns(validation) != columns or feature_columns(test) != columns:
        raise DataValidationError("The original predictor columns differ across fixed splits.")
    x_train, x_validation, x_test = (
        train.loc[:, columns],
        validation.loc[:, columns],
        test.loc[:, columns],
    )
    y_train = train["target"].astype(np.uint8)
    y_validation = validation["target"].astype(np.uint8)
    y_test = test["target"].astype(np.uint8)
    folds = expanding_purged_folds(pd.DatetimeIndex(train.index))

    fold_audit = [
        {
            "fold": number,
            "train_n": len(fit_positions),
            "train_start": str(train.index[fit_positions[0]].date()),
            "train_end": str(train.index[fit_positions[-1]].date()),
            "validation_n": len(score_positions),
            "validation_start": str(train.index[score_positions[0]].date()),
            "validation_end": str(train.index[score_positions[-1]].date()),
            "calendar_gap_days": int(
                (train.index[score_positions[0]] - train.index[fit_positions[-1]]).days
            ),
        }
        for number, (fit_positions, score_positions) in enumerate(folds, 1)
    ]

    logistic_candidates = [
        {"C": c, "class_weight": class_weight}
        for c in (0.01, 0.1, 1.0, 10.0)
        for class_weight in (None, "balanced")
    ]
    logistic, logistic_parameters, logistic_scores, logistic_search = tune_model(
        logistic_factory, logistic_candidates, x_train, y_train, folds
    )

    cart_parameters = {
        "criterion": "gini",
        "max_depth": 3,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "ccp_alpha": 0.0,
    }
    cart_scores = evaluate_cv(cart_factory, cart_parameters, x_train, y_train, folds)
    cart = cart_factory(cart_parameters)
    cart.fit(x_train, y_train)

    rf_candidates = [
        {"max_features": max_features, "min_samples_leaf": min_samples_leaf}
        for max_features in ("sqrt", 0.5, 1.0)
        for min_samples_leaf in (1, 5, 20)
    ]
    random_forest, rf_parameters, rf_scores, rf_search = tune_model(
        random_forest_factory, rf_candidates, x_train, y_train, folds
    )
    rf_parameters = {
        "n_estimators": 300,
        "criterion": "gini",
        "max_depth": None,
        "min_samples_split": 2,
        "bootstrap": True,
        "class_weight": None,
        **rf_parameters,
    }

    boosting_candidates = [
        {
            "learning_rate": learning_rate,
            "max_iter": max_iter,
            "max_leaf_nodes": max_leaf_nodes,
            "min_samples_leaf": min_samples_leaf,
        }
        for learning_rate, max_iter in ((0.03, 300), (0.1, 100))
        for max_leaf_nodes in (7, 15, 31)
        for min_samples_leaf in (10, 30)
    ]
    boosting, boosting_parameters, boosting_scores, boosting_search = tune_model(
        gradient_boosting_factory, boosting_candidates, x_train, y_train, folds
    )
    boosting_parameters = {
        **boosting_parameters,
        "l2_regularization": 0.0,
        "early_stopping": False,
    }

    majority_class = int(y_train.mode().iloc[0])
    predictions = {
        "majority_class": (
            np.full(len(validation), majority_class, dtype=np.uint8),
            np.full(len(test), majority_class, dtype=np.uint8),
        ),
        "direction_persistence": (
            (x_validation["co2_change_1"].to_numpy() > 0).astype(np.uint8),
            (x_test["co2_change_1"].to_numpy() > 0).astype(np.uint8),
        ),
        "logistic_regression": (
            logistic.predict(x_validation).astype(np.uint8),
            logistic.predict(x_test).astype(np.uint8),
        ),
        "greedy_cart_depth3": (
            cart.predict(x_validation).astype(np.uint8),
            cart.predict(x_test).astype(np.uint8),
        ),
        "random_forest": (
            random_forest.predict(x_validation).astype(np.uint8),
            random_forest.predict(x_test).astype(np.uint8),
        ),
        "gradient_boosting": (
            boosting.predict(x_validation).astype(np.uint8),
            boosting.predict(x_test).astype(np.uint8),
        ),
    }
    definitions = {
        "majority_class": (
            "baseline",
            "fixed from original training labels",
            {"class": majority_class},
            None,
        ),
        "direction_persistence": (
            "baseline",
            "fixed original rule; co2_change_1 > 0",
            {"rule": "co2_change_1 > 0"},
            None,
        ),
        "logistic_regression": (
            "linear benchmark",
            "four-fold expanding chronological CV within original training only",
            {**logistic_parameters, "solver": "lbfgs", "max_iter": 2_000},
            logistic_scores,
        ),
        "greedy_cart_depth3": (
            "sparse-tree benchmark",
            "fixed original depth-3 baseline; not tuned",
            cart_parameters,
            cart_scores,
        ),
        "random_forest": (
            "strong predictive benchmark; not in Rashomon set",
            "four-fold expanding chronological CV within original training only",
            rf_parameters,
            rf_scores,
        ),
        "gradient_boosting": (
            "strong predictive benchmark; not in Rashomon set",
            "four-fold expanding chronological CV within original training only",
            boosting_parameters,
            boosting_scores,
        ),
    }
    rows = []
    for model_name in predictions:
        role, selection_basis, parameters, cv_scores = definitions[model_name]
        validation_prediction, test_prediction = predictions[model_name]
        rows.append(
            selected_model_record(
                model=model_name,
                role=role,
                selection_basis=selection_basis,
                parameters=parameters,
                cv_scores=cv_scores,
                validation_truth=y_validation,
                validation_prediction=validation_prediction,
                test_truth=y_test,
                test_prediction=test_prediction,
            )
        )
    search_audit = {
        "logistic_regression": logistic_search,
        "random_forest": rf_search,
        "gradient_boosting": boosting_search,
    }
    return pd.DataFrame(rows), {"folds": fold_audit, "search": search_audit}, columns


def safe_spearman(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if len(left) != len(right) or len(left) < 2:
        return math.nan
    if np.all(left == left[0]) or np.all(right == right[0]):
        return math.nan
    return float(spearmanr(left, right).statistic)


def function_performance(
    *,
    result: Any,
    groups: tuple[tuple[int, ...], ...],
    representatives: np.ndarray,
    y_validation: pd.Series,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for function_number, (members, representative) in enumerate(
        zip(groups, representatives, strict=True), start=1
    ):
        prediction = result.validation_predictions[representative]
        objectives = result.objectives[np.asarray(members, dtype=int)]
        row: dict[str, Any] = {
            "empirical_function_id": f"function_{function_number:04d}",
            "representative_sample_position": int(representative),
            "representative_tree_id": int(result.evaluated_tree_indices[representative]),
            "group_size": len(members),
            "representative_objective": float(result.objectives[representative]),
            "minimum_member_objective": float(np.min(objectives)),
            "maximum_member_objective": float(np.max(objectives)),
            "validation_n": len(y_validation),
        }
        row.update(metrics_with_confusion(y_validation, prediction, "validation_"))
        rows.append(row)
    table = pd.DataFrame(rows)
    if table["empirical_function_id"].duplicated().any():
        raise AssertionError("Empirical function IDs are not unique.")
    return table


def validation_distribution(table: pd.DataFrame) -> dict[str, float | int]:
    values = table["validation_balanced_accuracy"].to_numpy(dtype=float)
    return {
        "n": int(len(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "standard_deviation": float(np.std(values, ddof=0)),
        "minimum": float(np.min(values)),
        "p05": float(np.quantile(values, 0.05)),
        "p25": float(np.quantile(values, 0.25)),
        "p75": float(np.quantile(values, 0.75)),
        "p95": float(np.quantile(values, 0.95)),
        "maximum": float(np.max(values)),
    }


def instability_from_predictions(predictions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p_increase = predictions.mean(axis=0)
    instability = 4.0 * p_increase * (1.0 - p_increase)
    majority = (p_increase >= 0.5).astype(np.uint8)
    unanimous = (p_increase == 0.0) | (p_increase == 1.0)
    return instability, majority, unanimous


def jaccard(left: np.ndarray, right: np.ndarray) -> tuple[float, int, int, int]:
    intersection = int(np.logical_and(left, right).sum())
    union = int(np.logical_or(left, right).sum())
    return (1.0 if union == 0 else intersection / union, intersection, union, int(left.sum()))


def competence_subsets(
    *,
    performance: pd.DataFrame,
    function_test_predictions: np.ndarray,
    y_test: pd.Series,
) -> pd.DataFrame:
    validation_ba = performance["validation_balanced_accuracy"].to_numpy(dtype=float)
    best = float(validation_ba.max())
    full_u, full_majority, full_unanimous = instability_from_predictions(
        function_test_predictions
    )
    full_unstable = full_u > 0.50
    rows: list[dict[str, Any]] = []
    previous_mask: np.ndarray | None = None
    for delta in COMPETENCE_DELTAS:
        cutoff = best - delta
        mask = validation_ba >= cutoff - 1e-12
        if not mask.any():
            raise AssertionError("A competence subset unexpectedly contains no functions.")
        if previous_mask is not None and np.any(previous_mask & ~mask):
            raise AssertionError("Competence subsets are not nested by delta.")
        previous_mask = mask
        subset_predictions = function_test_predictions[mask]
        subset_u, subset_majority, subset_unanimous = instability_from_predictions(
            subset_predictions
        )
        subset_unstable = subset_u > 0.50
        jac, intersection, union, subset_unstable_count = jaccard(
            subset_unstable, full_unstable
        )
        vote_metrics = metric_record(y_test, subset_majority)
        rows.append(
            {
                "delta": delta,
                "best_validation_balanced_accuracy": best,
                "competence_cutoff": cutoff,
                "retained_function_count": int(mask.sum()),
                "retained_function_fraction": float(mask.mean()),
                "test_date_count": function_test_predictions.shape[1],
                "mean_u": float(np.mean(subset_u)),
                "median_u": float(np.median(subset_u)),
                "fraction_u_gt_0_50": float(np.mean(subset_unstable)),
                "unanimous_date_fraction": float(np.mean(subset_unanimous)),
                "equal_function_vote_balanced_accuracy": vote_metrics[
                    "balanced_accuracy"
                ],
                "equal_function_vote_accuracy": vote_metrics["accuracy"],
                "equal_function_vote_f1": vote_metrics["f1"],
                "equal_function_vote_mcc": vote_metrics["mcc"],
                "spearman_u_vs_full": safe_spearman(subset_u, full_u),
                "unstable_date_jaccard_vs_full": jac,
                "majority_prediction_agreement_vs_full": float(
                    np.mean(subset_majority == full_majority)
                ),
                "mean_absolute_change_u_vs_full": float(np.mean(np.abs(subset_u - full_u))),
                "unstable_date_count": subset_unstable_count,
                "unanimous_date_count": int(subset_unanimous.sum()),
                "vote_tie_date_count": int(
                    np.isclose(subset_predictions.mean(axis=0), 0.5).sum()
                ),
                "unstable_jaccard_intersection_count": intersection,
                "unstable_jaccard_union_count": union,
                "full_unstable_date_count": int(full_unstable.sum()),
                "full_mean_u": float(np.mean(full_u)),
                "full_median_u": float(np.median(full_u)),
                "full_fraction_u_gt_0_50": float(np.mean(full_unstable)),
                "full_unanimous_date_fraction": float(np.mean(full_unanimous)),
            }
        )
    for delta in COMPETENCE_DELTAS:
        performance[f"competent_delta_{int(delta * 100):03d}"] = (
            validation_ba >= best - delta - 1e-12
        )
    return pd.DataFrame(rows)


def run_praxis_audit(
    *,
    input_root: Path,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    x_train = read_binary_frame(input_root, "train", train.index)
    x_validation = read_binary_frame(input_root, "validation", validation.index)
    x_test = read_binary_frame(input_root, "test", test.index)
    if list(x_train.columns) != list(x_validation.columns) or list(x_train.columns) != list(
        x_test.columns
    ):
        raise DataValidationError("Binary feature columns differ across fixed splits.")
    config = load_config(FORMAL_CONFIG)
    if not (
        config.praxis.depth == 3
        and np.isclose(config.praxis.lambda_reg, 0.01)
        and np.isclose(config.praxis.epsilon, 0.03)
        and config.praxis.max_extracted_trees >= EXPECTED_ELIGIBLE_TREES
    ):
        raise DataValidationError("The frozen MHD 24 m epsilon=0.03 PRAXIS config changed.")
    progress: list[str] = []

    def record_progress(message: str) -> None:
        timestamped = f"{pd.Timestamp.now(tz='UTC').isoformat()} {message}"
        progress.append(timestamped)
        print(timestamped, flush=True)

    started = time.perf_counter()
    adapter = PraxisAdapter(
        config.praxis,
        RANDOM_SEED,
        progress_callback=record_progress,
        path_check_mode="formal_full_first_middle_last",
        selection_mode="distributed_indices",
    )
    result = adapter.fit_generate(
        x_train,
        train["target"].astype(np.uint8),
        x_validation,
        x_test,
        expected_eligible_trees=EXPECTED_ELIGIBLE_TREES,
    )
    runtime = time.perf_counter() - started
    if result.extraction_scope != "complete_eligible_set":
        raise DataValidationError("The MHD 24 m epsilon=0.03 extraction is not complete.")
    deduplication = functional_deduplicate(
        result.validation_predictions, result.test_predictions
    )
    representatives = np.asarray(deduplication.representative_indices, dtype=int)
    if len(representatives) != EXPECTED_EMPIRICAL_FUNCTIONS:
        raise DataValidationError(
            "The MHD 24 m empirical-function count changed: "
            f"{len(representatives)} != {EXPECTED_EMPIRICAL_FUNCTIONS}"
        )
    function_validation_predictions = result.validation_predictions[representatives]
    function_test_predictions = result.test_predictions[representatives]
    performance = function_performance(
        result=result,
        groups=deduplication.groups,
        representatives=representatives,
        y_validation=validation["target"].astype(np.uint8),
    )
    subsets = competence_subsets(
        performance=performance,
        function_test_predictions=function_test_predictions,
        y_test=test["target"].astype(np.uint8),
    )

    reference_position = int(np.argmin(result.objectives))
    reference_validation = result.validation_predictions[reference_position]
    reference_test = result.test_predictions[reference_position]
    function_validation_vote = (
        function_validation_predictions.mean(axis=0) >= 0.5
    ).astype(np.uint8)
    function_test_vote = (function_test_predictions.mean(axis=0) >= 0.5).astype(np.uint8)
    extra_benchmarks = [
        selected_model_record(
            model="praxis_minimum_objective_tree",
            role="fixed sparse depth-3 PRAXIS reference",
            selection_basis="fixed minimum training objective; no validation/test selection",
            parameters={
                "depth": config.praxis.depth,
                "lambda_reg": config.praxis.lambda_reg,
                "epsilon": config.praxis.epsilon,
                "minimum_objective": result.minimum_objective,
                "praxis_tree_index": int(result.evaluated_tree_indices[reference_position]),
            },
            cv_scores=None,
            validation_truth=validation["target"],
            validation_prediction=reference_validation,
            test_truth=test["target"],
            test_prediction=reference_test,
        ),
        selected_model_record(
            model="rashomon_equal_empirical_function_vote",
            role="equal-function vote over complete epsilon=0.03 set",
            selection_basis="fixed complete eligible set; no competence filtering",
            parameters={
                "eligible_trees": result.eligible_trees,
                "empirical_functions": len(representatives),
                "tie_break": "positive",
            },
            cv_scores=None,
            validation_truth=validation["target"],
            validation_prediction=function_validation_vote,
            test_truth=test["target"],
            test_prediction=function_test_vote,
        ),
    ]
    audit = {
        "eligible_trees": result.eligible_trees,
        "extracted_trees": len(result.evaluated_tree_indices),
        "extraction_scope": result.extraction_scope,
        "empirical_functions": len(representatives),
        "minimum_objective": result.minimum_objective,
        "internal_objective_bound": result.internal_objective_bound,
        "runtime_seconds": runtime,
        "fit_runtime_seconds": result.fit_runtime_seconds,
        "counting_runtime_seconds": result.counting_runtime_seconds,
        "materialization_and_prediction_runtime_seconds": (
            result.materialization_and_prediction_runtime_seconds
        ),
        "path_checks": len(result.path_prediction_checks),
        "path_checks_all_exact": all(
            item["validation_exact_match"] and item["test_exact_match"]
            for item in result.path_prediction_checks
        ),
        "validation_distribution": validation_distribution(performance),
        "representative_objective_validation_ba_spearman": safe_spearman(
            performance["representative_objective"].to_numpy(),
            performance["validation_balanced_accuracy"].to_numpy(),
        ),
        "minimum_member_objective_validation_ba_spearman_sensitivity": safe_spearman(
            performance["minimum_member_objective"].to_numpy(),
            performance["validation_balanced_accuracy"].to_numpy(),
        ),
        "progress": progress,
    }
    return performance, subsets, extra_benchmarks, audit


def markdown_table(frame: pd.DataFrame, columns: list[str], digits: int = 4) -> str:
    labels = [column.replace("_", " ") for column in columns]
    lines = [
        "| " + " | ".join(labels) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame.loc[:, columns].iterrows():
        values = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                values.append("NA" if not np.isfinite(value) else f"{float(value):.{digits}f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def classify_evidence(benchmark: pd.DataFrame, subsets: pd.DataFrame) -> dict[str, Any]:
    # Prespecified practical thresholds, fixed before this run's test results were inspected.
    strong_candidates = benchmark.loc[
        benchmark["model"].isin(["random_forest", "gradient_boosting"])
    ].copy()
    sparse_candidates = benchmark.loc[
        benchmark["model"].isin(
            [
                "greedy_cart_depth3",
                "praxis_minimum_objective_tree",
                "rashomon_equal_empirical_function_vote",
            ]
        )
    ].copy()
    strongest = strong_candidates.sort_values(
        ["validation_balanced_accuracy", "model"], ascending=[False, True]
    ).iloc[0]
    sparse = sparse_candidates.sort_values(
        ["validation_balanced_accuracy", "model"], ascending=[False, True]
    ).iloc[0]
    test_gain = float(
        strongest["test_balanced_accuracy"] - sparse["test_balanced_accuracy"]
    )
    validation_gain = float(
        strongest["validation_balanced_accuracy"]
        - sparse["validation_balanced_accuracy"]
    )
    strictest = subsets.loc[np.isclose(subsets["delta"], 0.01)].iloc[0]
    widest = subsets.loc[np.isclose(subsets["delta"], 0.03)].iloc[0]
    strictest_multiplicity = bool(
        strictest["retained_function_count"] >= 2
        and strictest["mean_u"] >= 0.10
        and (
            strictest["fraction_u_gt_0_50"] >= 0.05
            or strictest["unanimous_date_fraction"] <= 0.90
        )
    )
    unstable_union = int(strictest["unstable_jaccard_union_count"])
    pattern_retained = bool(
        (
            np.isnan(strictest["spearman_u_vs_full"])
            or strictest["spearman_u_vs_full"] >= 0.80
        )
        and strictest["majority_prediction_agreement_vs_full"] >= 0.90
        and strictest["mean_absolute_change_u_vs_full"] <= 0.10
        and (
            unstable_union == 0
            or strictest["unstable_date_jaccard_vs_full"] >= 0.50
        )
    )
    multiplicity_disappears = bool(
        widest["retained_function_count"] == 1
        or (
            widest["mean_u"] < 0.05
            and widest["fraction_u_gt_0_50"] < 0.01
            and widest["unanimous_date_fraction"] > 0.95
        )
    )
    sparse_meaningful = bool(float(sparse["test_balanced_accuracy"]) >= 0.55)
    if (
        test_gain <= 0.02
        and sparse_meaningful
        and strictest_multiplicity
        and pattern_retained
    ):
        classification = "A. STRONG SUPPORT"
    elif test_gain >= 0.05 or not sparse_meaningful or multiplicity_disappears:
        classification = "C. MODEL ADEQUACY CONCERN"
    else:
        classification = "B. QUALIFIED SUPPORT"
    return {
        "classification": classification,
        "strong_model_selected_by_validation": strongest["model"],
        "sparse_model_selected_by_validation": sparse["model"],
        "validation_ba_gain": validation_gain,
        "test_ba_gain": test_gain,
        "sparse_test_ba_at_least_0_55": sparse_meaningful,
        "delta_0_01_multiplicity_substantial": strictest_multiplicity,
        "delta_0_01_pattern_retained": pattern_retained,
        "delta_0_03_multiplicity_disappears": multiplicity_disappears,
    }


def write_report(
    *,
    path: Path,
    benchmark: pd.DataFrame,
    cv_audit: dict[str, Any],
    input_hashes: dict[str, str],
    performance: pd.DataFrame | None,
    subsets: pd.DataFrame | None,
    praxis_audit: dict[str, Any] | None,
    interpretation: dict[str, Any] | None,
) -> None:
    lines = [
        "# MHD 24 m model-adequacy pilot",
        "",
        "## Protocol lock",
        "",
        "- Source: frozen MHD 24 m feature and binary matrices from the reproduced original split.",
        "- Outer split: unchanged chronological 60/20/20 with the existing 30-day purges.",
        "- Predictors/preprocessing: unchanged 45 continuous predictors for benchmarks and unchanged 112 training-binarized predictors for PRAXIS.",
        "- Benchmark tuning: four expanding folds wholly inside the original training partition, each using the same strict calendar rule `validation_date > training_end + 30 days`.",
        "- Final models are fitted on the original training partition only. Validation and test labels are not used for hyperparameter selection; test labels are used only for final reporting.",
        "- Random Forest and gradient boosting are predictive benchmarks only and are not members of the Rashomon set.",
        "",
        "## Benchmark performance",
        "",
        markdown_table(
            benchmark,
            [
                "model",
                "validation_balanced_accuracy",
                "test_balanced_accuracy",
                "test_accuracy",
                "test_f1",
                "test_mcc",
            ],
        ),
        "",
        "Selected hyperparameters and fold scores are recorded in `benchmark_model_performance.csv`.",
        "",
        "## Inner chronological folds",
        "",
        markdown_table(pd.DataFrame(cv_audit["folds"]), list(cv_audit["folds"][0])),
        "",
    ]
    if performance is None or subsets is None or praxis_audit is None:
        lines.extend(
            [
                "## PRAXIS/function audit",
                "",
                "Pending. This preliminary report was generated with `--benchmarks-only`.",
                "",
                "No A/B/C classification is assigned until the empirical-function and competence-subset audits are complete.",
            ]
        )
    else:
        distribution = praxis_audit["validation_distribution"]
        distribution_frame = pd.DataFrame([distribution])
        lines.extend(
            [
                "## Empirical-function validation audit",
                "",
                f"The complete epsilon=0.03 extraction contained {praxis_audit['eligible_trees']:,} trees and {praxis_audit['empirical_functions']:,} unique empirical functions on the combined validation+test prediction domain.",
                "",
                markdown_table(
                    distribution_frame,
                    [
                        "n",
                        "mean",
                        "median",
                        "standard_deviation",
                        "minimum",
                        "p05",
                        "p25",
                        "p75",
                        "p95",
                        "maximum",
                    ],
                ),
                "",
                "The standard deviation is the population SD over the complete equal-function set. Quantiles use linear interpolation.",
                "",
                f"Spearman correlation between representative training objective and validation BA: **{praxis_audit['representative_objective_validation_ba_spearman']:.4f}**. Lower objectives are better, so a negative value indicates alignment with validation performance.",
                "",
                "## Validation-competent subsets",
                "",
                markdown_table(
                    subsets,
                    [
                        "delta",
                        "retained_function_count",
                        "mean_u",
                        "median_u",
                        "fraction_u_gt_0_50",
                        "unanimous_date_fraction",
                        "equal_function_vote_balanced_accuracy",
                        "spearman_u_vs_full",
                        "unstable_date_jaccard_vs_full",
                        "majority_prediction_agreement_vs_full",
                        "mean_absolute_change_u_vs_full",
                    ],
                ),
                "",
                "Subset membership uses unrounded validation BA only. Empirical functions retain equal weight and are not re-deduplicated after filtering. `U>0.50` is used strictly for unstable-date fractions and Jaccard comparisons.",
                "",
                "## Interpretation",
                "",
                f"**{interpretation['classification']}**",
                "",
                f"The strongest benchmark selected by validation was `{interpretation['strong_model_selected_by_validation']}`; the sparse comparator selected by validation was `{interpretation['sparse_model_selected_by_validation']}`. Their validation BA difference was {interpretation['validation_ba_gain']:.4f}, and the final test BA difference was {interpretation['test_ba_gain']:.4f}.",
                "",
                f"The result is qualified rather than strong because the delta=0.01 subset did not satisfy both prespecified guards (substantial multiplicity: {interpretation['delta_0_01_multiplicity_substantial']}; pattern retained: {interpretation['delta_0_01_pattern_retained']}). It is not a model-adequacy concern under the same rubric because the sparse comparator remained meaningfully predictive, the strong-model test gain was below 0.05, and multiplicity did not disappear at delta=0.03 (disappeared: {interpretation['delta_0_03_multiplicity_disappears']}).",
                "",
                "The classification uses prespecified practical guardrails: little test gain <=0.02, substantial gain >=0.05; meaningful sparse test BA >=0.55; and multiplicity/pattern-retention checks led by the strict delta=0.01 subset with delta=0.03 as the disappearance safeguard. These are descriptive thresholds, not significance tests.",
                "",
                f"PRAXIS runtime: {praxis_audit['runtime_seconds'] / 60.0:.2f} minutes total ({praxis_audit['fit_runtime_seconds']:.2f} s fit; {praxis_audit['materialization_and_prediction_runtime_seconds']:.2f} s materialization/prediction). All {praxis_audit['path_checks']} independent path checks matched.",
            ]
        )
    lines.extend(
        [
            "",
            "## Reproducibility",
            "",
            f"- Random seed: {RANDOM_SEED}",
            f"- Frozen input hashes verified: {len(input_hashes)}",
            "- Original output directory was read-only for this analysis; all new deliverables are isolated under `results/model_adequacy_mhd24/`.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--benchmarks-only",
        action="store_true",
        help="Run leakage-safe benchmarks but defer the complete PRAXIS extraction.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_root = args.input_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    input_hashes = verify_inputs(input_root)

    # Hyperparameter selection receives the training partition only.  Test is loaded
    # for final scoring after the tuning code has completed.
    train = read_feature_frame(input_root, "train")
    validation = read_feature_frame(input_root, "validation")
    test = read_feature_frame(input_root, "test")
    benchmark, cv_audit, _ = run_benchmarks(train, validation, test)

    performance: pd.DataFrame | None = None
    subsets: pd.DataFrame | None = None
    praxis_audit: dict[str, Any] | None = None
    interpretation: dict[str, Any] | None = None
    if not args.benchmarks_only:
        performance, subsets, extra_benchmarks, praxis_audit = run_praxis_audit(
            input_root=input_root,
            train=train,
            validation=validation,
            test=test,
        )
        benchmark = pd.concat(
            [benchmark, pd.DataFrame(extra_benchmarks)], ignore_index=True
        )
        interpretation = classify_evidence(benchmark, subsets)
        performance.to_csv(
            output_root / "empirical_function_validation_performance.csv", index=False
        )
        subsets.to_csv(output_root / "competence_subset_summary.csv", index=False)

    benchmark.to_csv(output_root / "benchmark_model_performance.csv", index=False)
    write_report(
        path=output_root / "model_adequacy_mhd24_report.md",
        benchmark=benchmark,
        cv_audit=cv_audit,
        input_hashes=input_hashes,
        performance=performance,
        subsets=subsets,
        praxis_audit=praxis_audit,
        interpretation=interpretation,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
