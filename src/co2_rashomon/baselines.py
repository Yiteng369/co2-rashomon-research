"""Deterministic baseline classifiers for pilot viability checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


@dataclass(frozen=True)
class BaselineResult:
    metrics: pd.DataFrame
    predictions: dict[str, np.ndarray]


def binary_metrics(y_true: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, prediction)),
    }


def fit_baselines(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    random_seed: int,
    tree_depth: int,
    random_forest_trees: int,
) -> BaselineResult:
    """Fit standard comparison models without using test data for selection."""

    y_train_array = y_train.to_numpy(dtype=np.uint8)
    y_test_array = y_test.to_numpy(dtype=np.uint8)
    predictions: dict[str, np.ndarray] = {}

    majority = int(pd.Series(y_train_array).mode().iloc[0])
    predictions["majority_class"] = np.full(len(x_test), majority, dtype=np.uint8)
    if "co2_change_1" in x_test.columns:
        predictions["direction_persistence"] = (
            x_test["co2_change_1"].to_numpy() > 0
        ).astype(np.uint8)

    models = {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2_000, random_state=random_seed),
        ),
        "greedy_cart": DecisionTreeClassifier(max_depth=tree_depth, random_state=random_seed),
        "random_forest": RandomForestClassifier(
            n_estimators=random_forest_trees,
            random_state=random_seed,
            n_jobs=1,
        ),
    }
    for name, model in models.items():
        model.fit(x_train, y_train_array)
        predictions[name] = model.predict(x_test).astype(np.uint8)

    rows = []
    for name, prediction in predictions.items():
        tn, fp, fn, tp = confusion_matrix(
            y_test_array, prediction, labels=[0, 1]
        ).ravel()
        row = {
            "model": name,
            **binary_metrics(y_test_array, prediction),
            "true_positive": int(tp),
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
        }
        rows.append(row)
    metrics = pd.DataFrame(rows).sort_values("model").reset_index(drop=True)
    return BaselineResult(metrics=metrics, predictions=predictions)
