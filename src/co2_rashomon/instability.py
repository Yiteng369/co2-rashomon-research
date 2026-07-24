"""Functional deduplication and point-level predictive multiplicity metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .errors import DataValidationError


@dataclass(frozen=True)
class FunctionalDeduplication:
    representative_indices: tuple[int, ...]
    group_sizes: tuple[int, ...]
    groups: tuple[tuple[int, ...], ...]


def functional_deduplicate(*prediction_matrices: np.ndarray) -> FunctionalDeduplication:
    """Group trees with identical predictions on every supplied feature matrix."""

    if not prediction_matrices:
        raise DataValidationError("At least one prediction matrix is required.")
    if any(matrix.ndim != 2 for matrix in prediction_matrices):
        raise DataValidationError("Prediction matrices must have shape (models, samples).")
    model_counts = {matrix.shape[0] for matrix in prediction_matrices}
    if len(model_counts) != 1:
        raise DataValidationError("All prediction matrices must contain the same models.")
    signatures = np.concatenate(prediction_matrices, axis=1)
    groups: dict[bytes, list[int]] = {}
    for index, signature in enumerate(signatures):
        groups.setdefault(np.ascontiguousarray(signature).tobytes(), []).append(index)
    representatives = tuple(indices[0] for indices in groups.values())
    sizes = tuple(len(indices) for indices in groups.values())
    memberships = tuple(tuple(indices) for indices in groups.values())
    return FunctionalDeduplication(representatives, sizes, memberships)


def point_instability(
    predictions: np.ndarray,
    y_true: pd.Series,
    *,
    threshold: float,
    timestamps: pd.Index,
) -> pd.DataFrame:
    """Calculate vote share, disagreement, correctness, and point type."""

    if predictions.ndim != 2 or predictions.shape[0] < 1:
        raise DataValidationError("Predictions must contain at least one model.")
    if predictions.shape[1] != len(y_true) or len(y_true) != len(timestamps):
        raise DataValidationError("Prediction, target, and timestamp lengths do not match.")
    if not set(np.unique(predictions).tolist()).issubset({0, 1}):
        raise DataValidationError("Point instability requires binary predictions.")

    truth = y_true.to_numpy(dtype=np.uint8)
    p_positive = predictions.mean(axis=0)
    instability = 4.0 * p_positive * (1.0 - p_positive)
    majority = (p_positive >= 0.5).astype(np.uint8)
    correct_ratio = (predictions == truth[np.newaxis, :]).mean(axis=0)
    is_unstable = instability >= threshold
    majority_correct = majority == truth
    unanimous = (p_positive == 0.0) | (p_positive == 1.0)
    point_type = np.select(
        [
            ~is_unstable & majority_correct,
            ~is_unstable & ~majority_correct,
            is_unstable & majority_correct,
            is_unstable & ~majority_correct,
        ],
        [
            "stable_correct",
            "stable_incorrect",
            "unstable_majority_correct",
            "unstable_majority_incorrect",
        ],
        default="unknown",
    )
    return pd.DataFrame(
        {
            "true_class": truth,
            "majority_prediction": majority,
            "p_increase": p_positive,
            "instability": instability,
            "correct_model_ratio": correct_ratio,
            "majority_correct": majority_correct,
            "unanimous": unanimous,
            "is_unstable": is_unstable,
            "point_type": point_type,
        },
        index=pd.Index(timestamps, name="timestamp"),
    )


def summarize_instability(points: pd.DataFrame) -> dict[str, object]:
    return {
        "n_test_points": int(len(points)),
        "mean_instability": float(points["instability"].mean()),
        "median_instability": float(points["instability"].median()),
        "max_instability": float(points["instability"].max()),
        "unstable_points": int(points["is_unstable"].sum()),
        "unstable_fraction": float(points["is_unstable"].mean()),
        "majority_accuracy": float(
            (points["majority_prediction"] == points["true_class"]).mean()
        ),
        "point_type_counts": {
            str(key): int(value) for key, value in points["point_type"].value_counts().items()
        },
    }
