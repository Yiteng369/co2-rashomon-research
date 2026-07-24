"""Training-only quantile binarization for PRAXIS inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .errors import DataValidationError


@dataclass(frozen=True)
class BinaryFeatureSpec:
    output_feature: str
    source_feature: str
    kind: str
    threshold: float | None


class TrainingQuantileBinarizer:
    """Turn numeric features into binary tests fitted on training data only.

    Existing 0/1 columns pass through. Constant and training-duplicate binary
    columns are removed to keep the decision-tree search space compact.
    """

    def __init__(self, quantiles: tuple[float, ...]) -> None:
        self.quantiles = tuple(sorted(set(float(value) for value in quantiles)))
        self.specs_: tuple[BinaryFeatureSpec, ...] | None = None
        self.removed_: list[dict[str, str]] = []

    @staticmethod
    def _validate_numeric(frame: pd.DataFrame) -> pd.DataFrame:
        if frame.empty:
            raise DataValidationError("Cannot binarize an empty feature matrix.")
        numeric = frame.apply(pd.to_numeric, errors="coerce")
        if numeric.isna().any().any():
            bad = numeric.columns[numeric.isna().any()].tolist()
            raise DataValidationError(f"Features contain missing or non-numeric values: {bad[:5]}")
        return numeric

    def fit(self, frame: pd.DataFrame) -> "TrainingQuantileBinarizer":
        numeric = self._validate_numeric(frame)
        candidates: list[tuple[BinaryFeatureSpec, np.ndarray]] = []

        for column in numeric.columns:
            values = numeric[column].to_numpy(dtype=float)
            unique = np.unique(values)
            if set(unique.tolist()).issubset({0.0, 1.0}):
                candidates.append(
                    (
                        BinaryFeatureSpec(column, column, "passthrough", None),
                        values.astype(np.uint8),
                    )
                )
                continue

            thresholds = np.unique(np.quantile(values, self.quantiles))
            for threshold in thresholds:
                name = f"{column}__gt__{float(threshold):.12g}"
                candidates.append(
                    (
                        BinaryFeatureSpec(name, column, "greater_than", float(threshold)),
                        (values > threshold).astype(np.uint8),
                    )
                )

        self.removed_ = []
        kept: list[BinaryFeatureSpec] = []
        seen: dict[bytes, str] = {}
        for spec, values in candidates:
            if values.min() == values.max():
                self.removed_.append({"feature": spec.output_feature, "reason": "constant_on_train"})
                continue
            signature = values.tobytes()
            if signature in seen:
                self.removed_.append(
                    {
                        "feature": spec.output_feature,
                        "reason": f"duplicate_of:{seen[signature]}",
                    }
                )
                continue
            seen[signature] = spec.output_feature
            kept.append(spec)

        if not kept:
            raise DataValidationError("Binarization produced no varying binary features.")
        self.specs_ = tuple(kept)
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self.specs_ is None:
            raise RuntimeError("The binarizer must be fitted before transform().")
        numeric = self._validate_numeric(frame)
        required = {spec.source_feature for spec in self.specs_}
        missing = required.difference(numeric.columns)
        if missing:
            raise DataValidationError(f"Transform data is missing features: {sorted(missing)}")

        output: dict[str, np.ndarray] = {}
        for spec in self.specs_:
            values = numeric[spec.source_feature].to_numpy(dtype=float)
            if spec.kind == "passthrough":
                transformed = values.astype(np.uint8)
            else:
                assert spec.threshold is not None
                transformed = (values > spec.threshold).astype(np.uint8)
            output[spec.output_feature] = transformed
        result = pd.DataFrame(output, index=frame.index, dtype=np.uint8)
        if not set(np.unique(result.to_numpy())).issubset({0, 1}):
            raise DataValidationError("Internal error: transformed features are not binary.")
        return result

    def fit_transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.fit(frame).transform(frame)

    def manifest(self) -> dict[str, Any]:
        if self.specs_ is None:
            raise RuntimeError("The binarizer must be fitted before creating a manifest.")
        return {
            "method": "training_quantiles",
            "quantiles": list(self.quantiles),
            "n_output_features": len(self.specs_),
            "features": [
                {
                    "output_feature": spec.output_feature,
                    "source_feature": spec.source_feature,
                    "kind": spec.kind,
                    "threshold": spec.threshold,
                }
                for spec in self.specs_
            ],
            "removed": self.removed_,
        }


def build_binary_feature_audit(
    original_train: pd.DataFrame,
    train_binary: pd.DataFrame,
    validation_binary: pd.DataFrame,
    test_binary: pd.DataFrame,
    binarizer: TrainingQuantileBinarizer,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Describe the final binary matrix without applying additional filtering."""

    if binarizer.specs_ is None:
        raise RuntimeError("The binarizer must be fitted before auditing features.")
    if not (
        list(train_binary.columns)
        == list(validation_binary.columns)
        == list(test_binary.columns)
    ):
        raise DataValidationError("Binary train, validation, and test columns do not align.")

    prevalence = train_binary.mean(axis=0).astype(float)
    constant_columns = [
        str(column) for column in train_binary.columns if train_binary[column].nunique() <= 1
    ]
    duplicate_of: dict[str, str] = {}
    signatures: dict[bytes, str] = {}
    for column in train_binary.columns:
        signature = np.ascontiguousarray(train_binary[column].to_numpy(dtype=np.uint8)).tobytes()
        if signature in signatures:
            duplicate_of[str(column)] = signatures[signature]
        else:
            signatures[signature] = str(column)

    rows = []
    for spec in binarizer.specs_:
        value = float(prevalence.loc[spec.output_feature])
        rows.append(
            {
                "binary_feature": spec.output_feature,
                "source_feature": spec.source_feature,
                "transformation": spec.kind,
                "threshold": spec.threshold,
                "train_positive_prevalence": value,
                "positive_prevalence_below_1_percent": value < 0.01,
                "positive_prevalence_above_99_percent": value > 0.99,
                "constant_on_final_train_matrix": spec.output_feature in constant_columns,
                "duplicate_of_on_final_train_matrix": duplicate_of.get(spec.output_feature),
            }
        )
    table = pd.DataFrame(rows)

    def _is_original_binary(column: str) -> bool:
        values = np.unique(original_train[column].to_numpy(dtype=float))
        return set(values.tolist()).issubset({0.0, 1.0})

    removed_constants = [
        item["feature"] for item in binarizer.removed_ if item["reason"] == "constant_on_train"
    ]
    removed_duplicates = [
        item for item in binarizer.removed_ if item["reason"].startswith("duplicate_of:")
    ]
    below_one = table.loc[
        table["positive_prevalence_below_1_percent"], "binary_feature"
    ].astype(str).tolist()
    above_ninety_nine = table.loc[
        table["positive_prevalence_above_99_percent"], "binary_feature"
    ].astype(str).tolist()
    summary: dict[str, Any] = {
        "original_feature_count": int(original_train.shape[1]),
        "original_continuous_feature_count": int(
            sum(not _is_original_binary(str(column)) for column in original_train.columns)
        ),
        "generated_binary_feature_count_after_documented_removal": int(
            train_binary.shape[1]
        ),
        "documented_training_only_removal": {
            "constant_candidate_count": len(removed_constants),
            "constant_candidates": removed_constants,
            "exact_duplicate_candidate_count": len(removed_duplicates),
            "exact_duplicate_candidates": removed_duplicates,
        },
        "final_matrix_checks": {
            "constant_binary_column_count": len(constant_columns),
            "constant_binary_columns": constant_columns,
            "exact_duplicate_binary_column_count": len(duplicate_of),
            "exact_duplicate_binary_columns": duplicate_of,
            "positive_prevalence_below_1_percent_count": len(below_one),
            "positive_prevalence_below_1_percent_columns": below_one,
            "positive_prevalence_above_99_percent_count": len(above_ninety_nine),
            "positive_prevalence_above_99_percent_columns": above_ninety_nine,
        },
        "feature_prevalence_summary": {
            "minimum": float(prevalence.min()),
            "median": float(prevalence.median()),
            "mean": float(prevalence.mean()),
            "maximum": float(prevalence.max()),
        },
        "matrix_shapes": {
            "train": [int(value) for value in train_binary.shape],
            "validation": [int(value) for value in validation_binary.shape],
            "test": [int(value) for value in test_binary.shape],
        },
        "thresholds_fitted_on": "training_partition_only",
        "automatic_removal_rules": ["constant_on_train", "exact_duplicate_on_train"],
        "additional_feature_selection_applied": False,
    }
    return table, summary
