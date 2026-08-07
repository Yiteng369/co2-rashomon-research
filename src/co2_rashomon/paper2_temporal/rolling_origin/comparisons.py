"""Adjacent-threshold and formal feature-use comparisons for rolling origins.

The computational helpers are pure.  :func:`write_comparison_artifacts` is a
deferred writer that fails closed until every READY origin has the completed
formal representative feature-use tables produced by the PRAXIS runner.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from ...errors import DataValidationError


ROOT = Path(__file__).resolve().parents[4]
OUTPUT_ROOT = ROOT / "outputs/paper2_temporal/rolling_origin_mhd24"
CONFIG_PATH = ROOT / "configs/paper2_temporal/rolling_origin/mhd24_yearly.yaml"
_CONTEXT_COLUMNS = {
    "target_timestamp",
    "target_delta",
    "target_is_imputed",
    "target",
    "daily_co2",
    "daily_valid_hours",
    "coverage_ratio",
}
_FUNCTION_USE_COLUMNS = (
    "representative_split_frequency",
    "empirical_function_count_with_any_member_using_feature",
    "percentage_empirical_functions_with_any_member_using_feature",
    "empirical_function_count_with_representative_using_feature",
    "percentage_empirical_functions_with_representative_using_feature",
    "high_u_disagreeing_function_count_using_feature",
    "high_u_disagreeing_function_percentage_using_feature",
)
_FAMILIES = (
    "difference",
    "lag",
    "slope",
    "range",
    "rolling_mean",
    "rolling_standard_deviation",
    "calendar",
    "data_quality",
)


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if pd.isna(value):
        return None
    raise TypeError(f"Cannot serialize {type(value).__name__}.")


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    resolved = path.resolve()
    if not (resolved == OUTPUT_ROOT or OUTPUT_ROOT in resolved.parents):
        raise DataValidationError(f"Refusing write outside rolling-origin output: {resolved}")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, date_format="%Y-%m-%d")


def _write_json(payload: Any, path: Path) -> None:
    resolved = path.resolve()
    if not (resolved == OUTPUT_ROOT or OUTPUT_ROOT in resolved.parents):
        raise DataValidationError(f"Refusing write outside rolling-origin output: {resolved}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )


def _manifest_features(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = manifest.get("features")
    if not isinstance(raw, list) or not raw:
        raise DataValidationError("A binarization manifest must contain feature definitions.")
    features: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise DataValidationError("Manifest feature definitions must be mappings.")
        required = {"output_feature", "source_feature", "kind", "threshold"}
        missing = required.difference(item)
        if missing:
            raise DataValidationError(f"Manifest feature definition lacks {sorted(missing)}")
        features.append(dict(item))
    outputs = [str(item["output_feature"]) for item in features]
    if len(outputs) != len(set(outputs)):
        raise DataValidationError("A binarization manifest contains duplicate output identities.")
    return features


def semantic_threshold_definitions(manifest: Mapping[str, Any]) -> pd.DataFrame:
    """Key retained binary definitions by source, kind, and quantile rank.

    Quantile ranks follow the deterministic per-source order emitted by
    ``TrainingQuantileBinarizer``.  The configured quantile value is retained
    as descriptive metadata and in the human-readable semantic key.
    """

    features = _manifest_features(manifest)
    raw_quantiles = manifest.get("quantiles", ())
    if not isinstance(raw_quantiles, (list, tuple)):
        raise DataValidationError("Manifest quantiles must be a sequence.")
    quantiles = tuple(float(value) for value in raw_quantiles)
    counters: dict[tuple[str, str], int] = {}
    rows: list[dict[str, Any]] = []
    for position, item in enumerate(features):
        source = str(item["source_feature"])
        kind = str(item["kind"])
        threshold = item["threshold"]
        if kind == "passthrough":
            if threshold is not None:
                raise DataValidationError("A passthrough definition must have a null threshold.")
            rank = None
            quantile = None
            semantic_key = f"passthrough|{source}"
        elif kind == "greater_than":
            if threshold is None or not np.isfinite(float(threshold)):
                raise DataValidationError("A greater-than definition needs a finite threshold.")
            counter_key = (source, kind)
            rank = counters.get(counter_key, 0) + 1
            counters[counter_key] = rank
            quantile = quantiles[rank - 1] if rank <= len(quantiles) else None
            quantile_label = f"{quantile:g}" if quantile is not None else f"rank_{rank}"
            semantic_key = f"greater_than|{source}|q={quantile_label}"
        else:
            raise DataValidationError(f"Unsupported binary feature kind: {kind}")
        rows.append(
            {
                "semantic_key": semantic_key,
                "source_feature": source,
                "kind": kind,
                "quantile_rank": rank,
                "quantile": quantile,
                "threshold": None if threshold is None else float(threshold),
                "output_feature": str(item["output_feature"]),
                "retained_order_position": position,
            }
        )
    result = pd.DataFrame(rows)
    if result["semantic_key"].duplicated().any():
        duplicates = result.loc[result["semantic_key"].duplicated(), "semantic_key"].tolist()
        raise DataValidationError(f"Semantic manifest keys are not unique: {duplicates[:3]}")
    return result


def _dated_training_frame(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise DataValidationError(f"{name} must be a non-empty DataFrame.")
    result = frame.copy()
    if not isinstance(result.index, pd.DatetimeIndex):
        if "date" not in result:
            raise DataValidationError(f"{name} needs a DatetimeIndex or date column.")
        result["date"] = pd.to_datetime(result["date"], errors="raise")
        result = result.set_index("date")
    if result.index.hasnans or result.index.has_duplicates:
        raise DataValidationError(f"{name} training dates must be present and unique.")
    result = result.sort_index(kind="stable")
    if not result.index.equals(result.index.normalize()):
        raise DataValidationError(f"{name} training dates must be normalized calendar dates.")
    return result


def _safe_ratio(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else float(numerator / denominator)


def _normalized_threshold_change(
    absolute_difference: float, population_sd: float
) -> tuple[float | None, str]:
    """Apply the frozen population-SD threshold normalization rule."""

    if population_sd < 0 or not np.isfinite(population_sd):
        raise DataValidationError("Population SD must be finite and nonnegative.")
    if population_sd == 0.0:
        if absolute_difference == 0.0:
            return 0.0, "zero_difference_zero_population_sd"
        return None, "undefined_nonzero_difference_zero_population_sd"
    return float(absolute_difference / population_sd), "absolute_difference_over_common_row_population_sd"


def compare_adjacent_thresholds(
    earlier_manifest: Mapping[str, Any],
    later_manifest: Mapping[str, Any],
    earlier_continuous_train: pd.DataFrame,
    later_continuous_train: pd.DataFrame,
    *,
    earlier_origin_id: str = "earlier",
    later_origin_id: str = "later",
    common_value_atol: float = 1e-9,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compare one adjacent pair using common training rows only.

    Returns the semantic threshold table, per-source flip table, and a pair
    summary.  Noncommon rows cannot affect thresholds' normalization SD or any
    binary-flip statistic.
    """

    earlier = _dated_training_frame(earlier_continuous_train, "earlier_continuous_train")
    later = _dated_training_frame(later_continuous_train, "later_continuous_train")
    common_dates = earlier.index.intersection(later.index).sort_values()
    if common_dates.empty:
        raise DataValidationError("Adjacent origins have no common training rows.")
    earlier_semantic = semantic_threshold_definitions(earlier_manifest).set_index("semantic_key")
    later_semantic = semantic_threshold_definitions(later_manifest).set_index("semantic_key")
    semantic_keys = sorted(set(earlier_semantic.index) | set(later_semantic.index))

    threshold_rows: list[dict[str, Any]] = []
    flip_vectors: dict[str, list[np.ndarray]] = {}
    pair_flip_vectors: list[np.ndarray] = []
    for semantic_key in semantic_keys:
        in_earlier = semantic_key in earlier_semantic.index
        in_later = semantic_key in later_semantic.index
        left = earlier_semantic.loc[semantic_key] if in_earlier else None
        right = later_semantic.loc[semantic_key] if in_later else None
        template = left if left is not None else right
        assert template is not None
        source = str(template["source_feature"])
        kind = str(template["kind"])
        if source not in earlier.columns or source not in later.columns:
            raise DataValidationError(f"Common continuous training data lacks {source}.")
        left_values = pd.to_numeric(earlier.loc[common_dates, source], errors="raise").to_numpy(dtype=float)
        right_values = pd.to_numeric(later.loc[common_dates, source], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(left_values).all() or not np.isfinite(right_values).all():
            raise DataValidationError(f"Common training values for {source} must be finite.")
        maximum_common_value_difference = float(
            np.max(np.abs(left_values - right_values), initial=0.0)
        )
        if maximum_common_value_difference > float(common_value_atol):
            raise DataValidationError(
                f"Adjacent origins disagree on common continuous values for {source} "
                f"(maximum difference {maximum_common_value_difference})."
            )

        shared = bool(in_earlier and in_later)
        earlier_threshold = None if left is None or pd.isna(left["threshold"]) else float(left["threshold"])
        later_threshold = None if right is None or pd.isna(right["threshold"]) else float(right["threshold"])
        signed_change: float | None = None
        absolute_change: float | None = None
        population_sd: float | None = None
        normalized_change: float | None = None
        normalization_status = "not_applicable_unshared_or_passthrough"
        threshold_changed: bool | None = None
        flip_count: int | None = None
        flip_proportion: float | None = None
        if shared and kind == "greater_than":
            assert earlier_threshold is not None and later_threshold is not None
            signed_change = float(later_threshold - earlier_threshold)
            absolute_change = float(abs(signed_change))
            threshold_changed = bool(earlier_threshold != later_threshold)
            population_sd = float(np.std(left_values, ddof=0))
            normalized_change, normalization_status = _normalized_threshold_change(
                absolute_change, population_sd
            )
            flips = (left_values > earlier_threshold) != (left_values > later_threshold)
            flips = np.asarray(flips, dtype=bool)
            flip_count = int(flips.sum())
            flip_proportion = float(flips.mean())
            flip_vectors.setdefault(source, []).append(flips)
            pair_flip_vectors.append(flips)
        elif shared and kind == "passthrough":
            threshold_changed = False
            flips = np.zeros(len(common_dates), dtype=bool)
            flip_count = 0
            flip_proportion = 0.0
            pair_flip_vectors.append(flips)

        threshold_rows.append(
            {
                "earlier_origin_id": earlier_origin_id,
                "later_origin_id": later_origin_id,
                "semantic_key": semantic_key,
                "source_feature": source,
                "kind": kind,
                "quantile_rank": template["quantile_rank"],
                "quantile": template["quantile"],
                "definition_present_earlier": in_earlier,
                "definition_present_later": in_later,
                "definition_shared": shared,
                "earlier_output_feature": None if left is None else str(left["output_feature"]),
                "later_output_feature": None if right is None else str(right["output_feature"]),
                "earlier_threshold": earlier_threshold,
                "later_threshold": later_threshold,
                "signed_threshold_change": signed_change,
                "absolute_threshold_change": absolute_change,
                "threshold_changed_exactly": threshold_changed,
                "common_training_row_count": len(common_dates),
                "common_training_start": common_dates.min().date().isoformat(),
                "common_training_end": common_dates.max().date().isoformat(),
                "common_source_population_sd_ddof0": population_sd,
                "normalized_absolute_threshold_change": normalized_change,
                "normalization_status": normalization_status,
                "maximum_common_continuous_value_difference": maximum_common_value_difference,
                "binary_flip_count": flip_count,
                "binary_flip_proportion": flip_proportion,
                "comparison_rows": "intersection_of_training_dates_only",
            }
        )

    feature_rows: list[dict[str, Any]] = []
    for source, vectors in flip_vectors.items():
        matrix = np.column_stack(vectors)
        affected = matrix.any(axis=1)
        source_threshold_rows = [
            row for row in threshold_rows
            if row["source_feature"] == source and row["kind"] == "greater_than" and row["definition_shared"]
        ]
        normalized = [
            float(row["normalized_absolute_threshold_change"])
            for row in source_threshold_rows
            if row["normalized_absolute_threshold_change"] is not None
        ]
        feature_rows.append(
            {
                "earlier_origin_id": earlier_origin_id,
                "later_origin_id": later_origin_id,
                "source_feature": source,
                "threshold_slot_count": int(matrix.shape[1]),
                "common_training_row_count": int(matrix.shape[0]),
                "binary_flip_cell_count": int(matrix.sum()),
                "binary_flip_cell_proportion": float(matrix.mean()),
                "affected_common_row_count": int(affected.sum()),
                "affected_common_row_proportion": float(affected.mean()),
                "maximum_absolute_threshold_change": max(
                    float(row["absolute_threshold_change"]) for row in source_threshold_rows
                ),
                "maximum_normalized_absolute_threshold_change": max(normalized) if normalized else None,
                "population_sd_ddof": 0,
                "comparison_rows": "intersection_of_training_dates_only",
            }
        )
    feature_table = pd.DataFrame(feature_rows)
    if not feature_table.empty:
        feature_table = feature_table.sort_values(
            ["binary_flip_cell_count", "affected_common_row_count", "source_feature"],
            ascending=[False, False, True],
            kind="stable",
        ).reset_index(drop=True)
        feature_table["flip_rank_within_adjacent_pair"] = np.arange(
            1, len(feature_table) + 1, dtype=int
        )

    threshold_table = pd.DataFrame(threshold_rows).sort_values(
        ["source_feature", "kind", "quantile_rank", "semantic_key"],
        na_position="first",
        kind="stable",
    ).reset_index(drop=True)
    semantic_flip_table = threshold_table.loc[
        threshold_table["definition_shared"],
        [
            "earlier_origin_id", "later_origin_id", "semantic_key",
            "source_feature", "kind", "quantile_rank", "quantile",
            "common_training_row_count", "common_training_start",
            "common_training_end", "binary_flip_count", "binary_flip_proportion",
            "comparison_rows",
        ],
    ].copy()
    semantic_flip_table = semantic_flip_table.sort_values(
        ["binary_flip_count", "source_feature", "quantile_rank", "semantic_key"],
        ascending=[False, True, True, True],
        na_position="first",
        kind="stable",
    ).reset_index(drop=True)
    semantic_flip_table["flip_rank_within_adjacent_pair"] = np.arange(
        1, len(semantic_flip_table) + 1, dtype=int
    )
    numeric_shared = threshold_table.loc[
        threshold_table["definition_shared"] & threshold_table["kind"].eq("greater_than")
    ]
    changed_count = int(numeric_shared["threshold_changed_exactly"].astype(bool).sum())
    pair_matrix = (
        np.column_stack(pair_flip_vectors)
        if pair_flip_vectors
        else np.zeros((len(common_dates), 0), dtype=bool)
    )
    earlier_features = _manifest_features(earlier_manifest)
    later_features = _manifest_features(later_manifest)
    earlier_identities = [str(item["output_feature"]) for item in earlier_features]
    later_identities = [str(item["output_feature"]) for item in later_features]
    earlier_set, later_set = set(earlier_identities), set(later_identities)
    identity_union = earlier_set | later_set
    normalized_values = pd.to_numeric(
        numeric_shared["normalized_absolute_threshold_change"], errors="coerce"
    ).dropna()
    summary: dict[str, Any] = {
        "earlier_origin_id": earlier_origin_id,
        "later_origin_id": later_origin_id,
        "common_training_row_count": len(common_dates),
        "common_training_start": common_dates.min().date().isoformat(),
        "common_training_end": common_dates.max().date().isoformat(),
        "noncommon_earlier_training_row_count": len(earlier) - len(common_dates),
        "noncommon_later_training_row_count": len(later) - len(common_dates),
        "binary_flip_and_normalization_domain": "intersection_of_training_dates_only",
        "population_sd_definition": "source continuous feature on common training rows; ddof=0",
        "zero_sd_rule": {
            "zero_difference_and_zero_sd": 0.0,
            "nonzero_difference_and_zero_sd": None,
        },
        "shared_numeric_threshold_definition_count": int(len(numeric_shared)),
        "changed_numeric_threshold_count": changed_count,
        "changed_numeric_threshold_proportion": _safe_ratio(changed_count, len(numeric_shared)),
        "maximum_normalized_absolute_threshold_change": (
            None if normalized_values.empty else float(normalized_values.max())
        ),
        "median_normalized_absolute_threshold_change": (
            None if normalized_values.empty else float(normalized_values.median())
        ),
        "earlier_retained_binary_feature_count": len(earlier_identities),
        "later_retained_binary_feature_count": len(later_identities),
        "exact_retained_binary_identity_shared_count": len(earlier_set & later_set),
        "exact_retained_binary_identity_only_earlier_count": len(earlier_set - later_set),
        "exact_retained_binary_identity_only_later_count": len(later_set - earlier_set),
        "exact_retained_binary_identity_jaccard": (
            1.0 if not identity_union else len(earlier_set & later_set) / len(identity_union)
        ),
        "exact_retained_binary_identity_sets_equal": earlier_set == later_set,
        "exact_retained_binary_feature_order_equal": earlier_identities == later_identities,
        "semantic_definition_order_equal": (
            semantic_threshold_definitions(earlier_manifest)["semantic_key"].tolist()
            == semantic_threshold_definitions(later_manifest)["semantic_key"].tolist()
        ),
        "shared_numeric_binary_cell_count": int(pair_matrix.size),
        "binary_flip_cell_count": int(pair_matrix.sum()),
        "binary_flip_cell_proportion": (
            None if pair_matrix.size == 0 else float(pair_matrix.mean())
        ),
        "common_training_rows_with_any_binary_flip_count": (
            0 if pair_matrix.shape[1] == 0 else int(pair_matrix.any(axis=1).sum())
        ),
        "common_training_rows_with_any_binary_flip_proportion": (
            0.0 if pair_matrix.shape[1] == 0 else float(pair_matrix.any(axis=1).mean())
        ),
        "top_features_by_binary_flip_count": feature_table.head(10).to_dict(orient="records"),
        "physical_or_causal_change_inferred": False,
    }
    return threshold_table, semantic_flip_table, summary


def compare_adjacent_threshold_sequence(
    origin_order: Sequence[str],
    manifests: Mapping[str, Mapping[str, Any]],
    continuous_training_frames: Mapping[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compare every adjacent origin in the supplied chronological order."""

    ordered = [str(value) for value in origin_order]
    if len(ordered) < 2 or len(ordered) != len(set(ordered)):
        raise DataValidationError("origin_order must contain at least two unique origins.")
    missing = [
        origin for origin in ordered
        if origin not in manifests or origin not in continuous_training_frames
    ]
    if missing:
        raise DataValidationError(f"Adjacent comparison inputs are missing origins: {missing}")
    threshold_tables: list[pd.DataFrame] = []
    flip_tables: list[pd.DataFrame] = []
    summaries: list[dict[str, Any]] = []
    for earlier, later in zip(ordered[:-1], ordered[1:]):
        threshold, flips, summary = compare_adjacent_thresholds(
            manifests[earlier], manifests[later],
            continuous_training_frames[earlier], continuous_training_frames[later],
            earlier_origin_id=earlier, later_origin_id=later,
        )
        threshold_tables.append(threshold)
        flip_tables.append(flips)
        summaries.append(summary)
    threshold_table = pd.concat(threshold_tables, ignore_index=True)
    flip_table = pd.concat(flip_tables, ignore_index=True)
    payload = {
        "schema_version": 1,
        "status": "COMPLETE",
        "origin_order": ordered,
        "adjacent_pair_count": len(summaries),
        "normalization_rule": {
            "numerator": "absolute_threshold_difference",
            "denominator": "population_standard_deviation_of_source_continuous_feature_on_common_training_rows",
            "standard_deviation_ddof": 0,
            "zero_difference_and_zero_sd": 0.0,
            "nonzero_difference_and_zero_sd": None,
        },
        "binary_flip_domain": "common_training_rows_only",
        "pairs": summaries,
        "interpretation_caveat": (
            "Threshold movement and binary flips are descriptive preprocessing behavior; "
            "they do not establish physical or causal changes."
        ),
    }
    return threshold_table, flip_table, payload


def aggregate_feature_use_by_origin(
    origin_tables: Mapping[str, pd.DataFrame],
    origin_order: Sequence[str],
) -> pd.DataFrame:
    """Stack original-feature function-weighted tables in origin order."""

    ordered = [str(value) for value in origin_order]
    rows: list[pd.DataFrame] = []
    for order, origin_id in enumerate(ordered, start=1):
        if origin_id not in origin_tables:
            raise DataValidationError(f"Missing function feature-use table for {origin_id}.")
        table = origin_tables[origin_id].copy()
        required = {
            "aggregation_level", "feature", "original_feature", "feature_family",
            *_FUNCTION_USE_COLUMNS,
        }
        missing = required.difference(table.columns)
        if missing:
            raise DataValidationError(
                f"{origin_id} feature_use_function_weighted.csv lacks {sorted(missing)}"
            )
        table = table.loc[table["aggregation_level"].astype(str).eq("original")].copy()
        if table.empty or table["original_feature"].astype(str).duplicated().any():
            raise DataValidationError(f"{origin_id} original feature-use rows are absent or duplicated.")
        table.insert(0, "origin_order", order)
        table.insert(0, "origin_id", origin_id)
        rows.append(
            table.loc[
                :, [
                    "origin_id", "origin_order", "aggregation_level", "feature",
                    "original_feature", "feature_family", *_FUNCTION_USE_COLUMNS,
                ]
            ]
        )
    return pd.concat(rows, ignore_index=True)


def aggregate_feature_family_use_by_origin(
    origin_tables: Mapping[str, pd.DataFrame],
    origin_order: Sequence[str],
) -> pd.DataFrame:
    """Extract the function-weighted half of accepted family summary tables."""

    ordered = [str(value) for value in origin_order]
    rows: list[pd.DataFrame] = []
    rename = {
        "function_aggregation_level": "aggregation_level",
        "function_feature": "feature",
        "function_original_feature": "original_feature",
        "function_feature_family": "feature_family",
        "function_representative_split_frequency": "representative_split_frequency",
        "function_empirical_function_count_with_any_member_using_feature": "empirical_function_count_with_any_member_using_feature",
        "function_percentage_empirical_functions_with_any_member_using_feature": "percentage_empirical_functions_with_any_member_using_feature",
        "function_empirical_function_count_with_representative_using_feature": "empirical_function_count_with_representative_using_feature",
        "function_percentage_empirical_functions_with_representative_using_feature": "percentage_empirical_functions_with_representative_using_feature",
        "function_high_u_disagreeing_function_count_using_feature": "high_u_disagreeing_function_count_using_feature",
        "function_high_u_disagreeing_function_percentage_using_feature": "high_u_disagreeing_function_percentage_using_feature",
    }
    for order, origin_id in enumerate(ordered, start=1):
        if origin_id not in origin_tables:
            raise DataValidationError(f"Missing feature-family table for {origin_id}.")
        table = origin_tables[origin_id].copy()
        missing = set(rename).difference(table.columns)
        if missing:
            raise DataValidationError(
                f"{origin_id} feature_family_summary.csv lacks {sorted(missing)}"
            )
        table = table.loc[:, list(rename)].rename(columns=rename)
        table = table.loc[table["aggregation_level"].astype(str).eq("family")].copy()
        if table.empty or table["feature_family"].astype(str).duplicated().any():
            raise DataValidationError(f"{origin_id} function family rows are absent or duplicated.")
        missing_families = set(_FAMILIES).difference(table["feature_family"].astype(str))
        if missing_families:
            raise DataValidationError(f"{origin_id} omits feature families: {sorted(missing_families)}")
        table.insert(0, "origin_order", order)
        table.insert(0, "origin_id", origin_id)
        rows.append(
            table.loc[
                :, [
                    "origin_id", "origin_order", "aggregation_level", "feature",
                    "original_feature", "feature_family", *_FUNCTION_USE_COLUMNS,
                ]
            ]
        )
    return pd.concat(rows, ignore_index=True)


def _safe_spearman(left: pd.Series, right: pd.Series) -> float | None:
    if len(left) < 2:
        return None
    x = pd.to_numeric(left, errors="raise").rank(method="average")
    y = pd.to_numeric(right, errors="raise").rank(method="average")
    if float(x.std(ddof=0)) == 0.0 or float(y.std(ddof=0)) == 0.0:
        return None
    return float(np.corrcoef(x.to_numpy(dtype=float), y.to_numpy(dtype=float))[0, 1])


def feature_use_comparison_table(
    feature_use_by_origin: pd.DataFrame,
    family_use_by_origin: pd.DataFrame,
    origin_order: Sequence[str],
    *,
    few_origin_maximum: int = 2,
) -> pd.DataFrame:
    """Build occurrence, adjacent rank-correlation, and family-change rows."""

    ordered = [str(value) for value in origin_order]
    if len(ordered) < 2 or len(ordered) != len(set(ordered)):
        raise DataValidationError("origin_order must contain at least two unique origins.")
    if isinstance(few_origin_maximum, bool) or int(few_origin_maximum) < 2:
        raise DataValidationError("few_origin_maximum must be at least two.")
    feature = feature_use_by_origin.copy()
    family = family_use_by_origin.copy()
    primary_column = "percentage_empirical_functions_with_representative_using_feature"
    sensitivity_column = "percentage_empirical_functions_with_any_member_using_feature"
    for name, frame in (("feature", feature), ("family", family)):
        required = {"origin_id", "feature_family", primary_column, sensitivity_column}
        if name == "feature":
            required.add("original_feature")
        missing = required.difference(frame.columns)
        if missing:
            raise DataValidationError(f"{name} use input lacks {sorted(missing)}")
        unexpected = set(frame["origin_id"].astype(str)).difference(ordered)
        if unexpected:
            raise DataValidationError(f"{name} use contains unexpected origins: {unexpected}")

    occurrence: dict[str, dict[str, Any]] = {}
    for original_feature, group in feature.groupby("original_feature", sort=True):
        representative_count = int(
            group.loc[pd.to_numeric(group[primary_column], errors="raise") > 0, "origin_id"]
            .astype(str).nunique()
        )
        any_member_count = int(
            group.loc[pd.to_numeric(group[sensitivity_column], errors="raise") > 0, "origin_id"]
            .astype(str).nunique()
        )
        if representative_count == len(ordered):
            category = "every_origin"
        elif representative_count == 1:
            category = "only_one_origin"
        elif 1 < representative_count <= int(few_origin_maximum):
            category = f"few_origins_2_to_{int(few_origin_maximum)}"
        elif representative_count == 0:
            category = "no_origin_representative"
        else:
            category = "several_but_not_every_origin"
        occurrence[str(original_feature)] = {
            "feature_family": str(group["feature_family"].iloc[0]),
            "origin_count": len(ordered),
            "origin_count_with_representative_use": representative_count,
            "origin_count_with_any_member_use": any_member_count,
            "appears_in_every_origin_representative": representative_count == len(ordered),
            "appears_in_only_one_origin_representative": representative_count == 1,
            "appears_in_few_origins_representative": (
                1 < representative_count <= int(few_origin_maximum)
            ),
            "representative_occurrence_category": category,
            "few_origin_maximum": int(few_origin_maximum),
        }

    rows: list[dict[str, Any]] = []
    for earlier, later in zip(ordered[:-1], ordered[1:]):
        left = feature.loc[feature["origin_id"].astype(str).eq(earlier)].set_index("original_feature")
        right = feature.loc[feature["origin_id"].astype(str).eq(later)].set_index("original_feature")
        union = left.index.union(right.index).sort_values()
        left_primary = pd.to_numeric(left[primary_column], errors="raise").reindex(union, fill_value=0.0)
        right_primary = pd.to_numeric(right[primary_column], errors="raise").reindex(union, fill_value=0.0)
        left_sensitivity = pd.to_numeric(left[sensitivity_column], errors="raise").reindex(union, fill_value=0.0)
        right_sensitivity = pd.to_numeric(right[sensitivity_column], errors="raise").reindex(union, fill_value=0.0)
        representative_spearman = _safe_spearman(left_primary, right_primary)
        any_member_spearman = _safe_spearman(left_sensitivity, right_sensitivity)
        for original_feature in union:
            key = str(original_feature)
            if key not in occurrence:
                raise DataValidationError(f"Occurrence summary is missing {key}.")
            rows.append(
                {
                    "comparison_type": "adjacent_origin_original_feature_use",
                    "origin_id_earlier": earlier,
                    "origin_id_later": later,
                    "original_feature": key,
                    **occurrence[key],
                    "feature_union_count": len(union),
                    "earlier_representative_percentage": float(left_primary.loc[original_feature]),
                    "later_representative_percentage": float(right_primary.loc[original_feature]),
                    "representative_percentage_point_change": float(
                        right_primary.loc[original_feature] - left_primary.loc[original_feature]
                    ),
                    "earlier_any_member_percentage": float(left_sensitivity.loc[original_feature]),
                    "later_any_member_percentage": float(right_sensitivity.loc[original_feature]),
                    "any_member_percentage_point_change_sensitivity": float(
                        right_sensitivity.loc[original_feature]
                        - left_sensitivity.loc[original_feature]
                    ),
                    "representative_feature_use_spearman": representative_spearman,
                    "any_member_feature_use_spearman_sensitivity": any_member_spearman,
                }
            )

        left_family = family.loc[family["origin_id"].astype(str).eq(earlier)].set_index("feature_family")
        right_family = family.loc[family["origin_id"].astype(str).eq(later)].set_index("feature_family")
        for feature_family in _FAMILIES:
            if feature_family not in left_family.index or feature_family not in right_family.index:
                raise DataValidationError(
                    f"Adjacent family comparison lacks {feature_family} for {earlier}/{later}."
                )
            earlier_primary = float(left_family.loc[feature_family, primary_column])
            later_primary = float(right_family.loc[feature_family, primary_column])
            earlier_sensitivity = float(left_family.loc[feature_family, sensitivity_column])
            later_sensitivity = float(right_family.loc[feature_family, sensitivity_column])
            rows.append(
                {
                    "comparison_type": "adjacent_origin_feature_family_change",
                    "origin_id_earlier": earlier,
                    "origin_id_later": later,
                    "feature_family": feature_family,
                    "earlier_representative_percentage": earlier_primary,
                    "later_representative_percentage": later_primary,
                    "representative_percentage_point_change": later_primary - earlier_primary,
                    "earlier_any_member_percentage": earlier_sensitivity,
                    "later_any_member_percentage": later_sensitivity,
                    "any_member_percentage_point_change_sensitivity": (
                        later_sensitivity - earlier_sensitivity
                    ),
                }
            )
    output = pd.DataFrame(rows)
    output["representative_frequency_scope_caveat"] = (
        "deterministic representative per empirical prediction function; does not describe "
        "every tree or every structurally distinct member"
    )
    output["causal_importance_interpretation_allowed"] = False
    return output


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise DataValidationError(f"Expected a JSON object: {path}")
    return value


def _read_indexed_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["date"], float_precision="round_trip")
    return frame.set_index("date")


def write_comparison_artifacts(
    output_dir: str | Path = OUTPUT_ROOT,
    *,
    config_path: str | Path = CONFIG_PATH,
) -> dict[str, Any]:
    """Write Stages 13 and 15 after all READY PRAXIS feature tables exist."""

    output = Path(output_dir).expanduser().resolve()
    if output != OUTPUT_ROOT:
        raise DataValidationError("Comparison artifacts are locked to rolling_origin_mhd24.")
    schedule_path = output / "origin_schedule.json"
    if not schedule_path.is_file():
        raise DataValidationError("The locked origin schedule is absent.")
    schedule = _load_json(schedule_path)
    origin_order = [str(value) for value in schedule.get("ready_origin_ids", [])]
    if len(origin_order) < 2:
        raise DataValidationError("At least two READY origins are required for comparisons.")

    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    normalized = config["analysis"]["adjacent_threshold_normalized_change"]
    if int(normalized["standard_deviation_ddof"]) != 0:
        raise DataValidationError("Threshold normalization must use population SD (ddof=0).")

    manifests: dict[str, dict[str, Any]] = {}
    training: dict[str, pd.DataFrame] = {}
    feature_tables: dict[str, pd.DataFrame] = {}
    family_tables: dict[str, pd.DataFrame] = {}
    missing_artifacts: list[str] = []
    for origin_id in origin_order:
        root = output / "origins" / origin_id
        paths = {
            "manifest": root / "binarization_manifest.json",
            "train": root / "features_train.csv",
            "feature": root / "feature_use_function_weighted.csv",
            "family": root / "feature_family_summary.csv",
        }
        for path in paths.values():
            if not path.is_file():
                missing_artifacts.append(path.relative_to(ROOT).as_posix())
        if missing_artifacts:
            continue
        manifests[origin_id] = _load_json(paths["manifest"])
        training[origin_id] = _read_indexed_csv(paths["train"])
        feature_tables[origin_id] = pd.read_csv(
            paths["feature"], float_precision="round_trip"
        )
        family_tables[origin_id] = pd.read_csv(
            paths["family"], float_precision="round_trip"
        )
    if missing_artifacts:
        raise DataValidationError(
            "PRAXIS/formal feature-use artifacts are incomplete; comparison writer was not run. "
            "Missing: " + ", ".join(missing_artifacts)
        )

    threshold_table, flip_table, threshold_summary = compare_adjacent_threshold_sequence(
        origin_order, manifests, training
    )
    feature_long = aggregate_feature_use_by_origin(feature_tables, origin_order)
    family_long = aggregate_feature_family_use_by_origin(family_tables, origin_order)
    feature_comparison = feature_use_comparison_table(
        feature_long, family_long, origin_order
    )

    paths = {
        "adjacent_origin_threshold_comparison": output / "adjacent_origin_threshold_comparison.csv",
        "adjacent_origin_binary_flips": output / "adjacent_origin_binary_flips.csv",
        "threshold_evolution_summary": output / "threshold_evolution_summary.json",
        "feature_use_by_origin": output / "feature_use_by_origin.csv",
        "feature_family_use_by_origin": output / "feature_family_use_by_origin.csv",
        "feature_use_comparison": output / "feature_use_comparison.csv",
    }
    _write_csv(threshold_table, paths["adjacent_origin_threshold_comparison"])
    _write_csv(flip_table, paths["adjacent_origin_binary_flips"])
    _write_json(threshold_summary, paths["threshold_evolution_summary"])
    _write_csv(feature_long, paths["feature_use_by_origin"])
    _write_csv(family_long, paths["feature_family_use_by_origin"])
    _write_csv(feature_comparison, paths["feature_use_comparison"])
    return {
        "status": "COMPLETE",
        "origin_order": origin_order,
        "adjacent_pair_count": len(origin_order) - 1,
        "threshold_comparison_row_count": len(threshold_table),
        "binary_flip_feature_row_count": len(flip_table),
        "feature_use_row_count": len(feature_long),
        "feature_family_use_row_count": len(family_long),
        "feature_use_comparison_row_count": len(feature_comparison),
        "artifacts": {name: path.relative_to(ROOT).as_posix() for name, path in paths.items()},
        "representative_frequency_scope_caveat": (
            "Representative frequencies describe deterministic representatives of empirical "
            "prediction functions, not every tree or every member, and are not causal importance."
        ),
    }


__all__ = [
    "aggregate_feature_family_use_by_origin",
    "aggregate_feature_use_by_origin",
    "compare_adjacent_threshold_sequence",
    "compare_adjacent_thresholds",
    "feature_use_comparison_table",
    "semantic_threshold_definitions",
    "write_comparison_artifacts",
]
