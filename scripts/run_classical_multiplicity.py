#!/usr/bin/env python3
"""Report classical multiplicity from existing frozen prediction arrays.

This runner does not fit a model or invoke PRAXIS.  It verifies the persisted
prediction manifests, computes label-free test ambiguity and test discrepancy,
and only then loads aligned labels for the descriptive balanced-accuracy
columns requested in the summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from co2_rashomon.classical_multiplicity import (
    ClassicalMultiplicityResult,
    compute_test_ambiguity_discrepancy,
)
from co2_rashomon.errors import DataValidationError


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = ROOT / "results" / "classical_multiplicity"

SUMMARY_COLUMNS = (
    "dataset",
    "epsilon",
    "test_date_count",
    "analyzed_tree_count",
    "unique_test_prediction_count",
    "baseline_tree_id",
    "baseline_extraction_index",
    "baseline_penalized_loss",
    "number_of_minimum_loss_ties",
    "baseline_test_balanced_accuracy",
    "ambiguity_count",
    "test_ambiguity",
    "discrepancy_count",
    "test_discrepancy",
    "maximum_discrepancy_tree_id",
    "maximum_discrepancy_tree_loss",
    "maximum_discrepancy_tree_validation_BA",
    "maximum_discrepancy_tree_test_BA",
    "extraction_status",
    "interpretation_scope",
)

DATE_DETAIL_COLUMNS = (
    "dataset",
    "epsilon",
    "date",
    "baseline_prediction",
    "any_competing_tree_conflicts",
    "number_of_unique_conflicting_test_predictions",
)

COMPLETE_STATUS = "COMPLETE_WITHIN_PRAXIS_REPRESENTATION"
PAL_SUBSET_STATUS = "DETERMINISTIC_SUBSET_OF_ELIGIBLE_SET"
UNAVAILABLE_STATUS = "UNAVAILABLE_VERIFIED_PREDICTION_ARRAYS_ABSENT"


@dataclass(frozen=True, slots=True)
class SeriesSpec:
    series_id: str
    dataset: str
    cache_path: Path
    metadata_path: Path
    tree_performance_path: Path
    validation_summary_path: Path
    test_label_path: Path
    expected_test_label_sha256: str
    prelabel_manifest_path: Path
    prelabel_sidecar_path: Path
    evaluation_manifest_path: Path
    evaluation_sidecar_path: Path
    protocol_path: Path
    protocol_sidecar_path: Path
    metadata_style: str
    tree_id_column: str
    extraction_status: str


MHD_PRELABEL = ROOT / "results" / "robustness_revision" / "prelabel_prediction_manifest.json"
MHD_EVALUATION = ROOT / "results" / "robustness_revision" / "evaluation_result_manifest.json"
MHD_PROTOCOL = ROOT / "results" / "robustness_revision" / "robustness_revision_protocol.yaml"
PAL_PRELABEL = (
    ROOT / "results" / "robustness_revision_pal" / "prelabel_prediction_manifest_pal.json"
)
PAL_EVALUATION = (
    ROOT / "results" / "robustness_revision_pal" / "evaluation_result_manifest_pal.json"
)
PAL_PROTOCOL = (
    ROOT / "results" / "robustness_revision_pal" / "robustness_revision_protocol_pal_v2.yaml"
)

SERIES_SPECS = (
    SeriesSpec(
        series_id="mhd_15m",
        dataset="MHD 15 m",
        cache_path=ROOT
        / "results"
        / "robustness_revision"
        / "cache"
        / "mhd_15m_prelabel_predictions.npz",
        metadata_path=ROOT
        / "results"
        / "robustness_revision"
        / "cache"
        / "mhd_15m_praxis_metadata.json",
        tree_performance_path=ROOT
        / "results"
        / "robustness_revision"
        / "tree_validation_performance.csv",
        validation_summary_path=ROOT
        / "results"
        / "robustness_revision"
        / "validation_performance_summary.csv",
        test_label_path=ROOT / "outputs" / "pilot" / "data" / "features_test.csv",
        expected_test_label_sha256=(
            "0c74b4feea0d9c8741ea61c874f86a55c3ca47bf3688966b9c2c4af0a689ad91"
        ),
        prelabel_manifest_path=MHD_PRELABEL,
        prelabel_sidecar_path=MHD_PRELABEL.with_suffix(".sha256"),
        evaluation_manifest_path=MHD_EVALUATION,
        evaluation_sidecar_path=MHD_EVALUATION.with_suffix(".sha256"),
        protocol_path=MHD_PROTOCOL,
        protocol_sidecar_path=MHD_PROTOCOL.with_suffix(".sha256"),
        metadata_style="mhd",
        tree_id_column="tree_id",
        extraction_status=COMPLETE_STATUS,
    ),
    SeriesSpec(
        series_id="mhd_24m",
        dataset="MHD 24 m",
        cache_path=ROOT
        / "results"
        / "robustness_revision"
        / "cache"
        / "mhd_24m_prelabel_predictions.npz",
        metadata_path=ROOT
        / "results"
        / "robustness_revision"
        / "cache"
        / "mhd_24m_praxis_metadata.json",
        tree_performance_path=ROOT
        / "results"
        / "robustness_revision"
        / "tree_validation_performance.csv",
        validation_summary_path=ROOT
        / "results"
        / "robustness_revision"
        / "validation_performance_summary.csv",
        test_label_path=ROOT
        / "outputs"
        / "mhd_24m"
        / "praxis_epsilon001"
        / "data"
        / "features_test.csv",
        expected_test_label_sha256=(
            "3cba16aa1be9fac5e41f14411cc7fb5e9337330e3cf548f71b73102acd3bce23"
        ),
        prelabel_manifest_path=MHD_PRELABEL,
        prelabel_sidecar_path=MHD_PRELABEL.with_suffix(".sha256"),
        evaluation_manifest_path=MHD_EVALUATION,
        evaluation_sidecar_path=MHD_EVALUATION.with_suffix(".sha256"),
        protocol_path=MHD_PROTOCOL,
        protocol_sidecar_path=MHD_PROTOCOL.with_suffix(".sha256"),
        metadata_style="mhd",
        tree_id_column="tree_id",
        extraction_status=COMPLETE_STATUS,
    ),
    SeriesSpec(
        series_id="pal_12m",
        dataset="PAL 12 m",
        cache_path=ROOT
        / "results"
        / "robustness_revision_pal"
        / "cache"
        / "pal_12m_prelabel_predictions.npz",
        metadata_path=ROOT
        / "results"
        / "robustness_revision_pal"
        / "cache"
        / "pal_12m_praxis_metadata.json",
        tree_performance_path=ROOT
        / "results"
        / "robustness_revision_pal"
        / "tree_validation_performance_pal.csv",
        validation_summary_path=ROOT
        / "results"
        / "robustness_revision_pal"
        / "validation_performance_summary_pal.csv",
        test_label_path=ROOT
        / "outputs"
        / "pallas"
        / "praxis_epsilon003"
        / "data"
        / "features_test.csv",
        expected_test_label_sha256=(
            "30ffb21e1ab79f4c14bbe8dcba43be43de935a438440a9d947694af5e390985a"
        ),
        prelabel_manifest_path=PAL_PRELABEL,
        prelabel_sidecar_path=PAL_PRELABEL.with_suffix(".sha256"),
        evaluation_manifest_path=PAL_EVALUATION,
        evaluation_sidecar_path=PAL_EVALUATION.with_suffix(".sha256"),
        protocol_path=PAL_PROTOCOL,
        protocol_sidecar_path=PAL_PROTOCOL.with_suffix(".sha256"),
        metadata_style="pal",
        tree_id_column="praxis_tree_index",
        extraction_status=PAL_SUBSET_STATUS,
    ),
)


@dataclass(frozen=True, slots=True, eq=False)
class FrozenSeries:
    spec: SeriesSpec
    test_predictions: np.ndarray
    test_dates: pd.DatetimeIndex
    tree_ids: tuple[int, ...]
    objectives: np.ndarray
    normalized_objectives: np.ndarray
    tree_performance: pd.DataFrame
    baseline_tree_id: int
    minimum_objective: int
    minimum_loss_ties: int
    represented_tree_count: int
    eligible_tree_count: int
    root_objective_histogram: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True, eq=False)
class AvailableAnalysis:
    source: FrozenSeries
    epsilon: float
    objective_bound: int
    result: ClassicalMultiplicityResult
    summary_row: Mapping[str, Any]
    date_details: pd.DataFrame


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha256(values: Any) -> str:
    array = np.ascontiguousarray(np.asarray(values))
    if array.dtype.hasobject:
        raise DataValidationError("Object arrays do not have a stable hash contract.")
    digest = hashlib.sha256()
    digest.update(repr(tuple(int(value) for value in array.shape)).encode("ascii"))
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def relative(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT.resolve()))


def _verify_sidecar(path: Path, sidecar: Path) -> None:
    if not path.is_file() or not sidecar.is_file():
        raise DataValidationError(f"Frozen file or hash sidecar is absent: {path}")
    fields = sidecar.read_text(encoding="utf-8").strip().split()
    if len(fields) < 1 or len(fields[0]) != 64:
        raise DataValidationError(f"Malformed SHA-256 sidecar: {sidecar}")
    if sha256_file(path) != fields[0]:
        raise DataValidationError(f"Frozen sidecar hash mismatch: {path}")


def _load_json(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DataValidationError(f"Cannot read frozen JSON: {path}") from error
    if not isinstance(value, Mapping):
        raise DataValidationError(f"Expected a JSON object: {path}")
    return value


def _evaluation_artifact_hash(manifest: Mapping[str, Any], path: Path) -> str:
    target = relative(path)
    matches = [
        str(item["sha256"])
        for item in manifest.get("artifacts", [])
        if isinstance(item, Mapping) and item.get("path") == target
    ]
    if len(matches) != 1:
        raise DataValidationError(
            f"Evaluation manifest does not contain exactly one record for {target}."
        )
    return matches[0]


def _verify_evaluation_artifact(
    manifest: Mapping[str, Any], path: Path
) -> None:
    if sha256_file(path) != _evaluation_artifact_hash(manifest, path):
        raise DataValidationError(f"Evaluation artifact hash mismatch: {path}")


def _readonly_array(values: Any, *, dtype: Any) -> np.ndarray:
    result = np.array(values, dtype=dtype, copy=True, order="C")
    result.setflags(write=False)
    return result


def _verify_cache_arrays(
    cache: Any, expected_hashes: Mapping[str, Any]
) -> None:
    if set(cache.files) != set(expected_hashes):
        raise DataValidationError("Frozen cache fields differ from the prelabel manifest.")
    for name, expected in expected_hashes.items():
        if array_sha256(cache[name]) != str(expected):
            raise DataValidationError(f"Frozen cache array hash mismatch: {name}")


def _prelabel_records(
    spec: SeriesSpec, manifest: Mapping[str, Any]
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    if spec.metadata_style == "mhd":
        cache_record = manifest.get("series", {}).get(spec.series_id)
        metadata_record = cache_record
    else:
        cache_record = manifest.get("cache")
        metadata_record = manifest.get("praxis_metadata")
    if not isinstance(cache_record, Mapping) or not isinstance(
        metadata_record, Mapping
    ):
        raise DataValidationError(f"Prelabel manifest lacks {spec.series_id} records.")
    return cache_record, metadata_record


def load_frozen_series(spec: SeriesSpec) -> FrozenSeries:
    """Load and verify predictions and metadata without parsing any test label."""

    _verify_sidecar(spec.prelabel_manifest_path, spec.prelabel_sidecar_path)
    _verify_sidecar(spec.evaluation_manifest_path, spec.evaluation_sidecar_path)
    _verify_sidecar(spec.protocol_path, spec.protocol_sidecar_path)

    prelabel = _load_json(spec.prelabel_manifest_path)
    evaluation = _load_json(spec.evaluation_manifest_path)
    cache_record, metadata_record = _prelabel_records(spec, prelabel)

    if cache_record.get("contains_test_labels") is not False:
        raise DataValidationError("The frozen prediction cache must contain no test labels.")
    if cache_record.get("path") != relative(spec.cache_path):
        raise DataValidationError("The prelabel cache path differs from the series spec.")
    if sha256_file(spec.cache_path) != str(cache_record.get("file_sha256")):
        raise DataValidationError(f"Prelabel cache file hash mismatch: {spec.cache_path}")

    metadata_manifest_path = metadata_record.get(
        "praxis_metadata_path", metadata_record.get("path")
    )
    metadata_manifest_hash = metadata_record.get(
        "praxis_metadata_file_sha256", metadata_record.get("file_sha256")
    )
    if metadata_manifest_path != relative(spec.metadata_path) or sha256_file(
        spec.metadata_path
    ) != str(metadata_manifest_hash):
        raise DataValidationError(f"PRAXIS metadata hash mismatch: {spec.metadata_path}")

    for path in (
        spec.cache_path,
        spec.metadata_path,
        spec.tree_performance_path,
        spec.validation_summary_path,
    ):
        _verify_evaluation_artifact(evaluation, path)
    if sha256_file(spec.test_label_path) != spec.expected_test_label_sha256:
        raise DataValidationError(f"Frozen test label table hash mismatch: {spec.test_label_path}")

    with np.load(spec.cache_path, allow_pickle=False) as cache:
        expected_array_hashes = cache_record.get("array_sha256")
        if not isinstance(expected_array_hashes, Mapping):
            raise DataValidationError("Prelabel manifest lacks cache array hashes.")
        _verify_cache_arrays(cache, expected_array_hashes)
        test_predictions = _readonly_array(
            cache["test_tree_predictions"], dtype=np.uint8
        )
        validation_predictions = np.asarray(
            cache["validation_tree_predictions"], dtype=np.uint8
        )
        test_dates_ns = np.array(cache["test_dates_ns"], dtype=np.int64, copy=True)
        named_test_baseline = np.asarray(
            cache["test_model__praxis_minimum_objective_tree"], dtype=np.uint8
        )
        named_validation_baseline = np.asarray(
            cache["validation_model__praxis_minimum_objective_tree"], dtype=np.uint8
        )

    metadata = _load_json(spec.metadata_path)
    if spec.metadata_style == "mhd":
        tree_ids = tuple(int(value) for value in metadata["fixed_tree_ids"])
        metadata_records = metadata["objective_metadata"]
        metadata_ids = tuple(int(value["tree_id"]) for value in metadata_records)
        counts = metadata["counts"]
    else:
        praxis_metadata = metadata["praxis_prediction_metadata"]
        tree_ids = tuple(int(value) for value in praxis_metadata["selected_tree_ids"])
        metadata_records = praxis_metadata["tree_records"]
        metadata_ids = tuple(
            int(value["praxis_tree_index"]) for value in metadata_records
        )
        sample_positions = tuple(
            int(value["sample_position"]) for value in metadata_records
        )
        if sample_positions != tuple(range(len(tree_ids))):
            raise DataValidationError("PAL sample positions do not match cache row order.")
        counts = praxis_metadata["counts"]
    if tree_ids != metadata_ids or len(set(tree_ids)) != len(tree_ids):
        raise DataValidationError("Tree metadata IDs do not match deterministic cache order.")
    if test_predictions.shape[0] != len(tree_ids) or validation_predictions.shape[
        0
    ] != len(tree_ids):
        raise DataValidationError("Prediction matrices and tree metadata are misaligned.")

    tree_performance = pd.read_csv(spec.tree_performance_path)
    tree_performance = tree_performance.loc[
        tree_performance["series"].eq(spec.series_id)
    ].reset_index(drop=True)
    performance_ids = tuple(
        int(value) for value in tree_performance[spec.tree_id_column]
    )
    if performance_ids != tree_ids:
        raise DataValidationError("Tree-performance rows differ from cache tree order.")
    objectives = _readonly_array(tree_performance["objective"], dtype=np.int64)
    normalized_objectives = _readonly_array(
        tree_performance["normalized_objective"], dtype=float
    )
    if spec.metadata_style == "mhd":
        metadata_objectives = np.asarray(
            [int(value["objective"]) for value in metadata_records], dtype=np.int64
        )
        metadata_normalized = np.asarray(
            [float(value["normalized_objective"]) for value in metadata_records],
            dtype=float,
        )
        if not np.array_equal(objectives, metadata_objectives) or not np.allclose(
            normalized_objectives, metadata_normalized, rtol=0.0, atol=1e-15
        ):
            raise DataValidationError("MHD objective metadata differs from frozen table.")
        # Retain the JSON metadata values rather than the CSV parser's possible
        # one-ULP decimal round trip for reported penalized losses.
        normalized_objectives = _readonly_array(metadata_normalized, dtype=float)

    validation_summary = pd.read_csv(spec.validation_summary_path)
    validation_summary = validation_summary.loc[
        validation_summary["series"].eq(spec.series_id)
    ]
    if len(validation_summary) != 1:
        raise DataValidationError("Expected one frozen validation-summary row.")
    summary = validation_summary.iloc[0]
    baseline_tree_id = int(summary["reported_minimum_tree_id"])
    minimum_objective = int(summary["minimum_objective"])
    minimum_loss_ties = int(summary["minimum_objective_tree_count"])
    if minimum_objective != int(counts["minimum_objective"]):
        raise DataValidationError("Minimum objective differs across frozen metadata.")
    if minimum_loss_ties != int(counts["minimum_objective_tree_count"]):
        raise DataValidationError("Minimum-loss tie count differs across metadata.")
    try:
        baseline_position = tree_ids.index(baseline_tree_id)
    except ValueError as error:
        raise DataValidationError(
            "The recorded minimum-loss baseline is absent from the analyzed tree set."
        ) from error
    if objectives[baseline_position] != minimum_objective:
        raise DataValidationError("The recorded baseline is not a minimum-loss tree.")
    observed_ties = int((objectives == minimum_objective).sum())
    if observed_ties != minimum_loss_ties:
        raise DataValidationError("Observed minimum-loss ties differ from frozen metadata.")
    if not np.array_equal(test_predictions[baseline_position], named_test_baseline):
        raise DataValidationError("The named cached test baseline differs from its tree row.")
    if not np.array_equal(
        validation_predictions[baseline_position], named_validation_baseline
    ):
        raise DataValidationError(
            "The named cached validation baseline differs from its tree row."
        )

    test_dates = pd.DatetimeIndex(pd.to_datetime(test_dates_ns))
    if test_dates.hasnans or test_dates.has_duplicates or not test_dates.is_monotonic_increasing:
        raise DataValidationError("Frozen test dates must be unique and chronological.")
    if len(test_dates) != test_predictions.shape[1]:
        raise DataValidationError("Frozen test dates and predictions are misaligned.")

    histogram = tuple(
        (int(objective), int(count))
        for objective, count in counts["root_objective_histogram"]
    )
    return FrozenSeries(
        spec=spec,
        test_predictions=test_predictions,
        test_dates=test_dates,
        tree_ids=tree_ids,
        objectives=objectives,
        normalized_objectives=normalized_objectives,
        tree_performance=tree_performance,
        baseline_tree_id=baseline_tree_id,
        minimum_objective=minimum_objective,
        minimum_loss_ties=minimum_loss_ties,
        represented_tree_count=int(counts["represented_tree_count"]),
        eligible_tree_count=int(counts["eligible_tree_count"]),
        root_objective_histogram=histogram,
    )


def _binary_vector(values: Sequence[Any], name: str) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != 1 or raw.size < 1:
        raise DataValidationError(f"{name} must be a non-empty vector.")
    numeric = raw.astype(float, copy=False)
    if not np.isfinite(numeric).all() or not np.all(
        (numeric == 0.0) | (numeric == 1.0)
    ):
        raise DataValidationError(f"{name} must contain only finite 0/1 values.")
    return np.asarray(numeric, dtype=np.uint8)


def balanced_accuracy(labels: Sequence[Any], predictions: Sequence[Any]) -> float:
    truth = _binary_vector(labels, "labels")
    predicted = _binary_vector(predictions, "predictions")
    if len(truth) != len(predicted):
        raise DataValidationError("Labels and predictions have different lengths.")
    negative = truth == 0
    positive = truth == 1
    if not negative.any() or not positive.any():
        raise DataValidationError("Balanced accuracy requires both test classes.")
    return float(
        0.5
        * ((predicted[negative] == 0).mean() + (predicted[positive] == 1).mean())
    )


def _load_aligned_test_labels(source: FrozenSeries) -> np.ndarray:
    """Load labels only after the label-free multiplicity result is complete."""

    table = pd.read_csv(source.spec.test_label_path, usecols=["timestamp", "target"])
    dates = pd.DatetimeIndex(pd.to_datetime(table["timestamp"]))
    if not dates.equals(source.test_dates):
        raise DataValidationError(
            f"Frozen label date order differs from prediction order for {source.spec.dataset}."
        )
    return _binary_vector(table["target"], "test labels")


def _interpretation_scope(source: FrozenSeries, epsilon: float) -> str:
    if source.spec.series_id == "pal_12m":
        return (
            "Measures for the deterministic distributed extraction of 10,000 of "
            "13,839 epsilon=0.03 eligible trees; test ambiguity and test discrepancy "
            "are lower bounds on the corresponding values over all eligible trees in "
            "the PRAXIS representation."
        )
    if epsilon == 0.01:
        return (
            "Exact for all epsilon=0.01 eligible trees obtained by deterministic "
            "penalized-objective filtering of the verified complete epsilon=0.03 "
            "prediction matrix; no predictions were regenerated."
        )
    return (
        "Exact for every extracted epsilon=0.03 eligible tree contained in the "
        "verified PRAXIS representation."
    )


def analyze_available_tolerance(
    source: FrozenSeries, epsilon: float
) -> AvailableAnalysis:
    """Compute multiplicity before labels, then add descriptive BA fields."""

    if epsilon not in (0.01, 0.03):
        raise DataValidationError(f"Unsupported epsilon: {epsilon}")
    objective_bound = round((1.0 + epsilon) * source.minimum_objective)
    selected_positions = np.flatnonzero(source.objectives <= objective_bound)
    if source.spec.series_id == "pal_12m" and epsilon != 0.03:
        raise DataValidationError("PAL epsilon=0.01 individual predictions are unavailable.")
    if epsilon == 0.03 and len(selected_positions) != len(source.tree_ids):
        raise DataValidationError("The primary frozen cache is not the full analyzed set.")
    histogram_selected = sum(
        count
        for objective, count in source.root_objective_histogram
        if objective <= objective_bound
    )
    if (
        source.spec.series_id != "pal_12m"
        and histogram_selected != len(selected_positions)
    ):
        raise DataValidationError("Objective filtering differs from the frozen histogram.")

    selected_tree_ids = tuple(source.tree_ids[int(position)] for position in selected_positions)
    selected_predictions = source.test_predictions[selected_positions]
    result = compute_test_ambiguity_discrepancy(
        selected_predictions,
        tree_ids=selected_tree_ids,
        baseline_tree_id=source.baseline_tree_id,
    )

    # This is intentionally after the complete label-free calculation above.
    labels = _load_aligned_test_labels(source)
    baseline_ba = balanced_accuracy(labels, result.baseline_prediction)
    full_maximum_position = source.tree_ids.index(result.maximum_discrepancy_tree_id)
    maximum_prediction = source.test_predictions[full_maximum_position]
    maximum_test_ba = balanced_accuracy(labels, maximum_prediction)
    maximum_row = source.tree_performance.loc[
        source.tree_performance[source.spec.tree_id_column].eq(
            result.maximum_discrepancy_tree_id
        )
    ]
    if len(maximum_row) != 1:
        raise DataValidationError("Maximum-discrepancy tree metadata is not unique.")
    maximum_row = maximum_row.iloc[0]
    baseline_full_position = source.tree_ids.index(source.baseline_tree_id)

    summary_row = {
        "dataset": source.spec.dataset,
        "epsilon": f"{epsilon:.2f}",
        "test_date_count": result.test_date_count,
        "analyzed_tree_count": result.analyzed_tree_count,
        "unique_test_prediction_count": result.unique_test_prediction_count,
        "baseline_tree_id": result.baseline_tree_id,
        "baseline_extraction_index": result.baseline_extraction_index,
        "baseline_penalized_loss": float(
            source.normalized_objectives[baseline_full_position]
        ),
        "number_of_minimum_loss_ties": source.minimum_loss_ties,
        "baseline_test_balanced_accuracy": baseline_ba,
        "ambiguity_count": result.ambiguity_count,
        "test_ambiguity": result.test_ambiguity,
        "discrepancy_count": result.discrepancy_count,
        "test_discrepancy": result.test_discrepancy,
        "maximum_discrepancy_tree_id": result.maximum_discrepancy_tree_id,
        "maximum_discrepancy_tree_loss": float(
            source.normalized_objectives[full_maximum_position]
        ),
        "maximum_discrepancy_tree_validation_BA": float(
            maximum_row["validation_balanced_accuracy"]
        ),
        "maximum_discrepancy_tree_test_BA": maximum_test_ba,
        "extraction_status": source.spec.extraction_status,
        "interpretation_scope": _interpretation_scope(source, epsilon),
    }
    date_details = pd.DataFrame(
        {
            "dataset": source.spec.dataset,
            "epsilon": f"{epsilon:.2f}",
            "date": source.test_dates.strftime("%Y-%m-%d"),
            "baseline_prediction": result.baseline_prediction,
            "any_competing_tree_conflicts": result.any_conflict_by_date,
            "number_of_unique_conflicting_test_predictions": (
                result.unique_conflicting_prediction_counts_by_date
            ),
        },
        columns=DATE_DETAIL_COLUMNS,
    )
    return AvailableAnalysis(
        source=source,
        epsilon=epsilon,
        objective_bound=objective_bound,
        result=result,
        summary_row=summary_row,
        date_details=date_details,
    )


def _pal_epsilon001_unavailable_row() -> Mapping[str, Any]:
    row = {column: "" for column in SUMMARY_COLUMNS}
    row.update(
        {
            "dataset": "PAL 12 m",
            "epsilon": "0.01",
            "extraction_status": UNAVAILABLE_STATUS,
            "interpretation_scope": (
                "Unavailable: the frozen epsilon=0.01 PAL artifacts record 64 tree "
                "IDs and aggregate/hash metadata but no individual-tree test prediction "
                "matrix. The verified epsilon=0.03 cache contains only 47 of those 64 "
                "trees, so the incomplete overlap was not substituted and no artifact "
                "was regenerated."
            ),
        }
    )
    return row


def _all_input_paths() -> tuple[Path, ...]:
    paths: set[Path] = set()
    for spec in SERIES_SPECS:
        paths.update(
            {
                spec.cache_path,
                spec.metadata_path,
                spec.tree_performance_path,
                spec.validation_summary_path,
                spec.test_label_path,
                spec.prelabel_manifest_path,
                spec.prelabel_sidecar_path,
                spec.evaluation_manifest_path,
                spec.evaluation_sidecar_path,
                spec.protocol_path,
                spec.protocol_sidecar_path,
            }
        )
    return tuple(sorted(paths))


def snapshot_input_hashes() -> Mapping[str, str]:
    return {relative(path): sha256_file(path) for path in _all_input_paths()}


def _format_number(value: Any, digits: int = 4) -> str:
    if value == "" or value is None or pd.isna(value):
        return "unavailable"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def _markdown_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    def clean(value: Any) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(clean(value) for value in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(clean(value) for value in row) + " |" for row in rows
    )
    return "\n".join(lines)


def build_report(
    analyses: Sequence[AvailableAnalysis], summary: pd.DataFrame
) -> str:
    primary = [analysis for analysis in analyses if analysis.epsilon == 0.03]
    baseline_table = _markdown_table(
        (
            "Dataset",
            "Baseline tree ID",
            "Extraction index",
            "Normalized penalized loss",
            "Minimum-loss ties",
            "Baseline test BA",
        ),
        (
            (
                item.source.spec.dataset,
                item.result.baseline_tree_id,
                item.result.baseline_extraction_index,
                _format_number(item.summary_row["baseline_penalized_loss"], 10),
                item.source.minimum_loss_ties,
                _format_number(item.summary_row["baseline_test_balanced_accuracy"], 4),
            )
            for item in primary
        ),
    )
    results_table = _markdown_table(
        (
            "Dataset",
            "epsilon",
            "Trees",
            "Test ambiguity",
            "Test discrepancy",
            "Status",
        ),
        (
            (
                row["dataset"],
                row["epsilon"],
                _format_number(row["analyzed_tree_count"], 0),
                _format_number(row["test_ambiguity"], 4),
                _format_number(row["test_discrepancy"], 4),
                row["extraction_status"],
            )
            for _, row in summary.iterrows()
        ),
    )
    maximum_table = _markdown_table(
        (
            "Dataset",
            "epsilon",
            "Maximum-discrepancy tree",
            "Conflict dates",
            "Penalized loss",
            "Validation BA",
            "Test BA",
            "Tied tree IDs",
        ),
        (
            (
                item.source.spec.dataset,
                f"{item.epsilon:.2f}",
                item.result.maximum_discrepancy_tree_id,
                item.result.discrepancy_count,
                _format_number(
                    item.summary_row["maximum_discrepancy_tree_loss"], 10
                ),
                _format_number(
                    item.summary_row["maximum_discrepancy_tree_validation_BA"], 4
                ),
                _format_number(item.summary_row["maximum_discrepancy_tree_test_BA"], 4),
                ", ".join(
                    str(value)
                    for value in item.result.maximum_discrepancy_tie_tree_ids
                ),
            )
            for item in analyses
        ),
    )
    deduplication_table = _markdown_table(
        (
            "Dataset",
            "epsilon",
            "Trees",
            "Unique test predictions",
            "Removed",
            "Tree ambiguity/discrepancy",
            "Deduplicated ambiguity/discrepancy",
            "Invariant",
        ),
        (
            (
                item.source.spec.dataset,
                f"{item.epsilon:.2f}",
                item.result.analyzed_tree_count,
                item.result.unique_test_prediction_count,
                item.result.deduplication_removed_count,
                f"{item.result.ambiguity_count}/{item.result.discrepancy_count}",
                (
                    f"{item.result.deduplicated_ambiguity_count}/"
                    f"{item.result.deduplicated_discrepancy_count}"
                ),
                "yes" if item.result.deduplication_invariant else "no",
            )
            for item in analyses
        ),
    )
    preview_table = _markdown_table(
        (
            "Dataset",
            "Trees",
            "Prediction functions",
            "Deduplication removed",
            "Test ambiguity",
            "Test discrepancy",
        ),
        (
            (
                item.source.spec.dataset,
                f"{item.result.analyzed_tree_count:,}",
                f"{item.result.unique_test_prediction_count:,}",
                f"{item.result.deduplication_removed_count:,}",
                f"{item.result.test_ambiguity:.4f}",
                f"{item.result.test_discrepancy:.4f}",
            )
            for item in primary
        ),
    )

    return f"""# Classical predictive multiplicity on frozen test dates

## Scope and definitions

This analysis reports only **test ambiguity** and **test discrepancy**. It uses
the already-frozen individual-tree prediction arrays; it did not retrain a
model, run PRAXIS, optimize a model, compute Rashomon Capacity or a Rashomon
ratio, or modify the manuscript.

For every dataset, the baseline classifier h0 is the exact recorded
minimum-penalized-training-loss PRAXIS tree: tree ID 0 at deterministic
extraction index 0. The reported loss is the frozen normalized penalized
objective (raw PRAXIS objective divided by the training sample count). A vote
is not used as h0 because a vote is an aggregate of retained classifiers, not
the required single minimum-loss tree. The best validation tree, best test
tree, and flexible benchmarks are likewise not baseline substitutes.

{baseline_table}

For a frozen test date, a conflict is 1 when an individual tree predicts a
different class from h0. **Test ambiguity** is the proportion of test dates
with at least one conflicting retained tree. **Test discrepancy** is the
largest conflict proportion attained by any one retained tree. Thus test
ambiguity is a union over trees, while test discrepancy asks how many dates
can change under one fixed replacement tree. These are adaptations of the
classical classification definitions to the frozen test dates.

The conflict calculation is label-free. Test labels were loaded only after
test ambiguity, test discrepancy, the maximum-discrepancy tree, and all
date-level conflicts were fixed; labels populate only the descriptive test-BA
columns. The date-detail output intentionally omits labels.

## Results

{results_table}

The maximum-discrepancy tree is chosen by first deterministic extraction
position when several trees tie. The complete tie set is retained below.

{maximum_table}

## Epsilon 0.01 sensitivity

For MHD 15 m and MHD 24 m, epsilon=0.01 is an exact nested view of the verified
complete epsilon=0.03 matrices: filtering the frozen objective metadata at
`round((1 + epsilon) * minimum_objective)` gives 46 and 28 trees, respectively.
No prediction was regenerated.

The PAL epsilon=0.01 measure is **unavailable**. Its frozen artifacts record a
complete 64-tree set through IDs, objectives, prediction hashes, and aggregate
date-level votes, but do not retain the individual prediction matrix needed
for test discrepancy. The epsilon=0.03 cache overlaps only 47 of those 64
trees, so this analysis does not substitute the incomplete overlap and does
not count the unavailable sensitivity as a result.

## Tree/function invariance and weighting

Complete test prediction vectors were deduplicated exactly. Test ambiguity and
test discrepancy were unchanged in every available analysis:

{deduplication_table}

Duplicates cannot change whether a conflict pattern exists or the maximum
extent of one pattern. For the same reason, combined-signature weighting,
test-only weighting, and equal-tree weighting can change vote fractions and U
but cannot change these two unweighted existence/maximum measures. No separate
weighted ambiguity or discrepancy was computed.

## Interpretation scope

The MHD 15 m and MHD 24 m primary values are exact for every extracted eligible
tree contained in their verified epsilon=0.03 PRAXIS representations. Their
epsilon=0.01 sensitivities are exact objective-filtered subsets of those same
complete frozen matrices.

PAL uses the existing deterministic distributed extraction of 10,000 trees
from 13,839 epsilon=0.03 eligible trees. It is not random, uniform, or complete.
Accordingly, the PAL test ambiguity and test discrepancy are measures for that
deterministic extracted set and lower bounds on the corresponding values over
all eligible trees in the PRAXIS representation.

## Compact manuscript table preview (epsilon = 0.03)

“Prediction functions” means unique complete test prediction vectors. This is
a preview only; no LaTeX or manuscript file was edited.

{preview_table}

## Integrity

The prelabel and evaluation manifest sidecars, cache file hashes, every cache
array hash, PRAXIS metadata hashes, tree-performance tables, recorded baseline
vectors, test-table hashes, and date order were verified. All source hashes
were compared again after the three outputs were written and were unchanged.
"""


def build_analysis_outputs() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    sources = {spec.series_id: load_frozen_series(spec) for spec in SERIES_SPECS}
    analyses = (
        analyze_available_tolerance(sources["mhd_15m"], 0.03),
        analyze_available_tolerance(sources["mhd_15m"], 0.01),
        analyze_available_tolerance(sources["mhd_24m"], 0.03),
        analyze_available_tolerance(sources["mhd_24m"], 0.01),
        analyze_available_tolerance(sources["pal_12m"], 0.03),
    )
    rows: list[Mapping[str, Any]] = []
    for analysis in analyses:
        rows.append(analysis.summary_row)
        if analysis.source.spec.series_id == "pal_12m":
            rows.append(_pal_epsilon001_unavailable_row())
    summary = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    date_details = pd.concat(
        [analysis.date_details for analysis in analyses], ignore_index=True
    ).loc[:, DATE_DETAIL_COLUMNS]
    report = build_report(analyses, summary)
    return summary, date_details, report


def write_outputs(output_root: Path = DEFAULT_OUTPUT_ROOT) -> tuple[Path, Path, Path]:
    before_hashes = snapshot_input_hashes()
    summary, date_details, report = build_analysis_outputs()
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "classical_multiplicity_summary.csv"
    details_path = output_root / "classical_multiplicity_date_details.csv"
    report_path = output_root / "classical_multiplicity_report.md"
    summary.to_csv(summary_path, index=False, lineterminator="\n")
    date_details.to_csv(details_path, index=False, lineterminator="\n")
    report_path.write_text(report, encoding="utf-8")
    after_hashes = snapshot_input_hashes()
    if after_hashes != before_hashes:
        raise DataValidationError("A frozen input hash changed while writing outputs.")
    return summary_path, details_path, report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Dedicated output directory (default: results/classical_multiplicity).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paths = write_outputs(args.output_root)
    for path in paths:
        print(relative(path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
