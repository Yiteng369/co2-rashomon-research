#!/usr/bin/env python3
"""Leakage-controlled predictive-performance revision for MHD 24 m and 15 m.

The driver has an intentionally hard process boundary:

``develop-freeze``
    Reads training and validation artifacts only, performs every model and
    ensemble decision, and writes an immutable pre-test YAML selection.

``evaluate-frozen``
    Refuses a missing or altered YAML, materializes exactly the frozen test
    predictions, and only then reads test labels for final reporting.

The MHD test results were historically exposed before this revision.  This
barrier therefore prevents further iterative use; it cannot turn either test
partition back into a pristine holdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import queue
import subprocess
import time
import traceback
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import psutil
import yaml

from co2_rashomon.errors import DataValidationError

os.environ.setdefault("MPLCONFIGDIR", "/tmp/predictive-performance-revision-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/predictive-performance-revision-cache")

try:
    from scripts import predictive_revision_models as models
    from scripts import predictive_revision_praxis as praxis_helpers
except ModuleNotFoundError as error:  # Direct execution from scripts/.
    if error.name != "scripts":
        raise
    import predictive_revision_models as models  # type: ignore[no-redef]
    import predictive_revision_praxis as praxis_helpers  # type: ignore[no-redef]


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = ROOT / "results" / "predictive_performance_revision"
FREEZE_FILENAME = "frozen_final_pipeline.yaml"
ATTACHMENT_SHA256 = "72ff924b9edf710135b6e9608a351529e394c629d4b69850acf81553c12baf05"
SCHEMA_VERSION = "predictive-performance-revision-v1"
RANDOM_SEED = 42
MATERIAL_BA = 0.020
MID_SIXTIES_BA = 0.640
MAX_ELIGIBLE_TREES = 10_000
MAX_REPRESENTED_TREES = 5_000_000
CAPACITY_RSS_BYTES = 4 * 1024**3
CAPACITY_TIMEOUT_SECONDS = praxis_helpers.CAPACITY_SCREEN_PROCESS_TIMEOUT_SECONDS
TOP_K = praxis_helpers.TOP_K_VALUES
ALPHAS = (0.00, 0.25, 0.50, 0.75, 1.00)


@dataclass(frozen=True)
class StationSpec:
    series_id: str
    label: str
    height_m: int
    artifact_root: Path
    expected_eligible_trees: int
    original_reference_model: str
    original_reference_test_ba: float
    expected_hashes: Mapping[str, str]


STATIONS = (
    StationSpec(
        series_id="mhd_24m",
        label="MHD 24 m",
        height_m=24,
        artifact_root=ROOT / "outputs" / "mhd_24m" / "praxis_epsilon001",
        expected_eligible_trees=5_978,
        original_reference_model="previous_praxis_minimum_objective_tree",
        original_reference_test_ba=0.638502,
        expected_hashes={
            "data/features_train.csv": "b0d36a86c7b78fa41d1004a12b3f89aea46b691ca55a28d04807bcf4b23b0a22",
            "data/features_validation.csv": "0cda04c97e0dc60d33c87fe5c03f50e091c29019bb4188a05e1f16853cd67191",
            "data/features_test.csv": "3cba16aa1be9fac5e41f14411cc7fb5e9337330e3cf548f71b73102acd3bce23",
            "data/binary_train.csv": "c1ef452f6cf2fd774dc112027c28664d84fc9b28b9180971f3c85e87932bfd39",
            "data/binary_validation.csv": "855c16dc65598813c536cfe52cc988bdf0d72dd5069908467090ae1c159067fd",
            "data/binary_test.csv": "8614a8735a48cedee1d55c70778173bfd2f616ea933d48322bad6a4159d552db",
        },
    ),
    StationSpec(
        series_id="mhd_15m",
        label="MHD 15 m",
        height_m=15,
        artifact_root=ROOT / "outputs" / "pilot",
        expected_eligible_trees=9_542,
        original_reference_model="original_greedy_cart_depth3",
        original_reference_test_ba=0.6329081053007433,
        expected_hashes={
            "data/features_train.csv": "08938a045c436e86d8f6178543d4c7982d02a776962eb09883c12fdc912d3510",
            "data/features_validation.csv": "96b92837ceb37e7183c3d3e36d3fd23ce28dc7cf57b03bb965a8f207e384a646",
            "data/features_test.csv": "0c74b4feea0d9c8741ea61c874f86a55c3ca47bf3688966b9c2c4af0a689ad91",
            "data/binary_train.csv": "ba7a4d9c90664b251a7c6615f16af9ccff7baddc44468be15f493e1a587d4544",
            "data/binary_validation.csv": "b70b6d91648458c8b53a114972b1d64c463e3bb3052158085aa1efea6302621e",
            "data/binary_test.csv": "b1bdbc425a9e31c7fc98d6fe337f1142e3fc5e269fb57e64687774949bb22945",
        },
    ),
)


MODEL_SIMPLICITY = {
    "logistic_regression": 0,
    "cart": 1,
    "cart_capacity": 1,
    "hist_gradient_boosting": 2,
    "gradient_boosting": 3,
    "extra_trees": 4,
    "random_forest": 5,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(
        normalize(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def normalize(value: Any) -> Any:
    if is_dataclass(value):
        return {field.name: normalize(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): normalize(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [normalize(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def git_head() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def verify_development_hashes(spec: StationSpec) -> dict[str, str]:
    """Verify train/validation only.  Test files are deliberately not opened."""

    observed: dict[str, str] = {}
    for relative in (
        "data/features_train.csv",
        "data/features_validation.csv",
        "data/binary_train.csv",
        "data/binary_validation.csv",
    ):
        path = spec.artifact_root / relative
        value = sha256_file(path)
        expected = spec.expected_hashes[relative]
        if value != expected:
            raise DataValidationError(
                f"Frozen development artifact changed for {spec.series_id}/{relative}: "
                f"{value} != {expected}"
            )
        observed[relative] = value
    return observed


def verify_test_hashes(spec: StationSpec) -> dict[str, str]:
    observed: dict[str, str] = {}
    for relative in ("data/features_test.csv", "data/binary_test.csv"):
        value = sha256_file(spec.artifact_root / relative)
        expected = spec.expected_hashes[relative]
        if value != expected:
            raise DataValidationError(
                f"Frozen test artifact changed for {spec.series_id}/{relative}: "
                f"{value} != {expected}"
            )
        observed[relative] = value
    return observed


def _metrics_dict(value: praxis_helpers.ValidationMetrics) -> dict[str, Any]:
    return normalize(value)


def _threshold_record(
    result: models.TunedModelResult,
    selection: models.ThresholdSelection,
) -> dict[str, Any]:
    return {
        "series": result.series_id,
        "representation": result.representation,
        "model": result.model,
        **selection.as_record(),
    }


def _flexible_state(
    result: models.TunedModelResult,
    threshold: models.ThresholdSelection,
    *,
    candidate_id: str | None = None,
) -> dict[str, Any]:
    return {
        "candidate_id": candidate_id
        or f"{result.representation}:{result.model}",
        "candidate_type": "sklearn",
        "representation": result.representation,
        "model": result.model,
        "hyperparameters": dict(result.selected_hyperparameters),
        "full_parameters": dict(result.selected_full_parameters),
        "cv_mean_balanced_accuracy": result.cv_mean_balanced_accuracy,
        "cv_fold_balanced_accuracy": list(result.cv_fold_balanced_accuracy),
        "selected_threshold": threshold.selected_threshold,
        "validation_metrics": dict(threshold.selected_metrics),
        "validation_scores": result.validation_positive_probabilities,
        "simplicity_rank": MODEL_SIMPLICITY[result.model],
    }


def _select_best_flexible(candidates: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not candidates:
        raise DataValidationError("No flexible model candidates were produced.")
    return sorted(
        candidates,
        key=lambda item: (
            -float(item["validation_metrics"]["balanced_accuracy"]),
            -float(item["cv_mean_balanced_accuracy"]),
            int(item["simplicity_rank"]),
            str(item["candidate_id"]),
        ),
    )[0]


def _capacity_worker_entry(result_queue: Any, payload: Any) -> None:
    try:
        result = praxis_helpers.capacity_screen_worker(payload)
        result_queue.put(("ok", result))
    except BaseException as error:  # Child boundary: serialize failure, never hide it.
        result_queue.put(("error", type(error).__name__, str(error), traceback.format_exc()))


def run_capacity_preflight(
    data: models.DevelopmentData,
    station: StationSpec,
    spec: praxis_helpers.PraxisSpec,
) -> tuple[praxis_helpers.CapacityScreenResult | None, dict[str, Any]]:
    payload = praxis_helpers.CapacityScreenPayload(
        series_id=station.series_id,
        spec=spec,
        x_train=data.binary_train.to_numpy(dtype=np.uint8),
        y_train=data.y_train.to_numpy(dtype=np.uint8),
        x_validation=data.binary_validation.to_numpy(dtype=np.uint8),
        y_validation=data.y_validation.to_numpy(dtype=np.uint8),
    )
    context = mp.get_context("spawn")
    result_queue = context.Queue()
    process = context.Process(
        target=_capacity_worker_entry,
        args=(result_queue, payload),
        name=f"capacity-{station.series_id}-d{spec.depth}-l{spec.lambda_reg}",
    )
    started = time.perf_counter()
    process.start()
    deadline = started + CAPACITY_TIMEOUT_SECONDS
    peak_rss_bytes = 0
    memory_exceeded = False
    while process.is_alive() and time.perf_counter() < deadline:
        process.join(0.25)
        if not process.is_alive():
            break
        try:
            observed_rss = int(psutil.Process(process.pid).memory_info().rss)
        except psutil.NoSuchProcess:
            observed_rss = 0
        if observed_rss:
            peak_rss_bytes = max(peak_rss_bytes, observed_rss)
            if peak_rss_bytes > CAPACITY_RSS_BYTES:
                memory_exceeded = True
                process.terminate()
                process.join()
                break
    elapsed = time.perf_counter() - started
    base = {
        "series": station.series_id,
        "representation": "binary",
        "candidate_family": "praxis",
        "depth": spec.depth,
        "lambda_reg": spec.lambda_reg,
        "epsilon": spec.epsilon,
        "lookahead_k": spec.lookahead_k,
        "expected_cost_before_launch": (
            "isolated full native fit/count; exactly one minimum-tree validation "
            f"prediction; wall guard={CAPACITY_TIMEOUT_SECONDS}s; RSS guard=4GiB"
        ),
        "caller_elapsed_seconds": elapsed,
        "observed_peak_worker_rss_bytes": peak_rss_bytes,
        "final_test_accessed": False,
    }
    if memory_exceeded:
        return None, {
            **base,
            "status": "memory_limit_exceeded",
            "error": "Exceeded the 4 GiB parent-observed RSS guard",
            "feasible_for_full_set": False,
        }
    if process.is_alive():
        process.terminate()
        process.join()
        return None, {
            **base,
            "status": "timeout",
            "error": f"Exceeded {CAPACITY_TIMEOUT_SECONDS}s wall guard",
            "feasible_for_full_set": False,
        }
    try:
        message = result_queue.get(timeout=2.0)
    except queue.Empty:
        return None, {
            **base,
            "status": "worker_failed_without_result",
            "error": f"exit_code={process.exitcode}",
            "feasible_for_full_set": False,
        }
    if message[0] == "error":
        return None, {
            **base,
            "status": "error",
            "error": f"{message[1]}: {message[2]}",
            "traceback": message[3],
            "feasible_for_full_set": False,
        }
    result: praxis_helpers.CapacityScreenResult = message[1]
    counts = result.counts
    feasible = bool(
        counts.eligible_tree_count <= MAX_ELIGIBLE_TREES
        and counts.represented_tree_count <= MAX_REPRESENTED_TREES
    )
    return result, {
        **base,
        "status": "completed",
        "praxis_version": result.praxis_version,
        "minimum_objective": counts.minimum_objective,
        "eligible_objective_bound": counts.eligible_objective_bound,
        "internal_objective_bound": counts.internal_objective_bound,
        "represented_tree_count": counts.represented_tree_count,
        "eligible_tree_count": counts.eligible_tree_count,
        "minimum_objective_tree_count": counts.minimum_objective_tree_count,
        "minimum_tree_validation_prediction_sha256": (
            result.minimum_tree.validation_prediction_sha256
        ),
        **{
            f"minimum_tree_validation_{key}": value
            for key, value in _metrics_dict(result.minimum_tree.metrics).items()
        },
        "fit_runtime_seconds": result.fit_runtime_seconds,
        "count_runtime_seconds": result.count_runtime_seconds,
        "materialized_tree_count": result.materialized_tree_count,
        "projected_full_validation_prediction_cells": (
            counts.eligible_tree_count * len(data.binary_validation)
        ),
        "feasible_for_full_set": feasible,
        "feasibility_rule": (
            f"eligible<={MAX_ELIGIBLE_TREES} and represented<={MAX_REPRESENTED_TREES}"
        ),
    }


def _praxis_pool(
    data: models.DevelopmentData,
    station: StationSpec,
    spec: praxis_helpers.PraxisSpec,
    pool_id: str,
) -> tuple[
    praxis_helpers.PraxisSelectionSession,
    praxis_helpers.FrozenPraxisSelection,
    list[dict[str, Any]],
]:
    session = praxis_helpers.PraxisSelectionSession.fit(
        data.binary_train, data.y_train, spec
    )
    frozen = praxis_helpers.freeze_validation_selection(
        series_id=station.series_id,
        session=session,
        x_validation=data.binary_validation,
        y_validation=data.y_validation,
        max_eligible_trees=MAX_ELIGIBLE_TREES,
    )
    rows: list[dict[str, Any]] = []
    full_metrics = _metrics_dict(frozen.full_validation_signature_vote_metrics)
    for selection in frozen.top_k:
        metrics = (
            _metrics_dict(selection.validation_signature_vote_metrics)
            if selection.validation_signature_vote_metrics is not None
            else {}
        )
        rows.append(
            {
                "series": station.series_id,
                "pool_id": pool_id,
                "depth": spec.depth,
                "lambda_reg": spec.lambda_reg,
                "epsilon": spec.epsilon,
                "represented_tree_count": frozen.counts.represented_tree_count,
                "eligible_tree_count": frozen.counts.eligible_tree_count,
                "k": selection.requested_k,
                "available": selection.available,
                "ranking_rule": frozen.ranking_rule,
                "frozen_tree_ids_json": json.dumps(list(selection.tree_ids)),
                "frozen_tree_ids_sha256": sha256_json(selection.tree_ids),
                "validation_function_count": len(selection.validation_signature_groups),
                **{
                    f"validation_{key}": value for key, value in metrics.items()
                },
                "full_validation_function_count": len(
                    frozen.full_validation_signature_groups
                ),
                **{
                    f"full_validation_vote_{key}": value
                    for key, value in full_metrics.items()
                },
                "validation_ba_gain_over_full": (
                    metrics.get("balanced_accuracy", np.nan)
                    - full_metrics["balanced_accuracy"]
                ),
                "validation_signature_dedup_only": True,
                "final_test_accessed": False,
            }
        )
    available = [row for row in rows if row["available"]]
    best = sorted(
        available,
        key=lambda row: (-float(row["validation_balanced_accuracy"]), int(row["k"])),
    )[0]
    for row in rows:
        row["selected_k_within_pool"] = bool(
            row["available"] and int(row["k"]) == int(best["k"])
        )
    return session, frozen, rows


def _sparse_validation_score(
    session: praxis_helpers.PraxisSelectionSession,
    frozen: praxis_helpers.FrozenPraxisSelection,
    k: int,
    x_validation: pd.DataFrame,
) -> np.ndarray:
    selection = next(item for item in frozen.top_k if item.requested_k == k)
    if not selection.available:
        raise DataValidationError(f"Frozen k={k} is unavailable.")
    representatives = [
        group.representative_tree_id for group in selection.validation_signature_groups
    ]
    predictions = np.vstack(
        [
            session._validation_prediction(
                tree_id, x_validation.to_numpy(dtype=np.uint8)
            )
            for tree_id in representatives
        ]
    )
    score = predictions.mean(axis=0)
    vote = (score >= 0.5).astype(np.uint8)
    if praxis_helpers.prediction_sha256(vote) != selection.validation_signature_vote_sha256:
        raise DataValidationError("Sparse validation score does not recreate the frozen vote.")
    return score


def _capacity_cart_state(
    data: models.DevelopmentData,
    screening: models.CartCapacityScreeningResult,
) -> tuple[dict[str, Any], dict[str, Any]]:
    selected = dict(
        screening.candidate_results[screening.selected_candidate_position_by_cv]
    )
    parameters = {
        "max_depth": int(selected["max_depth"]),
        "min_samples_leaf": int(selected["min_samples_leaf"]),
    }
    x_train, x_validation = models.representation_outer_matrices(
        data, screening.representation
    )
    estimator = models.make_estimator("cart", parameters)
    estimator.fit(x_train, data.y_train.to_numpy(dtype=np.uint8))
    scores = models.positive_class_probability(estimator, x_validation)
    threshold = models.select_validation_threshold(data.y_validation, scores)
    state = {
        "candidate_id": f"{screening.representation}:cart_capacity",
        "candidate_type": "sklearn",
        "representation": screening.representation,
        "model": "cart_capacity",
        "hyperparameters": parameters,
        "full_parameters": models.full_model_parameters("cart", parameters),
        "cv_mean_balanced_accuracy": float(selected["cv_mean_balanced_accuracy"]),
        "cv_fold_balanced_accuracy": json.loads(
            selected["cv_fold_balanced_accuracy_json"]
        ),
        "selected_threshold": threshold.selected_threshold,
        "validation_metrics": dict(threshold.selected_metrics),
        "validation_scores": scores,
        "simplicity_rank": MODEL_SIMPLICITY["cart_capacity"],
    }
    threshold_row = {
        "series": data.series_id,
        "representation": screening.representation,
        "model": "cart_capacity_cv_selected",
        **threshold.as_record(),
    }
    return state, threshold_row


def _blend_rows_and_state(
    *,
    series_id: str,
    y_validation: pd.Series,
    flexible: dict[str, Any],
    sparse: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    flexible_score = np.asarray(flexible["validation_scores"], dtype=float)
    sparse_score = np.asarray(sparse["validation_scores"], dtype=float)
    if flexible_score.shape != sparse_score.shape:
        raise DataValidationError("Blend component validation scores are not aligned.")
    for alpha in ALPHAS:
        combined = alpha * flexible_score + (1.0 - alpha) * sparse_score
        for threshold in models.THRESHOLD_GRID:
            metrics = models.metric_record(
                y_validation, models.predict_at_threshold(combined, threshold)
            )
            rows.append(
                {
                    "series": series_id,
                    "flexible_candidate_id": flexible["candidate_id"],
                    "sparse_candidate_id": sparse["candidate_id"],
                    "alpha": alpha,
                    "threshold": threshold,
                    **{f"validation_{key}": value for key, value in metrics.items()},
                    "selected": False,
                    "selection_used_validation_only": True,
                    "final_test_accessed": False,
                }
            )

    def tie_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
        alpha = float(row["alpha"])
        threshold = float(row["threshold"])
        endpoint = alpha in {0.0, 1.0}
        endpoint_preference = 0 if endpoint else 1
        alpha_preference = 0 if np.isclose(alpha, 1.0) else 1
        return (
            -float(row["validation_balanced_accuracy"]),
            endpoint_preference,
            abs(threshold - 0.5),
            threshold,
            alpha_preference,
            ALPHAS.index(alpha),
        )

    selected = sorted(rows, key=tie_key)[0]
    selected["selected"] = True
    alpha = float(selected["alpha"])
    combined = alpha * flexible_score + (1.0 - alpha) * sparse_score
    state = {
        "candidate_id": f"blend:{flexible['candidate_id']}:{sparse['candidate_id']}",
        "candidate_type": "blend",
        "flexible_candidate_id": flexible["candidate_id"],
        "sparse_candidate_id": sparse["candidate_id"],
        "alpha": alpha,
        "selected_threshold": float(selected["threshold"]),
        "validation_metrics": {
            key: float(selected[f"validation_{key}"])
            for key in ("accuracy", "balanced_accuracy", "f1", "mcc")
        },
        "validation_scores": combined,
        "cv_mean_balanced_accuracy": flexible["cv_mean_balanced_accuracy"],
        "simplicity_rank": 10 if alpha not in {0.0, 1.0} else 0,
    }
    return rows, state


def _final_candidate(
    *,
    best_flexible: dict[str, Any],
    sparse: dict[str, Any],
    blend: dict[str, Any],
) -> dict[str, Any]:
    # Keep an endpoint blend explicitly linked to its frozen component.  The
    # candidate tie rule still prefers the corresponding single component when
    # that exact component is present in the final candidate pool.
    candidates = [best_flexible, sparse, blend]

    def candidate_key(item: Mapping[str, Any]) -> tuple[Any, ...]:
        cv_value = item.get("cv_mean_balanced_accuracy")
        cv_key = -float(cv_value) if cv_value is not None else np.inf
        type_rank = {"sklearn": 0, "sparse": 1, "blend": 2}[str(item["candidate_type"])]
        return (
            -float(item["validation_metrics"]["balanced_accuracy"]),
            cv_key,
            type_rank,
            int(item.get("simplicity_rank", 99)),
            str(item["candidate_id"]),
        )

    return dict(sorted(candidates, key=candidate_key)[0])


def _fold_audit(data: models.DevelopmentData) -> list[dict[str, Any]]:
    audit: list[dict[str, Any]] = []
    for fold, (fit_positions, score_positions) in enumerate(data.folds, 1):
        audit.append(
            {
                "fold": fold,
                "fit_n": len(fit_positions),
                "fit_start": str(data.train_frame.index[fit_positions[0]].date()),
                "fit_end": str(data.train_frame.index[fit_positions[-1]].date()),
                "validation_n": len(score_positions),
                "validation_start": str(
                    data.train_frame.index[score_positions[0]].date()
                ),
                "validation_end": str(
                    data.train_frame.index[score_positions[-1]].date()
                ),
                "calendar_gap_days": int(
                    (
                        data.train_frame.index[score_positions[0]]
                        - data.train_frame.index[fit_positions[-1]]
                    ).days
                ),
            }
        )
    return audit


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False)


def develop_and_freeze(output_root: Path) -> None:
    freeze_path = output_root / FREEZE_FILENAME
    if freeze_path.exists():
        raise DataValidationError(
            f"Refusing to overwrite immutable frozen selection: {freeze_path}"
        )
    output_root.mkdir(parents=True, exist_ok=True)
    representation_rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    topk_rows: list[dict[str, Any]] = []
    capacity_rows: list[dict[str, Any]] = []
    blend_rows: list[dict[str, Any]] = []
    station_freezes: dict[str, Any] = {}

    for station in STATIONS:
        print(f"[{station.label}] loading train/validation only", flush=True)
        hashes = verify_development_hashes(station)
        data = models.load_development_data(
            station.artifact_root, series_id=station.series_id
        )
        tuned_results = models.tune_all_models(data)
        flexible_states: list[dict[str, Any]] = []
        for result in tuned_results:
            threshold = models.select_validation_threshold(
                data.y_validation, result.validation_positive_probabilities
            )
            row = {
                "schema_version": SCHEMA_VERSION,
                "height_m": station.height_m,
                "completed_benchmark_representation": (
                    "continuous" if station.series_id == "mhd_24m" else "not_applicable"
                ),
                "validation_dates_json": json.dumps(
                    [str(value.date()) for value in data.validation_frame.index]
                ),
                "validation_scores_sha256": hashlib.sha256(
                    np.ascontiguousarray(
                        result.validation_positive_probabilities, dtype=np.float64
                    ).tobytes()
                ).hexdigest(),
                **result.as_record(include_validation_probabilities=True),
            }
            representation_rows.append(row)
            threshold_rows.append(_threshold_record(result, threshold))
            flexible_states.append(_flexible_state(result, threshold))

        cart_screens: list[models.CartCapacityScreeningResult] = []
        for representation in models.REPRESENTATIONS:
            screen = models.screen_cart_capacity(data, representation=representation)
            cart_screens.append(screen)
            records = screen.as_records()
            depth3_best = max(
                float(row["validation_balanced_accuracy"])
                for row in records
                if int(row["max_depth"]) == 3
            )
            deeper_best = max(
                float(row["validation_balanced_accuracy"])
                for row in records
                if int(row["max_depth"]) > 3
            )
            for row in records:
                row.update(
                    {
                        "expected_cost_before_launch": (
                            "16 small CART fits across four purged folds plus outer refits"
                        ),
                        "best_depth3_validation_ba_same_grid": depth3_best,
                        "best_deeper_validation_ba_same_grid": deeper_best,
                        "deeper_capacity_validation_ba_gain": deeper_best - depth3_best,
                        "deeper_capacity_material_improvement": (
                            deeper_best - depth3_best >= MATERIAL_BA
                        ),
                    }
                )
                capacity_rows.append(row)
            state, threshold_row = _capacity_cart_state(data, screen)
            flexible_states.append(state)
            threshold_rows.append(threshold_row)

        print(
            f"[{station.label}] PRAXIS capacity preflight: 8 isolated count/min-tree fits, "
            f"each capped at {CAPACITY_TIMEOUT_SECONDS}s and 4 GiB; no full new set yet",
            flush=True,
        )
        praxis_results: dict[tuple[int, float], praxis_helpers.CapacityScreenResult] = {}
        praxis_records: list[dict[str, Any]] = []
        for depth in praxis_helpers.PROTOCOL_DEPTHS:
            for lambda_reg in (0.02, 0.01, 0.005, 0.0025):
                spec = praxis_helpers.PraxisSpec(depth=depth, lambda_reg=lambda_reg)
                result, record = run_capacity_preflight(data, station, spec)
                praxis_records.append(record)
                print(
                    f"[{station.label}] capacity d={depth} lambda={lambda_reg:g}: "
                    f"{record['status']}",
                    flush=True,
                )
                if result is not None:
                    praxis_results[(depth, lambda_reg)] = result
        base_matches = [
            row
            for row in praxis_records
            if row["status"] == "completed"
            and int(row["depth"]) == 3
            and np.isclose(float(row["lambda_reg"]), 0.01)
        ]
        if len(base_matches) != 1:
            statuses = [
                {
                    "depth": row["depth"],
                    "lambda": row["lambda_reg"],
                    "status": row["status"],
                    "error": row.get("error", ""),
                }
                for row in praxis_records
            ]
            raise DataValidationError(
                f"Required depth-3/lambda-0.01 capacity preflight failed: {statuses}"
            )
        base_record = base_matches[0]
        base_minimum_ba = float(base_record["minimum_tree_validation_balanced_accuracy"])
        for row in praxis_records:
            if row["status"] == "completed":
                gain = float(row["minimum_tree_validation_balanced_accuracy"]) - base_minimum_ba
                row["minimum_tree_validation_ba_gain_vs_depth3_lambda001"] = gain
                row["material_validation_improvement"] = gain >= MATERIAL_BA
            else:
                row["minimum_tree_validation_ba_gain_vs_depth3_lambda001"] = np.nan
                row["material_validation_improvement"] = False
            row["full_set_authorized"] = False

        completed_new = [
            row
            for row in praxis_records
            if row["status"] == "completed"
            and not (
                int(row["depth"]) == 3
                and np.isclose(float(row["lambda_reg"]), 0.01)
            )
        ]
        best_new = (
            sorted(
                completed_new,
                key=lambda row: (
                    -float(row["minimum_tree_validation_balanced_accuracy"]),
                    int(row["depth"]),
                    -float(row["lambda_reg"]),
                    int(row["eligible_tree_count"]),
                ),
            )[0]
            if completed_new
            else None
        )
        new_authorized = bool(
            best_new is not None
            and bool(best_new["material_validation_improvement"])
            and bool(best_new["feasible_for_full_set"])
        )
        if new_authorized and best_new is not None:
            best_new["full_set_authorized"] = True
        capacity_rows.extend(praxis_records)

        base_spec = praxis_helpers.PraxisSpec(depth=3, lambda_reg=0.01)
        base_session, base_frozen, base_rows = _praxis_pool(
            data, station, base_spec, "depth3_lambda001"
        )
        if base_frozen.counts.eligible_tree_count != station.expected_eligible_trees:
            raise DataValidationError(
                f"{station.label} eligible count changed: "
                f"{base_frozen.counts.eligible_tree_count} != {station.expected_eligible_trees}"
            )
        pools: list[
            tuple[
                str,
                praxis_helpers.PraxisSelectionSession,
                praxis_helpers.FrozenPraxisSelection,
                list[dict[str, Any]],
            ]
        ] = [("depth3_lambda001", base_session, base_frozen, base_rows)]
        if new_authorized and best_new is not None:
            new_spec = praxis_helpers.PraxisSpec(
                depth=int(best_new["depth"]), lambda_reg=float(best_new["lambda_reg"])
            )
            pool_id = f"depth{new_spec.depth}_lambda{new_spec.lambda_reg:g}"
            session, frozen, rows = _praxis_pool(data, station, new_spec, pool_id)
            pools.append((pool_id, session, frozen, rows))

        sparse_candidates: list[dict[str, Any]] = []
        pool_lookup: dict[str, tuple[Any, Any]] = {}
        for pool_id, session, frozen, rows in pools:
            pool_lookup[pool_id] = (session, frozen)
            topk_rows.extend(rows)
            selected_row = next(row for row in rows if row["selected_k_within_pool"])
            sparse_candidates.append(selected_row)
        selected_sparse_row = sorted(
            sparse_candidates,
            key=lambda row: (
                -float(row["validation_balanced_accuracy"]),
                int(row["k"]),
                int(row["depth"]),
                -float(row["lambda_reg"]),
                str(row["pool_id"]),
            ),
        )[0]
        for row in topk_rows:
            if row["series"] == station.series_id:
                row["selected_sparse_across_pools"] = bool(
                    row["pool_id"] == selected_sparse_row["pool_id"]
                    and int(row["k"]) == int(selected_sparse_row["k"])
                )
        selected_session, selected_frozen = pool_lookup[selected_sparse_row["pool_id"]]
        sparse_score = _sparse_validation_score(
            selected_session,
            selected_frozen,
            int(selected_sparse_row["k"]),
            data.binary_validation,
        )
        sparse_state = {
            "candidate_id": (
                f"praxis_topk:{selected_sparse_row['pool_id']}:k{int(selected_sparse_row['k'])}"
            ),
            "candidate_type": "sparse",
            "pool_id": selected_sparse_row["pool_id"],
            "depth": int(selected_sparse_row["depth"]),
            "lambda_reg": float(selected_sparse_row["lambda_reg"]),
            "epsilon": float(selected_sparse_row["epsilon"]),
            "k": int(selected_sparse_row["k"]),
            "selected_threshold": 0.5,
            "validation_metrics": {
                key: float(selected_sparse_row[f"validation_{key}"])
                for key in ("accuracy", "balanced_accuracy", "f1", "mcc")
            },
            "validation_scores": sparse_score,
            "cv_mean_balanced_accuracy": None,
            "simplicity_rank": 8,
        }

        strongest_continuous = _select_best_flexible(
            [item for item in flexible_states if item["representation"] == "continuous"]
        )
        best_flexible = _select_best_flexible(flexible_states)
        station_blend_rows, blend_state = _blend_rows_and_state(
            series_id=station.series_id,
            y_validation=data.y_validation,
            flexible=strongest_continuous,
            sparse=sparse_state,
        )
        blend_rows.extend(station_blend_rows)
        final = _final_candidate(
            best_flexible=best_flexible,
            sparse=sparse_state,
            blend=blend_state,
        )

        def compact_flexible(value: Mapping[str, Any]) -> dict[str, Any]:
            return {
                key: normalize(item)
                for key, item in value.items()
                if key != "validation_scores"
            }

        station_freezes[station.series_id] = {
            "label": station.label,
            "height_m": station.height_m,
            "artifact_root": str(station.artifact_root),
            "development_input_hashes": hashes,
            "test_expected_hashes_not_accessed_during_development": {
                key: value
                for key, value in station.expected_hashes.items()
                if "_test.csv" in key
            },
            "train": {
                "n": len(data.train_frame),
                "start": str(data.train_frame.index.min().date()),
                "end": str(data.train_frame.index.max().date()),
                "class_counts": normalize(data.y_train.value_counts().sort_index().to_dict()),
            },
            "validation": {
                "n": len(data.validation_frame),
                "start": str(data.validation_frame.index.min().date()),
                "end": str(data.validation_frame.index.max().date()),
                "class_counts": normalize(
                    data.y_validation.value_counts().sort_index().to_dict()
                ),
            },
            "folds": _fold_audit(data),
            "continuous_columns": list(data.continuous_train.columns),
            "binary_columns": list(data.binary_train.columns),
            "outer_binarization_manifest": normalize(data.outer_binarization_manifest),
            "strongest_continuous": compact_flexible(strongest_continuous),
            "best_flexible_any_representation": compact_flexible(best_flexible),
            "selected_sparse": compact_flexible(sparse_state),
            "selected_sparse_full_validation_state": normalize(selected_frozen),
            "selected_blend": compact_flexible(blend_state),
            "final_pipeline": compact_flexible(final),
            "original_reference_model": station.original_reference_model,
            "original_reference_test_ba": station.original_reference_test_ba,
            "test_evaluation_status": "not_run",
        }

    representation_frame = pd.DataFrame(representation_rows)
    threshold_frame = pd.DataFrame(threshold_rows)
    topk_frame = pd.DataFrame(topk_rows)
    capacity_frame = pd.DataFrame(capacity_rows)
    blend_frame = pd.DataFrame(blend_rows)
    _write_csv(representation_frame, output_root / "representation_benchmark.csv")
    _write_csv(threshold_frame, output_root / "threshold_tuning.csv")
    _write_csv(topk_frame, output_root / "topk_sparse_ensemble.csv")
    _write_csv(capacity_frame, output_root / "tree_capacity_screening.csv")
    _write_csv(blend_frame, output_root / "simple_blend_validation.csv")

    common = {
        "status": "frozen_pretest",
        "schema_version": SCHEMA_VERSION,
        "frozen_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "protocol_attachment_sha256": ATTACHMENT_SHA256,
        "git_head": git_head(),
        "random_seed": RANDOM_SEED,
        "code_hashes": {
            path.name: sha256_file(path)
            for path in (
                Path(__file__).resolve(),
                ROOT / "scripts" / "predictive_revision_models.py",
                ROOT / "scripts" / "predictive_revision_praxis.py",
            )
        },
        "historical_test_exposure_acknowledged": True,
        "development_process_test_files_opened": False,
        "development_process_test_labels_loaded": False,
        "split_and_science_lock": {
            "target_definition": "next-calendar-day CO2 change > 0",
            "outer_split": "existing chronological 60/20/20",
            "purge_rule": "validation/test date strictly > prior boundary + 30 calendar days",
            "gap_handling": "unchanged; no feature or target may cross a missing calendar day",
            "raw_filtering": "unchanged observed MHD O-flag height-specific daily series",
            "continuous_features": 45,
            "binary_features_outer_train": 112,
            "binary_inner_cv": "TrainingQuantileBinarizer refit on every fold-training block",
        },
        "search_spaces": {
            "models": normalize(models.MODEL_GRIDS),
            "cart_capacity": normalize(models.CART_CAPACITY_GRID),
            "thresholds": list(models.THRESHOLD_GRID),
            "top_k": list(TOP_K),
            "praxis_depths": list(praxis_helpers.PROTOCOL_DEPTHS),
            "praxis_lambdas": list(praxis_helpers.PROTOCOL_LAMBDAS),
            "praxis_epsilon": praxis_helpers.PROTOCOL_EPSILON,
            "alphas": list(ALPHAS),
        },
        "selection_rules": {
            "hyperparameters": "maximum mean four-fold purged training-CV BA; grid-order tie",
            "threshold": "maximum validation BA; closest to 0.50; lower threshold",
            "praxis_tree_rank": "validation BA descending; PRAXIS tree index ascending",
            "top_k": "maximum validation signature-vote BA; smaller k tie",
            "blend": (
                "maximum validation BA; endpoint; threshold closest 0.50; lower threshold; "
                "flexible endpoint"
            ),
            "final": "maximum validation BA; inherited CV BA where comparable; simplicity tie",
        },
        "operational_definitions": {
            "material_absolute_ba": MATERIAL_BA,
            "mid_0_60s_ba_floor": MID_SIXTIES_BA,
            "praxis_max_eligible_for_full_set": MAX_ELIGIBLE_TREES,
            "praxis_max_represented_for_full_set": MAX_REPRESENTED_TREES,
            "capacity_process_timeout_seconds": CAPACITY_TIMEOUT_SECONDS,
            "capacity_process_rss_bytes": CAPACITY_RSS_BYTES,
        },
        "stations": station_freezes,
    }
    temporary = freeze_path.with_suffix(".yaml.tmp")
    temporary.write_text(
        yaml.safe_dump(normalize(common), sort_keys=False, width=120), encoding="utf-8"
    )
    temporary.replace(freeze_path)
    print(f"Frozen pre-test protocol written: {freeze_path}", flush=True)


def _validation_metrics_from_dict(value: Mapping[str, Any]) -> praxis_helpers.ValidationMetrics:
    return praxis_helpers.ValidationMetrics(
        accuracy=float(value["accuracy"]),
        balanced_accuracy=float(value["balanced_accuracy"]),
        f1=float(value["f1"]),
        mcc=float(value["mcc"]),
        true_negative=int(value["true_negative"]),
        false_positive=int(value["false_positive"]),
        false_negative=int(value["false_negative"]),
        true_positive=int(value["true_positive"]),
    )


def _group_from_dict(value: Mapping[str, Any]) -> praxis_helpers.PredictionSignatureGroup:
    return praxis_helpers.PredictionSignatureGroup(
        signature_sha256=str(value["signature_sha256"]),
        representative_tree_id=int(value["representative_tree_id"]),
        member_tree_ids=tuple(int(item) for item in value["member_tree_ids"]),
    )


def _frozen_praxis_from_dict(value: Mapping[str, Any]) -> praxis_helpers.FrozenPraxisSelection:
    spec_raw = value["spec"]
    spec = praxis_helpers.PraxisSpec(
        depth=int(spec_raw["depth"]),
        lambda_reg=float(spec_raw["lambda_reg"]),
        epsilon=float(spec_raw["epsilon"]),
        lookahead_k=int(spec_raw["lookahead_k"]),
        key_mode=str(spec_raw["key_mode"]),
    )
    counts_raw = value["counts"]
    counts = praxis_helpers.PraxisCountSummary(
        minimum_objective=int(counts_raw["minimum_objective"]),
        eligible_objective_bound=int(counts_raw["eligible_objective_bound"]),
        internal_objective_bound=int(counts_raw["internal_objective_bound"]),
        represented_tree_count=int(counts_raw["represented_tree_count"]),
        eligible_tree_count=int(counts_raw["eligible_tree_count"]),
        minimum_objective_tree_count=int(counts_raw["minimum_objective_tree_count"]),
        root_objective_histogram=tuple(
            (int(item[0]), int(item[1]))
            for item in counts_raw["root_objective_histogram"]
        ),
    )
    tree_records = tuple(
        praxis_helpers.TreeValidationRecord(
            tree_id=int(item["tree_id"]),
            objective=int(item["objective"]),
            normalized_objective=float(item["normalized_objective"]),
            metrics=_validation_metrics_from_dict(item["metrics"]),
            validation_prediction_sha256=str(item["validation_prediction_sha256"]),
        )
        for item in value["tree_records"]
    )
    top_k = tuple(
        praxis_helpers.FrozenTopK(
            requested_k=int(item["requested_k"]),
            available=bool(item["available"]),
            tree_ids=tuple(int(tree_id) for tree_id in item["tree_ids"]),
            validation_tree_vote_sha256=item["validation_tree_vote_sha256"],
            validation_tree_vote_metrics=(
                None
                if item["validation_tree_vote_metrics"] is None
                else _validation_metrics_from_dict(item["validation_tree_vote_metrics"])
            ),
            validation_signature_groups=tuple(
                _group_from_dict(group) for group in item["validation_signature_groups"]
            ),
            validation_signature_vote_sha256=item["validation_signature_vote_sha256"],
            validation_signature_vote_metrics=(
                None
                if item["validation_signature_vote_metrics"] is None
                else _validation_metrics_from_dict(
                    item["validation_signature_vote_metrics"]
                )
            ),
        )
        for item in value["top_k"]
    )
    spot_checks = tuple(
        praxis_helpers.ValidationSpotCheck(
            tree_id=int(item["tree_id"]),
            packed_false_positive=int(item["packed_false_positive"]),
            direct_false_positive=int(item["direct_false_positive"]),
            packed_false_negative=int(item["packed_false_negative"]),
            direct_false_negative=int(item["direct_false_negative"]),
            exact_match=bool(item["exact_match"]),
        )
        for item in value["validation_spot_checks"]
    )
    return praxis_helpers.FrozenPraxisSelection(
        series_id=str(value["series_id"]),
        praxis_version=str(value["praxis_version"]),
        spec=spec,
        counts=counts,
        training_matrix_sha256=str(value["training_matrix_sha256"]),
        training_labels_sha256=str(value["training_labels_sha256"]),
        validation_matrix_sha256=str(value["validation_matrix_sha256"]),
        validation_labels_sha256=str(value["validation_labels_sha256"]),
        ranking_rule=str(value["ranking_rule"]),
        original_tree_ids=tuple(int(item) for item in value["original_tree_ids"]),
        ranked_tree_ids=tuple(int(item) for item in value["ranked_tree_ids"]),
        tree_records=tree_records,
        top_k=top_k,
        full_validation_signature_groups=tuple(
            _group_from_dict(item)
            for item in value["full_validation_signature_groups"]
        ),
        full_validation_signature_vote_sha256=str(
            value["full_validation_signature_vote_sha256"]
        ),
        full_validation_signature_vote_metrics=_validation_metrics_from_dict(
            value["full_validation_signature_vote_metrics"]
        ),
        validation_spot_checks=spot_checks,
    )


def _read_test_predictors(
    station: StationSpec, station_freeze: Mapping[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    continuous_columns = [str(item) for item in station_freeze["continuous_columns"]]
    binary_columns = [str(item) for item in station_freeze["binary_columns"]]
    continuous = pd.read_csv(
        station.artifact_root / "data" / "features_test.csv",
        usecols=["timestamp", *continuous_columns],
        parse_dates=["timestamp"],
    ).set_index("timestamp")
    binary = pd.read_csv(
        station.artifact_root / "data" / "binary_test.csv",
        usecols=["timestamp", *binary_columns],
        parse_dates=["timestamp"],
    ).set_index("timestamp")
    continuous.index = pd.DatetimeIndex(continuous.index, name="timestamp")
    binary.index = pd.DatetimeIndex(binary.index, name="timestamp")
    if not continuous.index.equals(binary.index):
        raise DataValidationError(f"{station.label} test predictor dates are misaligned.")
    if list(continuous.columns) != continuous_columns:
        raise DataValidationError(f"{station.label} continuous test columns changed.")
    if list(binary.columns) != binary_columns:
        raise DataValidationError(f"{station.label} binary test columns changed.")
    binary_values = binary.to_numpy()
    if not set(np.unique(binary_values).tolist()).issubset({0, 1}):
        raise DataValidationError(f"{station.label} test binary predictors are invalid.")
    return continuous, binary.astype(np.uint8)


def _read_test_labels(station: StationSpec, expected_index: pd.Index) -> pd.Series:
    frame = pd.read_csv(
        station.artifact_root / "data" / "features_test.csv",
        usecols=["timestamp", "target"],
        parse_dates=["timestamp"],
    ).set_index("timestamp")
    frame.index = pd.DatetimeIndex(frame.index, name="timestamp")
    if not frame.index.equals(expected_index):
        raise DataValidationError(f"{station.label} test labels and predictors are misaligned.")
    labels = frame["target"].astype(np.uint8)
    if set(labels.unique()) != {0, 1}:
        raise DataValidationError(f"{station.label} test labels lack both classes.")
    return labels


def _fit_flexible_test_score(
    config: Mapping[str, Any],
    data: models.DevelopmentData,
    continuous_test: pd.DataFrame,
    binary_test: pd.DataFrame,
) -> np.ndarray:
    representation = str(config["representation"])
    model_name = str(config["model"])
    factory_name = "cart" if model_name == "cart_capacity" else model_name
    parameters = dict(config["hyperparameters"])
    x_train, _ = models.representation_outer_matrices(data, representation)
    x_test = continuous_test if representation == "continuous" else binary_test
    estimator = models.make_estimator(factory_name, parameters)
    estimator.fit(x_train, data.y_train.to_numpy(dtype=np.uint8))
    return models.positive_class_probability(estimator, x_test)


def _selected_topk_test_score(
    frozen: praxis_helpers.FrozenPraxisSelection,
    result: praxis_helpers.FrozenTestPredictionResult,
    selected_k: int,
) -> tuple[np.ndarray, praxis_helpers.TopKTestPrediction]:
    selection = next(item for item in result.top_k if item.requested_k == selected_k)
    if not selection.available or selection.test_signature_vote is None:
        raise DataValidationError(f"Frozen test k={selected_k} is unavailable.")
    position = {
        tree_id: index for index, tree_id in enumerate(result.original_tree_ids)
    }
    representatives = [
        group.representative_tree_id for group in selection.test_signature_groups
    ]
    score = result.tree_predictions[
        [position[tree_id] for tree_id in representatives]
    ].mean(axis=0)
    vote = (score >= 0.5).astype(np.uint8)
    if not np.array_equal(vote, selection.test_signature_vote):
        raise DataValidationError("Test-signature score does not recreate its frozen vote.")
    frozen_selection = next(
        item for item in frozen.top_k if item.requested_k == selected_k
    )
    if tuple(selection.tree_ids) != tuple(frozen_selection.tree_ids):
        raise DataValidationError("Test top-k membership differs from the frozen membership.")
    return score, selection


def _station_by_id(series_id: str) -> StationSpec:
    return next(item for item in STATIONS if item.series_id == series_id)


def evaluate_frozen(output_root: Path) -> None:
    freeze_path = output_root / FREEZE_FILENAME
    summary_path = output_root / "final_performance_summary.csv"
    report_path = output_root / "predictive_performance_revision_report.md"
    if not freeze_path.is_file():
        raise DataValidationError(f"Frozen selection is missing: {freeze_path}")
    if summary_path.exists() or report_path.exists():
        raise DataValidationError("Final evaluation already exists; refusing a second test report.")
    freeze_sha = sha256_file(freeze_path)
    frozen_document = yaml.safe_load(freeze_path.read_text(encoding="utf-8"))
    if frozen_document.get("status") != "frozen_pretest":
        raise DataValidationError("Frozen YAML does not have status=frozen_pretest.")
    if frozen_document.get("development_process_test_labels_loaded") is not False:
        raise DataValidationError("Frozen YAML lacks the no-test-label development assertion.")

    # Phase A: materialize every locked test score without loading target values.
    prelabel: dict[str, dict[str, Any]] = {}
    for station in STATIONS:
        station_freeze = frozen_document["stations"][station.series_id]
        verify_development_hashes(station)
        data = models.load_development_data(
            station.artifact_root, series_id=station.series_id
        )
        continuous_test, binary_test = _read_test_predictors(station, station_freeze)
        if sha256_file(station.artifact_root / "data" / "binary_test.csv") != station.expected_hashes[
            "data/binary_test.csv"
        ]:
            raise DataValidationError(f"{station.label} binary test file hash changed.")
        frozen_praxis = _frozen_praxis_from_dict(
            station_freeze["selected_sparse_full_validation_state"]
        )
        praxis_test = praxis_helpers.refit_verify_and_predict_test(
            frozen=frozen_praxis,
            x_train=data.binary_train,
            y_train=data.y_train,
            x_validation=data.binary_validation,
            y_validation=data.y_validation,
            x_test=binary_test,
            max_frozen_trees=MAX_ELIGIBLE_TREES,
        )
        selected_sparse = station_freeze["selected_sparse"]
        sparse_score, sparse_test_record = _selected_topk_test_score(
            frozen_praxis, praxis_test, int(selected_sparse["k"])
        )
        final_config = station_freeze["final_pipeline"]
        candidate_type = str(final_config["candidate_type"])
        flexible_cache: dict[str, np.ndarray] = {}

        def flexible_score(config: Mapping[str, Any]) -> np.ndarray:
            candidate_id = str(config["candidate_id"])
            if candidate_id not in flexible_cache:
                flexible_cache[candidate_id] = _fit_flexible_test_score(
                    config, data, continuous_test, binary_test
                )
            return flexible_cache[candidate_id]

        if candidate_type == "sklearn":
            final_score = flexible_score(final_config)
        elif candidate_type == "sparse":
            final_score = sparse_score
        elif candidate_type == "blend":
            component = station_freeze["strongest_continuous"]
            final_score = float(final_config["alpha"]) * flexible_score(component) + (
                1.0 - float(final_config["alpha"])
            ) * sparse_score
        else:
            raise DataValidationError(f"Unknown frozen candidate type: {candidate_type}")
        prelabel[station.series_id] = {
            "data": data,
            "test_index": continuous_test.index,
            "final_score": np.asarray(final_score, dtype=float),
            "sparse_score": np.asarray(sparse_score, dtype=float),
            "sparse_test_record": sparse_test_record,
            "praxis_test": praxis_test,
            "test_predictor_hashes": {
                "continuous_array": praxis_helpers.array_sha256(
                    continuous_test.to_numpy(dtype=float)
                ),
                "binary_array": praxis_helpers.array_sha256(
                    binary_test.to_numpy(dtype=np.uint8)
                ),
            },
        }

    # Phase B: all final predictions now exist.  Verify the embedded-label file,
    # then load timestamp/target only and score the already-frozen predictions.
    summary_rows: list[dict[str, Any]] = []
    topk_frame = pd.read_csv(output_root / "topk_sparse_ensemble.csv")
    for column in (
        "test_function_count",
        "test_accuracy",
        "test_balanced_accuracy",
        "test_f1",
        "test_mcc",
        "test_signature_dedup_after_freeze",
    ):
        if column not in topk_frame:
            topk_frame[column] = np.nan
    for station in STATIONS:
        state = prelabel[station.series_id]
        feature_hash = sha256_file(station.artifact_root / "data" / "features_test.csv")
        if feature_hash != station.expected_hashes["data/features_test.csv"]:
            raise DataValidationError(f"{station.label} feature test file hash changed.")
        y_test = _read_test_labels(station, state["test_index"])
        station_freeze = frozen_document["stations"][station.series_id]
        final_config = station_freeze["final_pipeline"]
        final_prediction = models.predict_at_threshold(
            state["final_score"], float(final_config["selected_threshold"])
        )
        final_metrics = models.metric_record(y_test, final_prediction)
        sparse_prediction = models.predict_at_threshold(state["sparse_score"], 0.5)
        sparse_metrics = models.metric_record(y_test, sparse_prediction)
        sparse_test_record = state["sparse_test_record"]
        mask = (
            (topk_frame["series"] == station.series_id)
            & topk_frame["selected_sparse_across_pools"].astype(bool)
        )
        if int(mask.sum()) != 1:
            raise DataValidationError(f"{station.label} lacks one selected sparse row.")
        topk_frame.loc[mask, "test_function_count"] = len(
            sparse_test_record.test_signature_groups
        )
        for key, value in sparse_metrics.items():
            topk_frame.loc[mask, f"test_{key}"] = value
        topk_frame.loc[mask, "test_signature_dedup_after_freeze"] = True

        reference_ba = float(station_freeze["original_reference_test_ba"])
        summary_rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "series": station.series_id,
                "height_m": station.height_m,
                "frozen_config_sha256": freeze_sha,
                "final_pipeline_id": final_config["candidate_id"],
                "final_pipeline_type": final_config["candidate_type"],
                "representation": final_config.get("representation", "mixed_or_sparse"),
                "model": final_config.get("model", final_config["candidate_type"]),
                "selected_hyperparameters_json": json.dumps(
                    final_config.get("hyperparameters", {}), sort_keys=True
                ),
                "selected_alpha": final_config.get("alpha", np.nan),
                "selected_threshold": final_config["selected_threshold"],
                "selected_sparse_k": station_freeze["selected_sparse"]["k"],
                "selected_sparse_depth": station_freeze["selected_sparse"]["depth"],
                "selected_sparse_lambda": station_freeze["selected_sparse"]["lambda_reg"],
                "inherited_training_cv_ba": final_config.get(
                    "cv_mean_balanced_accuracy", np.nan
                ),
                **{
                    f"validation_{key}": value
                    for key, value in final_config["validation_metrics"].items()
                },
                **{f"test_{key}": value for key, value in final_metrics.items()},
                "predeclared_reference_model": station_freeze[
                    "original_reference_model"
                ],
                "predeclared_reference_test_ba": reference_ba,
                "test_ba_improvement_over_reference": (
                    final_metrics["balanced_accuracy"] - reference_ba
                ),
                "test_predictor_hashes_json": json.dumps(
                    state["test_predictor_hashes"], sort_keys=True
                ),
                "historical_test_exposure_acknowledged": True,
                "procedure_frozen_before_test": True,
                "test_predictions_materialized_before_labels_loaded": True,
            }
        )

    _write_csv(topk_frame, output_root / "topk_sparse_ensemble.csv")
    summary = pd.DataFrame(summary_rows)
    _write_csv(summary, summary_path)
    write_report(output_root, frozen_document, summary)
    if sha256_file(freeze_path) != freeze_sha:
        raise DataValidationError("Immutable frozen YAML changed during test evaluation.")
    print(f"Frozen evaluation completed; YAML hash unchanged: {freeze_sha}", flush=True)


def _markdown_table(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    rows = [header, separator]
    for _, row in frame.loc[:, list(columns)].iterrows():
        values: list[str] = []
        for column in columns:
            value = row[column]
            if isinstance(value, (float, np.floating)):
                values.append("" if np.isnan(value) else f"{float(value):.4f}")
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def write_report(
    output_root: Path,
    frozen_document: Mapping[str, Any],
    summary: pd.DataFrame,
) -> None:
    representation = pd.read_csv(output_root / "representation_benchmark.csv")
    threshold = pd.read_csv(output_root / "threshold_tuning.csv")
    topk = pd.read_csv(output_root / "topk_sparse_ensemble.csv")
    capacity = pd.read_csv(output_root / "tree_capacity_screening.csv")
    blend = pd.read_csv(output_root / "simple_blend_validation.csv")
    benchmark_threshold = threshold[threshold["model"].isin(models.MODEL_NAMES)].copy()

    representation_answers: list[dict[str, Any]] = []
    threshold_answers: list[dict[str, Any]] = []
    topk_answers: list[dict[str, Any]] = []
    capacity_answers: list[dict[str, Any]] = []
    for station in STATIONS:
        series_threshold = benchmark_threshold[
            benchmark_threshold["series"] == station.series_id
        ]
        continuous_best = float(
            series_threshold.loc[
                series_threshold["representation"] == "continuous",
                "tuned_validation_balanced_accuracy",
            ].max()
        )
        binary_best = float(
            series_threshold.loc[
                series_threshold["representation"] == "binary",
                "tuned_validation_balanced_accuracy",
            ].max()
        )
        representation_answers.append(
            {
                "series": station.series_id,
                "continuous best validation BA": continuous_best,
                "binary best validation BA": binary_best,
                "continuous minus binary": continuous_best - binary_best,
                "material": abs(continuous_best - binary_best) >= MATERIAL_BA,
            }
        )
        best_threshold_gain = float(
            series_threshold["validation_balanced_accuracy_gain"].max()
        )
        threshold_answers.append(
            {
                "series": station.series_id,
                "maximum validation BA gain": best_threshold_gain,
                "material": best_threshold_gain >= MATERIAL_BA,
            }
        )
        selected_topk = topk[
            (topk["series"] == station.series_id)
            & topk["selected_sparse_across_pools"].astype(bool)
        ].iloc[0]
        topk_answers.append(
            {
                "series": station.series_id,
                "selected k": int(selected_topk["k"]),
                "validation functions": int(selected_topk["validation_function_count"]),
                "top-k validation BA": float(
                    selected_topk["validation_balanced_accuracy"]
                ),
                "full validation-function vote BA": float(
                    selected_topk["full_validation_vote_balanced_accuracy"]
                ),
                "gain": float(selected_topk["validation_ba_gain_over_full"]),
                "material": float(selected_topk["validation_ba_gain_over_full"])
                >= MATERIAL_BA,
            }
        )
        station_capacity = capacity[capacity["series"] == station.series_id]
        cart = station_capacity[station_capacity["candidate_family"] == "cart"]
        cart_gain = float(cart["deeper_capacity_validation_ba_gain"].max())
        praxis_rows = station_capacity[
            (station_capacity["candidate_family"] == "praxis")
            & (station_capacity["status"] == "completed")
        ]
        praxis_gain = float(
            praxis_rows["minimum_tree_validation_ba_gain_vs_depth3_lambda001"].max()
        )
        authorized = bool(praxis_rows["full_set_authorized"].astype(bool).any())
        capacity_answers.append(
            {
                "series": station.series_id,
                "best deeper-CART validation gain": cart_gain,
                "best PRAXIS minimum-tree gain": praxis_gain,
                "new PRAXIS full set authorized": authorized,
            }
        )

    representation_table = pd.DataFrame(representation_answers)
    threshold_table = pd.DataFrame(threshold_answers)
    topk_table = pd.DataFrame(topk_answers)
    capacity_table = pd.DataFrame(capacity_answers)
    final_table = summary[
        [
            "series",
            "final_pipeline_id",
            "validation_balanced_accuracy",
            "test_balanced_accuracy",
            "test_accuracy",
            "test_f1",
            "test_mcc",
            "test_ba_improvement_over_reference",
        ]
    ].copy()
    mhd15 = summary.loc[summary["series"] == "mhd_15m"].iloc[0]
    both_mid = bool((summary["test_balanced_accuracy"] >= MID_SIXTIES_BA).all())
    lines = [
        "# Predictive performance revision",
        "",
        "## Protocol and representation audit",
        "",
        "The completed MHD 24 m model-adequacy benchmark used the **45 continuous engineered features** for its sklearn models. The 112 threshold-binary features were used by PRAXIS. This revision evaluates all six sklearn families on both representations. Binary quantiles and constant/duplicate removal were refitted separately inside every chronological training fold; outer validation/test transforms use only the full outer-training fit.",
        "",
        "All decisions for both heights were frozen before this revision loaded either test label vector. The exact target, split, 30-calendar-day purge, eligibility dates, gap handling, and raw filtering were unchanged. Because both tests were historically exposed, this remains an exploratory post-exposure analysis rather than pristine holdout confirmation.",
        "",
        "## 1. Did continuous features outperform binary features?",
        "",
        _markdown_table(
            representation_table,
            [
                "series",
                "continuous best validation BA",
                "binary best validation BA",
                "continuous minus binary",
                "material",
            ],
        ),
        "",
        f"A representation difference is called material only when its absolute validation-BA difference is at least {MATERIAL_BA:.3f}.",
        "",
        "## 2. Did validation threshold tuning materially improve BA?",
        "",
        _markdown_table(
            threshold_table,
            ["series", "maximum validation BA gain", "material"],
        ),
        "",
        "Thresholds were selected on the fixed 0.20–0.80 grid, with ties going to the value closest to 0.50 and then the lower threshold.",
        "",
        "## 3. Did validation-selected top-k outperform the full vote?",
        "",
        _markdown_table(
            topk_table,
            [
                "series",
                "selected k",
                "validation functions",
                "top-k validation BA",
                "full validation-function vote BA",
                "gain",
                "material",
            ],
        ),
        "",
        "The comparator above deduplicates the full eligible set on validation predictions only. It is deliberately distinct from the historical combined validation+test empirical-function definition. Frozen top-k tree membership was selected before deduplication; test-signature deduplication occurred only after freezing.",
        "",
        "## 4. Did greater tree capacity improve validation BA?",
        "",
        _markdown_table(
            capacity_table,
            [
                "series",
                "best deeper-CART validation gain",
                "best PRAXIS minimum-tree gain",
                "new PRAXIS full set authorized",
            ],
        ),
        "",
        "Every PRAXIS capacity candidate first ran as an isolated fit/count plus one minimum-tree validation prediction. A new full set required both a >=0.020 validation-BA gain and the prespecified represented/eligible count gates.",
        "",
        "## 5–7. Frozen final methods and test results",
        "",
        _markdown_table(
            final_table,
            [
                "series",
                "final_pipeline_id",
                "validation_balanced_accuracy",
                "test_balanced_accuracy",
                "test_accuracy",
                "test_f1",
                "test_mcc",
                "test_ba_improvement_over_reference",
            ],
        ),
        "",
        f"The MHD 24 m final method above was selected in `{FREEZE_FILENAME}` before test evaluation. Its final test BA is {float(summary.loc[summary['series'] == 'mhd_24m', 'test_balanced_accuracy'].iloc[0]):.4f}.",
        "",
        f"The identical procedure and search spaces selected the MHD 15 m method before its test evaluation. Its test BA is {float(mhd15['test_balanced_accuracy']):.4f}, a change of {float(mhd15['test_ba_improvement_over_reference']):+.4f} versus the prespecified historical reference `{mhd15['predeclared_reference_model']}`.",
        "",
        "## 8. Is a stable mid-0.60s BA achievable without external predictors?",
        "",
        (
            f"**Yes, descriptively across these two MHD series:** both frozen test BAs met the prespecified >= {MID_SIXTIES_BA:.2f} criterion."
            if both_mid
            else f"**No under the prespecified rule:** both frozen test BAs did not reach >= {MID_SIXTIES_BA:.2f}."
        ),
        "",
        "No meteorological or other external predictors were introduced. This two-height result is descriptive, not station-general evidence, and validation reuse plus historical test exposure can make performance estimates optimistic.",
        "",
        "## Reproducibility and isolation",
        "",
        f"- Frozen YAML SHA-256: `{summary['frozen_config_sha256'].iloc[0]}`",
        f"- Git HEAD: `{frozen_document['git_head']}`",
        "- Random seed: 42",
        "- Final YAML remained byte-identical through evaluation.",
        "- Original baseline outputs were read-only; all new outputs are under `results/predictive_performance_revision/`.",
    ]
    (output_root / "predictive_performance_revision_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=("develop-freeze", "evaluate-frozen")
    )
    parser.add_argument(
        "--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_root = args.output_root.expanduser().resolve()
    if args.phase == "develop-freeze":
        develop_and_freeze(output_root)
    else:
        evaluate_frozen(output_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
