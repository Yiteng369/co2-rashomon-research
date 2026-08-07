"""Stage 19 verification for the PAL 12 m rolling-origin replication.

The suite independently reconstructs scientific invariants from saved PAL
artifacts.  A genuinely pending downstream artifact is skipped with the exact
accepted absence wording; the sealed replication must finish with zero skips.
Nothing in this module writes outside pytest's ephemeral runtime.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import itertools
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
)

from co2_rashomon.binarization import TrainingQuantileBinarizer
from co2_rashomon.errors import DataValidationError
from co2_rashomon.paper2_temporal.analysis import combined_function_hash_manifest
from co2_rashomon.praxis_adapter import _distributed_indices


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "src/co2_rashomon/paper2_temporal/rolling_origin/pal"
CONFIG_DIR = ROOT / "configs/paper2_temporal/rolling_origin/pal"
OUTPUT = ROOT / "outputs/paper2_temporal/rolling_origin_pal12"
RESULTS = ROOT / "results/paper2_temporal/rolling_origin_pal12"
WORK = ROOT / "work/paper2_temporal/rolling_origin_pal12"
LOGS = ROOT / "logs/paper2_temporal/rolling_origin_pal12"
MANIFESTS = ROOT / "manifests/paper2_temporal/rolling_origin_pal12"
BASELINE = WORK / "accepted_baseline.json"
AUDIT = OUTPUT / "preservation_audit.json"
PRIMARY_WORK = ROOT / "work/paper2_temporal/pallas_replication"
PRIMARY_DAILY = PRIMARY_WORK / "data/prepared_daily.csv"
PRIMARY_RETAINED = PRIMARY_WORK / "data/retained_daily.csv"
PRIMARY_LOCK = (
    ROOT / "manifests/paper2_temporal/pallas_replication/daily_input_lock.json"
)
STRICT_LOCK = ROOT / "manifests/paper2_temporal/pallas_strict_qc/daily_input_lock.json"
MHD_SUMMARY = ROOT / "outputs/paper2_temporal/rolling_origin_mhd24/pilot_summary.json"

PAL_PREFIXES = (
    "src/co2_rashomon/paper2_temporal/rolling_origin/pal",
    "configs/paper2_temporal/rolling_origin/pal",
    "tests/paper2_temporal/rolling_origin/pal",
    "outputs/paper2_temporal/rolling_origin_pal12",
    "results/paper2_temporal/rolling_origin_pal12",
    "work/paper2_temporal/rolling_origin_pal12",
    "logs/paper2_temporal/rolling_origin_pal12",
    "manifests/paper2_temporal/rolling_origin_pal12",
)
ACCEPTED_GROUP_COUNTS = {
    "paper1": 75,
    "accepted_mhd_temporal_pilot": 179,
    "accepted_mhd_history_boundary_audit": 46,
    "accepted_pal_primary": 218,
    "accepted_pal_strict_qc": 241,
    "accepted_mhd_rolling_origin_pilot": 282,
}
ABSENT_DETAIL = "not present in this checkout and therefore not verified"
EXPECTED_PREPARED_SHA256 = (
    "e8216a0de9ee8dad33758659992b166d09b3462774277243b4f0b14dd2cb1042"
)
EXPECTED_RETAINED_SHA256 = (
    "6a82f7da7f4effbadb3720162fabba926569d40ef0a978421e4b8a740d32b72a"
)
ALLOWED_PAL_DECISIONS = {
    "ROLLING ORIGIN TEMPORAL VARIATION REPLICATED AT PAL",
    "ROLLING ORIGIN TEMPORAL VARIATION PARTIALLY REPLICATED AT PAL",
    "ROLLING ORIGIN TEMPORAL VARIATION NOT REPLICATED AT PAL",
    "PAL ROLLING ORIGIN NOT EVALUABLE",
    "IMPLEMENTATION ISSUE FOUND",
}
ALLOWED_OVERALL_DECISIONS = {
    "SUBSTANTIAL CROSS STATION ROLLING ORIGIN REPLICATION",
    "PARTIAL CROSS STATION ROLLING ORIGIN REPLICATION",
    "NO CROSS STATION ROLLING ORIGIN REPLICATION",
    "CROSS STATION EVIDENCE NOT EVALUABLE",
}
EXPECTED_QUALITATIVE_FINDINGS = {
    "mean_u_changes_materially",
    "unstable_proportion_changes_materially",
    "empirical_function_count_changes_materially",
    "matched_instability_ranking_moderate_agreement",
    "thresholds_materially_change",
    "no_monotonic_temporal_trend_established",
}
EXPECTED_MATERIAL_FLAGS = {
    "mean_u_range",
    "unstable_proportion_range",
    "empirical_function_count_maximum_to_minimum_ratio",
    "median_matched_u_spearman",
    "median_matched_majority_agreement",
    "adjacent_threshold_changed_proportion",
    "adjacent_episode_preservation",
}
EXPECTED_FIGURES = {
    "01_origin_schedule.png",
    "02_mean_u_bootstrap_interval.png",
    "03_proportion_u_above_050.png",
    "04_eligible_tree_function_counts.png",
    "05_function_vote_balanced_accuracy.png",
    "06_date_level_u_heatmap.png",
    "07_matched_overlap_u_correlations.png",
    "08_unstable_episode_timeline.png",
    "09_adjacent_threshold_change_rate.png",
    "10_mhd_pal_station_summary_comparison.png",
}
EXPECTED_COMPATIBLE_TEST_GROUPS = {
    "existing_compatible": 43,
    "history_boundary_compatible": 21,
    "station_replication_primary_compatible": 23,
    "strict_quality_control_compatible": 32,
    "mhd_rolling_origin_compatible": 39,
}
EXPECTED_JUNIT_FILES = {
    "pal_rolling_origin_tests": "pal_rolling_origin.xml",
    "existing_compatible": "compatible_existing.xml",
    "history_boundary_compatible": "compatible_boundary.xml",
    "station_replication_primary_compatible": "compatible_primary.xml",
    "strict_quality_control_compatible": "compatible_strict.xml",
    "mhd_rolling_origin_compatible": "compatible_mhd_rolling.xml",
}
EXPECTED_JUNIT_CLASSNAMES = {
    "pal_rolling_origin_tests": {
        "tests.paper2_temporal.rolling_origin.pal.test_pal_rolling_origin"
    },
    "history_boundary_compatible": {
        "work.paper2_temporal.history_boundary_audit.tests.test_history_boundary_audit"
    },
    "station_replication_primary_compatible": {
        "work.paper2_temporal.pallas_replication.tests.test_pallas_temporal_replication"
    },
    "strict_quality_control_compatible": {
        "work.paper2_temporal.pallas_strict_qc.tests.test_pallas_strict_qc_temporal"
    },
    "mhd_rolling_origin_compatible": {
        "tests.paper2_temporal.rolling_origin.test_rolling_origin_temporal"
    },
    "existing_compatible": {
        "tests.paper2_temporal.test_analysis",
        "tests.paper2_temporal.test_audit_and_runner_contract",
        "tests.test_binarization",
        "tests.test_data_and_features",
        "tests.test_instability",
        "tests.test_mhd_daily",
        "tests.test_pipeline",
        "tests.test_praxis_adapter",
        "tests.test_praxis_controlled",
        "tests.test_praxis_formal",
        "tests.test_praxis_smoke",
        "tests.test_station_screening",
    },
}
EXPECTED_STRUCTURAL_DESELECTIONS = {
    "tests/paper2_temporal/test_audit_and_runner_contract.py::"
    "test_freeze_audit_verifies_every_baseline_file_and_classifies_absence",
    "work/paper2_temporal/history_boundary_audit/tests/"
    "test_history_boundary_audit.py::"
    "test_accepted_pilot_and_tracked_inventories_still_match_snapshot",
    "work/paper2_temporal/pallas_replication/tests/"
    "test_pallas_temporal_replication.py::"
    "test_01_tracked_paper1_files_match_the_fail_closed_baseline",
    "work/paper2_temporal/pallas_replication/tests/"
    "test_pallas_temporal_replication.py::"
    "test_02_accepted_mhd_pilot_inventory_is_byte_identical",
}
EXPECTED_UNAVAILABLE_MODULES = {
    "tests/test_external_station.py",
    "tests/test_mhd_24m_replication.py",
    "tests/test_pallas_replication.py",
    "tests/test_pallas_strict_qc.py",
    "tests/test_second_station.py",
}
EXPECTED_ADDITIONAL_UNAVAILABLE_TEST = (
    "tests/test_praxis_formal.py::"
    "test_saved_controlled_samples_have_observed_next_calendar_day_targets"
)
SEVEN_METRIC_RULE = {
    "minimum_spearman_u": 0.98,
    "minimum_pearson_u": 0.98,
    "maximum_mean_absolute_u_difference": 0.02,
    "maximum_absolute_u_difference": 0.10,
    "minimum_top_10_percent_overlap_fraction": 0.90,
    "minimum_u_greater_than_0_50_jaccard": 0.90,
    "maximum_absolute_function_vote_balanced_accuracy_difference": 0.01,
}
CONTEXT_COLUMNS = {
    "target_timestamp",
    "target_delta",
    "target_is_imputed",
    "target",
    "daily_co2",
    "daily_valid_hours",
    "coverage_ratio",
}


def _require(path: Path) -> Path:
    if not path.is_file():
        pytest.skip(f"{path.relative_to(ROOT)}: {ABSENT_DETAIL}")
    return path


def _require_directory(path: Path) -> Path:
    if not path.is_dir():
        pytest.skip(f"{path.relative_to(ROOT)}: {ABSENT_DETAIL}")
    return path


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(_require(path).read_text(encoding="utf-8"))
    assert isinstance(value, dict), path
    return value


def _csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    return pd.read_csv(_require(path), **kwargs)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_array(values: np.ndarray, dtype: Any) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(values, dtype=dtype).tobytes()
    ).hexdigest()


def _date_hash(values: Iterable[Any]) -> str:
    return _sha256_array(pd.DatetimeIndex(values).asi8, np.int64)


def _label_hash(values: Iterable[Any]) -> str:
    labels = np.asarray(list(values), dtype=np.uint8)
    assert np.isin(labels, (0, 1)).all()
    return _sha256_array(labels, np.uint8)


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _inventory_hash(records: Iterable[Mapping[str, Any]]) -> str:
    digest = hashlib.sha256()
    for item in records:
        digest.update(str(item["path"]).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(item["bytes"]).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(item["sha256"]).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def _deep_values(value: Any, names: set[str]) -> list[Any]:
    found: list[Any] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            if str(key) in names:
                found.append(child)
            found.extend(_deep_values(child, names))
    elif isinstance(value, list):
        for child in value:
            found.extend(_deep_values(child, names))
    return found


def _first(record: Mapping[str, Any], *names: str) -> Any:
    for name in names:
        if name in record:
            return record[name]
    values = _deep_values(record, set(names))
    assert values, f"Missing aliases {names}"
    return values[0]


def _column(frame: pd.DataFrame, *names: str) -> str:
    for name in names:
        if name in frame.columns:
            return name
    raise AssertionError(f"Missing columns {names}; observed {list(frame.columns)}")


def _as_bool(values: pd.Series) -> pd.Series:
    if values.dtype == bool:
        return values
    return values.astype(str).str.strip().str.lower().isin({"1", "true", "yes"})


def _u_column(frame: pd.DataFrame) -> str:
    return _column(frame, "U", "u", "instability_u", "instability_score")


def _date_column(frame: pd.DataFrame) -> str:
    return _column(frame, "test_date", "date")


def _records(document: Mapping[str, Any], *names: str) -> list[Mapping[str, Any]]:
    for name in names:
        value = document.get(name)
        if isinstance(value, list):
            return value
    values = _deep_values(document, set(names))
    for value in values:
        if isinstance(value, list):
            return value
    raise AssertionError(f"No records under aliases {names}")


def _assert_hash_records(records: Iterable[Mapping[str, Any]]) -> None:
    for item in records:
        path = ROOT / str(item["path"])
        assert path.is_file(), item["path"]
        assert path.stat().st_size == int(item["bytes"]), item["path"]
        assert _sha256_file(path) == str(item["sha256"]), item["path"]


def _bootstrap_interval_overlap(frame: pd.DataFrame) -> dict[str, Any]:
    """Independently summarize closed-interval overlap across origins."""

    origin_column = _column(frame, "origin_id")
    lower_column = _column(frame, "ci_95_lower", "lower_95", "lower")
    upper_column = _column(frame, "ci_95_upper", "upper_95", "upper")
    ordered = frame.sort_values(origin_column, kind="stable")
    assert ordered[origin_column].astype(str).is_unique
    lowers = ordered[lower_column].to_numpy(dtype=float)
    uppers = ordered[upper_column].to_numpy(dtype=float)
    assert np.isfinite(lowers).all() and np.isfinite(uppers).all()
    assert np.less_equal(lowers, uppers).all()
    pairs: list[list[str]] = []
    records = ordered[[origin_column, lower_column, upper_column]].to_dict("records")
    for left, right in itertools.combinations(records, 2):
        if float(left[upper_column]) < float(right[lower_column]) or float(
            right[upper_column]
        ) < float(left[lower_column]):
            pairs.append([str(left[origin_column]), str(right[origin_column])])
    intersection_lower = float(np.max(lowers))
    intersection_upper = float(np.min(uppers))
    return {
        "origin_count": len(ordered),
        "pairwise_disjoint_interval_count": len(pairs),
        "pairwise_disjoint_origin_pairs": pairs,
        "all_origin_interval_intersection": {
            "lower": intersection_lower,
            "upper": intersection_upper,
            "nonempty": intersection_lower <= intersection_upper,
        },
    }


def _declared_indices(record: Mapping[str, Any]) -> np.ndarray:
    """Load a convergence extraction's explicitly declared deterministic indices."""

    if isinstance(record.get("indices"), list):
        values = record["indices"]
    else:
        relative = str(
            _first(record, "indices_path", "extraction_indices_path", "index_path")
        )
        path = _pal_artifact_path(relative)
        declared_hash = _first(
            record, "indices_file_sha256", "index_artifact_sha256", "file_sha256"
        )
        assert str(declared_hash) == _sha256_file(path)
        if path.suffix == ".npy":
            values = np.load(path, allow_pickle=False).tolist()
        elif path.suffix == ".json":
            value = json.loads(path.read_text(encoding="utf-8"))
            values = (
                value
                if isinstance(value, list)
                else _first(value, "indices", "extraction_indices")
            )
        else:
            frame = pd.read_csv(path)
            values = frame[_column(frame, "index", "extraction_index")].tolist()
    indices = np.asarray(values, dtype=np.int64)
    assert indices.ndim == 1 and len(indices) > 0
    assert np.array_equal(indices, np.sort(np.unique(indices)))
    return indices


def _pal_artifact_path(value: Any, *, required_prefix: str | None = None) -> Path:
    """Resolve one declared repository-relative PAL artifact without traversal."""

    relative = str(value)
    relative_path = Path(relative)
    assert not relative_path.is_absolute() and ".." not in relative_path.parts
    assert relative_path.as_posix() == relative
    assert any(
        relative == prefix or relative.startswith(prefix + "/")
        for prefix in PAL_PREFIXES
    )
    if required_prefix is not None:
        assert relative.startswith(required_prefix.rstrip("/") + "/")
    return _require(ROOT / relative)


def _seven_metrics_from_date_levels(
    smaller: pd.DataFrame, larger: pd.DataFrame
) -> dict[str, float]:
    """Recompute the accepted seven convergence metrics from saved date rows."""

    date_left = _date_column(smaller)
    date_right = _date_column(larger)
    left = smaller.copy()
    right = larger.copy()
    left[date_left] = pd.to_datetime(left[date_left], errors="raise")
    right[date_right] = pd.to_datetime(right[date_right], errors="raise")
    left = left.sort_values(date_left, kind="stable").reset_index(drop=True)
    right = right.sort_values(date_right, kind="stable").reset_index(drop=True)
    assert left[date_left].is_unique and right[date_right].is_unique
    assert left[date_left].tolist() == right[date_right].tolist()
    dates = pd.DatetimeIndex(left[date_left])
    u_left = left[_u_column(left)].to_numpy(dtype=float)
    u_right = right[_u_column(right)].to_numpy(dtype=float)
    assert np.isfinite(u_left).all() and np.isfinite(u_right).all()
    assert ((0.0 <= u_left) & (u_left <= 1.0)).all()
    assert ((0.0 <= u_right) & (u_right <= 1.0)).all()
    raw_left_prediction = pd.to_numeric(
        left[
        _column(left, "majority_prediction", "function_vote_prediction")
        ],
        errors="raise",
    ).to_numpy(dtype=float)
    raw_right_prediction = pd.to_numeric(
        right[
        _column(right, "majority_prediction", "function_vote_prediction")
        ],
        errors="raise",
    ).to_numpy(dtype=float)
    assert np.isfinite(raw_left_prediction).all()
    assert np.isfinite(raw_right_prediction).all()
    assert np.isin(raw_left_prediction, (0.0, 1.0)).all()
    assert np.isin(raw_right_prediction, (0.0, 1.0)).all()
    left_prediction = raw_left_prediction.astype(np.uint8)
    right_prediction = raw_right_prediction.astype(np.uint8)
    raw_truth_left = pd.to_numeric(
        left[_column(left, "true_class", "target")], errors="raise"
    ).to_numpy(dtype=float)
    raw_truth_right = pd.to_numeric(
        right[_column(right, "true_class", "target")], errors="raise"
    ).to_numpy(dtype=float)
    assert np.isfinite(raw_truth_left).all() and np.isfinite(raw_truth_right).all()
    assert np.isin(raw_truth_left, (0.0, 1.0)).all()
    assert np.isin(raw_truth_right, (0.0, 1.0)).all()
    truth_left = raw_truth_left.astype(np.uint8)
    truth_right = raw_truth_right.astype(np.uint8)
    assert np.array_equal(truth_left, truth_right)
    assert np.isin(truth_left, (0, 1)).all()
    rank_left = pd.Series(u_left).rank(method="average").to_numpy(dtype=float)
    rank_right = pd.Series(u_right).rank(method="average").to_numpy(dtype=float)
    assert np.std(rank_left) > 0.0 and np.std(rank_right) > 0.0
    assert np.std(u_left) > 0.0 and np.std(u_right) > 0.0
    top_count = max(1, (len(dates) + 9) // 10)
    top_left = set(
        pd.DataFrame({"date": dates, "U": u_left})
        .sort_values(["U", "date"], ascending=[False, True], kind="stable")
        .head(top_count)["date"]
    )
    top_right = set(
        pd.DataFrame({"date": dates, "U": u_right})
        .sort_values(["U", "date"], ascending=[False, True], kind="stable")
        .head(top_count)["date"]
    )
    high_left = set(dates[u_left > 0.50])
    high_right = set(dates[u_right > 0.50])
    high_union = high_left | high_right
    return {
        "spearman_correlation_u": float(np.corrcoef(rank_left, rank_right)[0, 1]),
        "pearson_correlation_u": float(np.corrcoef(u_left, u_right)[0, 1]),
        "mean_absolute_u_difference": float(np.mean(np.abs(u_left - u_right))),
        "maximum_absolute_u_difference": float(np.max(np.abs(u_left - u_right))),
        "top_10_percent_overlap_fraction": len(top_left & top_right) / top_count,
        "u_above_0_50_jaccard": (
            1.0 if not high_union else len(high_left & high_right) / len(high_union)
        ),
        "function_vote_balanced_accuracy_difference": float(
            balanced_accuracy_score(truth_left, left_prediction)
            - balanced_accuracy_score(truth_left, right_prediction)
        ),
    }


def _assert_nested_contains(observed: Any, expected: Any) -> None:
    """Compare an auditable expected payload while allowing documented extra keys."""

    if isinstance(expected, Mapping):
        assert isinstance(observed, Mapping)
        assert set(expected).issubset(observed)
        for key, value in expected.items():
            _assert_nested_contains(observed[key], value)
        return
    if isinstance(expected, (list, tuple)):
        assert isinstance(observed, (list, tuple))
        assert len(observed) == len(expected)
        for left, right in zip(observed, expected, strict=True):
            _assert_nested_contains(left, right)
        return
    if isinstance(expected, (float, np.floating)):
        assert float(observed) == pytest.approx(float(expected), abs=1e-12)
        return
    assert observed == expected


def _pal_module(name: str):
    qualified = f"co2_rashomon.paper2_temporal.rolling_origin.pal.{name}"
    try:
        return importlib.import_module(qualified)
    except ModuleNotFoundError as error:
        if error.name == qualified or str(error.name).startswith(qualified + "."):
            pytest.skip(f"{qualified}: {ABSENT_DETAIL}")
        raise


def _logic_module():
    for name in ("post_analysis", "analysis", "finalize"):
        try:
            module = importlib.import_module(
                f"co2_rashomon.paper2_temporal.rolling_origin.pal.{name}"
            )
        except ModuleNotFoundError as error:
            if str(error.name).startswith(
                "co2_rashomon.paper2_temporal.rolling_origin.pal"
            ):
                continue
            raise
        convergence = hasattr(
            module, "should_run_pal_extraction_convergence"
        ) or hasattr(module, "should_run_extraction_convergence")
        focused = hasattr(module, "should_run_pal_focused_audit") or hasattr(
            module, "should_run_focused_audit"
        )
        if convergence and focused:
            return module
    pytest.skip(
        "co2_rashomon.paper2_temporal.rolling_origin.pal trigger helpers: "
        + ABSENT_DETAIL
    )


def _analysis_module():
    """Load PAL analysis so PAL-local wrappers—not an MHD test alias—are exercised."""

    return _pal_module("analysis")


def _run_convergence(helper: Any, *args: Any, **kwargs: Any) -> Mapping[str, Any]:
    function = getattr(
        helper,
        "should_run_pal_extraction_convergence",
        getattr(helper, "should_run_extraction_convergence", None),
    )
    assert callable(function)
    return function(*args, **kwargs)


def _run_focused(helper: Any, *args: Any, **kwargs: Any) -> Mapping[str, Any]:
    function = getattr(
        helper,
        "should_run_pal_focused_audit",
        getattr(helper, "should_run_focused_audit", None),
    )
    assert callable(function)
    return function(*args, **kwargs)


def _triggered(decision: Mapping[str, Any]) -> bool:
    """Read the auditable decision field rather than relying on mapping truthiness."""

    assert "triggered" in decision, decision
    assert isinstance(decision["triggered"], (bool, np.bool_)), decision
    return bool(decision["triggered"])


def _load_file_module(name: str, path: Path):
    _require(path)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _schedule() -> pd.DataFrame:
    return _csv(OUTPUT / "origin_schedule.csv")


def _ready_schedule() -> pd.DataFrame:
    frame = _schedule()
    status = _column(frame, "readiness_status", "status")
    return frame.loc[
        frame[status].astype(str).str.upper().str.replace("_", " ").eq("READY")
    ].copy()


def _origin_path(origin_id: str) -> Path:
    return OUTPUT / "origins" / origin_id


def _matrix_path(origin_id: str) -> Path:
    candidates = (
        _origin_path(origin_id) / "prediction_matrices.npz",
        RESULTS / "origins" / origin_id / "prediction_matrices.npz",
    )
    return next((path for path in candidates if path.is_file()), candidates[0])


def _read_split(origin_id: str, split: str) -> pd.DataFrame:
    candidates = (
        _origin_path(origin_id) / f"features_{split}.csv",
        _origin_path(origin_id) / f"{split}_features.csv",
    )
    path = next((item for item in candidates if item.is_file()), candidates[0])
    frame = _csv(path)
    date_column = _column(frame, "date", "timestamp", "supervised_date")
    frame[date_column] = pd.to_datetime(frame[date_column], errors="raise")
    return frame.set_index(date_column).sort_index()


def _read_binary(origin_id: str, split: str) -> pd.DataFrame:
    frame = _csv(_origin_path(origin_id) / f"binary_{split}.csv")
    date_candidates = [
        name for name in ("date", "timestamp", "supervised_date") if name in frame
    ]
    if date_candidates:
        frame = frame.drop(columns=date_candidates)
    return frame


def _feature_columns(frame: pd.DataFrame) -> list[str]:
    columns = [str(column) for column in frame.columns if column not in CONTEXT_COLUMNS]
    assert len(columns) == 45
    return columns


def _semantic_specs(manifest: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    quantiles = list(manifest["quantiles"])
    counters: dict[str, int] = {}
    output: dict[str, Mapping[str, Any]] = {}
    for item in manifest["features"]:
        source = str(item["source_feature"])
        if item["kind"] == "passthrough":
            key = f"passthrough|{source}"
        else:
            position = counters.get(source, 0)
            counters[source] = position + 1
            key = f"greater_than|{source}|q={float(quantiles[position]):g}"
        output[key] = item
    return output


def test_01_six_group_1041_file_preservation_gate_is_exact() -> None:
    baseline = _json(BASELINE)
    audit = _json(AUDIT)
    expected = baseline["accepted_expected_artifacts"]
    assert set(expected) == set(ACCEPTED_GROUP_COUNTS)
    assert {key: len(value) for key, value in expected.items()} == ACCEPTED_GROUP_COUNTS
    paths = [str(item["path"]) for records in expected.values() for item in records]
    assert len(paths) == 1_041
    assert len(set(paths)) == 1_041
    assert baseline["repository"]["branch"] == "feature/paper2-temporal"
    assert baseline["repository"]["head"] == "9161080ddee498d381da4e2c47df13cdeb3a8258"
    assert baseline["repository"]["tracked_working_tree_clean"] is True
    for group, records in expected.items():
        _assert_hash_records(records)
        comparison = audit["accepted_artifact_comparisons"][group]
        assert comparison["expected_file_count"] == ACCEPTED_GROUP_COUNTS[group]
        assert comparison["verified_file_count"] == ACCEPTED_GROUP_COUNTS[group]
        assert comparison["unchanged"] is True
        assert comparison["changed_paths"] == []
        assert comparison["missing_paths"] == []
        assert comparison.get("unexpected_added_paths", []) == []
    assert audit["accepted_artifacts_unchanged"] is True
    assert audit["preservation_passed"] is True
    assert audit["present_but_unverifiable_artifacts"] == []
    assert audit["absent_artifact_statement"] == ABSENT_DETAIL
    assert len(audit["absent_local_ignored_artifacts"]) == 11


def test_preservation_comparison_fails_closed_for_synthetic_change() -> None:
    preservation = _load_file_module(
        "pal_rolling_preservation_test", WORK / "preservation.py"
    )
    records = _json(BASELINE)["accepted_expected_artifacts"][
        "accepted_mhd_rolling_origin_pilot"
    ]
    changed = [dict(item) for item in records]
    changed[0]["sha256"] = "0" * 64
    comparison = preservation._compare(records, changed)
    assert comparison["unchanged"] is False
    assert comparison["changed_paths"] == [records[0]["path"]]


def test_locked_input_is_the_accepted_pal_primary_series_not_strict_qc() -> None:
    lock = _json(PRIMARY_LOCK)
    assert _sha256_file(_require(PRIMARY_DAILY)) == EXPECTED_PREPARED_SHA256
    assert _sha256_file(_require(PRIMARY_RETAINED)) == EXPECTED_RETAINED_SHA256
    assert lock["prepared_daily_sha256"] == EXPECTED_PREPARED_SHA256
    assert lock["retained_daily_sha256"] == EXPECTED_RETAINED_SHA256
    assert lock["fixed_height_m"] == pytest.approx(12.0)
    assert str(lock["station_code"]).upper() == "PAL"
    assert (
        lock["source_sha256"]
        == "9d226e3a6f96f9a22defdcf341cd0c7f3900fbd2bb90369daaf92bc0a35cd9b8"
    )


def test_pal_configuration_locks_primary_series_and_frozen_praxis_rules() -> None:
    root = _require_directory(CONFIG_DIR)
    paths = sorted(root.glob("*.yaml"))
    if not paths:
        pytest.skip(f"{CONFIG_DIR.relative_to(ROOT)}/*.yaml: {ABSENT_DETAIL}")
    document = yaml.safe_load(paths[0].read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    prepare_summary = _json(OUTPUT / "prepare_summary.json")
    assert prepare_summary["config_sha256"] == _sha256_file(paths[0])
    serialized = json.dumps(document).lower()
    assert "pal" in serialized and "12" in serialized and "2026.2" in serialized
    assert EXPECTED_PREPARED_SHA256 in serialized
    strict_values = _deep_values(
        document, {"strict_qc_sensitivity_run", "use_strict_quality_control"}
    )
    assert strict_values and not any(bool(value) for value in strict_values)
    strict_lock = _json(STRICT_LOCK)
    assert EXPECTED_PREPARED_SHA256 != strict_lock["prepared_daily_sha256"]
    assert EXPECTED_RETAINED_SHA256 != strict_lock["retained_daily_sha256"]
    for flag in ("r", "u", "o"):
        assert f'"{flag}"' in serialized
    assert any(
        int(value) == 18
        for value in _deep_values(
            document, {"minimum_valid_hours", "minimum_hourly_observations"}
        )
    )
    praxis = document["praxis"]
    assert str(praxis["version"]) == "0.0.30"
    assert int(praxis["maximum_depth"]) == 3
    assert float(praxis["lambda_reg"]) == pytest.approx(0.01)
    assert float(praxis["epsilon"]) == pytest.approx(0.03)
    assert int(praxis["maximum_extraction"]) == 10_000
    assert int(_first(document, "random_seed", "seed")) == 42
    convergence = document["analysis"]["convergence_audit"]
    assert int(convergence["formal_eligible_count_strictly_greater_than"]) == 10_000
    assert float(convergence["function_count_factor_strictly_greater_than"]) == 3.0
    assert (
        convergence["function_count_factor_definition"]
        == "symmetric_maximum_divided_by_minimum"
    )
    assert float(convergence["mean_u_difference_strictly_greater_than"]) == 0.08
    assert list(
        _first(
            convergence,
            "deterministic_distributed_extraction_sizes",
            "audit_extraction_sizes",
            "extraction_sizes",
        )
    ) == [2_500, 5_000, 7_500, 10_000]
    assert list(convergence["subset_comparison_extraction_sizes"]) == [7_500, 10_000]
    focused = document["analysis"]["focused_audit"]
    assert float(focused["later_training_addition_fraction_strictly_less_than"]) == 0.10
    assert float(focused["mean_u_difference_strictly_greater_than"]) == 0.08
    assert (
        float(
            focused["empirical_function_count_symmetric_factor_strictly_greater_than"]
        )
        == 3.0
    )
    assert (
        float(focused["formal_eligible_count_symmetric_factor_strictly_greater_than"])
        == 3.0
    )
    assert focused["eligibility_rule"] == "both_complete_or_adequately_converged"


def test_calendar_blocks_are_calendar_based_and_origin_confined() -> None:
    helper = _analysis_module()
    dates = pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-02-15", "2020-02-16"])
    blocks = helper.calendar_moving_blocks(dates, block_days=30)
    assert [tuple(block.tolist()) for block in blocks] == [(0, 1), (1,), (2, 3), (3,)]
    frame = pd.DataFrame(
        {
            "origin_id": ["a", "a", "b", "b"],
            "test_date": dates,
            "U": [0.1, 0.2, 0.8, 0.9],
            "majority_prediction": [0, 1, 0, 1],
            "majority_correct": [True, True, False, False],
        }
    )
    with pytest.raises(Exception, match="one origin|exactly one origin|mixed"):
        helper.moving_block_bootstrap(frame, block_days=30, replicates=2, seed=42)

    manifest_left = {
        "quantiles": [0.5],
        "features": [
            {
                "output_feature": "x_gt_1",
                "source_feature": "x",
                "kind": "greater_than",
                "threshold": 1.0,
            }
        ],
    }
    manifest_right = {
        "quantiles": [0.5],
        "features": [
            {
                "output_feature": "x_gt_2",
                "source_feature": "x",
                "kind": "greater_than",
                "threshold": 2.0,
            }
        ],
    }
    training = pd.DataFrame(
        {"x": [0.0, 1.0, 2.0, 3.0]},
        index=pd.date_range("2020-01-01", periods=4, freq="D"),
    )
    threshold_rows, flip_rows, threshold_document = (
        helper.compare_adjacent_threshold_sequence(
            ["left", "right"],
            {"left": manifest_left, "right": manifest_right},
            {"left": training, "right": training},
        )
    )
    threshold_summary = threshold_document["pairs"][0]
    assert len(threshold_rows) == len(flip_rows) == 1
    assert float(
        threshold_rows.iloc[0]["common_source_population_sd_ddof0"]
    ) == pytest.approx(float(np.std(training["x"], ddof=0)), abs=1e-12)
    assert float(
        threshold_rows.iloc[0]["normalized_absolute_threshold_change"]
    ) == pytest.approx(1.0 / float(np.std(training["x"], ddof=0)), abs=1e-12)
    assert int(flip_rows.iloc[0]["binary_flip_count"]) == 1
    assert float(flip_rows.iloc[0]["binary_flip_proportion"]) == pytest.approx(0.25)
    assert threshold_summary["changed_numeric_threshold_count"] == 1
    assert threshold_summary["changed_numeric_threshold_proportion"] == pytest.approx(
        1.0
    )


def test_overlap_router_uses_an_exact_100_common_date_boundary() -> None:
    helper = _analysis_module()
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    left = pd.DataFrame({"test_date": dates, "U": np.linspace(0.0, 1.0, 100)})
    right = pd.DataFrame({"test_date": dates, "U": np.linspace(1.0, 0.0, 100)})
    accepted = helper.route_overlap_pair(left, right, min_common_dates=100)
    rejected = helper.route_overlap_pair(left.iloc[:-1], right, min_common_dates=100)
    assert bool(accepted["included_in_primary_matched_comparison"])
    assert int(accepted["common_test_date_count"]) == 100
    assert not bool(rejected["included_in_primary_matched_comparison"])
    assert int(rejected["common_test_date_count"]) == 99
    assert not bool(rejected["pointwise_metrics_computed"])

    transition_dates = pd.date_range("2021-01-01", periods=3, freq="D")
    transition_left = pd.DataFrame(
        {
            "test_date": transition_dates,
            "U": [0.1, 0.8, 0.2],
            "majority_prediction": [0, 0, 1],
            "majority_correct": [True, False, True],
            "stability_category": ["stable", "unstable", "stable"],
        }
    )
    transition_right = pd.DataFrame(
        {
            "test_date": transition_dates,
            "U": [0.9, 0.8, 0.1],
            "majority_prediction": [1, 0, 0],
            "majority_correct": [False, False, True],
            "stability_category": ["unstable", "unstable", "stable"],
        }
    )
    transitions = helper.route_overlap_pair(
        transition_left, transition_right, min_common_dates=3
    )
    assert transitions["stability_category_transitions"] == {
        "stable -> stable": 1,
        "stable -> unstable": 1,
        "unstable -> unstable": 1,
    }
    assert transitions["correctness_transitions"] == {
        "False -> False": 1,
        "True -> False": 1,
        "True -> True": 1,
    }


def test_convergence_trigger_is_strict_and_symmetric_in_function_factor() -> None:
    helper = _logic_module()
    current = {
        "formal_eligible_tree_count": 10_001,
        "empirical_function_count": 100,
        "mean_u": 0.4,
    }
    exact = [{"empirical_function_count": 300, "mean_u": 0.4}]
    above = [{"empirical_function_count": 301, "mean_u": 0.4}]
    assert not _triggered(_run_convergence(helper, current, exact))
    lower_to_higher = _run_convergence(helper, current, above)
    assert _triggered(lower_to_higher), "100 versus 301 must trigger symmetrically"
    reverse = _run_convergence(
        helper,
        {**current, "empirical_function_count": 301},
        [{"empirical_function_count": 100, "mean_u": 0.4}],
    )
    assert _triggered(reverse), "301 versus 100 must trigger symmetrically"
    assert not _triggered(
        _run_convergence(
            helper, {**current, "formal_eligible_tree_count": 10_000}, above
        )
    )
    assert not _triggered(
        _run_convergence(
            helper, current, [{"empirical_function_count": 100, "mean_u": 0.48}]
        )
    )
    assert _triggered(
        _run_convergence(
            helper, current, [{"empirical_function_count": 100, "mean_u": 0.480001}]
        )
    )
    assert _triggered(
        _run_convergence(
            helper,
            {**current, "mean_u": 0.480001},
            [{"empirical_function_count": 100, "mean_u": 0.40}],
        )
    )
    no_adjacent_change = [{"empirical_function_count": 100, "mean_u": 0.40}]
    assert not _triggered(_run_convergence(helper, current, no_adjacent_change))
    assert _triggered(
        _run_convergence(
            helper,
            current,
            no_adjacent_change,
            limit_may_materially_affect_interpretation=True,
        )
    )
    assert not _triggered(
        _run_convergence(
            helper,
            {**current, "formal_eligible_tree_count": 10_000},
            no_adjacent_change,
            limit_may_materially_affect_interpretation=True,
        )
    )


def test_focused_trigger_accepts_complete_or_explicitly_adequately_converged() -> None:
    helper = _logic_module()
    earlier = {
        "training_sample_count": 1_000,
        "mean_u": 0.40,
        "empirical_function_count": 100,
        "formal_eligible_tree_count": 1_000,
        "run_status": "COMPLETE",
        "complete_or_subset": "complete",
    }
    subset = {
        "training_sample_count": 1_099,
        "mean_u": 0.480001,
        "empirical_function_count": 100,
        "formal_eligible_tree_count": 1_000,
        "run_status": "COMPLETE",
        "complete_or_subset": "subset",
        "adequately_converged": True,
        "seven_metric_convergence_passed": True,
        "convergence_rule": "accepted_seven_metric_rule",
    }
    assert _triggered(_run_focused(helper, earlier, subset))
    earlier_subset = {**subset, "training_sample_count": 1_000, "mean_u": 0.40}
    assert _triggered(_run_focused(helper, earlier_subset, subset))
    assert _triggered(
        _run_focused(
            helper,
            subset,
            {
                **earlier,
                "training_sample_count": 1_199,
                "mean_u": 0.40,
            },
        )
    ), "adequately converged may occur on either side of the adjacent pair"
    unproven = dict(subset)
    unproven.pop("seven_metric_convergence_passed")
    unproven.pop("convergence_rule")
    with pytest.raises(DataValidationError, match="seven-metric pass provenance"):
        _run_focused(helper, earlier, unproven)
    unclaimed = dict(unproven)
    unclaimed.pop("adequately_converged")
    assert not _triggered(_run_focused(helper, earlier, unclaimed))
    unconverged = {
        **subset,
        "adequately_converged": False,
        "seven_metric_convergence_passed": False,
    }
    assert not _triggered(_run_focused(helper, earlier, unconverged))
    exact_growth = {**subset, "training_sample_count": 1_100}
    assert not _triggered(_run_focused(helper, earlier, exact_growth))
    decreasing_training = {**subset, "training_sample_count": 999}
    assert not _triggered(_run_focused(helper, earlier, decreasing_training))
    exact_u = {**subset, "mean_u": 0.48}
    assert not _triggered(_run_focused(helper, earlier, exact_u))
    exact_function_factor = {
        **subset,
        "mean_u": 0.40,
        "empirical_function_count": 300,
    }
    assert not _triggered(_run_focused(helper, earlier, exact_function_factor))
    above_function_factor = {
        **exact_function_factor,
        "empirical_function_count": 301,
    }
    assert _triggered(_run_focused(helper, earlier, above_function_factor))
    assert _triggered(
        _run_focused(
            helper,
            {
                **earlier,
                "empirical_function_count": 301,
            },
            {
                **subset,
                "mean_u": 0.40,
                "empirical_function_count": 100,
            },
        )
    )
    assert _triggered(
        _run_focused(
            helper,
            {**earlier, "formal_eligible_tree_count": 3_001},
            {**subset, "mean_u": 0.40, "formal_eligible_tree_count": 1_000},
        )
    )
    exact_eligible_factor = {
        **subset,
        "mean_u": 0.40,
        "formal_eligible_tree_count": 3_000,
    }
    assert not _triggered(_run_focused(helper, earlier, exact_eligible_factor))
    assert _triggered(
        _run_focused(
            helper,
            earlier,
            {
                **exact_eligible_factor,
                "formal_eligible_tree_count": 3_001,
            },
        )
    )
    failed = {**subset, "failed": True}
    assert not _triggered(_run_focused(helper, earlier, failed))


def test_episode_helper_splits_at_every_missing_calendar_date() -> None:
    helper = _analysis_module()
    frame = pd.DataFrame(
        {
            "origin_id": "origin_test",
            "test_date": pd.to_datetime(
                ["2020-01-01", "2020-01-02", "2020-01-04", "2020-01-05", "2020-01-06"]
            ),
            "U": [0.8, 0.9, 0.8, 0.2, 0.9],
            "majority_correct": [True, False, True, True, False],
        }
    )
    episodes = helper.detect_unstable_episodes(frame)
    assert episodes[["start_date", "end_date"]].astype(str).to_dict("records") == [
        {"start_date": "2020-01-01", "end_date": "2020-01-02"},
        {"start_date": "2020-01-04", "end_date": "2020-01-04"},
        {"start_date": "2020-01-06", "end_date": "2020-01-06"},
    ]

    common_dates = pd.date_range("2021-01-01", periods=15, freq="D")
    left_high = {1, 2, 3, 6, 7, 10, 15}
    right_high = {1, 2, 6, 7, 8, 12, 15}
    left = pd.DataFrame(
        {
            "test_date": common_dates,
            "U": [0.8 if day in left_high else 0.2 for day in range(1, 16)],
        }
    )
    right = pd.DataFrame(
        {
            "test_date": common_dates,
            "U": [0.8 if day in right_high else 0.2 for day in range(1, 16)],
        }
    )
    comparison = helper.compare_overlapping_episodes(
        left, right, left_origin_id="left", right_origin_id="right"
    )
    assert comparison["classification"].value_counts().to_dict() == {
        "shortened": 1,
        "extended": 1,
        "removed": 1,
        "preserved": 1,
        "newly_identified": 1,
    }


def test_seven_metric_convergence_rule_has_exact_inclusive_boundaries() -> None:
    helper = _analysis_module()
    exact = {
        "spearman_correlation_u": 0.98,
        "pearson_correlation_u": 0.98,
        "mean_absolute_u_difference": 0.02,
        "maximum_absolute_u_difference": 0.10,
        "top_10_percent_overlap_fraction": 0.90,
        "u_above_0_50_jaccard": 0.90,
        "function_vote_balanced_accuracy_difference": -0.01,
    }
    result = helper.evaluate_seven_metric_convergence(exact)
    assert result["criteria"] == SEVEN_METRIC_RULE
    assert result["passed"] is True
    positive_boundary = {
        **exact,
        "function_vote_balanced_accuracy_difference": 0.01,
    }
    assert helper.evaluate_seven_metric_convergence(positive_boundary)["passed"] is True
    positive_failure = {
        **exact,
        "function_vote_balanced_accuracy_difference": 0.01000001,
    }
    assert helper.evaluate_seven_metric_convergence(positive_failure)["passed"] is False
    for key in exact:
        failed = dict(exact)
        if key in {
            "spearman_correlation_u",
            "pearson_correlation_u",
            "top_10_percent_overlap_fraction",
            "u_above_0_50_jaccard",
        }:
            failed[key] -= 1e-8
        elif key == "function_vote_balanced_accuracy_difference":
            failed[key] = -0.01000001
        else:
            failed[key] += 1e-8
        assert helper.evaluate_seven_metric_convergence(failed)["passed"] is False


def test_02_candidate_origins_follow_every_yearly_calendar_step() -> None:
    schedule = _schedule().copy()
    anchor_column = _column(
        schedule, "nominal_evaluation_end", "candidate_anchor_date", "origin_date"
    )
    anchors = pd.DatetimeIndex(pd.to_datetime(schedule[anchor_column]))
    assert anchors.is_monotonic_increasing and anchors.is_unique
    assert len(anchors) == 23
    for earlier, later in itertools.pairwise(anchors):
        assert later == earlier + pd.DateOffset(years=1)
    document = _json(OUTPUT / "origin_schedule.json")
    records = _records(document, "candidates", "origins", "schedule")
    assert [str(item["origin_id"]) for item in records] == schedule["origin_id"].astype(
        str
    ).tolist()
    records_by_origin = {str(item["origin_id"]): item for item in records}
    assert len(records_by_origin) == len(schedule)
    for _, row in schedule.iterrows():
        origin_id = str(row["origin_id"])
        item = records_by_origin[origin_id]
        for field in (
            "training_start",
            "training_end",
            "validation_start",
            "validation_end",
            "test_start",
            "test_end",
        ):
            assert str(item[field]) == str(row[field])
        for split, prefix in (
            ("train", "train"),
            ("validation", "validation"),
            ("test", "test"),
        ):
            assert int(item[f"{prefix}_sample_count"]) == int(
                row[f"{prefix}_sample_count"]
            )
            assert item["class_counts"][split] == {
                "0": int(row[f"{prefix}_class_0_count"]),
                "1": int(row[f"{prefix}_class_1_count"]),
            }
            assert str(item["date_sha256"][split]) == str(row[f"{prefix}_date_sha256"])
            assert str(item["label_sha256"][split]) == str(
                row[f"{prefix}_label_sha256"]
            )
        assert int(item["training_validation_purge_calendar_days"]) == int(
            row["training_validation_purge_calendar_days"]
        )
        assert int(item["validation_test_purge_calendar_days"]) == int(
            row["validation_test_purge_calendar_days"]
        )
        assert str(item["readiness_status"]) == str(row["readiness_status"])
        observed_reason = str(item.get("exclusion_reason", "") or "")
        expected_reason = (
            "" if pd.isna(row["exclusion_reason"]) else str(row["exclusion_reason"])
        )
        assert observed_reason == expected_reason
    assert int(_first(document, "candidate_count", "candidate_origin_count")) == 23
    flags = _deep_values(
        document,
        {
            "performance_used_for_selection",
            "praxis_results_used_for_selection",
            "instability_used_for_selection",
            "model_results_used_for_selection",
            "test_performance_used_for_selection_or_readiness",
        },
    )
    assert flags and not any(bool(value) for value in flags)
    markdown = _require(OUTPUT / "origin_schedule.md").read_text(encoding="utf-8")
    assert all(str(value) in markdown for value in schedule["origin_id"])
    assert markdown.count("\n| ") >= len(schedule)
    for _, row in schedule.iterrows():
        assert (
            f"{int(row['training_validation_purge_calendar_days'])}/"
            f"{int(row['validation_test_purge_calendar_days'])}"
        ) in markdown


def test_calendar_schedule_reconstructs_from_the_locked_primary_daily_series() -> None:
    from co2_rashomon.features import build_feature_dataset
    from co2_rashomon.paper2_temporal.rolling_origin.schedule import (
        generate_origin_schedule,
    )

    context = _pal_module("context")
    loaded = context.load_pal_rolling_origin_config()
    document = loaded[0] if isinstance(loaded, tuple) else loaded
    read = context.read_locked_pal_daily(document)
    daily = read[0] if isinstance(read, tuple) else read
    feature_config = (
        context._feature_config(document)
        if hasattr(context, "_feature_config")
        else _pal_module("preparation")._feature_config(document)
    )
    supervised = build_feature_dataset(daily, feature_config).frame
    raw = document["origin_schedule"]
    readiness = document["readiness"]
    reconstructed = generate_origin_schedule(
        supervised,
        daily,
        validation_count=int(raw["validation_target_valid_supervised_dates"]),
        test_count=int(raw["test_target_valid_supervised_dates"]),
        purge_days=int(raw["purge_gap_days"]),
        step_calendar_years=int(raw["step_calendar_years"]),
        minimum_training_samples=int(readiness["minimum_training_samples"]),
        minimum_validation_samples=int(readiness["minimum_validation_samples"]),
        minimum_test_samples=int(readiness["minimum_test_samples"]),
        target_method=str(document["target"]["method"]),
    )
    saved = _schedule().set_index("origin_id")
    assert [item.origin_id for item in reconstructed.candidates] == saved.index.tolist()
    for item in reconstructed.candidates:
        row = saved.loc[item.origin_id]
        for name in (
            "training_start",
            "training_end",
            "validation_start",
            "validation_end",
            "test_start",
            "test_end",
            "training_samples",
            "validation_samples",
            "test_samples",
            "training_validation_purge_calendar_days",
            "validation_test_purge_calendar_days",
            "readiness_status",
            "exclusion_reason",
        ):
            expected = item.record[name]
            observed = row[name]
            if pd.isna(observed) and expected == "":
                continue
            assert str(observed) == str(expected)
        for split in ("train", "validation", "test"):
            assert row[f"{split}_date_sha256"] == item.record["date_sha256"][split]
            assert row[f"{split}_label_sha256"] == item.record["label_sha256"][split]
            start_name = "training_start" if split == "train" else f"{split}_start"
            end_name = "training_end" if split == "train" else f"{split}_end"
            partition = supervised.loc[
                (supervised.index >= pd.Timestamp(row[start_name]))
                & (supervised.index <= pd.Timestamp(row[end_name]))
            ]
            assert len(partition) == int(row[f"{split}_sample_count"])
            independent_labels = (
                partition["target_delta"].to_numpy(dtype=float) > 0.0
            ).astype(np.uint8)
            assert np.array_equal(
                item.targets[split].to_numpy(dtype=np.uint8), independent_labels
            )
            assert row[f"{split}_date_sha256"] == _date_hash(partition.index)
            assert row[f"{split}_label_sha256"] == _label_hash(independent_labels)
            assert int(row[f"{split}_class_0_count"]) == int(
                np.count_nonzero(independent_labels == 0)
            )
            assert int(row[f"{split}_class_1_count"]) == int(
                np.count_nonzero(independent_labels == 1)
            )


def test_03_all_excluded_origins_remain_documented() -> None:
    schedule = _schedule()
    status = _column(schedule, "readiness_status", "status")
    reason = _column(schedule, "exclusion_reason", "exclusion_reasons")
    normalized = schedule[status].astype(str).str.upper().str.replace("_", " ")
    excluded = ~normalized.eq("READY")
    assert int((~excluded).sum()) == 19
    assert int(excluded.sum()) == 4
    assert (
        schedule.loc[excluded, reason].fillna("").astype(str).str.strip().ne("").all()
    )
    assert (
        schedule.loc[~excluded, reason].fillna("").astype(str).str.strip().eq("").all()
    )
    document = _json(OUTPUT / "origin_schedule.json")
    assert int(_first(document, "ready_count", "ready_origin_count")) == 19
    assert int(_first(document, "excluded_count", "excluded_origin_count")) == 4
    records = _records(document, "candidates", "origins", "schedule")
    assert {str(item["origin_id"]) for item in records} == set(
        schedule["origin_id"].astype(str)
    )


def test_04_partition_order_and_both_purges_are_strictly_valid() -> None:
    schedule = _schedule().copy()
    aliases = {
        "train_start": ("train_start", "training_start"),
        "train_end": ("train_end", "training_end", "training_cutoff"),
        "validation_start": ("validation_start",),
        "validation_end": ("validation_end",),
        "test_start": ("test_start",),
        "test_end": ("test_end",),
    }
    for canonical, names in aliases.items():
        schedule[canonical] = pd.to_datetime(schedule[_column(schedule, *names)])
    assert (
        (schedule.train_start <= schedule.train_end)
        & (schedule.train_end < schedule.validation_start)
        & (schedule.validation_start <= schedule.validation_end)
        & (schedule.validation_end < schedule.test_start)
        & (schedule.test_start <= schedule.test_end)
    ).all()
    first = (schedule.validation_start - schedule.train_end).dt.days
    second = (schedule.test_start - schedule.validation_end).dt.days
    assert first.gt(30).all() and second.gt(30).all()
    assert np.array_equal(
        first,
        schedule[
            _column(
                schedule,
                "training_validation_purge_calendar_days",
                "train_validation_purge_days",
            )
        ].astype(int),
    )
    assert np.array_equal(
        second,
        schedule[
            _column(
                schedule,
                "validation_test_purge_calendar_days",
                "validation_test_purge_days",
            )
        ].astype(int),
    )


def test_05_readiness_counts_hashes_labels_and_disjointness_reproduce() -> None:
    schedule = _schedule().set_index("origin_id")
    ready_ids = _ready_schedule()["origin_id"].astype(str).tolist()
    assert len(ready_ids) == 19
    for origin_id in ready_ids:
        row = schedule.loc[origin_id]
        frames = {
            split: _read_split(origin_id, split)
            for split in ("train", "validation", "test")
        }
        assert len(frames["train"]) >= 500
        assert len(frames["validation"]) >= 250
        assert len(frames["test"]) >= 250
        for split, frame in frames.items():
            assert frame.index.is_unique and frame.index.is_monotonic_increasing
            assert set(frame["target"].astype(int)) == {0, 1}
            assert np.array_equal(
                frame["target"].to_numpy(dtype=np.uint8),
                (frame["target_delta"].to_numpy(dtype=float) > 0.0).astype(np.uint8),
            )
            count_names = (
                ("training_samples", "train_samples", "train_sample_count")
                if split == "train"
                else (f"{split}_samples", f"{split}_sample_count")
            )
            assert int(row[_column(schedule, *count_names)]) == len(frame)
            assert str(
                row[_column(schedule, f"{split}_date_sha256", f"{split}_date_hash")]
            ) == _date_hash(frame.index)
            assert str(
                row[_column(schedule, f"{split}_label_sha256", f"{split}_label_hash")]
            ) == _label_hash(frame["target"])
            class_counts = frame["target"].astype(int).value_counts()
            assert int(row[f"{split}_class_0_count"]) == int(class_counts.get(0, 0))
            assert int(row[f"{split}_class_1_count"]) == int(class_counts.get(1, 0))
            assert (
                pd.to_datetime(frame["target_timestamp"])
                == frame.index + pd.Timedelta(days=1)
            ).all()
        assert frames["train"].index.intersection(frames["validation"].index).empty
        assert frames["train"].index.intersection(frames["test"].index).empty
        assert frames["validation"].index.intersection(frames["test"].index).empty
        preparation = _json(_origin_path(origin_id) / "origin_preparation.json")
        for names in (
            ("date_alignment_exact", "all_dates_and_labels_align_exactly"),
            ("label_alignment_exact", "all_dates_and_labels_align_exactly"),
            ("no_duplicate_supervised_dates",),
            ("partitions_disjoint", "partitions_pairwise_disjoint"),
            ("calendar_gap_safe", "no_feature_crosses_calendar_gap"),
            ("purges_valid", "both_purges_strictly_greater_than_30_days"),
        ):
            assert bool(_first(preparation, *names))
        assert not bool(
            _first(
                preparation,
                "test_results_used_for_readiness",
                "performance_used_for_readiness",
            )
        )


def test_06_no_feature_or_target_crosses_a_missing_pal_calendar_date() -> None:
    daily = _csv(PRIMARY_DAILY, parse_dates=["timestamp"]).set_index("timestamp")
    observed = set(daily.index[daily["co2"].notna()])
    for origin_id in _ready_schedule()["origin_id"].astype(str):
        for split in ("train", "validation", "test"):
            frame = _read_split(origin_id, split)
            for origin in frame.index:
                required = {
                    origin + pd.Timedelta(days=offset) for offset in range(-29, 2)
                }
                assert required.issubset(observed), (
                    f"{origin_id}/{split} bridges a gap at {origin.date()}"
                )


def test_07_thresholds_are_fitted_afresh_from_each_origin_training_frame() -> None:
    hashes: dict[str, str] = {}
    for origin_id in _ready_schedule()["origin_id"].astype(str):
        directory = _origin_path(origin_id)
        train = _read_split(origin_id, "train")
        features = _feature_columns(train)
        saved = _json(directory / "binarization_manifest.json")
        fitted = TrainingQuantileBinarizer(tuple(saved["quantiles"])).fit(
            train[features]
        )
        observed = fitted.manifest()
        reconstructed = fitted.transform(train[features])
        binary = _read_binary(origin_id, "train")
        assert saved["fit_scope"] in {
            "this_origin_training_partition_only",
            "origin_specific_training_partition_only",
        }
        assert (
            saved.get(
                "thresholds_copied_from_another_origin_or_fixed_period_experiment",
                False,
            )
            is False
        )
        assert observed["removed"] == saved["removed"]
        assert observed["n_output_features"] == saved["n_output_features"]
        assert list(reconstructed.columns) == list(binary.columns)
        assert np.array_equal(reconstructed.to_numpy(), binary.to_numpy())
        for split in ("validation", "test"):
            continuous = _read_split(origin_id, split)
            expected_binary = fitted.transform(continuous[features])
            saved_binary = _read_binary(origin_id, split)
            assert list(expected_binary.columns) == list(saved_binary.columns)
            assert np.array_equal(expected_binary.to_numpy(), saved_binary.to_numpy())
        for left, right in zip(observed["features"], saved["features"], strict=True):
            assert left["output_feature"] == right["output_feature"]
            assert left["source_feature"] == right["source_feature"]
            assert left["kind"] == right["kind"]
            if left["threshold"] is None:
                assert right["threshold"] is None
            else:
                assert float(left["threshold"]) == pytest.approx(
                    float(right["threshold"]), abs=1e-12
                )
        hashes[origin_id] = _sha256_file(directory / "binarization_manifest.json")
        preparation = _json(directory / "origin_preparation.json")
        assert (
            str(
                _first(
                    preparation,
                    "binarization_manifest_sha256",
                    "threshold_manifest_sha256",
                )
            )
            == hashes[origin_id]
        )
        assert bool(
            _first(
                preparation,
                "fresh_origin_specific_binarizer",
                "thresholds_independently_fitted",
            )
        )
    assert len(hashes) == 19


def test_08_original_and_binary_feature_order_hashes_are_deterministic() -> None:
    reference: list[str] | None = None
    for origin_id in _ready_schedule()["origin_id"].astype(str):
        directory = _origin_path(origin_id)
        features = _feature_columns(_read_split(origin_id, "train"))
        reference = features if reference is None else reference
        assert features == reference
        for split in ("validation", "test"):
            assert _feature_columns(_read_split(origin_id, split)) == features
        manifest = _json(directory / "binarization_manifest.json")
        binary_order = [str(item["output_feature"]) for item in manifest["features"]]
        for split in ("train", "validation", "test"):
            assert list(_read_binary(origin_id, split).columns) == binary_order
        preparation = _json(directory / "origin_preparation.json")
        assert str(
            _first(preparation, "feature_order_sha256", "original_feature_order_sha256")
        ) == _canonical_hash(features)
        assert str(
            _first(
                preparation,
                "binary_feature_order_sha256",
                "retained_binary_feature_order_sha256",
            )
        ) == _canonical_hash(binary_order)


def test_baseline_models_are_complete_and_reconcile_for_every_ready_origin() -> None:
    table = _csv(OUTPUT / "baseline_results_by_origin.csv")
    document = _json(OUTPUT / "baseline_results_by_origin.json")
    ready_ids = set(_ready_schedule()["origin_id"].astype(str))
    assert set(table["origin_id"].astype(str)) == ready_ids
    expected_models = {
        "majority_class",
        "direction_persistence",
        "logistic_regression",
        "greedy_cart",
    }
    for origin_id in ready_ids:
        rows = table.loc[table["origin_id"].astype(str) == origin_id]
        assert set(rows["model"]) == expected_models and len(rows) == 4
        total = rows[
            ["true_positive", "true_negative", "false_positive", "false_negative"]
        ].sum(axis=1)
        assert total.eq(len(_read_split(origin_id, "test"))).all()
        assert rows["evaluation_partition"].astype(str).str.contains("test").all()
        predictions = _csv(
            _origin_path(origin_id) / "baseline_test_predictions.csv",
            parse_dates=["date"],
        )
        test = _read_split(origin_id, "test")
        assert predictions["date"].tolist() == test.index.tolist()
        truth = predictions["true_class"].to_numpy(dtype=np.uint8)
        assert np.array_equal(truth, test["target"].to_numpy(dtype=np.uint8))
        for _, row in rows.iterrows():
            model = str(row["model"])
            prediction = predictions[model].to_numpy(dtype=np.uint8)
            matrix = confusion_matrix(truth, prediction, labels=[0, 1])
            tn, fp, fn, tp = matrix.ravel()
            assert int(row["true_positive"]) == int(tp)
            assert int(row["true_negative"]) == int(tn)
            assert int(row["false_positive"]) == int(fp)
            assert int(row["false_negative"]) == int(fn)
            assert float(row["accuracy"]) == pytest.approx(
                accuracy_score(truth, prediction), abs=1e-12
            )
            assert float(row["balanced_accuracy"]) == pytest.approx(
                balanced_accuracy_score(truth, prediction), abs=1e-12
            )
            assert float(row["f1"]) == pytest.approx(
                f1_score(truth, prediction, zero_division=0), abs=1e-12
            )
            assert float(
                row[_column(rows, "mcc", "matthews_correlation_coefficient")]
            ) == pytest.approx(matthews_corrcoef(truth, prediction), abs=1e-12)
            assert json.loads(row["confusion_matrix_json"]) == matrix.tolist()
            assert row["prediction_sha256"] == _sha256_array(prediction, np.uint8)
            assert not bool(row["test_performance_used_for_origin_retention"])
    json_rows = pd.DataFrame(_records(document, "results", "rows", "baseline_results"))
    assert "confusion_matrix" in json_rows and "confusion_matrix_json" not in json_rows
    json_rows["confusion_matrix_json"] = json_rows["confusion_matrix"].map(
        lambda value: json.dumps(value, separators=(",", ":"))
    )
    pd.testing.assert_frame_equal(
        table.reset_index(drop=True),
        json_rows.loc[:, table.columns].reset_index(drop=True),
        check_dtype=False,
        rtol=1e-12,
        atol=1e-12,
    )
    serialized = json.dumps(document).lower()
    assert "readiness" in serialized and "test performance" in serialized


def test_09_praxis_formal_bounds_and_distributed_extraction_indices_reproduce() -> None:
    table = _csv(OUTPUT / "praxis_summary_by_origin.csv")
    document = _json(OUTPUT / "praxis_summary_by_origin.json")
    ready_ids = set(_ready_schedule()["origin_id"].astype(str))
    assert set(table["origin_id"].astype(str)) == ready_ids
    assert document["status"] == "COMPLETE_FOR_ALL_READY_ORIGINS"
    assert int(document["ready_origin_count"]) == len(ready_ids)
    assert set(map(str, document["ready_origin_ids"])) == ready_ids
    assert str(document["settings"]["version"]) == "0.0.30"
    aggregate_from_json = pd.DataFrame(document["origins"])
    pd.testing.assert_frame_equal(
        table.reset_index(drop=True),
        aggregate_from_json.loc[:, table.columns].reset_index(drop=True),
        check_dtype=False,
        rtol=1e-12,
        atol=1e-12,
    )
    aggregate = table.set_index("origin_id")
    for origin_id in ready_ids:
        directory = _origin_path(origin_id)
        row = aggregate.loc[origin_id]
        boundary = _json(directory / "boundary_semantics.json")
        semantics = _json(directory / "extraction_semantics.json")
        correctness = _json(directory / "correctness_validation.json")
        run = _json(directory / "origin_run_summary.json")
        runtime = _json(directory / "runtime_and_memory.json")
        raw = float(boundary["raw_relative_threshold_calculation"]["value"])
        assert raw == pytest.approx(
            (1.0 + float(boundary["epsilon"])) * float(boundary["minimum_objective"])
        )
        formal = int(boundary["study_defined_eligible_objective_bound"])
        assert formal == round(raw)
        eligible = int(boundary["formal_eligible_tree_count"])
        assert eligible == int(semantics["formal_eligible_tree_count"])
        with np.load(_require(_matrix_path(origin_id)), allow_pickle=False) as data:
            indices = data["evaluated_tree_indices"].astype(np.int64)
            objectives = data["objectives"].astype(float)
            training = data["train_predictions"]
            validation = data["validation_predictions"]
            test = data["test_predictions"]
        expected = np.asarray(
            _distributed_indices(eligible, min(10_000, eligible)), dtype=np.int64
        )
        assert np.array_equal(indices, expected)
        extracted = len(indices)
        assert len(objectives) == extracted
        assert training.shape[0] == validation.shape[0] == test.shape[0] == extracted
        assert training.shape[1] == len(_read_split(origin_id, "train"))
        assert validation.shape[1] == len(_read_split(origin_id, "validation"))
        assert test.shape[1] == len(_read_split(origin_id, "test"))
        assert float(np.min(objectives)) == pytest.approx(
            float(boundary["minimum_objective"]), abs=1e-12
        )
        index_sha256 = _sha256_array(indices, np.int64)
        assert semantics["evaluated_tree_indices_sha256"] == index_sha256
        assert semantics["expected_evaluated_tree_indices_sha256"] == index_sha256
        assert correctness["extraction_indices_sha256"] == index_sha256
        assert correctness["expected_extraction_indices_sha256"] == index_sha256
        assert np.isfinite(objectives).all()
        assert np.all(objectives <= formal)
        for predictions in (training, validation, test):
            assert set(np.unique(predictions)).issubset({0, 1})
            assert np.isfinite(predictions).all()
        assert str(correctness["status"]).lower() == "passed"
        assert correctness["all_extracted_objectives_within_formal_eligible_bound"]
        assert correctness["exact_training_date_alignment"]
        assert correctness["exact_validation_date_alignment"]
        assert correctness["exact_test_date_alignment"]
        assert correctness["independent_path_reconstruction"]["all_exact_matches"]
        path_checks = correctness["independent_path_reconstruction"]["checks"]
        assert len(path_checks) == int(
            correctness["independent_path_reconstruction"]["checked_tree_count"]
        )
        assert path_checks
        assert all(
            bool(item["validation_exact_match"]) and bool(item["test_exact_match"])
            for item in path_checks
        )
        diagnostics = run["set_diagnostics"]
        assert run["status"] == "COMPLETE"
        assert str(run["praxis"]["version"]) == "0.0.30"
        expected_float_values = {
            "minimum_objective": boundary["minimum_objective"],
            "raw_tolerance_threshold": raw,
        }
        expected_integer_values = {
            "formal_eligible_bound": formal,
            "praxis_internal_bound": boundary["praxis_internal_objective_bound"],
            "internal_represented_tree_count": boundary[
                "praxis_internal_represented_tree_count"
            ],
            "formal_eligible_tree_count": eligible,
            "extracted_tree_count": extracted,
        }
        for key, value in expected_float_values.items():
            assert float(diagnostics[key]) == pytest.approx(float(value), abs=1e-12)
            assert float(row[key]) == pytest.approx(float(value), abs=1e-12)
        for key, value in expected_integer_values.items():
            assert int(diagnostics[key]) == int(value)
            assert int(row[key]) == int(value)
        expected_status = "complete" if eligible <= 10_000 else "subset"
        assert diagnostics["complete_or_subset"] == expected_status
        assert str(row["complete_or_subset"]) == expected_status
        assert row["extraction_index_sha256"] == index_sha256
        assert float(row["runtime_seconds"]) == pytest.approx(
            float(runtime["wall_clock_seconds"]["origin_total"]), abs=1e-12
        )
        assert int(row["peak_memory_bytes"]) == int(
            runtime["memory"]["process_peak_rss_after_bytes"]
        )
        assert float(row["runtime_seconds"]) > 0.0
        assert int(row["peak_memory_bytes"]) > 0
        assert str(row["tree_praxis_version"]) == "0.0.30"
        assert str(row["correctness_status"]).lower() == "passed"


def test_10_empirical_prediction_function_hashes_are_exact_and_deterministic() -> None:
    for origin_id in _ready_schedule()["origin_id"].astype(str):
        directory = _origin_path(origin_id)
        with np.load(_require(_matrix_path(origin_id)), allow_pickle=False) as data:
            validation = data["validation_predictions"]
            test = data["test_predictions"]
            positions = data["function_representative_positions"].astype(np.int64)
            assert np.array_equal(
                data["function_validation_predictions"], validation[positions]
            )
            assert np.array_equal(data["function_test_predictions"], test[positions])
        expected = combined_function_hash_manifest(validation, test)
        actual = _csv(directory / "empirical_function_hash_manifest.csv")
        pd.testing.assert_frame_equal(expected, actual, check_dtype=False)
        correctness = _json(directory / "correctness_validation.json")
        assert correctness["combined_prediction_hash_manifest_reproduced"] is True
        assert correctness["prediction_matrices_sha256"] == _sha256_file(
            _matrix_path(origin_id)
        )


def test_11_extraction_semantics_are_complete_or_deterministic_subset_never_uniform() -> (
    None
):
    for origin_id in _ready_schedule()["origin_id"].astype(str):
        semantics = _json(_origin_path(origin_id) / "extraction_semantics.json")
        eligible = int(semantics["formal_eligible_tree_count"])
        extracted = int(semantics["extracted_tree_count"])
        assert semantics["selection_mode"] == "distributed_indices"
        assert semantics["random_sampling_used"] is False
        assert semantics.get("uniform_sampling_claimed", False) is False
        if eligible <= 10_000:
            assert extracted == eligible
            assert semantics["complete_formal_eligible_set"] is True
            assert semantics["subset_based"] is False
            assert semantics["status_label"] == "complete"
        else:
            assert extracted == 10_000 < eligible
            assert semantics["complete_formal_eligible_set"] is False
            assert semantics["subset_based"] is True
            assert semantics["status_label"] == "subset"
            assert "deterministic" in str(semantics["selection_description"]).lower()
            assert "not a uniform sample" in str(semantics["subset_limitation"]).lower()


def test_functional_multiplicity_reproduces_from_prediction_groups() -> None:
    table = _csv(OUTPUT / "functional_multiplicity_by_origin.csv")
    document = _json(OUTPUT / "functional_multiplicity_by_origin.json")
    ready_ids = set(_ready_schedule()["origin_id"].astype(str))
    assert set(table["origin_id"].astype(str)) == ready_ids
    for origin_id in ready_ids:
        row = table.loc[table["origin_id"].astype(str) == origin_id].iloc[0]
        with np.load(_require(_matrix_path(origin_id)), allow_pickle=False) as data:
            tree_predictions = data["test_predictions"].astype(np.uint8)
            function_predictions = data["function_test_predictions"].astype(np.uint8)
            tree_count = int(tree_predictions.shape[0])
            function_count = int(function_predictions.shape[0])
        manifest = _csv(
            _origin_path(origin_id) / "empirical_function_hash_manifest.csv"
        )
        representative = _as_bool(manifest[_column(manifest, "is_representative")])
        assert int(representative.sum()) == function_count
        assert int(row[_column(table, "extracted_tree_count")]) == tree_count
        assert int(row[_column(table, "empirical_function_count")]) == function_count
        expected_rate = 1.0 - function_count / tree_count
        assert float(
            row[_column(table, "functional_deduplication_rate", "deduplication_rate")]
        ) == pytest.approx(expected_rate)
        group_column = _column(manifest, "group_size", "equivalence_group_size")
        groups = manifest.loc[representative]
        assert int(row[_column(table, "largest_equivalence_group")]) == int(
            groups[group_column].max()
        )
        assert float(
            row[_column(table, "median_equivalence_group_size")]
        ) == pytest.approx(float(groups[group_column].median()))
        truth = _read_split(origin_id, "test")["target"].to_numpy(dtype=np.uint8)
        for prefix, predictions in (
            ("function_vote", function_predictions),
            ("tree_vote", tree_predictions),
        ):
            positive = predictions.mean(axis=0)
            vote = (positive >= 0.5).astype(np.uint8)
            assert float(row[f"{prefix}_accuracy"]) == pytest.approx(
                accuracy_score(truth, vote), abs=1e-12
            )
            assert float(row[f"{prefix}_balanced_accuracy"]) == pytest.approx(
                balanced_accuracy_score(truth, vote), abs=1e-12
            )
            assert float(row[f"{prefix}_f1"]) == pytest.approx(
                f1_score(truth, vote, zero_division=0), abs=1e-12
            )
            assert float(row[f"{prefix}_mcc"]) == pytest.approx(
                matthews_corrcoef(truth, vote), abs=1e-12
            )
            u = 4.0 * positive * (1.0 - positive)
            weight = (
                "function_weighted" if prefix == "function_vote" else "tree_weighted"
            )
            assert float(row[f"{weight}_mean_U"]) == pytest.approx(
                float(np.mean(u)), abs=1e-12
            )
            assert float(row[f"{weight}_median_U"]) == pytest.approx(
                float(np.median(u)), abs=1e-12
            )
    json_rows = pd.DataFrame(
        _records(document, "origins", "rows", "functional_multiplicity")
    )
    pd.testing.assert_frame_equal(
        table.reset_index(drop=True),
        json_rows.loc[:, table.columns].reset_index(drop=True),
        check_dtype=False,
        rtol=1e-12,
        atol=1e-12,
    )


def test_12_date_level_instability_reproduces_every_function_prediction_matrix() -> (
    None
):
    long = _csv(
        OUTPUT / "date_level_instability_by_origin.csv", float_precision="round_trip"
    )
    date_column = _date_column(long)
    u_column = _u_column(long)
    long[date_column] = pd.to_datetime(long[date_column])
    assert set(long.columns) == {
        "origin_id",
        "test_date",
        "U",
        "positive_vote_fraction",
        "correct_function_fraction",
        "majority_prediction",
        "majority_correct",
        "unanimous",
        "stability_category",
        "outcome_category",
    }
    assert not long.duplicated(["origin_id", date_column]).any()
    assert long[u_column].between(0.0, 1.0).all()
    ready_ids = set(_ready_schedule()["origin_id"].astype(str))
    assert set(long["origin_id"].astype(str)) == ready_ids
    for origin_id in ready_ids:
        rows = (
            long.loc[long["origin_id"].astype(str) == origin_id]
            .sort_values(date_column)
            .reset_index(drop=True)
        )
        split = _read_split(origin_id, "test").sort_index()
        assert rows[date_column].tolist() == split.index.tolist()
        with np.load(_require(_matrix_path(origin_id)), allow_pickle=False) as data:
            predictions = data["function_test_predictions"].astype(np.uint8)
        positive = predictions.mean(axis=0)
        expected_u = 4.0 * positive * (1.0 - positive)
        truth = split["target"].to_numpy(dtype=np.uint8)
        correct_fraction = np.where(truth == 1, positive, 1.0 - positive)
        majority = (positive >= 0.5).astype(np.uint8)
        assert np.allclose(rows["positive_vote_fraction"], positive, atol=1e-15)
        assert np.allclose(rows[u_column], expected_u, atol=1e-15)
        assert np.allclose(
            rows["correct_function_fraction"], correct_fraction, atol=1e-15
        )
        assert np.array_equal(rows["majority_prediction"].astype(np.uint8), majority)
        assert np.array_equal(rows["majority_correct"].astype(bool), majority == truth)
        assert np.array_equal(
            rows["unanimous"].astype(bool), np.isin(positive, (0.0, 1.0))
        )
        expected_stability = np.where(expected_u > 0.50, "unstable", "stable")
        assert np.array_equal(
            rows["stability_category"].astype(str), expected_stability
        )
        majority_correct = majority == truth
        expected_outcome = np.select(
            (
                (expected_u <= 0.50) & majority_correct,
                (expected_u <= 0.50) & ~majority_correct,
                (expected_u > 0.50) & majority_correct,
                (expected_u > 0.50) & ~majority_correct,
            ),
            (
                "stable_correct",
                "stable_incorrect",
                "unstable_majority_correct",
                "unstable_majority_incorrect",
            ),
            default="invalid",
        )
        assert "invalid" not in expected_outcome
        assert np.array_equal(rows["outcome_category"].astype(str), expected_outcome)


def _pointwise_pair_metrics(left: pd.DataFrame, right: pd.DataFrame) -> dict[str, Any]:
    date = _date_column(left)
    a = left.set_index(pd.to_datetime(left[date])).sort_index()
    b = right.set_index(pd.to_datetime(right[_date_column(right)])).sort_index()
    common = a.index.intersection(b.index)
    if len(common) == 0:
        return {"common_date_count": 0}
    av = a.loc[common, _u_column(a)].to_numpy(dtype=float)
    bv = b.loc[common, _u_column(b)].to_numpy(dtype=float)
    count = max(1, int(np.ceil(0.10 * len(common))))
    a_top = set(np.argsort(-av, kind="stable")[:count].tolist())
    b_top = set(np.argsort(-bv, kind="stable")[:count].tolist())
    high_a = set(np.flatnonzero(av > 0.50).tolist())
    high_b = set(np.flatnonzero(bv > 0.50).tolist())
    return {
        "common_date_count": len(common),
        "spearman_correlation_u": pd.Series(av).corr(pd.Series(bv), method="spearman"),
        "pearson_correlation_u": pd.Series(av).corr(pd.Series(bv), method="pearson"),
        "mean_absolute_u_difference": float(np.mean(np.abs(av - bv))),
        "maximum_absolute_u_difference": float(np.max(np.abs(av - bv))),
        "top_10_percent_overlap": len(a_top & b_top) / count,
        "u_above_0_50_jaccard": len(high_a & high_b) / len(high_a | high_b)
        if high_a | high_b
        else 1.0,
        "majority_prediction_agreement": float(
            np.mean(
                a.loc[common, "majority_prediction"].to_numpy(dtype=np.uint8)
                == b.loc[common, "majority_prediction"].to_numpy(dtype=np.uint8)
            )
        ),
    }


def test_13_matched_origin_comparisons_use_shared_pal_dates_only() -> None:
    helper = _analysis_module()
    long = _csv(
        OUTPUT / "date_level_instability_by_origin.csv", float_precision="round_trip"
    )
    long[_date_column(long)] = pd.to_datetime(long[_date_column(long)])
    table = _csv(OUTPUT / "overlapping_origin_comparison.csv")
    document = _json(OUTPUT / "overlapping_origin_comparison.json")
    ready_ids = _ready_schedule()["origin_id"].astype(str).tolist()
    expected_pairs = set(itertools.combinations(ready_ids, 2))
    assert (
        set(zip(table["origin_id_a"].astype(str), table["origin_id_b"].astype(str)))
        == expected_pairs
    )
    routed_rows: list[dict[str, Any]] = []
    for left_id, right_id in itertools.combinations(ready_ids, 2):
        left = long.loc[long.origin_id.astype(str) == left_id]
        right = long.loc[long.origin_id.astype(str) == right_id]
        expected = _pointwise_pair_metrics(left, right)
        routed = helper.route_overlap_pair(
            left,
            right,
            min_common_dates=100,
            left_origin_id=left_id,
            right_origin_id=right_id,
        )
        routed_rows.append(routed)
        row = table.loc[
            table.origin_id_a.astype(str).eq(left_id)
            & table.origin_id_b.astype(str).eq(right_id)
        ].iloc[0]
        common = int(row[_column(table, "common_date_count", "common_test_date_count")])
        assert common == expected["common_date_count"]
        included = bool(
            row[
                _column(
                    table,
                    "included_in_primary_matched_comparison",
                    "sufficient_overlap",
                )
            ]
        )
        assert included is (common >= 100)
        assert bool(row["pointwise_metrics_computed"]) is bool(
            routed["pointwise_metrics_computed"]
        )
        assert str(row["comparison_status"]) == str(routed["comparison_status"])
        metric_aliases = {
            "spearman_correlation_u": ("spearman_correlation_u",),
            "pearson_correlation_u": ("pearson_correlation_u",),
            "mean_absolute_u_difference": ("mean_absolute_u_difference",),
            "maximum_absolute_u_difference": ("maximum_absolute_u_difference",),
            "top_10_percent_overlap": (
                "top_10_percent_overlap",
                "top_fraction_overlap_fraction",
            ),
            "u_above_0_50_jaccard": (
                "u_above_0_50_jaccard",
                "u_greater_than_0_50_jaccard",
            ),
            "majority_prediction_agreement": ("majority_prediction_agreement",),
        }
        if included:
            for key, aliases in metric_aliases.items():
                assert float(row[_column(table, *aliases)]) == pytest.approx(
                    float(expected[key]), abs=1e-12
                )
            assert (
                json.loads(row["stability_category_transitions_json"])
                == routed["stability_category_transitions"]
            )
            assert (
                json.loads(row["correctness_transitions_json"])
                == routed["correctness_transitions"]
            )
        else:
            for aliases in metric_aliases.values():
                assert pd.isna(row[_column(table, *aliases)])
            assert not bool(row["pointwise_metrics_computed"])
    assert document["matched_comparisons"] == [
        row for row in routed_rows if row["included_in_primary_matched_comparison"]
    ]
    assert document["insufficient_overlap_pairs"] == [
        row for row in routed_rows if not row["included_in_primary_matched_comparison"]
    ]


def test_14_bootstrap_outputs_use_30_calendar_days_and_one_origin_only() -> None:
    helper = _analysis_module()
    intervals = _csv(OUTPUT / "origin_bootstrap_intervals.csv")
    ready_ids = set(_ready_schedule()["origin_id"].astype(str))
    assert set(intervals["origin_id"].astype(str)) == ready_ids
    assert intervals.groupby("origin_id").size().eq(4).all()
    aliases = {"mean_U": "mean_u", "proportion_U_gt_0_50": "proportion_u_above_0_50"}
    normalized = intervals["metric"].replace(aliases)
    assert set(normalized) == {
        "mean_u",
        "proportion_u_above_0_50",
        "function_vote_balanced_accuracy",
        "majority_error_rate",
    }
    assert intervals[_column(intervals, "block_days", "block_length_days")].eq(30).all()
    assert intervals["replicates"].eq(2_000).all()
    assert intervals["seed"].eq(42).all()
    assert (
        intervals[_column(intervals, "resampling_scope")]
        .astype(str)
        .str.lower()
        .str.contains("within")
        .all()
    )
    assert not _as_bool(intervals["dates_treated_as_independent"]).any()
    metadata = _json(OUTPUT / "origin_bootstrap_metadata.json")
    by_origin = _first(metadata, "origins", "bootstrap_by_origin")
    assert set(by_origin) == ready_ids
    for origin_id, item in by_origin.items():
        assert int(item["block_days"]) == 30
        assert int(item["replicates"]) == 2_000
        assert int(item["seed"]) == 42
        assert bool(item["origin_confined"])
        assert bool(item["missing_dates_not_filled"])
    long = _csv(
        OUTPUT / "date_level_instability_by_origin.csv", float_precision="round_trip"
    )
    for origin_id in ready_ids:
        rows = long.loc[long.origin_id.astype(str) == origin_id].copy()
        expected_intervals, expected_metadata = helper.moving_block_bootstrap(
            rows,
            block_days=30,
            replicates=2_000,
            seed=42,
        )
        assert by_origin[origin_id] == expected_metadata
        expected_intervals["metric"] = expected_intervals["metric"].replace(aliases)
        prediction = rows["majority_prediction"].to_numpy(dtype=np.uint8)
        truth = np.where(
            rows["majority_correct"].astype(bool), prediction, 1 - prediction
        ).astype(np.uint8)
        estimates = {
            "mean_u": float(rows[_u_column(rows)].mean()),
            "proportion_u_above_0_50": float(rows[_u_column(rows)].gt(0.50).mean()),
            "function_vote_balanced_accuracy": float(
                balanced_accuracy_score(truth, prediction)
            ),
            "majority_error_rate": float(np.mean(truth != prediction)),
        }
        observed = intervals.loc[intervals.origin_id.astype(str) == origin_id]
        for metric, estimate in estimates.items():
            row = observed.loc[observed.metric.replace(aliases) == metric].iloc[0]
            expected_row = expected_intervals.loc[
                expected_intervals.metric == metric
            ].iloc[0]
            assert float(row["estimate"]) == pytest.approx(estimate, abs=1e-12)
            assert float(row["estimate"]) == pytest.approx(
                float(expected_row["estimate"]), abs=1e-12
            )
            assert float(row["ci_95_lower"]) == pytest.approx(
                float(expected_row["lower_95"]), abs=1e-12
            )
            assert float(row["ci_95_upper"]) == pytest.approx(
                float(expected_row["upper_95"]), abs=1e-12
            )


def test_15_every_origin_summary_value_reproduces_from_date_rows() -> None:
    long = _csv(
        OUTPUT / "date_level_instability_by_origin.csv", float_precision="round_trip"
    )
    summary = _csv(OUTPUT / "origin_level_summary.csv")
    summary_json = _json(OUTPUT / "origin_level_summary.json")
    json_rows = pd.DataFrame(_records(summary_json, "origins", "rows"))
    pd.testing.assert_frame_equal(
        summary.reset_index(drop=True),
        json_rows.loc[:, summary.columns].reset_index(drop=True),
        check_dtype=False,
        rtol=1e-12,
        atol=1e-12,
    )
    schedule = _ready_schedule().set_index("origin_id")
    praxis = _csv(OUTPUT / "praxis_summary_by_origin.csv").set_index("origin_id")
    functions = _csv(OUTPUT / "functional_multiplicity_by_origin.csv").set_index(
        "origin_id"
    )
    ready_ids = set(_ready_schedule()["origin_id"].astype(str))
    assert set(summary["origin_id"].astype(str)) == ready_ids
    for origin_id in ready_ids:
        rows = long.loc[long.origin_id.astype(str) == origin_id]
        row = summary.loc[summary.origin_id.astype(str) == origin_id].iloc[0]
        u = rows[_u_column(rows)].to_numpy(dtype=float)
        expected = {
            "mean_u": np.mean(u),
            "median_u": np.median(u),
            "standard_deviation_u": np.std(u, ddof=0),
            "interquartile_range_u": np.quantile(u, 0.75) - np.quantile(u, 0.25),
            "proportion_u_above_0_50": np.mean(u > 0.50),
            "proportion_u_above_0_75": np.mean(u > 0.75),
            "unanimous_proportion": rows["unanimous"].astype(bool).mean(),
        }
        aliases = {
            "standard_deviation_u": ("standard_deviation_u", "std_u"),
            "interquartile_range_u": ("interquartile_range_u", "iqr_u"),
        }
        for key, value in expected.items():
            column = _column(summary, *aliases.get(key, (key,)))
            assert float(row[column]) == pytest.approx(float(value), abs=1e-12)
        outcome = rows["outcome_category"].value_counts(normalize=True)
        for label in (
            "stable_correct",
            "stable_incorrect",
            "unstable_majority_correct",
            "unstable_majority_incorrect",
        ):
            column = _column(summary, f"proportion_{label}", f"{label}_proportion")
            assert float(row[column]) == pytest.approx(
                float(outcome.get(label, 0.0)), abs=1e-12
            )
        prediction = rows["majority_prediction"].to_numpy(dtype=np.uint8)
        truth = np.where(
            rows["majority_correct"].astype(bool), prediction, 1 - prediction
        )
        assert float(row[_column(summary, "function_vote_accuracy")]) == pytest.approx(
            float(np.mean(truth == prediction)), abs=1e-12
        )
        assert float(
            row[_column(summary, "function_vote_balanced_accuracy")]
        ) == pytest.approx(balanced_accuracy_score(truth, prediction), abs=1e-12)
        assert int(
            row[_column(summary, "test_sample_count", "test_date_count")]
        ) == len(rows)
        assert int(row["training_sample_count"]) == int(
            schedule.loc[
                origin_id, _column(schedule, "training_samples", "train_samples")
            ]
        )
        preparation = _json(_origin_path(origin_id) / "origin_preparation.json")
        assert int(row["retained_binary_feature_count"]) == int(
            _first(preparation, "retained_binary_feature_count", "binary_feature_count")
        )
        assert int(row["formal_eligible_tree_count"]) == int(
            praxis.loc[origin_id, "formal_eligible_tree_count"]
        )
        assert int(row["empirical_function_count"]) == int(
            functions.loc[origin_id, "empirical_function_count"]
        )
        assert float(row["functional_deduplication_rate"]) == pytest.approx(
            float(
                functions.loc[
                    origin_id,
                    _column(
                        functions, "functional_deduplication_rate", "deduplication_rate"
                    ),
                ]
            ),
            abs=1e-12,
        )


def _adjacent_ready_pairs() -> list[tuple[str, str]]:
    ready = _ready_schedule().copy()
    order = _column(ready, "origin_order")
    return list(itertools.pairwise(ready.sort_values(order)["origin_id"].astype(str)))


def test_16_adjacent_threshold_evolution_uses_common_training_rows_only() -> None:
    helper = _analysis_module()
    thresholds = _csv(
        OUTPUT / "adjacent_origin_threshold_comparison.csv",
        float_precision="round_trip",
    )
    flips = _csv(
        OUTPUT / "adjacent_origin_binary_flips.csv", float_precision="round_trip"
    )
    summary = _json(OUTPUT / "threshold_evolution_summary.json")
    origin_order = (
        _ready_schedule().sort_values("origin_order")["origin_id"].astype(str).tolist()
    )
    manifests = {
        origin_id: _json(_origin_path(origin_id) / "binarization_manifest.json")
        for origin_id in origin_order
    }
    training_frames = {
        origin_id: _read_split(origin_id, "train") for origin_id in origin_order
    }
    expected_thresholds, expected_flips, expected_summary = (
        helper.compare_adjacent_threshold_sequence(
            origin_order, manifests, training_frames
        )
    )
    pd.testing.assert_frame_equal(
        thresholds.reset_index(drop=True),
        expected_thresholds.reset_index(drop=True),
        check_dtype=False,
        rtol=1e-12,
        atol=1e-12,
    )
    pd.testing.assert_frame_equal(
        flips.reset_index(drop=True),
        expected_flips.reset_index(drop=True),
        check_dtype=False,
        rtol=1e-12,
        atol=1e-12,
    )
    assert summary == expected_summary
    left_column = _column(
        thresholds, "origin_id_earlier", "earlier_origin_id", "origin_id_left"
    )
    right_column = _column(
        thresholds, "origin_id_later", "later_origin_id", "origin_id_right"
    )
    expected_pairs = set(_adjacent_ready_pairs())
    assert (
        set(
            zip(
                thresholds[left_column].astype(str),
                thresholds[right_column].astype(str),
            )
        )
        == expected_pairs
    )
    for earlier, later in expected_pairs:
        earlier_frame = _read_split(earlier, "train")
        later_frame = _read_split(later, "train")
        common = earlier_frame.index.intersection(later_frame.index, sort=False)
        assert common.equals(earlier_frame.index)
        features = _feature_columns(earlier_frame)
        pd.testing.assert_frame_equal(
            earlier_frame.loc[common, features],
            later_frame.loc[common, features],
            check_dtype=False,
            rtol=0.0,
            atol=1e-9,
        )
        rows = thresholds.loc[
            thresholds[left_column].astype(str).eq(earlier)
            & thresholds[right_column].astype(str).eq(later)
        ]
        assert (
            rows[
                _column(
                    thresholds, "common_training_row_count", "common_train_date_count"
                )
            ]
            .astype(int)
            .eq(len(common))
            .all()
        )
        earlier_specs = _semantic_specs(
            _json(_origin_path(earlier) / "binarization_manifest.json")
        )
        later_specs = _semantic_specs(
            _json(_origin_path(later) / "binarization_manifest.json")
        )
        shared = set(earlier_specs) & set(later_specs)
        assert shared
        pair_flips = flips.loc[
            flips[
                _column(
                    flips, "origin_id_earlier", "earlier_origin_id", "origin_id_left"
                )
            ]
            .astype(str)
            .eq(earlier)
            & flips[
                _column(flips, "origin_id_later", "later_origin_id", "origin_id_right")
            ]
            .astype(str)
            .eq(later)
        ]
        semantic = _column(
            pair_flips, "semantic_slot", "semantic_threshold_key", "semantic_key"
        )
        flip_count = _column(
            pair_flips, "binary_flip_count", "total_binary_flip_count", "flip_count"
        )
        for _, flip in pair_flips.iterrows():
            key = str(flip[semantic])
            assert key in earlier_specs and key in later_specs
            left_spec, right_spec = earlier_specs[key], later_specs[key]
            if left_spec["kind"] != "greater_than":
                assert int(flip[flip_count]) == 0
                continue
            source = str(left_spec["source_feature"])
            left_binary = earlier_frame.loc[common, source].to_numpy(
                dtype=float
            ) > float(left_spec["threshold"])
            right_binary = later_frame.loc[common, source].to_numpy(
                dtype=float
            ) > float(right_spec["threshold"])
            assert int(flip[flip_count]) == int(
                np.count_nonzero(left_binary != right_binary)
            )
    serialized = json.dumps(summary).lower()
    assert "common training" in serialized
    assert "causal" in serialized and ("not" in serialized or "false" in serialized)


def test_17_saved_unstable_episodes_reproduce_without_gap_bridging() -> None:
    helper = _analysis_module()
    long = _csv(
        OUTPUT / "date_level_instability_by_origin.csv", float_precision="round_trip"
    )
    if _date_column(long) != "test_date":
        long = long.rename(columns={_date_column(long): "test_date"})
    if _u_column(long) != "U":
        long = long.rename(columns={_u_column(long): "U"})
    saved = _csv(
        OUTPUT / "unstable_episodes_by_origin.csv",
        parse_dates=["start_date", "end_date"],
        float_precision="round_trip",
    )
    for origin_id in _ready_schedule()["origin_id"].astype(str):
        rows = long.loc[long.origin_id.astype(str) == origin_id].copy()
        context = _read_split(origin_id, "test").reset_index()
        context = context.rename(columns={context.columns[0]: "test_date"})
        expected = helper.detect_unstable_episodes(
            rows, context=context, threshold=0.50
        )
        expected["start_date"] = pd.to_datetime(expected["start_date"])
        expected["end_date"] = pd.to_datetime(expected["end_date"])
        actual = saved.loc[saved.origin_id.astype(str) == origin_id].reset_index(
            drop=True
        )
        expected = expected.reset_index(drop=True)
        pd.testing.assert_frame_equal(
            actual.loc[:, expected.columns],
            expected,
            check_dtype=False,
            rtol=1e-12,
            atol=1e-12,
        )
        assert (
            actual["number_calendar_days"]
            .eq(actual["number_valid_supervised_dates"])
            .all()
        )


def test_18_overlapping_episode_comparisons_stay_on_shared_support() -> None:
    helper = _analysis_module()
    table = _csv(
        OUTPUT / "overlapping_episode_comparison.csv", float_precision="round_trip"
    )
    long = _csv(
        OUTPUT / "date_level_instability_by_origin.csv", float_precision="round_trip"
    )
    date = _date_column(long)
    long[date] = pd.to_datetime(long[date])
    ready_ids = _ready_schedule().sort_values("origin_order")["origin_id"].astype(str)
    expected_parts: list[pd.DataFrame] = []
    for left_id, right_id in itertools.combinations(ready_ids, 2):
        left = long.loc[long.origin_id.astype(str).eq(left_id)]
        right = long.loc[long.origin_id.astype(str).eq(right_id)]
        if set(left[date]) & set(right[date]):
            expected_parts.append(
                helper.compare_overlapping_episodes(
                    left,
                    right,
                    left_origin_id=left_id,
                    right_origin_id=right_id,
                )
            )
    assert expected_parts
    expected = pd.concat(expected_parts, ignore_index=True)
    pd.testing.assert_frame_equal(
        table.reset_index(drop=True),
        expected.reset_index(drop=True),
        check_dtype=False,
        rtol=1e-12,
        atol=1e-12,
    )
    allowed = {
        "preserved",
        "shortened",
        "extended",
        "removed",
        "newly_identified",
        "newly identified",
        "NO_COMMON_DATES",
        "NO_UNSTABLE_EPISODES_ON_COMMON_DATES",
    }
    for _, row in table.iterrows():
        left = str(row[_column(table, "origin_id_left", "origin_id_a")])
        right = str(row[_column(table, "origin_id_right", "origin_id_b")])
        left_dates = set(long.loc[long.origin_id.astype(str).eq(left), date])
        right_dates = set(long.loc[long.origin_id.astype(str).eq(right), date])
        common = left_dates & right_dates
        assert int(
            row[_column(table, "common_test_date_count", "common_date_count")]
        ) == len(common)
        assert str(row["classification"]) in allowed
        if pd.notna(row.get("start_date")):
            interval = set(pd.date_range(row["start_date"], row["end_date"], freq="D"))
            assert interval.issubset(common)


def test_19_origin_trends_reproduce_and_monotonicity_requires_every_adjacent_change() -> (
    None
):
    table = _csv(OUTPUT / "origin_trend_analysis.csv", float_precision="round_trip")
    document = _json(OUTPUT / "origin_trend_analysis.json")
    json_analyses = pd.DataFrame(_records(document, "analyses", "rows"))
    pd.testing.assert_frame_equal(
        table.reset_index(drop=True),
        json_analyses.loc[:, table.columns].reset_index(drop=True),
        check_dtype=False,
        rtol=1e-12,
        atol=1e-12,
    )
    summary = _csv(OUTPUT / "origin_level_summary.csv", float_precision="round_trip")
    if "origin_order" in summary:
        joined = summary.sort_values("origin_order").copy()
    else:
        joined = (
            _ready_schedule()[["origin_id", "origin_order"]]
            .merge(summary, on="origin_id", validate="one_to_one")
            .sort_values("origin_order")
        )
    expected_metric_order = [
        "mean_u",
        "proportion_u_above_0_50",
        "empirical_function_count",
        "formal_eligible_tree_count",
        "functional_deduplication_rate",
        "function_vote_balanced_accuracy",
        "training_sample_count",
        "retained_binary_feature_count",
    ]
    assert len(table) == 8
    normalized = table.metric.replace(
        {"mean_U": "mean_u", "proportion_U_gt_0_50": "proportion_u_above_0_50"}
    )
    assert normalized.tolist() == expected_metric_order
    order = joined["origin_order"].to_numpy(dtype=float)
    slope_rng = np.random.default_rng(42)
    for _, row in table.iterrows():
        metric = {
            "mean_U": "mean_u",
            "proportion_U_gt_0_50": "proportion_u_above_0_50",
        }.get(str(row.metric), str(row.metric))
        values = joined[_column(joined, metric)].to_numpy(dtype=float)
        observed_minimum = float(
            row[_column(table, "minimum_value", "observed_minimum", "minimum")]
        )
        observed_maximum = float(
            row[_column(table, "maximum_value", "observed_maximum", "maximum")]
        )
        observed_range = float(
            row[_column(table, "value_range", "observed_range", "range")]
        )
        assert observed_minimum == pytest.approx(float(np.min(values)), abs=1e-12)
        assert observed_maximum == pytest.approx(float(np.max(values)), abs=1e-12)
        assert observed_range == pytest.approx(float(np.ptp(values)), abs=1e-12)
        ratio_column = _column(
            table,
            "maximum_to_minimum_ratio",
            "max_to_min_ratio",
        )
        if float(np.min(values)) > 0.0:
            assert float(row[ratio_column]) == pytest.approx(
                float(np.max(values) / np.min(values)), abs=1e-12
            )
        else:
            assert pd.isna(row[ratio_column])
        spearman = (
            np.nan
            if np.ptp(values) == 0.0
            else pd.Series(order).corr(pd.Series(values), method="spearman")
        )
        observed = float(
            row[
                _column(
                    table,
                    "spearman_with_origin_order",
                    "spearman_correlation_with_origin_order",
                )
            ]
        )
        assert (
            pd.isna(observed)
            if pd.isna(spearman)
            else observed == pytest.approx(spearman, abs=1e-12)
        )
        assert float(
            row[_column(table, "linear_slope", "descriptive_linear_slope_per_origin")]
        ) == pytest.approx(float(np.polyfit(order, values, 1)[0]), abs=1e-12)
        assert int(row["bootstrap_replicates"]) == 2_000
        assert int(row["bootstrap_seed"]) == 42
        bootstrapped_slopes: list[float] = []
        for _ in range(2_000):
            positions = slope_rng.integers(0, len(order), size=len(order))
            sampled_order = order[positions]
            if np.unique(sampled_order).size >= 2:
                bootstrapped_slopes.append(
                    float(np.polyfit(sampled_order, values[positions], 1)[0])
                )
        expected_lower, expected_upper = np.quantile(
            bootstrapped_slopes, (0.025, 0.975)
        )
        assert float(row["slope_bootstrap_ci_95_lower"]) == pytest.approx(
            float(expected_lower), abs=1e-12
        )
        assert float(row["slope_bootstrap_ci_95_upper"]) == pytest.approx(
            float(expected_upper), abs=1e-12
        )
        differences = np.diff(values)
        assert json.loads(str(row["adjacent_changes_json"])) == pytest.approx(
            differences.tolist(), abs=1e-12
        )
        monotonic = bool(np.all(differences > 0) or np.all(differences < 0))
        assert (
            bool(
                row[
                    _column(
                        table,
                        "every_adjacent_change_same_direction",
                        "monotonic_all_adjacent_same_direction",
                        "monotonic",
                    )
                ]
            )
            is monotonic
        )
        expected_status = (
            "strictly_increasing_every_adjacent_change"
            if len(differences) and np.all(differences > 0)
            else (
                "strictly_decreasing_every_adjacent_change"
                if len(differences) and np.all(differences < 0)
                else (
                    "constant"
                    if len(differences) and np.all(differences == 0)
                    else "not_monotonic"
                )
            )
        )
        assert str(row["monotonicity_status"]) == expected_status

    intervals = _csv(
        OUTPUT / "origin_bootstrap_intervals.csv", float_precision="round_trip"
    )
    interval_metric_column = _column(intervals, "metric")
    overlap_document = _first(
        document, "bootstrap_interval_overlap", "bootstrap_uncertainty"
    )
    overlap_metrics = _first(overlap_document, "metrics", "metric_summaries")
    assert isinstance(overlap_metrics, Mapping)
    overlap_names = {
        "mean_u",
        "proportion_u_above_0_50",
        "function_vote_balanced_accuracy",
    }
    assert overlap_names.issubset(overlap_metrics)
    for metric in overlap_names:
        metric_rows = intervals.loc[
            intervals[interval_metric_column].astype(str).eq(metric)
        ]
        assert len(metric_rows) == len(joined)
        assert set(metric_rows["origin_id"].astype(str)) == set(
            joined["origin_id"].astype(str)
        )
        expected_overlap = _bootstrap_interval_overlap(metric_rows)
        _assert_nested_contains(overlap_metrics[metric], expected_overlap)
    serialized = json.dumps(document).lower()
    assert "causal" in serialized and ("not" in serialized or "false" in serialized)


def test_20_saved_convergence_decisions_use_symmetric_trigger_and_seven_metrics() -> (
    None
):
    trigger = _json(OUTPUT / "convergence/trigger_decisions.json")
    assert "PRELIMINARY" not in str(trigger["status"]).upper()
    criteria = _first(
        trigger,
        "strong_convergence_criteria",
        "accepted_seven_metric_rule",
        "seven_metric_rule",
    )
    assert {key: criteria[key] for key in SEVEN_METRIC_RULE} == SEVEN_METRIC_RULE
    records = _records(trigger, "origins", "trigger_decisions", "decisions")
    helper = _logic_module()
    summary_frame = _csv(OUTPUT / "origin_level_summary.csv")
    if "origin_order" not in summary_frame:
        summary_frame = _ready_schedule()[["origin_id", "origin_order"]].merge(
            summary_frame, on="origin_id", validate="one_to_one"
        )
    expected_sensitivity = helper.classification_sensitivity_to_subset_origins(
        summary_frame
    )
    saved_sensitivity = _json(OUTPUT / "convergence/classification_sensitivity.json")
    assert saved_sensitivity["rule"] == expected_sensitivity["rule"]
    assert (
        saved_sensitivity["preliminary_flag_names"]
        == expected_sensitivity["preliminary_flag_names"]
    )
    assert (
        saved_sensitivity["limit_flags_by_origin"]
        == expected_sensitivity["limit_flags_by_origin"]
    )
    assert (
        saved_sensitivity["full_origin_set"] == expected_sensitivity["full_origin_set"]
    )
    summary = summary_frame.set_index("origin_id")
    ordered = (
        _ready_schedule().sort_values("origin_order")["origin_id"].astype(str).tolist()
    )
    assert [str(record["origin_id"]) for record in records] == ordered
    triggered: set[str] = set()
    records_by_origin: dict[str, Mapping[str, Any]] = {}
    for record in records:
        origin_id = str(record["origin_id"])
        records_by_origin[origin_id] = record
        position = ordered.index(origin_id)
        adjacent_ids = (
            ordered[max(0, position - 1) : position]
            + ordered[position + 1 : position + 2]
        )
        row = summary.loc[origin_id]
        current = {
            "formal_eligible_tree_count": int(row.formal_eligible_tree_count),
            "empirical_function_count": int(row.empirical_function_count),
            "mean_u": float(row[_column(summary, "mean_u", "mean_U")]),
        }
        adjacent = [
            {
                "empirical_function_count": int(
                    summary.loc[item, "empirical_function_count"]
                ),
                "mean_u": float(
                    summary.loc[item, _column(summary, "mean_u", "mean_U")]
                ),
            }
            for item in adjacent_ids
        ]
        material = bool(expected_sensitivity["limit_flags_by_origin"][origin_id])
        assert (
            bool(
                record.get(
                    "extracted_limit_may_materially_affect_interpretation", False
                )
            )
            is material
        )
        expected = _run_convergence(
            helper,
            current,
            adjacent,
            limit_may_materially_affect_interpretation=material,
        )
        assert list(record["adjacent_origin_ids"]) == adjacent_ids
        _assert_nested_contains(record, dict(expected))
        assert bool(_first(record, "triggered", "convergence_triggered")) is _triggered(
            expected
        )
        if _triggered(expected):
            triggered.add(origin_id)
            assert bool(record["convergence_audit_executed"])
        else:
            assert not bool(record["convergence_audit_executed"])
    assert set(map(str, trigger["triggered_origin_ids"])) == triggered
    aggregate_execution = _first(
        trigger,
        "triggered_audits_executed",
        "triggered_audits_executed_by_this_stage",
    )
    assert bool(aggregate_execution) is bool(
        triggered
        and all(
            bool(records_by_origin[value]["convergence_audit_executed"])
            for value in triggered
        )
    )
    convergence_root = _require_directory(OUTPUT / "convergence")
    completed = {path.name for path in convergence_root.iterdir() if path.is_dir()}
    assert completed == triggered
    for origin_id in triggered:
        record = records_by_origin[origin_id]
        assert bool(record["convergence_audit_executed"])
        relative_summary = str(
            _first(
                record,
                "convergence_audit_summary_path",
                "audit_summary_path",
            )
        )
        assert relative_summary.startswith(
            f"outputs/paper2_temporal/rolling_origin_pal12/convergence/{origin_id}/"
        )
        audit = _json(ROOT / relative_summary)
        assert str(audit["origin_id"]) == origin_id
        assert str(_first(audit, "status", "execution_status")).upper() in {
            "COMPLETE",
            "PASSED",
            "VERIFIED",
        }
        extractions = _records(
            audit,
            "extractions",
            "extraction_levels",
            "deterministic_distributed_extractions",
        )
        assert len(extractions) == 4
        by_size = {
            int(_first(item, "extraction_size", "extraction_level")): item
            for item in extractions
        }
        assert len(by_size) == len(extractions)
        assert set(by_size) == {2_500, 5_000, 7_500, 10_000}
        total = int(summary.loc[origin_id, "formal_eligible_tree_count"])
        assert total > 10_000
        date_levels: dict[int, pd.DataFrame] = {}
        for size, item in by_size.items():
            indices = _declared_indices(item)
            expected_indices = np.asarray(
                _distributed_indices(total, size), dtype=np.int64
            )
            assert np.array_equal(indices, expected_indices)
            assert int(_first(item, "index_count", "extracted_index_count")) == size
            assert str(
                _first(item, "indices_sha256", "extraction_index_sha256")
            ) == _sha256_array(indices, np.int64)
            date_relative = str(
                _first(
                    item,
                    "date_level_instability_path",
                    "date_level_path",
                )
            )
            date_path = _pal_artifact_path(
                date_relative,
                required_prefix=(
                    "outputs/paper2_temporal/rolling_origin_pal12/"
                    f"convergence/{origin_id}"
                ),
            )
            assert str(
                _first(
                    item,
                    "date_level_instability_sha256",
                    "date_level_sha256",
                )
            ) == _sha256_file(date_path)
            date_frame = pd.read_csv(date_path, float_precision="round_trip")
            assert set(date_frame["origin_id"].astype(str)) == {origin_id}
            assert set(
                date_frame[
                    _column(date_frame, "extraction_size", "extraction_level")
                ].astype(int)
            ) == {size}
            test_frame = _read_split(origin_id, "test")
            date_column = _date_column(date_frame)
            date_frame[date_column] = pd.to_datetime(
                date_frame[date_column], errors="raise"
            )
            assert date_frame[date_column].is_unique
            assert date_frame[date_column].tolist() == test_frame.index.tolist()
            raw_truth = pd.to_numeric(
                date_frame[_column(date_frame, "true_class", "target")],
                errors="raise",
            ).to_numpy(dtype=float)
            assert np.isfinite(raw_truth).all() and np.isin(
                raw_truth, (0.0, 1.0)
            ).all()
            assert np.array_equal(
                raw_truth.astype(np.uint8),
                test_frame["target"].to_numpy(dtype=np.uint8),
            )
            prediction_relative = str(
                _first(
                    item,
                    "function_test_predictions_path",
                    "function_prediction_matrix_path",
                )
            )
            prediction_path = _pal_artifact_path(
                prediction_relative,
                required_prefix=(
                    "outputs/paper2_temporal/rolling_origin_pal12/"
                    f"convergence/{origin_id}"
                ),
            )
            assert str(
                _first(
                    item,
                    "function_test_predictions_file_sha256",
                    "function_prediction_matrix_file_sha256",
                )
            ) == _sha256_file(prediction_path)
            if prediction_path.suffix == ".npz":
                with np.load(prediction_path, allow_pickle=False) as archive:
                    assert "function_test_predictions" in archive.files
                    raw_predictions = np.asarray(archive["function_test_predictions"])
            else:
                raw_predictions = np.asarray(
                    np.load(prediction_path, allow_pickle=False)
                )
            assert raw_predictions.ndim == 2
            assert raw_predictions.shape[1] == len(test_frame)
            assert np.isfinite(raw_predictions.astype(float)).all()
            assert np.isin(raw_predictions, (0, 1, False, True)).all()
            function_predictions = raw_predictions.astype(np.uint8)
            assert int(
                _first(item, "empirical_function_count", "function_count")
            ) == function_predictions.shape[0]
            assert str(
                _first(
                    item,
                    "function_test_prediction_array_sha256",
                    "function_prediction_array_sha256",
                )
            ) == _sha256_array(function_predictions, np.uint8)
            positive = function_predictions.mean(axis=0)
            expected_u = 4.0 * positive * (1.0 - positive)
            expected_majority = (positive >= 0.5).astype(np.uint8)
            assert np.allclose(
                date_frame["positive_vote_fraction"].to_numpy(dtype=float),
                positive,
                rtol=0.0,
                atol=1e-12,
            )
            assert np.allclose(
                date_frame[_u_column(date_frame)].to_numpy(dtype=float),
                expected_u,
                rtol=0.0,
                atol=1e-12,
            )
            raw_saved_majority = pd.to_numeric(
                date_frame[
                    _column(
                        date_frame,
                        "majority_prediction",
                        "function_vote_prediction",
                    )
                ],
                errors="raise",
            ).to_numpy(dtype=float)
            assert np.isfinite(raw_saved_majority).all()
            assert np.isin(raw_saved_majority, (0.0, 1.0)).all()
            assert np.array_equal(
                raw_saved_majority.astype(np.uint8), expected_majority
            )
            date_levels[size] = date_frame
        comparison = _first(
            audit,
            "comparison_7500_vs_10000",
            "seven_metric_convergence_comparison",
        )
        assert isinstance(comparison, Mapping)
        assert (
            int(_first(comparison, "smaller_extraction_size", "left_extraction_size"))
            == 7_500
        )
        assert (
            int(_first(comparison, "larger_extraction_size", "right_extraction_size"))
            == 10_000
        )
        metrics = _first(comparison, "metrics", "observed_metrics")
        assert isinstance(metrics, Mapping)
        independently_recomputed_metrics = _seven_metrics_from_date_levels(
            date_levels[7_500], date_levels[10_000]
        )
        assert set(independently_recomputed_metrics).issubset(metrics)
        for name, value in independently_recomputed_metrics.items():
            assert float(metrics[name]) == pytest.approx(value, abs=1e-12)
        independently_evaluated = helper.evaluate_seven_metric_convergence(metrics)
        _assert_nested_contains(
            _first(comparison, "evaluation", "seven_metric_result"),
            independently_evaluated,
        )
        assert bool(_first(comparison, "adequately_converged", "passed")) is bool(
            independently_evaluated["passed"]
        )
        assert (
            str(_first(comparison, "rule", "convergence_rule"))
            == "accepted_seven_metric_rule"
        )


def test_21_saved_focused_audit_decisions_use_complete_or_adequately_converged_semantics() -> (
    None
):
    document = _json(OUTPUT / "focused_audit/trigger_decisions.json")
    assert "PRELIMINARY" not in str(document["status"]).upper()
    records = _records(document, "adjacent_pairs", "trigger_decisions", "pairs")
    observed_order = [
        (
            str(_first(item, "earlier_origin_id", "origin_id_earlier")),
            str(_first(item, "later_origin_id", "origin_id_later")),
        )
        for item in records
    ]
    assert observed_order == _adjacent_ready_pairs()
    assert len(observed_order) == len(set(observed_order))
    helper = _logic_module()
    summary = _csv(OUTPUT / "origin_level_summary.csv").set_index("origin_id")
    schedule = _ready_schedule().set_index("origin_id")
    triggered_pairs: set[tuple[str, str]] = set()
    pending_pairs: set[tuple[str, str]] = set()
    records_by_pair: dict[tuple[str, str], Mapping[str, Any]] = {}
    for item in records:
        earlier = str(_first(item, "earlier_origin_id", "origin_id_earlier"))
        later = str(_first(item, "later_origin_id", "origin_id_later"))
        records_by_pair[(earlier, later)] = item

        def trigger_row(origin_id: str) -> dict[str, Any]:
            row = summary.loc[origin_id]
            adequate_value = row.get("adequately_converged")
            return {
                "training_sample_count": int(
                    schedule.loc[origin_id, "training_samples"]
                ),
                "mean_u": float(row[_column(summary, "mean_u", "mean_U")]),
                "empirical_function_count": int(row.empirical_function_count),
                "formal_eligible_tree_count": int(row.formal_eligible_tree_count),
                "run_status": str(row.get("run_status", "COMPLETE")),
                "complete_or_subset": str(row.complete_or_subset),
                "correctness_status": str(row.get("correctness_status", "passed")),
                "adequately_converged": (
                    bool(adequate_value) if pd.notna(adequate_value) else False
                ),
                "seven_metric_convergence_passed": (
                    bool(row["seven_metric_convergence_passed"])
                    if pd.notna(row.get("seven_metric_convergence_passed"))
                    else None
                ),
                "convergence_rule": (
                    str(row["convergence_rule"])
                    if pd.notna(row.get("convergence_rule"))
                    else None
                ),
            }

        expected = _run_focused(helper, trigger_row(earlier), trigger_row(later))
        _assert_nested_contains(item, dict(expected))
        assert bool(_first(item, "triggered", "focused_audit_triggered")) is _triggered(
            expected
        )
        adequacy = _first(
            item,
            "both_runs_complete_or_adequately_converged",
            "both_origins_complete_or_adequately_converged",
        )
        expected_adequacy = _first(
            expected,
            "both_runs_complete_or_adequately_converged",
            "both_origins_complete_or_adequately_converged",
        )
        assert bool(adequacy) is bool(expected_adequacy)
        if _triggered(expected):
            triggered_pairs.add((earlier, later))
            assert bool(item["focused_audit_executed"])
        else:
            assert not bool(item["focused_audit_executed"])
        if bool(expected["pending_adequate_convergence"]):
            pending_pairs.add((earlier, later))

    saved_triggered_pairs = [
        tuple(map(str, pair)) for pair in document["triggered_pairs"]
    ]
    assert len(saved_triggered_pairs) == len(set(saved_triggered_pairs))
    assert saved_triggered_pairs == [
        pair for pair in observed_order if pair in triggered_pairs
    ]
    saved_pending_pairs = [
        tuple(map(str, pair)) for pair in document["pending_convergence_pairs"]
    ]
    assert len(saved_pending_pairs) == len(set(saved_pending_pairs))
    assert saved_pending_pairs == [pair for pair in observed_order if pair in pending_pairs]
    aggregate_execution = _first(
        document,
        "triggered_audits_executed",
        "triggered_audits_executed_by_this_stage",
    )
    assert bool(aggregate_execution) is bool(
        triggered_pairs
        and all(
            bool(records_by_pair[pair]["focused_audit_executed"])
            for pair in triggered_pairs
        )
    )

    praxis = _csv(OUTPUT / "praxis_summary_by_origin.csv").set_index("origin_id")
    threshold_document = _json(OUTPUT / "threshold_evolution_summary.json")
    threshold_by_pair = {
        (str(item["earlier_origin_id"]), str(item["later_origin_id"])): item
        for item in _records(threshold_document, "pairs", "adjacent_pairs")
    }
    overlap_document = _json(OUTPUT / "overlapping_origin_comparison.json")
    overlap_records = _records(
        overlap_document,
        "matched_comparisons",
        "insufficient_overlap_pairs",
        "comparisons",
    )
    overlap_by_pair: dict[tuple[str, str], Mapping[str, Any]] = {}
    for key in ("matched_comparisons", "insufficient_overlap_pairs"):
        for item in overlap_document.get(key, []):
            overlap_by_pair[
                (
                    str(_first(item, "origin_id_left", "origin_id_a")),
                    str(_first(item, "origin_id_right", "origin_id_b")),
                )
            ] = item
    if not overlap_by_pair:
        for item in overlap_records:
            overlap_by_pair[
                (
                    str(_first(item, "origin_id_left", "origin_id_a")),
                    str(_first(item, "origin_id_right", "origin_id_b")),
                )
            ] = item
    declared_paths: set[str] = set()
    for pair in triggered_pairs:
        earlier, later = pair
        record = records_by_pair[pair]
        assert bool(record["focused_audit_executed"])
        relative = str(
            _first(record, "focused_audit_summary_path", "audit_summary_path")
        )
        assert relative.startswith(
            "outputs/paper2_temporal/rolling_origin_pal12/focused_audit/"
        )
        assert relative not in declared_paths
        declared_paths.add(relative)
        audit = _json(ROOT / relative)
        assert str(audit["earlier_origin_id"]) == earlier
        assert str(audit["later_origin_id"]) == later
        assert str(_first(audit, "status", "execution_status")).upper() in {
            "COMPLETE",
            "PASSED",
            "VERIFIED",
        }

        earlier_train = _read_split(earlier, "train")
        later_train = _read_split(later, "train")
        assert earlier_train.index.difference(later_train.index).empty
        added_dates = later_train.index.difference(earlier_train.index).sort_values()
        added = _first(audit, "added_training_observations")
        assert int(added["count"]) == len(added_dates)
        assert str(added["date_sha256"]) == _date_hash(added_dates)
        added_path = _pal_artifact_path(
            _first(added, "artifact_path", "observations_path"),
            required_prefix=Path(relative).parent.as_posix(),
        )
        assert str(_first(added, "sha256", "artifact_sha256")) == _sha256_file(
            added_path
        )
        saved_added = pd.read_csv(added_path, float_precision="round_trip")
        added_date_column = _column(saved_added, "date", "timestamp", "supervised_date")
        saved_added[added_date_column] = pd.to_datetime(
            saved_added[added_date_column], errors="raise"
        )
        saved_added = saved_added.set_index(added_date_column)
        saved_added.index.name = later_train.index.name
        expected_added = later_train.loc[added_dates]
        pd.testing.assert_frame_equal(
            saved_added.loc[:, expected_added.columns],
            expected_added,
            check_dtype=False,
            rtol=1e-12,
            atol=1e-12,
        )
        assert list(saved_added.columns) == list(expected_added.columns)

        expected_threshold = threshold_by_pair[pair]
        saved_threshold = _first(audit, "threshold_changes")
        _assert_nested_contains(saved_threshold, expected_threshold)
        saved_flips = _first(audit, "binary_flips")
        for key in (
            "binary_flip_cell_count",
            "binary_flip_cell_proportion",
            "common_training_rows_with_any_binary_flip_count",
            "common_training_rows_with_any_binary_flip_proportion",
            "top_features_by_binary_flip_count",
        ):
            _assert_nested_contains(saved_flips[key], expected_threshold[key])

        bounds = _first(audit, "formal_bounds", "formal_bound_levels")
        for origin_id in pair:
            saved = bounds[origin_id]
            expected = praxis.loc[origin_id]
            for name in (
                "minimum_represented_objective",
                "raw_tolerance_threshold",
                "formal_eligible_bound",
                "praxis_internal_bound",
            ):
                assert float(saved[name]) == pytest.approx(
                    float(expected[name]), abs=1e-12
                )
            for name in (
                "internal_represented_tree_count",
                "formal_eligible_tree_count",
                "extracted_tree_count",
            ):
                assert int(saved[name]) == int(expected[name])

        sensitivity = _first(audit, "extraction_sensitivity")
        assert isinstance(sensitivity, Mapping)
        assert str(_first(sensitivity, "status", "evaluation_status")).strip()
        assert bool(_first(sensitivity, "examined", "evaluation_performed"))
        evidence = _first(
            sensitivity,
            "evidence_paths",
            "convergence_evidence_paths",
            "comparison_artifacts",
        )
        assert isinstance(evidence, list)
        for value in evidence:
            assert isinstance(value, Mapping)
            path = _pal_artifact_path(
                value["path"], required_prefix=Path(relative).parent.as_posix()
            )
            assert int(value["bytes"]) == path.stat().st_size
            assert str(value["sha256"]) == _sha256_file(path)

        expected_overlap = overlap_by_pair[pair]
        transitions = _first(audit, "matched_date_transitions")
        assert int(transitions["common_test_date_count"]) == int(
            expected_overlap["common_test_date_count"]
        )
        for key in ("stability_category_transitions", "correctness_transitions"):
            _assert_nested_contains(transitions[key], expected_overlap[key])
    assert len(declared_paths) == len(triggered_pairs)


def test_22_cross_station_comparison_is_summary_level_only_and_reproduces_both_stations() -> (
    None
):
    comparison = _csv(OUTPUT / "station_comparison.csv", float_precision="round_trip")
    assert set(comparison.columns) == {
        "station_id",
        "candidate_origin_count",
        "ready_origin_count",
        "mean_u_range",
        "unstable_proportion_range",
        "empirical_function_count_ratio",
        "formal_eligible_tree_count_ratio",
        "median_matched_u_spearman",
        "median_majority_prediction_agreement",
        "adjacent_threshold_change_rate",
        "mean_u_all_origin_interval_intersection_nonempty",
        "mean_u_all_origin_interval_intersection_lower",
        "mean_u_all_origin_interval_intersection_upper",
        "mean_u_bootstrap_origin_count",
        "mean_u_pairwise_disjoint_interval_count",
        "mean_u_pairwise_disjoint_origin_pairs_json",
        "unstable_proportion_all_origin_interval_intersection_nonempty",
        "unstable_proportion_all_origin_interval_intersection_lower",
        "unstable_proportion_all_origin_interval_intersection_upper",
        "unstable_proportion_bootstrap_origin_count",
        "unstable_proportion_pairwise_disjoint_interval_count",
        "unstable_proportion_pairwise_disjoint_origin_pairs_json",
        "convergence_trigger_count",
        "focused_audit_trigger_count",
    }
    station_column = _column(comparison, "station_id", "station")
    assert set(comparison[station_column].astype(str).str.upper()) == {"MHD", "PAL"}
    assert len(comparison) == 2
    forbidden_columns = {
        column
        for column in comparison
        if str(column).lower()
        in {"date", "test_date", "calendar_date", "timestamp", "origin_date"}
        or str(column)
        .lower()
        .endswith(("_start_date", "_end_date", "_date_hash", "_date_sha256"))
    }
    assert forbidden_columns == set()
    assert (
        not comparison.astype(str)
        .stack()
        .str.contains(r"\d{4}-\d{2}-\d{2}", regex=True)
        .any()
    )

    replication = _json(OUTPUT / "replication_summary.json")
    input_value = _first(
        replication, "cross_station_input_artifacts", "station_comparison_inputs"
    )
    assert isinstance(input_value, list)
    assert all(isinstance(value, Mapping) for value in input_value)
    expected_input_paths = {
        "outputs/paper2_temporal/rolling_origin_mhd24/pilot_summary.json",
        "outputs/paper2_temporal/rolling_origin_pal12/origin_schedule.json",
        "outputs/paper2_temporal/rolling_origin_pal12/origin_level_summary.csv",
        "outputs/paper2_temporal/rolling_origin_pal12/origin_bootstrap_intervals.csv",
        "outputs/paper2_temporal/rolling_origin_pal12/overlapping_origin_comparison.csv",
        "outputs/paper2_temporal/rolling_origin_pal12/threshold_evolution_summary.json",
        "outputs/paper2_temporal/rolling_origin_pal12/convergence/trigger_decisions.json",
        "outputs/paper2_temporal/rolling_origin_pal12/focused_audit/trigger_decisions.json",
    }
    input_paths = [str(value["path"]) for value in input_value]
    assert len(input_paths) == len(set(input_paths))
    assert set(input_paths) == expected_input_paths
    for item in input_value:
        path = _require(ROOT / str(item["path"]))
        assert int(item["bytes"]) == path.stat().st_size
        assert str(item["sha256"]) == _sha256_file(path)
    individual_date_flags = _deep_values(
        replication,
        {
            "cross_station_individual_dates_compared",
            "individual_station_dates_compared",
            "cross_station_pointwise_date_comparison_performed",
            "pointwise_cross_station_comparison_performed",
        },
    )
    nonmatching_date_flags = _deep_values(
        replication,
        {
            "nonmatching_station_dates_compared",
            "nonmatching_cross_station_dates_compared",
        },
    )
    assert individual_date_flags and not any(
        bool(value) for value in individual_date_flags
    )
    assert nonmatching_date_flags and not any(
        bool(value) for value in nonmatching_date_flags
    )

    mhd = _json(MHD_SUMMARY)
    pal_summary = _csv(
        OUTPUT / "origin_level_summary.csv", float_precision="round_trip"
    )
    pal_schedule = _json(OUTPUT / "origin_schedule.json")
    overlap = _csv(OUTPUT / "overlapping_origin_comparison.csv")
    primary = overlap.loc[
        _as_bool(
            overlap[
                _column(
                    overlap,
                    "included_in_primary_matched_comparison",
                    "sufficient_overlap",
                )
            ]
        )
    ]
    threshold = _json(OUTPUT / "threshold_evolution_summary.json")

    def observed(station: str) -> pd.Series:
        return comparison.loc[
            comparison[station_column].astype(str).str.upper().eq(station)
        ].iloc[0]

    mhd_row = observed("MHD")
    mhd_origins = mhd["origin_level_results"]
    pal_row = observed("PAL")
    expected = {
        "MHD": {
            "candidate_origin_count": mhd["schedule_and_readiness"][
                "candidate_origin_count"
            ],
            "ready_origin_count": mhd["schedule_and_readiness"]["ready_origin_count"],
            "mean_u_range": max(item["mean_u"] for item in mhd_origins)
            - min(item["mean_u"] for item in mhd_origins),
            "unstable_proportion_range": max(
                item["proportion_u_above_0_50"] for item in mhd_origins
            )
            - min(item["proportion_u_above_0_50"] for item in mhd_origins),
            "empirical_function_count_ratio": max(
                item["empirical_function_count"] for item in mhd_origins
            )
            / min(item["empirical_function_count"] for item in mhd_origins),
            "formal_eligible_tree_count_ratio": max(
                item["formal_eligible_tree_count"] for item in mhd_origins
            )
            / min(item["formal_eligible_tree_count"] for item in mhd_origins),
        },
        "PAL": {
            "candidate_origin_count": int(
                _first(pal_schedule, "candidate_count", "candidate_origin_count")
            ),
            "ready_origin_count": int(
                _first(pal_schedule, "ready_count", "ready_origin_count")
            ),
            "mean_u_range": pal_summary[_column(pal_summary, "mean_u", "mean_U")].max()
            - pal_summary[_column(pal_summary, "mean_u", "mean_U")].min(),
            "unstable_proportion_range": pal_summary[
                _column(pal_summary, "proportion_u_above_0_50", "proportion_U_gt_0_50")
            ].max()
            - pal_summary[
                _column(pal_summary, "proportion_u_above_0_50", "proportion_U_gt_0_50")
            ].min(),
            "empirical_function_count_ratio": pal_summary.empirical_function_count.max()
            / pal_summary.empirical_function_count.min(),
            "formal_eligible_tree_count_ratio": pal_summary.formal_eligible_tree_count.max()
            / pal_summary.formal_eligible_tree_count.min(),
        },
    }
    for station, row in (("MHD", mhd_row), ("PAL", pal_row)):
        for metric, value in expected[station].items():
            assert float(
                row[
                    _column(
                        comparison,
                        metric,
                        metric.replace("_count_ratio", "_maximum_to_minimum_ratio"),
                    )
                ]
            ) == pytest.approx(float(value), abs=1e-12)
    assert float(
        mhd_row[
            _column(
                comparison,
                "median_matched_u_spearman",
                "median_matched_date_spearman",
            )
        ]
    ) == pytest.approx(
        float(mhd["overlap_analysis"]["median_primary_matched_u_spearman"]),
        abs=1e-12,
    )
    assert float(
        mhd_row[_column(comparison, "median_majority_prediction_agreement")]
    ) == pytest.approx(
        float(mhd["overlap_analysis"]["median_primary_matched_majority_agreement"]),
        abs=1e-12,
    )
    assert float(
        mhd_row[
            _column(
                comparison,
                "adjacent_threshold_change_rate",
                "pooled_changed_definition_proportion",
            )
        ]
    ) == pytest.approx(
        float(mhd["threshold_evolution"]["pooled_changed_definition_proportion"]),
        abs=1e-12,
    )
    assert float(
        pal_row[
            _column(
                comparison, "median_matched_u_spearman", "median_matched_date_spearman"
            )
        ]
    ) == pytest.approx(float(primary.spearman_correlation_u.median()), abs=1e-12)
    assert float(
        pal_row[_column(comparison, "median_majority_prediction_agreement")]
    ) == pytest.approx(float(primary.majority_prediction_agreement.median()), abs=1e-12)
    pooled = float(
        _first(
            threshold,
            "pooled_changed_definition_proportion",
            "adjacent_threshold_change_rate",
        )
    )
    assert float(
        pal_row[
            _column(
                comparison,
                "adjacent_threshold_change_rate",
                "pooled_changed_definition_proportion",
            )
        ]
    ) == pytest.approx(pooled, abs=1e-12)
    pal_intervals = _csv(
        OUTPUT / "origin_bootstrap_intervals.csv", float_precision="round_trip"
    )
    pal_interval_metric = _column(pal_intervals, "metric")
    pal_overlap = {
        metric: _bootstrap_interval_overlap(
            pal_intervals.loc[pal_intervals[pal_interval_metric].astype(str).eq(metric)]
        )
        for metric in ("mean_u", "proportion_u_above_0_50")
    }
    mhd_overlap = {
        metric: _bootstrap_interval_overlap(pd.DataFrame(payload["intervals"]))
        for metric, payload in mhd["bootstrap_uncertainty"]["metrics"].items()
    }
    interval_expected = {"MHD": mhd_overlap, "PAL": pal_overlap}
    for station, row in (("MHD", mhd_row), ("PAL", pal_row)):
        for metric, prefix_aliases in (
            ("mean_u", ("mean_u",)),
            (
                "proportion_u_above_0_50",
                ("unstable_proportion", "proportion_u_above_0_50"),
            ),
        ):
            expected_metric = interval_expected[station][metric]
            nonempty_column = _column(
                comparison,
                *(
                    f"{prefix}_all_origin_interval_intersection_nonempty"
                    for prefix in prefix_aliases
                ),
            )
            disjoint_column = _column(
                comparison,
                *(
                    f"{prefix}_pairwise_disjoint_interval_count"
                    for prefix in prefix_aliases
                ),
            )
            observed_nonempty = bool(
                _as_bool(pd.Series([row[nonempty_column]])).iloc[0]
            )
            assert observed_nonempty is bool(
                expected_metric["all_origin_interval_intersection"]["nonempty"]
            )
            assert int(row[disjoint_column]) == int(
                expected_metric["pairwise_disjoint_interval_count"]
            )
            canonical_prefix = prefix_aliases[0]
            assert int(row[f"{canonical_prefix}_bootstrap_origin_count"]) == int(
                expected_metric["origin_count"]
            )
            expected_intersection = expected_metric[
                "all_origin_interval_intersection"
            ]
            assert float(
                row[f"{canonical_prefix}_all_origin_interval_intersection_lower"]
            ) == pytest.approx(float(expected_intersection["lower"]), abs=1e-12)
            assert float(
                row[f"{canonical_prefix}_all_origin_interval_intersection_upper"]
            ) == pytest.approx(float(expected_intersection["upper"]), abs=1e-12)
            assert json.loads(
                str(row[f"{canonical_prefix}_pairwise_disjoint_origin_pairs_json"])
            ) == expected_metric["pairwise_disjoint_origin_pairs"]
    convergence = _json(OUTPUT / "convergence/trigger_decisions.json")
    focused = _json(OUTPUT / "focused_audit/trigger_decisions.json")
    expected_trigger_counts = {
        "MHD": (
            len(mhd["trigger_decisions"]["convergence_triggered_origin_ids"]),
            len(mhd["trigger_decisions"]["focused_audit_triggered_pairs"]),
        ),
        "PAL": (
            len(_first(convergence, "triggered_origin_ids")),
            len(_first(focused, "triggered_pairs")),
        ),
    }
    for station, row in (("MHD", mhd_row), ("PAL", pal_row)):
        convergence_count, focused_count = expected_trigger_counts[station]
        assert (
            int(
                row[
                    _column(
                        comparison,
                        "convergence_trigger_count",
                        "convergence_triggered_origin_count",
                    )
                ]
            )
            == convergence_count
        )
        assert (
            int(
                row[
                    _column(
                        comparison,
                        "focused_audit_trigger_count",
                        "focused_audit_triggered_pair_count",
                    )
                ]
            )
            == focused_count
        )


def test_23_cross_station_replication_flags_and_both_decisions_use_all_evidence() -> (
    None
):
    summary = _json(OUTPUT / "replication_summary.json")
    config = yaml.safe_load(
        _require(CONFIG_DIR / "pal12_yearly.yaml").read_text(encoding="utf-8")
    )
    assert isinstance(config, Mapping)
    cutoffs = config["analysis"]["decision_rubric"]["material_descriptive_flags"]
    origin_summary = _csv(OUTPUT / "origin_level_summary.csv")
    mean_column = _column(origin_summary, "mean_u", "mean_U")
    unstable_column = _column(
        origin_summary, "proportion_u_above_0_50", "proportion_U_gt_0_50"
    )
    overlap = _csv(OUTPUT / "overlapping_origin_comparison.csv")
    primary = overlap.loc[
        _as_bool(
            overlap[
                _column(
                    overlap,
                    "included_in_primary_matched_comparison",
                    "sufficient_overlap",
                )
            ]
        )
    ]
    threshold_document = _json(OUTPUT / "threshold_evolution_summary.json")
    threshold_pairs = _records(threshold_document, "pairs", "adjacent_pairs")
    shared_thresholds = sum(
        int(item["shared_numeric_threshold_definition_count"])
        for item in threshold_pairs
    )
    assert shared_thresholds > 0
    pooled_threshold_change = (
        sum(int(item["changed_numeric_threshold_count"]) for item in threshold_pairs)
        / shared_thresholds
    )
    episodes = _csv(OUTPUT / "overlapping_episode_comparison.csv")
    left_column = _column(episodes, "origin_id_left", "origin_id_a")
    right_column = _column(episodes, "origin_id_right", "origin_id_b")
    adjacent_pairs = set(_adjacent_ready_pairs())
    adjacent_episode_rows = episodes.loc[
        pd.Series(
            [
                (str(left), str(right)) in adjacent_pairs
                for left, right in zip(
                    episodes[left_column], episodes[right_column], strict=True
                )
            ],
            index=episodes.index,
        )
        & ~episodes["classification"]
        .astype(str)
        .isin({"NO_COMMON_DATES", "NO_UNSTABLE_EPISODES_ON_COMMON_DATES"})
    ]
    assert not adjacent_episode_rows.empty
    episode_preservation = float(
        adjacent_episode_rows["classification"].astype(str).eq("preserved").mean()
    )
    values = {
        "mean_u_range": float(origin_summary[mean_column].max())
        - float(origin_summary[mean_column].min()),
        "unstable_proportion_range": float(origin_summary[unstable_column].max())
        - float(origin_summary[unstable_column].min()),
        "empirical_function_count_maximum_to_minimum_ratio": float(
            origin_summary["empirical_function_count"].max()
            / origin_summary["empirical_function_count"].min()
        ),
        "median_matched_u_spearman": float(
            primary[_column(primary, "spearman_correlation_u")].median()
        ),
        "median_matched_majority_agreement": float(
            primary[_column(primary, "majority_prediction_agreement")].median()
        ),
        "adjacent_threshold_changed_proportion": pooled_threshold_change,
        "adjacent_episode_preservation": episode_preservation,
    }
    flag_rules = {
        "mean_u_range": (
            "instability_u",
            ">",
            float(cutoffs["mean_u_range_strictly_greater_than"]),
        ),
        "unstable_proportion_range": (
            "instability_u",
            ">",
            float(cutoffs["unstable_proportion_range_strictly_greater_than"]),
        ),
        "empirical_function_count_maximum_to_minimum_ratio": (
            "functional_multiplicity",
            ">",
            float(
                cutoffs[
                    "empirical_function_count_maximum_to_minimum_ratio_strictly_greater_than"
                ]
            ),
        ),
        "median_matched_u_spearman": (
            "matched_u_agreement",
            "<",
            float(cutoffs["median_matched_u_spearman_strictly_less_than"]),
        ),
        "median_matched_majority_agreement": (
            "matched_majority_agreement",
            "<",
            float(cutoffs["median_matched_majority_agreement_strictly_less_than"]),
        ),
        "adjacent_threshold_changed_proportion": (
            "threshold_evolution",
            ">",
            float(
                cutoffs["adjacent_threshold_changed_proportion_strictly_greater_than"]
            ),
        ),
        "adjacent_episode_preservation": (
            "episode_persistence",
            "<",
            float(cutoffs["adjacent_episode_preservation_strictly_less_than"]),
        ),
    }
    expected_flags = {
        name: (values[name] > cutoff if operator == ">" else values[name] < cutoff)
        for name, (_, operator, cutoff) in flag_rules.items()
    }
    decision = summary.get("decision", summary.get("pal_decision"))
    assert isinstance(decision, Mapping)
    material_records = _records(decision, "material_flags", "descriptive_flags")
    assert len(material_records) == 7
    material_by_id = {
        str(_first(item, "flag_id", "id")): item for item in material_records
    }
    assert len(material_by_id) == len(material_records)
    assert set(material_by_id) == EXPECTED_MATERIAL_FLAGS
    for flag_id, record in material_by_id.items():
        dimension, operator, cutoff = flag_rules[flag_id]
        assert str(record["dimension"]) == dimension
        assert float(record["value"]) == pytest.approx(values[flag_id], abs=1e-12)
        assert float(record["cutoff"]) == pytest.approx(cutoff, abs=1e-12)
        assert str(_first(record, "operator_symbol", "operator")) in {
            operator,
            "strictly_greater_than" if operator == ">" else "strictly_less_than",
        }
        assert bool(record["evaluable"])
        assert (
            bool(_first(record, "material_flag", "replicated"))
            is expected_flags[flag_id]
        )

    trend = _csv(OUTPUT / "origin_trend_analysis.csv")
    trend_status = dict(
        zip(
            trend["metric"].astype(str),
            _as_bool(trend["every_adjacent_change_same_direction"]),
            strict=True,
        )
    )
    expected_findings = {
        "mean_u_changes_materially": expected_flags["mean_u_range"],
        "unstable_proportion_changes_materially": expected_flags[
            "unstable_proportion_range"
        ],
        "empirical_function_count_changes_materially": expected_flags[
            "empirical_function_count_maximum_to_minimum_ratio"
        ],
        "matched_instability_ranking_moderate_agreement": (
            expected_flags["median_matched_u_spearman"]
            and expected_flags["median_matched_majority_agreement"]
        ),
        "thresholds_materially_change": expected_flags[
            "adjacent_threshold_changed_proportion"
        ],
        "no_monotonic_temporal_trend_established": not any(
            trend_status[name]
            for name in (
                "mean_u",
                "proportion_u_above_0_50",
                "empirical_function_count",
            )
        ),
    }
    findings = _first(
        summary, "qualitative_replication_findings", "mhd_qualitative_findings"
    )
    if isinstance(findings, Mapping):
        finding_by_id = dict(findings)
    else:
        assert isinstance(findings, list)
        assert len(findings) == 6
        finding_by_id = {
            str(_first(item, "finding_id", "flag_id", "id")): item for item in findings
        }
    assert set(finding_by_id) == EXPECTED_QUALITATIVE_FINDINGS
    for finding_id, expected in expected_findings.items():
        record = finding_by_id[finding_id]
        observed = (
            _first(record, "replicated", "finding_reproduced", "material_flag")
            if isinstance(record, Mapping)
            else record
        )
        assert bool(observed) is bool(expected)

    helper = _logic_module()
    adequacy = [
        helper.origin_adequacy_details(row.to_dict())
        for _, row in origin_summary.iterrows()
    ]
    eligible_origin_count = sum(
        bool(item["adequately_converged"]) and not bool(item["failed"])
        for item in adequacy
    )
    correctness_failure = any(bool(item["failed"]) for item in adequacy)
    verification = _json(OUTPUT / "test_verification.json")
    routed_records = [
        _first(verification, "pal_rolling_origin_tests", "rolling_origin_pal_tests"),
        verification["compatible_accepted_tests"],
    ]
    required_test_failure = any(
        int(item.get("failed", item.get("failures", 0))) > 0
        or int(item.get("errors", 0)) > 0
        or int(item.get("skipped", 0)) > 0
        for item in routed_records
    )
    flagged_dimensions = {
        flag_rules[name][0] for name, flagged in expected_flags.items() if flagged
    }
    if correctness_failure or required_test_failure:
        expected_pal = "IMPLEMENTATION ISSUE FOUND"
    elif eligible_origin_count < 3:
        expected_pal = "PAL ROLLING ORIGIN NOT EVALUABLE"
    elif len(flagged_dimensions) >= 3 and "instability_u" in flagged_dimensions:
        expected_pal = "ROLLING ORIGIN TEMPORAL VARIATION REPLICATED AT PAL"
    elif len(flagged_dimensions) >= 2:
        expected_pal = "ROLLING ORIGIN TEMPORAL VARIATION PARTIALLY REPLICATED AT PAL"
    else:
        expected_pal = "ROLLING ORIGIN TEMPORAL VARIATION NOT REPLICATED AT PAL"
    observed_pal = str(
        _first(summary, "pal_replication_classification", "classification")
    )
    assert observed_pal in ALLOWED_PAL_DECISIONS and observed_pal == expected_pal
    assert (
        int(
            _first(
                decision,
                "primary_decision_eligible_origin_count",
                "completed_ready_origin_count",
            )
        )
        == eligible_origin_count
    )
    assert bool(decision["correctness_failure_detected"]) is correctness_failure
    assert bool(decision["required_test_failure_detected"]) is required_test_failure
    assert set(decision["corroborating_dimensions"]) == flagged_dimensions
    assert int(decision["corroborating_dimension_count"]) == len(flagged_dimensions)
    assert len(decision["corroborating_dimensions"]) == len(
        set(decision["corroborating_dimensions"])
    )

    mhd = _json(MHD_SUMMARY)
    assert mhd["classification"] == "ROLLING ORIGIN TEMPORAL VARIATION CONFIRMED"
    finding_count = sum(expected_findings.values())
    if expected_pal in {
        "IMPLEMENTATION ISSUE FOUND",
        "PAL ROLLING ORIGIN NOT EVALUABLE",
    }:
        expected_overall = "CROSS STATION EVIDENCE NOT EVALUABLE"
    elif expected_pal == "ROLLING ORIGIN TEMPORAL VARIATION NOT REPLICATED AT PAL":
        expected_overall = "NO CROSS STATION ROLLING ORIGIN REPLICATION"
    elif (
        expected_pal == "ROLLING ORIGIN TEMPORAL VARIATION REPLICATED AT PAL"
        and finding_count >= 4
    ):
        expected_overall = "SUBSTANTIAL CROSS STATION ROLLING ORIGIN REPLICATION"
    else:
        expected_overall = "PARTIAL CROSS STATION ROLLING ORIGIN REPLICATION"
    observed_overall = str(
        _first(summary, "overall_evidence_classification", "overall_classification")
    )
    assert (
        observed_overall in ALLOWED_OVERALL_DECISIONS
        and observed_overall == expected_overall
    )
    assert (
        int(
            _first(
                summary,
                "qualitative_findings_reproduced_count",
                "replicated_qualitative_finding_count",
            )
        )
        == finding_count
    )
    serialized = json.dumps(summary).lower()
    assert "equal numerical" in serialized and (
        "not" in serialized or "false" in serialized
    )
    assert "individual dates" in serialized and (
        "not" in serialized or "false" in serialized
    )
    assert "causal" in serialized and (
        "noncausal" in serialized or "not causal" in serialized
    )
    inputs = _deep_values(
        summary, {"cross_station_input_artifacts", "station_comparison_inputs"}
    )
    assert inputs
    assert "date_level" not in json.dumps(inputs).lower()


def test_all_ten_pal_figures_and_final_size_visual_qa_pass() -> None:
    from PIL import Image

    figures = sorted(_require_directory(OUTPUT / "figures").glob("*.png"))
    assert len(figures) == 10
    assert {path.name for path in figures} == EXPECTED_FIGURES
    figure_hashes: set[str] = set()
    decoded_sizes: dict[str, tuple[int, int]] = {}
    for path in figures:
        payload = path.read_bytes()
        assert payload.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(payload) > 10_000
        figure_hashes.add(_sha256_file(path))
        with Image.open(path) as rendered:
            assert rendered.format == "PNG"
            width, height = rendered.size
            assert width >= 800 and height >= 450
            decoded_sizes[path.name] = (width, height)
            pixels = np.asarray(rendered.convert("RGB"), dtype=np.uint8)
        sampled = pixels[::4, ::4]
        assert float(sampled.std()) > 2.0
        assert float(np.mean(np.any(sampled < 245, axis=2))) > 0.005
        assert len(np.unique(sampled.reshape(-1, 3), axis=0)) > 32
    assert len(figure_hashes) == 10
    qa = _json(OUTPUT / "figure_visual_qa.json")
    assert int(_first(qa, "figure_count", "checked_figure_count")) == 10
    assert bool(_first(qa, "all_passed", "visual_qa_passed"))
    records = _records(qa, "figures", "figure_checks")
    assert len(records) == 10
    assert {str(item["path"]) for item in records} == {
        path.relative_to(ROOT).as_posix() for path in figures
    }
    for item in records:
        path = ROOT / str(item["path"])
        assert int(item["bytes"]) == path.stat().st_size
        assert item["sha256"] == _sha256_file(path)
        assert (int(item["pixel_width"]), int(item["pixel_height"])) == decoded_sizes[
            path.name
        ]
        assert bool(item["machine_checks_passed"])
        assert set(item["machine_checks"]) == {
            "minimum_rendered_size",
            "nonblank_pixel_variation",
            "pixel_dimensions_match_declared",
            "png_signature_valid",
        }
        assert all(bool(value) for value in item["machine_checks"].values())
        review = item["final_size_visual_review"]
        assert str(review["status"]).lower() == "passed"
        for key in (
            "axis_labels_present_and_legible",
            "data_marks_nonblank_and_rendered_as_intended",
            "labels_and_marks_unclipped",
            "legend_or_colorbar_correct_and_unobstructed",
            "missing_calendar_intervals_visually_preserved_where_applicable",
            "tick_labels_legible",
            "title_present_and_legible",
        ):
            assert bool(review[key]), (path, key)
    serialized = json.dumps(qa).lower()
    assert "final" in serialized and "size" in serialized
    assert "missing" in serialized and "calendar" in serialized


def test_analysis_hashes_and_origin_run_manifests_reproduce() -> None:
    document = _json(MANIFESTS / "analysis_hashes.json")
    analysis_artifacts = document["artifacts"]
    expected_analysis_paths = {
        (OUTPUT / name).relative_to(ROOT).as_posix()
        for name in (
            "date_level_instability_by_origin.csv",
            "origin_level_summary.csv",
            "origin_level_summary.json",
            "origin_bootstrap_intervals.csv",
            "origin_bootstrap_metadata.json",
            "overlapping_origin_comparison.csv",
            "overlapping_origin_comparison.json",
            "origin_trend_analysis.csv",
            "origin_trend_analysis.json",
            "unstable_episodes_by_origin.csv",
            "overlapping_episode_comparison.csv",
            "adjacent_origin_threshold_comparison.csv",
            "adjacent_origin_binary_flips.csv",
            "threshold_evolution_summary.json",
            "feature_use_by_origin.csv",
            "feature_family_use_by_origin.csv",
            "feature_use_comparison.csv",
            "convergence/classification_sensitivity.json",
            "convergence/trigger_decisions.json",
            "focused_audit/trigger_decisions.json",
        )
    }
    observed_analysis_paths = [str(item["path"]) for item in analysis_artifacts]
    assert observed_analysis_paths == sorted(observed_analysis_paths)
    assert set(observed_analysis_paths) == expected_analysis_paths
    assert str(document["hash_algorithm"]).upper() in {"SHA-256", "SHA256"}
    assert str(document["aggregate_hash_algorithm"]).lower() in {
        "canonical_json_sha256",
        "canonical-json-sha256",
    }
    assert len({str(item["path"]) for item in analysis_artifacts}) == len(
        analysis_artifacts
    )
    assert int(document["artifact_count"]) == len(analysis_artifacts)
    _assert_hash_records(analysis_artifacts)
    assert document["aggregate_sha256"] == _canonical_hash(analysis_artifacts)
    manifests = sorted(MANIFESTS.glob("*run_artifacts.json"))
    assert len(manifests) == len(_ready_schedule())
    assert {str(_json(path)["origin_id"]) for path in manifests} == set(
        _ready_schedule()["origin_id"].astype(str)
    )
    for path in manifests:
        run = _json(path)
        assert str(_first(run, "status")).lower() in {"verified", "complete", "passed"}
        assert str(run["hash_algorithm"]).upper() in {"SHA-256", "SHA256"}
        assert str(run["aggregate_hash_algorithm"]).lower() in {
            "canonical_json_sha256",
            "canonical-json-sha256",
        }
        artifacts = run["artifacts"]
        origin_id = str(run["origin_id"])
        observed_paths = [str(item["path"]) for item in artifacts]
        assert observed_paths == sorted(observed_paths)
        expected_paths = {
            item.relative_to(ROOT).as_posix()
            for directory in (
                _origin_path(origin_id),
                RESULTS / "origins" / origin_id,
            )
            for item in directory.rglob("*")
            if item.is_file()
        }
        log_path = LOGS / f"{origin_id}.log"
        if log_path.is_file():
            expected_paths.add(log_path.relative_to(ROOT).as_posix())
        assert set(observed_paths) == expected_paths
        assert int(run["artifact_count"]) == len(artifacts)
        assert len({str(item["path"]) for item in artifacts}) == len(artifacts)
        _assert_hash_records(artifacts)
        assert run["aggregate_sha256"] == _canonical_hash(artifacts)


def test_final_artifact_manifest_hashes_every_listed_pal_artifact() -> None:
    manifest_path = MANIFESTS / "artifact_manifest.json"
    manifest = _json(manifest_path)
    artifacts = manifest["artifacts"]
    assert artifacts
    assert str(manifest["hash_algorithm"]).upper() in {"SHA-256", "SHA256"}
    assert str(manifest["aggregate_hash_algorithm"]).lower() in {
        "canonical_json_sha256",
        "canonical-json-sha256",
    }
    observed_paths = [str(item["path"]) for item in artifacts]
    assert observed_paths == sorted(observed_paths)
    assert len(observed_paths) == len(set(observed_paths))
    _assert_hash_records(artifacts)
    for item in artifacts:
        relative = str(item["path"])
        assert any(
            relative == prefix or relative.startswith(prefix + "/")
            for prefix in PAL_PREFIXES
        )
    summary = manifest["summary"]
    assert int(_first(summary, "checksummed_artifact_count", "artifact_count")) == len(
        artifacts
    )
    assert int(_first(summary, "checksummed_total_bytes", "total_bytes")) == sum(
        int(item["bytes"]) for item in artifacts
    )
    aggregate = _first(summary, "aggregate_sha256")
    assert aggregate == _canonical_hash(artifacts)
    omissions = manifest.get(
        "intentional_hash_omissions", manifest.get("intentional_omissions", [])
    )
    omitted = {
        str(item["path"] if isinstance(item, Mapping) else item) for item in omissions
    }
    assert omitted == {
        manifest_path.relative_to(ROOT).as_posix(),
        AUDIT.relative_to(ROOT).as_posix(),
    }
    assert all(
        isinstance(item, Mapping) and str(item.get("reason", "")).strip()
        for item in omissions
    )
    listed = {str(item["path"]) for item in artifacts}
    assert len(listed) == len(artifacts)
    actual = {
        path.relative_to(ROOT).as_posix()
        for prefix in PAL_PREFIXES
        for path in (ROOT / prefix).rglob("*")
        if path.is_file()
    }
    assert listed.isdisjoint(omitted)
    assert listed | omitted == actual


def test_final_report_summary_and_required_outputs_are_complete_and_scoped() -> None:
    summary = _json(OUTPUT / "replication_summary.json")
    report = _require(OUTPUT / "replication_report.md").read_text(encoding="utf-8")
    required = (
        "origin_schedule.csv",
        "origin_schedule.json",
        "origin_schedule.md",
        "baseline_results_by_origin.csv",
        "baseline_results_by_origin.json",
        "praxis_summary_by_origin.csv",
        "praxis_summary_by_origin.json",
        "functional_multiplicity_by_origin.csv",
        "functional_multiplicity_by_origin.json",
        "date_level_instability_by_origin.csv",
        "origin_level_summary.csv",
        "origin_level_summary.json",
        "origin_bootstrap_intervals.csv",
        "overlapping_origin_comparison.csv",
        "overlapping_origin_comparison.json",
        "origin_trend_analysis.csv",
        "origin_trend_analysis.json",
        "adjacent_origin_threshold_comparison.csv",
        "adjacent_origin_binary_flips.csv",
        "threshold_evolution_summary.json",
        "unstable_episodes_by_origin.csv",
        "overlapping_episode_comparison.csv",
        "station_comparison.csv",
        "figure_visual_qa.json",
        "preservation_audit.json",
        "replication_report.md",
        "replication_summary.json",
        "test_verification.json",
    )
    for name in required:
        assert _require(OUTPUT / name).is_file()
    assert _require(MANIFESTS / "artifact_manifest.json").is_file()
    assert str(_first(summary, "station_id", "station")).upper() == "PAL"
    lowered = report.lower()
    pal_classification = str(
        _first(summary, "pal_replication_classification", "classification")
    )
    overall_classification = str(
        _first(summary, "overall_evidence_classification", "overall_classification")
    )
    assert pal_classification.lower() in lowered
    assert overall_classification.lower() in lowered
    for finding_id in EXPECTED_QUALITATIVE_FINDINGS:
        assert finding_id in report
    decision = summary.get("decision", summary.get("pal_decision"))
    assert isinstance(decision, Mapping)
    assert {
        str(_first(item, "flag_id", "id"))
        for item in _records(decision, "material_flags", "descriptive_flags")
    } == EXPECTED_MATERIAL_FLAGS
    for flag_id in EXPECTED_MATERIAL_FLAGS:
        assert flag_id in report

    convergence = _json(OUTPUT / "convergence/trigger_decisions.json")
    focused = _json(OUTPUT / "focused_audit/trigger_decisions.json")
    convergence_ids = [str(value) for value in convergence["triggered_origin_ids"]]
    focused_pairs = [tuple(map(str, pair)) for pair in focused["triggered_pairs"]]
    if convergence_ids:
        assert all(origin_id in report for origin_id in convergence_ids)
        assert all(
            bool(item["convergence_audit_executed"])
            for item in _records(convergence, "origins", "decisions")
            if str(item["origin_id"]) in convergence_ids
        )
    else:
        assert "no convergence" in lowered or "convergence trigger count: 0" in lowered
    if focused_pairs:
        assert all(left in report and right in report for left, right in focused_pairs)
        assert all(
            bool(item["focused_audit_executed"])
            for item in _records(focused, "adjacent_pairs", "pairs")
            if (
                str(item["earlier_origin_id"]),
                str(item["later_origin_id"]),
            )
            in focused_pairs
        )
    else:
        assert "no focused" in lowered or "focused audit trigger count: 0" in lowered

    assert "causal" in lowered and ("not causal" in lowered or "noncausal" in lowered)
    assert "uniform sample" not in lowered or "not a uniform sample" in lowered
    if "strict quality control rolling origin" in lowered:
        assert "not run" in lowered or "not performed" in lowered
    if "regression praxis" in lowered:
        assert "not begun" in lowered or "not run" in lowered
    stop_flags = {
        "stopped_after_pal_12m_rolling_origin_replication": True,
        "strict_quality_control_rolling_origin_run": False,
        "additional_station_added": False,
        "regression_praxis_begun": False,
        "manuscript_writing_begun": False,
    }
    for name, expected in stop_flags.items():
        values = _deep_values(summary, {name})
        assert values and all(bool(value) is expected for value in values)

    baseline = _json(BASELINE)
    allowed = set(map(str, baseline["head_tracked_paths"]))
    for records in baseline["accepted_expected_artifacts"].values():
        allowed.update(str(item["path"]) for item in records)
    allowed.update(
        path.relative_to(ROOT).as_posix()
        for prefix in PAL_PREFIXES
        for path in (ROOT / prefix).rglob("*")
        if path.is_file()
    )
    governed_roots = (
        "configs",
        "src/co2_rashomon",
        "tests",
        "data",
        "outputs",
        "results",
        "work",
        "logs",
        "manifests",
        "manuscripts",
    )
    actual = {
        path.relative_to(ROOT).as_posix()
        for root_name in governed_roots
        if (ROOT / root_name).exists()
        for path in (ROOT / root_name).rglob("*")
        if path.is_file()
    }
    assert actual.difference(allowed) == set()


def test_final_test_routing_counts_only_executed_passes_as_success() -> None:
    from xml.etree import ElementTree

    verification = _json(OUTPUT / "test_verification.json")
    assert verification.get("provisional") is False
    assert verification["status"] == "all_runnable_selected_tests_passed"

    all_executed_test_names: set[str] = set()

    def reconcile_junit(group_name: str, record: Mapping[str, Any]) -> None:
        relative = str(record["junit_xml"])
        assert relative.startswith(
            "results/paper2_temporal/rolling_origin_pal12/pytest/"
        )
        assert Path(relative).name == EXPECTED_JUNIT_FILES[group_name]
        path = _require(ROOT / relative)
        assert int(record["junit_xml_bytes"]) == path.stat().st_size
        assert str(record["junit_xml_sha256"]) == _sha256_file(path)
        root = ElementTree.parse(path).getroot()
        cases = root.findall(".//testcase")
        assert cases
        tests = len(cases)
        failures = sum(case.find("failure") is not None for case in cases)
        errors = sum(case.find("error") is not None for case in cases)
        skipped = sum(case.find("skipped") is not None for case in cases)
        observed_classnames = {
            str(case.attrib.get("classname", "")) for case in cases
        }
        assert observed_classnames == EXPECTED_JUNIT_CLASSNAMES[group_name]
        assert list(record["test_modules"]) == sorted(observed_classnames)
        test_names = [str(case.attrib.get("name", "")) for case in cases]
        identities = [
            (str(case.attrib.get("classname", "")), str(case.attrib.get("name", "")))
            for case in cases
        ]
        assert len(identities) == len(set(identities))
        all_executed_test_names.update(test_names)
        recorded_tests = record["tests"] if "tests" in record else record["collected"]
        assert int(recorded_tests) == tests
        assert int(record.get("failures", record.get("failed", 0))) == failures
        assert int(record["errors"]) == errors
        assert int(record["skipped"]) == skipped
        assert int(record["passed"]) == tests - failures - errors - skipped

    pal = _first(verification, "pal_rolling_origin_tests", "rolling_origin_pal_tests")
    assert int(pal["collected"]) == 41
    assert int(pal["collected"]) == int(pal["executed"]) == int(pal["passed"])
    assert int(pal.get("failed", pal.get("failures", 0))) == 0
    assert int(pal["errors"]) == 0 and int(pal["skipped"]) == 0
    assert str(pal["scope"]) == "tests/paper2_temporal/rolling_origin/pal"
    reconcile_junit("pal_rolling_origin_tests", pal)
    accepted = verification["compatible_accepted_tests"]
    assert int(accepted["executed"]) == 158
    assert int(accepted["passed"]) == 158
    assert int(accepted.get("failed", 0)) == 0
    assert int(accepted.get("errors", 0)) == 0
    assert int(accepted.get("skipped", 0)) == 0
    groups = accepted["groups"]
    observed = {key: int(value["passed"]) for key, value in groups.items()}
    assert observed == EXPECTED_COMPATIBLE_TEST_GROUPS
    for name, record in groups.items():
        assert int(record["executed"]) == EXPECTED_COMPATIBLE_TEST_GROUPS[name]
        assert str(record["scope"]).strip()
        reconcile_junit(name, record)
    incompatible = verification["structurally_incompatible_accepted_tests"]
    assert len(incompatible) == 4
    assert {str(item["test"]) for item in incompatible} == (
        EXPECTED_STRUCTURAL_DESELECTIONS
    )
    assert all(
        item["status"] == "deselected_and_not_counted_as_success"
        for item in incompatible
    )
    assert all(str(item["reason"]).strip() for item in incompatible)
    assert all(
        node_id.rsplit("::", 1)[-1] not in all_executed_test_names
        for node_id in EXPECTED_STRUCTURAL_DESELECTIONS
    )
    unavailable = verification["unavailable_artifact_bound_tests"]
    assert int(unavailable["count"]) == 50
    assert unavailable["status"] == ABSENT_DETAIL
    assert unavailable["not_counted_as_success"] is True
    assert set(unavailable["excluded_modules"]) == EXPECTED_UNAVAILABLE_MODULES
    assert (
        unavailable["additional_artifact_bound_test"]
        == EXPECTED_ADDITIONAL_UNAVAILABLE_TEST
    )
    controls = verification["execution_controls"]
    assert controls["python_bytecode_disabled"] is True
    assert controls["pytest_cache_provider_disabled"] is True
    assert (
        controls["persistent_test_outputs_confined_to_rolling_origin_namespace"] is True
    )
    view = controls["accepted_strict_suite_compatibility_view"]
    assert view["used"] is True
    assert "byte-for-byte" in str(view["reason"])


def test_24_terminal_freeze_reverifies_all_1041_accepted_artifacts() -> None:
    audit = _json(AUDIT)
    if audit.get("audit_stage") != "after_pal_rolling_origin_replication":
        pytest.skip(f"final PAL rolling-origin preservation audit: {ABSENT_DETAIL}")
    baseline = _json(BASELINE)
    assert audit["preservation_passed"] is True
    assert audit["accepted_artifacts_unchanged"] is True
    assert audit["repository"]["branch"] == baseline["repository"]["branch"]
    assert audit["repository"]["head"] == baseline["repository"]["head"]
    assert audit["repository"]["tracked_working_tree_clean"] is True
    assert sum(ACCEPTED_GROUP_COUNTS.values()) == 1_041
    for group, count in ACCEPTED_GROUP_COUNTS.items():
        comparison = audit["accepted_artifact_comparisons"][group]
        assert int(comparison["verified_file_count"]) == count
        assert comparison["unchanged"] is True
        assert comparison["changed_paths"] == []
        assert comparison["missing_paths"] == []
        assert comparison.get("unexpected_added_paths", []) == []
    assert audit["present_but_unverifiable_artifacts"] == []
    assert audit["absent_artifact_statement"] == ABSENT_DETAIL
    new_artifacts = audit["newly_created_pal_rolling_origin_artifacts"]
    assert new_artifacts
    new_paths = [str(item["path"]) for item in new_artifacts]
    assert new_paths == sorted(new_paths)
    assert len(new_paths) == len(set(new_paths))
    declared_count = _deep_values(
        audit,
        {
            "newly_created_pal_rolling_origin_artifact_count",
            "new_artifact_count",
        },
    )
    assert declared_count and all(
        int(value) == len(new_artifacts) for value in declared_count
    )
    expected_new_paths = {
        path.relative_to(ROOT).as_posix()
        for prefix in PAL_PREFIXES
        for path in (ROOT / prefix).rglob("*")
        if path.is_file()
    }
    assert set(new_paths) == expected_new_paths
    for item in new_artifacts:
        relative = str(item["path"])
        assert any(
            relative == prefix or relative.startswith(prefix + "/")
            for prefix in PAL_PREFIXES
        )
        if relative == AUDIT.relative_to(ROOT).as_posix():
            assert item["bytes"] is None and item["sha256"] is None
            continue
        path = ROOT / relative
        assert int(item["bytes"]) == path.stat().st_size
        assert item["sha256"] == _sha256_file(path)
    terminal_hashes = [item for item in new_artifacts if item["sha256"] is not None]
    aggregate_values = _deep_values(
        audit,
        {
            "newly_created_pal_rolling_origin_aggregate_sha256",
            "new_artifact_aggregate_sha256",
        },
    )
    aggregate_algorithm = _first(
        audit,
        "newly_created_pal_rolling_origin_aggregate_hash_algorithm",
        "new_artifact_aggregate_hash_algorithm",
    )
    assert str(aggregate_algorithm).lower() in {
        "canonical_json_sha256",
        "canonical-json-sha256",
    }
    assert aggregate_values and all(
        str(value) == _canonical_hash(terminal_hashes)
        for value in aggregate_values
    )
    outside = audit["repository"].get(
        "untracked_paths_outside_accepted_or_pal_namespaces", []
    )
    assert outside == []
