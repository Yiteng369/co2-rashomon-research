"""Stage 19 verification for the MHD 24 m rolling-origin pilot.

The tests independently reconstruct the scientific invariants wherever the
saved artifacts permit it.  A downstream artifact that genuinely has not yet
been produced is skipped with the study's required absence wording; the final
completed pilot must run this module with zero skips.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import itertools
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import balanced_accuracy_score

from co2_rashomon.binarization import TrainingQuantileBinarizer
from co2_rashomon.paper2_temporal.analysis import combined_function_hash_manifest
from co2_rashomon.praxis_adapter import _distributed_indices


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "src/co2_rashomon/paper2_temporal/rolling_origin"
CONFIG_DIR = ROOT / "configs/paper2_temporal/rolling_origin"
OUTPUT = ROOT / "outputs/paper2_temporal/rolling_origin_mhd24"
RESULTS = ROOT / "results/paper2_temporal/rolling_origin_mhd24"
WORK = ROOT / "work/paper2_temporal/rolling_origin_mhd24"
LOGS = ROOT / "logs/paper2_temporal/rolling_origin_mhd24"
MANIFESTS = ROOT / "manifests/paper2_temporal/rolling_origin_mhd24"
BASELINE = WORK / "accepted_baseline.json"
AUDIT = OUTPUT / "preservation_audit.json"
DAILY = ROOT / "data/processed/paper2_temporal/mhd_24m_prepared_daily.csv"

ROLLING_PREFIXES = (
    "src/co2_rashomon/paper2_temporal/rolling_origin",
    "configs/paper2_temporal/rolling_origin",
    "tests/paper2_temporal/rolling_origin",
    "outputs/paper2_temporal/rolling_origin_mhd24",
    "results/paper2_temporal/rolling_origin_mhd24",
    "work/paper2_temporal/rolling_origin_mhd24",
    "logs/paper2_temporal/rolling_origin_mhd24",
    "manifests/paper2_temporal/rolling_origin_mhd24",
)
ACCEPTED_GROUPS = (
    "paper1",
    "accepted_mhd_temporal_pilot",
    "accepted_mhd_history_boundary_audit",
    "accepted_pal_primary",
    "accepted_pal_strict_qc",
)
CONTEXT_COLUMNS = {
    "target_timestamp",
    "target_delta",
    "target_is_imputed",
    "target",
    "daily_co2",
    "daily_valid_hours",
    "coverage_ratio",
}
ABSENT_DETAIL = "not present in this checkout and therefore not verified"
ALLOWED_DECISIONS = {
    "ROLLING ORIGIN TEMPORAL VARIATION CONFIRMED",
    "ROLLING ORIGIN TEMPORAL VARIATION PARTIALLY CONFIRMED",
    "ROLLING ORIGIN RESULTS STABLE",
    "ROLLING ORIGIN PILOT NOT EVALUABLE",
    "IMPLEMENTATION ISSUE FOUND",
}
SEVEN_METRIC_RULE = {
    "minimum_spearman_u": 0.98,
    "minimum_pearson_u": 0.98,
    "maximum_mean_absolute_u_difference": 0.02,
    "maximum_absolute_u_difference": 0.10,
    "minimum_top_10_percent_overlap_fraction": 0.90,
    "minimum_u_greater_than_0_50_jaccard": 0.90,
    "maximum_absolute_function_vote_balanced_accuracy_difference": 0.01,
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
    assert isinstance(value, dict), f"Expected a JSON object: {path}"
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


def _rolling_module(name: str):
    qualified = f"co2_rashomon.paper2_temporal.rolling_origin.{name}"
    try:
        return importlib.import_module(qualified)
    except ModuleNotFoundError as error:
        if error.name == qualified or str(error.name).startswith(qualified + "."):
            pytest.skip(f"{qualified}: {ABSENT_DETAIL}")
        raise


def _load_file_module(name: str, path: Path):
    _require(path)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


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
    assert values, f"Missing required key aliases: {names}"
    return values[0]


def _column(frame: pd.DataFrame, *names: str) -> str:
    for name in names:
        if name in frame.columns:
            return name
    raise AssertionError(f"Missing required column aliases {names}; got {list(frame.columns)}")


def _records(document: Mapping[str, Any], *names: str) -> list[Mapping[str, Any]]:
    for name in names:
        value = document.get(name)
        if isinstance(value, list):
            assert all(isinstance(item, Mapping) for item in value)
            return list(value)
    raise AssertionError(f"Missing record list aliases: {names}")


def _as_bool(values: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.astype(bool)
    normalized = values.astype(str).str.strip().str.lower()
    assert normalized.isin({"true", "false", "1", "0"}).all()
    return normalized.isin({"true", "1"})


def _schedule() -> pd.DataFrame:
    frame = _csv(OUTPUT / "origin_schedule.csv", float_precision="round_trip")
    assert "origin_id" in frame and frame["origin_id"].is_unique
    return frame


def _ready_schedule() -> pd.DataFrame:
    frame = _schedule()
    if "ready" in frame:
        mask = _as_bool(frame["ready"])
    else:
        status = frame[_column(frame, "status", "readiness_status")].astype(str)
        mask = status.str.upper().eq("READY")
    return frame.loc[mask].copy()


def _origin_path(origin_id: str) -> Path:
    return OUTPUT / "origins" / origin_id


def _read_split(origin_id: str, split: str) -> pd.DataFrame:
    frame = _csv(
        _origin_path(origin_id) / f"features_{split}.csv",
        parse_dates=["date", "target_timestamp"],
        float_precision="round_trip",
    )
    assert frame["date"].is_unique
    return frame.set_index("date")


def _read_binary(origin_id: str, split: str) -> pd.DataFrame:
    frame = _csv(
        _origin_path(origin_id) / f"binary_{split}.csv",
        parse_dates=["date"],
        float_precision="round_trip",
    )
    assert frame["date"].is_unique
    return frame.set_index("date")


def _feature_columns(frame: pd.DataFrame) -> list[str]:
    columns = [str(column) for column in frame.columns if column not in CONTEXT_COLUMNS]
    assert len(columns) == 45
    return columns


def _u_column(frame: pd.DataFrame) -> str:
    return _column(frame, "U", "u", "instability_u", "instability_score")


def _date_column(frame: pd.DataFrame) -> str:
    return _column(frame, "test_date", "date")


def _assert_hash_records(records: Iterable[Mapping[str, Any]]) -> None:
    for item in records:
        path = ROOT / str(item["path"])
        assert path.is_file(), item["path"]
        assert path.stat().st_size == int(item["bytes"]), item["path"]
        assert _sha256_file(path) == str(item["sha256"]), item["path"]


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


def test_01_every_accepted_paper1_and_paper2_byte_matches_the_gate() -> None:
    baseline = _json(BASELINE)
    audit = _json(AUDIT)
    expected = baseline["accepted_expected_artifacts"]
    assert set(expected) == set(ACCEPTED_GROUPS)
    assert baseline["repository"]["branch"] == "feature/paper2-temporal"
    assert baseline["repository"]["git_status_porcelain_before_artifact_creation"] == []
    assert len(expected["paper1"]) == 75
    assert len(expected["accepted_mhd_temporal_pilot"]) == 179
    assert len(expected["accepted_mhd_history_boundary_audit"]) == 46
    assert len(expected["accepted_pal_primary"]) == 218
    assert len(expected["accepted_pal_strict_qc"]) == 241
    for group in ACCEPTED_GROUPS:
        _assert_hash_records(expected[group])
        comparison = audit["accepted_artifact_comparisons"][group]
        assert comparison["unchanged"] is True
        assert comparison["changed_paths"] == []
        assert comparison["missing_paths"] == []
        assert comparison.get("unexpected_added_paths", []) == []
    assert audit["accepted_artifacts_unchanged"] is True
    assert audit["preservation_passed"] is True
    assert audit["present_but_unverifiable_artifacts"] == []
    assert audit["absent_artifact_statement"] == ABSENT_DETAIL
    assert audit["head_tracked_comparison"]["unchanged"] is True
    assert audit["head_tracked_comparison"]["changed_paths"] == []


def test_preservation_comparison_fails_closed_for_a_synthetic_change() -> None:
    preservation = _load_file_module(
        "rolling_origin_preservation_test", WORK / "preservation.py"
    )
    baseline = _json(BASELINE)
    records = baseline["accepted_expected_artifacts"]["accepted_pal_strict_qc"]
    changed = [dict(item) for item in records]
    changed[0]["sha256"] = "0" * 64
    comparison = preservation._compare(records, changed)
    assert comparison["unchanged"] is False
    assert comparison["changed_paths"] == [records[0]["path"]]


def test_rolling_configuration_locks_the_frozen_mhd_rules() -> None:
    config_root = _require_directory(CONFIG_DIR)
    paths = sorted(config_root.glob("*.yaml"))
    if not paths:
        pytest.skip(f"{CONFIG_DIR.relative_to(ROOT)}/*.yaml: {ABSENT_DETAIL}")
    document = yaml.safe_load(paths[0].read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    serialized = json.dumps(document).lower()
    assert "mhd" in serialized
    assert any(float(value) == 24.0 for value in _deep_values(
        document, {"intake_height_m", "height_m", "measurement_height_m"}
    ))
    assert any(int(value) == 18 for value in _deep_values(
        document, {"minimum_valid_hours", "minimum_hourly_observations"}
    ))
    assert any(str(value) == "0.0.30" for value in _deep_values(document, {"version"}))
    assert any(int(value) == 3 for value in _deep_values(document, {"maximum_depth"}))
    assert any(float(value) == pytest.approx(0.01) for value in _deep_values(
        document, {"lambda", "lambda_reg"}
    ))
    assert any(float(value) == pytest.approx(0.03) for value in _deep_values(
        document, {"epsilon"}
    ))
    assert any(int(value) == 42 for value in _deep_values(document, {"seed", "random_seed"}))
    assert any(int(value) == 10_000 for value in _deep_values(
        document, {"maximum_extraction", "maximum_extracted_trees"}
    ))
    assert any(int(value) == 500 for value in _deep_values(
        document, {"minimum_training_samples"}
    ))
    assert any(int(value) == 250 for value in _deep_values(
        document, {"minimum_validation_samples", "minimum_evaluation_samples"}
    ))
    assert document["origin_schedule"]["selection_basis"] == (
        "calendar_dates_and_requested_sample_counts_only"
    )
    assert document["analysis"]["causal_interpretation_allowed"] is False


def test_calendar_moving_blocks_are_calendar_based_and_origin_confined() -> None:
    analysis = _rolling_module("post_analysis")
    dates = pd.DatetimeIndex(
        [*pd.date_range("2020-01-01", periods=10, freq="D"),
         *pd.date_range("2020-02-20", periods=6, freq="D")]
    )
    blocks = analysis.calendar_moving_blocks(dates, block_days=30)
    assert len(blocks) == len(dates)
    for start_position, block in enumerate(blocks):
        positions = np.asarray(block, dtype=int)
        assert len(positions) >= 1
        assert positions[0] == start_position
        assert positions.min() >= 0 and positions.max() < len(dates)
        selected = dates[positions]
        assert (selected >= dates[start_position]).all()
        assert (selected < dates[start_position] + pd.Timedelta(days=30)).all()
    assert 10 not in set(np.asarray(blocks[0], dtype=int))

    first = analysis.moving_block_bootstrap_indices(
        dates, sample_size=73, block_days=30, rng=np.random.default_rng(42)
    )
    second = analysis.moving_block_bootstrap_indices(
        dates, sample_size=73, block_days=30, rng=np.random.default_rng(42)
    )
    assert np.array_equal(first, second)
    assert len(first) == 73
    assert np.asarray(first).min() >= 0 and np.asarray(first).max() < len(dates)


def test_overlap_router_has_an_exact_100_common_date_boundary() -> None:
    analysis = _rolling_module("post_analysis")
    base = pd.date_range("2020-01-01", periods=180, freq="D")
    def frame(dates: pd.DatetimeIndex, values: np.ndarray) -> pd.DataFrame:
        prediction = (values >= 0.5).astype(np.uint8)
        return pd.DataFrame({
            "test_date": dates,
            "U": values,
            "majority_prediction": prediction,
            "majority_correct": prediction.astype(bool),
            "stability_category": np.where(values > 0.5, "unstable", "stable"),
            "outcome_category": np.where(
                values > 0.5, "unstable_majority_correct", "stable_correct"
            ),
        })
    left = frame(base[:150], np.linspace(0, 1, 150))
    exactly = frame(base[50:], np.linspace(1, 0, 130))
    insufficient = pd.DataFrame({
        "test_date": base[51:], "U": np.linspace(1, 0, 129)
    })
    insufficient = frame(
        pd.DatetimeIndex(insufficient["test_date"]),
        insufficient["U"].to_numpy(dtype=float),
    )
    included = analysis.route_overlap_pair(left, exactly, min_common_dates=100)
    excluded = analysis.route_overlap_pair(left, insufficient, min_common_dates=100)
    assert int(_first(
        included, "common_test_date_count", "common_date_count", "overlap_date_count"
    )) == 100
    assert bool(_first(
        included, "pointwise_metrics_computed", "included", "sufficient_overlap"
    ))
    assert int(_first(
        excluded, "common_test_date_count", "common_date_count", "overlap_date_count"
    )) == 99
    assert not bool(_first(
        excluded, "pointwise_metrics_computed", "included", "sufficient_overlap"
    ))


def test_extraction_convergence_trigger_boundaries_are_exact() -> None:
    analysis = _rolling_module("post_analysis")
    adjacent = [{"empirical_function_count": 100, "mean_U": 0.40}]
    base = {
        "formal_eligible_tree_count": 10_001,
        "empirical_function_count": 300,
        "mean_U": 0.48,
    }
    assert not analysis.should_run_extraction_convergence(base, adjacent)["triggered"]
    assert not analysis.should_run_extraction_convergence(
        {**base, "formal_eligible_tree_count": 10_000,
         "empirical_function_count": 301, "mean_U": 0.481},
        adjacent,
    )["triggered"]
    assert analysis.should_run_extraction_convergence(
        {**base, "empirical_function_count": 301}, adjacent
    )["triggered"]
    assert analysis.should_run_extraction_convergence(
        {**base, "mean_U": 0.4800001}, adjacent
    )["triggered"]
    assert analysis.should_run_extraction_convergence(
        base, adjacent, limit_may_materially_affect_interpretation=True
    )["triggered"]


def test_focused_audit_trigger_boundaries_are_exact() -> None:
    analysis = _rolling_module("post_analysis")
    earlier = {
        "training_sample_count": 1_000,
        "mean_U": 0.40,
        "empirical_function_count": 100,
        "formal_eligible_tree_count": 100,
        "complete_or_subset": "complete",
        "run_status": "COMPLETE",
    }
    quiet = {
        **earlier,
        "training_sample_count": 1_099,
        "mean_U": 0.48,
    }
    assert not analysis.should_run_focused_audit(earlier, quiet)["triggered"]
    assert analysis.should_run_focused_audit(
        earlier, {**quiet, "mean_U": 0.4800001}
    )["triggered"]
    assert analysis.should_run_focused_audit(
        earlier, {**quiet, "empirical_function_count": 301}
    )["triggered"]
    assert analysis.should_run_focused_audit(
        earlier, {**quiet, "formal_eligible_tree_count": 301}
    )["triggered"]
    assert not analysis.should_run_focused_audit(
        earlier, {**quiet, "training_sample_count": 1_100, "mean_U": 0.9}
    )["triggered"]
    assert not analysis.should_run_focused_audit(
        earlier, {**quiet, "mean_U": 0.9, "run_status": "FAILED"}
    )["triggered"]
    assert not analysis.should_run_focused_audit(
        earlier, {**quiet, "mean_U": 0.9, "complete_or_subset": "subset"}
    )["triggered"]


def test_bootstrap_rejects_mixed_origins_and_records_calendar_metadata() -> None:
    analysis = _rolling_module("post_analysis")
    dates = pd.date_range("2020-01-01", periods=40, freq="D").delete([8, 9])
    frame = pd.DataFrame({
        "origin_id": "origin_a",
        "test_date": dates,
        "U": np.linspace(0.05, 0.95, len(dates)),
        "majority_prediction": np.arange(len(dates)) % 2,
        "majority_correct": np.arange(len(dates)) % 3 != 0,
    })
    first, metadata = analysis.moving_block_bootstrap(
        frame, block_days=30, replicates=20, seed=42
    )
    second, second_metadata = analysis.moving_block_bootstrap(
        frame, block_days=30, replicates=20, seed=42
    )
    pd.testing.assert_frame_equal(first, second)
    assert metadata == second_metadata
    assert metadata["origin_confined"] is True
    assert metadata["missing_dates_not_filled"] is True
    assert metadata["block_days"] == 30
    assert metadata["replicates"] == 20
    assert metadata["seed"] == 42
    mixed = frame.copy()
    mixed.loc[mixed.index[-1], "origin_id"] = "origin_b"
    with pytest.raises(Exception, match="exactly one origin"):
        analysis.moving_block_bootstrap(mixed, replicates=2)


def test_13_episode_helper_splits_at_every_missing_calendar_date() -> None:
    analysis = _rolling_module("post_analysis")
    frame = pd.DataFrame({
        "origin_id": "origin_synthetic",
        "test_date": pd.to_datetime([
            "2020-01-01", "2020-01-02", "2020-01-04", "2020-01-05",
            "2020-01-06",
        ]),
        "U": [0.9, 0.8, 0.7, 0.4, 0.6],
        "majority_correct": [True, False, True, True, False],
    })
    episodes = analysis.detect_unstable_episodes(frame, threshold=0.50)
    assert episodes[["start_date", "end_date"]].to_dict(orient="records") == [
        {"start_date": "2020-01-01", "end_date": "2020-01-02"},
        {"start_date": "2020-01-04", "end_date": "2020-01-04"},
        {"start_date": "2020-01-06", "end_date": "2020-01-06"},
    ]
    assert episodes["number_calendar_days"].tolist() == [2, 1, 1]
    assert episodes["number_valid_supervised_dates"].tolist() == [2, 1, 1]


def test_02_candidate_origins_follow_every_yearly_calendar_step() -> None:
    schedule = _schedule().copy()
    anchor_column = _column(
        schedule, "nominal_evaluation_end", "candidate_anchor_date", "origin_date"
    )
    anchors = pd.DatetimeIndex(pd.to_datetime(schedule[anchor_column]))
    assert anchors.is_monotonic_increasing and anchors.is_unique
    assert len(anchors) >= 2
    for earlier, later in itertools.pairwise(anchors):
        assert later == earlier + pd.DateOffset(years=1)

    document = _json(OUTPUT / "origin_schedule.json")
    candidates = _records(document, "candidates", "origins", "schedule")
    assert [str(item["origin_id"]) for item in candidates] == schedule[
        "origin_id"
    ].astype(str).tolist()
    serialized = json.dumps(document).lower()
    assert "year" in serialized and "calendar" in serialized
    forbidden_selection = (
        "baseline performance", "praxis set size", "empirical function count",
        "instability-selected", "selected by class balance",
    )
    assert not any(value in serialized for value in forbidden_selection)
    flags = _deep_values(
        document,
        {
            "performance_used_for_selection",
            "praxis_results_used_for_selection",
            "instability_used_for_selection",
            "model_results_used_for_selection",
            "performance_or_instability_used_for_selection",
            "test_performance_used_for_selection_or_readiness",
        },
    )
    assert flags and not any(bool(value) for value in flags)
    markdown = _require(OUTPUT / "origin_schedule.md").read_text(encoding="utf-8")
    assert all(str(origin_id) in markdown for origin_id in schedule["origin_id"])


def test_calendar_schedule_reconstructs_exactly_from_the_locked_daily_series() -> None:
    from co2_rashomon.features import build_feature_dataset

    preparation = _rolling_module("preparation")
    schedule_api = _rolling_module("schedule")
    document, _ = preparation.load_rolling_origin_config()
    daily, _ = preparation.read_locked_daily(document)
    supervised = build_feature_dataset(
        daily, preparation._feature_config(document)
    ).frame
    raw = document["origin_schedule"]
    readiness = document["readiness"]
    reconstructed = schedule_api.generate_origin_schedule(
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
            "training_start", "training_end", "validation_start", "validation_end",
            "test_start", "test_end", "training_samples", "validation_samples",
            "test_samples", "training_validation_purge_calendar_days",
            "validation_test_purge_calendar_days", "readiness_status", "exclusion_reason",
        ):
            expected = item.record[name]
            observed = row[name]
            if pd.isna(observed) and expected == "":
                continue
            assert str(observed) == str(expected)
        for split in ("train", "validation", "test"):
            assert row[f"{split}_date_sha256"] == item.record["date_sha256"][split]
            assert row[f"{split}_label_sha256"] == item.record["label_sha256"][split]


def test_03_excluded_origins_are_retained_with_explicit_reasons() -> None:
    schedule = _schedule()
    reason_column = _column(schedule, "exclusion_reason", "exclusion_reasons")
    status_column = _column(schedule, "status", "readiness_status")
    normalized = schedule[status_column].astype(str).str.upper().str.replace("_", " ")
    assert normalized.isin({"READY", "NOT READY"}).all()
    excluded = ~normalized.eq("READY")
    assert schedule.loc[excluded, reason_column].fillna("").astype(str).str.strip().ne("").all()
    assert schedule.loc[~excluded, reason_column].fillna("").astype(str).str.strip().eq("").all()

    document = _json(OUTPUT / "origin_schedule.json")
    records = _records(document, "candidates", "origins", "schedule")
    by_id = {str(item["origin_id"]): item for item in records}
    assert set(by_id) == set(schedule["origin_id"].astype(str))
    for _, row in schedule.loc[excluded].iterrows():
        record = by_id[str(row["origin_id"])]
        assert str(_first(record, "exclusion_reason", "exclusion_reasons")).strip()
    reported_count = _deep_values(
        document, {"excluded_count", "excluded_origin_count", "not_ready_count"}
    )
    if reported_count:
        assert int(reported_count[0]) == int(excluded.sum())


def test_04_05_partition_order_and_both_strict_purges_are_valid() -> None:
    schedule = _schedule()
    columns = {
        "train_start": _column(schedule, "train_start", "training_start"),
        "train_end": _column(schedule, "train_end", "training_end", "training_cutoff"),
        "validation_start": _column(schedule, "validation_start"),
        "validation_end": _column(schedule, "validation_end"),
        "test_start": _column(schedule, "test_start"),
        "test_end": _column(schedule, "test_end"),
    }
    for name, column in columns.items():
        schedule[name] = pd.to_datetime(schedule[column])
    assert (
        (schedule["train_start"] <= schedule["train_end"])
        & (schedule["train_end"] < schedule["validation_start"])
        & (schedule["validation_start"] <= schedule["validation_end"])
        & (schedule["validation_end"] < schedule["test_start"])
        & (schedule["test_start"] <= schedule["test_end"])
    ).all()
    first_purge = (schedule["validation_start"] - schedule["train_end"]).dt.days
    second_purge = (schedule["test_start"] - schedule["validation_end"]).dt.days
    assert first_purge.gt(30).all()
    assert second_purge.gt(30).all()
    recorded_first = schedule[_column(
        schedule, "training_validation_purge_calendar_days",
        "training_to_validation_purge_days", "train_validation_purge_days"
    )].astype(int)
    recorded_second = schedule[_column(
        schedule, "validation_test_purge_calendar_days",
        "validation_to_test_purge_days", "validation_test_purge_days"
    )].astype(int)
    assert np.array_equal(recorded_first, first_purge)
    assert np.array_equal(recorded_second, second_purge)


def test_readiness_rules_counts_hashes_and_partition_disjointness_reproduce() -> None:
    schedule = _schedule()
    ready_ids = set(_ready_schedule()["origin_id"].astype(str))
    assert ready_ids
    for _, row in schedule.iterrows():
        origin_id = str(row["origin_id"])
        is_ready = origin_id in ready_ids
        if not is_ready:
            continue
        frames = {split: _read_split(origin_id, split) for split in ("train", "validation", "test")}
        assert len(frames["train"]) >= 500
        assert len(frames["validation"]) >= 250
        assert len(frames["test"]) >= 250
        for split, frame in frames.items():
            assert frame.index.is_unique and frame.index.is_monotonic_increasing
            assert set(frame["target"].astype(int)) == {0, 1}
            count_aliases = (
                ("training_samples", "train_sample_count", "train_samples", "train_count")
                if split == "train"
                else (f"{split}_sample_count", f"{split}_samples", f"{split}_count")
            )
            count_column = _column(schedule, *count_aliases)
            assert int(row[count_column]) == len(frame)
            for label in (0, 1):
                class_column = _column(
                    schedule,
                    f"{split}_class_{label}_count",
                    f"{split}_class{label}_count",
                )
                assert int(row[class_column]) == int(frame["target"].eq(label).sum())
            date_hash_column = _column(
                schedule, f"{split}_date_sha256", f"{split}_date_hash"
            )
            label_hash_column = _column(
                schedule, f"{split}_label_sha256", f"{split}_label_hash"
            )
            assert str(row[date_hash_column]) == _date_hash(frame.index)
            assert str(row[label_hash_column]) == _label_hash(frame["target"])
            assert (frame["target_timestamp"] == frame.index + pd.Timedelta(days=1)).all()
        assert frames["train"].index.intersection(frames["validation"].index).empty
        assert frames["train"].index.intersection(frames["test"].index).empty
        assert frames["validation"].index.intersection(frames["test"].index).empty
        preparation = _json(_origin_path(origin_id) / "origin_preparation.json")
        for aliases in (
            ("date_alignment_exact", "all_dates_and_labels_align_exactly"),
            ("label_alignment_exact", "all_dates_and_labels_align_exactly"),
            ("no_duplicate_supervised_dates",),
            ("partitions_disjoint", "partitions_pairwise_disjoint"),
            ("calendar_gap_safe", "no_feature_crosses_calendar_gap"),
            ("purges_valid", "both_purges_strictly_greater_than_30_days"),
        ):
            assert bool(_first(preparation, *aliases))
        assert not bool(_first(
            preparation, "test_results_used_for_readiness", "performance_used_for_readiness"
        ))


def test_06_no_origin_feature_or_target_crosses_a_calendar_gap() -> None:
    daily = _csv(DAILY, parse_dates=["timestamp"]).set_index("timestamp")
    observed = set(daily.index[daily["co2"].notna()])
    for origin_id in _ready_schedule()["origin_id"].astype(str):
        for split in ("train", "validation", "test"):
            frame = _read_split(origin_id, split)
            for origin in frame.index:
                required = {
                    origin + pd.Timedelta(days=offset) for offset in range(-29, 2)
                }
                assert required.issubset(observed), (
                    f"{origin_id}/{split} crosses a missing calendar day at "
                    f"{origin.date()}"
                )


def test_07_thresholds_are_fitted_afresh_for_every_origin() -> None:
    manifests: dict[str, str] = {}
    for origin_id in _ready_schedule()["origin_id"].astype(str):
        directory = _origin_path(origin_id)
        train = _read_split(origin_id, "train")
        feature_columns = _feature_columns(train)
        saved = _json(directory / "binarization_manifest.json")
        fitted = TrainingQuantileBinarizer(tuple(saved["quantiles"])).fit(
            train[feature_columns]
        )
        observed = fitted.manifest()
        reconstructed = fitted.transform(train[feature_columns])
        binary = _read_binary(origin_id, "train")
        assert saved["fit_scope"] in {
            "this_origin_training_partition_only",
            "origin_specific_training_partition_only",
        }
        assert saved.get(
            "thresholds_copied_from_another_origin_or_fixed_period_experiment", False
        ) is False
        assert observed["removed"] == saved["removed"]
        assert observed["n_output_features"] == saved["n_output_features"]
        assert list(reconstructed.columns) == list(binary.columns)
        assert np.array_equal(reconstructed.to_numpy(), binary.to_numpy())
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
        manifests[origin_id] = _sha256_file(directory / "binarization_manifest.json")
        preparation = _json(directory / "origin_preparation.json")
        recorded = str(_first(
            preparation, "binarization_manifest_sha256", "threshold_manifest_sha256"
        ))
        assert recorded == manifests[origin_id]
        assert bool(_first(
            preparation, "fresh_origin_specific_binarizer", "thresholds_independently_fitted"
        ))
    assert len(manifests) == len(_ready_schedule())


def test_08_feature_ordering_and_recorded_hashes_are_deterministic() -> None:
    analysis = _rolling_module("post_analysis")
    reference_features: list[str] | None = None
    for origin_id in _ready_schedule()["origin_id"].astype(str):
        directory = _origin_path(origin_id)
        train = _read_split(origin_id, "train")
        features = _feature_columns(train)
        if reference_features is None:
            reference_features = features
        else:
            assert features == reference_features
        for split in ("validation", "test"):
            assert _feature_columns(_read_split(origin_id, split)) == features
        manifest = _json(directory / "binarization_manifest.json")
        binary_order = [str(item["output_feature"]) for item in manifest["features"]]
        assert list(_read_binary(origin_id, "train").columns) == binary_order
        assert list(_read_binary(origin_id, "validation").columns) == binary_order
        assert list(_read_binary(origin_id, "test").columns) == binary_order
        preparation = _json(directory / "origin_preparation.json")
        observed_feature_hash = _canonical_hash(features)
        observed_binary_hash = _canonical_hash(binary_order)
        assert str(_first(
            preparation, "feature_order_sha256", "original_feature_order_sha256"
        )) == observed_feature_hash
        assert str(_first(
            preparation, "binary_feature_order_sha256",
            "retained_binary_feature_order_sha256"
        )) == observed_binary_hash


def test_baseline_results_reconcile_for_every_ready_origin() -> None:
    table = _csv(OUTPUT / "baseline_results_by_origin.csv")
    document = _json(OUTPUT / "baseline_results_by_origin.json")
    ready_ids = set(_ready_schedule()["origin_id"].astype(str))
    assert set(table["origin_id"].astype(str)) == ready_ids
    expected_models = {
        "majority_class", "direction_persistence", "logistic_regression", "greedy_cart"
    }
    for origin_id in ready_ids:
        rows = table.loc[table["origin_id"].astype(str) == origin_id]
        assert set(rows["model"]) == expected_models and len(rows) == 4
        test_count = len(_read_split(origin_id, "test"))
        confusion_total = rows[
            ["true_positive", "true_negative", "false_positive", "false_negative"]
        ].sum(axis=1)
        assert confusion_total.eq(test_count).all()
        assert rows["evaluation_partition"].astype(str).str.contains("test").all()
    records = _records(document, "results", "rows", "baseline_results")
    assert len(records) == len(table)
    serialized = json.dumps(document).lower()
    assert "readiness" in serialized and "test performance" in serialized


def test_praxis_summary_formal_bounds_and_extraction_indices_reproduce() -> None:
    table = _csv(OUTPUT / "praxis_summary_by_origin.csv")
    ready_ids = set(_ready_schedule()["origin_id"].astype(str))
    assert set(table["origin_id"].astype(str)) == ready_ids
    for origin_id in ready_ids:
        directory = _origin_path(origin_id)
        boundary = _json(directory / "boundary_semantics.json")
        semantics = _json(directory / "extraction_semantics.json")
        correctness = _json(directory / "correctness_validation.json")
        raw = float(boundary["raw_relative_threshold_calculation"]["value"])
        assert raw == pytest.approx(
            (1.0 + float(boundary["epsilon"])) * float(boundary["minimum_objective"])
        )
        formal = int(boundary["study_defined_eligible_objective_bound"])
        assert formal == round(raw)
        eligible = int(boundary["formal_eligible_tree_count"])
        assert eligible == int(semantics["formal_eligible_tree_count"])
        with np.load(_require(directory / "prediction_matrices.npz"), allow_pickle=False) as data:
            indices = data["evaluated_tree_indices"].astype(np.int64)
            validation = data["validation_predictions"]
            test = data["test_predictions"]
        expected_indices = np.asarray(
            _distributed_indices(eligible, min(10_000, eligible)), dtype=np.int64
        )
        assert np.array_equal(indices, expected_indices)
        assert set(np.unique(validation)).issubset({0, 1})
        assert set(np.unique(test)).issubset({0, 1})
        assert np.isfinite(validation).all() and np.isfinite(test).all()
        assert correctness["status"] == "passed"
        assert correctness["exact_validation_date_alignment"]
        assert correctness["exact_test_date_alignment"]
        assert correctness["independent_path_reconstruction"]["all_exact_matches"]


def test_09_empirical_function_hashes_are_deterministic_and_exact() -> None:
    for origin_id in _ready_schedule()["origin_id"].astype(str):
        directory = _origin_path(origin_id)
        with np.load(_require(directory / "prediction_matrices.npz"), allow_pickle=False) as data:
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
            directory / "prediction_matrices.npz"
        )


def test_10_complete_and_subset_terminology_is_exact_and_never_uniform() -> None:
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
            assert semantics["extraction_scope"] == "complete_eligible_set"
            assert semantics["status_label"] == "complete"
        else:
            assert extracted == 10_000 < eligible
            assert semantics["complete_formal_eligible_set"] is False
            assert semantics["subset_based"] is True
            assert semantics["extraction_scope"] == "extracted_subset"
            assert semantics["status_label"] == "subset"
            assert "deterministic" in semantics["selection_description"].lower()
            limitation = str(semantics["subset_limitation"]).lower()
            assert "not a uniform sample" in limitation


def test_functional_multiplicity_reproduces_from_saved_prediction_groups() -> None:
    table = _csv(OUTPUT / "functional_multiplicity_by_origin.csv")
    document = _json(OUTPUT / "functional_multiplicity_by_origin.json")
    ready_ids = set(_ready_schedule()["origin_id"].astype(str))
    assert set(table["origin_id"].astype(str)) == ready_ids
    for origin_id in ready_ids:
        row = table.loc[table["origin_id"].astype(str) == origin_id].iloc[0]
        directory = _origin_path(origin_id)
        with np.load(_require(directory / "prediction_matrices.npz"), allow_pickle=False) as data:
            tree_count = int(data["test_predictions"].shape[0])
            function_count = int(data["function_test_predictions"].shape[0])
        manifest = _csv(directory / "empirical_function_hash_manifest.csv")
        representative_column = _column(manifest, "is_representative")
        assert int(_as_bool(manifest[representative_column]).sum()) == function_count
        assert int(row[_column(table, "extracted_tree_count")]) == tree_count
        assert int(row[_column(table, "empirical_function_count")]) == function_count
        expected_rate = 1.0 - function_count / tree_count
        assert float(row[_column(
            table, "functional_deduplication_rate", "deduplication_rate"
        )]) == pytest.approx(expected_rate)
        group_column = _column(manifest, "group_size", "equivalence_group_size")
        representatives = manifest.loc[_as_bool(manifest[representative_column])]
        assert int(row[_column(table, "largest_equivalence_group")]) == int(
            representatives[group_column].max()
        )
        assert float(row[_column(table, "median_equivalence_group_size")]) == pytest.approx(
            float(representatives[group_column].median())
        )
    records = _records(document, "origins", "rows", "functional_multiplicity")
    assert len(records) == len(ready_ids)
    serialized = json.dumps(document).lower()
    assert "equal empirical function" in serialized
    assert "tree" in serialized and "sensitivity" in serialized


def test_date_level_instability_exactly_reproduces_each_origin_prediction_matrix() -> None:
    long = _csv(
        OUTPUT / "date_level_instability_by_origin.csv",
        float_precision="round_trip",
    )
    date_column = _date_column(long)
    u_column = _u_column(long)
    long[date_column] = pd.to_datetime(long[date_column])
    assert set(long.columns) == {
        "origin_id", "test_date", "U", "positive_vote_fraction",
        "correct_function_fraction", "majority_prediction", "majority_correct",
        "unanimous", "stability_category", "outcome_category",
    }
    assert not long.duplicated(["origin_id", date_column]).any()
    assert long[u_column].between(0.0, 1.0).all()
    ready_ids = set(_ready_schedule()["origin_id"].astype(str))
    assert set(long["origin_id"].astype(str)) == ready_ids
    for origin_id in ready_ids:
        rows = long.loc[long["origin_id"].astype(str) == origin_id].sort_values(
            date_column
        ).reset_index(drop=True)
        split = _read_split(origin_id, "test").sort_index()
        assert rows[date_column].tolist() == split.index.tolist()
        with np.load(
            _require(_origin_path(origin_id) / "prediction_matrices.npz"),
            allow_pickle=False,
        ) as data:
            predictions = data["function_test_predictions"].astype(np.uint8)
        positive = predictions.mean(axis=0)
        expected_u = 4.0 * positive * (1.0 - positive)
        truth = split["target"].to_numpy(dtype=np.uint8)
        correct_fraction = np.where(truth == 1, positive, 1.0 - positive)
        majority = (positive >= 0.5).astype(np.uint8)
        assert np.allclose(rows["positive_vote_fraction"], positive, atol=1e-15)
        assert np.allclose(rows[u_column], expected_u, atol=1e-15)
        correct_column = _column(
            rows, "correct_function_fraction", "correct_empirical_function_fraction"
        )
        assert np.allclose(rows[correct_column], correct_fraction, atol=1e-15)
        assert np.array_equal(rows["majority_prediction"].astype(np.uint8), majority)
        assert np.array_equal(rows["majority_correct"].astype(bool), majority == truth)
        assert np.array_equal(rows["unanimous"].astype(bool), np.isin(positive, (0.0, 1.0)))
        stability = np.where(expected_u > 0.50, "unstable", "stable")
        assert np.array_equal(rows["stability_category"].astype(str), stability)
        expected_outcomes = np.where(
            expected_u > 0.50,
            np.where(majority == truth, "unstable_majority_correct", "unstable_majority_incorrect"),
            np.where(majority == truth, "stable_correct", "stable_incorrect"),
        )
        assert np.array_equal(rows["outcome_category"].astype(str), expected_outcomes)


def _pointwise_pair_metrics(left: pd.DataFrame, right: pd.DataFrame) -> dict[str, Any]:
    left_date = _date_column(left)
    right_date = _date_column(right)
    left_u = _u_column(left)
    right_u = _u_column(right)
    a = left.set_index(pd.to_datetime(left[left_date])).sort_index()
    b = right.set_index(pd.to_datetime(right[right_date])).sort_index()
    common = a.index.intersection(b.index)
    av = a.loc[common, left_u].to_numpy(dtype=float)
    bv = b.loc[common, right_u].to_numpy(dtype=float)
    if len(common) == 0:
        return {
            "common_date_count": 0,
            "spearman_correlation_u": np.nan,
            "pearson_correlation_u": np.nan,
            "mean_absolute_u_difference": np.nan,
            "maximum_absolute_u_difference": np.nan,
            "top_fraction_overlap": np.nan,
            "u_above_0_50_jaccard": np.nan,
            "majority_prediction_agreement": np.nan,
        }
    top_count = max(1, int(np.ceil(0.10 * len(common))))
    a_top = set(np.argsort(-av, kind="stable")[:top_count].tolist())
    b_top = set(np.argsort(-bv, kind="stable")[:top_count].tolist())
    high_a = set(np.flatnonzero(av > 0.50).tolist())
    high_b = set(np.flatnonzero(bv > 0.50).tolist())
    return {
        "common_date_count": len(common),
        "spearman_correlation_u": pd.Series(av).corr(pd.Series(bv), method="spearman"),
        "pearson_correlation_u": pd.Series(av).corr(pd.Series(bv), method="pearson"),
        "mean_absolute_u_difference": float(np.mean(np.abs(av - bv))),
        "maximum_absolute_u_difference": float(np.max(np.abs(av - bv))),
        "top_fraction_overlap": len(a_top & b_top) / top_count,
        "u_above_0_50_jaccard": (
            len(high_a & high_b) / len(high_a | high_b) if high_a | high_b else 1.0
        ),
        "majority_prediction_agreement": float(
            np.mean(
                a.loc[common, "majority_prediction"].to_numpy(dtype=np.uint8)
                == b.loc[common, "majority_prediction"].to_numpy(dtype=np.uint8)
            )
        ),
    }


def test_11_12_overlap_routing_uses_only_exact_common_dates() -> None:
    long = _csv(
        OUTPUT / "date_level_instability_by_origin.csv",
        float_precision="round_trip",
    )
    long[_date_column(long)] = pd.to_datetime(long[_date_column(long)])
    table = _csv(OUTPUT / "overlapping_origin_comparison.csv")
    document = _json(OUTPUT / "overlapping_origin_comparison.json")
    ready_ids = _ready_schedule()["origin_id"].astype(str).tolist()
    expected_pairs = set(itertools.combinations(ready_ids, 2))
    observed_pairs = set(
        zip(table["origin_id_a"].astype(str), table["origin_id_b"].astype(str))
    )
    assert observed_pairs == expected_pairs
    for left_id, right_id in expected_pairs:
        left = long.loc[long["origin_id"].astype(str) == left_id]
        right = long.loc[long["origin_id"].astype(str) == right_id]
        expected = _pointwise_pair_metrics(left, right)
        row = table.loc[
            table["origin_id_a"].astype(str).eq(left_id)
            & table["origin_id_b"].astype(str).eq(right_id)
        ].iloc[0]
        assert int(row[_column(table, "common_date_count", "overlap_date_count")]) == expected[
            "common_date_count"
        ]
        inclusion_column = _column(
            table, "included_in_primary_matched_comparison", "sufficient_overlap"
        )
        included = bool(row[inclusion_column])
        assert included is (expected["common_date_count"] >= 100)
        metric_columns = {
            "spearman_correlation_u": ("spearman_correlation_u",),
            "pearson_correlation_u": ("pearson_correlation_u",),
            "mean_absolute_u_difference": ("mean_absolute_u_difference",),
            "maximum_absolute_u_difference": ("maximum_absolute_u_difference",),
            "top_fraction_overlap": (
                "top_10_percent_overlap", "top_fraction_overlap_fraction"
            ),
            "u_above_0_50_jaccard": (
                "u_above_0_50_jaccard", "u_greater_than_0_50_jaccard"
            ),
            "majority_prediction_agreement": ("majority_prediction_agreement",),
        }
        if included:
            for expected_name, aliases in metric_columns.items():
                column = _column(table, *aliases)
                value = expected[expected_name]
                if pd.isna(value):
                    assert pd.isna(row[column])
                else:
                    assert float(row[column]) == pytest.approx(float(value), abs=1e-12)
        else:
            for aliases in metric_columns.values():
                assert pd.isna(row[_column(table, *aliases)])
            reason = str(row[_column(table, "exclusion_reason", "overlap_status")]).lower()
            assert "insufficient" in reason
    primary_records = _records(
        document, "matched_comparisons", "included_pairs", "primary_comparisons"
    )
    insufficient_records = _records(
        document, "insufficient_overlap_pairs", "excluded_pairs", "insufficient_pairs"
    )
    assert len(primary_records) == int(
        _as_bool(table[_column(
            table, "included_in_primary_matched_comparison", "sufficient_overlap"
        )]).sum()
    )
    assert len(primary_records) + len(insufficient_records) == len(expected_pairs)


def test_14_bootstrap_contract_is_30_calendar_days_and_one_origin_at_a_time() -> None:
    intervals = _csv(OUTPUT / "origin_bootstrap_intervals.csv")
    ready_ids = set(_ready_schedule()["origin_id"].astype(str))
    assert set(intervals["origin_id"].astype(str)) == ready_ids
    assert intervals.groupby("origin_id").size().eq(4).all()
    metric_alias = {
        "mean_U": "mean_u",
        "proportion_U_gt_0_50": "proportion_u_above_0_50",
    }
    normalized_metrics = intervals["metric"].replace(metric_alias)
    assert set(normalized_metrics) == {
        "mean_u",
        "proportion_u_above_0_50",
        "function_vote_balanced_accuracy",
        "majority_error_rate",
    }
    assert intervals[_column(intervals, "block_days", "block_length_days")].eq(30).all()
    assert intervals["replicates"].eq(2_000).all()
    assert intervals["seed"].eq(42).all()
    if "resampling_scope" in intervals:
        assert intervals["resampling_scope"].eq("within_origin_only").all()
    if "dates_treated_as_independent" in intervals:
        assert ~_as_bool(intervals["dates_treated_as_independent"]).any()

    long = _csv(
        OUTPUT / "date_level_instability_by_origin.csv",
        float_precision="round_trip",
    )
    u_column = _u_column(long)
    for origin_id in ready_ids:
        rows = long.loc[long["origin_id"].astype(str) == origin_id]
        prediction = rows["majority_prediction"].to_numpy(dtype=np.uint8)
        correct = rows["majority_correct"].astype(bool).to_numpy()
        truth = np.where(correct, prediction, 1 - prediction).astype(np.uint8)
        estimates = {
            "mean_u": float(rows[u_column].mean()),
            "proportion_u_above_0_50": float(rows[u_column].gt(0.50).mean()),
            "function_vote_balanced_accuracy": float(
                balanced_accuracy_score(truth, prediction)
            ),
            "majority_error_rate": float(np.mean(truth != prediction)),
        }
        observed = intervals.loc[intervals["origin_id"].astype(str) == origin_id]
        for metric, estimate in estimates.items():
            row = observed.loc[
                observed["metric"].replace(metric_alias) == metric
            ].iloc[0]
            assert float(row["estimate"]) == pytest.approx(estimate, abs=1e-12)
            assert float(row["ci_95_lower"]) <= float(row["ci_95_upper"])


def test_17_every_reported_origin_summary_reproduces_from_date_rows() -> None:
    long = _csv(
        OUTPUT / "date_level_instability_by_origin.csv",
        float_precision="round_trip",
    )
    summary = _csv(OUTPUT / "origin_level_summary.csv", float_precision="round_trip")
    document = _json(OUTPUT / "origin_level_summary.json")
    u_column = _u_column(long)
    assert set(summary["origin_id"].astype(str)) == set(
        _ready_schedule()["origin_id"].astype(str)
    )
    for _, observed in summary.iterrows():
        origin_id = str(observed["origin_id"])
        rows = long.loc[long["origin_id"].astype(str) == origin_id]
        u = rows[u_column].to_numpy(dtype=float)
        prediction = rows["majority_prediction"].to_numpy(dtype=np.uint8)
        correct = rows["majority_correct"].astype(bool).to_numpy()
        truth = np.where(correct, prediction, 1 - prediction).astype(np.uint8)
        expected = {
            "mean_u": np.mean(u),
            "median_u": np.median(u),
            "standard_deviation_u": np.std(u, ddof=0),
            "u_25th_percentile": np.quantile(u, 0.25),
            "u_75th_percentile": np.quantile(u, 0.75),
            "proportion_u_above_0_50": np.mean(u > 0.50),
            "proportion_u_above_0_75": np.mean(u > 0.75),
            "unanimous_proportion": rows["unanimous"].astype(bool).mean(),
            "stable_correct_proportion": rows["outcome_category"].eq("stable_correct").mean(),
            "stable_incorrect_proportion": rows["outcome_category"].eq("stable_incorrect").mean(),
            "unstable_majority_correct_proportion": rows["outcome_category"].eq(
                "unstable_majority_correct"
            ).mean(),
            "unstable_majority_incorrect_proportion": rows["outcome_category"].eq(
                "unstable_majority_incorrect"
            ).mean(),
            "function_vote_accuracy": np.mean(prediction == truth),
            "function_vote_balanced_accuracy": balanced_accuracy_score(truth, prediction),
        }
        aliases = {
            "standard_deviation_u": ("standard_deviation_u", "std_u"),
            "u_25th_percentile": ("u_25th_percentile", "q25_u"),
            "u_75th_percentile": ("u_75th_percentile", "q75_u"),
        }
        for metric, value in expected.items():
            column = _column(summary, *aliases.get(metric, (metric,)))
            assert float(observed[column]) == pytest.approx(float(value), abs=1e-12)
        assert int(observed[_column(summary, "test_sample_count", "test_date_count")]) == len(rows)
    records = _records(document, "origins", "rows", "origin_summaries")
    assert len(records) == len(summary)


def _adjacent_ready_pairs() -> list[tuple[str, str]]:
    ready = _ready_schedule().copy()
    order_column = _column(ready, "origin_order")
    origin_ids = ready.sort_values(order_column)["origin_id"].astype(str).tolist()
    return list(itertools.pairwise(origin_ids))


def test_adjacent_threshold_evolution_uses_nested_common_training_rows_only() -> None:
    thresholds = _csv(
        OUTPUT / "adjacent_origin_threshold_comparison.csv",
        float_precision="round_trip",
    )
    flips = _csv(
        OUTPUT / "adjacent_origin_binary_flips.csv",
        float_precision="round_trip",
    )
    summary = _json(OUTPUT / "threshold_evolution_summary.json")
    left_column = _column(
        thresholds, "origin_id_earlier", "earlier_origin_id", "origin_id_left"
    )
    right_column = _column(
        thresholds, "origin_id_later", "later_origin_id", "origin_id_right"
    )
    expected_pairs = set(_adjacent_ready_pairs())
    observed_pairs = set(zip(
        thresholds[left_column].astype(str), thresholds[right_column].astype(str)
    ))
    assert observed_pairs == expected_pairs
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
        common_column = _column(
            thresholds, "common_training_row_count", "common_train_date_count"
        )
        assert rows[common_column].astype(int).eq(len(common)).all()
        earlier_specs = _semantic_specs(
            _json(_origin_path(earlier) / "binarization_manifest.json")
        )
        later_specs = _semantic_specs(
            _json(_origin_path(later) / "binarization_manifest.json")
        )
        shared = set(earlier_specs) & set(later_specs)
        assert shared
        if "semantic_slot" in rows:
            assert set(rows["semantic_slot"].astype(str)) == shared

        pair_flips = flips.loc[
            flips[_column(
                flips, "origin_id_earlier", "earlier_origin_id", "origin_id_left"
            )].astype(str).eq(earlier)
            & flips[_column(
                flips, "origin_id_later", "later_origin_id", "origin_id_right"
            )].astype(str).eq(later)
        ]
        semantic_column = _column(
            pair_flips, "semantic_slot", "semantic_threshold_key", "semantic_key"
        )
        flip_column = _column(
            pair_flips, "binary_flip_count", "total_binary_flip_count", "flip_count"
        )
        for _, row in pair_flips.iterrows():
            key = str(row[semantic_column])
            assert key in earlier_specs and key in later_specs
            left_spec, right_spec = earlier_specs[key], later_specs[key]
            if left_spec["kind"] != "greater_than":
                assert int(row[flip_column]) == 0
                continue
            source = str(left_spec["source_feature"])
            left_binary = (
                earlier_frame.loc[common, source].to_numpy(dtype=float)
                > float(left_spec["threshold"])
            )
            right_binary = (
                later_frame.loc[common, source].to_numpy(dtype=float)
                > float(right_spec["threshold"])
            )
            assert int(row[flip_column]) == int(np.count_nonzero(left_binary != right_binary))
    serialized = json.dumps(summary).lower()
    assert "common training" in serialized
    assert "causal" in serialized and ("not" in serialized or "false" in serialized)


def test_13_saved_unstable_episodes_reproduce_without_gap_bridging() -> None:
    analysis = _rolling_module("post_analysis")
    long = _csv(
        OUTPUT / "date_level_instability_by_origin.csv",
        float_precision="round_trip",
    )
    date_column = _date_column(long)
    if date_column != "test_date":
        long = long.rename(columns={date_column: "test_date"})
    if _u_column(long) != "U":
        long = long.rename(columns={_u_column(long): "U"})
    saved = _csv(
        OUTPUT / "unstable_episodes_by_origin.csv",
        parse_dates=["start_date", "end_date"],
        float_precision="round_trip",
    )
    for origin_id in _ready_schedule()["origin_id"].astype(str):
        rows = long.loc[long["origin_id"].astype(str) == origin_id].copy()
        context = _read_split(origin_id, "test").reset_index().rename(
            columns={"date": "test_date"}
        )
        expected = analysis.detect_unstable_episodes(rows, context=context, threshold=0.50)
        expected["start_date"] = pd.to_datetime(expected["start_date"])
        expected["end_date"] = pd.to_datetime(expected["end_date"])
        actual = saved.loc[saved["origin_id"].astype(str) == origin_id].reset_index(drop=True)
        expected = expected.reset_index(drop=True)
        core = (
            "start_date", "end_date", "number_calendar_days",
            "number_valid_supervised_dates", "mean_U", "maximum_U",
            "majority_error_rate",
        )
        pd.testing.assert_frame_equal(
            actual.loc[:, core], expected.loc[:, core], check_dtype=False,
            rtol=1e-12, atol=1e-12,
        )
        assert actual["number_calendar_days"].eq(
            actual["number_valid_supervised_dates"]
        ).all()


def test_overlapping_episode_comparisons_are_confined_to_shared_support() -> None:
    table = _csv(OUTPUT / "overlapping_episode_comparison.csv")
    long = _csv(OUTPUT / "date_level_instability_by_origin.csv")
    date_column = _date_column(long)
    long[date_column] = pd.to_datetime(long[date_column])
    allowed = {
        "preserved", "shortened", "extended", "removed", "newly identified",
        "newly_identified", "NO_COMMON_DATES",
    }
    for _, row in table.iterrows():
        left_id = str(row[_column(table, "origin_id_left", "origin_id_a")])
        right_id = str(row[_column(table, "origin_id_right", "origin_id_b")])
        left_dates = set(long.loc[
            long["origin_id"].astype(str).eq(left_id), date_column
        ])
        right_dates = set(long.loc[
            long["origin_id"].astype(str).eq(right_id), date_column
        ])
        common = left_dates & right_dates
        assert int(row[_column(table, "common_test_date_count", "common_date_count")]) == len(common)
        classification = str(row["classification"])
        assert classification in allowed
        if pd.notna(row.get("start_date")):
            interval = set(pd.date_range(row["start_date"], row["end_date"], freq="D"))
            assert interval.issubset(common)


def test_origin_trend_statistics_and_monotonicity_claims_reproduce() -> None:
    table = _csv(OUTPUT / "origin_trend_analysis.csv", float_precision="round_trip")
    document = _json(OUTPUT / "origin_trend_analysis.json")
    summary = _csv(OUTPUT / "origin_level_summary.csv", float_precision="round_trip")
    if "origin_order" in summary:
        joined = summary.sort_values("origin_order").copy()
    else:
        schedule = _ready_schedule().sort_values("origin_order")
        joined = schedule[["origin_id", "origin_order"]].merge(
            summary, on="origin_id", validate="one_to_one"
        ).sort_values("origin_order")
    assert len(table) == 8
    metric_names = table["metric"].replace({
        "mean_U": "mean_u",
        "proportion_U_gt_0_50": "proportion_u_above_0_50",
    })
    assert set(metric_names) == {
        "mean_u", "proportion_u_above_0_50", "empirical_function_count",
        "formal_eligible_tree_count", "functional_deduplication_rate",
        "function_vote_balanced_accuracy", "training_sample_count",
        "retained_binary_feature_count",
    }
    order = joined[_column(joined, "origin_order")].to_numpy(dtype=float)
    for _, row in table.iterrows():
        metric = str(row["metric"])
        normalized_metric = {
            "mean_U": "mean_u",
            "proportion_U_gt_0_50": "proportion_u_above_0_50",
        }.get(metric, metric)
        column = _column(
            joined,
            metric,
            normalized_metric,
        )
        values = joined[column].to_numpy(dtype=float)
        expected_spearman = (
            np.nan
            if np.ptp(values) == 0.0
            else pd.Series(order).corr(pd.Series(values), method="spearman")
        )
        expected_slope = float(np.polyfit(order, values, 1)[0])
        observed_spearman = float(row[_column(
            table, "spearman_with_origin_order",
            "spearman_correlation_with_origin_order", "spearman_correlation"
        )])
        if pd.isna(expected_spearman):
            assert pd.isna(observed_spearman)
        else:
            assert observed_spearman == pytest.approx(expected_spearman, abs=1e-12)
        assert float(row[_column(
            table, "linear_slope", "descriptive_linear_slope",
            "descriptive_linear_slope_per_origin"
        )]) == pytest.approx(
            expected_slope, abs=1e-12
        )
        differences = np.diff(values)
        monotonic = bool(np.all(differences > 0) or np.all(differences < 0))
        assert bool(row[_column(
            table, "every_adjacent_change_same_direction",
            "monotonic_all_adjacent_same_direction", "monotonic"
        )]) is monotonic
    serialized = json.dumps(document).lower()
    assert "causal" in serialized and ("not" in serialized or "false" in serialized)


def test_feature_use_outputs_cover_every_ready_origin_and_required_family() -> None:
    original = _csv(OUTPUT / "feature_use_by_origin.csv")
    families = _csv(OUTPUT / "feature_family_use_by_origin.csv")
    comparisons = _csv(OUTPUT / "feature_use_comparison.csv")
    ready_ids = set(_ready_schedule()["origin_id"].astype(str))
    assert set(original["origin_id"].astype(str)) == ready_ids
    assert set(families["origin_id"].astype(str)) == ready_ids
    expected_families = {
        "difference", "lag", "slope", "range", "rolling_mean",
        "rolling_standard_deviation", "calendar", "data_quality",
    }
    family_column = _column(families, "feature_family", "family")
    assert expected_families.issubset(set(families[family_column].astype(str)))
    pair_columns = (
        _column(comparisons, "origin_id_earlier", "origin_id_left"),
        _column(comparisons, "origin_id_later", "origin_id_right"),
    )
    assert set(zip(
        comparisons[pair_columns[0]].astype(str),
        comparisons[pair_columns[1]].astype(str),
    )) == set(_adjacent_ready_pairs())


def test_15_convergence_trigger_and_exact_seven_metric_rule_are_preserved() -> None:
    trigger = _json(OUTPUT / "convergence/trigger_decisions.json")
    criteria = _first(
        trigger,
        "strong_convergence_criteria",
        "accepted_seven_metric_rule",
        "seven_metric_rule",
    )
    assert isinstance(criteria, Mapping)
    observed = {key: criteria[key] for key in SEVEN_METRIC_RULE}
    assert observed == SEVEN_METRIC_RULE
    assert len(observed) == 7
    assert "majority_prediction_agreement" not in observed
    records = _records(trigger, "origins", "trigger_decisions", "decisions")
    summary = _csv(OUTPUT / "origin_level_summary.csv")
    summary_by_id = {
        str(row["origin_id"]): row for _, row in summary.iterrows()
    }
    ordered_ids = _ready_schedule().sort_values(
        _column(_ready_schedule(), "origin_order")
    )["origin_id"].astype(str).tolist()
    helper = _rolling_module("post_analysis")
    triggered_ids: set[str] = set()
    for record in records:
        origin_id = str(record["origin_id"])
        position = ordered_ids.index(origin_id)
        adjacent_ids = ordered_ids[max(0, position - 1):position] + ordered_ids[
            position + 1:position + 2
        ]
        current_row = summary_by_id[origin_id]
        current = {
            "formal_eligible_tree_count": int(current_row["formal_eligible_tree_count"]),
            "empirical_function_count": int(current_row["empirical_function_count"]),
            "mean_U": float(current_row[_column(summary, "mean_u", "mean_U")]),
        }
        adjacent = [
            {
                "empirical_function_count": int(summary_by_id[item]["empirical_function_count"]),
                "mean_U": float(summary_by_id[item][_column(summary, "mean_u", "mean_U")]),
            }
            for item in adjacent_ids
        ]
        material = bool(record.get(
            "extracted_limit_may_materially_affect_interpretation", False
        ))
        expected = helper.should_run_extraction_convergence(
            current,
            adjacent,
            limit_may_materially_affect_interpretation=material,
        )
        for key, value in expected.items():
            if key in record:
                if isinstance(value, list):
                    assert np.allclose(record[key], value)
                else:
                    assert record[key] == value
        if bool(_first(record, "triggered", "convergence_triggered")):
            triggered_ids.add(origin_id)
    convergence_root = OUTPUT / "convergence"
    completed_ids = {
        path.name for path in convergence_root.iterdir() if path.is_dir()
    }
    assert completed_ids == triggered_ids
    for origin_id in triggered_ids:
        directory = convergence_root / origin_id
        table_paths = sorted(directory.glob("*convergence*.csv"))
        assert table_paths
        convergence = pd.read_csv(table_paths[0])
        level_column = _column(convergence, "extraction_size", "extraction_level")
        assert set(convergence[level_column].astype(int)) == {2_500, 5_000, 7_500, 10_000}
        summary_paths = sorted(directory.glob("*convergence*.json"))
        assert summary_paths
        summary = json.loads(summary_paths[0].read_text(encoding="utf-8"))
        assert bool(_first(
            summary, "functional_groups_recomputed_at_every_level",
            "functional_groups_recomputed"
        ))


def test_16_focused_audit_trigger_is_applied_to_every_adjacent_pair_exactly() -> None:
    document = _json(OUTPUT / "focused_audit/trigger_decisions.json")
    records = _records(document, "adjacent_pairs", "trigger_decisions", "pairs")
    observed_pairs = {
        (
            str(_first(item, "earlier_origin_id", "origin_id_earlier")),
            str(_first(item, "later_origin_id", "origin_id_later")),
        )
        for item in records
    }
    assert observed_pairs == set(_adjacent_ready_pairs())
    helper = _rolling_module("post_analysis")
    summary = _csv(OUTPUT / "origin_level_summary.csv").set_index("origin_id")
    schedule = _ready_schedule().set_index("origin_id")
    for item in records:
        earlier_id = str(_first(item, "earlier_origin_id", "origin_id_earlier"))
        later_id = str(_first(item, "later_origin_id", "origin_id_later"))
        def trigger_row(origin_id: str) -> dict[str, Any]:
            row = summary.loc[origin_id]
            return {
                "training_sample_count": int(schedule.loc[origin_id, "training_samples"]),
                "mean_U": float(row[_column(summary, "mean_u", "mean_U")]),
                "empirical_function_count": int(row["empirical_function_count"]),
                "formal_eligible_tree_count": int(row["formal_eligible_tree_count"]),
                "run_status": str(row.get("run_status", "COMPLETE")),
                "complete_or_subset": str(row["complete_or_subset"]),
            }
        expected_decision = helper.should_run_focused_audit(
            trigger_row(earlier_id), trigger_row(later_id)
        )
        for key, value in expected_decision.items():
            if key in item:
                assert item[key] == pytest.approx(value) if isinstance(value, float) else item[key] == value
        assert float(_first(
            item, "added_training_fraction_of_earlier", "training_growth_fraction"
        )) >= 0.0
        triggered = bool(_first(item, "triggered", "focused_audit_triggered"))
        conditions = (
            bool(_first(item, "later_adds_fewer_than_10_percent")),
            bool(_first(item, "change_trigger")),
            bool(_first(item, "both_runs_complete_formal_sets", "both_origins_complete")),
        )
        assert triggered is all(conditions)
    executed = _deep_values(document, {"executed_pair_ids", "triggered_pair_ids"})
    if executed:
        expected = {
            f"{_first(item, 'earlier_origin_id', 'origin_id_earlier')}__{_first(item, 'later_origin_id', 'origin_id_later')}"
            for item in records if bool(_first(item, "triggered", "focused_audit_triggered"))
        }
        assert set(map(str, executed[0])) == expected


def test_all_ten_diagnostic_figures_and_final_size_visual_qa_pass() -> None:
    figure_root = _require_directory(OUTPUT / "figures")
    figures = sorted(figure_root.glob("*.png"))
    assert len(figures) == 10
    assert {path.name[:2] for path in figures} == {
        f"{number:02d}" for number in range(1, 11)
    }
    for path in figures:
        payload = path.read_bytes()
        assert payload.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(payload) > 10_000
    qa = _json(OUTPUT / "figure_visual_qa.json")
    assert int(_first(qa, "figure_count", "checked_figure_count")) == 10
    assert bool(_first(qa, "all_passed", "visual_qa_passed"))
    serialized = json.dumps(qa).lower()
    assert "final" in serialized and "size" in serialized
    assert "missing" in serialized and "calendar" in serialized


def test_analysis_hash_manifest_reproduces_every_entry() -> None:
    candidates = sorted(MANIFESTS.glob("*analysis*hash*.json"))
    if not candidates:
        pytest.skip(
            f"{MANIFESTS.relative_to(ROOT)}/analysis_hashes.json: {ABSENT_DETAIL}"
        )
    analysis = _json(candidates[0])
    records = analysis["artifacts"]
    _assert_hash_records(records)
    if "aggregate_sha256" in analysis:
        assert analysis["aggregate_sha256"] in {
            _canonical_hash(records), _inventory_hash(records)
        }
    run_manifests = sorted(MANIFESTS.glob("*run_artifacts.json"))
    for path in run_manifests:
        document = _json(path)
        assert str(_first(document, "status")).lower() in {
            "verified", "complete", "passed"
        }
        _assert_hash_records(document["artifacts"])


def test_final_artifact_manifest_hashes_every_listed_rolling_artifact() -> None:
    manifest_path = MANIFESTS / "artifact_manifest.json"
    manifest = _json(manifest_path)
    artifacts = manifest["artifacts"]
    assert artifacts
    if "summary" in manifest:
        summary = manifest["summary"]
        assert int(_first(
            summary, "checksummed_artifact_count", "artifact_count"
        )) == len(artifacts)
        assert int(_first(
            summary, "checksummed_total_bytes", "total_bytes"
        )) == sum(int(item["bytes"]) for item in artifacts)
        aggregate = _deep_values(summary, {"aggregate_sha256"})
        if aggregate:
            assert aggregate[0] in {
                _canonical_hash(artifacts), _inventory_hash(artifacts)
            }
    _assert_hash_records(artifacts)
    for item in artifacts:
        path = str(item["path"])
        assert any(path == prefix or path.startswith(prefix + "/") for prefix in ROLLING_PREFIXES)
    omissions = manifest.get(
        "intentional_hash_omissions", manifest.get("intentional_omissions", [])
    )
    omitted_paths = {
        str(item["path"] if isinstance(item, Mapping) else item) for item in omissions
    }
    assert manifest_path.relative_to(ROOT).as_posix() in omitted_paths
    assert AUDIT.relative_to(ROOT).as_posix() in omitted_paths


def test_final_report_summary_and_required_outputs_are_complete_and_scoped() -> None:
    summary = _json(OUTPUT / "pilot_summary.json")
    assert str(summary["classification"]) in ALLOWED_DECISIONS
    report = _require(OUTPUT / "pilot_report.md").read_text(encoding="utf-8")
    required = (
        "origin_schedule.csv", "origin_schedule.json", "origin_schedule.md",
        "baseline_results_by_origin.csv", "baseline_results_by_origin.json",
        "praxis_summary_by_origin.csv", "praxis_summary_by_origin.json",
        "functional_multiplicity_by_origin.csv", "functional_multiplicity_by_origin.json",
        "date_level_instability_by_origin.csv", "origin_level_summary.csv",
        "origin_level_summary.json", "origin_bootstrap_intervals.csv",
        "overlapping_origin_comparison.csv", "overlapping_origin_comparison.json",
        "origin_trend_analysis.csv", "origin_trend_analysis.json",
        "adjacent_origin_threshold_comparison.csv", "adjacent_origin_binary_flips.csv",
        "threshold_evolution_summary.json", "unstable_episodes_by_origin.csv",
        "overlapping_episode_comparison.csv", "feature_use_by_origin.csv",
        "feature_family_use_by_origin.csv", "feature_use_comparison.csv",
        "figure_visual_qa.json", "preservation_audit.json", "pilot_report.md",
    )
    for name in required:
        assert _require(OUTPUT / name).is_file()
    assert _require(MANIFESTS / "artifact_manifest.json").is_file()
    lowered = report.lower()
    assert "causal" in lowered and ("not causal" in lowered or "noncausal" in lowered)
    assert "uniform sample" not in lowered or "not a uniform sample" in lowered
    assert str(_first(summary, "station_id", "station")).upper() == "MHD"
    serialized = json.dumps(summary).lower()
    assert "pallas" not in serialized
    assert "regression" not in serialized


def test_final_test_routing_counts_only_executed_passes_as_success() -> None:
    verification = _json(OUTPUT / "test_verification.json")
    rolling = verification["rolling_origin_tests"]
    assert int(rolling["collected"]) == int(rolling["executed"])
    assert int(rolling["executed"]) == int(rolling["passed"])
    assert int(rolling["failed"]) == 0
    assert int(rolling["errors"]) == 0
    assert int(rolling["skipped"]) == 0
    accepted = verification["compatible_accepted_tests"]
    assert int(accepted["executed"]) == 119
    assert int(accepted["passed"]) == 119
    assert int(accepted.get("failed", 0)) == 0
    assert int(accepted.get("errors", 0)) == 0
    assert int(accepted.get("skipped", 0)) == 0
    incompatible = verification["structurally_incompatible_accepted_tests"]
    assert len(incompatible) == 4
    assert all(
        item["status"] == "deselected_and_not_counted_as_success"
        for item in incompatible
    )
    unavailable = verification["unavailable_artifact_bound_tests"]
    assert int(unavailable["count"]) == 50
    assert unavailable["status"] == ABSENT_DETAIL
    assert unavailable["not_counted_as_success"] is True


def test_18_terminal_freeze_reverifies_every_accepted_artifact() -> None:
    audit = _json(AUDIT)
    if audit.get("audit_stage") != "after_rolling_origin_pilot":
        pytest.skip(f"final rolling-origin preservation audit: {ABSENT_DETAIL}")
    baseline = _json(BASELINE)
    assert audit["preservation_passed"] is True
    assert audit["accepted_artifacts_unchanged"] is True
    assert audit["repository"]["branch"] == baseline["repository"]["branch"]
    assert audit["repository"]["head"] == baseline["repository"]["head"]
    for group in ACCEPTED_GROUPS:
        comparison = audit["accepted_artifact_comparisons"][group]
        assert comparison["unchanged"] is True
        assert comparison["changed_paths"] == []
        assert comparison["missing_paths"] == []
    assert audit["present_but_unverifiable_artifacts"] == []
    assert audit["absent_artifact_statement"] == ABSENT_DETAIL
    new_artifacts = audit["newly_created_rolling_origin_artifacts"]
    assert new_artifacts
    for item in new_artifacts:
        relative = str(item["path"])
        assert any(
            relative == prefix or relative.startswith(prefix + "/")
            for prefix in ROLLING_PREFIXES
        )
