"""Isolated orchestration for the Paper 2 MHD 24 m temporal pilot.

This module deliberately uses only low-level, side-effect-free Paper 1 building
blocks.  It never calls a Paper 1 preparation or experiment workflow and every
path it writes is resolved beneath a Paper 2 namespace.
"""

from __future__ import annotations

import hashlib
import json
import resource
import sys
import time
import traceback
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ..baselines import binary_metrics
from ..binarization import TrainingQuantileBinarizer, build_binary_feature_audit
from ..config import FeatureConfig, PraxisConfig
from ..errors import DataValidationError
from ..features import build_feature_dataset
from ..instability import functional_deduplicate
from ..praxis_adapter import PraxisAdapter, describe_extraction_scope
from ..praxis_controlled import validate_objectives_within_bound
from ..splitting import apply_target_threshold, fit_target_threshold
from ..utils import set_global_seed


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs/paper2_temporal/mhd24_common_period_pilot.yaml"
PAPER2_PREFIXES = (
    ROOT / "configs/paper2_temporal",
    ROOT / "src/co2_rashomon/paper2_temporal",
    ROOT / "tests/paper2_temporal",
    ROOT / "data/raw/paper2_temporal",
    ROOT / "data/interim/paper2_temporal",
    ROOT / "data/processed/paper2_temporal",
    ROOT / "outputs/paper2_temporal",
    ROOT / "results/paper2_temporal",
    ROOT / "work/paper2_temporal",
    ROOT / "logs/paper2_temporal",
    ROOT / "manifests/paper2_temporal",
    ROOT / "manuscripts/paper2_temporal",
)
INDEPENDENT_RECONSTRUCTION_ATOL = 1e-9


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z"
    )


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if pd.isna(value):
        return None
    raise TypeError(f"Cannot serialize {type(value).__name__} to JSON")


def _write_json(payload: Any, path: Path) -> None:
    _assert_write_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )


def _append_log(path: Path, message: str) -> None:
    _assert_write_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"{_utc_now()} {message}\n")


def _assert_write_path(path: Path) -> None:
    resolved = path.expanduser().resolve()
    if not any(resolved == prefix or prefix in resolved.parents for prefix in PAPER2_PREFIXES):
        raise DataValidationError(f"Refusing write outside Paper 2 namespace: {resolved}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frame_fingerprint(frame: pd.DataFrame) -> str:
    normalized = frame.copy()
    normalized.index = normalized.index.astype(str)
    values = pd.util.hash_pandas_object(normalized, index=True).to_numpy(dtype=np.uint64)
    return hashlib.sha256(values.tobytes()).hexdigest()


def _maximum_numeric_difference(left: pd.DataFrame, right: pd.DataFrame) -> float:
    """Return the largest absolute difference after structural alignment checks."""

    if not left.index.equals(right.index) or list(left.columns) != list(right.columns):
        return float("inf")
    left_values = left.to_numpy(dtype=float)
    right_values = right.to_numpy(dtype=float)
    if left_values.shape != right_values.shape:
        return float("inf")
    return float(np.max(np.abs(left_values - right_values), initial=0.0))


def _prediction_hash(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values, dtype=np.uint8).tobytes()).hexdigest()


def _date_hash(index: pd.DatetimeIndex) -> str:
    values = np.ascontiguousarray(index.asi8, dtype=np.int64)
    return hashlib.sha256(values.tobytes()).hexdigest()


def _resolve_config_path(config_path: Path, value: str) -> Path:
    candidate = Path(value).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (config_path.parent / candidate).resolve()


def load_pilot_config(path: str | Path = DEFAULT_CONFIG) -> tuple[dict[str, Any], Path]:
    config_path = Path(path).expanduser().resolve()
    document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema_version") != 1:
        raise DataValidationError("Paper 2 pilot configuration must use schema_version 1.")
    for section in (
        "pilot",
        "common_period",
        "training_histories",
        "features",
        "target",
        "binarization",
        "baselines",
        "praxis",
        "analysis",
    ):
        if not isinstance(document.get(section), dict):
            raise DataValidationError(f"Paper 2 configuration is missing section {section!r}.")
    pilot = document["pilot"]
    pilot["input_prepared_daily"] = str(
        _resolve_config_path(config_path, str(pilot["input_prepared_daily"]))
    )
    pilot["output_dir"] = str(_resolve_config_path(config_path, str(pilot["output_dir"])))
    pilot["log_dir"] = str(_resolve_config_path(config_path, str(pilot["log_dir"])))
    if Path(pilot["input_prepared_daily"]) not in PAPER2_PREFIXES and not any(
        prefix in Path(pilot["input_prepared_daily"]).parents for prefix in PAPER2_PREFIXES
    ):
        raise DataValidationError("Pilot input must be the checksum-locked Paper 2 data copy.")
    for key in ("output_dir", "log_dir"):
        _assert_write_path(Path(pilot[key]))
    if int(pilot["random_seed"]) != 42:
        raise DataValidationError("The MHD temporal pilot seed is locked to 42.")
    if float(pilot["intake_height_m"]) != 24.0 or str(pilot["station_id"]) != "MHD":
        raise DataValidationError("The feasibility pilot is locked to MHD 24 m only.")
    praxis = document["praxis"]
    locked = {
        "version": "0.0.30",
        "maximum_depth": 3,
        "lambda_reg": 0.01,
        "epsilon": 0.03,
        "lookahead_k": 1,
        "key_mode": "hash",
        "maximum_extraction": 10_000,
        "selection_mode": "distributed_indices",
        "path_check_mode": "formal_full_first_middle_last",
    }
    for key, expected in locked.items():
        if praxis.get(key) != expected:
            raise DataValidationError(f"Locked PRAXIS value {key} must be {expected!r}.")
    return document, config_path


def _parse_bool(series: pd.Series, name: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    normalized = series.astype("string").str.strip().str.lower()
    mapping = {"true": True, "false": False, "1": True, "0": False}
    invalid = normalized.dropna()[~normalized.dropna().isin(mapping)]
    if not invalid.empty:
        raise DataValidationError(f"{name} contains invalid boolean values.")
    return normalized.map(mapping).fillna(False).astype(bool)


def _read_locked_daily(config: Mapping[str, Any]) -> tuple[pd.DataFrame, str]:
    pilot = config["pilot"]
    path = Path(str(pilot["input_prepared_daily"]))
    if not path.is_file():
        raise DataValidationError(f"Checksum-locked MHD daily input is missing: {path}")
    observed_sha = _sha256_file(path)
    expected_sha = str(pilot["input_prepared_daily_sha256"])
    if observed_sha != expected_sha:
        raise DataValidationError(
            f"MHD daily input checksum mismatch: observed {observed_sha}, expected {expected_sha}."
        )
    daily = pd.read_csv(path, parse_dates=["timestamp"]).set_index("timestamp")
    required = {
        "co2",
        "valid_hours",
        "is_imputed",
        "coverage_ratio",
        "intake_height",
        "is_observed",
        "station_id",
    }
    missing = required.difference(daily.columns)
    if missing:
        raise DataValidationError(f"Locked MHD daily input is missing columns: {sorted(missing)}")
    if daily.index.has_duplicates or not daily.index.is_monotonic_increasing:
        raise DataValidationError("Locked MHD daily dates must be unique and chronological.")
    expected_index = pd.date_range(daily.index.min(), daily.index.max(), freq="D", name="timestamp")
    if not daily.index.equals(expected_index):
        raise DataValidationError("Locked MHD daily file must explicitly represent every calendar day.")
    daily["is_imputed"] = _parse_bool(daily["is_imputed"], "is_imputed")
    daily["is_observed"] = _parse_bool(daily["is_observed"], "is_observed")
    observed = daily["co2"].notna()
    if daily.loc[observed, "is_imputed"].any():
        raise DataValidationError("The locked no-interpolation series contains imputed CO2.")
    if not np.allclose(
        pd.to_numeric(daily.loc[observed, "intake_height"]),
        float(pilot["intake_height_m"]),
    ):
        raise DataValidationError("The locked series contains a non-24 m observed row.")
    stations = set(daily.loc[observed, "station_id"].dropna().astype(str))
    if stations != {str(pilot["station_id"])}:
        raise DataValidationError(f"Expected only MHD observed rows; found {sorted(stations)}.")
    if (pd.to_numeric(daily.loc[observed, "valid_hours"]) < 18).any():
        raise DataValidationError("An observed MHD day violates the 18-hour rule.")
    daily["valid_hours"] = pd.to_numeric(daily["valid_hours"]).fillna(0).astype(int)
    return daily, observed_sha


def _feature_config(document: Mapping[str, Any]) -> FeatureConfig:
    raw = document["features"]
    return FeatureConfig(
        lags=tuple(int(value) for value in raw["lags"]),
        change_lags=tuple(int(value) for value in raw["change_lags"]),
        rolling_windows=tuple(int(value) for value in raw["rolling_windows"]),
        slope_windows=tuple(int(value) for value in raw["slope_windows"]),
        include_calendar=bool(raw["include_calendar"]),
        include_quality=bool(raw["include_quality"]),
    )


def _class_counts(target: pd.Series) -> dict[str, int]:
    return {
        str(key): int(value)
        for key, value in target.value_counts().sort_index().items()
    }


def _gap_safe(frame: pd.DataFrame, daily: pd.DataFrame) -> bool:
    target_dates = pd.to_datetime(frame["target_timestamp"])
    exact_target = np.array_equal(
        target_dates.to_numpy(),
        (frame.index + pd.Timedelta(days=1)).to_numpy(),
    )
    available = daily["co2"].notna()
    complete_history = available.astype(int).rolling(30, min_periods=30).sum().eq(30)
    observed_next_day = available.shift(-1, fill_value=False)
    eligible = complete_history & observed_next_day
    return bool(exact_target and frame.index.isin(eligible.index[eligible]).all())


def _with_split_context(
    frame: pd.DataFrame,
    target: pd.Series,
    daily: pd.DataFrame,
    feature_columns: Iterable[str],
) -> pd.DataFrame:
    output = frame.loc[
        :, [*feature_columns, "target_timestamp", "target_delta", "target_is_imputed"]
    ].copy()
    output["target"] = target.astype(np.uint8)
    output["daily_co2"] = daily.loc[output.index, "co2"].astype(float)
    output["daily_valid_hours"] = daily.loc[output.index, "valid_hours"].astype(int)
    output["coverage_ratio"] = daily.loc[output.index, "coverage_ratio"].astype(float)
    output.index.name = "date"
    return output


def _save_indexed_csv(frame: pd.DataFrame, path: Path) -> None:
    _assert_write_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=True, date_format="%Y-%m-%d")


def _read_indexed_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=[0])
    frame = frame.set_index(frame.columns[0])
    frame.index.name = "date"
    return frame


def _baseline_analysis(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    seed: int,
    logistic_max_iter: int,
    cart_depth: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    truth = y_test.to_numpy(dtype=np.uint8)
    majority = int(y_train.mode().iloc[0])
    predictions: dict[str, np.ndarray] = {
        "majority_class": np.full(len(x_test), majority, dtype=np.uint8),
        "direction_persistence": (
            x_test["co2_change_1"].to_numpy(dtype=float) > 0
        ).astype(np.uint8),
    }
    models = {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=logistic_max_iter, random_state=seed),
        ),
        "greedy_cart": DecisionTreeClassifier(max_depth=cart_depth, random_state=seed),
    }
    for name, model in models.items():
        model.fit(x_train, y_train.to_numpy(dtype=np.uint8))
        predictions[name] = model.predict(x_test).astype(np.uint8)
    rows: list[dict[str, Any]] = []
    prediction_table = pd.DataFrame(index=x_test.index)
    prediction_table.index.name = "date"
    prediction_table["true_class"] = truth
    for name, prediction in predictions.items():
        tn, fp, fn, tp = confusion_matrix(truth, prediction, labels=[0, 1]).ravel()
        rows.append(
            {
                "model": name,
                **binary_metrics(truth, prediction),
                "true_positive": int(tp),
                "true_negative": int(tn),
                "false_positive": int(fp),
                "false_negative": int(fn),
                "evaluation_partition": "common_test",
            }
        )
        prediction_table[name] = prediction
    return pd.DataFrame(rows).sort_values("model").reset_index(drop=True), prediction_table


def _condition_specs(document: Mapping[str, Any]) -> list[dict[str, Any]]:
    conditions = document["training_histories"].get("conditions", [])
    if not isinstance(conditions, list) or not conditions:
        raise DataValidationError("At least one training-history condition is required.")
    identifiers = [str(item["id"]) for item in conditions]
    if len(identifiers) != len(set(identifiers)):
        raise DataValidationError("Training-history identifiers must be unique.")
    expected = {
        "recent_3_calendar_years",
        "recent_5_calendar_years",
        "recent_8_calendar_years",
        "all_available_history",
    }
    if set(identifiers) != expected:
        raise DataValidationError(f"Training histories must be exactly {sorted(expected)}.")
    return [dict(item) for item in conditions]


def _condition_dir(document: Mapping[str, Any], condition: str) -> Path:
    return Path(str(document["pilot"]["output_dir"])) / "conditions" / condition


def _common_period_markdown(definition: Mapping[str, Any]) -> str:
    validation = definition["validation"]
    test = definition["test"]
    return "\n".join(
        [
            "# MHD 24 m common evaluation periods",
            "",
            "The periods were selected once from the ordered valid supervised dates, before any model, baseline, or instability result was inspected.",
            "",
            f"- Common training cutoff: {definition['training_cutoff']}",
            f"- Common validation origins: {validation['start']} through {validation['end']} ({validation['valid_supervised_dates']} valid dates)",
            f"- Common test origins: {test['start']} through {test['end']} ({test['valid_supervised_dates']} valid dates)",
            f"- Purge: strictly more than {definition['purge_gap_days']} calendar days at both boundaries",
            "",
            "The test set is the final 365 valid supervised origins. The validation set is the immediately preceding block of 365 valid supervised origins available after preserving the locked purge. Missing calendar dates remain gaps and are never counted as supervised observations.",
            "",
        ]
    )


def prepare_pilot(config_path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Prepare common periods, condition matrices, readiness, and baselines."""

    from .analysis import select_common_periods, select_training_frame
    document, resolved_config_path = load_pilot_config(config_path)
    output_dir = Path(str(document["pilot"]["output_dir"]))
    log_dir = Path(str(document["pilot"]["log_dir"]))
    _assert_write_path(output_dir)
    _assert_write_path(log_dir)

    # The audit was captured before the pilot inputs/code were created. Never
    # overwrite that evidence during preparation; only validate its gate here.
    _require_initial_audit(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    prepare_log = log_dir / "prepare.log"
    _append_log(prepare_log, "Paper 2 MHD 24 m common-period preparation started.")

    daily, input_sha = _read_locked_daily(document)
    feature_dataset = build_feature_dataset(daily, _feature_config(document))
    supervised = feature_dataset.frame
    feature_columns = feature_dataset.feature_columns
    common = document["common_period"]
    purge_days = int(common["purge_gap_days"])
    train_end, validation, test, rationale = select_common_periods(
        supervised,
        test_count=int(common["test_valid_supervised_dates"]),
        validation_count=int(common["validation_valid_supervised_dates"]),
        purge_days=purge_days,
    )
    if len(validation) != int(common["validation_valid_supervised_dates"]):
        raise DataValidationError("Common validation selection did not retain exactly 365 dates.")
    if len(test) != int(common["test_valid_supervised_dates"]):
        raise DataValidationError("Common test selection did not retain exactly 365 dates.")
    if not _gap_safe(validation, daily) or not _gap_safe(test, daily):
        raise DataValidationError("Common evaluation selection bridges a calendar gap.")
    if validation.index.has_duplicates or test.index.has_duplicates:
        raise DataValidationError("Common evaluation dates must be unique.")
    if validation.index.max() + pd.Timedelta(days=purge_days) >= test.index.min():
        raise DataValidationError("The validation-to-test purge is not strictly respected.")

    target_method = str(document["target"]["method"])
    common_definition = {
        "selection_status": "defined_without_model_results",
        "station": "MHD",
        "height_m": 24.0,
        "input_prepared_daily": str(document["pilot"]["input_prepared_daily"]),
        "input_prepared_daily_sha256": input_sha,
        "training_cutoff": str(pd.Timestamp(train_end).date()),
        "validation": {
            "start": str(validation.index.min().date()),
            "end": str(validation.index.max().date()),
            "target_start": str(pd.Timestamp(validation["target_timestamp"].min()).date()),
            "target_end": str(pd.Timestamp(validation["target_timestamp"].max()).date()),
            "valid_supervised_dates": len(validation),
            "date_sha256": _date_hash(validation.index),
        },
        "test": {
            "start": str(test.index.min().date()),
            "end": str(test.index.max().date()),
            "target_start": str(pd.Timestamp(test["target_timestamp"].min()).date()),
            "target_end": str(pd.Timestamp(test["target_timestamp"].max()).date()),
            "valid_supervised_dates": len(test),
            "date_sha256": _date_hash(test.index),
        },
        "purge_gap_days": purge_days,
        "strict_purge_checks": {
            "validation_after_training_cutoff": bool(
                validation.index.min() > pd.Timestamp(train_end) + pd.Timedelta(days=purge_days)
            ),
            "test_after_validation": bool(
                test.index.min() > validation.index.max() + pd.Timedelta(days=purge_days)
            ),
        },
        "selection_rationale": rationale,
        "performance_or_instability_used_for_selection": False,
    }
    _write_json(common_definition, output_dir / "common_period_definition.json")
    markdown_path = output_dir / "common_period_definition.md"
    _assert_write_path(markdown_path)
    markdown_path.write_text(_common_period_markdown(common_definition), encoding="utf-8")

    threshold_reference = fit_target_threshold(
        supervised.loc[supervised.index <= train_end, "target_delta"], target_method
    )
    common_targets = {
        "validation": apply_target_threshold(validation, threshold_reference),
        "test": apply_target_threshold(test, threshold_reference),
    }
    date_rows: list[pd.DataFrame] = []
    for split_name, frame in (("validation", validation), ("test", test)):
        part = pd.DataFrame(
            {
                "date": frame.index,
                "target_date": pd.to_datetime(frame["target_timestamp"]).to_numpy(),
                "split": split_name,
                "target": common_targets[split_name].to_numpy(dtype=np.uint8),
            }
        )
        date_rows.append(part)
    common_dates = pd.concat(date_rows, ignore_index=True)
    common_dates_path = output_dir / "common_evaluation_dates.csv"
    _assert_write_path(common_dates_path)
    common_dates.to_csv(common_dates_path, index=False, date_format="%Y-%m-%d")

    minimum_training = int(document["training_histories"]["minimum_training_samples"])
    quantiles = tuple(float(value) for value in document["binarization"]["quantiles"])
    condition_records: list[dict[str, Any]] = []
    for spec in _condition_specs(document):
        condition = str(spec["id"])
        years = None if spec.get("calendar_years") is None else int(spec["calendar_years"])
        condition_path = _condition_dir(document, condition)
        _assert_write_path(condition_path)
        condition_path.mkdir(parents=True, exist_ok=True)
        _append_log(prepare_log, f"Preparing condition {condition}.")
        selection = select_training_frame(
            daily,
            supervised,
            pd.Timestamp(train_end),
            years,
        )
        independently_built = build_feature_dataset(
            selection.daily, _feature_config(document)
        ).frame
        missing_origins = selection.supervised.index.difference(independently_built.index)
        if len(missing_origins):
            raise DataValidationError(
                f"Condition {condition} could not reconstruct {len(missing_origins)} "
                "required supervised origins from its own raw-daily history."
            )
        train = independently_built.loc[selection.supervised.index].copy()
        independent_difference = _maximum_numeric_difference(
            train.loc[:, feature_columns], selection.supervised.loc[:, feature_columns]
        )
        # pandas rolling sums/variances can differ at ~1e-11 when the same
        # calendar window is evaluated from a sliced versus full array.  This
        # tolerance is far below the stored CO2 precision and does not alter a
        # feature, threshold, date, label, or readiness rule.
        if (
            not np.isfinite(independent_difference)
            or independent_difference > INDEPENDENT_RECONSTRUCTION_ATOL
        ):
            raise DataValidationError(
                f"Condition {condition} independent feature reconstruction differs "
                "materially from the locked full-series feature values "
                f"(maximum absolute difference={independent_difference})."
            )
        threshold = fit_target_threshold(train["target_delta"], target_method)
        targets = {
            "train": apply_target_threshold(train, threshold),
            "validation": apply_target_threshold(validation, threshold),
            "test": apply_target_threshold(test, threshold),
        }
        split_frames = {"train": train, "validation": validation, "test": test}
        x_frames = {
            name: frame.loc[:, feature_columns].copy()
            for name, frame in split_frames.items()
        }
        failures: list[str] = []
        if len(train) < minimum_training:
            failures.append(f"fewer_than_{minimum_training}_training_samples")
        for name, target in targets.items():
            if target.nunique() != 2:
                failures.append(f"class_absent_in_{name}")
        exact_validation = validation.index.equals(split_frames["validation"].index)
        exact_test = test.index.equals(split_frames["test"].index)
        if not exact_validation:
            failures.append("common_validation_dates_not_reproduced_exactly")
        if not exact_test:
            failures.append("common_test_dates_not_reproduced_exactly")
        purge_valid = bool(
            train.index.max() <= pd.Timestamp(train_end)
            and validation.index.min() > pd.Timestamp(train_end) + pd.Timedelta(days=purge_days)
            and test.index.min() > validation.index.max() + pd.Timedelta(days=purge_days)
        )
        gap_safe = all(_gap_safe(frame, daily) for frame in split_frames.values())
        target_observed = all(
            not frame["target_is_imputed"].astype(bool).any()
            for frame in split_frames.values()
        )
        if not purge_valid:
            failures.append("purge_interval_not_respected")
        if not gap_safe:
            failures.append("calendar_gap_bridged")
        if not target_observed:
            failures.append("imputed_target_included")

        binarizer = TrainingQuantileBinarizer(quantiles)
        try:
            binary = {
                "train": binarizer.fit_transform(x_frames["train"]),
                "validation": binarizer.transform(x_frames["validation"]),
                "test": binarizer.transform(x_frames["test"]),
            }
            binary_manifest = binarizer.manifest()
            binary_manifest.update(
                {
                    "paper2_condition": condition,
                    "fit_scope": "this_condition_training_partition_only",
                    "training_frame_fingerprint": _frame_fingerprint(x_frames["train"]),
                    "thresholds_copied_from_another_condition": False,
                }
            )
            binary_audit, binary_summary = build_binary_feature_audit(
                x_frames["train"],
                binary["train"],
                binary["validation"],
                binary["test"],
                binarizer,
            )
        except Exception as error:
            failures.append(f"binarization_failed:{type(error).__name__}")
            binary = {}
            binary_manifest = {
                "paper2_condition": condition,
                "fit_scope": "this_condition_training_partition_only",
                "status": "failed",
                "error": str(error),
            }
            binary_audit = pd.DataFrame()
            binary_summary = {}

        for name, frame in split_frames.items():
            _save_indexed_csv(
                _with_split_context(frame, targets[name], daily, feature_columns),
                condition_path / f"features_{name}.csv",
            )
            if name in binary:
                _save_indexed_csv(binary[name], condition_path / f"binary_{name}.csv")
        _write_json(binary_manifest, condition_path / "binarization_manifest.json")
        if not binary_audit.empty:
            binary_audit_path = condition_path / "binary_feature_audit.csv"
            _assert_write_path(binary_audit_path)
            binary_audit.to_csv(binary_audit_path, index=False)
            _write_json(binary_summary, condition_path / "binary_feature_audit.json")

        ready = not failures
        baseline_rows: list[dict[str, Any]] = []
        if ready:
            baseline_table, baseline_predictions = _baseline_analysis(
                x_frames["train"],
                targets["train"],
                x_frames["test"],
                targets["test"],
                seed=int(document["pilot"]["random_seed"]),
                logistic_max_iter=int(document["baselines"]["logistic_max_iter"]),
                cart_depth=int(document["baselines"]["cart_max_depth"]),
            )
            baseline_path = condition_path / "baseline_results.csv"
            _assert_write_path(baseline_path)
            baseline_table.to_csv(baseline_path, index=False)
            _save_indexed_csv(
                baseline_predictions, condition_path / "baseline_test_predictions.csv"
            )
            baseline_rows = baseline_table.to_dict(orient="records")
        else:
            baseline_path = condition_path / "baseline_results.csv"
            _assert_write_path(baseline_path)
            pd.DataFrame(
                columns=[
                    "model",
                    "accuracy",
                    "balanced_accuracy",
                    "f1",
                    "mcc",
                    "true_positive",
                    "true_negative",
                    "false_positive",
                    "false_negative",
                    "evaluation_partition",
                ]
            ).to_csv(baseline_path, index=False)

        record = {
            "condition": condition,
            "label": str(spec["label"]),
            "calendar_years": years,
            "status": "READY" if ready else "NOT READY",
            "ready": ready,
            "readiness_failures": failures,
            "history_start": (
                None if selection.history_start is None else str(pd.Timestamp(selection.history_start).date())
            ),
            "warmup_start": str(pd.Timestamp(selection.warmup_start).date()),
            "training_cutoff": str(pd.Timestamp(selection.train_end).date()),
            "training_samples": len(train),
            "validation_samples": len(validation),
            "test_samples": len(test),
            "class_counts": {name: _class_counts(target) for name, target in targets.items()},
            "target_threshold_ppm": float(threshold),
            "original_feature_count": len(feature_columns),
            "binary_feature_count": (
                int(binary["train"].shape[1]) if "train" in binary else None
            ),
            "fresh_condition_specific_binarizer": True,
            "independent_feature_reconstruction_maximum_absolute_difference": independent_difference,
            "independent_feature_reconstruction_tolerance": INDEPENDENT_RECONSTRUCTION_ATOL,
            "training_frame_fingerprint": _frame_fingerprint(x_frames["train"]),
            "binary_training_frame_fingerprint": (
                _frame_fingerprint(binary["train"]) if "train" in binary else None
            ),
            "common_validation_dates_exact": exact_validation,
            "common_test_dates_exact": exact_test,
            "purge_intervals_respected": purge_valid,
            "calendar_gaps_bridged": not gap_safe,
            "leakage_detected": not (purge_valid and gap_safe and target_observed),
            "baseline_results": baseline_rows,
            "test_results_used_for_readiness": False,
        }
        _write_json(record, condition_path / "condition_preparation.json")
        condition_records.append(record)

    readiness_table = pd.DataFrame(
        [
            {
                "condition": item["condition"],
                "label": item["label"],
                "ready": item["ready"],
                "status": item["status"],
                "training_samples": item["training_samples"],
                "validation_samples": item["validation_samples"],
                "test_samples": item["test_samples"],
                "binary_feature_count": item["binary_feature_count"],
                "readiness_failures": ";".join(item["readiness_failures"]),
            }
            for item in condition_records
        ]
    )
    readiness_path = output_dir / "training_history_readiness.csv"
    _assert_write_path(readiness_path)
    readiness_table.to_csv(readiness_path, index=False)
    resolved_config = json.loads(json.dumps(document, default=_json_default))
    _write_json(resolved_config, output_dir / "resolved_pilot_config.json")
    prepare_summary = {
        "status": "PREPARED",
        "config_path": str(resolved_config_path),
        "config_sha256": _sha256_file(resolved_config_path),
        "input_sha256": input_sha,
        "prepared_daily_rows": len(daily),
        "valid_supervised_rows": len(supervised),
        "feature_names": list(feature_columns),
        "original_feature_count": len(feature_columns),
        "common_period_definition": common_definition,
        "conditions": condition_records,
        "ready_conditions": [item["condition"] for item in condition_records if item["ready"]],
        "not_ready_conditions": [
            item["condition"] for item in condition_records if not item["ready"]
        ],
        "next_commands": [
            f"python -m co2_rashomon.paper2_temporal run-condition {item['condition']} --config {resolved_config_path}"
            for item in condition_records
            if item["ready"]
        ],
    }
    _write_json(prepare_summary, output_dir / "prepare_summary.json")
    _append_log(
        prepare_log,
        f"Preparation complete with {len(prepare_summary['ready_conditions'])} ready conditions.",
    )
    return prepare_summary


def _peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * 1024


def _metric_row(name: str, truth: np.ndarray, prediction: np.ndarray, scope: str) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(truth, prediction, labels=[0, 1]).ravel()
    return {
        "model": name,
        **binary_metrics(truth, prediction),
        "true_positive": int(tp),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "result_scope": scope,
    }


def _point_summary(points: pd.DataFrame) -> dict[str, Any]:
    return {
        "test_date_count": len(points),
        "mean_instability_u": float(points["instability_u"].mean()),
        "median_instability_u": float(points["instability_u"].median()),
        "standard_deviation_instability_u": float(points["instability_u"].std(ddof=0)),
        "maximum_instability_u": float(points["instability_u"].max()),
        "instability_above_0_50_count": int(points["instability_above_0_50"].sum()),
        "instability_above_0_50_proportion": float(
            points["instability_above_0_50"].mean()
        ),
        "unanimous_count": int(points["unanimous"].sum()),
        "unanimous_proportion": float(points["unanimous"].mean()),
        "majority_accuracy": float(points["majority_correct"].mean()),
        "category_counts": {
            str(key): int(value)
            for key, value in points["instability_category"].value_counts().sort_index().items()
        },
        "threshold_rule": "U > 0.50",
    }


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise DataValidationError(f"Required Paper 2 artifact is missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise DataValidationError(f"Expected a JSON object at {path}")
    return payload


def _require_initial_audit(output_dir: Path) -> None:
    audit = _load_json(output_dir / "paper1_freeze_audit.json")
    if audit.get("summary", {}).get("pilot_gate") != "pass":
        raise DataValidationError("The Paper 1 freeze audit gate has not passed.")
    if audit.get("audit_phase") != "initial":
        raise DataValidationError(
            "The pre-pilot Paper 1 freeze audit must remain in its initial phase until finalization."
        )


def _load_condition_inputs(
    document: Mapping[str, Any], condition: str
) -> tuple[
    dict[str, Any],
    tuple[str, ...],
    dict[str, pd.DataFrame],
    dict[str, pd.Series],
    dict[str, pd.DataFrame],
    dict[str, Any],
]:
    output_dir = Path(str(document["pilot"]["output_dir"]))
    prepare_summary = _load_json(output_dir / "prepare_summary.json")
    records = {
        str(item["condition"]): item for item in prepare_summary.get("conditions", [])
    }
    if condition not in records:
        raise DataValidationError(f"Unknown prepared training-history condition: {condition}")
    record = records[condition]
    if not bool(record.get("ready")):
        raise DataValidationError(
            f"Condition {condition} is NOT READY: {record.get('readiness_failures', [])}"
        )
    feature_columns = tuple(str(value) for value in prepare_summary["feature_names"])
    condition_path = _condition_dir(document, condition)
    split_frames = {
        name: _read_indexed_csv(condition_path / f"features_{name}.csv")
        for name in ("train", "validation", "test")
    }
    targets: dict[str, pd.Series] = {}
    for name, frame in split_frames.items():
        target = pd.to_numeric(frame["target"], errors="raise").astype(np.uint8)
        target.name = "target"
        targets[name] = target
    binary = {
        name: _read_indexed_csv(condition_path / f"binary_{name}.csv").astype(np.uint8)
        for name in ("train", "validation", "test")
    }
    if not (
        list(binary["train"].columns)
        == list(binary["validation"].columns)
        == list(binary["test"].columns)
    ):
        raise DataValidationError("Condition binary feature columns do not align.")
    for name in split_frames:
        if not split_frames[name].index.equals(targets[name].index):
            raise DataValidationError(f"{condition} {name} targets are date-misaligned.")
        if not split_frames[name].index.equals(binary[name].index):
            raise DataValidationError(f"{condition} {name} binary matrix is date-misaligned.")
    manifest = _load_json(condition_path / "binarization_manifest.json")
    if manifest.get("paper2_condition") != condition:
        raise DataValidationError("Condition binarization manifest provenance is incorrect.")
    if manifest.get("fit_scope") != "this_condition_training_partition_only":
        raise DataValidationError("Condition binarization was not training-only.")
    return record, feature_columns, split_frames, targets, binary, manifest


def run_praxis_condition(
    condition: str, config_path: str | Path = DEFAULT_CONFIG
) -> dict[str, Any]:
    """Run one ready training-history condition through the locked PRAXIS adapter."""

    # Keep the formal-reporting dependency (and its plotting stack) out of the
    # lightweight prepare/config-validation path.
    from ..praxis_formal import build_boundary_semantics, build_formal_feature_tables
    from .analysis import combined_function_hash_manifest, point_instability_table

    document, _ = load_pilot_config(config_path)
    output_dir = Path(str(document["pilot"]["output_dir"]))
    _require_initial_audit(output_dir)
    valid_conditions = {str(item["id"]) for item in _condition_specs(document)}
    if condition not in valid_conditions:
        raise DataValidationError(f"Unknown training-history condition: {condition}")
    (
        preparation,
        feature_columns,
        split_frames,
        targets,
        binary,
        binarization_manifest,
    ) = _load_condition_inputs(document, condition)
    condition_path = _condition_dir(document, condition)
    log_path = Path(str(document["pilot"]["log_dir"])) / f"{condition}.log"
    _append_log(log_path, f"PRAXIS condition {condition} started.")

    praxis_raw = document["praxis"]
    praxis_config = PraxisConfig(
        enabled=True,
        depth=int(praxis_raw["maximum_depth"]),
        lambda_reg=float(praxis_raw["lambda_reg"]),
        epsilon=float(praxis_raw["epsilon"]),
        lookahead_k=int(praxis_raw["lookahead_k"]),
        key_mode=str(praxis_raw["key_mode"]),
        max_extracted_trees=int(praxis_raw["maximum_extraction"]),
    )
    seed = int(document["pilot"]["random_seed"])
    set_global_seed(seed)
    adapter = PraxisAdapter(
        praxis_config,
        seed,
        progress_callback=lambda message: _append_log(log_path, message),
        path_check_mode=str(praxis_raw["path_check_mode"]),
        selection_mode=str(praxis_raw["selection_mode"]),
    )
    rss_before = _peak_rss_bytes()
    total_started = time.perf_counter()
    tracemalloc.start()
    try:
        result = adapter.fit_generate(
            binary["train"],
            targets["train"],
            binary["validation"],
            binary["test"],
        )
    except Exception as error:
        current_python, peak_python = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        failure = {
            "status": "FAILED",
            "condition": condition,
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "runtime_seconds": time.perf_counter() - total_started,
            "process_peak_rss_before_bytes": rss_before,
            "process_peak_rss_after_bytes": _peak_rss_bytes(),
            "python_tracemalloc_current_bytes": current_python,
            "python_tracemalloc_peak_bytes": peak_python,
        }
        _write_json(failure, condition_path / "praxis_failure.json")
        _append_log(log_path, f"PRAXIS condition failed: {type(error).__name__}: {error}")
        raise

    boundary = build_boundary_semantics(result, praxis_config.epsilon)
    formal_bound, objectives_valid = validate_objectives_within_bound(
        result.objectives, result.minimum_objective, praxis_config.epsilon
    )
    model_count = len(result.evaluated_tree_indices)
    expected_shapes = {
        "train": (model_count, len(binary["train"])),
        "validation": (model_count, len(binary["validation"])),
        "test": (model_count, len(binary["test"])),
    }
    actual_shapes = {
        "train": result.train_predictions.shape,
        "validation": result.validation_predictions.shape,
        "test": result.test_predictions.shape,
    }
    binary_finite = all(
        np.isfinite(values).all() and np.isin(values, (0, 1)).all()
        for values in (
            result.train_predictions,
            result.validation_predictions,
            result.test_predictions,
        )
    )
    path_checks_valid = bool(result.path_prediction_checks) and all(
        bool(item["validation_exact_match"]) and bool(item["test_exact_match"])
        for item in result.path_prediction_checks
    )
    expected_scope = describe_extraction_scope(result.eligible_trees, model_count)
    complete = result.eligible_trees <= praxis_config.max_extracted_trees
    scope_valid = bool(
        result.extraction_scope == expected_scope
        and complete == (result.extraction_scope == "complete_eligible_set")
    )
    dates_valid = bool(
        binary["validation"].index.equals(split_frames["validation"].index)
        and binary["test"].index.equals(split_frames["test"].index)
    )
    correctness = {
        "status": "passed",
        "condition": condition,
        "extracted_model_count": model_count,
        "prediction_shapes_expected": {key: list(value) for key, value in expected_shapes.items()},
        "prediction_shapes_actual": {key: list(value) for key, value in actual_shapes.items()},
        "binary_finite_predictions": bool(binary_finite),
        "exact_validation_date_alignment": dates_valid,
        "exact_test_date_alignment": dates_valid,
        "validation_date_sha256": _date_hash(binary["validation"].index),
        "test_date_sha256": _date_hash(binary["test"].index),
        "formal_eligible_bound": formal_bound,
        "bounds_not_conflated": formal_bound
        == boundary["study_defined_eligible_objective_bound"],
        "all_extracted_objectives_within_formal_eligible_bound": objectives_valid,
        "extraction_scope_correct": scope_valid,
        "independent_path_reconstruction": {
            "path_check_mode": str(praxis_raw["path_check_mode"]),
            "checked_tree_count": len(result.path_prediction_checks),
            "checks": list(result.path_prediction_checks),
            "all_exact_matches": path_checks_valid,
        },
    }
    correctness_passed = bool(
        objectives_valid
        and actual_shapes == expected_shapes
        and binary_finite
        and dates_valid
        and scope_valid
        and path_checks_valid
        and formal_bound == boundary["study_defined_eligible_objective_bound"]
    )
    correctness["status"] = "passed" if correctness_passed else "failed"
    _write_json(boundary, condition_path / "boundary_semantics.json")
    _write_json(correctness, condition_path / "correctness_validation.json")
    if not correctness_passed:
        raise DataValidationError(f"Correctness validation failed for {condition}.")

    extraction_semantics = {
        "condition": condition,
        "tree_praxis_version": result.upstream_version,
        "internal_represented_tree_count": result.total_enumerated_trees,
        "formal_eligible_tree_count": result.eligible_trees,
        "maximum_extraction": praxis_config.max_extracted_trees,
        "extracted_tree_count": model_count,
        "selection_mode": result.extraction_selection_mode,
        "evaluated_tree_index_first": int(result.evaluated_tree_indices[0]),
        "evaluated_tree_index_last": int(result.evaluated_tree_indices[-1]),
        "extraction_scope": result.extraction_scope,
        "status_label": "complete" if complete else "subset",
        "complete_formal_eligible_set": complete,
        "subset_based": not complete,
        "random_sampling_used": False,
        "selection_description": (
            "all formal eligible indices in ascending order"
            if complete
            else "10000 deterministic index-distributed positions spanning both eligible endpoints"
        ),
        "subset_limitation": (
            None
            if complete
            else "Votes and empirical functions describe the deterministic distributed subset, not a uniform sample of the complete eligible set."
        ),
    }
    _write_json(extraction_semantics, condition_path / "extraction_semantics.json")

    deduplication = functional_deduplicate(
        result.validation_predictions, result.test_predictions
    )
    hash_manifest = combined_function_hash_manifest(
        result.validation_predictions, result.test_predictions
    )
    representatives = np.asarray(deduplication.representative_indices, dtype=int)
    hash_representatives = hash_manifest.loc[
        hash_manifest["is_representative"], "model_index"
    ].to_numpy(dtype=int)
    if not np.array_equal(representatives, hash_representatives):
        raise DataValidationError("Function hashes and byte-signature deduplication disagree.")
    hash_path = condition_path / "empirical_function_hash_manifest.csv"
    _assert_write_path(hash_path)
    hash_manifest.to_csv(hash_path, index=False)

    group_rows: list[dict[str, Any]] = []
    for function_number, members in enumerate(deduplication.groups, start=1):
        representative = int(members[0])
        hash_row = hash_manifest.iloc[representative]
        group_rows.append(
            {
                "empirical_function_id": f"function_{function_number:04d}",
                "combined_validation_test_prediction_sha256": hash_row[
                    "combined_validation_test_prediction_sha256"
                ],
                "group_size": len(members),
                "representative_sample_position": representative,
                "representative_tree_id": int(
                    result.evaluated_tree_indices[representative]
                ),
                "representative_objective": float(result.objectives[representative]),
                "member_sample_positions": json.dumps(list(members)),
                "member_tree_ids": json.dumps(
                    [int(result.evaluated_tree_indices[position]) for position in members]
                ),
                "identical_predictions_can_have_structurally_different_members": True,
                "representative_rule": "first extracted member of combined validation-test signature",
                "scope": (
                    "complete formal eligible set"
                    if complete
                    else "functions observed in deterministic distributed subset"
                ),
            }
        )
    group_table = pd.DataFrame(group_rows)
    groups_path = condition_path / "functional_equivalence_groups.csv"
    _assert_write_path(groups_path)
    group_table.to_csv(groups_path, index=False)

    function_validation = result.validation_predictions[representatives]
    function_test = result.test_predictions[representatives]
    function_points = point_instability_table(
        function_test, targets["test"], split_frames["test"].index
    )
    tree_points = point_instability_table(
        result.test_predictions, targets["test"], split_frames["test"].index
    )
    _save_indexed_csv(
        function_points, condition_path / "test_point_instability_function_weighted.csv"
    )
    _save_indexed_csv(
        tree_points, condition_path / "test_point_instability_tree_weighted.csv"
    )

    predictions_path = condition_path / "prediction_matrices.npz"
    _assert_write_path(predictions_path)
    np.savez_compressed(
        predictions_path,
        evaluated_tree_indices=np.asarray(result.evaluated_tree_indices, dtype=np.int64),
        validation_predictions=result.validation_predictions,
        test_predictions=result.test_predictions,
        function_representative_positions=representatives,
        function_validation_predictions=function_validation,
        function_test_predictions=function_test,
    )

    truth = targets["test"].to_numpy(dtype=np.uint8)
    reference_position = int(np.argmin(result.objectives))
    if not np.isclose(result.objectives[reference_position], result.minimum_objective):
        raise DataValidationError("The distributed extraction omitted a minimum-objective tree.")
    tree_vote = (result.test_predictions.mean(axis=0) >= 0.5).astype(np.uint8)
    function_vote = (function_test.mean(axis=0) >= 0.5).astype(np.uint8)
    scope = "complete formal eligible set" if complete else "deterministic distributed subset"
    metrics = pd.DataFrame(
        [
            _metric_row(
                "praxis_reference_tree",
                truth,
                result.test_predictions[reference_position],
                "single minimum-objective tree",
            ),
            _metric_row("rashomon_tree_weighted_majority_vote", truth, tree_vote, scope),
            _metric_row(
                "rashomon_function_weighted_majority_vote", truth, function_vote, scope
            ),
        ]
    )
    metrics_path = condition_path / "praxis_vote_performance.csv"
    _assert_write_path(metrics_path)
    metrics.to_csv(metrics_path, index=False)

    feature_points = function_points.rename(columns={"instability_u": "instability"})
    feature_tree, feature_function, feature_family, feature_summary = (
        build_formal_feature_tables(
            result=result,
            binary_columns=binary["train"].columns,
            manifest=binarization_manifest,
            original_feature_names=feature_columns,
            deduplication=deduplication,
            function_points=feature_points,
        )
    )
    for table, filename in (
        (feature_tree, "feature_use_tree_weighted.csv"),
        (feature_function, "feature_use_function_weighted.csv"),
        (feature_family, "feature_family_summary.csv"),
    ):
        path = condition_path / filename
        _assert_write_path(path)
        table.to_csv(path, index=False)
    _write_json(feature_summary, condition_path / "feature_use_summary.json")

    function_id_by_model = hash_manifest.set_index("model_index")[
        "empirical_function_id"
    ].to_dict()
    model_rows = []
    binary_names = list(binary["train"].columns.astype(str))
    for position, tree_index in enumerate(result.evaluated_tree_indices):
        model_rows.append(
            {
                "sample_position": position,
                "praxis_tree_index": int(tree_index),
                "objective": float(result.objectives[position]),
                "normalized_objective": float(result.normalized_objectives[position]),
                "within_formal_eligible_bound": bool(result.objectives[position] <= formal_bound),
                "leaf_count": int(result.leaf_counts[position]),
                "used_binary_features": json.dumps(
                    [binary_names[index] for index in result.used_feature_indices[position]]
                ),
                "empirical_function_id": function_id_by_model[position],
                "validation_prediction_sha256": _prediction_hash(
                    result.validation_predictions[position]
                ),
                "test_prediction_sha256": _prediction_hash(result.test_predictions[position]),
            }
        )
    models_path = condition_path / "extracted_model_summary.csv"
    _assert_write_path(models_path)
    pd.DataFrame(model_rows).to_csv(models_path, index=False)

    current_python, peak_python = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = _peak_rss_bytes()
    runtime = {
        "status": "complete",
        "condition": condition,
        "wall_clock_seconds": {
            "praxis_fit": result.fit_runtime_seconds,
            "counting": result.counting_runtime_seconds,
            "model_extraction": result.extraction_runtime_seconds,
            "training_prediction": result.training_prediction_runtime_seconds,
            "validation_prediction": result.validation_prediction_runtime_seconds,
            "test_prediction": result.test_prediction_runtime_seconds,
            "materialization_and_prediction": result.materialization_and_prediction_runtime_seconds,
            "condition_total": time.perf_counter() - total_started,
        },
        "memory": {
            "process_peak_rss_before_bytes": rss_before,
            "process_peak_rss_after_bytes": rss_after,
            "process_peak_rss_after_mib": rss_after / (1024.0**2),
            "observed_incremental_process_peak_rss_bytes": max(0, rss_after - rss_before),
            "python_tracemalloc_current_bytes": current_python,
            "python_tracemalloc_peak_bytes": peak_python,
            "measurement_limitation": "ru_maxrss is a process-lifetime peak and tracemalloc excludes native PRAXIS allocations",
        },
    }
    _write_json(runtime, condition_path / "runtime_and_memory.json")

    group_sizes = np.asarray(deduplication.group_sizes, dtype=int)
    run_summary = {
        "status": "COMPLETE",
        "condition": condition,
        "condition_preparation": preparation,
        "praxis": {
            "distribution": "tree-praxis",
            "version": result.upstream_version,
            "maximum_depth": praxis_config.depth,
            "lambda_reg": praxis_config.lambda_reg,
            "epsilon": praxis_config.epsilon,
            "lookahead_k": praxis_config.lookahead_k,
            "key_mode": praxis_config.key_mode,
            "seed": seed,
        },
        "set_diagnostics": {
            "minimum_objective": result.minimum_objective,
            "raw_tolerance_threshold": (1.0 + praxis_config.epsilon)
            * result.minimum_objective,
            "formal_eligible_bound": formal_bound,
            "praxis_internal_bound": result.internal_objective_bound,
            "internal_represented_tree_count": result.total_enumerated_trees,
            "formal_eligible_tree_count": result.eligible_trees,
            "extracted_tree_count": model_count,
            "complete_or_subset": "complete" if complete else "subset",
            "extraction_scope": result.extraction_scope,
        },
        "functional_equivalence": {
            "domain": "combined common validation and common test prediction vectors",
            "extracted_tree_count": model_count,
            "empirical_prediction_function_count": len(representatives),
            "functional_deduplication_rate": 1.0 - len(representatives) / model_count,
            "functional_uniqueness_ratio": len(representatives) / model_count,
            "largest_equivalence_group": int(group_sizes.max()),
            "primary_weighting": "equal empirical prediction function",
            "deterministic_representative_rule": "first extracted group member",
            "structural_heterogeneity_warning": "Identical prediction functions may have structurally different members.",
        },
        "performance": metrics.to_dict(orient="records"),
        "instability": {
            "function_weighted_primary": _point_summary(function_points),
            "tree_weighted_sensitivity": _point_summary(tree_points),
        },
        "correctness": correctness,
        "feature_use": feature_summary,
        "runtime_and_memory": runtime,
    }
    _write_json(run_summary, condition_path / "condition_run_summary.json")
    _append_log(
        log_path,
        f"Condition complete: eligible={result.eligible_trees}, extracted={model_count}, functions={len(representatives)}.",
    )
    return run_summary


def _safe_rank_correlation(left: pd.Series, right: pd.Series) -> float | None:
    left_values = left.to_numpy(dtype=float)
    right_values = right.to_numpy(dtype=float)
    if np.array_equal(left_values, right_values):
        return 1.0
    if np.std(left_values) == 0.0 or np.std(right_values) == 0.0:
        return None
    return float(pd.Series(left_values).corr(pd.Series(right_values), method="spearman"))


def _feature_behavior(
    document: Mapping[str, Any], completed: Iterable[str]
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    original_parts: list[pd.DataFrame] = []
    family_parts: list[pd.DataFrame] = []
    completed_list = list(completed)
    for condition in completed_list:
        root = _condition_dir(document, condition)
        function_table = pd.read_csv(root / "feature_use_function_weighted.csv")
        original = function_table.loc[
            function_table["aggregation_level"] == "original",
            [
                "feature",
                "feature_family",
                "empirical_function_count_with_any_member_using_feature",
                "percentage_empirical_functions_with_any_member_using_feature",
                "empirical_function_count_with_representative_using_feature",
                "percentage_empirical_functions_with_representative_using_feature",
            ],
        ].copy()
        original.insert(0, "condition", condition)
        original_parts.append(original)

        family_raw = pd.read_csv(root / "feature_family_summary.csv")
        family = pd.DataFrame(
            {
                "condition": condition,
                "feature_family": family_raw["function_feature"].astype(str),
                "empirical_function_count_with_any_member_using_feature": family_raw[
                    "function_empirical_function_count_with_any_member_using_feature"
                ].astype(int),
                "percentage_empirical_functions_with_any_member_using_feature": family_raw[
                    "function_percentage_empirical_functions_with_any_member_using_feature"
                ].astype(float),
                "empirical_function_count_with_representative_using_feature": family_raw[
                    "function_empirical_function_count_with_representative_using_feature"
                ].astype(int),
                "percentage_empirical_functions_with_representative_using_feature": family_raw[
                    "function_percentage_empirical_functions_with_representative_using_feature"
                ].astype(float),
            }
        )
        family_parts.append(family)
    original_long = (
        pd.concat(original_parts, ignore_index=True) if original_parts else pd.DataFrame()
    )
    family_long = pd.concat(family_parts, ignore_index=True) if family_parts else pd.DataFrame()
    if original_long.empty:
        return original_long, family_long, {
            "status": "not_evaluable",
            "conditions": completed_list,
            "reason": "no completed condition feature tables",
        }

    value_column = "percentage_empirical_functions_with_representative_using_feature"
    pivot = original_long.pivot(index="feature", columns="condition", values=value_column)
    pivot = pivot.reindex(columns=completed_list).fillna(0.0).sort_index()
    rank_rows: list[dict[str, Any]] = []
    for index, condition_a in enumerate(completed_list):
        for condition_b in completed_list[index + 1 :]:
            rank_rows.append(
                {
                    "condition_a": condition_a,
                    "condition_b": condition_b,
                    "feature_union_count": len(pivot),
                    "spearman_rank_correlation_representative_feature_use": _safe_rank_correlation(
                        pivot[condition_a], pivot[condition_b]
                    ),
                }
            )
    used_everywhere = sorted(
        str(feature) for feature in pivot.index[(pivot > 0.0).all(axis=1)]
    )
    substantial_threshold = float(
        document["analysis"]["feature_use_substantial_change_percentage_points"]
    )
    ranges = pivot.max(axis=1) - pivot.min(axis=1)
    substantial = [
        {
            "feature": str(feature),
            "minimum_percentage": float(pivot.loc[feature].min()),
            "maximum_percentage": float(pivot.loc[feature].max()),
            "range_percentage_points": float(ranges.loc[feature]),
            "percentages_by_condition": {
                str(key): float(value) for key, value in pivot.loc[feature].items()
            },
        }
        for feature in ranges.sort_values(ascending=False).index
        if float(ranges.loc[feature]) >= substantial_threshold
    ]
    top_features = {
        condition: (
            original_long.loc[original_long["condition"] == condition]
            .sort_values([value_column, "feature"], ascending=[False, True], kind="stable")
            .head(10)
            .loc[:, ["feature", "feature_family", value_column]]
            .to_dict(orient="records")
        )
        for condition in completed_list
    }
    report = {
        "status": "complete",
        "conditions": completed_list,
        "primary_structural_summary": "deterministic representative member per empirical prediction function",
        "secondary_structural_summary": "any structurally distinct group member uses feature",
        "deterministic_representative_rule": "first extracted member of combined validation-test prediction signature",
        "structural_heterogeneity_warning": "Identical prediction functions may have structurally different members.",
        "rank_correlations": rank_rows,
        "features_appearing_in_every_completed_condition": used_everywhere,
        "substantial_change_definition": (
            f"representative occurrence range >= {substantial_threshold:g} percentage points"
        ),
        "features_with_substantial_training_history_change": substantial,
        "top_original_features_by_condition": top_features,
        "feature_family_occurrence": family_long.to_dict(orient="records"),
        "interpretation_warning": "Feature occurrence is descriptive, not causal or physical importance.",
    }
    return original_long, family_long, report


def _pilot_report_markdown(summary: Mapping[str, Any]) -> str:
    periods = summary["common_periods"]
    persistent = summary["persistent_instability"]
    lines = [
        "# Paper 2 temporal persistence feasibility pilot",
        "",
        f"## Classification: {summary['classification']}",
        "",
        "This report stops after the fixed common-period MHD 24 m pilot.",
        "",
        "## 1. Common validation and test periods",
        "",
        f"Validation: {periods['validation']['start']} to {periods['validation']['end']} ({periods['validation']['valid_supervised_dates']} valid supervised dates).",
        f"Test: {periods['test']['start']} to {periods['test']['end']} ({periods['test']['valid_supervised_dates']} valid supervised dates).",
        f"Common training cutoff: {periods['training_cutoff']}; strict purge: >{periods['purge_gap_days']} calendar days.",
        "",
        "## 2. Training-history readiness",
        "",
    ]
    for condition in summary["conditions"]:
        lines.append(
            f"- {condition['condition']}: {condition['status']} ({condition['training_samples']} training samples; {condition['binary_feature_count']} binary features)."
        )
    lines.extend(
        [
            "",
            "## 3. Baseline analysis",
            "",
            "| Training history | Model | Accuracy | Balanced accuracy | F1 | MCC | Confusion (TN/FP/FN/TP) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for condition, results in summary["baseline_results"].items():
        for result in results:
            lines.append(
                f"| `{condition}` | `{result['model']}` | {result['accuracy']:.3f} | "
                f"{result['balanced_accuracy']:.3f} | {result['f1']:.3f} | {result['mcc']:.3f} | "
                f"{result['true_negative']}/{result['false_positive']}/{result['false_negative']}/{result['true_positive']} |"
            )
    lines.extend(
        [
            "",
            "## 4–5. PRAXIS eligible sets and empirical functions",
            "",
            "| Training history | Min objective | Raw threshold | Formal bound | Internal bound | Internal represented | Formal eligible | Extracted | Scope | Empirical functions | Deduplication | Largest group |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
        ]
    )
    for condition, result in summary["completed_condition_results"].items():
        diagnostics = result["set_diagnostics"]
        functions = result["functional_equivalence"]
        lines.append(
            f"| `{condition}` | {diagnostics['minimum_objective']:.0f} | "
            f"{diagnostics['raw_tolerance_threshold']:.2f} | {diagnostics['formal_eligible_bound']} | "
            f"{diagnostics['praxis_internal_bound']} | {diagnostics['internal_represented_tree_count']} | "
            f"{diagnostics['formal_eligible_tree_count']} | {diagnostics['extracted_tree_count']} | "
            f"{diagnostics['complete_or_subset']} | {functions['empirical_prediction_function_count']} | "
            f"{functions['functional_deduplication_rate']:.3f} | {functions['largest_equivalence_group']} |"
        )
    lines.extend(
        [
            "",
            "Equal empirical-function weighting is primary; tree weighting is retained as a sensitivity analysis.",
            "",
            "| Training history | Vote weighting | Accuracy | Balanced accuracy | F1 | MCC |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for condition, result in summary["completed_condition_results"].items():
        for performance in result.get("performance", []):
            if performance["model"] not in {
                "rashomon_function_weighted_majority_vote",
                "rashomon_tree_weighted_majority_vote",
            }:
                continue
            weighting = (
                "function (primary)"
                if performance["model"] == "rashomon_function_weighted_majority_vote"
                else "tree (sensitivity)"
            )
            lines.append(
                f"| `{condition}` | {weighting} | {performance['accuracy']:.3f} | "
                f"{performance['balanced_accuracy']:.3f} | {performance['f1']:.3f} | "
                f"{performance['mcc']:.3f} |"
            )

    comparison = summary["training_history_comparison"]
    pairs = comparison.get("pairs", [])
    lines.extend(
        [
            "",
            "## 6. Instability correlations",
            "",
            f"{comparison['pair_count']} exactly date-aligned condition pairs were compared.",
            "",
            "| Pair | Spearman U | Pearson U | Mean absolute U difference | Maximum difference | Top-10% Jaccard | U > 0.50 Jaccard | Majority agreement |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for pair in pairs:
        lines.append(
            f"| `{pair['condition_a']}` / `{pair['condition_b']}` | "
            f"{pair['spearman_correlation_u']:.3f} | {pair['pearson_correlation_u']:.3f} | "
            f"{pair['mean_absolute_u_difference']:.3f} | {pair['maximum_absolute_u_difference']:.3f} | "
            f"{pair['top_fraction_jaccard']:.3f} | {pair['u_above_0_50_jaccard']:.3f} | "
            f"{pair['majority_prediction_agreement']:.3f} |"
        )
    if pairs:
        spearman_values = [pair["spearman_correlation_u"] for pair in pairs]
        pearson_values = [pair["pearson_correlation_u"] for pair in pairs]
        top_jaccard_values = [pair["top_fraction_jaccard"] for pair in pairs]
        lines.extend(
            [
                "",
                "Persistence is heterogeneous across training histories: "
                f"Spearman correlations range {min(spearman_values):.3f}–{max(spearman_values):.3f}, "
                f"Pearson correlations {min(pearson_values):.3f}–{max(pearson_values):.3f}, and "
                f"top-10% Jaccard overlap {min(top_jaccard_values):.3f}–{max(top_jaccard_values):.3f}.",
            ]
        )

    feature_behavior = summary["feature_behavior"]
    rank_rows = feature_behavior.get("rank_correlations", [])
    rank_values = [
        row["spearman_rank_correlation_representative_feature_use"]
        for row in rank_rows
    ]
    common_features = feature_behavior.get(
        "features_appearing_in_every_completed_condition", []
    )
    changed_features = feature_behavior.get(
        "features_with_substantial_training_history_change", []
    )
    top_by_condition = feature_behavior.get("top_original_features_by_condition", {})
    lines.extend(
        [
            "",
            "## 7. Persistent date classifications",
            "",
            f"Persistently stable: {persistent['persistently_stable_count']}; persistently unstable: {persistent['persistently_unstable_count']}; training-history sensitive: {persistent['training_history_sensitive_count']}.",
            "",
            "## 8. Unstable episodes",
            "",
            f"Detected {summary['unstable_episodes']['episode_count']} calendar-adjacent episodes and {summary['unstable_episodes']['cross_condition_overlap_count']} pairwise episode overlaps. Missing dates were not bridged.",
            "",
            "## 9. Feature behavior",
            "",
            "Original-feature and feature-family occurrence were compared using deterministic representatives, with any-member occurrence retained to expose structural heterogeneity within identical empirical functions.",
        ]
    )
    if rank_values:
        lines.append(
            f"Representative feature-use rank correlations range {min(rank_values):.3f}–{max(rank_values):.3f} across the six condition pairs."
        )
    if top_by_condition:
        lines.extend(["", "Top representative original feature by condition:", ""])
        for condition, features in top_by_condition.items():
            if features:
                top = features[0]
                lines.append(
                    f"- `{condition}`: `{top['feature']}` ({top['percentage_empirical_functions_with_representative_using_feature']:.1f}% of empirical functions)."
                )
    lines.extend(
        [
            "",
            f"{len(common_features)} original features appear in at least one representative empirical function in every condition.",
            f"{len(changed_features)} features meet the prespecified substantial-change rule: "
            + ", ".join(
                f"`{item['feature']}` ({item['range_percentage_points']:.1f} pp)"
                for item in changed_features
            )
            + ".",
            "Identical prediction functions may have structurally different members; feature occurrence is descriptive, not causal or physical importance.",
            "",
            "## 10. Computational cautions",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in summary["computational_cautions"])
    lines.extend(["", "## 11. Scientific limitations", ""])
    lines.extend(f"- {item}" for item in summary["scientific_limitations"])
    lines.extend(
        [
            "",
            "## 12. Stopping decision and next design step",
            "",
            summary["next_design_step"]["statement"],
            "",
            "No Pallas run, changing-test-period rolling origin, or regression extension was started.",
            "",
        ]
    )
    return "\n".join(lines)


def finalize_pilot(config_path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Finalize aligned temporal-persistence analyses and the post-pilot audit."""

    from .analysis import (
        compare_training_histories,
        cross_condition_episode_overlaps,
        detect_unstable_episodes,
        persistent_instability_by_date,
    )
    from .audit import build_audit, write_audit
    from .figures import create_diagnostic_figures

    document, _ = load_pilot_config(config_path)
    output_dir = Path(str(document["pilot"]["output_dir"]))
    _require_initial_audit(output_dir)
    prepare_summary = _load_json(output_dir / "prepare_summary.json")
    condition_records = {
        str(item["condition"]): item for item in prepare_summary["conditions"]
    }
    ready = [
        str(item["condition"]) for item in prepare_summary["conditions"] if item["ready"]
    ]
    not_ready = [
        str(item["condition"]) for item in prepare_summary["conditions"] if not item["ready"]
    ]
    run_summaries: dict[str, dict[str, Any]] = {}
    point_tables: dict[str, pd.DataFrame] = {}
    missing_ready_runs: list[str] = []
    for condition in ready:
        summary_path = _condition_dir(document, condition) / "condition_run_summary.json"
        if not summary_path.is_file():
            missing_ready_runs.append(condition)
            continue
        run_summary = _load_json(summary_path)
        if run_summary.get("status") != "COMPLETE":
            missing_ready_runs.append(condition)
            continue
        run_summaries[condition] = run_summary
        point_tables[condition] = _read_indexed_csv(
            _condition_dir(document, condition)
            / "test_point_instability_function_weighted.csv"
        )
    completed = list(run_summaries)

    if len(point_tables) >= 2:
        comparison_table, comparison_report = compare_training_histories(
            point_tables,
            top_fraction=float(document["analysis"]["top_unstable_fraction"]),
        )
    else:
        comparison_table = pd.DataFrame()
        comparison_report = {
            "date_alignment": "not_evaluable",
            "conditions": completed,
            "pair_count": 0,
            "pairs": [],
            "reason": "fewer than two completed ready conditions",
        }
    comparison_csv = output_dir / "training_history_comparison.csv"
    _assert_write_path(comparison_csv)
    comparison_table.to_csv(comparison_csv, index=False)
    _write_json(comparison_report, output_dir / "training_history_comparison.json")

    if point_tables:
        reference_index = next(iter(point_tables.values())).index
        matrix = pd.DataFrame(index=reference_index)
        matrix.index.name = "date"
        for condition, points in point_tables.items():
            if not points.index.equals(reference_index):
                raise DataValidationError("Common test instability dates do not align exactly.")
            matrix[f"instability_u__{condition}"] = points["instability_u"].astype(float)
        persistent = persistent_instability_by_date(point_tables)
    else:
        matrix = pd.DataFrame()
        matrix.index.name = "date"
        persistent = pd.DataFrame()
        persistent.index.name = "date"
    _save_indexed_csv(matrix, output_dir / "common_test_instability_matrix.csv")
    _save_indexed_csv(persistent, output_dir / "persistent_instability_by_date.csv")
    if persistent.empty:
        persistent_summary = {
            "ready_condition_count": 0,
            "persistently_stable_count": 0,
            "persistently_unstable_count": 0,
            "training_history_sensitive_count": 0,
            "persistently_stable_dates": [],
            "persistently_unstable_dates": [],
            "training_history_sensitive_dates": [],
        }
    else:
        classifications = persistent["descriptive_classification"].astype(str)
        persistent_summary = {
            "ready_condition_count": len(point_tables),
            "common_test_date_count": len(persistent),
            "continuous_values_primary": True,
            "threshold_rule": "U > 0.50",
            "persistently_stable_count": int((classifications == "persistently_stable").sum()),
            "persistently_unstable_count": int(
                (classifications == "persistently_unstable").sum()
            ),
            "training_history_sensitive_count": int(
                (classifications == "training_history_sensitive").sum()
            ),
            "persistently_stable_dates": [
                date.strftime("%Y-%m-%d")
                for date in persistent.index[classifications == "persistently_stable"]
            ],
            "persistently_unstable_dates": [
                date.strftime("%Y-%m-%d")
                for date in persistent.index[classifications == "persistently_unstable"]
            ],
            "training_history_sensitive_dates": [
                date.strftime("%Y-%m-%d")
                for date in persistent.index[classifications == "training_history_sensitive"]
            ],
        }
    _write_json(persistent_summary, output_dir / "persistent_instability_summary.json")

    episode_parts: list[pd.DataFrame] = []
    for condition, points in point_tables.items():
        context = _read_indexed_csv(
            _condition_dir(document, condition) / "features_test.csv"
        )
        episode_parts.append(detect_unstable_episodes(condition, points, context))
    episodes = (
        pd.concat(episode_parts, ignore_index=True)
        if episode_parts
        else pd.DataFrame(
            columns=[
                "condition",
                "episode_id",
                "start_date",
                "end_date",
                "calendar_duration_days",
                "valid_test_date_count",
                "mean_instability_u",
                "maximum_instability_u",
                "majority_error_rate",
                "mean_absolute_next_day_co2_change",
                "recent_rolling_variability",
                "recent_slope",
                "coverage_summary",
                "next_day_co2_change_source_column",
                "recent_rolling_variability_source_column",
                "recent_slope_source_column",
            ]
        )
    )
    overlap = cross_condition_episode_overlaps(episodes)
    episodes_path = output_dir / "unstable_episodes.csv"
    overlap_path = output_dir / "cross_condition_episode_overlap.csv"
    _assert_write_path(episodes_path)
    _assert_write_path(overlap_path)
    episodes.to_csv(episodes_path, index=False, date_format="%Y-%m-%d")
    overlap.to_csv(overlap_path, index=False, date_format="%Y-%m-%d")

    original_features, family_features, feature_report = _feature_behavior(
        document, completed
    )
    original_path = output_dir / "feature_behavior_across_conditions.csv"
    family_path = output_dir / "feature_family_use_by_condition.csv"
    _assert_write_path(original_path)
    _assert_write_path(family_path)
    original_features.to_csv(original_path, index=False)
    family_features.to_csv(family_path, index=False)
    _write_json(feature_report, output_dir / "feature_behavior_comparison.json")

    baseline_results = {
        condition: pd.read_csv(
            _condition_dir(document, condition) / "baseline_results.csv"
        ).to_dict(orient="records")
        for condition in ready
    }
    condition_summary_rows: list[dict[str, Any]] = []
    for condition, preparation in condition_records.items():
        run = run_summaries.get(condition)
        diagnostics = run["set_diagnostics"] if run else {}
        functions = run["functional_equivalence"] if run else {}
        condition_summary_rows.append(
            {
                "condition": condition,
                "ready": bool(preparation["ready"]),
                "status": preparation["status"] if run is None else run["status"],
                "training_samples": preparation["training_samples"],
                "binary_feature_count": preparation["binary_feature_count"],
                "formal_eligible_tree_count": diagnostics.get("formal_eligible_tree_count"),
                "extracted_tree_count": diagnostics.get("extracted_tree_count"),
                "empirical_prediction_function_count": functions.get(
                    "empirical_prediction_function_count"
                ),
                "complete_or_subset": diagnostics.get("complete_or_subset"),
            }
        )
    condition_summary = pd.DataFrame(condition_summary_rows)
    summary_path = output_dir / "condition_summary.csv"
    _assert_write_path(summary_path)
    condition_summary.to_csv(summary_path, index=False)

    figure_paths = create_diagnostic_figures(
        output_dir,
        point_tables,
        comparison_table,
        persistent,
        episodes,
        condition_summary,
        family_features,
    )

    correctness_failures = [
        condition
        for condition, run in run_summaries.items()
        if run.get("correctness", {}).get("status") != "passed"
    ]
    if not ready:
        classification = "TEMPORAL PERSISTENCE PILOT NOT READY"
    elif missing_ready_runs or correctness_failures:
        classification = "TEMPORAL PERSISTENCE PILOT FAILED"
    else:
        cautions_present = bool(
            not_ready
            or any(
                run["set_diagnostics"]["complete_or_subset"] == "subset"
                for run in run_summaries.values()
            )
        )
        classification = (
            "TEMPORAL PERSISTENCE PILOT SUCCESSFUL WITH CAUTIONS"
            if cautions_present
            else "TEMPORAL PERSISTENCE PILOT SUCCESSFUL"
        )
    computational_cautions = [
        "PRAXIS runtime and memory can grow materially with the number of training rows and condition-specific binary features.",
        "ru_maxrss is a process-lifetime peak; tracemalloc does not include native PRAXIS allocations.",
    ]
    test_verification_path = output_dir / "test_verification.json"
    test_verification = (
        _load_json(test_verification_path)
        if test_verification_path.is_file()
        else {"status": "not_recorded"}
    )
    if test_verification.get("status") == "partial_due_to_absent_paper1_artifacts":
        computational_cautions.append(
            "Fifty legacy artifact-lock tests could not be executed because their ignored "
            "Paper 1 inputs/outputs are absent; 29 runnable legacy tests and all 15 "
            "Paper 2 tests passed. No Paper 1 artifact was restored or regenerated."
        )
    if any(
        run["set_diagnostics"]["complete_or_subset"] == "subset"
        for run in run_summaries.values()
    ):
        computational_cautions.append(
            "At least one condition is subset-based; its votes describe deterministic distributed eligible indices rather than a uniform complete-set distribution."
        )
    scientific_limitations = [
        "This feasibility pilot evaluates one MHD 24 m series and one fixed common validation/test period.",
        "Results apply only to the locked next-day direction target, frozen feature definitions, and depth-3 sparse trees.",
        "Empirical function equivalence is defined only on the finite common validation and test dates.",
        "Training histories are nested and test dates are serially dependent; pairwise statistics are descriptive, not independent-sample inference.",
        "Episode context and feature occurrence are descriptive and support no causal atmospheric claim.",
    ]
    extension_ready = classification.startswith("TEMPORAL PERSISTENCE PILOT SUCCESSFUL")
    next_step = {
        "extend_to_pallas": extension_ready,
        "extend_to_changing_test_period_rolling_origins": extension_ready,
        "regression_extension_authorized": False,
        "statement": (
            "The design is suitable for a separately authorized Pallas replication and then changing-test-period rolling origins, subject to review of this pilot's cautions; regression PRAXIS remains out of scope."
            if extension_ready
            else "Do not extend the design until the MHD 24 m readiness or correctness failures are resolved."
        ),
    }

    freeze_preview = build_audit("final")
    if freeze_preview["summary"]["pilot_gate"] != "pass":
        classification = "TEMPORAL PERSISTENCE PILOT FAILED"
    summary = {
        "classification": classification,
        "stopped_after_mhd_24m_common_period_pilot": True,
        "common_periods": prepare_summary["common_period_definition"],
        "conditions": list(condition_records.values()),
        "ready_conditions": ready,
        "not_ready_conditions": not_ready,
        "missing_ready_condition_runs": missing_ready_runs,
        "baseline_results": baseline_results,
        "completed_condition_results": run_summaries,
        "training_history_comparison": comparison_report,
        "persistent_instability": persistent_summary,
        "unstable_episodes": {
            "episode_count": len(episodes),
            "cross_condition_overlap_count": len(overlap),
            "causal_claims_made": False,
        },
        "feature_behavior": feature_report,
        "test_verification": test_verification,
        "diagnostic_figures": figure_paths,
        "computational_cautions": computational_cautions,
        "scientific_limitations": scientific_limitations,
        "next_design_step": next_step,
        "paper1_freeze_final_audit": {
            "path": "outputs/paper2_temporal/paper1_freeze_audit.json",
            "preview_gate": freeze_preview["summary"]["pilot_gate"],
            "written_last": True,
        },
        "prohibited_extensions_executed": {
            "additional_station": False,
            "changing_test_period_rolling_origin": False,
            "regression_praxis": False,
        },
    }
    _write_json(summary, output_dir / "pilot_summary.json")
    report_path = output_dir / "pilot_report.md"
    _assert_write_path(report_path)
    report_path.write_text(_pilot_report_markdown(summary), encoding="utf-8")

    # Nothing may write after this call: the final inventory and frozen-artifact
    # comparison must describe the completed pilot exactly.
    write_audit("final")
    return summary


__all__ = [
    "DEFAULT_CONFIG",
    "finalize_pilot",
    "load_pilot_config",
    "prepare_pilot",
    "run_praxis_condition",
]
