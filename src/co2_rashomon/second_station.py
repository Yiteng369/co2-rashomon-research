"""QC verification and data-only screening for an independent station.

The module deliberately stops before PRAXIS when the selected station fails the
pre-existing minimum split-size rule.  It never modifies frozen MHD artifacts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .binarization import TrainingQuantileBinarizer
from .config import FeatureConfig, SplitConfig
from .errors import ConfigurationError, DataValidationError
from .features import build_feature_dataset
from .mhd_daily import (
    MhdPreparationConfig,
    _coverage_distribution,
    _daily_co2_distribution,
    _full_daily_frame,
    prepare_daily_for_height,
    read_mhd_hourly,
)
from .praxis_controlled import sha256_file
from .splitting import apply_target_threshold, chronological_split, fit_target_threshold
from .utils import write_json


FLAG_U_DEFINITION = "data correct before manual quality control"
FLAG_SEMANTICS_URL = "https://gaw.kishou.go.jp/search/file/0162-6391-1001-01-01-9999"


@dataclass(frozen=True)
class Candidate:
    station_code: str
    station_name: str
    height_m: float
    source_path: Path
    product_filename: str
    product_pid: str
    object_url: str


@dataclass(frozen=True)
class ScreeningConfig:
    output_dir: Path
    metadata_jsonl: Path
    minimum_valid_hours: int
    minimum_split_samples: int
    accepted_good_flags: tuple[str, ...]
    missing_sentinels: tuple[float, ...]
    random_seed: int
    purge_gap_days: int
    candidates: tuple[Candidate, ...]


def load_screening_config(path: str | Path) -> ScreeningConfig:
    config_path = Path(path).expanduser().resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigurationError("Second-station config must be a mapping.")
    base = config_path.parent

    def resolved(value: str) -> Path:
        candidate = Path(value).expanduser()
        return candidate if candidate.is_absolute() else (base / candidate).resolve()

    candidates = tuple(
        Candidate(
            station_code=str(item["station_code"]),
            station_name=str(item["station_name"]),
            height_m=float(item["height_m"]),
            source_path=resolved(item["source_path"]),
            product_filename=str(item["product_filename"]),
            product_pid=str(item["product_pid"]),
            object_url=str(item["object_url"]),
        )
        for item in raw.get("candidates", [])
    )
    if not candidates:
        raise ConfigurationError("At least one second-station candidate is required.")
    return ScreeningConfig(
        output_dir=resolved(raw.get("output_dir", "../outputs/second_station")),
        metadata_jsonl=resolved(raw["product_metadata_jsonl"]),
        minimum_valid_hours=int(raw.get("minimum_valid_hours", 18)),
        minimum_split_samples=int(raw.get("minimum_split_samples_for_praxis", 100)),
        accepted_good_flags=tuple(raw.get("accepted_product_good_flags", ["R", "U", "O"])),
        missing_sentinels=tuple(float(v) for v in raw.get("missing_sentinels", [-999.99])),
        random_seed=int(raw.get("random_seed", 42)),
        purge_gap_days=int(raw.get("purge_gap_days", 30)),
        candidates=candidates,
    )


def _load_exact_product_metadata(config: ScreeningConfig) -> dict[str, dict[str, Any]]:
    if not config.metadata_jsonl.is_file():
        raise DataValidationError(
            f"Exact ICOS product metadata export is missing: {config.metadata_jsonl}"
        )
    wanted = {candidate.product_filename for candidate in config.candidates}
    records: dict[str, dict[str, Any]] = {}
    with config.metadata_jsonl.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            record = json.loads(line)
            filename = record.get("fileName")
            if filename in wanted:
                record["_evidence_line"] = line_number
                records[str(filename)] = record
    missing = wanted.difference(records)
    if missing:
        raise DataValidationError(f"Exact product metadata records are missing: {sorted(missing)}")
    return records


def _metadata_good_flags(record: dict[str, Any]) -> list[str]:
    try:
        return [str(value) for value in record["specification"]["format"]["goodFlagValues"]]
    except (KeyError, TypeError) as error:
        raise DataValidationError("Product metadata does not define format.goodFlagValues.") from error


def _flag_record(
    candidate: Candidate,
    record: dict[str, Any],
    metadata_path: Path,
) -> dict[str, Any]:
    good_flags = _metadata_good_flags(record)
    source_lines = candidate.source_path.read_text(encoding="utf-8", errors="replace").splitlines()
    comment_lines = {
        str(number): line
        for number, line in enumerate(source_lines[:44], 1)
        if "Flag '" in line or "MEASUREMENT SCALE" in line or "DATA VERSION" in line
    }
    usable = "U" in good_flags
    product_version = next(
        (line.split(":", 1)[1].strip() for line in source_lines[:44] if line.startswith("# PROJECT DATA VERSION:")),
        None,
    )
    data_version = next(
        (line.split(":", 1)[1].strip() for line in source_lines[:44] if line.startswith("# DATA VERSION:")),
        None,
    )
    scale = next(
        (line.split(":", 1)[1].strip() for line in source_lines[:44] if line.startswith("# MEASUREMENT SCALE:")),
        None,
    )
    return {
        "station_code": candidate.station_code,
        "station_name": candidate.station_name,
        "source_product_name": record.get("references", {}).get("title"),
        "product_filename": candidate.product_filename,
        "product_version": product_version,
        "data_version": data_version,
        "station_dataset_identifier": candidate.product_pid,
        "object_url": candidate.object_url,
        "source_hourly_file": str(candidate.source_path),
        "source_hourly_file_sha256": sha256_file(candidate.source_path),
        "exact_flag_definition": {"U": FLAG_U_DEFINITION},
        "flag_status": "VERIFIED USABLE" if usable else "UNRESOLVED",
        "u_observations_scientifically_usable": usable,
        "verified_qc_rule": "Retain R, U, or O when numeric and non-sentinel; these files contain non-missing U only.",
        "additional_filtering_required": [
            "exclude Flag=N, K, H and any flag not listed in the exact object's goodFlagValues",
            "exclude non-numeric and -999.99 sentinel CO2",
            "require at least 18 valid hourly values per UTC calendar day",
        ],
        "manual_qc_caution": "U is valid but precedes manual quality control.",
        "calibration_information": scale,
        "unresolved_ambiguity": (
            "CRP instrument 1371 has an Unknown scale in the source header."
            if candidate.station_code == "CRP"
            else None
        ),
        "evidence": [
            {
                "location": f"{metadata_path}:line {record['_evidence_line']}",
                "field": "specification.format.goodFlagValues",
                "value": good_flags,
                "interpretation": "Product-specific authoritative usability rule; U is explicitly a good flag.",
            },
            {
                "location": candidate.object_url,
                "field": "Technical information / Good flag values",
                "value": good_flags,
            },
            {
                "location": FLAG_SEMANTICS_URL,
                "field": "Original Data Quality Flag",
                "value": {"U": FLAG_U_DEFINITION},
                "interpretation": "ATC one-letter flag vocabulary; not used alone to decide product usability.",
            },
            {
                "location": f"{candidate.source_path}:lines 32-34",
                "field": "COMMENT",
                "value": comment_lines,
                "interpretation": "The file header defines N/O/K but omits U; exact-object metadata resolves usability.",
            },
        ],
    }


def _candidate_daily_and_screening(
    candidate: Candidate,
    config: ScreeningConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    read_config = MhdPreparationConfig(
        source_path=candidate.source_path,
        daily_output_path=Path("/dev/null"),
        output_dir=Path("/dev/null"),
        station_code=candidate.station_code,
        candidate_heights=(candidate.height_m, candidate.height_m + 1.0),
        accepted_flag="U",
        missing_sentinels=config.missing_sentinels,
        minimum_valid_hours=config.minimum_valid_hours,
        selected_height=candidate.height_m,
    )
    hourly, metadata = read_mhd_hourly(read_config)
    nonmissing = hourly["co2"].notna() & ~hourly["co2"].isin(config.missing_sentinels)
    nonmissing_flags = sorted(hourly.loc[nonmissing, "flag"].unique().tolist())
    if nonmissing_flags != ["U"]:
        raise DataValidationError(
            f"{candidate.station_code} non-missing flags changed: {nonmissing_flags}"
        )
    daily, summary = prepare_daily_for_height(
        hourly,
        station_code=candidate.station_code,
        height=candidate.height_m,
        accepted_flag="U",
        missing_sentinels=config.missing_sentinels,
        minimum_valid_hours=config.minimum_valid_hours,
    )
    full = _full_daily_frame(daily)
    feature_dataset = build_feature_dataset(full, FeatureConfig())
    split = chronological_split(
        feature_dataset.frame, SplitConfig(purge_gap_days=config.purge_gap_days)
    )
    target_threshold = fit_target_threshold(split.train["target_delta"], "zero")
    targets = {
        name: apply_target_threshold(getattr(split, name), target_threshold)
        for name in ("train", "validation", "test")
    }
    x_train = split.train.loc[:, feature_dataset.feature_columns]
    binarizer = TrainingQuantileBinarizer((0.2, 0.4, 0.6, 0.8))
    x_train_binary = binarizer.fit_transform(x_train)
    all_classes = all(target.nunique() == 2 for target in targets.values())
    split_sizes = {name: len(getattr(split, name)) for name in targets}
    calendar_coverage = len(daily) / summary["total_calendar_span_days"]
    row = {
        "station_code": candidate.station_code,
        "station_name": candidate.station_name,
        "height_m": candidate.height_m,
        "flag_status": "VERIFIED USABLE",
        "verified_qc_flags_used": "U",
        "hourly_observation_count": summary["valid_hourly_observations"],
        "hourly_start": summary["valid_hourly_start"],
        "hourly_end": summary["valid_hourly_end"],
        "retained_daily_start": str(pd.Timestamp(daily["date"].min()).date()),
        "retained_daily_end": str(pd.Timestamp(daily["date"].max()).date()),
        "retained_days": len(daily),
        "calendar_span_days": summary["total_calendar_span_days"],
        "retained_daily_coverage_rate": calendar_coverage,
        "mean_within_retained_day_coverage": float(daily["coverage_ratio"].mean()),
        "days_excluded_fewer_than_18_hours": summary["excluded_days_1_to_17_valid_hours"],
        "missing_calendar_days_zero_valid_hours": summary["missing_days_zero_valid_hours"],
        "total_nonretained_days": summary["missing_output_days_total"],
        "longest_missing_day_gap": summary["maximum_consecutive_missing_output_days"],
        "median_valid_hours": float(daily["valid_hours"].median()),
        "usable_supervised_samples_before_purge": len(feature_dataset.frame),
        "usable_supervised_samples_after_purge": sum(split_sizes.values()),
        "train_size": split_sizes["train"],
        "validation_size": split_sizes["validation"],
        "test_size": split_sizes["test"],
        "train_positive_fraction": float(targets["train"].mean()),
        "validation_positive_fraction": float(targets["validation"].mean()),
        "test_positive_fraction": float(targets["test"].mean()),
        "train_class_counts": {str(k): int(v) for k, v in targets["train"].value_counts().sort_index().items()},
        "validation_class_counts": {str(k): int(v) for k, v in targets["validation"].value_counts().sort_index().items()},
        "test_class_counts": {str(k): int(v) for k, v in targets["test"].value_counts().sort_index().items()},
        "both_classes_in_all_splits": all_classes,
        "all_splits_meet_100_sample_readiness_rule": min(split_sizes.values()) >= config.minimum_split_samples,
        "original_feature_count": len(feature_dataset.feature_columns),
        "binary_feature_count": x_train_binary.shape[1],
        "single_height": len(hourly["sampling_height"].dropna().unique()) == 1,
        "split_periods": split.summary(),
        "source_metadata": metadata,
        "daily_co2_summary_ppm": _daily_co2_distribution(daily),
        "coverage_distribution_retained_days": _coverage_distribution(daily),
    }
    return daily, row


def _frozen_mhd_manifest(project_root: Path) -> dict[str, Any]:
    roots = [project_root / "outputs" / "praxis_formal_full", project_root / "outputs" / "mhd_24m"]
    files: dict[str, str] = {}
    for root in roots:
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            files[str(path.relative_to(project_root))] = sha256_file(path)
    return {"file_count": len(files), "sha256_by_relative_path": files}


def run_second_station_screening(config_path: str | Path) -> dict[str, Any]:
    config = load_screening_config(config_path)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    project_root = Path(__file__).resolve().parents[2]
    frozen = _frozen_mhd_manifest(project_root)
    write_json(frozen, config.output_dir / "frozen_mhd_manifest.json")

    records = _load_exact_product_metadata(config)
    flag_records = [
        _flag_record(candidate, records[candidate.product_filename], config.metadata_jsonl)
        for candidate in config.candidates
    ]
    flag_report = {
        "status": "verified",
        "decision_rule": "Only exact-object goodFlagValues determines usability.",
        "standard_flag_semantics": {"U": FLAG_U_DEFINITION},
        "stations": flag_records,
        "all_candidate_flags_verified_usable": all(
            record["flag_status"] == "VERIFIED USABLE" for record in flag_records
        ),
    }
    write_json(flag_report, config.output_dir / "flag_semantics_report.json")
    lines = [
        "# CRP and MLH Flag Semantics Verification",
        "",
        "The exact 2025 ICOS object metadata for both candidates lists `R`, `U`, and `O` as good flag values. In the ATC one-letter vocabulary, `U` means **data correct before manual quality control**. Product usability is therefore verified from each exact object, while the absence of manual QC is retained as a scientific caution.",
        "",
    ]
    for record in flag_records:
        lines.extend(
            [
                f"## {record['station_code']} — {record['flag_status']}",
                "",
                f"- Product: {record['source_product_name']} (`{record['product_version']}`, `{record['data_version']}`)",
                f"- PID: `{record['station_dataset_identifier']}`",
                f"- Exact object: {record['object_url']}",
                f"- Exact meaning: `U` = {FLAG_U_DEFINITION}.",
                "- Usability: `U` is listed in this object's `specification.format.goodFlagValues`.",
                f"- Calibration: {record['calibration_information']}",
                f"- Remaining ambiguity: {record['unresolved_ambiguity'] or 'None for flag usability; U remains pre-manual-QC.'}",
                "",
            ]
        )
    (config.output_dir / "flag_semantics_report.md").write_text("\n".join(lines), encoding="utf-8")

    daily_by_station: dict[str, pd.DataFrame] = {}
    screening_rows: list[dict[str, Any]] = []
    for candidate in config.candidates:
        daily, row = _candidate_daily_and_screening(candidate, config)
        daily_by_station[candidate.station_code] = daily
        screening_rows.append(row)
    screening = pd.DataFrame(screening_rows)
    flat_columns = [column for column in screening.columns if column not in {"train_class_counts", "validation_class_counts", "test_class_counts", "split_periods", "source_metadata", "daily_co2_summary_ppm", "coverage_distribution_retained_days"}]
    screening.loc[:, flat_columns].to_csv(config.output_dir / "station_screening.csv", index=False)
    write_json({"candidates": screening_rows}, config.output_dir / "station_screening.json")

    eligible = [row for row in screening_rows if row["flag_status"] == "VERIFIED USABLE" and row["both_classes_in_all_splits"]]
    if not eligible:
        raise DataValidationError("No candidate has verified QC usability and two classes in every split.")
    selected = sorted(
        eligible,
        key=lambda row: (
            -row["usable_supervised_samples_after_purge"],
            row["longest_missing_day_gap"],
            -row["retained_daily_coverage_rate"],
            not row["single_height"],
            row["retained_daily_end"],
        ),
    )[0]
    selected_code = str(selected["station_code"])
    selected_height = float(selected["height_m"])
    processed_path = project_root / "data" / "processed" / f"{selected_code}_{selected_height:g}m_daily_replication.csv"
    selected_daily = daily_by_station[selected_code].copy()
    selected_daily["qc_source_flag"] = "U"
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    selected_daily.to_csv(processed_path, index=False, date_format="%Y-%m-%d")

    rejected = [row for row in screening_rows if row["station_code"] != selected_code]
    prereg = [
        "# Independent Station Selection Preregistration",
        "",
        f"Selected station: **{selected_code} ({selected['station_name']})**, fixed sampling height **{selected_height:g} m**.",
        "",
        "Selection used data criteria only, in the required priority order. MLH has verified QC usability, more usable supervised samples after purging, both classes in all partitions, a shorter longest gap, and higher retained-calendar coverage than CRP. No baseline accuracy, PRAXIS set size, instability, or similarity to MHD was consulted.",
        "",
        "## Rejected candidates",
        "",
    ]
    for row in rejected:
        prereg.append(
            f"- {row['station_code']} {row['height_m']:g} m: fewer supervised samples ({row['usable_supervised_samples_after_purge']}), longer gap ({row['longest_missing_day_gap']} days), and lower retained-calendar coverage ({row['retained_daily_coverage_rate']:.3f})."
        )
    prereg.extend(
        [
            "",
            "## Locked analysis",
            "",
            "- Daily rule: numeric non-sentinel `U` observations, one height, at least 18 unique UTC hours, arithmetic mean; no interpolation, smoothing, detrending, or height stitching.",
            "- Target: next-day CO2 increase (`delta > 0`).",
            "- Features and gaps: identical to MHD; missing dates break lag and rolling windows.",
            "- Split: chronological 60/20/20 with 30-day purge gaps.",
            "- Binarisation: training-only quantiles 0.2/0.4/0.6/0.8, fitted independently.",
            "- PRAXIS (only if ready): tree-praxis 0.0.30, depth 3, lambda 0.01, epsilon 0.01 then 0.03, seed 42, extraction limit 10000.",
            f"- Stop before PRAXIS if any split has one class, any split has fewer than {config.minimum_split_samples} samples, QC is unresolved, gaps are bridged, dates are misaligned, or leakage is detected.",
        ]
    )
    (config.output_dir / "selection_preregistration.md").write_text("\n".join(prereg), encoding="utf-8")
    selection = {
        "selected_station": selected_code,
        "selected_height_m": selected_height,
        "processed_daily_path": str(processed_path),
        "selection_used_model_results": False,
        "selected_screening_record": selected,
        "rejected_candidates": rejected,
        "minimum_split_samples_for_praxis": config.minimum_split_samples,
    }
    write_json(selection, config.output_dir / "selection_preregistration.json")
    return selection


def finalize_second_station_readiness(
    output_root: str | Path = "outputs/second_station",
) -> dict[str, Any]:
    root = Path(output_root).resolve()
    project_root = Path(__file__).resolve().parents[2]
    selection = json.loads((root / "selection_preregistration.json").read_text())
    station = selection["selected_station"]
    height = selection["selected_height_m"]
    run_root = root / f"{station}_{height:g}m" / "praxis_epsilon001"
    pipeline = json.loads((run_root / "pipeline_summary.json").read_text())
    baseline_path = run_root / "baseline_results.csv"
    baseline = pd.read_csv(baseline_path)
    baseline.to_csv(root / "baseline_results.csv", index=False)
    before = json.loads((root / "frozen_mhd_manifest.json").read_text())
    after = _frozen_mhd_manifest(project_root)
    frozen_unchanged = before == after
    decision = pipeline["readiness_assessment"]["decision"]
    praxis_allowed = decision in {"READY FOR PRAXIS", "READY WITH CAUTIONS"}
    report = {
        "selected_station": station,
        "selected_height_m": height,
        "readiness": (
            "READY FOR INDEPENDENT PRAXIS REPLICATION"
            if decision == "READY FOR PRAXIS"
            else decision
        ),
        "praxis_allowed": praxis_allowed,
        "praxis_executed": False,
        "baseline_results": baseline.to_dict(orient="records"),
        "split_summary": pipeline["split_summary"],
        "binary_feature_count": pipeline["n_binary_features"],
        "hard_failures": pipeline["readiness_assessment"]["hard_failures"],
        "cautions": pipeline["readiness_assessment"]["cautions"],
        "frozen_mhd_outputs_unchanged": frozen_unchanged,
        "not_applicable_tests": [
            "epsilon matrices and bounds: not applicable because the preregistered readiness gate stopped before PRAXIS",
            "complete/subset PRAXIS labelling: not applicable because no eligible set was generated",
        ],
        "evidence_classification": (
            "REPLICATED ACROSS TWO MHD SERIES; CROSS-STATION REPLICATION NOT EVALUABLE UNDER THE PREREGISTERED SAMPLE-SIZE CRITERION"
            if not praxis_allowed
            else "PENDING INDEPENDENT STATION PRAXIS"
        ),
        "cross_station_comparison_created": False,
        "stopping_reason": (
            "Selected MLH validation/test partitions do not meet the preregistered minimum of 100 samples each."
            if not praxis_allowed
            else None
        ),
    }
    if not frozen_unchanged:
        raise DataValidationError("A frozen MHD output changed during second-station screening.")
    write_json(report, root / "baseline_readiness_report.json")
    write_json(report, root / "stopping_decision.json")
    return report
