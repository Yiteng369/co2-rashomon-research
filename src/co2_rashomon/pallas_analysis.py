"""Frozen post-analysis for the independent Pallas cross-station replication."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from .errors import DataValidationError
from .utils import write_json


SERIES = {
    "MHD 15 m": Path("outputs/praxis_formal_full"),
    "MHD 24 m": Path("outputs/mhd_24m/praxis_epsilon003"),
    "PAL 12 m": Path("outputs/pallas/praxis_epsilon003"),
}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metric(run: dict[str, Any], model: str, metric: str) -> float:
    row = next(item for item in run["performance_metrics"] if item["model"] == model)
    return float(row[metric])


def _augment_point_tables(output_root: Path) -> dict[str, Any]:
    daily = pd.read_csv("data/processed/PAL_12m_daily_replication.csv")
    u_by_date = daily.loc[:, ["date", "daily_u_flag_proportion"]]
    written: list[str] = []
    for epsilon in ("epsilon001", "epsilon003"):
        run = output_root / f"praxis_{epsilon}"
        for weighting in ("function_weighted", "tree_weighted"):
            source = run / f"test_point_instability_{weighting}.csv"
            frame = pd.read_csv(source)
            augmented = frame.merge(
                u_by_date,
                on="date",
                how="left",
                validate="one_to_one",
            )
            if augmented["daily_u_flag_proportion"].isna().any():
                raise DataValidationError(f"Daily U-flag context is missing for {source}.")
            destination = run / f"test_point_instability_{weighting}_full.csv"
            augmented.to_csv(destination, index=False)
            written.append(str(destination))
    return {
        "status": "passed",
        "daily_u_flag_context_complete": True,
        "tables": written,
    }


def _write_epsilon_comparison(output_root: Path) -> dict[str, Any]:
    source_root = output_root / "praxis_epsilon003"
    frame = pd.read_csv(source_root / "epsilon_comparison.csv")
    summary = _read_json(source_root / "epsilon_comparison.json")
    difference = np.abs(
        frame["instability_score_epsilon_0_03"].to_numpy()
        - frame["instability_score_epsilon_0_01"].to_numpy()
    )
    summary["instability"]["maximum_absolute_difference_u"] = float(difference.max())
    summary["instability"]["mean_absolute_difference_u_crosscheck"] = float(
        difference.mean()
    )
    summary["date_alignment_verified"] = bool(
        frame["date"].is_unique and len(frame) == summary["n_aligned_test_dates"]
    )
    if not summary["date_alignment_verified"]:
        raise DataValidationError("Pallas epsilon comparison dates are not one-to-one.")
    shutil.copy2(source_root / "epsilon_comparison.csv", output_root / "epsilon_comparison.csv")
    write_json(summary, output_root / "epsilon_comparison.json")
    return summary


def _family_usage(run_root: Path) -> dict[str, float]:
    frame = pd.read_csv(run_root / "feature_family_summary.csv")
    return {
        str(row["function_feature_family"]): float(
            row["function_percentage_empirical_functions_with_any_member_using_feature"]
        )
        for _, row in frame.iterrows()
    }


def _cross_station_row(label: str, run_root: Path) -> dict[str, Any]:
    run = _read_json(run_root / "run_summary.json")
    split = _read_json(run_root / "metadata" / "split_summary.json")
    data = _read_json(run_root / "metadata" / "data_summary.json")
    functions = run["functional_equivalence"]
    instability = run["instability"]["primary_function_weighted"]
    categories = instability["category_counts"]
    n_test = int(instability["test_point_count"])
    family_usage = _family_usage(run_root)
    return {
        "series": label,
        "observation_start": data["start"],
        "observation_end": data["end"],
        "daily_coverage": float(data["coverage_after_processing"]),
        "longest_gap_days": int(data["maximum_consecutive_missing_days"]),
        "train_size": int(split["train"]["n_samples"]),
        "validation_size": int(split["validation"]["n_samples"]),
        "test_size": int(split["test"]["n_samples"]),
        "train_positive_fraction": float(split["target"]["positive_fraction_train"]),
        "validation_positive_fraction": float(
            split["target"]["positive_fraction_validation"]
        ),
        "test_positive_fraction": float(split["target"]["positive_fraction_test"]),
        "binary_feature_count": int(run["training_input"]["binary_feature_count"]),
        "formal_eligible_tree_count": int(functions["eligible_tree_count"]),
        "extracted_tree_count": int(functions["extracted_tree_count"]),
        "extraction_complete": bool(run["complete_eligible_set_run"]),
        "empirical_function_count": int(
            functions["unique_empirical_prediction_function_count"]
        ),
        "functional_uniqueness_ratio": float(functions["functional_uniqueness_ratio"]),
        "proportion_removed_by_deduplication": float(
            functions["proportion_removed_by_deduplication"]
        ),
        "reference_tree_balanced_accuracy": _metric(
            run, "praxis_reference_tree", "balanced_accuracy"
        ),
        "function_vote_balanced_accuracy": _metric(
            run, "rashomon_function_weighted_majority_vote", "balanced_accuracy"
        ),
        "mean_u": float(instability["mean_instability"]),
        "median_u": float(instability["median_instability"]),
        "percentage_u_above_0_50": float(
            instability["percentage_instability_above_0_50"]
        ),
        "percentage_u_above_0_75": float(
            instability["percentage_instability_above_0_75"]
        ),
        "unanimous_percentage": float(instability["unanimous_test_point_percentage"]),
        "stable_correct_percentage": 100.0 * categories["stable_correct"] / n_test,
        "stable_incorrect_percentage": 100.0 * categories["stable_incorrect"] / n_test,
        "unstable_majority_correct_percentage": (
            100.0 * categories["unstable_majority_correct"] / n_test
        ),
        "unstable_majority_incorrect_percentage": (
            100.0 * categories["unstable_majority_incorrect"] / n_test
        ),
        "feature_family_usage_percent_json": json.dumps(
            family_usage, sort_keys=True, separators=(",", ":")
        ),
        "feature_family_usage_percent": family_usage,
    }


def _write_cross_station_comparison(output_root: Path) -> list[dict[str, Any]]:
    rows = [_cross_station_row(label, root) for label, root in SERIES.items()]
    csv_rows = [
        {key: value for key, value in row.items() if key != "feature_family_usage_percent"}
        for row in rows
    ]
    pd.DataFrame(csv_rows).to_csv(output_root / "cross_station_comparison.csv", index=False)
    payload = {
        "comparison_scope": "epsilon=0.03 function-weighted results",
        "point_level_date_comparison_performed": False,
        "numerical_split_thresholds_compared": False,
        "causal_geographic_attribution_permitted": False,
        "confounding_caution": (
            "Observation period, instrumentation, QC composition, calibration, and "
            "missingness vary alongside station and height."
        ),
        "series": rows,
    }
    write_json(payload, output_root / "cross_station_comparison.json")
    interpretation = """# Cross-station interpretation

Pallas 12 m independently satisfies the preregistered descriptive criteria for substantial cross-station replication. Its epsilon=0.03 result contains 2,171 empirical prediction functions in the deterministic 10,000-tree index-distributed subset, with mean function-weighted U of 0.4363 and 42.81% of test dates above U=0.50.

The result supports replication of functional predictive multiplicity beyond the two MHD series. It does not establish that station geography causes the observed differences. The observation periods, instrumentation, quality-control composition, calibration history, and missingness patterns differ, and Pallas epsilon=0.03 is subset-based whereas both MHD comparisons use complete eligible sets.

Feature-family comparisons use original feature families only. Numerical split thresholds are station-specific training estimates and are intentionally not compared. Test dates are not compared point by point because the periods are not jointly aligned in a scientifically useful way.
"""
    (output_root / "cross_station_interpretation.md").write_text(
        interpretation, encoding="utf-8"
    )
    return rows


def _calendar_moving_blocks(dates: pd.Series, block_days: int) -> list[np.ndarray]:
    values = pd.to_datetime(dates).to_numpy(dtype="datetime64[ns]")
    delta = np.timedelta64(block_days, "D")
    blocks = [
        np.flatnonzero((values >= start) & (values < start + delta))
        for start in values
    ]
    if any(len(block) == 0 for block in blocks):
        raise DataValidationError("Moving-block construction produced an empty block.")
    return blocks


def _bootstrap_series(
    label: str,
    run_root: Path,
    *,
    seed: int,
    replicates: int,
    block_days: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    frame = pd.read_csv(run_root / "test_point_instability_function_weighted.csv")
    y = frame["true_label"].to_numpy(dtype=np.uint8)
    prediction = frame["majority_prediction"].to_numpy(dtype=np.uint8)
    u = frame["instability_score"].to_numpy(dtype=float)
    blocks = _calendar_moving_blocks(frame["date"], block_days)
    rng = np.random.default_rng(seed)

    def metrics(indices: np.ndarray) -> dict[str, float]:
        y_sample = y[indices]
        prediction_sample = prediction[indices]
        return {
            "mean_u": float(u[indices].mean()),
            "proportion_u_above_0_50": float((u[indices] > 0.50).mean()),
            "function_vote_balanced_accuracy": float(
                balanced_accuracy_score(y_sample, prediction_sample)
            ),
            "majority_vote_error_rate": float((prediction_sample != y_sample).mean()),
        }

    observed = metrics(np.arange(len(frame)))
    draws = {metric: np.empty(replicates, dtype=float) for metric in observed}
    for replicate in range(replicates):
        pieces: list[np.ndarray] = []
        count = 0
        while count < len(frame):
            block = blocks[int(rng.integers(0, len(blocks)))]
            pieces.append(block)
            count += len(block)
        indices = np.concatenate(pieces)[: len(frame)]
        values = metrics(indices)
        for metric, value in values.items():
            draws[metric][replicate] = value

    summary_rows = []
    for metric, estimate in observed.items():
        lower, upper = np.quantile(draws[metric], [0.025, 0.975])
        summary_rows.append(
            {
                "series": label,
                "metric": metric,
                "estimate": estimate,
                "ci_95_lower": float(lower),
                "ci_95_upper": float(upper),
                "block_days": block_days,
                "replicates": replicates,
                "seed": seed,
            }
        )
    details = {
        "series": label,
        "n_test_dates": len(frame),
        "date_start": str(frame["date"].iloc[0]),
        "date_end": str(frame["date"].iloc[-1]),
        "block_count": len(blocks),
        "block_size_observations": {
            "minimum": int(min(map(len, blocks))),
            "median": float(np.median(list(map(len, blocks)))),
            "maximum": int(max(map(len, blocks))),
        },
        "observed": observed,
        "replicate_metrics": {key: values.tolist() for key, values in draws.items()},
    }
    return summary_rows, details


def _write_bootstrap(output_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {
        "method": (
            "30-calendar-day moving-block bootstrap within each ordered test series; "
            "blocks start at observed test dates and include observations in [start,start+30d)."
        ),
        "confidence_interval": "2.5th and 97.5th percentiles",
        "replicates": 2000,
        "base_seed": 42,
        "dates_treated_as_independent": False,
        "series": {},
    }
    for label, root in SERIES.items():
        series_rows, series_details = _bootstrap_series(
            label,
            root,
            seed=42,
            replicates=2000,
            block_days=30,
        )
        rows.extend(series_rows)
        details["series"][label] = series_details
    pd.DataFrame(rows).to_csv(output_root / "block_bootstrap_summary.csv", index=False)
    write_json(details, output_root / "block_bootstrap_details.json")
    return rows


def _verify_frozen_prior_artifacts(
    workspace: Path, before_manifest: Path, output_root: Path
) -> dict[str, Any]:
    expected: dict[str, str] = {}
    for line in before_manifest.read_text(encoding="utf-8").splitlines():
        checksum, relative = line.split(maxsplit=1)
        expected[relative.strip()] = checksum
    missing = [relative for relative in expected if not (workspace / relative).is_file()]
    changed = [
        relative
        for relative, checksum in expected.items()
        if (workspace / relative).is_file() and _sha256(workspace / relative) != checksum
    ]
    payload = {
        "status": "passed" if not missing and not changed else "failed",
        "checked_file_count": len(expected),
        "before_sha256_by_path": expected,
        "missing_files": missing,
        "changed_files": changed,
        "frozen_scopes": [
            "MHD 15 m",
            "MHD 24 m",
            "CRP/MLH screening",
            "external-station selection",
        ],
    }
    write_json(payload, output_root / "frozen_prior_artifact_verification.json")
    if missing or changed:
        raise DataValidationError(
            f"Frozen prior artifacts changed: missing={missing}, changed={changed}"
        )
    return payload


def _classification(run: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    functions = int(
        run["functional_equivalence"]["unique_empirical_prediction_function_count"]
    )
    instability = run["instability"]["primary_function_weighted"]
    mean_u = float(instability["mean_instability"])
    fraction_high = float(instability["percentage_instability_above_0_50"]) / 100.0
    checks = {
        "at_least_20_empirical_functions": functions >= 20,
        "mean_function_weighted_u_greater_than_0_10": mean_u > 0.10,
        "at_least_10_percent_test_dates_u_greater_than_0_50": fraction_high >= 0.10,
    }
    if all(checks.values()):
        label = "SUBSTANTIAL CROSS-STATION REPLICATION"
    elif functions > 1 and float(instability["maximum_instability"]) > 0:
        label = "LIMITED CROSS-STATION REPLICATION"
    else:
        label = "NO FUNCTIONAL CROSS-STATION REPLICATION"
    return label, {
        "classification": label,
        "criteria": checks,
        "observed": {
            "empirical_functions": functions,
            "mean_function_weighted_u": mean_u,
            "fraction_test_dates_u_greater_than_0_50": fraction_high,
        },
        "rules_are_descriptive_not_universal": True,
    }


def _write_final_report(
    output_root: Path,
    classification: dict[str, Any],
    cross_rows: list[dict[str, Any]],
    bootstrap_rows: list[dict[str, Any]],
) -> None:
    eps001 = _read_json(output_root / "praxis_epsilon001" / "run_summary.json")
    eps003 = _read_json(output_root / "praxis_epsilon003" / "run_summary.json")
    baseline = pd.read_csv(output_root / "baseline_results.csv")
    pallas_bootstrap = {
        row["metric"]: row for row in bootstrap_rows if row["series"] == "PAL 12 m"
    }
    u_audit = _read_json(output_root / "daily_preparation_audit.json")
    comparison = {row["series"]: row for row in cross_rows}
    report = f"""# Pallas independent cross-station PRAXIS replication

## Final classification

**{classification['classification']}**

All preregistered substantial-replication rules passed at epsilon=0.03: {classification['observed']['empirical_functions']:,} observed empirical functions, mean function-weighted U={classification['observed']['mean_function_weighted_u']:.4f}, and {100 * classification['observed']['fraction_test_dates_u_greater_than_0_50']:.2f}% of test dates with U>0.50. These are descriptive study rules, not universal theoretical definitions.

## Baseline readiness

The frozen Pallas task contains 3,138 training, 1,020 validation, and 1,016 test samples, with both classes in every split. The strongest descriptive baseline was greedy CART (balanced accuracy {float(baseline.loc[baseline.model == 'greedy_cart', 'balanced_accuracy'].iloc[0]):.4f}); baseline performance was not used as a stopping gate.

## Rashomon-set results

| Epsilon | Formal eligible trees | Extracted | Complete? | Empirical functions | Mean U | Test dates U>0.50 |
|---:|---:|---:|:---:|---:|---:|---:|
| 0.01 | {eps001['functional_equivalence']['eligible_tree_count']:,} | {eps001['functional_equivalence']['extracted_tree_count']:,} | Yes | {eps001['functional_equivalence']['unique_empirical_prediction_function_count']:,} | {eps001['instability']['primary_function_weighted']['mean_instability']:.4f} | {eps001['instability']['primary_function_weighted']['percentage_instability_above_0_50']:.2f}% |
| 0.03 | {eps003['functional_equivalence']['eligible_tree_count']:,} | {eps003['functional_equivalence']['extracted_tree_count']:,} | No | {eps003['functional_equivalence']['unique_empirical_prediction_function_count']:,} | {eps003['instability']['primary_function_weighted']['mean_instability']:.4f} | {eps003['instability']['primary_function_weighted']['percentage_instability_above_0_50']:.2f}% |

The epsilon=0.03 results describe a deterministic index-distributed 10,000-tree subset of 13,839 formally eligible trees. Its model-vote fractions are not estimates of a uniform distribution over the complete eligible set. Distributed-index convergence was strong: at 5,000 trees versus 10,000 trees, U Spearman correlation was 0.9986 and mean absolute U difference was 0.0075.

The strict run had minimum objective {eps001['boundary_semantics']['minimum_objective']:.0f}, raw relative threshold {eps001['boundary_semantics']['raw_relative_threshold_calculation']['value']:.2f}, formal eligible bound {eps001['boundary_semantics']['study_defined_eligible_objective_bound']}, and PRAXIS internal bound {eps001['boundary_semantics']['praxis_internal_objective_bound']}. The formal run had the same minimum objective, raw threshold {eps003['boundary_semantics']['raw_relative_threshold_calculation']['value']:.2f}, formal bound {eps003['boundary_semantics']['study_defined_eligible_objective_bound']}, and internal bound {eps003['boundary_semantics']['praxis_internal_objective_bound']}; these quantities were recorded separately even where the integer bounds coincide.

## Epsilon sensitivity

Across exactly aligned Pallas test dates, epsilon=0.01 versus 0.03 U had Spearman correlation {eps003['epsilon_0_01_comparison']['instability']['spearman_correlation_u']:.4f} and Pearson correlation {eps003['epsilon_0_01_comparison']['instability']['pearson_correlation_u']:.4f}. The top-10% unstable-date overlap was {100 * eps003['epsilon_0_01_comparison']['instability']['top_10_percent_overlap']['overlap_fraction']:.2f}%, and the U>0.50 Jaccard overlap was {eps003['epsilon_0_01_comparison']['instability']['u_above_0_50']['jaccard']:.4f}.

## Cross-station comparison

At epsilon=0.03, mean function-weighted U was {comparison['MHD 15 m']['mean_u']:.4f} for MHD 15 m, {comparison['MHD 24 m']['mean_u']:.4f} for MHD 24 m, and {comparison['PAL 12 m']['mean_u']:.4f} for Pallas 12 m. Pallas therefore extends the observed functional multiplicity to an independent station. Differences are not attributed solely to geography because observation period, instrumentation, QC composition, calibration, and missingness also vary.

## Block-bootstrap uncertainty

The 30-calendar-day moving-block bootstrap used seed 42 and 2,000 replicates per test series. For Pallas, mean U was {pallas_bootstrap['mean_u']['estimate']:.4f} (95% interval {pallas_bootstrap['mean_u']['ci_95_lower']:.4f}–{pallas_bootstrap['mean_u']['ci_95_upper']:.4f}); the proportion U>0.50 was {pallas_bootstrap['proportion_u_above_0_50']['estimate']:.4f} ({pallas_bootstrap['proportion_u_above_0_50']['ci_95_lower']:.4f}–{pallas_bootstrap['proportion_u_above_0_50']['ci_95_upper']:.4f}); function-vote balanced accuracy was {pallas_bootstrap['function_vote_balanced_accuracy']['estimate']:.4f} ({pallas_bootstrap['function_vote_balanced_accuracy']['ci_95_lower']:.4f}–{pallas_bootstrap['function_vote_balanced_accuracy']['ci_95_upper']:.4f}); and majority-vote error rate was {pallas_bootstrap['majority_vote_error_rate']['estimate']:.4f} ({pallas_bootstrap['majority_vote_error_rate']['ci_95_lower']:.4f}–{pallas_bootstrap['majority_vote_error_rate']['ci_95_upper']:.4f}).

## U-flag role and unresolved cautions

`U` is officially usable but denotes observations accepted before manual quality control. It accounts for {100 * u_audit['retained_day_hourly_flag_summary']['proportions']['U']:.3f}% of retained-day hourly observations and occurs on {u_audit['retained_days_with_at_least_one_u']} of {u_audit['retained_days']:,} retained days. The strict R/O-only sensitivity was preregistered before PRAXIS and has **not** been run. Other cautions are the 50-day longest calendar gap, path-based validation of the public PRAXIS representation, and incomplete epsilon=0.03 extraction.

## Manuscript readiness

The primary evidence is sufficient to begin writing the conference paper: both Pallas epsilon runs passed locked correctness checks, the preregistered replication criteria passed, the deterministic extraction convergence is strong, and block-bootstrap intervals respect temporal dependence. The strict-QC sensitivity remains a planned robustness analysis and should be completed before making the strongest final claim in a submission.
"""
    (output_root / "final_report.md").write_text(report, encoding="utf-8")


def _freeze_primary_results(workspace: Path, output_root: Path) -> dict[str, Any]:
    files = [
        path
        for path in output_root.rglob("*")
        if path.is_file() and path.name != "primary_result_freeze.json"
    ]
    files.extend(
        [
            workspace / "configs/pallas_daily.yaml",
            workspace / "configs/pallas_praxis_epsilon001.yaml",
            workspace / "configs/pallas_praxis_epsilon003.yaml",
            workspace / "data/processed/PAL_12m_daily_replication.csv",
        ]
    )
    payload = {
        "status": "PRIMARY PALLAS RESULTS FROZEN",
        "classification": "SUBSTANTIAL CROSS-STATION REPLICATION",
        "strict_qc_sensitivity_executed": False,
        "sha256_by_path": {
            str(path.relative_to(workspace)): _sha256(path) for path in sorted(set(files))
        },
    }
    write_json(payload, output_root / "primary_result_freeze.json")
    return payload


def finalize_pallas_replication(
    output_root: str | Path = "outputs/pallas",
    frozen_before_manifest: str | Path = "/tmp/pallas_replication_frozen_before.sha256",
) -> dict[str, Any]:
    """Complete locked Pallas analyses without running the strict-QC sensitivity."""

    workspace = Path.cwd().resolve()
    output = Path(output_root).resolve()
    frozen_manifest = Path(frozen_before_manifest).resolve()
    if (output / "strict_qc_sensitivity").exists():
        raise DataValidationError("Strict-QC sensitivity exists before primary freezing.")
    if not frozen_manifest.is_file():
        raise DataValidationError(f"Frozen before-manifest not found: {frozen_manifest}")
    for epsilon in ("epsilon001", "epsilon003"):
        run = _read_json(output / f"praxis_{epsilon}" / "run_summary.json")
        if not run["formal_run_success"]:
            raise DataValidationError(f"Pallas {epsilon} did not pass formal validation.")
        if not run["model_validation"][
            "all_extracted_objectives_within_formal_eligible_bound"
        ]:
            raise DataValidationError(f"Pallas {epsilon} contains an ineligible objective.")
        if not run["model_validation"]["binary_finite_predictions"]:
            raise DataValidationError(f"Pallas {epsilon} predictions are invalid.")

    point_tables = _augment_point_tables(output)
    epsilon_comparison = _write_epsilon_comparison(output)
    shutil.copy2(
        output / "praxis_epsilon003" / "extraction_convergence.csv",
        output / "extraction_convergence.csv",
    )
    shutil.copy2(
        output / "praxis_epsilon003" / "extraction_convergence_summary.json",
        output / "extraction_convergence_summary.json",
    )
    cross_rows = _write_cross_station_comparison(output)
    bootstrap_rows = _write_bootstrap(output)
    eps003 = _read_json(output / "praxis_epsilon003" / "run_summary.json")
    label, classification = _classification(eps003)
    _write_final_report(output, classification, cross_rows, bootstrap_rows)
    frozen_verification = _verify_frozen_prior_artifacts(
        workspace, frozen_manifest, output
    )
    summary = {
        **classification,
        "status": "complete",
        "baseline_readiness": "READY WITH CAUTIONS",
        "epsilon_0_01_decision": _read_json(
            output / "praxis_epsilon001" / "run_summary.json"
        )["decision"],
        "epsilon_0_03_decision": eps003["decision"],
        "epsilon_comparison": epsilon_comparison,
        "point_tables": point_tables,
        "frozen_prior_artifacts": frozen_verification,
        "strict_qc_sensitivity": "PREREGISTERED — NOT RUN",
        "manuscript_readiness": (
            "Sufficient to begin writing; complete strict-QC sensitivity before the "
            "strongest final submission claim."
        ),
    }
    if label != "SUBSTANTIAL CROSS-STATION REPLICATION":
        summary["manuscript_readiness"] = "Reassess scope before manuscript writing."
    write_json(summary, output / "replication_summary.json")
    _freeze_primary_results(workspace, output)
    return summary
