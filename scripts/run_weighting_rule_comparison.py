#!/usr/bin/env python3
"""Compare the three frozen multiplicity weighting estimands at epsilon=.03.

The runner reads only existing prediction caches, metadata, labels, and frozen
robustness outputs.  It does not fit a model, invoke PRAXIS, optimize a model,
or edit manuscript sources.  Grouping, vote fractions, U, and majority
predictions are fixed before aligned test labels are loaded for scoring.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import robustness_revision_metrics as metrics  # noqa: E402
import run_classical_multiplicity as frozen  # noqa: E402
from co2_rashomon.errors import DataValidationError  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = ROOT / "results" / "weighting_rule_comparison"
EPSILON = 0.03

SUMMARY_COLUMNS = (
    "dataset",
    "epsilon",
    "rule",
    "rule_label",
    "extracted_tree_count",
    "voting_unit_count",
    "mean_U",
    "median_U",
    "U_p05",
    "U_p95",
    "unstable_count",
    "unstable_fraction",
    "unanimous_count",
    "unanimous_fraction",
    "vote_balanced_accuracy",
    "vote_accuracy",
    "vote_F1",
    "vote_MCC",
    "U_spearman_vs_primary",
    "unstable_jaccard_vs_primary",
    "majority_agreement_vs_primary",
    "mean_absolute_U_change",
    "maximum_absolute_U_change",
)

DATE_COLUMNS = (
    "dataset",
    "epsilon",
    "rule",
    "rule_label",
    "date",
    "p_increase",
    "U",
    "majority_prediction",
)

RULES = ("A", "B", "C")
RULE_LABELS = {
    "A": "Combined",
    "B": "Test only",
    "C": "Equal tree",
}

EXPECTED_VOTING_UNITS = {
    "mhd_15m": {"A": 920, "B": 615, "C": 9_542},
    "mhd_24m": {"A": 840, "B": 687, "C": 5_978},
    "pal_12m": {"A": 2_171, "B": 2_011, "C": 10_000},
}

EXPECTED_PRIMARY = {
    "mhd_15m": {
        "mean_U": 0.4121008898650971,
        "vote_balanced_accuracy": 0.6616678027720972,
    },
    "mhd_24m": {
        "mean_U": 0.38309678030061306,
        "vote_balanced_accuracy": 0.6135307781649245,
    },
    "pal_12m": {
        "mean_U": 0.43632370581677427,
        "vote_balanced_accuracy": 0.6005000699942449,
    },
}


@dataclass(frozen=True, slots=True)
class ComparisonSpec:
    source_spec: frozen.SeriesSpec
    frozen_summary_path: Path
    frozen_dates_path: Path
    frozen_report_path: Path


MHD_ROOT = ROOT / "results" / "robustness_revision"
PAL_ROOT = ROOT / "results" / "robustness_revision_pal"
COMPARISON_SPECS = tuple(
    ComparisonSpec(
        source_spec=spec,
        frozen_summary_path=(
            PAL_ROOT / "weighting_sensitivity_summary_pal.csv"
            if spec.series_id == "pal_12m"
            else MHD_ROOT / "weighting_sensitivity_summary.csv"
        ),
        frozen_dates_path=(
            PAL_ROOT / "weighting_sensitivity_date_metrics_pal.csv"
            if spec.series_id == "pal_12m"
            else MHD_ROOT / "weighting_sensitivity_date_metrics.csv"
        ),
        frozen_report_path=(
            PAL_ROOT / "robustness_revision_pal_report.md"
            if spec.series_id == "pal_12m"
            else MHD_ROOT / "robustness_revision_report.md"
        ),
    )
    for spec in frozen.SERIES_SPECS
)


@dataclass(frozen=True, slots=True, eq=False)
class LoadedSeries:
    spec: ComparisonSpec
    source: frozen.FrozenSeries
    validation_predictions: np.ndarray


def _readonly(values: Any, *, dtype: Any) -> np.ndarray:
    result = np.array(values, dtype=dtype, copy=True, order="C")
    result.setflags(write=False)
    return result


def _assert_close(observed: Any, expected: Any, name: str) -> None:
    if not np.isclose(float(observed), float(expected), rtol=0.0, atol=1e-15):
        raise DataValidationError(
            f"{name} differs from its frozen value: {observed!r} != {expected!r}."
        )


def _verify_frozen_weighting_outputs(spec: ComparisonSpec) -> None:
    evaluation = frozen._load_json(spec.source_spec.evaluation_manifest_path)
    for path in (
        spec.frozen_summary_path,
        spec.frozen_dates_path,
    ):
        frozen._verify_evaluation_artifact(evaluation, path)
    if not spec.frozen_report_path.is_file():
        raise DataValidationError(
            f"Frozen robustness report is absent: {spec.frozen_report_path}"
        )


def load_series(spec: ComparisonSpec) -> LoadedSeries:
    """Verify and load one frozen series without reading test labels."""

    _verify_frozen_weighting_outputs(spec)
    source = frozen.load_frozen_series(spec.source_spec)
    with np.load(spec.source_spec.cache_path, allow_pickle=False) as cache:
        validation_predictions = _readonly(
            cache["validation_tree_predictions"], dtype=np.uint8
        )
        recreated_test = np.asarray(cache["test_tree_predictions"], dtype=np.uint8)
        recreated_dates = np.asarray(cache["test_dates_ns"], dtype=np.int64)
    if not np.array_equal(recreated_test, source.test_predictions):
        raise DataValidationError("The twice-read frozen test matrix changed.")
    if not np.array_equal(recreated_dates, source.test_dates.asi8):
        raise DataValidationError("The twice-read frozen test-date order changed.")
    if validation_predictions.shape[0] != len(source.tree_ids):
        raise DataValidationError("Validation predictions and tree IDs are misaligned.")
    return LoadedSeries(
        spec=spec,
        source=source,
        validation_predictions=validation_predictions,
    )


def _load_labels_after_votes(series: LoadedSeries) -> np.ndarray:
    table = pd.read_csv(
        series.source.spec.test_label_path,
        usecols=["timestamp", "target"],
    )
    dates = pd.DatetimeIndex(pd.to_datetime(table["timestamp"]))
    if not dates.equals(series.source.test_dates):
        raise DataValidationError(
            f"Frozen labels and prediction dates differ for {series.source.spec.dataset}."
        )
    labels = np.asarray(table["target"], dtype=np.uint8)
    if not np.all((labels == 0) | (labels == 1)):
        raise DataValidationError("Test labels must be binary.")
    return labels


def _group_and_vote(
    series: LoadedSeries,
) -> tuple[
    Mapping[str, metrics.SignatureGrouping],
    Mapping[str, metrics.VoteStatistics],
]:
    source = series.source
    groupings: dict[str, metrics.SignatureGrouping] = {}
    votes: dict[str, metrics.VoteStatistics] = {}
    for rule in RULES:
        grouping = metrics.group_prediction_signatures(
            rule,
            validation_predictions=(
                series.validation_predictions if rule == "A" else None
            ),
            test_predictions=source.test_predictions,
            tree_ids=source.tree_ids,
        )
        metrics.assert_grouping_alignment(
            grouping,
            validation_predictions=(
                series.validation_predictions if rule == "A" else None
            ),
            test_predictions=source.test_predictions,
            tree_ids=source.tree_ids,
        )
        vote = metrics.weighting_vote(
            grouping,
            source.test_predictions,
            tree_ids=source.tree_ids,
        )
        expected = EXPECTED_VOTING_UNITS[source.spec.series_id][rule]
        if len(grouping.groups) != expected or vote.tree_or_function_count != expected:
            raise DataValidationError(
                f"{source.spec.dataset} Rule {rule} has {len(grouping.groups)} "
                f"voting units; expected {expected}."
            )
        groupings[rule] = grouping
        votes[rule] = vote
    return groupings, votes


def _frozen_rows(
    series: LoadedSeries,
) -> tuple[pd.DataFrame, pd.DataFrame, str, str]:
    source = series.source
    summary = pd.read_csv(series.spec.frozen_summary_path)
    summary = summary.loc[summary["series"].eq(source.spec.series_id)].copy()
    dates = pd.read_csv(series.spec.frozen_dates_path)
    dates = dates.loc[dates["series"].eq(source.spec.series_id)].copy()
    if len(summary) != 3 or set(summary["scheme"]) != set(RULES):
        raise DataValidationError("Frozen weighting summary does not contain A/B/C once.")
    if len(dates) != 3 * len(source.test_dates):
        raise DataValidationError("Frozen weighting date table has an unexpected row count.")
    p_column = "positive_vote_fraction" if source.spec.series_id == "pal_12m" else "p_increase"
    u_column = "instability_u" if source.spec.series_id == "pal_12m" else "u"
    return summary, dates, p_column, u_column


def _compare_with_frozen_summary(
    row: Mapping[str, Any], frozen_row: pd.Series
) -> None:
    mapping = {
        "extracted_tree_count": "extracted_tree_count",
        "voting_unit_count": "voting_unit_count",
        "mean_U": "mean_u",
        "median_U": "median_u",
        "unstable_count": "unstable_date_count",
        "unstable_fraction": "fraction_u_gt_0_50",
        "unanimous_count": "unanimous_date_count",
        "unanimous_fraction": "unanimous_date_fraction",
        "vote_balanced_accuracy": "majority_vote_balanced_accuracy",
        "vote_accuracy": "majority_vote_accuracy",
        "vote_F1": "majority_vote_f1",
        "vote_MCC": "majority_vote_mcc",
        "U_spearman_vs_primary": "spearman_u_vs_scheme_a",
        "unstable_jaccard_vs_primary": "unstable_date_jaccard_vs_scheme_a",
        "majority_agreement_vs_primary": (
            "majority_prediction_agreement_vs_scheme_a"
        ),
        "mean_absolute_U_change": "mean_absolute_u_difference_vs_scheme_a",
        "maximum_absolute_U_change": "maximum_absolute_u_difference_vs_scheme_a",
    }
    integer_fields = {
        "extracted_tree_count",
        "voting_unit_count",
        "unstable_count",
        "unanimous_count",
    }
    for output_name, frozen_name in mapping.items():
        observed = row[output_name]
        expected = frozen_row[frozen_name]
        if output_name in integer_fields:
            if int(observed) != int(expected):
                raise DataValidationError(
                    f"{output_name} differs from frozen weighting output."
                )
        else:
            _assert_close(observed, expected, output_name)


def analyze_series(series: LoadedSeries) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute all prediction-only votes before loading labels for scoring."""

    source = series.source
    _, votes = _group_and_vote(series)

    # This is intentionally after all grouping, p, U, instability, unanimity,
    # majority predictions, and comparisons have been determined.
    labels = _load_labels_after_votes(series)
    frozen_summary, frozen_dates, p_column, u_column = _frozen_rows(series)
    summary_rows: list[Mapping[str, Any]] = []
    date_frames: list[pd.DataFrame] = []
    primary = votes["A"]

    for rule in RULES:
        vote = votes[rule]
        score = metrics.binary_classification_metrics(
            labels, vote.majority_prediction
        )
        if rule == "A":
            comparison_values = {
                "U_spearman_vs_primary": 1.0,
                "unstable_jaccard_vs_primary": 1.0,
                "majority_agreement_vs_primary": 1.0,
                "mean_absolute_U_change": 0.0,
                "maximum_absolute_U_change": 0.0,
            }
        else:
            comparison = metrics.compare_vote_statistics(vote, primary)
            comparison_values = {
                "U_spearman_vs_primary": comparison.spearman_u,
                "unstable_jaccard_vs_primary": (
                    comparison.unstable_date_jaccard
                ),
                "majority_agreement_vs_primary": (
                    comparison.majority_prediction_agreement
                ),
                "mean_absolute_U_change": (
                    comparison.mean_absolute_u_difference
                ),
                "maximum_absolute_U_change": (
                    comparison.maximum_absolute_u_difference
                ),
            }
        quantiles = np.quantile(
            vote.instability_u,
            (0.05, 0.95),
            method="linear",
        )
        row = {
            "dataset": source.spec.dataset,
            "epsilon": EPSILON,
            "rule": rule,
            "rule_label": RULE_LABELS[rule],
            "extracted_tree_count": len(source.tree_ids),
            "voting_unit_count": vote.tree_or_function_count,
            "mean_U": float(np.mean(vote.instability_u)),
            "median_U": float(np.median(vote.instability_u)),
            "U_p05": float(quantiles[0]),
            "U_p95": float(quantiles[1]),
            "unstable_count": int(np.sum(vote.unstable)),
            "unstable_fraction": float(np.mean(vote.unstable)),
            "unanimous_count": int(np.sum(vote.unanimous)),
            "unanimous_fraction": float(np.mean(vote.unanimous)),
            "vote_balanced_accuracy": score.balanced_accuracy,
            "vote_accuracy": score.accuracy,
            "vote_F1": score.f1,
            "vote_MCC": score.mcc,
            **comparison_values,
        }
        frozen_row = frozen_summary.loc[frozen_summary["scheme"].eq(rule)].iloc[0]
        _compare_with_frozen_summary(row, frozen_row)
        summary_rows.append(row)

        observed_dates = frozen_dates.loc[
            frozen_dates["scheme"].eq(rule)
        ].reset_index(drop=True)
        frozen_date_index = pd.DatetimeIndex(pd.to_datetime(observed_dates["date"]))
        if not frozen_date_index.equals(source.test_dates.normalize()):
            raise DataValidationError(
                f"Frozen Rule {rule} dates differ from the prediction cache."
            )
        np.testing.assert_allclose(
            observed_dates[p_column], vote.p_increase, rtol=0.0, atol=1e-15
        )
        np.testing.assert_allclose(
            observed_dates[u_column], vote.instability_u, rtol=0.0, atol=1e-15
        )
        if not np.array_equal(
            observed_dates["majority_prediction"].to_numpy(dtype=np.uint8),
            vote.majority_prediction,
        ):
            raise DataValidationError("Majority predictions differ from frozen output.")
        if "true_label" in observed_dates and not np.array_equal(
            observed_dates["true_label"].to_numpy(dtype=np.uint8), labels
        ):
            raise DataValidationError("Frozen score labels differ from the aligned source.")
        date_frames.append(
            pd.DataFrame(
                {
                    "dataset": source.spec.dataset,
                    "epsilon": EPSILON,
                    "rule": rule,
                    "rule_label": RULE_LABELS[rule],
                    "date": source.test_dates.strftime("%Y-%m-%d"),
                    "p_increase": vote.p_increase,
                    "U": vote.instability_u,
                    "majority_prediction": vote.majority_prediction,
                },
                columns=DATE_COLUMNS,
            )
        )

    summary = pd.DataFrame(summary_rows, columns=SUMMARY_COLUMNS)
    dates = pd.concat(date_frames, ignore_index=True).loc[:, DATE_COLUMNS]
    primary_row = summary.loc[summary["rule"].eq("A")].iloc[0]
    expected_primary = EXPECTED_PRIMARY[source.spec.series_id]
    _assert_close(
        primary_row["mean_U"],
        expected_primary["mean_U"],
        f"{source.spec.dataset} primary mean U",
    )
    _assert_close(
        primary_row["vote_balanced_accuracy"],
        expected_primary["vote_balanced_accuracy"],
        f"{source.spec.dataset} primary vote BA",
    )
    return summary, dates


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


def build_report(summary: pd.DataFrame) -> str:
    main_table = _markdown_table(
        (
            "Dataset",
            "Rule",
            "Voting units",
            "Mean U",
            "U p05-p95",
            "U > .5",
            "Unanimous",
            "Vote BA",
            "Majority agreement",
        ),
        (
            (
                row.dataset,
                row.rule_label,
                f"{int(row.voting_unit_count):,}",
                f"{row.mean_U:.4f}",
                f"{row.U_p05:.4f}-{row.U_p95:.4f}",
                f"{int(row.unstable_count):,} ({row.unstable_fraction:.4f})",
                f"{int(row.unanimous_count):,} ({row.unanimous_fraction:.4f})",
                f"{row.vote_balanced_accuracy:.4f}",
                f"{row.majority_agreement_vs_primary:.4f}",
            )
            for row in summary.itertuples(index=False)
        ),
    )
    comparison_table = _markdown_table(
        (
            "Dataset",
            "Rule",
            "Spearman U",
            "Unstable Jaccard",
            "Majority agreement",
            "Mean |change in U|",
            "Maximum |change in U|",
        ),
        (
            (
                row.dataset,
                row.rule_label,
                f"{row.U_spearman_vs_primary:.4f}",
                f"{row.unstable_jaccard_vs_primary:.4f}",
                f"{row.majority_agreement_vs_primary:.4f}",
                f"{row.mean_absolute_U_change:.4f}",
                f"{row.maximum_absolute_U_change:.4f}",
            )
            for row in summary.itertuples(index=False)
            if row.rule != "A"
        ),
    )
    return f"""# Comparison of frozen multiplicity weighting rules

## Scope

This is an epsilon=0.03 comparison on the existing frozen prediction arrays
for MHD 15 m, MHD 24 m, and PAL 12 m. No model was retrained, PRAXIS was not
run, nothing was optimized, and no manuscript source was edited. All rules use
the same ordered frozen test dates. They predict class 1 at an exact half vote
(`p_increase >= 0.5`), define `U = 4p(1-p)`, and classify a date as unstable
only when `U > 0.50`. The p05 and p95 entries use linear empirical quantiles.

## Estimands

- **Combined** gives one equal vote to each distinct concatenated validation
  and test prediction vector. It estimates the finite-set vote over observed
  combined empirical prediction functions and is the frozen primary rule.
- **Test only** gives one equal vote to each distinct complete test prediction
  vector. It estimates the finite-set vote over observed test functions.
- **Equal tree** gives one equal vote to every extracted tree, without
  functional deduplication. It estimates the vote over extracted tree records.

These are different estimands; none is universally best. Combined-function
counts exceed test-only counts because trees with the same complete test
vector can still have different validation vectors and therefore remain
separate under Combined. Equal-tree weighting can change `p_increase` and U
because a prediction function receives weight proportional to the number of
extracted trees that realize it, whereas the function rules give each unique
function one vote.

## Results

{main_table}

The frozen primary Combined mean U and vote balanced accuracy are reproduced
exactly for all three datasets. The full CSV also reports median U, both
quantiles, accuracy, F1, MCC, and every requested comparison field.

### Rules B and C versus Combined

{comparison_table}

## Relation to classical ambiguity and discrepancy

Classical test ambiguity asks whether at least one analyzed tree conflicts
with the fixed minimum-loss baseline on each date. Classical test discrepancy
is the largest conflict fraction attained by one analyzed tree. All three
weighting rules use the same trees and test predictions; changing vote weights
does not add or remove a conflict pattern. Therefore ambiguity and discrepancy
do not change across these rules, even though vote fractions, U, and majority
predictions can change.

## Probability interpretation and PAL scope

None of the rules defines a probability distribution over a data-generating
process or over the complete mathematical Rashomon set. Each is a normalized
finite empirical vote under a chosen counting measure. In particular, the PAL
arrays are the existing deterministic distributed extraction of 10,000 from
13,839 epsilon=0.03 eligible trees. Combined and Test only count functions
observed in that extraction, and Equal tree weights only those extracted tree
records. No population inclusion probabilities or random-sampling weights are
available, so these vote fractions must not be read as probabilities over all
13,839 eligible PAL trees.

## Integrity

The cache, metadata, protocol, prelabel, evaluation-manifest, source weighting
tables, ordered dates, and aligned label-table hashes were verified. Direct
reconstruction matched every frozen A/B/C date vector and summary field used
here. Source hashes were compared again after output generation and were
unchanged.
"""


def build_tex_table(summary: pd.DataFrame) -> str:
    rows: list[str] = []
    for dataset_index, dataset in enumerate(summary["dataset"].drop_duplicates()):
        if dataset_index:
            rows.append(r"\midrule")
        subset = summary.loc[summary["dataset"].eq(dataset)]
        for row in subset.itertuples(index=False):
            rows.append(
                f"{row.dataset} & {row.rule_label} & "
                f"{int(row.voting_unit_count):,} & {row.mean_U:.3f} & "
                f"{row.unstable_fraction:.3f} & {row.unanimous_fraction:.3f} & "
                f"{row.vote_balanced_accuracy:.3f} & "
                f"{row.majority_agreement_vs_primary:.3f} \\\\"
            )
    body = "\n".join(rows)
    return rf"""% Generated from frozen epsilon=0.03 prediction arrays; main.tex is unchanged.
\begin{{table}}[tb]
\centering
\small
\begin{{tabular}}{{llrrrrrr}}
\toprule
Dataset & Rule & Voting units & Mean $U$ & $U>.5$ & Unanimous & Vote BA & Majority agreement \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\caption{{Multiplicity weighting-rule comparison on frozen test dates.}}
\label{{tab:weighting-rule-comparison}}
\end{{table}}
"""


def build_outputs() -> tuple[pd.DataFrame, pd.DataFrame, str, str]:
    summaries: list[pd.DataFrame] = []
    dates: list[pd.DataFrame] = []
    for spec in COMPARISON_SPECS:
        series_summary, series_dates = analyze_series(load_series(spec))
        summaries.append(series_summary)
        dates.append(series_dates)
    summary = pd.concat(summaries, ignore_index=True).loc[:, SUMMARY_COLUMNS]
    date_metrics = pd.concat(dates, ignore_index=True).loc[:, DATE_COLUMNS]
    if len(summary) != 9 or len(date_metrics) != 5_703:
        raise DataValidationError("Final weighting outputs have unexpected row counts.")
    for dataset, dataset_dates in date_metrics.groupby("dataset", sort=False):
        sequences = [
            tuple(dataset_dates.loc[dataset_dates["rule"].eq(rule), "date"])
            for rule in RULES
        ]
        if not (sequences[0] == sequences[1] == sequences[2]):
            raise DataValidationError(f"Rule date order differs for {dataset}.")
    report = build_report(summary)
    tex = build_tex_table(summary)
    return summary, date_metrics, report, tex


def _all_frozen_paths() -> tuple[Path, ...]:
    paths: set[Path] = set(frozen._all_input_paths())
    paths.add(ROOT / "manifests" / "paper1_freeze.yaml")
    for spec in COMPARISON_SPECS:
        paths.update(
            {
                spec.frozen_summary_path,
                spec.frozen_dates_path,
                spec.frozen_report_path,
            }
        )
        manifest = frozen._load_json(spec.source_spec.evaluation_manifest_path)
        for item in manifest.get("artifacts", []):
            if isinstance(item, Mapping) and isinstance(item.get("path"), str):
                paths.add(ROOT / str(item["path"]))
    classical_output = ROOT / "results" / "classical_multiplicity"
    for name in (
        "classical_multiplicity_summary.csv",
        "classical_multiplicity_date_details.csv",
        "classical_multiplicity_report.md",
    ):
        path = classical_output / name
        if path.is_file():
            paths.add(path)
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise DataValidationError(f"Frozen source path is absent: {missing[0]}")
    return tuple(sorted(paths))


def snapshot_frozen_hashes() -> Mapping[str, str]:
    result: dict[str, str] = {}
    for path in _all_frozen_paths():
        try:
            name = frozen.relative(path)
        except ValueError:
            name = str(path.resolve())
        result[name] = frozen.sha256_file(path)
    return result


def _atomic_write_text(path: Path, value: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def _atomic_write_csv(path: Path, frame: pd.DataFrame) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    frame.to_csv(temporary, index=False, lineterminator="\n")
    temporary.replace(path)


def write_outputs(output_root: Path = DEFAULT_OUTPUT_ROOT) -> tuple[Path, ...]:
    before = snapshot_frozen_hashes()
    summary, dates, report, tex = build_outputs()
    output_root.mkdir(parents=True, exist_ok=True)
    paths = (
        output_root / "weighting_rule_comparison.csv",
        output_root / "weighting_rule_date_metrics.csv",
        output_root / "weighting_rule_comparison_report.md",
        output_root / "manuscript_weighting_table.tex",
    )
    _atomic_write_csv(paths[0], summary)
    _atomic_write_csv(paths[1], dates)
    _atomic_write_text(paths[2], report)
    _atomic_write_text(paths[3], tex)
    after = snapshot_frozen_hashes()
    if before != after:
        changed = sorted(
            name for name in set(before) | set(after) if before.get(name) != after.get(name)
        )
        raise DataValidationError(
            "A frozen source hash changed while writing outputs: " + ", ".join(changed)
        )
    return paths


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Directory for the four additive comparison outputs.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    paths = write_outputs(args.output_root)
    payload = {
        "status": "ok",
        "epsilon": EPSILON,
        "outputs": [str(path.resolve()) for path in paths],
        "frozen_sources_unchanged": True,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
