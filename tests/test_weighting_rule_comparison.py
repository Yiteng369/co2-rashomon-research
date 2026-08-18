from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import robustness_revision_metrics as metric_helpers  # noqa: E402
import run_weighting_rule_comparison as runner  # noqa: E402
from co2_rashomon.classical_multiplicity import (  # noqa: E402
    compute_test_ambiguity_discrepancy,
)


OUTPUT = ROOT / "results" / "weighting_rule_comparison"

EXPECTED_QUANTILES = {
    ("MHD 15 m", "A"): (0.011055056710775028, 0.9571502835538751),
    ("MHD 15 m", "B"): (0.0129658272192479, 0.9802852799259698),
    ("MHD 15 m", "C"): (0.0016760944048134, 0.9487908019179491),
    ("MHD 24 m", "A"): (0.0, 0.9853582766439909),
    ("MHD 24 m", "B"): (0.0, 0.9874377342579704),
    ("MHD 24 m", "C"): (0.0, 0.8928301508340886),
    ("PAL 12 m", "A"): (0.0018416202354178, 0.9977707484085792),
    ("PAL 12 m", "B"): (0.0019880710789811, 0.9975764820093168),
    ("PAL 12 m", "C"): (0.0003999599999999, 0.95540541),
}

HASH_LOCKS = {
    "manifests/paper1_freeze.yaml": (
        "d1cc10d89fc6d3a14962bfb2f67524dfe23175c5b5fc2aa5e4b62a8bb0e6f8ac"
    ),
    "results/robustness_revision/cache/mhd_15m_prelabel_predictions.npz": (
        "fdd6b1e9ed6064dbe5cf3e145b7e9110f35b4fa0c325ef4fdf859a400e576293"
    ),
    "results/robustness_revision/cache/mhd_24m_prelabel_predictions.npz": (
        "0d57119254c8af8e1a314fe2d5ec6300dab26395a3cbd0725924fa7414bedb94"
    ),
    "results/robustness_revision_pal/cache/pal_12m_prelabel_predictions.npz": (
        "350ce7427ad3d1860f1d96c367b36c6522ccbaee3cd0d6d18dbb55c6e4f422c4"
    ),
    "results/robustness_revision/weighting_sensitivity_summary.csv": (
        "03e499f3a06b10beecaa289020c4f41c3de40888a65cfaf88f8cd48f489fa7e4"
    ),
    "results/robustness_revision/weighting_sensitivity_date_metrics.csv": (
        "a42074d3e98254b06b7fe5e488654a2ec9e38c2139b82cbf162238b3a0d307b9"
    ),
    "results/robustness_revision_pal/weighting_sensitivity_summary_pal.csv": (
        "53fa1ef5ad0bc44eee4ebb0a164f73aa85ed9a8a50d489d9382c2ce31dcb1b8b"
    ),
    "results/robustness_revision_pal/weighting_sensitivity_date_metrics_pal.csv": (
        "a28d69f2e7404dd52207a81537b2c374b1f9864ede68449ff31b77269a5ab184"
    ),
    "results/classical_multiplicity/classical_multiplicity_summary.csv": (
        "f6fcff1757e5b68eaa6557f506963147739203bcad76526320a8a45aba25bdea"
    ),
    "results/classical_multiplicity/classical_multiplicity_date_details.csv": (
        "f75fc65ecf8b10ccbb535bdd732ac02910af05e9c3625fc0c735159da3e388e5"
    ),
    "results/classical_multiplicity/classical_multiplicity_report.md": (
        "75f2c1fd50dd731f01b4d78fcf155fe48156aef3b484448654821b4e695d5641"
    ),
}


@pytest.fixture(scope="module")
def built_outputs() -> tuple[pd.DataFrame, pd.DataFrame, str, str]:
    before = runner.snapshot_frozen_hashes()
    result = runner.build_outputs()
    assert runner.snapshot_frozen_hashes() == before
    return result


def test_rule_groupings_tie_rule_and_classical_invariance() -> None:
    validation = np.asarray(
        [[0, 0], [0, 1], [1, 0], [1, 0]], dtype=np.uint8
    )
    test = np.asarray(
        [[0, 1, 0], [0, 1, 0], [1, 0, 1], [1, 0, 1]],
        dtype=np.uint8,
    )
    tree_ids = (0, 1, 2, 3)
    groupings = {
        "A": metric_helpers.group_prediction_signatures(
            "A",
            validation_predictions=validation,
            test_predictions=test,
            tree_ids=tree_ids,
        ),
        "B": metric_helpers.group_prediction_signatures(
            "B", test_predictions=test, tree_ids=tree_ids
        ),
        "C": metric_helpers.group_prediction_signatures(
            "C", test_predictions=test, tree_ids=tree_ids
        ),
    }
    assert {rule: len(value.groups) for rule, value in groupings.items()} == {
        "A": 3,
        "B": 2,
        "C": 4,
    }

    half_vote = metric_helpers.vote_statistics(
        np.asarray([[0, 1], [1, 0]], dtype=np.uint8)
    )
    np.testing.assert_array_equal(half_vote.p_increase, [0.5, 0.5])
    np.testing.assert_array_equal(half_vote.instability_u, [1.0, 1.0])
    np.testing.assert_array_equal(half_vote.majority_prediction, [1, 1])

    results = []
    for grouping in groupings.values():
        predictions = metric_helpers.representative_test_predictions(
            grouping, test, tree_ids=tree_ids
        )
        representative_ids = tuple(
            group.representative_tree_id for group in grouping.groups
        )
        results.append(
            compute_test_ambiguity_discrepancy(
                predictions,
                tree_ids=representative_ids,
                baseline_tree_id=0,
            )
        )
    assert {(value.ambiguity_count, value.discrepancy_count) for value in results} == {
        (3, 3)
    }
    parameters = inspect.signature(compute_test_ambiguity_discrepancy).parameters
    assert not {"weights", "rule", "labels"}.intersection(parameters)


def test_exact_output_schemas_counts_and_order(
    built_outputs: tuple[pd.DataFrame, pd.DataFrame, str, str],
) -> None:
    summary, dates, _, _ = built_outputs
    assert tuple(summary.columns) == runner.SUMMARY_COLUMNS
    assert tuple(dates.columns) == runner.DATE_COLUMNS
    assert len(summary) == 9
    assert len(dates) == 5_703
    assert list(summary[["dataset", "rule"]].itertuples(index=False, name=None)) == [
        (dataset, rule)
        for dataset in ("MHD 15 m", "MHD 24 m", "PAL 12 m")
        for rule in runner.RULES
    ]
    assert set(summary["epsilon"]) == {0.03}
    assert not {"target", "label", "true_label"}.intersection(dates.columns)


def test_exact_voting_units_primary_locks_and_quantiles(
    built_outputs: tuple[pd.DataFrame, pd.DataFrame, str, str],
) -> None:
    summary = built_outputs[0].set_index(["dataset", "rule"])
    series_by_dataset = {
        "MHD 15 m": "mhd_15m",
        "MHD 24 m": "mhd_24m",
        "PAL 12 m": "pal_12m",
    }
    for dataset, series in series_by_dataset.items():
        for rule in runner.RULES:
            row = summary.loc[(dataset, rule)]
            assert int(row["voting_unit_count"]) == (
                runner.EXPECTED_VOTING_UNITS[series][rule]
            )
            p05, p95 = EXPECTED_QUANTILES[(dataset, rule)]
            assert float(row["U_p05"]) == pytest.approx(p05, abs=1e-15)
            assert float(row["U_p95"]) == pytest.approx(p95, abs=1e-15)
        primary = summary.loc[(dataset, "A")]
        assert float(primary["mean_U"]) == pytest.approx(
            runner.EXPECTED_PRIMARY[series]["mean_U"], abs=1e-15
        )
        assert float(primary["vote_balanced_accuracy"]) == pytest.approx(
            runner.EXPECTED_PRIMARY[series]["vote_balanced_accuracy"], abs=1e-15
        )
        np.testing.assert_allclose(
            primary[
                [
                    "U_spearman_vs_primary",
                    "unstable_jaccard_vs_primary",
                    "majority_agreement_vs_primary",
                    "mean_absolute_U_change",
                    "maximum_absolute_U_change",
                ]
            ].to_numpy(dtype=float),
            [1.0, 1.0, 1.0, 0.0, 0.0],
            rtol=0.0,
            atol=0.0,
        )


def test_date_alignment_formula_and_realized_exact_half_rule(
    built_outputs: tuple[pd.DataFrame, pd.DataFrame, str, str],
) -> None:
    dates = built_outputs[1]
    expected_counts = {"MHD 15 m": 352, "MHD 24 m": 533, "PAL 12 m": 1_016}
    for dataset, count in expected_counts.items():
        subset = dates.loc[dates["dataset"].eq(dataset)]
        sequences = [
            tuple(subset.loc[subset["rule"].eq(rule), "date"])
            for rule in runner.RULES
        ]
        assert all(len(sequence) == count for sequence in sequences)
        assert sequences[0] == sequences[1] == sequences[2]
    np.testing.assert_allclose(
        dates["U"],
        4.0 * dates["p_increase"] * (1.0 - dates["p_increase"]),
        rtol=0.0,
        atol=1e-15,
    )
    np.testing.assert_array_equal(
        dates["majority_prediction"].to_numpy(dtype=np.uint8),
        (dates["p_increase"].to_numpy() >= 0.5).astype(np.uint8),
    )
    exact_half = dates.loc[dates["p_increase"].eq(0.5)]
    assert list(
        exact_half[["dataset", "rule", "date"]].itertuples(index=False, name=None)
    ) == [
        ("MHD 24 m", "A", "2021-09-01"),
        ("MHD 24 m", "A", "2022-09-06"),
    ]
    assert exact_half["majority_prediction"].eq(1).all()


def test_report_and_tex_cover_required_interpretation(
    built_outputs: tuple[pd.DataFrame, pd.DataFrame, str, str],
) -> None:
    _, _, report, tex = built_outputs
    normalized_report = " ".join(report.split())
    for phrase in (
        "none is universally best",
        "same complete test vector",
        "weight proportional to the number of",
        "ambiguity and discrepancy do not change",
        "None of the rules defines a probability distribution",
        "10,000 from 13,839",
    ):
        assert phrase in normalized_report
    assert "Dataset & Rule & Voting units & Mean $U$" in tex
    assert "$U>.5$ & Unanimous & Vote BA & Majority agreement" in tex
    assert tex.count(" & Combined & ") == 3
    assert tex.count(" & Test only & ") == 3
    assert tex.count(" & Equal tree & ") == 3
    assert tex.count(" & 1.000 \\\\") == 3
    assert "main.tex is unchanged" in tex


def test_saved_outputs_match_verified_reconstruction(
    built_outputs: tuple[pd.DataFrame, pd.DataFrame, str, str],
) -> None:
    summary, dates, report, tex = built_outputs
    pd.testing.assert_frame_equal(
        pd.read_csv(OUTPUT / "weighting_rule_comparison.csv"),
        summary,
        check_exact=False,
        atol=1e-15,
        rtol=0.0,
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(OUTPUT / "weighting_rule_date_metrics.csv"),
        dates,
        check_exact=False,
        check_dtype=False,
        atol=1e-15,
        rtol=0.0,
    )
    assert (OUTPUT / "weighting_rule_comparison_report.md").read_text(
        encoding="utf-8"
    ) == report
    assert (OUTPUT / "manuscript_weighting_table.tex").read_text(
        encoding="utf-8"
    ) == tex
    assert set(path.name for path in OUTPUT.iterdir()) == {
        "weighting_rule_comparison.csv",
        "weighting_rule_date_metrics.csv",
        "weighting_rule_comparison_report.md",
        "manuscript_weighting_table.tex",
    }


def test_frozen_and_prior_classical_hashes_remain_exact() -> None:
    for relative_path, expected in HASH_LOCKS.items():
        assert runner.frozen.sha256_file(ROOT / relative_path) == expected
