"""Diagnostic figures for the Paper 2 temporal-persistence pilot.

The figures in this module are deliberately descriptive and are not intended as
publication-final graphics.  Inputs may contain NOT READY conditions; every
requested figure is still emitted, with an explanatory empty-state panel when
there are not enough usable observations for the requested diagnostic.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FIGURE_FILENAMES = (
    "01_aligned_instability_timeline.png",
    "02_pairwise_instability_scatter.png",
    "03_instability_heatmap.png",
    "04_persistent_instability_proportion.png",
    "05_unstable_episode_timeline.png",
    "06_eligible_tree_empirical_function_counts.png",
    "07_feature_family_usage_by_history.png",
)

_DATE_COLUMNS = ("date", "test_date", "timestamp", "feature_date")
_INSTABILITY_COLUMNS = (
    "instability",
    "instability_u",
    "instability_score",
    "u",
)
_CONDITION_COLUMNS = (
    "condition",
    "training_history_condition",
    "history_condition",
)
_PERSISTENT_PROPORTION_COLUMNS = (
    "proportion_ready_conditions_u_greater_than_0_50",
    "instability_above_0_50_condition_proportion",
    "proportion_ready_conditions_instability_above_0_50",
    "unstable_condition_proportion",
    "persistent_instability_proportion",
)
_ELIGIBLE_COUNT_COLUMNS = (
    "formal_eligible_tree_count",
    "eligible_tree_count",
    "formal_eligible_count",
)
_FUNCTION_COUNT_COLUMNS = (
    "empirical_prediction_function_count",
    "empirical_function_count",
    "function_count",
)
_FEATURE_FAMILY_COLUMNS = (
    "feature_family",
    "function_feature_family",
    "tree_feature",
)
_FEATURE_USAGE_COLUMNS = (
    "percentage_empirical_functions_with_representative_using_feature",
    "function_percentage_empirical_functions_with_representative_using_feature",
    "percentage_empirical_functions_with_any_member_using_feature",
    "function_percentage_empirical_functions_with_any_member_using_feature",
    "feature_family_occurrence_percent",
    "occurrence_percent",
)

_DIAGNOSTIC_NOTE = "Diagnostic only; descriptive and not publication-final."
_PALETTE = (
    "#225ea8",
    "#41b6c4",
    "#7fcdbb",
    "#f28e2b",
    "#7b3294",
    "#d95f0e",
    "#4d4d4d",
    "#2c7fb8",
)


def _as_frame(value: Any) -> pd.DataFrame:
    return value if isinstance(value, pd.DataFrame) else pd.DataFrame()


def _normalise_name(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def _find_column(frame: pd.DataFrame, candidates: Sequence[str]) -> object | None:
    """Return the first matching column, accepting harmless spelling changes."""

    direct = set(frame.columns)
    for candidate in candidates:
        if candidate in direct:
            return candidate
    normalised = {_normalise_name(column): column for column in frame.columns}
    for candidate in candidates:
        match = normalised.get(_normalise_name(candidate))
        if match is not None:
            return match
    return None


def _dates(frame: pd.DataFrame) -> pd.Series:
    column = _find_column(frame, _DATE_COLUMNS)
    if column is not None:
        return pd.Series(pd.to_datetime(frame[column], errors="coerce"), index=frame.index)
    if isinstance(frame.index, pd.DatetimeIndex) or _normalise_name(frame.index.name) in {
        _normalise_name(name) for name in _DATE_COLUMNS
    }:
        return pd.Series(pd.to_datetime(frame.index, errors="coerce"), index=frame.index)
    return pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")


def _numeric(frame: pd.DataFrame, candidates: Sequence[str]) -> pd.Series:
    column = _find_column(frame, candidates)
    if column is None:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce")


def _condition_sort_key(label: object) -> tuple[int, float, str]:
    """Sort fixed-year histories first and all-available history last."""

    text = str(label)
    normalised = _normalise_name(text)
    if "all" in normalised or "available" in normalised or "full" in normalised:
        return (2, math.inf, normalised)
    match = re.search(r"(?<!\d)(\d+(?:\.\d+)?)(?!\d)", normalised)
    if match:
        return (0, float(match.group(1)), normalised)
    return (1, math.inf, normalised)


def _condition_order(labels: Sequence[object]) -> list[str]:
    return sorted({str(label) for label in labels if pd.notna(label)}, key=_condition_sort_key)


def _display_condition(label: object) -> str:
    text = str(label).replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", text).strip()


def _point_series(frame: pd.DataFrame) -> pd.Series:
    frame = _as_frame(frame)
    if frame.empty:
        return pd.Series(dtype=float)
    values = _numeric(frame, _INSTABILITY_COLUMNS)
    dates = _dates(frame)
    valid = dates.notna() & values.notna() & np.isfinite(values.to_numpy(dtype=float))
    if not valid.any():
        return pd.Series(dtype=float)
    result = pd.Series(
        values.loc[valid].to_numpy(dtype=float),
        index=pd.DatetimeIndex(dates.loc[valid]),
        dtype=float,
    )
    result = result.loc[~result.index.duplicated(keep="first")]
    return result.sort_index(kind="stable")


def _usable_point_series(
    condition_points: Mapping[str, pd.DataFrame],
    *,
    additional_conditions: Sequence[str] = (),
    not_ready: frozenset[str] = frozenset(),
) -> tuple[list[str], dict[str, pd.Series], list[str]]:
    labels = _condition_order([*condition_points, *additional_conditions])
    usable: dict[str, pd.Series] = {}
    unavailable: list[str] = []
    for label in labels:
        if label in not_ready or label not in condition_points:
            unavailable.append(label)
            continue
        series = _point_series(condition_points[label])
        if series.empty:
            unavailable.append(label)
        else:
            usable[label] = series
    return labels, usable, unavailable


def _decorate_axis(axis: plt.Axes) -> None:
    axis.grid(True, color="#d9d9d9", linewidth=0.6, alpha=0.65)
    axis.set_axisbelow(True)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)


def _format_date_axis(axis: plt.Axes) -> None:
    locator = mdates.AutoDateLocator(minticks=3, maxticks=8)
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def _empty_panel(axis: plt.Axes, message: str) -> None:
    axis.set_xticks([])
    axis.set_yticks([])
    axis.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        transform=axis.transAxes,
        color="#555555",
        fontsize=10,
        wrap=True,
    )
    for spine in axis.spines.values():
        spine.set_visible(False)


def _finish_figure(figure: plt.Figure, path: Path) -> None:
    figure.text(0.995, 0.005, _DIAGNOSTIC_NOTE, ha="right", va="bottom", fontsize=7, color="#666666")
    try:
        figure.tight_layout(rect=(0.01, 0.035, 0.99, 0.98))
        figure.savefig(
            path,
            dpi=160,
            bbox_inches="tight",
            facecolor="white",
            metadata={"Software": "co2-rashomon Paper 2 diagnostics"},
        )
    finally:
        plt.close(figure)


def _add_unavailable_note(axis: plt.Axes, unavailable: Sequence[str]) -> None:
    if unavailable:
        labels = ", ".join(_display_condition(label) for label in unavailable)
        axis.text(
            0.01,
            0.01,
            f"No aligned point data / NOT READY: {labels}",
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontsize=7,
            color="#666666",
        )


def _calendar_adjacent_segments(values: pd.Series) -> list[pd.Series]:
    """Split a date-indexed series so plotted lines never bridge missing days."""

    ordered = values.sort_index(kind="stable")
    if ordered.empty:
        return []
    dates = pd.DatetimeIndex(ordered.index)
    segment_ids = dates.to_series(index=dates).diff().ne(pd.Timedelta(days=1)).cumsum()
    return [ordered.loc[segment_dates] for segment_dates in segment_ids.groupby(segment_ids).groups.values()]


def _aligned_timeline(
    path: Path,
    usable: Mapping[str, pd.Series],
    unavailable: Sequence[str],
) -> None:
    figure, axis = plt.subplots(figsize=(12, 4.8))
    if usable:
        for position, (condition, values) in enumerate(usable.items()):
            for segment_position, segment in enumerate(_calendar_adjacent_segments(values)):
                axis.plot(
                    segment.index,
                    segment.to_numpy(dtype=float),
                    color=_PALETTE[position % len(_PALETTE)],
                    linewidth=1.25,
                    alpha=0.9,
                    label=_display_condition(condition) if segment_position == 0 else None,
                )
        axis.axhline(0.50, color="#b2182b", linestyle="--", linewidth=1, label="U = 0.50")
        axis.set_ylim(-0.03, 1.03)
        axis.set_xlabel("Common test date")
        axis.set_ylabel("Instability U")
        axis.legend(
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            ncols=1,
            fontsize=8,
        )
        _format_date_axis(axis)
        _decorate_axis(axis)
        _add_unavailable_note(axis, unavailable)
    else:
        _empty_panel(axis, "No ready condition has aligned test-date instability values.")
    axis.set_title("Paper 2 pilot diagnostic — aligned instability by training history")
    _finish_figure(figure, path)


def _comparison_row(
    comparison: pd.DataFrame, condition_a: str, condition_b: str
) -> pd.Series | None:
    comparison = _as_frame(comparison)
    column_a = _find_column(comparison, ("condition_a", "history_condition_a"))
    column_b = _find_column(comparison, ("condition_b", "history_condition_b"))
    if comparison.empty or column_a is None or column_b is None:
        return None
    a = comparison[column_a].astype(str)
    b = comparison[column_b].astype(str)
    matches = comparison.loc[
        ((a == condition_a) & (b == condition_b))
        | ((a == condition_b) & (b == condition_a))
    ]
    return None if matches.empty else matches.iloc[0]


def _row_number(row: pd.Series | None, candidates: Sequence[str]) -> float | None:
    if row is None:
        return None
    frame = row.to_frame().T
    column = _find_column(frame, candidates)
    if column is None:
        return None
    value = pd.to_numeric(pd.Series([row[column]]), errors="coerce").iloc[0]
    return float(value) if pd.notna(value) and np.isfinite(float(value)) else None


def _pairwise_scatter(
    path: Path,
    usable: Mapping[str, pd.Series],
    comparison: pd.DataFrame,
) -> None:
    conditions = list(usable)
    pairs = [
        (conditions[left], conditions[right])
        for left in range(len(conditions))
        for right in range(left + 1, len(conditions))
    ]
    if not pairs:
        figure, axis = plt.subplots(figsize=(7, 4.5))
        _empty_panel(axis, "At least two ready conditions are required for pairwise scatter plots.")
        axis.set_title("Paper 2 pilot diagnostic — pairwise instability alignment")
        _finish_figure(figure, path)
        return

    column_count = min(3, len(pairs))
    row_count = math.ceil(len(pairs) / column_count)
    figure, axes = plt.subplots(
        row_count,
        column_count,
        figsize=(4.1 * column_count, 3.8 * row_count),
        squeeze=False,
    )
    for position, (condition_a, condition_b) in enumerate(pairs):
        axis = axes.flat[position]
        aligned = pd.concat(
            [usable[condition_a].rename("a"), usable[condition_b].rename("b")],
            axis=1,
            join="inner",
        ).dropna()
        if aligned.empty:
            _empty_panel(axis, "No common valid dates for this pair.")
        else:
            axis.scatter(
                aligned["a"],
                aligned["b"],
                s=15,
                alpha=0.58,
                color=_PALETTE[position % len(_PALETTE)],
                edgecolors="none",
            )
            axis.plot([0, 1], [0, 1], color="#555555", linestyle="--", linewidth=0.8)
            axis.axvline(0.5, color="#bdbdbd", linewidth=0.7)
            axis.axhline(0.5, color="#bdbdbd", linewidth=0.7)
            axis.set_xlim(-0.03, 1.03)
            axis.set_ylim(-0.03, 1.03)
            axis.set_aspect("equal", adjustable="box")
            axis.set_xlabel(f"U — {_display_condition(condition_a)}")
            axis.set_ylabel(f"U — {_display_condition(condition_b)}")
            _decorate_axis(axis)
        row = _comparison_row(comparison, condition_a, condition_b)
        spearman = _row_number(row, ("spearman_u", "spearman_correlation_u", "spearman"))
        pearson = _row_number(row, ("pearson_u", "pearson_correlation_u", "pearson"))
        detail = f"n = {len(aligned):,}"
        if spearman is not None:
            detail += f"; Spearman = {spearman:.2f}"
        if pearson is not None:
            detail += f"; Pearson = {pearson:.2f}"
        axis.set_title(detail, fontsize=9)
    for position in range(len(pairs), axes.size):
        axes.flat[position].set_visible(False)
    figure.suptitle("Paper 2 pilot diagnostic — all pairwise U comparisons", fontsize=13)
    _finish_figure(figure, path)


def _heatmap(path: Path, usable: Mapping[str, pd.Series]) -> None:
    figure, axis = plt.subplots(figsize=(12, max(3.3, 0.65 * len(usable) + 2.4)))
    if not usable:
        _empty_panel(axis, "No ready condition has instability values for the date-by-history heat map.")
    else:
        matrix = pd.concat(usable, axis=1).sort_index(kind="stable")
        calendar_index = pd.date_range(matrix.index.min(), matrix.index.max(), freq="D")
        calendar_matrix = matrix.reindex(calendar_index)
        color_map = plt.get_cmap("viridis").copy()
        color_map.set_bad(color="#eeeeee")
        image = axis.imshow(
            np.ma.masked_invalid(calendar_matrix.to_numpy(dtype=float).T),
            aspect="auto",
            interpolation="nearest",
            cmap=color_map,
            vmin=0.0,
            vmax=1.0,
        )
        axis.set_yticks(np.arange(len(calendar_matrix.columns)))
        axis.set_yticklabels([_display_condition(value) for value in calendar_matrix.columns])
        tick_count = min(8, len(calendar_matrix.index))
        tick_positions = np.unique(
            np.linspace(0, len(calendar_matrix.index) - 1, tick_count, dtype=int)
        )
        axis.set_xticks(tick_positions)
        axis.set_xticklabels(
            [
                pd.Timestamp(calendar_matrix.index[position]).strftime("%Y-%m-%d")
                for position in tick_positions
            ],
            rotation=30,
            ha="right",
        )
        axis.set_xlabel("Common test date")
        axis.set_ylabel("Training history condition")
        colorbar = figure.colorbar(image, ax=axis, pad=0.02)
        colorbar.set_label("Instability U")
    axis.set_title("Paper 2 pilot diagnostic — instability U by date and history")
    _finish_figure(figure, path)


def _persistent_timeline(path: Path, persistent: pd.DataFrame) -> None:
    persistent = _as_frame(persistent)
    dates = _dates(persistent)
    proportions = _numeric(persistent, _PERSISTENT_PROPORTION_COLUMNS)
    valid = dates.notna() & proportions.notna() & np.isfinite(proportions.to_numpy(dtype=float))
    figure, axis = plt.subplots(figsize=(12, 4.5))
    if valid.any():
        plot_frame = pd.DataFrame(
            {
                "date": dates.loc[valid].to_numpy(),
                "proportion": proportions.loc[valid].to_numpy(dtype=float),
            }
        ).sort_values("date", kind="stable")
        plot_values = pd.Series(
            plot_frame["proportion"].to_numpy(dtype=float),
            index=pd.DatetimeIndex(plot_frame["date"]),
        )
        for segment in _calendar_adjacent_segments(plot_values):
            axis.plot(
                segment.index,
                segment.to_numpy(dtype=float),
                color="#7b3294",
                linewidth=1.2,
            )
            axis.fill_between(
                segment.index,
                0,
                segment.to_numpy(dtype=float),
                color="#c2a5cf",
                alpha=0.35,
            )
        axis.set_ylim(-0.03, 1.03)
        axis.set_xlabel("Common test date")
        axis.set_ylabel("Proportion of ready conditions\nwith U > 0.50")
        _format_date_axis(axis)
        _decorate_axis(axis)
    else:
        _empty_panel(axis, "Persistent-instability proportions are unavailable.")
    axis.set_title("Paper 2 pilot diagnostic — instability persistence across histories")
    _finish_figure(figure, path)


def _episode_timeline(
    path: Path,
    episodes: pd.DataFrame,
    known_conditions: Sequence[str],
) -> None:
    episodes = _as_frame(episodes)
    condition_column = _find_column(episodes, _CONDITION_COLUMNS)
    start_column = _find_column(episodes, ("start_date", "episode_start_date", "start"))
    end_column = _find_column(episodes, ("end_date", "episode_end_date", "end"))
    figure, axis = plt.subplots(figsize=(12, max(3.6, 0.7 * max(1, len(known_conditions)) + 2.0)))
    if episodes.empty or condition_column is None or start_column is None or end_column is None:
        _empty_panel(axis, "No unstable episodes were detected, or episode data are unavailable.")
        axis.set_title("Paper 2 pilot diagnostic — calendar-adjacent unstable episodes")
        _finish_figure(figure, path)
        return

    plot_frame = pd.DataFrame(
        {
            "condition": episodes[condition_column].astype(str),
            "start": pd.to_datetime(episodes[start_column], errors="coerce"),
            "end": pd.to_datetime(episodes[end_column], errors="coerce"),
        }
    ).dropna(subset=["start", "end"])
    plot_frame = plot_frame.loc[plot_frame["end"] >= plot_frame["start"]].sort_values(
        ["condition", "start", "end"], kind="stable"
    )
    if plot_frame.empty:
        _empty_panel(axis, "No valid calendar-adjacent unstable episodes were detected.")
    else:
        conditions = _condition_order([*known_conditions, *plot_frame["condition"].tolist()])
        positions = {condition: position for position, condition in enumerate(conditions)}
        for row in plot_frame.itertuples(index=False):
            start_number = mdates.date2num(row.start)
            duration = max(1.0, float((row.end - row.start).days + 1))
            position = positions[row.condition]
            axis.barh(
                position,
                duration,
                left=start_number,
                height=0.46,
                color=_PALETTE[position % len(_PALETTE)],
                alpha=0.82,
                edgecolor="white",
                linewidth=0.4,
            )
        axis.set_yticks(range(len(conditions)))
        axis.set_yticklabels([_display_condition(condition) for condition in conditions])
        axis.invert_yaxis()
        axis.set_xlabel("Common test date (bar length is inclusive calendar duration)")
        axis.set_ylabel("Training history condition")
        _format_date_axis(axis)
        _decorate_axis(axis)
    axis.set_title("Paper 2 pilot diagnostic — calendar-adjacent unstable episodes")
    _finish_figure(figure, path)


def _ready_mask(frame: pd.DataFrame) -> pd.Series:
    column = _find_column(frame, ("ready", "is_ready", "readiness", "status"))
    if column is None:
        return pd.Series(True, index=frame.index, dtype=bool)
    values = frame[column]
    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False).astype(bool)
    normalised = values.astype(str).map(_normalise_name)
    return normalised.isin({"true", "1", "ready", "complete", "extracted_subset", "complete_eligible_set"})


def _summary_readiness(summary: pd.DataFrame) -> tuple[list[str], frozenset[str]]:
    summary = _as_frame(summary)
    condition_column = _find_column(summary, _CONDITION_COLUMNS)
    if summary.empty or condition_column is None:
        return [], frozenset()
    conditions = summary[condition_column].astype(str)
    ready = _ready_mask(summary)
    return conditions.tolist(), frozenset(conditions.loc[~ready].tolist())


def _condition_counts(path: Path, summary: pd.DataFrame) -> None:
    summary = _as_frame(summary)
    condition_column = _find_column(summary, _CONDITION_COLUMNS)
    eligible_column = _find_column(summary, _ELIGIBLE_COUNT_COLUMNS)
    function_column = _find_column(summary, _FUNCTION_COUNT_COLUMNS)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=False)
    if summary.empty or condition_column is None or (eligible_column is None and function_column is None):
        for axis in axes:
            _empty_panel(axis, "Condition count summaries are unavailable.")
    else:
        working = summary.copy()
        working["__condition"] = working[condition_column].astype(str)
        working["__ready"] = _ready_mask(working)
        working = working.sort_values(
            "__condition", key=lambda values: values.map(_condition_sort_key), kind="stable"
        ).drop_duplicates("__condition", keep="first")
        labels = [_display_condition(value) for value in working["__condition"]]
        columns = (eligible_column, function_column)
        titles = ("Formal eligible trees", "Empirical prediction functions")
        colors = ("#225ea8", "#f28e2b")
        for axis, column, title, color in zip(axes, columns, titles, colors, strict=True):
            if column is None:
                _empty_panel(axis, f"{title} were not reported.")
                axis.set_title(title)
                continue
            values = pd.to_numeric(working[column], errors="coerce")
            bars = axis.bar(
                np.arange(len(working)),
                values.fillna(0.0),
                color=[color if ready else "#d9d9d9" for ready in working["__ready"]],
                edgecolor="#ffffff",
                linewidth=0.6,
            )
            for position, (bar, value, ready) in enumerate(zip(bars, values, working["__ready"], strict=True)):
                if not ready or pd.isna(value):
                    axis.text(position, 0, "NOT READY", rotation=90, ha="center", va="bottom", fontsize=7, color="#666666")
                else:
                    axis.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height(),
                        f"{int(value):,}" if float(value).is_integer() else f"{value:.3g}",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                        rotation=35,
                    )
            axis.set_xticks(np.arange(len(labels)))
            axis.set_xticklabels(labels, rotation=25, ha="right")
            axis.set_ylabel("Count")
            axis.set_title(title)
            axis.margins(y=0.18)
            _decorate_axis(axis)
    figure.suptitle("Paper 2 pilot diagnostic — set sizes by training history", fontsize=13)
    _finish_figure(figure, path)


def _feature_family_heatmap(path: Path, feature_family: pd.DataFrame) -> None:
    feature_family = _as_frame(feature_family)
    condition_column = _find_column(feature_family, _CONDITION_COLUMNS)
    family_column = _find_column(feature_family, _FEATURE_FAMILY_COLUMNS)
    usage_column = _find_column(feature_family, _FEATURE_USAGE_COLUMNS)
    figure, axis = plt.subplots(figsize=(10, 5.5))
    if (
        feature_family.empty
        or condition_column is None
        or family_column is None
        or usage_column is None
    ):
        _empty_panel(axis, "Feature-family occurrence summaries are unavailable for ready conditions.")
    else:
        working = pd.DataFrame(
            {
                "condition": feature_family[condition_column].astype(str),
                "family": feature_family[family_column].astype(str),
                "usage": pd.to_numeric(feature_family[usage_column], errors="coerce"),
            }
        ).dropna(subset=["usage"])
        if working.empty:
            _empty_panel(axis, "Feature-family occurrence summaries contain no finite values.")
        else:
            condition_order = _condition_order(working["condition"].tolist())
            family_order = sorted(working["family"].unique(), key=lambda value: _normalise_name(value))
            matrix = working.pivot_table(
                index="family",
                columns="condition",
                values="usage",
                aggfunc="mean",
                observed=False,
            ).reindex(index=family_order, columns=condition_order)
            image = axis.imshow(
                matrix.to_numpy(dtype=float),
                aspect="auto",
                interpolation="nearest",
                cmap="YlOrBr",
                vmin=0.0,
                vmax=100.0,
            )
            axis.set_xticks(np.arange(len(matrix.columns)))
            axis.set_xticklabels(
                [_display_condition(value) for value in matrix.columns], rotation=25, ha="right"
            )
            axis.set_yticks(np.arange(len(matrix.index)))
            axis.set_yticklabels([_display_condition(value) for value in matrix.index])
            axis.set_xlabel("Training history condition")
            axis.set_ylabel("Feature family")
            colorbar = figure.colorbar(image, ax=axis, pad=0.02)
            colorbar.set_label("Empirical functions using family (%)")
    axis.set_title(
        "Paper 2 pilot diagnostic — representative feature-family use by training history"
    )
    _finish_figure(figure, path)


def create_diagnostic_figures(
    output_dir: str | Path,
    condition_points: Mapping[str, pd.DataFrame],
    comparison_df: pd.DataFrame,
    persistent_df: pd.DataFrame,
    episodes_df: pd.DataFrame,
    condition_summary_df: pd.DataFrame,
    feature_family_df: pd.DataFrame,
) -> list[str]:
    """Create the seven fixed Paper 2 pilot diagnostic PNG files.

    Parameters are analysis tables rather than file paths so the pilot can
    validate date alignment before plotting.  Conditions without usable point
    values are retained as NOT READY annotations and do not prevent the other
    figures from being created.

    Returns
    -------
    list[str]
        Paths relative to ``output_dir``, in the fixed diagnostic order.
    """

    output_dir = Path(output_dir)
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    condition_points = condition_points if isinstance(condition_points, Mapping) else {}
    condition_summary_df = _as_frame(condition_summary_df)
    summary_conditions, not_ready = _summary_readiness(condition_summary_df)
    all_conditions, usable, unavailable = _usable_point_series(
        condition_points,
        additional_conditions=summary_conditions,
        not_ready=not_ready,
    )
    paths = [figure_dir / filename for filename in FIGURE_FILENAMES]

    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "legend.frameon": False,
            "savefig.transparent": False,
        }
    ):
        _aligned_timeline(paths[0], usable, unavailable)
        _pairwise_scatter(paths[1], usable, _as_frame(comparison_df))
        _heatmap(paths[2], usable)
        _persistent_timeline(paths[3], _as_frame(persistent_df))
        _episode_timeline(paths[4], _as_frame(episodes_df), all_conditions)
        _condition_counts(paths[5], condition_summary_df)
        _feature_family_heatmap(paths[6], _as_frame(feature_family_df))

    return [str(path.relative_to(output_dir)) for path in paths]


__all__ = ["FIGURE_FILENAMES", "create_diagnostic_figures"]
