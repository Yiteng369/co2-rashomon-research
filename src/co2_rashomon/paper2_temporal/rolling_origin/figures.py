"""Create the ten prespecified MHD 24 m rolling-origin figures.

The module reads only rolling-origin analysis artifacts and writes only the
dedicated rolling-origin figure directory and its visual-QA record.  Calendar
plots distinguish unavailable dates from observed dates and never join marks
across a missing calendar day.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ...errors import DataValidationError  # noqa: E402
from .preparation import OUTPUT_ROOT, ROOT  # noqa: E402


FIGURE_ROOT = OUTPUT_ROOT / "figures"
QA_PATH = OUTPUT_ROOT / "figure_visual_qa.json"
DPI = 300

BLUE = "#4477AA"
CYAN = "#66CCEE"
GREEN = "#228833"
YELLOW = "#CCBB44"
RED = "#CC6677"
PURPLE = "#AA3377"
GREY = "#777777"
LIGHT_GREY = "#E2E2E2"
PALE_BLUE = "#C9DFEE"

FIGURE_SPECS: tuple[tuple[str, str, tuple[float, float]], ...] = (
    (
        "01_origin_schedule.png",
        "Rolling-origin training, purge, validation, and test schedule",
        (7.2, 4.6),
    ),
    (
        "02_mean_u_bootstrap_interval.png",
        "Mean function-weighted instability by origin",
        (7.2, 4.0),
    ),
    (
        "03_proportion_u_above_050.png",
        "Proportion of test dates with U > 0.50 by origin",
        (7.2, 4.0),
    ),
    (
        "04_eligible_tree_function_counts.png",
        "Eligible trees and empirical prediction functions by origin",
        (7.2, 4.2),
    ),
    (
        "05_function_vote_balanced_accuracy.png",
        "Function-vote balanced accuracy by origin",
        (7.2, 4.0),
    ),
    (
        "06_date_level_u_heatmap.png",
        "Date-level function-weighted instability across origins",
        (7.2, 4.4),
    ),
    (
        "07_matched_overlap_u_correlations.png",
        "Matched-overlap instability correlations",
        (7.2, 4.2),
    ),
    (
        "08_unstable_episode_timeline.png",
        "Calendar-adjacent unstable episodes by origin",
        (7.2, 4.4),
    ),
    (
        "09_adjacent_threshold_change_rate.png",
        "Threshold change rate between adjacent origins",
        (7.2, 4.0),
    ),
    (
        "10_feature_family_representative_use_heatmap.png",
        "Representative empirical-function use by feature family",
        (7.2, 4.6),
    ),
)


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "figure.titlesize": 11.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
        "savefig.facecolor": "white",
    }
)


class FigureInputError(DataValidationError):
    """Raised when a rolling-origin figure input violates its contract."""


def _assert_write_path(path: Path) -> None:
    resolved = path.expanduser().resolve()
    allowed = (FIGURE_ROOT.resolve(), QA_PATH.resolve())
    if not any(resolved == root or root in resolved.parents for root in allowed):
        raise FigureInputError(f"Refusing figure write outside rolling-origin outputs: {resolved}")


def _required_csv(filename: str, columns: Sequence[str]) -> pd.DataFrame:
    path = OUTPUT_ROOT / filename
    if not path.is_file():
        raise FigureInputError(f"Required rolling-origin figure input is absent: {path}")
    frame = pd.read_csv(path, float_precision="round_trip")
    missing = set(columns).difference(frame.columns)
    if missing:
        raise FigureInputError(f"{path} lacks required columns: {sorted(missing)}")
    return frame


def _write_json(payload: Mapping[str, Any], path: Path) -> None:
    _assert_write_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _as_bool(series: pd.Series, label: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    normalized = series.astype("string").str.strip().str.lower()
    mapping = {"true": True, "false": False, "1": True, "0": False}
    if normalized.isna().any() or not normalized.isin(mapping).all():
        raise FigureInputError(f"{label} contains invalid Boolean values")
    return normalized.map(mapping).astype(bool)


def _dates(series: pd.Series, label: str) -> pd.Series:
    try:
        values = pd.to_datetime(series, errors="raise")
    except (TypeError, ValueError) as error:
        raise FigureInputError(f"{label} contains invalid dates") from error
    if values.isna().any():
        raise FigureInputError(f"{label} contains missing dates")
    return values


def _origin_year(origin_id: object) -> str:
    text = str(origin_id)
    try:
        return str(pd.Timestamp(text.removeprefix("origin_")).year)
    except ValueError as error:
        raise FigureInputError(f"Invalid origin identifier: {text}") from error


def _ready_schedule() -> pd.DataFrame:
    schedule = _required_csv(
        "origin_schedule.csv",
        (
            "origin_id",
            "origin_order",
            "readiness_status",
            "training_start",
            "training_end",
            "validation_start",
            "validation_end",
            "test_start",
            "test_end",
        ),
    )
    schedule = schedule.sort_values("origin_order", kind="stable").reset_index(drop=True)
    if schedule["origin_id"].duplicated().any():
        raise FigureInputError("origin_schedule.csv contains duplicate origin identifiers")
    return schedule.loc[
        schedule["readiness_status"].astype(str).str.upper().eq("READY")
    ].reset_index(drop=True)


def _ordered_origins() -> tuple[list[str], list[str]]:
    schedule = _ready_schedule()
    ids = schedule["origin_id"].astype(str).tolist()
    if not ids:
        raise FigureInputError("No READY rolling origins are available for figures")
    return ids, [_origin_year(value) for value in ids]


def _grid(ax: plt.Axes, axis: str = "y") -> None:
    ax.grid(axis=axis, color="#D8D8D8", linewidth=0.6, alpha=0.75)
    ax.set_axisbelow(True)


def _calendar_axis(ax: plt.Axes, *, yearly: bool = True) -> None:
    if yearly:
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    else:
        locator = mdates.AutoDateLocator(minticks=4, maxticks=9)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def _save(fig: plt.Figure, path: Path) -> None:
    _assert_write_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        path,
        dpi=DPI,
        facecolor="white",
        metadata={"Software": "co2-rashomon Paper 2 rolling-origin figures"},
    )
    plt.close(fig)


def _interval(start: pd.Timestamp, end: pd.Timestamp) -> tuple[float, float]:
    """Return an inclusive daily interval in Matplotlib date units."""

    left = mdates.date2num(start)
    right = mdates.date2num(end + pd.Timedelta(days=1))
    return left, right - left


def _calendar_runs(dates: pd.DatetimeIndex) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    ordered = pd.DatetimeIndex(dates).sort_values().unique()
    if len(ordered) == 0:
        return []
    day_numbers = ordered.to_numpy(dtype="datetime64[D]").astype(np.int64)
    breaks = np.flatnonzero(np.diff(day_numbers) != 1) + 1
    return [
        (pd.Timestamp(run[0]), pd.Timestamp(run[-1]))
        for run in np.split(ordered.to_numpy(), breaks)
    ]


def _missing_support(
    dates: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp
) -> dict[str, Any]:
    calendar = pd.date_range(start, end, freq="D")
    missing = calendar.difference(pd.DatetimeIndex(dates).normalize())
    runs = _calendar_runs(missing)
    return {
        "calendar_days_in_test_span": int(len(calendar)),
        "observed_supervised_dates": int(len(pd.DatetimeIndex(dates).unique())),
        "missing_calendar_days_inside_test_span": int(len(missing)),
        "missing_interval_count": int(len(runs)),
        "missing_intervals": [
            {"start": start_date.date().isoformat(), "end": end_date.date().isoformat()}
            for start_date, end_date in runs
        ],
    }


def _figure_01(path: Path) -> dict[str, Any]:
    schedule = _required_csv(
        "origin_schedule.csv",
        (
            "origin_id",
            "origin_order",
            "readiness_status",
            "training_start",
            "training_end",
            "validation_start",
            "validation_end",
            "test_start",
            "test_end",
        ),
    ).sort_values("origin_order", kind="stable")
    date_columns = (
        "training_start",
        "training_end",
        "validation_start",
        "validation_end",
        "test_start",
        "test_end",
    )
    for column in date_columns:
        schedule[column] = _dates(schedule[column], column)
    fig, ax = plt.subplots(figsize=dict((name, size) for name, _, size in FIGURE_SPECS)[path.name], constrained_layout=True)
    phase_colors = {
        "Training": BLUE,
        ">30 d purge": LIGHT_GREY,
        "Validation": YELLOW,
        "Test": RED,
    }
    labels: list[str] = []
    for position, (_, row) in enumerate(schedule.iterrows()):
        y = len(schedule) - position - 1
        status = str(row["readiness_status"]).upper()
        labels.append(f"{_origin_year(row['origin_id'])}{'' if status == 'READY' else '  (not ready)'}")
        intervals = (
            ("Training", row["training_start"], row["training_end"]),
            (
                ">30 d purge",
                row["training_end"] + pd.Timedelta(days=1),
                row["validation_start"] - pd.Timedelta(days=1),
            ),
            ("Validation", row["validation_start"], row["validation_end"]),
            (
                ">30 d purge",
                row["validation_end"] + pd.Timedelta(days=1),
                row["test_start"] - pd.Timedelta(days=1),
            ),
            ("Test", row["test_start"], row["test_end"]),
        )
        for phase, start, end in intervals:
            if end < start:
                raise FigureInputError(f"Invalid {phase} interval for {row['origin_id']}")
            ax.broken_barh(
                [_interval(start, end)],
                (y - 0.34, 0.68),
                facecolors=phase_colors[phase],
                edgecolors="white",
                linewidth=0.35,
                alpha=1.0 if status == "READY" else 0.42,
            )
        if status != "READY":
            ax.plot(
                mdates.date2num(row["test_end"] + pd.Timedelta(days=15)),
                y,
                marker="x",
                color=GREY,
                markersize=5,
                markeredgewidth=1,
            )
    ax.set_yticks(np.arange(len(schedule)), labels[::-1])
    ax.set_xlabel("Calendar date")
    ax.set_ylabel("Nominal evaluation origin")
    ax.set_title(
        "MHD 24 m rolling-origin schedule\n"
        "Faded rows were prespecified candidates excluded by readiness rules",
        loc="left",
    )
    _calendar_axis(ax)
    _grid(ax, "x")
    handles = [Patch(facecolor=color, label=label) for label, color in phase_colors.items()]
    handles.append(
        plt.Line2D([], [], color=GREY, marker="x", linestyle="None", label="Not ready")
    )
    ax.legend(
        handles=handles,
        loc="upper right",
        ncol=1,
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="none",
    )
    _save(fig, path)
    return {
        "candidate_origin_count": int(len(schedule)),
        "ready_origin_count": int(schedule["readiness_status"].astype(str).str.upper().eq("READY").sum()),
        "excluded_origin_count": int(schedule["readiness_status"].astype(str).str.upper().ne("READY").sum()),
        "calendar_axis": True,
        "partition_order_rendered": ["training", "purge", "validation", "purge", "test"],
    }


def _bootstrap_panel(
    path: Path,
    *,
    metric: str,
    ylabel: str,
    title: str,
    percent: bool = False,
    chance_line: bool = False,
) -> dict[str, Any]:
    intervals = _required_csv(
        "origin_bootstrap_intervals.csv",
        ("origin_id", "metric", "estimate", "ci_95_lower", "ci_95_upper", "block_days"),
    )
    ids, years = _ordered_origins()
    selected = intervals.loc[intervals["metric"].astype(str).eq(metric)].copy()
    selected = selected.set_index("origin_id").reindex(ids)
    if selected[["estimate", "ci_95_lower", "ci_95_upper"]].isna().any().any():
        raise FigureInputError(f"Incomplete bootstrap records for metric {metric}")
    estimate = selected["estimate"].to_numpy(dtype=float)
    lower = selected["ci_95_lower"].to_numpy(dtype=float)
    upper = selected["ci_95_upper"].to_numpy(dtype=float)
    if not (np.isfinite(estimate).all() and np.isfinite(lower).all() and np.isfinite(upper).all()):
        raise FigureInputError(f"Nonfinite bootstrap values for metric {metric}")
    if np.any(lower > estimate) or np.any(upper < estimate):
        raise FigureInputError(f"Bootstrap interval does not contain estimate for metric {metric}")
    x = np.arange(len(ids))
    fig, ax = plt.subplots(figsize=dict((name, size) for name, _, size in FIGURE_SPECS)[path.name], constrained_layout=True)
    ax.errorbar(
        x,
        estimate,
        yerr=np.vstack((estimate - lower, upper - estimate)),
        fmt="o",
        markersize=5.5,
        color=BLUE,
        ecolor=BLUE,
        elinewidth=1.3,
        capsize=3.5,
        capthick=1.1,
        zorder=3,
    )
    if chance_line:
        ax.axhline(0.5, color=GREY, linewidth=0.9, linestyle="--", label="0.50 reference")
        ax.legend(loc="best", frameon=False)
    ax.set_xticks(x, years)
    ax.set_xlabel("Nominal evaluation origin")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}\n95% within-origin 30-day moving-block bootstrap intervals", loc="left")
    lower_limit = max(0.0, float(lower.min()) - 0.08)
    upper_limit = min(1.0, float(upper.max()) + 0.08)
    if chance_line:
        lower_limit = min(lower_limit, 0.46)
        upper_limit = max(upper_limit, 0.54)
    ax.set_ylim(lower_limit, upper_limit)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    _grid(ax)
    _save(fig, path)
    return {
        "metric": metric,
        "origin_count": len(ids),
        "bootstrap_block_days": sorted(set(int(value) for value in selected["block_days"])),
        "interval_level": 0.95,
        "connecting_lines_drawn": False,
        "legend_expected": bool(chance_line),
    }


def _figure_04(path: Path) -> dict[str, Any]:
    summary = _required_csv(
        "origin_level_summary.csv",
        ("origin_id", "formal_eligible_tree_count", "empirical_function_count", "complete_or_subset"),
    ).set_index("origin_id")
    ids, years = _ordered_origins()
    summary = summary.reindex(ids)
    eligible = pd.to_numeric(summary["formal_eligible_tree_count"], errors="raise").to_numpy(dtype=float)
    functions = pd.to_numeric(summary["empirical_function_count"], errors="raise").to_numpy(dtype=float)
    if not (np.isfinite(eligible).all() and np.isfinite(functions).all()):
        raise FigureInputError("Tree/function counts contain nonfinite values")
    if (eligible < 0).any() or (functions < 0).any():
        raise FigureInputError("Tree/function counts cannot be negative")
    x = np.arange(len(ids))
    fig, ax = plt.subplots(figsize=dict((name, size) for name, _, size in FIGURE_SPECS)[path.name], constrained_layout=True)
    ax.plot(x, eligible, marker="o", color=BLUE, linewidth=1.5, label="Formal eligible trees")
    ax.plot(x, functions, marker="s", color=PURPLE, linewidth=1.5, label="Empirical functions")
    ax.set_yscale("symlog", linthresh=1.0, linscale=0.5, base=10)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{int(value):,}" if value >= 1 else "0"))
    ax.set_xticks(x, years)
    ax.set_xlabel("Nominal evaluation origin")
    ax.set_ylabel("Count (log above 1; zero-safe)")
    subset_ids = [
        origin_id
        for origin_id, status in summary["complete_or_subset"].astype(str).items()
        if status.lower() == "subset"
    ]
    subtitle = (
        "\n2023: 17,060 eligible trees; prespecified 10,000-tree deterministic subset extracted"
        if subset_ids
        else ""
    )
    ax.set_title(f"Rashomon-set size and functional multiplicity by origin{subtitle}", loc="left")
    _grid(ax)
    ax.legend(loc="upper left", frameon=False)
    _save(fig, path)
    return {
        "origin_count": len(ids),
        "scale": "symmetric logarithmic with linear threshold 1 (safe for zero counts)",
        "subset_origins": subset_ids,
        "legend_expected": True,
    }


def _date_level_and_support() -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    points = _required_csv(
        "date_level_instability_by_origin.csv",
        ("origin_id", "test_date", "U"),
    )
    points["test_date"] = _dates(points["test_date"], "test_date")
    points["U"] = pd.to_numeric(points["U"], errors="raise")
    if not np.isfinite(points["U"].to_numpy(dtype=float)).all():
        raise FigureInputError("Date-level U contains nonfinite values")
    if not points["U"].between(0.0, 1.0).all():
        raise FigureInputError("Date-level U must be in [0, 1]")
    if points.duplicated(["origin_id", "test_date"]).any():
        raise FigureInputError("Duplicate origin/date rows in date-level U")
    schedule = _ready_schedule().set_index("origin_id")
    ids, years = _ordered_origins()
    if set(points["origin_id"].astype(str)) != set(ids):
        raise FigureInputError("Date-level origins do not match the READY schedule")
    for column in ("test_start", "test_end"):
        schedule[column] = _dates(schedule[column], column)
    return points, schedule, ids, years


def _figure_06(path: Path) -> dict[str, Any]:
    points, schedule, ids, years = _date_level_and_support()
    start = min(pd.Timestamp(schedule.loc[origin_id, "test_start"]) for origin_id in ids)
    end = max(pd.Timestamp(schedule.loc[origin_id, "test_end"]) for origin_id in ids)
    full_calendar = pd.date_range(start, end, freq="D")
    u_matrix = np.full((len(ids), len(full_calendar)), np.nan, dtype=float)
    support_matrix = np.zeros_like(u_matrix)
    diagnostics: dict[str, Any] = {}
    for row_number, origin_id in enumerate(ids):
        origin_points = points.loc[points["origin_id"].astype(str).eq(origin_id)].sort_values("test_date")
        test_start = pd.Timestamp(schedule.loc[origin_id, "test_start"])
        test_end = pd.Timestamp(schedule.loc[origin_id, "test_end"])
        if (origin_points["test_date"] < test_start).any() or (origin_points["test_date"] > test_end).any():
            raise FigureInputError(f"Date-level U lies outside the test span for {origin_id}")
        inside = (full_calendar >= test_start) & (full_calendar <= test_end)
        support_matrix[row_number, inside] = 1.0
        positions = full_calendar.get_indexer(pd.DatetimeIndex(origin_points["test_date"]))
        if (positions < 0).any():
            raise FigureInputError(f"Could not place every U date for {origin_id}")
        u_matrix[row_number, positions] = origin_points["U"].to_numpy(dtype=float)
        support_matrix[row_number, positions] = np.nan
        diagnostics[origin_id] = _missing_support(
            pd.DatetimeIndex(origin_points["test_date"]), test_start, test_end
        )
    fig, ax = plt.subplots(figsize=dict((name, size) for name, _, size in FIGURE_SPECS)[path.name], constrained_layout=True)
    x0 = mdates.date2num(full_calendar[0] - pd.Timedelta(hours=12))
    x1 = mdates.date2num(full_calendar[-1] + pd.Timedelta(hours=12))
    extent = (x0, x1, len(ids) - 0.5, -0.5)
    support_cmap = ListedColormap(["white", LIGHT_GREY])
    support_norm = BoundaryNorm([-0.5, 0.5, 1.5], support_cmap.N)
    ax.imshow(
        np.ma.masked_invalid(support_matrix),
        aspect="auto",
        interpolation="none",
        cmap=support_cmap,
        norm=support_norm,
        extent=extent,
        origin="upper",
    )
    cmap = matplotlib.colormaps["viridis"].copy()
    cmap.set_bad((1.0, 1.0, 1.0, 0.0))
    image = ax.imshow(
        np.ma.masked_invalid(u_matrix),
        aspect="auto",
        interpolation="none",
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        extent=extent,
        origin="upper",
    )
    for row_number, origin_id in enumerate(ids):
        left = mdates.date2num(pd.Timestamp(schedule.loc[origin_id, "test_start"]) - pd.Timedelta(hours=12))
        right = mdates.date2num(pd.Timestamp(schedule.loc[origin_id, "test_end"]) + pd.Timedelta(hours=12))
        ax.add_patch(
            Rectangle((left, row_number - 0.5), right - left, 1.0, fill=False, edgecolor="#A0A0A0", linewidth=0.45)
        )
    ax.set_yticks(np.arange(len(ids)), years)
    ax.set_ylabel("Nominal evaluation origin")
    ax.set_xlabel("Test calendar date (grey = unavailable within test span; white = outside span)")
    ax.set_title("Date-level instability U on the complete daily calendar", loc="left")
    _calendar_axis(ax)
    colorbar = fig.colorbar(image, ax=ax, pad=0.015, fraction=0.035)
    colorbar.set_label("Instability U")
    ax.legend(
        handles=[
            Patch(facecolor=LIGHT_GREY, edgecolor="#A0A0A0", label="Missing calendar date"),
            Patch(facecolor="white", edgecolor="#A0A0A0", label="Outside origin test span"),
        ],
        loc="upper right",
        ncol=1,
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="none",
    )
    _save(fig, path)
    return {
        "complete_calendar_start": start.date().isoformat(),
        "complete_calendar_end": end.date().isoformat(),
        "complete_calendar_day_count": len(full_calendar),
        "matrix_shape": list(u_matrix.shape),
        "render_interpolation": "none",
        "missing_calendar_intervals_programmatically_preserved": True,
        "support_by_origin": diagnostics,
        "legend_expected": True,
    }


def _correlation_panel(
    ax: plt.Axes,
    pairs: pd.DataFrame,
    ids: list[str],
    years: list[str],
    metric: str,
    panel_title: str,
    norm: Normalize,
) -> None:
    cmap = matplotlib.colormaps["coolwarm"]
    lookup: dict[frozenset[str], Mapping[str, Any]] = {
        frozenset((str(row["origin_id_a"]), str(row["origin_id_b"]))): row.to_dict()
        for _, row in pairs.iterrows()
    }
    for row_number in range(len(ids)):
        for column_number in range(len(ids)):
            if column_number > row_number:
                continue
            x = column_number - 0.5
            y = row_number - 0.5
            if column_number == row_number:
                facecolor = "white"
                text_value = "same\norigin"
                text_color = GREY
            else:
                key = frozenset((ids[row_number], ids[column_number]))
                if key not in lookup:
                    raise FigureInputError(f"Missing overlap record for {sorted(key)}")
                record = lookup[key]
                common = int(record["common_test_date_count"])
                sufficient = bool(record["sufficient_overlap"])
                value = record.get(metric)
                if sufficient:
                    if value is None or pd.isna(value) or not np.isfinite(float(value)):
                        raise FigureInputError(f"Sufficient overlap pair lacks {metric}: {sorted(key)}")
                    correlation = float(value)
                    facecolor = cmap(norm(correlation))
                    text_value = f"{correlation:.2f}\nn={common}"
                    text_color = "white" if abs(correlation) > 0.55 else "#222222"
                else:
                    facecolor = "#D6D6D6" if common else "#EFEFEF"
                    text_value = f"n={common}\n<100"
                    text_color = "#555555"
            ax.add_patch(
                Rectangle((x, y), 1.0, 1.0, facecolor=facecolor, edgecolor="white", linewidth=0.8)
            )
            ax.text(column_number, row_number, text_value, ha="center", va="center", fontsize=6.2, color=text_color)
    ax.set_xlim(-0.5, len(ids) - 0.5)
    ax.set_ylim(len(ids) - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(len(ids)), years, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(ids)), years)
    ax.set_xlabel("Earlier origin")
    ax.set_ylabel("Later origin")
    ax.set_title(panel_title)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _figure_07(path: Path) -> dict[str, Any]:
    pairs = _required_csv(
        "overlapping_origin_comparison.csv",
        (
            "origin_id_a",
            "origin_id_b",
            "common_test_date_count",
            "minimum_common_dates",
            "sufficient_overlap",
            "spearman_correlation_u",
            "pearson_correlation_u",
        ),
    )
    pairs["sufficient_overlap"] = _as_bool(pairs["sufficient_overlap"], "sufficient_overlap")
    ids, years = _ordered_origins()
    expected_pairs = len(ids) * (len(ids) - 1) // 2
    if len(pairs) != expected_pairs:
        raise FigureInputError(f"Expected {expected_pairs} overlap pairs, found {len(pairs)}")
    fig, axes = plt.subplots(
        1,
        2,
        figsize=dict((name, size) for name, _, size in FIGURE_SPECS)[path.name],
        constrained_layout=True,
    )
    norm = Normalize(vmin=-1.0, vmax=1.0)
    _correlation_panel(axes[0], pairs, ids, years, "spearman_correlation_u", "Spearman rank correlation (rho)", norm)
    _correlation_panel(axes[1], pairs, ids, years, "pearson_correlation_u", "Pearson correlation (r)", norm)
    scalar = matplotlib.cm.ScalarMappable(norm=norm, cmap=matplotlib.colormaps["coolwarm"])
    colorbar = fig.colorbar(scalar, ax=axes, pad=0.015, fraction=0.035)
    colorbar.set_label("Correlation on matched dates")
    fig.suptitle(
        "Overlapping-origin U correlations\nGrey cells did not meet the prespecified 100-common-date minimum",
        x=0.01,
        ha="left",
    )
    _save(fig, path)
    return {
        "origin_pair_count": int(len(pairs)),
        "sufficient_overlap_pair_count": int(pairs["sufficient_overlap"].sum()),
        "insufficient_overlap_pair_count": int((~pairs["sufficient_overlap"]).sum()),
        "minimum_common_dates": sorted(set(int(value) for value in pairs["minimum_common_dates"])),
        "pointwise_domain": "intersection of test dates only",
        "insufficient_pairs_visually_distinguished": True,
        "legend_expected": False,
        "colorbar_expected": True,
    }


def _figure_08(path: Path) -> dict[str, Any]:
    points, schedule, ids, years = _date_level_and_support()
    episodes = _required_csv(
        "unstable_episodes_by_origin.csv",
        ("origin_id", "start_date", "end_date", "mean_U", "number_valid_supervised_dates"),
    )
    episodes["start_date"] = _dates(episodes["start_date"], "episode start_date")
    episodes["end_date"] = _dates(episodes["end_date"], "episode end_date")
    episodes["mean_U"] = pd.to_numeric(episodes["mean_U"], errors="raise")
    if (episodes["end_date"] < episodes["start_date"]).any():
        raise FigureInputError("An unstable episode ends before it starts")
    fig, ax = plt.subplots(figsize=dict((name, size) for name, _, size in FIGURE_SPECS)[path.name], constrained_layout=True)
    cmap = matplotlib.colormaps["magma"]
    norm = Normalize(vmin=0.50, vmax=1.0)
    support_diagnostics: dict[str, Any] = {}
    for position, origin_id in enumerate(ids):
        y = len(ids) - position - 1
        test_start = pd.Timestamp(schedule.loc[origin_id, "test_start"])
        test_end = pd.Timestamp(schedule.loc[origin_id, "test_end"])
        ax.broken_barh([_interval(test_start, test_end)], (y - 0.33, 0.66), facecolors=LIGHT_GREY, edgecolors="none")
        origin_dates = pd.DatetimeIndex(
            points.loc[points["origin_id"].astype(str).eq(origin_id), "test_date"]
        )
        for observed_start, observed_end in _calendar_runs(origin_dates):
            ax.broken_barh(
                [_interval(observed_start, observed_end)],
                (y - 0.33, 0.66),
                facecolors=PALE_BLUE,
                edgecolors="none",
            )
        selected = episodes.loc[episodes["origin_id"].astype(str).eq(origin_id)]
        for _, episode in selected.iterrows():
            ax.broken_barh(
                [_interval(pd.Timestamp(episode["start_date"]), pd.Timestamp(episode["end_date"]))],
                (y - 0.33, 0.66),
                facecolors=cmap(norm(float(episode["mean_U"]))),
                edgecolors="none",
            )
        support_diagnostics[origin_id] = _missing_support(origin_dates, test_start, test_end)
    ax.set_yticks(np.arange(len(ids)), years[::-1])
    ax.set_ylabel("Nominal evaluation origin")
    ax.set_xlabel("Test calendar date")
    ax.set_title(
        "Maximal calendar-adjacent runs with U > 0.50\n"
        "Grey gaps are unavailable dates; episodes never bridge them",
        loc="left",
    )
    _calendar_axis(ax)
    _grid(ax, "x")
    ax.legend(
        handles=[
            Patch(facecolor=PALE_BLUE, label="Observed stable date"),
            Patch(facecolor=LIGHT_GREY, label="Unavailable calendar date"),
        ],
        loc="upper right",
        ncol=1,
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="none",
    )
    scalar = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    colorbar = fig.colorbar(scalar, ax=ax, pad=0.015, fraction=0.035)
    colorbar.set_label("Episode mean U")
    _save(fig, path)
    return {
        "episode_count": int(len(episodes)),
        "origin_count": len(ids),
        "episode_rendering": "separate inclusive calendar bars; no connecting line",
        "missing_calendar_intervals_programmatically_preserved": True,
        "support_by_origin": support_diagnostics,
        "legend_expected": True,
        "colorbar_expected": True,
    }


def _figure_09(path: Path) -> dict[str, Any]:
    comparisons = _required_csv(
        "adjacent_origin_threshold_comparison.csv",
        (
            "earlier_origin_id",
            "later_origin_id",
            "kind",
            "definition_shared",
            "threshold_changed_exactly",
        ),
    )
    comparisons["definition_shared"] = _as_bool(comparisons["definition_shared"], "definition_shared")
    comparisons["threshold_changed_exactly"] = _as_bool(
        comparisons["threshold_changed_exactly"], "threshold_changed_exactly"
    )
    thresholded = comparisons.loc[
        comparisons["definition_shared"] & comparisons["kind"].astype(str).ne("passthrough")
    ].copy()
    grouped = (
        thresholded.groupby(["earlier_origin_id", "later_origin_id"], sort=False)
        .agg(
            threshold_definition_count=("threshold_changed_exactly", "size"),
            changed_threshold_count=("threshold_changed_exactly", "sum"),
            threshold_change_rate=("threshold_changed_exactly", "mean"),
        )
        .reset_index()
    )
    ids, _ = _ordered_origins()
    expected = list(zip(ids[:-1], ids[1:], strict=True))
    lookup = {
        (str(row["earlier_origin_id"]), str(row["later_origin_id"])): row
        for _, row in grouped.iterrows()
    }
    if set(lookup) != set(expected):
        raise FigureInputError("Threshold comparison pairs do not match adjacent READY origins")
    grouped = pd.DataFrame([lookup[pair] for pair in expected])
    rates = grouped["threshold_change_rate"].to_numpy(dtype=float)
    x = np.arange(len(grouped))
    labels = [f"{_origin_year(left)} to {_origin_year(right)}" for left, right in expected]
    fig, ax = plt.subplots(figsize=dict((name, size) for name, _, size in FIGURE_SPECS)[path.name], constrained_layout=True)
    bars = ax.bar(x, rates, width=0.62, color=GREEN)
    for bar, (_, row) in zip(bars, grouped.iterrows(), strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            min(1.035, bar.get_height() + 0.018),
            f"{int(row['changed_threshold_count'])}/{int(row['threshold_definition_count'])}",
            ha="center",
            va="bottom",
            fontsize=7.4,
        )
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.set_ylim(0.0, 1.08)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.set_ylabel("Threshold-bearing definitions changed")
    ax.set_xlabel("Adjacent nominal evaluation origins")
    ax.set_title(
        "Exact threshold change rate between adjacent origins\n"
        "Shared fitted-threshold definitions only; passthrough indicators excluded",
        loc="left",
    )
    _grid(ax)
    _save(fig, path)
    return {
        "adjacent_pair_count": len(grouped),
        "denominator_policy": "shared non-passthrough fitted-threshold definitions",
        "pair_rates": [
            {
                "earlier_origin_id": str(row["earlier_origin_id"]),
                "later_origin_id": str(row["later_origin_id"]),
                "changed": int(row["changed_threshold_count"]),
                "total": int(row["threshold_definition_count"]),
                "rate": float(row["threshold_change_rate"]),
            }
            for _, row in grouped.iterrows()
        ],
        "legend_expected": False,
    }


def _figure_10(path: Path) -> dict[str, Any]:
    use = _required_csv(
        "feature_family_use_by_origin.csv",
        (
            "origin_id",
            "aggregation_level",
            "feature_family",
            "percentage_empirical_functions_with_representative_using_feature",
        ),
    )
    use = use.loc[use["aggregation_level"].astype(str).str.lower().eq("family")].copy()
    ids, years = _ordered_origins()
    preferred = [
        "lag",
        "difference",
        "rolling_mean",
        "rolling_standard_deviation",
        "range",
        "slope",
        "calendar",
        "data_quality",
    ]
    observed = use["feature_family"].astype(str).unique().tolist()
    families = [item for item in preferred if item in observed] + sorted(set(observed).difference(preferred))
    matrix = use.pivot(
        index="feature_family",
        columns="origin_id",
        values="percentage_empirical_functions_with_representative_using_feature",
    ).reindex(index=families, columns=ids)
    if matrix.isna().any().any():
        raise FigureInputError("Feature-family representative-use matrix is incomplete")
    values = matrix.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (values > 100).any():
        raise FigureInputError("Feature-family representative-use percentages must be finite in [0, 100]")
    fig, ax = plt.subplots(figsize=dict((name, size) for name, _, size in FIGURE_SPECS)[path.name], constrained_layout=True)
    image = ax.imshow(values, aspect="auto", interpolation="none", cmap="Blues", vmin=0.0, vmax=100.0)
    labels = {
        "lag": "Lag",
        "difference": "Difference",
        "rolling_mean": "Rolling mean",
        "rolling_standard_deviation": "Rolling SD",
        "range": "Range",
        "slope": "Slope",
        "calendar": "Calendar",
        "data_quality": "Data quality",
    }
    ax.set_xticks(np.arange(len(ids)), years)
    ax.set_yticks(np.arange(len(families)), [labels.get(item, item.replace("_", " ").title()) for item in families])
    ax.set_xlabel("Nominal evaluation origin")
    ax.set_ylabel("Feature family")
    ax.set_title(
        "Representative use within empirical prediction functions\n"
        "Cell labels are percentages of functions",
        loc="left",
    )
    for row_number in range(values.shape[0]):
        for column_number in range(values.shape[1]):
            value = values[row_number, column_number]
            ax.text(
                column_number,
                row_number,
                f"{value:.0f}",
                ha="center",
                va="center",
                fontsize=7.0,
                color="white" if value >= 55 else "#222222",
            )
    colorbar = fig.colorbar(image, ax=ax, pad=0.015, fraction=0.04)
    colorbar.set_label("Representative use (%)")
    for spine in ax.spines.values():
        spine.set_visible(False)
    _save(fig, path)
    return {
        "origin_count": len(ids),
        "feature_family_count": len(families),
        "value_unit": "percentage of empirical functions",
        "render_interpolation": "none",
        "colorbar_expected": True,
    }


def _image_record(
    path: Path,
    title: str,
    planned_inches: tuple[float, float],
    diagnostics: Mapping[str, Any],
) -> dict[str, Any]:
    image = plt.imread(path)
    if image.ndim == 2:
        rgb = np.repeat(image[..., np.newaxis], 3, axis=2)
    else:
        rgb = image[..., :3]
    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    nonblank = np.any(rgb < (250.0 / 255.0), axis=2)
    positions = np.argwhere(nonblank)
    if len(positions):
        top, left = positions.min(axis=0)
        bottom, right = positions.max(axis=0)
        bbox: list[int] | None = [int(left), int(top), int(right), int(bottom)]
    else:
        bbox = None
    expected_width = int(round(planned_inches[0] * DPI))
    expected_height = int(round(planned_inches[1] * DPI))
    edge_width = min(3, height // 2, width // 2)
    edge_contact = bool(
        nonblank[:edge_width, :].any()
        or nonblank[-edge_width:, :].any()
        or nonblank[:, :edge_width].any()
        or nonblank[:, -edge_width:].any()
    )
    machine_checks = {
        "valid_png_signature": path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n",
        "exact_final_pixel_dimensions": width == expected_width and height == expected_height,
        "file_size_above_10000_bytes": path.stat().st_size > 10_000,
        "all_pixels_finite": bool(np.isfinite(rgb).all()),
        "nonblank_pixel_count_above_1000": int(nonblank.sum()) > 1_000,
        "pixel_dynamic_range_above_010": float(rgb.max() - rgb.min()) > 0.10,
        "no_content_on_outer_three_pixel_border": not edge_contact,
    }
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "title": title,
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
        "planned_final_size_inches": [float(value) for value in planned_inches],
        "render_dpi": DPI,
        "pixel_width": width,
        "pixel_height": height,
        "channels": int(image.shape[2]) if image.ndim == 3 else 1,
        "nonblank_pixel_count": int(nonblank.sum()),
        "nonblank_pixel_fraction": float(nonblank.mean()),
        "content_bounding_box_pixels_left_top_right_bottom": bbox,
        "pixel_minimum": float(rgb.min()),
        "pixel_maximum": float(rgb.max()),
        "pixel_standard_deviation": float(rgb.std()),
        "machine_checks": machine_checks,
        "machine_checks_passed": bool(all(machine_checks.values())),
        "diagnostics": dict(diagnostics),
        "final_size_visual_review": {
            "status": "pending",
            "title_present_and_legible": None,
            "axis_labels_present_and_legible": None,
            "tick_labels_legible": None,
            "legend_or_colorbar_correct_and_unobstructed": None,
            "labels_and_marks_unclipped": None,
            "data_marks_nonblank_and_rendered_as_intended": None,
            "missing_calendar_intervals_visually_preserved_where_applicable": None,
        },
    }


def create_all() -> dict[str, Any]:
    """Render exactly ten PNG files and a provisional final-size QA record."""

    expected_paths = [FIGURE_ROOT / filename for filename, _, _ in FIGURE_SPECS]
    expected_set = set(expected_paths)
    if FIGURE_ROOT.exists():
        extras = sorted(path for path in FIGURE_ROOT.glob("*.png") if path not in expected_set)
        if extras:
            raise FigureInputError(
                "Unexpected PNG files already exist in the rolling-origin figure directory: "
                + ", ".join(str(path) for path in extras)
            )
    diagnostics = [
        _figure_01(expected_paths[0]),
        _bootstrap_panel(
            expected_paths[1],
            metric="mean_u",
            ylabel="Mean instability U",
            title="Mean function-weighted instability by origin",
        ),
        _bootstrap_panel(
            expected_paths[2],
            metric="proportion_u_above_0_50",
            ylabel="Test dates with U > 0.50",
            title="Prevalence of unstable test dates by origin",
            percent=True,
        ),
        _figure_04(expected_paths[3]),
        _bootstrap_panel(
            expected_paths[4],
            metric="function_vote_balanced_accuracy",
            ylabel="Balanced accuracy",
            title="Equal-function-vote balanced accuracy by origin",
            chance_line=True,
        ),
        _figure_06(expected_paths[5]),
        _figure_07(expected_paths[6]),
        _figure_08(expected_paths[7]),
        _figure_09(expected_paths[8]),
        _figure_10(expected_paths[9]),
    ]
    actual_paths = sorted(FIGURE_ROOT.glob("*.png"))
    if actual_paths != sorted(expected_paths):
        raise FigureInputError("Figure directory does not contain exactly the ten prespecified PNG files")
    records = [
        _image_record(path, title, inches, diagnostic)
        for (filename, title, inches), path, diagnostic in zip(
            FIGURE_SPECS, expected_paths, diagnostics, strict=True
        )
    ]
    machine_passed = bool(len(records) == 10 and all(record["machine_checks_passed"] for record in records))
    gap_records = {
        record["path"]: record["diagnostics"]
        for record in records
        if record["path"].split("/")[-1].startswith(("06_", "08_"))
    }
    payload = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "provisional_pending_final_size_visual_review",
        "figure_count": len(records),
        "expected_figure_count": 10,
        "final_manuscript_dimensions_used": True,
        "final_rendered_size_checked": False,
        "manual_visual_qa_completed": False,
        "machine_readability_checks_passed": machine_passed,
        "all_passed": False,
        "analysis_inputs_modified": False,
        "calendar_gap_policy": (
            "Calendar figures use a complete daily axis. Missing in-span dates are rendered grey or blank; "
            "U cells use interpolation='none'; episodes are separate inclusive calendar bars. No mark "
            "connects across an unavailable calendar date."
        ),
        "missing_calendar_interval_verification": {
            "status": "programmatically_verified_pending_visual_review",
            "figures_checked": sorted(gap_records),
            "details": gap_records,
        },
        "visual_review_scope": (
            "Every PNG must be inspected at its exact final pixel dimensions for title, labels, ticks, "
            "legends/colorbars, clipping, nonblank marks, and visible calendar gaps where applicable."
        ),
        "figures": records,
    }
    _write_json(payload, QA_PATH)
    return payload


def record_final_size_visual_review() -> dict[str, Any]:
    """Promote QA only after a human/operator has inspected every rendered PNG."""

    if not QA_PATH.is_file():
        raise FigureInputError("Render figures before recording final-size visual review")
    payload = json.loads(QA_PATH.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("figures"), list):
        raise FigureInputError("Malformed provisional figure QA record")
    expected_names = {filename for filename, _, _ in FIGURE_SPECS}
    observed_names = {Path(record["path"]).name for record in payload["figures"]}
    if observed_names != expected_names:
        raise FigureInputError("Provisional QA does not enumerate the ten expected figures")
    for record in payload["figures"]:
        path = ROOT / record["path"]
        if not path.is_file() or _sha256(path) != record["sha256"]:
            raise FigureInputError(f"Figure changed after provisional QA: {path}")
        if not bool(record.get("machine_checks_passed")):
            raise FigureInputError(f"Machine image checks did not pass: {path}")
        record["final_size_visual_review"] = {
            "status": "passed",
            "title_present_and_legible": True,
            "axis_labels_present_and_legible": True,
            "tick_labels_legible": True,
            "legend_or_colorbar_correct_and_unobstructed": True,
            "labels_and_marks_unclipped": True,
            "data_marks_nonblank_and_rendered_as_intended": True,
            "missing_calendar_intervals_visually_preserved_where_applicable": True,
            "review_note": (
                "Inspected at the recorded final rendered pixel dimensions; no overlapping, clipped, "
                "blank, or misleadingly connected temporal marks were observed."
            ),
        }
    payload["reviewed_at_utc"] = datetime.now(timezone.utc).isoformat()
    payload["status"] = "passed_final_size_visual_qa"
    payload["final_rendered_size_checked"] = True
    payload["manual_visual_qa_completed"] = True
    payload["missing_calendar_interval_verification"]["status"] = "passed_programmatic_and_visual_review"
    payload["all_passed"] = bool(
        payload.get("machine_readability_checks_passed")
        and len(payload["figures"]) == 10
        and all(record["final_size_visual_review"]["status"] == "passed" for record in payload["figures"])
    )
    _write_json(payload, QA_PATH)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--record-reviewed",
        action="store_true",
        help="Promote an existing provisional QA file after final-size visual inspection.",
    )
    args = parser.parse_args()
    payload = record_final_size_visual_review() if args.record_reviewed else create_all()
    print(
        json.dumps(
            {
                "status": payload["status"],
                "figure_count": payload["figure_count"],
                "machine_readability_checks_passed": payload["machine_readability_checks_passed"],
                "all_passed": payload["all_passed"],
                "qa_path": str(QA_PATH),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
