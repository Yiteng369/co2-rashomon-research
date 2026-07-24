"""Publication-oriented pilot figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def plot_instability_timeline(points: pd.DataFrame, path: Path, station_id: str) -> None:
    x = pd.to_datetime(points.get("target_timestamp", points.index))
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True, constrained_layout=True)

    axes[0].plot(x, points["p_increase"], color="#255f85", linewidth=1.1, label="Model vote")
    axes[0].scatter(
        x,
        points["true_class"],
        c=np.where(points["true_class"].to_numpy() == 1, "#2f855a", "#c53030"),
        s=9,
        alpha=0.55,
        label="Observed class",
    )
    axes[0].axhline(0.5, color="0.45", linestyle="--", linewidth=0.8)
    axes[0].set_ylabel("Proportion predicting increase")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].legend(loc="upper right", frameon=False, ncol=2)

    axes[1].plot(x, points["instability"], color="#805ad5", linewidth=1.1)
    axes[1].fill_between(x, 0, points["instability"], color="#805ad5", alpha=0.15)
    axes[1].set_ylabel("Instability $4p(1-p)$")
    axes[1].set_xlabel("Target date")
    axes[1].set_ylim(-0.02, 1.02)
    fig.suptitle(f"Point-level Rashomon instability — {station_id}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_instability_histogram(
    structural_points: pd.DataFrame,
    functional_points: pd.DataFrame,
    path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    bins = np.linspace(0, 1, 21)
    ax.hist(
        structural_points["instability"],
        bins=bins,
        alpha=0.55,
        label="Tree weighted",
        color="#3182ce",
    )
    ax.hist(
        functional_points["instability"],
        bins=bins,
        alpha=0.55,
        label="Unique functions",
        color="#dd6b20",
    )
    ax.set_xlabel("Point-level instability")
    ax.set_ylabel("Test dates")
    ax.legend(frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_instability_drivers(points: pd.DataFrame, path: Path) -> None:
    candidates = [
        ("co2_std_7", "7-day CO2 variability"),
        ("co2_slope_7", "7-day CO2 slope"),
        ("imputed_ratio_30", "30-day imputed ratio"),
    ]
    available = [(column, label) for column, label in candidates if column in points.columns]
    if not available:
        return
    fig, axes = plt.subplots(1, len(available), figsize=(4 * len(available), 3.5), constrained_layout=True)
    axes_array = np.atleast_1d(axes)
    for ax, (column, label) in zip(axes_array, available, strict=True):
        values = points[column].abs() if column == "co2_slope_7" else points[column]
        ax.scatter(values, points["instability"], s=12, alpha=0.45, color="#2b6cb0")
        ax.set_xlabel(label)
        ax.set_ylabel("Instability")
        ax.set_ylim(-0.02, 1.02)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

