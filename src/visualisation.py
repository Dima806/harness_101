"""Shared plotting helpers for the notebooks and the app.

Static matplotlib figures, styled for readability: a white surface, recessive grid and
axes, thin marks, dark text inks, and direct value labels so identity never rests on
colour alone. Colours are the validated default categorical palette (light mode), used
in slot order.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from src.config import REPO_ROOT

FIGURES_DIR = REPO_ROOT / "outputs" / "figures"

# Validated default categorical palette (light surface), in slot order.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = "#191919"
INK_SOFT = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"


def apply_style() -> None:
    """Set readable, consistent matplotlib defaults for every figure."""

    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 130,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": INK_SOFT,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 1.0,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "text.color": INK,
            "legend.fontsize": 10,
            "legend.frameon": False,
            "font.size": 11,
        }
    )


def save_figure(fig: Figure, name: str) -> Path:
    """Save ``fig`` as a PNG under outputs/figures and return its path."""

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor=SURFACE)
    return path


def _percent_labels(ax: plt.Axes, bars: Sequence, values: Sequence[float]) -> None:
    for bar, value in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{value:.0%}",
            ha="center",
            va="bottom",
            fontsize=10,
            color=INK,
        )


def success_bars(
    labels: Sequence[str],
    rates: Sequence[float],
    title: str,
    subtitle: str | None = None,
    ylabel: str = "task success rate",
) -> Figure:
    """A single-series percentage bar chart (the harness climb)."""

    apply_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    bars = ax.bar(range(len(labels)), rates, width=0.62, color=PALETTE[0])
    _percent_labels(ax, bars, rates)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(ylabel)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", visible=False)
    ax.set_title(title, pad=26 if subtitle else 12)
    if subtitle:
        ax.text(
            0.5, 1.03, subtitle, transform=ax.transAxes, ha="center", fontsize=9, color=INK_SOFT
        )
    return fig


def grouped_bars(
    categories: Sequence[str],
    series: dict[str, Sequence[float]],
    title: str,
    ylabel: str = "task success rate",
    as_percent: bool = True,
) -> Figure:
    """Grouped bars for several series across categories (identity via the legend)."""

    apply_style()
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    names = list(series)
    group_width = 0.8
    width = group_width / len(names)
    for slot, name in enumerate(names):
        offsets = [i - group_width / 2 + width * (slot + 0.5) for i in range(len(categories))]
        ax.bar(offsets, series[name], width=width * 0.94, color=PALETTE[slot], label=name)
    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels(categories)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    if as_percent:
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.legend(ncol=min(len(names), 4), loc="upper left")
    ax.set_title(title)
    return fig


def line_chart(
    x: Sequence[float],
    series: dict[str, Sequence[float]],
    title: str,
    xlabel: str,
    ylabel: str,
    annotations: Sequence[tuple[str, float, float]] | None = None,
    as_percent: bool = True,
) -> Figure:
    """A line chart with lines named at their right end, plus optional annotated points."""

    apply_style()
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for slot, (name, values) in enumerate(series.items()):
        ax.plot(
            x, values, color=PALETTE[slot], linewidth=2.0, marker="o", markersize=6, label=name
        )
    ax.legend(loc="upper left", ncol=min(len(series), 3))
    for label, px, py in annotations or []:
        ax.scatter([px], [py], color=INK, zorder=5, s=36)
        ax.annotate(
            label,
            (px, py),
            textcoords="offset points",
            xytext=(8, 10),
            fontsize=9,
            color=INK,
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if as_percent:
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.margins(x=0.12)
    ax.set_title(title)
    return fig


def horizontal_bars(
    labels: Sequence[str],
    values: Sequence[float],
    title: str,
    xlabel: str,
) -> Figure:
    """A single-series horizontal bar chart (failure attribution)."""

    apply_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    positions = range(len(labels))
    bars = ax.barh(list(positions), list(values), color=PALETTE[0], height=0.6)
    for bar, value in zip(bars, values, strict=True):
        ax.text(
            bar.get_width() + max(values) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.0f}",
            va="center",
            fontsize=10,
            color=INK,
        )
    ax.set_yticks(list(positions))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    ax.set_title(title)
    return fig
