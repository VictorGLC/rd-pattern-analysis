"""Plotting helpers shared by the notebooks."""

from __future__ import annotations

import matplotlib.pyplot as plt
from pathlib import Path
from collections.abc import Callable, Sequence
from typing import Protocol
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import ConfusionMatrixDisplay

class TrainingHistory(Protocol):
    """The metric curves returned by Keras model.fit."""

    history: dict[str, list[float]]

FIGURE_WIDTH: float = 6.3  # inches, matching the thesis text width

CLUSTER_COLORS: list[str] = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#9a6324",
                "#000075", "#bfef45", "#469990", "#800000", "#ffd60a", "#808000", "#dcbeff", "#fabed4", "#aaffc3"]


def thesis_style() -> None:
    """Use print-friendly 9 pt text and thesis-sized figures."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.title_fontsize": 8,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def format_decimal(v: float, casas: int | None = None) -> str:
    """Format a number with a decimal comma for thesis figures."""
    return (f"{v:g}" if casas is None else f"{v:.{casas}f}").replace(".", ",")


COMMA_FORMATTER = FuncFormatter(lambda v, _: format_decimal(round(v, 6)))


def cluster_color(c: int) -> str:
    return "#9a9a9a" if c == -1 else CLUSTER_COLORS[c % len(CLUSTER_COLORS)]


def cluster_label(c: int, n: int | None = None) -> str:
    base = "Noise" if c == -1 else f"Cluster {c}"
    return base if n is None else f"{base}\n(n = {n})"


def sorted_clusters(labels: np.ndarray) -> list[int]:
    """Return cluster IDs in order, with noise (-1) last."""
    labels = np.asarray(labels)
    return sorted(set(labels) - {-1}) + ([-1] if (labels == -1).any() else [])


def hide_axes(ax: Axes) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def save_figure(fig: Figure, path: Path, show: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    if show:
        plt.show()
    else:
        plt.close(fig)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, classes: Sequence[float], titulo: str) -> None:
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=range(len(classes)), display_labels=classes, cmap="Blues", xticks_rotation=45
    )
    plt.title(titulo)
    plt.show()


def training_curves(history: TrainingHistory) -> None:
    plt.figure(figsize=(8, 4))
    for key, label in [("ratio_accuracy", "ratio"), ("scale_accuracy", "scale")]:
        plt.plot(history.history[key], label=f"train ({label})")
        plt.plot(history.history[f"val_{key}"], "--", label=f"validation ({label})")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.ylim(0, 1)
    plt.legend()
    plt.show()


def cluster_gallery(images: np.ndarray, labels: np.ndarray, n: int = 8, titulo: Callable[[int], str] | None = None, seed: int = 42, cmap: str = "gray") -> Figure:
    """Draw one row per cluster with up to n sampled images."""
    clusters = sorted_clusters(labels)
    rng = np.random.default_rng(seed)
    side = FIGURE_WIDTH / (n + 1.3)
    fig, axes = plt.subplots(len(clusters), n, figsize=(FIGURE_WIDTH, side * len(clusters) * 1.3), squeeze=False)
    for row, c in zip(axes, clusters):
        idx = np.flatnonzero(labels == c)
        for ax in row:
            hide_axes(ax)
        for ax, i in zip(row, rng.choice(idx, min(n, len(idx)), replace=False)):
            ax.imshow(images[i, ..., 0], cmap=cmap, vmin=0, vmax=1)
            if titulo:
                ax.set_title(titulo(i), fontsize=6.5, pad=2)
        row[0].text(-0.12, 0.5, cluster_label(c, len(idx)), transform=row[0].transAxes, ha="right", va="center")
    fig.subplots_adjust(left=1.3 / (n + 1.3), right=1, wspace=0.06, hspace=0.4, top=0.97, bottom=0.01)
    return fig


def scatter_3d(ax: Axes, xyz: np.ndarray, labels: np.ndarray, titulo: str = "") -> None:
    """Draw a 3D scatterplot with one color per cluster."""
    for c in sorted_clusters(labels):
        k = labels == c
        ax.scatter(*xyz[k].T, s=6 if c != -1 else 8, color=cluster_color(c), marker="x" if c == -1 else "o",
                   linewidths=0.6, depthshade=False, alpha=0.9, label=cluster_label(c, k.sum()).replace("\n", " "))
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.tick_params(labelsize=6)
    ax.view_init(elev=30, azim=-65)
    ax.set_title(titulo)
