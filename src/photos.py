"""Prepare animal photos, extract 64x64 patches, and plot clusters."""

from __future__ import annotations

import matplotlib.pyplot as plt
from pathlib import Path
from typing import TypedDict
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Patch
from PIL import Image, ImageOps
from scipy.ndimage import distance_transform_edt, gaussian_filter
from sklearn.neighbors import NearestNeighbors

from config import DATA_DIR
from plots import FIGURE_WIDTH, cluster_color, sorted_clusters, format_decimal, cluster_label, hide_axes

PATCH_SIZE = 64  # Same size as the simulated images.
STRIDE = 32  # Half-overlapping patches.
MIN_COVERAGE = 0.9  # Minimum fraction of a patch covering the animal.
EDGE_MARGIN = 8  # Pixels excluded near the body edge.
BACKGROUND_CACHE = DATA_DIR / "rembg_cache"

SPECIES = {
    "arothron_stellatus": "Arothron stellatus",
    "orange_spot_rabbitfish": "Siganus guttatus",
    "siganus_vermiculatus": "Siganus vermiculatus",
    "spotted_eagle_ray": "Aetobatus narinari",
    "ornate_eagle_ray": "Aetomylaeus vespertilio",
}
COMMON_NAMES = {
    "arothron_stellatus": "Starry pufferfish",
    "orange_spot_rabbitfish-1": "Orange-spotted rabbitfish",
    "siganus_vermiculatus_1": "Vermiculated rabbitfish (1)",
    "siganus_vermiculatus_3": "Vermiculated rabbitfish (2)",
    "spotted_eagle_ray-2": "Spotted eagle ray",
    "ornate_eagle_ray": "Ornate eagle ray",
}


class PreparedPhoto(TypedDict):
    """Image patches and their positions in a prepared photo."""

    gray: np.ndarray
    patches: np.ndarray
    positions: list[tuple[int, int]]


class PhotoScaleInfo(TypedDict):
    """Pattern spacing and patch count for one photo."""

    photo: str
    species: str
    original_period_px: float | None
    final_period_px: float | None
    factor: float
    patch_count: int

def species_name(name: str) -> str:
    return next((e for prefix, e in SPECIES.items() if name.startswith(prefix)), name)


# Photo preparation

def remove_background(photo: Path) -> np.ndarray:
    """Return an RGBA photo without its background; cache the result."""
    cache = BACKGROUND_CACHE / f"{photo.stem}.png"
    if not cache.exists():
        from rembg import new_session, remove

        cache.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.array(remove(Image.open(photo).convert("RGB"), session=new_session("u2net")))).save(cache)
    return np.array(Image.open(cache).convert("RGBA"))


def grayscale_and_mask(photo: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return a grayscale image and an eroded body mask."""
    rgba = remove_background(photo)
    mask = rgba[..., 3] > 127
    gray = np.asarray(ImageOps.grayscale(Image.fromarray(rgba[..., :3])), dtype="float32") / 255
    gray[~mask] = 0
    return gray, distance_transform_edt(mask) > EDGE_MARGIN


def pattern_period(windows: np.ndarray) -> float | None:
    """Estimate pattern spacing in pixels from the average radial Fourier spectrum."""
    L = windows.shape[-1]
    hann = np.hanning(L)[:, None] * np.hanning(L)[None, :]
    P = np.mean([np.abs(np.fft.fft2((x - gaussian_filter(x, L / 8, mode="reflect")) * hann)) ** 2 for x in windows], axis=0)
    f = np.fft.fftfreq(L)
    radius = np.hypot(*np.meshgrid(f, f, indexing="ij"))
    ks = np.arange(3, L // 4)  # Cycles per window.
    spectrum = np.array([P[np.abs(radius - k / L) < 0.5 / L].mean() for k in ks])
    i = int(np.argmax(spectrum))
    if i in (0, len(spectrum) - 1):
        return None
    a, b, c = np.log(spectrum[i - 1:i + 2])  # Refine the spectral peak with a parabola.
    return L / (ks[i] + 0.5 * (a - c) / (a - 2 * b + c))


# Sanity check using stripes spaced 12 pixels apart.
assert abs(pattern_period((np.sin(2 * np.pi * np.arange(128) / 12)[None, :] * np.ones((128, 1)))[None]) - 12) < 0.5


def animal_pattern_period(gray: np.ndarray, mask: np.ndarray) -> float | None:
    """Try window sizes from 512 to 64 pixels and return the first reliable period."""
    for L in (512, 256, 128, PATCH_SIZE):
        windows = [gray[i:i + L, j:j + L]
                   for i in range(0, gray.shape[0] - L + 1, L // 2)
                   for j in range(0, gray.shape[1] - L + 1, L // 2)
                   if mask[i:i + L, j:j + L].mean() >= MIN_COVERAGE]
        if len(windows) >= 3 and (lam := pattern_period(np.array(windows))) is not None:
            return lam
    return None


def resize_image(gray: np.ndarray, mask: np.ndarray, factor: float) -> tuple[np.ndarray, np.ndarray]:
    size = (round(gray.shape[1] * factor), round(gray.shape[0] * factor))
    gray = np.asarray(Image.fromarray((gray * 255).astype("uint8")).resize(size, Image.Resampling.LANCZOS), dtype="float32") / 255
    mask = np.asarray(Image.fromarray((mask * 255).astype("uint8")).resize(size, Image.Resampling.NEAREST)) > 127
    return gray, mask


def extract_patches(gray: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Extract normalized 64x64 patches with at least 90% body coverage."""
    patches, positions = [], []
    for i in range(0, gray.shape[0] - PATCH_SIZE + 1, STRIDE):
        for j in range(0, gray.shape[1] - PATCH_SIZE + 1, STRIDE):
            if mask[i:i + PATCH_SIZE, j:j + PATCH_SIZE].mean() >= MIN_COVERAGE:
                t = gray[i:i + PATCH_SIZE, j:j + PATCH_SIZE]
                patches.append((t - t.min()) / (t.max() - t.min() + 1e-8))
                positions.append((i, j))
    return np.array(patches, dtype="float32").reshape(-1, PATCH_SIZE, PATCH_SIZE, 1), positions


def prepare_photo(photo: Path, target_period: float) -> tuple[PreparedPhoto, PhotoScaleInfo]:
    """Match the target pattern spacing and extract photo patches."""
    gray, mask = grayscale_and_mask(photo)
    lam = animal_pattern_period(gray, mask)
    factor = 1.0 if lam is None else float(np.clip(target_period / lam, 0.1, 3))
    if factor != 1.0:
        gray, mask = resize_image(gray, mask, factor)
    patches, positions = extract_patches(gray, mask)
    scale_info = {"photo": photo.stem, "species": species_name(photo.stem), "original_period_px": lam,
              "final_period_px": lam and lam * factor, "factor": factor, "patch_count": len(patches)}
    return {"gray": gray, "patches": patches, "positions": positions}, scale_info


def photo_palette(photo: Path) -> LinearSegmentedColormap:
    """Build a two-color map from the animal photo."""
    rgba = remove_background(photo)
    rgb = rgba[..., :3][rgba[..., 3] > 127] / 255
    luminance = rgb @ np.array([0.299, 0.587, 0.114])
    lo, hi = np.quantile(luminance, [0.1, 0.9])
    return LinearSegmentedColormap.from_list(photo.stem, [rgb[luminance <= lo].mean(0), rgb[luminance >= hi].mean(0)])


# Measurements

def prediction_table(p_ratio: np.ndarray, p_scale: np.ndarray, ratios: list[float], scales: list[float]) -> pd.DataFrame:
    """Summarize softmax predictions with expected values and peak probabilities."""
    return pd.DataFrame({"ratio": p_ratio @ np.array(ratios), "peak_ratio": p_ratio.max(1),
                         "scale": p_scale @ np.array(scales), "peak_scale": p_scale.max(1)})


def relative_simulation_distance(z: np.ndarray, z_sim: np.ndarray) -> float:
    """Compare photo-to-simulation distance with simulation neighbor distance."""
    d_q = NearestNeighbors(n_neighbors=1).fit(z_sim).kneighbors(z)[0][:, 0]
    d_s = NearestNeighbors(n_neighbors=2).fit(z_sim).kneighbors(z_sim)[0][:, 1]
    return np.median(d_q) / np.median(d_s)


def cluster_composition(labels: np.ndarray, origin: np.ndarray) -> pd.DataFrame:
    """Return each cluster's percentage composition by photo."""
    tab = pd.crosstab(pd.Series(labels, name="cluster"), pd.Series(origin, name="photo"), normalize="index").mul(100).round(1)
    tab.insert(0, "n", pd.Series(labels).value_counts().sort_index())
    return tab


# Figures

def color_photo(photo: Path, shape: tuple[int, int]) -> np.ndarray:
    rgba = remove_background(photo)
    rgb = rgba[..., :3].copy()
    rgb[rgba[..., 3] <= 127] = 0
    return np.asarray(Image.fromarray(rgb).resize((shape[1], shape[0]), Image.Resampling.LANCZOS))


def plot_patches(photos: list[Path], data: dict[str, PreparedPhoto]) -> Figure:
    """Show prepared photos with the center of each patch outlined in green."""
    ncol = 2 if len(photos) > 1 else 1
    nlin = int(np.ceil(len(photos) / ncol))
    fig, axes = plt.subplots(nlin, ncol, figsize=(FIGURE_WIDTH, 2.3 * nlin), squeeze=False)
    for ax in axes.flat:
        hide_axes(ax)
    d = (PATCH_SIZE - STRIDE) / 2
    for ax, photo in zip(axes.flat, photos):
        r = data[photo.stem]
        rows, cols = np.nonzero(r["gray"] > 0)
        i0, j0 = max(rows.min() - 10, 0), max(cols.min() - 10, 0)
        ax.imshow(color_photo(photo, r["gray"].shape)[i0:rows.max() + 10, j0:cols.max() + 10])
        for i, j in r["positions"]:
            ax.add_patch(plt.Rectangle((j - j0 + d, i - i0 + d), STRIDE, STRIDE, fill=False, edgecolor="lime", linewidth=0.6))
        ax.set_title(f"{COMMON_NAMES.get(photo.stem, photo.stem)} - {len(r['patches'])} patches")
    fig.tight_layout(h_pad=0.8, w_pad=0.8)
    return fig


def plot_mosaic(gray: np.ndarray, positions: list[tuple[int, int]], labels: np.ndarray, gap: int = 2) -> Figure:
    """Draw a patch mosaic with borders colored by cluster."""
    d = (PATCH_SIZE - STRIDE) // 2
    cluster = {(i + d, j + d): c for (i, j), c in zip(positions, labels)}
    oi, oj = next(iter(cluster))
    rows, cols = np.nonzero(gray > 0)
    ys = range(oi + (rows.min() - oi) // STRIDE * STRIDE, rows.max() + 1, STRIDE)
    xs = range(oj + (cols.min() - oj) // STRIDE * STRIDE, cols.max() + 1, STRIDE)
    canvas = np.ones((len(ys) * STRIDE, len(xs) * STRIDE, 3))
    borders = []
    for a, y in enumerate(ys):
        for b, x in enumerate(xs):
            ty, tx = a * STRIDE + gap, b * STRIDE + gap
            target = canvas[ty:(a + 1) * STRIDE - gap, tx:(b + 1) * STRIDE - gap]
            if (y, x) in cluster:
                tile = gray[y + gap:y + STRIDE - gap, x + gap:x + STRIDE - gap, None]
                target[:tile.shape[0], :tile.shape[1]] = tile
                borders.append((tx - 0.5, ty - 0.5, cluster[(y, x)]))
            else:
                target[:] = to_rgb("#4d4d4d")  # Cell without a patch.
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH * 0.8, FIGURE_WIDTH * 0.8 * canvas.shape[0] / canvas.shape[1] + 0.45))
    ax.imshow(canvas)
    hide_axes(ax)
    side = STRIDE - 2 * gap
    for x, y, c in borders:
        ax.add_patch(plt.Rectangle((x + 1, y + 1), side - 2, side - 2, fill=False, edgecolor=cluster_color(c),
                                   linewidth=1.4, linestyle=(0, (2, 1)) if c == -1 else "-"))
    clusters = sorted_clusters(labels)
    ax.legend([Patch(facecolor="none", edgecolor=cluster_color(c), linewidth=1.5, linestyle="--" if c == -1 else "-") for c in clusters],
              [cluster_label(c) for c in clusters], loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=min(len(clusters), 4), frameon=False)
    return fig


def plot_gallery(patches: np.ndarray, z: np.ndarray, labels: np.ndarray, img_sim: np.ndarray, z_sim: np.ndarray, sup: pd.DataFrame, cmap: LinearSegmentedColormap, n_q: int = 6, n_viz: int = 4) -> Figure:
    """Show sample patches and the closest simulations for each cluster."""
    clusters = sorted_clusters(labels)
    nn = NearestNeighbors(n_neighbors=n_viz).fit(z_sim)
    rng = np.random.default_rng(42)
    ncol = n_q + 1 + n_viz
    side = FIGURE_WIDTH / (ncol + 1.2)
    fig, axes = plt.subplots(len(clusters), ncol, figsize=(FIGURE_WIDTH, side * len(clusters) * 1.45), squeeze=False,
                             gridspec_kw={"width_ratios": [1] * n_q + [0.35] + [1] * n_viz})
    for row, c in zip(axes, clusters):
        idx = np.flatnonzero(labels == c)
        for ax in row:
            hide_axes(ax)
        for ax, i in zip(row[:n_q], rng.choice(idx, min(n_q, len(idx)), replace=False)):
            ax.imshow(patches[i, ..., 0], cmap=cmap, vmin=0, vmax=1)
        if c != -1:  # Noise has no representative center.
            for ax, i in zip(row[n_q + 1:], nn.kneighbors(z[idx].mean(0, keepdims=True))[1][0]):
                ax.imshow(img_sim[i, ..., 0], cmap=cmap, vmin=0, vmax=1)
                ax.set_title(f"r = {format_decimal(sup.ratio[i])}\ns = {format_decimal(sup.scale[i], 2)}", fontsize=6.5, pad=2)
        row[0].text(-0.12, 0.5, cluster_label(c, len(idx)), transform=row[0].transAxes, ha="right", va="center")
    fig.subplots_adjust(left=1.2 / (ncol + 1.2), right=1, wspace=0.06, hspace=0.6, top=0.96, bottom=0.01)
    return fig


def plot_combined_grid(patches: np.ndarray, labels: np.ndarray, origin: np.ndarray, colormaps: dict[str, LinearSegmentedColormap], n_q: int = 8) -> Figure:
    """Show combined clusters, coloring borders by source photo."""
    photos = list(dict.fromkeys(origin))
    photo_color = {f: plt.get_cmap("tab10")(k) for k, f in enumerate(photos)}
    clusters = sorted_clusters(labels)
    rng = np.random.default_rng(42)
    side = FIGURE_WIDTH / (n_q + 1.3)
    height = side * len(clusters) * 1.08 + 0.5
    fig, axes = plt.subplots(len(clusters), n_q, figsize=(FIGURE_WIDTH, height), squeeze=False)
    for row, c in zip(axes, clusters):
        idx = np.flatnonzero(labels == c)
        for ax in row:
            hide_axes(ax)
        for ax, i in zip(row, rng.choice(idx, min(n_q, len(idx)), replace=False)):
            ax.imshow(patches[i, ..., 0], cmap=colormaps[origin[i]], vmin=0, vmax=1)
            for s in ax.spines.values():
                s.set_visible(True)
                s.set_color(photo_color[origin[i]])
                s.set_linewidth(2.2)
        row[0].text(-0.12, 0.5, cluster_label(c, len(idx)), transform=row[0].transAxes, ha="right", va="center")
    fig.legend([Patch(facecolor="none", edgecolor=photo_color[f], linewidth=2.2) for f in photos],
               [COMMON_NAMES.get(f, f) for f in photos], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 0))
    fig.subplots_adjust(left=1.3 / (n_q + 1.3), right=1, wspace=0.08, hspace=0.1, top=0.99, bottom=0.5 / height + 0.02)
    return fig
