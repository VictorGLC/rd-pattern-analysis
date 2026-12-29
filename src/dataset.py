"""Generate and load labeled Gray-Scott images from ZIP archives."""

from __future__ import annotations

from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
import re
from typing import Iterable, NamedTuple, TypedDict
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from simulation import simulate

IMAGE_NAME = re.compile(r"gs_r([\d.]+)_s([\d.]+)_n(\d+)\.png$")


class ZipImage(NamedTuple):
    """Location of one image inside a dataset archive."""

    archive: Path
    member: str


class LoadedDataset(TypedDict):
    """Images, encoded labels, and reproducible train/validation/test indices."""

    df: pd.DataFrame
    X: np.ndarray
    y_ratio: np.ndarray
    y_scale: np.ndarray
    ratios: list[float]
    scales: list[float]
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray


def image_filename(ratio: float, scale: float, seed: int) -> str:
    """Return the member name used for a simulated PNG."""
    return f"gs_r{ratio:06.3f}_s{scale:4.2f}_n{seed:04d}.png"


def generate_dataset(
    archive: Path, ratios: Iterable[float], scales: Iterable[float],
    n_seeds: int = 120, F: float = 0.100, K: float = 0.054,
) -> None:
    """Write one PNG per (ratio, scale, seed) to a ZIP archive."""
    archive.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
        for ratio in ratios:
            for scale in scales:
                for seed in range(n_seeds):
                    field, _ = simulate(ratio, scale, F, K, seed=seed)
                    buffer = BytesIO()
                    plt.imsave(buffer, field, cmap="gray", format="png")
                    bundle.writestr(image_filename(ratio, scale, seed), buffer.getvalue())


def list_dataset(archive: Path) -> pd.DataFrame:
    """List ZIP members in alphabetical order with their numeric labels."""
    if not archive.is_file():
        raise FileNotFoundError(f"Dataset archive not found: {archive}")
    with ZipFile(archive) as bundle:
        rows = []
        for member in sorted(bundle.namelist()):
            match = IMAGE_NAME.search(Path(member).name)
            if match:
                rows.append((ZipImage(archive, member), float(match[1]), float(match[2]), int(match[3])))
    if not rows:
        raise ValueError(f"No labeled PNG images in {archive}")
    return pd.DataFrame(rows, columns=["path", "ratio", "scale", "seed"])


def load_images(images: Iterable[ZipImage]) -> np.ndarray:
    """Load grayscale ZIP members as an (N, 64, 64, 1) float32 array."""
    locations = list(images)
    if not locations:
        raise ValueError("No images to load")
    with ExitStack() as stack:
        archives = {location.archive for location in locations}
        readers = {archive: stack.enter_context(ZipFile(archive)) for archive in archives}
        arrays = []
        for location in locations:
            with Image.open(BytesIO(readers[location.archive].read(location.member))) as image:
                arrays.append(np.asarray(image.convert("L"), dtype=np.float32) / 255)
    return np.stack(arrays)[..., None]


def split_indices(n: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return train (81%), validation (9%), and test (10%) indices."""
    train_val, test = train_test_split(np.arange(n), test_size=0.1, random_state=seed)
    train, validation = train_test_split(train_val, test_size=0.1, random_state=seed)
    return train, validation, test


def load_dataset(archive: Path) -> LoadedDataset:
    """Load images and labels from a ZIP archive with a seeded data split."""
    df = list_dataset(archive)
    ratios = sorted(map(float, df.ratio.unique()))
    scales = sorted(map(float, df.scale.unique()))
    train, validation, test = split_indices(len(df))
    return {
        "df": df,
        "X": load_images(df.path),
        "y_ratio": df.ratio.map(ratios.index).to_numpy(np.int32),
        "y_scale": df.scale.map(scales.index).to_numpy(np.int32),
        "ratios": ratios,
        "scales": scales,
        "train": train,
        "validation": validation,
        "test": test,
    }