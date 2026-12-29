"""Generate 1,000 Gray-Scott simulations per reaction parameter pair."""

from __future__ import annotations

import random
from pathlib import Path
from typing import TypedDict
import keras
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from cnn import predict
from config import RATIOS, RESULTS_DIR, SCALES, fk_key
from simulation import simulate_image

EXPERIMENT_DIR: Path = RESULTS_DIR / "experiments"
class ExperimentData(TypedDict):
    """Saved simulation images, CNN outputs, and labels for one (F, K) pair."""

    df: pd.DataFrame
    images: np.ndarray
    embeddings: np.ndarray
    ratio_probabilities: np.ndarray
    scale_probabilities: np.ndarray
    name: str


def sample_parameters(n: int, seed: int = 42) -> list[tuple[int, float]]:
    """Sample integer ratios from 5 to 15 and scales with a fixed seed."""
    rng = random.Random(seed)
    return [(rng.randint(5, 15), rng.choice(SCALES)) for _ in range(n)]


def generate_experiment(model: keras.Model, F: float, K: float, n: int = 1000) -> None:
    """Simulate images and save CNN predictions and embeddings."""
    parameters = sample_parameters(n)
    with ProcessPoolExecutor() as executor:  # Independent simulations run in worker processes.
        simulations = list(executor.map(simulate_image, *zip(*[(r, s, F, K, i) for i, (r, s) in enumerate(parameters)]), chunksize=8))
    images = np.stack([img for img, _ in simulations])
    p_ratio, p_scale, embeddings = predict(model, images)

    df = pd.DataFrame(parameters, columns=["ratio_generated", "scale_generated"])
    df.insert(0, "image_id", range(n))
    df["F"], df["K"], df["seed"] = F, K, range(n)
    df = df.join(pd.DataFrame([state for _, state in simulations]))
    df["ratio_predicted"] = np.array(RATIOS)[p_ratio.argmax(1)]
    df["scale_predicted"] = np.array(SCALES)[p_scale.argmax(1)]
    df["ratio_confidence"] = p_ratio.max(1)
    df["scale_confidence"] = p_scale.max(1)

    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(EXPERIMENT_DIR / f"{fk_key(F, K)}.csv", index=False)
    np.savez_compressed(EXPERIMENT_DIR / f"{fk_key(F, K)}.npz", images=images, embeddings=embeddings,
                        ratio_probabilities=p_ratio, scale_probabilities=p_scale)


def experiment_exists(F: float, K: float) -> bool:
    return (EXPERIMENT_DIR / f"{fk_key(F, K)}.npz").exists()


def load_experiment(F: float, K: float) -> ExperimentData:
    """Load the table, images, and embeddings for one (F, K) pair."""
    with np.load(EXPERIMENT_DIR / f"{fk_key(F, K)}.npz") as archive:
        arrays: dict[str, np.ndarray] = {key: archive[key] for key in archive.files}
    return {
        "df": pd.read_csv(EXPERIMENT_DIR / f"{fk_key(F, K)}.csv"),
        "images": arrays["images"],
        "embeddings": arrays["embeddings"],
        "ratio_probabilities": arrays["ratio_probabilities"],
        "scale_probabilities": arrays["scale_probabilities"],
        "name": f"F = {F:.3f}, K = {K:.3f}",
    }
