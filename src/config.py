"""Shared paths and parameters for the thesis experiments."""

from pathlib import Path

ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = ROOT / "data"
PHOTOS_DIR: Path = DATA_DIR / "animals"
MODELS_DIR: Path = ROOT / "models"
RESULTS_DIR: Path = ROOT / "results"

# Supervised dataset versions used in the ratio refinement experiment.
DATASET_VERSIONS: dict[str, list[float]] = {
    "initial": [5, 6, 7, 8, 10, 12, 15],
    "stage1": [5, 5.854, 6.796, 8.62, 10.033, 11.83, 15],
    "intermediate": [5, 5.854, 6.796, 7.708, 8.62, 10.033, 11.83, 15],
    "final": [5, 5.754, 6.502, 7.726, 9.039, 10.169, 11.789, 15],
}
RATIOS: list[float] = DATASET_VERSIONS["final"]
SCALES: list[float] = [0.05, 0.10, 0.15]
TRAIN_F: float = 0.100
TRAIN_K: float = 0.054
FK_PAIRS: list[tuple[float, float]] = [
    (0.100, 0.054),
    (0.100, 0.056),
    (0.110, 0.054),
    (0.100, 0.064),
    (0.080, 0.064),
    (0.040, 0.050),
]


def dataset_archive(version: str = "final") -> Path:
    """Return the ZIP path for a labeled dataset version."""
    if version not in DATASET_VERSIONS:
        raise ValueError(f"Unknown dataset version: {version}")
    return DATA_DIR / f"dataset_{version}.zip"


def fk_key(F: float, K: float) -> str:
    """Format a reaction pair as a stable filename stem."""
    return f"f_{F:.3f}_k_{K:.3f}".replace(".", "_")