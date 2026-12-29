"""Simulate the Gray-Scott reaction-diffusion model.

Diffusion coefficients are Du = ratio * scale and Dv = scale.
"""

from typing import TypedDict

import numpy as np
from scipy import ndimage

LAPLACIAN: np.ndarray = np.array([[1, 4, 1], [4, -20, 4], [1, 4, 1]]) / 6


class SimulationState(TypedDict):
    iterations: int
    simulation_status: str


def simulate(
    ratio: float, scale: float, F: float = 0.100, K: float = 0.054,
    seed: int = 0, size: int = 64, steps: int = 10_000, dt: float = 0.1,
) -> tuple[np.ndarray, SimulationState]:
    """Return the final concentration field and the stopping state."""
    u: np.ndarray = np.full((size, size), 0.2)
    v: np.ndarray = np.full((size, size), 0.5)
    v += np.random.RandomState(seed).random_sample(v.shape) * 0.4
    du: float = ratio * scale
    dv: float = scale
    lap_u: np.ndarray = np.empty_like(u)
    lap_v: np.ndarray = np.empty_like(v)

    status: str = "completed"
    for step in range(1, steps + 1):
        check: bool = step % 100 == 0
        if check:
            previous_u: np.ndarray = u.copy()

        ndimage.convolve(u, LAPLACIAN, output=lap_u, mode="wrap")
        ndimage.convolve(v, LAPLACIAN, output=lap_v, mode="wrap")
        next_u: np.ndarray = u + (-u * v * v + F * (1 - u) + du * lap_u) * dt
        next_v: np.ndarray = v + (u * v * v - (F + K) * v + dv * lap_v) * dt
        u, v = next_u, next_v

        if check:
            if np.ptp(u) < 0.001 or np.ptp(v) < 0.001:
                status = "uniform"
            elif np.isnan(np.sum(u)):
                status = "nan"
            elif np.allclose(u, previous_u, atol=1e-5, rtol=0):
                status = "stable"
            if status != "completed":
                break

    return v, {"iterations": step, "simulation_status": status}


def normalize(field: np.ndarray, quantize: bool = True) -> np.ndarray:
    """Scale a field to a 64×64×1 float image; optionally use 8-bit levels."""
    image: np.ndarray = np.asarray(field, dtype=np.float32)
    amplitude: np.float32 = image.max() - image.min()
    image = (image - image.min()) / amplitude if amplitude > 1e-8 else np.zeros_like(image)
    if quantize:
        image = np.rint(image * 255) / 255
    return image[..., np.newaxis]


def simulate_image(
    ratio: float, scale: float, F: float, K: float, seed: int,
) -> tuple[np.ndarray, SimulationState]:
    """Simulate and normalize one image for a worker process."""
    field: np.ndarray
    state: SimulationState
    field, state = simulate(ratio, scale, F, K, seed=seed)
    return normalize(field), state