"""Separability metrics for embedding evaluation."""

from __future__ import annotations

import numpy as np


def fisher_trace(X: np.ndarray, y: np.ndarray) -> float:
    """Multivariate Fisher score: trace(S_B) / trace(S_W)."""
    mean = X.mean(axis=0)
    sb = sw = 0.0
    for c in np.unique(y):
        Xc = X[y == c]
        mc = Xc.mean(axis=0)
        sb += len(Xc) * np.sum((mc - mean) ** 2)
        sw += np.sum((Xc - mc) ** 2)
    return sb / sw
