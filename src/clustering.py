"""Clustering methods for the embedding analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors


def kmeans_sweep(X: np.ndarray, k_max: int = 10, seed: int = 42) -> tuple[dict[int, KMeans], list[float], pd.DataFrame]:
    """Fit K-Means for k = 1..k_max; return inertia and silhouette scores."""
    models, inertias, silhouettes = {}, [], []
    for k in range(1, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        models[k] = km
        inertias.append(km.inertia_)
        if k >= 2:
            silhouettes.append({"k": k, "silhouette": silhouette_score(X, km.labels_)})
    return models, inertias, pd.DataFrame(silhouettes)


def k_distance(X: np.ndarray, k: int = 10) -> np.ndarray:
    """Return sorted distances to each point's k-th neighbor."""
    return np.sort(NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X)[0][:, -1])


def elbow_epsilon(d: np.ndarray) -> float:
    """Find the elbow of the normalized k-distance curve."""
    x = np.linspace(0, 1, len(d))
    y = (d - d[0]) / (d[-1] - d[0])
    return float(d[np.argmax(x - y)])


def p95_epsilon(X: np.ndarray, k: int = 10, q: float = 0.95) -> float:
    """Return the 95th percentile of positive neighbor distances."""
    u = np.unique(X, axis=0)
    d = NearestNeighbors(n_neighbors=min(k, len(u))).fit(u).kneighbors(u)[0][:, -1]
    return float(np.quantile(d[d > 0], q))


def density_cluster(z: np.ndarray, min_samples: int = 10, hdb_min_cluster: int = 50, hdb_min_samples: int = 3) -> tuple[np.ndarray, PCA, dict[str, float], dict[str, np.ndarray]]:
    """Run DBSCAN and HDBSCAN on the first three principal components."""
    pca = PCA(n_components=3, random_state=42).fit(z)
    z3 = pca.transform(z)
    eps = {"DBSCAN_p95": p95_epsilon(z3, min_samples), "DBSCAN_elbow": elbow_epsilon(k_distance(z3, min_samples))}
    labels = {alg: DBSCAN(eps=e, min_samples=min_samples).fit_predict(z3) for alg, e in eps.items()}
    labels["HDBSCAN"] = HDBSCAN(min_cluster_size=hdb_min_cluster, min_samples=hdb_min_samples).fit_predict(z3)
    return z3, pca, eps, labels


def cluster_summary(labels: np.ndarray) -> dict[str, int]:
    """Count clusters and noise points (label -1)."""
    labels = np.asarray(labels)
    return {"clusters": len(set(labels) - {-1}), "noise": int((labels == -1).sum())}


# Sanity check: a flat curve followed by a steep rise has an elbow near 1.2.
_d = np.r_[np.linspace(1, 1.2, 800), np.linspace(1.2, 10, 200)]
assert abs(elbow_epsilon(_d) - 1.2) < 0.05
