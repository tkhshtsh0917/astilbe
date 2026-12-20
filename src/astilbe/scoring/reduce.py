"""Ways to make document vectors fewer or smaller: Ward pooling, int8, sign bits and a PCA basis.

Pooling tokens by hierarchical clustering follows Clavié, Chaffin and Adams, "Reducing the Footprint of
Multi-Vector Retrieval with Minimal Performance Impact via Token Pooling" (arXiv 2409.14683). This is our
own implementation, not theirs: the vectors of a document are clustered by Ward linkage on Euclidean
distances within windows of 512 tokens into ceil(n / factor) clusters, and each cluster is replaced by its
mean at unit length. The int8 scale (one per vector) and the sign bits are this project's choices.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from astilbe.scoring import phrases, stores

WINDOW = 512
PCA_SAMPLE = 1_000_000


def ward(vectors: np.ndarray, factor: int) -> np.ndarray:
    """Unit-length means of Ward clusters, ``ceil(n / factor)`` per window of 512 tokens."""
    pieces = []
    for start in range(0, len(vectors), WINDOW):
        window = vectors[start : start + WINDOW].astype(np.float64)
        if len(window) == 1:
            pieces.append(window.astype(np.float32))
            continue
        labels = fcluster(linkage(window, method="ward"), t=math.ceil(len(window) / factor), criterion="maxclust") - 1
        pieces.append(phrases.pooled(window, labels))

    return np.concatenate(pieces)


def unit(vectors: np.ndarray) -> np.ndarray:
    """Rows scaled to unit length."""
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def int8(vectors: np.ndarray) -> np.ndarray:
    """Rounded to 127 steps of each vector's largest magnitude, and back."""
    scale = np.abs(vectors).max(axis=1, keepdims=True) / 127
    return np.round(vectors / scale) * scale


def binary(vectors: np.ndarray) -> np.ndarray:
    """The sign of each component, at unit length."""
    return np.sign(vectors) / math.sqrt(vectors.shape[1])


def pca_basis(store: Path) -> np.ndarray:
    """The 64 leading principal directions ``(64, dim)`` of a seeded sample of the store's document tokens."""
    tokens = stores.open_tokens(store, "documents")
    rng = np.random.default_rng(42)
    chosen = np.sort(rng.choice(len(tokens.vectors), size=min(PCA_SAMPLE, len(tokens.vectors)), replace=False))
    sample = np.asarray(tokens.vectors[chosen], dtype=np.float64)
    sample -= sample.mean(axis=0)
    _, vectors = np.linalg.eigh(sample.T @ sample)
    basis: np.ndarray = vectors[:, ::-1][:, :64].T
    return basis
