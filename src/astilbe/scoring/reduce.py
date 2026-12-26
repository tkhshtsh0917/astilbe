"""Ways to make a vector smaller: int8, sign bits and a PCA basis.

The int8 scale (one per vector) and the sign bits at unit length are this project's choices.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from astilbe.scoring import stores

PCA_SAMPLE = 1_000_000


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


def pca_basis(store: Path, dims: int) -> np.ndarray:
    """The ``dims`` leading principal directions ``(dims, dim)`` of a seeded sample of the store's document tokens."""
    tokens = stores.open_tokens(store, "documents")
    rng = np.random.default_rng(42)
    chosen = np.sort(rng.choice(len(tokens.vectors), size=min(PCA_SAMPLE, len(tokens.vectors)), replace=False))
    sample = np.asarray(tokens.vectors[chosen], dtype=np.float64)
    sample -= sample.mean(axis=0)
    _, vectors = np.linalg.eigh(sample.T @ sample)
    basis: np.ndarray = vectors[:, ::-1][:, :dims].T
    return basis
