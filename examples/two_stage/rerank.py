"""Ranks the candidates of a first stage with a multi-vector model, and makes one vector per text from its tokens.

Needs NumPy only, so the file can be copied into an application. Token vectors are arrays ``(tokens, dim)`` at unit
length, as ``encode_query`` and ``encode_document`` of the model return them with ``convert_to_numpy=True``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

SPARSE_WEIGHT = 0.1


def maxsim(query: np.ndarray, documents: Sequence[np.ndarray]) -> np.ndarray:
    """The mean over the query's tokens of each one's best similarity in each document, ``(documents,)``."""
    vectors = np.concatenate(documents).astype(np.float32)
    starts = np.cumsum([0, *(len(document) for document in documents[:-1])])
    similarity = np.asarray(query, dtype=np.float32) @ vectors.T

    scores: np.ndarray = np.maximum.reduceat(similarity, starts, axis=1).mean(axis=0)
    return scores


def rerank(
    query: np.ndarray,
    candidates: Sequence[int],
    documents: Sequence[np.ndarray],
    sparse_scores: Sequence[float] | None = None,
    depth: int = 10,
) -> list[int]:
    """The best ``depth`` candidates, best first.

    Args:
        query: the query's token vectors.
        candidates: positions in ``documents``, in the order of the first stage.
        documents: the token vectors of every document; only the candidates are read.
        sparse_scores: the first stage's scores of the candidates, to be added when it is the sparse model
            muscari-ja-310m-sae. Each is divided by the largest, which is the largest over the whole corpus as
            long as the first stage returns its best document, and weighted by 0.1.
    """
    if not len(candidates):
        return []

    scores = maxsim(query, [documents[index] for index in candidates])
    if sparse_scores is not None:
        given = np.asarray(sparse_scores, dtype=np.float32)
        scores = scores + SPARSE_WEIGHT * given / given.max()

    order = np.argsort(-scores, kind="stable")[:depth]
    return [candidates[index] for index in order]


def unit(vectors: np.ndarray) -> np.ndarray:
    """Rows at unit length."""
    scaled: np.ndarray = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    return scaled


def text_means(texts: Sequence[np.ndarray]) -> np.ndarray:
    """The mean token vector of each text at unit length, ``(texts, dim)`` float32."""
    return unit(np.stack([np.asarray(text, dtype=np.float32).mean(axis=0) for text in texts]))


def centred(means: np.ndarray, common: np.ndarray) -> np.ndarray:
    """``means`` without the part that all texts of their side share, back at unit length.

    ``common`` is the mean of the documents' vectors for documents, and that of a sample of queries for queries:
    the two sides have different prompts, so each loses its own.
    """
    return unit(means - common)


def fused(lists: Sequence[Sequence[int]], count: int, k: int = 60) -> list[int]:
    """The best ``count`` documents by reciprocal rank fusion of the best ``count`` of each list."""
    sums: dict[int, float] = {}
    for ranked in lists:
        for rank, document in enumerate(ranked[:count], start=1):
            sums[document] = sums.get(document, 0.0) + 1 / (k + rank)

    return sorted(sums, key=lambda document: -sums[document])[:count]
