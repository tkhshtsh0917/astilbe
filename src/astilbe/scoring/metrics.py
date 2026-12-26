"""Retrieval metrics computed from a matrix of scores, queries by documents.

nDCG@k: graded gains from the qrels, a judged score of 0 or less not relevant, the ideal ranking from all relevant
documents of the query, also those the corpus lacks.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from astilbe.scoring.sets import Qrels


def top(scores: np.ndarray, depth: int) -> np.ndarray:
    """Indices of the ``depth`` best documents of each query, best first, ``(queries, depth)``.

    Raises:
        ValueError: when a score is not a number.
    """
    if np.isnan(scores).any():
        raise ValueError("some scores are not numbers")
    depth = min(depth, scores.shape[1])
    indices: np.ndarray = torch.from_numpy(scores).topk(depth, dim=1).indices.numpy()
    return indices


def ndcg(ranked: list[str], relevance: dict[str, int], depth: int = 10) -> float:
    """nDCG@depth of one ranking, best first."""
    gains = sorted((score for score in relevance.values() if score > 0), reverse=True)
    dcg = sum(max(relevance.get(doc, 0), 0) / math.log2(rank + 2) for rank, doc in enumerate(ranked[:depth]))
    ideal = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(gains[:depth]))
    return dcg / ideal


def ndcg_per_query(
    scores: np.ndarray,
    query_ids: list[str],
    doc_ids: list[str],
    qrels: Qrels,
    depth: int = 10,
) -> np.ndarray:
    """nDCG@depth of each query, in the order of ``query_ids``."""
    ranked = top(scores, depth)
    values = [
        ndcg([doc_ids[i] for i in row], qrels[query], depth)
        for row, query in zip(ranked.tolist(), query_ids, strict=True)
    ]
    return np.array(values)


def relevant_mask(query_ids: list[str], doc_ids: list[str], qrels: Qrels) -> np.ndarray:
    """Boolean ``(queries, documents)``: the pairs judged relevant."""
    position = {doc: index for index, doc in enumerate(doc_ids)}
    mask = np.zeros((len(query_ids), len(doc_ids)), dtype=bool)
    for row, query in enumerate(query_ids):
        for doc, score in qrels[query].items():
            if score > 0 and doc in position:
                mask[row, position[doc]] = True

    return mask


def recall(candidates: np.ndarray, relevant: np.ndarray) -> float:
    """Mean share of each query's relevant documents found among its candidates ``(queries, m)``."""
    found = np.take_along_axis(relevant, candidates, axis=1).sum(axis=1)
    return float((found / relevant.sum(axis=1)).mean())


def overlap(candidates: np.ndarray, reference: np.ndarray) -> float:
    """Mean share of each query's reference documents ``(queries, k)`` found among its candidates."""
    shared = [
        len(set(row) & set(wanted)) / len(wanted)
        for row, wanted in zip(candidates.tolist(), reference.tolist(), strict=True)
    ]
    return float(np.mean(shared))


def reranked(first: np.ndarray, final: np.ndarray, size: int) -> np.ndarray:
    """``final`` restricted to each query's ``size`` best documents by ``first``; the rest get ``-inf``."""
    candidates = top(first, size)
    kept = np.full_like(final, -np.inf)
    np.put_along_axis(kept, candidates, np.take_along_axis(final, candidates, axis=1), axis=1)
    return kept
