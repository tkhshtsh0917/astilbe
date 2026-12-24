"""A retrieval set with its stored vectors, and what the scripts for the engines share.

``astilbe sets export`` writes the set and ``astilbe encode`` the stores of the two models.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from astilbe.scoring import metrics, stores
from astilbe.scoring.sets import Qrels, read_set
from rerank import centred, rerank, text_means

LENGTH = 512  # of the texts behind the published figures
TIMED = 200
Hits = list[tuple[int, float]]
First = Callable[[int, int], Hits]
Way = Callable[[int], list[int]]


@dataclass
class Stored:
    """Texts, relevance and vectors of one set. A document or a query is named by its position.

    Attributes:
        doc_ids, query_ids, qrels: the ids of the set and its judgements.
        documents, queries: the texts.
        document_tokens, query_tokens: the token vectors of each text.
        document_sparse, query_sparse: the rows of muscari-ja-310m-sae.
        document_means, query_means: one centred mean vector per text.
    """

    doc_ids: list[str]
    query_ids: list[str]
    qrels: Qrels
    documents: list[str]
    queries: list[str]
    document_tokens: list[np.ndarray]
    query_tokens: list[np.ndarray]
    document_sparse: sp.csr_matrix
    query_sparse: sp.csr_matrix
    document_means: np.ndarray
    query_means: np.ndarray

    def ndcg(self, rankings: Sequence[Sequence[int]]) -> np.ndarray:
        """nDCG@10 of each query's ranking of documents."""
        judged = [self.qrels[query] for query in self.query_ids]
        rows = [[self.doc_ids[document] for document in ranking] for ranking in rankings]
        return np.array([metrics.ndcg(row, relevance) for row, relevance in zip(rows, judged, strict=True)])


def token_arrays(store: Path, side: str) -> list[np.ndarray]:
    """The token vectors of each text, as views of one memory-mapped file."""
    tokens = stores.open_tokens(store, side)
    return [tokens.text(index) for index in range(len(tokens))]


def other_queries_mean(means: np.ndarray, name: str) -> np.ndarray:
    """For each query, the mean of the half of the queries it is not in; the halves are drawn from the set's name."""
    seed = hashlib.sha256(f"query-halves/{LENGTH}-{name}".encode()).digest()[:8]
    order = np.random.default_rng(int.from_bytes(seed, "big")).permutation(len(means))
    halves = order[: len(order) // 2], order[len(order) // 2 :]

    found = np.empty_like(means)
    for own, other in (halves, halves[::-1]):
        found[own] = means[other].mean(axis=0)

    return found


def read(directory: Path, store: Path, sparse: Path) -> Stored:
    """The set at ``directory`` with the stores of the two models.

    Raises:
        SystemExit: when a store holds other documents or queries than the set.
    """
    corpus, queries, qrels = read_set(directory)
    for path in (store, sparse):
        if stores.load_ids(path)[:2] != (list(corpus), list(queries)):
            raise SystemExit(f"{path} holds other documents or queries than {directory}")

    document_tokens, query_tokens = token_arrays(store, "documents"), token_arrays(store, "queries")
    documents, asked = text_means(document_tokens), text_means(query_tokens)
    return Stored(
        doc_ids=list(corpus),
        query_ids=list(queries),
        qrels=qrels,
        documents=list(corpus.values()),
        queries=list(queries.values()),
        document_tokens=document_tokens,
        query_tokens=query_tokens,
        document_sparse=stores.load_sparse(sparse, "documents"),
        query_sparse=stores.load_sparse(sparse, "queries"),
        document_means=centred(documents, documents.mean(axis=0)),
        query_means=centred(asked, other_queries_mean(asked, directory.name.removesuffix("-test"))),
    )


def weights(matrix: sp.csr_matrix, row: int) -> dict[str, float]:
    """One sparse row as ``{dimension: weight}``, the form OpenSearch and Elasticsearch take."""
    start, end = matrix.indptr[row], matrix.indptr[row + 1]
    pairs = zip(matrix.indices[start:end].tolist(), matrix.data[start:end].tolist(), strict=True)
    return {str(dimension): weight for dimension, weight in pairs}


def two_stage(stored: Stored, first: First, count: int, add_scores: bool = False) -> Way:
    """A search of ``count`` candidates in the engine, ranked here."""

    def search(query: int) -> list[int]:
        hits = first(query, count)
        scores = [score for _, score in hits] if add_scores else None
        return rerank(stored.query_tokens[query], [found for found, _ in hits], stored.document_tokens, scores)

    return search


def report(stored: Stored, ways: dict[str, Way], out: Path) -> None:
    """Writes and prints nDCG@10 of each way of searching, and its median time without encoding the query."""
    timed = np.random.default_rng(0).permutation(len(stored.queries))[:TIMED].tolist()
    result: dict[str, Any] = {}
    for name, search in ways.items():
        value = float(stored.ndcg([search(query) for query in range(len(stored.queries))]).mean())
        seconds = []
        for query in timed:
            start = time.perf_counter()
            search(query)
            seconds.append(time.perf_counter() - start)
        result[name] = {"ndcg@10": value, "median_milliseconds": 1000 * float(np.median(seconds))}
        print(f"{name}: nDCG@10 {value:.4f}, {result[name]['median_milliseconds']:.1f} ms", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
