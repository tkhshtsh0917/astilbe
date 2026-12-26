"""Score every query against every document from a store, and keep the matrix.

    astilbe score --store STORE --out SCORES.npy [--weights idf --idf-from STORE_OF_CORPUS] [--part NAME]

A multi-vector store is scored by mean MaxSim over the query's tokens, a dense store by cosine and a
sparse store by dot product. ``--weights idf`` weighs each query token of a multi-vector store by the
IDF of its token id, counted over the documents searched (the store's, or ``--idf-from``'s). ``--part`` scores
one part of a merged set (``astilbe.scoring.parts``) against that part's own documents only. SCORES.npy must not exist.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from astilbe.scoring import maxsim, parts, stores


def idf(documents: stores.Tokens) -> dict[int, float]:
    """``log((N - n + 0.5) / (n + 0.5) + 1)`` of each token id, ``n`` the documents holding it.

    Raises:
        ValueError: when the documents have no token ids, their vectors having been merged.
    """
    if documents.token_ids is None:
        raise ValueError("merged documents have no token ids: count the IDF over the store they were merged from")

    counts: dict[int, int] = {}
    for index in range(len(documents)):
        for token in np.unique(documents.token_ids[documents.offsets[index] : documents.offsets[index + 1]]):
            counts[int(token)] = counts.get(int(token), 0) + 1
    total = len(documents)

    return {token: float(np.log((total - n + 0.5) / (n + 0.5) + 1)) for token, n in counts.items()}


def query_weights(queries: stores.Tokens, table: dict[int, float]) -> list[np.ndarray]:
    """The IDF of each query token; a token never seen in the documents gets the largest IDF."""
    assert queries.token_ids is not None  # queries are never merged
    unseen = max(table.values())
    return [
        np.array(
            [table.get(int(token), unseen) for token in queries.token_ids[queries.offsets[i] : queries.offsets[i + 1]]],
            dtype=np.float32,
        )
        for i in range(len(queries))
    ]


def ranges(store: Path, part: str | None) -> tuple[slice, slice]:
    """The rows (queries) and columns (documents) of a part, or everything."""
    if part is None:
        return slice(None), slice(None)
    documents, queries, _ = stores.load_ids(store)
    (d0, d1), (q0, q1) = parts.span(documents, part), parts.span(queries, part)
    return slice(q0, q1), slice(d0, d1)


def multi_scores(store: Path, weights: str, idf_from: Path | None, part: str | None) -> np.ndarray:
    """Mean MaxSim of a multi-vector store, IDF-weighted when asked."""
    queries, documents = stores.open_tokens(store, "queries"), stores.open_tokens(store, "documents")
    rows, columns = ranges(store, part)
    if part is not None:
        queries = parts.view(queries, rows.start, rows.stop)
        documents = parts.view(documents, columns.start, columns.stop)
    chosen = None
    if weights == "idf":
        corpus = stores.open_tokens(idf_from, "documents") if idf_from else documents
        chosen = query_weights(queries, idf(corpus))
    return maxsim.score_matrix(queries, documents, chosen)


def scores_of(store: Path, weights: str, idf_from: Path | None, part: str | None = None) -> np.ndarray:
    """The ``(queries, documents)`` float32 scores of one store (or of one part of it)."""
    kind = stores.load_settings(store)["model"]["kind"]
    if kind == "multi":
        return multi_scores(store, weights, idf_from, part)

    rows, columns = ranges(store, part)
    if kind == "dense":
        q = stores.load_dense(store, "queries")[rows].astype(np.float32)
        d = stores.load_dense(store, "documents")[columns].astype(np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        dense_scores: np.ndarray = q @ d.T
        return dense_scores

    product = stores.load_sparse(store, "queries")[rows] @ stores.load_sparse(store, "documents")[columns].T
    return np.asarray(product.todense(), dtype=np.float32)


def main(argv: list[str] | None = None) -> None:
    """``astilbe score``: writes the score matrix of a store."""
    parser = argparse.ArgumentParser(
        prog="astilbe score",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--weights", choices=["uniform", "idf"], default="uniform")
    parser.add_argument("--idf-from", type=Path)
    parser.add_argument("--part")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    start = time.time()
    scores = scores_of(args.store, args.weights, args.idf_from, args.part)
    np.save(args.out, scores)
    print(f"{args.out}: {scores.shape}, {round(time.time() - start)} s", flush=True)


if __name__ == "__main__":
    main()
