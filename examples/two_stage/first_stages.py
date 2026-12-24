"""nDCG@10 of astilbe on one set when a first stage picks the documents it ranks.

    python first_stages.py --set SETS/TASK-test --store STORES/multi-512-TASK --sparse STORES/sparse-512-TASK \
        --bm25 BM25/TASK.npy --out RESULTS/TASK.json [--dense STORES/dense-512-TASK]

No engine is needed: the first stages are computed exactly from the stored vectors, and BM25 is a ranking written
by bm25.py. RESULTS/TASK.json gets nDCG@10 of every query for every first stage and number of candidates, which
summarize.py joins over the sets. The scores of all pairs are kept in memory (4.8 GB for the largest set).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

import stored
from astilbe.scoring import maxsim, metrics, stores
from rerank import SPARSE_WEIGHT, fused, unit

DEPTH = 1000
BATCH = 200
COUNTS = (10, 20, 50, 100, 200)
MORE_COUNTS = (*COUNTS, 500, 1000)
Lists = list[list[int]]
Stages = dict[str, Callable[[int], Lists]]
Values = dict[str, np.ndarray]


def nearest(queries: Any, documents: Any, positive: bool = False) -> tuple[Lists, list[np.ndarray]]:
    """The best 1,000 documents of each query by inner product, and their scores.

    Args:
        queries, documents: dense or sparse rows.
        positive: leave out the documents with a score of 0, as an engine does with sparse vectors.
    """
    turned = documents.T.tocsr() if sp.issparse(documents) else documents.T
    depth = min(DEPTH, documents.shape[0])
    lists: Lists = []
    scores: list[np.ndarray] = []
    for start in range(0, queries.shape[0], BATCH):
        part = queries[start : start + BATCH] @ turned
        part = part.toarray() if sp.issparse(part) else part
        found = np.argpartition(-part, depth - 1, axis=1)[:, :depth]
        values = np.take_along_axis(part, found, axis=1)
        order = np.argsort(-values, axis=1, kind="stable")
        found, values = (np.take_along_axis(one, order, axis=1) for one in (found, values))
        for ranked, given in zip(found, values, strict=True):
            kept = given > 0 if positive else slice(None)
            lists.append(ranked[kept].tolist())
            scores.append(given[kept])

    return lists, scores


def joined(first: Lists, second: Lists) -> Callable[[int], Lists]:
    """Candidates by reciprocal rank fusion of two lists."""
    return lambda count: [fused(pair, count) for pair in zip(first, second, strict=True)]


def alone(lists: Lists) -> Callable[[int], Lists]:
    """The first candidates of one list."""
    return lambda count: [ranked[:count] for ranked in lists]


def ranked_again(candidates: Lists, exact: np.ndarray, added: list[np.ndarray] | None = None) -> Lists:
    """The best ten candidates of each query by its row of ``exact``, plus the scores in ``added``."""
    found = []
    for row, chosen in enumerate(candidates):
        scores = exact[row, chosen]
        if added is not None and len(chosen):
            scores = scores + SPARSE_WEIGHT * added[row][: len(chosen)] / added[row][0]
        found.append([chosen[index] for index in np.argsort(-scores, kind="stable")[:10]])

    return found


def measured(stages: Stages, muscari_scores: list[np.ndarray], exact: np.ndarray, data: stored.Stored) -> Values:
    """nDCG@10 of every query: exact scoring, then ``STAGE@N`` for every first stage and number of candidates."""
    values = {"exact": data.ndcg(metrics.top(exact, 10).tolist())}
    for stage, candidates in stages.items():
        for count in MORE_COUNTS if stage in ("bm25", "bm25+mean") else COUNTS:
            values[f"{stage}@{count}"] = data.ndcg(ranked_again(candidates(count), exact))

    for count in COUNTS:
        both = ranked_again(stages["muscari"](count), exact, muscari_scores)
        values[f"muscari, score added@{count}"] = data.ndcg(both)

    return values


def main() -> None:
    """Measures every first stage and writes the values of every query."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--set", "--store", "--sparse", "--bm25", "--out"):
        parser.add_argument(name, type=Path, required=True)
    parser.add_argument("--dense", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")

    data = stored.read(args.set, args.store, args.sparse)
    queries, documents = (stores.open_tokens(args.store, side) for side in ("queries", "documents"))
    exact = maxsim.score_matrix(queries, documents)
    bm25 = [[document for document in row if document >= 0] for row in np.load(args.bm25).tolist()]
    mean, _ = nearest(data.query_means, data.document_means)
    muscari, muscari_scores = nearest(data.query_sparse, data.document_sparse, positive=True)
    stages = {"bm25": alone(bm25), "bm25+mean": joined(bm25, mean)}
    stages |= {"muscari": alone(muscari), "bm25+muscari": joined(bm25, muscari)}
    if args.dense:
        asked, answers = (
            unit(stores.load_dense(args.dense, side).astype(np.float32)) for side in ("queries", "documents")
        )
        stages["dense"] = alone(nearest(asked, answers)[0])

    values = measured(stages, muscari_scores, exact, data)
    record = {"set": args.set.name, "documents": len(data.documents)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record | {"values": {k: v.tolist() for k, v in values.items()}}), encoding="utf-8")
    for name, found in values.items():
        print(f"{args.set.name} {name}: {found.mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
