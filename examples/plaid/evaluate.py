"""nDCG@10 of the PLAID rankings of one store against exact scoring of the same vectors.

    python evaluate.py --set SET --store STORE --out RESULT.json RANKING.json [RANKING.json ...]

The RANKING.json files are those of ``index.py`` for the documents of STORE, which may be a store of merged vectors
(``astilbe pool``). Each gives, per number of probed centroids, nDCG@10, the difference from exact scoring, the share
of the exact top 10 found, the size of the index per document and its size against the same vectors in float16.
RESULT.json must not exist. Runs in the environment of astilbe.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from astilbe.scoring import maxsim, metrics, stores
from astilbe.scoring.sets import read_set


def shares(rows: list[list[int]], best: np.ndarray) -> float:
    """Mean share of each query's exact best documents found in the first ten of a ranking."""
    pairs = zip(rows, best.tolist(), strict=True)
    return float(np.mean([len(set(row[:10]) & set(want)) / len(want) for row, want in pairs]))


def main() -> None:
    """Scores exactly and evaluates every ranking."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("rankings", type=Path, nargs="+")
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")

    corpus, texts, qrels = read_set(args.set)
    doc_ids, query_ids = list(corpus), list(texts)
    if stores.load_ids(args.store)[:2] != (doc_ids, query_ids):
        raise SystemExit("the store holds other documents or queries than the set")

    def value(rows: list[list[int]]) -> float:
        """Mean nDCG@10 of rankings of document positions."""
        pairs = zip(rows, query_ids, strict=True)
        return float(np.mean([metrics.ndcg([doc_ids[i] for i in row[:10]], qrels[query]) for row, query in pairs]))

    documents = stores.open_tokens(args.store, "documents")
    vectors, dim = documents.vectors.shape
    best = metrics.top(maxsim.score_matrix(stores.open_tokens(args.store, "queries"), documents), 10)
    exact = value(best.tolist())
    print(f"exact: {exact:.5f}", flush=True)

    plaid: dict[str, dict[str, Any]] = {}
    for path in args.rankings:
        record = json.loads(path.read_text(encoding="utf-8"))
        if (record["documents"], record["vectors"]) != (len(doc_ids), vectors):
            raise SystemExit(f"{path}: the index holds other vectors than {args.store}")
        for probes, rows in record["rankings"].items():
            found = value(rows)
            result = {
                "ndcg@10": found,
                "against_exact": found - exact,
                "exact_top10_found": shares(rows, best),
                "shortest_ranking": min(len(row) for row in rows),
                "bytes_per_document": record["bytes"] / len(doc_ids),
                "size_of_float16": record["bytes"] / (vectors * dim * 2),
                **{key: record[key] for key in ("nbits", "build_seconds")},
            }
            plaid[f"{path.stem}-probe{probes}"] = result
            print(f"{path.stem}-probe{probes}", {key: round(number, 4) for key, number in result.items()}, flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"exact": exact, "plaid": plaid}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
