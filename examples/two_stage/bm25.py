"""The best 1,000 documents of every query by the BM25 of Elasticsearch, for one set.

    python bm25.py --set SETS/TASK-test --url http://localhost:9200 --out BM25/TASK.npy

Needs the plugin analysis-kuromoji; the constants are the engine's defaults (k1 = 1.2, b = 0.75). Written:
``(queries, 1000)`` document positions, best first, with -1 where fewer documents share a word with the query. The
index ``bm25`` must not exist and is deleted at the end.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from elasticsearch import Elasticsearch, helpers

from astilbe.scoring.sets import read_set

INDEX = "bm25"
DEPTH = 1000
SETTINGS = {"index": {"number_of_shards": 1, "number_of_replicas": 0}}
MAPPINGS = {"properties": {"text": {"type": "text", "analyzer": "kuromoji"}}}


def ranking(client: Elasticsearch, documents: list[str], queries: list[str]) -> np.ndarray:
    """Positions of the best documents of each query."""
    client.indices.create(index=INDEX, settings=SETTINGS, mappings=MAPPINGS)
    actions = ({"_index": INDEX, "_id": str(index), "text": text} for index, text in enumerate(documents))
    helpers.bulk(client, actions, chunk_size=500)
    client.indices.refresh(index=INDEX)

    found = np.full((len(queries), min(DEPTH, len(documents))), -1, dtype=np.int32)
    for row, query in enumerate(queries):
        hits = client.search(index=INDEX, size=found.shape[1], source=False, query={"match": {"text": query}})
        best = [int(hit["_id"]) for hit in hits["hits"]["hits"]]
        found[row, : len(best)] = best

    client.indices.delete(index=INDEX)
    return found


def main() -> None:
    """Ranks one set and writes the positions."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", type=Path, required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")

    corpus, queries, _ = read_set(args.set)
    found = ranking(Elasticsearch(args.url, request_timeout=600), list(corpus.values()), list(queries.values()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, found)


if __name__ == "__main__":
    main()
