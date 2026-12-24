"""Two-stage search with Elasticsearch: the engine picks the candidates, astilbe's token vectors rank them here.

    python in_elasticsearch.py --set SETS/TASK-test --store STORES/multi-512-TASK --sparse STORES/sparse-512-TASK \
        --out RESULT.json --url http://localhost:9200

Needs the plugin analysis-kuromoji. The lists of BM25 and of the mean vector are joined here, outside the engine.
The index ``documents`` must not exist.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from elasticsearch import Elasticsearch, helpers

import stored
from rerank import fused
from stored import Hits, Stored

INDEX = "documents"
SETTINGS = {"index": {"number_of_shards": 1, "number_of_replicas": 0}}


def mappings(dim: int) -> dict[str, Any]:
    """Fields for BM25, for muscari's weights without pruning, and for the centred mean vector."""
    return {
        "properties": {
            "text": {"type": "text", "analyzer": "kuromoji"},
            "muscari": {"type": "sparse_vector", "index_options": {"prune": False}},
            "mean": {"type": "dense_vector", "dims": dim, "similarity": "dot_product"},
        }
    }


def actions(data: Stored) -> Iterator[dict[str, Any]]:
    """One document per text; its id is its position."""
    for index, text in enumerate(data.documents):
        yield {
            "_index": INDEX,
            "_id": str(index),
            "text": text,
            "muscari": stored.weights(data.document_sparse, index),
            "mean": data.document_means[index].tolist(),
        }


def muscari_query(data: Stored, query: int) -> dict[str, Any]:
    """The inner product with muscari's query weights; pruning is turned off here as well as in the mapping."""
    asked = stored.weights(data.query_sparse, query)
    return {"sparse_vector": {"field": "muscari", "query_vector": asked, "prune": False}}


def nearest(data: Stored, query: int, count: int) -> dict[str, Any]:
    """The nearest documents by the mean vector."""
    vector = data.query_means[query].tolist()
    return {"field": "mean", "query_vector": vector, "k": count, "num_candidates": 2 * count}


def main() -> None:
    """Loads the set and measures the ways of searching."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--set", "--store", "--sparse", "--out"):
        parser.add_argument(name, type=Path, required=True)
    parser.add_argument("--url", required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")

    data = stored.read(args.set, args.store, args.sparse)
    client = Elasticsearch(args.url, request_timeout=600)
    client.indices.create(index=INDEX, settings=SETTINGS, mappings=mappings(data.document_means.shape[1]))
    helpers.bulk(client, actions(data), chunk_size=500)
    client.indices.refresh(index=INDEX)

    def ask(count: int, **request: Any) -> Hits:
        found = client.search(index=INDEX, size=count, source=False, **request)
        return [(int(hit["_id"]), float(hit["_score"])) for hit in found["hits"]["hits"]]

    def muscari(query: int, count: int) -> Hits:
        return ask(count, query=muscari_query(data, query))

    def bm25_mean(query: int, count: int) -> Hits:
        lexical = ask(count, query={"match": {"text": data.queries[query]}})
        close = ask(count, knn=nearest(data, query, count))
        joined = fused([[document for document, _ in hits] for hits in (lexical, close)], count)
        return [(document, 0.0) for document in joined]

    ways = {
        "muscari 20, MaxSim": stored.two_stage(data, muscari, 20),
        "muscari 50, MaxSim and muscari's score": stored.two_stage(data, muscari, 50, add_scores=True),
        "BM25 + mean vector 200, MaxSim": stored.two_stage(data, bm25_mean, 200),
    }
    stored.report(data, ways, args.out)


if __name__ == "__main__":
    main()
