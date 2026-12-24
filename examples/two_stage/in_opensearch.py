"""Two-stage search with OpenSearch: the engine picks the candidates, astilbe's token vectors rank them here.

    python in_opensearch.py --set SETS/TASK-test --store STORES/multi-512-TASK --sparse STORES/sparse-512-TASK \
        --out RESULT.json --url http://localhost:9200

Needs the plugin analysis-kuromoji. The token vectors stay in the store: in the index they would make the source of
every candidate large and slow to read. The index ``documents`` must not exist.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from opensearchpy import OpenSearch, helpers

import stored
from stored import Hits, Stored

INDEX, PIPELINE = "documents", "rrf"
RRF = {
    "phase_results_processors": [
        {"score-ranker-processor": {"combination": {"technique": "rrf", "rank_constant": 60}}},
    ]
}


def index_body(dim: int) -> dict[str, Any]:
    """Fields for BM25, for muscari's weights and for the centred mean vector."""
    return {
        "settings": {"index": {"knn": True, "number_of_shards": 1, "number_of_replicas": 0}},
        "mappings": {
            "properties": {
                "text": {"type": "text", "analyzer": "kuromoji"},
                "muscari": {"type": "rank_features"},
                "mean": {"type": "knn_vector", "dimension": dim, "space_type": "cosinesimil"},
            }
        },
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


def muscari_body(data: Stored, query: int, count: int) -> dict[str, Any]:
    """The best documents by the inner product with muscari's query weights."""
    asked = {"query_tokens": stored.weights(data.query_sparse, query)}
    return {"size": count, "_source": False, "query": {"neural_sparse": {"muscari": asked}}}


def bm25_mean_body(data: Stored, query: int, count: int) -> dict[str, Any]:
    """BM25 and the mean vector, joined by the search pipeline."""
    lexical = {"match": {"text": data.queries[query]}}
    nearest = {"knn": {"mean": {"vector": data.query_means[query].tolist(), "k": count}}}
    hybrid = {"hybrid": {"pagination_depth": count, "queries": [lexical, nearest]}}
    return {"size": count, "_source": False, "query": hybrid}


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
    client = OpenSearch(args.url, timeout=600)
    client.indices.create(index=INDEX, body=index_body(data.document_means.shape[1]))
    client.transport.perform_request("PUT", f"/_search/pipeline/{PIPELINE}", body=RRF)
    helpers.bulk(client, actions(data), chunk_size=500)
    client.indices.refresh(index=INDEX)

    def ask(body: dict[str, Any], **params: Any) -> Hits:
        found = client.search(index=INDEX, body=body, params=params)
        return [(int(hit["_id"]), float(hit["_score"])) for hit in found["hits"]["hits"]]

    def muscari(query: int, count: int) -> Hits:
        return ask(muscari_body(data, query, count))

    def bm25_mean(query: int, count: int) -> Hits:
        return ask(bm25_mean_body(data, query, count), search_pipeline=PIPELINE)

    ways = {
        "muscari 20, MaxSim": stored.two_stage(data, muscari, 20),
        "muscari 50, MaxSim and muscari's score": stored.two_stage(data, muscari, 50, add_scores=True),
        "BM25 + mean vector 200, MaxSim": stored.two_stage(data, bm25_mean, 200),
    }
    stored.report(data, ways, args.out)


if __name__ == "__main__":
    main()
