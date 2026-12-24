"""Two-stage search in Qdrant: muscari's sparse vectors pick the candidates, astilbe's token vectors rank them.

    python in_qdrant.py --set SETS/TASK-test --store STORES/multi-512-TASK --sparse STORES/sparse-512-TASK \
        --out RESULT.json [--url http://localhost:6333]

Both vectors are in one point, so one request can do both stages. Without ``--url`` the client's own
implementation runs in this process, which is only for small trials. The collection ``documents`` must not exist.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

import stored
from stored import Hits, Stored

NAME = "documents"
BATCH = 32


def sparse_vector(matrix: stored.sp.csr_matrix, row: int) -> models.SparseVector:
    """One row of the sparse model."""
    start, end = matrix.indptr[row], matrix.indptr[row + 1]
    return models.SparseVector(indices=matrix.indices[start:end].tolist(), values=matrix.data[start:end].tolist())


def create(client: QdrantClient, dim: int) -> None:
    """A collection of token vectors, kept for ranking without an index of their own, and sparse vectors."""
    tokens = models.VectorParams(
        size=dim,
        distance=models.Distance.DOT,
        multivector_config=models.MultiVectorConfig(comparator=models.MultiVectorComparator.MAX_SIM),
        hnsw_config=models.HnswConfigDiff(m=0),
    )
    client.create_collection(
        NAME,
        vectors_config={"tokens": tokens},
        sparse_vectors_config={"muscari": models.SparseVectorParams()},
    )


def load(client: QdrantClient, data: Stored) -> None:
    """One point per document, and a wait until the engine has finished its indexes."""
    for start in range(0, len(data.documents), BATCH):
        points = []
        for index in range(start, min(start + BATCH, len(data.documents))):
            tokens = np.asarray(data.document_tokens[index], dtype=np.float32).tolist()
            vector = {"tokens": tokens, "muscari": sparse_vector(data.document_sparse, index)}
            points.append(models.PointStruct(id=index, vector=vector))
        client.upsert(NAME, points=points, wait=True)

    while client.get_collection(NAME).status != models.CollectionStatus.GREEN:
        time.sleep(1)


def main() -> None:
    """Loads the set and measures the ways of searching."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--set", "--store", "--sparse", "--out"):
        parser.add_argument(name, type=Path, required=True)
    parser.add_argument("--url")
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")

    data = stored.read(args.set, args.store, args.sparse)
    client = QdrantClient(url=args.url, prefer_grpc=True, timeout=300) if args.url else QdrantClient(":memory:")
    create(client, data.document_tokens[0].shape[1])
    load(client, data)

    def candidates(query: int, count: int) -> Hits:
        asked = sparse_vector(data.query_sparse, query)
        points = client.query_points(NAME, query=asked, using="muscari", limit=count, with_payload=False).points
        return [(int(point.id), point.score) for point in points]

    def one_request(query: int) -> list[int]:
        asked = sparse_vector(data.query_sparse, query)
        points = client.query_points(
            NAME,
            prefetch=models.Prefetch(query=asked, using="muscari", limit=20),
            query=np.asarray(data.query_tokens[query], dtype=np.float32).tolist(),
            using="tokens",
            limit=10,
            with_payload=False,
        ).points
        return [int(point.id) for point in points]

    ways = {
        "muscari 20, MaxSim in one request": one_request,
        "muscari 20, MaxSim here": stored.two_stage(data, candidates, 20),
        "muscari 50, MaxSim and muscari's score here": stored.two_stage(data, candidates, 50, add_scores=True),
    }
    stored.report(data, ways, args.out)


if __name__ == "__main__":
    main()
