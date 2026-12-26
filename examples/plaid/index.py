"""A PLAID index (fast-plaid) over stored token vectors, and its ranking of every query.

    python index.py --vectors STORE/documents --queries STORE/queries --nbits 4 --probes 8,32 \
        --index SCRATCH/INDEX --out RANKING.json

``--vectors`` and ``--queries`` are prefixes: PREFIX.vectors.npy ``(tokens, dim)`` and PREFIX.offsets.npy
``(texts + 1,)``, as ``astilbe encode`` and ``astilbe pool`` write them. The index is built once with
fast-plaid's defaults (4 k-means iterations, 256 points per centroid, seed 42), except that k-means
runs without the Triton kernels, whose results vary between runs. It is then searched once per number
of probed centroids, with up to 8,192 documents scored in full (the default of PyLate). RANKING.json
holds the positions of the best documents of each query, the size of the index on disk and the settings.
The copy of the raw vectors that fast-plaid keeps for corpora of up to 1,000 documents (embeddings.npy,
used only for later updates) is not counted in the size. Neither the index nor RANKING.json may exist.
Runs in the environment of fast-plaid.
"""

from __future__ import annotations

import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from fast_plaid import search

DEPTH = 100
FULL_SCORES = 8192


def texts(prefix: str) -> list[torch.Tensor]:
    """The float16 vectors of each text."""
    vectors = np.load(f"{prefix}.vectors.npy", mmap_mode="r")
    offsets = np.load(f"{prefix}.offsets.npy")
    pairs = zip(offsets[:-1], offsets[1:], strict=True)
    return [torch.from_numpy(np.array(vectors[start:end], dtype=np.float16)) for start, end in pairs]


def size(index: Path) -> int:
    """Bytes of the files a search reads."""
    return sum(path.stat().st_size for path in index.rglob("*") if path.is_file() and path.name != "embeddings.npy")


def main() -> None:
    """Builds the index, searches it and writes the rankings."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vectors", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--nbits", type=int, required=True)
    parser.add_argument("--probes", required=True, help="numbers of centroids probed per query token, comma-separated")
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.index, args.out):
        if path.exists():
            raise SystemExit(f"{path} exists")

    documents, queries = texts(args.vectors), texts(args.queries)
    started = time.time()
    plaid = search.FastPlaid(index=str(args.index), device="cuda:0" if torch.cuda.is_available() else "cpu")
    plaid.create(documents, nbits=args.nbits, seed=42, use_triton_kmeans=False)
    built = time.time() - started

    tokens = sum(len(document) for document in documents)
    record = {
        "fast-plaid": version("fast-plaid"),
        "nbits": args.nbits,
        "n_full_scores": FULL_SCORES,
        "documents": len(documents),
        "vectors": tokens,
        "metadata": json.loads((args.index / "metadata.json").read_text(encoding="utf-8")),
        "bytes": size(args.index),
        "build_seconds": round(built, 1),
        "rankings": {},
    }
    depth = min(DEPTH, len(documents))
    for probes in (int(item) for item in args.probes.split(",")):
        found = plaid.search(queries, top_k=depth, n_full_scores=FULL_SCORES, n_ivf_probe=probes, show_progress=False)
        record["rankings"][str(probes)] = [[int(document) for document, _ in row] for row in found]
    plaid.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record), encoding="utf-8")
    print({key: value for key, value in record.items() if key != "rankings"}, flush=True)


if __name__ == "__main__":
    main()
