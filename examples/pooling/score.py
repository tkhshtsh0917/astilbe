"""nDCG@10 of one set with each document's vectors merged by Sentence Transformers' HierarchicalTokenPooling.

    python score.py --set SET --store STORE --factors 2,3 --protected 1,4 --leave-out 3 --out RESULT.json

``--factors`` are the pool factors and ``--protected`` the numbers of leading vectors kept out of the merging; every
pair is one arm, ``factor2-protected4`` for example. ``--leave-out N`` adds an arm without vector N of each document,
counted from 0. RESULT.json gives nDCG@10, the difference from the unmerged vectors and the vectors per document of
each arm. Merged vectors go to a scratch folder next to it, removed at the end. RESULT.json must not exist.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections.abc import Iterator
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sentence_transformers.multi_vector_encoder.modules import HierarchicalTokenPooling

from astilbe.scoring import maxsim, metrics, stores
from astilbe.scoring.sets import read_set

_DOCUMENTS: stores.Tokens
_POOLINGS: dict[str, Any]


def numbers(text: str) -> list[int]:
    """``2,3`` as a list."""
    return [int(part) for part in text.split(",")]


def start(store: Path, factors: list[int], protected: list[int]) -> None:
    """Prepares a worker: one thread, the store and one module per arm."""
    global _DOCUMENTS, _POOLINGS
    torch.set_num_threads(1)
    _DOCUMENTS = stores.open_tokens(store, "documents")
    _POOLINGS = {
        f"factor{factor}-protected{count}": HierarchicalTokenPooling(factor, num_protected_tokens=count)
        for count in protected
        for factor in factors
    }


def merge(index: int) -> dict[str, np.ndarray]:
    """One document under every arm."""
    vectors = torch.from_numpy(np.array(_DOCUMENTS.text(index), dtype=np.float32))
    return {arm: pooling.pool([vectors])[0].numpy() for arm, pooling in _POOLINGS.items()}


def merged(args: argparse.Namespace, count: int, scratch: Path) -> Iterator[tuple[str, stores.Tokens]]:
    """The merged documents of each arm, written to ``scratch`` and mapped into memory."""
    lengths: dict[str, list[int]] = {}
    with get_context("spawn").Pool(args.workers, start, (args.store, args.factors, args.protected)) as pool:
        for found in pool.imap(merge, range(count), chunksize=8):
            for arm, vectors in found.items():
                with (scratch / arm).open("ab") as handle:
                    handle.write(np.ascontiguousarray(vectors, dtype=np.float32).tobytes())
                lengths.setdefault(arm, []).append(len(vectors))
                dim = vectors.shape[1]

    for arm, counts in lengths.items():
        offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        shape = (int(offsets[-1]), dim)
        yield (
            arm,
            stores.Tokens(
                np.memmap(scratch / arm, dtype=np.float32, mode="r", shape=shape),
                offsets,
                np.zeros(0, np.int32),
                np.zeros((0, 2), np.int32),
            ),
        )


def main() -> None:
    """Scores the vectors as they are, then every arm."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--factors", type=numbers, default=[2, 3])
    parser.add_argument("--protected", type=numbers, default=[1])
    parser.add_argument("--leave-out", type=int)
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="processes that merge")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")

    corpus, texts, qrels = read_set(args.set)
    doc_ids, query_ids = list(corpus), list(texts)
    if stores.load_ids(args.store)[:2] != (doc_ids, query_ids):
        raise SystemExit(f"{args.store} does not hold the documents and queries of {args.set}")
    queries, documents = (stores.open_tokens(args.store, side) for side in ("queries", "documents"))
    result: dict[str, dict[str, float]] = {}

    def add(arm: str, scores: np.ndarray, vectors: float) -> None:
        """Keeps and prints one arm."""
        value = float(metrics.ndcg_per_query(scores, query_ids, doc_ids, qrels).mean())
        base = result["none"]["ndcg@10"] if result else value
        result[arm] = {"ndcg@10": value, "against_none": value - base, "vectors_per_document": vectors}
        print(f"{arm}: {value:.4f} ({value - base:+.4f}), {vectors:.1f} vectors per document", flush=True)

    length = float(documents.lengths().mean())
    add("none", maxsim.score_matrix(queries, documents), length)
    if args.leave_out is not None:
        scores = maxsim.score_matrix(queries, documents, transform=lambda text: np.delete(text, args.leave_out, axis=0))
        add(f"without-vector{args.leave_out}", scores, length - 1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as scratch:
        for arm, tokens in merged(args, len(documents), Path(scratch)):
            add(arm, maxsim.score_matrix(queries, tokens), float(tokens.lengths().mean()))
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
