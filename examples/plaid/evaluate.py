"""nDCG@10 of exact scoring and of the PLAID rankings on one set.

    python evaluate.py --set SET --store STORE --pooled POOLED --rankings DIR --out RESULT.json

Exact scoring is done here for the vectors as stored and pooled to a half and a third. DIR holds the ARM.json
files of ``index.py`` (none-4bit, none-2bit, ward2-4bit, ward3-4bit). Each gives nDCG@10, the difference from
exact scoring of the same vectors, the share of the exact top 10 found, the size of the index and its size
against float16 vectors that are not pooled. RESULT.json must not exist. Runs in the environment of astilbe.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from astilbe.scoring import maxsim, metrics, stores
from astilbe.scoring.sets import read_set

ARMS = ("none", "ward2", "ward3")
FLOAT16_BYTES = 256


def pooled_tokens(prefix: Path) -> stores.Tokens:
    """Pooled documents as ``pool.py`` wrote them."""
    vectors = np.load(f"{prefix}.vectors.npy", mmap_mode="r")
    return stores.Tokens(vectors, np.load(f"{prefix}.offsets.npy"), np.zeros(0, np.int32), np.zeros((0, 2), np.int32))


def main() -> None:
    """Scores exactly and evaluates every ranking."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--set", "--store", "--pooled", "--rankings", "--out"):
        parser.add_argument(name, type=Path, required=True)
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

    queries = stores.open_tokens(args.store, "queries")
    exact: dict[str, dict[str, Any]] = {}
    best: dict[str, np.ndarray] = {}
    for arm in ARMS:
        documents = stores.open_tokens(args.store, "documents") if arm == "none" else pooled_tokens(args.pooled / arm)
        best[arm] = metrics.top(maxsim.score_matrix(queries, documents), 10)
        exact[arm] = {"ndcg@10": value(best[arm].tolist()), "vectors": int(documents.offsets[-1])}
        print(f"exact {arm}: {exact[arm]['ndcg@10']:.5f}", flush=True)

    plaid: dict[str, dict[str, Any]] = {}
    paths = sorted(args.rankings.glob("*.json"))
    if not paths:
        raise SystemExit(f"{args.rankings} has no rankings (ARM.json files of index.py)")
    for path in paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        arm = path.stem.split("-")[0]
        if arm not in ARMS:
            raise SystemExit(f"{path}: the name does not start with one of {', '.join(ARMS)}")
        if (record["documents"], record["vectors"]) != (len(doc_ids), exact[arm]["vectors"]):
            raise SystemExit(f"{path}: the index holds other vectors than {arm}")
        for probes, rows in record.pop("rankings").items():
            found = value(rows)
            shared = [
                len(set(row[:10]) & set(want)) / len(want) for row, want in zip(rows, best[arm].tolist(), strict=True)
            ]
            result = {
                "ndcg@10": found,
                "against_exact": found - exact[arm]["ndcg@10"],
                "exact_top10_found": float(np.mean(shared)),
                "shortest_ranking": min(len(row) for row in rows),
                "bytes_per_document": record["bytes"] / len(doc_ids),
                "size_of_float16": record["bytes"] / (exact["none"]["vectors"] * FLOAT16_BYTES),
                **{key: record[key] for key in ("nbits", "build_seconds")},
            }
            plaid[f"{path.stem}-probe{probes}"] = result
            print(f"{path.stem}-probe{probes}", {key: round(number, 4) for key, number in result.items()}, flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"exact": exact, "plaid": plaid}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
