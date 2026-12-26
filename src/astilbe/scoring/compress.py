"""Smaller document vectors, scored by MaxSim without training.

    astilbe compress --set SETS/dev --store STORE [--part NAME] --pca-from TRAIN_STORE --out RESULT.json

Arms (documents only; queries unchanged except under PCA): ``none``; ``int8`` with one scale per vector; ``binary``,
the sign of each component; ``pcaN``, a projection to N dimensions fitted on a sample of the tokens of
``--pca-from`` (both sides projected). Each arm reports nDCG@10, vectors and bytes per document, counting
float16 for an uncompressed component. To make fewer vectors instead, see ``astilbe pool``: it writes a store,
which this command reads like any other. ``--part`` restricts a merged set to one part
(``astilbe.scoring.parts``). The store must hold the documents and queries of the set. RESULT.json must not exist.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from astilbe.scoring import maxsim, metrics, parts, stores
from astilbe.scoring.reduce import binary, int8, pca_basis, unit
from astilbe.scoring.sets import Qrels, read_set

PCA = re.compile(r"pca(\d+)")


def bytes_per_vector(arm: str, dim: int) -> float:
    """Size of one stored vector of ``dim`` components under an arm.

    Raises:
        ValueError: for an unknown arm, or a PCA to more dimensions than there are.
    """
    if found := PCA.fullmatch(arm):
        if not 1 <= int(found[1]) <= dim:
            raise ValueError(f"{arm}: the vectors have {dim} dimensions")
        return 2 * int(found[1])
    sizes = {"none": 2 * dim, "int8": dim + 2, "binary": dim / 8}
    if arm not in sizes:
        raise ValueError(f"unknown arm {arm!r}: none, int8, binary or pcaN")

    return sizes[arm]


def arm_scores(arm: str, queries: stores.Tokens, documents: stores.Tokens, pca_from: Path | None) -> np.ndarray:
    """The score matrix with the documents (and under PCA the queries) reduced by one arm.

    Raises:
        ValueError: for a PCA arm without a store to fit it on.
    """
    found = PCA.fullmatch(arm)
    if not found:
        return maxsim.score_matrix(queries, documents, transform={"none": None, "int8": int8, "binary": binary}[arm])
    if pca_from is None:
        raise ValueError(f"{arm} needs --pca-from")

    basis = pca_basis(pca_from, int(found[1]))
    projected = unit(np.asarray(queries.vectors, dtype=np.float64) @ basis.T).astype(queries.vectors.dtype)
    arm_queries = stores.Tokens(projected, queries.offsets)
    return maxsim.score_matrix(arm_queries, documents, transform=lambda v: unit(v.astype(np.float64) @ basis.T))


def restricted(
    store: Path, doc_ids: list[str], query_ids: list[str], part: str | None
) -> tuple[stores.Tokens, stores.Tokens, list[str], list[str]]:
    """Documents and queries of a store with their ids, cut to one part of a merged set when asked."""
    documents, queries = stores.open_tokens(store, "documents"), stores.open_tokens(store, "queries")
    if part is None:
        return documents, queries, doc_ids, query_ids

    (d0, d1), (q0, q1) = parts.span(doc_ids, part), parts.span(query_ids, part)
    return parts.view(documents, d0, d1), parts.view(queries, q0, q1), doc_ids[d0:d1], query_ids[q0:q1]


def measure(scores: np.ndarray, query_ids: list[str], doc_ids: list[str], qrels: Qrels) -> float:
    """Mean nDCG@10."""
    return float(metrics.ndcg_per_query(scores, query_ids, doc_ids, qrels).mean())


def main(argv: list[str] | None = None) -> None:
    """``astilbe compress``: writes nDCG@10, vectors and bytes per document of each arm."""
    parser = argparse.ArgumentParser(
        prog="astilbe compress",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--set", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--part")
    parser.add_argument("--pca-from", type=Path, help="store whose document tokens the PCA is fitted on")
    parser.add_argument(
        "--arms",
        nargs="+",
        default=["none", "int8", "binary"],
        help="none, int8, binary, pcaN (default: the first three)",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")

    corpus, query_texts, qrels = read_set(args.set)
    stores.check_set(args.store, corpus, query_texts)
    documents, queries, doc_ids, query_ids = restricted(args.store, list(corpus), list(query_texts), args.part)
    dim, length = documents.vectors.shape[1], float(documents.lengths().mean())
    try:
        sizes = {arm: bytes_per_vector(arm, dim) for arm in args.arms}
        if args.pca_from is None and any(PCA.fullmatch(arm) for arm in sizes):
            raise ValueError("a pcaN arm needs --pca-from")
    except ValueError as wrong:
        parser.error(str(wrong))

    result = {}
    for arm, size in sizes.items():
        value = measure(arm_scores(arm, queries, documents, args.pca_from), query_ids, doc_ids, qrels)
        result[arm] = {"ndcg@10": value, "vectors_per_document": length, "bytes_per_document": length * size}
        print(arm, {key: round(number, 4) for key, number in result[arm].items()}, flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"arms": result}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
