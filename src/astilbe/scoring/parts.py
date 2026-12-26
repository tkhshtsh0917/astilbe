"""One part of a merged set, without encoding it again.

    astilbe parts --set SETS/dev-mixed --part mldr --scores MIXED_SCORES --out-set SETS/dev-long --out-scores LONG_SCORES

A merged set (``astilbe sets merge``) keeps each part's documents and queries together and in order, so a part
is a contiguous range of rows and columns. This writes the part as a set of its own (ids keep their
``part/`` prefix) and slices every score matrix of the merged set to it, with a record of the part's ids. ``view`` gives the same range
of a store without copying it. Both outputs must not exist.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from astilbe.scoring import matrices, stores
from astilbe.scoring.sets import read_set, rows, write_set


def span(ids: list[str], part: str) -> tuple[int, int]:
    """``(start, end)`` of the ids of one part.

    Raises:
        ValueError: when the part's ids are missing or not contiguous.
    """
    found = [i for i, key in enumerate(ids) if key.startswith(part + "/")]
    if not found or found != list(range(found[0], found[-1] + 1)):
        raise ValueError(f"the ids of {part} are missing or not contiguous")
    return found[0], found[-1] + 1


def view(tokens: stores.Tokens, start: int, end: int) -> stores.Tokens:
    """Texts ``start`` to ``end`` of stored tokens, sharing the memory-mapped arrays."""
    first, last = tokens.offsets[start], tokens.offsets[end]
    return stores.Tokens(
        vectors=tokens.vectors[first:last],
        offsets=tokens.offsets[start : end + 1] - first,
        token_ids=None if tokens.token_ids is None else tokens.token_ids[first:last],
    )


def main(argv: list[str] | None = None) -> None:
    """``astilbe parts``: writes one part of a merged set and its slice of each score matrix."""
    parser = argparse.ArgumentParser(
        prog="astilbe parts",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--set", type=Path, required=True)
    parser.add_argument("--part", required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--out-set", type=Path, required=True)
    parser.add_argument("--out-scores", type=Path, required=True)
    args = parser.parse_args(argv)
    for out in (args.out_set, args.out_scores):
        if out.exists():
            raise SystemExit(f"{out} exists")

    corpus, queries, qrels = read_set(args.set)
    doc_ids, query_ids = list(corpus), list(queries)
    d0, d1 = span(doc_ids, args.part)
    q0, q1 = span(query_ids, args.part)

    corpus_rows = [row for row in rows(args.set / "corpus.jsonl") if str(row["id"]).startswith(args.part + "/")]
    part_queries = {key: queries[key] for key in query_ids[q0:q1]}
    write_set(args.out_set, corpus_rows, part_queries, {key: qrels[key] for key in part_queries})

    sides = {
        "queries": matrices.side(query_ids[q0:q1], stores.digest(list(part_queries.values()))),
        "documents": matrices.side(doc_ids[d0:d1], stores.digest(list(corpus.values())[d0:d1])),
    }
    args.out_scores.mkdir(parents=True)
    for path in sorted(args.scores.glob("*.npy")):
        sliced = np.ascontiguousarray(matrices.load(path, corpus, queries)[q0:q1, d0:d1])
        matrices.save(args.out_scores / path.name, sliced, sides | {"made": {"scores": str(path), "part": args.part}})
    print(f"{args.part}: documents {d0}-{d1}, queries {q0}-{q1}", flush=True)


if __name__ == "__main__":
    main()
