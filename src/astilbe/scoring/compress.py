"""Documents with fewer, smaller or coarser vectors, scored by MaxSim without training.

    astilbe compress --set SETS/dev-ft7 --store STORE [--part mldr] --pca-from TRAIN_STORE --out RESULT.json

Arms (documents only; queries unchanged except under PCA): Ward pooling of tokens by a factor of 2, 3 or
4 within windows of 512 tokens (our own implementation; Ward over whole documents of thousands of tokens
is too slow), bunsetsu-like pooling (``astilbe.scoring.phrases``), PCA to 64 dimensions fitted on a sample
of the training store's tokens (both sides projected), int8 with one scale per vector, and the sign of
each component. Each arm reports nDCG@10, vectors and bytes per document. Pooled documents are written
one arm at a time to a scratch directory next to the output and removed after scoring. ``--part``
restricts a merged set to one part (``astilbe.scoring.parts``). RESULT.json must not exist.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections.abc import Callable, Iterable, Iterator
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from astilbe.scoring import maxsim, metrics, parts, phrases, stores
from astilbe.scoring.reduce import binary, int8, pca_basis, unit, ward
from astilbe.scoring.sets import read_set

FACTORS = (2, 3, 4)
BYTES = {
    "none": 256,
    "int8": 130,
    "binary": 16,
    "pca64": 128,
    "bunsetsu": 256,
    "ward2": 256,
    "ward3": 256,
    "ward4": 256,
}


def pooled_store(pooled: Iterable[np.ndarray], directory: Path, dim: int, dtype: np.dtype) -> stores.Tokens:
    """The pooled documents streamed to a file in ``directory`` (in ``dtype``), memory-mapped for scoring."""
    path, lengths = directory / "vectors.bin", []
    with path.open("wb") as handle:
        for vectors in pooled:
            handle.write(np.ascontiguousarray(vectors, dtype=dtype).tobytes())
            lengths.append(len(vectors))
    total = int(sum(lengths))
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    vectors_map = np.memmap(path, dtype=dtype, mode="r", shape=(total, dim))
    return stores.Tokens(vectors_map, offsets, np.zeros(0, np.int32), np.zeros((0, 2), np.int32))


def pooled_arms(documents: stores.Tokens, texts: list[str]) -> dict[str, Callable[[], Iterator[np.ndarray]]]:
    """The pooling arms, each yielding its documents' vectors in order when called."""

    def text(i: int) -> np.ndarray:
        """The prompted text of document ``i``."""
        return np.asarray(documents.text(i), dtype=np.float32)

    def bunsetsu() -> Iterator[np.ndarray]:
        """Documents pooled by phrase groups, in order."""
        for i in range(len(documents)):
            spans = np.asarray(documents.spans[documents.offsets[i] : documents.offsets[i + 1]])
            yield phrases.pooled(text(i), phrases.token_groups(texts[i], spans))

    def by_ward(factor: int) -> Iterator[np.ndarray]:
        """Documents pooled by Ward clustering at ``factor``, in order, computed in parallel."""
        with Pool() as pool:
            yield from pool.imap(partial(ward, factor=factor), (text(i) for i in range(len(documents))), chunksize=16)

    arms: dict[str, Callable[[], Iterator[np.ndarray]]] = {"bunsetsu": bunsetsu}
    arms.update({f"ward{factor}": partial(by_ward, factor) for factor in FACTORS})
    return arms


def measure(
    scores: np.ndarray, query_ids: list[str], doc_ids: list[str], qrels: object, vectors: float, name: str
) -> dict[str, float]:
    """nDCG@10 and the size of an arm."""
    found = {
        "ndcg@10": float(metrics.ndcg_per_query(scores, query_ids, doc_ids, qrels).mean()),  # type: ignore[arg-type]
        "vectors_per_document": vectors,
        "bytes_per_document": vectors * BYTES[name],
    }
    print(name, {key: round(value, 4) for key, value in found.items()}, flush=True)
    return found


def main(argv: list[str] | None = None) -> None:
    """``astilbe compress``: writes nDCG@10, vectors and bytes per document of each arm."""
    parser = argparse.ArgumentParser(
        prog="astilbe compress",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--set", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--part")
    parser.add_argument("--pca-from", type=Path)
    parser.add_argument("--arms", default="none,int8,binary,pca64,bunsetsu,ward2,ward3,ward4")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    corpus, query_texts, qrels = read_set(args.set)
    doc_ids, query_ids = list(corpus), list(query_texts)
    documents, queries = stores.open_tokens(args.store, "documents"), stores.open_tokens(args.store, "queries")
    if args.part:
        (d0, d1), (q0, q1) = parts.span(doc_ids, args.part), parts.span(query_ids, args.part)
        documents, queries = parts.view(documents, d0, d1), parts.view(queries, q0, q1)
        doc_ids, query_ids = doc_ids[d0:d1], query_ids[q0:q1]
    prompt = (
        json.loads((args.store / "settings.json").read_text(encoding="utf-8"))["model"]["prompts"].get("document") or ""
    )
    length = float(documents.lengths().mean())

    chosen = set(args.arms.split(","))
    result = {}
    for name, transform in {"none": None, "int8": int8, "binary": binary}.items():
        if name not in chosen:
            continue
        result[name] = measure(
            maxsim.score_matrix(queries, documents, transform=transform),
            query_ids,
            doc_ids,
            qrels,
            length,
            name,
        )
    if args.pca_from and "pca64" in chosen:
        basis = pca_basis(args.pca_from)
        projected = unit(np.asarray(queries.vectors, dtype=np.float64) @ basis.T).astype(queries.vectors.dtype)
        arm_queries = stores.Tokens(projected, queries.offsets, queries.token_ids, queries.spans)
        scores = maxsim.score_matrix(arm_queries, documents, transform=lambda v: unit(v.astype(np.float64) @ basis.T))
        result["pca64"] = measure(scores, query_ids, doc_ids, qrels, length, "pca64")

    for name, make in pooled_arms(documents, [prompt + corpus[key] for key in doc_ids]).items():
        if name not in chosen:
            continue
        with tempfile.TemporaryDirectory(dir=args.out.parent) as scratch:
            store = pooled_store(make(), Path(scratch), documents.vectors.shape[1], documents.vectors.dtype)
            result[name] = measure(
                maxsim.score_matrix(queries, store),
                query_ids,
                doc_ids,
                qrels,
                float(store.lengths().mean()),
                name,
            )
            del store
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
