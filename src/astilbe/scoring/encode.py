"""Encode one set with one model and keep the vectors on disk.

    astilbe encode --kind multi --model DIR --set SETS/dev --document-length 512 --query-length 256 --out STORE
    astilbe encode --kind sparse --model NAME --set SETS/dev --document-length 512 \\
        --query-dims 64 --document-dims 256 --out STORE

The set is a directory as ``astilbe sets`` writes it. Documents are cut at ``--document-length`` tokens. A store given
with ``--documents-from`` supplies the document side when it holds the same documents (same ids and
texts) as the same model gives them at the same length and precision, so a corpus shared by two splits is encoded once;
the first documents are encoded again to tell whether the model is the same. ``--token-budget`` caps
the tokens of one batch (the batch of each chunk of 2,000 texts shrinks to fit its longest text), so short and
long documents of a mixed set are both encoded at a sensible batch size. STORE must not exist.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from astilbe.scoring import encoders, stores
from astilbe.scoring.sets import read_set

CHUNK = 2000
SAMPLE = 4  # documents encoded again to compare a store with a model
TOLERANCE = 2e-3  # largest difference allowed, over the largest component


def chunks(texts: list[str]) -> list[list[str]]:
    """The texts in pieces of ``CHUNK``, so a long corpus is never held as vectors in memory at once."""
    return [texts[start : start + CHUNK] for start in range(0, len(texts), CHUNK)]


def batch_for(model: Any, texts: list[str], side: str, args: argparse.Namespace) -> int:
    """``--batch-size``, shrunk so the chunk's longest text times the batch stays within ``--token-budget``."""
    tokenizer = getattr(model[0], "tokenizer", None)
    if not args.token_budget or not callable(tokenizer):
        return int(args.batch_size)
    prompt = model.prompts.get("query" if side == "queries" else "document") or ""
    ids = tokenizer([prompt + text for text in texts], truncation=True, max_length=args.document_length)["input_ids"]
    return max(1, min(int(args.batch_size), args.token_budget // max(len(row) for row in ids)))


def write_multi(model: Any, texts: list[str], side: str, out: Path, args: argparse.Namespace) -> int:
    """Token vectors and token ids of one side; returns the number of vectors.

    Raises:
        ValueError: when the model keeps a different number of vectors than the tokenizer gives tokens.
    """
    lengths = [len(ids) for piece in chunks(texts) for ids in encoders.token_ids(model, piece, side)]
    store = stores.new_tokens(out, side, lengths, model.get_embedding_dimension(), args.precision)
    assert store.token_ids is not None  # new_tokens makes them unless told not to
    position = 0
    for piece in chunks(texts):
        token_ids = encoders.token_ids(model, piece, side)
        vectors = encoders.encode_multi(model, piece, side, batch_for(model, piece, side, args))
        for ids, vector in zip(token_ids, vectors, strict=True):
            if len(vector) != len(ids):
                raise ValueError(f"{len(vector)} vectors for {len(ids)} tokens")
            end = position + len(ids)
            store.vectors[position:end] = vector
            store.token_ids[position:end] = ids
            position = end

    return position


def write_side(kind: str, model: Any, texts: list[str], side: str, out: Path, args: argparse.Namespace) -> int:
    """Encode one side into the store; returns the number of stored vectors or non-zero weights."""
    if kind == "multi":
        return write_multi(model, texts, side, out, args)
    if kind == "dense":
        dense = np.concatenate(
            [encoders.encode_dense(model, piece, side, batch_for(model, piece, side, args)) for piece in chunks(texts)]
        )
        stores.save_dense(out, side, dense)
        return len(dense)

    cap = args.query_dims if side == "queries" else args.document_dims
    rows = sp.vstack(
        [
            encoders.encode_sparse(model, piece, side, batch_for(model, piece, side, args), cap)
            for piece in chunks(texts)
        ]
    )
    stores.save_sparse(out, side, rows.tocsr())
    return int(rows.nnz)


def same_vectors(kind: str, model: Any, texts: list[str], source: Path, cap: int | None) -> bool:
    """Whether a model gives the first documents of a store the vectors stored for them."""
    sample = texts[:SAMPLE]
    if kind == "multi":
        documents = stores.open_tokens(source, "documents")
        stored = [documents.text(index) for index in range(len(sample))]
        made = encoders.encode_multi(model, sample, "documents", SAMPLE)
    elif kind == "dense":
        stored = list(stores.load_dense(source, "documents")[: len(sample)])
        made = list(encoders.encode_dense(model, sample, "documents", SAMPLE))
    else:
        stored = [stores.load_sparse(source, "documents")[: len(sample)].toarray()]
        made = [encoders.encode_sparse(model, sample, "documents", SAMPLE, cap).toarray()]

    return all(
        old.shape == new.shape and np.abs(old - new).max() <= TOLERANCE * np.abs(new).max()
        for old, new in zip(stored, made, strict=True)
    )


def check_source(source: Path, corpus: dict[str, str], settings: dict[str, Any], precision: str) -> None:
    """Stops unless the document side of a store can stand for these documents.

    Raises:
        ValueError: when it holds other or merged documents, or was made with another model, length or precision.
    """
    ids, _, digest = stores.load_ids(source)
    record = stores.load_settings(source)
    if "pooled" in record:
        raise ValueError(f"{source} holds merged documents: name the store it was made from")
    if ids != list(corpus) or digest != stores.digest(list(corpus.values())):
        raise ValueError(f"{source} does not hold the same documents")
    if record["model"] != settings or record["batching"]["precision"] != precision:
        raise ValueError(f"{source} was not made under the same settings")


def check_options(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Stops with an error where an option has no effect on the kind of model, and fills in the precision."""
    for kind, options in (("multi", ("query_length", "precision")), ("sparse", ("query_dims", "document_dims"))):
        for name in options:
            if args.kind != kind and getattr(args, name) is not None:
                parser.error(f"--{name.replace('_', '-')} is for --kind {kind}")
    args.precision = args.precision or "float16"


def main(argv: list[str] | None = None) -> None:
    """``astilbe encode``: writes the store of one model on one set."""
    parser = argparse.ArgumentParser(
        prog="astilbe encode",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--kind", choices=encoders.KINDS, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--set", type=Path, required=True)
    parser.add_argument("--document-length", type=int, required=True, help="tokens read of a document")
    parser.add_argument("--query-length", type=int, help="multi only; the saved limit when not given")
    parser.add_argument("--query-dims", type=int, help="sparse only: weights kept per query")
    parser.add_argument("--document-dims", type=int, help="sparse only: weights kept per document")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--token-budget", type=int, help="most tokens in one batch")
    parser.add_argument("--precision", choices=["float16", "float32"], help="multi only (default: float16)")
    parser.add_argument("--documents-from", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    check_options(parser, args)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")

    start = time.time()
    corpus, queries, _ = read_set(args.set)
    model, settings = encoders.load(args.kind, args.model, args.document_length, args.query_length)
    settings.update({"query_dims": args.query_dims, "document_dims": args.document_dims})
    batching = {"batch_size": args.batch_size, "token_budget": args.token_budget, "precision": args.precision}
    texts = list(corpus.values())

    counts = {}
    if args.documents_from:
        check_source(args.documents_from, corpus, settings, args.precision)
        if not same_vectors(args.kind, model, texts, args.documents_from, args.document_dims):
            raise ValueError(f"{args.documents_from} holds vectors that {args.model} does not give")
        stores.link_side(args.documents_from, args.out, "documents")
    else:
        counts["documents"] = write_side(args.kind, model, texts, "documents", args.out, args)
    if queries:
        counts["queries"] = write_side(args.kind, model, list(queries.values()), "queries", args.out, args)

    stores.save_ids(args.out, corpus, queries)
    record = {
        "model": settings,
        "batching": batching,
        "set": str(args.set),
        "stored": counts,
        "seconds": round(time.time() - start),
    }
    stores.save_settings(args.out, record)
    print(json.dumps(record, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
