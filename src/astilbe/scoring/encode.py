"""Encode one set with one model and keep the vectors on disk.

    astilbe encode --kind multi --model DIR --set SETS/dev-ft7 --length 512 --query-length 256 --out STORE
    astilbe encode --kind sparse --model NAME --set SETS/dev-ft7 --length 512 \\
        --query-dims 64 --document-dims 256 --out STORE

The set is a directory as ``astilbe sets`` writes it. Documents are cut at ``--length`` tokens. A store given
with ``--documents-from`` supplies the document side when it holds the same documents (same ids and
texts, same model, same length), so a corpus shared by two splits is encoded once. ``--token-budget`` caps
the tokens of one batch (the batch of each chunk of 2,000 texts shrinks to fit its longest text), so short and
long documents of a mixed set are both encoded at a sensible batch size. STORE must not exist.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from astilbe.scoring import encoders, stores
from astilbe.scoring.sets import read_set

CHUNK = 2000


def chunks(texts: list[str]) -> list[list[str]]:
    """The texts in pieces of ``CHUNK``, so a long corpus is never held as vectors in memory at once."""
    return [texts[start : start + CHUNK] for start in range(0, len(texts), CHUNK)]


def batch_for(model: Any, texts: list[str], side: str, args: argparse.Namespace) -> int:
    """``--batch-size``, shrunk so the chunk's longest text times the batch stays within ``--token-budget``."""
    tokenizer = getattr(model[0], "tokenizer", None)
    if not args.token_budget or not callable(tokenizer):
        return int(args.batch_size)
    prompt = model.prompts.get("query" if side == "queries" else "document") or ""
    ids = tokenizer([prompt + text for text in texts], truncation=True, max_length=args.length)["input_ids"]
    return max(1, min(int(args.batch_size), args.token_budget // max(len(row) for row in ids)))


def write_multi(model: Any, texts: list[str], side: str, out: Path, args: argparse.Namespace) -> int:
    """Token vectors, token ids and spans of one side; returns the number of vectors.

    Raises:
        ValueError: when the model keeps a different number of vectors than the tokenizer gives tokens.
    """
    lengths = [len(ids) for piece in chunks(texts) for ids in encoders.token_info(model, piece, side)[0]]
    store = stores.new_tokens(out, side, lengths, model.get_embedding_dimension(), args.precision)
    position = 0
    for piece in chunks(texts):
        token_ids, spans = encoders.token_info(model, piece, side)
        vectors = encoders.encode_multi(model, piece, side, batch_for(model, piece, side, args))
        for ids, span, vector in zip(token_ids, spans, vectors, strict=True):
            if len(vector) != len(ids):
                raise ValueError(f"{len(vector)} vectors for {len(ids)} tokens")
            end = position + len(ids)
            store.vectors[position:end] = vector
            store.token_ids[position:end] = ids
            store.spans[position:end] = span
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


def link_documents(source: Path, out: Path, doc_ids: list[str], digest: str, settings: dict[str, Any]) -> None:
    """Reuse the document side of ``source``.

    Raises:
        ValueError: when ``source`` holds other documents or was made with another model or length.
    """
    ids, _, source_digest = stores.load_ids(source)
    source_settings = json.loads((source / "settings.json").read_text(encoding="utf-8"))["model"]
    if ids != doc_ids or source_digest != digest or source_settings != settings:
        raise ValueError(f"{source} does not hold the same documents under the same settings")

    out.mkdir(parents=True)
    for path in source.glob("documents.*"):
        os.symlink(path.resolve(), out / path.name)


def main(argv: list[str] | None = None) -> None:
    """``astilbe encode``: writes the store of one model on one set."""
    parser = argparse.ArgumentParser(
        prog="astilbe encode",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--kind", choices=encoders.KINDS, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--set", type=Path, required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--query-length", type=int, help="multi only; the saved limit when not given")
    parser.add_argument("--query-dims", type=int, help="sparse only: weights kept per query")
    parser.add_argument("--document-dims", type=int, help="sparse only: weights kept per document")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--token-budget", type=int, help="most tokens in one batch")
    parser.add_argument("--precision", choices=["float16", "float32"], default="float16", help="multi only")
    parser.add_argument("--documents-from", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")

    start = time.time()
    corpus, queries, _ = read_set(args.set)
    model, settings = encoders.load(args.kind, args.model, args.length, args.query_length)
    settings.update({"query_dims": args.query_dims, "document_dims": args.document_dims})
    batching = {"batch_size": args.batch_size, "token_budget": args.token_budget, "precision": args.precision}
    doc_ids, digest = list(corpus), stores.digest(list(corpus.values()))

    counts = {}
    if args.documents_from:
        link_documents(args.documents_from, args.out, doc_ids, digest, settings)
    else:
        counts["documents"] = write_side(args.kind, model, list(corpus.values()), "documents", args.out, args)
    if queries:
        counts["queries"] = write_side(args.kind, model, list(queries.values()), "queries", args.out, args)

    stores.save_ids(args.out, doc_ids, list(queries), digest)
    record = {
        "model": settings,
        "batching": batching,
        "set": str(args.set),
        "stored": counts,
        "seconds": round(time.time() - start),
    }
    (args.out / "settings.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
