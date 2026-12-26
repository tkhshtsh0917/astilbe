"""A store with fewer vectors per document, merged by Sentence Transformers' token pooling.

    astilbe pool --store STORE --pool-factor 2 --protected-tokens 4 --out POOLED_STORE

Similar vectors of a document are merged into their mean, which leaves about ``1 / --pool-factor`` of them. The
clustering is that of ``HierarchicalTokenPooling`` in Sentence Transformers, after Clavié, Chaffin and Adams (arXiv
2409.14683). The first ``--protected-tokens`` vectors of each document are kept as they are. Count the special tokens
and the tokens of the document prompt at the start of a text: merging a prompt's vectors with those of the text can cost
far more accuracy than the merging of the text itself.

POOLED_STORE is a store like any other: ``astilbe score``, ``astilbe compress`` and the examples read it. Its
queries are links to those of STORE, so move both together. It must not exist.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from collections.abc import Iterator
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sentence_transformers.multi_vector_encoder.modules import HierarchicalTokenPooling

from astilbe.scoring import stores

_DOCUMENTS: stores.Tokens
_POOLING: Any


def _prepare(store: Path, factor: int, protected: int) -> None:
    """Prepares a worker: one thread, the store and the pooling."""
    global _DOCUMENTS, _POOLING
    torch.set_num_threads(1)
    _DOCUMENTS = stores.open_tokens(store, "documents")
    _POOLING = HierarchicalTokenPooling(factor, num_protected_tokens=protected)


def _merge(index: int) -> np.ndarray:
    """The merged vectors of one document."""
    vectors = torch.from_numpy(np.array(_DOCUMENTS.text(index), dtype=np.float32))
    merged: np.ndarray = _POOLING.pool([vectors])[0].numpy()
    return merged


def merged_documents(store: Path, factor: int, protected: int, workers: int | None = None) -> Iterator[np.ndarray]:
    """The merged vectors of every document of a store, in order, computed by ``workers`` processes.

    Raises:
        ValueError: when the factor is below 1 or the number of protected vectors below 0.
    """
    if factor < 1 or protected < 0:
        raise ValueError(f"cannot merge by a factor of {factor} with {protected} vectors kept apart")
    count = len(stores.open_tokens(store, "documents"))
    with get_context("spawn").Pool(workers, _prepare, (store, factor, protected)) as pool:
        yield from pool.imap(_merge, range(count), chunksize=8)


def write_documents(merged: Iterator[np.ndarray], out: Path, dim: int, dtype: np.dtype) -> stores.Tokens:
    """Streams the documents to a scratch file, then writes them as the document side of the store ``out``."""
    lengths = []
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        raw = Path(scratch) / "vectors.bin"
        with raw.open("wb") as handle:
            for vectors in merged:
                handle.write(np.ascontiguousarray(vectors, dtype=dtype).tobytes())
                lengths.append(len(vectors))

        tokens = stores.new_tokens(out, "documents", lengths, dim, dtype.name, with_ids=False)
        tokens.vectors[:] = np.memmap(raw, dtype=dtype, mode="r", shape=tokens.vectors.shape)

    return tokens


def main(argv: list[str] | None = None) -> None:
    """``astilbe pool``: writes the store with merged documents."""
    parser = argparse.ArgumentParser(
        prog="astilbe pool",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--pool-factor", type=int, required=True)
    parser.add_argument("--protected-tokens", type=int, default=1, help="leading vectors kept apart (default: 1)")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="processes that merge")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.pool_factor < 1 or args.protected_tokens < 0 or args.workers < 1:
        parser.error("--pool-factor and --workers start at 1, --protected-tokens at 0")
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")

    source = stores.open_tokens(args.store, "documents")
    settings = stores.load_settings(args.store)
    if "pooled" in settings:
        raise SystemExit(f"{args.store} is merged already: merge the store it was made from")
    args.out.mkdir(parents=True)

    merged = merged_documents(args.store, args.pool_factor, args.protected_tokens, args.workers)
    tokens = write_documents(merged, args.out, source.vectors.shape[1], source.vectors.dtype)
    stores.link_side(args.store, args.out, "queries")
    shutil.copyfile(args.store / "ids.json", args.out / "ids.json")

    settings["stored"] = settings.get("stored", {}) | {"documents": int(tokens.offsets[-1])}
    settings["pooled"] = {
        "from": str(args.store),
        "pool_factor": args.pool_factor,
        "protected_tokens": args.protected_tokens,
    }
    stores.save_settings(args.out, settings)
    print(f"{source.lengths().mean():.1f} vectors per document, now {tokens.lengths().mean():.1f}", flush=True)


if __name__ == "__main__":
    main()
