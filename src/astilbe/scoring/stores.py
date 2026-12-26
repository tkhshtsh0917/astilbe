"""Embeddings kept on disk so that every measurement reads the same vectors.

A store is a directory for one model, one set and one document length. A multi-vector side is one
array of all token vectors with the offsets of its texts and the token ids (none for documents whose
vectors were merged by ``astilbe pool``); a dense side is one float16 array; a sparse side is a SciPy
CSR matrix. The ids of the documents and queries, in the order of the arrays, and digests of
their texts are in ids.json, the settings the store was made with in settings.json.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.lib.format import open_memmap

SIDES = ("documents", "queries")


@dataclass
class Tokens:
    """Token vectors of many texts.

    Attributes:
        vectors: ``(tokens, dim)``, memory-mapped.
        offsets: ``(texts + 1,)``; text ``i`` owns ``vectors[offsets[i]:offsets[i + 1]]``.
        token_ids: ``(tokens,)`` ids of the tokenizer; ``None`` when the vectors are not one per token.
    """

    vectors: np.ndarray
    offsets: np.ndarray
    token_ids: np.ndarray | None = None

    def __len__(self) -> int:
        """The number of texts."""
        return len(self.offsets) - 1

    def lengths(self) -> np.ndarray:
        """Vectors per text."""
        return np.diff(self.offsets)

    def text(self, index: int) -> np.ndarray:
        """The vectors of one text, ``(length, dim)``."""
        return self.vectors[self.offsets[index] : self.offsets[index + 1]]


def new_tokens(
    directory: Path, side: str, lengths: list[int], dim: int, dtype: str = "float16", with_ids: bool = True
) -> Tokens:
    """Empty arrays on disk for texts of the given numbers of vectors, to be filled in place."""
    directory.mkdir(parents=True, exist_ok=True)
    total = int(sum(lengths))
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    np.save(directory / f"{side}.offsets.npy", offsets)

    return Tokens(
        vectors=open_memmap(directory / f"{side}.vectors.npy", mode="w+", dtype=np.dtype(dtype), shape=(total, dim)),
        offsets=offsets,
        token_ids=open_memmap(directory / f"{side}.tokens.npy", mode="w+", dtype=np.int32, shape=(total,))
        if with_ids
        else None,
    )


def open_tokens(directory: Path, side: str) -> Tokens:
    """The token vectors of one side of a store, memory-mapped read-only."""
    ids = directory / f"{side}.tokens.npy"
    return Tokens(
        vectors=np.load(directory / f"{side}.vectors.npy", mmap_mode="r"),
        offsets=np.load(directory / f"{side}.offsets.npy"),
        token_ids=np.load(ids, mmap_mode="r") if ids.exists() else None,
    )


def link_side(source: Path, out: Path, side: str) -> None:
    """Reuses one side of ``source`` in the store ``out``, by relative links to its files: move both together."""
    out.mkdir(parents=True, exist_ok=True)
    for path in source.glob(f"{side}.*"):
        os.symlink(os.path.relpath(path.resolve(), out.resolve()), out / path.name)


def load_settings(directory: Path) -> dict[str, Any]:
    """The settings a store was made with."""
    settings: dict[str, Any] = json.loads((directory / "settings.json").read_text(encoding="utf-8"))
    return settings


def save_settings(directory: Path, settings: dict[str, Any]) -> None:
    """Writes the settings a store was made with."""
    (directory / "settings.json").write_text(json.dumps(settings, ensure_ascii=False, indent=1), encoding="utf-8")


def save_dense(directory: Path, side: str, vectors: np.ndarray) -> None:
    """One vector per text, stored as float16."""
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / f"{side}.dense.npy", vectors.astype(np.float16))


def load_dense(directory: Path, side: str) -> np.ndarray:
    """The dense vectors of one side, ``(texts, dim)``."""
    loaded: np.ndarray = np.load(directory / f"{side}.dense.npy")
    return loaded


def save_sparse(directory: Path, side: str, matrix: sp.csr_matrix) -> None:
    """One sparse row per text."""
    directory.mkdir(parents=True, exist_ok=True)
    sp.save_npz(directory / f"{side}.sparse.npz", matrix)


def load_sparse(directory: Path, side: str) -> sp.csr_matrix:
    """The sparse rows of one side."""
    return sp.load_npz(directory / f"{side}.sparse.npz").tocsr()


def digest(texts: list[str]) -> str:
    """SHA-256 over the texts in order, to tell whether two stores hold the same documents."""
    sha = hashlib.sha256()
    for text in texts:
        sha.update(text.encode("utf-8"))
        sha.update(b"\x00")

    return sha.hexdigest()


def save_ids(directory: Path, documents: dict[str, str], queries: dict[str, str]) -> None:
    """The ids in the order of the arrays, and the digests of the texts they stand for."""
    record = {
        "documents": list(documents),
        "queries": list(queries),
        "documents_digest": digest(list(documents.values())),
        "queries_digest": digest(list(queries.values())),
    }
    (directory / "ids.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")


def load_ids(directory: Path) -> tuple[list[str], list[str], str]:
    """Document ids, query ids and the digest of the document texts."""
    record = json.loads((directory / "ids.json").read_text(encoding="utf-8"))
    return record["documents"], record["queries"], record["documents_digest"]


def queries_digest(directory: Path) -> str | None:
    """The digest of the query texts; None for a store of 0.2, which has none."""
    found: str | None = json.loads((directory / "ids.json").read_text(encoding="utf-8")).get("queries_digest")
    return found


def check_set(directory: Path, corpus: dict[str, str], queries: dict[str, str]) -> None:
    """Stops unless a store holds this set.

    Raises:
        ValueError: when its ids or its texts are others.
    """
    same = load_ids(directory) == (list(corpus), list(queries), digest(list(corpus.values())))
    if not same or queries_digest(directory) not in (None, digest(list(queries.values()))):
        raise ValueError(f"{directory} holds the vectors of another set")
