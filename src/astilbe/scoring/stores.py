"""Embeddings kept on disk so that every measurement reads the same vectors.

A store is a directory for one model, one set and one document length. A multi-vector side is one
float16 array of all token vectors with the offsets of its texts, the token ids and the character
span of each token; a dense side is one float16 array; a sparse side is a SciPy CSR matrix. The ids
of the documents and queries, in the order of the arrays, and a digest of the document texts are in
ids.json.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from numpy.lib.format import open_memmap

SIDES = ("documents", "queries")


@dataclass
class Tokens:
    """Token vectors of many texts.

    Attributes:
        vectors: ``(tokens, dim)`` float16, memory-mapped.
        offsets: ``(texts + 1,)``; text ``i`` owns ``vectors[offsets[i]:offsets[i + 1]]``.
        token_ids: ``(tokens,)`` ids of the tokenizer.
        spans: ``(tokens, 2)`` character start and end of each token in the prompted text.
    """

    vectors: np.ndarray
    offsets: np.ndarray
    token_ids: np.ndarray
    spans: np.ndarray

    def __len__(self) -> int:
        """The number of texts."""
        return len(self.offsets) - 1

    def lengths(self) -> np.ndarray:
        """Vectors per text."""
        return np.diff(self.offsets)

    def text(self, index: int) -> np.ndarray:
        """The vectors of one text, ``(length, dim)``."""
        return self.vectors[self.offsets[index] : self.offsets[index + 1]]


def new_tokens(directory: Path, side: str, lengths: list[int], dim: int, dtype: str = "float16") -> Tokens:
    """Empty arrays on disk for texts of the given token counts, to be filled in place (vectors in ``dtype``)."""
    directory.mkdir(parents=True, exist_ok=True)
    total = int(sum(lengths))
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    np.save(directory / f"{side}.offsets.npy", offsets)

    return Tokens(
        vectors=open_memmap(directory / f"{side}.vectors.npy", mode="w+", dtype=np.dtype(dtype), shape=(total, dim)),
        offsets=offsets,
        token_ids=open_memmap(directory / f"{side}.tokens.npy", mode="w+", dtype=np.int32, shape=(total,)),
        spans=open_memmap(directory / f"{side}.spans.npy", mode="w+", dtype=np.int32, shape=(total, 2)),
    )


def open_tokens(directory: Path, side: str) -> Tokens:
    """The token vectors of one side of a store, memory-mapped read-only."""
    return Tokens(
        vectors=np.load(directory / f"{side}.vectors.npy", mmap_mode="r"),
        offsets=np.load(directory / f"{side}.offsets.npy"),
        token_ids=np.load(directory / f"{side}.tokens.npy", mmap_mode="r"),
        spans=np.load(directory / f"{side}.spans.npy", mmap_mode="r"),
    )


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


def save_ids(directory: Path, documents: list[str], queries: list[str], documents_digest: str) -> None:
    """The ids in the order of the arrays, and the digest of the document texts."""
    record = {"documents": documents, "queries": queries, "documents_digest": documents_digest}
    (directory / "ids.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")


def load_ids(directory: Path) -> tuple[list[str], list[str], str]:
    """Document ids, query ids and the digest of the document texts."""
    record = json.loads((directory / "ids.json").read_text(encoding="utf-8"))
    return record["documents"], record["queries"], record["documents_digest"]
