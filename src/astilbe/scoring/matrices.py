"""Score matrices on disk: ``NAME.npy`` with, beside it, ``NAME.json`` saying whose scores they are.

The array is ``(queries, documents)``. The record holds digests of the ids and of the texts, in the order of the rows
and of the columns, so that a matrix is never read as the scores of another set of the same size, and what the matrix
was made from. A matrix without a record, made by other means, is read after a check of its shape alone.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from astilbe.scoring import stores


def record_of(path: Path) -> Path:
    """The record that belongs to a matrix."""
    return path.with_suffix(".json")


def check_new(path: Path) -> None:
    """Stops unless a matrix can be written at ``path``.

    Raises:
        SystemExit: when the name does not end in .npy, or when the matrix or its record exists.
    """
    if path.suffix != ".npy":
        raise SystemExit(f"{path}: the name of a score matrix ends in .npy")
    for file in (path, record_of(path)):
        if file.exists():
            raise SystemExit(f"{file} exists")


def side(ids: list[str], texts: str | None) -> dict[str, str | None]:
    """One side of a record: the digest of the ids, and that of the texts where it is known."""
    return {"ids": stores.digest(ids), "texts": texts}


def save(path: Path, scores: np.ndarray, record: dict[str, Any]) -> None:
    """Writes a matrix and its record: ``queries`` and ``documents`` as ``side`` gives them, and what it was made from."""
    np.save(path, scores)
    record_of(path).write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")


def load(path: Path, corpus: dict[str, str], queries: dict[str, str]) -> np.ndarray:
    """The matrix of a set.

    Raises:
        ValueError: when it is of another shape or of other texts, or when a score is not a number.
    """
    scores: np.ndarray = np.load(path)
    if scores.shape != (len(queries), len(corpus)):
        raise ValueError(f"{path} is {scores.shape}, the set is {len(queries)} x {len(corpus)}")
    if np.isnan(scores).any():
        raise ValueError(f"{path} holds scores that are not numbers")

    if not record_of(path).exists():
        print(f"{path} has no record of its ids: only its shape was checked", file=sys.stderr, flush=True)
        return scores
    record = json.loads(record_of(path).read_text(encoding="utf-8"))
    for name, texts in (("queries", queries), ("documents", corpus)):
        found, expected = record[name], side(list(texts), stores.digest(list(texts.values())))
        if found["ids"] != expected["ids"] or found["texts"] not in (None, expected["texts"]):
            raise ValueError(f"{path} holds the scores of other {name} than those of the set")

    return scores
