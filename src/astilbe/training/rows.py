"""Training rows: a query, a relevant document, negatives and, for distillation, a teacher's score of each document.

The files may name their columns as they like (``Columns``). The rows come back as the columns Sentence Transformers
reads in order: ``query``, ``positive``, ``negative_1`` .. ``negative_N`` and, with scores, ``label``, the teacher's
scores in the order of the document columns.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datasets import Dataset

from astilbe.data import read_columns


@dataclass(frozen=True)
class Columns:
    """Names of the columns in the training files.

    Attributes:
        query, positive: a text per row.
        negatives: one or more columns, each with a text or a list of texts per row.
        positive_score: the teacher's score of the positive; ``None`` without distillation.
        negative_scores: one or more columns, each with a score or a list of scores per row, in the order of
            ``negatives``; empty without distillation.
    """

    query: str = "query"
    positive: str = "positive"
    negatives: Sequence[str] = ("negatives",)
    positive_score: str | None = None
    negative_scores: Sequence[str] = ()

    def names(self) -> list[str]:
        """Every column to read."""
        scores = [] if self.positive_score is None else [self.positive_score, *self.negative_scores]
        return [self.query, self.positive, *self.negatives, *scores]


def _joined(table: dict[str, list[Any]], names: Sequence[str]) -> list[list[Any]]:
    """The cells of several columns as one list per row; a cell that holds a list adds its items."""
    return [
        [item for cell in cells for item in (cell if isinstance(cell, list) else [cell])]
        for cells in zip(*(table[name] for name in names), strict=True)
    ]


def _cut(found: list[list[Any]], count: int) -> list[list[Any]]:
    """The first ``count`` negatives of every row.

    Raises:
        ValueError: when a row has fewer.
    """
    for number, items in enumerate(found):
        if len(items) < count:
            raise ValueError(f"row {number} has {len(items)} negatives, {count} asked for")

    return [items[:count] for items in found]


def _check_texts(found: dict[str, list[Any]]) -> None:
    """Stops unless every cell is a text.

    Raises:
        ValueError: naming the row and the column of the first that is not.
    """
    for name, cells in found.items():
        for number, cell in enumerate(cells):
            if not isinstance(cell, str):
                raise ValueError(f"row {number} has no text as its {name}: {cell!r}")


def _labels(table: dict[str, list[Any]], columns: Columns, negatives: list[list[Any]], count: int) -> list[list[float]]:
    """The teacher's scores of each row's positive and of its first ``count`` negatives.

    Raises:
        ValueError: when a row has another number of scores than of negatives, or a score that is not finite.
    """
    scores = _joined(table, columns.negative_scores) if columns.negative_scores else [[] for _ in negatives]
    labels = []
    for number, (first, rest, texts) in enumerate(
        zip(table[str(columns.positive_score)], scores, negatives, strict=True)
    ):
        if len(rest) != len(texts):
            raise ValueError(f"row {number} has {len(texts)} negatives and {len(rest)} scores of them")
        if any(score is None for score in (first, *rest)):
            raise ValueError(f"row {number} lacks a score of the teacher")
        label = [float(first), *map(float, rest)]
        if not all(math.isfinite(score) for score in label):
            raise ValueError(f"row {number} has a score of the teacher that is not finite")
        labels.append(label[: count + 1])

    return labels


def training_rows(
    files: list[Path], columns: Columns, negatives: int | None = None, rows: int | None = None, seed: int = 42
) -> Dataset:
    """The rows shuffled with ``seed``, the first ``rows`` of them (all when ``rows`` is None).

    Args:
        files: .parquet, .jsonl or .csv files, read one after the other.
        columns: the names of their columns.
        negatives: negatives used per row, the first ones; the number of the first row when None.
        rows: rows kept after shuffling.
        seed: the order of the rows.

    Raises:
        ValueError: when a row lacks a text, a negative or a finite score, or when more rows are asked for than there
            are.
    """
    table = read_columns(files, columns.names())
    n_rows = len(table[columns.query])
    if n_rows == 0:
        raise ValueError("the training files have no rows")
    if rows is not None and rows > n_rows:
        raise ValueError(f"{rows} rows asked for, the files have {n_rows}")

    texts = _joined(table, columns.negatives) if columns.negatives else [[] for _ in range(n_rows)]
    count = len(texts[0]) if negatives is None else negatives
    used = _cut(texts, count)
    found: dict[str, list[Any]] = {"query": table[columns.query], "positive": table[columns.positive]}
    found |= {f"negative_{i + 1}": [row[i] for row in used] for i in range(count)}
    _check_texts(found)

    if columns.positive_score is not None:
        found["label"] = _labels(table, columns, texts, count)

    dataset = Dataset.from_dict(found).shuffle(seed=seed)
    return dataset if rows is None else dataset.select(range(rows))
