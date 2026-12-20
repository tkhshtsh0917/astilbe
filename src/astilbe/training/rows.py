"""Training rows read from the training file of the muscari-ja data steps (``mixed-filtered.parquet``).

The parquet has one row per query: ``anc`` (the query), ``pos``, ``neg`` (a list of four negatives),
``pos_score`` and ``neg_scores`` (the teacher's raw logits). The rows come back as the columns
Sentence Transformers reads in order: ``query``, ``positive``, ``negative_1`` .. ``negative_4`` and
``label``, the five teacher scores in the order of the document columns.
"""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq
from datasets import Dataset

NEGATIVES = 4
DOCUMENT_COLUMNS = ["positive", *(f"negative_{i}" for i in range(1, NEGATIVES + 1))]


def training_rows(path: Path, rows: int | None, seed: int) -> Dataset:
    """The rows shuffled with ``seed``, the first ``rows`` of them (all when ``rows`` is None).

    Raises:
        ValueError: when a row does not have four negatives and four negative scores, or when
            more rows are asked for than the file has.
    """
    table = pq.read_table(path, columns=["anc", "pos", "neg", "pos_score", "neg_scores"]).to_pydict()
    n_rows = len(table["anc"])
    if rows is not None and rows > n_rows:
        raise ValueError(f"{rows} rows asked for, the file has {n_rows}")

    columns: dict[str, list] = {"query": table["anc"], "positive": table["pos"]}
    for i in range(NEGATIVES):
        columns[f"negative_{i + 1}"] = [negatives[i] for negatives in table["neg"]]

    labels = []
    for negatives, positive_score, negative_scores in zip(
        table["neg"],
        table["pos_score"],
        table["neg_scores"],
        strict=True,
    ):
        if len(negatives) != NEGATIVES or len(negative_scores) != NEGATIVES:
            raise ValueError(f"a row has {len(negatives)} negatives and {len(negative_scores)} scores")
        labels.append([float(positive_score), *map(float, negative_scores)])
    columns["label"] = labels

    dataset = Dataset.from_dict(columns).shuffle(seed=seed)
    return dataset if rows is None else dataset.select(range(rows))
