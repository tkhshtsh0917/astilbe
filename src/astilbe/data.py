"""Columns of training files: Parquet, JSON Lines or CSV."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def _parquet(path: Path, columns: list[str]) -> dict[str, list[Any]]:
    import pyarrow.parquet as pq

    if missing := [column for column in columns if column not in pq.read_schema(path).names]:
        raise ValueError(f"{path} has no column {', '.join(missing)}: it has {', '.join(pq.read_schema(path).names)}")

    table: dict[str, list[Any]] = pq.read_table(path, columns=columns).to_pydict()
    return table


def _rows(path: Path) -> list[dict[str, Any]]:
    """The rows of a JSON Lines or CSV file. JSON lines end at a line feed only, which strings cannot hold."""
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]

    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_columns(files: list[Path], columns: list[str]) -> dict[str, list[Any]]:
    """The named columns of the files, their rows one after the other in the order given.

    Raises:
        ValueError: for another file type, or when a file lacks a column.
    """
    found: dict[str, list[Any]] = {column: [] for column in columns}
    for path in files:
        if path.suffix not in (".parquet", ".jsonl", ".csv"):
            raise ValueError(f"{path}: expected a .parquet, .jsonl or .csv file")
        if path.suffix == ".parquet":
            table = _parquet(path, columns)
        else:
            rows = _rows(path)
            if missing := [column for column in columns if any(column not in row for row in rows)]:
                raise ValueError(f"{path} has rows without the column {', '.join(missing)}")
            table = {column: [row[column] for row in rows] for column in columns}
        for column in columns:
            found[column] += table[column]

    return found
