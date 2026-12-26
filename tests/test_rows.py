"""Training rows from files of several formats and shapes."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from astilbe.data import read_columns
from astilbe.training.rows import Columns, training_rows

SCORES = Columns(positive_score="positive_score", negative_scores=["negative_scores"])


def test_rows_are_shuffled_by_the_seed_and_carry_the_teacher_scores(tiny: dict[str, Path]) -> None:
    first, again, other = (training_rows([tiny["rows"]], SCORES, rows=8, seed=seed) for seed in (42, 42, 43))

    assert first["query"] == again["query"] and first["query"] != other["query"]
    assert first.column_names == ["query", "positive", *(f"negative_{i}" for i in range(1, 5)), "label"]
    assert all(len(label) == 5 and label[0] == 2.0 for label in first["label"])


def test_without_scores_there_is_no_label(tiny: dict[str, Path]) -> None:
    assert "label" not in training_rows([tiny["rows"]], Columns()).column_names


def test_fewer_negatives_keep_the_first_ones_and_their_scores(tiny: dict[str, Path]) -> None:
    full, two = (training_rows([tiny["rows"]], SCORES, negatives=count, seed=1) for count in (None, 2))

    assert two.column_names == ["query", "positive", "negative_1", "negative_2", "label"]
    assert two["negative_2"] == full["negative_2"]
    assert two["label"] == [label[:3] for label in full["label"]]


def test_negatives_can_be_columns_of_their_own_in_other_files(tmp_path: Path) -> None:
    rows = [{"q": f"q{i}", "d": f"d{i}", "n1": f"a{i}", "n2": f"b{i}", "s": 1, "s1": -1, "s2": 0.5} for i in range(3)]
    (tmp_path / "rows.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    with (tmp_path / "rows.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    columns = Columns("q", "d", ["n1", "n2"], "s", ["s1", "s2"])
    from_json, from_csv = (training_rows([tmp_path / f"rows.{end}"], columns) for end in ("jsonl", "csv"))

    assert from_json[:] == from_csv[:]
    assert from_json[0]["negative_1"][1:] == from_json[0]["query"][1:] == from_json[0]["negative_2"][1:]
    assert from_json[0]["label"] == [1.0, -1.0, 0.5]


def test_rows_without_negatives_train_on_the_batch_alone(tiny: dict[str, Path]) -> None:
    assert training_rows([tiny["rows"]], Columns(negatives=[])).column_names == ["query", "positive"]


def test_what_cannot_be_used_is_named(tiny: dict[str, Path], tmp_path: Path) -> None:
    rows = [
        {"query": "q", "positive": "p", "negatives": ["a", "b"]},
        {"query": "r", "positive": "p", "negatives": ["a"]},
    ]
    (tmp_path / "rows.jsonl").write_text("\n".join(json.dumps(row) for row in rows))

    with pytest.raises(ValueError, match="row 1 has 1 negatives, 2 asked for"):
        training_rows([tmp_path / "rows.jsonl"], Columns())
    with pytest.raises(ValueError, match="33 rows asked for, the files have 32"):
        training_rows([tiny["rows"]], Columns(), rows=33)
    with pytest.raises(ValueError, match="without the column query2"):
        read_columns([tmp_path / "rows.jsonl"], ["query2"])
    with pytest.raises(ValueError, match="expected a .parquet, .jsonl or .csv file"):
        read_columns([tmp_path / "rows.txt"], ["query"])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"positive_score": float("nan")}, "row 1 has a score of the teacher that is not finite"),
        ({"negative_scores": [float("inf"), 0.0]}, "row 1 has a score of the teacher that is not finite"),
        ({"negative_scores": [0.0, None]}, "row 1 lacks a score"),
        ({"negative_scores": [9.0, 0.0, 0.0]}, "row 1 has 2 negatives and 3 scores"),
        ({"positive": None}, "row 1 has no text as its positive"),
        ({"negatives": ["a", None]}, "row 1 has no text as its negative_2"),
    ],
)
def test_a_row_that_would_spoil_the_training_is_named(tmp_path: Path, change: dict[str, Any], message: str) -> None:
    row = {
        "query": "q", "positive": "p", "negatives": ["a", "b"], "positive_score": 1.0, "negative_scores": [0.0, 0.0],
    }  # fmt: skip
    (tmp_path / "rows.jsonl").write_text("\n".join(json.dumps(found) for found in (row, row | change)))
    with pytest.raises(ValueError, match=message):
        training_rows([tmp_path / "rows.jsonl"], SCORES)
