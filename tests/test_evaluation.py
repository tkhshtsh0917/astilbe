"""Summaries of JMTEB runs, the agreement check, the Stanford ColBERT copy and the command line."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from astilbe import cli
from astilbe.evaluation import stanford, summary
from astilbe.scoring import check


def test_the_test_split_is_used_and_else_the_only_one() -> None:
    assert summary.task_score({"dev": [0.1], "test": [0.2]}) == 0.2
    assert summary.task_score({"dev": [0.3]}) == 0.3
    with pytest.raises(ValueError):
        summary.task_score({"test": [0.1, 0.2]})


def test_a_task_twice_for_one_model_stops(tmp_path: Path) -> None:
    row = {"name": "m", "task": "T", "main_score": {"test": [0.5]}}
    runs = tmp_path / "runs.jsonl"
    runs.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")

    with pytest.raises(ValueError):
        summary.load([runs], set())


def test_a_mean_needs_every_task() -> None:
    assert summary.mean({"a": 0.5, "b": 0.7}, ["a", "b"]) == pytest.approx(0.6)
    assert summary.mean({"a": 0.5}, ["a", "b"]) is None


def test_the_check_reads_the_named_runs(tmp_path: Path) -> None:
    rows = [
        {"name": "/runs/one/multi/final", "task": "A", "main_score": {"test": [0.5]}},
        {"name": "/runs/one/dense/final", "task": "A", "main_score": {"test": [0.4]}},
        {"name": "/runs/two/multi/final", "task": "A", "main_score": {"test": [0.9]}},
    ]
    runs = tmp_path / "runs.jsonl"
    runs.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    found = check.recorded(runs, {"multi": "one/multi/final", "dense": "one/dense/final"})

    assert found == {"multi": {"A": 0.5}, "dense": {"A": 0.4}}


def test_the_stanford_copy_names_the_architecture_and_leaves_the_source(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({"architectures": ["BertModel"], "hidden_size": 8}))
    (source / "artifact.metadata").write_text("{}")
    stanford.stanford_copy(source, tmp_path / "copy")

    copied = json.loads((tmp_path / "copy" / "config.json").read_text())
    assert copied == {"architectures": ["HF_ColBERT"], "hidden_size": 8}
    assert (tmp_path / "copy" / "artifact.metadata").exists()
    assert json.loads((source / "config.json").read_text())["architectures"] == ["BertModel"]
    with pytest.raises(FileExistsError):
        stanford.stanford_copy(source, tmp_path / "copy")


def test_the_command_lists_and_refuses(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as listed:
        cli.main(["--help"])
    assert listed.value.code == 0 and "selection-score" in capsys.readouterr().out

    with pytest.raises(SystemExit) as unknown:
        cli.main(["no-such-step"])
    assert unknown.value.code == 2


def test_every_subcommand_names_an_existing_function() -> None:
    import importlib

    optional = {"astilbe.evaluation.jmteb", "astilbe.evaluation.loading", "astilbe.evaluation.vectors"}
    for module, function, _ in cli.COMMANDS.values():
        if module in optional:
            pytest.importorskip("mteb")
        assert callable(getattr(importlib.import_module(module), function))


def test_choose_checkpoint_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    paths = []
    for step, value in (("100", 0.70), ("200", 0.698), ("300", 0.69)):
        path = tmp_path / f"{step}.json"
        path.write_text(json.dumps({"S": value}))
        paths.append(f"{step}={path}")
    cli.main(["choose-checkpoint", str(tmp_path / "chosen.json"), *paths])

    assert capsys.readouterr().out.strip() == "200"
    assert np.isclose(json.loads((tmp_path / "chosen.json").read_text())["S"]["300"], 0.69)
