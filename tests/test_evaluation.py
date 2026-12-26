"""Evaluation on sets of one's own and with MTEB: values, records, summaries and the Stanford ColBERT copy."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from astilbe import cli
from astilbe.evaluation import evaluate, presets, stanford, summary
from astilbe.scoring import metrics
from astilbe.scoring.sets import read_set


@pytest.mark.parametrize("kind", ["multi", "dense"])
def test_evaluate_gives_each_set_its_queries_and_the_mean(tiny: dict[str, Path], tmp_path: Path, kind: str) -> None:
    folders = [tiny["sets"] / name for name in ("dev-a", "dev-b")]
    out = tmp_path / "new" / "result.json"
    cli.main(["evaluate", "--kind", kind, "--model", str(tiny[kind]), "--sets", *map(str, folders), "--out", str(out)])
    result = json.loads(out.read_text())

    assert list(result["sets"]) == ["dev-a", "dev-b"]
    for folder in folders:
        entry = result["sets"][folder.name]
        assert list(entry["per_query"]) == list(read_set(folder)[1])
        assert entry["ndcg@10"] == pytest.approx(np.mean(list(entry["per_query"].values())))
    assert result["mean"] == pytest.approx(np.mean([entry["ndcg@10"] for entry in result["sets"].values()]))


def test_evaluate_reads_a_score_matrix_of_one_set(tiny: dict[str, Path], tmp_path: Path) -> None:
    folder = tiny["sets"] / "dev-a"
    corpus, queries, qrels = read_set(folder)
    scores = np.random.default_rng(0).random((len(queries), len(corpus))).astype(np.float32)
    np.save(tmp_path / "scores.npy", scores)
    options = ["--scores", str(tmp_path / "scores.npy"), "--out", str(tmp_path / "r.json")]
    evaluate.main([*options, "--sets", str(folder)])

    expected = metrics.ndcg_per_query(scores, list(queries), list(corpus), qrels)
    assert json.loads((tmp_path / "r.json").read_text())["mean"] == pytest.approx(float(expected.mean()))
    with pytest.raises(SystemExit):  # it exists now
        evaluate.main([*options, "--sets", str(folder)])
    with pytest.raises(SystemExit):  # one matrix, two sets
        evaluate.main(
            [*options[:2], "--out", str(tmp_path / "s.json"), "--sets", str(folder), str(tiny["sets"] / "dev-b")]
        )


def test_the_test_split_is_used_and_else_the_only_one() -> None:
    assert summary.task_score({"dev": {"default": 0.1}, "test": {"default": 0.2}}) == 0.2
    assert summary.task_score({"dev": {"default": 0.3}}) == 0.3
    with pytest.raises(ValueError, match="several subsets: ja, en"):
        summary.task_score({"test": {"ja": 0.1, "en": 0.2}})
    with pytest.raises(ValueError, match="which split"):
        summary.task_score({"dev": {"default": 0.1}, "train": {"default": 0.2}})


def runs_file(path: Path, rows: list[tuple[str, int, str, float]]) -> Path:
    """A runs.jsonl of ``(model, length, task, score)``."""
    lines = [
        {"model": m, "document_length": n, "task": t, "main_score": {"test": {"default": s}}} for m, n, t, s in rows
    ]
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    return path


def test_a_task_twice_for_one_model_stops_unless_at_another_length(tmp_path: Path) -> None:
    twice = runs_file(tmp_path / "a.jsonl", [("m", 512, "T", 0.5), ("m", 512, "T", 0.5)])
    lengths = runs_file(tmp_path / "b.jsonl", [("m", 512, "T", 0.5), ("m", 8192, "T", 0.6)])

    with pytest.raises(ValueError, match="twice"):
        summary.load([twice], set())
    assert summary.load([lengths], set()) == {"m (512)": {"T": 0.5}, "m (8192)": {"T": 0.6}}


def test_the_summary_has_a_mean_where_every_task_is_there(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rows = [("m", 512, "B", 0.7), ("m", 512, "A", 0.5), ("n", 512, "A", 0.1)]
    cli.main(
        ["mteb-summary", str(runs_file(tmp_path / "runs.jsonl", rows)), "--group", "first=A", "--group", "both=A,B"]
    )
    printed = capsys.readouterr().out.splitlines()

    assert printed[0] == "| task | m | n |"
    assert printed[2:4] == ["| B | 0.7000 | - |", "| A | 0.5000 | 0.1000 |"]
    assert printed[4:] == ["| all | 0.6000 | - |", "| first | 0.5000 | 0.1000 |", "| both | 0.6000 | - |"]


def test_a_benchmark_brings_its_order_and_its_groups(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    long = presets.PRESETS["jmteb-lite"].groups["long 5"]
    rows = [("m", 8192, task, 0.5 + 0.1 * i) for i, task in reversed(list(enumerate(long)))]
    cli.main(["mteb-summary", str(runs_file(tmp_path / "runs.jsonl", rows)), "--benchmark", "jmteb-lite"])
    printed = capsys.readouterr().out.splitlines()

    assert [line.split(" | ")[0][2:] for line in printed[2:7]] == list(long)
    assert "| long 5 | 0.7000 |" in printed and "| all 16 | - |" in printed


def test_every_group_of_a_preset_names_its_tasks() -> None:
    for preset in presets.PRESETS.values():
        assert len(set(preset.tasks)) == len(preset.tasks)
        assert all(set(members) <= set(preset.tasks) for members in preset.groups.values())


def test_mteb_runs_are_recorded_and_resumed(
    tiny: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("mteb")
    from astilbe.evaluation import benchmark

    asked: list[tuple[str, object]] = []

    def run_task(model: object, name: str, languages: object, batch_size: int) -> dict[str, dict[str, float]]:
        asked.append((name, languages))
        return {"test": {"default": 0.5}}

    monkeypatch.setattr(benchmark, "run_task", run_task)
    common = ["--model", str(tiny["multi"]), "--document-length", "64", "--results", str(tmp_path / "runs")]
    benchmark.main([*common, "--tasks", "A", "B"])
    benchmark.main([*common, "--tasks", "B", "C"])
    benchmark.main([*common, "--tasks", "C", "--languages", "jpn"])
    benchmark.main([*common, "--tasks", "A", "--cut-only"])
    benchmark.main([*common[:2], "--document-length", "32", *common[4:], "--tasks", "A"])

    assert asked == [("A", None), ("B", None), ("C", None), ("C", ["jpn"]), ("A", None), ("A", None)]
    rows = [json.loads(line) for line in (tmp_path / "runs" / "runs.jsonl").read_text().splitlines()]
    assert [(row["task"], row["document_length"], row["settings"]["document_length"]) for row in rows] == [
        ("A", 64, 64), ("B", 64, 64), ("C", 64, 64), ("C", 64, 64), ("A", 64, 64), ("A", 32, 32),
    ]  # fmt: skip
    assert "B: done before" in capsys.readouterr().out


def test_vectors_counts_the_documents_of_a_set(tiny: dict[str, Path], tmp_path: Path) -> None:
    folder = tiny["sets"] / "dev-a"
    options = ["--model", str(tiny["multi"]), "--document-length", "24", "--sets", str(folder), "--check", "8"]
    cli.main(["vectors", *options, "--out", str(tmp_path / "v.json")])
    result = json.loads((tmp_path / "v.json").read_text())
    entry = result["corpora"][str(folder)]

    assert result["dimension"] == 128 and entry["docs"] == 40 and entry["max"] == 24
    assert entry["check"]["docs"] == 8 and entry["check"]["tokens"] == entry["check"]["vectors"]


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
