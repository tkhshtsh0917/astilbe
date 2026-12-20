"""Commands end to end on tiny inputs: new output folders, refused overwrites and the options of each step."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from astilbe import cli
from astilbe.evaluation import selection
from astilbe.scoring import check, encode, fuse, parts, score, sets, stores
from astilbe.training import choose


def encoded(tiny: dict[str, Path], out: Path, set_dir: Path, *extra: str) -> Path:
    """The multi-vector store of one set at 64 tokens."""
    arguments = ["--kind", "multi", "--model", str(tiny["multi"]), "--set", str(set_dir), "--length", "64"]
    encode.main([*arguments, "--query-length", "64", *extra, "--out", str(out)])
    return out


def test_outputs_go_into_new_folders(tiny: dict[str, Path], tmp_path: Path) -> None:
    selection.main(
        [
            "--kind",
            "dense",
            "--model",
            str(tiny["dense"]),
            "--sets",
            str(tiny["sets"]),
            "--out",
            str(tmp_path / "a/b/s.json"),
        ]
    )
    store = encoded(tiny, tmp_path / "store", tiny["sets"] / "dev-ft7")
    score.main(["--store", str(store), "--out", str(tmp_path / "c/d/multi.npy")])
    choose.main_checkpoint([str(tmp_path / "e/chosen.json"), f"1={tmp_path / 'a/b/s.json'}"])

    assert (tmp_path / "a/b/s.json").exists() and (tmp_path / "c/d/multi.npy").exists()
    assert json.loads((tmp_path / "e/chosen.json").read_text())["chosen"] == "1"


def test_choices_do_not_overwrite(tmp_path: Path) -> None:
    out = tmp_path / "out.json"
    out.write_text("kept")
    (tmp_path / "s.json").write_text(json.dumps({"S": 0.5}))

    with pytest.raises(SystemExit):
        choose.main_checkpoint([str(out), f"1={tmp_path / 's.json'}"])
    with pytest.raises(SystemExit):
        choose.main_loss([str(tmp_path), str(out)])
    assert out.read_text() == "kept"


def test_documents_from_and_token_budget_give_the_same_vectors(tiny: dict[str, Path], tmp_path: Path) -> None:
    set_dir = tiny["sets"] / "dev-ft7"
    first = encoded(tiny, tmp_path / "first", set_dir)
    linked = encoded(tiny, tmp_path / "linked", set_dir, "--documents-from", str(first))
    budget = encoded(tiny, tmp_path / "budget", set_dir, "--token-budget", "200")

    for other in (linked, budget):
        for side in ("documents", "queries"):
            expected = np.asarray(stores.open_tokens(first, side).vectors)
            assert np.allclose(np.asarray(stores.open_tokens(other, side).vectors), expected, atol=1e-2)
    assert (linked / "documents.vectors.npy").is_symlink() or any(p.is_symlink() for p in linked.iterdir())


def test_idf_from_another_store_changes_the_weights_only(tiny: dict[str, Path], tmp_path: Path) -> None:
    jagov = encoded(tiny, tmp_path / "jagov", tiny["sets"] / "dev-jagov")
    ft7 = encoded(tiny, tmp_path / "ft7", tiny["sets"] / "dev-ft7")
    own = score.scores_of(jagov, "idf", None)
    borrowed = score.scores_of(jagov, "idf", ft7)

    assert own.shape == borrowed.shape
    assert not np.allclose(own, borrowed)


def test_parts_writes_the_part_and_its_scores(tiny: dict[str, Path], tmp_path: Path) -> None:
    merged = tmp_path / "merged"
    sets.main(["merge", "--out", str(merged), f"a={tiny['sets'] / 'dev-ft7'}", f"b={tiny['sets'] / 'dev-jagov'}"])
    (tmp_path / "scores").mkdir()
    corpus, queries, _ = sets.read_set(merged)
    np.save(
        tmp_path / "scores" / "multi.npy",
        np.arange(len(queries) * len(corpus), dtype=np.float32).reshape(len(queries), -1),
    )
    parts.main(
        [
            "--set",
            str(merged),
            "--part",
            "b",
            "--scores",
            str(tmp_path / "scores"),
            "--out-set",
            str(tmp_path / "b"),
            "--out-scores",
            str(tmp_path / "b-scores"),
        ]
    )
    part_corpus, part_queries, _ = sets.read_set(tmp_path / "b")

    assert np.load(tmp_path / "b-scores" / "multi.npy").shape == (len(part_queries), len(part_corpus))
    assert all(key.startswith("b/") for key in part_corpus)


def test_training_documents_are_distinct_and_seeded(tiny: dict[str, Path], tmp_path: Path) -> None:
    sets.main(
        ["documents", "--parquet", str(tiny["rows"]), "--count", "20", "--seed", "42", "--out", str(tmp_path / "a")]
    )
    again = sets.training_documents(tiny["rows"], 20, 42)
    corpus, queries, _ = sets.read_set(tmp_path / "a")

    assert list(corpus.values()) == [row["text"] for row in again]
    assert len(set(corpus.values())) == 20 and not queries


def test_fuse_apply_scores_each_set_with_the_chosen_weights(tmp_path: Path) -> None:
    set_dir, scores_dir = tmp_path / "set", tmp_path / "scores"
    sets.write_set(set_dir, [{"id": "d0", "text": "a"}, {"id": "d1", "text": "b"}], {"q": "x"}, {"q": {"d0": 1}})
    scores_dir.mkdir()
    for name, values in (("multi", [0.4, 1.0]), ("dense", [1.0, 0.0]), ("sparse", [0.0, 0.0])):
        np.save(scores_dir / f"{name}.npy", np.array([values], dtype=np.float32))
    selected = {"multi": {"lambda": 0, "mu": 0}, "mv+d": {"lambda": 0.75, "mu": 0}, "multi-idf": {"lambda": 0, "mu": 0}}
    (tmp_path / "selected.json").write_text(json.dumps(selected))

    with pytest.raises(SystemExit):  # multi-idf was selected but the set has no matrix for it
        fuse.main(
            [
                "apply",
                "--selected",
                str(tmp_path / "selected.json"),
                "--out",
                str(tmp_path / "r1.json"),
                f"t={set_dir}:{scores_dir}",
            ]
        )
    del selected["multi-idf"]
    (tmp_path / "selected2.json").write_text(json.dumps(selected))
    fuse.main(
        [
            "apply",
            "--selected",
            str(tmp_path / "selected2.json"),
            "--out",
            str(tmp_path / "r.json"),
            f"t={set_dir}:{scores_dir}",
        ]
    )
    result = json.loads((tmp_path / "r.json").read_text())

    assert result["mv+d"]["sets"]["t"] == 1.0 and result["multi"]["sets"]["t"] < 1.0


@pytest.mark.parametrize(("length", "recorded", "code"), [("512", 1.0009, 0), ("512", 1.0011, 1), ("long", 1.0019, 0)])
def test_scoring_check_tolerance(tmp_path: Path, length: str, recorded: float, code: int) -> None:
    set_dir, scores_dir = tmp_path / "set", tmp_path / "scores"
    sets.write_set(set_dir, [{"id": "d0", "text": "a"}, {"id": "d1", "text": "b"}], {"q": "x"}, {"q": {"d0": 1}})
    scores_dir.mkdir()
    for name in ("multi", "dense"):
        np.save(scores_dir / f"{name}.npy", np.array([[1.0, 0.0]], dtype=np.float32))  # nDCG@10 = 1
    rows = [{"name": f"/r/{kind}", "task": "T", "main_score": {"test": [recorded]}} for kind in ("multi", "dense")]
    (tmp_path / "runs.jsonl").write_text("\n".join(json.dumps(row) for row in rows))

    with pytest.raises(SystemExit) as finished:
        check.main(
            [
                "--runs",
                str(tmp_path / "runs.jsonl"),
                "--multi",
                "multi",
                "--dense",
                "dense",
                "--length",
                length,
                "--out",
                str(tmp_path / "c.json"),
                f"T={set_dir}:{scores_dir}",
            ]
        )
    assert finished.value.code == code


def test_jmteb_long_prints_the_mean(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from astilbe.evaluation.summary_long import LONG

    rows = [{"name": "m", "task": task, "main_score": {"test": [0.5 + 0.1 * i]}} for i, task in enumerate(LONG)]
    (tmp_path / "runs.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    cli.main(["jmteb-long", str(tmp_path / "runs.jsonl")])

    assert "| long 5 | 0.7000 |" in capsys.readouterr().out
