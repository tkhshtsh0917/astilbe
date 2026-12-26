"""Commands end to end on tiny inputs: new output folders, refused overwrites and the options of each step."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from astilbe.scoring import encode, fuse, parts, score, sets, stores


def encoded(tiny: dict[str, Path], out: Path, set_dir: Path, *extra: str) -> Path:
    """The multi-vector store of one set at 64 tokens."""
    arguments = ["--kind", "multi", "--model", str(tiny["multi"]), "--set", str(set_dir), "--document-length", "64"]
    encode.main([*arguments, "--query-length", "64", *extra, "--out", str(out)])
    return out


def test_outputs_go_into_new_folders_and_are_not_overwritten(tiny: dict[str, Path], tmp_path: Path) -> None:
    store = encoded(tiny, tmp_path / "store", tiny["sets"] / "dev-a")
    options = ["--store", str(store), "--out", str(tmp_path / "c/d/multi.npy")]
    score.main(options)

    assert (tmp_path / "c/d/multi.npy").exists()
    with pytest.raises(SystemExit):
        score.main(options)
    with pytest.raises(SystemExit):
        encoded(tiny, store, tiny["sets"] / "dev-a")


def test_documents_from_and_token_budget_give_the_same_vectors(tiny: dict[str, Path], tmp_path: Path) -> None:
    set_dir = tiny["sets"] / "dev-a"
    first = encoded(tiny, tmp_path / "first", set_dir)
    linked = encoded(tiny, tmp_path / "linked", set_dir, "--documents-from", str(first))
    budget = encoded(tiny, tmp_path / "budget", set_dir, "--token-budget", "200")

    for other in (linked, budget):
        for side in ("documents", "queries"):
            expected = np.asarray(stores.open_tokens(first, side).vectors)
            assert np.allclose(np.asarray(stores.open_tokens(other, side).vectors), expected, atol=1e-2)
    assert (linked / "documents.vectors.npy").is_symlink() and not (linked / "queries.vectors.npy").is_symlink()


def test_documents_of_another_set_are_not_reused(tiny: dict[str, Path], tmp_path: Path) -> None:
    first = encoded(tiny, tmp_path / "first", tiny["sets"] / "dev-a")
    with pytest.raises(ValueError, match="does not hold the same documents"):
        encoded(tiny, tmp_path / "other", tiny["sets"] / "dev-b", "--documents-from", str(first))


def test_idf_from_another_store_changes_the_weights_only(tiny: dict[str, Path], tmp_path: Path) -> None:
    one = encoded(tiny, tmp_path / "one", tiny["sets"] / "dev-a")
    other = encoded(tiny, tmp_path / "other", tiny["sets"] / "dev-b")
    own = score.scores_of(one, "idf", None)
    borrowed = score.scores_of(one, "idf", other)

    assert own.shape == borrowed.shape
    assert not np.allclose(own, borrowed)


def test_parts_writes_the_part_and_its_scores(tiny: dict[str, Path], tmp_path: Path) -> None:
    merged = tmp_path / "merged"
    sets.main(["merge", "--out", str(merged), f"a={tiny['sets'] / 'dev-a'}", f"b={tiny['sets'] / 'dev-b'}"])
    corpus, queries, _ = sets.read_set(merged)
    (tmp_path / "scores").mkdir()
    values = np.arange(len(queries) * len(corpus), dtype=np.float32).reshape(len(queries), -1)
    np.save(tmp_path / "scores" / "multi.npy", values)
    outputs = ["--out-set", str(tmp_path / "b"), "--out-scores", str(tmp_path / "b-scores")]
    parts.main(["--set", str(merged), "--part", "b", "--scores", str(tmp_path / "scores"), *outputs])
    part_corpus, part_queries, _ = sets.read_set(tmp_path / "b")

    assert np.load(tmp_path / "b-scores" / "multi.npy").shape == (len(part_queries), len(part_corpus))
    assert all(key.startswith("b/") for key in part_corpus)


def test_training_documents_are_distinct_and_seeded(tiny: dict[str, Path], tmp_path: Path) -> None:
    columns = ["positive", "negatives"]
    options = ["--data-files", str(tiny["rows"]), "--columns", *columns, "--count", "20", "--seed", "42"]
    sets.main(["documents", *options, "--out", str(tmp_path / "a")])
    again = sets.training_documents([tiny["rows"]], columns, 20, 42)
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

    def apply(name: str) -> dict:
        (tmp_path / f"{name}.json").write_text(json.dumps({"arms": selected}))
        out = tmp_path / f"{name}-result.json"
        fuse.main(
            ["apply", "--selected", str(tmp_path / f"{name}.json"), "--out", str(out), f"t={set_dir}:{scores_dir}"]
        )
        return json.loads(out.read_text())["arms"]

    with pytest.raises(SystemExit):  # multi-idf was selected but the set has no matrix for it
        apply("first")
    del selected["multi-idf"]
    result = apply("second")

    assert result["mv+d"]["sets"]["t"] == 1.0 and result["multi"]["sets"]["t"] < 1.0
