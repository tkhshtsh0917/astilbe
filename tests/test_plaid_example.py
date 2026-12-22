"""The PLAID example without the index itself: pooling equals the package's, and rankings are read as documents."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from astilbe.scoring import maxsim, metrics, stores
from astilbe.scoring.reduce import ward
from astilbe.scoring.sets import read_set, write_set

ROOT = Path(__file__).parent.parent
DIM = 16


def example(script: str, *arguments: object) -> subprocess.CompletedProcess[str]:
    """Runs one script of examples/plaid."""
    command = [sys.executable, str(ROOT / "examples" / "plaid" / script), *map(str, arguments)]
    environment = os.environ | {"PYTHONPATH": str(ROOT / "src")}
    return subprocess.run(command, capture_output=True, text=True, env=environment)


@pytest.fixture(scope="module")
def measured(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[np.ndarray]]:
    """A set, its store and its pooled vectors; some documents end around a window's border."""
    root = tmp_path_factory.mktemp("plaid")
    rng = np.random.default_rng(0)

    def unit(vectors: np.ndarray) -> np.ndarray:
        return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)

    lengths = [1, 2, 3, 511, 512, 513, 1025, *rng.integers(5, 40, 23).tolist()]
    documents = [unit(rng.normal(size=(length, DIM))) for length in lengths]
    queries = [unit(documents[i][:3] + 0.5 * rng.normal(size=documents[i][:3].shape)) for i in range(3, 13)]
    write_set(
        root / "set",
        [{"id": f"d{i}", "text": f"text {i}"} for i in range(len(documents))],
        {f"q{i}": f"query {i}" for i in range(len(queries))},
        {f"q{i}": {f"d{i + 3}": 1} for i in range(len(queries))},
    )
    for side, texts in (("documents", documents), ("queries", queries)):
        tokens = stores.new_tokens(root / "store", side, [len(text) for text in texts], DIM, "float32")
        tokens.vectors[:] = np.concatenate(texts)
    corpus, texts_by_id, _ = read_set(root / "set")
    stores.save_ids(root / "store", list(corpus), list(texts_by_id), "digest")

    done = example("pool.py", "--store", root / "store", "--out", root / "pooled")
    assert done.returncode == 0, done.stderr
    return root, documents


@pytest.mark.parametrize("factor", [2, 3])
def test_pooling_equals_the_package(measured: tuple[Path, list[np.ndarray]], factor: int) -> None:
    root, documents = measured
    vectors = np.load(root / "pooled" / f"ward{factor}.vectors.npy")
    offsets = np.load(root / "pooled" / f"ward{factor}.offsets.npy")

    assert len(offsets) == len(documents) + 1
    for i, document in enumerate(documents):
        np.testing.assert_array_equal(vectors[offsets[i] : offsets[i + 1]], ward(document, factor))


def ranking(root: Path, arm: str, shift: int = 0) -> dict[str, object]:
    """What index.py would write for a search that finds the exact ranking, moved down by ``shift`` documents."""
    prefix = root / "store" / "documents" if arm == "none" else root / "pooled" / arm
    vectors, offsets = np.load(f"{prefix}.vectors.npy"), np.load(f"{prefix}.offsets.npy")
    tokens = stores.Tokens(vectors, offsets, np.zeros(0, np.int32), np.zeros((0, 2), np.int32))
    order = metrics.top(maxsim.score_matrix(stores.open_tokens(root / "store", "queries"), tokens), 30)
    record = {"nbits": 4, "documents": len(offsets) - 1, "vectors": len(vectors), "bytes": 1000, "build_seconds": 1.0}
    return record | {"rankings": {"8": np.roll(order, shift, axis=1).tolist()}}


def test_an_exact_ranking_loses_nothing_and_a_shifted_one_does(measured: tuple[Path, list[np.ndarray]]) -> None:
    root, _ = measured
    rankings = root / "rankings"
    rankings.mkdir()
    for name, arm, shift in (("none-4bit", "none", 0), ("none-2bit", "none", 1), ("ward2-4bit", "ward2", 0)):
        (rankings / f"{name}.json").write_text(json.dumps(ranking(root, arm, shift)), encoding="utf-8")
    common = ("--set", root / "set", "--store", root / "store", "--pooled", root / "pooled")

    done = example("evaluate.py", *common, "--rankings", rankings, "--out", root / "result.json")

    assert done.returncode == 0, done.stderr
    plaid = json.loads((root / "result.json").read_text(encoding="utf-8"))["plaid"]
    assert plaid["none-4bit-probe8"]["against_exact"] == 0
    assert plaid["none-4bit-probe8"]["exact_top10_found"] == 1
    assert plaid["ward2-4bit-probe8"]["against_exact"] == 0
    assert plaid["none-2bit-probe8"]["against_exact"] < 0
    assert plaid["none-2bit-probe8"]["exact_top10_found"] < 1


def test_an_index_of_other_vectors_is_refused(measured: tuple[Path, list[np.ndarray]]) -> None:
    root, _ = measured
    rankings = root / "other"
    rankings.mkdir()
    (rankings / "ward2-4bit.json").write_text(json.dumps(ranking(root, "none")), encoding="utf-8")
    common = ("--set", root / "set", "--store", root / "store", "--pooled", root / "pooled")

    done = example("evaluate.py", *common, "--rankings", rankings, "--out", root / "refused.json")

    assert done.returncode != 0
    assert "other vectors" in done.stderr
    assert not (root / "refused.json").exists()


def test_a_folder_without_rankings_is_refused(measured: tuple[Path, list[np.ndarray]]) -> None:
    root, _ = measured
    common = ("--set", root / "set", "--store", root / "store", "--pooled", root / "pooled")

    done = example("evaluate.py", *common, "--rankings", root / "nowhere", "--out", root / "empty.json")

    assert done.returncode != 0 and "no rankings" in done.stderr
    assert not (root / "empty.json").exists()


def test_a_missing_store_leaves_no_folder_behind(tmp_path: Path) -> None:
    done = example("pool.py", "--store", tmp_path / "nowhere", "--out", tmp_path / "pooled")

    assert done.returncode != 0
    assert not (tmp_path / "pooled").exists()
