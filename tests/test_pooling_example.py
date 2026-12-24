"""The pooling example gives the class's own vectors, and leaves out the vector it is told to."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from sentence_transformers.multi_vector_encoder.modules import HierarchicalTokenPooling

from astilbe.scoring import maxsim, metrics, stores
from astilbe.scoring.sets import read_set, write_set

ROOT = Path(__file__).parent.parent
DIM = 16


def example(*arguments: object) -> subprocess.CompletedProcess[str]:
    """Runs examples/pooling/score.py with two workers."""
    command = [sys.executable, str(ROOT / "examples" / "pooling" / "score.py"), *map(str, arguments), "--workers", "2"]
    environment = os.environ | {"PYTHONPATH": str(ROOT / "src")}
    return subprocess.run(command, capture_output=True, text=True, env=environment)


@pytest.fixture(scope="module")
def made(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[np.ndarray]]:
    """A set and its store; some documents have no more vectors than are protected."""
    root = tmp_path_factory.mktemp("pooling")
    rng = np.random.default_rng(0)

    def unit(vectors: np.ndarray) -> np.ndarray:
        return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)

    documents = [unit(rng.normal(size=(length, DIM))) for length in [4, 5, 6, *rng.integers(8, 60, 27).tolist()]]
    queries = [unit(documents[i][:4] + 0.9 * rng.normal(size=(4, DIM))) for i in range(3, 23)]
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

    return root, documents


def value(root: Path, documents: list[np.ndarray]) -> float:
    """nDCG@10 of the store's queries over the given documents."""
    corpus, texts, qrels = read_set(root / "set")
    offsets = np.concatenate([[0], np.cumsum([len(document) for document in documents])])
    tokens = stores.Tokens(np.concatenate(documents), offsets, np.zeros(0, np.int32), np.zeros((0, 2), np.int32))
    scores = maxsim.score_matrix(stores.open_tokens(root / "store", "queries"), tokens)
    return float(metrics.ndcg_per_query(scores, list(texts), list(corpus), qrels).mean())


def test_every_arm_is_the_class_itself(made: tuple[Path, list[np.ndarray]]) -> None:
    root, documents = made
    common = ("--set", root / "set", "--store", root / "store")

    done = example(
        *common, "--factors", "2,3", "--protected", "1,4", "--leave-out", 3, "--out", root / "out" / "r.json"
    )

    assert done.returncode == 0, done.stderr
    result = json.loads((root / "out" / "r.json").read_text(encoding="utf-8"))
    assert result["none"]["ndcg@10"] == pytest.approx(value(root, documents))
    without = [np.delete(document, 3, axis=0) for document in documents]
    assert result["without-vector3"]["ndcg@10"] == pytest.approx(value(root, without))
    for factor in (2, 3):
        for protected in (1, 4):
            pooling = HierarchicalTokenPooling(factor, num_protected_tokens=protected)
            merged = [found.numpy() for found in pooling.pool([torch.from_numpy(each) for each in documents])]
            arm = result[f"factor{factor}-protected{protected}"]
            assert arm["ndcg@10"] == pytest.approx(value(root, merged))
            assert arm["vectors_per_document"] == pytest.approx(np.mean([len(each) for each in merged]))
    assert [path.name for path in (root / "out").iterdir()] == ["r.json"]


def test_a_store_of_another_set_is_refused(made: tuple[Path, list[np.ndarray]], tmp_path: Path) -> None:
    root, _ = made
    write_set(tmp_path / "set", [{"id": "x", "text": "text"}], {"q": "query"}, {"q": {"x": 1}})

    done = example("--set", tmp_path / "set", "--store", root / "store", "--out", tmp_path / "r.json")

    assert done.returncode != 0 and "does not hold" in done.stderr
    assert not (tmp_path / "r.json").exists()
