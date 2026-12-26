"""The PLAID example without the index itself: rankings are read as documents and compared with exact scoring."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from astilbe import cli
from astilbe.scoring import maxsim, metrics, stores
from astilbe.scoring.sets import read_set, write_set

ROOT = Path(__file__).parent.parent
DIM = 16


def evaluate(root: Path, out: Path, *rankings: Path, store: str = "store") -> subprocess.CompletedProcess[str]:
    """Runs examples/plaid/evaluate.py on the made set."""
    script = ROOT / "examples" / "plaid" / "evaluate.py"
    options = ["--set", root / "set", "--store", root / store, "--out", out, *rankings]
    environment = os.environ | {"PYTHONPATH": str(ROOT / "src")}
    command = [sys.executable, str(script), *map(str, options)]
    return subprocess.run(command, capture_output=True, text=True, env=environment)


@pytest.fixture(scope="module")
def made(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A set, its store and a store of its merged vectors."""
    root = tmp_path_factory.mktemp("plaid")
    rng = np.random.default_rng(0)

    def unit(vectors: np.ndarray) -> np.ndarray:
        return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)

    documents = [unit(rng.normal(size=(length, DIM))) for length in rng.integers(5, 40, 30).tolist()]
    queries = [unit(documents[i][:3] + 0.5 * rng.normal(size=(3, DIM))) for i in range(10)]
    write_set(
        root / "set",
        [{"id": f"d{i}", "text": f"text {i}"} for i in range(len(documents))],
        {f"q{i}": f"query {i}" for i in range(len(queries))},
        {f"q{i}": {f"d{i}": 1} for i in range(len(queries))},
    )
    for side, texts in (("documents", documents), ("queries", queries)):
        tokens = stores.new_tokens(root / "store", side, [len(text) for text in texts], DIM, "float32")
        tokens.vectors[:] = np.concatenate(texts)
    corpus, texts_by_id, _ = read_set(root / "set")
    stores.save_ids(root / "store", list(corpus), list(texts_by_id), "digest")
    stores.save_settings(root / "store", {"model": {"kind": "multi"}})
    options = ["--store", str(root / "store"), "--pool-factor", "2", "--workers", "1"]
    cli.main(["pool", *options, "--out", str(root / "merged")])
    return root


def ranking(root: Path, out: Path, store: str = "store", shift: int = 0) -> Path:
    """What index.py would write for a search that finds the exact ranking, moved down by ``shift`` documents."""
    documents, queries = (stores.open_tokens(root / store, side) for side in ("documents", "queries"))
    order = metrics.top(maxsim.score_matrix(queries, documents), 30)
    size = {"documents": len(documents), "vectors": len(documents.vectors), "bytes": 1000}
    record = {"nbits": 4, "build_seconds": 1.0, **size, "rankings": {"8": np.roll(order, shift, axis=1).tolist()}}
    out.write_text(json.dumps(record), encoding="utf-8")
    return out


def test_an_exact_ranking_loses_nothing_and_a_shifted_one_does(made: Path, tmp_path: Path) -> None:
    rankings = [ranking(made, tmp_path / "4bit.json"), ranking(made, tmp_path / "2bit.json", shift=1)]
    done = evaluate(made, tmp_path / "result.json", *rankings)

    assert done.returncode == 0, done.stderr
    plaid = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))["plaid"]
    assert plaid["4bit-probe8"]["against_exact"] == 0
    assert plaid["4bit-probe8"]["exact_top10_found"] == 1
    assert plaid["2bit-probe8"]["against_exact"] < 0
    assert plaid["2bit-probe8"]["exact_top10_found"] < 1


def test_a_store_of_merged_vectors_has_its_own_exact_scores(made: Path, tmp_path: Path) -> None:
    done = evaluate(made, tmp_path / "r.json", ranking(made, tmp_path / "4bit.json", "merged"), store="merged")

    assert done.returncode == 0, done.stderr
    entry = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["plaid"]["4bit-probe8"]
    vectors = len(stores.open_tokens(made / "merged", "documents").vectors)
    assert entry["against_exact"] == 0 and entry["size_of_float16"] == pytest.approx(1000 / (vectors * DIM * 2))


def test_an_index_of_other_vectors_is_refused(made: Path, tmp_path: Path) -> None:
    done = evaluate(made, tmp_path / "refused.json", ranking(made, tmp_path / "4bit.json"), store="merged")

    assert done.returncode != 0
    assert "other vectors" in done.stderr
    assert not (tmp_path / "refused.json").exists()
