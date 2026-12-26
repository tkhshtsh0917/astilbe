"""The two-stage example without a search engine: ranking, first stages, the rule, and what the engines are sent."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp

from astilbe.scoring import fuse, maxsim, metrics, stores
from astilbe.scoring.sets import read_set, write_set

ROOT = Path(__file__).parent.parent
EXAMPLE = ROOT / "examples" / "two_stage"
DIM, DOCUMENTS, QUERIES = 16, 40, 8


def example(script: str, *arguments: object) -> subprocess.CompletedProcess[str]:
    """Runs one script of examples/two_stage."""
    command = [sys.executable, str(EXAMPLE / script), *map(str, arguments)]
    environment = os.environ | {"PYTHONPATH": str(ROOT / "src")}
    return subprocess.run(command, capture_output=True, text=True, env=environment)


@pytest.fixture
def load(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Imports a module of the example; the clients of the engines are replaced by empty modules."""
    monkeypatch.syspath_prepend(str(EXAMPLE))
    for name, attributes in {"opensearchpy": ("OpenSearch",), "elasticsearch": ("Elasticsearch",)}.items():
        client = ModuleType(name)
        for attribute in (*attributes, "helpers"):
            setattr(client, attribute, None)
        monkeypatch.setitem(sys.modules, name, client)

    return importlib.import_module


@pytest.fixture(scope="module")
def made(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A set, a store of each model and a BM25 ranking; the last query has no BM25 candidate."""
    root = tmp_path_factory.mktemp("two-stage")
    rng = np.random.default_rng(0)
    ids = [f"d{i}" for i in range(DOCUMENTS)], [f"q{i}" for i in range(QUERIES)]
    write_set(
        root / "Made-test",
        [{"id": name, "text": f"text {name}"} for name in ids[0]],
        {name: f"query {name}" for name in ids[1]},
        {name: {f"d{i}": 1, f"d{i + 9}": 2} for i, name in enumerate(ids[1])},
    )
    for side, names in zip(("documents", "queries"), ids, strict=True):
        lengths = rng.integers(3, 9, len(names)).tolist()
        vectors = rng.normal(size=(sum(lengths), DIM)) + 0.5
        tokens = stores.new_tokens(root / "multi", side, lengths, DIM, "float32")
        tokens.vectors[:] = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        rows = np.where(rng.random((len(names), 50)) < 0.2, rng.random((len(names), 50)), 0).astype(np.float32)
        stores.save_sparse(root / "sparse", side, sp.csr_matrix(rows))
    corpus, queries, _ = read_set(root / "Made-test")
    for store in ("multi", "sparse"):
        stores.save_ids(root / store, corpus, queries)

    ranking = np.stack([rng.permutation(DOCUMENTS) for _ in range(QUERIES)]).astype(np.int32)
    ranking[:, 25:], ranking[-1] = -1, -1
    np.save(root / "bm25.npy", ranking)
    return root


def test_reranking_adds_the_scaled_scores_of_the_first_stage(load: Any, made: Path) -> None:
    rerank = load("rerank")
    queries, documents = (load("stored").token_arrays(made / "multi", side) for side in ("queries", "documents"))
    found, given = [7, 2, 30, 11], [4.0, 3.0, 1.0, 0.5]
    exact = np.array([(queries[0] @ documents[i].T).max(axis=1).mean() for i in found])

    assert rerank.maxsim(queries[0], [documents[i] for i in found]) == pytest.approx(exact, abs=1e-6)
    assert rerank.rerank(queries[0], found, documents) == [found[i] for i in np.argsort(-exact)]
    fused = exact + 0.1 * np.array(given) / 4.0
    assert rerank.rerank(queries[0], found, documents, given, depth=2) == [found[i] for i in np.argsort(-fused)][:2]
    assert rerank.rerank(queries[0], [], documents) == []


def test_rank_fusion_and_centring_by_hand(load: Any) -> None:
    rerank = load("rerank")

    assert rerank.fused([[1, 2, 3], [3, 5]], 3) == [3, 1, 2]  # 2 and 5 tie, and 2 was met first
    assert rerank.centred(np.array([[3.0, 5.0], [4.0, 1.0]]), np.array([0.0, 1.0])) == pytest.approx(
        np.array([[0.6, 0.8], [1.0, 0.0]])
    )


def test_first_stages_equal_the_scores_of_the_package(made: Path, tmp_path: Path) -> None:
    done = example(
        "first_stages.py",
        *("--set", made / "Made-test", "--store", made / "multi", "--sparse", made / "sparse"),
        *("--bm25", made / "bm25.npy", "--out", tmp_path / "result.json"),
    )
    assert done.returncode == 0, done.stderr
    values = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))["values"]

    corpus, queries, qrels = read_set(made / "Made-test")
    exact = maxsim.score_matrix(*[stores.open_tokens(made / "multi", s) for s in ("queries", "documents")])  # type: ignore[arg-type]
    asked, weights = (stores.load_sparse(made / "sparse", side).toarray() for side in ("queries", "documents"))
    sparse = asked @ weights.T

    def expected(scores: np.ndarray) -> list[float]:
        return metrics.ndcg_per_query(scores, list(queries), list(corpus), qrels).tolist()

    assert values["exact"] == pytest.approx(expected(exact))
    assert values["muscari@10"] == pytest.approx(expected(metrics.reranked(sparse, exact, 10)))
    both = exact + 0.1 * fuse.scaled_sparse(sparse)
    assert values["muscari, score added@20"] == pytest.approx(expected(metrics.reranked(sparse, both, 20)))
    assert values["bm25@10"][-1] == 0
    assert values["bm25+mean@200"] == values["exact"]  # every document is a candidate


def test_the_rule_counts_gains_as_zero(tmp_path: Path) -> None:
    for name, documents, value in (("small", 500, 0.9), ("large", 10_000, 0.492)):
        values = {"exact": [0.5, 0.5], "stage@10": [value, value], "stage@20": [value + 0.004] * 2}
        record = {"set": name, "documents": documents, "values": values}
        (tmp_path / f"{name}.json").write_text(json.dumps(record), encoding="utf-8")

    done = example("summarize.py", "--out", tmp_path / "out.json", tmp_path / "small.json", tmp_path / "large.json")
    assert done.returncode == 0, done.stderr
    summary = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))

    assert summary["stage@10"]["loss"] == pytest.approx(-0.004)
    assert summary["stage@10"]["loss_large"] == pytest.approx(-0.008)
    assert not summary["stage@10"]["enough"]  # the large set alone is under the line
    assert summary["stage@20"]["enough"]


def test_requests_carry_the_weights_and_turn_pruning_off(load: Any, made: Path) -> None:
    data = load("stored").read(made / "Made-test", made / "multi", made / "sparse")
    row = data.query_sparse[0]
    weights = {str(i): pytest.approx(v) for i, v in zip(row.indices, row.data, strict=True)}
    opensearch, elasticsearch = load("in_opensearch"), load("in_elasticsearch")

    body = opensearch.muscari_body(data, 0, 20)
    assert (body["size"], body["query"]["neural_sparse"]["muscari"]["query_tokens"]) == (20, weights)
    assert opensearch.bm25_mean_body(data, 0, 200)["query"]["hybrid"]["pagination_depth"] == 200

    asked = elasticsearch.muscari_query(data, 0)["sparse_vector"]
    assert (asked["query_vector"], asked["prune"]) == (weights, False)
    assert elasticsearch.mappings(DIM)["properties"]["muscari"]["index_options"] == {"prune": False}
    for module in (opensearch, elasticsearch):
        sent = list(module.actions(data))
        assert [action["_id"] for action in sent] == [str(i) for i in range(DOCUMENTS)]
        json.dumps(sent)  # plain numbers only


def test_the_published_halves_come_from_the_name_of_the_task(load: Any) -> None:
    stored = load("stored")
    means = np.eye(6)
    found = stored.other_queries_mean(means, "Made")

    assert np.diag(found) == pytest.approx(np.zeros(6))  # no query is in its own mean
    assert found.sum(axis=1) == pytest.approx(np.ones(6))
    assert (stored.other_queries_mean(means, "Made") == found).all()


def test_qdrant_does_both_stages_in_one_request(made: Path, tmp_path: Path) -> None:
    pytest.importorskip("qdrant_client")
    arguments = ("--set", made / "Made-test", "--store", made / "multi", "--sparse", made / "sparse")
    done = example("in_qdrant.py", *arguments, "--out", tmp_path / "result.json")
    assert done.returncode == 0, done.stderr
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))

    one_request, here, _ = (entry["ndcg@10"] for entry in result.values())
    assert one_request == pytest.approx(here)
