"""Stored vectors give the selection score's values; MaxSim, parts and stores by hand."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from astilbe.evaluation import selection
from astilbe.scoring import check, encode, maxsim, metrics, score, sets, stores


def store(tiny: dict[str, Path], tmp_path: Path, kind: str, set_dir: Path, name: str) -> Path:
    """Encodes one set with a tiny model and returns the store."""
    out = tmp_path / name
    extra = ["--query-length", "64"] if kind == "multi" else []
    model = tiny["multi"] if kind == "multi" else tiny["dense"]
    encode.main(
        ["--kind", kind, "--model", str(model), "--set", str(set_dir), "--length", "64", *extra, "--out", str(out)]
    )
    return out


@pytest.mark.parametrize("kind", ["multi", "dense"])
def test_stored_scores_give_the_selection_score(tiny: dict[str, Path], tmp_path: Path, kind: str) -> None:
    stored = store(tiny, tmp_path, kind, tiny["sets"] / "dev-ft7", "store")
    corpus, queries, qrels = sets.read_set(tiny["sets"] / "dev-ft7")
    mine = metrics.ndcg_per_query(score.scores_of(stored, "uniform", None), list(queries), list(corpus), qrels).mean()

    model = selection.MultiVectorEncoder if kind == "multi" else selection.SentenceTransformer
    loaded = model(str(tiny[kind]), device="cpu")
    backbone: Any = loaded[0]
    if kind == "multi":
        backbone.document_length, backbone.query_length = 64, 64
    else:
        loaded.max_seq_length = 64
    ranked = selection.rank(kind, loaded, corpus, queries)
    theirs = np.mean([selection.ndcg(ids, qrels[q]) for ids, q in zip(ranked, queries, strict=True)])
    assert mine == pytest.approx(theirs, abs=1e-3)


@pytest.mark.parametrize("kind", ["multi", "dense"])
def test_a_part_of_a_merged_set_scores_as_the_set_alone(tiny: dict[str, Path], tmp_path: Path, kind: str) -> None:
    merged = tmp_path / "merged"
    sets.main(["merge", "--out", str(merged), f"a={tiny['sets'] / 'dev-ft7'}", f"b={tiny['sets'] / 'dev-jagov'}"])
    whole = store(tiny, tmp_path, kind, merged, "whole")
    alone = store(tiny, tmp_path, kind, tiny["sets"] / "dev-jagov", "alone")

    for weights in ["uniform", "idf"] if kind == "multi" else ["uniform"]:
        got = score.scores_of(whole, weights, None, part="b")
        assert np.allclose(got, score.scores_of(alone, weights, None), atol=1e-4)


def test_a_store_keeps_one_vector_per_token(tiny: dict[str, Path], tmp_path: Path) -> None:
    documents = stores.open_tokens(store(tiny, tmp_path, "multi", tiny["sets"] / "dev-jagov", "s"), "documents")

    assert len(documents.token_ids) == len(documents.vectors) == documents.offsets[-1]
    assert (documents.spans[:, 1] >= documents.spans[:, 0]).all()


def test_maxsim_by_hand() -> None:
    rng = np.random.default_rng(0)
    vectors = [rng.normal(size=(n, 4)).astype(np.float16) for n in (3, 5, 2)]
    tokens = stores.Tokens(
        vectors=np.concatenate(vectors),
        offsets=np.array([0, 3, 8, 10]),
        token_ids=np.zeros(10, dtype=np.int32),
        spans=np.zeros((10, 2), dtype=np.int32),
    )
    weights = [np.array([1, 2, 1], dtype=np.float32), np.ones(5, np.float32), np.array([3, 1], np.float32)]
    got = maxsim.score_matrix(tokens, tokens, weights)

    for q, wq in enumerate(weights):
        for d in range(3):
            best = (vectors[q].astype(np.float32) @ vectors[d].astype(np.float32).T).max(axis=1)
            assert got[q, d] == pytest.approx((best * wq).sum() / wq.sum(), abs=1e-4)


def test_a_float32_store_keeps_vectors_exactly(tmp_path: Path) -> None:
    vectors = np.random.default_rng(0).standard_normal((5, 4)).astype(np.float32)
    made = stores.new_tokens(tmp_path, "documents", [2, 3], 4, "float32")
    written: Any = made.vectors  # a memory map
    written[:] = vectors
    written.flush()

    assert np.array_equal(np.asarray(stores.open_tokens(tmp_path, "documents").vectors), vectors)


def test_ndcg_by_hand() -> None:
    scores = np.array([[0.1, 0.9, 0.5], [0.9, 0.1, 0.5]])
    qrels = {"q0": {"d0": 1}, "q1": {"d0": 2, "d2": 1}}
    got = metrics.ndcg_per_query(scores, ["q0", "q1"], ["d0", "d1", "d2"], qrels)

    assert got[0] == pytest.approx(1 / np.log2(4))
    assert got[1] == pytest.approx(1.0)


def test_the_check_without_a_dense_model(tiny: dict[str, Path], tmp_path: Path) -> None:
    toy = tiny["sets"] / "dev-ft7"
    corpus, queries, _ = sets.read_set(toy)
    (tmp_path / "scores").mkdir()
    np.save(tmp_path / "scores" / "multi.npy", np.random.default_rng(0).random((len(queries), len(corpus))))
    value = check.measured(toy, tmp_path / "scores", "multi")

    for name, recorded, status in (("right", value, 0), ("wrong", value + 0.0011, 1)):
        runs = tmp_path / f"{name}.jsonl"
        runs.write_text(json.dumps({"name": "runs/multi", "task": "T", "main_score": {"test": [recorded]}}) + "\n")
        options = ["--runs", str(runs), "--multi", "runs/multi", "--length", "512", "--out", str(tmp_path / name)]
        with pytest.raises(SystemExit) as stop:
            check.main([*options, f"T={toy}:{tmp_path / 'scores'}"])
        assert stop.value.code == status
        assert list(json.loads((tmp_path / name).read_text())["T"]) == ["multi"]
