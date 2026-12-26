"""Stored vectors give the values of ``astilbe evaluate``; MaxSim, parts and stores by hand."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from astilbe.evaluation import evaluate
from astilbe.scoring import encode, maxsim, metrics, score, sets, stores


def store(tiny: dict[str, Path], tmp_path: Path, kind: str, set_dir: Path, name: str) -> Path:
    """Encodes one set with a tiny model and returns the store."""
    out = tmp_path / name
    extra = ["--query-length", "64"] if kind == "multi" else []
    model = tiny["multi"] if kind == "multi" else tiny["dense"]
    encode.main(
        [
            "--kind",
            kind,
            "--model",
            str(model),
            "--set",
            str(set_dir),
            "--document-length",
            "64",
            *extra,
            "--out",
            str(out),
        ]
    )
    return out


@pytest.mark.parametrize("kind", ["multi", "dense"])
def test_stored_scores_give_the_values_of_evaluate(tiny: dict[str, Path], tmp_path: Path, kind: str) -> None:
    stored = store(tiny, tmp_path, kind, tiny["sets"] / "dev-a", "store")
    corpus, queries, qrels = sets.read_set(tiny["sets"] / "dev-a")
    mine = metrics.ndcg_per_query(score.scores_of(stored, "uniform", None), list(queries), list(corpus), qrels)

    lengths = ["--document-length", "64", *(["--query-length", "64"] if kind == "multi" else [])]
    options = evaluate.parser().parse_args(
        ["--model", str(tiny[kind]), "--kind", kind, *lengths, "--sets", "unused", "--out", "unused"]
    )
    theirs = evaluate.of_model(evaluate.loaded(options), tiny["sets"] / "dev-a", options)
    assert mine.mean() == pytest.approx(np.mean(list(theirs.values())), abs=1e-3)


@pytest.mark.parametrize("kind", ["multi", "dense"])
def test_a_part_of_a_merged_set_scores_as_the_set_alone(tiny: dict[str, Path], tmp_path: Path, kind: str) -> None:
    merged = tmp_path / "merged"
    sets.main(["merge", "--out", str(merged), f"a={tiny['sets'] / 'dev-a'}", f"b={tiny['sets'] / 'dev-b'}"])
    whole = store(tiny, tmp_path, kind, merged, "whole")
    alone = store(tiny, tmp_path, kind, tiny["sets"] / "dev-b", "alone")

    for weights in ["uniform", "idf"] if kind == "multi" else ["uniform"]:
        got = score.scores_of(whole, weights, None, part="b")
        assert np.allclose(got, score.scores_of(alone, weights, None), atol=1e-4)


def test_a_store_keeps_one_vector_per_token(tiny: dict[str, Path], tmp_path: Path) -> None:
    documents = stores.open_tokens(store(tiny, tmp_path, "multi", tiny["sets"] / "dev-b", "s"), "documents")

    assert documents.token_ids is not None
    assert len(documents.token_ids) == len(documents.vectors) == documents.offsets[-1]


def test_maxsim_by_hand() -> None:
    rng = np.random.default_rng(0)
    vectors = [rng.normal(size=(n, 4)).astype(np.float16) for n in (3, 5, 2)]
    tokens = stores.Tokens(
        vectors=np.concatenate(vectors),
        offsets=np.array([0, 3, 8, 10]),
    )
    weights = [np.array([1, 2, 1], dtype=np.float32), np.ones(5, np.float32), np.array([3, 1], np.float32)]
    got = maxsim.score_matrix(tokens, tokens, weights)

    for q, wq in enumerate(weights):
        for d in range(3):
            best = (vectors[q].astype(np.float32) @ vectors[d].astype(np.float32).T).max(axis=1)
            assert got[q, d] == pytest.approx((best * wq).sum() / wq.sum(), abs=1e-4)


def test_blocks_hold_every_document_once_and_stay_small() -> None:
    lengths = np.random.default_rng(0).integers(1, 50, 200)
    limit = 40 * 10 * maxsim.QUERY_BATCH * 8
    found = maxsim.blocks(lengths, 10, limit)

    assert sorted(index for block in found for index in block) == list(range(200))
    sizes = [len(block) * int(lengths[block].max()) * 10 * maxsim.QUERY_BATCH for block in found]
    assert len(found) > 1 and all(size <= limit or len(block) == 1 for size, block in zip(sizes, found, strict=True))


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
