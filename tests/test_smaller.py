"""Fewer and smaller vectors: the arms by hand, merged stores and what is refused."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from sentence_transformers.multi_vector_encoder.modules import HierarchicalTokenPooling

from astilbe import cli
from astilbe.scoring import reduce, score, stores


@pytest.fixture(scope="module")
def store(tiny: dict[str, Path], tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The multi-vector store of one set."""
    out = tmp_path_factory.mktemp("smaller") / "store"
    options = ["--kind", "multi", "--model", str(tiny["multi"]), "--set", str(tiny["sets"] / "dev-b")]
    cli.main(
        [
            "encode",
            *options,
            "--document-length",
            "64",
            "--query-length",
            "64",
            "--precision",
            "float32",
            "--out",
            str(out),
        ]
    )
    return out


def pooled(store: Path, out: Path, factor: int, protected: int) -> Path:
    """The store merged by ``astilbe pool`` with two workers."""
    options = ["--pool-factor", str(factor), "--protected-tokens", str(protected), "--workers", "2"]
    cli.main(["pool", "--store", str(store), *options, "--out", str(out)])
    return out


def test_int8_and_binary_stay_close_and_signed() -> None:
    vectors = reduce.unit(np.random.default_rng(1).normal(size=(50, 128)))

    assert np.abs(reduce.int8(vectors) - vectors).max() <= np.abs(vectors).max() / 254 + 1e-12
    assert np.allclose(np.linalg.norm(reduce.binary(vectors), axis=1), 1)
    assert np.array_equal(np.sign(reduce.binary(vectors)), np.sign(vectors))


def test_compress_reports_every_arm(tiny: dict[str, Path], store: Path, tmp_path: Path) -> None:
    out = tmp_path / "result.json"
    arms = ["none", "int8", "binary", "pca64", "pca128"]
    options = ["--set", str(tiny["sets"] / "dev-b"), "--store", str(store), "--pca-from", str(store)]
    cli.main(["compress", *options, "--arms", *arms, "--out", str(out)])
    result = json.loads(out.read_text())["arms"]

    assert list(result) == arms
    vectors = result["none"]["vectors_per_document"]
    sizes = [result[arm]["bytes_per_document"] / vectors for arm in arms]
    assert sizes == pytest.approx([256, 130, 16, 128, 256])
    assert result["pca128"]["ndcg@10"] == pytest.approx(result["none"]["ndcg@10"])  # a rotation


@pytest.mark.parametrize(
    "extra", [("--arms", "none", "ward2"), ("--arms", "pca64"), ("--arms", "pca999", "--pca-from", ".")]
)
def test_compress_refuses_unknown_arms_and_a_pca_without_a_store(
    tiny: dict[str, Path], store: Path, tmp_path: Path, extra: tuple[str, ...]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        options = ["--set", str(tiny["sets"] / "dev-b"), "--store", str(store), "--out", str(tmp_path / "r.json")]
        cli.main(["compress", *options, *extra])
    assert stopped.value.code == 2 and not (tmp_path / "r.json").exists()


@pytest.mark.parametrize(("factor", "protected"), [(2, 1), (3, 4)])
def test_a_merged_store_holds_what_the_class_gives(store: Path, tmp_path: Path, factor: int, protected: int) -> None:
    merged = pooled(store, tmp_path / "merged", factor, protected)
    before, after = stores.open_tokens(store, "documents"), stores.open_tokens(merged, "documents")
    pooling = HierarchicalTokenPooling(factor, num_protected_tokens=protected)

    assert after.token_ids is None and len(after) == len(before)
    for index in range(len(before)):
        expected = pooling.pool([torch.from_numpy(np.array(before.text(index)))])[0].numpy()
        np.testing.assert_array_equal(after.text(index), expected)
        np.testing.assert_allclose(after.text(index)[:protected], before.text(index)[:protected], atol=1e-6)

    settings = stores.load_settings(merged)
    assert settings["pooled"]["pool_factor"] == factor and settings["stored"]["documents"] == len(after.vectors)
    assert stores.load_ids(merged) == stores.load_ids(store)
    assert sorted(path.name for path in merged.iterdir() if path.is_dir()) == []


def test_a_merged_store_is_scored_like_any_other(tiny: dict[str, Path], store: Path, tmp_path: Path) -> None:
    merged = pooled(store, tmp_path / "merged", 2, 1)
    cli.main(["score", "--store", str(merged), "--out", str(tmp_path / "scores.npy")])
    result = ["--sets", str(tiny["sets"] / "dev-b"), "--out", str(tmp_path / "r.json")]
    cli.main(["evaluate", "--scores", str(tmp_path / "scores.npy"), *result])

    assert 0 <= json.loads((tmp_path / "r.json").read_text())["mean"] <= 1
    with pytest.raises(ValueError, match="merged documents have no token ids"):
        score.scores_of(merged, "idf", None)
    assert score.scores_of(merged, "idf", store).shape == np.load(tmp_path / "scores.npy").shape


@pytest.mark.parametrize(("factor", "protected"), [(0, 1), (2, -1)])
def test_numbers_that_cannot_merge_are_refused(store: Path, tmp_path: Path, factor: int, protected: int) -> None:
    with pytest.raises(SystemExit) as stopped:
        pooled(store, tmp_path / "merged", factor, protected)
    assert stopped.value.code == 2 and not (tmp_path / "merged").exists()


def test_a_missing_store_leaves_no_folder_behind(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        pooled(tmp_path / "nowhere", tmp_path / "merged", 2, 1)
    assert not (tmp_path / "merged").exists()
