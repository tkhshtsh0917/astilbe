"""What must stop with a message, because going on would give a wrong number without one."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from conftest import write_set
from sentence_transformers import MultiVectorEncoder

from astilbe import cli
from astilbe.kinds import saved_kind
from astilbe.scoring import matrices, sets, stores


def encoded(tiny: dict[str, Path], out: Path, name: str = "dev-a", kind: str = "multi", *extra: str) -> Path:
    """The store of one set."""
    options = ["--kind", kind, "--model", str(tiny[kind]), "--set", str(tiny["sets"] / name)]
    cli.main(["encode", *options, "--document-length", "64", *extra, "--out", str(out)])
    return out


def scored(store: Path, out: Path) -> Path:
    """The score matrix of a store."""
    cli.main(["score", "--store", str(store), "--out", str(out)])
    return out


def jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Writes the rows of a file."""
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")


def test_a_store_or_a_matrix_of_another_set_is_refused(tiny: dict[str, Path], tmp_path: Path) -> None:
    store = encoded(tiny, tmp_path / "store")
    write_set(tmp_path / "renamed", seed=1, documents=40, queries=8)
    corpus = sets.rows(tmp_path / "renamed" / "corpus.jsonl")
    jsonl(tmp_path / "renamed" / "corpus.jsonl", [row | {"id": f"x{row['id']}"} for row in corpus])

    with pytest.raises(ValueError, match="vectors of another set"):  # the same ids, other texts
        cli.main(
            ["compress", "--set", str(tiny["sets"] / "dev-b"), "--store", str(store), "--out", str(tmp_path / "c")]
        )
    matrix = scored(store, tmp_path / "s" / "multi.npy")
    with pytest.raises(ValueError, match="other queries"):  # the same ids, other texts
        cli.main(
            ["evaluate", "--scores", str(matrix), "--sets", str(tiny["sets"] / "dev-b"), "--out", str(tmp_path / "e")]
        )
    with pytest.raises(ValueError, match="other documents"):
        options = ["--sets", str(tmp_path / "renamed"), "--out", str(tmp_path / "e")]
        cli.main(["evaluate", "--scores", str(matrix), *options])
    with pytest.raises(ValueError, match="other documents"):
        cli.main(["fuse", "select", "--out", str(tmp_path / "f"), f"a={tmp_path / 'renamed'}:{matrix.parent}"])


def test_a_matrix_keeps_its_record_through_parts(tiny: dict[str, Path], tmp_path: Path) -> None:
    merged = tmp_path / "merged"
    cli.main(["sets", "merge", "--out", str(merged), *(f"{n}={tiny['sets'] / f'dev-{n}'}" for n in "ab")])
    options = ["--kind", "multi", "--model", str(tiny["multi"]), "--set", str(merged), "--document-length", "64"]
    cli.main(["encode", *options, "--out", str(tmp_path / "store")])
    scored(tmp_path / "store", tmp_path / "scores" / "multi.npy")
    outputs = ["--out-set", str(tmp_path / "b"), "--out-scores", str(tmp_path / "b-scores")]
    cli.main(["parts", "--set", str(merged), "--part", "b", "--scores", str(tmp_path / "scores"), *outputs])
    corpus, queries, _ = sets.read_set(tmp_path / "b")
    cli.main(["score", "--store", str(tmp_path / "store"), "--part", "b", "--out", str(tmp_path / "direct.npy")])

    direct = tmp_path / "direct.npy"
    sliced = matrices.load(tmp_path / "b-scores" / "multi.npy", corpus, queries)
    assert np.allclose(sliced, matrices.load(direct, corpus, queries), atol=1e-6)
    with pytest.raises(ValueError, match="other queries"):
        matrices.load(direct, corpus, dict(reversed(queries.items())))


def test_score_writes_only_new_npy_files(tiny: dict[str, Path], tmp_path: Path) -> None:
    store = encoded(tiny, tmp_path / "store")
    with pytest.raises(SystemExit, match="ends in .npy"):
        scored(store, tmp_path / "multi")
    scored(store, tmp_path / "multi.npy")
    (tmp_path / "multi.npy").unlink()
    with pytest.raises(SystemExit, match="multi.json exists"):
        scored(store, tmp_path / "multi.npy")


def test_scores_that_are_not_numbers_are_refused(tmp_path: Path) -> None:
    np.save(tmp_path / "s.npy", np.array([[0.0, np.nan]]))
    with pytest.raises(ValueError, match="not numbers"):
        matrices.load(tmp_path / "s.npy", {"a": "x", "b": "y"}, {"q": "z"})


@pytest.mark.parametrize(("name", "kind"), [("dense", "multi"), ("multi", "dense"), ("encoder", "multi")])
def test_a_model_is_not_read_as_another_kind(tiny: dict[str, Path], tmp_path: Path, name: str, kind: str) -> None:
    options = ["--kind", kind, "--model", str(tiny[name])]
    folder = str(tiny["sets"] / "dev-a")
    for command in (["evaluate", "--sets", folder], ["encode", "--set", folder, "--document-length", "64"]):
        with pytest.raises(SystemExit, match="saved as|not a trained"):
            cli.main([*command, *options, "--out", str(tmp_path / "out")])


def test_the_kind_is_read_from_the_files_of_a_model(tiny: dict[str, Path], tmp_path: Path) -> None:
    def files(name: str, **contents: dict[str, Any]) -> str:
        (tmp_path / name).mkdir()
        for file, content in contents.items():
            (tmp_path / name / f"{file}.json").write_text(json.dumps(content))
        return str(tmp_path / name)

    assert [saved_kind(str(tiny[name])) for name in ("multi", "dense", "encoder")] == ["multi", "dense", None]
    assert saved_kind(files("pylate", config_sentence_transformers={"model_type": "ColBERT"})) == "multi"
    assert saved_kind(files("stanford", config={"architectures": ["HF_ColBERT"]})) == "multi"
    assert saved_kind(files("sparse", config_sentence_transformers={"model_type": "SparseEncoder"})) == "sparse"
    assert saved_kind(files("old", config_sentence_transformers={}, modules={})) == "dense"


def test_documents_of_a_model_with_other_weights_are_not_reused(tiny: dict[str, Path], tmp_path: Path) -> None:
    copy = tmp_path / "model"
    shutil.copytree(tiny["multi"], copy)
    models = tiny | {"multi": copy}
    first = encoded(models, tmp_path / "first")
    encoded(models, tmp_path / "again", "dev-a", "multi", "--documents-from", str(first))

    changed = MultiVectorEncoder(str(copy), device="cpu")
    with torch.no_grad():
        for weight in changed.parameters():
            weight.add_(0.02 * torch.randn_like(weight))
    changed.save_pretrained(str(copy))
    with pytest.raises(ValueError, match="does not give"):
        encoded(models, tmp_path / "other", "dev-a", "multi", "--documents-from", str(first))


def test_merged_documents_and_another_precision_are_not_reused(tiny: dict[str, Path], tmp_path: Path) -> None:
    first = encoded(tiny, tmp_path / "first")
    merged = tmp_path / "merged"
    options = ["--pool-factor", "2", "--workers", "1"]
    cli.main(["pool", "--store", str(first), *options, "--out", str(merged)])

    with pytest.raises(ValueError, match="merged documents"):
        encoded(tiny, tmp_path / "a", "dev-a", "multi", "--documents-from", str(merged))
    with pytest.raises(ValueError, match="same settings"):
        encoded(tiny, tmp_path / "b", "dev-a", "multi", "--precision", "float32", "--documents-from", str(first))
    with pytest.raises(SystemExit, match="merged already"):
        cli.main(["pool", "--store", str(merged), *options, "--out", str(tmp_path / "c")])


def test_linked_stores_can_be_moved_together(tiny: dict[str, Path], tmp_path: Path) -> None:
    first = encoded(tiny, tmp_path / "before" / "first")
    encoded(tiny, tmp_path / "before" / "linked", "dev-a", "multi", "--documents-from", str(first))
    (tmp_path / "before").rename(tmp_path / "after")

    assert len(stores.open_tokens(tmp_path / "after" / "linked", "documents")) == 40


@pytest.mark.parametrize(
    ("file", "rows", "message"),
    [
        ("qrels", [{"query-id": "q0", "corpus-id": "d0", "score": 0.5}], "not a whole number"),
        ("corpus", [{"id": "d0", "text": "a"}, {"id": "d0", "text": "b"}], "the id d0 twice"),
        ("corpus", [{"_id": "d0", "text": "a"}], "row 0 has no id, only _id, text"),
        ("queries", [{"id": "q0", "text": "a"}, {"id": "q0", "text": "b"}], "the id q0 twice"),
    ],
)
def test_a_set_that_would_lose_rows_is_refused(tmp_path: Path, file: str, rows: list[Any], message: str) -> None:
    write_set(tmp_path / "set", seed=1)
    jsonl(tmp_path / "set" / f"{file}.jsonl", rows)
    with pytest.raises(ValueError, match=message):
        sets.read_set(tmp_path / "set")


def test_a_set_without_judged_queries_has_nothing_to_evaluate(tiny: dict[str, Path], tmp_path: Path) -> None:
    write_set(tmp_path / "set", seed=1)
    jsonl(tmp_path / "set" / "qrels.jsonl", [{"query-id": "q0", "corpus-id": "d0", "score": 0}])
    with pytest.raises(ValueError, match="no query with a relevant document"):
        options = ["--model", str(tiny["multi"]), "--sets", str(tmp_path / "set")]
        cli.main(["evaluate", *options, "--out", str(tmp_path / "out")])


def test_a_name_given_twice_is_refused(tmp_path: Path) -> None:
    for command in (["sets", "merge"], ["fuse", "select"]):
        with pytest.raises(SystemExit, match="the name a is there twice"):
            cli.main([*command, "--out", str(tmp_path / "out"), "a=x:x", "a=y:y"])


@pytest.mark.parametrize(
    "command",
    [
        "score --store S --out s.npy --idf-from T",
        "encode --kind dense --model M --set S --document-length 8 --out o --precision float32",
        "encode --kind multi --model M --set S --document-length 8 --out o --query-dims 4",
        "evaluate --scores s.npy --sets S --document-length 8 --out o",
        "evaluate --model M --kind dense --sets S --query-length 8 --out o",
        "fuse apply --out o a=x:y",
        "fuse select --selected s --out o a=x:y",
    ],
)
def test_an_option_without_effect_is_an_error(command: str) -> None:
    with pytest.raises(SystemExit) as stopped:
        cli.main(command.split())
    assert stopped.value.code == 2


def test_idf_weights_are_for_multi_vector_stores(tiny: dict[str, Path], tmp_path: Path) -> None:
    store = encoded(tiny, tmp_path / "store", "dev-a", "dense")
    with pytest.raises(ValueError, match="IDF weights are for multi-vector stores"):
        cli.main(["score", "--store", str(store), "--weights", "idf", "--out", str(tmp_path / "s.npy")])


def test_an_encoder_without_a_limit_of_positions_reads_the_length_asked_for() -> None:
    from types import SimpleNamespace as Fake

    from astilbe.lengths import readable

    roberta = Fake(position_embeddings=Fake(padding_idx=1))
    assert readable(Fake(config=Fake()), 8192) == 8192
    assert readable(Fake(config=Fake(max_position_embeddings=512)), 8192) == 512
    assert readable(Fake(config=Fake(max_position_embeddings=514), embeddings=roberta), 8192) == 512
