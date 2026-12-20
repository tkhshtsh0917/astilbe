"""Compression: the arms on small inputs, the command on a tiny model, and the test-set summary."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from astilbe.scoring import compress, compression_summary, encode, reduce


def test_ward_reduces_each_window_by_its_factor() -> None:
    vectors = np.random.default_rng(0).normal(size=(1100, 8)).astype(np.float32)
    pooled = reduce.ward(vectors, 3)

    assert len(pooled) == 171 + 171 + 26  # ceil(512 / 3), ceil(512 / 3), ceil(76 / 3)
    assert np.allclose(np.linalg.norm(pooled, axis=1), 1, atol=1e-5)


def test_int8_and_binary_stay_close_and_signed() -> None:
    vectors = reduce.unit(np.random.default_rng(1).normal(size=(50, 128)))

    assert np.abs(reduce.int8(vectors) - vectors).max() <= np.abs(vectors).max() / 254 + 1e-12
    assert np.allclose(np.linalg.norm(reduce.binary(vectors), axis=1), 1)


def test_phrase_groups_follow_spans_and_keep_special_tokens_apart() -> None:
    pytest.importorskip("fugashi")
    from astilbe.scoring import phrases

    text = "検索文書: 住民票はコンビニで取れます。"
    spans = np.array([[0, 0], [0, 2], [2, 4], [6, 8], [8, 9], [9, 13], [13, 14], [14, 18], [18, 19], [0, 0]])
    labels = phrases.token_groups(text, spans)

    assert labels[0] != labels[1] and labels[-1] not in labels[1:-1]
    assert labels[3] == labels[4]  # 住民 and 票は in one group


def test_command_on_a_tiny_model(tiny: dict[str, Path], tmp_path: Path) -> None:
    store = tmp_path / "store"
    arguments = ["--kind", "multi", "--model", str(tiny["multi"]), "--set", str(tiny["sets"] / "dev-jagov")]
    encode.main([*arguments, "--length", "64", "--query-length", "64", "--out", str(store)])
    out = tmp_path / "result.json"
    arms = "none,int8,binary,pca64,ward2,ward3,ward4"
    compress.main(
        [
            "--set",
            str(tiny["sets"] / "dev-jagov"),
            "--store",
            str(store),
            "--pca-from",
            str(store),
            "--arms",
            arms,
            "--out",
            str(out),
        ]
    )
    result = json.loads(out.read_text())

    assert set(result) == set(arms.split(","))
    assert result["ward2"]["vectors_per_document"] < result["none"]["vectors_per_document"]
    assert abs(result["int8"]["ndcg@10"] - result["none"]["ndcg@10"]) < 0.05
    assert not any(tmp_path.glob("tmp*"))


@pytest.mark.parametrize("prefix", ["", "c-"])
def test_summary_drops_and_wording(tmp_path: Path, prefix: str) -> None:
    names = [f"512-t{i}" for i in range(11)] + [f"8192-l{i}" for i in range(5)]
    (tmp_path / "fusion.json").write_text(json.dumps({"arms": {"multi": {"M_main": 0.70, "M_long": 0.80}}}))
    files = []
    for name in names:
        main = name.startswith("512-")
        value = {"int8": {"ndcg@10": 0.698 if main else 0.799}, "ward2": {"ndcg@10": 0.693 if main else 0.795}}
        path = tmp_path / f"{prefix}{name}.json"
        path.write_text(json.dumps(value))
        files.append(str(path))
    out = tmp_path / "summary.json"
    compression_summary.main(["--baseline", str(tmp_path / "fusion.json"), "--out", str(out), *files])
    result = json.loads(out.read_text())

    assert result["int8"]["wording"] == "same"
    assert result["ward2"]["wording"] == "nearly kept"
