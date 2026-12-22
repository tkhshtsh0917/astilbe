"""Fusion: the scaled sparse score, the readouts, the choice of weights and the test-set summary."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from conftest import write_set

from astilbe.scoring import fuse, fusion_summary

ARMS = ["multi", "dense", "sparse", "mv+d", "mv+s", "d+s", "mv+d+s"]


def test_scaled_sparse_keeps_empty_queries_at_zero() -> None:
    scaled = fuse.scaled_sparse(np.array([[2.0, 1.0], [0.0, 0.0]], dtype=np.float32))

    assert scaled.tolist() == [[1.0, 0.5], [0.0, 0.0]]


def test_rrf_and_rdr_by_hand() -> None:
    a, b = np.array([[3.0, 2.0, 1.0]]), np.array([[1.0, 2.0, 3.0]])
    assert np.allclose(fuse.rrf([a, b])[0], [1 / 61 + 1 / 63, 2 / 62, 1 / 63 + 1 / 61])

    a = np.array([[0.10, 0.05, 0.0]], dtype=np.float32)
    exp = np.exp(np.array([0.10, 0.05, 0.0]) / 0.05)
    p = exp / exp.sum()
    assert np.allclose(fuse.rdr_readout([a, a[:, ::-1]])[0], (p + p[::-1]) / 2, atol=1e-6)


def test_select_finds_the_needed_dense_weight() -> None:
    # Query 0 needs the dense score to beat a strong wrong document of the multi-vector score; query 1
    # is right under both. Any lambda above 0.6 ranks both right; the smallest such grid point is 0.75.
    multi = np.array([[0.4, 1.0], [1.0, 0.0]], dtype=np.float32)
    dense = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    qrels = {"q0": {"d0": 1}, "q1": {"d0": 1}}
    matrices = {"multi": multi, "dense": dense, "sparse": np.zeros((2, 2), dtype=np.float32)}
    chosen = fuse.select([("toy", matrices, ["q0", "q1"], ["d0", "d1"], qrels)])

    assert chosen["mv+d"]["lambda"] == 0.75 and chosen["mv+d"]["mean"] == 1.0
    assert chosen["multi"]["mean"] < 1.0


def test_ties_go_to_the_smaller_weights() -> None:
    zeros = np.zeros((1, 2), dtype=np.float32)
    matrices = {"multi": np.array([[1.0, 0.0]], dtype=np.float32), "dense": zeros, "sparse": zeros}
    chosen = fuse.select([("toy", matrices, ["q"], ["d0", "d1"], {"q": {"d0": 1}})])

    assert (chosen["mv+d+s"]["lambda"], chosen["mv+d+s"]["mu"]) == (0, 0)


def applied(values: dict[str, float]) -> list[dict]:
    names = [f"512-t{i}" for i in range(11)] + [f"8192-l{i}" for i in range(5)]
    return [{arm: {"sets": {name: values[arm]}} for arm in ARMS} for name in names]


def test_judgements_use_the_margin_and_the_seed_spread() -> None:
    values = {"multi": 0.70, "dense": 0.69, "sparse": 0.60, "mv+d": 0.712, "mv+s": 0.70, "d+s": 0.705, "mv+d+s": 0.714}
    found = fusion_summary.metrics_of(applied(values))
    development = {arm: {"mean": 0.5} for arm in ARMS} | {"mv+d+s": {"mean": 0.6}}
    result = fusion_summary.judgements(found, development)

    assert result["best_fusion"] == "mv+d+s"
    assert result["a"] and result["c"] and not result["b"]
    assert found["multi"]["M_main"] == pytest.approx(0.70)


def test_a_wrong_number_of_sets_stops() -> None:
    with pytest.raises(SystemExit):
        fusion_summary.metrics_of([{"multi": {"sets": {"512-a": 0.5}}}])


def test_the_output_is_not_overwritten(tmp_path: Path) -> None:
    out = tmp_path / "selected.json"
    out.write_text(json.dumps({}))
    with pytest.raises(SystemExit):
        fuse.main(["select", "--out", str(out), f"toy={tmp_path}:{tmp_path}"])


def write_toy(folder: Path, names: list[str]) -> str:
    """A set of two queries and three documents with the named score matrices, as an argument of ``astilbe fuse``."""
    write_set(folder / "set", seed=0, documents=3, queries=2)
    (folder / "scores").mkdir()
    for index, name in enumerate(names):
        np.save(folder / "scores" / f"{name}.npy", np.random.default_rng(index).random((2, 3)).astype(np.float32))

    return f"toy={folder / 'set'}:{folder / 'scores'}"


def test_without_a_dense_model_the_other_arms_keep_their_values(tmp_path: Path) -> None:
    results = {}
    for name, matrices in {"three": ["multi", "sparse", "dense"], "two": ["multi", "sparse"]}.items():
        (tmp_path / name).mkdir()
        toy = write_toy(tmp_path / name, matrices)
        fuse.main(["select", "--out", str(tmp_path / f"{name}.json"), toy])
        fuse.main(
            ["apply", "--selected", str(tmp_path / f"{name}.json"), "--out", str(tmp_path / f"{name}-2.json"), toy]
        )
        results[name] = [json.loads((tmp_path / f"{name}{end}.json").read_text()) for end in ("", "-2")]

    assert list(results["two"][0]) == ["multi", "sparse", "mv+s"]
    assert list(results["three"][0]) == [*ARMS, "rrf", "rdr"]
    for two, three in zip(results["two"], results["three"], strict=True):
        assert all(two[arm] == three[arm] for arm in two)


def test_apply_stops_when_a_selected_arm_has_no_matrix(tmp_path: Path) -> None:
    (tmp_path / "three").mkdir()
    (tmp_path / "two").mkdir()
    fuse.main(
        ["select", "--out", str(tmp_path / "s.json"), write_toy(tmp_path / "three", ["multi", "sparse", "dense"])]
    )
    with pytest.raises(SystemExit, match="dense.npy"):
        toy = write_toy(tmp_path / "two", ["multi", "sparse"])
        fuse.main(["apply", "--selected", str(tmp_path / "s.json"), "--out", str(tmp_path / "a.json"), toy])


def test_judgements_without_a_dense_model() -> None:
    values = {"multi": 0.70, "dense": 0.0, "sparse": 0.60, "mv+d": 0.0, "mv+s": 0.712, "d+s": 0.0, "mv+d+s": 0.0}
    found = fusion_summary.metrics_of(applied(values))
    found = {arm: found[arm] for arm in ("multi", "sparse", "mv+s")}
    result = fusion_summary.judgements(found, {arm: {"mean": 0.5} for arm in found})

    assert result["best_fusion"] == "mv+s" and result["a"]
    assert result["a_gain_M_main"] == pytest.approx(0.012) and "b" not in result and "c" not in result


def test_select_stops_when_no_arm_has_its_matrices(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="no arm"):
        fuse.main(["select", "--out", str(tmp_path / "selected.json"), write_toy(tmp_path, [])])
    assert not (tmp_path / "selected.json").exists()


def test_select_names_a_matrix_that_only_some_sets_have(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "three").mkdir()
    (tmp_path / "two").mkdir()
    three = write_toy(tmp_path / "three", ["multi", "sparse", "dense"])
    two = write_toy(tmp_path / "two", ["multi", "sparse"]).replace("toy=", "other=")
    fuse.main(["select", "--out", str(tmp_path / "selected.json"), three, two])

    assert "dense.npy is not used: missing in other" in capsys.readouterr().out
    assert list(json.loads((tmp_path / "selected.json").read_text())) == ["multi", "sparse", "mv+s"]


def test_judgements_without_a_sparse_model() -> None:
    values = {"multi": 0.70, "dense": 0.69, "sparse": 0.0, "mv+d": 0.712, "mv+s": 0.0, "d+s": 0.0, "mv+d+s": 0.0}
    found = fusion_summary.metrics_of(applied(values))
    found = {arm: found[arm] for arm in ("multi", "dense", "mv+d")}
    result = fusion_summary.judgements(found, {arm: {"mean": 0.5} for arm in found})

    assert result["best_fusion"] == "mv+d" and result["a"] and result["c"] and "b" not in result


def test_judgements_without_a_fusion_stop() -> None:
    found = {"multi": {"M_main": 0.7, "M_long": 0.9, "tasks": {}}}
    with pytest.raises(SystemExit, match="no fusion arm"):
        fusion_summary.judgements(found, {"multi": {"mean": 0.5}})
