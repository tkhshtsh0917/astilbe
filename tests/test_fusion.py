"""Fusion: the scaled sparse score, the readouts, the choice of weights and the test-set summary."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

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
