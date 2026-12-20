"""The two choices: the loss after the pilot runs, and the checkpoint."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from astilbe.training import choose


def write_arm(results: Path, arm: str, values: list[tuple[float, float]]) -> None:
    """Results of one arm: ``(dev-ft7, dev-jagov)`` per seed, with S their mean."""
    for seed, (ft7, jagov) in zip(choose.SEEDS, values, strict=True):
        data = {"S": (ft7 + jagov) / 2, "dev-ft7": {"ndcg@10": ft7}, "dev-jagov": {"ndcg@10": jagov}}
        (results / f"{arm}-{seed}.json").write_text(json.dumps(data))


def decide(results: Path, contrastive: float, kl4: float, kl2: float) -> str:
    """The arm chosen when every seed of an arm has both sets at the given value, except where overwritten."""
    for arm, value in (("contrastive", contrastive), ("kl4", kl4), ("kl2", kl2)):
        if not (results / f"{arm}-42.json").exists():
            write_arm(results, arm, [(value, value)] * 3)
    out = results / "decision.json"
    with pytest.raises(SystemExit):
        choose.main_loss([str(results), str(out)])
    return json.loads(out.read_text())["arm"]


def test_a_kl_arm_is_taken_only_above_the_margin(tmp_path: Path) -> None:
    (tmp_path / "wins").mkdir()
    (tmp_path / "small").mkdir()

    assert decide(tmp_path / "wins", 0.70, 0.71, 0.705) == "kl4"
    assert decide(tmp_path / "small", 0.70, 0.704, 0.70) == "contrastive"


def test_a_drop_on_one_set_keeps_the_contrastive_arm(tmp_path: Path) -> None:
    write_arm(tmp_path, "kl4", [(0.74, 0.68)] * 3)  # mean S 0.71, but dev-jagov 0.01 lower

    assert decide(tmp_path, 0.70, 0.0, 0.0) == "contrastive"


def test_a_broken_or_failed_run_rules_its_arm_out(tmp_path: Path) -> None:
    write_arm(tmp_path, "kl4", [(0.80, 0.80), (0.80, 0.80), (0.70, 0.70)])  # one seed 0.1 below the others
    (tmp_path / "kl2-43.failed").write_text("exit 1")
    write_arm(tmp_path, "kl2", [(0.9, 0.9)] * 3)

    assert decide(tmp_path, 0.70, 0.0, 0.0) == "contrastive"


def test_a_missing_result_stops(tmp_path: Path) -> None:
    write_arm(tmp_path, "contrastive", [(0.7, 0.7)] * 3)
    (tmp_path / "contrastive-44.json").unlink()

    with pytest.raises(SystemExit) as stopped:
        choose.main_loss([str(tmp_path), str(tmp_path / "out.json")])
    assert stopped.value.code == 1


@pytest.mark.parametrize(
    ("scores", "chosen"),
    [
        ({"a": 0.77, "b": 0.75, "c": 0.74}, "a"),
        ({"a": 0.770, "b": 0.768, "c": 0.760}, "b"),
        ({"a": 0.770, "b": 0.760, "c": 0.7675}, "c"),
    ],
)
def test_checkpoint_is_the_latest_within_the_margin_of_the_best(scores: dict[str, float], chosen: str) -> None:
    assert choose.choose_checkpoint(scores) == chosen
