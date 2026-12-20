"""The two choices made on the selection sets: the loss after the pilot runs, and the checkpoint.

    astilbe choose-loss RESULTS_DIR OUT.json
    astilbe choose-checkpoint OUT.json STEP=RESULT.json ...

``choose-loss``: RESULTS_DIR holds ARM-SEED.json from ``astilbe selection-score`` for the arms
``contrastive``, ``kl4`` and ``kl2`` (the KL term at teacher temperature 4 or 2) and the seeds 42, 43 and
44. A run whose training exited with an error, or whose log_history.json holds a NaN loss, is marked by
ARM-SEED.failed in its place (any content). The rule, written before the pilot runs:

1. the mean S of each arm over its three seeds;
2. K is the one of ``kl4`` and ``kl2`` with the higher mean;
3. K is taken if its mean is higher than that of ``contrastive`` by more than 0.005 and it is not lower
   by 0.01 or more on either set (means over the seeds); otherwise ``contrastive``;
4. an arm with a failed run, or a run whose S is lower than the mean of its two other runs by 0.05 or
   more, is not taken.

``choose-checkpoint``: the checkpoint with the highest S, or a later one within 0.003 of it; the
checkpoints are given in training order. ``choose-loss`` exits with 1 when a result is missing or no arm
can be taken. OUT.json must not exist.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean

ARMS = ["contrastive", "kl4", "kl2"]
WITH_KL = ("kl4", "kl2")
SEEDS = [42, 43, 44]
SETS = ["dev-ft7", "dev-jagov"]
MARGIN = 0.005
SET_FLOOR = 0.01
BROKEN = 0.05
LATER_WITHIN = 0.003


def arm_values(results: Path, arm: str) -> dict[str, object]:
    """Per-seed values of one arm, their means, and whether the arm can be taken.

    Raises:
        FileNotFoundError: when a run has neither a result nor a failure mark.
    """
    runs = {}
    failed = []
    for seed in SEEDS:
        path = results / f"{arm}-{seed}.json"
        if (results / f"{arm}-{seed}.failed").exists():
            failed.append(seed)
            continue
        if not path.exists():
            raise FileNotFoundError(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        runs[seed] = {"S": data["S"], **{name: data[name]["ndcg@10"] for name in SETS}}

    broken = [
        seed
        for seed, run in runs.items()
        if len(runs) == len(SEEDS) and mean(other["S"] for s, other in runs.items() if s != seed) - run["S"] >= BROKEN
    ]
    means = {key: mean(run[key] for run in runs.values()) for key in ["S", *SETS]} if runs else {}

    return {"runs": runs, "failed": failed, "broken": broken, "means": means, "usable": not failed and not broken}


def choose(values: dict[str, dict]) -> tuple[str | None, str]:
    """The arm the rule takes, and why."""
    usable = {arm: v for arm, v in values.items() if v["usable"]}
    with_kl = [arm for arm in WITH_KL if arm in usable]
    best_kl: str | None = max(with_kl, key=lambda arm: usable[arm]["means"]["S"]) if with_kl else None

    if "contrastive" not in usable:
        return best_kl, "contrastive cannot be taken" if best_kl else "no arm can be taken"
    if best_kl is None:
        return "contrastive", "no arm with the KL term can be taken"

    c, k = usable["contrastive"]["means"], usable[best_kl]["means"]
    gain = k["S"] - c["S"]
    floor_ok = all(k[name] - c[name] > -SET_FLOOR for name in SETS)
    if gain > MARGIN and floor_ok:
        return best_kl, f"{best_kl} above contrastive by {gain:+.4f} in mean S, not lower on either set by {SET_FLOOR}"

    reason = f"{best_kl} minus contrastive is {gain:+.4f} in mean S" + (
        "" if floor_ok else f", lower on a set by {SET_FLOOR}"
    )
    return "contrastive", reason


def choose_checkpoint(scores: dict[str, float]) -> str:
    """The step with the highest S, or the latest step within ``LATER_WITHIN`` of it (``scores`` in training order)."""
    best = max(scores.values())
    return [step for step, value in scores.items() if value >= best - LATER_WITHIN][-1]


def refuse_existing(out: Path) -> None:
    """Stops when ``out`` exists, and makes its folder otherwise."""
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.parent.mkdir(parents=True, exist_ok=True)


def main_loss(argv: list[str] | None = None) -> None:
    """``astilbe choose-loss``: writes the chosen arm and the values behind it."""
    parser = argparse.ArgumentParser(
        prog="astilbe choose-loss",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("results", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    refuse_existing(args.out)

    try:
        values = {arm: arm_values(args.results, arm) for arm in ARMS}
    except FileNotFoundError as missing:
        print(f"missing: {missing}")
        sys.exit(1)

    arm, reason = choose(values)
    args.out.write_text(json.dumps({"arm": arm, "reason": reason, "arms": values}, indent=1), encoding="utf-8")
    print(json.dumps({"arm": arm, "reason": reason}))
    sys.exit(0 if arm else 1)


def main_checkpoint(argv: list[str] | None = None) -> None:
    """``astilbe choose-checkpoint``: writes and prints the chosen step."""
    parser = argparse.ArgumentParser(
        prog="astilbe choose-checkpoint",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("results", nargs="+", help="STEP=RESULT.json, in training order")
    args = parser.parse_args(argv)
    refuse_existing(args.out)

    pairs = [item.split("=", 1) for item in args.results]
    scores = {step: json.loads(Path(path).read_text(encoding="utf-8"))["S"] for step, path in pairs}
    step = choose_checkpoint(scores)
    args.out.write_text(json.dumps({"S": scores, "chosen": step}, indent=1), encoding="utf-8")
    print(step)
