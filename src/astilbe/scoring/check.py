"""Agreement check: scores computed from stored vectors must give the values MTEB recorded for the same models.

    astilbe scoring-check --runs RUNS.jsonl --multi NAME [--dense NAME] --length 512 --out CHECK.json \\
        TASK=SETDIR:SCORES_DIR ...

RUNS.jsonl is the record of ``astilbe jmteb`` for the models; ``--multi`` and ``--dense`` give the end of the
``name`` each was run under (for example ``multi/step-2348``). For each task, ``multi.npy`` of SCORES_DIR (and
``dense.npy`` with ``--dense``) is scored by nDCG@10 and compared with the recorded value of the same task
(the test split). The check passes when every value is within 0.001, or 0.002 for the long sets
(``--length long``; the rule was fixed before any test value was computed); the exit code is 1 otherwise.
CHECK.json must not exist.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from astilbe.scoring import metrics
from astilbe.scoring.sets import read_set

TOLERANCE = {"512": 0.001, "long": 0.002}


def recorded(runs: Path, names: dict[str, str]) -> dict[str, dict[str, float]]:
    """``{kind: {task: test value}}`` of the runs whose name ends with ``names[kind]``."""
    found: dict[str, dict[str, float]] = {kind: {} for kind in names}
    for line in runs.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        for kind, name in names.items():
            if str(row["name"]).endswith(name):
                scores = row["main_score"]
                found[kind][row["task"]] = float((scores.get("test") or next(iter(scores.values())))[0])
    return found


def measured(set_dir: Path, scores: Path, kind: str) -> float:
    """Mean nDCG@10 of one stored score matrix."""
    corpus, queries, qrels = read_set(set_dir)
    return float(metrics.ndcg_per_query(np.load(scores / f"{kind}.npy"), list(queries), list(corpus), qrels).mean())


def main(argv: list[str] | None = None) -> None:
    """``astilbe scoring-check``: writes the comparison and exits with 1 when a value is outside the tolerance."""
    parser = argparse.ArgumentParser(
        prog="astilbe scoring-check",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--multi", required=True, help="end of the multi-vector model's name in RUNS.jsonl")
    parser.add_argument("--dense", help="end of the dense model's name in RUNS.jsonl; not checked when not given")
    parser.add_argument("--length", required=True, choices=["512", "long"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("tasks", nargs="+", help="TASK=SETDIR:SCORES_DIR")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    names = {"multi": args.multi} | ({"dense": args.dense} if args.dense else {})
    expected = recorded(args.runs, names)
    result: dict[str, dict[str, dict[str, float | bool]]] = {}
    for item in args.tasks:
        task, rest = item.split("=", 1)
        set_dir, scores = (Path(part) for part in rest.split(":", 1))
        result[task] = {}
        for kind in names:
            got, want = measured(set_dir, scores, kind), expected[kind][task]
            result[task][kind] = {"expected": want, "got": got, "ok": abs(got - want) <= TOLERANCE[args.length]}
            print(args.length, task, kind, round(got, 5), "expected", want, flush=True)

    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    sys.exit(0 if all(entry["ok"] for task in result.values() for entry in task.values()) else 1)


if __name__ == "__main__":
    main()
