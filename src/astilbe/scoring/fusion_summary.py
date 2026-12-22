"""Fusion on the test sets: M_main and M_long of every arm, and the judgements fixed before the run.

    astilbe fusion-summary --selected SELECTED.json --out TEST.json APPLIED.json ...

Each APPLIED.json is ``astilbe fuse apply`` on one test set, with the set named ``LENGTH-TASK`` (512 for
the eleven retrieval tasks of M_main, 8192 for the five long sets of M_long). "Above" means a gain of at
least 0.01 that also exceeds the spread over training seeds (M_main 0.0083, M_long 0.0094). The best fusion
is the fusion arm with the best development mean in SELECTED.json; the best single arm is the best of the
single arms on the test value itself. Judgements that need a dense model are left out when the arms have
none. TEST.json must not exist.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

MAIN = 11
LONG = 5
MARGIN = 0.01
WIDTH = {"M_main": 0.0083, "M_long": 0.0094}
SINGLE = ["multi", "dense", "sparse"]
FUSION = ["mv+d", "mv+s", "d+s", "mv+d+s"]


def above(gain: float, metric: str) -> bool:
    """Whether a gain counts as "above": at least 0.01 and larger than the spread over training seeds."""
    return gain >= MARGIN and gain > WIDTH[metric]


def metrics_of(applied: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """``{arm: {"M_main", "M_long", "tasks"}}`` from the per-set results.

    Raises:
        SystemExit: when the sets are not exactly eleven at 512 and five at 8,192.
    """
    tasks: dict[str, dict[str, float]] = {}
    for result in applied:
        for arm, value in result.items():
            tasks.setdefault(arm, {}).update(value["sets"])
    found: dict[str, dict[str, Any]] = {}
    for arm, values in tasks.items():
        main = [v for name, v in values.items() if name.startswith("512-")]
        long = [v for name, v in values.items() if name.startswith("8192-")]
        if (len(main), len(long)) != (MAIN, LONG):
            raise SystemExit(f"{arm}: {len(main)} sets at 512 and {len(long)} at 8192")
        found[arm] = {"M_main": sum(main) / MAIN, "M_long": sum(long) / LONG, "tasks": values}
    return found


def judgements(found: dict[str, dict[str, Any]], dev: dict[str, Any]) -> dict[str, Any]:
    """The judgements, fixed before the test sets were scored; (b) and (c) only when their arms were measured.

    (a) the fusion arm best on the development sets is above the best single arm on the test sets;
    (b) adding the multi-vector model to dense + sparse (``mv+d+s`` against ``d+s``) is above;
    (c) multi-vector + dense (``mv+d``) is above the better of ``multi`` and ``dense`` on M_main.
    Each of (a) and (b) holds when it does on M_main or M_long.

    Raises:
        SystemExit: when no fusion arm was measured.
    """
    fusions = [arm for arm in FUSION if arm in found]
    if not fusions:
        raise SystemExit("no fusion arm was measured: nothing to judge")
    best_fusion = max(fusions, key=lambda arm: dev[arm]["mean"])
    singles = [arm for arm in SINGLE if arm in found]
    result: dict[str, Any] = {"best_fusion": best_fusion}
    for metric in WIDTH:
        result[f"a_gain_{metric}"] = found[best_fusion][metric] - max(found[arm][metric] for arm in singles)
    result["a"] = any(above(result[f"a_gain_{metric}"], metric) for metric in WIDTH)
    if {"mv+d+s", "d+s"} <= set(found):
        for metric in WIDTH:
            result[f"b_gain_{metric}"] = found["mv+d+s"][metric] - found["d+s"][metric]
        result["b"] = any(above(result[f"b_gain_{metric}"], metric) for metric in WIDTH)
    if {"mv+d", "multi", "dense"} <= set(found):
        result["c_gain_M_main"] = found["mv+d"]["M_main"] - max(found["multi"]["M_main"], found["dense"]["M_main"])
        result["c"] = above(result["c_gain_M_main"], "M_main")
    return result


def main(argv: list[str] | None = None) -> None:
    """``astilbe fusion-summary``: writes M_main and M_long of every arm and the judgements."""
    parser = argparse.ArgumentParser(
        prog="astilbe fusion-summary",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--selected", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("applied", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    dev = json.loads(args.selected.read_text(encoding="utf-8"))
    found = metrics_of([json.loads(path.read_text(encoding="utf-8")) for path in args.applied])
    result = {"arms": found, "weights": {arm: [dev[arm]["lambda"], dev[arm]["mu"]] for arm in found}}
    result["judgements"] = judgements(found, dev)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    for arm, value in found.items():
        print(f"{arm:8s} M_main {value['M_main']:.4f} M_long {value['M_long']:.4f}", flush=True)
    print(json.dumps(result["judgements"]), flush=True)


if __name__ == "__main__":
    main()
