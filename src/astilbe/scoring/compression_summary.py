"""Compression on the test sets: M_main and M_long of each arm against the uncompressed model.

    astilbe compression-summary --baseline FUSION-TEST.json --out TEST.json COMPRESSED.json ...

Each COMPRESSED.json is ``astilbe compress`` on one test set, named ``LENGTH-TASK`` by its file name
(``LENGTH-TASK.json``, or ``PREFIX-LENGTH-TASK.json`` with one prefix). The uncompressed values are those
of the ``multi`` arm in the output of ``astilbe fusion-summary``, from the same stored vectors. Wording
fixed before the run: a drop of at most 0.005 on both M_main and M_long is "the same", at most 0.01 on
both is "nearly kept". TEST.json must not exist.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

MAIN, LONG = 11, 5
SAME, NEARLY = 0.005, 0.01


def per_arm(paths: list[Path]) -> dict[str, dict[str, float]]:
    """``{arm: {LENGTH-TASK: nDCG@10}}`` from the per-set files."""
    found: dict[str, dict[str, float]] = {}
    for path in paths:
        name = path.stem if path.stem[:1].isdigit() else path.stem.split("-", 1)[1]
        for arm, value in json.loads(path.read_text(encoding="utf-8")).items():
            found.setdefault(arm, {})[name] = float(value["ndcg@10"])
    return found


def averages(values: dict[str, float]) -> dict[str, float]:
    """M_main and M_long of one arm.

    Raises:
        SystemExit: when the sets are not exactly eleven at 512 and five at 8,192.
    """
    main = [v for name, v in values.items() if name.startswith("512-")]
    long = [v for name, v in values.items() if name.startswith("8192-")]
    if (len(main), len(long)) != (MAIN, LONG):
        raise SystemExit(f"{len(main)} sets at 512 and {len(long)} at 8192")
    return {"M_main": sum(main) / MAIN, "M_long": sum(long) / LONG}


def wording(drops: dict[str, float]) -> str:
    """The word for the larger of the two drops: "same", "nearly kept" or "below"."""
    worst = max(drops.values())
    return "same" if worst <= SAME else "nearly kept" if worst <= NEARLY else "below"


def main(argv: list[str] | None = None) -> None:
    """``astilbe compression-summary``: writes M_main, M_long and the drops of each arm."""
    parser = argparse.ArgumentParser(
        prog="astilbe compression-summary",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("compressed", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    base = json.loads(args.baseline.read_text(encoding="utf-8"))["arms"]["multi"]
    result: dict[str, Any] = {"none": {"M_main": base["M_main"], "M_long": base["M_long"]}}
    for arm, values in per_arm(args.compressed).items():
        found = averages(values)
        drops = {metric: base[metric] - found[metric] for metric in ("M_main", "M_long")}
        result[arm] = {**found, "drops": drops, "wording": wording(drops), "tasks": values}
        line = f"{arm:7s} M_main {found['M_main']:.4f} M_long {found['M_long']:.4f} {result[arm]['wording']}"
        print(line, flush=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
