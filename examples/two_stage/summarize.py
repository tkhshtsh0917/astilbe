"""How many candidates each first stage needs, from the results of first_stages.py on several sets.

    python summarize.py --out SUMMARY.json RESULTS/*.json

The loss of a first stage on a set is its nDCG@10 minus that of exact scoring, and 0 where it is higher. A number of
candidates is enough when the mean loss is at least -0.005 over all sets and over the sets of 10,000 documents or
more. The interval holds 95% of 2,000 values of the second mean, each from queries drawn again within every set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

LINE = -0.005
LARGE = 10_000
DRAWS = 2000


def interval(differences: list[np.ndarray], name: str) -> list[float]:
    """The 95% interval of the mean loss over sets; the draws are fixed by ``name``."""
    seed = hashlib.sha256(name.encode()).digest()[:8]
    random = np.random.default_rng(int.from_bytes(seed, "big"))
    means = np.zeros(DRAWS)
    for values in differences:
        drawn = [values[random.integers(0, len(values), len(values))].mean() for _ in range(DRAWS)]
        means += np.minimum(drawn, 0) / len(differences)

    return [float(bound) for bound in np.percentile(means, [2.5, 97.5])]


def judged(name: str, results: list[dict[str, Any]]) -> dict[str, Any]:
    """The values of one first stage at one number of candidates over the sets."""
    values = {one["set"]: np.array(one["values"][name]) for one in results}
    differences = {one["set"]: values[one["set"]] - np.array(one["values"]["exact"]) for one in results}
    losses = {task: min(float(found.mean()), 0.0) for task, found in differences.items()}
    large = [one["set"] for one in results if one["documents"] >= LARGE]
    loss, large_loss = float(np.mean(list(losses.values()))), float(np.mean([losses[task] for task in large]))
    return {
        "ndcg@10": float(np.mean([found.mean() for found in values.values()])),
        "loss": loss,
        "loss_large": large_loss,
        "loss_large_interval": interval([differences[task] for task in large], name),
        "enough": loss >= LINE and large_loss >= LINE,
        "sets": {task: float(found.mean()) for task, found in values.items()},
    }


def main() -> None:
    """Writes the summary and prints one line per first stage and number of candidates."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")

    results = [json.loads(path.read_text(encoding="utf-8")) for path in args.results]
    names = [name for name in results[0]["values"] if all(name in one["values"] for one in results)]
    summary = {name: judged(name, results) for name in names}
    args.out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    for name, found in summary.items():
        low, high = found["loss_large_interval"]
        losses = f"{found['loss']:+.4f} all, {found['loss_large']:+.4f} large [{low:+.4f}, {high:+.4f}]"
        print(f"{name}: {found['ndcg@10']:.4f}, {losses}{', enough' if found['enough'] else ''}")


if __name__ == "__main__":
    main()
