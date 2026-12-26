"""Summarize runs of ``astilbe mteb`` into one table, and print the means of groups of tasks.

    astilbe mteb-summary RUNS.jsonl [RUNS.jsonl ...] [--group web=TaskA,TaskB]
    astilbe mteb-summary RUNS.jsonl [RUNS.jsonl ...] --benchmark jmteb-lite

The score of a task is its test split, or its only split when it has no test split, on its one subset. A column is a model, or a model
at a length when the files hold several. A mean is given when every task of its group is there. A benchmark names
the order of its tasks and its groups.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from astilbe.evaluation.presets import PRESETS


def task_score(main_score: dict[str, dict[str, float]]) -> float:
    """The test split's score, or the only split's, on the one subset.

    Raises:
        ValueError: when there are several splits without a test split, or when the split has several subsets.
    """
    if "test" not in main_score and len(main_score) != 1:
        raise ValueError(f"which split to use of {', '.join(main_score)}?")
    split = "test" if "test" in main_score else next(iter(main_score))
    if len(main_score[split]) != 1:
        raise ValueError(f"split {split} has several subsets: {', '.join(main_score[split])}; run them one by one")

    return next(iter(main_score[split].values()))


def load(paths: list[Path], skip: set[str]) -> dict[str, dict[str, float]]:
    """``{model: {task: score}}`` from the runs files, in the order the models first appear.

    Raises:
        ValueError: when a model has the same task twice at one length.
    """
    rows = [json.loads(line) for path in paths for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    rows = [row for row in rows if row["model"] not in skip]
    several = len({row["document_length"] for row in rows}) > 1

    table: dict[str, dict[str, float]] = {}
    for row in rows:
        name = f"{row['model']} ({row['document_length']})" if several else row["model"]
        scores = table.setdefault(name, {})
        if row["task"] in scores:
            raise ValueError(f"{name} has {row['task']} twice")
        scores[row["task"]] = task_score(row["main_score"])

    return table


def mean(scores: dict[str, float], tasks: tuple[str, ...] | list[str]) -> float | None:
    """Mean over ``tasks``, or None when one of them is missing."""
    if any(task not in scores for task in tasks):
        return None

    return sum(scores[task] for task in tasks) / len(tasks)


def group(text: str) -> tuple[str, tuple[str, ...]]:
    """``LABEL=TASK,TASK`` as a label and its tasks."""
    label, _, tasks = text.partition("=")
    if not label or not tasks:
        raise argparse.ArgumentTypeError(f"{text!r} is not LABEL=TASK,TASK")

    return label, tuple(tasks.split(","))


def lines(table: dict[str, dict[str, float]], tasks: list[str], groups: dict[str, tuple[str, ...]]) -> list[str]:
    """The table in Markdown: one row per task, then one per group."""
    found = ["| task | " + " | ".join(table) + " |", "| --- |" + " ---: |" * len(table)]
    for task in tasks:
        cells = [f"{scores[task]:.4f}" if task in scores else "-" for scores in table.values()]
        found.append(f"| {task} | " + " | ".join(cells) + " |")

    for label, members in groups.items():
        means = [mean(scores, members) for scores in table.values()]
        found.append(f"| {label} | " + " | ".join("-" if value is None else f"{value:.4f}" for value in means) + " |")

    return found


def main(argv: list[str] | None = None) -> None:
    """``astilbe mteb-summary``: prints the table of tasks and the means."""
    parser = argparse.ArgumentParser(
        prog="astilbe mteb-summary",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--benchmark", choices=sorted(PRESETS))
    parser.add_argument("--group", type=group, action="append", default=[], help="LABEL=TASK,TASK; can be repeated")
    parser.add_argument("--skip", nargs="*", default=[], help="models to leave out")
    args = parser.parse_args(argv)

    table = load(args.runs, set(args.skip))
    present = list(dict.fromkeys(task for scores in table.values() for task in scores))
    preset = PRESETS[args.benchmark] if args.benchmark else None
    order = [task for task in preset.tasks if task in present] if preset else []
    tasks = order + [task for task in present if task not in order]
    groups = (preset.groups if preset else {"all": tuple(present)}) | dict(args.group)
    print("\n".join(lines(table, tasks, groups)))


if __name__ == "__main__":
    main()
