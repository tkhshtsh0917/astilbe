"""Summarize JMTEB-lite runs into one table, and print the averages used in the comparisons.

    astilbe jmteb-summary RUNS.jsonl [RUNS.jsonl ...] [--skip NAME ...]

Reads runs.jsonl files written by ``astilbe jmteb``. The score of a task is its test split, or its only
split when it has no test split (MIRACLReranking has dev only).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

RETRIEVAL = [
    "JaqketRetrievalLite",
    "MrTyDiJaRetrievalLite",
    "JaGovFaqsRetrieval",
    "NLPJournalTitleAbsRetrieval.V2",
    "NLPJournalTitleIntroRetrieval.V2",
    "NLPJournalAbsIntroRetrieval.V2",
    "NLPJournalAbsArticleRetrieval.V2",
    "JaCWIRRetrievalLite",
    "MIRACLJaRetrievalLite",
    "MintakaRetrieval",
    "MultiLongDocRetrieval",
]
RERANKING = ["ESCIReranking", "JQaRARerankingLite", "JaCWIRRerankingLite", "MIRACLReranking", "MultiLongDocReranking"]


def task_score(main_score: dict[str, list[float]]) -> float:
    """The test split's score, or the only split's score; a task with subsets is not expected here.

    Raises:
        ValueError: when the split to use has more or fewer than one score.
    """
    split = "test" if "test" in main_score else next(iter(main_score))
    values = main_score[split]
    if len(values) != 1:
        raise ValueError(f"expected one score in split {split}, got {values}")

    return values[0]


def load(paths: list[Path], skip: set[str]) -> dict[str, dict[str, float]]:
    """``{model: {task: score}}`` from the runs files, in the order the models first appear.

    Raises:
        ValueError: when a model has the same task twice.
    """
    table: dict[str, dict[str, float]] = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["name"] in skip:
                continue
            scores = table.setdefault(row["name"], {})
            if row["task"] in scores:
                raise ValueError(f"{row['name']} has {row['task']} twice")
            scores[row["task"]] = task_score(row["main_score"])

    return table


def mean(scores: dict[str, float], tasks: list[str]) -> float | None:
    """Mean over ``tasks``, or None when one of them is missing."""
    if any(task not in scores for task in tasks):
        return None

    return sum(scores[task] for task in tasks) / len(tasks)


def main(argv: list[str] | None = None) -> None:
    """``astilbe jmteb-summary``: prints the table of tasks and the means."""
    parser = argparse.ArgumentParser(
        prog="astilbe jmteb-summary",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--skip", nargs="*", default=[])
    args = parser.parse_args(argv)

    table = load(args.runs, set(args.skip))
    names = list(table)
    print("| task | " + " | ".join(names) + " |")
    print("| --- |" + " ---: |" * len(names))
    for task in RETRIEVAL + RERANKING:
        cells = [f"{table[name][task]:.4f}" if task in table[name] else "-" for name in names]
        print(f"| {task} | " + " | ".join(cells) + " |")

    without_mintaka = [task for task in RETRIEVAL if task != "MintakaRetrieval"]
    for label, tasks in (
        ("retrieval 11", RETRIEVAL),
        ("retrieval 10 (no Mintaka)", without_mintaka),
        ("reranking 5", RERANKING),
        ("all 16", RETRIEVAL + RERANKING),
    ):
        cells = []
        for name in names:
            value = mean(table[name], tasks)
            cells.append("-" if value is None else f"{value:.4f}")
        print(f"| {label} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
