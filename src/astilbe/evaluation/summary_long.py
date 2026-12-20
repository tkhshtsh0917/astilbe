"""Average the five long sets (M_long) from runs.jsonl files of ``astilbe jmteb`` run at 8,192 tokens.

    astilbe jmteb-long RUNS.jsonl [RUNS.jsonl ...]

The split rule is the one of ``astilbe jmteb-summary`` (test split, or the only split).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from astilbe.evaluation import summary

LONG = [
    "JaqketRetrievalLite",
    "NLPJournalTitleIntroRetrieval.V2",
    "NLPJournalAbsIntroRetrieval.V2",
    "NLPJournalAbsArticleRetrieval.V2",
    "MultiLongDocRetrieval",
]


def main(argv: list[str] | None = None) -> None:
    """``astilbe jmteb-long``: prints the five long sets and their mean."""
    parser = argparse.ArgumentParser(
        prog="astilbe jmteb-long",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args(argv)

    table = summary.load(args.runs, set())
    names = list(table)
    print("| task | " + " | ".join(names) + " |")
    print("| --- |" + " ---: |" * len(names))
    for task in LONG:
        cells = [f"{table[name][task]:.5f}" if task in table[name] else "-" for name in names]
        print(f"| {task} | " + " | ".join(cells) + " |")

    cells = []
    for name in names:
        value = summary.mean(table[name], LONG)
        cells.append("-" if value is None else f"{value:.4f}")
    print("| long 5 | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
