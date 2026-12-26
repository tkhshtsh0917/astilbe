"""The ``astilbe`` command: one subcommand per step of training, selection, evaluation and scoring.

    astilbe <subcommand> [options]
    astilbe <subcommand> --help

Each subcommand's module is imported only when it runs, so a step that needs an optional extra
(``eval`` or ``sparse``) does not make the others need it.
"""

from __future__ import annotations

import importlib
import sys

COMMANDS = {
    "train": ("astilbe.training.train", "main", "train a multi-vector or dense model"),
    "evaluate": ("astilbe.evaluation.evaluate", "main", "nDCG@10 on retrieval sets of your own"),
    "mteb": ("astilbe.evaluation.benchmark", "main", "MTEB tasks, one after the other"),
    "mteb-summary": ("astilbe.evaluation.summary", "main", "the table and the means of MTEB runs"),
    "stanford-copy": ("astilbe.evaluation.stanford", "main", "a Stanford ColBERT checkpoint that loads as one"),
    "vectors": ("astilbe.evaluation.vectors", "main", "vectors per document and index size"),
    "sets": ("astilbe.scoring.sets", "main", "retrieval sets as files: export, merge, documents"),
    "parts": ("astilbe.scoring.parts", "main", "one part of a merged set"),
    "encode": ("astilbe.scoring.encode", "main", "encode a set and store the vectors"),
    "score": ("astilbe.scoring.score", "main", "score matrices from a store"),
    "fuse": ("astilbe.scoring.fuse", "main", "fusion weights: select on dev sets, apply on test sets"),
    "pool": ("astilbe.scoring.pool", "main", "a store with fewer vectors per document"),
    "compress": ("astilbe.scoring.compress", "main", "smaller document vectors scored by MaxSim"),
}


EXTRAS = {"mteb": "eval", "muscari": "sparse"}


def usage() -> str:
    """The list of subcommands."""
    width = max(len(name) for name in COMMANDS)
    lines = [f"  {name:<{width}}  {text}" for name, (_, _, text) in COMMANDS.items()]
    return "usage: astilbe <subcommand> [options]\n\nsubcommands:\n" + "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """Runs the subcommand named by the first argument with the remaining ones."""
    arguments = sys.argv[1:] if argv is None else argv
    if not arguments or arguments[0] in ("-h", "--help"):
        print(usage())
        sys.exit(0 if arguments else 2)
    if arguments[0] not in COMMANDS:
        print(f"unknown subcommand: {arguments[0]}\n\n{usage()}", file=sys.stderr)
        sys.exit(2)

    module, function, _ = COMMANDS[arguments[0]]
    try:
        loaded = importlib.import_module(module)
    except ModuleNotFoundError as missing:
        extra = EXTRAS.get(str(missing.name), "")
        hint = f'; install it with pip install "astilbe[{extra}]"' if extra else ""
        print(f"astilbe {arguments[0]} needs the package {missing.name}{hint}", file=sys.stderr)
        sys.exit(2)

    getattr(loaded, function)(arguments[1:])


if __name__ == "__main__":
    main()
