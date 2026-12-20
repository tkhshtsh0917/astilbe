"""The ``astilbe`` command: one subcommand per step of training, selection, evaluation and scoring.

    astilbe <subcommand> [options]
    astilbe <subcommand> --help

Each subcommand's module is imported only when it runs, so a step that needs an optional extra
(``eval``, ``fusion`` or ``phrases``) does not make the others need it.
"""

from __future__ import annotations

import importlib
import sys

COMMANDS = {
    "train": ("astilbe.training.train", "main", "train a multi-vector or dense model"),
    "selection-score": ("astilbe.evaluation.selection", "main", "S on the two selection sets"),
    "choose-loss": ("astilbe.training.choose", "main_loss", "the loss chosen from the pilot runs"),
    "choose-checkpoint": ("astilbe.training.choose", "main_checkpoint", "the checkpoint chosen by S"),
    "jmteb": ("astilbe.evaluation.jmteb", "main", "JMTEB-lite with MTEB, task by task"),
    "jmteb-summary": ("astilbe.evaluation.summary", "main", "the table and means of JMTEB-lite runs"),
    "jmteb-long": ("astilbe.evaluation.summary_long", "main", "the mean of the five long sets"),
    "stanford-copy": ("astilbe.evaluation.stanford", "main", "a Stanford ColBERT checkpoint that loads as one"),
    "vectors": ("astilbe.evaluation.vectors", "main", "vectors per document and index size"),
    "sets": ("astilbe.scoring.sets", "main", "retrieval sets as files: export, merge, documents"),
    "parts": ("astilbe.scoring.parts", "main", "one part of a merged set"),
    "encode": ("astilbe.scoring.encode", "main", "encode a set and store the vectors"),
    "score": ("astilbe.scoring.score", "main", "score matrices from a store"),
    "scoring-check": ("astilbe.scoring.check", "main", "stored scores against the MTEB values"),
    "fuse": ("astilbe.scoring.fuse", "main", "fusion weights: select on dev sets, apply on test sets"),
    "fusion-summary": ("astilbe.scoring.fusion_summary", "main", "fusion on the test sets"),
    "compress": ("astilbe.scoring.compress", "main", "compressed document vectors scored by MaxSim"),
    "compression-summary": ("astilbe.scoring.compression_summary", "main", "compression on the test sets"),
}


EXTRAS = {"mteb": "eval", "muscari": "fusion", "fugashi": "phrases", "unidic_lite": "phrases"}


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
