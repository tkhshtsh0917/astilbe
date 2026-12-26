"""A copy of a Stanford ColBERT checkpoint that Sentence Transformers loads as one.

    astilbe stanford-copy SOURCE_DIR OUT_DIR

The copy names the architecture ``HF_ColBERT`` in its config.json. A Stanford ColBERT checkpoint whose
config.json says ``BertModel`` (JaColBERTv2.5) is otherwise read by Sentence Transformers as a bare
transformer with a new random projection, without its markers, query expansion and lengths. OUT_DIR must
not exist.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def stanford_copy(source: Path, out: Path) -> None:
    """Copies ``source`` to ``out`` with ``architectures`` set to ``["HF_ColBERT"]`` in config.json.

    Raises:
        FileExistsError: when ``out`` exists.
    """
    if out.exists():
        raise FileExistsError(out)

    shutil.copytree(source, out, symlinks=False)
    config_path = out / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["architectures"] = ["HF_ColBERT"]
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    """``astilbe stanford-copy``: copies SOURCE_DIR to OUT_DIR with the architecture renamed."""
    parser = argparse.ArgumentParser(
        prog="astilbe stanford-copy",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)

    stanford_copy(args.source, args.out)
