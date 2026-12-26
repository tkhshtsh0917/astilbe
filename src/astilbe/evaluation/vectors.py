"""Vectors per document of a multi-vector model, and the index size they imply.

    astilbe vectors --model DIR --document-length 512 --sets SETS/dev [SETS/other ...] --out RESULT.json
    astilbe vectors --model DIR --document-length 512 --tasks T [T ...] [--languages jpn] --out RESULT.json

A document is its title and text joined, with the document prompt before it, cut at ``--document-length`` tokens: of your own
sets, or of the corpora of MTEB tasks, as MTEB gives them to the model. The count is the number of tokens the
tokenizer makes of it; ``--check N`` encodes the first N documents of each corpus with the model and records how many
vectors it really keeps, so that the tokens the model drops (padding, special tokens) are known. Results go to
RESULT.json, which must not exist.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, median
from typing import Any

from sentence_transformers import MultiVectorEncoder

from astilbe.device import device_name
from astilbe.kinds import check_kind
from astilbe.lengths import read_at
from astilbe.scoring.sets import read_set


def corpora(name: str, languages: list[str] | None) -> dict[str, list[str]]:
    """``{task/subset/split: documents}`` for each evaluated split of an MTEB task."""
    import mteb  # the ``eval`` extra; not needed for sets of one's own

    task = mteb.get_tasks(tasks=[name], languages=languages)[0]
    task.load_data()
    dataset: Any = task.dataset  # filled by load_data
    found = {}
    for subset, splits in dataset.items():
        for split in task.eval_splits:
            corpus = splits[split]["corpus"]
            texts = [(str(row.get("title") or "") + " " + str(row["text"])).strip() for row in corpus]
            found[f"{name}/{subset}/{split}"] = texts

    return found


def counts(model: MultiVectorEncoder, texts: list[str], length: int) -> list[int]:
    """Tokens of each document with the document prompt, cut at ``length``."""
    prompt = model.prompts.get("document") or ""
    tokenizer: Any = model[0].tokenizer
    encoded = tokenizer([prompt + text for text in texts], truncation=True, max_length=length)
    return [len(ids) for ids in encoded["input_ids"]]


def summary(values: list[int]) -> dict[str, float]:
    """Mean, median, 95th percentile and maximum of the counts."""
    ordered = sorted(values)
    return {
        "docs": len(values), "mean": mean(values), "median": median(values),
        "p95": ordered[int(0.95 * (len(ordered) - 1))], "max": ordered[-1],
    }  # fmt: skip


def parser() -> argparse.ArgumentParser:
    """The options of ``astilbe vectors``."""
    found = argparse.ArgumentParser(
        prog="astilbe vectors",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    found.add_argument("--model", required=True)
    found.add_argument("--document-length", type=int, required=True, help="tokens read of a document")
    source = found.add_mutually_exclusive_group(required=True)
    source.add_argument("--sets", type=Path, nargs="+", help="directories of sets")
    source.add_argument("--tasks", nargs="+", help="names of MTEB tasks")
    found.add_argument("--languages", nargs="+", help="restrict tasks with several languages, for example jpn")
    found.add_argument("--check", type=int, default=64)
    found.add_argument("--out", type=Path, required=True)
    return found


def main(argv: list[str] | None = None) -> None:
    """``astilbe vectors``: writes the token counts per document of each corpus and the vectors kept on a sample."""
    args = parser().parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    check_kind(args.model, "multi")
    model = MultiVectorEncoder(args.model, device=device_name())
    backbone: Any = model[0]
    read_at(backbone, args.document_length)
    length: int = backbone.document_length
    result: dict[str, Any] = {
        "model": args.model, "document_length": length, "dimension": model.get_embedding_dimension(), "corpora": {},
    }  # fmt: skip

    found = {str(path): list(read_set(path)[0].values()) for path in args.sets or []}
    for name in args.tasks or []:
        found |= corpora(name, args.languages)
    for name, texts in found.items():
        tokens = counts(model, texts, length)
        kept = [len(vectors) for vectors in model.encode_document(texts[: args.check], batch_size=8)]
        checked = {"docs": len(kept), "tokens": sum(tokens[: len(kept)]), "vectors": sum(kept)}
        result["corpora"][name] = {**summary(tokens), "check": checked}
        print(name, result["corpora"][name], flush=True)

    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
