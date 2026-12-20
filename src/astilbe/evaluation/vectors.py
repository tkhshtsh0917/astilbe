"""Vectors per document of a multi-vector model on the JMTEB-lite corpora, and the index size they imply.

A document is what MTEB gives the model: its title and text joined, with the document prompt before it, cut at
``--length`` tokens. The count is the number of tokens the tokenizer makes of it; ``--check N`` encodes the
first N documents of each corpus with the model and records how many vectors it really keeps, so that the
tokens the model drops (padding, special tokens) are known. Results go to RESULT.json, which must not exist.

    astilbe vectors --model DIR --length 512 --tasks T [T ...] --check 64 --out RESULT.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, median
from typing import Any

import mteb
import torch
from sentence_transformers import MultiVectorEncoder


def corpora(name: str) -> list[tuple[str, list[str]]]:
    """``(split, documents)`` for each evaluated split of a task, restricted to Japanese as JMTEB-lite."""
    task = mteb.get_tasks(tasks=[name], languages=["jpn"])[0]
    task.load_data()
    dataset: Any = task.dataset  # filled by load_data
    found = []
    for subset, splits in dataset.items():
        for split in task.eval_splits:
            corpus = splits[split]["corpus"]
            texts = [(str(row.get("title") or "") + " " + str(row["text"])).strip() for row in corpus]
            found.append((f"{subset}/{split}", texts))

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


def main(argv: list[str] | None = None) -> None:
    """``astilbe vectors``: writes the token counts per document of each corpus and the vectors kept on a sample."""
    parser = argparse.ArgumentParser(
        prog="astilbe vectors",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--check", type=int, default=64)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    model = MultiVectorEncoder(args.model, device="cuda" if torch.cuda.is_available() else "cpu")
    backbone: Any = model[0]
    backbone.document_length = args.length
    dimension = model.get_embedding_dimension() if hasattr(model, "get_embedding_dimension") else None
    result: dict[str, Any] = {"model": args.model, "length": args.length, "dimension": dimension, "tasks": {}}

    for name in args.tasks:
        for split, texts in corpora(name):
            tokens = counts(model, texts, args.length)
            sample = model.encode_document(texts[: args.check], batch_size=8)
            kept = [len(vectors) for vectors in sample]
            result["tasks"][f"{name}/{split}"] = {
                **summary(tokens),
                "check": {"docs": len(kept), "tokens": sum(tokens[: len(kept)]), "vectors": sum(kept)},
            }
            print(name, split, result["tasks"][f"{name}/{split}"], flush=True)

    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
