"""Retrieval sets as directories of corpus.jsonl, queries.jsonl and qrels.jsonl.

    astilbe sets export --task MultiLongDocRetrieval --split dev --out SETS/mldr-dev
    astilbe sets merge --out SETS/dev-mixed dev-ft7=SETS/dev-ft7 dev-jagov=SETS/dev-jagov mldr=SETS/mldr-dev
    astilbe sets documents --parquet TRAIN.parquet --count 150000 --seed 42 --out SETS/train-docs

``export`` writes one split of a Japanese MTEB retrieval task in the layout of muscari's selection
sets, so every tool reads one format. ``merge`` joins several sets into one corpus: ids get the name
of their set as a prefix, and a query stays relevant only to the documents of its own set. The output
directory must not exist. ``documents`` writes a corpus without queries: distinct positive and negative
texts of the training parquet, shuffled with the seed, the first ``count`` of them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

Qrels = dict[str, dict[str, int]]


def rows(path: Path) -> list[dict[str, Any]]:
    """The JSON objects of a jsonl file, skipping empty lines.

    Lines end at ``\n`` only: ``str.splitlines`` would also cut at U+2028 and the like, which JSON
    written without ASCII escaping keeps inside strings.
    """
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def read_set(directory: Path) -> tuple[dict[str, str], dict[str, str], Qrels]:
    """Corpus texts, the queries that have a relevant document, and the qrels, read as the selection score reads them."""
    corpus = {}
    for row in rows(directory / "corpus.jsonl"):
        title = str(row.get("title") or "").strip()
        corpus[str(row["id"])] = f"{title} {row['text']}" if title else str(row["text"])

    qrels: Qrels = {}
    for row in rows(directory / "qrels.jsonl"):
        qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = int(row["score"])

    queries = {}
    for row in rows(directory / "queries.jsonl"):
        if any(score > 0 for score in qrels.get(str(row["id"]), {}).values()):
            queries[str(row["id"])] = str(row["text"])

    return corpus, queries, qrels


def write_set(directory: Path, corpus: list[dict[str, str]], queries: dict[str, str], qrels: Qrels) -> None:
    """Write a set; ``corpus`` rows have ``id``, ``text`` and optionally ``title``."""
    directory.mkdir(parents=True)
    lines = [json.dumps(row, ensure_ascii=False) for row in corpus]
    (directory / "corpus.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = [json.dumps({"id": key, "text": text}, ensure_ascii=False) for key, text in queries.items()]
    (directory / "queries.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = [
        json.dumps({"query-id": query, "corpus-id": document, "score": score})
        for query, documents in qrels.items()
        for document, score in documents.items()
    ]
    (directory / "qrels.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def task_split(name: str, split: str) -> tuple[list[dict[str, str]], dict[str, str], Qrels]:
    """Corpus rows, queries and qrels of one split of a Japanese MTEB retrieval task.

    Raises:
        ValueError: when the task has more or fewer than one Japanese subset.
    """
    import mteb  # only needed here, and not installed where the tools are tested

    task: Any = mteb.get_tasks(tasks=[name], languages=["jpn"])[0]
    task.load_data()
    if len(task.dataset) != 1:
        raise ValueError(f"{name} has the subsets {list(task.dataset)}, expected one")
    data = next(iter(task.dataset.values()))[split]

    corpus = [
        {"id": str(row["id"]), "title": str(row.get("title") or ""), "text": str(row["text"])} for row in data["corpus"]
    ]
    queries = {str(row["id"]): str(row["text"]) for row in data["queries"]}
    qrels = {
        str(query): {str(doc): int(score) for doc, score in docs.items()}
        for query, docs in data["relevant_docs"].items()
    }
    return corpus, queries, qrels


def training_documents(parquet: Path, count: int, seed: int) -> list[dict[str, str]]:
    """``count`` distinct documents of the training parquet (positives and negatives), in a seeded order.

    Raises:
        ValueError: when the parquet has fewer distinct documents than ``count``.
    """
    import random

    import pyarrow.parquet as pq

    table = pq.read_table(parquet, columns=["pos", "neg"]).to_pydict()
    texts = sorted({*table["pos"], *(text for negatives in table["neg"] for text in negatives)})
    if len(texts) < count:
        raise ValueError(f"{len(texts)} distinct documents, {count} asked for")
    random.Random(seed).shuffle(texts)
    return [{"id": f"t{index}", "text": text} for index, text in enumerate(texts[:count])]


def merged(parts: dict[str, Path]) -> tuple[list[dict[str, str]], dict[str, str], Qrels]:
    """Several sets as one: ``name/id`` for every id, the qrels of each set kept as they are."""
    corpus: list[dict[str, str]] = []
    queries: dict[str, str] = {}
    qrels: Qrels = {}
    for name, directory in parts.items():
        texts, part_queries, part_qrels = read_set(directory)
        corpus.extend({"id": f"{name}/{key}", "text": text} for key, text in texts.items())
        queries.update({f"{name}/{key}": text for key, text in part_queries.items()})
        for query in part_queries:
            qrels[f"{name}/{query}"] = {f"{name}/{doc}": score for doc, score in part_qrels[query].items()}

    return corpus, queries, qrels


def main(argv: list[str] | None = None) -> None:
    """``astilbe sets``: ``export``, ``merge`` or ``documents``."""
    parser = argparse.ArgumentParser(
        prog="astilbe sets",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("--task", required=True)
    export.add_argument("--split", required=True)
    export.add_argument("--out", type=Path, required=True)
    merge = commands.add_parser("merge")
    merge.add_argument("--out", type=Path, required=True)
    merge.add_argument("parts", nargs="+", help="NAME=DIRECTORY")
    documents = commands.add_parser("documents")
    documents.add_argument("--parquet", type=Path, required=True)
    documents.add_argument("--count", type=int, required=True)
    documents.add_argument("--seed", type=int, default=42)
    documents.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")

    if args.command == "export":
        corpus, queries, qrels = task_split(args.task, args.split)
    elif args.command == "documents":
        corpus, queries, qrels = training_documents(args.parquet, args.count, args.seed), {}, {}
    else:
        corpus, queries, qrels = merged({part.split("=", 1)[0]: Path(part.split("=", 1)[1]) for part in args.parts})
    write_set(args.out, corpus, queries, qrels)
    print(f"{args.out}: {len(corpus)} documents, {len(queries)} queries", flush=True)


if __name__ == "__main__":
    main()
