"""Retrieval sets as directories of corpus.jsonl, queries.jsonl and qrels.jsonl.

    astilbe sets export --task SciFact --split test --out SETS/scifact
    astilbe sets merge --out SETS/both faq=SETS/faq wiki=SETS/wiki
    astilbe sets documents --data-files TRAIN.parquet --columns positive negatives --count 150000 --out SETS/train

``export`` writes one split of an MTEB retrieval task, restricted to ``--languages`` when it has several, so that
every command reads one format. ``merge`` joins several sets into one corpus: ids get the name of their set as a
prefix, and a query stays relevant only to the documents of its own set. ``documents`` writes a corpus without
queries: the distinct texts of the named columns of a training file (a column may hold a list of texts), shuffled
with the seed, the first ``count`` of them. The output directory must not exist.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from astilbe.data import read_columns

Qrels = dict[str, dict[str, int]]


def rows(path: Path) -> list[dict[str, Any]]:
    """The JSON objects of a jsonl file, skipping empty lines.

    Lines end at ``\n`` only: ``str.splitlines`` would also cut at U+2028 and the like, which JSON
    written without ASCII escaping keeps inside strings.
    """
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def _with(path: Path, keys: tuple[str, ...]) -> list[dict[str, Any]]:
    """The rows of a file that all have the given keys.

    Raises:
        ValueError: naming the row and what it lacks.
    """
    found = rows(path)
    for number, row in enumerate(found):
        if missing := [key for key in keys if key not in row]:
            raise ValueError(f"{path}: row {number} has no {', '.join(missing)}, only {', '.join(row)}")

    return found


def _unique(path: Path) -> list[dict[str, Any]]:
    """The rows of a file of texts, whose ids are all different.

    Raises:
        ValueError: naming an id that is there twice.
    """
    found = _with(path, ("id", "text"))
    seen: set[str] = set()
    for row in found:
        if str(row["id"]) in seen:
            raise ValueError(f"{path} has the id {row['id']} twice")
        seen.add(str(row["id"]))

    return found


def named(arguments: list[str]) -> dict[str, str]:
    """``NAME=VALUE`` arguments by name.

    Raises:
        SystemExit: when one has no name, or when a name is there twice.
    """
    found: dict[str, str] = {}
    for argument in arguments:
        name, _, value = argument.partition("=")
        if not name or not value:
            raise SystemExit(f"{argument!r} is not NAME=VALUE")
        if name in found:
            raise SystemExit(f"the name {name} is there twice")
        found[name] = value

    return found


def read_set(directory: Path) -> tuple[dict[str, str], dict[str, str], Qrels]:
    """Corpus texts (a title before its text), the queries that have a relevant document, and the qrels.

    Raises:
        ValueError: when a row lacks a key, when an id is there twice, or when a judged score is not a whole number.
    """
    corpus: dict[str, str] = {}
    for row in _unique(directory / "corpus.jsonl"):
        title = str(row.get("title") or "").strip()
        corpus[str(row["id"])] = f"{title} {row['text']}" if title else str(row["text"])

    qrels: Qrels = {}
    for row in _with(directory / "qrels.jsonl", ("query-id", "corpus-id", "score")):
        if float(row["score"]) != int(row["score"]):
            raise ValueError(f"{directory / 'qrels.jsonl'}: the score {row['score']} is not a whole number")
        qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = int(row["score"])

    queries: dict[str, str] = {}
    for row in _unique(directory / "queries.jsonl"):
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


def task_split(
    name: str, split: str, languages: list[str] | None
) -> tuple[list[dict[str, str]], dict[str, str], Qrels]:
    """Corpus rows, queries and qrels of one split of an MTEB retrieval task.

    Raises:
        ValueError: when the task has more than one subset in the languages asked for.
    """
    import mteb  # the ``eval`` extra; only needed here

    task: Any = mteb.get_tasks(tasks=[name], languages=languages)[0]
    task.load_data()
    if len(task.dataset) != 1:
        raise ValueError(f"{name} has the subsets {list(task.dataset)}: name one language with --languages")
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


def training_documents(files: list[Path], columns: list[str], count: int, seed: int) -> list[dict[str, str]]:
    """``count`` distinct texts of the named columns of training files, in a seeded order.

    Raises:
        ValueError: when the files have fewer distinct texts than ``count``.
    """
    table = read_columns(files, columns)
    cells = (cell for column in columns for cell in table[column])
    texts = sorted({text for cell in cells for text in ([cell] if isinstance(cell, str) else cell)})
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
        allow_abbrev=False,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", allow_abbrev=False)
    export.add_argument("--task", required=True)
    export.add_argument("--split", required=True)
    export.add_argument("--languages", nargs="+", help="restrict a task with several languages, for example jpn")
    export.add_argument("--out", type=Path, required=True)
    merge = commands.add_parser("merge", allow_abbrev=False)
    merge.add_argument("--out", type=Path, required=True)
    merge.add_argument("parts", nargs="+", help="NAME=DIRECTORY")
    documents = commands.add_parser("documents", allow_abbrev=False)
    documents.add_argument("--data-files", type=Path, nargs="+", required=True, help=".parquet, .jsonl or .csv files")
    documents.add_argument("--columns", nargs="+", required=True, help="columns with a text or a list of texts")
    documents.add_argument("--count", type=int, required=True)
    documents.add_argument("--seed", type=int, default=42)
    documents.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")

    if args.command == "export":
        corpus, queries, qrels = task_split(args.task, args.split, args.languages)
    elif args.command == "documents":
        corpus = training_documents(args.data_files, args.columns, args.count, args.seed)
        queries, qrels = {}, {}
    else:
        corpus, queries, qrels = merged({name: Path(path) for name, path in named(args.parts).items()})
    write_set(args.out, corpus, queries, qrels)
    print(f"{args.out}: {len(corpus)} documents, {len(queries)} queries", flush=True)


if __name__ == "__main__":
    main()
