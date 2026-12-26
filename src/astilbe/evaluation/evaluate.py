"""nDCG@10 of a model, or of scores computed before, on retrieval sets of your own.

    astilbe evaluate --model DIR --sets SETS/dev-a SETS/dev-b --out RESULT.json
    astilbe evaluate --scores SCORES.npy --sets SETS/dev-a --out RESULT.json

A set is a directory of corpus.jsonl, queries.jsonl and qrels.jsonl (``astilbe.scoring.sets``). Every query is scored
against the whole corpus: by MaxSim for a multi-vector model, by cosine for a dense one. A multi-vector model reads
documents and queries at its own lengths unless ``--document-length`` and ``--query-length`` say otherwise; a dense
model has one length, ``--document-length``. ``--scores`` takes the matrix ``astilbe score`` wrote for the one set.
A model is read as the kind it was saved as, or not at all.
RESULT.json holds nDCG@10 per set (graded gains from the qrels, a judged score of 0 or less not relevant), the value
of each query, and the mean over the sets. It must not exist.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from sentence_transformers import MultiVectorEncoder, SentenceTransformer
from sentence_transformers.util.similarity import maxsim
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from astilbe.device import device_name
from astilbe.kinds import check_kind
from astilbe.lengths import read_at
from astilbe.scoring import matrices, metrics
from astilbe.scoring.sets import Qrels, read_set

DEPTH = 10


def padded(vectors: list[Tensor], device: torch.device) -> tuple[Tensor, Tensor]:
    """Token vectors of several texts padded into one tensor, with the mask of real tokens."""
    lengths = torch.tensor([len(vector) for vector in vectors])
    batch = pad_sequence([vector.to(device) for vector in vectors], batch_first=True)
    mask = torch.arange(batch.size(1))[None, :] < lengths[:, None]
    return batch, mask.to(device)


def top_multi(queries: list[Tensor], documents: list[Tensor], device: torch.device) -> Tensor:
    """Indices of the top documents of each query by MaxSim, over the whole corpus, in blocks."""
    # Documents sorted by length into blocks of 512, padded once and kept on the device.
    order = sorted(range(len(documents)), key=lambda i: len(documents[i]))
    blocks = [padded([documents[i] for i in order[start : start + 512]], device) for start in range(0, len(order), 512)]
    positions = torch.tensor(order)

    best_ids = []
    for start in range(0, len(queries), 32):
        query_block, query_mask = padded(queries[start : start + 32], device)
        scores = [maxsim(query_block, doc_block, a_mask=query_mask, b_mask=doc_mask) for doc_block, doc_mask in blocks]
        block_ids = torch.cat(scores, dim=1).float().topk(min(DEPTH, len(documents)), dim=1).indices.cpu()
        best_ids.append(positions[block_ids])

    return torch.cat(best_ids)


def rank(kind: str, model: Any, corpus: dict[str, str], queries: dict[str, str], batch_size: int) -> list[list[str]]:
    """The top document ids of each query, in the order of ``queries``.

    Raises:
        ValueError: when the model gives vectors that are not finite.
    """
    doc_ids = list(corpus)
    tensors = {} if kind == "multi" else {"convert_to_tensor": True}
    documents = model.encode_document(list(corpus.values()), batch_size=batch_size, **tensors)
    encoded = model.encode_query(list(queries.values()), batch_size=batch_size, **tensors)
    if not all(bool(torch.isfinite(vector).all()) for side in (documents, encoded) for vector in side):
        raise ValueError("the model gives vectors that are not finite")
    if kind == "multi":
        ids = top_multi(encoded, documents, torch.device(device_name()))
    else:
        scores = torch.nn.functional.normalize(encoded, dim=-1) @ torch.nn.functional.normalize(documents, dim=-1).T
        ids = scores.float().topk(min(DEPTH, len(doc_ids)), dim=1).indices.cpu()

    return [[doc_ids[i] for i in row] for row in ids.tolist()]


def loaded(args: argparse.Namespace) -> MultiVectorEncoder | SentenceTransformer:
    """The model in float32, reading texts at the lengths asked for.

    Raises:
        SystemExit: when the model was saved as another kind.
    """
    check_kind(args.model, args.kind)
    options: dict[str, Any] = {"device": device_name(), "model_kwargs": {"dtype": torch.float32}}
    if args.kind == "dense":
        dense = SentenceTransformer(args.model, **options)
        if args.document_length:
            dense.max_seq_length = args.document_length
        return dense

    multi = MultiVectorEncoder(args.model, **options)
    backbone: Any = multi[0]
    if args.document_length:
        read_at(backbone, args.document_length)
    if args.query_length:
        backbone.query_length = args.query_length
    return multi


def lengths(kind: str, model: Any) -> dict[str, int | None]:
    """The tokens a model reads of a document and of a query."""
    if kind == "dense":
        limit = getattr(model[0], "max_seq_length", None)
        return {"document": limit, "query": limit}

    return {"document": model[0].document_length, "query": model[0].query_length}


def _judged(directory: Path) -> tuple[dict[str, str], dict[str, str], Qrels]:
    """A set that has something to evaluate.

    Raises:
        ValueError: when no query has a relevant document.
    """
    corpus, queries, qrels = read_set(directory)
    if not queries:
        raise ValueError(f"{directory} has no query with a relevant document")

    return corpus, queries, qrels


def of_model(model: Any, directory: Path, args: argparse.Namespace) -> dict[str, float]:
    """nDCG@10 of each query of one set under a model."""
    corpus, queries, qrels = _judged(directory)
    if args.max_queries:
        queries = dict(list(queries.items())[: args.max_queries])

    ranked = rank(args.kind, model, corpus, queries, args.batch_size)
    return {query: metrics.ndcg(ids, qrels[query]) for ids, query in zip(ranked, queries, strict=True)}


def of_scores(path: Path, directory: Path) -> dict[str, float]:
    """nDCG@10 of each query of one set under a score matrix.

    Raises:
        ValueError: when the matrix is of another set, or the set has no queries.
    """
    corpus, queries, qrels = _judged(directory)
    scores = matrices.load(path, corpus, queries)
    values = metrics.ndcg_per_query(scores, list(queries), list(corpus), qrels)
    return dict(zip(queries, values.tolist(), strict=True))


def parser() -> argparse.ArgumentParser:
    """The options of ``astilbe evaluate``."""
    found = argparse.ArgumentParser(
        prog="astilbe evaluate",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    source = found.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="Hub id or directory")
    source.add_argument("--scores", type=Path, help="matrix of astilbe score, for one set")
    found.add_argument("--kind", choices=["multi", "dense"], default="multi", help="as it was saved (default: multi)")
    found.add_argument("--sets", type=Path, nargs="+", required=True)
    found.add_argument("--document-length", type=int, help="tokens read of a document (default: the model's own)")
    found.add_argument("--query-length", type=int, help="tokens read of a query, multi only (default: the model's own)")
    found.add_argument("--batch-size", type=int, default=32)
    found.add_argument("--max-queries", type=int, help="first N queries of each set, for a quick look only")
    found.add_argument("--out", type=Path, required=True)
    return found


def main(argv: list[str] | None = None) -> None:
    """``astilbe evaluate``: writes nDCG@10 of each set and their mean."""
    options = parser()
    args = options.parse_args(argv)
    names = [directory.resolve().name for directory in args.sets]
    if len(set(names)) < len(names):
        options.error("two sets have the same folder name")
    if args.scores and len(names) > 1:
        options.error("--scores is the matrix of one set")
    if args.scores and (args.document_length or args.query_length or args.max_queries):
        options.error("the lengths and --max-queries are for --model")
    if args.kind == "dense" and args.query_length:
        options.error("a dense model has one length: --document-length")
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")

    torch.backends.cuda.matmul.allow_tf32 = False
    model = loaded(args) if args.model else None
    result: dict[str, Any] = {"model": args.model, "kind": args.kind} if model else {"scores": str(args.scores)}
    if model:
        result |= {"prompts": model.prompts, "lengths": lengths(args.kind, model), "max_queries": args.max_queries}

    result["sets"] = {}
    for name, directory in zip(names, args.sets, strict=True):
        start = time.time()
        values = of_model(model, directory, args) if model else of_scores(args.scores, directory)
        value = sum(values.values()) / len(values)
        seconds = round(time.time() - start)
        result["sets"][name] = {"ndcg@10": value, "queries": len(values), "seconds": seconds, "per_query": values}
        print(f"{name}: nDCG@10 {value:.4f}, {len(values)} queries, {seconds} s", flush=True)

    result["mean"] = sum(entry["ndcg@10"] for entry in result["sets"].values()) / len(names)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"mean: {result['mean']:.4f}", flush=True)


if __name__ == "__main__":
    main()
