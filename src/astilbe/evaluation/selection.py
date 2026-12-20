"""The selection value S: nDCG@10 on the selection sets dev-ft7 and dev-jagov, and their mean.

    astilbe selection-score --kind multi|dense --model DIR --sets SETS_DIR --out RESULT.json [--max-queries N]

SETS_DIR holds the two sets made by the muscari-ja data steps (corpus.jsonl, queries.jsonl, qrels.jsonl
each). A multi-vector model reads documents up to 512 tokens and queries up to 256; a dense model reads
both up to 512. Every query is scored against the whole corpus, by MaxSim for a multi-vector model and by cosine for a dense one. nDCG@10 is computed as muscari
computes it (graded gains from the qrels, documents scoring 0 or less not relevant). RESULT.json must
not exist.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from sentence_transformers import MultiVectorEncoder, SentenceTransformer
from sentence_transformers.util.similarity import maxsim
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

SETS = ["dev-ft7", "dev-jagov"]
DEPTH = 10


def read_set(directory: Path) -> tuple[dict[str, str], dict[str, str], dict[str, dict[str, int]]]:
    """Corpus, queries with a relevant document, and qrels of one set in the MTEB layout."""
    corpus = {}
    for line in (directory / "corpus.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        title = str(row.get("title") or "").strip()
        corpus[str(row["id"])] = f"{title} {row['text']}" if title else str(row["text"])

    qrels: dict[str, dict[str, int]] = {}
    for line in (directory / "qrels.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = int(row["score"])

    queries = {}
    for line in (directory / "queries.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if any(score > 0 for score in qrels.get(str(row["id"]), {}).values()):
            queries[str(row["id"])] = str(row["text"])

    return corpus, queries, qrels


def ndcg(ranked: list[str], relevance: dict[str, int], k: int = DEPTH) -> float:
    """nDCG@k with graded gains, as ``muscari.evaluation.retrieval_data.retrieval_metrics``."""
    gains = sorted((score for score in relevance.values() if score > 0), reverse=True)
    dcg = sum(max(relevance.get(doc, 0), 0) / math.log2(rank + 2) for rank, doc in enumerate(ranked[:k]))
    ideal = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(gains[:k]))
    return dcg / ideal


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
        block_ids = torch.cat(scores, dim=1).float().topk(DEPTH, dim=1).indices.cpu()
        best_ids.append(positions[block_ids])

    return torch.cat(best_ids)


def rank(kind: str, model, corpus: dict[str, str], queries: dict[str, str]) -> list[list[str]]:  # type: ignore[no-untyped-def]
    """The top document ids of each query, in the order of ``queries``."""
    doc_ids = list(corpus)
    tensors = {} if kind == "multi" else {"convert_to_tensor": True}
    documents = model.encode_document(list(corpus.values()), batch_size=32, **tensors)
    encoded = model.encode_query(list(queries.values()), batch_size=32, **tensors)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if kind == "multi":
        ids = top_multi(encoded, documents, device)
    else:
        scores = torch.nn.functional.normalize(encoded, dim=-1) @ torch.nn.functional.normalize(documents, dim=-1).T
        ids = scores.float().topk(DEPTH, dim=1).indices.cpu()

    return [[doc_ids[i] for i in row] for row in ids.tolist()]


def main(argv: list[str] | None = None) -> None:
    """``astilbe selection-score``: writes S and the nDCG@10 of each selection set."""
    parser = argparse.ArgumentParser(
        prog="astilbe selection-score",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--kind", choices=["multi", "dense"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--sets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-queries", type=int, help="first N queries of each set, for a quick check only")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model: MultiVectorEncoder | SentenceTransformer
    if args.kind == "multi":
        model = MultiVectorEncoder(args.model, device=device, model_kwargs={"dtype": torch.float32})
        backbone: Any = model[0]
        backbone.document_length, backbone.query_length = 512, 256
    else:
        model = SentenceTransformer(args.model, device=device, model_kwargs={"dtype": torch.float32})
        model.max_seq_length = 512

    result: dict[str, object] = {"model": args.model, "kind": args.kind, "prompts": model.prompts}
    for name in SETS:
        start = time.time()
        corpus, queries, qrels = read_set(args.sets / name)
        if args.max_queries:
            queries = dict(list(queries.items())[: args.max_queries])
        ranked = rank(args.kind, model, corpus, queries)
        values = [ndcg(ids, qrels[query_id]) for ids, query_id in zip(ranked, queries, strict=True)]
        result[name] = {
            "ndcg@10": sum(values) / len(values),
            "queries": len(values),
            "seconds": round(time.time() - start),
        }
        print(name, result[name], flush=True)

    result["S"] = sum(result[name]["ndcg@10"] for name in SETS) / len(SETS)  # type: ignore[index]
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("S", result["S"], flush=True)


if __name__ == "__main__":
    main()
