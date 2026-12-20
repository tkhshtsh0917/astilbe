"""Run JMTEB-lite (v1) on one model with MTEB, task by task, and append each result to runs.jsonl.

    astilbe jmteb --name lightonai/mLateOn --kind multi --revision REV --results DIR [--tasks T ...]

Tasks are restricted to Japanese, as the benchmark JMTEB-lite(v1) of MTEB does. A multi-vector model is
loaded as a Sentence Transformers ``MultiVectorEncoder`` and searched with MaxSim over the whole corpus; a
dense model is loaded through MTEB's own entry for it, or as it is from a local directory. Documents are
read at ``--length`` tokens; the query side keeps the model's own settings, which are recorded. A task
already in runs.jsonl for the same model and length is skipped, so the command can be run again.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import mteb
import sentence_transformers
import torch
import transformers

from astilbe.evaluation.loading import load_dense, load_multi

LITE = [
    "JaqketRetrievalLite",
    "MrTyDiJaRetrievalLite",
    "JaGovFaqsRetrieval",
    "NLPJournalTitleAbsRetrieval.V2",
    "NLPJournalTitleIntroRetrieval.V2",
    "NLPJournalAbsIntroRetrieval.V2",
    "NLPJournalAbsArticleRetrieval.V2",
    "JaCWIRRetrievalLite",
    "MIRACLJaRetrievalLite",
    "MintakaRetrieval",
    "MultiLongDocRetrieval",
    "ESCIReranking",
    "JQaRARerankingLite",
    "JaCWIRRerankingLite",
    "MIRACLReranking",
    "MultiLongDocReranking",
]


def main_scores(result: Any) -> dict[str, list[float]]:
    """``{split: [main_score of each subset]}`` of the one task in an MTEB result."""
    scores = result.task_results[0].scores

    return {split: [round(float(entry["main_score"]), 5) for entry in entries] for split, entries in scores.items()}


def main(argv: list[str] | None = None) -> None:
    """``astilbe jmteb``: runs the tasks not yet in runs.jsonl and appends each result."""
    parser = argparse.ArgumentParser(
        prog="astilbe jmteb",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--name", required=True)
    parser.add_argument("--kind", choices=["multi", "dense"], required=True)
    parser.add_argument("--revision")
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--tasks", nargs="+", default=LITE)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--corpus-chunk-size", type=int, help="documents per chunk of the multi-vector search")
    parser.add_argument("--trust-remote-code", action="store_true", help="run the model's own code (multi only)")
    parser.add_argument("--cut-only", action="store_true", help="keep a model's own shorter document length (multi)")
    args = parser.parse_args(argv)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.results.mkdir(parents=True, exist_ok=True)
    runs = args.results / "runs.jsonl"
    done = set()
    if runs.exists():
        for line in runs.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["name"] == args.name and row["length"] == args.length:
                done.add(row["task"])

    if args.kind == "multi":
        model, settings = load_multi(args.name, args.revision, args.length, args.trust_remote_code, args.cut_only)
    else:
        model, settings = load_dense(args.name, args.revision, args.length)
    if args.kind == "multi" and args.corpus_chunk_size:
        from mteb.models.sentence_transformer_wrapper import MultiVectorWrapper

        model = MultiVectorWrapper(model, corpus_chunk_size=args.corpus_chunk_size)
        settings["corpus_chunk_size"] = args.corpus_chunk_size
    module = model.model if hasattr(model, "model") else model
    dtypes = sorted({str(parameter.dtype) for parameter in module.parameters()})
    common = {
        "name": args.name,
        "kind": args.kind,
        "revision": args.revision,
        "length": args.length,
        "batch_size": args.batch_size,
        "settings": settings,
        "dtypes": dtypes,
        "versions": {
            "mteb": mteb.__version__,
            "sentence_transformers": sentence_transformers.__version__,
            "transformers": transformers.__version__,
            "torch": torch.__version__,
        },
        "device": torch.cuda.get_device_name(0),
    }
    print(json.dumps(common, ensure_ascii=False, default=str), flush=True)

    for task_name in args.tasks:
        if task_name in done:
            print(f"{task_name}: done before", flush=True)
            continue
        start = time.time()
        result = mteb.evaluate(
            model,
            mteb.get_tasks(tasks=[task_name], languages=["jpn"]),
            cache=None,
            encode_kwargs={"batch_size": args.batch_size},
        )
        row = common | {"task": task_name, "seconds": round(time.time() - start), "main_score": main_scores(result)}
        with runs.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        print(f"{task_name}: {row['main_score']} in {row['seconds']} s", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
