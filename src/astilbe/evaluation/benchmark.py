"""Run MTEB tasks on one model, one after the other, and append each result to runs.jsonl.

    astilbe mteb --model NAME --kind multi --tasks NanoNQRetrieval SciFact --results DIR
    astilbe mteb --model NAME --kind multi --benchmark jmteb-lite --document-length 512 --results DIR

A multi-vector model is loaded as a Sentence Transformers ``MultiVectorEncoder`` and searched with MaxSim over the
whole corpus; a dense model is loaded through MTEB's own entry for it, or as it is from a local directory. Documents
are read at ``--document-length`` tokens; the query side keeps the model's own settings, which are recorded. ``--languages``
restricts tasks with several languages (codes such as ``jpn``); a benchmark brings its own. A task already in
runs.jsonl for the same model, revision, kind, length and languages is skipped, so the command can be run again.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mteb
import sentence_transformers
import torch
import transformers

from astilbe.device import device_name
from astilbe.evaluation.loading import load_dense, load_multi
from astilbe.evaluation.presets import PRESETS

ASKED = ("model", "revision", "kind", "document_length", "cut_only", "languages")


def main_scores(result: Any) -> dict[str, dict[str, float]]:
    """``{split: {subset: main_score}}`` of the one task in an MTEB result."""
    scores = result.task_results[0].scores

    return {
        split: {str(entry["hf_subset"]): round(float(entry["main_score"]), 5) for entry in entries}
        for split, entries in scores.items()
    }


def finished(runs: Path, asked: dict[str, Any]) -> set[str]:
    """The tasks runs.jsonl already holds for a model read in the same way."""
    if not runs.exists():
        return set()

    rows = [json.loads(line) for line in runs.read_text(encoding="utf-8").split("\n") if line.strip()]
    return {row["task"] for row in rows if all(row.get(key) == value for key, value in asked.items())}


def loaded(args: argparse.Namespace) -> tuple[Any, dict[str, Any]]:
    """The model as MTEB takes it, and the settings it is read with."""
    if args.kind == "dense":
        return load_dense(args.model, args.revision, args.document_length)

    model, settings = load_multi(args.model, args.revision, args.document_length, args.trust_remote_code, args.cut_only)
    if args.corpus_chunk_size:
        from mteb.models.sentence_transformer_wrapper import MultiVectorWrapper

        model = MultiVectorWrapper(model, corpus_chunk_size=args.corpus_chunk_size)
        settings["corpus_chunk_size"] = args.corpus_chunk_size
    return model, settings


def description(model: Any, settings: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """What every line of runs.jsonl records about the run."""
    module = model.model if hasattr(model, "model") else model
    return {
        **{key: getattr(args, key) for key in ASKED},
        "batch_size": args.batch_size,
        "settings": settings,
        "dtypes": sorted({str(parameter.dtype) for parameter in module.parameters()}),
        "versions": {
            "mteb": mteb.__version__,
            "sentence_transformers": sentence_transformers.__version__,
            "transformers": transformers.__version__,
            "torch": torch.__version__,
        },
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else device_name(),
    }


def run_task(model: Any, name: str, languages: Sequence[str] | None, batch_size: int) -> dict[str, dict[str, float]]:
    """The main scores of one task."""
    tasks = mteb.get_tasks(tasks=[name], languages=list(languages) if languages else None)
    return main_scores(mteb.evaluate(model, tasks, cache=None, encode_kwargs={"batch_size": batch_size}))


def parser() -> argparse.ArgumentParser:
    """The options of ``astilbe mteb``."""
    found = argparse.ArgumentParser(
        prog="astilbe mteb",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    found.add_argument("--model", required=True, help="Hub id or directory")
    found.add_argument("--kind", choices=["multi", "dense"], default="multi")
    found.add_argument("--revision")
    chosen = found.add_mutually_exclusive_group(required=True)
    chosen.add_argument("--tasks", nargs="+", help="names of MTEB tasks")
    chosen.add_argument("--benchmark", choices=sorted(PRESETS), help="a named list of tasks")
    found.add_argument("--languages", nargs="+", help="restrict tasks with several languages, for example jpn")
    found.add_argument("--document-length", type=int, default=512, help="tokens read of a document (default: 512)")
    found.add_argument("--batch-size", type=int, default=32)
    found.add_argument("--corpus-chunk-size", type=int, help="documents per chunk of the multi-vector search")
    found.add_argument("--trust-remote-code", action="store_true", help="run the model's own code (multi only)")
    found.add_argument("--cut-only", action="store_true", help="keep a model's own shorter document length (multi)")
    found.add_argument("--results", type=Path, required=True, help="folder of runs.jsonl")
    return found


def main(argv: list[str] | None = None) -> None:
    """``astilbe mteb``: runs the tasks not yet in runs.jsonl and appends each result."""
    options = parser()
    args = options.parse_args(argv)
    if args.kind == "dense" and (args.trust_remote_code or args.cut_only or args.corpus_chunk_size):
        options.error("--trust-remote-code, --cut-only and --corpus-chunk-size are for --kind multi")
    preset = PRESETS[args.benchmark] if args.benchmark else None
    tasks = preset.tasks if preset else args.tasks
    args.languages = args.languages or (list(preset.languages) if preset else None)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.results.mkdir(parents=True, exist_ok=True)
    runs = args.results / "runs.jsonl"
    done = finished(runs, {key: getattr(args, key) for key in ASKED})
    model, settings = loaded(args)
    common = description(model, settings, args)
    print(json.dumps(common, ensure_ascii=False, default=str), flush=True)

    for task in tasks:
        if task in done:
            print(f"{task}: done before", flush=True)
            continue
        start = time.time()
        scores = run_task(model, task, args.languages, args.batch_size)
        row = common | {"task": task, "seconds": round(time.time() - start), "main_score": scores}
        with runs.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        print(f"{task}: {scores} in {row['seconds']} s", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
