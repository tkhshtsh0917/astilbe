"""The options of ``astilbe train``, and what follows from them."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from astilbe.training.rows import Columns

SCALES = {"multi": 1.0, "dense": 20.0}


def _add_data(parser: argparse.ArgumentParser) -> None:
    """The training files and their columns."""
    group = parser.add_argument_group("training data")
    group.add_argument("--data-files", type=Path, nargs="+", required=True, help=".parquet, .jsonl or .csv files")
    group.add_argument("--query-column", default="query", help="default: query")
    group.add_argument("--positive-column", default="positive", help="a relevant document (default: positive)")
    group.add_argument(
        "--negative-columns",
        nargs="*",
        default=["negatives"],
        help="a text or a list of texts per row (default: negatives)",
    )
    group.add_argument(
        "--positive-score-column", default="positive_score", help="teacher's score (default: positive_score)"
    )
    group.add_argument(
        "--negative-score-columns",
        nargs="*",
        default=["negative_scores"],
        help="in the order of the negatives (default: negative_scores)",
    )
    group.add_argument("--negatives", type=int, help="negatives used per row (default: those of the first row)")
    group.add_argument("--rows", type=int, help="rows used, after shuffling (default: all)")


def _add_model(parser: argparse.ArgumentParser) -> None:
    """The encoder, its prompts and its lengths."""
    group = parser.add_argument_group("model")
    group.add_argument("--model", required=True, help="encoder, or a model to train further: Hub id or directory")
    group.add_argument(
        "--kind", choices=["multi", "dense"], default="multi", help="dense: one vector per text (default: multi)"
    )
    group.add_argument("--query-prompt", help="text before each query (default: the model's own, else none)")
    group.add_argument("--document-prompt", help="text before each document (default: the model's own, else none)")
    group.add_argument(
        "--query-length", type=int, default=128, help="tokens read of a query in training, multi only (default: 128)"
    )
    group.add_argument(
        "--document-length", type=int, default=512, help="tokens read of a document in training (default: 512)"
    )
    group.add_argument(
        "--saved-query-length", type=int, help="query length of the saved model, multi only (default: as in training)"
    )
    group.add_argument(
        "--saved-document-length", type=int, help="document length of the saved model (default: as in training)"
    )


def _add_loss(parser: argparse.ArgumentParser) -> None:
    """The two terms of the loss."""
    group = parser.add_argument_group("loss")
    group.add_argument(
        "--teacher-temperature", type=float, help="add the KL divergence to the teacher's scores divided by this"
    )
    group.add_argument("--distill-weight", type=float, default=1.0, help="weight of the KL term (default: 1)")
    group.add_argument(
        "--contrastive-weight", type=float, default=1.0, help="weight of the contrastive term (default: 1)"
    )
    group.add_argument("--scale", type=float, help="factor on the model's scores (default: 1 for multi, 20 for dense)")


def _add_run(parser: argparse.ArgumentParser) -> None:
    """The optimisation, the saves and the output."""
    group = parser.add_argument_group("training")
    group.add_argument("--batch-size", type=int, default=32, help="rows per step (default: 32)")
    group.add_argument("--max-steps", type=int, help="steps of the run (default: one pass over the rows)")
    group.add_argument("--stop-at", type=int, help="end after this step, keeping the schedule of --max-steps")
    group.add_argument("--learning-rate", type=float, default=2e-5, help="default: 2e-5")
    group.add_argument(
        "--projection-learning-rate", type=float, default=1e-4, help="of the projection, multi only (default: 1e-4)"
    )
    group.add_argument(
        "--warmup-ratio", type=float, default=0.05, help="share of the steps with a rising rate (default: 0.05)"
    )
    group.add_argument(
        "--no-bf16", dest="bf16", action="store_false", help="float32 also where the device has bfloat16"
    )
    group.add_argument("--seed", type=int, default=42, help="default: 42")
    group.add_argument("--save-steps", type=int, nargs="*", default=[], help="steps to save the model at")
    group.add_argument("--save-initial", action="store_true", help="also save the model before training, as step-0")
    group.add_argument("--logging-steps", type=int, default=50, help="default: 50")
    group.add_argument("--out-dir", type=Path, required=True, help="must not exist")


def build_parser(description: str) -> argparse.ArgumentParser:
    """The options of ``astilbe train``."""
    parser = argparse.ArgumentParser(
        prog="astilbe train",
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    for add in (_add_model, _add_data, _add_loss, _add_run):
        add(parser)
    return parser


def check(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Stops with an error where the options leave nothing to train on."""
    for name in ("contrastive_weight", "distill_weight"):
        value = getattr(args, name)
        if not (math.isfinite(value) and value >= 0):
            parser.error(f"--{name.replace('_', '-')} must be a finite number that is not negative")
    distills = args.teacher_temperature is not None and args.distill_weight > 0
    if args.contrastive_weight == 0 and not distills:
        parser.error("--contrastive-weight 0 needs the KL term (--teacher-temperature): no loss would be left")

    if args.teacher_temperature is not None:
        if not (math.isfinite(args.teacher_temperature) and args.teacher_temperature > 0):
            parser.error("--teacher-temperature must be a finite number above 0")
    if args.negatives is not None and args.negatives < 0:
        parser.error("--negatives must not be negative")


def check_steps(parser: argparse.ArgumentParser, args: argparse.Namespace, steps: int) -> None:
    """Stops with an error where a run of ``steps`` steps would do nothing, or not what was asked for."""
    if steps < 1:
        parser.error("the files have fewer rows than one batch: lower --batch-size")
    last = min(steps, args.stop_at or steps)
    if missed := [step for step in args.save_steps if not 1 <= step <= last]:
        parser.error(f"--save-steps {' '.join(map(str, missed))}: the run ends after step {last}")


def columns(args: argparse.Namespace) -> Columns:
    """The columns to read; the scores only when the KL term is on."""
    if args.teacher_temperature is None:
        return Columns(args.query_column, args.positive_column, args.negative_columns)

    return Columns(
        args.query_column,
        args.positive_column,
        args.negative_columns,
        args.positive_score_column,
        args.negative_score_columns,
    )


def prompts(args: argparse.Namespace) -> dict[str, str] | None:
    """The prompts given, or None to keep the model's own."""
    given = {"query": args.query_prompt, "document": args.document_prompt}
    return {name: text for name, text in given.items() if text is not None} or None


def saved_lengths(args: argparse.Namespace) -> dict[str, int]:
    """The lengths the model is saved with, by the attribute of its transformer; a dense model has one."""
    document = args.saved_document_length or args.document_length
    if args.kind == "dense":
        return {"max_seq_length": document}

    return {"query_length": args.saved_query_length or args.query_length, "document_length": document}
