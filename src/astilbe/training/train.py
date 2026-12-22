"""Train a multi-vector model, or a dense model on the same rows with the same recipe.

    astilbe train --kind multi --data TRAIN.parquet --batch-size 32 --doc-length 512 \\
        --teacher-temperature 4 --seed 42 --out DIR [--save-steps 2348,4695] [--stop-at N] [--rows N]

Without ``--teacher-temperature`` the loss is the contrastive term alone; with it, the KL divergence
to the teacher's scores at that temperature is added. ``--contrastive-weight W`` multiplies the
contrastive term; at 0 the KL term is the whole loss. Prompts are given per column, the only way
Sentence Transformers 6.3 applies them in training. Before training the run writes what it built to
DIR/setup.txt: the modules, the prompts and the tokens of the first query and positive. Models are
saved under DIR/step-N at the listed steps and under DIR/final; a multi-vector model is saved with
documents cut at 512 tokens and queries at 256 for evaluation. With ``--stop-at N`` the run ends after
step N while the learning-rate schedule stays the one of the full run. DIR must not exist.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from sentence_transformers import (
    MultiVectorEncoder,
    MultiVectorEncoderTrainer,
    MultiVectorEncoderTrainingArguments,
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.base.sampler import BatchSamplers
from torch import nn
from transformers import set_seed

from astilbe.training.losses import DenseContrastiveDistill, MultiVectorContrastiveDistill
from astilbe.training.rows import DOCUMENT_COLUMNS, training_rows
from astilbe.training.saving import Encoder, SaveAtSteps, StopAt, save

QUERY_PROMPT = "検索クエリ: "
DOCUMENT_PROMPT = "検索文書: "
QUERY_TRAIN_LENGTH = 128


def build(
    kind: str,
    name: str,
    teacher_temperature: float | None,
    doc_length: int,
    contrastive_weight: float = 1.0,
) -> tuple[Encoder, nn.Module]:
    """The model, with the prompts set and saved, and its loss."""
    prompts = {"query": QUERY_PROMPT, "document": DOCUMENT_PROMPT}
    weights = {"distill_weight": 0.0} if teacher_temperature is None else {"teacher_temperature": teacher_temperature}
    weights["contrastive_weight"] = contrastive_weight
    if kind == "multi":
        multi = MultiVectorEncoder(name, prompts=prompts, model_kwargs={"dtype": "float32"})
        return multi, MultiVectorContrastiveDistill(multi, scale=1.0, **weights)

    dense = SentenceTransformer(name, prompts=prompts, model_kwargs={"dtype": "float32"})
    dense.max_seq_length = doc_length
    return dense, DenseContrastiveDistill(dense, scale=20.0, **weights)


def arguments(args: argparse.Namespace, steps: int):  # type: ignore[no-untyped-def]
    """The training arguments shared by both kinds, with what differs between them."""
    shared = {
        "output_dir": str(args.out / "trainer"),
        "max_steps": steps,
        "per_device_train_batch_size": args.batch_size,
        "learning_rate": 2e-5,
        "warmup_steps": 0.05,
        "lr_scheduler_type": "linear",
        "max_grad_norm": 1.0,
        "bf16": args.bf16,
        "activation_checkpointing": True,
        "batch_sampler": BatchSamplers.NO_DUPLICATES,
        "prompts": {"query": QUERY_PROMPT, **{column: DOCUMENT_PROMPT for column in DOCUMENT_COLUMNS}},
        "logging_steps": args.logging_steps,
        "save_strategy": "no",
        "report_to": "none",
        "seed": args.seed,
        "dataloader_drop_last": True,
    }
    if args.kind == "dense":
        return SentenceTransformerTrainingArguments(**shared)

    return MultiVectorEncoderTrainingArguments(
        **shared,
        learning_rate_mapping={r"\.1\.linear\.": 1e-4},
        max_length={"query": QUERY_TRAIN_LENGTH, "document": args.doc_length},
    )


def describe(model: Encoder, trainer, out: Path) -> None:  # type: ignore[no-untyped-def]
    """Writes the modules, prompts and the tokens of the first query and positive to out/setup.txt."""
    batch = next(iter(trainer.get_train_dataloader()))
    tokenizer: Any = model[0].tokenizer
    lines = [str(model), f"model.prompts: {model.prompts}"]
    for column in ("query", "positive"):
        ids = batch[f"{column}_input_ids"][0].tolist()
        lines.append(f"{column}: {len(ids)} tokens: {tokenizer.convert_ids_to_tokens(ids)[:24]}")

    lines.append(f"label of row 0: {batch['label'][0].tolist()}")
    (out / "setup.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def parser() -> argparse.ArgumentParser:
    """The options of ``astilbe train``."""
    found = argparse.ArgumentParser(
        prog="astilbe train",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    found.add_argument("--kind", choices=["multi", "dense"], required=True)
    found.add_argument("--teacher-temperature", type=float, help="add the KL term at this temperature")
    found.add_argument("--contrastive-weight", type=float, default=1.0, help="weight of the contrastive term")
    found.add_argument("--data", type=Path, required=True)
    found.add_argument("--rows", type=int, help="rows to read after shuffling (default: all)")
    found.add_argument("--batch-size", type=int, required=True)
    found.add_argument("--doc-length", type=int, required=True)
    found.add_argument("--seed", type=int, required=True)
    found.add_argument("--out", type=Path, required=True)
    found.add_argument("--save-steps", default="", help="comma-separated steps to save the model at")
    found.add_argument("--model", default="cl-nagoya/ruri-v3-pt-310m")
    found.add_argument("--logging-steps", type=int, default=50)
    found.add_argument("--no-bf16", dest="bf16", action="store_false")
    found.add_argument("--stop-at", type=int, help="end after this step, keeping the full run's schedule")
    found.add_argument("--save-initial", action="store_true", help="also save the model before training, as step-0")
    return found


def main(argv: list[str] | None = None) -> None:
    """``astilbe train``: trains, saves the listed steps and the final model, and writes the log."""
    options = parser()
    args = options.parse_args(argv)
    if not (math.isfinite(args.contrastive_weight) and args.contrastive_weight >= 0):
        options.error("--contrastive-weight must be a finite number that is not negative")
    if args.contrastive_weight == 0 and args.teacher_temperature is None:
        options.error("--contrastive-weight 0 needs --teacher-temperature: no loss would be left")

    args.out.mkdir(parents=True, exist_ok=False)
    set_seed(args.seed)  # before the model is built, so that the projection's initial values follow the seed
    model, loss = build(args.kind, args.model, args.teacher_temperature, args.doc_length, args.contrastive_weight)
    dataset = training_rows(args.data, args.rows, args.seed)
    steps = len(dataset) // args.batch_size

    trainer_class = MultiVectorEncoderTrainer if args.kind == "multi" else SentenceTransformerTrainer
    save_steps = {int(step) for step in args.save_steps.split(",") if step}
    trainer = trainer_class(
        model=model,  # type: ignore[arg-type]  # the class above matches the kind of the model
        args=arguments(args, steps),
        train_dataset=dataset,
        loss=loss,
        callbacks=[SaveAtSteps(model, args.out, save_steps)] + ([StopAt(args.stop_at)] if args.stop_at else []),
    )
    describe(model, trainer, args.out)
    if args.save_initial:
        save(model, args.out / "step-0")

    trainer.train()
    save(model, args.out / "final")
    (args.out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1), encoding="utf-8")
    print(json.dumps({"steps": trainer.state.global_step, "rows": len(dataset)}), flush=True)


if __name__ == "__main__":
    main()
