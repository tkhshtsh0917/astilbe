"""Train a multi-vector model from an encoder, or a dense model on the same rows.

    astilbe train --model ENCODER --data-files TRAIN.parquet --out-dir DIR \\
        --query-prompt "query: " --document-prompt "passage: " \\
        --teacher-temperature 4 --contrastive-weight 0

The loss has two terms, computed from one forward pass. The contrastive term scores a row's positive against every
other document of the batch. With ``--teacher-temperature`` the KL divergence between the model's scores of the row's
own documents and a teacher's scores, divided by that temperature, is added; the scores come from the training file.
``--contrastive-weight 0`` trains on the teacher's scores alone.

Before training the run writes what it built to DIR/setup.txt: the modules, the prompts and the tokens of the first
query and positive. Models are saved under DIR/step-N at ``--save-steps`` and under DIR/final, and the log of the
losses in DIR/log_history.json. Training autocasts to bfloat16 where the device can, else it runs in float32. With ``--stop-at N`` the run ends after step N while the learning-rate schedule stays
the one of the full run. DIR must not exist.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from datasets import Dataset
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
from transformers.utils import is_torch_bf16_gpu_available

from astilbe.training import options
from astilbe.training.losses import DenseContrastiveDistill, MultiVectorContrastiveDistill
from astilbe.training.rows import training_rows
from astilbe.training.saving import Encoder, SaveAtSteps, StopAt, save


def build(args: argparse.Namespace) -> tuple[Encoder, nn.Module]:
    """The model, with its prompts set, and its loss."""
    weights = {
        "scale": options.SCALES[args.kind] if args.scale is None else args.scale,
        "distill_weight": 0.0 if args.teacher_temperature is None else args.distill_weight,
        "teacher_temperature": 1.0 if args.teacher_temperature is None else args.teacher_temperature,
        "contrastive_weight": args.contrastive_weight,
    }
    given: dict[str, Any] = {"prompts": options.prompts(args), "model_kwargs": {"dtype": "float32"}}
    if args.kind == "multi":
        multi = MultiVectorEncoder(args.model, **given)
        return multi, MultiVectorContrastiveDistill(multi, **weights)

    dense = SentenceTransformer(args.model, **given)
    dense.max_seq_length = args.document_length
    return dense, DenseContrastiveDistill(dense, **weights)


def arguments(args: argparse.Namespace, model: Encoder, documents: list[str], steps: int):  # type: ignore[no-untyped-def]
    """The training arguments shared by both kinds, with what differs between them."""
    prompts = {"query": model.prompts.get("query") or ""}
    prompts |= {column: model.prompts.get("document") or "" for column in documents}
    shared = {
        "output_dir": str(args.out_dir / "trainer"),
        "max_steps": steps,
        "per_device_train_batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "warmup_steps": args.warmup_ratio,
        "lr_scheduler_type": "linear",
        "max_grad_norm": 1.0,
        "bf16": args.bf16 and is_torch_bf16_gpu_available(),
        "activation_checkpointing": True,
        "batch_sampler": BatchSamplers.NO_DUPLICATES,
        "prompts": prompts,
        "logging_steps": args.logging_steps,
        "logging_nan_inf_filter": False,  # a loss that is not finite is logged as it is
        "save_strategy": "no",
        "report_to": "none",
        "seed": args.seed,
        "dataloader_drop_last": True,
    }
    if args.kind == "dense":
        return SentenceTransformerTrainingArguments(**shared)

    return MultiVectorEncoderTrainingArguments(
        **shared,
        learning_rate_mapping={r"\.1\.linear\.": args.projection_learning_rate},
        max_length={"query": args.query_length, "document": args.document_length},
    )


def describe(model: Encoder, trainer: Any, out: Path) -> None:
    """Writes the modules, prompts and the tokens of the first query and positive to out/setup.txt."""
    batch = next(iter(trainer.get_train_dataloader()))
    tokenizer: Any = model[0].tokenizer
    lines = [str(model), f"model.prompts: {model.prompts}"]
    for column in ("query", "positive"):
        ids = batch[f"{column}_input_ids"][0].tolist()
        lines.append(f"{column}: {len(ids)} tokens: {tokenizer.convert_ids_to_tokens(ids)[:24]}")
    if "label" in batch:
        lines.append(f"label of row 0: {batch['label'][0].tolist()}")

    (out / "setup.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def trainer_for(args: argparse.Namespace, model: Encoder, loss: nn.Module, dataset: Dataset, steps: int) -> Any:
    """The trainer of the kind of model, with the saves and the stop."""
    documents = [name for name in dataset.column_names if name not in ("query", "label")]
    callbacks: list[Any] = [SaveAtSteps(model, args.out_dir, set(args.save_steps), options.saved_lengths(args))]
    if args.stop_at:
        callbacks.append(StopAt(args.stop_at))

    trainer_class: Any = MultiVectorEncoderTrainer if args.kind == "multi" else SentenceTransformerTrainer
    return trainer_class(
        model=model,
        args=arguments(args, model, documents, steps),
        train_dataset=dataset,
        loss=loss,
        callbacks=callbacks,
    )


def main(argv: list[str] | None = None) -> None:
    """``astilbe train``: trains, saves the listed steps and the final model, and writes the log."""
    parser = options.build_parser(str(__doc__))
    args = parser.parse_args(argv)
    options.check(parser, args)
    if args.out_dir.exists():
        raise FileExistsError(args.out_dir)

    dataset = training_rows(args.data_files, options.columns(args), args.negatives, args.rows, args.seed)
    steps = args.max_steps or len(dataset) // args.batch_size
    options.check_steps(parser, args, steps)
    set_seed(args.seed)  # before the model is built, so that the projection's initial values follow the seed
    model, loss = build(args)
    args.out_dir.mkdir(parents=True)
    trainer = trainer_for(args, model, loss, dataset, steps)
    describe(model, trainer, args.out_dir)

    lengths = options.saved_lengths(args)
    if args.save_initial:
        save(model, args.out_dir / "step-0", lengths)
    trainer.train()
    save(model, args.out_dir / "final", lengths)

    log = json.dumps(trainer.state.log_history, indent=1)
    (args.out_dir / "log_history.json").write_text(log, encoding="utf-8")
    print(json.dumps({"steps": trainer.state.global_step, "rows": len(dataset)}), flush=True)


if __name__ == "__main__":
    main()
