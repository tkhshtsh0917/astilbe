"""Training on a tiny model: the loss terms, the saves, the stop and the rows."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from sentence_transformers import MultiVectorEncoder
from sentence_transformers.multi_vector_encoder.data_collator import MultiVectorEncoderDataCollator
from sentence_transformers.multi_vector_encoder.losses import (
    MultiVectorDistillKLDivLoss,
    MultiVectorMultipleNegativesRankingLoss,
)

from astilbe.training import train
from astilbe.training.losses import MultiVectorContrastiveDistill
from astilbe.training.rows import DOCUMENT_COLUMNS, training_rows

COLUMNS = ["query", *DOCUMENT_COLUMNS]


def run(tiny: dict[str, Path], out: Path, *extra: str) -> list[dict]:
    """Trains the tiny encoder on 32 rows in batches of 4 and returns the log."""
    train.main(
        [
            "--kind",
            "multi",
            "--model",
            str(tiny["encoder"]),
            "--data",
            str(tiny["rows"]),
            "--batch-size",
            "4",
            "--doc-length",
            "32",
            "--seed",
            "42",
            "--logging-steps",
            "1",
            "--no-bf16",
            "--out",
            str(out),
            *extra,
        ]
    )
    return json.loads((out / "log_history.json").read_text())


def test_saves_where_asked_and_with_evaluation_lengths(tiny: dict[str, Path], tmp_path: Path) -> None:
    log = run(tiny, tmp_path / "run", "--teacher-temperature", "4", "--save-steps", "2,5", "--save-initial")

    assert [entry["step"] for entry in log if "loss" in entry] == list(range(1, 9))
    assert all(entry["distill"] > 0 for entry in log if "loss" in entry)
    for name in ("step-0", "step-2", "step-5", "final"):
        model = MultiVectorEncoder(str(tmp_path / "run" / name))
        assert (model[0].query_length, model[0].document_length) == (256, 512)
        assert model.prompts["query"] == train.QUERY_PROMPT


def test_without_temperature_the_distillation_term_is_off(tiny: dict[str, Path], tmp_path: Path) -> None:
    log = run(tiny, tmp_path / "run")

    steps = [entry for entry in log if "loss" in entry]
    assert steps and all("distill" not in entry for entry in steps)
    assert all(entry["loss"] == pytest.approx(entry["contrastive"], abs=1e-3) for entry in steps)


def test_contrastive_weight_zero_trains_on_the_teacher_alone(tiny: dict[str, Path], tmp_path: Path) -> None:
    log = run(tiny, tmp_path / "run", "--teacher-temperature", "4", "--contrastive-weight", "0")

    steps = [entry for entry in log if "loss" in entry]
    assert steps and all(entry["contrastive"] == 0 and entry["distill"] > 0 for entry in steps)
    assert all(entry["loss"] == pytest.approx(entry["distill"], abs=1e-3) for entry in steps)


def test_a_dense_model_trains_on_the_teacher_alone_too(tiny: dict[str, Path], tmp_path: Path) -> None:
    log = run(tiny, tmp_path / "run", "--kind", "dense", "--teacher-temperature", "4", "--contrastive-weight", "0")

    steps = [entry for entry in log if "loss" in entry]
    assert steps and all(entry["contrastive"] == 0 and entry["distill"] > 0 for entry in steps)


@pytest.mark.parametrize("extra", [("--contrastive-weight", weight) for weight in ("0", "-1", "nan", "inf")])
def test_a_contrastive_weight_that_cannot_train_is_refused(
    tiny: dict[str, Path], tmp_path: Path, extra: tuple[str, ...]
) -> None:
    temperature = () if extra[1] == "0" else ("--teacher-temperature", "4")
    with pytest.raises(SystemExit):
        run(tiny, tmp_path / "run", *temperature, *extra)
    assert not (tmp_path / "run").exists()


def test_stop_at_keeps_the_schedule_of_the_full_run(tiny: dict[str, Path], tmp_path: Path) -> None:
    full = run(tiny, tmp_path / "full", "--teacher-temperature", "4")
    stopped = run(tiny, tmp_path / "stopped", "--teacher-temperature", "4", "--stop-at", "3")

    rates = [entry["learning_rate"] for entry in stopped if "loss" in entry]
    assert len(rates) == 3
    assert rates == [entry["learning_rate"] for entry in full if "loss" in entry][:3]


def test_an_existing_output_is_not_overwritten(tiny: dict[str, Path], tmp_path: Path) -> None:
    (tmp_path / "run").mkdir()
    with pytest.raises(FileExistsError):
        run(tiny, tmp_path / "run")


def test_rows_are_shuffled_by_the_seed_and_carry_the_teacher_scores(tiny: dict[str, Path]) -> None:
    first, again, other = (training_rows(tiny["rows"], 8, seed) for seed in (42, 42, 43))

    assert first["query"] == again["query"] and first["query"] != other["query"]
    assert first.column_names == [*COLUMNS, "label"]
    assert all(len(label) == 5 and label[0] == 2.0 for label in first["label"])


def test_terms_equal_the_built_in_losses(tiny: dict[str, Path]) -> None:
    model = MultiVectorEncoder(str(tiny["encoder"]), device="cpu").eval()  # the collated batch stays on the CPU
    rows = training_rows(tiny["rows"], 6, 0)
    prompts = {"query": train.QUERY_PROMPT, **{name: train.DOCUMENT_PROMPT for name in DOCUMENT_COLUMNS}}
    collator = MultiVectorEncoderDataCollator(
        preprocess_fn=model.preprocess,
        prompts=prompts,
        max_length={"query": 24, "document": 40},
    )
    batch = collator([rows[i] for i in range(6)])
    labels = batch.pop("label")
    features = [
        {key[len(name) + 1 :]: value for key, value in batch.items() if key.startswith(name + "_")} for name in COLUMNS
    ]

    with torch.no_grad():
        ours = MultiVectorContrastiveDistill(model, teacher_temperature=4.0)(features, labels)
        contrastive = MultiVectorMultipleNegativesRankingLoss(model)(features, None)
        distill = MultiVectorDistillKLDivLoss(model, teacher_temperature=4.0)(features, labels)
        weighted = MultiVectorContrastiveDistill(model, teacher_temperature=4.0, contrastive_weight=0.25)(
            features, labels
        )

    assert float(ours["contrastive"]) == pytest.approx(float(contrastive), rel=1e-5)
    assert float(ours["distill"]) == pytest.approx(float(distill), rel=1e-5)
    assert float(weighted["contrastive"]) == pytest.approx(0.25 * float(contrastive), rel=1e-5)
    assert float(weighted["distill"]) == float(ours["distill"])
