"""Training on a tiny model: the loss terms, the saves, the stop and what the options change."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from conftest import PROMPTS
from sentence_transformers import MultiVectorEncoder, SentenceTransformer
from sentence_transformers.multi_vector_encoder.data_collator import MultiVectorEncoderDataCollator
from sentence_transformers.multi_vector_encoder.losses import (
    MultiVectorDistillKLDivLoss,
    MultiVectorMultipleNegativesRankingLoss,
)
from transformers.utils import is_torch_bf16_gpu_available

from astilbe.training import saving, train
from astilbe.training.losses import MultiVectorContrastiveDistill
from astilbe.training.rows import Columns, training_rows

SCORES = Columns(positive_score="positive_score", negative_scores=["negative_scores"])
DOCUMENTS = ["positive", *(f"negative_{i}" for i in range(1, 5))]
GIVEN = ("--query-prompt", PROMPTS["query"], "--document-prompt", PROMPTS["document"])


def run(tiny: dict[str, Path], out: Path, *extra: str, prompts: tuple[str, ...] = GIVEN) -> list[dict]:
    """Trains the tiny encoder on 32 rows in batches of 4 and returns the log."""
    common = {
        "--model": tiny["encoder"],
        "--data-files": tiny["rows"],
        "--batch-size": 4,
        "--document-length": 32,
        "--logging-steps": 1,
        "--out-dir": out,
    }
    options = [str(part) for pair in common.items() for part in pair]
    train.main([*options, "--no-bf16", *prompts, *extra])
    return json.loads((out / "log_history.json").read_text())


def steps_of(log: list[dict]) -> list[dict]:
    """The entries of single steps."""
    return [entry for entry in log if "loss" in entry]


def test_saves_where_asked_with_the_lengths_and_prompts_asked_for(tiny: dict[str, Path], tmp_path: Path) -> None:
    lengths = ("--saved-query-length", "256", "--saved-document-length", "512")
    log = run(
        tiny, tmp_path / "run", "--teacher-temperature", "4", "--save-steps", "2", "5", "--save-initial", *lengths
    )

    assert [entry["step"] for entry in steps_of(log)] == list(range(1, 9))
    assert all(entry["distill"] > 0 for entry in steps_of(log))
    for name in ("step-0", "step-2", "step-5", "final"):
        model = MultiVectorEncoder(str(tmp_path / "run" / name))
        assert (model[0].query_length, model[0].document_length) == (256, 512)
        assert model.prompts == PROMPTS


def test_the_saved_lengths_are_those_of_training_unless_given(tiny: dict[str, Path], tmp_path: Path) -> None:
    run(tiny, tmp_path / "run", "--stop-at", "1", "--query-length", "24")
    model = MultiVectorEncoder(str(tmp_path / "run" / "final"))

    assert (model[0].query_length, model[0].document_length) == (24, 32)


def test_a_dense_model_is_saved_with_the_length_asked_for(tiny: dict[str, Path], tmp_path: Path) -> None:
    run(tiny, tmp_path / "run", "--kind", "dense", "--stop-at", "1", "--saved-document-length", "64")

    assert SentenceTransformer(str(tmp_path / "run" / "final")).max_seq_length == 64
    assert "[SEP]" in (tmp_path / "run" / "setup.txt").read_text()


def test_a_model_keeps_its_own_prompts_and_an_encoder_has_none(tiny: dict[str, Path], tmp_path: Path) -> None:
    run(tiny, tmp_path / "own", "--stop-at", "1", "--model", str(tiny["multi"]), prompts=())
    run(tiny, tmp_path / "none", "--stop-at", "1", prompts=())

    assert MultiVectorEncoder(str(tmp_path / "own" / "final")).prompts == PROMPTS
    tokens = {name: (tmp_path / name / "setup.txt").read_text().split("query: ")[-1] for name in ("own", "none")}
    assert "'q', 'u', 'e', 'r', 'y'" in tokens["own"] and "'q', 'u', 'e', 'r', 'y'" not in tokens["none"]


def test_without_temperature_the_teacher_is_not_needed(tiny: dict[str, Path], tmp_path: Path) -> None:
    log = run(tiny, tmp_path / "run", "--positive-score-column", "missing")

    assert steps_of(log) and all("distill" not in entry for entry in steps_of(log))
    assert all(entry["loss"] == pytest.approx(entry["contrastive"], abs=1e-3) for entry in steps_of(log))


@pytest.mark.parametrize("kind", ["multi", "dense"])
def test_contrastive_weight_zero_trains_on_the_teacher_alone(tiny: dict[str, Path], tmp_path: Path, kind: str) -> None:
    log = run(tiny, tmp_path / "run", "--kind", kind, "--teacher-temperature", "4", "--contrastive-weight", "0")

    assert steps_of(log) and all(entry["contrastive"] == 0 and entry["distill"] > 0 for entry in steps_of(log))
    assert all(entry["loss"] == pytest.approx(entry["distill"], abs=1e-3) for entry in steps_of(log))


@pytest.mark.parametrize(
    "extra",
    [
        ("--contrastive-weight", "0"),
        ("--contrastive-weight", "-1", "--teacher-temperature", "4"),
        ("--contrastive-weight", "nan", "--teacher-temperature", "4"),
        ("--contrastive-weight", "0", "--teacher-temperature", "4", "--distill-weight", "0"),
        ("--distill-weight", "inf", "--teacher-temperature", "4"),
    ],
)
def test_weights_that_cannot_train_are_refused(tiny: dict[str, Path], tmp_path: Path, extra: tuple[str, ...]) -> None:
    with pytest.raises(SystemExit):
        run(tiny, tmp_path / "run", *extra)
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize(
    "extra",
    [
        ("--teacher-temperature", "0"),
        ("--teacher-temperature", "-4"),
        ("--negatives", "-1"),
        ("--batch-size", "64"),
        ("--save-steps", "2", "9"),
        ("--stop-at", "3", "--save-steps", "4"),
    ],
)
def test_options_that_would_do_something_else_are_refused(
    tiny: dict[str, Path], tmp_path: Path, extra: tuple[str, ...]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        run(tiny, tmp_path / "run", *extra)
    assert stopped.value.code == 2 and not (tmp_path / "run").exists()


def test_a_diverged_model_is_not_saved(tiny: dict[str, Path], tmp_path: Path) -> None:
    model = MultiVectorEncoder(str(tiny["multi"]), device="cpu")
    with torch.no_grad():
        next(model.parameters())[0, 0] = float("nan")
    with pytest.raises(ValueError, match="training diverged"):
        saving.save(model, tmp_path / "model")
    assert not (tmp_path / "model").exists()


def test_stop_at_keeps_the_schedule_of_the_full_run(tiny: dict[str, Path], tmp_path: Path) -> None:
    full = run(tiny, tmp_path / "full")
    stopped = run(tiny, tmp_path / "stopped", "--stop-at", "3")

    rates = [entry["learning_rate"] for entry in steps_of(stopped)]
    assert len(rates) == 3
    assert rates == [entry["learning_rate"] for entry in steps_of(full)][:3]


def test_max_steps_can_pass_over_the_rows_again(tiny: dict[str, Path], tmp_path: Path) -> None:
    log = run(tiny, tmp_path / "run", "--rows", "8", "--max-steps", "5")

    assert [entry["step"] for entry in steps_of(log)] == [1, 2, 3, 4, 5]


def test_nothing_is_written_over_or_left_behind(tiny: dict[str, Path], tmp_path: Path) -> None:
    (tmp_path / "run").mkdir()
    with pytest.raises(FileExistsError):
        run(tiny, tmp_path / "run")
    with pytest.raises(ValueError, match="no column"):
        run(tiny, tmp_path / "other", "--query-column", "missing")
    with pytest.raises(OSError):  # no such model
        run(tiny | {"encoder": tmp_path / "nowhere"}, tmp_path / "other")
    assert not (tmp_path / "other").exists()


def test_without_a_gpu_the_command_of_the_documentation_runs(tiny: dict[str, Path], tmp_path: Path) -> None:
    if is_torch_bf16_gpu_available():
        pytest.skip("this device trains in bfloat16")
    options = ["--model", tiny["encoder"], "--data-files", tiny["rows"], "--stop-at", "1"]
    train.main([*map(str, options), "--out-dir", str(tmp_path / "run")])
    assert (tmp_path / "run" / "final").is_dir()


def test_terms_equal_the_built_in_losses(tiny: dict[str, Path]) -> None:
    model = MultiVectorEncoder(str(tiny["encoder"]), device="cpu").eval()  # the collated batch stays on the CPU
    rows = training_rows([tiny["rows"]], SCORES, rows=6, seed=0)
    collator = MultiVectorEncoderDataCollator(
        preprocess_fn=model.preprocess,
        prompts={"query": PROMPTS["query"], **{name: PROMPTS["document"] for name in DOCUMENTS}},
        max_length={"query": 24, "document": 40},
    )
    batch = collator([rows[i] for i in range(6)])
    labels = batch.pop("label")
    features = [
        {key[len(name) + 1 :]: value for key, value in batch.items() if key.startswith(name + "_")}
        for name in ["query", *DOCUMENTS]
    ]

    with torch.no_grad():
        ours = MultiVectorContrastiveDistill(model, teacher_temperature=4.0)(features, labels)
        contrastive = MultiVectorMultipleNegativesRankingLoss(model)(features, None)
        distill = MultiVectorDistillKLDivLoss(model, teacher_temperature=4.0)(features, labels)
        weighted = MultiVectorContrastiveDistill(model, teacher_temperature=4.0, contrastive_weight=0.25)(
            features, labels
        )
        alone = MultiVectorContrastiveDistill(model, distill_weight=0.0)(features)

    assert float(ours["contrastive"]) == pytest.approx(float(contrastive), rel=1e-5)
    assert float(ours["distill"]) == pytest.approx(float(distill), rel=1e-5)
    assert float(weighted["contrastive"]) == pytest.approx(0.25 * float(contrastive), rel=1e-5)
    assert float(weighted["distill"]) == float(ours["distill"])
    assert list(alone) == ["contrastive"] and float(alone["contrastive"]) == float(ours["contrastive"])
    with pytest.raises(ValueError, match="teacher scores"):
        MultiVectorContrastiveDistill(model)(features)
