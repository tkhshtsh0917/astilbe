"""Saving a model during and after training, with the lengths it is evaluated at."""

from __future__ import annotations

from pathlib import Path

from sentence_transformers import MultiVectorEncoder, SentenceTransformer
from transformers import TrainerCallback

EVAL_LENGTHS = {"query_length": 256, "document_length": 512}
Encoder = MultiVectorEncoder | SentenceTransformer


def save(model: Encoder, path: Path) -> None:
    """Saves ``model`` with the evaluation lengths of a multi-vector model, restoring the training ones."""
    backbone = model[0]
    before = {name: getattr(backbone, name, None) for name in EVAL_LENGTHS}
    if isinstance(model, MultiVectorEncoder):
        for name, value in EVAL_LENGTHS.items():
            setattr(backbone, name, value)

    model.save_pretrained(str(path))
    if isinstance(model, MultiVectorEncoder):
        for name, old in before.items():
            setattr(backbone, name, old)


class SaveAtSteps(TrainerCallback):
    """Saves the model under ``out/step-N`` when the global step is one of ``steps``."""

    def __init__(self, model: Encoder, out: Path, steps: set[int]) -> None:
        """Keeps what the callback needs."""
        self.model = model
        self.out = out
        self.steps = steps

    def on_step_end(self, args, state, control, **kwargs):  # type: ignore[no-untyped-def]
        """Saves at the listed steps."""
        if state.global_step in self.steps:
            save(self.model, self.out / f"step-{state.global_step}")
        return control


class StopAt(TrainerCallback):
    """Ends training after the global step reaches ``step``; the schedule is left as it was planned."""

    def __init__(self, step: int) -> None:
        """Keeps what the callback needs."""
        self.step = step

    def on_step_end(self, args, state, control, **kwargs):  # type: ignore[no-untyped-def]
        """Asks the trainer to stop once the step is reached."""
        if state.global_step >= self.step:
            control.should_training_stop = True
        return control
