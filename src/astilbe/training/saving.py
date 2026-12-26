"""Saving a model during and after training, and ending a run early."""

from __future__ import annotations

from pathlib import Path

import torch
from sentence_transformers import MultiVectorEncoder, SentenceTransformer
from transformers import TrainerCallback

Encoder = MultiVectorEncoder | SentenceTransformer
Lengths = dict[str, int]


def save(model: Encoder, path: Path, lengths: Lengths | None = None) -> None:
    """Saves ``model`` with ``lengths`` as its own: attributes of its transformer and their values.

    The lengths the model has now are restored afterwards, so that training goes on as before.

    Raises:
        ValueError: when a weight is not finite: training diverged, and nothing is saved.
    """
    if not all(bool(torch.isfinite(weight).all()) for weight in model.parameters()):
        raise ValueError(f"training diverged: weights are not finite, {path} is not written")
    lengths = lengths or {}
    backbone = model[0]
    before = {name: getattr(backbone, name, None) for name in lengths}
    for name, value in lengths.items():
        setattr(backbone, name, value)

    model.save_pretrained(str(path))
    for name, old in before.items():
        setattr(backbone, name, old)


class SaveAtSteps(TrainerCallback):
    """Saves the model under ``out/step-N`` when the global step is one of ``steps``."""

    def __init__(self, model: Encoder, out: Path, steps: set[int], lengths: Lengths | None = None) -> None:
        """Keeps what the callback needs."""
        self.model = model
        self.out = out
        self.steps = steps
        self.lengths = lengths

    def on_step_end(self, args, state, control, **kwargs):  # type: ignore[no-untyped-def]
        """Saves at the listed steps."""
        if state.global_step in self.steps:
            save(self.model, self.out / f"step-{state.global_step}", self.lengths)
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
