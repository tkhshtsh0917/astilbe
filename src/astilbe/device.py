"""The device models run on."""

from __future__ import annotations

import torch


def device_name() -> str:
    """``cuda`` when there is a CUDA GPU, else ``cpu``."""
    return "cuda" if torch.cuda.is_available() else "cpu"
