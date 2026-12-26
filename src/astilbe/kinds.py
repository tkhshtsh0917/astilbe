"""Which kind of model a name stands for, so that none is read as another.

Sentence Transformers converts a model saved as one kind when it is loaded as another. A dense model loaded as a
multi-vector one gets a new projection with random weights: it runs, and its scores mean nothing.
"""

from __future__ import annotations

import json
from typing import Any

from sentence_transformers.util import load_file_path

SAVED = {
    "SentenceTransformer": "dense",
    "MultiVectorEncoder": "multi",
    "ColBERT": "multi",  # as PyLate saves it
    "SparseEncoder": "sparse",
}


def _config(name: str, file: str, revision: str | None) -> dict[str, Any] | None:
    """A JSON file of a model, or None when it has none."""
    path = load_file_path(name, file, revision=revision)
    if path is None:
        return None

    with open(path, encoding="utf-8") as stream:
        found: dict[str, Any] | list[Any] = json.load(stream)
    return found if isinstance(found, dict) else {}


def saved_kind(name: str, revision: str | None = None) -> str | None:
    """``multi``, ``dense`` or ``sparse`` as the model's files say; None for an encoder without a head."""
    settings = _config(name, "config_sentence_transformers.json", revision) or {}
    if settings.get("model_type") in SAVED:
        return SAVED[settings["model_type"]]
    if "query_prefix" in settings:  # older saves of PyLate name no type
        return "multi"
    if "HF_ColBERT" in ((_config(name, "config.json", revision) or {}).get("architectures") or []):
        return "multi"

    return None if _config(name, "modules.json", revision) is None else "dense"


def check_kind(name: str, kind: str, revision: str | None = None) -> None:
    """Stops when a trained model of one kind is asked for as another.

    Raises:
        SystemExit: naming the kind the model was saved as.
    """
    found = saved_kind(name, revision)
    if found is not None and found != kind:
        raise SystemExit(f"{name} was saved as a {found} model: it cannot be read with --kind {kind}")
    if found is None and kind == "multi":
        raise SystemExit(
            f"{name} is not a trained multi-vector model: its projection would be random. Train one with astilbe train;"
            " for a Stanford ColBERT checkpoint, see astilbe stanford-copy"
        )
