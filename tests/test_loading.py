"""The lengths a multi-vector model is read at for JMTEB, with a stand-in for the model."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from astilbe.evaluation import loading


def stand_in(document_length: int | None, max_seq_length: int | None, positions: int) -> type:
    """A class that loads as a model with the given saved lengths and position embeddings."""

    class Loaded:
        prompts: dict[str, str] = {}

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            config = SimpleNamespace(max_position_embeddings=positions)
            self.backbone = SimpleNamespace(
                document_length=document_length,
                max_seq_length=max_seq_length,
                query_length=32,
                auto_model=SimpleNamespace(config=config),
            )

        def __getitem__(self, index: int) -> Any:
            return self.backbone

    return Loaded


@pytest.mark.parametrize(
    ("saved", "length", "cut_only", "expected"),
    [
        ((512, 8192), 8192, False, (8192, 8192)),  # a model saved at 512 is read at 8,192
        ((8192, 8191), 8192, False, (8192, 8191)),  # one token short of the length keeps its own limit
        ((8192, 8191), 512, False, (512, 512)),
        ((1024, 8192), 512, False, (512, 512)),
        ((300, 512), 512, True, (300, 512)),  # cut only: a shorter document length is kept
        ((8192, 8192), 512, True, (512, 512)),
        ((None, None), 512, True, (512, 512)),
    ],
)
def test_lengths(
    monkeypatch: pytest.MonkeyPatch,
    saved: tuple[int | None, int | None],
    length: int,
    cut_only: bool,
    expected: tuple[int, int],
) -> None:
    monkeypatch.setattr(loading, "check_kind", lambda *_: None)
    monkeypatch.setattr(loading.sentence_transformers, "MultiVectorEncoder", stand_in(*saved, positions=8192))
    _, settings = loading.load_multi("model", None, length, cut_only=cut_only)

    assert (settings["document_length"], settings["max_seq_length"]) == expected
    assert settings["loaded"] == {"document_length": saved[0], "max_seq_length": saved[1]}


def test_the_length_is_capped_by_the_position_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(loading, "check_kind", lambda *_: None)
    monkeypatch.setattr(loading.sentence_transformers, "MultiVectorEncoder", stand_in(512, 512, positions=1024))
    _, settings = loading.load_multi("model", None, 8192)

    assert (settings["document_length"], settings["max_seq_length"]) == (1024, 1024)
