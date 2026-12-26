"""The document length a multi-vector model is read at."""

from __future__ import annotations

from typing import Any


def readable(encoder: Any, length: int) -> int:
    """``length``, or the most tokens the encoder has positions for when that is less.

    An encoder with relative positions (T5) names no limit. One of RoBERTa's kind counts its positions from the
    padding index, so that many fewer than its config says are usable.
    """
    positions = getattr(encoder.config, "max_position_embeddings", None)
    if positions is None:
        return length

    table = getattr(getattr(encoder, "embeddings", None), "position_embeddings", None)
    padding = getattr(table, "padding_idx", None)
    return min(length, positions if padding is None else positions - padding - 1)


def read_at(backbone: Any, length: int) -> None:
    """Sets a multi-vector model's transformer to read documents up to ``length`` tokens.

    A model that loads one token short of the length (8,191 for 8,192) keeps its own limit.
    """
    limit = readable(backbone.auto_model, length)
    backbone.document_length = limit
    if backbone.max_seq_length is None or not limit - 1 <= backbone.max_seq_length <= limit:
        backbone.max_seq_length = limit
