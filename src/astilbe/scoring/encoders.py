"""The three kinds of model compared here, loaded in float32, and their encoding of one chunk of texts.

``multi`` is a Sentence Transformers ``MultiVectorEncoder``, ``dense`` a ``SentenceTransformer`` and
``sparse`` a ``SparseEncoder`` loaded by muscari's ``load_model`` (no ``trust_remote_code``). Lengths are
set as ``astilbe jmteb`` sets them, so the stored vectors are the ones MTEB scored.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
from sentence_transformers import MultiVectorEncoder, SentenceTransformer

KINDS = ("multi", "dense", "sparse")


def device_name() -> str:
    """``cuda`` when there is a GPU."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def load(kind: str, name: str, length: int, query_length: int | None) -> tuple[Any, dict[str, Any]]:
    """The model reading documents up to ``length`` tokens, and the settings it ends up with.

    ``query_length`` overrides the query limit of a multi-vector model; ``None`` keeps the saved one.
    """
    if kind == "multi":
        model: Any = MultiVectorEncoder(name, device=device_name(), model_kwargs={"dtype": torch.float32})
        backbone: Any = model[0]
        positions = backbone.auto_model.config.max_position_embeddings
        backbone.document_length = min(length, positions)
        if backbone.max_seq_length is None or not length - 1 <= backbone.max_seq_length <= length:
            backbone.max_seq_length = min(length, positions)
        if query_length is not None:
            backbone.query_length = query_length
        lengths = {"document_length": backbone.document_length, "query_length": backbone.query_length}
    elif kind == "dense":
        model = SentenceTransformer(name, device=device_name(), model_kwargs={"dtype": torch.float32})
        # A static embedding model's length is a read-only property (it reads the whole text).
        attribute = getattr(type(model[0]), "max_seq_length", None)
        if not (isinstance(attribute, property) and attribute.fset is None):
            model.max_seq_length = length
        lengths = {"max_seq_length": getattr(model[0], "max_seq_length", None)}
    else:
        from muscari.evaluation.models import load_model

        model = load_model(name, max_seq_length=length, device=device_name())
        lengths = {"max_seq_length": model.max_seq_length}

    return model, {"kind": kind, "model": name, "prompts": dict(model.prompts), **lengths}


def token_info(model: Any, texts: list[str], side: str) -> tuple[list[list[int]], list[list[tuple[int, int]]]]:
    """Token ids and character spans of the prompted texts, cut as the multi-vector model cuts them."""
    backbone: Any = model[0]
    is_query = side == "queries"
    prompt = model.prompts.get("query" if is_query else "document") or ""
    encoded = backbone.tokenizer(
        [prompt + text for text in texts],
        truncation=True,
        max_length=backbone.query_length if is_query else backbone.document_length,
        return_offsets_mapping=True,
    )
    return encoded["input_ids"], encoded["offset_mapping"]


def encode_multi(model: Any, texts: list[str], side: str, batch_size: int) -> list[np.ndarray]:
    """Token vectors of each text as float32 arrays ``(length, dim)``; the store casts them to its own type."""
    method = model.encode_query if side == "queries" else model.encode_document
    vectors = method(texts, batch_size=batch_size)
    return [vector.float().cpu().numpy() for vector in vectors]


def encode_dense(model: Any, texts: list[str], side: str, batch_size: int) -> np.ndarray:
    """One vector per text as the model returns it (not normalised), ``(texts, dim)``."""
    method = model.encode_query if side == "queries" else model.encode_document
    vectors: np.ndarray = method(texts, batch_size=batch_size, convert_to_numpy=True)
    return vectors


def encode_sparse(
    model: Any, texts: list[str], side: str, batch_size: int, max_active_dims: int | None
) -> sp.csr_matrix:
    """One sparse row per text, keeping the ``max_active_dims`` largest weights when given."""
    method = model.encode_query if side == "queries" else model.encode_document
    rows: Any = method(texts, batch_size=batch_size, max_active_dims=max_active_dims, convert_to_sparse_tensor=True)
    rows = rows.coalesce().cpu()
    indices = rows.indices().numpy()
    values = rows.values().float().numpy()
    return sp.csr_matrix((values, (indices[0], indices[1])), shape=tuple(rows.shape))
