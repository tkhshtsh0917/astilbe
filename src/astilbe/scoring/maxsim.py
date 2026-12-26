"""MaxSim of every query against every document, from stored token vectors.

The score of a pair is the weighted mean over the query's tokens of each token's best cosine with a
token of the document. With uniform weights this is MaxSim divided by the number of query tokens, which
ranks documents as MaxSim does. Documents are scored in blocks of similar length so that one block of
similarities stays under a fixed number of elements.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from astilbe.device import device_name
from astilbe.scoring.stores import Tokens

# Similarities computed at once, in float32: 2 GB on a GPU, 200 MB on a CPU.
ELEMENTS = {"cuda": 500_000_000, "cpu": 50_000_000}
QUERY_BATCH = 64


Transform = Callable[[np.ndarray], np.ndarray]


def padded(
    tokens: Tokens, indices: list[int], device: torch.device, transform: Transform | None = None
) -> tuple[Tensor, Tensor]:
    """float32 vectors ``(texts, longest, dim)`` of the chosen texts and the mask of their real tokens.

    ``transform`` maps one text's float32 vectors to the vectors scored in their place.
    """
    arrays = [np.array(tokens.text(i), dtype=np.float32) for i in indices]  # copies: a store is read-only
    if transform is not None:
        arrays = [np.asarray(transform(array), dtype=np.float32) for array in arrays]
    vectors = [torch.from_numpy(array) for array in arrays]
    lengths = torch.tensor([len(vector) for vector in vectors])
    batch = pad_sequence(vectors, batch_first=True).to(device)
    mask = torch.arange(batch.size(1))[None, :] < lengths[:, None]
    return batch, mask.to(device)


def token_maxima(queries: Tensor, documents: Tensor, document_mask: Tensor) -> Tensor:
    """Best similarity of each query token within each document, ``(queries, documents, query tokens)``."""
    similarities = torch.einsum("qid,njd->qnij", queries, documents)
    similarities = similarities.masked_fill(~document_mask[None, :, None, :], float("-inf"))
    return similarities.max(dim=-1).values


def blocks(lengths: np.ndarray, longest_query: int, elements: int) -> list[list[int]]:
    """Document indices by length, cut so a block's similarities with a query batch stay under ``elements``."""
    order = np.argsort(lengths, kind="stable").tolist()
    found: list[list[int]] = []
    start = 0
    while start < len(order):
        size = start + 1
        while (
            size < len(order)
            and (size + 1 - start) * int(lengths[order[size]]) * longest_query * QUERY_BATCH <= elements
        ):
            size += 1
        found.append(order[start:size])
        start = size

    return found


def score_matrix(
    queries: Tokens,
    documents: Tokens,
    weights: list[np.ndarray] | None = None,
    transform: Transform | None = None,
) -> np.ndarray:
    """Scores ``(queries, documents)`` in float32.

    Args:
        queries: stored query tokens.
        documents: stored document tokens.
        weights: one non-negative weight per token of each query; uniform when ``None``. The weights of
            a query are scaled to sum to one.
        transform: applied to each document's vectors before scoring (see ``padded``).
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(device_name())
    query_lengths = queries.lengths()
    if weights is None:
        weights = [np.ones(length, dtype=np.float32) for length in query_lengths]
    scaled = [torch.from_numpy(weight / weight.sum()) for weight in weights]

    batches = []
    for start in range(0, len(queries), QUERY_BATCH):
        indices = list(range(start, min(start + QUERY_BATCH, len(queries))))
        vectors, _ = padded(queries, indices, device)
        batch_weights = pad_sequence([scaled[i] for i in indices], batch_first=True).to(device)
        batches.append((indices, vectors, batch_weights))

    scores = np.empty((len(queries), len(documents)), dtype=np.float32)
    for block in blocks(documents.lengths(), int(query_lengths.max()), ELEMENTS[device.type]):
        vectors, mask = padded(documents, block, device, transform)
        for indices, query_vectors, batch_weights in batches:
            maxima = token_maxima(query_vectors, vectors, mask)
            block_scores = (maxima * batch_weights[:, None, :]).sum(dim=-1)
            scores[np.ix_(indices, block)] = block_scores.cpu().numpy()

    return scores
