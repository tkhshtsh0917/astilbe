"""The training loss: a contrastive term and a distillation term computed from one forward pass.

The contrastive term is a cross-entropy over every document of the batch (the row's positive, its
negatives and the documents of the other rows), as MultipleNegativesRankingLoss computes it. The
distillation term is the KL divergence from the teacher's scores of the row's own documents to the
student's. With ``distill_weight`` 0 only the contrastive term is computed; with ``contrastive_weight``
0 the contrastive term adds nothing to the loss, and the model learns from the teacher's scores alone.

Distilling a cross-encoder's scores into a late-interaction model follows ColBERTv2 (Santhanam et al.,
NAACL 2022); adding the in-batch contrastive term to it follows the training settings published with
mahiyama/Sazanami-ColBERT-310m. The two terms give the same values as Sentence Transformers'
``MultiVectorMultipleNegativesRankingLoss`` and ``MultiVectorDistillKLDivLoss``, computed here from one
forward pass.

Columns: 0 is the query, 1 the positive, 2.. the negatives; ``labels`` holds the teacher's scores of
columns 1.. in the same order, shape (batch, documents per row), and is not read without the distillation term.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from sentence_transformers.base.losses.merged_forward import embed_columns_padded
from sentence_transformers.multi_vector_encoder.scoring import colbert_scores
from sentence_transformers.util import stack_padded_token_embeddings
from torch import Tensor, nn


def contrastive_and_distill(
    scores: Tensor,
    labels: Tensor | None,
    student_temperature: float,
    teacher_temperature: float,
    distill_weight: float,
    contrastive_weight: float = 1.0,
) -> dict[str, Tensor]:
    """The two terms from scores of shape (batch, batch * documents per row), rows laid out in order.

    Raises:
        ValueError: when the teacher's scores are needed and do not have the shape (batch, documents per row).
    """
    batch_size = scores.size(0)
    n_ways = scores.size(1) // batch_size
    rows = torch.arange(batch_size, device=scores.device)
    losses = {"contrastive": contrastive_weight * F.cross_entropy(scores, rows * n_ways)}
    if distill_weight == 0:
        return losses

    if labels is None or labels.shape != (batch_size, n_ways):
        given = None if labels is None else tuple(labels.shape)
        raise ValueError(f"expected teacher scores of shape {(batch_size, n_ways)}, got {given}")

    own = scores.view(batch_size, batch_size, n_ways)[rows, rows]
    student = F.log_softmax(own.float() / student_temperature, dim=-1)
    teacher = F.log_softmax(labels.detach().float() / teacher_temperature, dim=-1)
    distill = F.kl_div(student, teacher, reduction="batchmean", log_target=True) * student_temperature**2
    losses["distill"] = distill_weight * distill

    return losses


class MultiVectorContrastiveDistill(nn.Module):
    """Both terms over MaxSim scores of a MultiVectorEncoder; the contrastive scores are multiplied by ``scale``."""

    def __init__(
        self,
        model: nn.Module,
        *,
        scale: float = 1.0,
        student_temperature: float = 1.0,
        teacher_temperature: float = 1.0,
        distill_weight: float = 1.0,
        contrastive_weight: float = 1.0,
    ) -> None:
        """Keeps the model and the weights of the two terms."""
        super().__init__()
        self.model = model
        self.scale = scale
        self.student_temperature = student_temperature
        self.teacher_temperature = teacher_temperature
        self.distill_weight = distill_weight
        self.contrastive_weight = contrastive_weight

    def forward(self, sentence_features: list[dict[str, Tensor]], labels: Tensor | None = None) -> dict[str, Tensor]:
        """The loss terms of one batch."""
        # The model writes into the feature dicts (the attention mask becomes the scoring mask).
        features = [dict(column) for column in sentence_features]

        query_outputs = self.model(features[0], task=features[0].get("task", "query"))
        queries = query_outputs["token_embeddings"]
        queries_mask = query_outputs["attention_mask"].bool()
        documents, documents_mask = stack_padded_token_embeddings(
            *embed_columns_padded(self.model, features[1:], None, task_default="document")
        )

        scores = colbert_scores(queries, documents, queries_mask=queries_mask, documents_mask=documents_mask)
        return contrastive_and_distill(
            scores * self.scale,
            labels,
            self.student_temperature,
            self.teacher_temperature,
            self.distill_weight,
            self.contrastive_weight,
        )


class DenseContrastiveDistill(nn.Module):
    """Both terms over cosine similarities of a SentenceTransformer, multiplied by ``scale``."""

    def __init__(
        self,
        model: nn.Module,
        *,
        scale: float = 20.0,
        student_temperature: float = 1.0,
        teacher_temperature: float = 1.0,
        distill_weight: float = 1.0,
        contrastive_weight: float = 1.0,
    ) -> None:
        """Keeps the model and the weights of the two terms."""
        super().__init__()
        self.model = model
        self.scale = scale
        self.student_temperature = student_temperature
        self.teacher_temperature = teacher_temperature
        self.distill_weight = distill_weight
        self.contrastive_weight = contrastive_weight

    def forward(self, sentence_features: list[dict[str, Tensor]], labels: Tensor | None = None) -> dict[str, Tensor]:
        """The loss terms of one batch."""
        embeddings = [self.model(dict(column))["sentence_embedding"] for column in sentence_features]
        queries = F.normalize(embeddings[0], dim=-1)

        # Documents in row order: row 0's positive and negatives, then row 1's, as the MaxSim layout.
        documents = F.normalize(torch.stack(embeddings[1:], dim=1).flatten(0, 1), dim=-1)

        scores = queries @ documents.T
        return contrastive_and_distill(
            scores * self.scale,
            labels,
            self.student_temperature,
            self.teacher_temperature,
            self.distill_weight,
            self.contrastive_weight,
        )
