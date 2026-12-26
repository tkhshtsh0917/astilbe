"""Tiny models, sets and training rows built locally, so that no test downloads anything."""

from __future__ import annotations

import json
import os
import random
import string
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

# Tests never reach the Hub (also when run without mise, which sets the same variable) and never use a CUDA GPU.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

PROMPTS = {"query": "query: ", "document": "passage: "}
WORDS = ["住民票", "健康保険", "粗大ごみ", "窓口", "コンビニ", "申し込み", "交付", "手続き", "市区町村", "収集"]
CHARACTERS = "".join(dict.fromkeys("".join(WORDS) + "の。: "))


def build_tokenizer(out: Path) -> None:
    """A character-level fast tokenizer with BERT-style special tokens."""
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    vocab += [c for c in CHARACTERS + string.ascii_lowercase + string.digits if c not in vocab]
    tokenizer = Tokenizer(models.WordLevel({token: i for i, token in enumerate(vocab)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split(Regex("."), "isolated")
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
        model_max_length=8192,
    )
    fast.save_pretrained(out)


def build_encoder(out: Path) -> None:
    """A two-layer ModernBERT with random weights and the tokenizer above."""
    from transformers import ModernBertConfig, ModernBertModel

    build_tokenizer(out)
    torch.manual_seed(0)
    config = ModernBertConfig(
        vocab_size=len(json.loads((out / "tokenizer.json").read_text())["model"]["vocab"]),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=8192,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
        cls_token_id=2,
        sep_token_id=3,
        local_attention=16,
    )
    ModernBertModel(config).save_pretrained(out)


def sentence(rng: random.Random, words: int) -> str:
    """A short text of ``words`` random words."""
    return "の".join(rng.choice(WORDS) for _ in range(words)) + "。"


def write_set(out: Path, seed: int, documents: int = 40, queries: int = 8) -> None:
    """A retrieval set of random texts in which query i is relevant to document i."""
    rng = random.Random(seed)
    out.mkdir(parents=True)
    corpus = [{"id": f"d{i}", "title": "", "text": sentence(rng, rng.randint(2, 6))} for i in range(documents)]
    asked = [{"id": f"q{i}", "text": sentence(rng, 2)} for i in range(queries)]
    qrels = [{"query-id": f"q{i}", "corpus-id": f"d{i}", "score": 1} for i in range(queries)]
    for name, rows in (("corpus", corpus), ("queries", asked), ("qrels", qrels)):
        lines = [json.dumps(row, ensure_ascii=False) for row in rows]
        (out / f"{name}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_rows(out: Path, count: int = 32) -> None:
    """Training rows under the default column names: a query, a positive, four negatives and a teacher's scores."""
    rng = random.Random(7)
    names = ("query", "positive", "negatives", "source", "positive_score", "negative_scores")
    rows: dict[str, list[Any]] = {name: [] for name in names}
    for i in range(count):
        rows["query"].append(f"{sentence(rng, 2)}{i}")
        rows["positive"].append(f"{sentence(rng, 4)}{i}")
        rows["negatives"].append([f"{sentence(rng, 3)}{i}n{j}" for j in range(4)])
        rows["source"].append("toy")
        rows["positive_score"].append(2.0)
        rows["negative_scores"].append([rng.uniform(-3, 1) for _ in range(4)])

    pq.write_table(pa.table(rows), out)


@pytest.fixture(scope="session")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Paths of the tiny encoder, tiny dense and multi-vector models, two sets and a training file."""
    from sentence_transformers import MultiVectorEncoder, SentenceTransformer
    from sentence_transformers.base.modules import Transformer
    from sentence_transformers.sentence_transformer.modules import Pooling

    root = tmp_path_factory.mktemp("tiny")
    build_encoder(root / "encoder")
    backbone = Transformer(str(root / "encoder"))
    pooling = Pooling(backbone.get_embedding_dimension(), pooling_mode="mean")
    SentenceTransformer(modules=[backbone, pooling], prompts=PROMPTS).save_pretrained(str(root / "dense"))
    torch.manual_seed(0)
    MultiVectorEncoder(str(root / "encoder"), prompts=PROMPTS).save_pretrained(str(root / "multi"))

    write_set(root / "sets" / "dev-a", seed=1)
    write_set(root / "sets" / "dev-b", seed=2)
    write_rows(root / "train.parquet")
    return {
        "encoder": root / "encoder",
        "dense": root / "dense",
        "multi": root / "multi",
        "sets": root / "sets",
        "rows": root / "train.parquet",
    }
