# Use astilbe-ja-310m

[tkhshtsh0917/astilbe-ja-310m](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m) is a Japanese model made with this toolkit ([how](../reproduce.md)). It loads with Sentence Transformers alone; astilbe is not needed to search with it.

```bash
pip install "sentence-transformers>=6.3"
```

```python
from sentence_transformers import MultiVectorEncoder

model = MultiVectorEncoder("tkhshtsh0917/astilbe-ja-310m")

query_texts = ["アスチルベはどんな花？"]
document_texts = [
    "アスチルベは、初夏に小さな花が集まった円錐形の穂を咲かせる多年草。",
    "ムスカリは春に青い花をつける球根植物。",
]
queries = model.encode_query(query_texts)
documents = model.encode_document(document_texts)
print(model.similarity(queries, documents))  # MaxSim, higher is more relevant
```

- **Prompts**: `encode_query` and `encode_document` add the prompts `検索クエリ: ` and `検索文書: `; do not add them to the texts.
- **Lengths**: queries are read up to 256 tokens and documents up to 512. For long documents, set `model[0].document_length = 8192`; the model was trained at 512 tokens.
- **Vectors**: one 128-dimensional vector per token, the prompt and the special tokens included, at unit length.

The model card has the figures, the training data and the limitations. `similarity` compares every query with every document; for a large corpus, let a first stage pick the candidates ([Search a large corpus](../guides/first-stage.md)). [Fuse with other models](../guides/fusion.md) shows how its score is combined with that of muscari-ja-310m-sae, and [Smaller indexes](../guides/compression.md) what int8 vectors cost and how to merge vectors without merging the prompt.
