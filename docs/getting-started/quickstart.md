# Quickstart

Search with a multi-vector model, train one of your own, evaluate it, and make its index smaller. Each step links to the guide with the details.

```bash
pip install astilbe
```

## 1. Search with a model

A multi-vector model keeps one vector per token. The score of a pair adds up, over the tokens of the query, the best match of each among the tokens of the document (MaxSim). Such a model is a `MultiVectorEncoder` of Sentence Transformers, whoever trained it:

```python
from sentence_transformers import MultiVectorEncoder

model = MultiVectorEncoder("tkhshtsh0917/astilbe-ja-310m")  # a Japanese one; or any ColBERT-style model

queries = model.encode_query(["アスチルベはどんな花？"])
documents = model.encode_document(
    [
        "アスチルベは、初夏に小さな花が集まった円錐形の穂を咲かせる多年草。",
        "ムスカリは春に青い花をつける球根植物。",
    ]
)
print(model.similarity(queries, documents))  # MaxSim, higher is more relevant
```

`similarity` compares every query with every document. For a large corpus, let a fast first stage pick the candidates: [Search a large corpus](../guides/first-stage.md).

## 2. Train one

The file `train.parquet` has a query, a relevant document, a list of negatives and a cross-encoder's score of each document per row ([how to make the scores](../guides/train.md#the-training-file)):

```bash
astilbe train --model your/encoder --data-files train.parquet \
  --query-prompt "query: " --document-prompt "passage: " \
  --teacher-temperature 4 --contrastive-weight 0 --out-dir runs/model
```

The prompts are those of your encoder; leave them out for one without. Without the scores, leave out the last two options of the loss: the model then learns to tell the relevant document from the others of the batch.

More: [Train a model](../guides/train.md).

## 3. Evaluate it

```bash
astilbe evaluate --model runs/model/final --sets sets/faq --out out/faq.json
```

`sets/faq` is a folder with `corpus.jsonl`, `queries.jsonl` and `qrels.jsonl`. `astilbe mteb` runs MTEB tasks instead.

More: [Evaluate a model](../guides/evaluate.md).

## 4. Make the index smaller, add another model

Store the vectors once, then measure on the store:

```bash
astilbe encode --kind multi --model runs/model/final --set sets/faq --document-length 512 --out stores/faq
astilbe pool --store stores/faq --pool-factor 2 --protected-tokens 3 --out stores/faq-half
astilbe compress --set sets/faq --store stores/faq-half --arms none int8 --out out/faq-half.json
```

`--protected-tokens` is the number of special tokens and prompt tokens a document starts with: here a start token and the two of `passage: `. [Count them for your model](../guides/compression.md#merge-vectors-but-not-the-prompt); without the option only the first vector is kept apart.

More: [Smaller indexes](../guides/compression.md), [Fuse with other models](../guides/fusion.md), [Score from stored vectors](../guides/stored-vectors.md).
