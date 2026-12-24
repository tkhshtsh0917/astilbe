# Fuse with a sparse model

The fused score adds a weighted, scaled sparse score to the multi-vector score:

> score = m + λ × c + μ × z

- m: the multi-vector model's MaxSim divided by the number of the query's tokens (`similarity_fn_name="meanmaxsim"` in Sentence Transformers).
- c: a dense model's cosine.
- z: a sparse model's dot product, divided by the largest such score of the query over the documents searched.

## With the published models

```python
# query_texts and document_texts as in Use the model
from muscari.evaluation.models import load_model  # pip install "muscari[retrieval]>=1.0,<2"
from sentence_transformers import MultiVectorEncoder

multi = MultiVectorEncoder("tkhshtsh0917/astilbe-ja-310m", similarity_fn_name="meanmaxsim")
sparse = load_model("tkhshtsh0917/muscari-ja-310m-sae", max_seq_length=512)  # both models read documents at 512 tokens

m = multi.similarity(multi.encode_query(query_texts), multi.encode_document(document_texts))
z = sparse.similarity(
    sparse.encode_query(query_texts, max_active_dims=64),
    sparse.encode_document(document_texts, max_active_dims=256),
)
z = z / z.max(dim=1, keepdim=True).values.clamp(min=1e-12)
scores = m + 0.1 * z
```

Use this weight for texts read at 512 tokens. μ = 0.1 was chosen on the two development sets of that length, and on the test sets it raised the mean at 512 tokens and lowered it at 8,192 ([the values](../reproduce.md#test-sets-measured-once)). With weights shared by both lengths, the development sets selected no fusion at all.

z depends on the documents searched, because each query's scores are divided by the largest of them:

- A new document that raises a query's maximum shrinks z for every other document, so a ranking can change without its documents changing. Nothing has to be encoded or indexed again, since the division happens at query time.
- An index split into shards needs the maximum over all of them.
- z can be computed for candidates only. When the sparse model itself picks them, its best document is among them, so the division stays the same. With 50 candidates the mean at 512 tokens is 0.7614, against 0.7618 over all documents ([Search a large corpus](first-stage.md#add-muscaris-score)).

## Choosing the weights

`astilbe fuse select` tries every arm on the given sets (for the published weight, the two selection sets; the values with the dev split of MultiLongDoc added are in [The steps behind the figures](../reproduce.md#development-sets-the-weight-of-the-sparse-score)), from the score matrices of [Score from stored vectors](stored-vectors.md), and keeps the weights with the best mean nDCG@10 over the sets, preferring the smaller weights when two choices differ by less than 0.001. `astilbe fuse apply` scores each set once with the chosen weights.

```bash
astilbe fuse select --out out/fusion-dev.json dev-ft7=sets/dev-ft7:scores/dev-ft7 \
  dev-jagov=sets/dev-jagov:scores/dev-jagov
astilbe fuse apply --selected out/fusion-dev.json --out out/fusion/512-JaGovFaqsRetrieval.json \
  512-JaGovFaqsRetrieval=sets/JaGovFaqsRetrieval:scores/512-JaGovFaqsRetrieval
```

| Arm | Score | Weights tried |
| --- | --- | --- |
| `multi`, `dense`, `sparse`, `multi-idf` | one model alone (`multi-idf` with IDF weights on the query tokens) | |
| `mv+d` | m + λ c | λ in 0, 0.25, 0.5, 0.75, 1, 1.5, 2 |
| `mv+s` | m + μ z | μ in 0, 0.1, 0.2, 0.3, 0.5, 1 |
| `d+s` | c + μ z | μ as above |
| `mv+d+s` | m + λ c + μ z | both grids |
| `rrf` | reciprocal rank fusion of m, c and z, k = 60 | untuned, recorded only |
| `rdr` | the readout of Recursive Dense Retrieval: each list's top 200 softmaxed at temperature 0.05, averaged | untuned, recorded only |

A scores folder holds `multi.npy`, `sparse.npy` and, optionally, `dense.npy` and `multi-idf.npy`. `select` tries the arms that every set has the matrices for: without `dense.npy`, these are `multi`, `sparse` and `mv+s`. It names a matrix that only some of the sets have, and stops when no arm is left. `apply` stops when a set lacks a matrix that the selected arms need.

## On the test sets

`astilbe fusion-summary` takes the `apply` results of the 11 retrieval tasks at 512 tokens (sets named `512-TASK`) and the 5 long sets at 8,192 (`8192-TASK`), and reports each arm's means (M_main and M_long) and up to three judgements fixed before the run; without a dense model, only the first applies: whether the fusion is above the best single model. A gain counts as "above" when it is at least 0.01 and larger than the spread over training seeds (0.0083 for M_main, 0.0094 for M_long).
