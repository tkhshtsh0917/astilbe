# Search a large corpus

Exact MaxSim compares the query with every token of every document, which is too slow for a large corpus. The usual answer is two stages: a fast first stage picks some tens or hundreds of candidates, and the multi-vector model ranks only those. This page compares first stages, says how many candidates each needs, and shows how to do it with Qdrant, OpenSearch and Elasticsearch. The numbers were measured with one model, [astilbe-ja-310m](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m), on Japanese texts. The scripts of [examples/two_stage](https://github.com/tkhshtsh0917/astilbe/tree/main/examples/two_stage) are those of that measurement: they take the stores of any multi-vector and any sparse model, and a [README](https://github.com/tkhshtsh0917/astilbe/blob/main/examples/two_stage/README.md) gives their order and what to change for another language. The other way, an index over the token vectors themselves, is in [Smaller indexes](compression.md#in-an-approximate-index).

## Which first stage

- **You can run a second model on the query**: take 50 candidates from [muscari-ja-310m-sae](https://huggingface.co/tkhshtsh0917/muscari-ja-310m-sae) and [add its score](#add-muscaris-score) when ranking them. This gave the best results here, better than exact scoring with astilbe alone.
- **You already have a dense index**: keep it, and take 50 candidates.
- **You want to run astilbe alone on the query**: join BM25 with [one mean vector per document](#one-mean-vector-per-text), and take 200 candidates.
- **BM25 alone** is not enough, even with 1,000 candidates. It never finds a document that shares no word with the query.

| First stage | Candidates | nDCG@10 after ranking | Loss, 11 tasks | Loss, 6 large sets | Models run on the query |
| --- | ---: | ---: | ---: | ---: | --- |
| none (exact scoring) | all | 0.7481 | | | astilbe |
| **muscari, its score added** | **50** | **0.7614** | | | astilbe, muscari |
| BM25 + muscari | 20 | 0.7556 | −0.0012 | −0.0001 | astilbe, muscari |
| muscari | 20 | 0.7522 | −0.0016 | −0.0010 | astilbe, muscari |
| dense (ruri-v3-310m) | 50 | 0.7546 | −0.0017 | −0.0031 | astilbe, ruri-v3 |
| BM25 + mean vector | 200 | 0.7486 | −0.0014 | −0.0023 | astilbe |
| BM25 | 1,000 | 0.7376 | −0.0118 | −0.0027 | astilbe |

- **Measured on** the 11 retrieval tasks of JMTEB-lite, with texts read at 512 tokens. The large sets have 10,000 to 302,638 documents; the other five have 637 or 1,592, where even 100 candidates are a large part of the corpus.
- **Loss** is the change from exact scoring, averaged over the tasks, with a gain on a task counted as 0. A number of candidates is enough if both losses are at most 0.005. The rule was fixed before the values were seen.
- **The numbers of candidates** are the smallest that are enough, with two exceptions: 10 are just enough for muscari and 100 for BM25 with the mean vector, but both are so close to the limit that the next number is given. For muscari with its score added, the rule was not used: 20 candidates gave 0.7595, 50 gave 0.7614 and 200 gave 0.7618.
- **Why some means are higher than exact scoring**: a first stage also leaves out documents that astilbe ranks too high. Most of this comes from one task, MultiLongDoc.
- **Largest fall on one task** at these numbers: 0.113 for BM25 (Mintaka), 0.018 for the dense model (JaCWIR), and at most 0.012 for the others.

[The evaluation of the model](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m/blob/main/docs/evaluation.md#behind-a-first-stage) has the values of each task. For English, [Martinico et al.](https://arxiv.org/abs/2601.05200) report a similar number: with a learned sparse first stage, 20 to 50 candidates are enough for ColBERTv2.

## Rank the candidates

[examples/two_stage/rerank.py](https://github.com/tkhshtsh0917/astilbe/tree/main/examples/two_stage) needs only NumPy and can be copied into an application:

```python
from rerank import rerank

query_tokens = model.encode_query(["アスチルベはどんな花？"], convert_to_numpy=True)[0]
best = rerank(query_tokens, candidates, document_tokens)  # positions of the best 10
```

`candidates` are the positions that the first stage returned, and `document_tokens[i]` holds the token vectors of document `i`. Only those of the candidates are read, so they can stay on disk: `astilbe encode` writes them to one file, and `token_arrays` in `stored.py` opens it without loading it.

### Add muscari's score

When muscari picks the candidates, its scores are already there. Pass them on:

```python
hits = search_muscari(query, 50)  # your engine: (position, score), best first
candidates = [position for position, _ in hits]
scores = [score for _, score in hits]
best = rerank(query_tokens, candidates, document_tokens, scores)
```

The score becomes the mean MaxSim plus 0.1 × (the document's muscari score / the best muscari score of the query). That is the fusion of [Fuse with other models](fusion.md), computed for the candidates only. muscari's best document is always one of its candidates, so the division is the same as over the whole corpus. With 50 candidates the mean is 0.7614, against 0.7618 for the fusion over all documents.

Use it for texts read at 512 tokens. At 8,192 tokens, adding the score lowers the mean.

## One mean vector per text

The mean of a text's token vectors works as an ordinary dense vector, so any vector index can search it, and no second model has to run. It needs one correction. All documents share a large common part, and so do all queries; it says nothing about their content, and it has to be taken out:

```python
from rerank import centred, text_means

means = text_means(document_tokens)
document_mean = means.mean(axis=0)  # keep it, for documents added later
# the token vectors of some of your own queries
query_mean = text_means(sample_query_tokens).mean(axis=0)

document_vectors = centred(means, document_mean)  # index these
query_vector = centred(text_means([query_tokens]), query_mean)[0]
```

- **Take the query mean from your own queries.** On a development set, 50 of them did as well as 1,000. With a mean taken from the queries of another set, 100 candidates were no longer enough, and 200 still were.
- **Do not use the mean vector alone**: it missed too many documents even with 200 candidates. Join it with BM25 by reciprocal rank fusion (k = 60): take 200 documents from each list, and rank the best 200 of the joined list.

## In a search engine

These requests were run on JaGovFaqs (22,794 documents). Each engine came within 0.002 of the values computed without one:

| nDCG@10 | without an engine | Qdrant 1.21.0 | OpenSearch 3.10.1 | Elasticsearch 9.6.0 |
| --- | ---: | ---: | ---: | ---: |
| muscari 20, then MaxSim | 0.7447 | 0.7453 | 0.7448 | 0.7448 |
| muscari 50, then MaxSim and muscari's score | 0.7609 | 0.7604 | 0.7607 | 0.7607 |
| BM25 + mean vector 200, then MaxSim | 0.7415 | | 0.7410 | 0.7403 |

[examples/two_stage](https://github.com/tkhshtsh0917/astilbe/tree/main/examples/two_stage) has one script per engine. Encode muscari's vectors as [Fuse with other models](fusion.md#an-example-two-published-models) does, with 64 weights per query and 256 per document.

### Qdrant

The token vectors and muscari's vectors go into the same point, and one request does both stages:

```python
from qdrant_client import models

client.create_collection(
    "documents",
    vectors_config={
        "tokens": models.VectorParams(
            size=128,
            distance=models.Distance.DOT,
            multivector_config=models.MultiVectorConfig(
                comparator=models.MultiVectorComparator.MAX_SIM
            ),
            hnsw_config=models.HnswConfigDiff(m=0),  # not indexed, only for ranking
        )
    },
    sparse_vectors_config={"muscari": models.SparseVectorParams()},
)

best = client.query_points(
    "documents",
    prefetch=models.Prefetch(query=muscari_query, using="muscari", limit=20),
    query=query_tokens.tolist(),
    using="tokens",
    limit=10,
)
```

- **To add muscari's score**, ask for 50 documents with `query=muscari_query, using="muscari"` and rank them with `rerank`.
- **BM25** can be a second sparse vector, with `Modifier.IDF`, if you cut the texts into words yourself. Joined with the mean vector in one request, it was run as well and came within 0.002 of the same computation without an engine. The script leaves it out.

### OpenSearch

The vectors of muscari go into a `rank_features` field, with the number of each dimension as its name:

```json
{"mappings": {"properties": {
  "text": {"type": "text", "analyzer": "kuromoji"},
  "muscari": {"type": "rank_features"},
  "mean": {"type": "knn_vector", "dimension": 128, "space_type": "cosinesimil"}
}}}
```

```json
{"size": 50, "_source": false,
 "query": {"neural_sparse": {"muscari": {"query_tokens": {"1234": 2.5, "5678": 0.8}}}}}
```

- **Keep the token vectors out of the index**, and rank with `rerank`. OpenSearch can compute MaxSim itself (`lateInteractionScore`), but it reads the vectors from the source of each document. With them there, a search with muscari and 20 candidates took 49 ms instead of 2, and fetching 200 candidates by BM25 and the mean vector 192 ms instead of 9.
- **BM25 and the mean vector** are a `hybrid` query with a search pipeline that joins the two lists; `in_opensearch.py` creates it. Set `pagination_depth` to the number of candidates.

### Elasticsearch

```json
{"mappings": {"properties": {
  "text": {"type": "text", "analyzer": "kuromoji"},
  "muscari": {"type": "sparse_vector", "index_options": {"prune": false}},
  "mean": {"type": "dense_vector", "dims": 128, "similarity": "dot_product"}
}}}
```

```json
{"size": 50, "_source": false,
 "query": {"sparse_vector": {
   "field": "muscari", "query_vector": {"1234": 2.5, "5678": 0.8}, "prune": false}}}
```

- **Turn pruning off in the mapping and in the query**, so that the score is the full dot product.
- **BM25 and the mean vector** are two searches here, joined by `fused` of `rerank.py`.

## Time

Most of the time goes into encoding the query. On 4 threads of an AMD EPYC 4564P, astilbe took 67 ms per query and muscari 83 ms (medians), one after the other. After that, on the 22,794 documents of JaGovFaqs, the search and the ranking together took 1 to 3 ms with muscari's candidates, and 10 to 15 ms with 200 candidates from BM25 and the mean vector. The indexes of OpenSearch and Elasticsearch had been merged into one segment. Without that, BM25 and the mean vector took more than twice as long in OpenSearch. These times are not a comparison of the engines, whose settings were not tuned.

## What was not measured

- Documents read at 8,192 tokens behind a first stage.
- Other dense models than ruri-v3-310m, and adding a dense model's score.
- muscari's score added to candidates from BM25 + muscari.
- muscari-ja-310m-vocab as a first stage.
- Merged or int8 token vectors behind a first stage.
- A corpus of more than 302,638 documents. A larger one may need more candidates.
