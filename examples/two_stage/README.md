# Two-stage search

The scripts behind [Search a large corpus](https://tkhshtsh0917.github.io/astilbe/guides/first-stage/): a first stage picks candidates, and the token vectors of a multi-vector model rank them.

| Script | What it does | Needs, besides astilbe |
| --- | --- | --- |
| `rerank.py` | ranks candidates by MaxSim; copy it into an application | NumPy only |
| `bm25.py` | the best 1,000 documents of each query by BM25 | `elasticsearch` and a running Elasticsearch |
| `first_stages.py` | nDCG@10 behind each first stage and number of candidates, computed without an engine | the ranking of `bm25.py`, a sparse store |
| `summarize.py` | joins the results of `first_stages.py` over the sets | |
| `in_qdrant.py`, `in_opensearch.py`, `in_elasticsearch.py` | the same search in an engine | `qdrant-client`, `opensearch-py` or `elasticsearch`, and the engine (Qdrant also runs in the process) |

Run them from this folder, in this order:

```bash
pip install "astilbe[eval,sparse]" elasticsearch
astilbe sets export --task JaGovFaqsRetrieval --split test --out sets/faq
astilbe encode --kind multi --model tkhshtsh0917/astilbe-ja-310m --set sets/faq --document-length 512 --out stores/multi-faq
astilbe encode --kind sparse --model tkhshtsh0917/muscari-ja-310m-sae --set sets/faq --document-length 512 \
  --query-dims 64 --document-dims 256 --out stores/sparse-faq
python bm25.py --set sets/faq --url http://localhost:9200 --out bm25/faq.npy
python first_stages.py --set sets/faq --store stores/multi-faq --sparse stores/sparse-faq --bm25 bm25/faq.npy --out results/faq.json
python summarize.py --out results/summary.json results/faq.json
```

**For another language**, give your own set and models, and an analyzer of the engine: `bm25.py --analyzer english`, and the name `kuromoji` in the mappings of `in_opensearch.py` and `in_elasticsearch.py`. The weight of the sparse score, `SPARSE_WEIGHT` in `rerank.py`, was chosen for the two models above.
