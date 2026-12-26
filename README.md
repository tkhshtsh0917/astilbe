<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tkhshtsh0917/astilbe/main/assets/wordmark-dark.svg">
    <img alt="astilbe" src="https://raw.githubusercontent.com/tkhshtsh0917/astilbe/main/assets/wordmark.svg">
  </picture>
</h1>

**Multi-vector retrieval, built on Sentence Transformers.**

[![checks](https://github.com/tkhshtsh0917/astilbe/actions/workflows/ci.yml/badge.svg)](https://github.com/tkhshtsh0917/astilbe/actions/workflows/ci.yml)
[![docs](https://img.shields.io/badge/docs-tkhshtsh0917.github.io%2Fastilbe-c2306e)](https://tkhshtsh0917.github.io/astilbe/)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/tkhshtsh0917/astilbe/blob/main/LICENSE)

Train, evaluate and compress multi-vector retrieval models (late interaction, ColBERT-style) with the `MultiVectorEncoder` of [Sentence Transformers](https://sbert.net/).

A multi-vector model keeps one vector per token and scores a query against a document by matching each query token with its best document token (MaxSim). It finds what a single vector blurs, and it pays with a larger index and a slower search. astilbe is for making such a model and for deciding, with numbers of your own, what it should cost: every step is a subcommand of one command, and none is tied to an encoder or a language.

**Documentation: <https://tkhshtsh0917.github.io/astilbe/>**

## Install

```bash
pip install astilbe
```

Python 3.11 or later. `astilbe[eval]` adds the MTEB library and `astilbe[sparse]` sparse models for fusion.

## Usage

### Train a model from your encoder

```bash
astilbe train --model your/encoder --data-files train.parquet \
  --query-prompt "query: " --document-prompt "passage: " \
  --teacher-temperature 4 --contrastive-weight 0 --out-dir runs/model
```

Each row has a query, a relevant document, negatives and a cross-encoder's score of each document. The loss is the KL divergence to those scores, an in-batch contrastive term, or both from one forward pass. The result loads with Sentence Transformers alone:

```python
from sentence_transformers import MultiVectorEncoder

model = MultiVectorEncoder("runs/model/final")
scores = model.similarity(model.encode_query(["..."]), model.encode_document(["...", "..."]))
```

### Evaluate it

```bash
astilbe evaluate --model runs/model/final --sets sets/faq sets/manuals --out out/final.json
astilbe mteb --model runs/model/final --tasks NanoSciFactRetrieval --results out/mteb
```

### Decide what the index should cost

Encode once, then measure on the stored vectors: fewer vectors per document, fewer bytes per vector, a dense or a sparse model added.

```bash
astilbe encode --kind multi --model runs/model/final --set sets/faq --document-length 512 --out stores/faq
astilbe pool --store stores/faq --pool-factor 2 --protected-tokens 3 --out stores/faq-half
astilbe compress --set sets/faq --store stores/faq-half --arms none int8 binary --out out/faq-half.json
```

`--protected-tokens` keeps the special tokens and the document prompt out of the merging: [count them for your model](https://tkhshtsh0917.github.io/astilbe/guides/compression/#merge-vectors-but-not-the-prompt).

[examples/two_stage](https://github.com/tkhshtsh0917/astilbe/tree/main/examples/two_stage) ranks the candidates of a first stage (a sparse model, BM25 or a dense model) in Qdrant, OpenSearch and Elasticsearch or without an engine, and [examples/plaid](https://github.com/tkhshtsh0917/astilbe/tree/main/examples/plaid) puts stored vectors in a PLAID index and compares it with exact scoring.

## What is in it

| Part | Subcommands |
| --- | --- |
| Training by distillation, contrast or both; a dense model on the same rows, for comparison | `train` |
| Evaluation on sets of your own and on MTEB tasks; vectors per document | `evaluate`, `mteb`, `mteb-summary`, `vectors`, `stanford-copy` |
| Vectors encoded once, scored many ways | `sets`, `encode`, `score`, `parts` |
| Fusion with dense and sparse scores, weights chosen on development sets | `fuse` |
| Fewer and smaller vectors | `pool`, `compress` |

## A model made with it

[astilbe-ja-310m](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m) is a Japanese model of 310 million parameters. On the 11 retrieval tasks of JMTEB-lite, at 512 tokens, its mean nDCG@10 is 0.748. Its repository has [how it was trained](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m/blob/main/docs/training.md) and [what was measured on it](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m/blob/main/docs/evaluation.md): other models, fusion, merged vectors, a PLAID index and first stages.

## Status

From 1.0 the version number says what an upgrade can break: [What stays stable from 1.0](https://tkhshtsh0917.github.io/astilbe/getting-started/upgrade/#what-stays-stable-from-10). What has been measured is one model, in Japanese; for other encoders and languages the parts are covered by tests on small random models only. [Where each part comes from](https://tkhshtsh0917.github.io/astilbe/design/sources/) separates what follows a paper from this project's own choices.

## Development

[mise](https://mise.jdx.dev/) pins uv and the secret scanner; uv installs the Python of `.python-version` and the locked dependencies.

```bash
mise install
mise run setup
mise run check
```

`mise run check` formats, lints, type-checks, runs the tests, builds the documentation site and scans the tracked files and the Git history for secrets. The checks do not download models or datasets: the tests build tiny random models locally and do not need a GPU.

## License

Apache License 2.0. See [LICENSE](https://github.com/tkhshtsh0917/astilbe/blob/main/LICENSE) and [NOTICE.md](https://github.com/tkhshtsh0917/astilbe/blob/main/NOTICE.md); the changes of each release are in [CHANGELOG.md](https://github.com/tkhshtsh0917/astilbe/blob/main/CHANGELOG.md).
