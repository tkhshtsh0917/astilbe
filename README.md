<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/wordmark-dark.svg">
    <img alt="astilbe" src="assets/wordmark.svg">
  </picture>
</h1>

**Japanese multi-vector retrieval, built on Sentence Transformers.**

[![checks](https://github.com/tkhshtsh0917/astilbe/actions/workflows/ci.yml/badge.svg)](https://github.com/tkhshtsh0917/astilbe/actions/workflows/ci.yml)
[![docs](https://img.shields.io/badge/docs-tkhshtsh0917.github.io%2Fastilbe-c2306e)](https://tkhshtsh0917.github.io/astilbe/)
[![model](https://img.shields.io/badge/model-astilbe--ja--310m-c2306e)](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

**Documentation: <https://tkhshtsh0917.github.io/astilbe/>**

Training and measurement code for Japanese multi-vector (late-interaction, ColBERT-style) retrieval models, built with the `MultiVectorEncoder` of [Sentence Transformers](https://sbert.net/).

A multi-vector model keeps one vector per token and scores a query against a document by matching each query token with its best document token (MaxSim). This repository holds the code that trained and measured [tkhshtsh0917/astilbe-ja-310m](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m): the training loss and loop, the choice of the loss and of the checkpoint, the JMTEB-lite runs, and the scoring of fusion with a sparse model and of compressed document vectors.

## Install

```bash
pip install "astilbe[eval,fusion,phrases] @ git+https://github.com/tkhshtsh0917/astilbe@v0.2.2"
```

| Extra | For | Adds |
| --- | --- | --- |
| `eval` | `astilbe jmteb`, `vectors`, `sets export` | `mteb==2.28.9` |
| `fusion` | encoding with the sparse model muscari-ja-310m-sae | `muscari[retrieval]>=1,<2` |
| `phrases` | the bunsetsu-like pooling arm of `astilbe compress` | `fugashi`, `unidic-lite` |

The published figures were made with Python 3.12, PyTorch 2.15.0, transformers 5.27.1, Sentence Transformers 6.3.0 and MTEB 2.28.9 on RTX 4090 GPUs, and muscari 1.0.0 for the sparse model; the values taken from muscari's own measurements were made with MTEB 2.27.37.

## Commands

Every step is a subcommand of `astilbe`; `astilbe <subcommand> --help` describes its options.

| Step | Subcommands |
| --- | --- |
| Training | `train` |
| Choosing the loss and the checkpoint | `selection-score`, `choose-loss`, `choose-checkpoint` |
| JMTEB-lite | `jmteb`, `jmteb-summary`, `jmteb-long`, `vectors`, `stanford-copy` |
| Scoring from stored vectors | `sets`, `encode`, `score`, `parts`, `scoring-check` |
| Fusion with a sparse model | `fuse`, `fusion-summary` |
| Smaller indexes | `compress`, `compression-summary` |

[examples/plaid](examples/plaid) puts stored vectors in a PLAID index and compares it with exact scoring. [examples/pooling](examples/pooling) scores them after Sentence Transformers' token pooling. [examples/two_stage](examples/two_stage) ranks the candidates of a first stage (muscari, BM25 or a dense model), with Qdrant, OpenSearch, Elasticsearch or no engine; [Search a large corpus](https://tkhshtsh0917.github.io/astilbe/guides/first-stage/) says which one to use.

[docs/reproduce.md](docs/reproduce.md) gives the commands behind each figure of the model card, in order, with the values they gave.

## Where the recipe comes from

| Part | Source | This project's choice |
| --- | --- | --- |
| Late interaction (MaxSim over token vectors, a 128-dimensional projection) | ColBERT (Khattab and Zaharia, SIGIR 2020) | |
| Distilling a cross-encoder's scores into the model | ColBERTv2 (Santhanam et al., NAACL 2022) | teacher cl-nagoya/ruri-v3-reranker-310m |
| KL to the teacher's scores, with an optional in-batch contrastive term; learning rates, lengths | the training settings published with [mahiyama/Sazanami-ColBERT-310m](https://huggingface.co/mahiyama/Sazanami-ColBERT-310m) (both terms) | teacher temperature 4 (2 there); the published model is trained without the contrastive term |
| Dense model of the same rows | | mean pooling, cosine scores scaled by 20 in both terms |
| Fusion: reciprocal rank fusion | Cormack, Clarke and Büttcher, SIGIR 2009 (k = 60) | recorded only |
| Fusion: readout over several score lists | Recursive Dense Retrieval (Erker et al., arXiv 2612.18472) | recorded only |
| Fusion: weighted sum of scores | | the multi-vector mean MaxSim plus a weight times the sparse score divided by its query's best |
| Token pooling by clustering | Clavié, Chaffin and Adams (arXiv 2409.14683) | our own implementation: Ward linkage within windows of 512 tokens |
| int8 and sign-bit vectors | | one scale per vector; signs at unit length |

The training data, the teacher scores and the selection sets are those of muscari's data steps (below).

## Data

The training file and the two selection sets are built by the data steps of [muscari](https://github.com/tkhshtsh0917/muscari) v1.0.0 (`examples/muscari_ja_data`); this repository does not copy them. See [docs/reproduce.md](docs/reproduce.md#1-data).

## Development

[mise](https://mise.jdx.dev/) pins uv and the secret scanner; uv installs the Python of `.python-version` and the locked dependencies.

```bash
mise install
mise run setup
mise run check
```

`mise run check` formats, lints, type-checks, runs the tests, builds the documentation site and scans the tracked files and the Git history for secrets. The checks do not download models or datasets: the tests build tiny random models locally and do not need a GPU.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md); the changes of each release are in [CHANGELOG.md](CHANGELOG.md).
