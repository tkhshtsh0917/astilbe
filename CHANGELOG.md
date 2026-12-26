# Changelog

Versions follow `MAJOR.MINOR.PATCH`. While the major version was 0, the commands and options could change in any minor version. From 1.0.0 the version number says what an upgrade can break: [What stays stable from 1.0](https://tkhshtsh0917.github.io/astilbe/getting-started/upgrade/#what-stays-stable-from-10) defines the public interface.

## 1.0.0 (2026-12-26)

A toolkit for any encoder, language and data. Until now the package was the code of one model, with its prompts, columns, lengths and selection sets written into the commands. [Upgrading](https://tkhshtsh0917.github.io/astilbe/getting-started/upgrade/#from-02-to-10) lists every changed name; none is kept as an alias. The published model is unchanged, and so are the values measured on it.

Added:

- `astilbe evaluate`: nDCG@10 of a model, or of stored scores, on any retrieval sets in three JSON Lines files, with the value of each query.
- `astilbe pool`: a store with fewer vectors per document, merged by Sentence Transformers' token pooling, with the first vectors kept apart. Every command reads it like any other store, so merging and compression can be measured together.
- `astilbe train`: `--query-prompt`, `--document-prompt`, options for every column, Parquet, JSON Lines and CSV files, any number of negatives, several negative columns, `--max-steps`, the learning rates, the warm-up, the weight of the KL term, the scale of the scores and the lengths of the saved model. The teacher's scores are read only when they are used.
- `astilbe mteb` runs any MTEB tasks, and on a CPU too; `--benchmark jmteb-lite` names the tasks of JMTEB-lite. `astilbe mteb-summary` takes groups of tasks.
- `astilbe vectors --sets`, `astilbe sets export --languages`, `astilbe compress --arms pcaN` for any number of dimensions.
- Scoring from stored vectors works within about 1 GB of memory on a CPU: it computes smaller blocks there. On a GPU nothing changes.
- What would give a wrong number stops with a message instead: a model read as another kind than it was saved as, or an encoder without a trained projection; a store or a score matrix of another set (`astilbe score` writes a record of the ids and texts beside each matrix); reused documents of a model with other weights; a judged score that is not a whole number; an id or a set's name given twice; a teacher's score that is missing or not finite; a model whose training diverged; an option that has no effect.
- `astilbe train` runs without a GPU as it is written: bfloat16 is used where the device has it.
- `astilbe fuse`: reciprocal rank fusion and the readout of Recursive Dense Retrieval over the models that are there, two at least; they needed all three before.

Changed:

- In `rrf`, documents with equal scores share the mean of their ranks. Before, the many documents a sparse model scores 0 were ranked in the order of the corpus. In `rdr`, a model that scores every document of a query the same adds nothing there.
- An encoder without a limit of positions (T5) can be encoded, and one that counts its positions from the padding index (XLM-RoBERTa) is cut where they end.
- With the settings of the published model given as options, training gives the same losses and the same weights as 0.2.2, bit for bit, on a small random model on a CPU; so do encoding, scoring, fusion and compression.
- `mteb` is an optional dependency with a range of versions (2.28.9 or later, below 3) instead of one version. The extra `fusion` is now `sparse`.

Removed:

- This project's own pooling: one vector per Japanese phrase (`bunsetsu`, with the `phrases` extra), and Ward clustering in windows of 512 tokens (`ward2` to `ward4`), which lost more than Sentence Transformers' pooling with the prompt kept apart.
- The commands that applied the rules of past runs: `choose-loss`, `choose-checkpoint`, `scoring-check`, `fusion-summary` and `compression-summary`. The [documentation of 0.2.2](https://github.com/tkhshtsh0917/astilbe/blob/v0.2.2/docs/reproduce.md) has them in place.

## 0.2.2 (2026-12-25)

The weights and the package code are those of 0.2.0. This release says how to search a large corpus with the model.

- [Search a large corpus](https://tkhshtsh0917.github.io/astilbe/guides/first-stage/): which first stage to put in front of the model and how many candidates it needs, measured on the 11 retrieval tasks at 512 tokens. With 50 candidates from muscari-ja-310m-sae and its score added, the mean is 0.761, against 0.748 for exact scoring with astilbe alone. BM25 alone is not enough even with 1,000 candidates; joined with a mean vector per document, it is with 200.
- `examples/two_stage`: ranks the candidates of a first stage in Qdrant, OpenSearch and Elasticsearch or without an engine, and measures the numbers above.
- [Fuse with a sparse model](https://tkhshtsh0917.github.io/astilbe/guides/fusion/): the sparse score can be scaled over the candidates when the sparse model picks them.

## 0.2.1 (2026-12-24)

The weights and the package code are those of 0.2.0. This release corrects the advice on storing fewer vectors.

- **Merging the vectors of a document**: 0.2.0 advised against keeping a third of the vectors. The loss came from merging the document prompt with the text. With the first four vectors kept apart (`HierarchicalTokenPooling(pool_factor=2, num_protected_tokens=4)` in Sentence Transformers), the published model's mean at 512 tokens falls by 0.003 with half the vectors and by 0.010 with a third, instead of 0.009 and 0.062.
- `examples/pooling`: scores stored vectors after `HierarchicalTokenPooling`, for any factor and any number of leading vectors kept apart.
- [docs/reproduce.md](https://github.com/tkhshtsh0917/astilbe/blob/v1.0.0/docs/reproduce.md#merged-with-the-prompt-kept-apart) and [Smaller indexes](https://tkhshtsh0917.github.io/astilbe/guides/compression/) have the steps, the values and the reason.

## 0.2.0 (2026-12-23)

New weights of [tkhshtsh0917/astilbe-ja-310m](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m), trained without the in-batch contrastive term, and the code behind them.

**An index built with the weights of 0.1.0 has to be rebuilt**: the vectors of the two versions cannot be mixed. The earlier weights stay available at the tag `v0.1.0` of the model's repository.

- What changes in the model, on the test sets of JMTEB-lite, as means over three training seeds (nDCG@10):

  | | 0.1.0 | 0.2.0 |
  | --- | ---: | ---: |
  | 11 retrieval tasks, 512 tokens | 0.735 | 0.747 |
  | 5 long sets, 8,192 tokens | 0.889 | 0.897 |

  - Higher: the two NLP Journal tasks that search with abstracts (by 0.050 and 0.056 at 512 tokens), JaCWIR (0.020), JaGovFaqs (0.016), and MultiLongDoc at 8,192 tokens (0.045, though not at every seed).
  - Lower: MultiLongDoc at 512 tokens (by 0.023, though not at every seed), Jaqket at all three seeds (by 0.011 at 512 tokens and 0.013 at 8,192), and NLP Journal title-intro at 8,192 tokens at all three seeds (by 0.003). On the published seed, MultiLongDoc reranking falls from 0.916 to 0.887.
  - **Pooled vectors lose more than before.** With half the vectors (Ward clustering), the published model's mean at 512 tokens falls by 0.009 (0.002 in 0.1.0), and with a third of them by 0.062 (0.005 in 0.1.0), to 0.686 against 0.731. To store a third of the vectors, the weights of 0.1.0 are the better choice (corrected in 0.2.1: not when the prompt is kept out of the merging). int8 vectors cost nothing in either version.
- The weight of 0.1 for fusion with muscari-ja-310m-sae now applies to texts read at 512 tokens only, where it raises the mean from 0.748 to 0.762. At 8,192 tokens it lowers the mean.
- `astilbe train --contrastive-weight`: the weight of the contrastive term; 0 trains on the teacher's scores alone, as the new weights were.
- `astilbe fuse`, `fusion-summary` and `scoring-check` work without a dense model. `fusion-summary` compares gains with the seed spread of the new weights (0.0083 and 0.0094; 0.0028 and 0.0087 before), which changes no judgement: a gain also has to reach 0.01.
- `examples/plaid`: stored vectors in a PLAID index (fast-plaid), compared with exact scoring. With 4 bits per component, the new weights keep the mean at 512 tokens.
- [docs/reproduce.md](https://github.com/tkhshtsh0917/astilbe/blob/v1.0.0/docs/reproduce.md) has the steps and values of the new weights, and the values of each checkpoint on the two selection sets separately. The steps of the earlier weights are in the [0.1.0 version of the page](https://github.com/tkhshtsh0917/astilbe/blob/v0.1.0/docs/reproduce.md).

## 0.1.0 (2026-12-20)

The first release: the code that trained and measured [tkhshtsh0917/astilbe-ja-310m](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m), as one package with the command `astilbe`.

- Training: the in-batch contrastive term plus the KL divergence to a cross-encoder teacher, from one forward pass; multi-vector or dense models; saves at given steps; a stop at a given step that keeps the full run's learning-rate schedule.
- Choices: the selection score on two selection sets, and the rules that chose the loss after the pilot runs and the checkpoint.
- Evaluation: JMTEB-lite with MTEB, task by task, at 512 and 8,192 tokens; summaries; vectors per document; a copy of a Stanford ColBERT checkpoint that Sentence Transformers loads as one.
- Scoring from stored vectors: fusion with a sparse model, compression of document vectors, and a check that the stored scores give MTEB's values.
- [docs/reproduce.md](https://github.com/tkhshtsh0917/astilbe/blob/v1.0.0/docs/reproduce.md): the commands behind each figure of the model card, with the values they gave and what was and was not checked.
- The documentation site, <https://tkhshtsh0917.github.io/astilbe/>: install, use of the model, guides to each step, the sources of the recipe, and the reference of the command line and of the Python API.
