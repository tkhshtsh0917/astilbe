# Changelog

Versions follow `MAJOR.MINOR.PATCH`. While the major version is 0, the commands and options may change in any minor version; each release says what changed.

## 0.1.0 (2026-12-20)

The first release: the code that trained and measured [tkhshtsh0917/astilbe-ja-310m](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m), as one package with the command `astilbe`.

- Training: the in-batch contrastive term plus the KL divergence to a cross-encoder teacher, from one forward pass; multi-vector or dense models; saves at given steps; a stop at a given step that keeps the full run's learning-rate schedule.
- Choices: the selection score on two selection sets, and the rules that chose the loss after the pilot runs and the checkpoint.
- Evaluation: JMTEB-lite with MTEB, task by task, at 512 and 8,192 tokens; summaries; vectors per document; a copy of a Stanford ColBERT checkpoint that Sentence Transformers loads as one.
- Scoring from stored vectors: fusion with a sparse model, compression of document vectors, and a check that the stored scores give MTEB's values.
- [docs/reproduce.md](docs/reproduce.md): the commands behind each figure of the model card, with the values they gave and what was and was not checked.
- The documentation site, <https://tkhshtsh0917.github.io/astilbe/>: install, use of the model, guides to each step, the sources of the recipe, and the reference of the command line and of the Python API.
