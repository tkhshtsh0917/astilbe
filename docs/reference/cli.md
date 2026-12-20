# Command line

`astilbe --help` lists the subcommands; `astilbe <subcommand> --help` lists every option of one, with what it reads and writes. A subcommand is imported only when it runs; one that needs a missing extra says which. Every subcommand stops if its output exists, and makes the folder of its output when needed, except `astilbe jmteb`, which appends to `runs.jsonl` and skips the tasks already there.

| Subcommand | What it does | Guide |
| --- | --- | --- |
| `astilbe train` | trains a multi-vector or dense model, saving at given steps | [Train a model](../guides/train.md) |
| `astilbe selection-score` | S: nDCG@10 on the two selection sets and their mean | [Train a model](../guides/train.md#choosing-the-loss-and-the-checkpoint) |
| `astilbe choose-loss` | the loss chosen from the pilot runs by the fixed rule | [Train a model](../guides/train.md#choosing-the-loss-and-the-checkpoint) |
| `astilbe choose-checkpoint` | the checkpoint chosen by S | [Train a model](../guides/train.md#choosing-the-loss-and-the-checkpoint) |
| `astilbe jmteb` | JMTEB-lite with MTEB, task by task (`eval` extra, CUDA GPU) | [Evaluate a model](../guides/evaluate.md) |
| `astilbe jmteb-summary` | the table and the means of JMTEB-lite runs | [Evaluate a model](../guides/evaluate.md) |
| `astilbe jmteb-long` | the five long sets and their mean | [Evaluate a model](../guides/evaluate.md#long-documents) |
| `astilbe stanford-copy` | a copy of a Stanford ColBERT checkpoint that loads as one | [Evaluate a model](../guides/evaluate.md#other-models) |
| `astilbe vectors` | tokens per document of the corpora, and the vectors kept on a sample (`eval` extra) | [Evaluate a model](../guides/evaluate.md#vectors-per-document) |
| `astilbe sets` | retrieval sets as files: `export`, `merge`, `documents` | [Score from stored vectors](../guides/stored-vectors.md#sets) |
| `astilbe encode` | the store of one model on one set | [Score from stored vectors](../guides/stored-vectors.md#stores) |
| `astilbe score` | the score matrix of a store | [Score from stored vectors](../guides/stored-vectors.md#score-matrices) |
| `astilbe parts` | one part of a merged set, with its slice of each matrix | [Score from stored vectors](../guides/stored-vectors.md#score-matrices) |
| `astilbe scoring-check` | stored scores against the values MTEB recorded | [Score from stored vectors](../guides/stored-vectors.md#agreement-with-mteb) |
| `astilbe fuse` | fusion weights: `select` on development sets, `apply` on test sets | [Fuse with a sparse model](../guides/fusion.md) |
| `astilbe fusion-summary` | fusion on the test sets and the judgements | [Fuse with a sparse model](../guides/fusion.md#on-the-test-sets) |
| `astilbe compress` | compressed document vectors scored by MaxSim | [Smaller indexes](../guides/compression.md) |
| `astilbe compression-summary` | compression on the test sets | [Smaller indexes](../guides/compression.md) |

Paths given to a subcommand are recorded in its outputs as given; pass relative paths.
