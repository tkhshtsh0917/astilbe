# Command line

`astilbe --help` lists the subcommands; `astilbe <subcommand> --help` lists every option of one, with what it reads and writes. A subcommand is imported only when it runs; one that needs a missing extra says which. Every subcommand stops if its output exists, makes the folder of its output when needed, and refuses an option that would have no effect, except `astilbe mteb`, which appends to `runs.jsonl` and skips the tasks already there. Options have to be written in full.

| Subcommand | What it does | Guide |
| --- | --- | --- |
| `astilbe train` | trains a multi-vector model, or a dense one on the same rows | [Train a model](../guides/train.md) |
| `astilbe evaluate` | nDCG@10 of a model or of stored scores on sets of your own | [Evaluate a model](../guides/evaluate.md#on-sets-of-your-own) |
| `astilbe mteb` | MTEB tasks, one after the other (`eval` extra) | [Evaluate a model](../guides/evaluate.md#with-mteb) |
| `astilbe mteb-summary` | the table and the means of MTEB runs | [Evaluate a model](../guides/evaluate.md#with-mteb) |
| `astilbe vectors` | vectors per document, and those the model keeps on a sample | [Evaluate a model](../guides/evaluate.md#vectors-per-document) |
| `astilbe stanford-copy` | a copy of a Stanford ColBERT checkpoint that loads as one | [Evaluate a model](../guides/evaluate.md#other-models) |
| `astilbe sets` | retrieval sets as files: `export`, `merge`, `documents` | [Score from stored vectors](../guides/stored-vectors.md#sets) |
| `astilbe encode` | the store of one model on one set | [Score from stored vectors](../guides/stored-vectors.md#stores) |
| `astilbe score` | the score matrix of a store | [Score from stored vectors](../guides/stored-vectors.md#score-matrices) |
| `astilbe parts` | one part of a merged set, with its slice of each matrix | [Score from stored vectors](../guides/stored-vectors.md#score-matrices) |
| `astilbe fuse` | fusion weights: `select` on development sets, `apply` on test sets | [Fuse with other models](../guides/fusion.md) |
| `astilbe pool` | a store with fewer vectors per document | [Smaller indexes](../guides/compression.md#fewer-vectors) |
| `astilbe compress` | smaller document vectors scored by MaxSim | [Smaller indexes](../guides/compression.md#fewer-bytes-per-vector) |

Paths given to a subcommand are recorded in its outputs as given; pass relative paths.
