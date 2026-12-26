# Evaluate a model

## On sets of your own

A set is a folder with three files of JSON Lines:

| File | Fields |
| --- | --- |
| `corpus.jsonl` | `id`, `text`, optionally `title` |
| `queries.jsonl` | `id`, `text` |
| `qrels.jsonl` | `query-id`, `corpus-id`, `score` (relevant above 0; larger is more relevant) |

```bash
astilbe evaluate --model runs/model/final --sets sets/faq sets/manuals --out out/final.json
```

Every query is scored against the whole corpus, by MaxSim. The result holds nDCG@10 of each set, the value of each query and the mean over the sets. `--document-length` and `--query-length` override the lengths the model was saved with, `--kind dense` evaluates a dense model by cosine, and `--scores` takes a matrix of [stored scores](stored-vectors.md#score-matrices) instead of a model.

To choose a checkpoint, a temperature or a weight, use sets that are not the ones you report. Different kinds of queries can move in opposite directions, so keep one set per kind and look at each, not at the mean alone.

## With MTEB

`astilbe mteb` runs retrieval and reranking tasks of the MTEB library, one after the other, and appends each result to `runs.jsonl` in its `--results` folder. It needs the `eval` extra.

```bash
astilbe mteb --model runs/model/final --tasks NanoSciFactRetrieval NanoNQRetrieval --results out/mteb
astilbe mteb-summary out/mteb/runs.jsonl
```

- **Tasks**: `--tasks` names them, and `--languages jpn` restricts those with several languages. `--benchmark` names a list: `jmteb-lite` stands for the 11 retrieval and 5 reranking tasks of JMTEB-lite (v1), in Japanese.
- **Multi-vector models** are loaded as a `MultiVectorEncoder` in float32 and searched with MaxSim over the whole corpus. `--length` sets the document length both ways, so a model saved at 512 is read at 8,192; a model that loads one token short of the length keeps its own limit. `--corpus-chunk-size` searches the corpus in chunks, for long documents.
- **Dense models** (`--kind dense`) are loaded through MTEB's own entry for the model, or as they are from a local folder.
- **Resuming**: a task already in `runs.jsonl` for the same model and length is skipped, so a stopped run can be started again.
- **Records**: each line holds the model, its revision, the lengths and prompts it was read with, the versions of the libraries and the scores of every split.
- **Summary**: a table of the tasks and the mean of all of them. The score of a task is its test split, or its only split. `--group web=TaskA,TaskB` adds the mean of a group; `--benchmark jmteb-lite` brings its own groups, and the mean of the five tasks with long documents.

A CUDA GPU is not required, but a large corpus takes very long without one.

## Other models

| Case | What to pass |
| --- | --- |
| A pinned revision | `--revision COMMIT` |
| A model whose own code changes its architecture (LFM2.5-ColBERT-350M makes LFM2 bidirectional) | `--trust-remote-code`, which runs code from its repository: read it first. Without it the model loads but is read wrongly |
| A model whose own document length is shorter than `--length` and should stay so (JaColBERTv2.5 reads documents at 300 tokens) | `--cut-only` |
| A Stanford ColBERT checkpoint whose `config.json` names `BertModel` | a copy made by `astilbe stanford-copy SOURCE OUT`, which names `HF_ColBERT`; otherwise it is read as a bare transformer with a new random projection |

## Vectors per document

A multi-vector index grows with the number of tokens. `astilbe vectors` counts the tokens a model makes of each document, with its document prompt and cut at `--length`: their mean, median, 95th percentile and maximum. It also encodes the first `--check` documents and records how many vectors the model really keeps for them, so that tokens the model drops would show. A vector of 128 dimensions takes 256 bytes in float16.

```bash
astilbe vectors --model runs/model/final --length 512 --sets sets/faq --out out/vectors.json
```

`--tasks` counts the corpora of MTEB tasks instead. [Smaller indexes](compression.md) says how to store less.
