# Evaluate a model

`astilbe jmteb` runs JMTEB-lite (v1) with the MTEB library, task by task, and appends each result to `runs.jsonl` in its `--results` folder. It needs the `eval` extra and a CUDA GPU.

```bash
astilbe jmteb --name runs/multi/step-2348 --kind multi --length 512 --results out/jmteb512
astilbe jmteb-summary out/jmteb512/runs.jsonl
```

- **Tasks**: without `--tasks`, the 16 tasks of JMTEB-lite (v1), restricted to Japanese: 11 retrieval and 5 reranking. `astilbe jmteb-summary` prints a table and the means of the 11 retrieval tasks, of the 10 without Mintaka, of the 5 reranking tasks and of all 16; the score of a task is its test split, or its only split.
- **Multi-vector models** are loaded as a `MultiVectorEncoder` in float32 and searched with MaxSim over the whole corpus. `--length` sets the document length both ways, so a model saved at 512 is read at 8,192; a model that loads one token short of the length keeps its own limit. `--corpus-chunk-size` searches the corpus in chunks, for long documents.
- **Dense models** are loaded through MTEB's own entry for the model, or as they are from a local folder.
- **Resuming**: a task already in `runs.jsonl` for the same `--name` and `--length` is skipped, so a stopped run can be started again.
- **Records**: each line holds the model, its revision, the lengths and prompts it was read with, the versions of the libraries and the scores of every split.

## Long documents

Five sets have documents that change their scores when read at 8,192 tokens instead of 512: Jaqket, MultiLongDoc and three NLP Journal tasks.

```bash
astilbe jmteb --name runs/multi/step-2348 --kind multi --length 8192 --batch-size 2 --results out/jmteb8192 \
  --tasks JaqketRetrievalLite NLPJournalTitleIntroRetrieval.V2 NLPJournalAbsIntroRetrieval.V2 \
  NLPJournalAbsArticleRetrieval.V2 MultiLongDocRetrieval --corpus-chunk-size 5000
astilbe jmteb-long out/jmteb8192/runs.jsonl
```

## Other models

| Case | What to pass |
| --- | --- |
| A pinned revision | `--revision COMMIT` |
| A model whose own code changes its architecture (LFM2.5-ColBERT-350M makes LFM2 bidirectional) | `--trust-remote-code`; without it the model loads but is read wrongly |
| A model whose own document length is shorter than `--length` and should stay so (JaColBERTv2.5 reads documents at 300 tokens) | `--cut-only` |
| A Stanford ColBERT checkpoint whose `config.json` names `BertModel` | a copy made by `astilbe stanford-copy SOURCE OUT`, which names `HF_ColBERT`; otherwise it is read as a bare transformer with a new random projection |

## Vectors per document

`astilbe vectors` counts the tokens a multi-vector model makes of each document of the corpora (title and text, with the document prompt, cut at `--length`): their mean, median, 95th percentile and maximum per corpus. It also encodes the first `--check` documents of each corpus and records how many vectors the model really keeps for them, so that tokens the model drops would show. A vector of 128 dimensions takes 256 bytes in float16.

```bash
CUDA_VISIBLE_DEVICES="" astilbe vectors --model runs/multi/step-2348 --length 512 \
  --tasks JaGovFaqsRetrieval MintakaRetrieval --check 16 --out out/vectors-512.json
```
