# Score from stored vectors

Fusion and compression are measured on vectors that are encoded once and stored, so that every measurement reads the same vectors. Four subcommands make the files: `astilbe sets` writes retrieval sets, `astilbe encode` a store of one model on one set, `astilbe score` the score matrix of a store, and `astilbe parts` one part of a merged set.

## Sets

A set is a folder of `corpus.jsonl` (`id`, `text`, optionally `title`), `queries.jsonl` (`id`, `text`) and `qrels.jsonl` (`query-id`, `corpus-id`, `score`), the layout of the selection sets of muscari's data steps.

| Command | What it writes |
| --- | --- |
| `astilbe sets export --task TASK --split SPLIT --out DIR` | one split of a Japanese MTEB retrieval task (needs the `eval` extra) |
| `astilbe sets merge --out DIR NAME=DIR ...` | several sets in one corpus: ids get their set's name as a prefix, and a query stays relevant only to the documents of its own set |
| `astilbe sets documents --parquet FILE --count N --seed S --out DIR` | a corpus without queries: distinct passages of a training file, shuffled with the seed |

Merging scores several sets against one corpus. When two splits have the same documents, as the dev and test splits of MultiLongDoc do, merging is not needed: `astilbe encode --documents-from` takes the encoded documents of the other split.

## Stores

```bash
astilbe encode --kind multi --model runs/multi/final --set sets/dev-ft7 --length 512 \
  --query-length 256 --precision float32 --out stores/multi-dev-ft7
```

- `--kind multi` stores every token vector with the offsets of its text, the token ids and the character span of each token; `dense` one vector per text; `sparse` a SciPy CSR matrix, with `--query-dims` and `--document-dims` keeping the largest weights of each vector.
- Documents are cut at `--length` tokens; `--query-length` sets the query limit of a multi-vector model (default: the saved one).
- `--token-budget` caps the tokens of one batch, so short and long documents of a merged set are both encoded at a sensible batch size.
- `--documents-from STORE` reuses the document side of a store that holds the same documents under the same model and length.
- A store records the model, the set and the settings it was made with, as the paths were given: pass relative paths.

## Score matrices

```bash
astilbe score --store stores/multi-dev-ft7 --out scores/dev-ft7/multi.npy
astilbe score --store stores/multi-dev-ft7 --weights idf --out scores/dev-ft7/multi-idf.npy
```

A multi-vector store is scored by the mean over the query's tokens of each token's best cosine with a document token (MaxSim divided by the number of query tokens, which ranks as MaxSim does); a dense store by cosine; a sparse store by dot product. `--weights idf` weighs each query token by the IDF of its token id over the documents searched, or over those of `--idf-from`. `--part NAME` scores one part of a merged set against that part's documents only; `astilbe parts` writes that part as a set of its own with the matching slice of each matrix.

## Agreement with MTEB

`astilbe scoring-check` scores the stored matrix of a multi-vector model, and with `--dense` that of a dense model, with nDCG@10 and compares them with the values `astilbe jmteb` recorded for the same models and tasks. It exits with 1 when a value is off by more than 0.001 (0.002 for the long sets, `--length long`).
