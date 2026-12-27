# Score from stored vectors

Encoding is the slow part. Fusion, merging and compression are measured on vectors that are encoded once and stored, so that every measurement reads the same vectors: `astilbe encode` writes a store of one model on one set, `astilbe score` the score matrix of a store, and `astilbe evaluate --scores` its nDCG@10.

```bash
astilbe encode --kind multi --model runs/model/final --set sets/faq --document-length 512 --out stores/faq
astilbe score --store stores/faq --out scores/faq/multi.npy
astilbe evaluate --scores scores/faq/multi.npy --sets sets/faq --out out/faq.json
```

## Sets

A set is a folder of `corpus.jsonl`, `queries.jsonl` and `qrels.jsonl` ([the fields](evaluate.md#on-sets-of-your-own)). Three commands make one from something else:

| Command | What it writes |
| --- | --- |
| `astilbe sets export --task TASK --split SPLIT --out DIR` | one split of an MTEB retrieval task (needs the `eval` extra) |
| `astilbe sets merge --out DIR NAME=DIR ...` | several sets in one corpus: ids get their set's name as a prefix, and a query stays relevant only to the documents of its own set |
| `astilbe sets documents --data-files FILE --columns C [C ...] --count N --out DIR` | a corpus without queries: distinct texts of the named columns of a training file, shuffled with `--seed` |

Merging scores several sets against one corpus. When two sets have the same documents, as two splits of a task often do, merging is not needed: `astilbe encode --documents-from` takes the encoded documents of the other one.

## Stores

- `--kind multi` stores every token vector with the offsets of its text and the token ids; `dense` one vector per text; `sparse` a SciPy CSR matrix, with `--query-dims` and `--document-dims` keeping the largest weights of each vector. A sparse model is loaded by [muscari](https://tkhshtsh0917.github.io/muscari/) (the `sparse` extra), which reads any `SparseEncoder` of Sentence Transformers.
- Documents are cut at `--document-length` tokens; `--query-length` sets the query limit of a multi-vector model (default: the saved one).
- `--token-budget` caps the tokens of one batch, so short and long documents of a merged set are both encoded at a sensible batch size.
- `--documents-from STORE` reuses the document side of a store that holds the same documents under the same model, length and precision. The first documents are encoded again, so that a store made with other weights under the same path is refused.
- `--precision float32` keeps the vectors as the model gives them; the default is float16.
- A store records the model, the set and the settings it was made with, as the paths were given: pass relative paths.
- `--kind` has to be the kind the model was saved as. An encoder that was never trained as a multi-vector model is refused: its projection would be random.

### Prompts

Queries and documents get the prompts saved with the model. Some models are published without them and name them only on their card, [ruri-v3-310m](https://huggingface.co/cl-nagoya/ruri-v3-310m) for one. Such a model is encoded without prompts and nothing stops, but its vectors are not those its card reports on. The line that `astilbe encode` prints, and `settings.json` in the store, show the `prompts` it used. If they are empty and the card names some, save a copy of the model that holds them and pass its folder as `--model`:

```python
from sentence_transformers import SentenceTransformer

prompts = {"query": "検索クエリ: ", "document": "検索文書: "}
SentenceTransformer("cl-nagoya/ruri-v3-310m", prompts=prompts).save_pretrained("models/ruri-v3-310m")
```

`astilbe evaluate` reads prompts the same way. `astilbe mteb` takes those of MTEB's own entry for a dense model named by its id on the Hub, and the saved ones for a local folder.

### Fewer vectors

[`astilbe pool`](compression.md#fewer-vectors) makes a store with fewer vectors from a store. It is read by every command here like any other.

## Score matrices

A multi-vector store is scored by the mean over the query's tokens of each token's best cosine with a document token (MaxSim divided by the number of query tokens, which ranks as MaxSim does); a dense store by cosine; a sparse store by dot product.

```bash
astilbe score --store stores/faq --weights idf --out scores/faq/multi-idf.npy
```

`multi-idf.json` beside it records whose scores they are. `evaluate`, `fuse` and `parts` compare it with the ids and texts of the set and stop when they differ. A matrix you made yourself, without a record, is read after a check of its shape.

`--weights idf` weighs each query token by the IDF of its token id, counted over the documents searched or over those of `--idf-from`. Weighing the query tokens of late interaction, by IDF or by learned weights, is studied in [arXiv 2511.16106](https://arxiv.org/abs/2511.16106).

`--part NAME` scores one part of a merged set against that part's documents only; `astilbe parts` writes that part as a set of its own with the matching slice of each matrix.
