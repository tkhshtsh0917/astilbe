# Smaller indexes

`astilbe compress` applies each arm to the stored document vectors of a multi-vector model, without training, and scores the queries against them by MaxSim. Queries are unchanged, except under PCA.

```bash
astilbe compress --set sets/dev-ft7 --store stores/multi-dev-ft7 --pca-from stores/multi-train --out out/compress-dev-ft7.json
```

| Arm | What happens to a document's vectors | Bytes per vector |
| --- | --- | ---: |
| `none` | nothing | 256 |
| `int8` | each vector rounded to 127 steps of its largest absolute component (one float16 scale per vector) | 130 |
| `binary` | the sign of each component, at unit length | 16 |
| `pca64` | projected to 64 dimensions fitted on a sample of `--pca-from`'s tokens (queries too) | 128 |
| `ward2`, `ward3`, `ward4` | within windows of 512 tokens, grouped by Ward linkage on Euclidean distances into ⌈n / factor⌉ clusters, each replaced by its mean at unit length | 256 |
| `bunsetsu` | one vector per Japanese phrase: a content word and the function words after it, cut by MeCab (needs the `phrases` extra) | 256 |

- `--arms` picks the arms (default: all). Each arm reports nDCG@10, vectors per document and bytes per document.
- Ward pooling follows token pooling by clustering (Clavié, Chaffin and Adams), in an implementation of this project's own: the windows and the count ⌈n / factor⌉ differ from Sentence Transformers' `HierarchicalTokenPooling`, which keeps the first token out, clusters on cosine distances without windows and keeps ⌊n / factor⌋ clusters.
- `--part NAME` compresses and scores one part of a merged set.
- Pooled documents are written one arm at a time to a scratch folder next to the output and removed after scoring.

`astilbe compression-summary` takes the results on the 16 test sets, compares each arm's M_main and M_long with the uncompressed values from `astilbe fusion-summary`, and words the larger drop: at most 0.005 on both is "same", at most 0.01 "nearly kept". [The steps behind the figures](../reproduce.md#test-sets-measured-once) has the values of the published model.

## Merge vectors, but not the prompt

With [astilbe-ja-310m](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m) 0.2.0, merge with Sentence Transformers' own class and keep the first four vectors of a document out of the merging:

```python
from sentence_transformers.multi_vector_encoder.modules import HierarchicalTokenPooling

pooling = HierarchicalTokenPooling(pool_factor=2, num_protected_tokens=4)  # half as many vectors
documents = model.encode_document(document_texts, token_pooling=pooling)
```

They are the start token and the document prompt (`検索文書: `). The vector of the prompt's `:` works as a common floor under the scores of all documents, and merging it with words of the text breaks that. The arms `ward2`, `ward3` and `ward4` above do not keep it apart, and lose much more with these weights:

| Mean nDCG@10 of the 11 retrieval tasks, 512 tokens (0.748 with every vector) | half as many vectors | a third as many |
| --- | ---: | ---: |
| `HierarchicalTokenPooling`, 4 vectors kept apart | 0.745 | 0.738 |
| `HierarchicalTokenPooling`, 1 kept apart (its default) | 0.737 | 0.688 |
| `ward2`, `ward3` | 0.739 | 0.686 |

- **Another model needs its own number**: count the special tokens and the tokens of the prompt at the start of a tokenized document, and measure.
- **Do not drop the vector of `:`** as punctuation: without it the mean falls to 0.691.
- [examples/pooling](https://github.com/tkhshtsh0917/astilbe/tree/main/examples/pooling) measures any factor and any number of vectors kept apart on a store. [The steps behind the figures](../reproduce.md#merged-with-the-prompt-kept-apart) has the values of each task.

## In an approximate index

The arms above are scored exactly. [examples/plaid](https://github.com/tkhshtsh0917/astilbe/tree/main/examples/plaid) builds a PLAID index with fast-plaid from the same stored vectors, pooled or not, and compares its rankings with exact scoring:

| Script | What it does | Environment |
| --- | --- | --- |
| `pool.py` | keeps the vectors pooled by `ward2` and `ward3` on disk | astilbe |
| `index.py` | builds an index with a number of bits per component and ranks every query | fast-plaid |
| `evaluate.py` | nDCG@10, the difference from exact scoring of the same vectors, the share of the exact top 10 found, the size of the index | astilbe |

With the published model, 4 bits per component kept the mean of exact scoring at 512 tokens, and 2 bits with every vector gave a higher mean there than 4 bits with half the vectors (`ward2`), at about the same size. [In a PLAID index](../reproduce.md#6-in-a-plaid-index) has the commands and the values.
