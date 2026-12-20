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

`astilbe compression-summary` takes the results on the 16 test sets, compares each arm's M_main and M_long with the uncompressed values from `astilbe fusion-summary`, and words the larger drop: at most 0.005 on both is "same", at most 0.01 "nearly kept". [The steps behind the figures](../reproduce.md#development-sets-weights-and-compression-arms) has the arms the development sets kept.
