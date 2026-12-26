# Smaller indexes

A multi-vector index holds one vector per token: 128 components in float16 are 256 bytes, so a document of 400 tokens takes 100 kB. Two things make it smaller, and they add up: fewer vectors per document, and fewer bytes per vector. Both are applied to stored vectors, without training, so that their cost can be measured before an index is built.

## Fewer vectors

`astilbe pool` merges similar vectors of a document into their mean, with the token pooling of Sentence Transformers (`HierarchicalTokenPooling`, after [Clavié, Chaffin and Adams](https://arxiv.org/abs/2409.14683)). The result is a store like any other:

```bash
astilbe pool --store stores/faq --pool-factor 2 --protected-tokens 3 --out stores/faq-half
astilbe score --store stores/faq-half --out scores/faq-half/multi.npy
astilbe evaluate --scores scores/faq-half/multi.npy --sets sets/faq --out out/faq-half.json
```

`--pool-factor 2` leaves about half of the vectors, `3` a third.

### Merge vectors, but not the prompt

**`--protected-tokens` keeps the first vectors of a document out of the merging.** Set it to the number of special tokens and prompt tokens at the start of a tokenized document, which this prints:

```python
from sentence_transformers import MultiVectorEncoder

model = MultiVectorEncoder("runs/model/final")
tokenizer = model[0].tokenizer
ids = tokenizer((model.prompts.get("document") or "") + "text")["input_ids"]
print(tokenizer.convert_ids_to_tokens(ids))  # for example [CLS] passage : text [SEP]: 3 to keep apart
```

In a model trained with a document prompt, the vector of one of its tokens can work as a common floor under the scores of all documents, and merging it with words of the text breaks that. It is not a small effect. For [astilbe-ja-310m](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m) 0.2.0, whose documents start with four such tokens (the start token and `検索文書: `):

| Mean nDCG@10 of 11 retrieval tasks (0.748 with every vector) | half as many vectors | a third as many |
| --- | ---: | ---: |
| 4 vectors kept apart | 0.745 | 0.738 |
| 1 kept apart (the default) | 0.737 | 0.688 |

- **Another model needs its own number.** Count, and measure: with the same encoder and prompts, the earlier weights of this model (0.1.0) lost at most 0.005 without keeping the prompt apart.
- **Do not drop the vectors of punctuation without measuring.** Without the vector of the prompt's `:`, the mean of this model falls to 0.691.

With the chosen numbers, Sentence Transformers merges at encoding time, and astilbe is not needed to use them:

```python
from sentence_transformers.multi_vector_encoder.modules import HierarchicalTokenPooling

pooling = HierarchicalTokenPooling(pool_factor=2, num_protected_tokens=4)  # half as many vectors
documents = model.encode_document(document_texts, token_pooling=pooling)
```

## Fewer bytes per vector

`astilbe compress` applies each arm to the document vectors of a store and scores the queries against them by MaxSim. Queries are unchanged, except under PCA.

```bash
astilbe compress --set sets/faq --store stores/faq --arms none int8 binary pca64 --pca-from stores/train --out out/faq.json
```

| Arm | What happens to a document's vectors | Bytes, at 128 dimensions |
| --- | --- | ---: |
| `none` | nothing | 256 |
| `int8` | each vector rounded to 127 steps of its largest absolute component (one float16 scale per vector) | 130 |
| `binary` | the sign of each component, at unit length | 16 |
| `pcaN` | projected to `N` dimensions fitted on a sample of `--pca-from`'s tokens (queries too) | 2 × `N` |

- Each arm reports nDCG@10, vectors per document and bytes per document. Given a store of `astilbe pool`, it measures both kinds of saving together.
- `stores/train` is a store of training documents, so that the projection does not see the set it is measured on: `astilbe sets documents` takes them from a training file and `astilbe encode` stores them.
- `--part NAME` compresses and scores one part of a merged set.

For the published model, int8 vectors cost nothing ([the values](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m/blob/main/docs/evaluation.md#the-test-sets)). Sign bits and PCA to 64 dimensions were tried on the development sets with its earlier weights only, and lost more than 0.03 there.

## In an approximate index

The values above come from exact scoring. [examples/plaid](https://github.com/tkhshtsh0917/astilbe/tree/main/examples/plaid) builds a PLAID index with fast-plaid from a store, merged or not, and compares its rankings with exact scoring of the same vectors:

| Script | What it does | Environment |
| --- | --- | --- |
| `index.py` | builds an index with a number of bits per component and ranks every query | fast-plaid |
| `evaluate.py` | nDCG@10, the difference from exact scoring of the same vectors, the share of the exact top 10 found, the size of the index | astilbe |

For astilbe-ja-310m, the index to take is half as many vectors, with the prompt kept apart, at 4 bits per component. The change of nDCG@10 from exact scoring with every vector:

| Index | 11 retrieval tasks, 512 tokens | long documents, 8,192 tokens | size against float16 vectors, 512 tokens |
| --- | ---: | ---: | ---: |
| every vector, 2 bits | −0.002 | −0.016 | 19% |
| **half as many, 4 bits** | −0.003 | −0.007 | 18% |
| a third as many, 4 bits | −0.010 | −0.016 | 13% |
| half as many, 2 bits | −0.009 | −0.022 | 11% |

- **At 4 bits, the index itself costs next to nothing**: at most 0.002 against exact scoring of the same vectors. What is lost is lost by merging, so the choice of `--pool-factor` can be made before an index is built.
- **2 bits cost little at 512 tokens and more on long documents.** Measure them at the length your documents are read at.
- The long documents are those of MultiLongDoc, with 816 queries. [All values and how they were measured](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m/blob/main/docs/evaluation.md#in-a-plaid-index).
