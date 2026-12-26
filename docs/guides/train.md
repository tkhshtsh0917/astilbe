# Train a model

`astilbe train` turns an encoder into a multi-vector model, on rows with a query, a relevant document, negatives and, for distillation, a teacher's score of each document. Any encoder that Sentence Transformers loads will do, in any language.

```bash
astilbe train --model your/encoder --data-files train.parquet \
  --query-prompt "query: " --document-prompt "passage: " \
  --teacher-temperature 4 --contrastive-weight 0 --out-dir runs/model
```

The model in `runs/model/final` loads with Sentence Transformers alone: `MultiVectorEncoder("runs/model/final")`.

## The training file

`--data-files` takes Parquet, JSON Lines and CSV files. The columns can have any name:

| Option | Default | What a cell holds |
| --- | --- | --- |
| `--query-column` | `query` | the query |
| `--positive-column` | `positive` | a relevant document |
| `--negative-columns` | `negatives` | a negative, or in Parquet and JSON Lines a list of them; several columns can be named |
| `--positive-score-column` | `positive_score` | the teacher's score of the relevant document |
| `--negative-score-columns` | `negative_scores` | the teacher's scores of the negatives, in the same order |

- **Every row needs the same number of negatives.** `--negatives N` uses the first `N` of each row; without it, the number of the first row counts. A row with fewer stops the command, and so does one whose scores are not as many as its negatives or not finite. In a CSV file a cell is one text: name one column per negative.
- **The scores are read only with `--teacher-temperature`.** They are the raw scores (logits) of a cross-encoder. For a file without them:

    ```python
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from sentence_transformers import CrossEncoder

    teacher = CrossEncoder("your/reranker", activation_fn=torch.nn.Identity())  # logits, not probabilities
    table = pq.read_table("rows.parquet").to_pydict()
    documents = [[positive, *negatives] for positive, negatives in zip(table["positive"], table["negatives"])]
    pairs = [(query, document) for query, texts in zip(table["query"], documents) for document in texts]
    scores = iter(teacher.predict(pairs, batch_size=64).tolist())
    rows = [[next(scores) for _ in texts] for texts in documents]
    table |= {"positive_score": [row[0] for row in rows], "negative_scores": [row[1:] for row in rows]}
    pq.write_table(pa.table(table), "train.parquet")
    ```

- The rows are shuffled with `--seed`; `--rows N` keeps the first `N` after shuffling.

## The encoder, its prompts and its lengths

- **`--model`** is an encoder or a model to train further. An encoder gets a projection to 128 dimensions with random weights, a mask and a normalisation. A model that already is a `MultiVectorEncoder` keeps its own.
- **Prompts** are the texts an encoder expects in front of a query and of a document. Its model card names them; give them as they are written there, spaces included. Without the options the model keeps the prompts it was saved with, and an encoder without any gets none. They are saved with the model, so that `encode_query` and `encode_document` add them.
- **`--query-length` and `--document-length`** cut the texts in training (128 and 512 tokens). `--saved-query-length` and `--saved-document-length` set the limits of the saved model, if they should differ.

## The loss

Two terms come from one forward pass:

- **The contrastive term** scores a row's relevant document against every other document of the batch, by MaxSim. `--scale` multiplies the scores (1 by default; 20 for a dense model, whose scores are cosines).
- **The distillation term**, with `--teacher-temperature T`, is the KL divergence between the softmax of the model's scores over the row's own documents and that of the teacher's scores divided by `T`.

`--contrastive-weight` and `--distill-weight` weigh them. The values are those of the losses built into Sentence Transformers.

**Which terms to use** depends on the teacher and the data. For [astilbe-ja-310m](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m/blob/main/docs/training.md#the-weight-of-the-contrastive-term), the teacher's scores alone (`--contrastive-weight 0`) were better on long documents, on queries with several conditions and on FAQ, and equal elsewhere. That is one encoder and one teacher: compare both on a development set of yours.

## The run

- **Defaults**: one pass over the rows (`--max-steps` for another length), 32 rows per step, learning rate 2e-5 and 1e-4 for the projection, 5% of the steps with a rising rate and a linear decay, gradient clipping at 1, bfloat16 where the device has it (`--no-bf16` for float32 there too), gradient checkpointing, no duplicate texts within a batch.
- **`--save-steps 1000 2000`** saves the model under `OUT/step-N`; the end of the run is `OUT/final`. `--save-initial` also saves the model before training, as `OUT/step-0`.
- **`--stop-at N`** ends the run after step `N` while the learning-rate schedule stays that of the whole run, so the model is the one the full run has at step `N`, up to randomness.
- **`OUT/setup.txt`** records, before training, the modules, the prompts and the tokens of the first query and relevant document: look at it before a long run. `OUT/log_history.json` holds the loss and its two terms at every logged step.
- `OUT` must not exist. A model whose weights are no longer finite is not saved: the command stops there.

Longer is not always better: check several steps on [sets of your own](evaluate.md). The published model stops at a quarter of a pass, because its results on FAQ fell with every further step ([the values](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m/blob/main/docs/training.md#the-checkpoint)).

## A dense model on the same rows

`--kind dense` trains a model with one vector per text (mean pooling, cosine) on the same rows with the same two terms. It is there for comparison: what do vectors per token bring over one vector, all else equal?
