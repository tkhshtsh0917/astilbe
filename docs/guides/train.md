# Train a model

`astilbe train` trains a multi-vector model (`--kind multi`) or a dense model (`--kind dense`) from a Hugging Face encoder on rows with a query, a positive, four negatives and a teacher's score for each passage.

```bash
astilbe train --kind multi --data train.parquet --batch-size 32 --doc-length 512 --seed 42 \
  --teacher-temperature 4 --contrastive-weight 0 --stop-at 2348 --out runs/multi
```

## The training file

A Parquet file with one row per query:

| Column | What |
| --- | --- |
| `anc` | the query |
| `pos` | the positive passage |
| `neg` | a list of four negative passages |
| `pos_score`, `neg_scores` | the teacher's raw scores (logits) of the positive and of the four negatives |

The rows are shuffled with `--seed`; `--rows N` keeps the first `N` after shuffling. The file of the published model is made by the data steps of [muscari v1.0.0](https://github.com/tkhshtsh0917/muscari/tree/v1.0.0/examples/muscari_ja_data) ([The steps behind the figures](../reproduce.md#1-data)).

## The model and the loss

- **Model**: `--model` (default `cl-nagoya/ruri-v3-pt-310m`). A multi-vector model is the encoder, a 128-dimensional projection without bias, a mask and a normalisation; a dense model adds mean pooling. The prompts `検索クエリ: ` and `検索文書: ` are added to every column.
- **Loss**: an in-batch contrastive term over every passage of the batch (MaxSim scores, not scaled; cosine scores scaled by 20 for a dense model). With `--teacher-temperature T`, the KL divergence between the softmax of the model's scores over the row's five passages and that of the teacher's logits divided by `T` is added, with weight 1. Without it, the contrastive term is the whole loss. `--contrastive-weight W` (default 1) multiplies the contrastive term; at 0, the setting of the published model, it learns from the teacher's scores of each row's five passages alone. Both terms come from one forward pass and give the same values as Sentence Transformers' built-in losses.
- **Settings that are fixed**: learning rate 2e-5 (1e-4 for the projection), 5% warm-up and a linear decay over one pass of the file, gradient clipping at 1, bfloat16 (`--no-bf16` for float32), gradient checkpointing, no duplicate texts within a batch, queries cut at 128 tokens in training. `--doc-length` cuts the passages.

## Saves and the schedule

- `--save-steps 2348,4695` saves the model under `OUT/step-N`; the end of the run is `OUT/final`. A multi-vector model is saved with documents cut at 512 tokens and queries at 256, the lengths it is evaluated at. `--save-initial` also saves the model before training, as `OUT/step-0`.
- `--stop-at N` ends the run after step `N` while the learning-rate schedule stays that of the whole pass, so the model is the one the full run has at step `N`, up to randomness.
- Before training, `OUT/setup.txt` records the modules, the prompts and the tokens of the first query and positive. After it, `OUT/log_history.json` holds the loss and its two terms at every logged step.
- `OUT` must not exist.

## Choosing the loss and the checkpoint

`astilbe selection-score` measures S, the mean nDCG@10 on two selection sets (`dev-ft7` and `dev-jagov`), scoring every query against the whole corpus:

```bash
astilbe selection-score --kind multi --model runs/multi/final --sets work/sets --out out/final.json
```

`astilbe choose-loss` applies the rule fixed before the pilot runs: three settings (`contrastive`, `kl4`, `kl2`), three seeds each, a margin of 0.005 in mean S, no drop of 0.01 on either set, and no failed or broken run. `astilbe choose-checkpoint` takes the checkpoint with the highest S, or a later one within 0.003 of it. `astilbe choose-loss --help` states the rule in full; [The steps behind the figures](../reproduce.md#2-choosing-the-loss) gives the runs and their values.
