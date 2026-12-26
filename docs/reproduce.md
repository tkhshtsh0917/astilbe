# Example: astilbe-ja-310m

[tkhshtsh0917/astilbe-ja-310m](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m) is a Japanese model of 310 million parameters made with this toolkit. Training and evaluation, in today's commands:

```bash
astilbe train --model cl-nagoya/ruri-v3-pt-310m --data-files mixed-filtered.parquet \
  --query-column anc --positive-column pos --negative-columns neg \
  --positive-score-column pos_score --negative-score-columns neg_scores \
  --query-prompt "検索クエリ: " --document-prompt "検索文書: " \
  --saved-query-length 256 --saved-document-length 512 \
  --teacher-temperature 4 --contrastive-weight 0 --stop-at 2348 --out-dir runs/seed-42

astilbe mteb --model runs/seed-42/final --benchmark jmteb-lite --results out/512
```

How its settings were chosen and everything measured on it is kept with the weights, in the repository of the model:

| Looking for | Now in |
| --- | --- |
| how to use it | [the model card](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m) |
| the training data and its licenses, the choice of the loss and of the checkpoint | [Training](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m/blob/main/docs/training.md) |
| JMTEB-lite, task by task, next to other models | [Evaluation, JMTEB-lite](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m/blob/main/docs/evaluation.md#jmteb-lite) |
| int8, and vectors merged with and without the prompt kept apart | [Evaluation, compression](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m/blob/main/docs/evaluation.md#compression) |
| the values in a PLAID index | [Evaluation, in a PLAID index](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m/blob/main/docs/evaluation.md#in-a-plaid-index) |
| the values behind each first stage, and in the engines | [Evaluation, behind a first stage](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m/blob/main/docs/evaluation.md#behind-a-first-stage) |
| how the weight of muscari's score was chosen | [Evaluation, with a sparse model](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m/blob/main/docs/evaluation.md#with-a-sparse-model) |

The [page of 0.2.2](https://github.com/tkhshtsh0917/astilbe/blob/v0.2.2/docs/reproduce.md) has every command as it was run.
