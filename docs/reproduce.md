# The steps behind the figures of astilbe-ja-310m

This page gives the commands behind each figure of the [model card](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m), in order, with the values they gave.

## What was and was not checked

- **The code**: this package is the scripts that produced the figures, rewritten as one command, `astilbe`.
- **Checked against the scripts**: training, selection, the two choices, the summaries and the scoring of stored vectors. On small CPU inputs, these gave the same outputs as the scripts that were run, under transformers 5.24.0.
- **Compared as code only**: `jmteb`, `vectors` and `sets export` need MTEB, downloads and a GPU, so they were compared with the scripts as code but not run.
- **`--cut-only`**: it applies the length rule of the first JMTEB runner, which measured JaColBERTv2.5.
- **No GPU rerun**: nothing has been run again on a GPU with this package. GPU kernels are not bit-exact from run to run, and a rebuilt training file differs slightly from the one used (section 1). Expect small differences: over three training seeds, the means of the evaluation moved by 0.003 at 512 tokens and 0.009 at 8,192 tokens.

## 0. Environment

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install torch==2.15.0 "sentence-transformers[train]==6.3.0" transformers==5.27.1 \
  "astilbe[eval,fusion,phrases] @ git+https://github.com/tkhshtsh0917/astilbe@v0.1.0"
export TOKENIZERS_PARALLELISM=false
export USE_HUB_KERNELS=0

DATA=work/train/mixed-filtered.parquet   # section 1
SETS=work/sets                           # section 1: dev-ft7 and dev-jagov
RUNS=runs
OUT=out
```

Notes on this setup:

- **`USE_HUB_KERNELS=0`**: this turns off transformers' kernels from the Hub. It was set for training, for the seeds' evaluation and for encoding the stored vectors. It was not set for the other JMTEB runs. Whether it changes any value has not been checked.
- **Hardware**: every GPU step ran on one RTX 4090. Training took about 2.5 seconds per step at 32 rows.
- **Paths and outputs**:
  - Pass relative paths: outputs record the paths they are given.
  - A command makes the folder of its output when needed, and stops if the output itself exists.
  - The exception is `astilbe jmteb`, which appends to `runs.jsonl` in its `--results` folder and skips the tasks already there for the same model and length.

## 1. Data

The training file and the selection sets come from the data steps of [muscari v1.0.0](https://github.com/tkhshtsh0917/muscari/tree/v1.0.0/examples/muscari_ja_data). Its README gives the steps with `ROOT` (downloads) and `WORK` (outputs; `work` above), the pinned revisions of every model and dataset, and the time each step takes.

```bash
git clone --branch v1.0.0 https://github.com/tkhshtsh0917/muscari
cd muscari
python examples/muscari_ja_data fetch "$ROOT"
python examples/muscari_ja_data sets "$ROOT/datasets" "$WORK/sets"
python examples/muscari_ja_data pairs "$ROOT/datasets" "$WORK/sets" "$WORK/data"
# then mine, score and assemble, as in that README
```

**The training file** (`$DATA`) is `$WORK/train/mixed-filtered.parquet`.
- It has 300,460 rows of Wikipedia QA, web FAQ and web pages, in the proportion 4 : 3 : 3.
- Negatives the teacher rates as answers were removed, and rows left with fewer than four negatives were dropped.
- The file used has the SHA-256 `a2b3f20cb41e735cc2ce010d02ae550e4093a25d088453c9ac4743fa412d6043`.
- muscari's README records a rebuild of the same steps: its mined negatives were other draws, and the rows per source after the filter moved by 30 at most. A rebuilt file is close to the one used, not identical.

**The base model**:
- Training read `cl-nagoya/ruri-v3-pt-310m` from the Hub on 2026-12-18; the revision was not recorded.
- muscari's `fetch` pins it at `6bf014352f3f3ffbd1dac42541d770c969bfaf54` and stores it under `$ROOT/models/cl-nagoya/ruri-v3-pt-310m`, which can be passed as `--model`.

## 2. Choosing the loss (pilot runs)

The pilot compared three loss settings over three seeds, nine runs in all.
- **Rows**: each run trained on the first 32,000 rows after shuffling with its seed.
- **Steps**: 16 rows per step, 2,000 steps.
- **Lengths**: passages cut at 256 tokens.

A run whose training exits with an error, or whose log has a NaN loss, is marked with a `.failed` file in place of its result.

```bash
for seed in 42 43 44; do
  for arm in contrastive kl4 kl2; do
    case $arm in contrastive) loss=();; kl4) loss=(--teacher-temperature 4);; kl2) loss=(--teacher-temperature 2);; esac
    if astilbe train --kind multi --data $DATA --rows 32000 --batch-size 16 --doc-length 256 --seed $seed "${loss[@]}" \
         --out $RUNS/pilot-$arm-$seed && ! grep -q '"loss": NaN' $RUNS/pilot-$arm-$seed/log_history.json; then
      astilbe selection-score --kind multi --model $RUNS/pilot-$arm-$seed/final --sets $SETS --out $OUT/pilot/$arm-$seed.json
    else
      mkdir -p $OUT/pilot && echo failed > $OUT/pilot/$arm-$seed.failed
    fi
  done
done
astilbe choose-loss $OUT/pilot $OUT/loss.json
```

| Mean over the seeds | S | dev-ft7 | dev-jagov |
| --- | ---: | ---: | ---: |
| contrastive only | 0.7747 | 0.7956 | 0.7537 |
| + KL, teacher temperature 4 | **0.7916** | 0.8146 | 0.7686 |
| + KL, teacher temperature 2 | 0.7791 | 0.8000 | 0.7582 |

The rule (`astilbe choose-loss --help`) took the KL term at temperature 4, which was above contrastive-only by 0.0169.

## 3. The main runs and the checkpoint

One pass over the file at 32 rows per step is 9,389 steps. The dense model of the same rows and recipe (mean pooling, cosine scores scaled by 20) is trained the same way.

```bash
for kind in multi dense; do
  astilbe train --kind $kind --data $DATA --batch-size 32 --doc-length 512 --seed 42 --teacher-temperature 4 \
    --save-steps 2348,4695,7043 --out $RUNS/main-$kind
  for step in step-2348 step-4695 step-7043 final; do
    astilbe selection-score --kind $kind --model $RUNS/main-$kind/$step --sets $SETS --out $OUT/main-$kind-$step.json
  done
  astilbe choose-checkpoint $OUT/chosen-$kind.json 2348=$OUT/main-$kind-step-2348.json \
    4695=$OUT/main-$kind-step-4695.json 7043=$OUT/main-$kind-step-7043.json final=$OUT/main-$kind-final.json
done
```

| S | step 2,348 | 4,695 | 7,043 | final |
| --- | ---: | ---: | ---: | ---: |
| multi-vector | **0.7725** | 0.7557 | 0.7489 | 0.7476 |
| dense | **0.7520** | 0.7330 | 0.7358 | 0.7422 |

Both rules chose step 2,348, which is the published model. The two other seeds were stopped at the same step, with the learning-rate schedule of the full pass:

```bash
for seed in 43 44; do
  astilbe train --kind multi --data $DATA --batch-size 32 --doc-length 512 --seed $seed --teacher-temperature 4 \
    --save-steps 2348 --stop-at 2348 --out $RUNS/seed-$seed
done
```

## 4. JMTEB-lite

```bash
RETRIEVAL="JaqketRetrievalLite MrTyDiJaRetrievalLite JaGovFaqsRetrieval NLPJournalTitleAbsRetrieval.V2 \
  NLPJournalTitleIntroRetrieval.V2 NLPJournalAbsIntroRetrieval.V2 NLPJournalAbsArticleRetrieval.V2 \
  JaCWIRRetrievalLite MIRACLJaRetrievalLite MintakaRetrieval MultiLongDocRetrieval"
LONG="JaqketRetrievalLite NLPJournalTitleIntroRetrieval.V2 NLPJournalAbsIntroRetrieval.V2 \
  NLPJournalAbsArticleRetrieval.V2 MultiLongDocRetrieval"

astilbe jmteb --name $RUNS/main-multi/step-2348 --kind multi --length 512 --batch-size 32 --results $OUT/jmteb512
astilbe jmteb --name $RUNS/main-dense/step-2348 --kind dense --length 512 --batch-size 32 --results $OUT/jmteb512
astilbe jmteb --name $RUNS/main-multi/step-2348 --kind multi --length 8192 --batch-size 2 --results $OUT/jmteb8192 \
  --tasks $LONG --corpus-chunk-size 5000
astilbe jmteb --name $RUNS/main-dense/step-2348 --kind dense --length 8192 --batch-size 2 --results $OUT/jmteb8192 \
  --tasks $LONG

astilbe jmteb-summary $OUT/jmteb512/runs.jsonl
astilbe jmteb-long $OUT/jmteb8192/runs.jsonl
```

Without `--tasks`, a run covers the 16 tasks of JMTEB-lite (v1): 11 retrieval and 5 reranking. The seeds' models (`$RUNS/seed-43/step-2348`, `$RUNS/seed-44/step-2348`) are run the same way.

### The other models

Each model was run at the revision given, with `--length 512 --batch-size 32`. mLateOn and Sazanami-ColBERT-310m were also run on the five long sets at 8,192 tokens, with the options used above for the multi-vector model.

| Model | `--kind` | `--revision` | Other options |
| --- | --- | --- | --- |
| lightonai/mLateOn | multi | `1a3f1d70415f80515ee4611ce3ba96ea7f5816ca` | |
| mahiyama/Sazanami-ColBERT-310m | multi | `d8c337c7d2623266e2f848924038db97ea5a2a6f` | |
| mahiyama/Sazanami-Embed-310m | dense | `87ce8fb35901db5aea837ebf6c4dc4dda2acb0cf` | |
| cl-nagoya/ruri-v3-310m | dense | `18b60fb8c2b9df296fb4212bb7d23ef94e579cd3` | |
| LiquidAI/LFM2.5-ColBERT-350M | multi | `9772bdf797255d8693b83e84aa98e9b2d36dd0be` | `--trust-remote-code` |
| answerdotai/JaColBERTv2.5 | multi | (a local copy, below) | `--cut-only` |

- **LFM2.5-ColBERT-350M**: its own code makes the model bidirectional. With transformers 5, that code fails at earlier revisions. Without `--trust-remote-code`, the model loads but is read as a causal LFM2, which gives wrong values.
- **JaColBERTv2.5**: it is a Stanford ColBERT checkpoint whose `config.json` names `BertModel`. Sentence Transformers reads it correctly only from a copy that names `HF_ColBERT`. `--cut-only` keeps the model's own document length of 300 tokens.

  ```bash
  hf download answerdotai/JaColBERTv2.5 --revision 9a6a17ee36709801e642e3f877fd91ebffd0b27f --local-dir JaColBERTv2.5
  astilbe stanford-copy JaColBERTv2.5 JaColBERTv2.5-stanford
  astilbe jmteb --name JaColBERTv2.5-stanford --kind multi --length 512 --batch-size 32 --cut-only --results $OUT/jmteb512
  ```

- **Values from muscari's measurements**: the 8,192-token value of ruri-v3-310m, and the values of muscari-ja-310m-sae and -vocab, come from [muscari's measurements](https://tkhshtsh0917.github.io/muscari/measurements/muscari-ja/), made with MTEB 2.27.37.

| Mean nDCG@10 | 11 retrieval, 512 | 5 long, 8,192 |
| --- | ---: | ---: |
| astilbe, seeds 42 / 43 / 44 | 0.7359 / 0.7366 / 0.7337 | 0.8886 / 0.8933 / 0.8846 |
| dense, same rows | 0.7182 | 0.8293 |
| mLateOn | 0.7349 | 0.8954 |
| Sazanami-ColBERT-310m | 0.7307 | 0.8862 |
| ruri-v3-310m | 0.7383 | |
| Sazanami-Embed-310m | 0.7085 | |
| LFM2.5-ColBERT-350M | 0.6813 | |
| JaColBERTv2.5 | 0.6824 | |

### Vectors per document

The table of vectors and bytes per document in the card comes from these two outputs:

```bash
CUDA_VISIBLE_DEVICES="" astilbe vectors --model $RUNS/main-multi/step-2348 --length 512 --tasks $RETRIEVAL --check 16 \
  --out $OUT/vectors-512.json
CUDA_VISIBLE_DEVICES="" astilbe vectors --model $RUNS/main-multi/step-2348 --length 8192 --tasks $LONG --check 4 \
  --out $OUT/vectors-8192.json
```

## 5. Scoring from stored vectors

Fusion and compression are measured on vectors encoded once and stored. The three models are:

- `MULTI=$RUNS/main-multi/step-2348`
- `DENSE=$RUNS/main-dense/step-2348`
- `SPARSE`: a local copy of tkhshtsh0917/muscari-ja-310m-sae at the revision recorded as `f59dd66` (the first seven characters of the commit), made with `hf download tkhshtsh0917/muscari-ja-310m-sae --revision FULL_HASH --local-dir muscari-ja-310m-sae` and the full hash of that commit from the repository's history.

```bash
# store KIND MODEL SET LENGTH OUT: encode one set with one model, with the settings used for the figures
store() {
  local extra=()
  case $1 in
    multi) extra=(--query-length 256 --precision float32);;
    sparse) extra=(--query-dims 64 --document-dims 256);;
  esac
  if [ "$4" = 8192 ]; then
    if [ "$1" = sparse ]; then extra+=(--token-budget 8192); else extra+=(--token-budget 32768); fi
  fi
  astilbe encode --kind $1 --model $2 --set $3 --length $4 --batch-size 32 "${extra[@]}" --out $5
}
```

### Development sets: weights and compression arms

The weights were chosen on three sets:

- `dev-ft7` and `dev-jagov`, at 512 tokens;
- the dev split of MultiLongDoc, at 8,192 tokens. This split shares its corpus with the test split, so it is encoded inside one merged corpus and scored as its own part.

```bash
astilbe sets export --task MultiLongDocRetrieval --split dev --out $OUT/sets/mldr-dev
astilbe sets merge --out $OUT/sets/dev-mixed dev-ft7=$SETS/dev-ft7 dev-jagov=$SETS/dev-jagov mldr=$OUT/sets/mldr-dev
astilbe sets documents --parquet $DATA --count 150000 --seed 42 --out $OUT/sets/train-docs

for set in dev-ft7 dev-jagov; do
  store multi $MULTI $SETS/$set 512 $OUT/stores/multi-$set
  store dense $DENSE $SETS/$set 512 $OUT/stores/dense-$set
  store sparse $SPARSE $SETS/$set 512 $OUT/stores/sparse-$set
  for kind in multi dense sparse; do
    astilbe score --store $OUT/stores/$kind-$set --out $OUT/scores/$set/$kind.npy
  done
  astilbe score --store $OUT/stores/multi-$set --weights idf --out $OUT/scores/$set/multi-idf.npy
done
store multi $MULTI $OUT/sets/dev-mixed 8192 $OUT/stores/multi-mixed
store dense $DENSE $OUT/sets/dev-mixed 8192 $OUT/stores/dense-mixed
store sparse $SPARSE $OUT/sets/dev-mixed 8192 $OUT/stores/sparse-mixed
for kind in multi dense sparse; do
  astilbe score --store $OUT/stores/$kind-mixed --out $OUT/scores/mixed/$kind.npy
  astilbe score --store $OUT/stores/$kind-mixed --part mldr --out $OUT/scores/dev-long/$kind.npy
done
astilbe score --store $OUT/stores/multi-mixed --weights idf --part mldr --out $OUT/scores/dev-long/multi-idf.npy
astilbe parts --set $OUT/sets/dev-mixed --part mldr --scores $OUT/scores/mixed --out-set $OUT/sets/dev-long \
  --out-scores $OUT/scores/dev-long-sliced
store multi $MULTI $OUT/sets/train-docs 512 $OUT/stores/multi-train

astilbe fuse select --out $OUT/fusion-dev.json dev-ft7=$SETS/dev-ft7:$OUT/scores/dev-ft7 \
  dev-jagov=$SETS/dev-jagov:$OUT/scores/dev-jagov dev-long=$OUT/sets/dev-long:$OUT/scores/dev-long

for set in dev-ft7 dev-jagov; do
  astilbe compress --set $SETS/$set --store $OUT/stores/multi-$set --pca-from $OUT/stores/multi-train \
    --out $OUT/compress-$set.json
done
astilbe compress --set $OUT/sets/dev-mixed --store $OUT/stores/multi-mixed --part mldr \
  --pca-from $OUT/stores/multi-train --out $OUT/compress-dev-long.json
```

`fuse select` chose μ = 0.1 for the multi-vector + sparse sum, on the mean over the three sets. Compression arms that lowered that mean by more than 0.02 were left out, a rule fixed before the run:

| nDCG@10 | dev-ft7 | dev-jagov | dev-long | mean | change | kept |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| none | 0.8123 | 0.7326 | 0.6254 | 0.7234 | | |
| int8 | 0.8114 | 0.7321 | 0.6253 | 0.7230 | −0.0004 | yes |
| sign bits | 0.8059 | 0.7010 | 0.5576 | 0.6882 | −0.0352 | no |
| PCA to 64 | 0.8035 | 0.6935 | 0.5780 | 0.6917 | −0.0317 | no |
| bunsetsu | 0.7971 | 0.7189 | 0.5866 | 0.7009 | −0.0225 | no |
| Ward, ×2 | 0.8093 | 0.7288 | 0.6206 | 0.7195 | −0.0039 | yes |
| Ward, ×3 | 0.8075 | 0.7232 | 0.6073 | 0.7126 | −0.0108 | yes |
| Ward, ×4 | 0.8040 | 0.7026 | 0.5971 | 0.7012 | −0.0222 | no |

### Test sets, measured once

Each test set is exported, encoded and scored once at its length: 512 tokens for the 11 retrieval tasks, 8,192 for the 5 long sets. A set is named `LENGTH-TASK`.

```bash
for item in $(for t in $RETRIEVAL; do echo 512:$t; done) $(for t in $LONG; do echo 8192:$t; done); do
  length=${item%%:*} task=${item#*:} name=$length-$task
  [ -e $OUT/test-sets/$task ] || astilbe sets export --task $task --split test --out $OUT/test-sets/$task
  store multi $MULTI $OUT/test-sets/$task $length $OUT/test-stores/multi-$name
  store dense $DENSE $OUT/test-sets/$task $length $OUT/test-stores/dense-$name
  store sparse $SPARSE $OUT/test-sets/$task $length $OUT/test-stores/sparse-$name
  for kind in multi dense sparse; do
    astilbe score --store $OUT/test-stores/$kind-$name --out $OUT/test-scores/$name/$kind.npy
  done
  astilbe score --store $OUT/test-stores/multi-$name --weights idf --out $OUT/test-scores/$name/multi-idf.npy
  astilbe fuse apply --selected $OUT/fusion-dev.json --out $OUT/fusion/$name.json \
    $name=$OUT/test-sets/$task:$OUT/test-scores/$name
  astilbe compress --set $OUT/test-sets/$task --store $OUT/test-stores/multi-$name --arms int8,ward2,ward3 \
    --out $OUT/compression/$name.json
done

checks() { for t in $2; do echo "$t=$OUT/test-sets/$t:$OUT/test-scores/$1-$t"; done; }
astilbe scoring-check --runs $OUT/jmteb512/runs.jsonl --multi main-multi/step-2348 --dense main-dense/step-2348 \
  --length 512 --out $OUT/check-512.json $(checks 512 "$RETRIEVAL")
astilbe scoring-check --runs $OUT/jmteb8192/runs.jsonl --multi main-multi/step-2348 --dense main-dense/step-2348 \
  --length long --out $OUT/check-long.json $(checks 8192 "$LONG")

astilbe fusion-summary --selected $OUT/fusion-dev.json --out $OUT/fusion-test.json $OUT/fusion/*.json
astilbe compression-summary --baseline $OUT/fusion-test.json --out $OUT/compression-test.json $OUT/compression/*.json
```

- **`scoring-check`**: it compares the stored scores with the values MTEB recorded for the same models. They must agree within 0.001 at 512 tokens and 0.002 at 8,192. They did on every set.
- **Bytes in the card**: each arm's ratio is its `bytes_per_document` divided by the float16 size of the uncompressed vectors of a document (256 bytes for each of the `vectors_per_document` of the `int8` arm, which keeps every vector), averaged over the 16 test sets.

| Mean nDCG@10, from stored vectors | 11 retrieval, 512 | 5 long, 8,192 |
| --- | ---: | ---: |
| astilbe | 0.7359 | 0.8889 |
| astilbe + 0.1 × muscari-ja-310m-sae | 0.7578 | 0.8844 |
| muscari-ja-310m-sae, 64 / 256 weights | 0.7336 | 0.8459 |
| int8 | 0.7359 | 0.8888 |
| Ward, half the vectors | 0.7336 | 0.8887 |
| Ward, a third of the vectors | 0.7313 | 0.8855 |
