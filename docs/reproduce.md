# The steps behind the figures of astilbe-ja-310m

This page gives the commands behind each figure of the [model card](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m), in order, with the values they gave.

## What was and was not checked

- **The code**: this package is the scripts that produced the figures, rewritten as one command, `astilbe`.
- **Run with this package**: fusion and compression of the published model (section 5) were measured with the package itself, from the export of the test sets on.
- **Checked against the scripts**: training, selection, the two choices, the summaries and the scoring of stored vectors. On small CPU inputs, these gave the same outputs as the scripts that were run, under transformers 5.24.0. For training without the contrastive term, the weights and the logs were identical.
- **Merging with the prompt kept apart** (section 5): `examples/pooling` is a shorter form of the script that was run. On two development sets, both gave the same values to four decimals in every arm. The test values have not been measured again with the shorter form.
- **The PLAID index** (section 6): the scripts of `examples/plaid` are those that were run, without a check of the exact scores against section 5. That check passed on every set.
- **Behind a first stage** (section 7): the scripts of `examples/two_stage` are shorter forms of those that were run.
    - `first_stages.py` and `summarize.py` gave the same values for every query and the same losses: the first on a part of a development set (300 queries, 6,002 documents), the second on the results of the 11 test sets.
    - `in_qdrant.py` was run against a Qdrant server on that part and gave the same values as the longer script.
    - `in_opensearch.py` and `in_elasticsearch.py` were run against OpenSearch 3.10.1 and Elasticsearch 9.6.0 on the whole of JaGovFaqs. Every value was within 0.0003 of the one computed without an engine. `bm25.py` gave the same 1,000 documents in the same order as the longer script, for every query of that set.
- **Compared as code only**: `jmteb` and `vectors` need MTEB, downloads and a GPU, so they were compared with the scripts as code but not run.
- **`--cut-only`**: it applies the length rule of the first JMTEB runner, which measured JaColBERTv2.5.
- **No GPU rerun**: training and JMTEB-lite have not been run again on a GPU with this package. GPU kernels are not bit-exact from run to run, and a rebuilt training file differs slightly from the one used (section 1). Expect small differences: over three training seeds, the means of the evaluation moved by 0.008 at 512 tokens and 0.009 at 8,192 tokens.

## 0. Environment

```bash
git clone --branch v0.2.2 https://github.com/tkhshtsh0917/astilbe && cd astilbe
uv venv --python 3.12 && source .venv/bin/activate
uv pip install torch==2.15.0 "sentence-transformers[train]==6.3.0" transformers==5.27.1 ".[eval,fusion,phrases]"
export TOKENIZERS_PARALLELISM=false
export USE_HUB_KERNELS=0

DATA=work/train/mixed-filtered.parquet   # section 1
SETS=work/sets                           # section 1: dev-ft7 and dev-jagov
RUNS=runs
OUT=out
```

Every command below runs in this folder, unless it says otherwise.

Notes on this setup:

- **`USE_HUB_KERNELS=0`**: this turns off transformers' kernels from the Hub. It was set for training, for the JMTEB runs of this model at all three seeds and for encoding the stored vectors. It was not set for the JMTEB runs of the other models. Whether it changes any value has not been checked.
- **Hardware**: every GPU step ran on one RTX 4090. Training took about 2.5 seconds per step at 32 rows.
- **Paths and outputs**:
    - Pass relative paths: outputs record the paths they are given.
    - A command makes the folder of its output when needed, and stops if the output itself exists.
    - The exception is `astilbe jmteb`, which appends to `runs.jsonl` in its `--results` folder and skips the tasks already there for the same model and length.

## 1. Data

The training file and the selection sets come from the data steps of [muscari v1.0.0](https://github.com/tkhshtsh0917/muscari/tree/v1.0.0/examples/muscari_ja_data). Its README gives the steps with `ROOT` (downloads) and `WORK` (outputs; `work` above), the pinned revisions of every model and dataset, and the time each step takes.

```bash
git clone --branch v1.0.0 https://github.com/tkhshtsh0917/muscari
python muscari/examples/muscari_ja_data fetch "$ROOT"
python muscari/examples/muscari_ja_data sets "$ROOT/datasets" "$WORK/sets"
python muscari/examples/muscari_ja_data pairs "$ROOT/datasets" "$WORK/sets" "$WORK/data"
# then mine, score and assemble, as in that README (its paths start in the muscari folder)
```

**The training file** (`$DATA`) is `$WORK/train/mixed-filtered.parquet`.
- It has 300,460 rows of Wikipedia QA, web FAQ and web pages, in the proportion 4 : 3 : 3.
- Negatives the teacher rates as answers were removed, and rows left with fewer than four negatives were dropped.
- The file used has the SHA-256 `a2b3f20cb41e735cc2ce010d02ae550e4093a25d088453c9ac4743fa412d6043`.
- muscari's README records a rebuild of the same steps: its mined negatives were other draws, and the rows per source after the filter moved by 30 at most. A rebuilt file is close to the one used, not identical.

**The base model**:
- Training read `cl-nagoya/ruri-v3-pt-310m` from the Hub on 2026-12-18; the revision was not recorded.
- muscari's `fetch` pins it at `6bf014352f3f3ffbd1dac42541d770c969bfaf54` and stores it under `$ROOT/models/cl-nagoya/ruri-v3-pt-310m`, which can be passed as `--model`.

## 2. Choosing the loss

The loss of the published model was chosen in two steps: the teacher's temperature and the checkpoint first, for version 0.1.0 of the model, and then the weight of the contrastive term.

### The teacher's temperature (pilot runs)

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

### The checkpoint

One pass over the file at 32 rows per step is 9,389 steps. The checkpoint was chosen with both terms in the loss. The dense model of the same rows (mean pooling, cosine scores scaled by 20, both terms) is trained the same way.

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

| nDCG@10 | before training | step 2,348 | 4,695 | 7,043 | final |
| --- | ---: | ---: | ---: | ---: | ---: |
| multi-vector: S | 0.7696 | **0.7725** | 0.7557 | 0.7489 | 0.7476 |
| multi-vector: dev-ft7 | 0.7541 | 0.8123 | 0.8222 | 0.8295 | 0.8308 |
| multi-vector: dev-jagov | 0.7851 | 0.7326 | 0.6891 | 0.6684 | 0.6644 |
| dense: S | | **0.7520** | 0.7330 | 0.7358 | 0.7422 |

Both rules chose step 2,348. For the multi-vector model this is a trade-off: longer training raised dev-ft7 and lowered dev-jagov, and S weighs the two equally.

### The weight of the contrastive term

With the temperature and the step kept, the contrastive term was then taken out (`--contrastive-weight 0`): the model learns from the teacher's scores of each row's five passages alone, without the passages of the other rows of the batch as negatives.

| Mean over seeds 42, 43 and 44 | S | dev-ft7 | dev-jagov |
| --- | ---: | ---: | ---: |
| contrastive term with weight 1 | 0.7736 | 0.8129 | 0.7342 |
| contrastive term with weight 0 | **0.7880** | 0.8129 | 0.7631 |

- **How it was chosen**: it was one of five changes tried at seed 42; the others were a lower learning rate, training the projection alone first, and leaving out the mqa-ja or the JFWIR rows.
    - The rule fixed for the five runs took the largest gain in S among the changes that lowered neither the long documents nor the queries with several conditions beyond a set margin. It selected leaving out the JFWIR rows (S 0.8041 against 0.7913 for this change, and 0.7725 before).
    - This change, which had gained the most on the long documents and on the queries with several conditions, was carried on after those results were seen. It was then trained at seeds 43 and 44, under conditions fixed before those runs, and met them. Leaving out the JFWIR rows alone was not taken further.
    - Two combinations, this change with either source left out as well, were tried at seed 42. Leaving out the JFWIR rows raised S by a further 0.006. Neither raised the mean that the rule for this step looked at, that of dev-jagov and the validation questions below.
- **What it was judged on**: the two selection sets, a small set of long documents made from the training and dev splits of MultiLongDoc, the full dev split of MultiLongDoc at 8,192 tokens (seed 42 only), a synthetic set of queries with several conditions, and the validation questions of eight JMTEB-lite sets. dev-jagov, the full dev split and the validation questions are searched in the documents of the test sets. The test values of version 0.1.0 were known when these changes were planned. Except for the full dev split (section 5), the package has no commands for these sets, nor for the changes that were not kept.
- **Not tried**: weights between 0 and 1, and other checkpoints without the contrastive term. Step 2,348 is taken over from the runs above.

## 3. The published model

```bash
for seed in 42 43 44; do
  astilbe train --kind multi --data $DATA --batch-size 32 --doc-length 512 --seed $seed --teacher-temperature 4 \
    --contrastive-weight 0 --stop-at 2348 --out $RUNS/seed-$seed
done
```

The runs stop at step 2,348 of the full pass's learning-rate schedule. The published model is `$RUNS/seed-42/final`; the other two seeds show the spread.

## 4. JMTEB-lite

```bash
RETRIEVAL="JaqketRetrievalLite MrTyDiJaRetrievalLite JaGovFaqsRetrieval NLPJournalTitleAbsRetrieval.V2 \
  NLPJournalTitleIntroRetrieval.V2 NLPJournalAbsIntroRetrieval.V2 NLPJournalAbsArticleRetrieval.V2 \
  JaCWIRRetrievalLite MIRACLJaRetrievalLite MintakaRetrieval MultiLongDocRetrieval"
LONG="JaqketRetrievalLite NLPJournalTitleIntroRetrieval.V2 NLPJournalAbsIntroRetrieval.V2 \
  NLPJournalAbsArticleRetrieval.V2 MultiLongDocRetrieval"

astilbe jmteb --name $RUNS/seed-42/final --kind multi --length 512 --batch-size 32 --results $OUT/jmteb512
astilbe jmteb --name $RUNS/main-dense/step-2348 --kind dense --length 512 --batch-size 32 --results $OUT/jmteb512
astilbe jmteb --name $RUNS/seed-42/final --kind multi --length 8192 --batch-size 2 --results $OUT/jmteb8192 \
  --tasks $LONG --corpus-chunk-size 5000
astilbe jmteb --name $RUNS/main-dense/step-2348 --kind dense --length 8192 --batch-size 2 --results $OUT/jmteb8192 \
  --tasks $LONG

astilbe jmteb-summary $OUT/jmteb512/runs.jsonl
astilbe jmteb-long $OUT/jmteb8192/runs.jsonl
```

Without `--tasks`, a run covers the 16 tasks of JMTEB-lite (v1): 11 retrieval and 5 reranking. The other seeds' models (`$RUNS/seed-43/final`, `$RUNS/seed-44/final`) are run the same way on the retrieval tasks.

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
| astilbe, seeds 42 / 43 / 44 | 0.7480 / 0.7511 / 0.7428 | 0.9009 / 0.8915 / 0.8982 |
| dense, same rows, both loss terms | 0.7182 | 0.8293 |
| mLateOn | 0.7349 | 0.8954 |
| Sazanami-ColBERT-310m | 0.7307 | 0.8862 |
| ruri-v3-310m | 0.7383 | |
| Sazanami-Embed-310m | 0.7085 | |
| LFM2.5-ColBERT-350M | 0.6813 | |
| JaColBERTv2.5 | 0.6824 | |

### Vectors per document

These commands count the vectors per document:

```bash
CUDA_VISIBLE_DEVICES="" astilbe vectors --model $RUNS/seed-42/final --length 512 --tasks $RETRIEVAL --check 16 \
  --out $OUT/vectors-512.json
CUDA_VISIBLE_DEVICES="" astilbe vectors --model $RUNS/seed-42/final --length 8192 --tasks $LONG --check 4 \
  --out $OUT/vectors-8192.json
```

The table in the card has the counts of the vectors stored in section 5. They are the same at one decimal, apart from two sets at 8,192 tokens: `astilbe vectors` gave 5,931.6 for MultiLongDoc and 8,082.1 for NLP Journal abs-article, the stored vectors 5,932.5 and 8,082.2. The cause was not looked into.

## 5. Scoring from stored vectors

Fusion and compression are measured on vectors encoded once and stored. The two models are:

- `MULTI=$RUNS/seed-42/final`
- `SPARSE`: a local copy of tkhshtsh0917/muscari-ja-310m-sae at the commit `f59dd665b5959cfb69ef81502d97d7fd4cff8226`, made with `hf download tkhshtsh0917/muscari-ja-310m-sae --revision COMMIT --local-dir muscari-ja-310m-sae`.

```bash
# store KIND MODEL SET LENGTH OUT [OPTION...]: encode one set with one model, with the settings used for the figures
store() {
  local kind=$1 model=$2 set=$3 length=$4 out=$5 extra
  shift 5
  case $kind in
    multi) extra=(--query-length 256 --precision float32); [ $length = 8192 ] && extra+=(--token-budget 32768);;
    sparse) extra=(--query-dims 64 --document-dims 256); [ $length = 8192 ] && extra+=(--token-budget 8192);;
  esac
  astilbe encode --kind $kind --model $model --set $set --length $length --batch-size 32 "${extra[@]}" "$@" --out $out
}
```

### Development sets: the weight of the sparse score

Three sets were scored:

- `dev-ft7` and `dev-jagov`, at 512 tokens;
- the dev split of MultiLongDoc, at 8,192 tokens. It has the documents of the test split, so the stores of the test split supply its document side.

```bash
task=MultiLongDocRetrieval
for split in test dev; do astilbe sets export --task $task --split $split --out $OUT/sets/$task-$split; done

for kind in multi sparse; do
  [ $kind = multi ] && model=$MULTI || model=$SPARSE
  store $kind $model $OUT/sets/$task-test 8192 $OUT/stores/$kind-8192-$task
  store $kind $model $OUT/sets/$task-dev 8192 $OUT/stores/$kind-dev-long --documents-from $OUT/stores/$kind-8192-$task
  astilbe score --store $OUT/stores/$kind-dev-long --out $OUT/scores/dev-long/$kind.npy
  for set in dev-ft7 dev-jagov; do
    store $kind $model $SETS/$set 512 $OUT/stores/$kind-$set
    astilbe score --store $OUT/stores/$kind-$set --out $OUT/scores/$set/$kind.npy
  done
done

astilbe fuse select --out $OUT/fusion-dev.json dev-ft7=$SETS/dev-ft7:$OUT/scores/dev-ft7 \
  dev-jagov=$SETS/dev-jagov:$OUT/scores/dev-jagov dev-long=$OUT/sets/$task-dev:$OUT/scores/dev-long
astilbe fuse select --out $OUT/fusion-dev-512.json dev-ft7=$SETS/dev-ft7:$OUT/scores/dev-ft7 \
  dev-jagov=$SETS/dev-jagov:$OUT/scores/dev-jagov
```

| Mean nDCG@10, by the weight of the sparse score | 0 | 0.1 | 0.2 | 0.3 | 0.5 | 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| the three sets | **0.7676** | 0.7566 | 0.7459 | 0.7367 | 0.7226 | 0.7120 |
| dev-ft7 and dev-jagov (512 tokens) | 0.7913 | **0.8035** | 0.8040 | 0.8023 | 0.7981 | 0.7902 |

**The rule was changed once, after these values were seen and before any fused test score of this model was computed**. The fused test scores of version 0.1.0, with the same weight, were known: 0.022 higher at 512 tokens and 0.005 lower at 8,192.

- **First rule**: one weight for both lengths, chosen on the three sets. It selected 0, that is, no fusion. At a weight of 0.1, the two sets at 512 tokens rose (dev-ft7 0.8153 to 0.8252, dev-jagov 0.7673 to 0.7819) and the long one fell (0.7203 to 0.6628).
- **Second rule**: a weight for texts read at 512 tokens only, chosen on the two sets of that length. It selected 0.1, the smaller of two weights within 0.001 of each other. The fusion was to be reported as useful only if the mean of the 11 test sets gained at least 0.01.

### Test sets, measured once

Each test set is exported, encoded and scored once at its length: 512 tokens for the 11 retrieval tasks, 8,192 for the 5 long sets. A set is named `LENGTH-TASK`.

```bash
for item in $(for t in $RETRIEVAL; do echo 512:$t; done) $(for t in $LONG; do echo 8192:$t; done); do
  length=${item%%:*} task=${item#*:} name=$length-$task
  [ -e $OUT/sets/$task-test ] || astilbe sets export --task $task --split test --out $OUT/sets/$task-test
  for kind in multi sparse; do
    [ $kind = multi ] && model=$MULTI || model=$SPARSE
    [ -e $OUT/stores/$kind-$name ] || store $kind $model $OUT/sets/$task-test $length $OUT/stores/$kind-$name
    astilbe score --store $OUT/stores/$kind-$name --out $OUT/scores/$name/$kind.npy
  done
  astilbe fuse apply --selected $OUT/fusion-dev-512.json --out $OUT/fusion/$name.json \
    $name=$OUT/sets/$task-test:$OUT/scores/$name
  astilbe compress --set $OUT/sets/$task-test --store $OUT/stores/multi-$name --arms int8,ward2,ward3 \
    --out $OUT/compression/$name.json
done

checks() { for t in $2; do echo "$t=$OUT/sets/$t-test:$OUT/scores/$1-$t"; done; }
astilbe scoring-check --runs $OUT/jmteb512/runs.jsonl --multi seed-42/final --length 512 \
  --out $OUT/check-512.json $(checks 512 "$RETRIEVAL")
astilbe scoring-check --runs $OUT/jmteb8192/runs.jsonl --multi seed-42/final --length long \
  --out $OUT/check-long.json $(checks 8192 "$LONG")

astilbe fusion-summary --selected $OUT/fusion-dev-512.json --out $OUT/fusion-test.json $OUT/fusion/*.json
astilbe compression-summary --baseline $OUT/fusion-test.json --out $OUT/compression-test.json $OUT/compression/*.json
```

- **`scoring-check`**: it compares the stored scores with the values MTEB recorded for the same model. They must agree within 0.001 at 512 tokens and 0.002 at 8,192. They did on every set.
- **The compression arms** are the three that the development sets kept for version 0.1.0 of the model. The others (sign bits, PCA to 64 dimensions, one vector per bunsetsu, a quarter of the vectors) were not measured with this one.
- **Bytes in the card**: each arm's ratio is its `bytes_per_document` divided by the float16 size of the uncompressed vectors of a document (256 bytes for each of the `vectors_per_document` of the `int8` arm, which keeps every vector), averaged over the 16 test sets.

| nDCG@10 | astilbe | muscari | astilbe + 0.1 × muscari | int8 | ward2 | ward3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **11 retrieval, 512** | **0.7481** | **0.7336** | **0.7618** | **0.7482** | **0.7393** | **0.6857** |
| **5 long, 8,192** | **0.9010** | **0.8459** | **0.8925** | **0.9010** | **0.8955** | **0.8575** |
| JaCWIR, 512 | 0.9384 | 0.9082 | 0.9409 | 0.9378 | 0.9317 | 0.9234 |
| JaGovFaqs, 512 | 0.7427 | 0.7278 | 0.7601 | 0.7429 | 0.6938 | 0.6148 |
| Jaqket, 512 | 0.7451 | 0.7254 | 0.7566 | 0.7474 | 0.7398 | 0.7064 |
| MIRACLJa, 512 | 0.7597 | 0.6913 | 0.7689 | 0.7599 | 0.7612 | 0.7538 |
| Mintaka, 512 | 0.2873 | 0.2333 | 0.2824 | 0.2871 | 0.2597 | 0.2451 |
| MrTyDiJa, 512 | 0.6638 | 0.6167 | 0.6691 | 0.6631 | 0.6556 | 0.6369 |
| MultiLongDoc, 512 | 0.2996 | 0.3876 | 0.3754 | 0.3000 | 0.3012 | 0.2221 |
| NLPJournalAbsArticle, 512 | 0.9526 | 0.9554 | 0.9646 | 0.9528 | 0.9506 | 0.7907 |
| NLPJournalAbsIntro, 512 | 0.9533 | 0.9560 | 0.9623 | 0.9531 | 0.9470 | 0.7799 |
| NLPJournalTitleAbs, 512 | 0.9857 | 0.9800 | 0.9878 | 0.9857 | 0.9855 | 0.9787 |
| NLPJournalTitleIntro, 512 | 0.9010 | 0.8880 | 0.9122 | 0.9010 | 0.9060 | 0.8912 |
| Jaqket, 8,192 | 0.8153 | 0.7237 | 0.8146 | 0.8153 | 0.8109 | 0.7792 |
| MultiLongDoc, 8,192 | 0.7256 | 0.5470 | 0.6760 | 0.7256 | 0.7036 | 0.6243 |
| NLPJournalAbsArticle, 8,192 | 0.9973 | 0.9963 | 0.9980 | 0.9973 | 0.9951 | 0.9727 |
| NLPJournalAbsIntro, 8,192 | 0.9895 | 0.9925 | 0.9925 | 0.9895 | 0.9902 | 0.9387 |
| NLPJournalTitleIntro, 8,192 | 0.9773 | 0.9698 | 0.9815 | 0.9774 | 0.9778 | 0.9727 |

- **Fusion**: at 512 tokens the weight of 0.1 adds 0.0137 to the mean, more than the 0.01 asked for. At 8,192 tokens it takes 0.0085 away: MultiLongDoc falls by 0.0496, and the other four move by −0.0007 to +0.0042; the weight was not chosen for that length, and the fusion is not recommended there.
- **Compression** (`compression-summary`): int8 is "same". Half the vectors (ward2) are "nearly kept", 0.0088 and 0.0055 below the uncompressed means. A third of the vectors (ward3) is 0.0624 and 0.0435 below.
- These are values of the published seed only.

### Merged with the prompt kept apart

`ward2` and `ward3` above merge every vector of a document, the prompt's included. That is why this model loses so much with them. The vector of the last token of the document prompt, `:`, is nearly the same in every document (cosine 0.997 or more between documents of the development sets examined), and on three of those four sets 52 to 55% of the query tokens match it best (14% on the fourth). It is a common floor under the scores. Merged with words of the text, the floor differs from document to document.

Sentence Transformers' `HierarchicalTokenPooling` can keep leading vectors out of the merging. Four are needed here: the start token and the three tokens of the prompt, `検索`, `文書` and `:`. (The space after `:` is a token of its own before some texts; it is merged like the text.) [examples/pooling](https://github.com/tkhshtsh0917/astilbe/tree/v0.2.2/examples/pooling) scores the stored vectors after it:

```bash
for t in $RETRIEVAL; do
  python examples/pooling/score.py --set $OUT/sets/$t-test --store $OUT/stores/multi-512-$t \
    --factors 2,3 --protected 1,4 --leave-out 3 --out $OUT/pooling/512-$t.json
  python examples/pooling/score.py --set $OUT/sets/$t-test --store $OUT/stores/multi-512-$t \
    --factors 4 --protected 4 --out $OUT/pooling-quarter/512-$t.json
done
for t in $LONG; do
  python examples/pooling/score.py --set $OUT/sets/$t-test --store $OUT/stores/multi-8192-$t \
    --factors 2,3 --protected 4 --out $OUT/pooling/8192-$t.json
done
```

- **Rule, fixed before these values were seen**: a number of vectors is recommended if the mean of the 11 tasks and that of the 5 long sets each fall by at most 0.01, and every task that falls by 0.02 or more is named in the card. The values of `ward2` and `ward3` above were known.
- **Check**: the unmerged values had to agree with the ones above, within 0.001 at 512 tokens and 0.002 at 8,192. They did on every set.
- `--workers` sets the number of merging processes; by default there is one per processor. Merging takes most of the time on long documents.

| nDCG@10 | all vectors | half, 4 kept apart | a third, 4 kept apart | a quarter, 4 kept apart | half, 1 kept apart | a third, 1 kept apart | without the vector of `:` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **11 retrieval, 512** | **0.7481** | **0.7449** | **0.7382** | **0.7322** | **0.7370** | **0.6884** | **0.6907** |
| **5 long, 8,192** | **0.9010** | **0.8990** | **0.8970** | | | | |
| JaCWIR, 512 | 0.9384 | 0.9309 | 0.9203 | 0.9092 | 0.9319 | 0.9216 | 0.9380 |
| JaGovFaqs, 512 | 0.7427 | 0.7329 | 0.7098 | 0.6841 | 0.6911 | 0.6049 | 0.6789 |
| Jaqket, 512 | 0.7451 | 0.7458 | 0.7418 | 0.7329 | 0.7412 | 0.7074 | 0.7213 |
| MIRACLJa, 512 | 0.7597 | 0.7592 | 0.7550 | 0.7429 | 0.7577 | 0.7548 | 0.7591 |
| Mintaka, 512 | 0.2873 | 0.2686 | 0.2595 | 0.2704 | 0.2390 | 0.2277 | 0.2460 |
| MrTyDiJa, 512 | 0.6638 | 0.6580 | 0.6396 | 0.6330 | 0.6575 | 0.6409 | 0.6633 |
| MultiLongDoc, 512 | 0.2996 | 0.3064 | 0.3022 | 0.3002 | 0.2978 | 0.2189 | 0.2511 |
| NLPJournalAbsArticle, 512 | 0.9526 | 0.9526 | 0.9529 | 0.9511 | 0.9500 | 0.8210 | 0.8039 |
| NLPJournalAbsIntro, 512 | 0.9533 | 0.9498 | 0.9502 | 0.9508 | 0.9493 | 0.8036 | 0.6612 |
| NLPJournalTitleAbs, 512 | 0.9857 | 0.9847 | 0.9849 | 0.9806 | 0.9853 | 0.9811 | 0.9846 |
| NLPJournalTitleIntro, 512 | 0.9010 | 0.9051 | 0.9037 | 0.8986 | 0.9066 | 0.8910 | 0.8898 |
| Jaqket, 8,192 | 0.8153 | 0.8149 | 0.8122 | | | | |
| MultiLongDoc, 8,192 | 0.7256 | 0.7143 | 0.7078 | | | | |
| NLPJournalAbsArticle, 8,192 | 0.9973 | 0.9973 | 0.9973 | | | | |
| NLPJournalAbsIntro, 8,192 | 0.9895 | 0.9910 | 0.9912 | | | | |
| NLPJournalTitleIntro, 8,192 | 0.9773 | 0.9774 | 0.9763 | | | | |

- **Half** as many vectors lower the means by 0.0032 and 0.0020, and no task by 0.02 or more.
- **A third** as many lower them by 0.0099 and 0.0041. That is within the rule, but only just at 512 tokens: when the queries of each task are resampled, the fall is above 0.01 in 47% of the draws. JaGovFaqs falls by 0.033, Mintaka by 0.028 and Mr. TyDi by 0.024.
- **A quarter** as many lower the mean at 512 tokens by 0.0159, which is over the limit. It was not measured at 8,192.
- **One vector kept apart** is the default of the class. It lowers the mean at 512 tokens by 0.0111 and 0.0597.
- **Vectors left**: averaged over the 16 sets, 52% and 36% with four kept apart.
- These are values of the published seed only.

## 6. In a PLAID index

The scripts are in [examples/plaid](https://github.com/tkhshtsh0917/astilbe/tree/v0.2.2/examples/plaid). fast-plaid is built for a given version of PyTorch, so the index has an environment of its own. The figures used version 1.7.0 for PyTorch 2.8 with CUDA 12.8 (`fast-plaid==1.7.0.280`), and one RTX 4090.

```bash
uv venv --python 3.12 .venv-plaid
uv pip install --python .venv-plaid/bin/python torch==2.8.0 fast-plaid==1.7.0.280 numpy
PLAID_PYTHON=.venv-plaid/bin/python   # index.py runs with this one, the other scripts with that of astilbe

for item in $(for t in $RETRIEVAL; do echo 512:$t; done) 8192:MultiLongDocRetrieval; do
  task=${item#*:} name=${item%%:*}-$task
  store=$OUT/stores/multi-$name pooled=$OUT/pooled/$name rankings=$OUT/plaid/$name
  python examples/plaid/pool.py --store $store --out $pooled

  # index VECTORS BITS PROBES ARM: run in the environment of fast-plaid
  index() {
    $PLAID_PYTHON examples/plaid/index.py --vectors $1 --queries $store/queries --nbits $2 --probes $3 \
      --index $OUT/scratch/$name-$4-$2bit --out $rankings/$4-$2bit.json
  }
  index $store/documents 4 8,32 none
  index $store/documents 2 8 none
  index $pooled/ward2 4 8 ward2
  index $pooled/ward3 4 8 ward3

  python examples/plaid/evaluate.py --set $OUT/sets/$task-test --store $store --pooled $pooled --rankings $rankings \
    --out $OUT/plaid/$name.json
done
```

- **Settings**: the defaults of PyLate, which uses the same library: 4 bits, 8 centroids probed per query token, up to 8,192 documents scored in full, 4 k-means iterations, seed 42. One differs: k-means runs without the Triton kernels, whose results vary between runs. Nothing was tuned.
- **Rule, fixed beforehand**: the index is reported as usable if 4 bits per component, without pooling, lower the mean of the 11 tasks by at most 0.01.

| nDCG@10 (difference from exact scoring) | all vectors, 4 bits | all vectors, 2 bits | half as many vectors, 4 bits | a third as many vectors, 4 bits |
| --- | ---: | ---: | ---: | ---: |
| **11 retrieval, 512** | **0.7490 (+0.0009)** | **0.7456 (−0.0025)** | **0.7387 (−0.0006)** | **0.6836 (−0.0021)** |
| JaCWIR, 512 | 0.9379 (−0.0005) | 0.9387 (+0.0003) | 0.9319 (+0.0002) | 0.9231 (−0.0003) |
| JaGovFaqs, 512 | 0.7446 (+0.0019) | 0.7370 (−0.0058) | 0.6923 (−0.0015) | 0.6101 (−0.0047) |
| Jaqket, 512 | 0.7484 (+0.0033) | 0.7480 (+0.0029) | 0.7377 (−0.0021) | 0.7056 (−0.0008) |
| MIRACLJa, 512 | 0.7627 (+0.0030) | 0.7632 (+0.0035) | 0.7598 (−0.0014) | 0.7535 (−0.0002) |
| Mintaka, 512 | 0.2853 (−0.0020) | 0.2772 (−0.0100) | 0.2589 (−0.0008) | 0.2387 (−0.0064) |
| MrTyDiJa, 512 | 0.6645 (+0.0008) | 0.6625 (−0.0013) | 0.6542 (−0.0015) | 0.6382 (+0.0013) |
| MultiLongDoc, 512 | 0.2997 (+0.0001) | 0.2941 (−0.0055) | 0.3034 (+0.0022) | 0.2204 (−0.0017) |
| NLPJournalAbsArticle, 512 | 0.9555 (+0.0029) | 0.9469 (−0.0057) | 0.9495 (−0.0011) | 0.7870 (−0.0037) |
| NLPJournalAbsIntro, 512 | 0.9546 (+0.0013) | 0.9483 (−0.0050) | 0.9485 (+0.0016) | 0.7760 (−0.0039) |
| NLPJournalTitleAbs, 512 | 0.9857 (0.0000) | 0.9856 (−0.0001) | 0.9845 (−0.0010) | 0.9774 (−0.0013) |
| NLPJournalTitleIntro, 512 | 0.9005 (−0.0004) | 0.9003 (−0.0007) | 0.9047 (−0.0013) | 0.8899 (−0.0014) |
| MultiLongDoc, 8,192 | 0.7242 (−0.0014) | 0.7007 (−0.0250) | 0.7007 (−0.0029) | 0.6192 (−0.0051) |
| size of the index against float16 vectors, 512 | 32% | 19% | 17% | 12% |

- **Without pooling**, 4 bits per component change the mean by +0.0009. Probing 32 centroids instead of 8 gives the same values to within 0.0002.
- **2 bits** cost 0.0025 on the 11 tasks and 0.0250 on MultiLongDoc at 8,192 tokens.
- **With pooling**, the vectors are those of `ward2` and `ward3`, which do not keep the prompt apart; vectors merged with it kept apart were not measured in an index. The differences are from exact scoring of the pooled vectors. The loss of pooling itself comes on top (section 5): the order of the arms is the one of exact scoring.
- **Size**: the files a search reads (centroids, codes, residuals and inverted lists), averaged over the 11 sets, against the float16 vectors before pooling.
- One index per setting, of the published seed. Search speed was not measured.

## 7. Behind a first stage

[examples/two_stage](https://github.com/tkhshtsh0917/astilbe/tree/v0.2.2/examples/two_stage) measures how many candidates a first stage has to give. The first stages are computed exactly from the stores of section 5. BM25 is that of Elasticsearch 9.6.0, with its plugin analysis-kuromoji and the default constants (k1 = 1.2, b = 0.75).

The dense model needs its prompts, which its saved configuration does not have:

```bash
hf download cl-nagoya/ruri-v3-310m --revision 18b60fb8c2b9df296fb4212bb7d23ef94e579cd3 --local-dir ruri-v3-310m
python - <<'END'
import json
from pathlib import Path

path = Path("ruri-v3-310m/config_sentence_transformers.json")
config = json.loads(path.read_text()) | {"prompts": {"query": "検索クエリ: ", "document": "検索文書: "}}
path.write_text(json.dumps(config, ensure_ascii=False, indent=2))
END

uv pip install elasticsearch==9.6.2
for t in $RETRIEVAL; do
  store dense ruri-v3-310m $OUT/sets/$t-test 512 $OUT/stores/dense-512-$t
  python examples/two_stage/bm25.py --set $OUT/sets/$t-test --url http://localhost:9200 --out $OUT/bm25/$t.npy
  python examples/two_stage/first_stages.py --set $OUT/sets/$t-test --bm25 $OUT/bm25/$t.npy \
    --store $OUT/stores/multi-512-$t --sparse $OUT/stores/sparse-512-$t --dense $OUT/stores/dense-512-$t \
    --out $OUT/first-stages/$t.json
done
python examples/two_stage/summarize.py --out $OUT/first-stages.json $OUT/first-stages/*.json
```

- **Rule, fixed before these values were seen**: N candidates are enough if the loss is at most 0.005, both over the 11 tasks and over the six sets of 10,000 documents or more. The loss is the mean change from exact scoring, with a gain on a task counted as 0. Without that, the gain on MultiLongDoc would hide the losses elsewhere.
- **Check**: the exact values had to agree with those of section 5, within 0.001. They did on every set.
- **BM25 was measured twice.** The first run cut words with MeCab and used k1 = 0.9 and b = 0.4. Elasticsearch's own BM25 then turned out to find more of the relevant documents, so the rows with BM25 were measured again with it, under the same rule. The values below are the second ones. The documents and queries were encoded again for them, which moved the exact values by at most 0.0003 on a set. In the first run, BM25 with the mean vector needed 200 candidates instead of 100; the other two numbers were the same.
- **Mean vectors**: each half of a set's queries is centred with the mean of the other half, so no query takes part in its own correction.

| Loss, 11 tasks / six large sets | 10 | 20 | 50 | 100 | 200 | 500 | 1,000 | Enough |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| muscari | 0.0049 / 0.0047 | 0.0016 / 0.0010 | 0.0005 / 0.0007 | 0.0001 / 0.0002 | 0.0001 / 0.0002 | | | 10 |
| BM25 + muscari | 0.0083 / 0.0092 | 0.0012 / 0.0001 | 0.0001 / 0.0000 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | | | 20 |
| dense | 0.0067 / 0.0119 | 0.0030 / 0.0054 | 0.0017 / 0.0031 | 0.0012 / 0.0022 | 0.0008 / 0.0014 | | | 50 |
| BM25 + mean | 0.0342 / 0.0596 | 0.0177 / 0.0319 | 0.0063 / 0.0112 | 0.0027 / 0.0048 | 0.0014 / 0.0023 | 0.0005 / 0.0009 | 0.0004 / 0.0008 | 100 |
| BM25 | 0.0715 / 0.1107 | 0.0483 / 0.0695 | 0.0257 / 0.0283 | 0.0180 / 0.0141 | 0.0149 / 0.0084 | 0.0131 / 0.0051 | 0.0118 / 0.0027 | none |

The 95% interval of the loss on the large sets (queries drawn again within each set) crosses the limit of 0.005 for muscari at 10 candidates (0.003 to 0.008) and for BM25 with the mean vector at 100 (0.003 to 0.007). The guide therefore gives the next number, 20 and 200.

| nDCG@10 | exact | muscari 20 | muscari 50, score added | BM25 + muscari 20 | dense 50 | BM25 + mean 200 | BM25 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **mean of the 11** | **0.7481** | **0.7522** | **0.7614** | **0.7556** | **0.7546** | **0.7486** | **0.7376** |
| JaCWIR (302,638 documents) | 0.9384 | 0.9324 | 0.9368 | 0.9375 | 0.9200 | 0.9368 | 0.9379 |
| JaGovFaqs (22,794 documents) | 0.7427 | 0.7447 | 0.7609 | 0.7433 | 0.7466 | 0.7415 | 0.7421 |
| Jaqket (65,802 documents) | 0.7451 | 0.7496 | 0.7570 | 0.7557 | 0.7476 | 0.7417 | 0.7406 |
| MIRACLJa (105,064 documents) | 0.7597 | 0.7615 | 0.7696 | 0.7646 | 0.7624 | 0.7570 | 0.7568 |
| Mintaka (1,592 documents) | 0.2873 | 0.2761 | 0.2785 | 0.2752 | 0.3091 | 0.2863 | 0.1739 |
| MrTyDiJa (93,382 documents) | 0.6638 | 0.6665 | 0.6683 | 0.6636 | 0.6655 | 0.6583 | 0.6559 |
| MultiLongDoc (10,000 documents) | 0.2996 | 0.3435 | 0.3774 | 0.3688 | 0.3439 | 0.3194 | 0.3141 |
| NLPJournalAbsArticle (637 documents) | 0.9526 | 0.9547 | 0.9646 | 0.9561 | 0.9571 | 0.9533 | 0.9526 |
| NLPJournalAbsIntro (637 documents) | 0.9533 | 0.9556 | 0.9623 | 0.9558 | 0.9579 | 0.9534 | 0.9533 |
| NLPJournalTitleAbs (637 documents) | 0.9857 | 0.9857 | 0.9878 | 0.9857 | 0.9860 | 0.9857 | 0.9857 |
| NLPJournalTitleIntro (637 documents) | 0.9010 | 0.9044 | 0.9122 | 0.9057 | 0.9046 | 0.9010 | 0.9010 |

| Mean nDCG@10, by the number of candidates | 10 | 20 | 50 | 100 | 200 |
| --- | ---: | ---: | ---: | ---: | ---: |
| muscari | 0.7493 | 0.7522 | 0.7518 | 0.7510 | 0.7495 |
| muscari, score added | 0.7543 | 0.7595 | 0.7614 | 0.7619 | 0.7618 |
| BM25 + muscari | 0.7556 | 0.7556 | 0.7528 | 0.7515 | 0.7498 |
| dense | 0.7531 | 0.7540 | 0.7546 | 0.7523 | 0.7511 |
| BM25 + mean | 0.7298 | 0.7395 | 0.7465 | 0.7488 | 0.7486 |
| BM25 | 0.6963 | 0.7124 | 0.7297 | 0.7353 | 0.7370 |

- **BM25 on Mintaka** stays 0.113 below exact scoring even with 1,000 candidates: a document that shares no word with the query is never a candidate.
- **The dense model on JaCWIR** loses 0.018 with 50 candidates, the largest fall at a number that is enough.
- These are values of the published seed only.

### In the engines

One set, JaGovFaqs, was loaded into each engine on a machine with 8 vCPUs of an AMD EPYC 4564P. OpenSearch and Elasticsearch had analysis-kuromoji installed and a heap of 8 GB.

```bash
uv pip install qdrant-client==1.21.0 opensearch-py==3.2.0 elasticsearch==9.6.2
t=JaGovFaqsRetrieval
stored=(--set $OUT/sets/$t-test --store $OUT/stores/multi-512-$t --sparse $OUT/stores/sparse-512-$t)
python examples/two_stage/in_qdrant.py "${stored[@]}" --url http://localhost:6333 --out $OUT/engines/qdrant.json
python examples/two_stage/in_opensearch.py "${stored[@]}" --url http://localhost:9200 --out $OUT/engines/opensearch.json
python examples/two_stage/in_elasticsearch.py "${stored[@]}" --url http://localhost:9200 --out $OUT/engines/elasticsearch.json
```

- **Rule, fixed beforehand**: a way of searching is reported as confirmed if its nDCG@10 is within 0.002 of the value computed without an engine. For Qdrant, the best 10 of its own MaxSim and of `rerank.py` also had to agree by 99%; they agreed by 99.8%. OpenSearch and Elasticsearch cut words in their own way, so BM25 with the mean vector was only reported there; the guide compares it with the second measurement above, which was made afterwards.
- **Values and times** are in [Search a large corpus](guides/first-stage.md#in-a-search-engine). The times come from the longer scripts: medians over 200 queries, one at a time, after a warm-up. Those scripts also merged each index of OpenSearch and Elasticsearch into one segment, which the scripts here do not. In OpenSearch, BM25 with the mean vector took 50 ms on the 13 segments that loading left, and 21 ms after merging them.
- **The scripts here are shorter forms of those that were run** (see [above](#what-was-and-was-not-checked)).
