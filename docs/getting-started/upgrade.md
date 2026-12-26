# Upgrading

## From 0.2 to 1.0

0.2 was the code of one model: its prompts, data columns, lengths and selection sets were written into the commands. 1.0 takes them as options, so that the same steps work for any encoder, language and data. No old name is kept as an alias, so a command written for 0.2 stops with an error where a name changed. Two still run and do something else: `vectors --tasks` is no longer restricted to Japanese, and `compress` without `--arms` tries fewer arms.

**Models and stored vectors.** Models are unchanged: they are Sentence Transformers models and load without astilbe. A store of 0.2 is read by 1.0; its files `*.spans.npy` are no longer used. A score matrix of 0.2 is read too, after a check of its shape alone, since it has no record of its ids. `runs.jsonl` and the results of `fuse select` have another form and have to be made again.

| 0.2 | 1.0 |
| --- | --- |
| `train --data`, `--doc-length`, `--out` | `--data-files`, `--document-length`, `--out-dir` |
| `train --save-steps 1000,2000` | `--save-steps 1000 2000` |
| `train` without `--model` | `--model` is required |
| prompts, columns, query length and saved lengths in the code | `--query-prompt`, `--document-prompt`, `--query-column` and the other columns, `--query-length`, `--saved-query-length`, `--saved-document-length` ([the options that give the old settings](../reproduce.md)) |
| `selection-score --sets DIR` (two sets of fixed names) | `evaluate --sets DIR [DIR ...]` (any sets); `S` is now `mean` |
| `encode --length`, `jmteb --length`, `vectors --length` | `--document-length` |
| `jmteb --name MODEL` | `mteb --model MODEL --benchmark jmteb-lite`; in `runs.jsonl` the key `name` is now `model`, `length` is `document_length`, and `main_score` holds `{split: {subset: score}}` |
| `jmteb-summary`, `jmteb-long` | `mteb-summary --benchmark jmteb-lite` |
| `vectors --tasks` | also `--sets`; tasks with several languages need `--languages`; the key `tasks` of the result is now `corpora` |
| `sets export`, for Japanese tasks | `--languages jpn` |
| `sets documents --parquet FILE` | `--data-files FILE --columns NAME [NAME ...]` |
| `compress` arms `ward2`, `ward3`, `ward4` and `bunsetsu`; `examples/pooling`; `examples/plaid/pool.py` | `astilbe pool`, with the token pooling of Sentence Transformers |
| `choose-loss`, `choose-checkpoint`, `scoring-check`, `fusion-summary`, `compression-summary` | removed: they applied the rules of past runs of one model |
| `compress --arms none,int8` | `--arms none int8` |
| the results of `compress` and `fuse`, one key per arm | the same under the key `arms` |
| `score --out` with any name | a name ending in `.npy`; a record is written beside it |
| the extras `fusion` and `phrases` | `sparse`; removed |

The steps behind the figures of the published model stay as they were run in [the documentation of 0.2.2](https://github.com/tkhshtsh0917/astilbe/blob/v0.2.2/docs/reproduce.md).

## What stays stable from 1.0

From 1.0.0 the version number says what an upgrade can break. This section is the one definition of the public interface; the changelog points here.

The public interface is:

- the `astilbe` command: its subcommands and their options;
- the Python objects the [API reference](../reference/api/index.md) renders, under the paths it gives;
- the files the commands write and read: a set (`corpus.jsonl`, `queries.jsonl`, `qrels.jsonl`), a store (the arrays, `ids.json`, `settings.json`), a score matrix with its record, the folders and `log_history.json` of `train`, and the keys of the results that `evaluate`, `mteb` (`runs.jsonl`), `vectors`, `fuse` and `compress` write.

| Change | Version |
| --- | --- |
| a public name, option, file key or format removed or given another meaning | major |
| a new name, option, file key or setting | minor |
| a name or option deprecated: it still works and warns | minor |
| a new default value of an option | minor |
| a new major version of a dependency allowed (an upper bound raised), or an old one no longer allowed | minor |
| a fix that keeps the documented behaviour | patch |

- **Deprecation.** A name or option to be removed warns for at least one minor release and is removed only in the next major release. The changelog lists both steps.
- **Defaults.** The names and meanings of options are promised; their default values are not, so that a better setting found later can become the default. Each change is in the changelog. To get the same run across versions, give the options instead of relying on the defaults.
- **Outside of this**: the scripts in `examples`, whose options may change in a minor release; `setup.txt` of `train`, which is for reading; the task lists behind `--benchmark`, which follow the benchmark; and everything in the package that the API reference does not show.
- **Results.** Scores and trained models are not promised to stay the same across versions, of astilbe or of its dependencies.
