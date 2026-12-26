# Install

```bash
pip install astilbe
```

Python 3.11 or later. This installs Sentence Transformers 6.3 or later with it.

| Extra | For | Adds |
| --- | --- | --- |
| `astilbe[eval]` | `astilbe mteb`, `astilbe sets export` and `astilbe vectors --tasks` | the [MTEB](https://github.com/embeddings-benchmark/mteb) library |
| `astilbe[sparse]` | `astilbe encode --kind sparse` | [muscari](https://tkhshtsh0917.github.io/muscari/), which loads sparse models |

A subcommand is imported only when it runs, so the others work without an extra; one that needs a missing extra says which. Every command uses a CUDA GPU when there is one, and the CPU otherwise. Training a real encoder needs a GPU in practice.

To search with a model that astilbe trained, only Sentence Transformers is needed.

## Development

[mise](https://mise.jdx.dev/) pins uv and the secret scanner; uv installs the Python of `.python-version` and the locked dependencies.

```bash
git clone https://github.com/tkhshtsh0917/astilbe
cd astilbe
mise install
mise run setup
mise run check
```

`mise run check` formats, lints, type-checks, runs the tests, builds this site and scans the tracked files and the Git history for secrets. The checks do not download models or datasets: the tests build tiny random models locally and do not need a GPU. `mise run docs-serve` previews the site.
