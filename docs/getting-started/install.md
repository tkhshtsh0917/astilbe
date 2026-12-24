# Install

astilbe is installed from its Git tag:

```bash
pip install "astilbe[eval,fusion,phrases] @ git+https://github.com/tkhshtsh0917/astilbe@v0.2.1"
```

| Extra | For | Adds |
| --- | --- | --- |
| `eval` | `astilbe jmteb`, `astilbe vectors`, `astilbe sets export` | `mteb==2.28.9` |
| `fusion` | encoding with a sparse model of muscari, such as muscari-ja-310m-sae | `muscari[retrieval]>=1,<2` |
| `phrases` | the bunsetsu-like pooling arm of `astilbe compress` | `fugashi`, `unidic-lite` |

A subcommand is imported only when it runs, so the others work without an extra; one that needs a missing extra says which.

## Versions

The published figures were made with Python 3.12, PyTorch 2.15.0, transformers 5.27.1, Sentence Transformers 6.3.0 and MTEB 2.28.9 on RTX 4090 GPUs. To use the same versions:

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install torch==2.15.0 "sentence-transformers[train]==6.3.0" transformers==5.27.1 \
  "astilbe[eval,fusion,phrases] @ git+https://github.com/tkhshtsh0917/astilbe@v0.2.1"
```

Training, `astilbe selection-score` and `astilbe encode` use a GPU when there is one. `astilbe jmteb` needs a CUDA GPU.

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
