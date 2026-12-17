# astilbe

Training recipes and measurements for Japanese multi-vector (late-interaction) retrieval models, built with the `MultiVectorEncoder` of [Sentence Transformers](https://sbert.net/).

A multi-vector model keeps one vector per token and scores a query against a document by matching each query token with its best document token. This repository trains such a model for Japanese and measures it against dense and learned sparse models that share its backbone, its training data and its teacher, so that the differences come from the shape of the representation.

## Status

Nothing is trained or measured yet. The repository holds the project settings only.

## Development

[mise](https://mise.jdx.dev/) pins uv and the secret scanner; uv installs the Python of `.python-version` and the locked dependencies.

```bash
mise install
mise run setup
mise run check
```

`mise run check` formats, lints, type-checks, runs the tests and scans the tracked files and the Git history for secrets. The checks do not download models or datasets.

## License

Apache License 2.0. See [LICENSE](LICENSE).
