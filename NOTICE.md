# Licensing and third-party references

astilbe

Copyright 2026 The astilbe contributors.

astilbe is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for the terms. This notice provides attribution and does not modify the license.

PyTorch, Transformers, Sentence Transformers, Datasets and the optional MTEB, muscari and fugashi are installed as separate dependencies. They retain their own licenses and notices; none of their source is bundled in astilbe's wheel or source archive.

The training recipe follows published work and model cards; [the README](README.md#where-the-recipe-comes-from) lists the sources and separates them from this project's own choices. astilbe is an independent implementation: it is not affiliated with the authors of ColBERT, ColBERTv2, Sazanami-ColBERT-310m, Recursive Dense Retrieval or token pooling, and none of their code is bundled. The settings taken from mahiyama/Sazanami-ColBERT-310m are those its model card publishes.

Models and datasets named in the documentation, such as ruri-v3, its fine-tuning dataset, mqa-ja and JFWIR, are not distributed with astilbe. Check their licenses before using them or publishing a model trained on them. The logo and the wordmark in `assets/` were drawn for this project, with three letters taken from the wordmark of its sibling project muscari, and are under the same license as the code.
