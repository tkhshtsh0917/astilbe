---
hide:
  - navigation
  - toc
---

<div class="hero" markdown>

# astilbe

Training and measurement code for Japanese multi-vector (late-interaction) retrieval models, built on the
`MultiVectorEncoder` of [Sentence Transformers](https://sbert.net/).

[Use the model](getting-started/use-the-model.md){ .md-button .md-button--primary }
[Install](getting-started/install.md){ .md-button }
[The steps behind the figures](reproduce.md){ .md-button }
[Command line](reference/cli.md){ .md-button }

</div>

A multi-vector model keeps one vector per token of a text and scores a query against a document by matching each query token with its best document token (MaxSim). astilbe holds the code that trained and measured [tkhshtsh0917/astilbe-ja-310m](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m): the loss and the training loop, the rules that chose the loss and the checkpoint, the JMTEB-lite runs, and the scoring of fusion with a sparse model and of compressed document vectors. Every step is a subcommand of one command, `astilbe`.

To search with the published model, only Sentence Transformers is needed: start with [Use the model](getting-started/use-the-model.md). To train a model of your own or to check a figure of the model card, install the package and follow the guides.

<div class="grid cards" markdown>

-   :material-magnify:{ .lg .middle } **Search a large corpus**

    ---

    Which first stage to put in front of the model, how many candidates it needs, and the requests for Qdrant, OpenSearch and Elasticsearch.

    [:octicons-arrow-right-24: Search a large corpus](guides/first-stage.md)

-   :material-school:{ .lg .middle } **Train a model**

    ---

    The KL divergence to a cross-encoder teacher, with an optional in-batch contrastive term from the same forward pass; a dense model on the same rows; the rules that chose the loss and the checkpoint.

    [:octicons-arrow-right-24: Train a model](guides/train.md)

-   :material-chart-box:{ .lg .middle } **Evaluate a model**

    ---

    JMTEB-lite with MTEB, task by task, at 512 and 8,192 tokens, for this model and for others; vectors per document and the size of an index.

    [:octicons-arrow-right-24: Evaluate a model](guides/evaluate.md)

-   :material-call-merge:{ .lg .middle } **Fuse with a sparse model**

    ---

    Add a sparse model's scaled score to the multi-vector score, with the weight chosen on development sets and measured once on test sets.

    [:octicons-arrow-right-24: Fuse with a sparse model](guides/fusion.md)

-   :material-archive-arrow-down:{ .lg .middle } **Smaller indexes**

    ---

    int8 vectors, Ward pooling of tokens, PCA and sign bits, applied to stored document vectors without training.

    [:octicons-arrow-right-24: Smaller indexes](guides/compression.md)

-   :material-clipboard-check:{ .lg .middle } **The steps behind the figures**

    ---

    The commands behind each figure of the model card, in order, with the values they gave and what was and was not checked.

    [:octicons-arrow-right-24: Reproduce](reproduce.md)

-   :material-book-open-variant:{ .lg .middle } **Where the recipe comes from**

    ---

    The papers and model cards each part follows, separated from this project's own choices.

    [:octicons-arrow-right-24: The recipe](design/recipe.md)

</div>
