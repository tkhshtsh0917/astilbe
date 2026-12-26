---
hide:
  - navigation
  - toc
---

<div class="hero" markdown>

# astilbe

Train, evaluate and compress multi-vector (late-interaction) retrieval models with the `MultiVectorEncoder` of [Sentence Transformers](https://sbert.net/).

[Get started](getting-started/quickstart.md){ .md-button .md-button--primary }
[Train a model](guides/train.md){ .md-button }
[Search a large corpus](guides/first-stage.md){ .md-button }
[Command line](reference/cli.md){ .md-button }

</div>

A multi-vector model keeps one vector per token of a text and scores a query against a document by matching each query token with its best document token (MaxSim). It finds what a single vector blurs, and it pays with a larger index and a slower search. astilbe is for making such a model and for deciding, with numbers of your own, what it should cost. Every step is a subcommand of one command, `astilbe`; none is tied to an encoder or a language.

<div class="grid cards" markdown>

-   :material-school:{ .lg .middle } **Train a model**

    ---

    From any encoder, on the scores of a cross-encoder, on the other documents of the batch, or on both from one forward pass; a dense model on the same rows, for comparison.

    [:octicons-arrow-right-24: Train a model](guides/train.md)

-   :material-chart-box:{ .lg .middle } **Evaluate a model**

    ---

    nDCG@10 on sets of your own, MTEB tasks one after the other, and how many vectors a document takes.

    [:octicons-arrow-right-24: Evaluate a model](guides/evaluate.md)

-   :material-magnify:{ .lg .middle } **Search a large corpus**

    ---

    Which first stage to put in front of the model, how many candidates it needs, and the requests for Qdrant, OpenSearch and Elasticsearch.

    [:octicons-arrow-right-24: Search a large corpus](guides/first-stage.md)

-   :material-archive-arrow-down:{ .lg .middle } **Smaller indexes**

    ---

    Fewer vectors per document by merging, without merging the prompt; fewer bytes per vector with int8, sign bits and PCA; a PLAID index next to exact scoring.

    [:octicons-arrow-right-24: Smaller indexes](guides/compression.md)

-   :material-call-merge:{ .lg .middle } **Fuse with other models**

    ---

    A dense or a sparse model's score added to the multi-vector score, with weights chosen on development sets, next to fusion without weights.

    [:octicons-arrow-right-24: Fuse with other models](guides/fusion.md)

-   :material-clipboard-check:{ .lg .middle } **A case study**

    ---

    astilbe-ja-310m, a Japanese model made with this toolkit: the choice of the loss, the rules fixed beforehand, and every value measured on it.

    [:octicons-arrow-right-24: astilbe-ja-310m](reproduce.md)

</div>

From 1.0 the version number says what an upgrade can break: [What stays stable from 1.0](getting-started/upgrade.md#what-stays-stable-from-10). [Where each part comes from](design/sources.md) separates what follows a paper from this project's own choices.
