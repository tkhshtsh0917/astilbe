# Acknowledgements

- [Sentence Transformers](https://sbert.net/), whose `MultiVectorEncoder`, trainer and token pooling this toolkit builds on.
- [MTEB](https://github.com/embeddings-benchmark/mteb), whose tasks and evaluation `astilbe mteb` runs.
- [muscari](https://github.com/tkhshtsh0917/muscari), the sibling project for sparse models, which loads them here.

For the published model, astilbe-ja-310m:

- The ruri-v3 models of Nagoya University: [ruri-v3-pt-310m](https://huggingface.co/cl-nagoya/ruri-v3-pt-310m), the encoder; [ruri-v3-reranker-310m](https://huggingface.co/cl-nagoya/ruri-v3-reranker-310m), the teacher; [ruri-v3-310m](https://huggingface.co/cl-nagoya/ruri-v3-310m), which mined the negatives; and [ruri-v3-dataset-ft](https://huggingface.co/datasets/cl-nagoya/ruri-v3-dataset-ft).
- [hpprc/mqa-ja](https://huggingface.co/datasets/hpprc/mqa-ja) and [hotchpotch/JFWIR](https://huggingface.co/datasets/hotchpotch/JFWIR) for the web FAQ and web page rows.
- [mahiyama/Sazanami-ColBERT-310m](https://huggingface.co/mahiyama/Sazanami-ColBERT-310m), whose published settings the training follows.
- JMTEB for the evaluation, and muscari for the data steps and the sparse model.

## Research background

- Khattab and Zaharia, [ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT](https://arxiv.org/abs/2004.12832), SIGIR 2020.
- Santhanam et al., [ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction](https://arxiv.org/abs/2112.01488), NAACL 2022.
- Clavié, Chaffin and Adams, [Reducing the Footprint of Multi-Vector Retrieval with Minimal Performance Impact via Token Pooling](https://arxiv.org/abs/2409.14683), 2024.
- Cormack, Clarke and Büttcher, Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods, SIGIR 2009.
- Mu and Viswanath, [All-but-the-Top: Simple and Effective Postprocessing for Word Representations](https://arxiv.org/abs/1702.01417), ICLR 2018.
- Martinico, Nardini, Rulli and Venturini, [Multivector Reranking in the Era of Strong First-Stage Retrievers](https://arxiv.org/abs/2601.05200), 2026.
- Erker et al., Recursive Dense Retrieval, [arXiv 2612.18472](https://arxiv.org/abs/2612.18472).
- [Token importance in multi-vector retrieval](https://arxiv.org/abs/2511.16106), arXiv 2511.16106.

The licenses of the models and datasets are those their cards list; [NOTICE](https://github.com/tkhshtsh0917/astilbe/blob/main/NOTICE.md) has the attribution of this repository.
