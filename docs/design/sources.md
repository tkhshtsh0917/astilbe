# Where each part comes from

Each part of astilbe follows a paper or a model card, or is this project's own choice. The table separates the two; the [NOTICE](https://github.com/tkhshtsh0917/astilbe/blob/main/NOTICE.md) states that astilbe is an independent implementation and bundles none of the sources' code. What Sentence Transformers has built in, such as the model, the trainer and token pooling, is used from there.

| Part | Source | This project's choice |
| --- | --- | --- |
| Late interaction: MaxSim over token vectors, a 128-dimensional projection | ColBERT (Khattab and Zaharia, SIGIR 2020) | |
| Distilling a cross-encoder's scores into the model | ColBERTv2 (Santhanam et al., NAACL 2022) | |
| KL to the teacher's scores and an in-batch contrastive term; learning rates; lengths | the training settings published with [mahiyama/Sazanami-ColBERT-310m](https://huggingface.co/mahiyama/Sazanami-ColBERT-310m) | both terms from one forward pass, a weight for each |
| Dense model of the same rows | | mean pooling, cosine scores scaled by 20 in both terms |
| Query tokens weighed by IDF | the idea of weighing query tokens in late interaction, [arXiv 2511.16106](https://arxiv.org/abs/2511.16106) | the IDF of the token id over the documents searched, never negative |
| Fusion: reciprocal rank fusion | Cormack, Clarke and Büttcher (SIGIR 2009), k = 60 | |
| Fusion: readout over several score lists | Recursive Dense Retrieval (Erker et al., [arXiv 2612.18472](https://arxiv.org/abs/2612.18472)) | |
| Fusion: weighted sum of scores | | the mean MaxSim, plus a weight times the cosine, plus a weight times the sparse score divided by its query's best |
| Fewer vectors: token pooling | Clavié, Chaffin and Adams ([arXiv 2409.14683](https://arxiv.org/abs/2409.14683)), in Sentence Transformers | keeping the document prompt apart |
| Smaller vectors: int8, sign bits, PCA | | one scale per vector; signs at unit length; a PCA fitted on a seeded sample of tokens |
| Mean vector as a first stage: taking out the mean that all texts share | the common mean of word vectors in All-but-the-Top (Mu and Viswanath, [arXiv 1702.01417](https://arxiv.org/abs/1702.01417)) | the mean of a text's token vectors; documents and queries each lose their own mean; no other direction is removed |
| Learned sparse first stage, exact MaxSim over few candidates | for ColBERTv2 in English, Martinico et al. ([arXiv 2601.05200](https://arxiv.org/abs/2601.05200)) | adding the first stage's score |

The settings of the published model are in [its repository](https://huggingface.co/tkhshtsh0917/astilbe-ja-310m/blob/main/docs/training.md).
