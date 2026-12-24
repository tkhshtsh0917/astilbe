# Where the recipe comes from

Each part of astilbe follows a paper or a model card, or is this project's own choice. The table separates the two; the [NOTICE](https://github.com/tkhshtsh0917/astilbe/blob/main/NOTICE.md) states that astilbe is an independent implementation and bundles none of the sources' code.

| Part | Source | This project's choice |
| --- | --- | --- |
| Late interaction: MaxSim over token vectors, a 128-dimensional projection | ColBERT (Khattab and Zaharia, SIGIR 2020) | |
| Distilling a cross-encoder's scores into the model | ColBERTv2 (Santhanam et al., NAACL 2022) | teacher cl-nagoya/ruri-v3-reranker-310m |
| KL to the teacher's scores, with an optional in-batch contrastive term; learning rates; lengths | the training settings published with [mahiyama/Sazanami-ColBERT-310m](https://huggingface.co/mahiyama/Sazanami-ColBERT-310m) (both terms) | teacher temperature 4 (2 there), chosen by pilot runs; the published model is trained without the contrastive term ([how it was chosen](../reproduce.md#the-weight-of-the-contrastive-term)) |
| Encoder | [cl-nagoya/ruri-v3-pt-310m](https://huggingface.co/cl-nagoya/ruri-v3-pt-310m) | |
| Training rows, negatives, teacher scores, selection sets | the data steps of [muscari](https://github.com/tkhshtsh0917/muscari/tree/v1.0.0/examples/muscari_ja_data) | |
| Dense model of the same rows | | mean pooling, cosine scores scaled by 20 in both terms |
| Choice of the loss and of the checkpoint | | rules fixed before the runs ([Train a model](../guides/train.md#choosing-the-loss-and-the-checkpoint)) |
| Fusion: reciprocal rank fusion | Cormack, Clarke and Büttcher (SIGIR 2009), k = 60 | recorded only |
| Fusion: readout over several score lists | Recursive Dense Retrieval (Erker et al., [arXiv 2612.18472](https://arxiv.org/abs/2612.18472)) | recorded only |
| Fusion: weighted sum of scores | | the mean MaxSim plus a weight times the sparse score divided by its query's best |
| Mean vector as a first stage: taking out the mean that all texts share | the common mean of word vectors in All-but-the-Top (Mu and Viswanath, [arXiv 1702.01417](https://arxiv.org/abs/1702.01417)) | the mean of a text's token vectors; documents and queries each lose their own mean; no other direction is removed |
| Learned sparse first stage, exact MaxSim over few candidates | for ColBERTv2 in English, Martinico et al. ([arXiv 2601.05200](https://arxiv.org/abs/2601.05200)) | the numbers of candidates, and adding the first stage's score |
| Token pooling by clustering | Clavié, Chaffin and Adams ([arXiv 2409.14683](https://arxiv.org/abs/2409.14683)) | Ward linkage within windows of 512 tokens, ⌈n / factor⌉ clusters |
| int8 and sign-bit vectors | | one scale per vector; signs at unit length |

The code is the code of the runs behind the published figures, rewritten as one package. [The steps behind the figures](../reproduce.md#what-was-and-was-not-checked) says how the rewrite was checked against the scripts that ran.
