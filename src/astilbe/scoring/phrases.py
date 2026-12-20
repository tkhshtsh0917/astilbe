"""Groups of tokens for bunsetsu-like pooling: a content word and the function words that follow it.

The prompted document text is cut into morphemes by MeCab (fugashi with unidic-lite). A morpheme whose
coarse part of speech is a particle, an auxiliary verb, a suffix or a symbol joins the group before it,
as does a noun after a noun (compound nouns) and any morpheme after a prefix; any other morpheme opens a
new group. A token belongs to the group of the morpheme its first character
falls in; tokens without characters (special tokens) form groups of their own.
"""

from __future__ import annotations

from typing import Any

import numpy as np

FUNCTION_POS = {"助詞", "助動詞", "接尾辞", "補助記号"}
_TAGGER: Any = None


def tagger() -> Any:
    """One MeCab tagger, made on first use."""
    global _TAGGER
    if _TAGGER is None:
        import fugashi

        _TAGGER = fugashi.Tagger()
    return _TAGGER


def group_starts(text: str) -> list[int]:
    """Character offsets where a new group begins, in order, starting with 0."""
    starts, position, previous = [0], 0, ""
    for word in tagger()(text):
        begin = text.find(word.surface, position)
        if begin < 0:
            continue
        position = begin + len(word.surface)
        pos = word.feature.pos1
        joins = pos in FUNCTION_POS or previous == "接頭辞" or (pos == "名詞" and previous == "名詞")
        if not joins and begin > 0:
            starts.append(begin)
        previous = pos

    return sorted(set(starts))


def token_groups(text: str, spans: np.ndarray) -> np.ndarray:
    """The group number of each token of one text, ``(tokens,)``, numbered from 0 in order of first use."""
    starts = np.array(group_starts(text))
    labels = np.empty(len(spans), dtype=np.int64)
    next_special = len(starts)
    for index, (begin, end) in enumerate(spans):
        if end <= begin:
            labels[index] = next_special
            next_special += 1
        else:
            labels[index] = np.searchsorted(starts, begin, side="right") - 1

    _, renumbered = np.unique(labels, return_inverse=True)
    return renumbered


def pooled(vectors: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """The unit-length mean of the vectors of each group, ``(groups, dim)``."""
    sums = np.zeros((labels.max() + 1, vectors.shape[1]), dtype=np.float64)
    np.add.at(sums, labels, vectors.astype(np.float64))
    return (sums / np.linalg.norm(sums, axis=1, keepdims=True)).astype(np.float32)
