"""Named lists of MTEB tasks: what ``--benchmark`` of ``astilbe mteb`` and ``astilbe mteb-summary`` stands for."""

from __future__ import annotations

from dataclasses import dataclass

JMTEB_LITE_RETRIEVAL = (
    "JaqketRetrievalLite",
    "MrTyDiJaRetrievalLite",
    "JaGovFaqsRetrieval",
    "NLPJournalTitleAbsRetrieval.V2",
    "NLPJournalTitleIntroRetrieval.V2",
    "NLPJournalAbsIntroRetrieval.V2",
    "NLPJournalAbsArticleRetrieval.V2",
    "JaCWIRRetrievalLite",
    "MIRACLJaRetrievalLite",
    "MintakaRetrieval",
    "MultiLongDocRetrieval",
)
JMTEB_LITE_RERANKING = (
    "ESCIReranking",
    "JQaRARerankingLite",
    "JaCWIRRerankingLite",
    "MIRACLReranking",
    "MultiLongDocReranking",
)
JMTEB_LITE_LONG = (
    "JaqketRetrievalLite",
    "NLPJournalTitleIntroRetrieval.V2",
    "NLPJournalAbsIntroRetrieval.V2",
    "NLPJournalAbsArticleRetrieval.V2",
    "MultiLongDocRetrieval",
)


@dataclass(frozen=True)
class Preset:
    """A benchmark: its tasks, the languages they are restricted to and the groups whose means are reported."""

    tasks: tuple[str, ...]
    languages: tuple[str, ...]
    groups: dict[str, tuple[str, ...]]


PRESETS = {
    # The retrieval and reranking tasks of JMTEB-lite (v1), restricted to Japanese as MTEB restricts them.
    # "long 5" are the retrieval tasks whose documents change their scores when read past 512 tokens.
    "jmteb-lite": Preset(
        tasks=JMTEB_LITE_RETRIEVAL + JMTEB_LITE_RERANKING,
        languages=("jpn",),
        groups={
            "retrieval 11": JMTEB_LITE_RETRIEVAL,
            "retrieval 10 (no Mintaka)": tuple(task for task in JMTEB_LITE_RETRIEVAL if task != "MintakaRetrieval"),
            "reranking 5": JMTEB_LITE_RERANKING,
            "all 16": JMTEB_LITE_RETRIEVAL + JMTEB_LITE_RERANKING,
            "long 5": JMTEB_LITE_LONG,
        },
    ),
}
