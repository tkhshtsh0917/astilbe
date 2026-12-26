"""Loading the models evaluated with MTEB: multi-vector models as ``MultiVectorEncoder``, dense ones through MTEB."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import sentence_transformers
import torch

from astilbe.device import device_name
from astilbe.kinds import check_kind
from astilbe.lengths import read_at


def load_multi(
    name: str,
    revision: str | None,
    length: int,
    trust_remote_code: bool = False,
    cut_only: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """A MultiVectorEncoder in float32 reading documents up to ``length`` tokens, and the settings it uses.

    The length is set both ways: a model saved with 512 is read at 8,192 for long documents, and a model that
    loads one token short of the length (8,191 for 8,192) keeps its own limit. With ``cut_only`` a model's
    own shorter document length is kept (JaColBERTv2.5 reads documents at 300). A model whose own code changes
    the architecture (LFM2.5-ColBERT makes LFM2 bidirectional) is read wrongly without ``trust_remote_code``,
    so the flag is recorded with the settings.

    Raises:
        SystemExit: when the model was not saved as a multi-vector one.
    """
    check_kind(name, "multi", revision)
    model = sentence_transformers.MultiVectorEncoder(
        name,
        revision=revision,
        device=device_name(),
        trust_remote_code=trust_remote_code,
        model_kwargs={"dtype": torch.float32},
    )
    backbone: Any = model[0]
    before = {"document_length": backbone.document_length, "max_seq_length": backbone.max_seq_length}
    if cut_only:
        if backbone.document_length is None or backbone.document_length > length:
            backbone.document_length = length
        if backbone.max_seq_length is None or backbone.max_seq_length > length:
            backbone.max_seq_length = length
    else:
        read_at(backbone, length)

    settings = {
        "loaded": before,
        "document_length": backbone.document_length,
        "max_seq_length": backbone.max_seq_length,
        "query_length": getattr(backbone, "query_length", None),
        "query_expansion": str(getattr(backbone, "query_expansion", None)),
        "prompts": model.prompts,
        "trust_remote_code": trust_remote_code,
    }
    return model, settings


def load_dense(name: str, revision: str | None, length: int) -> tuple[Any, dict[str, Any]]:
    """MTEB's own entry for a dense model, or a local directory as it is, in float32 with ``length`` tokens.

    An entry of MTEB decides by itself whether its model runs code of its own.

    Raises:
        SystemExit: when the model was saved as another kind.
    """
    import mteb  # the ``eval`` extra; imported here so that the multi-vector path does not need it

    check_kind(name, "dense", revision)
    wrapper: Any  # a Sentence Transformers wrapper of MTEB either way
    options: dict[str, Any] = {"device": device_name(), "model_kwargs": {"dtype": torch.float32}}
    if Path(name).is_dir():
        wrapper = mteb.SentenceTransformerEncoderWrapper(name, **options)
    else:
        wrapper = mteb.get_model(name, revision=revision, **options)
    wrapper.model.max_seq_length = length
    settings = {"max_seq_length": wrapper.model.max_seq_length, "prompts": getattr(wrapper, "model_prompts", None)}

    return wrapper, settings
