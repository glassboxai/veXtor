"""Hugging Face `transformers` adapter (optional extra: ``vextor[huggingface]``).

Wraps a ``transformers`` causal LM and its tokenizer so they satisfy the
`vextor.LanguageModel` and `vextor.Tokenizer` protocols. The veXtor core
never imports this module; it is loaded only when the user opts in.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from ..exceptions import VextorError

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedTokenizerBase

logger = logging.getLogger("vextor")


class HuggingFaceTokenizerAdapter:
    """Adapts a ``transformers`` tokenizer to the `vextor.Tokenizer` protocol.

    ``decode`` skips special tokens, matching the reference decoder.
    """

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        """Wrap an already-loaded ``transformers`` tokenizer."""
        self._tokenizer = tokenizer
        logger.debug(
            "hf tokenizer: adapted %s (vocab=%d)",
            type(tokenizer).__name__,
            getattr(tokenizer, "vocab_size", -1),
        )

    @property
    def eos_token_id(self) -> int:
        """End-of-sequence id; raises :class:`VextorError` when undefined."""
        eos = self._tokenizer.eos_token_id
        if eos is None:
            logger.error("hf tokenizer: tokenizer exposes no eos_token_id")
            raise VextorError("tokenizer has no eos_token_id")
        return int(eos)

    def encode(self, text: str) -> list[int]:
        """Encode ``text`` into token ids (special tokens included)."""
        ids = list(self._tokenizer.encode(text))
        logger.debug("hf tokenizer: encoded %d characters into %d ids", len(text), len(ids))
        return ids

    def decode(self, token_ids: Sequence[int]) -> str:
        """Decode ``token_ids`` to text, skipping special tokens."""
        text = str(self._tokenizer.decode(list(token_ids), skip_special_tokens=True))
        logger.debug("hf tokenizer: decoded %d ids into %d characters", len(token_ids), len(text))
        return text


class HuggingFaceModel:
    """Adapts a ``transformers`` causal LM to the `vextor.LanguageModel`
    protocol, returning full-vocabulary next-token logits."""

    def __init__(self, model: Any, device: torch.device | str) -> None:
        """`model` is a ``transformers`` causal LM (typed as ``Any`` because
        transformers ships no complete type stubs)."""
        import torch

        self._model = model
        self._device = torch.device(device)
        self._model.to(self._device)
        self._model.eval()
        logger.debug(
            "hf model: adapted %s on device %s",
            type(model).__name__,
            self._device,
        )

    def next_token_logits(self, input_ids: Sequence[int]) -> list[float]:
        """Return one logit per vocabulary entry for the last position."""
        import torch

        ids = torch.tensor([list(input_ids)], dtype=torch.long, device=self._device)
        with torch.no_grad():
            outputs = self._model(ids)
        logits = [float(x) for x in outputs.logits[0, -1, :].tolist()]
        logger.debug(
            "hf model: %d input ids -> %d logits", len(input_ids), len(logits)
        )
        return logits


def load_gpt2(device: str | None = None) -> tuple[HuggingFaceModel, HuggingFaceTokenizerAdapter]:
    """Load GPT-2 exactly as the prototype does (model ``gpt2``, PAD token
    added and embeddings resized when missing).

    Requires the ``huggingface`` extra: see README.md, *Installation*.
    For any other causal LM use :func:`load_causal_lm`.
    """
    try:
        import torch
        from transformers import GPT2LMHeadModel, GPT2Tokenizer
    except ImportError as exc:
        logger.error("hf backend: 'huggingface' extra is not installed")
        raise ImportError(
            "the Hugging Face backend requires the 'huggingface' extra; "
            "pip install 'vextor[huggingface] @ "
            "git+https://github.com/glassboxai/veXtor.git'"
        ) from exc

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    logger.debug("hf backend: loading gpt2 on device %s", resolved_device)
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    if tokenizer.pad_token is None:
        logger.debug("hf backend: adding [PAD] token and resizing embeddings")
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        model.resize_token_embeddings(len(tokenizer))
    logger.debug("hf backend: gpt2 ready")
    return (
        HuggingFaceModel(model, resolved_device),
        HuggingFaceTokenizerAdapter(tokenizer),
    )


def load_causal_lm(
    model_id: str = "gpt2",
    device: str | None = None,
    *,
    pad_token: str | None = None,
) -> tuple[HuggingFaceModel, HuggingFaceTokenizerAdapter]:
    """Load any ``transformers`` causal LM by id (SPEC NFR-API-7).

    ``model_id`` is any Hugging Face hub id or local path resolvable by
    ``AutoTokenizer`` / ``AutoModelForCausalLM`` (for example ``"gpt2"``,
    ``"distilgpt2"``, ``"HuggingFaceTB/SmolLM2-135M"``). When the tokenizer
    defines no pad token, ``pad_token`` (else the EOS token, else ``"[PAD]"``)
    is added and the embeddings are resized to match.

    Requires the ``huggingface`` extra: see README.md, *Installation*.
    """
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        logger.error("hf backend: 'huggingface' extra is not installed")
        raise ImportError(
            "the Hugging Face backend requires the 'huggingface' extra; "
            "pip install 'vextor[huggingface] @ "
            "git+https://github.com/glassboxai/veXtor.git'"
        ) from exc

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    logger.debug("hf backend: loading %s on device %s", model_id, resolved_device)
    # ``transformers`` ships incomplete stubs, so the auto factories are
    # untyped; calling them through ``Any`` keeps ``mypy --strict`` clean both
    # with and without the extra installed.
    auto_tokenizer: Any = AutoTokenizer
    auto_model: Any = AutoModelForCausalLM
    tokenizer = auto_tokenizer.from_pretrained(model_id)
    model = auto_model.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        filler = pad_token or tokenizer.eos_token or "[PAD]"
        logger.debug("hf backend: adding %r pad token and resizing embeddings", filler)
        tokenizer.add_special_tokens({"pad_token": filler})
        model.resize_token_embeddings(len(tokenizer))
    logger.debug("hf backend: %s ready", model_id)
    return (
        HuggingFaceModel(model, resolved_device),
        HuggingFaceTokenizerAdapter(tokenizer),
    )
