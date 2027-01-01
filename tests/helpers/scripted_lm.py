"""Deterministic, dependency-free language model + tokenizer for tests.

`SpaceTokenizer` is a whitespace/punctuation tokenizer with GPT-2-style
leading-space tokens; `ScriptedLanguageModel` returns scripted logits keyed
by the generated token-id suffix. Together they make the guided decoder
fully deterministic (SPEC NFR-1) and allow exact behavioral comparison
between the prototype reference and the production implementation.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

_TOKEN_PATTERN = re.compile(r" ?\w+| ?[^\w\s]|\n", re.UNICODE)

FLOOR_LOGIT = -100.0


class SpaceTokenizer:
    """Vocabulary grows deterministically in first-seen order."""

    EOS_TOKEN = "<|endoftext|>"

    def __init__(self) -> None:
        self._ids: dict[str, int] = {self.EOS_TOKEN: 0}
        self._tokens: list[str] = [self.EOS_TOKEN]

    @property
    def eos_token_id(self) -> int:
        return 0

    @property
    def vocab_size(self) -> int:
        return len(self._tokens)

    def token_id(self, token: str) -> int:
        if token not in self._ids:
            self._ids[token] = len(self._tokens)
            self._tokens.append(token)
        return self._ids[token]

    def encode(self, text: str) -> list[int]:
        return [self.token_id(tok) for tok in _TOKEN_PATTERN.findall(text)]

    def decode(self, token_ids: Sequence[int]) -> str:
        parts = []
        for tid in token_ids:
            token = self._tokens[tid]
            if token == self.EOS_TOKEN:  # mimic skip_special_tokens=True
                continue
            parts.append(token)
        return "".join(parts)


class ScriptedLanguageModel:
    """Logits are scripted per generated suffix; unscripted vocabulary
    entries receive :data:`FLOOR_LOGIT`.

    ``script`` maps a generated token-id suffix (tuple, excluding the
    prompt) to a list of ``(token_string, logit)`` candidate entries.
    Unscripted suffixes fall back to ``fallback`` (default: a single
    low-logit ``"."``), so stray beam branches terminate immediately
    without masking the scripted paths.
    """

    def __init__(
        self,
        tokenizer: SpaceTokenizer,
        prompt_length: int,
        script: Mapping[tuple[int, ...], Sequence[tuple[str, float]]],
        fallback: Sequence[tuple[str, float]] = ((".", -1.0),),
    ) -> None:
        self._tokenizer = tokenizer
        self._prompt_length = prompt_length
        self._script = {
            suffix: [(tokenizer.token_id(tok), logit) for tok, logit in entries]
            for suffix, entries in script.items()
        }
        self._fallback = [
            (tokenizer.token_id(tok), logit) for tok, logit in fallback
        ]
        self.calls = 0

    def next_token_logits(self, input_ids: Sequence[int]) -> list[float]:
        self.calls += 1
        suffix = tuple(input_ids[self._prompt_length :])
        entries = self._script.get(suffix, self._fallback)
        logits = [FLOOR_LOGIT] * self._tokenizer.vocab_size
        for token_id, logit in entries:
            logits[token_id] = logit
        return logits


def build_scenario(
    context: str,
    query: str,
    script: Mapping[str, Sequence[tuple[str, float]]],
) -> tuple[SpaceTokenizer, ScriptedLanguageModel]:
    """Convenience builder.

    ``script`` maps a *decoded* generated-text key ("" for the initial
    suffix) to candidate ``(token, logit)`` entries. Text keys are encoded
    with the scenario tokenizer, so scenarios read naturally.
    """
    from vextor.decoding import PROMPT_TEMPLATE

    tokenizer = SpaceTokenizer()
    prompt_ids = tokenizer.encode(PROMPT_TEMPLATE.format(context=context, query=query))
    id_script = {
        tuple(tokenizer.encode(text_key)): entries for text_key, entries in script.items()
    }
    return tokenizer, ScriptedLanguageModel(tokenizer, len(prompt_ids), id_script)
