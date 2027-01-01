"""A minimal deterministic stand-in backend for the veXtor examples.

`ToyLanguageModel` is a bigram model estimated from a small training text:
it is *only* fluent about that text, which makes it a useful stand-in for
demonstrating how veXtor sits between a model's probabilistic output and
its input. It implements the public `vextor.LanguageModel` and
`vextor.Tokenizer` contracts — real backends (see
`vextor.backends.huggingface`) integrate through exactly the same
interface.
"""

from __future__ import annotations

import itertools
import math
import re
from collections import Counter
from collections.abc import Sequence

_TOKEN_PATTERN = re.compile(r" ?\w+| ?[^\w\s]|\n", re.UNICODE)
FLOOR_LOGIT = -20.0


class ToyTokenizer:
    """Whitespace/punctuation tokenizer with a growing vocabulary."""

    EOS_TOKEN = "<|endoftext|>"

    def __init__(self) -> None:
        """Start with a vocabulary holding only the EOS token at id 0."""
        self._ids: dict[str, int] = {self.EOS_TOKEN: 0}
        self._tokens: list[str] = [self.EOS_TOKEN]

    @property
    def eos_token_id(self) -> int:
        """End-of-sequence id, always 0 for this tokenizer."""
        return 0

    @property
    def vocab_size(self) -> int:
        """Current vocabulary size, including the EOS token."""
        return len(self._tokens)

    def token_id(self, token: str) -> int:
        """Return the id of ``token``, appending it to the vocabulary if new."""
        if token not in self._ids:
            self._ids[token] = len(self._tokens)
            self._tokens.append(token)
        return self._ids[token]

    def encode(self, text: str) -> list[int]:
        """Split ``text`` on the whitespace/punctuation pattern and map to ids."""
        return [self.token_id(tok) for tok in _TOKEN_PATTERN.findall(text)]

    def decode(self, token_ids: Sequence[int]) -> str:
        """Join the tokens for ``token_ids``, dropping the EOS token."""
        return "".join(
            self._tokens[tid]
            for tid in token_ids
            if self._tokens[tid] != self.EOS_TOKEN
        )


class ToyLanguageModel:
    """Bigram model over a fixed training text.

    `next_token_logits` conditions only on the last input token (like any
    Markov-order-1 LM) and returns one logit per vocabulary entry.
    """

    def __init__(self, tokenizer: ToyTokenizer, training_text: str = "") -> None:
        """Create an empty bigram table and train it on ``training_text`` if given."""
        self._tokenizer = tokenizer
        self._bigrams: dict[int, Counter[int]] = {}
        self._unigram: Counter[int] = Counter()
        if training_text:
            self.train(training_text)

    def train(self, text: str) -> None:
        """Accumulate unigram and adjacent-pair counts from ``text``."""
        ids = self._tokenizer.encode(text)
        for token_id in ids:
            self._unigram[token_id] += 1
        for prev, nxt in itertools.pairwise(ids):
            self._bigrams.setdefault(prev, Counter())[nxt] += 1

    def next_token_logits(self, input_ids: Sequence[int]) -> list[float]:
        """Return log-probabilities for the token following ``input_ids[-1]``.

        Falls back to the unigram distribution when the last token has no
        recorded bigram, and to :data:`FLOOR_LOGIT` for unseen vocabulary.
        """
        size = self._tokenizer.vocab_size
        logits = [FLOOR_LOGIT] * size
        if not input_ids:
            distribution = self._unigram
        else:
            distribution = self._bigrams.get(input_ids[-1]) or self._unigram
        total = sum(distribution.values())
        for token_id, count in distribution.items():
            logits[token_id] = math.log(count / total)
        return logits
