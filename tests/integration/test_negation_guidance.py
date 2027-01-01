"""Decoder-level negation contract (SPEC §3B/§4C, ADR-0008).

Scenario: a negated query and two candidate answers identical except for
polarity — "The committee approved the budget." vs "The committee did not
approve the budget." Guided by any production embedder, the decoder must
select the negated answer. Before v4.1 both answers extracted to the same
affirmative triplet (DISC-016) and the choice was unguided.
"""

from __future__ import annotations

import pytest

from helpers.scripted_lm import build_scenario
from vextor import (
    DecoderConfig,
    HybridGraphEmbedder,
    RobustSpacyGraphExtractor,
    SpacyCentroidEmbedder,
    VextorDecoder,
    WLGraphEmbedder,
)

CONTEXT = "The committee did not approve the budget in 3042."
QUERY = "What did the committee not approve?"
NEGATED_ANSWER = " The committee did not approve the budget."


def _chain(tokens: list[str]) -> dict:
    script = {}
    prefix = ""
    for token in tokens:
        script[prefix] = [(token, 5.0)]
        prefix += token
    return script


# Both answers share the " The committee" prefix and diverge at
# " approved" (affirmative) vs " did not approve" (negated).
_SCRIPT = _chain([" The", " committee", " approved", " the", " budget", "."]) | _chain(
    [" The", " committee", " did", " not", " approve", " the", " budget", "."]
)


def _run(embedder) -> str:
    extractor = RobustSpacyGraphExtractor()
    tokenizer, model = build_scenario(CONTEXT, QUERY, _SCRIPT)
    decoder = VextorDecoder(model, tokenizer, extractor, embedder)
    config = DecoderConfig(
        beam_width=2, max_new_tokens=12, alpha_start=0.8, alpha_end=0.2,
        context_grounding=False,
    )
    return decoder.generate(CONTEXT, QUERY, config).text


@pytest.mark.parametrize("channel", ["hybrid", "wl", "centroid"])
def test_negated_query_selects_negated_answer(channel: str, shared_nlp) -> None:
    """Contract for the v4.1 default (hybrid); the pure channels are pinned
    too — both discriminate polarity on their own (FR-EMB4-1/2)."""
    embedders = {
        "hybrid": lambda: HybridGraphEmbedder(shared_nlp),
        "wl": WLGraphEmbedder,
        "centroid": lambda: SpacyCentroidEmbedder(shared_nlp),
    }
    assert _run(embedders[channel]()) == NEGATED_ANSWER
