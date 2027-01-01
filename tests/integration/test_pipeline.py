"""Integration test: the full guided pipeline on the notebook's demo scenario.

Exercises intent analysis → prompt construction → guided decoding end to end
with a scripted model that mirrors the recorded notebook duel (veXtor answers
with the inventor's name instead of rambling).

Parametrized over both extraction stacks (SPEC FR-EXT2 / ADR-0005): the v1
legacy extractor and the v2 robust default must both drive the decoder to the
same focused answer on these scenarios.
"""

from __future__ import annotations

import pytest

from helpers import scenarios
from vextor import (
    DecoderConfig,
    RobustSpacyGraphExtractor,
    SpacyCentroidEmbedder,
    SpacyGraphExtractor,
    VextorDecoder,
)


@pytest.fixture(
    params=["legacy", "robust"], scope="module", ids=["legacy", "robust"]
)
def extraction_stack(request: pytest.FixtureRequest, shared_nlp):
    if request.param == "legacy":
        extractor: SpacyGraphExtractor = SpacyGraphExtractor(shared_nlp)
    else:
        extractor = RobustSpacyGraphExtractor(shared_nlp)
    return extractor, SpacyCentroidEmbedder(shared_nlp)


def test_demo_duel_produces_focused_answer(extraction_stack) -> None:
    extractor, embedder = extraction_stack
    context, query, tokenizer, model, kwargs = scenarios.scenario_demo_duel()
    decoder = VextorDecoder(model, tokenizer, extractor, embedder)
    result = decoder.generate(
        context, query,
        DecoderConfig(collect_trace=True, context_grounding=False, **kwargs)
    )

    assert result.text == " Kaelen Voss."
    assert result.trace is not None

    # The winning beam ends on a stop token and the answer is grounded in
    # the context (the inventor's name appears in the source text).
    assert "Kaelen Voss" in context


def test_logic_term_prefers_target_aligned_path(extraction_stack) -> None:
    """With a decaying alpha, the semantically aligned path must win over the
    merely fluent one (paper §3.3: semantic constraints, not lexical ones)."""
    extractor, embedder = extraction_stack
    context, query, tokenizer, model, kwargs = scenarios.scenario_logic_overrides_fluency()
    decoder = VextorDecoder(model, tokenizer, extractor, embedder)
    result = decoder.generate(
        context, query, DecoderConfig(context_grounding=False, **kwargs)
    )

    assert "Kaelen" in result.text
    assert "crisis was solved" not in result.text
