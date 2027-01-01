"""v2 copula guidance: questions the v1 extractor could not hear.

"Who was Kaelen Voss?" is a root-copula question. The v1 extractor
produces an empty graph for it (DISC-001), so the intent pipeline embeds
a zero vector and the decoder's logical term is identically zero — no
guidance is possible. The v2 robust extractor (SPEC FR-EXT2-2, pattern R3)
recovers `(Kaelen Voss)-[be]->(who)`, the intent transform maps the wh-word
to its placeholder, and the resulting non-zero target embedding steers the
decoder toward the copular answer.
"""

from __future__ import annotations

import numpy as np
import pytest

import vextor
from helpers.scripted_lm import build_scenario
from vextor import (
    DecoderConfig,
    RobustSpacyGraphExtractor,
    SpacyCentroidEmbedder,
    SpacyGraphExtractor,
    VextorDecoder,
)

CONTEXT = (
    "Kaelen Voss was a brilliant engineer. He worked in the galaxy of Xylos."
)
QUERY = "Who was Kaelen Voss?"

ALIGNED_ANSWER = " Kaelen Voss was an engineer."
FLUENT_ANSWER = " The crisis was solved."


def _build_scenario():
    """Path A (" The crisis was solved.") is the LLM's slight favorite at
    step 0 but never produces a graph (agent-less passive). Path B pays a
    one-time fluency penalty, then builds a copula triplet aligned with the
    query target."""
    return build_scenario(
        CONTEXT,
        QUERY,
        {
            "": [(" The", 5.0), (" Kaelen", 4.8), (" In", 2.0), (" It", 1.5)],
            " The": [(" crisis", 6.0), (" engine", 2.0)],
            " The crisis": [(" was", 6.0), (" ended", 2.0)],
            " The crisis was": [(" solved", 6.0), (" fixed", 2.0)],
            " The crisis was solved": [(".", 6.0), (" quickly", 2.0)],
            " Kaelen": [(" Voss", 6.0), (" said", 2.0)],
            " Kaelen Voss": [(" was", 6.0), (" invented", 2.0)],
            " Kaelen Voss was": [(" an", 6.0), (" the", 2.0)],
            " Kaelen Voss was an": [(" engineer", 6.0), (" inventor", 2.0)],
            " Kaelen Voss was an engineer": [(".", 6.0), (" who", 2.0)],
        },
    )


_CONFIG = {
    "beam_width": 2,
    "max_new_tokens": 10,
    "alpha_start": 0.8,
    "alpha_end": 0.2,
    "context_grounding": False,
}


@pytest.fixture(scope="module")
def robust(shared_nlp) -> RobustSpacyGraphExtractor:
    return RobustSpacyGraphExtractor(shared_nlp)


def test_legacy_extractor_cannot_guide_copula_query(
    legacy: SpacyGraphExtractor,
) -> None:
    """DISC-001: the v1 extractor hears nothing in a root-copula question,
    so the target embedding is the zero vector and guidance is impossible."""
    initial = legacy.extract(QUERY)
    assert initial.number_of_edges == 0
    target = vextor.transform_query_graph(initial)
    embedding = SpacyCentroidEmbedder(legacy.nlp).embed(target)
    assert float(np.linalg.norm(embedding)) == 0.0


def test_robust_extractor_enables_copula_guidance(
    robust: RobustSpacyGraphExtractor,
) -> None:
    initial = robust.extract(QUERY)
    assert [(t.source, t.label, t.target) for t in initial.triplets] == [
        ("Kaelen Voss", "be", "who")
    ]
    target = vextor.transform_query_graph(initial)
    assert [(t.source, t.label, t.target) for t in target.triplets] == [
        ("Kaelen Voss", "be", "person")
    ]
    embedding = SpacyCentroidEmbedder(robust.nlp).embed(target)
    assert float(np.linalg.norm(embedding)) > 0.0


def test_robust_decoder_prefers_copula_aligned_answer(
    robust: RobustSpacyGraphExtractor,
) -> None:
    tokenizer, model = _build_scenario()
    decoder = VextorDecoder(
        model, tokenizer, robust, SpacyCentroidEmbedder(robust.nlp)
    )
    result = decoder.generate(CONTEXT, QUERY, DecoderConfig(**_CONFIG))
    assert result.text == ALIGNED_ANSWER


def test_legacy_decoder_falls_back_to_fluent_path(
    legacy: SpacyGraphExtractor,
) -> None:
    """Same scenario, v1 stack: with the logical term stuck at zero the
    decoder is pure beam search and follows the fluent path."""
    tokenizer, model = _build_scenario()
    decoder = VextorDecoder(
        model, tokenizer, legacy, SpacyCentroidEmbedder(legacy.nlp)
    )
    result = decoder.generate(CONTEXT, QUERY, DecoderConfig(**_CONFIG))
    assert result.text == FLUENT_ANSWER
