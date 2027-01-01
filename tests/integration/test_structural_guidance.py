"""Decoder-level structural discrimination with the v3 WL embedder.

Scenario: two candidate answers use the *same words* and complete their
graphs at the same generation step; they differ only in the semantic roles:

- inverted (the model's marginal favorite): "The Quantum-Flux Engine
  invented Kaelen Voss." — `(Quantum-Flux Engine)-[invent]->(Kaelen Voss)`
- correct: "Kaelen Voss invented the Quantum-Flux Engine." —
  `(Kaelen Voss)-[invent]->(Quantum-Flux Engine)`

The centroid embedder gives both bags of words identical similarity; the
WL kernel (SPEC §4A, channel R) penalizes the inverted roles at the
similarity level (`test_embedding_wl.py::test_role_inversion_is_penalized`).
This test pins the decoder-level consequence: guided by WL, the decoder
selects the role-correct answer.
"""

from __future__ import annotations

from helpers.scripted_lm import build_scenario
from vextor import (
    DecoderConfig,
    RobustSpacyGraphExtractor,
    SpacyCentroidEmbedder,
    VextorDecoder,
    WLGraphEmbedder,
)

CONTEXT = "The engineer Kaelen Voss invented the Quantum-Flux Engine in 3042."
QUERY = "Who invented the Quantum-Flux Engine?"

CORRECT_ANSWER = " Kaelen Voss invented the Quantum-Flux Engine."
INVERTED_ANSWER = " The Quantum-Flux Engine invented Kaelen Voss."

_SCRIPT = {
    "": [(" The", 5.0), (" Kaelen", 4.95), (" In", 2.0), (" It", 1.5)],
    " The": [(" Quantum", 6.0), (" crisis", 2.0)],
    " The Quantum": [("-", 6.0), (" x", 2.0)],
    " The Quantum-": [("Flux", 6.0), (" x", 2.0)],
    " The Quantum-Flux": [(" Engine", 6.0), (" x", 2.0)],
    " The Quantum-Flux Engine": [(" invented", 6.0), (" is", 2.0)],
    " The Quantum-Flux Engine invented": [(" Kaelen", 6.0), (" x", 2.0)],
    " The Quantum-Flux Engine invented Kaelen": [(" Voss", 6.0), (" x", 2.0)],
    " The Quantum-Flux Engine invented Kaelen Voss": [(".", 6.0), (" x", 2.0)],
    " Kaelen": [(" Voss", 6.0), (" x", 2.0)],
    " Kaelen Voss": [(" invented", 6.0), (" x", 2.0)],
    " Kaelen Voss invented": [(" the", 6.0), (" x", 2.0)],
    " Kaelen Voss invented the": [(" Quantum", 6.0), (" x", 2.0)],
    " Kaelen Voss invented the Quantum": [("-", 6.0), (" x", 2.0)],
    " Kaelen Voss invented the Quantum-": [("Flux", 6.0), (" x", 2.0)],
    " Kaelen Voss invented the Quantum-Flux": [(" Engine", 6.0), (" x", 2.0)],
    " Kaelen Voss invented the Quantum-Flux Engine": [(".", 6.0), (" x", 2.0)],
}

_CONFIG = {
    "beam_width": 2,
    "max_new_tokens": 12,
    "alpha_start": 0.8,
    "alpha_end": 0.2,
    "context_grounding": False,
}


def _run(embedder) -> str:
    extractor = RobustSpacyGraphExtractor()
    tokenizer, model = build_scenario(CONTEXT, QUERY, _SCRIPT)
    decoder = VextorDecoder(model, tokenizer, extractor, embedder)
    return decoder.generate(CONTEXT, QUERY, DecoderConfig(**_CONFIG)).text


def test_wl_guided_decoder_selects_role_correct_answer() -> None:
    assert _run(WLGraphEmbedder()) == CORRECT_ANSWER


def test_centroid_baseline_on_same_scenario() -> None:
    """Characterization, not a contract: with word-vector similarity the
    correct path currently wins too (its non-empty graphs start forming two
    tokens earlier). Recorded so a future change in either component makes
    the behavioral delta visible instead of silent."""
    extractor = RobustSpacyGraphExtractor()
    assert _run(SpacyCentroidEmbedder(extractor.nlp)) == CORRECT_ANSWER
