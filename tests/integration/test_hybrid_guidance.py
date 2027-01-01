"""Decoder-level contracts for the v4 hybrid embedder (SPEC §4B, ADR-0007).

Three scenarios, one per measured weakness of a pure channel:

- A (early-exit decoy, toy bigram): a short, perfectly fluent but
  unrelated answer freezes its beam score before the long aligned answer
  completes its discriminating triple. Pure WL loses this (ADR-0006
  "no partial credit" consequence); the centroid's graded early credit
  must let the hybrid escape the decoy.
- B (exact-tie role inversion, scripted LM): identical words, identical
  logits, identical timing; only the WL channel's role features can
  decide. Mirrors `test_structural_guidance.py` for the v3 default.
- C (synonym answer, scripted LM): the only aligned path uses 'created'
  where the query says 'invented' — lexically invisible to pure WL
  (FR-EMB2-6); the centroid channel must carry it.

Scenario A drives the real toy bigram backend from `examples/`; B and C
use the scripted LM helpers.
"""

from __future__ import annotations

import sys
from pathlib import Path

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

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))

from toy_backend import ToyLanguageModel, ToyTokenizer

CONTEXT = "The engineer Kaelen Voss invented the Quantum-Flux Engine in 3042."
QUERY = "Who invented the Quantum-Flux Engine?"

ALIGNED = " Kaelen Voss invented the Quantum-Flux Engine."
DECOY = " The energy crisis was solved."
SYNONYM_ANSWER = " Kaelen Voss created the Quantum-Flux Engine."

_CONFIG = {
    "beam_width": 2,
    "max_new_tokens": 12,
    "alpha_start": 0.8,
    "alpha_end": 0.2,
    "context_grounding": False,
}


@pytest.fixture(scope="module")
def extractor(shared_nlp) -> RobustSpacyGraphExtractor:
    return RobustSpacyGraphExtractor(shared_nlp)


def _run_scripted(embedder, script) -> str:
    extractor = RobustSpacyGraphExtractor()
    tokenizer, model = build_scenario(CONTEXT, QUERY, script)
    decoder = VextorDecoder(model, tokenizer, extractor, embedder)
    return decoder.generate(CONTEXT, QUERY, DecoderConfig(**_CONFIG)).text


# --- Scenario A: early-exit decoy (toy bigram) ------------------------------

_A_CONTEXT = (
    "In the remote galaxy of Xylos, the energy crisis was solved in the year 3042. "
    "While many attempted to harness star power, it was the engineer Kaelen Voss "
    "who invented the Quantum-Flux Engine. This engine allowed ships to travel "
    "without fuel."
)
_A_APPENDIX = (
    " Answer: Kaelen Voss invented the Quantum-Flux Engine."
    " Answer: The energy crisis was solved."
)


def _run_toy(embedder) -> str:
    extractor = RobustSpacyGraphExtractor()
    tokenizer = ToyTokenizer()
    model = ToyLanguageModel(tokenizer, training_text=_A_CONTEXT + _A_APPENDIX)
    decoder = VextorDecoder(model, tokenizer, extractor, embedder)
    config = DecoderConfig(
        beam_width=3, max_new_tokens=20, alpha_start=0.8, alpha_end=0.2,
        context_grounding=False,
    )
    return decoder.generate(_A_CONTEXT, QUERY, config).text


def test_hybrid_escapes_early_exit_decoy() -> None:
    """Contract: the v4 default does not fall for the fluent decoy; the
    answer names Kaelen Voss (the 'who'-relative variant is accepted — it
    states the same fact)."""
    result = _run_toy(HybridGraphEmbedder())
    assert result != DECOY
    assert "Kaelen Voss" in result


def test_pure_wl_falls_for_early_exit_decoy() -> None:
    """Characterization, not a contract: pins the pure-WL weakness that
    justified the hybrid (ADR-0007 measurements)."""
    assert _run_toy(WLGraphEmbedder()) == DECOY


def test_pure_centroid_escapes_early_exit_decoy() -> None:
    """Characterization: the centroid channel is what rescues scenario A."""
    result = _run_toy(SpacyCentroidEmbedder())
    assert result != DECOY
    assert "Kaelen Voss" in result


# --- Scenario B: exact-tie role inversion (scripted) -------------------------

_MIRROR_SCRIPT = {
    "": [(" The", 5.0), (" Kaelen", 5.0)],
    " The": [(" Quantum", 5.0)],
    " The Quantum": [("-", 5.0)],
    " The Quantum-": [("Flux", 5.0)],
    " The Quantum-Flux": [(" Engine", 5.0)],
    " The Quantum-Flux Engine": [(" invented", 5.0)],
    " The Quantum-Flux Engine invented": [(" Kaelen", 5.0)],
    " The Quantum-Flux Engine invented Kaelen": [(" Voss", 5.0)],
    " The Quantum-Flux Engine invented Kaelen Voss": [(".", 5.0)],
    " Kaelen": [(" Voss", 5.0)],
    " Kaelen Voss": [(" invented", 5.0)],
    " Kaelen Voss invented": [(" the", 5.0)],
    " Kaelen Voss invented the": [(" Quantum", 5.0)],
    " Kaelen Voss invented the Quantum": [("-", 5.0)],
    " Kaelen Voss invented the Quantum-": [("Flux", 5.0)],
    " Kaelen Voss invented the Quantum-Flux": [(" Engine", 5.0)],
    " Kaelen Voss invented the Quantum-Flux Engine": [(".", 5.0)],
}


def test_hybrid_keeps_wl_role_discrimination() -> None:
    """Contract: the hybrid must not lose the v3 win — with identical
    words, logits and timing, it still selects the role-correct answer."""
    assert _run_scripted(HybridGraphEmbedder(), _MIRROR_SCRIPT) == ALIGNED


# --- Scenario C: synonym answer (scripted) ------------------------------------

def _chain(tokens: list[str]) -> dict:
    script = {}
    prefix = ""
    for token in tokens:
        script[prefix] = [(token, 5.0)]
        prefix += token
    return script


_SYNONYM_SCRIPT = _chain(
    [" The", " energy", " crisis", " was", " solved", "."]
) | _chain(
    [" Kaelen", " Voss", " created", " the", " Quantum", "-", "Flux", " Engine", "."]
)


def test_hybrid_selects_synonym_answer() -> None:
    """Contract: the only aligned path says 'created' while the query says
    'invented'; the centroid channel's lexical tolerance must carry the
    hybrid to the synonym answer over the unrelated decoy."""
    assert _run_scripted(HybridGraphEmbedder(), _SYNONYM_SCRIPT) == SYNONYM_ANSWER
