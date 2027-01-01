"""Legacy scripted context signal coverage; v8 has no evidence filter."""

from __future__ import annotations

import numpy as np

from helpers.scripted_lm import build_scenario
from vextor import DecoderConfig, KnowledgeGraph, VextorDecoder

CONTEXT = "Ada verifies the report."
QUERY = "Who verifies the report?"
SUPPORTED = " Ada verifies the report."
UNSUPPORTED = " Bob deletes the report."

SCRIPT = {
    "": [(" Bob", 6.0), (" Ada", 5.0), (" The", 1.0)],
    " Bob": [(" deletes", 6.0), (" waits", 1.0)],
    " Bob deletes": [(" the", 6.0), (" a", 1.0)],
    " Bob deletes the": [(" report", 6.0), (" file", 1.0)],
    " Bob deletes the report": [(".", 6.0), (" now", 1.0)],
    " Ada": [(" verifies", 6.0), (" waits", 1.0)],
    " Ada verifies": [(" the", 6.0), (" a", 1.0)],
    " Ada verifies the": [(" report", 6.0), (" file", 1.0)],
    " Ada verifies the report": [(".", 6.0), (" now", 1.0)],
}


class ExactExtractor:
    def extract(self, text: str) -> KnowledgeGraph:
        graph = KnowledgeGraph()
        if "Ada verifies" in text:
            graph.add_edge("Ada", "report", "verify")
        if "Bob deletes" in text:
            graph.add_edge("Bob", "report", "delete")
        return graph


class ZeroEmbedder:
    def embed(self, graph: KnowledgeGraph) -> np.ndarray:
        return np.zeros(1)


def _decoder() -> VextorDecoder:
    tokenizer, model = build_scenario(CONTEXT, QUERY, SCRIPT)
    return VextorDecoder(model, tokenizer, ExactExtractor(), ZeroEmbedder())


def test_unsupported_assertion_is_softly_outscored() -> None:
    result = _decoder().generate(
        CONTEXT, QUERY,
        DecoderConfig(beam_width=2, max_new_tokens=8, alpha_start=0.0, alpha_end=0.0),
    )
    assert result.text.startswith(SUPPORTED.removesuffix("."))
    assert "Bob deletes" not in result.text


def test_soft_support_prefers_supported_assertion() -> None:
    result = _decoder().generate(
        CONTEXT, QUERY,
        DecoderConfig(
            beam_width=2, max_new_tokens=8, alpha_start=0.0, alpha_end=0.0,
        ),
    )
    assert result.text.startswith(SUPPORTED.removesuffix("."))
    assert "Bob deletes" not in result.text


def test_v5_compatibility_keeps_more_likely_unsupported_path() -> None:
    result = _decoder().generate(
        CONTEXT, QUERY,
        DecoderConfig(
            beam_width=2, max_new_tokens=8, alpha_start=1.0, alpha_end=1.0,
            context_grounding=False,
        ),
    )
    assert result.text == UNSUPPORTED


def test_soft_support_can_rank_a_partially_generated_assertion() -> None:
    result = _decoder().generate(
        CONTEXT, QUERY,
        DecoderConfig(beam_width=2, max_new_tokens=4, alpha_start=0.0, alpha_end=0.0),
    )
    assert result.text == SUPPORTED.removesuffix(".")
