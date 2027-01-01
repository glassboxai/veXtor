"""Deterministic contracts for v10 soft evidence-token injection."""

from __future__ import annotations

import numpy as np

from helpers.scripted_lm import build_scenario
from vextor import DecoderConfig, KnowledgeGraph, VextorDecoder

CONTEXT = "Anchor answer."
QUERY = "What does Anchor provide?"


class EmptyExtractor:
    def extract(self, text: str) -> KnowledgeGraph:
        return KnowledgeGraph()


class ZeroGraphEmbedder:
    def embed(self, graph: KnowledgeGraph) -> np.ndarray:
        return np.zeros(1)


class ConstantTextEmbedder:
    def embed(self, text: str) -> np.ndarray:
        return np.array([1.0, 0.0])

    def units(self, text: str) -> tuple[str, ...]:
        return (text,)


SCRIPT = {
    "": [(" Fluent", 6.0)],
    " Anchor": [(" Fluent", 6.0)],
    " Anchor answer": [(" Fluent", 6.0)],
}


def _decoder() -> VextorDecoder:
    tokenizer, model = build_scenario(CONTEXT, QUERY, SCRIPT)
    return VextorDecoder(
        model,
        tokenizer,
        EmptyExtractor(),
        ZeroGraphEmbedder(),
        ConstantTextEmbedder(),
    )


def test_anchor_tokens_can_win_even_when_absent_from_llm_top_k() -> None:
    result = _decoder().generate(
        CONTEXT,
        QUERY,
        DecoderConfig(
            beam_width=1,
            max_new_tokens=3,
            alpha_start=0.0,
            alpha_end=0.0,
            collect_trace=True,
        ),
    )

    assert result.text == " Anchor answer."
    assert result.trace is not None
    injected = [candidate for step in result.trace for candidate in step.candidates if candidate.evidence_injected]
    assert [candidate.token for candidate in injected] == [" Anchor", " answer", "."]
    assert injected[0].logprob < result.trace[0].candidates[0].logprob


def test_injection_can_be_disabled_without_filtering_any_llm_candidate() -> None:
    result = _decoder().generate(
        CONTEXT,
        QUERY,
        DecoderConfig(
            beam_width=1,
            max_new_tokens=1,
            alpha_start=0.0,
            alpha_end=0.0,
            evidence_token_injection=False,
        ),
    )

    assert result.text == " Fluent"


def test_content_fragment_alignment_proposes_anchor_continuation() -> None:
    """A query-shaped lead-in can advance an anchor without copying its start."""
    context = "The framework provides guidance."
    query = "What does Cybersecurity Framework 2.0 provide?"
    tokenizer, model = build_scenario(
        context,
        query,
        {
            "": [(" Cybersecurity", 6.0)],
            " Cybersecurity": [(" Framework", 6.0)],
            " Cybersecurity Framework": [(" 2", 6.0)],
            " Cybersecurity Framework 2": [(".", 6.0)],
            " Cybersecurity Framework 2.": [("0", 6.0)],
            " Cybersecurity Framework 2.0": [(" provides", 6.0)],
            " Cybersecurity Framework 2.0 provides": [(" Fluent", 6.0)],
        },
    )
    decoder = VextorDecoder(
        model,
        tokenizer,
        EmptyExtractor(),
        ZeroGraphEmbedder(),
        ConstantTextEmbedder(),
    )

    result = decoder.generate(
        context,
        query,
        DecoderConfig(
            beam_width=1,
            max_new_tokens=7,
            alpha_start=1.0,
            alpha_end=1.0,
            collect_trace=True,
        ),
    )

    assert result.trace is not None
    injected = [
        candidate.token
        for step in result.trace
        for candidate in step.candidates
        if candidate.evidence_injected
    ]
    assert " guidance" in injected
