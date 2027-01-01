"""Deterministic contracts for v9 soft completion guidance (FR-DEC2-7)."""

from __future__ import annotations

import numpy as np

from helpers.scripted_lm import build_scenario
from vextor import DecoderConfig, KnowledgeGraph, VextorDecoder


class EmptyExtractor:
    """Keeps the contract text-first rather than graph-shape dependent."""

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


CONTEXT = "Apollo 13 launched on April 11, 1970."
QUERY = "When did Apollo 13 launch?"
PREFIX = " Apollo 13 launched on April 11, 1970"


def _decoder(script: dict[str, list[tuple[str, float]]]) -> VextorDecoder:
    tokenizer, model = build_scenario(CONTEXT, QUERY, script)
    return VextorDecoder(
        model,
        tokenizer,
        EmptyExtractor(),
        ZeroGraphEmbedder(),
        ConstantTextEmbedder(),
    )


def _prefix_script(last_tokens: list[tuple[str, float]]) -> dict[str, list[tuple[str, float]]]:
    return {
        "": [(" Apollo", 6.0)],
        " Apollo": [(" 13", 6.0)],
        " Apollo 13": [(" launched", 6.0)],
        " Apollo 13 launched": [(" on", 6.0)],
        " Apollo 13 launched on": [(" April", 6.0)],
        " Apollo 13 launched on April": [(" 11", 6.0)],
        " Apollo 13 launched on April 11": [(",", 6.0)],
        " Apollo 13 launched on April 11,": [(" 1970", 6.0)],
        PREFIX: last_tokens,
    }


def test_supported_terminal_beats_more_likely_unsupported_tail() -> None:
    decoder = _decoder(_prefix_script([(" Florida", 6.0), (".", 5.0)]))

    result = decoder.generate(
        CONTEXT,
        QUERY,
        DecoderConfig(
            beam_width=1,
            max_new_tokens=10,
            alpha_start=0.2,
            alpha_end=0.2,
        ),
    )

    assert result.text == f"{PREFIX}."
    assert result.completion_score is not None
    assert result.completion_score > 0.0


def test_uncovered_continuation_remains_eligible_when_it_is_the_only_branch() -> None:
    script = _prefix_script([(" Florida", 6.0)])
    script[f"{PREFIX} Florida"] = [(".", 6.0)]
    decoder = _decoder(script)

    result = decoder.generate(
        CONTEXT,
        QUERY,
        DecoderConfig(
            beam_width=1,
            max_new_tokens=11,
            alpha_start=0.0,
            alpha_end=0.0,
            evidence_token_injection=False,
        ),
    )

    assert result.text == f"{PREFIX} Florida."
