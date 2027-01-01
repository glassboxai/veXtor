"""Deterministic contracts for v8 soft contextual guidance (SPEC FR-DEC2)."""

from __future__ import annotations

import numpy as np

from helpers.scripted_lm import build_scenario
from vextor import DecoderConfig, KnowledgeGraph, VextorDecoder

CONTEXT = "CONTEXT"
QUERY = "QUERY"


class SemanticFixtureExtractor:
    """Small deterministic graph fixture: no parser or language model claims."""

    def extract(self, text: str) -> KnowledgeGraph:
        graph = KnowledgeGraph()
        if text == QUERY:
            graph.add_edge("question", "answer", "query")
        elif text == CONTEXT:
            graph.add_edge("evidence", "target", "answer")
            graph.add_edge("evidence", "background", "background")
        elif "Relevant" in text:
            graph.add_edge("evidence", "target", "answer")
        elif "ContextOnly" in text:
            graph.add_edge("evidence", "background", "background")
        elif "Paraphrase" in text:
            graph.add_edge("evidence", "target", "paraphrase")
        elif "TimeShift" in text:
            graph.add_edge("evidence", "target", "time-shift")
        elif "Unsupported" in text:
            graph.add_edge("claim", "target", "unsupported")
        else:
            graph.add_edge("noise", "topic", "drift")
        return graph


class SemanticFixtureEmbedder:
    """Pins intended relative semantic alignment, independently of spaCy."""

    def embed(self, graph: KnowledgeGraph) -> np.ndarray:
        relations = {triplet.label for triplet in graph.triplets}
        if relations == {"query"}:
            return np.array([1.0, 0.0])
        if relations == {"answer", "background"}:
            return np.array([0.8, 0.6])
        vectors = {
            "answer": [1.0, 0.1],
            "background": [0.0, 1.0],
            "paraphrase": [0.95, 0.1],
            "time-shift": [0.9, 0.15],
            "unsupported": [0.9, 0.1],
            "drift": [-1.0, 0.0],
        }
        return np.array(vectors[next(iter(relations))])


def _generate(script: dict[str, list[tuple[str, float]]]):
    tokenizer, model = build_scenario(CONTEXT, QUERY, script)
    decoder = VextorDecoder(model, tokenizer, SemanticFixtureExtractor(), SemanticFixtureEmbedder())
    return decoder.generate(
        CONTEXT,
        QUERY,
        DecoderConfig(beam_width=2, max_new_tokens=2, alpha_start=0.0, alpha_end=0.0),
    )


def test_relevant_supported_answer_beats_more_fluent_topic_drift() -> None:
    result = _generate(
        {
            "": [(" Fluent", 6.0), (" Relevant", 5.0)],
            " Fluent": [(".", 6.0)],
            " Relevant": [(".", 6.0)],
        }
    )
    assert result.text == " Relevant."
    assert result.soft_support_score == 1.0


def test_context_related_but_query_irrelevant_answer_loses() -> None:
    result = _generate(
        {
            "": [(" ContextOnly", 6.0), (" Relevant", 5.0)],
            " ContextOnly": [(".", 6.0)],
            " Relevant": [(".", 6.0)],
        }
    )
    assert result.text == " Relevant."


def test_paraphrase_is_not_blocked_by_exact_triplet_mismatch() -> None:
    result = _generate({"": [(" Paraphrase", 6.0)], " Paraphrase": [(".", 6.0)]})
    assert result.text == " Paraphrase."
    assert result.soft_support_score == 0.0


def test_temporal_modifier_difference_is_not_blocked() -> None:
    result = _generate({"": [(" TimeShift", 6.0)], " TimeShift": [(".", 6.0)]})
    assert result.text == " TimeShift."
    assert result.soft_support_score == 0.0


def test_unsupported_assertion_receives_penalty_but_returns_best_beam() -> None:
    result = _generate({"": [(" Unsupported", 6.0)], " Unsupported": [(".", 6.0)]})
    assert result.text == " Unsupported."
    assert result.soft_support_score == 0.0


class QueryGateExtractor:
    """Fixture where full-context support conflicts with query relevance."""

    def extract(self, text: str) -> KnowledgeGraph:
        graph = KnowledgeGraph()
        if text == "GATED_QUERY":
            graph.add_edge("query", "target", "query")
        elif text in ("GATED_CONTEXT", "supported evidence") or "Supported" in text:
            graph.add_edge("context", "fact", "background")
        elif text == "relevant evidence" or "Relevant" in text:
            graph.add_edge("answer", "target", "relevant")
        return graph


class QueryGateEmbedder:
    def embed(self, graph: KnowledgeGraph) -> np.ndarray:
        labels = {triplet.label for triplet in graph.triplets}
        if labels in ({"query"}, {"relevant"}):
            return np.array([1.0, 0.0])
        if labels == {"background"}:
            return np.array([0.0, 1.0])
        return np.zeros(2)


class QueryGateTextEmbedder:
    """Text-first local evidence fixture; graph coverage is deliberately partial."""

    def embed(self, text: str) -> np.ndarray:
        if text in ("GATED_QUERY", "EMPTY_QUERY", "relevant evidence") or "Relevant" in text:
            return np.array([1.0, 0.0])
        if text == "supported evidence" or "Supported" in text:
            return np.array([0.0, 1.0])
        return np.zeros(2)

    def units(self, text: str) -> tuple[str, ...]:
        assert text == "GATED_CONTEXT"
        return ("supported evidence", "relevant evidence")


def _query_gate_result(query: str, script: dict[str, list[tuple[str, float]]]):
    tokenizer, model = build_scenario("GATED_CONTEXT", query, script)
    decoder = VextorDecoder(
        model,
        tokenizer,
        QueryGateExtractor(),
        QueryGateEmbedder(),
        QueryGateTextEmbedder(),
    )
    return decoder.generate(
        "GATED_CONTEXT",
        query,
        DecoderConfig(
            beam_width=2,
            max_new_tokens=2,
            alpha_start=0.0,
            alpha_end=0.0,
            query_weight=0.2,
            context_weight=0.4,
            triplet_support_weight=0.4,
        ),
    )


def test_query_irrelevant_supported_fact_receives_no_context_bonus() -> None:
    result = _query_gate_result(
        "GATED_QUERY",
        {
            "": [(" Supported", 6.0), (" Relevant", 5.0)],
            " Supported": [(".", 6.0)],
            " Relevant": [(".", 6.0)],
        },
    )
    assert result.text == " Relevant."


def test_empty_query_graph_does_not_bias_toward_context_fact() -> None:
    result = _query_gate_result(
        "EMPTY_QUERY",
        {
            "": [(" Relevant", 6.0), (" Supported", 5.0)],
            " Relevant": [(".", 6.0)],
            " Supported": [(".", 6.0)],
        },
    )
    assert result.text == " Relevant."


class PrecisionFixtureExtractor:
    """Leaves graph signals empty so the text-level contract is isolated."""

    def extract(self, text: str) -> KnowledgeGraph:
        return KnowledgeGraph()


class PrecisionFixtureTextEmbedder:
    def embed(self, text: str) -> np.ndarray:
        return np.array([1.0, 0.0])

    def units(self, text: str) -> tuple[str, ...]:
        return (text,)


def test_precision_can_select_grounded_completion_outside_narrow_top_k() -> None:
    context = "Apollo 13 launched on April 11, 1970."
    query = "When did Apollo 13 launch?"
    tokenizer, model = build_scenario(
        context,
        query,
        {
            "": [(" Apollo", 6.0)],
            " Apollo": [(" 13", 6.0)],
            " Apollo 13": [(" launched", 6.0)],
            " Apollo 13 launched": [(" on", 6.0)],
            " Apollo 13 launched on": [(" April", 6.0)],
            " Apollo 13 launched on April": [(" 11", 6.0)],
            " Apollo 13 launched on April 11": [(",", 6.0)],
            " Apollo 13 launched on April 11,": [(" 1970", 6.0)],
            " Apollo 13 launched on April 11, 1970": [
                (" Florida", 6.0),
                (" today", 5.0),
                (" apparently", 4.0),
                (".", 3.0),
            ],
        },
    )
    decoder = VextorDecoder(
        model,
        tokenizer,
        PrecisionFixtureExtractor(),
        QueryGateEmbedder(),
        PrecisionFixtureTextEmbedder(),
    )

    result = decoder.generate(
        context,
        query,
        DecoderConfig(
            beam_width=1,
            max_new_tokens=10,
            alpha_start=0.0,
            alpha_end=0.0,
        ),
    )

    assert result.text == " Apollo 13 launched on April 11, 1970."
