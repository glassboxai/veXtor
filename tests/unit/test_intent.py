"""Unit tests for intent transformation and the forbidden-word set (SPEC §5, §6.1)."""

from __future__ import annotations

import vextor
from vextor import FORBIDDEN_START_WORDS, PLACEHOLDER_MAP, KnowledgeGraph


def _graph(*edges: tuple[str, str, str]) -> KnowledgeGraph:
    graph = KnowledgeGraph()
    for source, target, label in edges:
        graph.add_edge(source, target, label)
    return graph


def test_placeholder_map_matches_specification() -> None:
    assert dict(PLACEHOLDER_MAP) == {
        "who": "person",
        "whom": "person",
        "where": "location",
        "when": "date",
        "what": "concept",
    }


def test_forbidden_start_words_match_specification() -> None:
    assert frozenset(
        {
            "what", "why", "how", "who", "where", "when", "which",
            "is", "are", "was", "were", "do", "did", "does",
            "would", "will", "have", "has", "had", "should", "could", "can",
            "may", "might",
            "and",
        }
    ) == FORBIDDEN_START_WORDS


def test_placeholder_node_is_renamed_to_class() -> None:
    graph = _graph(("who", "Engine", "invent"))
    target = vextor.transform_query_graph(graph)
    assert target.nodes == ("person", "Engine")
    assert target.triplets[0].source == "person"
    assert target.triplets[0].label == "invent"


def test_matching_is_case_insensitive_on_labels() -> None:
    graph = KnowledgeGraph()
    graph.add_node("Who")
    target = vextor.transform_query_graph(graph)
    assert target.nodes == ("person",)


def test_non_placeholder_nodes_and_edge_order_preserved() -> None:
    graph = _graph(("cat", "fish", "eat"), ("dog", "cat", "chase"))
    target = vextor.transform_query_graph(graph)
    assert target.triplets == graph.triplets


def test_transformation_is_pure() -> None:
    graph = _graph(("who", "Engine", "invent"))
    vextor.transform_query_graph(graph)
    assert graph.nodes == ("who", "Engine")  # input unchanged (FR-INT-4)


def test_colliding_mapped_nodes_merge_edges() -> None:
    # "who" and "whom" both map to "person"; a who->whom edge becomes a
    # self-loop on the merged node (prototype networkx semantics).
    graph = _graph(("who", "whom", "see"))
    target = vextor.transform_query_graph(graph)
    assert target.nodes == ("person",)
    assert target.triplets[0].source == target.triplets[0].target == "person"


def test_custom_placeholder_map() -> None:
    graph = _graph(("who", "Engine", "invent"))
    target = vextor.transform_query_graph(graph, {"who": "agent"})
    assert target.nodes == ("agent", "Engine")
