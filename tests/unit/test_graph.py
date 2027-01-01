"""Unit tests for the KnowledgeGraph domain model (SPEC §2, FR-EXT-4, FR-FMT)."""

from __future__ import annotations

import vextor
from vextor import EMPTY_GRAPH_MARKER, KnowledgeGraph, Triplet


def test_empty_graph_marker_is_exact_legacy_string() -> None:
    # SPEC FR-FMT-1: the marker is preserved verbatim from the prototype.
    assert EMPTY_GRAPH_MARKER == "[Grafo Vacío]"
    assert vextor.format_graph_as_string(KnowledgeGraph()) == "[Grafo Vacío]"


def test_add_edge_adds_endpoints_and_preserves_insertion_order() -> None:
    graph = KnowledgeGraph()
    graph.add_edge("cat", "fish", "eat")
    graph.add_edge("dog", "cat", "chase")
    assert graph.nodes == ("cat", "fish", "dog")
    assert graph.triplets == (
        Triplet("cat", "fish", "eat"),
        Triplet("dog", "cat", "chase"),
    )


def test_repeated_node_is_not_duplicated() -> None:
    graph = KnowledgeGraph()
    graph.add_node("cat")
    graph.add_node("cat")
    assert graph.nodes == ("cat",)


def test_repeated_edge_overwrites_label_in_place() -> None:
    # networkx attribute-update semantics (SPEC FR-EXT-4): the label is
    # overwritten but the edge keeps its original insertion position.
    graph = KnowledgeGraph()
    graph.add_edge("cat", "fish", "eat")
    graph.add_edge("dog", "cat", "chase")
    graph.add_edge("cat", "fish", "catch")
    assert graph.triplets == (
        Triplet("cat", "fish", "catch"),
        Triplet("dog", "cat", "chase"),
    )


def test_self_loop_is_allowed() -> None:
    graph = KnowledgeGraph()
    graph.add_edge("person", "person", "see")
    assert graph.triplets == (Triplet("person", "person", "see"),)


def test_graph_equality_and_repr() -> None:
    a = KnowledgeGraph()
    b = KnowledgeGraph()
    a.add_edge("cat", "fish", "eat")
    b.add_edge("cat", "fish", "eat")
    assert a == b
    assert "(cat)-[eat]->(fish)" in repr(a)
    assert a != object()


def test_format_multiple_triplets_joined_by_semicolon() -> None:
    graph = KnowledgeGraph()
    graph.add_edge("cat", "fish", "eat")
    graph.add_edge("dog", "cat", "chase")
    assert (
        vextor.format_graph_as_string(graph)
        == "(cat)-[eat]->(fish); (dog)-[chase]->(cat)"
    )


def test_len_and_iter_follow_node_insertion_order() -> None:
    """``len(graph)`` counts nodes and iteration yields them in insertion order."""
    graph = KnowledgeGraph()
    graph.add_edge("cat", "fish", "eat")
    graph.add_edge("dog", "cat", "chase")
    assert len(graph) == 3
    assert list(graph) == ["cat", "fish", "dog"]
    assert len(KnowledgeGraph()) == 0
    assert list(KnowledgeGraph()) == []
