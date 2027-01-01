"""Unit tests for the NeXis graph-view projection (SPEC NFR-API-6)."""

from __future__ import annotations

from vextor import KnowledgeGraph
from vextor_nexis import EDGE_KIND, GRAPH_VIEW_KIND, NODE_KIND, graph_view


def _graph(*edges: tuple[str, str, str]) -> KnowledgeGraph:
    graph = KnowledgeGraph()
    for source, target, label in edges:
        graph.add_edge(source, target, label)
    return graph


def test_empty_graph_projects_to_empty_view() -> None:
    view = graph_view(KnowledgeGraph())
    assert view["nodes"] == []
    assert view["edges"] == []
    assert view["metadata"]["node_count"] == 0
    assert view["metadata"]["edge_count"] == 0


def test_node_ids_are_positional_and_follow_insertion_order() -> None:
    view = graph_view(_graph(("cat", "fish", "eat"), ("dog", "cat", "chase")))
    assert [node["id"] for node in view["nodes"]] == ["n0", "n1", "n2"]
    assert [node["label"] for node in view["nodes"]] == ["cat", "fish", "dog"]
    assert {node["kind"] for node in view["nodes"]} == {NODE_KIND}


def test_edge_endpoints_reference_node_ids() -> None:
    view = graph_view(_graph(("cat", "fish", "eat"), ("dog", "cat", "chase")))
    identifiers = {node["label"]: node["id"] for node in view["nodes"]}
    assert [edge["id"] for edge in view["edges"]] == ["e0", "e1"]
    assert view["edges"][0]["source"] == identifiers["cat"]
    assert view["edges"][0]["target"] == identifiers["fish"]
    assert view["edges"][1]["source"] == identifiers["dog"]
    assert view["edges"][1]["target"] == identifiers["cat"]


def test_edge_carries_relation_label_and_endpoint_labels() -> None:
    view = graph_view(_graph(("cat", "fish", "eat")))
    edge = view["edges"][0]
    assert edge["text"] == "eat"
    assert edge["source_label"] == "cat"
    assert edge["target_label"] == "fish"
    assert edge["kind"] == EDGE_KIND


def test_negated_relation_label_is_preserved_verbatim() -> None:
    # SPEC FR-EXT3-2 / ADR-0008: the "not:" prefix is part of the label.
    view = graph_view(_graph(("cat", "fish", "not:eat")))
    assert view["edges"][0]["text"] == "not:eat"


def test_metadata_reports_kind_and_counts() -> None:
    view = graph_view(_graph(("cat", "fish", "eat"), ("dog", "cat", "chase")))
    metadata = view["metadata"]
    assert metadata["kind"] == GRAPH_VIEW_KIND
    assert metadata["node_count"] == 3
    assert metadata["edge_count"] == 2
    assert metadata["truncated"] is False
    assert metadata["execution_trace_available"] is False


def test_projection_does_not_mutate_the_source_graph() -> None:
    graph = _graph(("cat", "fish", "eat"), ("dog", "cat", "chase"))
    before_nodes, before_triplets = graph.nodes, graph.triplets
    graph_view(graph)
    assert graph.nodes == before_nodes
    assert graph.triplets == before_triplets
    assert len(graph) == 3
    assert graph.number_of_edges == 2
