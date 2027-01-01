"""Project a :class:`vextor.KnowledgeGraph` onto the NeXis graph-view contract.

This module is an out-of-core integration surface: it imports only the
public API re-exported by :mod:`vextor` and never mutates decoder, extractor
or embedder state (SPEC NFR-API-6).
"""

from __future__ import annotations

from typing import TypedDict

from vextor import KnowledgeGraph

GRAPH_VIEW_KIND = "vextor_graph_view"
"""Metadata kind identifying a projected veXtor graph view."""

NODE_KIND = "concept"
"""Node kind expected by the NeXis viewer."""

EDGE_KIND = "directed_connection"
"""Edge kind expected by the NeXis viewer."""


class GraphViewNode(TypedDict):
    """One viewer node: stable identifier plus its label."""

    id: str
    label: str
    kind: str


class GraphViewEdge(TypedDict):
    """One viewer edge: endpoints by identifier plus the relation label."""

    id: str
    source: str
    target: str
    source_label: str
    target_label: str
    text: str
    kind: str


class GraphViewMetadata(TypedDict):
    """Counts and capability flags for one projected graph."""

    kind: str
    node_count: int
    edge_count: int
    truncated: bool
    execution_trace_available: bool


class GraphView(TypedDict):
    """A graph projected onto the viewer contract."""

    nodes: list[GraphViewNode]
    edges: list[GraphViewEdge]
    metadata: GraphViewMetadata


def graph_view(graph: KnowledgeGraph) -> GraphView:
    """Project ``graph`` onto the viewer contract without altering it.

    Node identifiers are positional (``n0``, ``n1``, ...) and follow the
    graph's first-insertion order, so the projection is deterministic for a
    deterministic extraction (SPEC NFR-1). Edge identifiers are positional
    over :attr:`KnowledgeGraph.triplets` in the same order.
    """
    labels = graph.nodes
    identifiers = {label: f"n{index}" for index, label in enumerate(labels)}
    nodes: list[GraphViewNode] = [
        {"id": identifiers[label], "label": label, "kind": NODE_KIND}
        for label in labels
    ]
    edges: list[GraphViewEdge] = [
        {
            "id": f"e{index}",
            "source": identifiers[triplet.source],
            "target": identifiers[triplet.target],
            "source_label": triplet.source,
            "target_label": triplet.target,
            "text": triplet.label,
            "kind": EDGE_KIND,
        }
        for index, triplet in enumerate(graph.triplets)
    ]
    return {
        "nodes": nodes,
        "edges": edges,
        "metadata": {
            "kind": GRAPH_VIEW_KIND,
            "node_count": len(nodes),
            "edge_count": len(edges),
            "truncated": False,
            "execution_trace_available": False,
        },
    }
