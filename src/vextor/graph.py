"""Typed knowledge-graph domain model (SPEC §2, FR-EXT-4, FR-FMT).

`KnowledgeGraph` replaces the prototype's raw ``networkx.DiGraph`` while
preserving its observable semantics exactly (DISC-007):

- node identity equals its label string;
- at most one directed edge per ordered ``(source, target)`` pair — re-adding
  an existing edge overwrites its label in place (``networkx.DiGraph``
  attribute-update semantics), preserving the edge's insertion position;
- nodes and edges iterate in first-insertion order.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import NamedTuple

logger = logging.getLogger("vextor")

EMPTY_GRAPH_MARKER = "[Grafo Vacío]"
"""Exact empty-graph marker preserved from the prototype (SPEC FR-FMT-1)."""

NEGATION_PREFIX = "not:"
"""Prefix marking a negated relation label (SPEC FR-EXT3-2, ADR-0008)."""


class Triplet(NamedTuple):
    """A labeled directed edge: ``(source)-[label]->(target)``."""

    source: str
    target: str
    label: str


class KnowledgeGraph:
    """Insertion-ordered directed graph with labeled nodes and edges.

    Nodes are identified by their label string; there is no separate node
    attribute payload, matching how the prototype's extractor and intent
    transformer populate graphs (SPEC §2).
    """

    __slots__ = ("_edges", "_nodes")

    def __init__(self) -> None:
        """Create an empty graph with no nodes and no edges."""
        self._nodes: dict[str, None] = {}
        self._edges: dict[tuple[str, str], str] = {}
        logger.debug("graph: created empty KnowledgeGraph")

    def add_node(self, label: str) -> None:
        """Add a node; no-op if the label already exists (FR-EXT-4)."""
        if label not in self._nodes:
            self._nodes[label] = None
            logger.debug("graph: node added %r (total=%d)", label, len(self._nodes))
        else:
            logger.debug("graph: node %r already present, ignored", label)

    def add_edge(self, source: str, target: str, label: str) -> None:
        """Add endpoints (if new) and the directed edge.

        Re-adding an existing ``(source, target)`` edge overwrites its label
        in place, matching ``networkx.DiGraph`` attribute-update semantics
        (SPEC FR-EXT-4); the edge keeps its original insertion position.
        """
        self.add_node(source)
        self.add_node(target)
        overwritten = (source, target) in self._edges
        self._edges[(source, target)] = label
        logger.debug(
            "graph: edge (%r)-[%r]->(%r) %s (edges=%d)",
            source,
            label,
            target,
            "overwritten" if overwritten else "added",
            len(self._edges),
        )

    @property
    def nodes(self) -> tuple[str, ...]:
        """Node labels in first-insertion order."""
        return tuple(self._nodes)

    @property
    def triplets(self) -> tuple[Triplet, ...]:
        """Edges as triplets in first-insertion order."""
        return tuple(
            Triplet(source, target, label)
            for (source, target), label in self._edges.items()
        )

    @property
    def number_of_edges(self) -> int:
        """Number of distinct directed edges (``networkx`` ``number_of_edges``)."""
        return len(self._edges)

    def __len__(self) -> int:
        """Number of distinct nodes (``networkx`` ``len(graph)``)."""
        return len(self._nodes)

    def __iter__(self) -> Iterator[str]:
        """Iterate node labels in first-insertion order."""
        return iter(self._nodes)

    def __eq__(self, other: object) -> bool:
        """Structural equality: same node order and same triplet order."""
        if not isinstance(other, KnowledgeGraph):
            return NotImplemented
        return self.nodes == other.nodes and self.triplets == other.triplets

    def __repr__(self) -> str:
        """Readable form rendering the graph with :func:`format_graph_as_string`."""
        return f"KnowledgeGraph({format_graph_as_string(self)})"


def format_graph_as_string(graph: KnowledgeGraph) -> str:
    """Render a graph as ``(a)-[r]->(b); (c)-[s]->(d)`` (SPEC FR-FMT).

    Returns :data:`EMPTY_GRAPH_MARKER` for edge-less graphs.
    """
    if graph.number_of_edges == 0:
        logger.debug("graph: formatting empty graph as marker")
        return EMPTY_GRAPH_MARKER
    formatted = "; ".join(
        f"({t.source})-[{t.label}]->({t.target})" for t in graph.triplets
    )
    logger.debug("graph: formatted %d triplets", graph.number_of_edges)
    return formatted
