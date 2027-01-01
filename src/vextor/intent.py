"""Intent transformation (SPEC §5, FR-INT) and the start-word filter set.

Interrogative placeholders in a query graph (`who`, `whom`, `where`,
`when`, `what`) are resolved to ontological classes so the target graph
represents the *shape* of the desired answer rather than the question
itself (source paper §3.2).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from types import MappingProxyType

from .graph import KnowledgeGraph

logger = logging.getLogger("vextor")

#: Default placeholder → ontological class mapping (SPEC FR-INT-1).
PLACEHOLDER_MAP: Mapping[str, str] = MappingProxyType(
    {
        "who": "person",
        "whom": "person",
        "where": "location",
        "when": "date",
        "what": "concept",
    }
)

#: Words that may not open a generated answer (SPEC §6.1). Matched against
#: the stripped, lowercased first candidate token.
FORBIDDEN_START_WORDS: frozenset[str] = frozenset(
    {
        "what", "why", "how", "who", "where", "when", "which",
        "is", "are", "was", "were", "do", "did", "does",
        "would", "will", "have", "has", "had", "should", "could", "can",
        "may", "might",
        "and",
    }
)


def transform_query_graph(
    graph: KnowledgeGraph,
    placeholder_map: Mapping[str, str] = PLACEHOLDER_MAP,
) -> KnowledgeGraph:
    """Map interrogative placeholder nodes to ontological classes.

    Pure function (SPEC FR-INT-4): returns a new graph; the input is not
    mutated. A node whose lowercased label is a placeholder is renamed
    (identifier and label) to its class; all edges are re-emitted between
    the mapped endpoints with their original labels, preserving insertion
    order (FR-INT-2/3).
    """
    transformed = KnowledgeGraph()

    node_mapping: dict[str, str] = {}
    for node in graph.nodes:
        mapped = placeholder_map.get(node.lower())
        if mapped is not None:
            logger.debug("intent transform: node %r replaced by %r", node, mapped)
            node_mapping[node] = mapped
        else:
            node_mapping[node] = node

    for new_node in node_mapping.values():
        transformed.add_node(new_node)

    for triplet in graph.triplets:
        transformed.add_edge(
            node_mapping[triplet.source],
            node_mapping[triplet.target],
            triplet.label,
        )

    logger.debug(
        "intent transform: %d nodes / %d triplets in, %d nodes / %d triplets out",
        len(graph.nodes),
        graph.number_of_edges,
        len(transformed.nodes),
        transformed.number_of_edges,
    )
    return transformed
