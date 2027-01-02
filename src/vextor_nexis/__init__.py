"""veXtor → NeXis graph-view integration (out-of-core, SPEC NFR-API-6).

This package projects a :class:`vextor.KnowledgeGraph` onto the JSON contract
the NeXis graph viewer consumes. It is deliberately separate from
``vextor``: it imports only the public API, adds no runtime dependency to the
core, and changes no decoding, extraction or embedding behavior.
"""

from .export import (
    EXPORT_KIND,
    EXPORT_VERSION,
    PROVENANCE_KIND,
    ExportProvenance,
    GraphExport,
    build_export,
    context_graph,
    query_graph,
    write_export,
)
from .view import (
    EDGE_KIND,
    GRAPH_VIEW_KIND,
    NODE_KIND,
    GraphView,
    GraphViewEdge,
    GraphViewMetadata,
    GraphViewNode,
    graph_view,
)

__version__ = "11.1.0"

__all__ = [
    "EDGE_KIND",
    "EXPORT_KIND",
    "EXPORT_VERSION",
    "GRAPH_VIEW_KIND",
    "NODE_KIND",
    "PROVENANCE_KIND",
    "ExportProvenance",
    "GraphExport",
    "GraphView",
    "GraphViewEdge",
    "GraphViewMetadata",
    "GraphViewNode",
    "build_export",
    "context_graph",
    "graph_view",
    "query_graph",
    "write_export",
]
