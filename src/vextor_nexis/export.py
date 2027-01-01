"""Build and write the JSON export consumed by the NeXis graph viewer.

Out-of-core integration surface: only the public :mod:`vextor` API is used
and no core behavior is modified (SPEC NFR-API-6).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TypedDict

from vextor import (
    GraphExtractor,
    HybridGraphEmbedder,
    KnowledgeGraph,
    RobustSpacyGraphExtractor,
    transform_query_graph,
)

from .view import GraphView, GraphViewEdge, GraphViewMetadata, GraphViewNode, graph_view

EXPORT_VERSION = 1
"""Schema version of the exported document."""

EXPORT_KIND = "vextor_graph_export"
"""Document kind identifying a veXtor export."""

PROVENANCE_KIND = "vextor_v11"
"""Provenance kind reported to the NeXis worker."""


class ExportProvenance(TypedDict):
    """Origin of one export, without timestamps so output stays deterministic."""

    kind: str
    module_version: str
    extractor: str
    embedder: str
    query_sha256: str
    node_count: int
    edge_count: int
    context_node_count: int
    context_edge_count: int


class GraphExport(TypedDict):
    """Complete exported document: query graph, optional context graph, provenance."""

    version: int
    kind: str
    query: str
    context: str | None
    nodes: list[GraphViewNode]
    edges: list[GraphViewEdge]
    metadata: GraphViewMetadata
    context_graph: GraphView | None
    provenance: ExportProvenance


def query_graph(query: str, extractor: GraphExtractor | None = None) -> KnowledgeGraph:
    """Return the intent-transformed query graph that guides decoding.

    Mirrors the first stage of :meth:`vextor.VextorDecoder.generate`
    (SPEC FR-DEC-1) using only public components; the decoder itself is not
    invoked or modified.
    """
    active = extractor if extractor is not None else RobustSpacyGraphExtractor()
    return transform_query_graph(active.extract(query))


def context_graph(context: str, extractor: GraphExtractor | None = None) -> KnowledgeGraph:
    """Return the context graph extracted from ``context`` (SPEC FR-DEC2-1)."""
    active = extractor if extractor is not None else RobustSpacyGraphExtractor()
    return active.extract(context)


def build_export(
    query: str,
    context: str | None = None,
    extractor: GraphExtractor | None = None,
) -> GraphExport:
    """Build the export document for ``query`` and optional ``context``.

    The query graph is always present. The context graph is included only
    when ``context`` is a non-empty string; it is never inferred.
    """
    active = extractor if extractor is not None else RobustSpacyGraphExtractor()
    context = context if context else None
    query_view = graph_view(query_graph(query, active))
    context_view = (
        graph_view(context_graph(context, active)) if context else None
    )
    provenance: ExportProvenance = {
        "kind": PROVENANCE_KIND,
        "module_version": _vextor_version(),
        "extractor": type(active).__name__,
        "embedder": HybridGraphEmbedder.__name__,
        "query_sha256": hashlib.sha256(query.encode("utf-8")).hexdigest(),
        "node_count": query_view["metadata"]["node_count"],
        "edge_count": query_view["metadata"]["edge_count"],
        "context_node_count": (
            context_view["metadata"]["node_count"] if context_view is not None else 0
        ),
        "context_edge_count": (
            context_view["metadata"]["edge_count"] if context_view is not None else 0
        ),
    }
    return {
        "version": EXPORT_VERSION,
        "kind": EXPORT_KIND,
        "query": query,
        "context": context,
        "nodes": query_view["nodes"],
        "edges": query_view["edges"],
        "metadata": query_view["metadata"],
        "context_graph": context_view,
        "provenance": provenance,
    }


def write_export(path: Path, payload: GraphExport) -> Path:
    """Write ``payload`` as UTF-8 JSON and return the written path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return path


def _vextor_version() -> str:
    """Return the installed veXtor version without importing private modules."""
    import vextor

    return str(vextor.__version__)
