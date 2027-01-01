"""Integration tests for the NeXis JSON export (SPEC NFR-API-6)."""

from __future__ import annotations

import json
from pathlib import Path

import vextor
from vextor_nexis import (
    EXPORT_KIND,
    EXPORT_VERSION,
    PROVENANCE_KIND,
    build_export,
    context_graph,
    query_graph,
    write_export,
)

QUERY = "Who developed the theory of relativity?"
CONTEXT = "Albert Einstein developed the theory of relativity in 1915."


def test_query_graph_matches_the_public_decoder_pipeline() -> None:
    # SPEC FR-DEC-1: the exported graph is exactly the intent-transformed
    # query graph the decoder would build, computed from public components.
    extractor = vextor.RobustSpacyGraphExtractor()
    expected = vextor.transform_query_graph(extractor.extract(QUERY))
    assert query_graph(QUERY, extractor) == expected


def test_context_graph_matches_the_public_extraction() -> None:
    extractor = vextor.RobustSpacyGraphExtractor()
    assert context_graph(CONTEXT, extractor) == extractor.extract(CONTEXT)


def test_export_carries_query_graph_and_provenance() -> None:
    payload = build_export(QUERY)
    assert payload["version"] == EXPORT_VERSION
    assert payload["kind"] == EXPORT_KIND
    assert payload["query"] == QUERY
    assert payload["context"] is None
    assert payload["context_graph"] is None
    assert payload["provenance"]["kind"] == PROVENANCE_KIND
    assert payload["provenance"]["module_version"] == vextor.__version__
    assert payload["provenance"]["extractor"] == "RobustSpacyGraphExtractor"
    assert payload["provenance"]["node_count"] == len(payload["nodes"])
    assert payload["provenance"]["edge_count"] == len(payload["edges"])
    assert payload["provenance"]["context_node_count"] == 0
    assert payload["provenance"]["context_edge_count"] == 0


def test_export_includes_context_graph_when_context_is_given() -> None:
    payload = build_export(QUERY, CONTEXT)
    assert payload["context"] == CONTEXT
    assert payload["context_graph"] is not None
    assert payload["provenance"]["context_node_count"] == len(
        payload["context_graph"]["nodes"]
    )
    assert payload["provenance"]["context_edge_count"] == len(
        payload["context_graph"]["edges"]
    )


def test_empty_context_is_not_exported_as_a_graph() -> None:
    payload = build_export(QUERY, "")
    assert payload["context"] is None
    assert payload["context_graph"] is None


def test_export_is_deterministic() -> None:
    first = json.dumps(build_export(QUERY, CONTEXT), sort_keys=True)
    second = json.dumps(build_export(QUERY, CONTEXT), sort_keys=True)
    assert first == second


def test_write_export_roundtrips_utf8(tmp_path: Path) -> None:
    payload = build_export("¿Quién desarrolló la teoría?")
    destination = write_export(tmp_path / "nested" / "graph.json", payload)
    assert destination.exists()
    assert json.loads(destination.read_text(encoding="utf-8")) == payload
