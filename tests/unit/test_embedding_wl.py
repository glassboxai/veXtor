"""Unit tests for the WL structural embedder (SPEC §4A, ADR-0006)."""

from __future__ import annotations

import numpy as np
import pytest

from vextor import (
    ConfigurationError,
    KnowledgeGraph,
    WLGraphEmbedder,
    cosine_similarity,
)


def _graph(*triplets: tuple[str, str, str]) -> KnowledgeGraph:
    graph = KnowledgeGraph()
    for source, label, target in triplets:
        graph.add_edge(source, target, label)
    return graph


class TestConfiguration:
    def test_invalid_dimensions(self) -> None:
        with pytest.raises(ConfigurationError):
            WLGraphEmbedder(dimensions=0)

    def test_invalid_iterations(self) -> None:
        with pytest.raises(ConfigurationError):
            WLGraphEmbedder(iterations=-1)

    def test_defaults_match_specification(self) -> None:
        embedder = WLGraphEmbedder()
        assert (embedder.dimensions, embedder.iterations) == (1024, 2)


class TestEmbeddingSemantics:
    def test_empty_graph_embeds_to_zero_vector(self) -> None:
        # FR-EMB2-4.
        vector = WLGraphEmbedder().embed(KnowledgeGraph())
        assert vector.shape == (1024,)
        assert vector.dtype == np.float64
        assert float(np.linalg.norm(vector)) == 0.0

    def test_determinism_across_calls(self) -> None:
        # INV-EMB2-1: identical graphs → byte-identical vectors.
        embedder = WLGraphEmbedder()
        graph = _graph(("cat", "eat", "fish"), ("dog", "chase", "cat"))
        assert np.array_equal(embedder.embed(graph), embedder.embed(graph))

    def test_identical_graphs_score_one(self) -> None:
        embedder = WLGraphEmbedder()
        a = embedder.embed(_graph(("cat", "eat", "fish")))
        b = embedder.embed(_graph(("cat", "eat", "fish")))
        assert cosine_similarity(a, b) == pytest.approx(1.0)

    def test_empty_vs_nonempty_scores_zero(self) -> None:
        embedder = WLGraphEmbedder()
        empty = embedder.embed(KnowledgeGraph())
        full = embedder.embed(_graph(("cat", "eat", "fish")))
        assert cosine_similarity(empty, full) == 0.0
        assert cosine_similarity(empty, empty) == 0.0

    def test_role_inversion_is_penalized(self) -> None:
        """FR-EMB2-2 channel R: (A)-[r]->(B) vs (B)-[r]->(A) must score
        strictly below the exact match, even though the vocabulary is
        identical (the centroid embedder cannot see this difference)."""
        embedder = WLGraphEmbedder()
        target = embedder.embed(_graph(("person", "invent", "engine")))
        correct = embedder.embed(_graph(("Kaelen Voss", "invent", "engine")))
        inverted = embedder.embed(_graph(("engine", "invent", "Kaelen Voss")))
        s_correct = cosine_similarity(correct, target)
        s_inverted = cosine_similarity(inverted, target)
        assert s_correct > s_inverted > 0.0

    def test_zero_iterations_ignores_multi_hop_wiring(self) -> None:
        """At h=0 only label and edge-endpoint-role features remain, so a
        2-hop chain (A→B→C) and its rewired twin (A→C, B→B — same node
        labels, same per-node role multiset) tie. WL iterations add the
        multi-hop discrimination (FR-EMB2-1)."""
        chain = _graph(("A", "r", "B"), ("B", "r", "C"))
        loop = _graph(("A", "r", "C"), ("B", "r", "B"))
        flat = WLGraphEmbedder(iterations=0)
        assert cosine_similarity(
            flat.embed(chain), flat.embed(loop)
        ) == pytest.approx(1.0)
        deep = WLGraphEmbedder(iterations=2)
        assert cosine_similarity(deep.embed(chain), deep.embed(loop)) < 0.6

    def test_unrelated_graphs_score_near_zero(self) -> None:
        """Unrelated graphs share no features, so the ideal score is 0 —
        but feature hashing (FR-EMB2-3) makes rare bucket collisions
        possible, so the guarantee is a low bound, not exact zero. Exact
        values are pinned by the v3 golden baseline."""
        embedder = WLGraphEmbedder()
        a = embedder.embed(_graph(("cat", "eat", "fish")))
        b = embedder.embed(_graph(("dog", "bury", "bone")))
        assert cosine_similarity(a, b) < 0.2

    def test_dimension_is_respected(self) -> None:
        embedder = WLGraphEmbedder(dimensions=64)
        assert embedder.embed(_graph(("cat", "eat", "fish"))).shape == (64,)

    def test_shared_edge_structure_raises_similarity(self) -> None:
        """Graphs sharing a full edge score above graphs sharing only
        vocabulary."""
        embedder = WLGraphEmbedder()
        target = embedder.embed(_graph(("cat", "eat", "fish")))
        shares_edge = embedder.embed(_graph(("cat", "eat", "fish"), ("dog", "chase", "cat")))
        shares_words = embedder.embed(_graph(("fish", "eat", "cat")))
        assert cosine_similarity(shares_edge, target) > cosine_similarity(
            shares_words, target
        )

    def test_multi_edge_counted(self) -> None:
        """Duplicate triplets are deduplicated by KnowledgeGraph (FR-EXT-4),
        so repeated relations do not inflate the vector."""
        embedder = WLGraphEmbedder()
        single = embedder.embed(_graph(("cat", "eat", "fish")))
        graph = _graph(("cat", "eat", "fish"))
        graph.add_edge("cat", "fish", "eat")
        assert np.array_equal(single, embedder.embed(graph))
