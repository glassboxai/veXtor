"""Unit tests for embedding and similarity primitives (SPEC §4)."""

from __future__ import annotations

import numpy as np

from vextor import KnowledgeGraph, SpacyCentroidEmbedder, cosine_similarity


def test_cosine_similarity_of_identical_vectors_is_one() -> None:
    v = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    assert cosine_similarity(v, v) == np.float64(1.0) or abs(cosine_similarity(v, v) - 1.0) < 1e-12


def test_cosine_similarity_orthogonal_vectors_is_zero() -> None:
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    assert cosine_similarity(a, b) == 0.0


def test_cosine_similarity_zero_norm_returns_zero() -> None:
    # SPEC FR-EMB-3: zero vectors yield 0.0, never NaN.
    zero = np.zeros(300)
    v = np.ones(300)
    assert cosine_similarity(zero, v) == 0.0
    assert cosine_similarity(v, zero) == 0.0
    assert cosine_similarity(zero, zero) == 0.0


def test_cosine_similarity_known_value() -> None:
    a = np.array([1.0, 1.0])
    b = np.array([1.0, 0.0])
    assert abs(cosine_similarity(a, b) - 1.0 / np.sqrt(2.0)) < 1e-12


def test_empty_graph_embeds_to_zero_vector(embedder: SpacyCentroidEmbedder) -> None:
    embedding = embedder.embed(KnowledgeGraph())
    assert embedding.shape == (300,)
    assert not embedding.any()


def test_centroid_embedder_exposes_its_pipeline(embedder: SpacyCentroidEmbedder) -> None:
    """NFR-API-5: the injected spaCy pipeline stays reachable for reuse."""
    assert embedder.nlp.vocab.vectors_length == 300


def test_hybrid_embedder_exposes_alpha_and_pipeline() -> None:
    """FR-EMB3-2/5: the blend weight and the centroid pipeline are public."""
    from vextor import HybridGraphEmbedder

    hybrid = HybridGraphEmbedder(alpha=0.25)
    assert hybrid.alpha == 0.25
    assert hybrid.nlp.vocab.vectors_length == 300
