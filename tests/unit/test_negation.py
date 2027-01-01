"""Unit tests for negation polarity (SPEC §3B FR-EXT3, §4C FR-EMB4; ADR-0008)."""

from __future__ import annotations

import pytest

import vextor
from vextor import (
    HybridGraphEmbedder,
    RobustSpacyGraphExtractor,
    SpacyCentroidEmbedder,
    WLGraphEmbedder,
)

AFFIRMATIVE = "The committee approved the budget."
NEGATED = "The committee did not approve the budget."
NEGATED_QUERY = "What did the committee not approve?"


@pytest.fixture(scope="module")
def extractor(shared_nlp) -> RobustSpacyGraphExtractor:
    return RobustSpacyGraphExtractor(shared_nlp)


class TestExtraction:
    """Extraction-level contracts (FR-EXT3). The same cases live in the
    hand-labeled corpus (`extraction_corpus.py`); these pin the mechanism."""

    def test_affirmative_unchanged(self, extractor) -> None:
        graph = extractor.extract(AFFIRMATIVE)
        assert [t.label for t in graph.triplets] == ["approve"]

    def test_negated_svo_is_marked(self, extractor) -> None:
        graph = extractor.extract(NEGATED)
        assert [t.label for t in graph.triplets] == ["not:approve"]

    def test_negated_copula_is_marked(self, extractor) -> None:
        graph = extractor.extract("Einstein was not a physicist.")
        assert [t.label for t in graph.triplets] == ["not:be"]

    def test_negated_passive_is_marked(self, extractor) -> None:
        graph = extractor.extract("The budget was not approved by the committee.")
        triplets = [(t.source, t.label, t.target) for t in graph.triplets]
        assert triplets == [("committee", "not:approve", "budget")]

    def test_emphatic_do_support_stays_affirmative(self, extractor) -> None:
        graph = extractor.extract("The committee did approve the budget.")
        assert [t.label for t in graph.triplets] == ["approve"]

    def test_negated_intransitive_stays_empty(self, extractor) -> None:
        assert not extractor.extract("Penguins cannot fly.").triplets


class TestEmbeddingSemantics:
    """FR-EMB4: per-channel meaning of the `not:` labels."""

    def _sims(self, embedder, extractor):
        target = embedder.embed(
            vextor.transform_query_graph(extractor.extract(NEGATED_QUERY))
        )
        aff = vextor.cosine_similarity(embedder.embed(extractor.extract(AFFIRMATIVE)), target)
        neg = vextor.cosine_similarity(embedder.embed(extractor.extract(NEGATED)), target)
        return aff, neg

    def test_centroid_prefers_negated_answer(self, shared_nlp, extractor) -> None:
        aff, neg = self._sims(SpacyCentroidEmbedder(shared_nlp), extractor)
        assert neg > aff

    def test_wl_prefers_negated_answer(self, extractor) -> None:
        aff, neg = self._sims(WLGraphEmbedder(), extractor)
        assert neg > aff

    def test_hybrid_prefers_negated_answer(self, shared_nlp, extractor) -> None:
        aff, neg = self._sims(HybridGraphEmbedder(shared_nlp), extractor)
        assert neg > aff

    def test_centroid_operator_property(self, shared_nlp, extractor) -> None:
        """The accepted operator's defining property (ADR-0008): opposite
        polarity anti-correlates the relation contribution, so a negated
        target scores the affirmative answer strictly below the negated
        one; both polarities of the same sentence pair correlate
        positively with themselves."""
        centroid = SpacyCentroidEmbedder(shared_nlp)
        aff_graph = extractor.extract(AFFIRMATIVE)
        neg_graph = extractor.extract(NEGATED)
        assert vextor.cosine_similarity(
            centroid.embed(aff_graph), centroid.embed(aff_graph)
        ) == pytest.approx(1.0)
        assert vextor.cosine_similarity(
            centroid.embed(neg_graph), centroid.embed(neg_graph)
        ) == pytest.approx(1.0)
        cross = vextor.cosine_similarity(
            centroid.embed(aff_graph), centroid.embed(neg_graph)
        )
        assert cross < 1.0
