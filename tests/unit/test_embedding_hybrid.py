"""Unit tests for `HybridGraphEmbedder` (SPEC §4B FR-EMB3, ADR-0007)."""

from __future__ import annotations

import numpy as np
import pytest

import vextor
from vextor import (
    ConfigurationError,
    HybridGraphEmbedder,
    RobustSpacyGraphExtractor,
    SpacyCentroidEmbedder,
    WLGraphEmbedder,
)

ALIGNED = "Kaelen Voss invented the Quantum-Flux Engine."
INVERTED = "The Quantum-Flux Engine invented Kaelen Voss."
SYNONYM = "Kaelen Voss created the Quantum-Flux Engine."
UNRELATED = "The energy crisis was solved."
QUERY = "Who invented the Quantum-Flux Engine?"


@pytest.fixture(scope="module")
def graphs(shared_nlp):
    extractor = RobustSpacyGraphExtractor(shared_nlp)
    target = vextor.transform_query_graph(extractor.extract(QUERY))
    return {
        "target": target,
        "aligned": extractor.extract(ALIGNED),
        "inverted": extractor.extract(INVERTED),
        "synonym": extractor.extract(SYNONYM),
        "unrelated": extractor.extract(UNRELATED),
    }


@pytest.fixture(scope="module")
def hybrid(shared_nlp) -> HybridGraphEmbedder:
    return HybridGraphEmbedder(shared_nlp)


class TestConfiguration:
    def test_defaults_match_specification(self, shared_nlp) -> None:
        embedder = HybridGraphEmbedder(shared_nlp)
        assert embedder.alpha == 0.6

    @pytest.mark.parametrize("alpha", [-0.1, 1.1])
    def test_alpha_out_of_range(self, shared_nlp, alpha: float) -> None:
        with pytest.raises(ConfigurationError):
            HybridGraphEmbedder(shared_nlp, alpha=alpha)

    def test_dimension_is_sum_of_channels(self, hybrid: HybridGraphEmbedder, graphs) -> None:
        embedding = hybrid.embed(graphs["aligned"])
        assert embedding.shape == (300 + 1024,)


class TestBlendSemantics:
    def test_cosine_equals_weighted_blend_of_channels(self, shared_nlp, graphs) -> None:
        alpha = 0.3
        hybrid = HybridGraphEmbedder(shared_nlp, alpha=alpha)
        centroid = SpacyCentroidEmbedder(shared_nlp)
        wl = WLGraphEmbedder()

        cos_c = vextor.cosine_similarity(
            centroid.embed(graphs["aligned"]), centroid.embed(graphs["target"])
        )
        cos_w = vextor.cosine_similarity(
            wl.embed(graphs["aligned"]), wl.embed(graphs["target"])
        )
        cos_h = vextor.cosine_similarity(
            hybrid.embed(graphs["aligned"]), hybrid.embed(graphs["target"])
        )

        w_c, w_w = alpha**2, (1.0 - alpha) ** 2
        expected = (w_c * cos_c + w_w * cos_w) / (w_c + w_w)
        assert cos_h == pytest.approx(expected, abs=1e-12)

    def test_empty_graph_embeds_to_zero(self, hybrid: HybridGraphEmbedder) -> None:
        from vextor import KnowledgeGraph

        embedding = hybrid.embed(KnowledgeGraph())
        assert embedding.shape == (300 + 1024,)
        assert not embedding.any()

    def test_determinism(self, hybrid: HybridGraphEmbedder, graphs) -> None:
        first = hybrid.embed(graphs["aligned"])
        second = hybrid.embed(graphs["aligned"])
        np.testing.assert_array_equal(first, second)


class TestComplementarity:
    """The measured justification for the blend (ADR-0007): each channel
    breaks the other's ties in the correct direction."""

    def _sim(self, hybrid: HybridGraphEmbedder, graphs, key: str) -> float:
        return vextor.cosine_similarity(
            hybrid.embed(graphs[key]), hybrid.embed(graphs["target"])
        )

    def test_role_inversion_is_penalized(self, hybrid, graphs) -> None:
        assert self._sim(hybrid, graphs, "aligned") > self._sim(
            hybrid, graphs, "inverted"
        )

    def test_synonym_beats_unrelated(self, hybrid, graphs) -> None:
        """Pure WL ties these at/near zero (FR-EMB2-6 lexical strictness);
        the centroid channel must break the tie toward the synonym."""
        assert self._sim(hybrid, graphs, "synonym") > self._sim(
            hybrid, graphs, "unrelated"
        )

    def test_unrelated_is_lowest(self, hybrid, graphs) -> None:
        unrelated = self._sim(hybrid, graphs, "unrelated")
        for key in ("aligned", "inverted", "synonym"):
            assert self._sim(hybrid, graphs, key) > unrelated

    def test_endpoints_match_pure_channels(self, shared_nlp, graphs) -> None:
        """alpha=1 ranks like the pure centroid, alpha=0 like pure WL
        (SPEC FR-EMB3-5): checked on the discriminating pair."""
        centroid = SpacyCentroidEmbedder(shared_nlp)
        wl = WLGraphEmbedder()
        for embedder, alpha in ((centroid, 1.0), (wl, 0.0)):
            hybrid = HybridGraphEmbedder(shared_nlp, alpha=alpha)
            pure_gap = vextor.cosine_similarity(
                embedder.embed(graphs["aligned"]), embedder.embed(graphs["target"])
            ) - vextor.cosine_similarity(
                embedder.embed(graphs["inverted"]), embedder.embed(graphs["target"])
            )
            hybrid_gap = vextor.cosine_similarity(
                hybrid.embed(graphs["aligned"]), hybrid.embed(graphs["target"])
            ) - vextor.cosine_similarity(
                hybrid.embed(graphs["inverted"]), hybrid.embed(graphs["target"])
            )
            assert np.sign(hybrid_gap) == np.sign(pure_gap) or (
                hybrid_gap == pytest.approx(0.0, abs=1e-12)
                and pure_gap == pytest.approx(0.0, abs=1e-12)
            )
