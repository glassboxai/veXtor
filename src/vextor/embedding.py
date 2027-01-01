"""Graph embedding and similarity (SPEC §4 FR-EMB, §4A FR-EMB2, §4B FR-EMB3).

Three embedders are provided:

- `SpacyCentroidEmbedder` (v1/v2): projects a knowledge graph into spaCy's
  word-vector space by averaging the vectors of all node labels followed by
  all edge labels — the "semantic North Star" comparison of the source
  paper (§3.2).
- `WLGraphEmbedder` (v3, ADR-0006): a Weisfeiler-Lehman subtree kernel
  over the typed, directed graph, projected into a fixed-dimensional
  vector by deterministic feature hashing. Structure-sensitive, lexical
  exact, stdlib+numpy only.
- `HybridGraphEmbedder` (v4 default, ADR-0007): concatenation of the
  unit-normed, weighted centroid and WL embeddings, whose cosine is
  exactly the convex blend of the two channel cosines.
"""

from __future__ import annotations

import hashlib
import logging
from typing import TYPE_CHECKING, Protocol

import numpy as np
import numpy.typing as npt

from .exceptions import ConfigurationError
from .extraction import DEFAULT_SPACY_MODEL, load_default_nlp
from .graph import NEGATION_PREFIX, KnowledgeGraph

if TYPE_CHECKING:
    from spacy.language import Language

logger = logging.getLogger("vextor")

DEFAULT_WL_DIMENSIONS = 1024
"""Width of the hashed WL feature vector (SPEC FR-EMB2-3)."""

DEFAULT_WL_ITERATIONS = 2
"""WL refinement rounds applied after the initial colors (SPEC FR-EMB2-1)."""

DEFAULT_HYBRID_ALPHA = 0.6
"""Default weight of the centroid channel in the hybrid blend (SPEC §4B)."""

ALPHA_MIN = 0.0
"""Lowest admissible blend weight (SPEC ERR-1)."""

ALPHA_MAX = 1.0
"""Highest admissible blend weight (SPEC ERR-1)."""

HASH_DIGEST_BYTES = 8
"""blake2b digest width used for deterministic feature hashing (FR-EMB2-3)."""


class GraphEmbedder(Protocol):
    """Projects a knowledge graph into a dense vector (SPEC FR-EMB)."""

    def embed(self, graph: KnowledgeGraph) -> npt.NDArray[np.floating]:
        """Return the graph embedding (zero vector for empty graphs)."""
        ...


class WLGraphEmbedder:
    """Weisfeiler-Lehman subtree kernel over the typed, directed graph
    (SPEC §4A, ADR-0006).

    Node colors start as the node labels; each iteration re-colors every
    node with a signature of its color and the sorted
    ``edge_label:neighbor_color`` pairs of its in- and out-neighborhood
    (FR-EMB2-1). The color multiset across iterations ``0..h`` is projected
    into a ``dimensions``-sized float64 count vector by feature hashing
    with blake2b (FR-EMB2-3). Pure, deterministic, stdlib+numpy only
    (FR-EMB2-5/7); an empty graph embeds to the zero vector (FR-EMB2-4).
    """

    def __init__(
        self, dimensions: int = DEFAULT_WL_DIMENSIONS, iterations: int = DEFAULT_WL_ITERATIONS
    ) -> None:
        """Configure the hashing width and the number of WL refinement rounds.

        Raises :class:`ConfigurationError` when ``dimensions < 1`` or
        ``iterations < 0`` (SPEC ERR-1).
        """
        if dimensions < 1:
            logger.error("WL embedder: invalid dimensions=%d", dimensions)
            raise ConfigurationError("dimensions must be >= 1")
        if iterations < 0:
            logger.error("WL embedder: invalid iterations=%d", iterations)
            raise ConfigurationError("iterations must be >= 0")
        self._dimensions = dimensions
        self._iterations = iterations
        logger.debug(
            "WL embedder: configured dimensions=%d iterations=%d",
            dimensions,
            iterations,
        )

    @property
    def dimensions(self) -> int:
        """Width of the hashed feature vector."""
        return self._dimensions

    @property
    def iterations(self) -> int:
        """Number of WL refinement rounds applied after the initial colors."""
        return self._iterations

    def _bucket(self, feature: str) -> int:
        """Deterministic feature-hash bucket for ``feature`` (FR-EMB2-3)."""
        digest = hashlib.blake2b(
            feature.encode("utf-8"), digest_size=HASH_DIGEST_BYTES
        ).digest()
        return int.from_bytes(digest, "big") % self._dimensions

    def embed(self, graph: KnowledgeGraph) -> npt.NDArray[np.floating]:
        """Embed ``graph`` as a hashed WL color-count vector (FR-EMB2-1/2/3)."""
        nodes = list(graph.nodes)
        logger.debug(
            "WL embedder: embedding %d nodes / %d edges (iterations=%d)",
            len(nodes),
            graph.number_of_edges,
            self._iterations,
        )
        colors = {node: node for node in nodes}
        in_edges: dict[str, list[tuple[str, str]]] = {node: [] for node in nodes}
        out_edges: dict[str, list[tuple[str, str]]] = {node: [] for node in nodes}
        for triplet in graph.triplets:
            out_edges[triplet.source].append((triplet.label, triplet.target))
            in_edges[triplet.target].append((triplet.label, triplet.source))

        features = [f"W:0:{colors[node]}" for node in nodes]
        for triplet in graph.triplets:
            features.append(f"R:OUT:{triplet.source}:{triplet.label}")
            features.append(f"R:IN:{triplet.target}:{triplet.label}")
        for iteration in range(1, self._iterations + 1):
            refined: dict[str, str] = {}
            for node in nodes:
                ins = sorted(
                    f"{label}:{colors[neighbor]}"
                    for label, neighbor in in_edges[node]
                )
                outs = sorted(
                    f"{label}:{colors[neighbor]}"
                    for label, neighbor in out_edges[node]
                )
                refined[node] = (
                    f"{colors[node]}|IN:{','.join(ins)}|OUT:{','.join(outs)}"
                )
            colors = refined
            features.extend(f"W:{iteration}:{colors[node]}" for node in nodes)

        vector = np.zeros(self._dimensions, dtype=np.float64)
        for feature in features:
            vector[self._bucket(feature)] += 1.0
        logger.debug(
            "WL embedder: hashed %d features into %d dimensions (nonzero=%d)",
            len(features),
            self._dimensions,
            int(np.count_nonzero(vector)),
        )
        return vector



class SpacyCentroidEmbedder:
    """Centroid of spaCy word vectors over graph labels (SPEC FR-EMB-1/2).

    Vectors are averaged in float32 exactly as the prototype does, so
    embeddings are bit-identical to the reference implementation
    (INV-EMB-1). A graph without embeddable labels embeds to the zero
    vector of the pipeline's vector width (FR-EMB-2). Negated relation
    labels (``not:<base>``, FR-EXT3) contribute the *negated* base vector
    (FR-EMB4-1); node labels always contribute positively.
    """

    def __init__(self, nlp: Language | None = None, model_name: str = DEFAULT_SPACY_MODEL) -> None:
        """Use ``nlp`` when injected, otherwise load ``model_name`` (NFR-API-5)."""
        self._nlp = nlp if nlp is not None else load_default_nlp(model_name)
        logger.debug(
            "centroid embedder: ready (injected_nlp=%s, model=%r, vector_width=%d)",
            nlp is not None,
            model_name,
            self._nlp.vocab.vectors_length,
        )

    @property
    def nlp(self) -> Language:
        """The spaCy pipeline used by this embedder."""
        return self._nlp

    def embed(self, graph: KnowledgeGraph) -> npt.NDArray[np.floating]:
        """Average the spaCy vectors of node and edge labels (FR-EMB-1/2)."""
        vectors: list[npt.NDArray[np.floating]] = []
        for label in graph.nodes:
            if label:
                vectors.append(np.asarray(self._nlp(label).vector))
        for triplet in graph.triplets:
            if triplet.label:
                if triplet.label.startswith(NEGATION_PREFIX):
                    vectors.append(
                        -np.asarray(self._nlp(triplet.label[len(NEGATION_PREFIX) :]).vector)
                    )
                else:
                    vectors.append(np.asarray(self._nlp(triplet.label).vector))
        if not vectors:
            logger.debug(
                "centroid embedder: no embeddable labels, returning zero vector"
            )
            return np.zeros(self._nlp.vocab.vectors_length)
        logger.debug("centroid embedder: averaged %d label vectors", len(vectors))
        centroid: npt.NDArray[np.floating] = np.mean(vectors, axis=0)
        return centroid


class HybridGraphEmbedder:
    """Weighted concatenation of the centroid and WL embeddings
    (SPEC §4B, ADR-0007).

    The centroid (lexical tolerance) and WL (structural discrimination)
    channels are unit-normalized before scaling, so the cosine of the
    concatenation is exactly the convex blend of the two channel cosines
    with weights ``alpha²`` / ``(1-alpha)²`` (FR-EMB3-2). An empty graph
    embeds to the zero vector (FR-EMB3-3).
    """

    def __init__(
        self,
        nlp: Language | None = None,
        alpha: float = DEFAULT_HYBRID_ALPHA,
        dimensions: int = DEFAULT_WL_DIMENSIONS,
        iterations: int = DEFAULT_WL_ITERATIONS,
        model_name: str = DEFAULT_SPACY_MODEL,
    ) -> None:
        """Build both channels; ``alpha`` weights the centroid channel.

        Raises :class:`ConfigurationError` when ``alpha`` is outside ``[0, 1]``
        (SPEC ERR-1).
        """
        if not ALPHA_MIN <= alpha <= ALPHA_MAX:
            logger.error("hybrid embedder: invalid alpha=%r", alpha)
            raise ConfigurationError(f"alpha must be in [0, 1], got {alpha}")
        self._centroid = SpacyCentroidEmbedder(nlp, model_name)
        self._wl = WLGraphEmbedder(dimensions=dimensions, iterations=iterations)
        self._alpha = alpha
        logger.debug(
            "hybrid embedder: configured alpha=%.3f dimensions=%d iterations=%d",
            alpha,
            dimensions,
            iterations,
        )

    @property
    def alpha(self) -> float:
        """Weight of the centroid channel (``1 - alpha`` weights WL)."""
        return self._alpha

    @property
    def nlp(self) -> Language:
        """The spaCy pipeline used by the centroid channel."""
        return self._centroid.nlp

    @staticmethod
    def _scaled_unit(vector: npt.NDArray[np.floating], weight: float) -> npt.NDArray[np.floating]:
        """Unit-normalize ``vector`` and scale it by ``weight`` (FR-EMB3-2)."""
        flat = np.asarray(vector, dtype=np.float64).ravel()
        norm = float(np.linalg.norm(flat))
        if norm == 0.0:
            return flat
        return flat * (weight / norm)

    def embed(self, graph: KnowledgeGraph) -> npt.NDArray[np.floating]:
        """Concatenate the scaled centroid and WL channels (FR-EMB3-1/2/3)."""
        centroid = self._scaled_unit(self._centroid.embed(graph), self._alpha)
        wl = self._scaled_unit(self._wl.embed(graph), 1.0 - self._alpha)
        logger.debug(
            "hybrid embedder: concatenated channels (centroid=%d, wl=%d)",
            centroid.size,
            wl.size,
        )
        return np.concatenate([centroid, wl])


def cosine_similarity(
    a: npt.NDArray[np.floating], b: npt.NDArray[np.floating]
) -> float:
    """Cosine similarity in float64 with a zero-norm guard (SPEC FR-EMB-3).

    Returns ``0.0`` when either vector has zero norm. Equivalent to the
    prototype's scikit-learn call within absolute tolerance 1e-6 (DISC-006).
    """
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    norm = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if norm == 0.0:
        logger.debug(
            "cosine_similarity: zero norm (|a|=%d, |b|=%d), returning 0.0",
            va.size,
            vb.size,
        )
        return 0.0
    similarity = float(np.dot(va, vb) / norm)
    logger.debug("cosine_similarity: %.6f", similarity)
    return similarity
