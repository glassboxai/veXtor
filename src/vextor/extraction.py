"""Dependency-parsing knowledge-graph extraction (SPEC §3 FR-EXT, §3A FR-EXT2,
§3B FR-EXT3).

Two extractors share the `GraphExtractor` protocol:

- `SpacyGraphExtractor` — the legacy v1 extractor, a behaviorally exact
  port of the prototype's *enhanced* extractor (notebook cell 4), including
  the attribute-pattern quirk (QUIRK-001 / DISC-001). Unchanged forever.
- `RobustSpacyGraphExtractor` — the v2 default (ADR-0005): adds copula
  attributes (R3), clausal-complement raising (R4), do-support question
  repair (R5), compound-expanded node labels (R6) and negation polarity
  marking (R7, v4.1, ADR-0008).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Protocol

from .graph import NEGATION_PREFIX, KnowledgeGraph

if TYPE_CHECKING:
    from spacy.language import Language
    from spacy.tokens import Token

logger = logging.getLogger("vextor")

DEFAULT_SPACY_MODEL = "en_core_web_md"


class GraphExtractor(Protocol):
    """Maps raw text to a knowledge graph (SPEC FR-EXT)."""

    def extract(self, text: str) -> KnowledgeGraph:
        """Extract the knowledge graph of ``text`` (never ``None``)."""
        ...


class SpacyGraphExtractor:
    """spaCy-based extractor implementing SPEC FR-EXT-1 … FR-EXT-6.

    The spaCy pipeline is dependency-injectable for testing and to share one
    loaded model across components (SPEC NFR-API-5). Without an injected
    pipeline, :data:`DEFAULT_SPACY_MODEL` is loaded.
    """

    def __init__(self, nlp: Language | None = None, model_name: str = DEFAULT_SPACY_MODEL) -> None:
        """Use ``nlp`` when injected, otherwise load ``model_name`` (NFR-API-5)."""
        self._nlp = nlp if nlp is not None else load_default_nlp(model_name)
        logger.debug(
            "legacy extractor: ready (injected_nlp=%s, model=%r)",
            nlp is not None,
            model_name,
        )

    @property
    def nlp(self) -> Language:
        """The spaCy pipeline used by this extractor."""
        return self._nlp

    def extract(self, text: str) -> KnowledgeGraph:
        """Extract SVO, passive-voice and attribute triplets from ``text``.

        See SPEC FR-EXT-1/2/3 for the exact patterns. Tokens are reduced to
        their lemmas (FR-EXT-7); patterns are evaluated per token in document
        order (FR-EXT-4).
        """
        logger.debug("legacy extractor: extracting from %d characters", len(text))
        doc = self._nlp(text)
        graph = KnowledgeGraph()

        for token in doc:
            # FR-EXT-1: active voice (subject-verb-object).
            if "subj" in token.dep_ and token.head.pos_ == "VERB":
                subj = token.lemma_
                verb = token.head.lemma_
                for child in token.head.children:
                    if "obj" in child.dep_:
                        graph.add_edge(subj, child.lemma_, verb)

            # FR-EXT-2: passive voice (object-verb-agent via "by").
            if token.dep_ == "nsubjpass" and token.head.pos_ == "VERB":
                obj = token.lemma_
                verb = token.head.lemma_
                for child in token.head.children:
                    if child.dep_ == "agent":
                        for agent_child in child.children:
                            if agent_child.dep_ == "pobj":
                                graph.add_edge(agent_child.lemma_, obj, verb)

            # FR-EXT-3 / QUIRK-001: attribute linking. The head's-head
            # condition is false for root copulas, so simple
            # "X is a Y" sentences yield no triplet (DISC-001).
            if token.dep_ == "attr" and "subj" in token.head.head.dep_:
                verb = token.head.lemma_
                attr = token.lemma_
                for potential_subj in token.head.children:
                    if "subj" in potential_subj.dep_:
                        graph.add_edge(potential_subj.lemma_, attr, verb)

        logger.debug(
            "legacy extractor: %d triplets from %d tokens",
            graph.number_of_edges,
            len(doc),
        )
        return graph


class RobustSpacyGraphExtractor:
    """spaCy-based extractor implementing SPEC FR-EXT2/FR-EXT3 (v2+, ADR-0005).

    Superset of the legacy extractor: R1/R2 (SVO, passive agent) with
    compound-expanded labels (R6), plus copula attributes (R3),
    clausal-complement raising (R4), do-support question repair (R5) and
    negation polarity marking (R7: negated relations are labeled
    ``not:<lemma>``, ADR-0008).
    """

    def __init__(
        self,
        nlp: Language | None = None,
        model_name: str = DEFAULT_SPACY_MODEL,
        *,
        expand_compounds: bool = True,
    ) -> None:
        """Use ``nlp`` when injected, otherwise load ``model_name`` (NFR-API-5).

        ``expand_compounds`` toggles the R6 compound-expanded node labels.
        """
        self._nlp = nlp if nlp is not None else load_default_nlp(model_name)
        self._expand_compounds = expand_compounds
        logger.debug(
            "robust extractor: ready (injected_nlp=%s, model=%r, expand_compounds=%s)",
            nlp is not None,
            model_name,
            expand_compounds,
        )

    @property
    def nlp(self) -> Language:
        """The spaCy pipeline used by this extractor."""
        return self._nlp

    def _label(self, token: Token) -> str:
        """Compound-expanded node label (FR-EXT2-4).

        Expands the token with its recursive ``compound`` descendants and
        joining hyphens, in document order, lemmatized:
        ``Engine`` → ``Quantum-Flux Engine``, ``Voss`` → ``Kaelen Voss``.
        """
        if not self._expand_compounds:
            return token.lemma_

        kept: set[int] = {token.i}
        frontier = [token]
        while frontier:
            head = frontier.pop()
            for child in head.children:
                if child.dep_ == "compound" and child.i not in kept:
                    kept.add(child.i)
                    frontier.append(child)
                elif child.dep_ == "punct" and child.text == "-" and child.i not in kept:
                    kept.add(child.i)

        doc = token.doc
        parts = sorted(kept)
        label = ""
        for i in parts:
            piece = doc[i].text if doc[i].dep_ == "punct" else doc[i].lemma_
            if piece == "-":
                label = label.rstrip(" ") + "-"
            elif label.endswith("-"):
                label += piece
            else:
                label = f"{label} {piece}".strip()
        if len(parts) > 1:
            logger.debug(
                "robust extractor: compound label %r -> %r",
                token.lemma_,
                label or token.lemma_,
            )
        return label or token.lemma_

    @staticmethod
    def _negated(head: Token) -> bool:
        """Whether the relation headed by ``head`` is explicitly negated
        (SPEC FR-EXT3-1): a ``neg`` dependent on the head itself or on one
        of its auxiliaries — covers "did not approve", "is not a
        physicist", "was not approved by …" and "n't" contractions."""
        for child in head.children:
            if child.dep_ == "neg":
                logger.debug("robust extractor: relation %r negated by %r", head.lemma_, child.text)
                return True
            if child.dep_ in ("aux", "auxpass") and any(
                grandchild.dep_ == "neg" for grandchild in child.children
            ):
                logger.debug(
                    "robust extractor: relation %r negated via auxiliary %r",
                    head.lemma_,
                    child.text,
                )
                return True
        return False

    def _relation_label(self, head: Token) -> str:
        """Relation label with polarity marking (SPEC FR-EXT3-2)."""
        lemma = head.lemma_
        return f"{NEGATION_PREFIX}{lemma}" if self._negated(head) else lemma

    def extract(self, text: str) -> KnowledgeGraph:
        """Extract triplets per SPEC FR-EXT2 (patterns R1-R6)."""
        logger.debug("robust extractor: extracting from %d characters", len(text))
        doc = self._nlp(text)
        graph = KnowledgeGraph()

        for token in doc:
            # R1: active voice (subject-verb-object), FR-EXT-1 semantics.
            if "subj" in token.dep_ and token.head.pos_ == "VERB":
                subj = self._label(token)
                verb = self._relation_label(token.head)
                for child in token.head.children:
                    if "obj" in child.dep_:
                        graph.add_edge(subj, self._label(child), verb)

            # R2: passive voice (object-verb-agent via "by"), FR-EXT-2.
            if token.dep_ == "nsubjpass" and token.head.pos_ == "VERB":
                obj = self._label(token)
                verb = self._relation_label(token.head)
                for child in token.head.children:
                    if child.dep_ == "agent":
                        for agent_child in child.children:
                            if agent_child.dep_ == "pobj":
                                graph.add_edge(self._label(agent_child), obj, verb)

            # R3 (FR-EXT2-1): copula attributes — "Einstein was a physicist",
            # "Who was Kaelen Voss?".
            if token.dep_ in ("attr", "acomp") and token.head.pos_ in ("AUX", "VERB"):
                verb = self._relation_label(token.head)
                attr = self._label(token)
                for potential_subj in token.head.children:
                    if "subj" in potential_subj.dep_:
                        graph.add_edge(self._label(potential_subj), attr, verb)

            # R4 (FR-EXT2-2): clausal-complement raising —
            # "Voss allowed ships to travel" -> (Voss)-[allow]->(ship).
            if (
                "subj" in token.dep_
                and token.head.pos_ == "VERB"
                and token.head.dep_ in ("xcomp", "ccomp")
                and token.head.head.pos_ == "VERB"
            ):
                matrix = token.head.head
                obj = self._label(token)
                for matrix_subj in matrix.children:
                    if "subj" in matrix_subj.dep_:
                        graph.add_edge(
                            self._label(matrix_subj), obj, self._relation_label(matrix)
                        )

            # R5 (FR-EXT2-3): do-support repair for wh-questions whose ROOT
            # spaCy mistags as NOUN ("Whom did the engineer thank?").
            if token.dep_ == "ROOT" and token.pos_ == "NOUN":
                do_auxes = [
                    c for c in token.children if c.dep_ == "aux" and c.lemma_ == "do"
                ]
                if do_auxes:
                    subjects = [c for c in token.children if c.dep_ == "compound"]
                    objects = [c for c in token.children if "obj" in c.dep_]
                    for aux in do_auxes:
                        objects.extend(
                            c for c in aux.children if "subj" in c.dep_
                        )
                    for subj_tok in subjects:
                        for obj_tok in objects:
                            graph.add_edge(
                                self._label(subj_tok), self._label(obj_tok),
                                self._relation_label(token),
                            )

        logger.debug(
            "robust extractor: %d triplets from %d tokens",
            graph.number_of_edges,
            len(doc),
        )
        return graph


def load_default_nlp(model_name: str = DEFAULT_SPACY_MODEL) -> Language:
    """Load the default spaCy pipeline with a clear error if it is missing."""
    import spacy

    logger.debug("spaCy: loading pipeline %r", model_name)
    try:
        nlp = spacy.load(model_name)
    except OSError as exc:
        logger.error("spaCy: model %r is not installed", model_name)
        raise OSError(
            f"spaCy model {model_name!r} is not installed. "
            f"Install it with: python -m spacy download {model_name}"
        ) from exc
    logger.debug(
        "spaCy: pipeline %r loaded (vector_width=%d)", model_name, nlp.vocab.vectors_length
    )
    return nlp
