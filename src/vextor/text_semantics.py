"""Soft text-level semantic signals for query-conditioned guidance."""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

import numpy as np
import numpy.typing as npt

from .embedding import cosine_similarity

if TYPE_CHECKING:
    from spacy.language import Language

logger = logging.getLogger("vextor")

TEXT_ALIGNMENT_VECTOR_WEIGHT = 0.40
"""Vector-affinity share of :func:`text_alignment`."""

TEXT_ALIGNMENT_LEXICAL_WEIGHT = 0.60
"""Content-token overlap share of :func:`text_alignment`."""

EVIDENCE_CONTAINMENT_WEIGHT = 0.70
"""Term-containment share of :func:`text_evidence_precision`."""

EVIDENCE_ALIGNMENT_WEIGHT = 0.30
"""Text-alignment residual share of :func:`text_evidence_precision`."""

RETRIEVAL_TERM_WEIGHT = 0.8
"""Discriminative-term share of :func:`query_evidence_relevance`."""

RETRIEVAL_VECTOR_WEIGHT = 0.2
"""Vector-affinity share of :func:`query_evidence_relevance`."""

RETRIEVAL_FOCUS_BOOST = 3.0
"""Multiplier for query terms that also appear in the verb focus."""

RETRIEVAL_WEIGHT_EPSILON = 1e-6
"""Floor keeping an all-zero term weight from dividing by zero."""

MIN_STEM_LENGTH = 5
"""Shortest token that receives inflectional normalization."""

MIN_PLURAL_STEM_LENGTH = 4
"""Shortest token that receives plural normalization."""

_CONTENT_TOKEN = re.compile(r"[a-z0-9][a-z0-9'-]*")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
        "for", "from", "in", "is", "it", "of", "on", "or", "that", "the", "to",
        "was", "what", "when", "where", "which", "who", "with",
    }
)


class TextSemanticEmbedder(Protocol):
    """Text embedding and evidence-unit boundary provider."""

    def embed(self, text: str) -> npt.NDArray[np.floating]:
        """Return a deterministic dense vector for ``text``."""
        ...

    def units(self, text: str) -> Sequence[str]:
        """Split context into nonempty soft evidence units."""
        ...


class SpacyTextSemanticEmbedder:
    """spaCy document vectors and sentence boundaries without KG assumptions."""

    def __init__(self, nlp: Language) -> None:
        """Wrap an already-loaded spaCy pipeline (dependency injection)."""
        self._nlp = nlp
        logger.debug(
            "text embedder: ready (vector_width=%d)", nlp.vocab.vectors_length
        )

    def embed(self, text: str) -> npt.NDArray[np.floating]:
        """Return the spaCy document vector of ``text`` as float64."""
        return np.asarray(self._nlp(text).vector, dtype=np.float64)

    def query_focus(self, text: str) -> str:
        """A soft retrieval emphasis on the requested action, without a parse rule."""
        return " ".join(token.text for token in self._nlp(text) if token.pos_ == "VERB")

    def units(self, text: str) -> tuple[str, ...]:
        """Split ``text`` into stripped sentence units, falling back to the whole text."""
        doc = self._nlp(text)
        try:
            units = tuple(sentence.text.strip() for sentence in doc.sents if sentence.text.strip())
        except ValueError:
            logger.debug("text embedder: no sentence boundaries, using whole text")
            units = ()
        if not units:
            logger.debug("text embedder: no sentence units, falling back to raw text")
        return units or ((text.strip(),) if text.strip() else ())


def text_alignment(
    left_text: str,
    left_embedding: npt.NDArray[np.floating],
    right_text: str,
    right_embedding: npt.NDArray[np.floating],
) -> float:
    """Blend vector affinity with non-rigid content-token overlap."""
    vector_score = max(0.0, cosine_similarity(left_embedding, right_embedding))
    # Document vectors can overrate topical co-occurrence (for example two
    # Apollo 13 facts). Content-term overlap anchors them to the question.
    lexical_score = _lexical_overlap(left_text, right_text)
    score = (
        TEXT_ALIGNMENT_VECTOR_WEIGHT * vector_score
        + TEXT_ALIGNMENT_LEXICAL_WEIGHT * lexical_score
    )
    logger.debug(
        "text_alignment: vector=%.4f lexical=%.4f -> %.4f",
        vector_score,
        lexical_score,
        score,
    )
    return score


def text_evidence_precision(
    candidate_text: str,
    candidate_embedding: npt.NDArray[np.floating],
    evidence_text: str,
    evidence_embedding: npt.NDArray[np.floating],
) -> float:
    """Score how locally covered a candidate remains by one evidence unit.

    Containment makes newly appended names, quantities, and claims reduce the
    score.  A text-alignment residual avoids turning a paraphrase into a hard
    lexical mismatch.  This is a ranking signal, never an entailment test.
    """
    candidate_terms = _content_terms(candidate_text)
    evidence_terms = _content_terms(evidence_text)
    if candidate_terms and evidence_terms:
        containment = len(candidate_terms & evidence_terms) / len(candidate_terms)
    else:
        containment = 0.0
    return EVIDENCE_CONTAINMENT_WEIGHT * containment + EVIDENCE_ALIGNMENT_WEIGHT * text_alignment(
        candidate_text, candidate_embedding, evidence_text, evidence_embedding
    )


def has_content_terms(text: str) -> bool:
    """Whether text contributes a non-function content term."""
    return bool(_content_terms(text))


def query_evidence_relevance(
    query: str, query_embedding: npt.NDArray[np.floating],
    units: Sequence[str], embeddings: Sequence[npt.NDArray[np.floating]], focus: str = "",
) -> tuple[float, ...]:
    """Context-local retrieval; shared subject terms carry less weight."""
    terms = [_content_terms(unit) for unit in units]
    query_terms = _content_terms(query)
    weights = {
        term: (
            math.log((len(units) + 1) / (1 + sum(term in unit for unit in terms))) ** 2
            + RETRIEVAL_WEIGHT_EPSILON
        )
        * (RETRIEVAL_FOCUS_BOOST if term in _content_terms(focus) else 1.0)
        for term in query_terms
    }
    denominator = sum(weights.values()) or 1.0
    return tuple(
        RETRIEVAL_TERM_WEIGHT * sum(weights[t] for t in query_terms & unit_terms) / denominator
        + RETRIEVAL_VECTOR_WEIGHT * max(0.0, cosine_similarity(query_embedding, embedding))
        for unit_terms, embedding in zip(terms, embeddings, strict=True)
    )


def answer_coverage(candidate: str, query: str, evidence: str) -> float:
    """Reward evidence details beyond the question, discounting repetition."""
    evidence_terms = _content_terms(evidence)
    target = evidence_terms - _content_terms(query) or evidence_terms
    candidate_terms = _content_terms(candidate)
    occurrences = sum(
        token not in _STOPWORDS and _normalize_content_token(token) not in _STOPWORDS
        for token in _CONTENT_TOKEN.findall(candidate.lower())
    )
    if not target or not occurrences:
        return 0.0
    recall = len(candidate_terms & target) / len(target)
    return recall * len(candidate_terms) / occurrences


def continuation_novelty(candidate: str, evidence: str) -> float:
    """Assess decoded word prefixes rather than isolated tokenizer pieces."""
    words = list(_CONTENT_TOKEN.finditer(candidate.lower()))
    if not words or words[-1].end() != len(candidate.rstrip()):
        return 0.0
    word = words[-1].group()
    normalized = _normalize_content_token(word)
    if word in _STOPWORDS or normalized in _STOPWORDS:
        return 0.0
    evidence_words = _CONTENT_TOKEN.findall(evidence.lower())
    covered = normalized in _content_terms(evidence) or any(
        term.startswith(word) for term in evidence_words
    )
    return 0.0 if covered else 1.0


def accumulated_novelty(candidate: str, evidence: str) -> float:
    """Whether any word so far is uncovered, not only the last one.

    Applies :func:`continuation_novelty` to every word prefix, so a penalty
    survives the punctuation and words that follow (ADR-0017, experimental).
    """
    lowered = candidate.lower()
    return max(
        (
            continuation_novelty(lowered[: match.end()], evidence)
            for match in _CONTENT_TOKEN.finditer(lowered)
        ),
        default=0.0,
    )


def _lexical_overlap(left: str, right: str) -> float:
    """Cosine-style overlap of the two texts' content-term sets."""
    left_terms = _content_terms(left)
    right_terms = _content_terms(right)
    if not left_terms or not right_terms:
        return 0.0
    return len(left_terms & right_terms) / math.sqrt(len(left_terms) * len(right_terms))


def _content_terms(text: str) -> frozenset[str]:
    """Normalized, stopword-free content terms of ``text``."""
    return frozenset(
        normalized
        for token in _CONTENT_TOKEN.findall(text.lower())
        if token not in _STOPWORDS
        if (normalized := _normalize_content_token(token)) not in _STOPWORDS
    )


def _normalize_content_token(token: str) -> str:
    """Apply only small inflectional normalization to a content token.

    This is deliberately not a dependency parse or an acceptance rule. It
    lets a query such as ``launch`` anchor a chunk that says ``launched``
    while leaving semantic paraphrase to the vector component.
    """
    if len(token) >= MIN_STEM_LENGTH and token.endswith("ied"):
        token = f"{token[:-3]}y"
    elif len(token) >= MIN_STEM_LENGTH and token.endswith("ed"):
        token = token[:-2]
    elif len(token) >= MIN_STEM_LENGTH and token.endswith("ing"):
        token = token[:-3]
    elif (
        len(token) >= MIN_PLURAL_STEM_LENGTH
        and token.endswith("s")
        and not token.endswith("ss")
    ):
        token = token[:-1]
    if len(token) >= MIN_STEM_LENGTH and token.endswith("e"):
        token = token[:-1]
    return token
