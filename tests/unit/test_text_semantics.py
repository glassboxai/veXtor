"""Text-first semantic guidance stays anchored to content terms."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from vextor.text_semantics import text_alignment, text_evidence_precision


def test_content_terms_break_topical_vector_tie() -> None:
    vector = np.array([1.0, 0.0])
    query = "What did the explosion cause to fail?"
    related = "The explosion caused both oxygen tanks to fail."
    topical = "The Apollo 13 crew used the Lunar Module as a lifeboat."

    assert text_alignment(query, vector, related, vector) > text_alignment(
        query, vector, topical, vector
    )


def test_evidence_precision_falls_for_an_unsupported_factual_tail() -> None:
    vector = np.array([1.0, 0.0])
    evidence = "Apollo 13 launched on April 11, 1970."
    grounded = "Apollo 13 launched on April 11, 1970."
    embellished = (
        "Apollo 13 launched on April 11, 1970 from Space Launch Complex 39A in Florida."
    )

    assert text_evidence_precision(grounded, vector, evidence, vector) > text_evidence_precision(
        embellished, vector, evidence, vector
    )


def test_inflectional_anchor_prefers_launch_fact_over_other_apollo_date() -> None:
    vector = np.array([1.0, 0.0])
    query = "When did Apollo 13 launch?"
    launch_fact = "Apollo 13 launched on April 11, 1970."
    return_fact = "The Apollo 13 crew returned to Earth on April 17, 1970."

    assert text_alignment(query, vector, launch_fact, vector) > text_alignment(
        query, vector, return_fact, vector
    )


def test_units_split_sentences_and_fall_back_to_the_whole_text(shared_nlp) -> None:
    """Sentence units drive evidence selection; empty text yields no units."""
    from vextor.text_semantics import SpacyTextSemanticEmbedder

    embedder = SpacyTextSemanticEmbedder(shared_nlp)
    assert embedder.units("Apollo 13 launched. It returned later.") == (
        "Apollo 13 launched.",
        "It returned later.",
    )
    assert embedder.units("   ") == ()


def test_units_fall_back_when_the_pipeline_has_no_sentence_boundaries() -> None:
    """A pipeline without a parser/sentencizer degrades to the whole text."""
    from vextor.text_semantics import SpacyTextSemanticEmbedder

    class _NoSents:
        @property
        def sents(self):
            raise ValueError("[E030] sentence boundaries unset")

    class _FakeNlp:
        vocab = SimpleNamespace(vectors_length=300)

        def __call__(self, _text: str) -> _NoSents:
            return _NoSents()

    embedder = SpacyTextSemanticEmbedder(_FakeNlp())
    assert embedder.units("Apollo 13 launched.") == ("Apollo 13 launched.",)


def test_has_content_terms_ignores_function_words() -> None:
    """Only non-function content terms count as evidence-bearing text."""
    from vextor.text_semantics import has_content_terms

    assert has_content_terms("Apollo 13 launched in 1970") is True
    assert has_content_terms("the of and to") is False
    assert has_content_terms("") is False


def test_stemming_strips_ing_suffix() -> None:
    """Inflection folding maps ``launching`` onto ``launch``."""
    from vextor.text_semantics import _normalize_content_token

    assert _normalize_content_token("launching") == "launch"
    assert _normalize_content_token("launched") == "launch"
    assert _normalize_content_token("studied") == "study"
