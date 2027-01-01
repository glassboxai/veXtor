"""Unit tests for the robust extractor (SPEC FR-EXT2, ADR-0005).

Expected triplets come from the hand-labeled corpus
(`tests/characterization/extraction_corpus.py`) — they encode the SPEC
patterns, not the implementation's current output.
"""

from __future__ import annotations

import pytest
from extraction_corpus import CORPUS

from vextor import (
    KnowledgeGraph,
    RobustSpacyGraphExtractor,
    SpacyGraphExtractor,
)


@pytest.fixture(scope="module")
def robust(shared_nlp) -> RobustSpacyGraphExtractor:
    return RobustSpacyGraphExtractor(shared_nlp)


def _triplets(extractor, text: str) -> list[tuple[str, str, str]]:
    return [
        (t.source, t.label, t.target) for t in extractor.extract(text).triplets
    ]


@pytest.mark.parametrize(
    ("entry_id", "text", "expected"), CORPUS, ids=[e[0] for e in CORPUS]
)
def test_robust_extractor_matches_hand_labeled_corpus(
    entry_id: str,
    text: str,
    expected: list[tuple[str, str, str]],
    robust: RobustSpacyGraphExtractor,
) -> None:
    assert _triplets(robust, text) == expected


class TestCompoundLabels:
    def test_compound_object(self, robust: RobustSpacyGraphExtractor) -> None:
        triplets = _triplets(robust, "The engineer invented the Quantum-Flux Engine.")
        assert triplets == [("engineer", "invent", "Quantum-Flux Engine")]

    def test_compound_subject(self, robust: RobustSpacyGraphExtractor) -> None:
        triplets = _triplets(robust, "Kaelen Voss invented the engine.")
        assert triplets == [("Kaelen Voss", "invent", "engine")]

    def test_expand_compounds_disabled_falls_back_to_lemmas(
        self, shared_nlp
    ) -> None:
        extractor = RobustSpacyGraphExtractor(shared_nlp, expand_compounds=False)
        triplets = _triplets(extractor, "The engineer invented the Quantum-Flux Engine.")
        assert triplets == [("engineer", "invent", "Engine")]


class TestPatternCoverage:
    def test_r3_copula_attribute(self, robust: RobustSpacyGraphExtractor) -> None:
        assert _triplets(robust, "Einstein was a physicist.") == [
            ("Einstein", "be", "physicist")
        ]

    def test_r3_adjectival_complement(self, robust: RobustSpacyGraphExtractor) -> None:
        assert _triplets(robust, "The engine is fast.") == [("engine", "be", "fast")]

    def test_r4_clausal_complement_raising(
        self, robust: RobustSpacyGraphExtractor
    ) -> None:
        assert _triplets(robust, "Kaelen Voss allowed ships to travel without fuel.") == [
            ("Kaelen Voss", "allow", "ship")
        ]

    def test_r5_do_support_repair_object_form(
        self, robust: RobustSpacyGraphExtractor
    ) -> None:
        assert _triplets(robust, "What did the engineer invent?") == [
            ("engineer", "invent", "what")
        ]

    def test_r5_do_support_repair_subject_form(
        self, robust: RobustSpacyGraphExtractor
    ) -> None:
        assert _triplets(robust, "Whom did the engineer thank?") == [
            ("engineer", "thank", "whom")
        ]

    def test_no_information_is_invented(self, robust: RobustSpacyGraphExtractor) -> None:
        # Intransitives and agent-less passives stay empty (FR-EXT2-5).
        assert robust.extract("The ship is traveling.").number_of_edges == 0
        assert robust.extract("The crisis was solved.").number_of_edges == 0

    def test_graph_semantics_match_legacy_container(
        self, robust: RobustSpacyGraphExtractor
    ) -> None:
        graph = robust.extract("The cat eats the fish. The cat eats the fish.")
        assert isinstance(graph, KnowledgeGraph)
        assert len(graph.triplets) == 1  # dedup per FR-EXT-4


def test_legacy_extractor_is_unchanged(legacy: SpacyGraphExtractor) -> None:
    """The v1 extractor keeps its documented quirks (DISC-001/012)."""
    assert legacy.extract("Einstein was a physicist.").number_of_edges == 0
    assert legacy.extract("Whom did the engineer thank?").number_of_edges == 0
    triplets = [
        (t.source, t.label, t.target)
        for t in legacy.extract("The theory was developed by Einstein.").triplets
    ]
    assert triplets == [("Einstein", "develop", "theory")]


def test_negation_through_auxiliary_is_marked(robust: RobustSpacyGraphExtractor) -> None:
    """FR-EXT3-1/2: a negated auxiliary marks the relation as ``not:``."""
    triplets = _triplets(robust, "The engineer did not invent the engine.")
    assert triplets == [("engineer", "not:invent", "engine")]


def test_negation_through_passive_auxiliary_is_marked(
    robust: RobustSpacyGraphExtractor,
) -> None:
    """FR-EXT3-1/2: a negated passive auxiliary also marks the relation."""
    triplets = _triplets(robust, "The engine was not invented by the engineer.")
    assert triplets == [("engineer", "not:invent", "engine")]


def test_negation_on_an_auxiliary_child_is_detected(
    robust: RobustSpacyGraphExtractor,
) -> None:
    """FR-EXT3-1: a ``neg`` grandchild of an auxiliary marks the relation.

    The pinned model attaches ``neg`` directly to the verb, so this defensive
    branch is exercised with a synthetic dependency tree.
    """

    class _Token:
        def __init__(self, dep: str, children: tuple[_Token, ...] = ()) -> None:
            self.dep_ = dep
            self.children = children
            self.lemma_ = "invent"
            self.text = "not"

    neg = _Token("neg")
    aux = _Token("aux", (neg,))
    head = _Token("ROOT", (aux,))
    assert robust._negated(head) is True

    plain_aux = _Token("aux", (_Token("dobj"),))
    assert robust._negated(_Token("ROOT", (plain_aux,))) is False


def test_legacy_attribute_link_through_a_relative_clause(
    legacy: SpacyGraphExtractor,
) -> None:
    """FR-EXT-3: an ``attr`` whose head's head is a subject yields a triplet."""
    triplets = [
        (t.source, t.label, t.target)
        for t in legacy.extract("The engineer who is a genius works here.").triplets
    ]
    assert ("who", "be", "genius") in triplets


def test_load_default_nlp_reports_a_missing_model(monkeypatch) -> None:
    """A missing spaCy pipeline raises a descriptive OSError, not a bare failure."""
    import spacy

    from vextor.extraction import load_default_nlp

    def _missing(_name: str):
        raise OSError("model not found")

    monkeypatch.setattr(spacy, "load", _missing)
    with pytest.raises(OSError, match="python -m spacy download"):
        load_default_nlp("en_core_web_md")
