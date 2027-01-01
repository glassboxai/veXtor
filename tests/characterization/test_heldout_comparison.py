"""Held-out (anti-overfitting) extractor evaluation on natural text.

Unlike `test_extractor_comparison.py` (conformance corpus derived from the
SPEC patterns), this measures generalization on `heldout_corpus.py`:
sentences written without reference to the R1-R6 patterns and labeled by a
human before the extractor was ever run on them.

What is asserted (and what is not):

- INVARIANT (design claim of ADR-0005): the robust extractor is never worse
  than the legacy one — overall F1 strictly greater, and never fewer correct
  triplets on any single entry.
- NOT asserted: any absolute precision/recall target. The held-out numbers
  are measurements of reality, reported in CHANGELOG/discrepancies, not
  contracts. Pinning them would convert a measurement into a fitted test.

Measured at labeling freeze (2026-09-29, spaCy 3.8 / en_core_web_md 3.8.0):
v1 P=0.667 R=0.480 F1=0.558 — v2 P=0.864 R=0.760 F1=0.809.
Known v2 misses: d03 (spaCy POS mistag ROOT "orbits" as NOUN), c04/x01
(coordination out of scope), x02 (garbage upstream parse), n01 (polarity
not representable, DISC-016), d01 (amod not expanded; "species" lemmatizes
to "specie").
"""

from __future__ import annotations

import pytest
from heldout_corpus import HELDOUT

from vextor import RobustSpacyGraphExtractor, SpacyGraphExtractor


@pytest.fixture(scope="module")
def robust(shared_nlp) -> RobustSpacyGraphExtractor:
    return RobustSpacyGraphExtractor(shared_nlp)


def _triplets(extractor, text: str) -> set[tuple[str, str, str]]:
    return {(t.source, t.label, t.target) for t in extractor.extract(text).triplets}


def _per_entry(extractor) -> dict[str, tuple[int, int, int]]:
    """entry_id -> (true positives, predicted, expected)."""
    out: dict[str, tuple[int, int, int]] = {}
    for entry_id, text, expected in HELDOUT:
        got = _triplets(extractor, text)
        want = set(expected)
        out[entry_id] = (len(got & want), len(got), len(want))
    return out


def _f1(per_entry: dict[str, tuple[int, int, int]]) -> float:
    tp = sum(v[0] for v in per_entry.values())
    predicted = sum(v[1] for v in per_entry.values())
    expected = sum(v[2] for v in per_entry.values())
    precision = tp / predicted if predicted else 1.0
    recall = tp / expected if expected else 1.0
    return (
        2 * precision * recall / (precision + recall) if precision + recall else 0.0
    )


def test_heldout_corpus_is_frozen_and_nontrivial() -> None:
    """Sanity freeze: if the corpus itself changes, this fails loudly and
    forces an explicit review of the evaluation basis."""
    assert len(HELDOUT) == 27
    # 2026-10-02 (v4.1.0, ADR-0008): n01 relabeled [] ->
    # [("committee", "not:approve", "budget")] after DISC-016 was resolved
    # (polarity now representable); recorded in the corpus change log.
    assert sum(len(e) for _, _, e in HELDOUT) == 26
    assert len({eid for eid, _, _ in HELDOUT}) == 27


def test_heldout_robust_never_worse_than_legacy(
    legacy: SpacyGraphExtractor,
    robust: RobustSpacyGraphExtractor,
) -> None:
    per_v1 = _per_entry(legacy)
    per_v2 = _per_entry(robust)

    assert _f1(per_v2) > _f1(per_v1)
    for entry_id, _, _ in HELDOUT:
        assert per_v2[entry_id][0] >= per_v1[entry_id][0], (
            f"held-out regression on {entry_id}: "
            f"v1 tp={per_v1[entry_id][0]}, v2 tp={per_v2[entry_id][0]}"
        )
