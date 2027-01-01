"""Formal v1-vs-v2 extractor comparison on the hand-labeled corpus.

Measures precision / recall / F1 of both extractors against the
hand-labeled expected triplets and asserts the v2 improvement
invariants (SPEC FR-EXT2 / INV-EXT2-1, ADR-0005):

- v2 must be a perfect match on the corpus (precision == recall == 1.0);
- v2 F1 must strictly exceed v1 F1;
- v2 must never produce *fewer* correct triplets than v1 on any entry
  (no regressions).
"""

from __future__ import annotations

import pytest
from extraction_corpus import CORPUS

from vextor import RobustSpacyGraphExtractor, SpacyGraphExtractor


@pytest.fixture(scope="module")
def robust(shared_nlp) -> RobustSpacyGraphExtractor:
    return RobustSpacyGraphExtractor(shared_nlp)


def _triplets(extractor, text: str) -> set[tuple[str, str, str]]:
    return {(t.source, t.label, t.target) for t in extractor.extract(text).triplets}


def _scores(
    extractor,
) -> tuple[int, int, int, dict[str, int]]:
    """Return (tp, predicted, expected, per-entry true positives)."""
    tp = predicted = expected = 0
    per_entry: dict[str, int] = {}
    for entry_id, text, expected_triplets in CORPUS:
        got = _triplets(extractor, text)
        want = set(expected_triplets)
        entry_tp = len(got & want)
        per_entry[entry_id] = entry_tp
        tp += entry_tp
        predicted += len(got)
        expected += len(want)
    return tp, predicted, expected, per_entry


def _prf(tp: int, predicted: int, expected: int) -> tuple[float, float, float]:
    precision = tp / predicted if predicted else 1.0
    recall = tp / expected if expected else 1.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return precision, recall, f1


def test_robust_extractor_perfect_on_corpus(
    robust: RobustSpacyGraphExtractor,
) -> None:
    tp, predicted, expected, _ = _scores(robust)
    precision, recall, _ = _prf(tp, predicted, expected)
    assert precision == 1.0
    assert recall == 1.0


def test_robust_extractor_improves_over_legacy(
    legacy: SpacyGraphExtractor,
    robust: RobustSpacyGraphExtractor,
) -> None:
    tp1, pred1, exp1, per_entry_v1 = _scores(legacy)
    tp2, pred2, exp2, per_entry_v2 = _scores(robust)
    _, _, f1_v1 = _prf(tp1, pred1, exp1)
    _, _, f1_v2 = _prf(tp2, pred2, exp2)

    # INV-EXT2-1: strict overall improvement.
    assert f1_v2 > f1_v1
    # No per-entry regression: v2 never finds fewer correct triplets.
    for entry_id, _, _ in CORPUS:
        assert per_entry_v2[entry_id] >= per_entry_v1[entry_id], entry_id
