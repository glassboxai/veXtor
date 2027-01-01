"""Golden-master characterization tests for the v4 hybrid embedder.

Pins the exact observable output (embedding bytes, pairwise similarities)
of `HybridGraphEmbedder` (SPEC §4B, ADR-0007) so future changes to the
blend cannot silently alter behavior. The pure channels are pinned
separately by `golden_v2.json` (centroid pipeline) and `golden_v3.json`
(WL kernel).

Golden data: `tests/characterization/golden/golden_v4.json`, recorded by
`record_golden_v4.py` and hand-reviewed before acceptance.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import vextor
from vextor import HybridGraphEmbedder, RobustSpacyGraphExtractor

GOLDEN_PATH = Path(__file__).parent / "golden" / "golden_v4.json"
SIMILARITY_TOLERANCE = 1e-9  # float64 blend of pinned float32/float64 channels

_GOLDEN = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def golden() -> dict:
    return _GOLDEN


@pytest.fixture(scope="module")
def robust(shared_nlp) -> RobustSpacyGraphExtractor:
    return RobustSpacyGraphExtractor(shared_nlp)


@pytest.fixture(scope="module")
def hybrid(shared_nlp) -> HybridGraphEmbedder:
    return HybridGraphEmbedder(shared_nlp)


def _embedding_sha(vector: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(vector).tobytes()).hexdigest()


@pytest.mark.parametrize("fixture_id", sorted(_GOLDEN["embedding"]))
def test_hybrid_embedding_matches_golden_v4(
    fixture_id: str,
    golden: dict,
    robust: RobustSpacyGraphExtractor,
    hybrid: HybridGraphEmbedder,
) -> None:
    from fixtures import EXTRACTION_FIXTURES

    text = dict(EXTRACTION_FIXTURES)[fixture_id]
    expected = golden["embedding"][fixture_id]

    embedding = hybrid.embed(robust.extract(text))
    assert embedding.shape == (expected["dimensions"],)
    assert _embedding_sha(embedding) == expected["sha256"]
    assert float(np.linalg.norm(embedding)) == pytest.approx(
        expected["norm"], abs=1e-9
    )


@pytest.mark.parametrize("fixture_id", sorted(_GOLDEN["similarity"]))
def test_hybrid_similarity_matches_golden_v4(
    fixture_id: str,
    golden: dict,
    robust: RobustSpacyGraphExtractor,
    hybrid: HybridGraphEmbedder,
) -> None:
    from fixtures import SIMILARITY_FIXTURES

    texts = {fid: (a, b) for fid, a, b in SIMILARITY_FIXTURES}
    text_a, text_b = texts[fixture_id]

    emb_a = hybrid.embed(robust.extract(text_a))
    emb_b = hybrid.embed(robust.extract(text_b))
    similarity = vextor.cosine_similarity(emb_a, emb_b)

    assert similarity == pytest.approx(
        golden["similarity"][fixture_id], abs=SIMILARITY_TOLERANCE
    )
