"""Golden-master characterization tests (SPEC §INV-1/2/6).

The production extraction/embedding pipeline must reproduce the recorded
prototype behavior exactly (triplets, formatting, embedding bytes) or
within the specified tolerance (similarity, FR-EMB-3).

Golden data: `tests/characterization/golden/golden.json`, recorded from
`prototype_reference.py` by `record_golden.py`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import vextor
from vextor import SpacyCentroidEmbedder, SpacyGraphExtractor

GOLDEN_PATH = Path(__file__).parent / "golden" / "golden.json"
SIMILARITY_TOLERANCE = 1e-6  # SPEC FR-EMB-3 / DISC-006

_GOLDEN = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def golden() -> dict:
    return _GOLDEN


def _embedding_sha(vector: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(vector).tobytes()).hexdigest()


@pytest.mark.parametrize("fixture_id", sorted(_GOLDEN["extraction"]))
def test_extraction_matches_golden(
    fixture_id: str,
    golden: dict,
    extractor: SpacyGraphExtractor,
    embedder: SpacyCentroidEmbedder,
) -> None:
    from fixtures import EXTRACTION_FIXTURES

    text = dict(EXTRACTION_FIXTURES)[fixture_id]
    expected = golden["extraction"][fixture_id]

    graph = extractor.extract(text)

    assert list(graph.nodes) == expected["nodes"]
    assert [
        {"source": t.source, "target": t.target, "label": t.label}
        for t in graph.triplets
    ] == expected["triplets"]
    assert vextor.format_graph_as_string(graph) == expected["formatted"]

    # INV-EMB-1: embeddings are bit-identical to the prototype's.
    embedding = embedder.embed(graph)
    assert _embedding_sha(embedding) == expected["embedding"]["sha256"]
    assert float(np.linalg.norm(embedding)) == pytest.approx(
        expected["embedding"]["norm"], abs=1e-6
    )


@pytest.mark.parametrize("fixture_id", sorted(_GOLDEN["intent"]))
def test_intent_pipeline_matches_golden(
    fixture_id: str,
    golden: dict,
    extractor: SpacyGraphExtractor,
    embedder: SpacyCentroidEmbedder,
) -> None:
    from fixtures import INTENT_FIXTURES

    query = dict(INTENT_FIXTURES)[fixture_id]
    expected = golden["intent"][fixture_id]

    initial = extractor.extract(query)
    target = vextor.transform_query_graph(initial)

    assert list(initial.nodes) == expected["initial"]["nodes"]
    assert [
        {"source": t.source, "target": t.target, "label": t.label}
        for t in initial.triplets
    ] == expected["initial"]["triplets"]
    assert list(target.nodes) == expected["target"]["nodes"]
    assert [
        {"source": t.source, "target": t.target, "label": t.label}
        for t in target.triplets
    ] == expected["target"]["triplets"]
    assert vextor.format_graph_as_string(target) == expected["target"]["formatted"]
    assert _embedding_sha(embedder.embed(target)) == expected["target_embedding"]["sha256"]


@pytest.mark.parametrize("fixture_id", sorted(_GOLDEN["similarity"]))
def test_similarity_matches_golden(
    fixture_id: str,
    golden: dict,
    extractor: SpacyGraphExtractor,
    embedder: SpacyCentroidEmbedder,
) -> None:
    from fixtures import SIMILARITY_FIXTURES

    texts = {fid: (a, b) for fid, a, b in SIMILARITY_FIXTURES}
    text_a, text_b = texts[fixture_id]

    emb_a = embedder.embed(extractor.extract(text_a))
    emb_b = embedder.embed(extractor.extract(text_b))
    similarity = vextor.cosine_similarity(emb_a, emb_b)

    assert similarity == pytest.approx(
        golden["similarity"][fixture_id], abs=SIMILARITY_TOLERANCE
    )
