"""Record golden-master outputs of the v2 robust extraction pipeline.

Unlike `record_golden.py` (which records the *prototype* reference), this
records the production `RobustSpacyGraphExtractor` + `SpacyCentroidEmbedder`
output — a self-characterization baseline that pins v2 behavior so future
refactorings cannot silently change it (SPEC FR-EXT2 / ADR-0005).

Run from the repository root:

    .venv/Scripts/python.exe tests/characterization/record_golden_v2.py

Writes `tests/characterization/golden/golden_v2.json`. Re-record only after
a deliberate, documented change in v2 extraction behavior, and review every
entry by hand before committing (the v1 corpus/comparison tests must keep
passing unchanged).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixtures import (
    EXTRACTION_FIXTURES,
    INTENT_FIXTURES,
    SIMILARITY_FIXTURES,
)

import vextor
from vextor import RobustSpacyGraphExtractor, SpacyCentroidEmbedder

GOLDEN_PATH = Path(__file__).resolve().parent / "golden" / "golden_v2.json"
TOLERANCE_DECIMALS = 12


def _graph_payload(graph) -> dict:
    return {
        "nodes": [str(n) for n in graph.nodes],
        "triplets": [
            {"source": t.source, "target": t.target, "label": t.label}
            for t in graph.triplets
        ],
    }


def _embedding_record(embedding: np.ndarray) -> dict:
    return {
        "norm": round(float(np.linalg.norm(embedding)), TOLERANCE_DECIMALS),
        "sha256": hashlib.sha256(np.ascontiguousarray(embedding).tobytes()).hexdigest(),
    }


def main() -> None:
    extractor = RobustSpacyGraphExtractor()
    embedder = SpacyCentroidEmbedder(extractor.nlp)

    golden: dict = {"version": 2, "extraction": {}, "intent": {}, "similarity": {}}

    for fixture_id, text in EXTRACTION_FIXTURES:
        graph = extractor.extract(text)
        record = _graph_payload(graph)
        record["formatted"] = vextor.format_graph_as_string(graph)
        record["embedding"] = _embedding_record(embedder.embed(graph))
        golden["extraction"][fixture_id] = record

    for fixture_id, query in INTENT_FIXTURES:
        initial = extractor.extract(query)
        target = vextor.transform_query_graph(initial)
        golden["intent"][fixture_id] = {
            "initial": _graph_payload(initial),
            "target": {
                **_graph_payload(target),
                "formatted": vextor.format_graph_as_string(target),
            },
            "target_embedding": _embedding_record(embedder.embed(target)),
        }

    for fixture_id, text_a, text_b in SIMILARITY_FIXTURES:
        emb_a = embedder.embed(extractor.extract(text_a))
        emb_b = embedder.embed(extractor.extract(text_b))
        golden["similarity"][fixture_id] = round(
            float(vextor.cosine_similarity(emb_a, emb_b)), TOLERANCE_DECIMALS
        )

    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN_PATH.write_text(
        json.dumps(golden, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"golden v2 baseline written to {GOLDEN_PATH}")


if __name__ == "__main__":
    main()
