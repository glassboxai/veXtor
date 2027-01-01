"""Record golden-master outputs of the v4 hybrid embedding pipeline.

Pins the exact observable output of `HybridGraphEmbedder` (SPEC §4B) over
the characterization fixtures: embedding bytes and pairwise similarities.
Extraction itself is pinned by `golden.json` (v1) and `golden_v2.json`
(v2); the pure channels are pinned by `golden_v3.json` (WL) and the v1/v2
baselines (centroid). This baseline covers only what v4 changes — the
blended embedding.

Run from the repository root:

    .venv/Scripts/python.exe tests/characterization/record_golden_v4.py

Writes `tests/characterization/golden/golden_v4.json`. Re-record only after
a deliberate, documented change in the hybrid construction (SPEC §4B) or
in one of its channels.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixtures import EXTRACTION_FIXTURES, SIMILARITY_FIXTURES

import vextor
from vextor import HybridGraphEmbedder, RobustSpacyGraphExtractor

GOLDEN_PATH = Path(__file__).resolve().parent / "golden" / "golden_v4.json"
TOLERANCE_DECIMALS = 12


def _embedding_record(embedding: np.ndarray) -> dict:
    return {
        "dimensions": int(embedding.shape[0]),
        "norm": round(float(np.linalg.norm(embedding)), TOLERANCE_DECIMALS),
        "sha256": hashlib.sha256(np.ascontiguousarray(embedding).tobytes()).hexdigest(),
    }


def main() -> None:
    extractor = RobustSpacyGraphExtractor()
    embedder = HybridGraphEmbedder(extractor.nlp)

    golden: dict = {"version": 4, "embedding": {}, "similarity": {}}

    for fixture_id, text in EXTRACTION_FIXTURES:
        graph = extractor.extract(text)
        golden["embedding"][fixture_id] = _embedding_record(embedder.embed(graph))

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
    print(f"golden v4 baseline written to {GOLDEN_PATH}")


if __name__ == "__main__":
    main()
