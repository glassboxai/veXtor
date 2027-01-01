"""Record golden-master outputs of the prototype reference implementation.

Run from the repository root:

    .venv/Scripts/python.exe tests/characterization/record_golden.py

Writes `tests/characterization/golden/golden.json`. Re-record only after a
deliberate, documented change in the reference behavior (see
docs/specification/discrepancies.md).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import prototype_reference as ref
from fixtures import (
    EXTRACTION_FIXTURES,
    INTENT_FIXTURES,
    SIMILARITY_FIXTURES,
)

GOLDEN_PATH = Path(__file__).resolve().parent / "golden" / "golden.json"
TOLERANCE_DECIMALS = 12


def _graph_record(text: str) -> dict:
    graph = ref.enhanced_text_to_graph(text)
    triplets = [
        {"source": str(u), "target": str(v), "label": str(d.get("label", ""))}
        for u, v, d in graph.edges(data=True)
    ]
    nodes = [str(n) for n in graph.nodes]
    return {
        "nodes": nodes,
        "triplets": triplets,
        "formatted": ref.format_graph_as_string(graph),
    }


def _embedding_record(graph) -> dict:
    emb = ref.graph_to_embedding(graph)
    return {
        "norm": round(float(np.linalg.norm(emb)), TOLERANCE_DECIMALS),
        "sha256": hashlib.sha256(np.ascontiguousarray(emb).tobytes()).hexdigest(),
    }


def main() -> None:
    golden: dict = {"version": 1, "extraction": {}, "intent": {}, "similarity": {}}

    for fixture_id, text in EXTRACTION_FIXTURES:
        record = _graph_record(text)
        graph = ref.enhanced_text_to_graph(text)
        record["embedding"] = _embedding_record(graph)
        golden["extraction"][fixture_id] = record

    for fixture_id, query in INTENT_FIXTURES:
        initial = ref.enhanced_text_to_graph(query)
        target = ref.transform_query_graph_v2(initial)
        golden["intent"][fixture_id] = {
            "initial": {
                "nodes": [str(n) for n in initial.nodes],
                "triplets": [
                    {"source": str(u), "target": str(v), "label": str(d.get("label", ""))}
                    for u, v, d in initial.edges(data=True)
                ],
            },
            "target": {
                "nodes": [str(n) for n in target.nodes],
                "triplets": [
                    {"source": str(u), "target": str(v), "label": str(d.get("label", ""))}
                    for u, v, d in target.edges(data=True)
                ],
                "formatted": ref.format_graph_as_string(target),
            },
            "target_embedding": _embedding_record(target),
        }

    for fixture_id, text_a, text_b in SIMILARITY_FIXTURES:
        emb_a = ref.graph_to_embedding(ref.enhanced_text_to_graph(text_a))
        emb_b = ref.graph_to_embedding(ref.enhanced_text_to_graph(text_b))
        golden["similarity"][fixture_id] = round(
            float(ref.calculate_similarity(emb_a, emb_b)), TOLERANCE_DECIMALS
        )

    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN_PATH.write_text(json.dumps(golden, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"golden baseline written to {GOLDEN_PATH}")


if __name__ == "__main__":
    main()
