"""Public benchmark fixtures are review metadata, never decoder input."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "examples" / "context_guidance"))

from demo_runtime import context_chunks


def test_every_public_benchmark_case_has_answer_and_evidence() -> None:
    data_path = Path(__file__).parents[2] / "src" / "vextor" / "demo_data" / "benchmark_cases.json"
    cases = json.loads(data_path.read_text(encoding="utf-8"))

    assert len(cases) == 20
    for case in cases:
        assert case.get("expected_answer", case["expected_evidence"]).strip()
        evidence = case.get("evidence", [case["expected_evidence"]])
        assert isinstance(evidence, list)
        assert all(item.strip() for item in evidence)


def test_context_documents_contain_only_factual_prompt_chunks() -> None:
    data_dir = Path(__file__).parents[2] / "src" / "vextor" / "demo_data"

    for filename in ("apollo_13_nasa.md", "nist_csf_20.md", "cisa_fbi_papercut.md"):
        chunks = context_chunks((data_dir / filename).read_text(encoding="utf-8"))

        assert chunks
        assert all(not chunk.startswith("#") for chunk in chunks)
        assert all("Source:" not in chunk for chunk in chunks)
        assert all("http" not in chunk for chunk in chunks)
        assert all("veXtor" not in chunk for chunk in chunks)
