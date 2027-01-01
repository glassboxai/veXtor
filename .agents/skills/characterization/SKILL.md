---
name: characterization
description: Golden-master and equivalence procedures protecting veXtor's observable behavior during refactoring
whenToUse: When refactoring or otherwise touching existing behavior in src/vextor, or when test outcomes change unexpectedly
---

# Characterization & regression procedure (veXtor)

The prototype's observable behavior is pinned by:

- `tests/characterization/golden/golden.json` — recorded extraction /
  embedding / similarity baseline (spaCy 3.8.x + en_core_web_md 3.8.0,
  ADR-0004);
- `tests/characterization/prototype_reference.py` — verbatim transcription
  of the prototype notebook (never "improve" it);
- `tests/characterization/test_decoder_equivalence.py` — scripted-model
  equivalence between the reference decoder and `vextor.VextorDecoder`;
- `tests/e2e/` — real-GPT-2 equivalence vs the verbatim torch decoder (slow).

## Procedure

1. **Before** modifying existing behavior: run `pytest tests/characterization
   tests/integration -q` and record the result as your baseline.
2. Refactor in small steps. **After every behavior-affecting step**, rerun
   the characterization suite.
3. Any changed observable result: STOP → classify (see
   `docs/specification/discrepancies.md` categories) → investigate → resolve
   before continuing. Never weaken or rewrite a test to make new code pass.
4. Embeddings must stay bit-identical (golden SHA-256); similarity tolerance
   is 1e-6 (SPEC FR-EMB-3); decoder outputs must match the reference
   byte-for-byte on scripted scenarios.

## Re-recording goldens (requires human approval)

Only after an approved spec change: run
`.venv/Scripts/python.exe tests/characterization/record_golden.py`, review
the diff line by line, and document the behavioral delta in
`discrepancies.md` + `CHANGELOG.md`.

## Stop conditions

- Equivalence failure you cannot attribute to your change.
- Any need to re-record goldens without an approved spec change.
