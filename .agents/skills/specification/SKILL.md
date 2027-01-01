---
name: specification
description: Procedure for any requirement or behavior change in veXtor — spec-first, with traceability and discrepancy registration
whenToUse: When changing intended behavior, adding requirements, resolving doc/code conflicts, or re-recording golden baselines
---

# Specification workflow (veXtor)

`docs/specification/SPEC.md` is canonical. Code follows the spec, never the
reverse.

## Procedure

1. Read `docs/specification/SPEC.md` and `docs/specification/discrepancies.md`.
2. Locate affected requirement IDs (FR/NFR/INV/ERR/SEC/QUIRK). If none exist,
   draft new ones with the same ID scheme.
3. Write the spec change first (behavior, contracts, error semantics), with
   rationale. If the change conflicts with `_bootstrap/` evidence or an ADR,
   register it in `discrepancies.md` with a classification.
4. Update `docs/specification/traceability.md` (requirement → impl → test).
5. Only then implement (follow the `testing` skill; if existing behavior is
   touched, also follow the `characterization` skill).

## Stop conditions (ask a human)

- The change alters SPEC §6 (decoder), INV-1…6, or any QUIRK-* entry.
- Golden files would need re-recording (run of
  `tests/characterization/record_golden.py` produces a diff).
- The conflict affects fundamental product semantics.

## Validation

- Spec IDs referenced by tests resolve; `traceability.md` is consistent.
- All quality gates pass: `pytest -m "not slow"`, `ruff check src tests`, `mypy`.
