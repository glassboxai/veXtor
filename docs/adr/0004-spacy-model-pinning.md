# ADR-0004: Pin characterization behavior to en_core_web_md 3.8.x

**Status:** Accepted (bootstrap)
**Date:** 2026-09-27

## Context

Extraction and embedding behavior depends on the spaCy pipeline and language
model: dependency labels, POS tags, lemmas, and word vectors all feed
observable outputs. The prototype notebook ran with `en_core_web_md` **3.8.0**
(recorded in its cell-0 install output).

## Decision

- The characterization golden baseline is recorded with spaCy 3.8.x +
  `en_core_web_md` 3.8.0 (SPEC NFR-5).
- `pyproject.toml` bounds `spacy>=3.8,<4`; the model itself remains a
  separately installed artifact (spaCy's distribution model), documented in
  README/CONTRIBUTING and installed explicitly in CI.
- Production code never hard-codes the model name; `DEFAULT_SPACY_MODEL` is
  the default constructor argument of the spaCy components.

## Consequences

- Golden equivalence is exact within the pinned environment; CI installs
  the same model version.
- Upgrading the spaCy model is a deliberate event: re-record goldens with
  `tests/characterization/record_golden.py`, review diffs, and document any
  behavioral drift in `docs/specification/discrepancies.md`.
