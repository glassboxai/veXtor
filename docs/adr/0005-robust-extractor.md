# ADR-0005: Robust dependency-parse extractor (veXtor v2)

**Status:** Accepted (v2.0.0)
**Date:** 2026-09-28

## Context

The v1 extractor (`SpacyGraphExtractor`, faithful to the prototype) has low
recall, empirically established in the v1 golden baseline:

- attribute linking never fires for root copulas (DISC-001);
- do-support wh-questions whose ROOT spaCy mistags as NOUN
  ("Whom did the engineer thank?") yield empty graphs (DISC-012);
- clausal complements ("Kaelen Voss allowed ships to travel") yield empty
  graphs;
- node labels are single lemmas, losing compound information
  ("Quantum-Flux Engine" → `Engine`, "Kaelen Voss" → `Voss`), which weakens
  the semantic comparison the decoder performs.

## Decision

Add `RobustSpacyGraphExtractor` (spaCy only, no LLM) as the **default**
extractor in veXtor v2. `SpacyGraphExtractor` is kept unchanged as the
legacy implementation for behavioral compatibility and A/B regression. The
robust extractor implements (SPEC §3A):

- **R1/R2:** v1 SVO and passive-agent patterns, unchanged except labels.
- **R3:** copula attributes — `attr`/`acomp` under `AUX`/`VERB` heads:
  `(subject)-[be]->(attribute)`. Covers statements ("Einstein was a
  physicist.") and wh-copula questions ("Who was Kaelen Voss?" →
  `(Kaelen Voss)-[be]->(who)`).
- **R4:** clausal-complement object raising — subject of an `xcomp`/`ccomp`
  verb becomes the object of the matrix verb: "(Voss) allowed (ships) to
  travel" → `(Kaelen Voss)-[allow]->(ship)`.
- **R5:** do-support repair — when spaCy mistags the ROOT of a
  "Wh-word + do + subject + verb" question as NOUN, treat the ROOT as the
  verb, its compound children as subject, and the wh-token (object of the
  ROOT or subject of the do-aux) as object.
- **R6:** compound-expanded node labels ("Quantum-Flux Engine",
  "Kaelen Voss") built from `compound` chains and joining hyphens,
  lemmatized, document order. Controlled by `expand_compounds` (default
  True).

## Consequences

- `VextorDecoder`'s default extractor changes: behavioral change, hence the
  major version bump (2.0.0). The v1 equivalence chain is preserved by
  explicitly injecting `SpacyGraphExtractor` in the v1 characterization
  tests.
- DISC-001 and DISC-012 are resolved for the robust extractor; the quirks
  remain documented for the legacy class.
- Extraction quality is measured by a hand-labeled corpus
  (`tests/characterization/extraction_corpus.py`) with per-pattern expected
  triplets; improvement is demonstrated by a precision/recall comparison
  test, not by anecdote.

## Alternatives considered

- LLM-based triplet extraction: rejected for v2 (user requirement: no LLM;
  also core-dependency and determinism constraints).
- Fixing pattern 3 in the legacy class: rejected — silently changes v1
  observable behavior (ADR-0003).
