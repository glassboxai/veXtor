# ADR-0003: Preserve the attribute-extraction quirk (DISC-001)

**Status:** Accepted (bootstrap) — revisit with explicit human approval
**Date:** 2026-09-27

## Context

The source paper (§3.4) states that the extractor handles "passive voice and
attribute linking". The prototype's attribute pattern (notebook cell 4,
pattern 3) requires `"subj" in token.head.head.dep_`, which is false whenever
the copula is the sentence root (`head.head.dep_ == "ROOT"`). Empirically,
"Einstein was a physicist." and "The engineers were brilliant scientists."
yield **empty** graphs: attribute linking is effectively dead code for the
canonical copula case.

This is a documentation-vs-implementation discrepancy: the paper describes
behavior the prototype does not exhibit.

## Decision

Preserve the prototype's observable behavior exactly in v1 (SPEC FR-EXT-3 /
QUIRK-001), record the discrepancy as DISC-001, and cover it with golden
fixtures (`attribute_root_copula`, `attribute_plural`). Do **not** silently
"fix" the extractor: changing it alters target graphs, embeddings, and
decoder decisions — observable behavior whose change requires explicit
approval per the project's behavioral-preservation invariant.

## Consequences

- Behavioral compatibility with the proven prototype is demonstrable.
- A future fix (e.g. matching `attr`/`acomp` with a copula head regardless
  of the head's head) is a specification change: update SPEC FR-EXT-3,
  re-record goldens, and note the intentional behavioral change in the
  changelog.

## Alternatives considered

- Fixing during bootstrap: rejected — violates "do not silently change
  observable behavior" and conflates migration with redesign.
- Removing pattern 3 as dead code: rejected — it is not provably dead for
  all inputs (non-root copula embeddings may satisfy the condition), and
  removal is itself a behavioral risk.
