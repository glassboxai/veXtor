# ADR-0002: Typed KnowledgeGraph domain model replacing networkx

**Status:** Accepted (bootstrap)
**Date:** 2026-09-27

## Context

The prototype uses raw `networkx.DiGraph` objects as the knowledge-graph
representation. Production code needs a small, explicit, serializable domain
model (SPEC §2) with typed triplets; the codebase uses no networkx
algorithms — only the container semantics.

## Decision

Implement `vextor.KnowledgeGraph` (nodes = unique label strings in insertion
order; edges = unique directed `(source, target)` pairs with insertion order
preserved and label overwrite on re-add, matching networkx attribute-update
semantics) and drop the networkx runtime dependency.

## Consequences

- Fewer dependencies; fully typed, inspectable domain model.
- Semantic equivalence is guarded by the golden-master suite
  (`tests/characterization/golden/`), including ordering and the
  label-overwrite fixture (`same_pair_different_verb`).
- If future features need graph algorithms (e.g. GNN embeddings, source
  paper §4), reintroducing networkx inside that component remains possible.

## Alternatives considered

- Keep networkx: rejected — the dependency buys nothing the domain model
  does not provide, and exposing raw DiGraph in the public API leaks an
  implementation detail.
