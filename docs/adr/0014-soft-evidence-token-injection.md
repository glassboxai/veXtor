# ADR-0014: Soft evidence-token injection

**Status:** Superseded in part by ADR-0015 (v10.0.0)
**Date:** 2026-11-27

v9 can rank a grounded completion only if GPT-2 proposes its next token inside
the bounded top-k candidate pool. Small frozen models often omit that token in
favor of generic continuations, so purely retrospective scoring cannot repair
the beam.

v10 appends one next token from the query-selected evidence anchor to each
eligible beam's candidate pool. The token's logprobability comes from the
same full-vocabulary LLM softmax and it undergoes ordinary scoring and pruning.
The mechanism therefore adds an available continuation, rather than forcing a
copy, inventing model confidence, or making an evidence claim.

Injection is text/token based and optional. It is deliberately limited to one
anchor continuation per beam per step to keep the decoding core bounded and
framework independent.
