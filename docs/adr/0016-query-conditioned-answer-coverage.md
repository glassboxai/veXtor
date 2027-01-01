# ADR-0016: Query-conditioned answer coverage

Status: Accepted (v10 development)
Date: 2026-11-29

Query overlap and precision alone reward query echoes, incomplete headers and
repeated covered words. Isolated BPE novelty penalizes valid word pieces.
Use context-local IDF to retrieve evidence, residual answer coverage to rank
progress and completion, redundancy accounting, and decoded-word novelty.
Injection aligns decoded word spans, independent of subword segmentation.
Verbs from optional query POS analysis receive a threefold retrieval weight,
without dependency rules. A unique anchor word can advance a divergent branch
after two generated content words. Numeric modifiers need not be copied.
All additions are soft proposals or rank signals; one injection per beam/step.
Public demos keep alpha nonzero (0.3 to 0.1); the API permits explicit zero.
Graph-only compatibility, prompt and extraction remain unchanged.
No finite benchmark guarantees correctness for all future inputs.

The local anchor is still a retrieval approximation. Questions requiring
several different sentences, implicit relations or evidence phrased with
unseen synonyms can remain weak; the vector residual provides limited
paraphrase tolerance. Generalization must be measured with held-out contexts
and human assessment, not inferred from increased internal semantic scores.
