# ADR-0008: Negation representation — polarity marking, per-channel semantics (v4.1.0)

**Status:** Accepted (4.1.0)
**Date:** 2026-10-02

## Context

DISC-016: the triplet schema had no polarity slot, so "The committee did
not approve the budget." produced the affirmative triplet — the graph
inverted the sentence's meaning and guidance could amplify that inversion.
This was the last known semantic gap of the extraction stack.

Two operator designs were on the table:

1. **Antonym substitution** ("not eat" → "fast"): rejected on measurement.
   Distributional embeddings place antonyms *next to* each other, not
   opposite — measured on `en_core_web_md`: cos(fast, slow) = +0.34,
   cos(hot, cold) = +0.28, cos(walk, stop) = +0.66, and
   cos(approve, reject) = +1.00 (identical vectors). Substitution would
   merge affirmation and negation instead of separating them. It also has
   lexicalization gaps ("not paint" → ???), sense drift ("fast" is
   dominated by the "quick" sense), valency changes that break triplet
   structure, and would require a new dependency (WordNet).
2. **Vector negation** (human-proposed): a negated sentence embeds to the
   opposite of the mean of its word vectors. Algebraic properties:
   `sim(¬A, ¬B) = sim(A, B)` and `sim(¬A, B) = −sim(A, B)` — a negated
   query matches negated answers and actively anti-matches affirmative
   ones. Total (works for any verb) and dependency-free. Accepted, with a
   scoping refinement below.

## Decision

**Extraction (SPEC §3B, pattern R7).** A relation is negated iff its head
verb (or one of its auxiliaries) has a `neg` dependent in the spaCy parse
("not", "n't"). Negated relations are labeled `not:<lemma>` —
`(committee)-[not:approve]->(budget)`. Affirmative output is unchanged.
Polarity lives in the relation label, so the `KnowledgeGraph`/`Triplet`
datatypes and `format_graph_as_string` need no changes.

**Embedding (SPEC §4C).** The two channels of the v4 hybrid get
per-channel negation semantics:

- **WL channel:** nothing to implement — `not:approve` is a distinct
  label, so negated and affirmative graphs produce distinct W-colors and
  R-role features automatically. Structural discrimination is free.
- **Centroid channel:** the relation label of a negated triplet
  contributes `−nlp(base_label).vector` — the human-proposed vector
  negation operator, **scoped to the negated triplet's relation** rather
  than the whole sentence. Rationale for the scoping: nodes are shared
  across triplets, so whole-graph negation would leak polarity into
  unrelated relations of multi-relation sentences ("The cat did not eat
  the fish but the dog did"). The operator's key properties are preserved
  per relation: affirmative and negated instances of the same relation
  anti-correlate; two negated instances correlate positively.

No decoder changes: negation flows through the embedders.

## Consequences

- **Intentional behavior change, human-approved.** Extraction of negated
  sentences changes: the held-out corpus entry n01
  ("The committee did not approve the budget." → `[]`, labeled under the
  DISC-016 flattening semantics) is relabeled to
  `[("committee", "not:approve", "budget")]` with the change recorded in
  the corpus file; n02 ("Penguins cannot fly.") stays `[]` (intransitive —
  no object, so no triplet regardless of polarity). The golden baselines
  whose fixtures contain negation (the `contraction` fixture: "The
  engineer doesn't know the answer.") are re-recorded with the diff
  reviewed: only negation-affected entries may change.
- Minor version bump (4.1.0): additive feature, no public API change.
- Documented limitation: `−vector` is direction *away* from the affirmed
  proposition, not *toward* the opposite concept ("not hot" is not
  "cold"). For veXtor's ranking semantics (match negated queries to
  negated answers, penalize affirmative ones) this is sufficient;
  antonym-level semantics would require sense-disambiguated lexical
  resources and is rejected per the measurement above.
- Scope: polarity marking follows spaCy's `neg` dependency exactly —
  adverbial negators are covered when the parser tags them as `neg`
  ("never" typically is). Affixal negation ("impossible") and implicit
  negation ("deny", "fail") remain affirmative — documented in SPEC §3B
  as out of scope.
