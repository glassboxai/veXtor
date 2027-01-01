# ADR-0006: Structural graph similarity via Weisfeiler-Lehman kernel (veXtor v3)

**Status:** Accepted (v3.0.0)
**Date:** 2026-09-29

## Context

The v1/v2 `SpacyCentroidEmbedder` reduces a knowledge graph to the
arithmetic mean of the word vectors of its labels. Measured weaknesses:

- **Structure-blind.** Averaging destroys the relational structure the
  decoder is supposed to enforce: `(A)-[chase]->(B)` and `(B)-[chase]->(A)`
  differ only by two swapped vectors in the mean; graphs with disjoint
  relations but similar vocabulary score high.
- **Language/model-bound.** It inherits `en_core_web_md`'s vocabulary,
  vectors and OOV gaps; labels without vectors contribute nothing.
- The v2 held-out evaluation confirmed extraction is no longer the only
  bottleneck: similarity quality is the next one (paper's own future work:
  GNN embeddings).

The mission for v3 (human instruction): replace the centroid with *real
structural similarity* — a GNN or a graph kernel.

## Decision

Implement a **Weisfeiler-Lehman subtree kernel**, not a GNN, as the v3
default similarity (`WLGraphEmbedder`, SPEC §4A):

- WL refinement over the typed, directed KG: node colors initialized to
  node labels; each iteration re-colors every node with a signature of its
  own color plus the sorted `(edge label, neighbor color)` pairs of its
  in- and out-neighborhood.
- Feature vector = multiset counts of colors across iterations `0..h`,
  mapped into a fixed-dimensional dense vector by **feature hashing**
  (blake2b → bucket), so the existing `GraphEmbedder` protocol
  (`embed(graph) -> np.ndarray`) and `cosine_similarity` apply unchanged.
- Deterministic by construction: no training, no RNG, no model downloads;
  hashing uses blake2b (not Python's salted `hash()`).

The kernel uses **two feature channels** (SPEC FR-EMB2-2):

- **W (subtree colors):** classic WL — `"W:i:color"` per node per
  iteration, capturing neighborhood shape around lexically matching
  labels.
- **R (role signatures):** per triple, `"R:OUT:subject:relation"` and
  `"R:IN:object:relation"`, capturing who-does-what directly.

The R channel exists because of the intent-transformation placeholder:
`transform_query_graph` replaces the interrogative word with an
ontological class (`person`, `concept`, …) that *never* matches a real
entity label lexically. Under a pure W channel this breaks color
propagation at depth ≥ 1 around the placeholder, so a role-inverted
answer ties the correct one (measured 0.1667 both). With the R channel
the discrimination is restored: correct 0.4000 / inverted 0.2236 /
unrelated 0.0000 (centroid: 0.7196 / 0.7196 / 0.2418 — blind to the
inversion).

A GNN was rejected for this iteration: it needs training data we do not
have, introduces nondeterminism and a heavy runtime dependency, and its
outputs could not be pinned by exact goldens — all contrary to the
project's determinism and minimal-dependency invariants. WL gives exact,
explainable structure sensitivity today; a learned encoder remains
possible future work behind the same protocol.

## Consequences

- **Trade-off, stated honestly:** WL is lexically strict — node labels
  match exactly, so synonym tolerance ("cat" ≈ "feline") provided by word
  vectors is lost, while structural discrimination (relation shape,
  argument order) is gained. Hybrid centroid⊕WL concatenation is possible
  future work if measurements demand it.
- **No partial credit during decoding:** because matching is lexically
  exact, a partially generated candidate scores 0 until it completes a
  full triple with matching labels (the centroid gave graded credit from
  the first token via word-vector proximity). Finished beams freeze their
  score (SPEC FR-DEC-6), so very short, highly fluent decoy completions
  can outscore a longer correct answer in toy bigram scenarios. With real
  LLM logits this does not occur — the model's own fluency already
  favors the aligned continuation (e2e GPT-2 suite passes unchanged);
  the guided-decoding integration tests pin the behavior.
- `WLGraphEmbedder` is pure stdlib+numpy: no spaCy pipeline required,
  partially relaxing the "English only" limitation (the extractor remains
  English-bound).
- `VextorDecoder`'s default embedder changes → decoder-level observable
  behavior change → major version bump (3.0.0). The centroid stays public
  and is explicitly injected by the v1/v2 characterization chains, which
  keep passing unchanged.
- Feature hashing is an approximation: collisions are possible in
  principle (negligible at 1024 dimensions with graphs of a handful of
  features) and are documented in SPEC §4A; the exact behavior is pinned
  by the v3 golden baseline.
- Negation representation (DISC-016) is **not** part of this change; it is
  sequenced as 3.1.0 so its effect is measurable independently.
