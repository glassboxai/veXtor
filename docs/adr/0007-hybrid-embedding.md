# ADR-0007: Hybrid centroid⊕WL embedding (veXtor v4)

**Status:** Accepted (v4.0.0)
**Date:** 2026-09-30

## Context

ADR-0006 replaced the centroid with the WL structural kernel as the v3
default and stated the trade-off honestly: WL gains structural
discrimination but loses lexical tolerance (synonymy) and gives no graded
partial credit during decoding. A hybrid was left as "possible future work
if measurements demand it". The human instruction for v4: **measure first;
build the hybrid only if the measurements justify it.**

Decision criterion fixed *before* measuring: the hybrid is justified iff
some blend weight α (a) keeps every case WL wins today and (b) recovers at
least one case WL loses today.

## Measurements (`experiments/hybrid_benchmark.py`)

**Level 1 — similarity ranking** (5 labeled cases, 10 gold pairwise
orderings: role inversion ×2, synonym tolerance ×2, partial overlap ×1):

| embedder | gold constraints satisfied | failure mode |
|---|---|---|
| pure WL | 7/10 | exact **ties** vs unrelated: inverted INV-2, synonym SYN-2, partial PART-1 (0.0) |
| pure centroid | 8/10 | inversion ties 0.7196 = 0.7196 (blind by construction) |
| blend α = 0.25 / 0.50 / 0.75 | **10/10** | — |

Each channel breaks the other's ties in the correct direction: WL
discriminates the inversion the centroid cannot see; the centroid gives
non-zero graded credit to synonyms and partial matches that WL scores as
exact 0.0/ties.

**Level 2 — guided decoding** (3 deterministic scenarios):

| embedder | A: early-exit decoy | B: exact-tie inversion | C: synonym answer |
|---|---|---|---|
| pure WL | decoy (loses) | correct | correct |
| pure centroid | correct | correct | correct |
| blend α = 0.25 | decoy (loses) | correct | correct |
| blend α = 0.50 / 0.75 | correct | correct | correct |

## Decision

Criterion met (α = 0.5 keeps all WL wins, recovers all measured WL
losses). Implement `HybridGraphEmbedder` as the **v4 default**
(SPEC §4B):

- embedding = concatenation of the **unit-normed** centroid vector scaled
  by `alpha` and the unit-normed WL vector scaled by `1 - alpha`;
- default `alpha = 0.5` (amended to **0.6** in v11, see below);
- consequence: cosine of the concatenation is exactly the convex blend
  `w_c·cos_centroid + w_wl·cos_wl` with weights `alpha²` / `(1-alpha)²`
  (equal at the default), so the `GraphEmbedder` protocol, the decoder
  scoring (FR-DEC-9/10) and `cosine_similarity` (FR-EMB-3) apply
  unchanged — no decoder modification.

Unit-norming before concatenation is required: the raw WL vector is a
count vector whose norm grows with graph size, while the centroid is an
average of word vectors; without norming, the blend weight would
implicitly depend on graph size instead of only on `alpha`.

## Amendment (v11): default alpha 0.5 → 0.6

**Status:** Accepted (v11.0.0)

The decoder-level scenario A contract (`test_hybrid_escapes_early_exit_decoy`)
failed with the shipped default. Measured cause: at `alpha = 0.5` the blend
dilutes the centroid channel enough that the fluent decoy wins by 0.003
(`-1.2757` vs `-1.2727`). The WL channel contributes 0.3354 partial credit
against the centroid's 0.8359, and the 0.5/0.5 blend lands just below the
decoy. A sweep over `alpha ∈ {0.5, 0.6, 0.7, 0.75, 0.8, 0.9}` and WL
iterations `{1, 2, 3}` shows every `alpha >= 0.6` passes; 0.5 fails at every
iteration count.

Decision: default `alpha = 0.6` (weights `0.36` / `0.16`, i.e. 69 % centroid
/ 31 % WL). `alpha = 0.5` remains available and is still the value used by
the level-1 similarity benchmark. Consequences: `golden_v4.json` was
re-recorded, SPEC §4B FR-EMB3-1/2 updated, and the default-alpha unit test
follows the new specification. No assertion was weakened.

## Consequences

- Decoder-level observable behavior changes → major version bump (4.0.0).
  `WLGraphEmbedder` and `SpacyCentroidEmbedder` remain public and
  injectable; the v1/v2/v3 characterization chains pin their own embedder
  explicitly and keep passing unchanged.
- The hybrid needs a spaCy pipeline (for the centroid channel), so the v4
  default no longer satisfies FR-EMB2-7's stdlib+numpy-only property;
  `WLGraphEmbedder` remains the dependency-light option.
- The tie-breaking complementarity is empirical, measured on the benchmark
  above, which is kept in the repository as the decision evidence. It is
  not a formal guarantee for arbitrary graphs.
- Negation representation (DISC-016) is **not** part of this change; it is
  sequenced as 4.1.0. The hybrid matters for negation design: the
  negation operator proposed by the human reviewer (negated sentence →
  opposite of the mean word embedding) only exists in the centroid
  channel; the WL channel has no vectors and needs a structural negation
  marker instead.
