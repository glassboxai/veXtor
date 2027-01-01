# ADR-0012: Soft local evidence precision and bounded candidate exploration

**Status:** Accepted (v8.0.0)
**Date:** 2026-11-27

Whole-answer semantic similarity can remain high after an answer first states
a context fact and then appends plausible but absent detail. A beam restricted
to only `beam_width` proposed next tokens also prevents semantic guidance from
selecting a lower-likelihood grounded continuation.

v8 widens the finite per-beam candidate pool by a configurable multiplier and
adds a query-conditioned local-evidence precision score. Precision blends
content-term containment with text embeddings against softly weighted evidence
units. The lexical component uses only lightweight inflectional normalization;
it makes unsupported named entities, dates, and claims costly while allowing
`launch` to anchor `launched`. The embedding component preserves a graded
score for synonymy and paraphrase.

This is a rank-only signal. It has no threshold, no candidate filter, no final
acceptance check, and no truth or entailment claim. The graph/triplet pathway
remains an optional, lower-weight structural residual.
