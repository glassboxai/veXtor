# ADR-0011: Query-conditioned local evidence potential (veXtor v8)

**Status:** Accepted (v8.0.0)
**Date:** 2026-11-27

Scoring a candidate against one embedding of the entire context rewards any
supported fact in that context. Re-adding the same absolute semantic score at
each generated token compounds that reward. Exact triplets also become brittle
when a query or answer is intransitive, contains a date, or is paraphrased.

v8 therefore treats sentence-level context as softly weighted evidence units.
Text alignment combines spaCy vectors with a stronger, non-rigid content-token
anchor: vectors tolerate paraphrase while the anchor prevents topical entity
co-occurrence from overriding the question. Graph alignment and exact triplet
support are optional structural residuals. Unit relevance is query-conditioned
and soft, so no document text is filtered out. The beam ranks a normalized
language-model score plus the current semantic potential; semantic alignment is
not accumulated repeatedly.

This architecture guides relevance and coherence. It neither proves facts nor
blocks candidates lacking an extracted graph or exact triplet.
