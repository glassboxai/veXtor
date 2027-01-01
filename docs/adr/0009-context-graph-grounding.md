# ADR-0009: Context-graph grounding (veXtor v6)

**Status:** Accepted (v6.0.0)
**Date:** 2026-11-25

v5 used context only in the prompt. v6 extracts a context evidence graph once
per generation. Candidate answer triplets are supported only by exact matching
context triplets; candidates with unsupported extracted assertions are filtered
at a sentence boundary by default and checked again at the output cutoff. The
semantic score blends query fit and evidence support equally.

Exact matching deliberately rejects role inversions, synonym-based inference,
and polarity changes. Empty candidate graphs remain eligible during
token-by-token generation because the extractor cannot express every sentence.
`context_grounding=False` restores v5 scoring for migration and prototype
characterization.

v6 also rejects a candidate that would repeat a generated trigram already in
its beam. This prevents a small-model loop from consuming the generation bound
without producing a new assertion; it is token-id based and independent of
evidence matching.
