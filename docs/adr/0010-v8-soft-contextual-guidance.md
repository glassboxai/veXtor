# ADR-0010: Soft contextual semantic guidance (veXtor v8)

**Status:** Accepted (v8.0.0)
**Date:** 2026-11-26

v6 represented context as an exact-triplet evidence graph and removed
unsupported completed candidates. That behavior makes extraction coverage,
surface form, dates, modifiers, and punctuation accidental acceptance gates.
It is incompatible with veXtor's purpose as semantic guided decoding.

v8 extracts the query representation and the context representation once.
Every simulated candidate receives query similarity, context similarity, and
an optional exact-triplet-overlap signal. Configurable weights combine those
signals before the existing alpha mix with model log-probability. Exact
triplet overlap is retained only as a soft bonus or penalty.

No semantic score verifies a fact. In particular, v8 never discards a branch
or emits an evidence-denial because an extractor did not recover an exact
triplet. The output is always the highest-scoring surviving beam unless a
technical beam collapse occurs. Historical v1-v5 characterization remains
applicable only where context guidance is explicitly disabled; the v6 hard
filter is an intentional decoder discontinuity documented by this ADR.
