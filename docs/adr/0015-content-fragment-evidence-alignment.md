# ADR-0015: Content-fragment alignment for soft evidence-token injection

**Status:** Accepted (v10.0.0)
**Date:** 2026-11-29

ADR-0014 only advanced an evidence anchor while a generated beam exactly
reproduced its token prefix. That is too brittle for a frozen model that starts
with a query-shaped paraphrase, such as "Cybersecurity Framework 2.0 provides",
when the selected evidence says "The framework provides guidance ...".

v10 therefore retains exact-prefix continuation and additionally finds the
longest ordered suffix of normalized generated content terms that occurs as a
contiguous fragment in the anchor. The fragment must contain at least two
alphabetic non-function terms. Punctuation, numbers, case, and a small fixed
standard-library function-word set do not participate, so this is a bounded
surface alignment rather than a spaCy dependency, embedding threshold, or
factual-entailment check.

Only the anchor token immediately following the aligned fragment is appended,
and only one evidence token may be appended for a beam at a step. It receives
the already-computed real full-vocabulary LLM logprobability and undergoes the
existing ordinary filters, semantic scoring, pruning, and reinjection. No
candidate is accepted, rejected, or replaced because alignment did or did not
occur.
