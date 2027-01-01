# ADR-0013: Soft evidence completion and incremental novelty

**Status:** Accepted (v9.0.0)
**Date:** 2026-11-27

v8 improved topical grounding but its whole-answer precision could remain
high after a grounded prefix. GPT-2 could therefore continue with plausible,
unsupported details. Query-weighted averaging over several related context
units also obscured which unit was the answer's best local reference.

v9 anchors precision to the evidence unit with the highest query relevance.
It adds two rank-only signals: terminal punctuation receives a completion
bonus proportional to local precision, and a proposed non-function content
token receives a novelty penalty when its local evidence coverage is low.

These signals operate on text and embeddings, not exact graph structures.
They have no hard threshold, filter, denial path, or factual-verification
claim. Paraphrases and differently modified answers remain eligible.

Terminal scoring uses decoded-text-aware sentence termination (SPEC
FR-DEC-5), so the period in a version such as `2.0` is not mistaken for a
completed answer.
