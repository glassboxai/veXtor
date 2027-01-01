# ADR-0001: Framework-independent core with protocol-based LLM integration

**Status:** Accepted (bootstrap)
**Date:** 2026-09-27

## Context

The prototype couples the decoding loop to torch tensors and a Hugging Face
GPT-2 model. veXtor's purpose — steering any autoregressive LLM — requires
the core to work with arbitrary backends, and SPEC NFR-2/3 require minimal
core dependencies and framework independence.

## Decision

The decoding core (`src/vextor/decoding.py`) consumes two plain-`Protocol`
interfaces: `LanguageModel.next_token_logits(input_ids) -> Sequence[float]`
and `Tokenizer.encode/decode/eos_token_id`. Token sequences are plain Python
lists/tuples; no tensor library is imported by the core. Framework bindings
live in `src/vextor/backends/` behind optional extras (initially
`vextor[huggingface]`).

## Consequences

- The core is testable with a deterministic scripted model (no GPU, no
  downloads), enabling exact characterization equivalence testing.
- Core runtime dependencies shrink to `numpy` + `spacy`.
- Backends pay a small per-step conversion cost (tensor → list); acceptable
  at veXtor's beam widths, and the interface is the documented integration
  contract (SPEC NFR-API-3).

## Alternatives considered

- Keeping torch in the core: rejected — heavy mandatory dependency,
  contradicts NFR-2/3.
- A generic "array API" abstraction: rejected as speculative generality; two
  protocols suffice.
