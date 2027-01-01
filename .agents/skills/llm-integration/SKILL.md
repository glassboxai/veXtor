---
name: llm-integration
description: Rules for touching veXtor's LLM integration surface — protocols, backends, and the decoding loop
whenToUse: When modifying the LanguageModel/Tokenizer protocols, adding a backend adapter, or changing decoding-loop integration points
---

# LLM integration procedure (veXtor)

## Contracts (SPEC NFR-API-3)

- `LanguageModel.next_token_logits(input_ids: Sequence[int]) ->
  Sequence[float]` — one logit per vocabulary entry, full vocab.
- `Tokenizer.encode(text) -> list[int]` (single-char strings must encode
  non-empty), `Tokenizer.decode(ids) -> str` (skips special tokens),
  `eos_token_id -> int`.

## Rules

1. The core (`src/vextor/decoding.py`) consumes only these protocols and
   plain Python sequences — no framework imports, no tensors (ADR-0001).
2. New backends live in `src/vextor/backends/<name>.py`, import their
   framework lazily, raise a helpful `ImportError` naming the extra, and are
   registered as an optional dependency in `pyproject.toml`.
3. Backends must not mutate shared model state without documentation
   (reference: `load_gpt2` mirrors the prototype's pad-token resize).
4. Any change to scoring, filtering, stop-token, or pruning logic is a
   behavior change: follow skills `specification` + `characterization`.

## Validation

- Protocol conformance is exercised by `tests/helpers/scripted_lm.py`
  consumers; add an adapter test if a new backend is introduced.
- Run `pytest -m "not slow"`, `ruff check src tests`, `mypy`.
- For backend changes: run `pytest tests/e2e -m slow` with the backend's
  extra installed.
