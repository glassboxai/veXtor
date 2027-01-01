---
name: testing
description: Test strategy and quality gates for veXtor — TDD for new behavior, deterministic scripted-model testing for the decoder
whenToUse: When adding functionality, writing or modifying tests, or preparing a change for merge
---

# Testing procedure (veXtor)

## Rules

- New behavior: spec first (skill `specification`) → failing test →
  implementation → passing test → refactor.
- Decoder tests must be deterministic: use `tests/helpers/scripted_lm.py`
  (`SpaceTokenizer` + `ScriptedLanguageModel`) and add scenarios in
  `tests/helpers/scenarios.py`. No network, no model downloads in the fast
  suite.
- Scenario scripts: provide at least `beam_width` candidates per state
  (top-k is `beam_width * 3`); unscripted suffixes fall back to a single
  low-logit `"."` whose logprob ≈ 0 after softmax — design scripted paths to
  be clearly dominant instead of relying on fallback scores.
- Slow/model-dependent tests go in `tests/e2e/` with `@pytest.mark.slow`.
- Never fabricate test results; never weaken assertions to make code pass.

## Quality gates (all must pass before merge)

```bash
pytest -m "not slow"     # unit + characterization + integration
ruff check src tests
mypy                     # strict, packages = vextor
python -m build
```

## Layout

- `tests/unit/` — pure logic (graph model, intent, embedding, decoder
  mechanics, config/contract errors).
- `tests/characterization/` — golden-master + prototype-reference
  equivalence (see skill `characterization`).
- `tests/integration/` — full pipeline on scripted scenarios.
- `tests/e2e/` — real GPT-2 (opt-in, slow).
