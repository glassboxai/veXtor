# Contributing to veXtor

Thanks for your interest. veXtor is developed under strict
behavioral-preservation and specification-driven rules; please read this
before opening a pull request.

## Ground rules

1. **`docs/specification/SPEC.md` is canonical.** If code and spec disagree,
   that is a bug to surface, not to silently resolve. Behavioral changes
   start as a spec change proposal (with rationale), not as code.
2. **Never weaken a test to make code pass.** If a characterization or
   golden test fails after your change, the change altered observable
   behavior: classify it (see `docs/specification/discrepancies.md`),
   justify it, update the spec, and re-record goldens only with explicit
   maintainer agreement.
3. **The core stays framework-independent.** `src/vextor/` must not import
   torch/transformers or any specific LLM/vector framework; integrations
   live in `src/vextor/backends/` behind optional extras.
4. **Small, typed, explicit.** Strong type annotations, no hidden global
   state, no new runtime dependency without an ADR.

## Development setup

```bash
git clone https://github.com/glassboxai/veXtor.git
cd veXtor
python -m venv .venv
# Windows: .venv\Scripts\activate | Unix: source .venv/bin/activate
pip install -e ".[dev]"
python -m spacy download en_core_web_md   # 3.8.x (ADR-0004)
```

## Quality gates (all must pass)

```bash
pytest                          # unit + characterization + integration
ruff check src tests            # lint
mypy                            # strict type checking
python -m build                 # package build
```

Slow E2E tests (real GPT-2, ~500 MB download, CPU-slow) are opt-in:

```bash
pip install -e ".[huggingface]"
pytest tests/e2e -m slow
```

## Characterization testing

`tests/characterization/` pins the production pipeline to the prototype's
observable behavior:

- `prototype_reference.py` — verbatim transcription of the prototype
  notebook (do not "improve" it);
- `golden/golden.json` — recorded baseline (`record_golden.py` regenerates
  it; diffs must be reviewed and documented);
- `test_decoder_equivalence.py` — scripted-model equivalence between the
  prototype reference decoder and `vextor.VextorDecoder`.

Golden embeddings are compared byte for byte. `tests/conftest.py` fixes the
OpenBLAS kernel family (`OPENBLAS_CORETYPE=Haswell`) on x86-64 so that they
reproduce on any CPU model; set the same variable when you re-record a golden.

See `AGENTS.md` and `.agents/skills/` for the task-specific procedures.
