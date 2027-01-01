---
name: release
description: Packaging, CI, and publication-audit procedure for veXtor releases
whenToUse: When changing dependencies/packaging/CI workflows, cutting a release, or preparing the repository for publication
---

# Release & publication procedure (veXtor)

## Packaging rules

- `pyproject.toml` only (setuptools); src layout; runtime deps minimal
  (numpy + spacy), extras: `huggingface`, `dev`.
- Version lives in `pyproject.toml` and `src/vextor/__init__.py`
  (`__version__`) — bump both; log changes in `CHANGELOG.md`.
- The spaCy model (`en_core_web_md` 3.8.x, ADR-0004) is a documented
  prerequisite, never an auto-installed dependency.

## Release checklist

1. `pytest -m "not slow"` — green.
2. `ruff check src tests` and `mypy` — clean.
3. `python -m build`, then verify the wheel in a fresh venv:
   `pip install dist/*.whl && python -c "import vextor"`.
4. Run `examples/basic_usage.py` from a clean install.
5. If the HF backend changed: `pytest tests/e2e -m slow`.

## Publication audit (before making the repository public)

- No `TODO`/`FIXME`, debug prints, absolute paths, usernames, secrets,
  private URLs: `grep -rnE "TODO|FIXME|XXX|C:\\\\|/home/|xpiku" --exclude-dir=.venv .`
- No caches/large artifacts: `.venv/`, `dist/`, `__pycache__/`,
  `.pytest_cache/`, `.mypy_cache/` are git-ignored (see `.gitignore`).
- `_bootstrap/` disposition is documented (see
  `docs/bootstrap-disposition.md`); the package never imports from it.
- `AGENTS.md` routing is accurate: spec location, invariants, skills, and
  validation commands all exist as documented.
- README promises only what tests demonstrate.
