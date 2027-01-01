# Disposition of `_bootstrap/`

**Recommendation (2026-09-28, bootstrap completion): keep `_bootstrap/` in the
public repository, excluded from the package.**

**Status:** the prototype notebook is published. The source paper
(`documentation/veXtorPaper2.pdf`) is not in the repository yet: it contains a
contact email address and awaits the owner's confirmation. Until then,
references to that path in other documents point to the unpublished file.

## What it contains

- `documentation/veXtorPaper2.pdf` — the source paper (intended behavior).
- `prototype/veXtor.ipynb` — the original research notebook (observed
  behavior), including recorded Colab outputs.

## Audit result

| Check | Result |
|-------|--------|
| Credentials/secrets/tokens | none found (the notebook mentions a missing Colab `HF_TOKEN`; no token value present) |
| Personal/private information | author name + academic contact email from the paper — public-by-design attribution, author-approved for the paper itself |
| Proprietary material | none; the paper is the project's own research artifact |
| Licensing restrictions | none; same AGPL-3.0-or-later license as the repository |
| Machine-specific artifacts | Colab pip paths in recorded outputs only — cosmetic, not sensitive |
| Obsolete files | none; both files are the canonical migration evidence |

## Rationale

- The paper is the conceptual foundation referenced by the README and the
  specification; publishing it alongside the code serves the open-science
  goals of The Glass Box AI Project.
- The prototype notebook is the behavioral baseline the characterization
  suite was derived from; keeping it public lets anyone audit the migration
  evidence (`docs/specification/discrepancies.md`, `traceability.md`).

## Guarantees

- The production package never imports from or reads `_bootstrap/`
  (enforced by code review; the installed wheel contains only the `vextor` and `vextor_nexis` packages).
- `_bootstrap/` is immutable reference material (AGENTS.md invariant 5).
  The executable reference used by tests is the transcription in
  `tests/characterization/prototype_reference.py`, so the test suite does
  not depend on `_bootstrap/`.

## Alternatives considered

- *Private archive / historical branch*: rejected — the paper is the
  primary citation for the method and belongs next to the code.
- *Publish PDF only, drop notebook*: rejected — the notebook's recorded
  duel output is part of the migration evidence trail (DISC-015).
