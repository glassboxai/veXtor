# AGENTS.md — veXtor agent routing

**veXtor** is a neuro-symbolic decoding library (The Glass Box AI Project):
it wraps a frozen LLM and steers beam search with knowledge-graph semantics
(extract → transform → embed → hybrid scoring → token reinjection).

## Critical invariants (never change silently)

1. **Behavioral preservation.** Production behavior must match
   `docs/specification/SPEC.md`. Any observable change requires: spec update
   + justification + updated characterization goldens. Never weaken a test
   to make code pass.
2. **Framework-independent core.** `src/vextor/` imports only
   `numpy`/`spacy` (+ stdlib). LLM frameworks live in
   `src/vextor/backends/` behind optional extras.
3. **Exact strings/templates.** `PROMPT_TEMPLATE`, `EMPTY_GRAPH_MARKER`
   (`"[Grafo Vacío]"`), `FORBIDDEN_START_WORDS`, `PLACEHOLDER_MAP` are
   spec-pinned (SPEC FR-DEC-2, FR-FMT-1, §6.1, FR-INT-1).
4. **Two extractors, three embedders.** `RobustSpacyGraphExtractor` (SPEC §3A
   + §3B negation marking since 4.1.0)
   is the v2 default extractor; `SpacyGraphExtractor` is the v1 legacy
   extractor whose quirks are *pinned, not bugs to fix*: DISC-001 (root
   copulas → empty graph), DISC-012 (do-support questions → empty graph).
   For embedding: `HybridGraphEmbedder` (SPEC §4B, ADR-0007) is the v4
   default; `WLGraphEmbedder` (SPEC §4A) is the v3 structural kernel;
   `SpacyCentroidEmbedder` is the v1/v2 baseline. Each characterization
   chain pins its own embedder (`golden.json`/`golden_v2.json`,
   `golden_v3.json`, `golden_v4.json`). No decoder quirks remain preserved:
   QUIRK-002 was corrected in 2.1.0 (DISC-005). DISC-016 (negation) was
   resolved in 4.1.0 (ADR-0008). See
   `docs/specification/discrepancies.md`.
5. **`_bootstrap/` is immutable** migration reference material; the package
   must never depend on it at runtime.

## Repository map

| Path | Content |
|------|---------|
| `src/vextor/` | production package (public API = `__init__.py` exports only) |
| `src/vextor/extraction.py` | `RobustSpacyGraphExtractor` (v2 default) + `SpacyGraphExtractor` (v1 legacy) |
| `src/vextor/graph.py`, `intent.py`, `exceptions.py` | `KnowledgeGraph`/`Triplet`, intent transformation + spec-pinned word sets, `VextorError` hierarchy |
| `src/vextor/embedding.py` | `HybridGraphEmbedder` (v4 default, centroid⊕WL blend) + `WLGraphEmbedder` (v3 structural kernel) + `SpacyCentroidEmbedder` (v1/v2 baseline) |
| `src/vextor/text_semantics.py` | soft text signals (alignment, evidence precision/coverage, novelty) + `SpacyTextSemanticEmbedder` |
| `src/vextor/decoding.py` | guided decoder: `VextorDecoder`, `DecoderConfig`, protocols |
| `src/vextor/backends/huggingface.py` | optional HF adapter (`vextor[huggingface]`) |
| `src/vextor_nexis/` | out-of-core NeXis graph-viewer JSON export + `vextor-nexis` CLI (SPEC NFR-API-6) |
| `docs/specification/SPEC.md` | **canonical behavioral specification** |
| `docs/specification/discrepancies.md` | doc-vs-prototype conflict register (DISC-*) |
| `docs/specification/traceability.md` | requirement → implementation → test |
| `docs/adr/` | architecture decision records |
| `tests/unit/`, `tests/integration/` | fast tests |
| `tests/characterization/` | golden-master suites (v1 prototype baseline `golden.json`, v2 baseline `golden_v2.json`, v3 WL-kernel baseline `golden_v3.json`, v4 hybrid baseline `golden_v4.json`), v1/v2 extractor comparison, held-out corpus, verbatim prototype reference |
| `tests/e2e/` | real-GPT-2 equivalence vs verbatim prototype (slow) |
| `tests/helpers/` | deterministic scripted LM/tokenizer + scenarios |
| `examples/` | executable public-API demos |
| `_bootstrap/` | original paper + notebook (reference only, immutable) |

## Essential validation commands

```bash
pytest -m "not slow"     # fast suite (must pass)
ruff check src tests     # lint (must pass)
mypy                     # strict types (must pass)
python -m build          # packaging (must pass)
pytest tests/e2e -m slow # real-GPT-2 equivalence (needs [huggingface] extra)
```

## Skill routing matrix

Load only the skill(s) for your task, from `.agents/skills/`:

| Task | Skill(s) |
|------|----------|
| Requirement/behavior change | `specification` |
| Refactoring existing code | `characterization` + `testing` |
| New functionality | `specification` + `testing` |
| Architecture change | `specification` (+ ADR per `docs/adr/`) |
| LLM/backend-facing change | `llm-integration` |
| Security-sensitive change | `security-review` |
| Packaging/dependencies/CI/release | `release` |

## Instruction precedence

1. Explicit human instruction
2. `docs/specification/SPEC.md` (formal specification)
3. Approved ADRs (`docs/adr/`)
4. This `AGENTS.md`
5. Applicable `.agents/skills/*/SKILL.md`
6. Implementation assumptions

If sources conflict on product semantics: **surface the conflict; do not
choose silently.** Skills never override the specification. When human
clarification is required (fundamental semantics, spec changes, golden
re-recording), stop and ask.
