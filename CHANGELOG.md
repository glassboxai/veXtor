# Changelog

All notable changes to veXtor are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [11.1.0] - 2027-01-02

### Added

- `vextor_nexis` (`src/vextor_nexis/`): out-of-core integration package that
  projects a `KnowledgeGraph` onto the NeXis graph-viewer JSON contract
  (`graph_view`, `build_export`, `write_export`, `query_graph`,
  `context_graph`) plus the `vextor-nexis` console script and
  `python -m vextor_nexis export`. Imports only the public `vextor` API; no
  core module, behavior or golden baseline changed (SPEC NFR-API-6).

- `DecoderConfig.rescore_finished_beams` and `DecoderConfig.alpha_range`, a
  real GPT-2 ablation script, a held-out question set and a report (ADR-0017).

- Repository publication material: new README, `CITATION.cff`, issue and pull
  request templates, a Windows CI job.

### Changed

- **Default guidance mixes fewer unrelated facts into answers** (ADR-0017), so
  many default answers change. Finished beams are ranked with the current
  alpha, and with text guidance the default alphas are 0.3 to 0.1 instead of
  0.9 to 0.2. To restore 11.0.0 behavior, set `alpha_start=0.9`,
  `alpha_end=0.2` and `rescore_finished_beams=False`. Unset alphas now read
  as `None`. Graph-only decoding (`context_grounding=False`) is unchanged.
- The context-guidance demos support `.venv` on macOS/Linux as well as Windows.
- The missing-extra error of the Hugging Face backend now installs from this
  repository: the PyPI name `vextor` belongs to an unrelated project.
- `.env.example` lists only variables that the examples read; the unused
  `python-dotenv` requirement is gone.
- The test suite fixes the OpenBLAS kernel family so that the byte-exact
  goldens reproduce on any x86-64 CPU. No golden or assertion changed.

- The GPT-2 duel test compares with the prototype using
  `context_grounding=False`, as the prototype had no context guidance, and a
  new test covers the default mode. Library behavior is unchanged (DISC-015).

### Fixed (documentation only)

- Realigned SPEC, ARCHITECTURE, README, SECURITY, traceability and
  discrepancy register with the code: proposal pool is
  `beam_width × candidate_pool_multiplier` (not `× 3`) with the
  `PROPOSAL_LOGIT_MARGIN` floor; graph-only vs text scoring conditions;
  `PLACEHOLDER_MAP` contents; FR-EXT2 traceability numbering; public API
  table; `.env` handling; supported versions. No code or golden changed.

## [11.0.0] - 2026-11-29

### Changed

- **Hybrid embedding default `alpha` 0.5 → 0.6** (ADR-0007 amendment). At
  equal channel weights the decoder-level early-exit-decoy contract failed by
  0.003; every `alpha >= 0.6` passes. `golden_v4.json` re-recorded and SPEC
  §4B FR-EMB3-1/2 updated. `alpha = 0.5` remains available.
- Every numeric default and scoring weight is now a named module constant
  declared at the top of its module (`DEFAULT_*`, `*_WEIGHT`, `*_MIN/MAX`),
  including the shared `NEGATION_PREFIX` in `graph.py`.
- Final-answer scoring and per-candidate scoring share one implementation
  (`VextorDecoder._text_scores`); the duplicated block is gone.
- License changed from MIT to **AGPL-3.0-or-later**.
- `examples/v10_context_guidance` renamed to `examples/context_guidance`;
  version-specific wording removed from the demo scripts.

### Removed

- Duplicate historical demos `examples/v5_incident_response`,
  `examples/v6_context_grounding`, `examples/v8_context_guidance` and
  `examples/v9_context_guidance` (superseded by `examples/context_guidance`).

### Added

- `docs/ARCHITECTURE.md`: end-to-end internals with Mermaid diagrams.
- README mini example that runs with the core install only.

## [10.0.0] - 2026-11-27

### Added

- v10 softly injects the next token from the query-selected evidence anchor
  into each eligible beam's proposal pool, retaining its actual LLM
  logprobability and all ordinary ranking/pruning semantics (ADR-0014).

## [9.0.0] - 2026-11-27

### Changed

- Guided decoding uses a query-selected evidence anchor, a soft completion
  bonus, and a soft penalty for incrementally introduced unsupported content
  (ADR-0013). These are rank-only signals: v9 never filters a candidate or
  treats the result as fact verification.
- A period in a decimal/version such as `2.0` no longer stops decoding after
  `2.`; sentence-ending punctuation remains terminal.

## [8.0.0] - 2026-11-26

### Changed

- v8 reranks a bounded wider candidate pool and adds a soft,
  query-conditioned local-evidence precision signal. It discourages
  unsupported factual tails without filtering candidates or treating evidence
  as a truth verifier (ADR-0012).

- Newlines may now occur within a v8 answer, enabling multiline paragraphs
  and enumerations. A whitespace-only first token is still rejected.
- Context guidance now uses query-conditioned, sentence-level evidence and a
  non-accumulating semantic potential (ADR-0011). Text alignment is primary;
  graph and triplet signals are optional structural residuals.
- v8 replaces the v6/v7 exact-triplet evidence filter with soft contextual
  semantic guidance (ADR-0010). Query similarity, context similarity, and
  optional exact-triplet support are weighted ranking signals; none is an
  acceptance gate.
- The decoder always returns its best surviving beam unless a genuine
  technical beam collapse occurs. It never manufactures a
  "no evidence-supported answer" denial.
- `DecoderConfig` defaults to `query_weight=0.50`, `context_weight=0.25`,
  `triplet_support_weight=0.05`, and `evidence_precision_weight=0.20`. The obsolete
  `require_context_support` option has been removed.

### Added

- `GenerationResult` and candidate traces expose final query, context, and
  soft-support scores for inspectable semantic-alignment reports.
- Deterministic decoder contracts cover relevant-vs-fluent drift,
  context-only irrelevance, paraphrases, temporal differences, and
  unsupported assertions without artificial refusals.

## [6.0.0] - 2026-11-25

### Added

- Context-graph grounding (ADR-0009): the decoder extracts an evidence graph
  from `context`, scores exact candidate-triplet support, and filters extracted
  assertions that the context does not support by default.

### Changed

- This is a major decoder behavior change. Set `context_grounding=False` to
  restore v5 scoring during migration or compatibility characterization.

## [5.0.0] - 2026-11-25

### Added

- Application-ready installation path: `requirements.txt`, a Git-ignored
  `.env` configured from `.env.example`, and documented virtual-environment
  setup. The spaCy `en_core_web_md` model remains an explicit prerequisite.
- `examples/v5_incident_response`: a reviewable, real-model operations
  runbook QA demo. It compares ordinary beam search and veXtor guided
  decoding using the same frozen Hugging Face causal model, prints the
  runbook reference answer, and exposes the first guidance decision.
- Documentation of the integration boundary: Ollama's public text-generation
  API cannot act as a `VextorDecoder` backend because it does not expose the
  full next-token logits required by the `LanguageModel` protocol. A local
  Hugging Face causal model path is supported by the demo instead.

### Changed

- No decoder, extraction, embedding, prompt-template, or public-protocol
  semantics changed in this release.

## [4.1.0] - 2026-10-02

Negation representation (ADR-0008, SPEC §3B/§4C) — resolves DISC-016, the
last known semantic gap of the extraction stack.

### Added

- Pattern R7 (`RobustSpacyGraphExtractor`): relations whose head verb (or
  an auxiliary) has a `neg` dependent are labeled `not:<lemma>` —
  "(committee)-[not:approve]->(budget)". Covers SVO, passive, copula,
  do-support questions and "n't"/"never" forms (whatever spaCy tags as
  `neg`); affirmative output is unchanged. Specified in SPEC §3B with the
  residual scope limits (affixal/implicit negation stays affirmative).
- Centroid-channel negation semantics (FR-EMB4-1): a `not:<base>` relation
  label contributes `−nlp(base).vector` — the human-proposed vector
  negation operator, scoped per triplet relation. The WL channel
  discriminates `not:` labels structurally with no code change
  (FR-EMB4-2); the hybrid inherits both.
- Tests: `tests/unit/test_negation.py` (extraction + per-channel embedding
  semantics), `tests/integration/test_negation_guidance.py` (decoder
  selects the negated answer with all three embedders), six new
  negation entries in the pattern-derived extraction corpus.

### Changed

- Intentional, human-approved behavior change: extraction of negated
  sentences now marks polarity. The held-out corpus entry n01 was
  relabeled `[]` → `[("committee", "not:approve", "budget")]` (change
  recorded in `heldout_corpus.py`; the corpus freeze test was updated to
  match). Golden baselines re-recorded with reviewed diffs — only the
  `contraction` fixture ("The engineer doesn't know the answer.") changed:
  `(engineer)-[know]->(answer)` → `(engineer)-[not:know]->(answer)`.
- Antonym substitution was evaluated and **rejected on measurement**
  (ADR-0008): antonyms are embedding-neighbors, not opposites
  (cos(approve, reject) = 1.00 in `en_core_web_md`).

## [4.0.0] - 2026-10-01

Fourth production release: hybrid centroid⊕WL similarity becomes the
default graph embedding (ADR-0007, SPEC §4B), adopted only after a
pre-registered decision benchmark measured the complementarity of the two
channels.

### Added

- `HybridGraphEmbedder` — concatenation of the unit-normed centroid (§4)
  and WL (§4A) embeddings scaled by `alpha` / `1 - alpha` (default 0.5),
  whose cosine is exactly the convex blend of the two channel cosines.
- Decision benchmark `experiments/hybrid_benchmark.py` (similarity ranking
  + guided decoding), kept as the justification evidence: pure WL 7/10
  gold orderings, pure centroid 8/10, blend α ∈ {0.25, 0.5, 0.75} 10/10;
  pure WL loses the early-exit decoy decoding scenario, blends α ≥ 0.5 win
  it without losing role-inversion discrimination.
- v4 golden baseline (`golden_v4.json`), 11 hybrid unit tests, and a
  decoder-level integration suite (`test_hybrid_guidance.py`) pinning the
  three scenario contracts: early-exit decoy, exact-tie role inversion,
  synonym answer.

### Changed

- `VextorDecoder`'s default embedder is now `HybridGraphEmbedder()`
  (decoder-level observable change → major bump). `WLGraphEmbedder` and
  `SpacyCentroidEmbedder` remain public; the v1/v2/v3 characterization
  chains inject their own embedder and pass unchanged (237 fast tests).
- e2e confirmation with real GPT-2: the v4 default stack reproduces the
  notebook's recorded duel output `" Kaelen Voss."` in the pinned
  environment.

## [3.0.0] - 2026-09-29

Third production release: real structural similarity replaces the word-vector
centroid as the default graph embedding (ADR-0006, SPEC §4A).

### Added

- `WLGraphEmbedder` — a Weisfeiler-Lehman subtree kernel over the typed,
  directed knowledge graph with two feature channels: W (WL subtree colors,
  `iterations=2`) and R (edge-endpoint roles, which restore discrimination
  between an answer and its role-inverted twin — the intent-transform
  placeholders would otherwise break color propagation). Features are mapped
  into a fixed 1024-dim float64 vector by deterministic blake2b feature
  hashing. Pure stdlib+numpy: no spaCy pipeline, no training, no randomness.
- v3 golden baseline (`golden_v3.json`) pinning exact embedding bytes and
  similarities; 13 kernel unit tests; a decoder-level structural
  discrimination integration test (same words, inverted roles).
- e2e confirmation with real GPT-2: the v3 default stack reproduces the
  notebook's recorded duel output `" Kaelen Voss."` in the pinned
  environment, as v2.1.0 did with the centroid.

### Changed

- `VextorDecoder`'s default embedder is now `WLGraphEmbedder()`
  (decoder-level observable change → major bump). `SpacyCentroidEmbedder`
  remains public and is what the v1/v2 characterization chains inject.
- Measured kernel behavior vs centroid: role-inverted graph `0.22` vs
  correct `0.40` (centroid ties both at `0.72`); unrelated graphs `0.00`
  (centroid: `0.20`); identical graphs `1.00`. Known trade-off
  (SPEC FR-EMB2-6): WL is lexically strict — no synonym tolerance.

## [2.1.0] - 2026-09-29

Human-approved correction of the last preserved decoder quirk.

### Fixed

- **DISC-005 / QUIRK-002.** The step-0 empty-token filter now rejects any
  whitespace-only token (including newlines), instead of comparing the
  escaped repr that let a newline evade it (SPEC FR-DEC-8 rewritten).
  Consequence, verified with real GPT-2 (`tests/e2e/`): in the pinned
  environment (torch 2.9.0+cpu / transformers 4.57.3, seed 0) the guided
  decoder now reproduces the notebook's recorded duel output
  `" Kaelen Voss."` instead of a bare `"\n"` — DISC-015 reclassified: the
  quirk, not kernel drift, was the dominant cause of the local degeneracy.
  The verbatim prototype reference keeps the quirk; the sanctioned
  divergence is pinned by `test_newline_step_zero_divergence_is_sanctioned`
  (scripted) and `test_verbatim_prototype_still_exhibits_the_quirk` (e2e).

### Changed

- No decoder quirks remain deliberately preserved. The only intentionally
  preserved quirks are the v1 legacy extractor's (DISC-001, DISC-012),
  pinned by its golden suite.

## [2.0.0] - 2026-09-29

Second production release: a substantially more robust dependency-parse
extractor (ADR-0005, SPEC §3A), still LLM-free, resolving two known
prototype defects that blocked guidance on copula and do-support questions.

### Added

- `RobustSpacyGraphExtractor` — new default extractor of `VextorDecoder`.
  Extends the v1 SVO/passive patterns with: R3 root-copula attributes
  (resolves DISC-001: "Einstein was a physicist." now yields
  `(Einstein)-[be]->(physicist)`), R4 clausal-complement raising
  (`xcomp`/`ccomp`), R5 do-support mistag repair (resolves DISC-012:
  "Whom did the engineer thank?" now yields `(engineer)-[thank]->(whom)`),
  and R6 compound-expanded labels ("Quantum-Flux Engine", "Kaelen Voss").
- Hand-labeled extraction corpus (`tests/characterization/extraction_corpus.py`)
  and a formal v1-vs-v2 comparison test: corpus precision/recall/F1 improved
  from 0.625/0.312/0.417 (v1) to 1.000/1.000/1.000 (v2), with zero
  per-entry regressions.
- **Held-out anti-overfitting evaluation**
  (`tests/characterization/heldout_corpus.py`): 27 natural sentences written
  without reference to the extraction patterns and human-labeled before the
  extractor ever ran on them. Measured: v1 P=0.667/R=0.480/F1=0.558 →
  v2 P=0.864/R=0.760/F1=0.809, no per-entry regressions. Known v2 misses
  (coordination, relative clauses, upstream spaCy mistags, polarity) are
  documented in README *Limitations* and DISC-016.
- v2 golden-master baseline (`golden_v2.json`) pinning the robust pipeline's
  exact observable output, and a copula-guidance integration test proving
  that "Who was Kaelen Voss?" — silent in v1 — now steers the decoder.

### Changed

- `VextorDecoder` now builds a `RobustSpacyGraphExtractor` when no extractor
  is injected. The v1 `SpacyGraphExtractor` remains public, unchanged, and
  pinned by the v1 golden/equivalence suites; pass it explicitly to
  reproduce v1 guidance behavior.
- `dev` extras now declare `networkx` explicitly (test reference helper
  dependency; previously satisfied transitively via `torch`).

### Preserved

- Decoder mechanics, prompt template, placeholder map, empty-graph marker,
  and all v1 golden/characterization baselines are byte-identical to v1.
  The v1 extractor's documented quirks (DISC-001, DISC-012) are preserved
  in `SpacyGraphExtractor` itself.

## [1.0.0] - 2026-09-28

First production release, bootstrapped from the aXiom/veXtor research
prototype (`_bootstrap/prototype/veXtor.ipynb`) and the accompanying paper
(`_bootstrap/documentation/veXtorPaper2.pdf`). The Glass Box AI Project.

### Added

- Framework-independent core: `VextorDecoder` implementing semantic-guided
  beam-search decoding (Contextual Conditioning, Intent Transformation,
  Candidate Simulation, Token Reinjection) against the `LanguageModel` /
  `Tokenizer` protocols.
- `SpacyGraphExtractor` (SVO + passive-voice dependency-parse extraction),
  `SpacyCentroidEmbedder` (word-vector centroid graph embedding),
  `transform_query_graph` (interrogative placeholder → ontological class),
  `cosine_similarity`, and the typed `KnowledgeGraph`/`Triplet` domain model.
- Optional Hugging Face backend (`pip install "vextor[huggingface]"`).
- Opt-in structured decoding traces (`DecoderConfig(collect_trace=True)`).
- Formal behavioral specification (`docs/specification/`), characterization
  golden-master suite, decoder equivalence tests against a verbatim
  prototype transcription, and E2E GPT-2 verification tests.
- `AGENTS.md` + task skills (`.agents/skills/`) for repository-driven
  agentic development.

### Behavior notes

Observable behavior matches the prototype within the specification's
tolerances. Intentional deviations are registered in
`docs/specification/discrepancies.md` — notably DISC-014 (beam collapse now
raises `vextor.DecodingError` instead of a bare `IndexError`) and DISC-003/004
(print side effects replaced by logging/structured traces).

Known preserved quirks: DISC-001 (attribute linking never fires for root
copulas), DISC-005/QUIRK-002 (a step-0 newline token evades the empty-token
filter).
