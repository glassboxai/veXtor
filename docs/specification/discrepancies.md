# Discrepancy Register

Conflicts and deviations between `_bootstrap/documentation/` (intended
behavior), `_bootstrap/prototype/` (observed behavior), and the production
implementation. Classification categories: documentation ambiguity/defect,
implementation defect, intentional deviation, legacy behavior, uncertain.

| ID | Topic | Sources | Classification | Resolution |
|----|-------|---------|----------------|------------|
| DISC-001 | Attribute extraction | Paper §3.4 claims passive voice **and attribute linking** are handled; prototype pattern 3 requires `"subj" in token.head.head.dep_`, which is false for root copulas, so "Einstein was a physicist." yields an empty graph | implementation defect (in prototype), preserved as legacy behavior in v1 | **Resolved in v2** (ADR-0005): `RobustSpacyGraphExtractor` pattern R3 handles root copulas and is the v2 default. The v1 `SpacyGraphExtractor` keeps the quirk exactly (SPEC FR-EXT-3 / QUIRK-001) and remains available/pinned by the v1 golden suite |
| DISC-002 | Two extractors | Notebook cell 2 (`text_to_graph`, simple) is superseded by cell 4 (`enhanced_text_to_graph`), which is what the decoder uses | legacy behavior | Production ships only the enhanced extractor (`SpacyGraphExtractor`) |
| DISC-003 | `transform_query_graph_v2` prints | Prototype prints per replaced node | intentional deviation | Production is pure; diagnostics via `logging` (SPEC NFR-API-4). Observable graph output unchanged |
| DISC-004 | Decoder debug printing | Prototype decoder prints emoji trace to stdout | intentional deviation | Production returns an opt-in structured trace (`GenerationResult.trace`, a tuple of `StepTrace`/`CandidateTrace`, enabled by `DecoderConfig.collect_trace`) + logging; generated text and scores unchanged |
| DISC-005 | Newline passes step-0 filter | Prototype compares `token_repr.strip() == ""` after escaping `\n` → `"\\n"`, so a newline token at step 0 is never filtered as "empty" | implementation defect (minor) | **Corrected in 2.1.0** (explicit human approval): FR-DEC-8 now filters any whitespace-only token at step 0 (`decoded_token.strip() == ""`). The prototype reference keeps the quirk; the divergence is pinned by `test_newline_step_zero_divergence_is_sanctioned` |
| DISC-006 | Cosine via sklearn float32 | Prototype returns up to `1.000000119209` for identical vectors | intentional deviation (internal) | Production computes cosine in float64 with zero-norm guard; equivalence tolerance 1e-6 (SPEC FR-EMB-3). scikit-learn dependency dropped |
| DISC-007 | networkx `DiGraph` | Prototype exposes raw networkx graphs | intentional deviation (internal) | Production uses a typed `KnowledgeGraph` domain model with identical uniqueness/ordering semantics (SPEC FR-EXT-4); networkx dependency dropped |
| DISC-008 | scikit-learn dependency | Used only for `cosine_similarity` | intentional deviation (internal) | Dropped; see DISC-006 |
| DISC-009 | Top-k tie order | `torch.topk` tie order is unspecified; Python `sorted` is stable | documentation ambiguity | Specified: stable ordering, ties keep candidate insertion order (SPEC FR-DEC-12). Exact logits ties are measure-zero with real models |
| DISC-010 | Spanish docstrings/UI strings | Prototype comments, docstrings and the empty-graph marker are Spanish (`[Grafo Vacío]`) | legacy behavior | Empty-graph marker string preserved verbatim (SPEC FR-FMT-1); production documentation and comments are English |
| DISC-011 | Notebook pip cell installs | Notebook cell 0 installs deps at runtime, unpinned | legacy behavior | Production uses `pyproject.toml` with bounded versions; spaCy model is a documented prerequisite, not an auto-installed dependency |
| DISC-012 | `question_whom` extraction | "Whom did the engineer thank?" yields an empty graph (wh-object fronting is not resolved to a triplet by patterns 1–3, because spaCy mistags the do-support root) | legacy behavior | **Resolved in v2** (ADR-0005): pattern R5 repairs the do-support mistag. The v1 `SpacyGraphExtractor` keeps the empty-graph behavior, pinned by the v1 golden baseline (`question_whom`) |
| DISC-013 | Device handling | Prototype hard-codes a global torch `device` | intentional deviation | Core is device-agnostic (NFR-3); device placement is the HF adapter's concern |
| DISC-014 | Beam collapse crashes | If every step-0 candidate is filtered, the prototype ends with a bare `IndexError` on `beams[0]` | implementation defect (in prototype), corrected | Production raises `vextor.DecodingError` (SPEC ERR-5); normal-path behavior unchanged |
| DISC-015 | Recorded duel output is environment-sensitive | The notebook's recorded Colab result (`" Kaelen Voss."`) was not reproducible in v1/v2.0: with QUIRK-002 preserved, both the verbatim prototype and production produced `"\n"` locally, and the difference was attributed to model-revision/kernel drift | environment sensitivity of the bootstrap artifact, **reclassified in 2.1.0**: the dominant cause was the DISC-005 quirk | Correcting DISC-005 flipped the local step-0 race: production now reproduces the notebook-recorded `" Kaelen Voss."` in the pinned environment (torch 2.9.0+cpu / transformers 4.57.3), demonstrated with real GPT-2 in `tests/e2e/`. The verbatim prototype still yields `"\n"` (sanctioned divergence). Absolute outputs remain environment-sensitive; equivalence assertions use the pinned environment. **Scope since v6:** this equivalence holds with `context_grounding=False`, as in the prototype. Measured on 11.0.0 with the default context guidance, the answer is `" The Quantum-Flux Engine was invented by Kaelen Voss in the year 3042."`: the right inventor, plus a year that the context gives for another event. Open limitation |
| DISC-016 | Negation polarity is not representable | The triplet schema `(source, label, target)` has no polarity slot, so "The committee did not approve the budget." yields `(committee)-[approve]->(budget)` — the graph **inverts** the sentence's meaning. Guidance based on such a graph can steer the decoder toward affirming the opposite of the context | known design limitation (schema inherited from the prototype), surfacing risk identified during v2 held-out evaluation | **RESOLVED in 4.1.0** (ADR-0008, SPEC §3B/§4C): negated relations are labeled `not:<lemma>` (R7, detection via spaCy `neg` dependents); the centroid channel contributes the negated base vector for `not:` labels (human-proposed operator, scoped per triplet relation), the WL channel discriminates `not:` labels structurally for free. Held-out entry n01 relabeled accordingly (change recorded in `heldout_corpus.py`); residual scope limits documented in FR-EXT3-3 |
| DISC-017 | Context affects prompt but not semantic ranking | The v1–v5 decoder only embeds the transformed query and candidate answer | intentional v6 behavior change | **Resolved in v6** (ADR-0009): exact context-triplet support is scored and unsupported extracted assertions are filtered |
| DISC-018 | Exact context evidence became an acceptance gate | v6 filters a completed candidate whenever its extracted triplets do not exactly match the context; this confuses extractor coverage and surface form with factual verification | intentional v6 behavior, superseded | **Resolved in v8** (ADR-0010): query similarity, context similarity, and exact-triplet overlap are all soft ranking signals. No support condition filters a beam or creates a denial. |
| DISC-019 | Newline ended every generated answer | The prototype-derived stop set treated `encode("\\n")[0]` as terminal, preventing multiline paragraphs and enumerations even after a valid answer had begun | intentional v1–v7 behavior, superseded | **Resolved in v8**: newline remains invalid as an empty first token (FR-DEC-8), but is no longer a stop token (FR-DEC-5). |
| DISC-020 | Narrow proposal pool and topical tails | The prototype cap admitted only `beam_width` next tokens from each beam, so semantic ranking could not compare a grounded alternative outside that narrow set. Whole-candidate similarity also remained high after a response appended plausible but unseen details. | intentional v1–v8.0 behavior, superseded | **Resolved in v8.0.0** (ADR-0012): a bounded configurable candidate pool is reranked, and query-conditioned local evidence precision softly penalizes unsupported tails without filtering or exact entailment. |
| DISC-021 | v8 precision did not favor stopping | Whole-candidate precision could remain high after a grounded prefix, allowing GPT-2 to append a fluent but unsupported tail. Averaging across evidence units also blurred which fact answered a query. | intentional v8 behavior, superseded | **Resolved in v9** (ADR-0013): v9 uses a query-selected local anchor, scores newly added content for uncovered novelty, and softly rewards terminal punctuation after a precise answer. |
| DISC-022 | Decimal version was treated as sentence termination | The decoder treated the period token in `2.0` as a universal stop, returning `2.` before the fractional version digit could be generated. | implementation defect in v8/v9.0 | **Resolved in v9.0.0**: terminal detection is decoded-text aware; a single-digit decimal/version prefix such as `2.` continues, while sentence-ending punctuation still terminates. |
| DISC-023 | Relevant evidence token could be absent from top-k | v9 could rank only LLM top-pool proposals, so a small frozen model's fluent continuation could exclude the next token of an already matched relevant evidence sentence. | intentional v1–v9 behavior, superseded | **Resolved in v10** (ADR-0014): the next token of a query-selected evidence anchor joins the candidate pool with its actual LLM logprobability and remains a normal, optional beam candidate. |
| DISC-024 | Exact anchor-prefix injection misses paraphrastic lead-ins | v10.0 only injected after a beam reproduced the anchor token sequence from its first token. A fluent branch that introduced the same anchor relation with a different subject or numeric modifier could never propose the useful following anchor token. | implementation limitation in v10.0, superseded | **Resolved in v10** (ADR-0015): retain exact-prefix alignment and add a bounded, tokenized normalized content-fragment suffix alignment. It proposes at most one ordinary candidate, uses the LLM's own logprobability, and does not verify facts or filter candidates. |

## Prototype bugs intentionally corrected in production

DISC-025 — Intentional v10 change (ADR-0016): query echoes, incomplete headers
and repeated covered words can score highly under precision-only guidance;
BPE novelty penalizes valid word pieces. Context-local retrieval, residual
answer coverage, redundancy and decoded-word novelty address these signals.

- DISC-014 — beam collapse (all step-0 candidates filtered) crashed the
  prototype with a bare `IndexError`; production raises
  `vextor.DecodingError`. This changes observable behavior only on the
  failure path; normal decoding is unaffected.
- DISC-005 (2.1.0) — a step-0 newline token evaded the prototype's empty
  filter (escaped-repr comparison); production now filters any
  whitespace-only step-0 token (SPEC FR-DEC-8).

Internal corrections covered by DISC-006/007/008 (numerical robustness,
dependency reduction) carry equivalence tolerances defined in the
specification and do not change observable behavior within those tolerances.

## Known prototype defects deliberately preserved (in the v1 legacy extractor)

These quirks remain in `SpacyGraphExtractor` (the v1 extractor, still the
baseline of the v1 golden/equivalence suites). The v2 default,
`RobustSpacyGraphExtractor` (ADR-0005), resolves DISC-001 and DISC-012 —
see SPEC §3A.

- DISC-001 — attribute linking never fires for root copulas (legacy
  extractor only; resolved by the robust extractor's R3 pattern).
- DISC-012 — do-support wh-questions yield an empty graph (legacy
  extractor only; resolved by the robust extractor's R5 pattern).

No decoder quirks remain deliberately preserved: QUIRK-002 (DISC-005) was
corrected in 2.1.0.
