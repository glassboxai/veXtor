# Traceability Matrix

Requirement → implementation → test. The canonical behavior definitions live
in [SPEC.md](SPEC.md); conflicts with bootstrap sources are registered in
[discrepancies.md](discrepancies.md).

## Graph model and formatting

| Req | Implementation | Tests |
|-----|----------------|-------|
| FR-EXT-4 (node/edge semantics) | `src/vextor/graph.py` `KnowledgeGraph` | `tests/unit/test_graph.py`, golden `extraction/*` nodes/triplets |
| FR-FMT-1 (empty marker) | `src/vextor/graph.py` `EMPTY_GRAPH_MARKER` | `tests/unit/test_graph.py::test_empty_graph_marker_is_exact_legacy_string`, golden `formatted` |
| FR-FMT-2 (triplet rendering) | `src/vextor/graph.py` `format_graph_as_string` | `tests/unit/test_graph.py`, golden `formatted` |

## Extraction

| Req | Implementation | Tests |
|-----|----------------|-------|
| FR-EXT-1 (SVO) | `src/vextor/extraction.py` `SpacyGraphExtractor.extract` pattern 1 | golden `svo_*`, `hyphenated_entity`, `question_*` |
| FR-EXT-2 (passive) | same, pattern 2 | golden `passive_*`, `context_demo` |
| FR-EXT-3 / QUIRK-001 (attribute, dead for root copulas) | same, pattern 3 | golden `attribute_root_copula`, `attribute_plural` |
| FR-EXT-5 (multi-sentence) | same | golden `svo_multi_sentence`, `repeated_triplet`, `same_pair_different_verb` |
| FR-EXT-6 (empty results) | same | golden `empty_string`, `no_verb`, `aux_only`, `subject_no_object`, `transitive_phrasal` |
| FR-EXT-7 (lemma/case) | same | golden `svo_simple` (`Einstein`), `question_who` (`Engine`) |
| INV-1 (triplet set/order stability) | — | `tests/characterization/test_golden.py::test_extraction_matches_golden` |

## Robust extraction (v2, SPEC §3A / ADR-0005)

| Req | Implementation | Tests |
|-----|----------------|-------|
| Superset of v1 coverage (R1/R2 retained; INV-EXT2-1) | `src/vextor/extraction.py` `RobustSpacyGraphExtractor` | `tests/characterization/test_extractor_comparison.py` (no per-entry regression) |
| FR-EXT2-1 (R3 copulas / DISC-001) | same, pattern R3 | `tests/unit/test_extraction_v2.py::TestPatternCoverage`, corpus `copula_*`, `wh_copula_*` |
| FR-EXT2-2 (R4 clausal-complement raising) | same, pattern R4 | `tests/unit/test_extraction_v2.py::TestPatternCoverage`, corpus `xcomp_raising` |
| FR-EXT2-3 (R5 do-support / DISC-012) | same, pattern R5 | `tests/unit/test_extraction_v2.py::TestPatternCoverage`, corpus `wh_do_*` |
| FR-EXT2-4 (R6 compound labels) | same, `expand_compounds` | `tests/unit/test_extraction_v2.py::TestCompoundLabels` |
| FR-EXT2-5 (no invented information) | same | `tests/unit/test_extraction_v2.py::test_no_information_is_invented`, corpus `intransitive`/`agentless_passive`/`no_verb`/`empty_string` |
| INV-EXT2-1 (strict corpus improvement) | — | `tests/characterization/test_extractor_comparison.py::test_robust_extractor_improves_over_legacy` |
| FR-EXT3-1/2 (R7 negation marking, v4.1) | `src/vextor/extraction.py` `_negated`/`_relation_label` | `tests/unit/test_negation.py::TestExtraction`, corpus `neg_*` |
| FR-EXT3-3 (scope limits) | same | `tests/unit/test_negation.py::test_negated_intransitive_stays_empty`, corpus `neg_intransitive` |
| FR-EMB4-1 (centroid `−vector` for `not:` labels) | `src/vextor/embedding.py` `SpacyCentroidEmbedder.embed` | `tests/unit/test_negation.py::TestEmbeddingSemantics` |
| FR-EMB4-2/3 (WL/hybrid inherit) | — | `tests/unit/test_negation.py::test_wl_prefers_negated_answer`, `test_hybrid_prefers_negated_answer` |
| Decoder-level polarity selection | `src/vextor/decoding.py` | `tests/integration/test_negation_guidance.py` |
| Held-out generalization (never worse than v1 on natural text) | — | `tests/characterization/test_heldout_comparison.py` (human-labeled `heldout_corpus.py`, frozen 2026-09-29) |
| v2 behavioral baseline | — | `tests/characterization/test_golden_v2.py` (golden `golden_v2.json`) |
| v2 copula guidance end-to-end | `src/vextor/decoding.py` default extractor | `tests/integration/test_copula_guidance.py` |

## Embedding and similarity

| Req | Implementation | Tests |
|-----|----------------|-------|
| FR-EMB-1 (centroid) | `src/vextor/embedding.py` `SpacyCentroidEmbedder.embed` | golden `embedding.sha256` (bit-identical, INV-EMB-1) |
| FR-EMB-2 (zero vector) | same | `tests/unit/test_embedding.py::test_empty_graph_embeds_to_zero_vector`, golden `empty_string` |
| FR-EMB-3 (cosine, zero guard, 1e-6) | `src/vextor/embedding.py` `cosine_similarity` | `tests/unit/test_embedding.py`, golden `similarity/*` |

## Structural embedding (v3, SPEC §4A / ADR-0006)

| Req | Implementation | Tests |
|-----|----------------|-------|
| FR-EMB2-1 (WL refinement) | `src/vextor/embedding.py` `WLGraphEmbedder.embed` | `tests/unit/test_embedding_wl.py::test_zero_iterations_ignores_multi_hop_wiring` |
| FR-EMB2-2 (channels W+R) | same | `tests/unit/test_embedding_wl.py::test_role_inversion_is_penalized` |
| FR-EMB2-3 (feature hashing) | same `_bucket` | golden_v3 `embedding/*.sha256`, `test_unrelated_graphs_score_near_zero` |
| FR-EMB2-4 (empty → zero) | same | `tests/unit/test_embedding_wl.py::test_empty_graph_embeds_to_zero_vector` |
| FR-EMB2-5 / INV-EMB2-1 (determinism) | same | `tests/unit/test_embedding_wl.py::test_determinism_across_calls`, golden_v3 |
| v3 behavioral baseline | — | `tests/characterization/test_golden_v3.py` (golden `golden_v3.json`) |
| Decoder-level role discrimination | `src/vextor/decoding.py` default embedder | `tests/integration/test_structural_guidance.py` |

## Hybrid embedding (v4, SPEC §4B / ADR-0007)

| Req | Implementation | Tests |
|-----|----------------|-------|
| FR-EMB3-1/2 (construction, blend semantics) | `src/vextor/embedding.py` `HybridGraphEmbedder.embed` | `tests/unit/test_embedding_hybrid.py::TestBlendSemantics` |
| FR-EMB3-3 (empty → zero) | same | `tests/unit/test_embedding_hybrid.py::test_empty_graph_embeds_to_zero` |
| FR-EMB3-4 / INV-EMB3-1 (determinism) | same | `tests/unit/test_embedding_hybrid.py::test_determinism`, golden_v4 |
| FR-EMB3-5 (endpoints) | same | `tests/unit/test_embedding_hybrid.py::test_endpoints_match_pure_channels` |
| FR-EMB3-6 (complementarity, measured) | — | `experiments/hybrid_benchmark.py`, `tests/unit/test_embedding_hybrid.py::TestComplementarity` |
| v4 behavioral baseline | — | `tests/characterization/test_golden_v4.py` (golden `golden_v4.json`) |
| Decoder-level contracts (decoy/inversion/synonym) | `src/vextor/decoding.py` default embedder | `tests/integration/test_hybrid_guidance.py` |

## Intent transformation

| Req | Implementation | Tests |
|-----|----------------|-------|
| FR-INT-1 (placeholder map) | `src/vextor/intent.py` `PLACEHOLDER_MAP` | `tests/unit/test_intent.py`, golden `intent/*` |
| FR-INT-2/3 (rename + edge remap, order) | `src/vextor/intent.py` `transform_query_graph` | `tests/unit/test_intent.py`, golden `intent/*` |
| FR-INT-4 (purity) | same | `tests/unit/test_intent.py::test_transformation_is_pure` |

## Decoding

FR-DEC2-9/10/11 → `text_semantics.query_evidence_relevance`,
`answer_coverage`, `continuation_novelty`, decoder scoring and word-span
injection → `tests/integration/test_general_answer_guidance.py`.

| Req | Implementation | Tests |
|-----|----------------|-------|
| FR-DEC-1 (intent + one-time local-context analysis) | `src/vextor/decoding.py` `VextorDecoder.generate` | `tests/integration/test_v8_context_guidance.py` |
| FR-DEC-2 (prompt template, INV-3) | `src/vextor/decoding.py` `PROMPT_TEMPLATE` | `tests/unit/test_decoding.py::TestPromptTemplate` |
| FR-DEC-3/4 (init, alpha schedule) | same | `tests/unit/test_decoding.py::TestAlphaSchedule` |
| FR-DEC-5 (text-aware terminal sequence; internal newlines allowed) | `VextorDecoder._is_terminal_sequence` | `tests/unit/test_decoding.py::test_decimal_version_does_not_stop_generation`, `test_internal_newlines_do_not_stop_enumerations`, scenarios `all_beams_finish_early`, `newline_quirk` |
| FR-DEC-6 (finished-beam carry-over) | `generate` loop | scenario `all_beams_finish_early` + equivalence |
| FR-DEC-4 default alphas, FR-DEC-6 rescoring (ADR-0017) | `DecoderConfig.alpha_range`, `_potential_score` | `tests/integration/test_finished_beam_guidance.py`, `tests/e2e/test_gpt2_duel.py` |
| FR-DEC-7/11/11A (bounded proposal pool and exact-or-content-fragment soft evidence-token injection, INV-DEC-1) | `generate` loop, `_next_anchor_token`, `DecoderConfig.candidate_pool_multiplier`, `DecoderConfig.evidence_token_injection` | `tests/integration/test_v10_evidence_injection.py` |
| FR-DEC-8 (step-0 filter; DISC-005 corrected in 2.1.0) | `generate` loop | scenarios `forbidden_start`, `newline_quirk`, `eos_immediate`; `test_newline_is_filtered_as_empty_at_step_zero`; divergence `test_newline_step_zero_divergence_is_sanctioned` |
| FR-DEC-9/10, FR-DEC2-6/7/8 (simulation, local semantic potential, soft precision/completion/novelty and evidence candidates) | `generate` loop, `text_semantics.text_evidence_precision` | `tests/integration/test_v9_completion_guidance.py`, `tests/integration/test_v10_evidence_injection.py`, `tests/unit/test_text_semantics.py` |
| FR-DEC-11/12 (per-beam cap, stable pruning, INV-5) | `generate` loop | equivalence suite |
| FR-DEC-13 (early stop) | `generate` loop | `test_early_stop_when_all_beams_finished` |
| FR-DEC-14 (output decode) | `generate` | all decoder tests |
| FR-DEC2-1/2/3/4/5 (v8 soft contextual guidance) | `DecoderConfig`, `VextorDecoder.generate` | `tests/integration/test_v8_context_guidance.py` |
| FR-DEC3-1/2 (repeated n-gram guard) | `DecoderConfig`, `VextorDecoder.generate` | `tests/unit/test_decoding.py::TestRepetitionGuard` |
| §6.1 (forbidden start words) | `src/vextor/intent.py` `FORBIDDEN_START_WORDS` | `tests/unit/test_intent.py::test_forbidden_start_words_match_specification` |
| §6.2 (defaults) | `DecoderConfig` | `test_defaults_match_specification` |

## Errors and API

| Req | Implementation | Tests |
|-----|----------------|-------|
| ERR-1 (config validation) | `DecoderConfig.__post_init__` | `TestConfigurationValidation` |
| ERR-2 (tokenizer contract) | `VextorDecoder._resolve_stop_tokens` | `TestContractErrors::test_tokenizer_contract_violation` |
| ERR-3 (model contract) | `generate` logits check | `TestContractErrors::test_model_contract_violation` |
| ERR-4 (exception hierarchy) | `src/vextor/exceptions.py` | implicit (all error tests) |
| ERR-5 / DISC-014 (beam collapse) | `generate` | `test_decoder_equivalence.py::test_beam_collapse_raises_descriptive_error` |
| NFR-API-1 (public surface) | `src/vextor/__init__.py` | package build + import smoke test |
| NFR-API-2 (optional HF extra) | `src/vextor/backends/huggingface.py` | `tests/e2e/test_gpt2_duel.py` (marked `slow`, extra-gated) |
| NFR-API-5 (dependency injection) | `VextorDecoder.__init__` | `tests/unit/test_decoding.py::test_custom_extractor_and_embedder_are_injectable` |
| NFR-API-6 (out-of-core integrations) | `src/vextor_nexis/` (`view.py`, `export.py`, `cli.py`) | `tests/unit/test_nexis_view.py`, `tests/integration/test_nexis_export.py` |
| NFR-API-7 (model-agnostic loading) | `src/vextor/backends/huggingface.py` `load_causal_lm` | `tests/unit/test_backends_huggingface.py::TestLoadCausalLM` |
| NFR-1 (determinism) | stable sort, pure pipeline | equivalence suite (identical outputs across implementations) |
| SEC-1/2/3/6 | no eval/exec/pickle/network/credentials in `src/` | publication audit (`grep` gates in CI publication job), code review |

## Characterization harness provenance

`tests/characterization/prototype_reference.py` is a verbatim transcription
of `_bootstrap/prototype/veXtor.ipynb` cells 2–7 (torch portions ported to
the protocol interface without algorithmic change). Golden data in
`tests/characterization/golden/golden.json` was recorded from that
transcription with `record_golden.py` (spaCy 3.8.x + `en_core_web_md`
3.8.0, the same model version used by the prototype notebook).
