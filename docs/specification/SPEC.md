# veXtor — Formal Behavioral Specification

**Status:** Canonical (v11.1.0)
**Derived from:** `_bootstrap/documentation/veXtorPaper2.pdf` (intended behavior)
and `_bootstrap/prototype/veXtor.ipynb` (observed behavior)
**Precedence:** See `AGENTS.md` §Instruction precedence. This document is the
canonical description of intended veXtor behavior. Deviations require a
documented, justified change to this file plus updated characterization tests.

Requirement identifiers:

- **FR-xxx** — functional requirement
- **NFR-xxx** — non-functional requirement
- **INV-xxx** — behavioral invariant (must survive refactoring)
- **ERR-xxx** — error semantics
- **SEC-xxx** — security requirement
- **QUIRK-xxx** — preserved legacy behavior (see `discrepancies.md`)

---

## 1. Purpose and Scope

veXtor is a neuro-symbolic decoding library. It wraps a frozen autoregressive
language model and guides token selection at inference time by:

1. grounding generation in a user-provided context through an explicit prompt
   template and, since v6, graph-level evidence scoring;
2. extracting a knowledge graph (KG) from the user's query and transforming
   interrogative placeholders into ontological classes (Intent
   Transformation);
3. scoring each candidate continuation with a hybrid of the model's
   log-probability and the cosine similarity between the candidate's
   hypothetical KG embedding and the target KG embedding;
4. pruning the beam search state space by overwriting the beam memory with
   the logically selected sequences (Token Reinjection / State-Space
   Pruning).

veXtor performs **no model training and no weight modification**. It is a
pure inference-time intervention.

Out of scope for v1: Graph Neural Network embeddings, learned dynamic alpha
(future work per the source paper §4).

## 2. Definitions

- **Knowledge graph (KG):** a directed graph whose nodes and edges carry
  string labels. Node identity equals its label string. Edges are unique per
  ordered (source, target) pair; parallel edges collapse to the first
  inserted label.
- **Triplet:** `(source_label, edge_label, target_label)`.
- **Target graph:** the transformed query graph representing the semantic
  intent of the desired answer.
- **Token reinjection:** overwriting beam memory with logically selected
  sequences so that, at step *t+1*, the LLM conditions on sequences it did
  not necessarily rank highest by likelihood (source paper §3.3).

## 3. Graph Extraction (FR-EXT)

Extraction maps raw text to a KG via dependency parsing (spaCy). The
canonical implementation is the *enhanced* extractor (notebook cell 4),
shipped as `SpacyGraphExtractor`; the simple extractor (cell 2) is not part
of the production API (DISC-002). `SpacyGraphExtractor` is the v1 legacy
extractor, superseded as default by `RobustSpacyGraphExtractor` (§3A).

- **FR-EXT-1 (Active voice / SVO).** For every token whose dependency label
  contains `"subj"` (e.g. `nsubj`, `nsubjpass`, `csubj`) and whose head has
  POS `VERB`: for every child of that head whose dependency label contains
  `"obj"` (e.g. `dobj`, `pobj`, `obj`), emit triplet
  `(lemma(subject), lemma(verb), lemma(object))`.
- **FR-EXT-2 (Passive voice).** For every token with dependency `nsubjpass`
  whose head has POS `VERB`: for every `agent` child of that head, for every
  `pobj` child of the agent, emit triplet
  `(lemma(agent_object), lemma(verb), lemma(passive_subject))`.
  Example: "The theory was developed by Einstein." →
  `(Einstein)-[develop]->(theory)`. FR-EXT-1 and FR-EXT-2 may both fire for
  the same token; FR-EXT-1 contributes an edge only if the verb has an
  `"obj"`-labeled child.
- **FR-EXT-3 (Attribute linking — QUIRK-001).** For every token with
  dependency `attr` where the dependency label of the token's *head's head*
  contains `"subj"`: for every child of the token's head whose dependency
  label contains `"subj"`, emit triplet
  `(lemma(subject), lemma(copula), lemma(attribute))`.
  For a root copula ("Einstein was a physicist.") the head's head is the
  root itself (`ROOT`), the condition is false, and **no triplet is
  emitted**. This is preserved legacy behavior; see DISC-001.
- **FR-EXT-4 (Node/edge semantics).** Nodes are identified by and labeled
  with their lemma string. Node insertion order and edge insertion order
  follow first-occurrence order across the document. Re-adding an existing
  node leaves it unchanged; re-adding an existing `(source, target)` edge
  **overwrites its label in place** (networkx attribute-update semantics),
  preserving the edge's insertion position.
- **FR-EXT-5 (Multi-sentence).** Triplets from all sentences accumulate in a
  single graph; identical triplets from repeated sentences appear once.
- **FR-EXT-6 (Empty results).** Text yielding no matching pattern (empty
  string, verbless text, subject without object, aux-only predicates)
  produces a graph with zero edges (and typically zero nodes).
- **FR-EXT-7 (Lemmatization and case).** Node/edge labels are spaCy lemmas;
  proper-noun lemmas retain their surface case (e.g. `Einstein`, `Engine`),
  common nouns are lowercased.

### Graph formatting (FR-FMT)

- **FR-FMT-1.** `format_graph_as_string(g)` returns `"[Grafo Vacío]"` (exact
  string, including the accented `í`) when the graph has no edges.
- **FR-FMT-2.** Otherwise it returns triplets joined by `"; "`, each
  formatted `(source_label)-[edge_label]->(target_label)`, in edge insertion
  order, using node *labels* for endpoints. A missing edge label renders as
  `?`; a missing node label falls back to the node identifier.

## 3A. Robust Extraction — v2 (FR-EXT2)

The robust extractor (`RobustSpacyGraphExtractor`, ADR-0005) is the default
in veXtor v2. It preserves FR-EXT-1/2 semantics and adds patterns R3–R6.
The legacy extractor (`SpacyGraphExtractor`) remains available unchanged.

- **FR-EXT2-1 (R3, copula attributes).** For every token with dependency
  `attr` or `acomp` whose head has POS `AUX` or `VERB`: for every child of
  that head whose dependency contains `"subj"`, emit
  `(label(subject), label(attribute), lemma(head))`. This covers copula
  statements ("Einstein was a physicist." → `(Einstein)-[be]->(physicist)`)
  and wh-copula questions ("Who was Kaelen Voss?" →
  `(Kaelen Voss)-[be]->(who)`), resolving DISC-001 for the robust extractor.
- **FR-EXT2-2 (R4, clausal-complement raising).** For every token whose
  dependency contains `"subj"`, whose head `H` has POS `VERB` and dependency
  `xcomp` or `ccomp`, and whose head's head `M` has POS `VERB`: for every
  child of `M` whose dependency contains `"subj"`, emit
  `(label(matrix_subject), label(token), lemma(M))`. Example:
  "Kaelen Voss allowed ships to travel without fuel." →
  `(Kaelen Voss)-[allow]->(ship)`.
- **FR-EXT2-3 (R5, do-support repair).** For a ROOT token `R` with POS
  `NOUN` having an `aux` child with lemma `do` (spaCy mistagging of
  "Wh-word + do + subject + verb" questions): subjects are the `compound`
  children of `R`; objects are the children of `R` whose dependency contains
  `"obj"` plus the children of the do-aux whose dependency contains
  `"subj"`; for each subject–object pair emit
  `(label(subject), label(object), lemma(R))`. Example:
  "Whom did the engineer thank?" → `(engineer)-[thank]->(whom)`,
  resolving DISC-012 for the robust extractor.
- **FR-EXT2-4 (R6, compound-expanded labels).** When `expand_compounds` is
  true (default), node labels expand a token with its recursive `compound`
  descendants and joining `-` punctuation, in document order, lemmatized,
  joined by spaces except around hyphens: `Engine` → `Quantum-Flux Engine`,
  `Voss` → `Kaelen Voss`, `crisis` → `energy crisis`.
- **FR-EXT2-5 (compatibility).** Graph container semantics (FR-EXT-4),
  formatting (FR-FMT), embedding (FR-EMB) and intent transformation (FR-INT)
  are unchanged; only the set/labels of emitted triplets differ. Intransitive
  verbs and agent-less passives still yield no triplet (no information is
  invented).
- **INV-EXT2-1.** The robust extractor must not emit fewer correct triplets
  than the legacy extractor on the hand-labeled corpus
  (`tests/characterization/extraction_corpus.py`); the v1-vs-v2 comparison
  test enforces strictly greater recall with non-lower precision.

## 3B. Negation Marking — v4.1 (FR-EXT3)

The robust extractor marks relation polarity (ADR-0008, resolves DISC-016).
The legacy extractor is unchanged. Polarities live in the relation label,
so the `KnowledgeGraph`/`Triplet` datatypes, formatting (FR-FMT) and
intent transformation (FR-INT) are untouched.

- **FR-EXT3-1 (R7, negation detection).** A relation produced by patterns
  R1–R5 is *negated* iff its relation head token has a `neg` dependent, or
  one of its `aux`/`auxpass` children has a `neg` dependent (covers
  "did not approve", "is not a physicist", "was not approved by …",
  contractions with "n't").
- **FR-EXT3-2 (labeling).** A negated relation is labeled
  `not:<lemma>` instead of `<lemma>`:
  "The committee did not approve the budget." →
  `(committee)-[not:approve]->(budget)`;
  "Einstein was not a physicist." → `(Einstein)-[not:be]->(physicist)`.
  Affirmative relations are unchanged.
- **FR-EXT3-3 (scope).** Polarity marking follows spaCy's `neg`
  dependency exactly: adverbial negators are covered when the parser tags
  them as `neg` ("never" typically is: "The committee never approved the
  budget." → `(committee)-[not:approve]->(budget)`). Affixal negation
  ("impossible") and implicit negation ("deny", "fail to") remain
  affirmative — known limitation. Relations without a full triplet
  (intransitives, agent-less passives) still emit nothing, negated or not:
  "Penguins cannot fly." → no triplet (FR-EXT2-5 applies).

## 4. Graph Embedding and Similarity (FR-EMB)

- **FR-EMB-1.** `graph_to_embedding(g)` computes the arithmetic mean of the
  spaCy word vectors of all node labels (in node insertion order) followed by
  all edge labels (in edge insertion order), skipping empty labels. Each
  label is embedded as `nlp(label).vector` (float32, dimension 300 for
  `en_core_web_md`).
- **FR-EMB-2.** A graph with no embeddable labels embeds to the zero vector
  of dimension `nlp.vocab.vectors_length`.
- **FR-EMB-3.** `cosine_similarity(a, b)` returns the cosine of the angle
  between the vectors. If either vector is zero, the result is `0.0`.
  **Numerical note (DISC-006):** the prototype computed this with
  scikit-learn on float32 inputs, which can return values marginally above
  1.0 for identical vectors (observed `1.000000119209`). The production
  implementation computes in float64 with a zero-norm guard; equivalence is
  defined with absolute tolerance **1e-6**.
- **INV-EMB-1.** Production embeddings must be bit-identical to prototype
  embeddings for identical input graphs (verified via SHA-256 of the raw
  float32 bytes in the characterization suite).

## 4A. Structural Embedding — v3 (FR-EMB2)

The v3 default similarity (`WLGraphEmbedder`, ADR-0006) is a
Weisfeiler-Lehman subtree kernel over the typed, directed knowledge graph.
It is implemented as a `GraphEmbedder` returning a fixed-dimensional dense
vector, so §4 FR-EMB-3 (`cosine_similarity`, zero-norm guard) applies
unchanged.

- **FR-EMB2-1 (Refinement).** Node colors are initialized to the node
  labels (iteration 0). At each of `h` iterations (default `h = 2`), every
  node is re-colored with the string signature
  `color|IN:label1:color1,...|OUT:label1:color1,...` where each list
  contains one `edge_label:neighbor_color` entry per in-/out-edge,
  sorted lexicographically. Multi-edges contribute one entry each.
- **FR-EMB2-2 (Features).** Two feature channels:
  - **Channel W (subtree):** `{ "W:i:color" }` over every node and every
    iteration `i` in `0..h` (edge labels enter from iteration 1 via the
    signatures).
  - **Channel R (edge-endpoint roles):** for every triplet `(s, r, t)`,
    the features `"R:OUT:s:r"` and `"R:IN:t:r"`. Rationale: the intent
    transformation (FR-INT) replaces interrogatives with placeholder nodes
    (`person`, `concept`, …) that never match real entity labels
    lexically, which breaks color propagation through those nodes and
    makes pure channel-W features *tie* between a correct answer and a
    role-inverted one (`(A)-[r]->(B)` vs `(B)-[r]->(A)`). Channel R
    captures *which entity fills which role in which relation* directly
    and restores that discrimination while remaining exact and
    deterministic.
- **FR-EMB2-3 (Feature hashing).** Each feature string is mapped to a
  bucket of a `d`-dimensional float64 vector (default `d = 1024`) via
  `int.from_bytes(blake2b(feature, digest_size=8).digest()) % d`;
  the vector accumulates raw counts (no normalization, no signed hashing).
  Collisions are possible in principle and accepted as a documented
  approximation (with `d = 1024` and graphs of tens of features, the
  expected collision count is ≪ 1); the exact mapping is pinned by the v3
  golden baseline.
- **FR-EMB2-4 (Empty graph).** A graph with no nodes embeds to the zero
  vector of dimension `d` (analogous to FR-EMB-2).
- **FR-EMB2-5 (Determinism, INV-EMB2-1).** Embedding is pure and
  deterministic: identical graphs produce byte-identical vectors within
  and across processes (blake2b is stable, iteration order is node
  insertion order and does not affect the multiset). No randomness, no
  training, no model files.
- **FR-EMB2-6 (Lexical strictness).** Node labels match exactly; no
  lexical semantic tolerance (synonymy) is provided. This is an accepted
  trade-off (ADR-0006).
- **FR-EMB2-7 (Dependencies).** `WLGraphEmbedder` requires only stdlib and
  numpy; it does not use a spaCy pipeline.

## 4B. Hybrid Embedding — v4 (FR-EMB3)

The v4 default similarity (`HybridGraphEmbedder`, ADR-0007) combines the
centroid (§4) and the WL kernel (§4A) into a single `GraphEmbedder`, so
FR-EMB-3 (`cosine_similarity`, zero-norm guard) applies unchanged.

- **FR-EMB3-1 (Construction).** For a graph `g`, let `c = embed_centroid(g)`
  (§4, dimension `d_c`) and `w = embed_wl(g)` (§4A, dimension `d_w`). The
  hybrid embedding is the concatenation
  `concat(alpha * ĉ, (1 - alpha) * ŵ)` of dimension `d_c + d_w`, where
  `ĉ`/`ŵ` are the unit-normalized vectors (a zero vector normalizes to
  itself). `alpha ∈ [0, 1]`, default **0.6** (v11; was 0.5 through v10,
  see ADR-0007 amendment).
- **FR-EMB3-2 (Blend semantics).** Because the components are
  unit-normed before scaling, the cosine similarity of two hybrid
  embeddings is exactly the convex blend
  `(alpha² · cos_c + (1-alpha)² · cos_w) / (alpha² + (1-alpha)²)`
  of the two channel cosines (weights `0.36` / `0.16` at the default
  `alpha = 0.6`). Without unit-norming the implicit weight would depend
  on graph size.
- **FR-EMB3-3 (Empty graph).** A graph with no nodes embeds to the zero
  vector of dimension `d_c + d_w` (both channels are zero).
- **FR-EMB3-4 (Determinism, INV-EMB3-1).** The hybrid is deterministic iff
  both channels are: the WL channel is pure (FR-EMB2-5); the centroid
  channel is deterministic for a fixed spaCy model (INV-EMB-1). No
  randomness, no training.
- **FR-EMB3-5 (Endpoints).** `alpha = 1` ranks candidates exactly as the
  pure centroid; `alpha = 0` ranks exactly as pure WL (up to the zero
  half of the vector, which contributes nothing to the cosine).
- **FR-EMB3-6 (Complementarity, measured).** The blend is justified by
  `experiments/hybrid_benchmark.py` (ADR-0007): each channel breaks the
  other's ties in the correct direction (structure vs lexical tolerance).
  This is empirical evidence on the benchmark, not a formal guarantee.
- **FR-EMB3-7 (Dependencies).** Requires a spaCy pipeline (centroid
  channel) and numpy. `WLGraphEmbedder` remains the stdlib+numpy-only
  option (FR-EMB2-7).

## 4C. Negation Semantics in Embedding — v4.1 (FR-EMB4)

Per-channel meaning of the `not:` relation labels produced by FR-EXT3
(ADR-0008).

- **FR-EMB4-1 (centroid channel).** In `SpacyCentroidEmbedder.embed`
  (FR-EMB-1), the relation label of a negated triplet (`not:<base>`)
  contributes `−nlp(<base>).vector` instead of `+nlp(<base>).vector`.
  Node labels always contribute positively. Consequence (the accepted
  operator's defining properties): two instances of the same relation with
  equal polarity correlate positively, with opposite polarity negatively.
  Scoping is per triplet relation, not whole-graph: nodes are shared
  across triplets, so graph-level negation would leak polarity into
  unrelated relations of multi-relation sentences.
- **FR-EMB4-2 (WL channel).** `not:<lemma>` is a distinct label string,
  so negated and affirmative graphs differ in W-colors and R-role features
  without any additional mechanism. `WLGraphEmbedder` is unchanged.
- **FR-EMB4-3 (hybrid).** `HybridGraphEmbedder` inherits both channel
  semantics unchanged.
- **FR-EMB4-4 (known limitation).** Vector negation points *away* from the
  affirmed proposition, not *toward* the opposite concept ("not hot" is
  not "cold"). Antonym substitution was measured and rejected
  (ADR-0008: antonyms are embedding-neighbors, e.g.
  cos(approve, reject) = 1.00 in `en_core_web_md`).

## 5. Intent Transformation (FR-INT)

- **FR-INT-1.** `transform_query_graph(g)` maps interrogative placeholder
  nodes to ontological classes, matched against the **lowercased** node
  label:

  | placeholder | class      |
  |-------------|------------|
  | `who`       | `person`   |
  | `whom`      | `person`   |
  | `where`     | `location` |
  | `when`      | `date`     |
  | `what`      | `concept`  |

- **FR-INT-2.** A transformed node's new identifier **and** new label are
  the class name. Non-matching nodes keep their identifier and label.
- **FR-INT-3.** Every edge is re-emitted between the mapped endpoint
  identifiers with its original label, preserving insertion order.
- **FR-INT-4.** The transformation is pure: it returns a new graph and does
  not mutate the input. (The prototype printed a message per replaced node;
  production emits no print output — see DISC-003.)

## 6. Guided Decoding (FR-DEC)

`logical_beam_search_decoder` implements the semantic-guided decoding loop
(source paper §3). Given `context`, `query`, a language model and a
tokenizer:

- **FR-DEC-1 (Intent and context analysis).** Extract the query graph,
  transform it (FR-INT), and embed it (FR-EMB) → `target_embedding`.
  When `context_grounding` is true (the default), split the context into
  sentence-level evidence units and derive their text embeddings, graph
  embeddings, and triplets once per generation. Query-to-unit relevance is a
  soft distribution; no unit is discarded. These operations are not repeated
  for each candidate.
- **FR-DEC-2 (Contextual conditioning).** The prompt is constructed
  **exactly** as:

  ```
  Instructions: Read the following text and answer the question using only the information provided.\n\nText: {context}\n\nQuestion: {query}\nAnswer:
  ```

  (literal `\n` newlines; `{context}`/`{query}` interpolated verbatim).
- **FR-DEC-3 (Beam initialization).** One beam: empty token sequence, score
  `0.0`. Sequences hold only *generated* token ids; the prompt is prepended
  at inference time.
- **FR-DEC-4 (Alpha schedule).** At step `step` (0-based) of
  `max_new_tokens`:
  `progress = step / (max_new_tokens - 1)` (`1` if `max_new_tokens <= 1`);
  `alpha = alpha_start - (alpha_start - alpha_end) * progress`.
  An unset `alpha_start` or `alpha_end` (`None`) takes the default of the
  FR-DEC-10 scoring mode: `0.3` and `0.1` with local text guidance, `0.9` and
  `0.2` (the prototype's) on the graph-only path (ADR-0017).
- **FR-DEC-5 (Terminal sequences).** EOS always terminates a sequence. `!`
  terminates when decoded as its final character. `.` terminates when decoded
  as its final character **except** when it immediately follows a single digit
  that begins a decimal/version suffix (for example `2.` in `2.0`). This lets
  the following digit continue the same answer; a date such as `2024.` remains
  terminal. A newline is **not** terminal: it may delimit a paragraph or an
  enumeration inside an answer. At step 0 it remains rejected by FR-DEC-8 as a
  whitespace-only, empty start.
- **FR-DEC-6 (Finished beams).** A beam ending in a terminal sequence per
  FR-DEC-5 is carried into the candidate pool without expansion. With
  local text guidance and `rescore_finished_beams` (default), its FR-DEC-10
  score is recomputed with the alpha of the current step, so that finished
  and growing beams are compared on equal terms (ADR-0017). Otherwise, and
  always on the graph-only path, its score is frozen.
- **FR-DEC-7 (Candidate proposal).** For each living beam, the model's
  next-token logits (conditioned on prompt + generated ids) are converted to
  log-probabilities via log-softmax over the full vocabulary; the top
  `k = beam_width * candidate_pool_multiplier` token ids (descending
  log-probability; default `3 * 4 = 12`; the prototype used `beam_width`, see
  DISC-020) are examined in rank order. A token whose log-probability is more
  than `50.0` below the best one (`PROPOSAL_LOGIT_MARGIN`) is not proposed;
  this skips the numerical-floor entries used by simple adapters and test
  doubles to denote an absent proposal. **INV-DEC-1:** log-probabilities
  derive from the full-vocabulary softmax, not a renormalization over the
  top-k.
- **FR-DEC-8 (Start filter).** At step 0 only, a candidate token
  is skipped if `decoded_token.strip().lower()` is in
  `FORBIDDEN_START_WORDS` (see §6.1), or if `decoded_token.strip()` is
  empty — which covers EOS (decodes to `""`), newlines and any other
  whitespace-only token. History: up to v2.0 the escaped-repr comparison
  `decoded_token.replace("\n", "\\n").strip() == ""` was preserved from the
  prototype, letting a newline token evade the empty filter (QUIRK-002 /
  DISC-005); corrected in 2.1.0 with explicit human approval.
- **FR-DEC-9 (Candidate simulation and soft signals).** Each surviving candidate
  is appended to the beam's sequence; the hypothetical sequence is decoded to
  text (skipping special tokens); its KG is extracted and embedded. The primary
  `query_score` is text alignment between candidate and query, blended with
  graph alignment only when both graphs are nonempty. This text fallback means
  that incomplete extraction, dates, modifiers, paraphrases, and intransitive
  clauses do not collapse guidance to zero. The blend is
  `0.85 * text_alignment + 0.15 * max(0, graph_cosine)`. `text_alignment` is
  `0.40 * max(0, cosine of text embeddings) + 0.60 * content-term overlap`
  (overlap = shared terms / sqrt(product of term-set sizes)). With context
  guidance enabled,
  `context_score` is the query-relevance-weighted text alignment between the
  candidate and the evidence units. The optional `soft_support_score` is exact
  candidate-triplet support weighted by the same query-to-unit relevance, or
  `0.0` when the candidate has no triplets. Exact support is deliberately only
  a narrow structural residual: it never decides whether an answer is accepted.
  `evidence_precision_score` is containment of candidate content terms in the
  single highest-query-relevance evidence unit, blended with text alignment so
  paraphrases remain eligible (`0.70 * containment + 0.30 * text_alignment`). `incremental_novelty_score` measures whether
  the newly proposed content token is locally uncovered by that same unit;
  function words and punctuation receive zero novelty penalty. A terminal
  punctuation candidate receives `completion_score` equal to its local
  evidence precision. These are continuous rank signals, never entailment
  decisions or filters.
- **FR-DEC-10 (v9 local semantic potential).** With context guidance enabled,
  `semantic_score = query_weight * query_score + context_weight *
  context_score + triplet_support_weight * soft_support_score +
  evidence_precision_weight * evidence_precision_score +
  completion_weight * completion_score - continuation_novelty_weight *
  incremental_novelty_score`; otherwise it is
  `query_weight * query_score`. The semantic score is a potential of the
  current candidate, not a per-token reward. Let `L_t` be accumulated
  log-probability and `n` generated tokens; beam ranking is
  `alpha * (L_t / n^0.7) + (1 - alpha) * semantic_score`, with `alpha` from
  FR-DEC-4. Thus a generic context fact cannot accumulate the same semantic
  bonus on every following token. These scores guide ranking and are not a
  factual-verification claim.
  The formula above applies when a text embedder is available and
  `context_grounding` is true (the default). Otherwise (graph-only
  compatibility path: `context_grounding=False`, or a text embedder cannot be
  derived because the injected extractor exposes no spaCy pipeline) the beam
  score accumulates as in the prototype,
  `score_new = score_old + alpha * logprob(token) + (1 - alpha) * semantic_score`,
  where `query_score` is the graph cosine only. With `context_grounding=True`
  but no text embedder, `context_score` is the cosine between the candidate
  graph embedding and the context graph embedding, and `soft_support_score`
  is the fraction of candidate triplets present in the context graph; the
  evidence-precision, completion and novelty signals are then absent.
- **FR-DEC-11 (Candidate pool).** A beam contributes at most
  `beam_width * candidate_pool_multiplier` surviving candidates, in model
  rank order after filtering, to semantic reranking. The default multiplier
  is `4`; this wider finite pool allows semantic guidance to compare a
  context-completing punctuation or a grounded next token with a more fluent
  but unsupported continuation. It does not alter the final `beam_width`.
- **FR-DEC-11A (Soft evidence-token injection — v10).** When contextual text
  guidance is active and a query-selected anchor unit exists, its first token
  is appended to the initial candidate pool. Thereafter, an anchor continuation
  may be appended when either (a) a generated beam exactly matches an anchor
  tokenizer prefix, or (b) the beam's normalized content-term suffix aligns in
  order with a contiguous anchor fragment of at least two content terms. The
  latter comparison is case-insensitive and ignores punctuation, numbers, and
  a fixed standard-library function-word set; it is only a proposal mechanism,
  not a semantic or factual judgment. The injected token is the anchor token
  immediately after the matched prefix or fragment. At most one such token is
  added per beam per step. Its log-probability is the value from the same full
  LLM softmax already computed for the step; it is scored, filtered, pruned,
  and reinjected exactly like every other candidate. It is neither selected
  automatically nor assigned an invented logit.
- **FR-DEC-12 (State-space pruning / token reinjection).** All candidates
  (expanded and finished) are sorted by score descending with a **stable**
  sort; the top `beam_width` become the next beam memory. (The prototype's
  `sorted(...)` is stable; `torch.topk` tie order is unspecified — see
  DISC-009. Deterministic behavior under exact score ties is therefore
  specified as insertion order.)
- **FR-DEC-13 (Early stop).** If every selected beam ends with a stop token
  (or `max_new_tokens` is reached), decoding ends. Note: beams with an
  *empty* sequence count as unfinished.
- **FR-DEC-14 (Output).** The text of the highest-scoring beam, decoded
  with special tokens skipped.

### 6.1 Forbidden start words

Exact set (lowercase matching, applied to the stripped, lowercased token):

```
what why how who where when which
is are was were do did does
would will have has had should could can may might
and
```

### 6.2 Decoder configuration defaults

| parameter        | default |
|------------------|---------|
| `beam_width`     | 3       |
| `max_new_tokens` | 30      |
| `alpha_start`    | `None`: 0.3 with text guidance, 0.9 graph-only |
| `alpha_end`      | `None`: 0.1 with text guidance, 0.2 graph-only |
| `context_grounding` | `true` (v8 semantic context signal) |
| `query_weight` | 0.50 |
| `context_weight` | 0.25 |
| `triplet_support_weight` | 0.05 |
| `evidence_precision_weight` | 0.20 |
| `completion_weight` | 0.15 |
| `continuation_novelty_weight` | 0.15 |
| `candidate_pool_multiplier` | 4 |
| `evidence_token_injection` | `true` |
| `no_repeat_ngram_size` | 3 |
| `rescore_finished_beams` | `true` |

### 6.3 Soft contextual guidance — v8 (FR-DEC2)

v8 intentionally replaces the v6/v7 hard evidence filter with semantic guided
decoding. Context is a second semantic reference, not a proof oracle. It
improves topical coherence and can softly reward extractable overlap, but does
not verify facts and never creates an artificial refusal.

- **FR-DEC2-1 (Context representation).** Context evidence units, their text
  and graph representations, and their triplet sets are each produced once
  before beam expansion when `context_grounding` is true.
- **FR-DEC2-2 (Soft triplet support).** Exact triplet overlap is measured only
  against query-relevant evidence units as in FR-DEC-9, but it is a
  configurable residual bonus or penalty only through `triplet_support_weight`;
  there is no exact-match acceptance condition.
- **FR-DEC2-3 (No evidence filtering).** Unsupported, partially extracted,
  paraphrased, synonymic, differently modified, and temporally different
  candidates remain eligible. No candidate is removed because of context
  support, and no final beam is rechecked or replaced for evidence support.
- **FR-DEC2-4 (Soft-topic drift).** The query and local-context similarities in
  FR-DEC-10 softly penalize continuations that drift from both references. A
  context-related continuation that does not answer the query is compared to
  the evidence relevant to that query, rather than to the entire document, and
  can therefore lose without being filtered.
- **FR-DEC2-5 (Weights and compatibility).** `query_weight`, `context_weight`,
`triplet_support_weight`, and `evidence_precision_weight` are independently
finite and in `[0, 1]`; their defaults are conservative and sum to one.
`completion_weight` and `continuation_novelty_weight` are independently
finite and in `[0, 1]`; they are rank adjustments and are not acceptance
thresholds.
`candidate_pool_multiplier` is a positive integer. Setting
`context_grounding=False` omits context and support signals without
introducing a filter. The obsolete `require_context_support` option is not
part of the v8 API.

- **FR-DEC2-6 (Soft local precision).** Evidence precision in FR-DEC-9 uses
  ordinary, lightly inflection-normalized content tokens and text embeddings,
  not an exact graph schema.
  It rewards a candidate whose terms are locally covered by a query-relevant
  chunk and softly lowers the rank of an otherwise relevant candidate that
  continues with unsupported specifics. Synonyms, paraphrases, unextracted
  modifiers, and temporally different claims remain candidates; no score
  threshold is an acceptance test.

- **FR-DEC2-7 (Soft completion and incremental novelty — v9).** The
  highest-query-relevance evidence unit is a local semantic anchor for each
  candidate. If a candidate ends with a terminal sequence per FR-DEC-5, its
  evidence precision contributes a positive completion score. A candidate
  that adds a non-function content token receives a novelty penalty in
  proportion to that token's missing local coverage. These terms can prefer a
  concise grounded completion over a fluent unsupported tail, but never make
  either continuation ineligible.

- **FR-DEC2-8 (Evidence candidates — v10).** Evidence-token injection expands
  the finite candidate pool, not the prompt and not the set of accepted
  answers. It can follow either an exact token prefix or a lightweight ordered
  content-fragment alignment, so a response such as "Cybersecurity Framework
  2.0 provides" can propose the anchor continuation "guidance" without
  requiring the anchor sentence's opening words. It provides a grounded
  continuation that a small frozen LLM might rank below its top-k, while
  preserving that model's actual token likelihood. Disabling
  `evidence_token_injection` restores the ordinary v9 proposal pool.

### 6.3A General answer progress — v10 (ADR-0016)

**FR-DEC2-9/10/11 (General answer progress, ADR-0016).** These clauses
supersede precision-only completion and token-piece novelty above. Query-unit
relevance blends 80% IDF-weighted query content coverage with 20% nonnegative
embedding cosine; term weight = log((N+1)/(df+1))² + 1e-6, local to context
units. Raw relevances are converted to the soft distribution of FR-DEC-1 by a
softmax with scale 6 (`SOFTMAX_SCALE`) over the max-shifted values. Squaring downweights subjects repeated across most context units.
The text-guided query score blends its existing value equally with answer
coverage: recall over normalized evidence terms absent from the query (all
terms if this residual is empty), divided by content redundancy (occurrences
over unique terms). Completion equals precision times answer coverage.
Novelty compares the decoded candidate's last word to evidence word prefixes;
punctuation and function words have zero novelty. Injection aligns decoded
normalized word spans mapped back to token offsets, independent of BPE splits.
All changes are soft rank/proposal signals, without case-specific rules.
Graph-only compatibility and API alpha schedules remain unchanged; public
demos default to alpha 0.3 to 0.1 to preserve a fluency contribution.
Lightweight content normalization removes a final silent `e` after plural or
past-tense stripping, so `update`/`updated` and `provide`/`provided` share an
anchor; raw function words are excluded before normalization.
When the text embedder offers `query_focus`, verbs receive a threefold soft
retrieval weight; this uses POS tags, never dependency patterns or an acceptance
condition. Providers without this optional capability use uniform term weights.
Fragment injection may also advance a single uniquely occurring anchor content
word after the branch has at least two content words. Numeric query modifiers
can be ignored when absent from the anchor.

### 6.4 Repetition guard — v6 (FR-DEC3)

- **FR-DEC3-1 (n-gram rejection).** Before simulation, a candidate is
  discarded when appending its token would repeat any contiguous generated
  token-id n-gram of length `no_repeat_ngram_size` already present in that
  beam. The default is `3`. Prompt tokens are not considered.
- **FR-DEC3-2 (scope).** The guard is deterministic and operates on token ids,
  not decoded text. It prevents degenerate continuation loops but does not
  guarantee non-repetitive natural language.

## 7. Public API (NFR-API)

- **NFR-API-1.** The public API is exactly the names re-exported from
  `vextor.__init__` (see `src/vextor/__init__.py` docstring). Everything else
  is internal.
- **NFR-API-2.** The core depends only on `numpy` and `spacy` at runtime.
  Hugging Face `transformers`/`torch` support is an optional extra
  (`vextor[huggingface]`) implemented as an adapter, never imported by the
  core.
- **NFR-API-3.** Integrations program against two protocols:
  - `Tokenizer`: `encode(text) -> list[int]`, `decode(ids) -> str`,
    `eos_token_id -> int`.
  - `LanguageModel`: `next_token_logits(input_ids) -> Sequence[float]`,
    returning one logit per vocabulary entry.
- **NFR-API-4.** The library never prints to stdout/stderr. Diagnostics go
  through the `logging` module (`vextor` logger); per-step decoder
  observability is available via an opt-in trace structure on the result.
- **NFR-API-5.** No global mutable state: spaCy models are instance state of
  `SpacyGraphExtractor` / `SpacyCentroidEmbedder` (dependency-injectable).
- **NFR-API-6 (out-of-core integrations).** Integrations that expose veXtor
  artifacts to other systems live in separate packages under `src/` and
  import only the names re-exported by `vextor.__init__`. They must not
  modify, subclass or monkeypatch decoder, extractor, embedder or graph
  behavior, and must not add a runtime dependency to the core. The first such
  package is `vextor_nexis` (`src/vextor_nexis/`), which projects a
  `KnowledgeGraph` onto the NeXis graph-viewer JSON contract
  (`graph_view`, `build_export`, `write_export`, `query_graph`,
  `context_graph`) and ships the `vextor-nexis` console script. Its output is
  a read-only projection: no decoding is performed and no evidence is
  synthesized.
- **NFR-API-7 (model-agnostic loading).** The Hugging Face backend exposes
  `load_causal_lm(model_id="gpt2", device=None, *, pad_token=None)` in
  `vextor.backends.huggingface`, which loads any `transformers` causal LM
  through `AutoTokenizer` / `AutoModelForCausalLM` and returns the
  `(HuggingFaceModel, HuggingFaceTokenizerAdapter)` pair consumed by
  `VextorDecoder`. When the tokenizer defines no pad token, one is added
  (`pad_token`, else the EOS token, else `"[PAD]"`) and the embeddings are
  resized to match. `load_gpt2(device=None)` is retained as the pinned
  prototype path (model `gpt2`, `[PAD]` token, embedding resize) and is not
  reimplemented in terms of the generic loader. Model selection never
  changes decoding semantics: the decoder consumes only NFR-API-3.

## 8. Error Semantics (ERR)

- **ERR-1.** Invalid decoder configuration (`beam_width < 1`,
  `max_new_tokens < 1`, non-finite or out-of-range alphas or
  semantic-signal weights, `no_repeat_ngram_size < 2`, or
  `candidate_pool_multiplier < 1`) raises
  `vextor.ConfigurationError` (a `ValueError`) before any model call.
- **ERR-2.** A tokenizer that yields an empty encoding for `"."` or `"!"`, or
  whose `encode`/`decode` violate the documented contract, raises
  `vextor.TokenizerContractError`.
- **ERR-3.** A model returning a logits vector of length 0 raises
  `vextor.ModelContractError`.
- **ERR-4.** Library exceptions derive from `vextor.VextorError`. The
  library never calls `sys.exit` and never swallows exceptions silently.
- **ERR-5.** If no candidate survives the step-0 filters (beam collapse),
  decoding raises `vextor.DecodingError`. (The prototype fails with a bare
  `IndexError`; production raises a descriptive exception — DISC-014.)

## 9. Non-Functional Requirements (NFR)

- **NFR-1 (Determinism).** Given a deterministic language model, decoding is
  fully deterministic: same inputs → same output text.
- **NFR-2 (Typing).** All public functions and methods are fully type
  annotated; the package ships a `py.typed` marker and passes `mypy --strict`
  on first-party code.
- **NFR-3 (Framework independence).** The decoding core performs no
  framework-specific tensor operations; it consumes plain Python sequences
  (NFR-API-3).
- **NFR-4 (Performance envelope).** Per generated token the decoder performs
  at most `beam_width` model forward passes and at most `beam_width^2 *
  (candidate_pool_multiplier + 1)` candidate simulations (extraction + embedding).
  No unbounded loops:
  generation is capped by `max_new_tokens`.
- **NFR-5 (Reproducibility).** Runtime dependencies are version-bounded in
  `pyproject.toml`; the characterization suite pins behavior to
  `en_core_web_md` 3.8.x (the version used by the prototype).
- **NFR-6 (Resource locality).** The core performs no network access and no
  filesystem access outside explicit user-provided paths (spaCy model loading
  excepted).

## 10. Security Requirements (SEC)

- **SEC-1.** All user-supplied text (context, query, labels) is treated as
  inert data: it is parsed and embedded, never evaluated, executed, or
  interpolated into shell commands or file paths.
- **SEC-2.** No deserialization of untrusted artifacts: the library uses no
  `pickle`, `eval`, `exec`, or dynamic imports of user-controlled names.
- **SEC-3.** No credentials are required, read, or logged. Environment
  variables are not read by the core.
- **SEC-4.** Prompt construction (FR-DEC-2) is plain string interpolation
  into an LLM prompt; veXtor does not claim prompt-injection resistance of
  the downstream model. This trust boundary is documented in `SECURITY.md`.
- **SEC-5.** Resource bounds: `beam_width` and `max_new_tokens` are bounded
  by configuration validation (ERR-1) and documented computational envelope
  (NFR-4); callers embedding veXtor in services should impose their own
  request-size limits (documented in `SECURITY.md`).
- **SEC-6.** Logging never includes credentials; trace content is bounded by
  `beam_width * max_new_tokens` entries and contains only generated text and
  scores.

## 11. Behavioral Invariants (INV)

Refactoring must not silently change:

- **INV-1.** The set and order of triplets produced by extraction for any
  input (FR-EXT, golden-master tested).
- **INV-2.** Graph embeddings bit-for-bit (FR-EMB-1, INV-EMB-1).
- **INV-3.** The exact prompt template (FR-DEC-2).
- **INV-4.** The alpha schedule and the selected soft scoring formula
  (FR-DEC-4, FR-DEC-10, FR-DEC2-4) are applied exactly. No context-support
  condition may remove an otherwise valid beam.
- **INV-5.** Beam pruning semantics, including finished-beam carry-over,
  stable ordering, and the step-0 filter quirks (FR-DEC-6/8/11/12).
- **INV-6.** Similarity values within absolute tolerance 1e-6 (FR-EMB-3).

## 12. Traceability

The requirement → implementation → test mapping is maintained in
[traceability.md](traceability.md). Documentation/prototype conflicts are
registered in [discrepancies.md](discrepancies.md).
