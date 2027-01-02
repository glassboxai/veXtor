# veXtor — Architecture and Internals

This document explains, end to end, how veXtor turns a frozen language model
into a semantically guided decoder. It is the narrative companion to the
normative specification (`docs/specification/SPEC.md`): where the two
disagree, the specification wins and this document is the bug.

- **Version:** 11.1.0
- **License:** AGPL-3.0-or-later
- **Audience:** contributors, integrators writing a backend, reviewers
  auditing behavior.

---

## 1. What veXtor is

veXtor is an **inference-time semantic governor**. It never trains, never
fine-tunes and never touches model weights. It wraps a frozen autoregressive
model and changes *which* of the model's own candidate continuations survive
each decoding step.

Three ideas compose:

1. **The prompt defines the search space.** The context is injected through a
   fixed template, so the model can only talk about what it was given.
2. **The graph score ranks the branches.** Each candidate continuation is
   parsed into a knowledge graph and compared, structurally, with the graph
   of the *question's intent*.
3. **The beam memory is rewritten.** The surviving sequences replace the beam
   state, so the next forward pass conditions on semantically selected
   antecedents rather than on raw likelihood winners (*token reinjection*).

The consequence, and the limit: veXtor can only choose among tokens the model
already proposes. It reshapes *structure*, not knowledge.

---

## 2. Module map

`src/vextor/` is framework-independent: it imports only `numpy`, `spacy` and
the standard library. Every LLM framework lives behind an optional extra in
`src/vextor/backends/`. A separate out-of-core package, `src/vextor_nexis/`
(NeXis graph-viewer JSON export, SPEC NFR-API-6), imports only the public
`vextor` API and is not part of the diagram below.

```mermaid
graph TD
    subgraph core["src/vextor — core (numpy + spacy + stdlib)"]
        INIT["__init__.py<br/>public API surface"]
        GRAPH["graph.py<br/>KnowledgeGraph, Triplet<br/>EMPTY_GRAPH_MARKER, NEGATION_PREFIX"]
        EXT["extraction.py<br/>RobustSpacyGraphExtractor (v2 default)<br/>SpacyGraphExtractor (v1 legacy)"]
        INTENT["intent.py<br/>transform_query_graph<br/>PLACEHOLDER_MAP, FORBIDDEN_START_WORDS"]
        EMB["embedding.py<br/>HybridGraphEmbedder (v4 default)<br/>WLGraphEmbedder (v3)<br/>SpacyCentroidEmbedder (v1/v2)"]
        TEXT["text_semantics.py<br/>SpacyTextSemanticEmbedder<br/>alignment, coverage, novelty"]
        DEC["decoding.py<br/>VextorDecoder, DecoderConfig<br/>LanguageModel, Tokenizer protocols"]
        EXC["exceptions.py<br/>VextorError hierarchy"]
    end

    subgraph backends["src/vextor/backends — optional extras"]
        HF["huggingface.py<br/>vextor[huggingface]"]
    end

    INIT --> DEC
    INIT --> EXT
    INIT --> EMB
    INIT --> INTENT
    INIT --> GRAPH
    INIT --> EXC
    DEC --> EXT
    DEC --> EMB
    DEC --> INTENT
    DEC --> TEXT
    DEC --> GRAPH
    DEC --> EXC
    TEXT --> EMB
    EXT --> GRAPH
    EMB --> GRAPH
    EMB --> EXT
    INTENT --> GRAPH
    HF --> DEC
```

Dependency rule: arrows point *down* the stack. `graph.py` depends on
nothing; `decoding.py` depends on everything; `backends/` depends on
`decoding.py` and on a third-party framework, never the reverse.

---

## 3. End-to-end pipeline

```mermaid
flowchart TD
    A["context + query"] --> B["build_prompt<br/>PROMPT_TEMPLATE"]
    A --> C["extract query graph"]
    C --> D["transform_query_graph<br/>who → person, what → concept"]
    D --> E["embed target graph<br/>HybridGraphEmbedder"]
    A --> F["context grounding<br/>sentence units + relevance softmax"]

    B --> G["step loop<br/>t = 0 .. max_new_tokens-1"]
    E --> G
    F --> G

    G --> H["model.next_token_logits<br/>per beam"]
    H --> I["top-k proposals<br/>beam_width × candidate_pool_multiplier"]
    I --> J{"step-0 filters<br/>forbidden start word<br/>empty token"}
    J -->|filtered| K["discard candidate"]
    J -->|kept| L["simulate: append token"]
    L --> M["extract hypothetical graph<br/>embed → cosine vs target"]
    M --> N["semantic score<br/>query + context + evidence"]
    N --> O["hybrid score<br/>α·logprob + (1−α)·semantic"]
    O --> P["prune to beam_width<br/>stable sort"]
    P --> Q{"all beams terminal?"}
    Q -->|no| G
    Q -->|yes| R["decode best beam"]
    P -->|loop exhausted| R
    R --> S["GenerationResult<br/>text + optional trace"]
```

---

## 4. Stage 1 — Knowledge-graph extraction

`extraction.py` converts a sentence into a `KnowledgeGraph`: a set of
`Triplet(source, target, label)` plus the node set (insertion-ordered; one
edge per ordered `(source, target)` pair).

```mermaid
classDiagram
    class Triplet {
        +str source
        +str target
        +str label
    }
    class KnowledgeGraph {
        +tuple~str~ nodes
        +tuple~Triplet~ triplets
        +int number_of_edges
        +add_node(label)
        +add_edge(source, target, label)
    }
    KnowledgeGraph "1" o-- "*" Triplet
```

### 4.1 Two extractors, one contract

| Extractor | Version | Status | Behavior |
|---|---|---|---|
| `RobustSpacyGraphExtractor` | v2 | **default** | SVO, agentive passive, root copulas, clausal-complement raising, do-support repair, compound-expanded labels, negation marking |
| `SpacyGraphExtractor` | v1 | legacy, pinned | SVO + passive + an attribute pattern that never fires on root copulas; DISC-001 (root copulas → empty graph) and DISC-012 (do-support questions → empty graph) are *pinned quirks*, not bugs |

Both satisfy the `GraphExtractor` protocol (`extract(text) -> KnowledgeGraph`),
so they are interchangeable at the decoder boundary.

### 4.2 Extraction flow (v2)

```mermaid
flowchart LR
    T["text"] --> N["spaCy pipeline<br/>en_core_web_md"]
    N --> S["token loop"]
    S --> V{"token.pos_ == VERB<br/>and has subject?"}
    V -->|yes| SVO["emit (subject)-[lemma]->(object)"]
    V -->|no| CP{"root copula?<br/>X is a Y"}
    CP -->|yes| COP["emit (X)-[be]->(Y)"]
    CP -->|no| CC{"clausal complement?<br/>raising"}
    CC -->|yes| RAISE["raise inner subject/object"]
    CC -->|no| SKIP["no triplet"]
    SVO --> NEG{"neg dependent?"}
    COP --> NEG
    RAISE --> NEG
    NEG -->|yes| MARK["label = not:lemma"]
    NEG -->|no| KEEP["label = lemma"]
    MARK --> OUT["KnowledgeGraph"]
    KEEP --> OUT
```

### 4.3 Negation marking (v4.1, ADR-0008)

A relation whose head verb carries a `neg` dependent is labeled
`not:<lemma>`, using the shared constant `NEGATION_PREFIX` from `graph.py`:

```
"The committee did not approve the budget."
  → (committee)-[not:approve]->(budget)
```

Scope is exactly what spaCy tags as `neg` (including `n't`, usually
`never`). Affixal negation ("impossible") and implicit negation ("deny",
"fail to") stay affirmative. This is a documented limitation, not a silent
one.

---

## 5. Stage 2 — Intent transformation

A question's graph is not the answer's graph: `Who invented X?` extracts as
`(who)-[invent]->(X)`, while a correct answer extracts as
`(Kaelen Voss)-[invent]->(X)`. `intent.py` rewrites the interrogative
placeholder into an ontological class so the two become comparable.

```mermaid
flowchart LR
    Q["query graph<br/>(who)-[invent]->(engine)"] --> M["PLACEHOLDER_MAP lookup"]
    M --> R["target graph<br/>(person)-[invent]->(engine)"]
```

`PLACEHOLDER_MAP` is spec-pinned (SPEC FR-INT-1): `who/whom → person`,
`what → concept`, `where → location`, `when → date`. There is no entry for
`why` or `how`. `FORBIDDEN_START_WORDS` (also spec-pinned) lists the tokens
that may not open an answer.

---

## 6. Stage 3 — Graph embedding

Three embedders implement one protocol, `embed(graph) -> np.ndarray`, and one
similarity function, `cosine_similarity` (zero-norm safe).

```mermaid
classDiagram
    class GraphEmbedder {
        <<protocol>>
        +embed(graph) ndarray
    }
    class SpacyCentroidEmbedder {
        +Language nlp
        +embed(graph) ndarray
    }
    class WLGraphEmbedder {
        +int dimensions
        +int iterations
        +embed(graph) ndarray
    }
    class HybridGraphEmbedder {
        +float alpha
        +Language nlp
        +embed(graph) ndarray
    }
    GraphEmbedder <|.. SpacyCentroidEmbedder
    GraphEmbedder <|.. WLGraphEmbedder
    GraphEmbedder <|.. HybridGraphEmbedder
    HybridGraphEmbedder *-- SpacyCentroidEmbedder
    HybridGraphEmbedder *-- WLGraphEmbedder
```

### 6.1 Centroid channel (v1/v2 baseline)

Average of the spaCy word vectors of the graph's node and relation labels,
dimension `d_c = 300` for `en_core_web_md`. Lexically tolerant (synonyms
score high), structurally blind (role inversion is invisible).

### 6.2 Weisfeiler-Lehman channel (v3)

Deterministic structural kernel: initial colors from node/edge labels, then
`iterations` refinement rounds, each hashed into a fixed-width vector with
`blake2b` (`HASH_DIGEST_BYTES = 8`) and `DEFAULT_WL_DIMENSIONS = 1024`
buckets. Role-sensitive and lexically strict: `(a)-[r]->(b)` and
`(b)-[r]->(a)` differ, but "engine" and "Quantum-Flux Engine" share nothing.
Pure numpy + stdlib, no spaCy.

### 6.3 Hybrid channel (v4 default, ADR-0007)

```mermaid
flowchart LR
    G["graph"] --> C["centroid<br/>c"]
    G --> W["WL kernel<br/>w"]
    C --> CN["ĉ = c / ‖c‖"]
    W --> WN["ŵ = w / ‖w‖"]
    CN --> CAT["concat(α·ĉ, (1−α)·ŵ)"]
    WN --> CAT
    CAT --> E["embedding, dim d_c + d_w"]
```

Because both halves are unit-normed *before* scaling, the cosine of two
hybrid embeddings is exactly the convex blend of the two channel cosines:

```
cos_hybrid = (α²·cos_c + (1−α)²·cos_w) / (α² + (1−α)²)
```

With the default `α = 0.6` the weights are `0.36 / 0.16`, i.e. **69 % centroid
/ 31 % WL**. `α = 0.5` (equal weights) remains available and is what the
level-1 similarity benchmark in `experiments/hybrid_benchmark.py` reports.
The default moved from 0.5 to 0.6 in v11 (ADR-0007 amendment) because the
decoder-level early-exit-decoy contract failed by 0.003 at equal weights.

An empty graph embeds to the zero vector of dimension `d_c + d_w`.

---

## 7. Stage 4 — Guided decoding

`VextorDecoder.generate(context, query, config)` is the whole loop. It is
deterministic for a deterministic model.

### 7.1 Sequence of one step

```mermaid
sequenceDiagram
    autonumber
    participant D as VextorDecoder
    participant M as LanguageModel
    participant X as GraphExtractor
    participant E as GraphEmbedder

    D->>D: α = α_start − (α_start − α_end)·progress
    loop each active beam
        D->>M: next_token_logits(prompt + beam)
        M-->>D: logits (full vocabulary)
        D->>D: softmax, top-k proposals
        loop each proposal
            D->>D: step-0 filters, n-gram repetition check
            D->>X: extract(hypothetical text)
            X-->>D: hypothetical graph
            D->>E: embed(hypothetical graph)
            E-->>D: vector
            D->>D: cosine vs target, semantic score, hybrid score
        end
    end
    D->>D: stable sort, keep beam_width
    D->>D: reinject beams as next state
```

### 7.2 Scoring

Two formulas coexist. The text path is used only when `context_grounding=True`
**and** a text embedder is available (by default one is derived from the
extractor's spaCy pipeline).

**Text path** (default):

```
L_t      = Σ log p(token_i)                       cumulative log-likelihood
llm_norm = L_t / n^0.7                            LLM_LENGTH_EXPONENT
semantic = w_q·query + w_c·context + w_t·triplet
         + w_e·evidence_precision + w_comp·completion
         − w_n·novelty
score    = α·llm_norm + (1−α)·semantic
```

**Graph-only path** (`context_grounding=False`, or no text embedder, e.g.
injected test doubles whose extractor exposes no `nlp`):

```
score = previous_score + α·log p(token) + (1−α)·semantic
semantic = w_q·cos_graph                          (context_grounding=False)
         + w_c·cos(context graph) + w_t·triplet   (grounding, no text embedder)
```

The graph-only path is pinned by `tests/characterization/prototype_reference.py`
and must not be unified with the text path: doing so changes two pinned
characterization outcomes.

The `query` term is `text_alignment` alone when either graph is empty, and a
blend when both graphs are non-empty:

```
query = 0.85·text_alignment + 0.15·max(0, cos_graph)
```

and, when an anchor evidence unit exists, it is re-blended with coverage:

```
query = 0.5·query + 0.5·coverage
```

### 7.3 Alpha schedule

```mermaid
flowchart LR
    S["step 0"] -->|"α = α_start = 0.3"| A["likelihood weighs most"]
    A --> B["α decays linearly"]
    B -->|"last step: α = α_end = 0.1"| C["semantics dominate"]
```

`α = α_start − (α_start − α_end) · progress`, where `progress` is the
fraction of the token budget consumed. Early tokens stay fluent; late tokens
are pulled toward the query's structure. The values shown are the defaults
with text guidance; graph-only scoring defaults to 0.9 → 0.2, as the prototype.

A finished beam is not expanded, but with text guidance its score is
recomputed at every step with the current `α` (`rescore_finished_beams`).
Without this, a beam that keeps growing would gain an advantage only because
`α` falls (ADR-0017).

### 7.4 Filters and pruning

| Filter | When | Effect |
|---|---|---|
| `forbidden_start_word` | step 0 only | candidate discarded (SPEC FR-DEC-8) |
| `empty_token` | step 0 only | whitespace-only candidate (including EOS, which decodes to `""`) discarded |
| `repeated_ngram` | every step | candidate repeating the last `no_repeat_ngram_size` tokens discarded |

Surviving candidates are sorted by score with a **stable** sort and truncated
to `beam_width`. Stability matters: ties resolve by proposal order, which is
what makes the pinned goldens reproducible.

### 7.5 Early stop and exhaustion

A beam counts as finished when it is empty or ends in a stop token. When
*every* beam is finished the loop breaks. If no candidate survives step 0,
production raises `DecodingError` with a descriptive message where the
prototype raised a bare `IndexError` (DISC-014, SPEC ERR-5).

### 7.6 Token reinjection

The surviving sequences *are* the next beam state: the model's next forward
pass is conditioned on them. This is the mechanism the paper calls token
reinjection, and it is why veXtor's effect compounds across steps instead of
being a one-shot rerank.

---

## 8. Context grounding (v10)

When `context_grounding=True`, the context is decomposed into sentence units
*before* the loop, so no per-candidate parsing of the context is needed.

```mermaid
flowchart TD
    C["context"] --> U["units: sentences"]
    U --> UE["embed each unit"]
    U --> UG["extract each unit's triplets"]
    Q["query"] --> QE["embed query"]
    UE --> REL["query_evidence_relevance<br/>0.8·term weight + 0.2·cosine"]
    QE --> REL
    REL --> SM["softmax (scale 6) → relevance weights"]
    SM --> EU["evidence units"]
    EU --> AN["anchor unit = argmax relevance"]
    AN --> TK["anchor token ids<br/>for reinjection"]
```

Each unit carries `(text, embedding, triplets, relevance)`. The anchor unit is
the highest-relevance sentence; it supplies coverage, evidence precision,
completion and novelty signals, and its tokens can be injected as candidates
so the decoder can reach a fact the model under-weights.

`context_grounding=False` disables all of it: no context signal is computed
and only the graph query similarity is used (graph-only path, §7.2). The
graph-level context signals (`cosine` to the whole context graph plus
exact-triplet support) are used only when grounding is on but no text
embedder is available.

---

## 9. Integration protocols

The core knows nothing about transformers. Two `runtime_checkable` protocols
define the boundary:

```mermaid
classDiagram
    class LanguageModel {
        <<protocol>>
        +next_token_logits(input_ids) Sequence~float~
    }
    class Tokenizer {
        <<protocol>>
        +int eos_token_id
        +encode(text) list~int~
        +decode(token_ids) str
    }
    class VextorDecoder {
        +generate(context, query, config) GenerationResult
        +build_prompt(context, query) str
    }
    VextorDecoder --> LanguageModel
    VextorDecoder --> Tokenizer
```

Contract details that bite:

- `next_token_logits` must return **one logit per vocabulary entry**; a
  truncated top-k list raises `ModelContractError` (SPEC ERR-3).
- `decode` must skip special tokens, matching the prototype's
  `skip_special_tokens=True`.
- `encode` must return at least one id for `"."` and `"!"`; the decoder
  checks this at construction and raises `TokenizerContractError` otherwise
  (SPEC ERR-2). Single-character inputs such as `"\n"` should also work.
- An Ollama-style text-generation API cannot serve as a backend: it returns
  text, not full next-token logits.

The reference adapter is `vextor/backends/huggingface.py`
(`vextor[huggingface]`, torch + transformers).

---

## 10. Configuration reference

`DecoderConfig` is frozen and validated in `__post_init__` before any model
call (SPEC ERR-1). Every default is a named module constant.

| Field | Default | Constant | Meaning |
|---|---|---|---|
| `beam_width` | 3 | `DEFAULT_BEAM_WIDTH` | beams kept per step |
| `max_new_tokens` | 30 | `DEFAULT_MAX_NEW_TOKENS` | generation budget |
| `alpha_start` | `None` → 0.3 (graph-only: 0.9) | `DEFAULT_ALPHA_START`, `GRAPH_ONLY_ALPHA_START` | likelihood weight at step 0 |
| `alpha_end` | `None` → 0.1 (graph-only: 0.2) | `DEFAULT_ALPHA_END`, `GRAPH_ONLY_ALPHA_END` | likelihood weight at the last step |
| `query_weight` | 0.50 | `DEFAULT_QUERY_WEIGHT` | query-alignment weight |
| `context_weight` | 0.25 | `DEFAULT_CONTEXT_WEIGHT` | context-alignment weight |
| `triplet_support_weight` | 0.05 | `DEFAULT_TRIPLET_SUPPORT_WEIGHT` | exact-triplet support weight |
| `evidence_precision_weight` | 0.20 | `DEFAULT_EVIDENCE_PRECISION_WEIGHT` | evidence precision weight |
| `completion_weight` | 0.15 | `DEFAULT_COMPLETION_WEIGHT` | completion weight |
| `continuation_novelty_weight` | 0.15 | `DEFAULT_CONTINUATION_NOVELTY_WEIGHT` | novelty penalty |
| `candidate_pool_multiplier` | 4 | `DEFAULT_CANDIDATE_POOL_MULTIPLIER` | proposals per beam |
| `no_repeat_ngram_size` | 3 | `DEFAULT_NO_REPEAT_NGRAM_SIZE` | repetition window |
| `rescore_finished_beams` | `True` | — | rank finished beams with the current alpha (text guidance only) |
| `context_grounding` | `True` | — | enable evidence units |
| `evidence_token_injection` | `True` | — | allow anchor-token injection |
| `collect_trace` | `False` | — | record `StepTrace` per step |

Embedding defaults: `DEFAULT_HYBRID_ALPHA = 0.6`,
`DEFAULT_WL_DIMENSIONS = 1024`, `DEFAULT_WL_ITERATIONS = 2`.

---

## 11. Determinism and invariants

```mermaid
flowchart LR
    A["same context, query, config"] --> B["same target graph"]
    B --> C["same embeddings"]
    C --> D["same scores"]
    D --> E["same beams (stable sort)"]
    E --> F["same text"]
```

Determinism holds iff the model, the tokenizer and the spaCy model are fixed.
No randomness, no sampling, no training anywhere in the pipeline.

Invariants worth knowing before changing anything:

1. `PROMPT_TEMPLATE`, `EMPTY_GRAPH_MARKER` (`"[Grafo Vacío]"`),
   `FORBIDDEN_START_WORDS` and `PLACEHOLDER_MAP` are spec-pinned strings.
2. The core imports only `numpy`, `spacy` and the standard library.
3. `_bootstrap/` is immutable reference material; the package never imports it.
4. The graph-only scoring path is pinned by the prototype reference decoder.
5. Characterization chains pin their own embedder: `golden.json` (v1),
   `golden_v2.json`, `golden_v3.json` (WL), `golden_v4.json` (hybrid).

---

## 12. Test topology

```mermaid
graph TD
    U["tests/unit<br/>fast, isolated"] --> C["tests/characterization<br/>golden masters + prototype reference"]
    C --> I["tests/integration<br/>decoder-level contracts"]
    I --> E["tests/e2e<br/>real GPT-2 equivalence (slow)"]
    H["tests/helpers<br/>scripted LM + tokenizer"] --> U
    H --> I
```

| Suite | Command | Pins |
|---|---|---|
| unit | `pytest tests/unit` | module contracts, config validation |
| characterization | `pytest tests/characterization` | exact prototype behavior via goldens |
| integration | `pytest tests/integration` | decoder-level scenario contracts |
| e2e | `pytest tests/e2e -m slow` | real GPT-2 equivalence (needs the extra) |

Re-recording a golden is a deliberate, documented act:
`python tests/characterization/record_golden_v4.py`. Never weaken an
assertion to make code pass.

---

## 13. Extension points

| You want to… | Do this | Do not |
|---|---|---|
| use another LLM | implement `LanguageModel` + `Tokenizer` | import a framework into the core |
| change extraction | implement `GraphExtractor` | edit a pinned quirk of the v1 extractor |
| change similarity | implement `GraphEmbedder` | change `cosine_similarity` semantics |
| change ranking | subclass or wrap `VextorDecoder` | edit the pinned graph-only formula |
| add a demo | put it under `examples/` | make the package import it |

---

## 14. Known limitations

- **Extraction recall.** P=0.864 / R=0.760 / F1=0.809 on the held-out corpus
  (v1: 0.667/0.480/0.558). Out of scope: verb/attribute coordination,
  relative clauses, spaCy misparses, `amod` adjectives in node labels.
- **Guidance is reranking.** Only tokens the model proposes can be selected.
- **Cost.** Up to `beam_width` forward passes and up to
  `beam_width²·(candidate_pool_multiplier + 1)` parse+embed cycles per
  generated token (SPEC NFR-4).
- **Similarity is a measured blend, not a guarantee.** The complementarity of
  the two channels is empirical (ADR-0007), measured on a benchmark.
- **English only** at extraction (`en_core_web_md`); the WL channel is
  language-agnostic.
- **Small-model fragility.** At GPT-2 scale, step-0 ranking can be decided by
  fractions of a score unit (DISC-015).

---

## 15. Related documents

| Document | Content |
|---|---|
| `docs/specification/SPEC.md` | normative behavior, requirement IDs |
| `docs/specification/discrepancies.md` | DISC-* register (doc vs prototype) |
| `docs/specification/traceability.md` | requirement → implementation → test |
| `docs/adr/` | architecture decision records |
| `CONTRIBUTING.md` | workflow, quality gates |
| `SECURITY.md` | trust boundaries |
