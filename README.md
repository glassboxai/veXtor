<p align="center">
  <img src="assets/vextor-logo.png?v=2"
       alt="veXtor Logo"
       width="180">
</p>

<h1 align="center">veXtor</h1>

<p align="center">
  Controls the semantic flow of LLMs
</p>


![Status: Under Active Development](https://img.shields.io/badge/Status-Under%20Active%20Development-orange)

> 🚧 **Under Active Development**
>
> This module is currently under active development. Its architecture, features, and documentation are evolving and may change as research and implementation progress. **Not yet recommended for production use**.

## Contents

- [Overview](#overview)
- [Quick start](#quick-start)
- [Installation](#installation)
- [Usage](#usage)
- [How it works](#how-it-works)
- [Configuration](#configuration)
- [Evaluation](#evaluation)
- [Limitations](#limitations)
- [Documentation](#documentation)
- [Development](#development)
- [Roadmap](#roadmap)
- [Project](#project)
- [License](#license)

## Overview

veXtor investigates whether semantic relevance can be maintained **during** autoregressive generation rather than assessed only after a response has been completed. It is part of [The Glass Box AI Project](https://glassboxai.dev/) and the experimental NeXis architecture.

The central research question is: **Can explicit semantic guidance of candidate generation states reduce topic drift while preserving answer quality, factuality, and diversity?**

This repository contains the base implementation: a Python library that wraps a frozen language model and guides its beam search. It does not train or fine-tune the model, and it does not change its weights.

## Quick start

You need **Python 3.10 or later** and **Git**. This runs the whole pipeline with a small built-in toy model, so there is no GPU and no language model to download.

**Windows (PowerShell)**

```powershell
git clone https://github.com/glassboxai/veXtor.git
cd veXtor
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
python -m spacy download en_core_web_md
python examples/basic_usage.py
```

**macOS / Linux**

```bash
git clone https://github.com/glassboxai/veXtor.git
cd veXtor
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
python -m spacy download en_core_web_md
python examples/basic_usage.py
```

The output ends with:

```text
=== 4. Guided decoding ===
question: Who invented the Quantum-Flux Engine?
answer:  ' Kaelen Voss invented the Quantum-Flux Engine.'
```

To use a real language model, continue with [Installation](#installation).

## Installation

Run these commands from the root of the cloned repository, with the virtual environment active. Choose one profile:

| You want to | Command |
|---|---|
| Use the core library with your own model backend | `pip install -e .` |
| Use Hugging Face models and run every demo | `pip install -e ".[huggingface]"` |
| Develop veXtor (tests, lint, types, build) | `pip install -e ".[dev]"` |

Every profile also needs the English spaCy model, which pip does not install for you:

```bash
python -m spacy download en_core_web_md
```

> [!IMPORTANT]
> veXtor is not published on PyPI. `pip install vextor` installs an **unrelated project** with the same name. Install veXtor from this repository only.

To add veXtor to another project without cloning it:

```bash
pip install "vextor[huggingface] @ git+https://github.com/glassboxai/veXtor.git"
python -m spacy download en_core_web_md
```

### Troubleshooting

| Problem | Solution |
|---|---|
| `Can't find model 'en_core_web_md'` | Run `python -m spacy download en_core_web_md` with the virtual environment active. |
| `the Hugging Face backend requires the 'huggingface' extra` | Run `pip install -e ".[huggingface]"`. |
| PowerShell refuses to run `Activate.ps1` | Run `Set-ExecutionPolicy -Scope Process RemoteSigned` in that window, then activate again. |
| The PyTorch download is very large on Linux | For CPU only, first run `pip install torch --index-url https://download.pytorch.org/whl/cpu`. |
| Generation is slow | Lower `beam_width`, `candidate_pool_multiplier` or `max_new_tokens`. See [Configuration](#configuration). |

## Usage

### Guide a Hugging Face model

This needs the `huggingface` profile. The model is downloaded the first time you use it (about 500 MB for GPT-2).

```python
from vextor import DecoderConfig, VextorDecoder
from vextor.backends.huggingface import load_causal_lm

model, tokenizer = load_causal_lm("gpt2")  # Hub id or local folder
decoder = VextorDecoder(model, tokenizer)

result = decoder.generate(
    context=(
        "In the remote galaxy of Xylos, the energy crisis was solved in the "
        "year 3042. The engineer Kaelen Voss invented the Quantum-Flux Engine. "
        "This engine allowed ships to travel without fuel."
    ),
    query="Who invented the Quantum-Flux Engine?",
    config=DecoderConfig(beam_width=3, max_new_tokens=20),
)
print(result.text)
```

`context` is the text the answer should rely on, and `query` is the question. `load_causal_lm` uses a GPU when PyTorch finds one; pass `device="cpu"` to avoid it. The exact text depends on the model and on library versions.

### Inspect each decision

Set `collect_trace=True` to record every candidate and its scores:

```python
result = decoder.generate(
    context="Apollo 13 launched on April 11, 1970.",
    query="When did Apollo 13 launch?",
    config=DecoderConfig(max_new_tokens=8, collect_trace=True),
)
for step in result.trace:
    print(step.step, round(step.alpha, 2), step.winning_texts)
```

### Work with the semantic graphs

This needs only the core library:

```python
import vextor

extractor = vextor.RobustSpacyGraphExtractor()
embedder = vextor.HybridGraphEmbedder(extractor.nlp)

question = extractor.extract("Who invented the Quantum-Flux Engine?")
target = vextor.transform_query_graph(question)
print(vextor.format_graph_as_string(target))
# (person)-[invent]->(Quantum-Flux Engine)

answer = extractor.extract("Kaelen Voss invented the Quantum-Flux Engine.")
score = vextor.cosine_similarity(embedder.embed(answer), embedder.embed(target))
print(round(score, 2))
# 0.62
```

### Connect your own model

Implement two small protocols. No inheritance is needed:

```python
class MyModel:                               # vextor.LanguageModel
    def next_token_logits(self, input_ids):  # one logit per vocabulary entry
        ...

class MyTokenizer:                           # vextor.Tokenizer
    @property
    def eos_token_id(self): ...
    def encode(self, text): ...              # -> list[int]
    def decode(self, token_ids): ...         # -> str, without special tokens

decoder = VextorDecoder(MyModel(), MyTokenizer())
```

[`examples/toy_backend.py`](examples/toy_backend.py) is a complete minimal backend. The backend must expose the logits of the whole vocabulary, so text-generation APIs that return only text, such as Ollama's, cannot be used.

### Export a graph for NeXis

```bash
vextor-nexis export --query "Who developed the theory of relativity?" --context "Albert Einstein developed the theory of relativity in 1915." --out graph.json
```

This writes the query graph and the context graph in the JSON format of the NeXis graph viewer. It does not generate text.

### Examples

| Script | What it shows | Profile |
|---|---|---|
| [`basic_usage.py`](examples/basic_usage.py) | The whole pipeline with the toy model | core |
| [`huggingface_rag.py`](examples/huggingface_rag.py) | GPT-2 with veXtor against standard beam search | `huggingface` |
| [`alternate_models.py`](examples/alternate_models.py) | Changing the language model and the spaCy model | `huggingface` |
| [`context_guidance/`](examples/context_guidance/) | Demo and benchmark on summaries of public NASA, NIST and CISA/FBI sources | `huggingface` |

```bash
python examples/huggingface_rag.py
python examples/alternate_models.py --model distilgpt2
python examples/context_guidance/run_demo.py --case nasa_02_launch_date --debug
```

## How it works

The decoding approach distinguishes the language model's token distribution from the external guidance process:

1. Obtain next-token logits from the underlying language model.
2. Convert those logits to token log-probabilities for scoring; **do not edit the logits**.
3. Expand candidate beam states and assess them using model likelihood and an external semantic-alignment signal.
4. Select or re-rank candidate beam states according to the configured guidance strategy.
5. Continue generation from the selected state or states, allowing the intervention to influence subsequent tokens.

This is **beam-state selection and reinjection**, not logit manipulation, post-generation filtering, or a guarantee that generated content is correct.

```mermaid
flowchart TD
    A[User query / semantic objective] --> B[Semantic guidance]
    B --> C[LLM]
    C --> D[Next-token logits]
    D --> E[Candidate beam states]
    E --> F[Scoring and selection]
    F --> G[Selected beam states]
    G -->|Next decoding step| C
```

In the current implementation, the semantic signal is built as follows:

- **Query intent.** spaCy turns the question into a small knowledge graph, and the question word becomes a class: `Who invented X?` becomes `(person)-[invent]->(X)`.
- **Context evidence.** The context is split into sentences, and each one is weighted by its relevance to the question.
- **Candidate scoring.** Each candidate continuation is compared with both. The result is combined with the model's own likelihood as `α · likelihood + (1 − α) · semantics`, where `α` decreases during generation, so the model leads at the start and the semantic signal gains weight later.

The signals rank candidates. They do not reject a candidate for lacking support in the context. The exact scoring functions are defined in the [specification](docs/specification/SPEC.md) and explained with diagrams in the [architecture guide](docs/ARCHITECTURE.md).

## Configuration

The main fields of `DecoderConfig`:

| Field | Default | Effect |
|---|---|---|
| `beam_width` | 3 | Answer branches kept at each step |
| `max_new_tokens` | 30 | Maximum length of the answer, in tokens |
| `alpha_start`, `alpha_end` | 0.3, 0.1 | Weight of the model's likelihood at the first and last step (0.9, 0.2 if `context_grounding=False`) |
| `rescore_finished_beams` | `True` | Compare finished and growing answers with the same weight |
| `candidate_pool_multiplier` | 4 | Candidates examined per branch: `beam_width ×` this value |
| `context_grounding` | `True` | Use the context sentences as a semantic signal |
| `evidence_token_injection` | `True` | Also consider the next token of the most relevant sentence |
| `no_repeat_ngram_size` | 3 | Block repeated sequences of this length |
| `collect_trace` | `False` | Record the decisions of every step |

The [configuration reference](docs/ARCHITECTURE.md#10-configuration-reference) lists every field, including the weight of each semantic signal.

## Evaluation

**No comparative benchmark results are published in this repository at present.** Improved performance is a research hypothesis, not an established outcome.

What is available today is development evidence:

- **Graph extraction:** precision 0.864, recall 0.760 and F1 0.809 on a small hand-labeled corpus kept separate from development ([corpus](tests/characterization/heldout_corpus.py)).
- **Guided GPT-2 answers:** a manual review of 20 questions, including the wrong and incomplete answers ([report](docs/evaluation-general-guidance.md)).
- **Current default guidance:** answers to 30 questions on 11 invented texts, before and after the 11.1.0 change ([report](docs/evaluation-finished-beams.md)).

### Research objectives

- Measure semantic drift across long and multi-topic responses.
- Compare guided decoding with standard decoding under controlled conditions.
- Study trade-offs among relevance, coherence, diversity, latency, and token cost.
- Investigate whether intermediate guidance decisions can be made inspectable.

### Evaluation plan

Candidate baselines include greedy decoding, conventional beam search, and sampling-based decoding with matched model and prompt settings. Potential metrics include semantic similarity to the task objective, task completion, factuality assessed independently, repetition, latency, and human evaluation. Ablation studies should isolate the contribution of semantic scoring and beam-state selection.

## Limitations

Semantic alignment is not equivalent to truth, logical validity, or safety. External scoring may introduce bias, reduce useful exploration, or increase computational overhead. Reproducibility depends on documenting model versions, decoding parameters, datasets, and evaluation protocols.

In the current implementation:

- **English only.** Graph extraction uses an English spaCy model.
- **The base model sets the ceiling.** veXtor ranks tokens that the model can propose, plus at most one context token per branch. It does not add knowledge.
- **Facts can be mixed.** In the repository's GPT-2 test, the answer names the right inventor but adds a year that the context gives for another event. With `context_grounding=False` the answer is just the name.
- **Extraction is partial.** Coordinated verbs, relative clauses and sentences that spaCy misreads can be missed. Negation is detected only when it is explicit ("not", "n't", "never").
- **It is slower than normal decoding.** Each new token needs up to `beam_width` model passes and a semantic analysis of every candidate. There is no key-value cache in the Hugging Face adapter.
- **Small models are fragile.** With GPT-2, tiny score differences can change the answer.

See [SECURITY.md](SECURITY.md) before exposing veXtor to untrusted input. It does not protect the model against prompt injection.

## Documentation

| Document | Content |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | How each stage works, with diagrams |
| [Specification](docs/specification/SPEC.md) | The behavior the code must have |
| [Decision records](docs/adr/) | Why the main design choices were made |
| [Evaluation report](docs/evaluation-general-guidance.md) | Results on real GPT-2 and known failures |
| [Changelog](CHANGELOG.md) | Changes in each version |

```text
src/vextor/         Core library, with backends/ for model adapters
src/vextor_nexis/   Graph export for the NeXis viewer
examples/           Runnable demos
experiments/        Benchmark behind the similarity design
tests/              Unit, characterization, integration and GPT-2 tests
docs/               Architecture, specification and decision records
_bootstrap/         Original research prototype, kept for reference
```

## Development

```bash
pip install -e ".[dev]"
python -m spacy download en_core_web_md
pytest
ruff check src tests
mypy
```

The tests against the real GPT-2 are separate because they download the model: install the `huggingface` extra and run `pytest tests/e2e -m slow`. Read [CONTRIBUTING.md](CONTRIBUTING.md) before you open a pull request.

## Relationship to NeXis

Within the experimental NeXis architecture, [aXiom](https://github.com/glassboxai/aXiom) focuses on knowledge activation, veXtor on semantic guidance during generation, and [fliXer](https://github.com/glassboxai/fliXer) on explicit logical validation. These components are research directions; their integration and effectiveness require independent verification.

## Roadmap

The repository provides the base implementation, its tests, architecture notes and development evaluations. Planned work may include controlled baseline comparisons, learned graph embeddings, and a learned `α` schedule. Publication dates and feature availability are not committed.

## Project

- [The Glass Box AI Project](https://glassboxai.dev/)
- [Glass Box AI on GitHub](https://github.com/glassboxai)
- [The Glass Box AI on YouTube](https://www.youtube.com/@TheGlassBoxAIProject)
- LinkedIn: [Professional Profile](https://www.linkedin.com/in/glassbox-ai-research/)

To cite veXtor, use [CITATION.cff](CITATION.cff) or the "Cite this repository" button on GitHub.

## License

Copyright (C) 2026 Rogelio Pomares Lara and veXtor contributors.

This repository is licensed under **AGPL-3.0-or-later**. See [LICENSE](LICENSE). If you run a modified version as a network service, you must offer its source code to the users of that service.
