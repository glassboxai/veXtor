"""Standalone veXtor usage — no GPU, no model downloads.

Demonstrates the full public pipeline on the deterministic toy backend from
`examples/toy_backend.py`:

1. knowledge-graph extraction (SVO, passive voice, copulas);
2. intent transformation (interrogative placeholder → ontological class);
3. graph embedding and cosine similarity;
4. guided decoding through the `LanguageModel`/`Tokenizer` protocols.

Run from the repository root after `pip install -e .`:

    python examples/basic_usage.py
"""

from __future__ import annotations

from toy_backend import ToyLanguageModel, ToyTokenizer

import vextor
from vextor import DecoderConfig, VextorDecoder

CONTEXT = (
    "In the remote galaxy of Xylos, the energy crisis was solved in the year 3042. "
    "While many attempted to harness star power, the engineer Kaelen Voss "
    "invented the Quantum-Flux Engine. This engine allowed ships to travel "
    "without fuel."
)
QUERY = "Who invented the Quantum-Flux Engine?"

# QA-style training signal for the toy bigram model: two candidate answers,
# one aligned with the question's intent and one fluent but unrelated
# (both bigrams are reinforced by the context itself, so the model alone
# has no reason to prefer either). veXtor's semantic guidance must decide.
QA_APPENDIX = (
    " Answer: Kaelen Voss invented the Quantum-Flux Engine."
    " Answer: The energy crisis was solved."
)


def main() -> None:
    """Run the four pipeline stages in order and print each intermediate result."""
    extractor = vextor.RobustSpacyGraphExtractor()

    print("=== 1. Knowledge-graph extraction ===")
    for sentence in (
        "Einstein developed the theory of relativity.",
        "The theory was developed by Einstein.",
        "Einstein was a physicist.",
        "Einstein was not an engineer.",
    ):
        graph = extractor.extract(sentence)
        print(f"{sentence!r}\n  -> {vextor.format_graph_as_string(graph)}")

    print("\n=== 2. Intent transformation ===")
    query_graph = extractor.extract(QUERY)
    target_graph = vextor.transform_query_graph(query_graph)
    print(f"query graph:  {vextor.format_graph_as_string(query_graph)}")
    print(f"target graph: {vextor.format_graph_as_string(target_graph)}")

    print("\n=== 3. Embedding similarity (hybrid centroid+WL, v4 default) ===")
    embedder = vextor.HybridGraphEmbedder(extractor.nlp)
    target_embedding = embedder.embed(target_graph)
    aligned = embedder.embed(extractor.extract("Kaelen Voss invented the Quantum-Flux Engine."))
    inverted = embedder.embed(extractor.extract("The Quantum-Flux Engine invented Kaelen Voss."))
    off_topic = embedder.embed(extractor.extract("The cat eats the fish."))
    print(f"sim(answer-shaped graph,  target) = {vextor.cosine_similarity(aligned, target_embedding):.4f}")
    print(f"sim(role-inverted graph,  target) = {vextor.cosine_similarity(inverted, target_embedding):.4f}")
    print(f"sim(off-topic graph,      target) = {vextor.cosine_similarity(off_topic, target_embedding):.4f}")
    print("(a pure word-vector centroid cannot tell the first two apart;")
    print(" a pure WL kernel cannot tolerate synonyms - the hybrid keeps both")
    print(" properties; see ADR-0007 and experiments/hybrid_benchmark.py)")

    print("\n=== 4. Guided decoding ===")
    tokenizer = ToyTokenizer()
    # The toy model stands in for a fine-tuned QA model: it is fluent about
    # the context and about QA-style continuations, but chooses purely by
    # bigram frequency, so both candidate answers look equally good to it.
    # veXtor's semantic guidance picks the intent-aligned one.
    model = ToyLanguageModel(tokenizer, training_text=CONTEXT + QA_APPENDIX)
    decoder = VextorDecoder(model, tokenizer, extractor, embedder)
    result = decoder.generate(
        CONTEXT,
        QUERY,
        DecoderConfig(beam_width=3, max_new_tokens=20, alpha_start=0.8, alpha_end=0.2),
    )
    print(f"question: {QUERY}")
    print(f"answer:  {result.text!r}")


if __name__ == "__main__":
    main()
