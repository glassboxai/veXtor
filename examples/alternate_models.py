"""Swap the language model and the spaCy pipeline without touching the core.

Two independent swaps, both through public constructor arguments:

1. **Language model** — `load_causal_lm` (SPEC NFR-API-7) accepts any Hugging
   Face causal LM id. The default used here, ``HuggingFaceTB/SmolLM2-135M``,
   is a Llama-architecture model, i.e. not GPT-2. ``load_gpt2()`` remains
   available as the pinned prototype path.
2. **Embedding pipeline** — the spaCy model is a constructor argument of the
   extractor (``model_name=``) and of the embedder (``nlp=``), so a different
   pipeline changes graph extraction and embedding without touching the
   decoder.

Requirements:

    pip install -e ".[huggingface]"
    python -m spacy download en_core_web_md

Run from the repository root:

    python examples/alternate_models.py
    python examples/alternate_models.py --model gpt2 --spacy-model en_core_web_sm
    python examples/alternate_models.py --model distilgpt2 --device cpu
"""

from __future__ import annotations

import argparse
import os

from vextor import (
    DecoderConfig,
    HybridGraphEmbedder,
    RobustSpacyGraphExtractor,
    VextorDecoder,
    format_graph_as_string,
)
from vextor.backends.huggingface import load_causal_lm

DEFAULT_MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
DEFAULT_SPACY_MODEL_ID = "en_core_web_md"

CONTEXT = """
In the remote galaxy of Xylos, the energy crisis was solved in the year 3042.
While many attempted to harness star power, it was the engineer Kaelen Voss who invented the Quantum-Flux Engine.
This engine allowed ships to travel without fuel.
"""
QUERY = "Who invented the Quantum-Flux Engine?"


def parse_args() -> argparse.Namespace:
    """Read the model ids from the command line, falling back to the environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=os.getenv("VEXTOR_MODEL_ID", DEFAULT_MODEL_ID),
        help="Hugging Face causal LM id (any architecture, not only GPT-2)",
    )
    parser.add_argument(
        "--spacy-model",
        default=os.getenv("VEXTOR_SPACY_MODEL", DEFAULT_SPACY_MODEL_ID),
        help="spaCy pipeline used for extraction and centroid embedding",
    )
    parser.add_argument("--device", default=None, help="torch device (default: auto)")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    return parser.parse_args()


def main() -> None:
    """Build the pipeline from the two chosen models and generate one answer."""
    args = parse_args()

    extractor = RobustSpacyGraphExtractor(model_name=args.spacy_model)
    embedder = HybridGraphEmbedder(nlp=extractor.nlp)
    model, tokenizer = load_causal_lm(args.model, args.device)

    decoder = VextorDecoder(model, tokenizer, extractor, embedder)
    result = decoder.generate(
        CONTEXT,
        QUERY,
        DecoderConfig(
            beam_width=3,
            max_new_tokens=args.max_new_tokens,
            alpha_start=0.8,
            alpha_end=0.2,
        ),
    )

    print(f"llm:      {args.model}")
    print(f"spacy:    {args.spacy_model}")
    print(f"question: {QUERY}")
    print(f"graph:    {format_graph_as_string(extractor.extract(QUERY))}")
    print(f"answer:   {result.text!r}")


if __name__ == "__main__":
    main()
