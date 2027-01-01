"""The GPT-2 RAG "duel": veXtor guided decoding vs standard beam search.

Reproduces the experiment from `_bootstrap/prototype/veXtor.ipynb` cell 8
through the production public API. Requires the optional extra:

    pip install -e ".[huggingface]"
    python -m spacy download en_core_web_md

Note (DISC-015): with small models the exact output is environment-sensitive;
the recorded Colab run produced " Kaelen Voss." for veXtor while standard
beam search rambled. That run had no context guidance; to compare with it, add
``context_grounding=False``. The comparison, not the exact string, is the point.
"""

from __future__ import annotations

import torch

from vextor import DecoderConfig, VextorDecoder
from vextor.backends.huggingface import load_gpt2

CONTEXT = """
In the remote galaxy of Xylos, the energy crisis was solved in the year 3042.
While many attempted to harness star power, it was the engineer Kaelen Voss who invented the Quantum-Flux Engine.
This engine allowed ships to travel without fuel.
"""
QUERY = "Who invented the Quantum-Flux Engine?"


def main() -> None:
    """Generate the same prompt with veXtor guidance and with plain beam search."""
    torch.manual_seed(0)
    model, tokenizer = load_gpt2()

    print("veXtor (semantic guidance)...")
    decoder = VextorDecoder(model, tokenizer)
    guided = decoder.generate(
        CONTEXT,
        QUERY,
        DecoderConfig(beam_width=3, max_new_tokens=20, alpha_start=0.8, alpha_end=0.2),
    )

    print("standard GPT-2 beam search (same prompt, no guidance)...")
    from transformers import GPT2LMHeadModel, GPT2Tokenizer

    raw_tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    raw_model = GPT2LMHeadModel.from_pretrained("gpt2")
    prompt = decoder.build_prompt(CONTEXT, QUERY)
    input_ids = raw_tokenizer.encode(prompt, return_tensors="pt")
    output_ids = raw_model.generate(
        input_ids, max_new_tokens=20, num_beams=3, early_stopping=True,
        pad_token_id=raw_tokenizer.eos_token_id,
    )
    standard = raw_tokenizer.decode(output_ids[0], skip_special_tokens=True)
    standard = standard.replace(prompt, "").strip()

    print("=" * 60)
    print(f"question:        {QUERY}")
    print(f"veXtor:          {guided.text!r}")
    print(f"standard GPT-2:  {standard!r}")
    print("=" * 60)


if __name__ == "__main__":
    main()
