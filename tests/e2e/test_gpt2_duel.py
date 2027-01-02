"""End-to-end verification with real GPT-2 (slow; requires vextor[huggingface]).

History (DISC-005 / DISC-015): up to v2.0, production preserved the
prototype's step-0 newline quirk (QUIRK-002) and both decoders produced a
bare ``"\n"`` in the pinned environment, while the notebook recorded
``" Kaelen Voss."`` on Colab — attributed to environment drift. Correcting
DISC-005 in 2.1.0 (FR-DEC-8 now filters whitespace-only step-0 tokens)
flipped the local step-0 race and production now **reproduces the
notebook's recorded output**, proving the quirk — not kernel drift — was
the dominant cause of the local degeneracy.

Hard assertions, in the pinned environment (torch 2.9.0+cpu,
transformers 4.57.3, GPT-2 default revision, seed 0):

- with ``context_grounding=False`` (the prototype had no context guidance),
  production output equals the notebook-recorded ``" Kaelen Voss."``;
- with the default context guidance, added in v6-v10, the answer names
  Kaelen Voss and does not add the year 3042, which the context gives for
  another event (the 11.0.0 output did; ADR-0017). Its exact text is not
  pinned (DISC-015);
- production output is deterministic across fresh decoder runs;
- the verbatim prototype decoder (quirk intact) still finishes on the
  bare newline — the sanctioned DISC-005 divergence, demonstrated e2e.

These tests download GPT-2 (~500 MB) on first run and are excluded from the
default CI job (marked ``slow``). Outputs remain sensitive to model
revision/kernel drift; if the pinned environment changes, re-measure and
review DISC-015 before editing expectations.
"""

from __future__ import annotations

import io
from contextlib import redirect_stdout
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from vextor import DecoderConfig, VextorDecoder  # noqa: E402
from vextor.backends.huggingface import load_gpt2  # noqa: E402

CONTEXT = """
In the remote galaxy of Xylos, the energy crisis was solved in the year 3042.
While many attempted to harness star power, it was the engineer Kaelen Voss who invented the Quantum-Flux Engine.
This engine allowed ships to travel without fuel.
"""
QUERY = "Who invented the Quantum-Flux Engine?"

#: The duel outcome recorded in `_bootstrap/prototype/veXtor.ipynb` cell 8,
#: reproduced by production without context guidance since 2.1.0 (DISC-005
#: corrected).
NOTEBOOK_RECORDED_VEXTOR_OUTPUT = " Kaelen Voss."

#: The verbatim prototype's output in the pinned environment (QUIRK-002
#: intact): the step-0 newline wins and finishes the beam immediately.
PROTOTYPE_QUIRK_OUTPUT = "\n"

CELL_SOURCES = Path(__file__).resolve().parent / "prototype_cells"
SEED = 0


@pytest.fixture(scope="module")
def gpt2():
    torch.manual_seed(SEED)
    return load_gpt2(device="cpu")


def _run_production(
    gpt2,
    *,
    context_grounding: bool = True,
    alpha_start: float | None = 0.8,
    alpha_end: float | None = 0.2,
) -> str:
    model, adapter = gpt2
    return VextorDecoder(model, adapter).generate(
        CONTEXT,
        QUERY,
        DecoderConfig(
            beam_width=3,
            max_new_tokens=20,
            alpha_start=alpha_start,
            alpha_end=alpha_end,
            context_grounding=context_grounding,
        ),
    ).text


def _run_verbatim_prototype() -> str:
    """Execute the unmodified notebook decoder against a fresh GPT-2."""
    import networkx as nx
    import numpy as np
    import spacy
    from sklearn.metrics.pairwise import cosine_similarity
    from transformers import GPT2LMHeadModel, GPT2Tokenizer

    torch.manual_seed(SEED)
    device = torch.device("cpu")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    hf_model = GPT2LMHeadModel.from_pretrained("gpt2").to(device)
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        hf_model.resize_token_embeddings(len(tokenizer))

    namespace: dict = {
        "torch": torch,
        "np": np,
        "nx": nx,
        "nlp": spacy.load("en_core_web_md"),
        "device": device,
        "cosine_similarity": cosine_similarity,
    }
    for cell in (2, 3, 4, 5, 6, 7):
        source = (CELL_SOURCES / f"cell_{cell}.py").read_text(encoding="utf-8")
        exec(compile(source, f"cell_{cell}.py", "exec"), namespace)

    with redirect_stdout(io.StringIO()):  # the prototype decoder prints a trace
        return namespace["logical_beam_search_decoder_rag_debug"](
            context=CONTEXT,
            query=QUERY,
            model=hf_model,
            tokenizer=tokenizer,
            beam_width=3,
            max_new_tokens=20,
            alpha_start=0.8,
            alpha_end=0.2,
        )


@pytest.mark.slow
def test_production_duel_reproduces_notebook_recording(gpt2) -> None:
    """Since 2.1.0 (DISC-005 corrected): production without context guidance
    reproduces the duel outcome recorded in the original notebook."""
    output = _run_production(gpt2, context_grounding=False)
    assert output == NOTEBOOK_RECORDED_VEXTOR_OUTPUT


@pytest.mark.slow
@pytest.mark.parametrize("alphas", [(0.8, 0.2), (None, None)])
def test_context_guided_duel_names_only_the_inventor(gpt2, alphas) -> None:
    """Context guidance names the inventor without the unrelated year
    (ADR-0017), with the duel's alphas and with the defaults."""
    output = _run_production(gpt2, alpha_start=alphas[0], alpha_end=alphas[1])
    assert "Kaelen Voss" in output
    assert "3042" not in output


@pytest.mark.slow
def test_duel_output_is_deterministic(gpt2) -> None:
    """Same seed and inputs → identical output across fresh decoder runs."""
    assert _run_production(gpt2) == _run_production(gpt2)


@pytest.mark.slow
def test_verbatim_prototype_still_exhibits_the_quirk(gpt2) -> None:
    """Sanctioned divergence (DISC-005): the unmodified prototype decoder
    keeps QUIRK-002 and finishes on the bare newline; production must not."""
    prototype_output = _run_verbatim_prototype()
    assert prototype_output == PROTOTYPE_QUIRK_OUTPUT
    assert _run_production(gpt2) != prototype_output
