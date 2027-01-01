"""Decoder equivalence: production vs prototype reference (SPEC INV-4/5).

Every scripted scenario is executed through both
`prototype_reference.logical_beam_search_decoder_rag` (faithful
transcription of notebook cell 7) and `vextor.VextorDecoder`. Outputs must
be identical; the only sanctioned divergences are beam collapse (DISC-014),
where the prototype crashes with `IndexError` and production raises
`vextor.DecodingError`, and the step-0 newline filter (DISC-005, corrected
in 2.1.0), where the prototype finishes on a bare newline and production
filters it as an empty token.
"""

from __future__ import annotations

from functools import lru_cache

import prototype_reference as ref
import pytest

import vextor
from helpers import scenarios
from helpers.scenarios import Scenario

#: Scenarios whose production behavior intentionally diverges from the
#: prototype; each has its own dedicated divergence test below.
SANCTIONED_DIVERGENCES = {"beam_collapse", "newline_quirk"}


@lru_cache(maxsize=1)
def _legacy_components() -> tuple[vextor.SpacyGraphExtractor, vextor.SpacyCentroidEmbedder]:
    """v1 extraction stack, so equivalence is measured against the same
    extractor the prototype used (the v2 default is RobustSpacyGraphExtractor,
    ADR-0005)."""
    extractor = vextor.SpacyGraphExtractor()
    return extractor, vextor.SpacyCentroidEmbedder(extractor.nlp)


def _run_reference(build: Scenario) -> str:
    context, query, tokenizer, model, decoder_kwargs = build()
    return ref.logical_beam_search_decoder_rag(
        context, query, model, tokenizer, **decoder_kwargs
    )


def _run_production(build: Scenario) -> str:
    context, query, tokenizer, model, decoder_kwargs = build()
    extractor, embedder = _legacy_components()
    decoder = vextor.VextorDecoder(model, tokenizer, extractor, embedder)
    return decoder.generate(
        context, query,
        vextor.DecoderConfig(context_grounding=False, **decoder_kwargs),
    ).text


@pytest.mark.parametrize(
    "scenario_name",
    sorted(name for name in scenarios.ALL_SCENARIOS if name not in SANCTIONED_DIVERGENCES),
)
def test_production_matches_prototype_reference(scenario_name: str) -> None:
    build = scenarios.ALL_SCENARIOS[scenario_name]
    expected = _run_reference(build)
    actual = _run_production(build)
    assert actual == expected


def test_beam_collapse_raises_descriptive_error() -> None:
    """DISC-014 / SPEC ERR-5: the prototype IndexError becomes DecodingError."""
    build = scenarios.ALL_SCENARIOS["beam_collapse"]
    with pytest.raises(IndexError):
        _run_reference(build)
    with pytest.raises(vextor.DecodingError):
        _run_production(build)


def test_newline_step_zero_divergence_is_sanctioned() -> None:
    """DISC-005 (corrected in 2.1.0): the prototype accepts the step-0
    newline and finishes on it (QUIRK-002); production filters it as an
    empty token (FR-DEC-8) and continues with the next legal candidate."""
    build = scenarios.ALL_SCENARIOS["newline_quirk"]
    assert _run_reference(build) == "\n"
    assert _run_production(build) == " Kaelen."
