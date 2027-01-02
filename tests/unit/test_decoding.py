"""Unit tests for the guided decoder (SPEC §6, §8)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, NamedTuple

import pytest

import vextor
from helpers import scenarios
from helpers.scripted_lm import ScriptedLanguageModel, SpaceTokenizer, build_scenario
from vextor import (
    PROMPT_TEMPLATE,
    ConfigurationError,
    DecoderConfig,
    ModelContractError,
    TokenizerContractError,
    VextorDecoder,
)


class DecoderScenario(NamedTuple):
    context: str
    query: str
    tokenizer: SpaceTokenizer
    model: ScriptedLanguageModel
    kwargs: dict[str, Any]
    decoder: VextorDecoder


@lru_cache(maxsize=1)
def _legacy_components() -> tuple[vextor.SpacyGraphExtractor, vextor.SpacyCentroidEmbedder]:
    """These tests exercise decoder mechanics, not extraction quality, so
    they pin the v1 extraction stack (the v2 default is the robust
    extractor, ADR-0005)."""
    extractor = vextor.SpacyGraphExtractor()
    return extractor, vextor.SpacyCentroidEmbedder(extractor.nlp)


def _decoder_for(build: scenarios.Scenario) -> DecoderScenario:
    context, query, tokenizer, model, kwargs = build()
    extractor, embedder = _legacy_components()
    return DecoderScenario(
        context,
        query,
        tokenizer,
        model,
        kwargs,
        VextorDecoder(model, tokenizer, extractor, embedder),
    )


class TestConfigurationValidation:
    @pytest.mark.parametrize("beam_width", [0, -1])
    def test_invalid_beam_width(self, beam_width: int) -> None:
        with pytest.raises(ConfigurationError):
            DecoderConfig(beam_width=beam_width)

    def test_invalid_max_new_tokens(self) -> None:
        with pytest.raises(ConfigurationError):
            DecoderConfig(max_new_tokens=0)

    @pytest.mark.parametrize("alpha", [-0.1, 1.1, float("nan"), float("inf")])
    def test_alpha_out_of_range(self, alpha: float) -> None:
        with pytest.raises(ConfigurationError):
            DecoderConfig(alpha_start=alpha)
        with pytest.raises(ConfigurationError):
            DecoderConfig(alpha_end=alpha)

    def test_defaults_match_specification(self) -> None:
        config = DecoderConfig()
        assert (config.beam_width, config.max_new_tokens) == (3, 30)
        assert (config.alpha_start, config.alpha_end) == (None, None)
        assert config.alpha_range(text_guidance=True) == (0.3, 0.1)
        assert config.alpha_range(text_guidance=False) == (0.9, 0.2)
        assert config.rescore_finished_beams is True
        assert config.context_grounding is True
        assert config.query_weight == 0.50
        assert config.context_weight == 0.25
        assert config.triplet_support_weight == 0.05
        assert config.evidence_precision_weight == 0.20
        assert config.completion_weight == 0.15
        assert config.continuation_novelty_weight == 0.15
        assert config.candidate_pool_multiplier == 4
        assert config.evidence_token_injection is True

    @pytest.mark.parametrize("context_weight", [-0.1, 1.1, float("nan"), float("inf")])
    def test_context_weight_out_of_range(self, context_weight: float) -> None:
        with pytest.raises(ConfigurationError):
            DecoderConfig(context_weight=context_weight)

    @pytest.mark.parametrize(
        "weight_name",
        [
            "query_weight",
            "triplet_support_weight",
            "evidence_precision_weight",
            "completion_weight",
            "continuation_novelty_weight",
        ],
    )
    def test_v8_signal_weights_are_validated(self, weight_name: str) -> None:
        with pytest.raises(ConfigurationError):
            DecoderConfig(**{weight_name: 1.1})

    def test_ngram_size_must_be_at_least_two(self) -> None:
        with pytest.raises(ConfigurationError):
            DecoderConfig(no_repeat_ngram_size=1)

    @pytest.mark.parametrize("multiplier", [0, -1])
    def test_candidate_pool_multiplier_must_be_positive(self, multiplier: int) -> None:
        with pytest.raises(ConfigurationError):
            DecoderConfig(candidate_pool_multiplier=multiplier)


class BrokenTokenizer(SpaceTokenizer):
    def encode(self, text: str) -> list[int]:
        if text == ".":
            return []
        return super().encode(text)


class EmptyLogitsModel:
    def next_token_logits(self, input_ids: list[int]) -> list[float]:
        return []


class TestContractErrors:
    def test_tokenizer_contract_violation(self) -> None:
        with pytest.raises(TokenizerContractError):
            VextorDecoder(EmptyLogitsModel(), BrokenTokenizer())

    def test_model_contract_violation(self) -> None:
        decoder = VextorDecoder(EmptyLogitsModel(), SpaceTokenizer())
        with pytest.raises(ModelContractError):
            decoder.generate("context", "query", DecoderConfig(max_new_tokens=2))


class TestPromptTemplate:
    def test_prompt_matches_specification_exactly(self) -> None:
        scenario = _decoder_for(scenarios.scenario_forbidden_start)
        prompt = scenario.decoder.build_prompt(scenario.context, scenario.query)
        assert prompt == (
            "Instructions: Read the following text and answer the question "
            "using only the information provided.\n\n"
            f"Text: {scenario.context}\n\n"
            f"Question: {scenario.query}\n"
            "Answer:"
        )
        assert prompt == PROMPT_TEMPLATE.format(
            context=scenario.context, query=scenario.query
        )


class TestDecodingBehavior:
    def test_forbidden_start_words_are_filtered(self) -> None:
        scenario = _decoder_for(scenarios.scenario_forbidden_start)
        result = scenario.decoder.generate(
            scenario.context, scenario.query, DecoderConfig(**scenario.kwargs)
        )
        assert result.text == " Kaelen Voss."

    def test_early_stop_when_all_beams_finished(self) -> None:
        scenario = _decoder_for(scenarios.scenario_all_beams_finish_early)
        result = scenario.decoder.generate(
            scenario.context, scenario.query, DecoderConfig(**scenario.kwargs)
        )
        assert result.text == " Kaelen Voss."
        # 15 tokens were allowed; generation stopped far earlier.
        assert scenario.model.calls < 15

    def test_max_new_tokens_cutoff(self) -> None:
        scenario = _decoder_for(scenarios.scenario_max_new_tokens_cutoff)
        result = scenario.decoder.generate(
            scenario.context,
            scenario.query,
            DecoderConfig(context_grounding=False, **scenario.kwargs),
        )
        assert scenario.model.calls == 5
        assert result.text == " The engine crisis solved quickly"

    def test_newline_is_filtered_as_empty_at_step_zero(self) -> None:
        # FR-DEC-8 (DISC-005 corrected in 2.1.0): a step-0 newline token is
        # filtered as empty; the next-ranked legal token wins instead of the
        # beam finishing on a bare newline (the v1 quirk).
        scenario = _decoder_for(scenarios.scenario_newline_quirk)
        result = scenario.decoder.generate(
            scenario.context, scenario.query,
            DecoderConfig(collect_trace=True, **scenario.kwargs),
        )
        assert result.text == " Kaelen."
        assert result.trace is not None
        filtered = [c for c in result.trace[0].candidates if c.filtered]
        assert {c.filter_reason for c in filtered} == {"empty_token"}
        assert {c.token for c in filtered} == {"\n"}

    def test_internal_newlines_do_not_stop_enumerations(self) -> None:
        """FR-DEC-5: newlines separate list items; only . / ! / EOS stop."""
        context = "A list follows."
        query = "What does the list contain?"
        tokenizer, model = build_scenario(
            context,
            query,
            {
                "": [(" The", 6.0)],
                " The": [(" functions", 6.0)],
                " The functions": [(":", 6.0)],
                " The functions:": [("\n", 6.0)],
                " The functions:\n": [("\n", 6.0)],
                " The functions:\n\n": [(" Identify", 6.0)],
                " The functions:\n\n Identify": [(" ,", 6.0)],
                " The functions:\n\n Identify ,": [(" Protect", 6.0)],
                " The functions:\n\n Identify , Protect": [(".", 6.0)],
            },
        )
        extractor, embedder = _legacy_components()
        decoder = VextorDecoder(model, tokenizer, extractor, embedder)

        result = decoder.generate(
            context,
            query,
            DecoderConfig(beam_width=1, max_new_tokens=10),
        )

        assert result.text == " The functions:\n\n Identify , Protect."

    def test_decimal_version_does_not_stop_generation(self) -> None:
        """FR-DEC-5: the period in ``2.0`` is not sentence terminal."""
        context = "Framework 2.0 is released."
        query = "What version was released?"
        tokenizer, model = build_scenario(
            context,
            query,
            {
                "": [(" Framework", 6.0)],
                " Framework": [(" 2", 6.0)],
                " Framework 2": [(".", 6.0)],
                " Framework 2.": [("0", 6.0)],
                " Framework 2.0": [(".", 6.0)],
            },
        )
        extractor, embedder = _legacy_components()
        decoder = VextorDecoder(model, tokenizer, extractor, embedder)

        result = decoder.generate(
            context,
            query,
            DecoderConfig(beam_width=1, max_new_tokens=6, context_grounding=False),
        )

        assert result.text == " Framework 2.0."
        assert model.calls == 5

    def test_eos_at_step_zero_is_filtered_as_empty(self) -> None:
        # FR-DEC-8: EOS decodes to "" and is rejected by the empty-token
        # filter at step 0; the next-ranked legal token wins.
        scenario = _decoder_for(scenarios.scenario_eos_immediate)
        result = scenario.decoder.generate(
            scenario.context, scenario.query, DecoderConfig(**scenario.kwargs)
        )
        assert result.text == " Kaelen."

    def test_generation_result_str_is_text(self) -> None:
        scenario = _decoder_for(scenarios.scenario_forbidden_start)
        result = scenario.decoder.generate(
            scenario.context, scenario.query, DecoderConfig(**scenario.kwargs)
        )
        assert str(result) == result.text

    def test_trace_is_opt_in_and_bounded(self) -> None:
        scenario = _decoder_for(scenarios.scenario_forbidden_start)
        config = DecoderConfig(**scenario.kwargs)
        no_trace = scenario.decoder.generate(scenario.context, scenario.query, config)
        assert no_trace.trace is None

        calls_before = scenario.model.calls
        traced = scenario.decoder.generate(
            scenario.context,
            scenario.query,
            DecoderConfig(collect_trace=True, **scenario.kwargs),
        )
        assert traced.trace is not None
        assert len(traced.trace) == scenario.model.calls - calls_before
        first_step = traced.trace[0]
        assert first_step.step == 0
        assert first_step.alpha == pytest.approx(config.alpha_range(text_guidance=True)[0])
        filtered = [c for c in first_step.candidates if c.filtered]
        assert {c.filter_reason for c in filtered} == {"forbidden_start_word"}
        assert {c.token for c in filtered} == {" What", " Who"}


class TestAlphaSchedule:
    def test_alpha_decays_linearly(self) -> None:
        scenario = _decoder_for(scenarios.scenario_max_new_tokens_cutoff)
        config = DecoderConfig(
            # Likelihood-led values, so that the scenario uses its whole budget.
            alpha_start=0.9, alpha_end=0.2, collect_trace=True, **scenario.kwargs
        )
        result = scenario.decoder.generate(scenario.context, scenario.query, config)
        assert result.trace is not None
        alphas = [step.alpha for step in result.trace]
        assert alphas[0] == pytest.approx(0.9)
        assert alphas[-1] == pytest.approx(0.2)
        assert alphas == sorted(alphas, reverse=True)


class TestRepetitionGuard:
    def test_repeated_trigram_is_filtered_before_it_can_loop(self) -> None:
        import numpy as np

        class EmptyExtractor:
            def extract(self, text: str) -> vextor.KnowledgeGraph:
                return vextor.KnowledgeGraph()

        class ZeroEmbedder:
            def embed(self, graph: vextor.KnowledgeGraph) -> np.ndarray:
                return np.zeros(1)

        tokenizer, model = build_scenario(
            "context",
            "query",
            {
                "": [(" A", 5.0)],
                " A": [(" B", 5.0)],
                " A B": [(" C", 5.0)],
                " A B C": [(" A", 5.0)],
                " A B C A": [(" B", 5.0)],
                " A B C A B": [(" C", 5.0), (".", 4.0)],
            },
        )
        decoder = VextorDecoder(model, tokenizer, EmptyExtractor(), ZeroEmbedder())
        result = decoder.generate(
            "context",
            "query",
            DecoderConfig(
                beam_width=1,
                max_new_tokens=7,
                alpha_start=1.0,
                alpha_end=1.0,
                context_grounding=False,
                collect_trace=True,
            ),
        )
        assert result.text == " A B C A B."
        assert result.trace is not None
        assert any(
            candidate.filter_reason == "repeated_ngram"
            for step in result.trace
            for candidate in step.candidates
        )


def test_custom_extractor_and_embedder_are_injectable() -> None:
    """Dependency inversion: custom GraphExtractor/GraphEmbedder (NFR-API-5)."""
    import numpy as np

    class EchoExtractor:
        def extract(self, text: str) -> vextor.KnowledgeGraph:
            graph = vextor.KnowledgeGraph()
            for word in text.split():
                graph.add_node(word)
            return graph

    class TrivialEmbedder:
        def embed(self, graph: vextor.KnowledgeGraph) -> np.ndarray:
            return np.zeros(300)

    tokenizer, model = build_scenario(
        "ctx",
        "query",
        {
            "": [(" ok", 1.0), (" fine", 0.5), (" yes", 0.2)],
            " ok": [(" ok", 1.0), (" fine", 0.5), (" yes", 0.2)],
            " ok ok": [(" ok", 1.0), (" fine", 0.5), (" yes", 0.2)],
        },
    )
    decoder = VextorDecoder(model, tokenizer, EchoExtractor(), TrivialEmbedder())
    result = decoder.generate("ctx", "query", DecoderConfig(beam_width=1, max_new_tokens=3))
    assert result.text == " ok ok ok"


class TestTerminalSequence:
    def test_exclamation_mark_is_terminal(self) -> None:
        """FR-DEC-5: ``!`` ends a sentence like ``.``."""
        tokenizer, model = build_scenario("ctx", "query", {"": [(" ok", 1.0)]})
        extractor, embedder = _legacy_components()
        decoder = VextorDecoder(model, tokenizer, extractor, embedder)
        assert decoder._is_terminal_sequence(tokenizer.encode(" Hi!")) is True
        assert decoder._is_terminal_sequence(tokenizer.encode(" Hi")) is False
        assert decoder._is_terminal_sequence(()) is False


class TestCandidatePoolLimit:
    def test_pool_multiplier_caps_scored_candidates(self) -> None:
        """FR-DEC-11: at most ``beam_width * multiplier`` candidates are scored."""
        tokenizer, model = build_scenario(
            "ctx",
            "query",
            {"": [(" A", 5.0), (" B", 4.0), (" C", 3.0)]},
        )
        extractor, embedder = _legacy_components()
        decoder = VextorDecoder(model, tokenizer, extractor, embedder)
        result = decoder.generate(
            "ctx",
            "query",
            DecoderConfig(
                beam_width=1,
                max_new_tokens=1,
                candidate_pool_multiplier=1,
                context_grounding=False,
                collect_trace=True,
            ),
        )
        assert result.trace is not None
        assert len(result.trace[0].candidates) == 1


class TestEmptyContextEvidence:
    def test_empty_context_has_no_anchor_unit(self) -> None:
        """FR-DEC-9: without evidence units the anchor-only signals stay zero."""
        tokenizer, model = build_scenario(
            "",
            "query",
            {"": [(" ok", 5.0)], " ok": [(".", 5.0)]},
        )
        extractor, embedder = _legacy_components()
        decoder = VextorDecoder(model, tokenizer, extractor, embedder)
        result = decoder.generate(
            "",
            "query",
            DecoderConfig(beam_width=1, max_new_tokens=2, context_grounding=True),
        )
        assert result.text == " ok."
        assert result.evidence_precision_score == 0.0
        assert result.completion_score == 0.0
        assert result.incremental_novelty_score == 0.0


def test_softmax_weights_of_no_units_is_empty() -> None:
    """An empty context has no evidence units to weight."""
    from vextor.decoding import _softmax_weights

    assert _softmax_weights([]) == ()


class TestDiagnostics:
    def test_generation_emits_traceable_debug_logs(self, caplog) -> None:
        """NFR-API-4: diagnostics flow through the ``vextor`` logger."""
        import logging

        scenario = _decoder_for(scenarios.scenario_forbidden_start)
        with caplog.at_level(logging.DEBUG, logger="vextor"):
            scenario.decoder.generate(
                scenario.context, scenario.query, DecoderConfig(**scenario.kwargs)
            )
        messages = [record.getMessage() for record in caplog.records]
        assert any("generate start" in message for message in messages)
        assert any("step 0/" in message for message in messages)
        assert any("generate done" in message for message in messages)
        assert all(record.name == "vextor" for record in caplog.records)

    def test_generation_writes_nothing_to_stdout(self, capsys) -> None:
        """NFR-API-4: the library never prints to stdout or stderr."""
        scenario = _decoder_for(scenarios.scenario_forbidden_start)
        scenario.decoder.generate(
            scenario.context, scenario.query, DecoderConfig(**scenario.kwargs)
        )
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == ""


class TestAnchorTokenAlignment:
    def test_consumes_generated_function_word_tail(self) -> None:
        """FR-DEC-11A: an already generated function word is consumed, not repeated."""
        from vextor.decoding import _next_anchor_token

        tokenizer = SpaceTokenizer()
        anchor = tokenizer.encode(" Kaelen Voss in the room.")
        generated = tokenizer.encode(" Kaelen Voss in")
        assert _next_anchor_token(generated, anchor, tokenizer) == tokenizer.encode(" the")[0]

    def test_mismatched_tail_proposes_nothing(self) -> None:
        """FR-DEC-11A: a divergent tail yields no injected token."""
        from vextor.decoding import _next_anchor_token

        tokenizer = SpaceTokenizer()
        anchor = tokenizer.encode(" Kaelen Voss in the room.")
        generated = tokenizer.encode(" Kaelen Voss on")
        assert _next_anchor_token(generated, anchor, tokenizer) is None
