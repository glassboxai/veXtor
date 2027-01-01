"""Domain-independent answer progress contracts (FR-DEC2-9/10/11)."""

import numpy as np
import pytest

from helpers.scripted_lm import ScriptedLanguageModel, SpaceTokenizer, build_scenario
from vextor import PROMPT_TEMPLATE, DecoderConfig, KnowledgeGraph, VextorDecoder
from vextor.text_semantics import (
    answer_coverage,
    continuation_novelty,
    query_evidence_relevance,
)


@pytest.mark.parametrize(
    ("query", "evidence", "header", "answer"),
    [
        ("What does the sensor measure?", "The sensor measures humidity.",
         "The sensor measures", "The sensor measures humidity"),
        ("When did Mira arrive?", "Mira arrived in 2041.",
         "Mira arrived", "Mira arrived in 2041"),
        ("Which tools did Orin supply?", "Orin supplied lenses and prisms.",
         "Orin supplied tools", "Orin supplied lenses and prisms"),
    ],
)
def test_progress_requires_answer_content(query, evidence, header, answer):
    assert answer_coverage(answer, query, evidence) > answer_coverage(header, query, evidence)
    assert answer_coverage(answer + " " + answer, query, evidence) < answer_coverage(
        answer, query, evidence
    )


def test_retrieval_discounts_shared_subjects():
    units = ("Acme Beacon 3 released in 2042.",
             "The beacon provides navigation advice.",
             "Acme Beacon 3 includes a receiver.")
    vector = np.ones(2)
    scores = query_evidence_relevance(
        "What does Acme Beacon 3 provide?", vector, units, [vector] * 3
    )
    assert scores[1] > scores[0]
    assert scores[1] > scores[2]


def test_soft_query_focus_disambiguates_subject_modifier_from_action():
    vector = np.ones(1)
    scores = query_evidence_relevance(
        "What does the coastal sensor measure?", vector,
        ["The coastal sensor was installed in 2041.", "The sensor measures salinity."],
        [vector, vector], focus="measure",
    )
    assert scores[1] > scores[0]


def test_novelty_allows_subwords_but_penalizes_uncovered_words():
    evidence = "The probe measures humidity."
    assert continuation_novelty("The probe measures hum", evidence) == 0.0
    assert continuation_novelty("The probe measures humidity", evidence) == 0.0
    assert continuation_novelty("The probe measures radiation", evidence) > 0.0
    assert continuation_novelty("The probe measures humidity.", evidence) == 0.0


@pytest.mark.parametrize("verb,past", [("update", "updated"), ("provide", "provided"),
                                      ("arrive", "arrived")])
def test_retrieval_handles_inflection_without_dependency_parse(verb, past):
    vector = np.ones(1)
    scores = query_evidence_relevance(f"What did Elm {verb}?", vector,
                                     [f"Elm {past} lenses.", "Elm mentioned prisms."],
                                     [vector, vector])
    assert scores[0] > scores[1]


class EmptyExtractor:
    def extract(self, text):
        return KnowledgeGraph()


class ZeroEmbedder:
    def embed(self, graph):
        return np.zeros(1)


class TextEmbedder:
    def embed(self, text):
        return np.ones(1)

    def units(self, text):
        return (text,)


@pytest.mark.parametrize("detail", ["humidity", "pressure", "salinity"])
def test_scripted_decoder_prefers_missing_detail_to_covered_echo(detail):
    context = f"The sensor measures {detail}."
    query = "What does the sensor measure?"
    tokenizer, model = build_scenario(context, query, {
        "": [(" The", 6.0)],
        " The": [(" sensor", 6.0)],
        " The sensor": [(" measures", 6.0)],
        " The sensor measures": [(" sensor", 6.0), (f" {detail}", 5.9), (".", 5.8)],
    })
    result = VextorDecoder(model, tokenizer, EmptyExtractor(), ZeroEmbedder(), TextEmbedder()).generate(
        context, query, DecoderConfig(beam_width=1, max_new_tokens=4,
                                     alpha_start=0.1, alpha_end=0.1,
                                     evidence_token_injection=False)
    )
    assert result.text == f" The sensor measures {detail}"


def test_injection_reconstructs_subword_fragment_without_forcing_it():
    context = "The humidity sensor measures pressure."
    query = "What does the humidity sensor measure?"
    tokenizer = SpaceTokenizer()
    prompt = tokenizer.encode(PROMPT_TEMPLATE.format(context=context, query=query))
    tokens = [" Hum", "idity", " sensor", " measures"]
    script = {
        tuple(tokenizer.token_id(t) for t in tokens[:i]): [(token, 6.0)]
        for i, token in enumerate(tokens)
    }
    script[tuple(tokenizer.token_id(t) for t in tokens)] = [(" Fluent", 6.0)]
    model = ScriptedLanguageModel(tokenizer, len(prompt), script)
    result = VextorDecoder(model, tokenizer, EmptyExtractor(), ZeroEmbedder(), TextEmbedder()).generate(
        context, query, DecoderConfig(beam_width=1, max_new_tokens=5,
                                     alpha_start=1.0, alpha_end=1.0, collect_trace=True)
    )
    assert result.trace is not None
    proposals = [c for c in result.trace[-1].candidates if c.evidence_injected]
    assert [c.token for c in proposals] == [" pressure"]
    assert result.text.endswith(" Fluent")  # real model likelihood still wins
