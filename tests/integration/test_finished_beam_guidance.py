"""Experimental guidance switches (ADR-0017)."""

import numpy as np

from helpers.scripted_lm import build_scenario
from vextor import DecoderConfig, KnowledgeGraph, VextorDecoder
from vextor.text_semantics import accumulated_novelty, continuation_novelty

CONTEXT = "Mira built the engine."
QUERY = "Who built the engine?"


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


def _decode(**switches):
    tokenizer, model = build_scenario(CONTEXT, QUERY, {
        "": [(" Mira", 6.0)],
        " Mira": [(".", 6.0), (" built", 6.0)],
        " Mira built": [(" engines", 6.0)],
        " Mira built engines": [(" daily", 6.0)],
    })
    return VextorDecoder(
        model, tokenizer, EmptyExtractor(), ZeroEmbedder(), TextEmbedder()
    ).generate(CONTEXT, QUERY, DecoderConfig(
        beam_width=2, max_new_tokens=4, alpha_start=0.9, alpha_end=0.1,
        evidence_token_injection=False, collect_trace=True, **switches,
    ))


def _score_of(step, text):
    return dict(zip(step.winning_texts, step.winning_scores, strict=True)).get(text)


def test_finished_beam_keeps_its_score_by_default():
    trace = _decode().trace
    assert trace is not None
    assert _score_of(trace[1], " Mira.") == _score_of(trace[2], " Mira.")


def test_finished_beam_is_ranked_with_the_current_alpha():
    trace = _decode(rescore_finished_beams=True).trace
    assert trace is not None
    early, late = (_score_of(trace[i], " Mira.") for i in (1, 2))
    assert early is not None and late is not None
    # Its semantics are positive and its log-likelihood negative, so a lower
    # alpha must raise the score.
    assert late > early


def test_switches_do_not_affect_unguided_decoding():
    def run(**switches):
        return _decode(context_grounding=False, **switches)

    assert run() == run(rescore_finished_beams=True, persistent_novelty=True)


def test_accumulated_novelty_survives_punctuation():
    evidence = "Mira built the engine."
    text = "Mira built the engine in 3042."
    assert continuation_novelty("Mira built the engine in 3042", evidence) == 1.0
    assert accumulated_novelty(text, evidence) == 1.0
    assert accumulated_novelty("Mira built the engine.", evidence) == 0.0
    assert accumulated_novelty("Mira built the eng", evidence) == 0.0
    assert accumulated_novelty("", evidence) == 0.0
