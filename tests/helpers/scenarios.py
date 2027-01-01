"""Scripted decoding scenarios shared by unit, equivalence and integration tests.

Each scenario is a builder returning ``(context, query, tokenizer, model,
config_kwargs)``. Scenarios are crafted to exercise specific decoder
branches (SPEC §6) deterministically.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from helpers.scripted_lm import ScriptedLanguageModel, SpaceTokenizer, build_scenario

CONTEXT = (
    "In the remote galaxy of Xylos, the energy crisis was solved in the year 3042. "
    "While many attempted to harness star power, it was the engineer Kaelen Voss "
    "who invented the Quantum-Flux Engine. This engine allowed ships to travel "
    "without fuel."
)
QUERY = "Who invented the Quantum-Flux Engine?"

Scenario = Callable[[], tuple[str, str, SpaceTokenizer, ScriptedLanguageModel, dict[str, Any]]]


def scenario_forbidden_start() -> tuple[str, str, SpaceTokenizer, ScriptedLanguageModel, dict[str, Any]]:
    """Step-0 forbidden words are skipped; the first legal token wins."""
    tokenizer, model = build_scenario(
        CONTEXT,
        QUERY,
        {
            "": [(" What", 6.0), (" Who", 5.0), (" Kaelen", 4.0)],
            " Kaelen": [(" Voss", 3.0), (" Smith", 1.0), (" and", 0.5)],
            " Kaelen Voss": [(".", 2.0), (",", 1.0), (" was", 0.5)],
        },
    )
    return CONTEXT, QUERY, tokenizer, model, {"beam_width": 1, "max_new_tokens": 10}


def scenario_logic_overrides_fluency() -> tuple[str, str, SpaceTokenizer, ScriptedLanguageModel, dict[str, Any]]:
    """As alpha decays the logical term overtakes a more fluent path.

    Path A (" The crisis was solved.") is the LLM's slight favorite at
    step 0 and stays fluent throughout, but its graphs are empty (passive
    without agent → no triplet). Path B pays a small one-time fluency
    penalty, then builds a target-aligned graph (Voss)-[invent]->(Engine)
    whose similarity gains accumulate as alpha decays.
    """
    tokenizer, model = build_scenario(
        CONTEXT,
        QUERY,
        {
            "": [(" The", 5.0), (" Kaelen", 4.8), (" In", 2.0), (" It", 1.5), (" A", 1.0), (" Star", 0.5)],
            " The": [(" crisis", 6.0), (" engine", 2.0)],
            " The crisis": [(" was", 6.0), (" ended", 2.0)],
            " The crisis was": [(" solved", 6.0), (" fixed", 2.0)],
            " The crisis was solved": [(".", 6.0), (" quickly", 2.0)],
            " Kaelen": [(" Voss", 6.0), (" said", 2.0)],
            " Kaelen Voss": [(" invented", 6.0), (" built", 2.0)],
            " Kaelen Voss invented": [(" the", 6.0), (" it", 2.0)],
            " Kaelen Voss invented the": [(" Quantum", 6.0), (" engine", 2.0)],
            " Kaelen Voss invented the Quantum": [("-", 6.0), (" Engine", 2.0)],
            " Kaelen Voss invented the Quantum-": [("Flux", 6.0), (".", 2.0)],
            " Kaelen Voss invented the Quantum-Flux": [(" Engine", 6.0), (" engine", 2.0)],
            " Kaelen Voss invented the Quantum-Flux Engine": [(".", 6.0), (" in", 2.0)],
        },
    )
    return CONTEXT, QUERY, tokenizer, model, {
        "beam_width": 2,
        "max_new_tokens": 12,
        "alpha_start": 0.8,
        "alpha_end": 0.2,
    }


def scenario_all_beams_finish_early() -> tuple[str, str, SpaceTokenizer, ScriptedLanguageModel, dict[str, Any]]:
    """Decoding stops before max_new_tokens once every beam is finished."""
    tokenizer, model = build_scenario(
        CONTEXT,
        QUERY,
        {
            "": [(" Kaelen", 6.0), (" Xylos", 5.0), (" The", 4.0)],
            " Kaelen": [(" Voss", 6.0), (".", 3.0), (" built", 2.0)],
            " Xylos": [(".", 6.0), (" was", 3.0), (" held", 2.0)],
            " Kaelen Voss": [(".", 6.0), (",", 3.0), (" was", 2.0)],
        },
    )
    return CONTEXT, QUERY, tokenizer, model, {"beam_width": 2, "max_new_tokens": 15}


def scenario_max_new_tokens_cutoff() -> tuple[str, str, SpaceTokenizer, ScriptedLanguageModel, dict[str, Any]]:
    """No stop token is ever offered; generation halts at max_new_tokens."""
    script = {"": [(" The", 6.0), (" Kaelen", 5.0), (" In", 4.0)]}
    text = " The"
    words = ["engine", "crisis", "solved", "quickly", "again", "today", "tomorrow"]
    for i, word in enumerate(words):
        nxt = words[(i + 1) % len(words)]
        script[text] = [(f" {word}", 6.0), (f" {nxt}", 5.0), (" and", 4.0)]
        text += f" {word}"
    tokenizer, model = build_scenario(CONTEXT, QUERY, script)
    return CONTEXT, QUERY, tokenizer, model, {"beam_width": 1, "max_new_tokens": 5}


def scenario_beam_collapse() -> tuple[str, str, SpaceTokenizer, ScriptedLanguageModel, dict[str, Any]]:
    """Every step-0 candidate is a forbidden word → beam collapse (ERR-5)."""
    tokenizer, model = build_scenario(
        CONTEXT,
        QUERY,
        {"": [(" What", 6.0), (" Who", 5.0), (" Is", 4.0)]},
    )
    return CONTEXT, QUERY, tokenizer, model, {"beam_width": 1, "max_new_tokens": 5}


def scenario_newline_quirk() -> tuple[str, str, SpaceTokenizer, ScriptedLanguageModel, dict[str, Any]]:
    """DISC-005 divergence scenario. The v1 prototype accepted a step-0
    newline token (its escaped repr defeated the empty filter) and the
    beam finished immediately on it. Since 2.1.0 production filters the
    newline as an empty token (FR-DEC-8) and continues with the
    next-ranked legal candidate."""
    tokenizer, model = build_scenario(
        CONTEXT,
        QUERY,
        {"": [("\n", 6.0), (" Kaelen", 5.0), (" The", 4.0)]},
    )
    return CONTEXT, QUERY, tokenizer, model, {"beam_width": 1, "max_new_tokens": 5}


def scenario_eos_immediate() -> tuple[str, str, SpaceTokenizer, ScriptedLanguageModel, dict[str, Any]]:
    """EOS at step 0 decodes to "" and is filtered by the empty-token
    filter (FR-DEC-8); the next-ranked legal token wins instead."""
    tokenizer, model = build_scenario(
        CONTEXT,
        QUERY,
        {
            "": [(SpaceTokenizer.EOS_TOKEN, 6.0), (" Kaelen", 5.0), (" The", 4.0)],
            " Kaelen": [(".", 3.0), (" was", 2.0), (" is", 1.0)],
        },
    )
    return CONTEXT, QUERY, tokenizer, model, {"beam_width": 1, "max_new_tokens": 5}


def scenario_demo_duel() -> tuple[str, str, SpaceTokenizer, ScriptedLanguageModel, dict[str, Any]]:
    """Miniature of the notebook duel: guided decoding answers with the
    inventor's name extracted from the context."""
    tokenizer, model = build_scenario(
        CONTEXT,
        QUERY,
        {
            "": [(" Kaelen", 5.0), (" The", 4.9), (" It", 2.0), (" In", 1.5), (" A", 1.0), (" Star", 0.5)],
            " Kaelen": [(" Voss", 6.0), (" said", 2.0)],
            " Kaelen Voss": [(".", 6.0), (" invented", 2.0)],
            " Kaelen Voss invented": [(" the", 6.0), (" it", 2.0)],
            " Kaelen Voss invented the": [(" Quantum", 6.0), (" engine", 2.0)],
            " Kaelen Voss invented the Quantum": [("-", 6.0), (" Engine", 2.0)],
            " Kaelen Voss invented the Quantum-": [("Flux", 6.0), (".", 2.0)],
            " Kaelen Voss invented the Quantum-Flux": [(" Engine", 6.0), (" engine", 2.0)],
            " Kaelen Voss invented the Quantum-Flux Engine": [(".", 6.0), (" in", 2.0)],
        },
    )
    return CONTEXT, QUERY, tokenizer, model, {
        "beam_width": 2,
        "max_new_tokens": 10,
        "alpha_start": 0.8,
        "alpha_end": 0.2,
    }


ALL_SCENARIOS: dict[str, Scenario] = {
    "forbidden_start": scenario_forbidden_start,
    "logic_overrides_fluency": scenario_logic_overrides_fluency,
    "all_beams_finish_early": scenario_all_beams_finish_early,
    "max_new_tokens_cutoff": scenario_max_new_tokens_cutoff,
    "beam_collapse": scenario_beam_collapse,
    "newline_quirk": scenario_newline_quirk,
    "eos_immediate": scenario_eos_immediate,
    "demo_duel": scenario_demo_duel,
}
