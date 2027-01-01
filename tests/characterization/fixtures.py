"""Fixture corpus for characterization testing of the extraction/embedding pipeline.

Each fixture is exercised against the prototype reference
(`tests/characterization/prototype_reference.py`); observable outputs are
recorded as golden files under `tests/characterization/golden/`.
"""

#: (id, text) pairs. ids are stable and used as golden-file keys.
EXTRACTION_FIXTURES: list[tuple[str, str]] = [
    ("svo_simple", "Einstein developed the theory of relativity."),
    ("svo_multi_sentence", "The cat eats the fish. The dog chases the cat."),
    ("passive_agent", "The theory was developed by Einstein."),
    ("passive_long", "The Quantum-Flux Engine was invented by the engineer Kaelen Voss."),
    ("attribute_root_copula", "Einstein was a physicist."),
    ("attribute_plural", "The engineers were brilliant scientists."),
    ("question_who", "Who invented the Quantum-Flux Engine?"),
    ("question_what", "What solved the energy crisis?"),
    ("question_where", "Where did Kaelen Voss build the engine?"),
    ("question_when", "When did the engineer invent the engine?"),
    ("question_whom", "Whom did the engineer thank?"),
    ("empty_string", ""),
    ("no_verb", "The quick brown fox."),
    ("aux_only", "The ship is traveling."),
    ("transitive_phrasal", "Kaelen Voss allowed ships to travel without fuel."),
    ("contraction", "The engineer doesn't know the answer."),
    ("context_demo", (
        "In the remote galaxy of Xylos, the energy crisis was solved in the year 3042. "
        "While many attempted to harness star power, it was the engineer Kaelen Voss "
        "who invented the Quantum-Flux Engine. This engine allowed ships to travel "
        "without fuel."
    )),
    ("hyphenated_entity", "The engineer invented the Quantum-Flux Engine."),
    ("repeated_triplet", "The cat eats the fish. The cat eats the fish."),
    ("same_pair_different_verb", "The cat eats the fish. The cat catches the fish."),
    ("subject_no_object", "The engine failed."),
]

#: Queries exercised through the full intent pipeline
#: (extract -> transform -> embed).
INTENT_FIXTURES: list[tuple[str, str]] = [
    ("who_invented", "Who invented the Quantum-Flux Engine?"),
    ("what_solved", "What solved the energy crisis?"),
    ("where_built", "Where did Kaelen Voss build the engine?"),
    ("when_invented", "When did the engineer invent the engine?"),
    ("whom_thanked", "Whom did the engineer thank?"),
    ("statement_no_placeholder", "Kaelen Voss invented the engine."),
]

#: (id, text_a, text_b) pairs for similarity characterization.
SIMILARITY_FIXTURES: list[tuple[str, str, str]] = [
    ("identical_graphs", "Einstein developed the theory.", "Einstein developed the theory."),
    ("related_graphs", "Einstein developed the theory.", "The theory was developed by Einstein."),
    ("unrelated_graphs", "Einstein developed the theory.", "The cat eats the fish."),
    ("empty_vs_nonempty", "", "Einstein developed the theory."),
    ("empty_vs_empty", "", ""),
]
