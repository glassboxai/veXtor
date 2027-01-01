"""Hand-labeled extraction corpus for measuring extractor quality (v2+).

Each entry: ``(id, text, expected_triplets)`` where a triplet is
``(source, edge_label, target)`` using the v2 label standard (SPEC
FR-EXT2-4: compound-expanded, lemmatized; negated relations are labeled
``not:<lemma>`` per SPEC FR-EXT3-2 since v4.1). Expected values were
specified from the SPEC patterns and verified against actual spaCy 3.8 /
en_core_web_md 3.8.0 parses — do not edit them to match code output; if
the extractor changes, review the SPEC first.
"""

from __future__ import annotations

#: (id, text, expected triplets as (source, edge_label, target))
CORPUS: list[tuple[str, str, list[tuple[str, str, str]]]] = [
    ("svo_simple", "Einstein developed the theory of relativity.",
     [("Einstein", "develop", "theory")]),
    ("svo_multi", "The cat eats the fish. The dog chases the cat.",
     [("cat", "eat", "fish"), ("dog", "chase", "cat")]),
    ("passive_agent", "The theory was developed by Einstein.",
     [("Einstein", "develop", "theory")]),
    ("possession", "Marry had a little lamb.",
     [("Marry", "have", "lamb")]),
    # R3: copula attributes (v1: empty — DISC-001)
    ("copula_attr", "Einstein was a physicist.",
     [("Einstein", "be", "physicist")]),
    ("copula_plural", "The engineers were brilliant scientists.",
     [("engineer", "be", "scientist")]),
    ("copula_adj", "The engine is fast.",
     [("engine", "be", "fast")]),
    # R3: wh-copula questions (v1: empty)
    ("wh_copula_who", "Who was Kaelen Voss?",
     [("Kaelen Voss", "be", "who")]),
    ("wh_copula_what", "What was the Quantum-Flux Engine?",
     [("Quantum-Flux Engine", "be", "what")]),
    # R1 with wh-subject/object
    ("wh_svo", "Who invented the Quantum-Flux Engine?",
     [("who", "invent", "Quantum-Flux Engine")]),
    ("wh_svo_compound_obj", "What solved the energy crisis?",
     [("what", "solve", "energy crisis")]),
    # R5: do-support questions mistagged by spaCy (v1: empty — DISC-012)
    ("wh_do_obj", "What did the engineer invent?",
     [("engineer", "invent", "what")]),
    ("wh_do_subj", "Whom did the engineer thank?",
     [("engineer", "thank", "whom")]),
    # R4: clausal-complement raising (v1: empty)
    ("xcomp_raising", "Kaelen Voss allowed ships to travel without fuel.",
     [("Kaelen Voss", "allow", "ship")]),
    # R6: compound-expanded labels
    ("compound_subj", "Kaelen Voss invented the engine.",
     [("Kaelen Voss", "invent", "engine")]),
    # R7 (v4.1, SPEC §3B): negation polarity marking
    ("neg_svo", "The committee did not approve the budget.",
     [("committee", "not:approve", "budget")]),
    ("neg_contraction", "The engineer doesn't know the answer.",
     [("engineer", "not:know", "answer")]),
    ("neg_copula", "Einstein was not a physicist.",
     [("Einstein", "not:be", "physicist")]),
    ("neg_passive", "The budget was not approved by the committee.",
     [("committee", "not:approve", "budget")]),
    ("neg_question", "What did the committee not approve?",
     [("committee", "not:approve", "what")]),
    # Negated intransitive: still no triplet (FR-EXT3-3)
    ("neg_intransitive", "Penguins cannot fly.", []),
    # Adverbial negator tagged as `neg` by spaCy (FR-EXT3-3)
    ("neg_never", "The committee never approved the budget.",
     [("committee", "not:approve", "budget")]),
    # Correctly empty: no information may be invented (FR-EXT2-5)
    ("intransitive", "The ship is traveling.", []),
    ("agentless_passive", "The crisis was solved.", []),
    ("no_verb", "The quick brown fox.", []),
    ("empty_string", "", []),
]
