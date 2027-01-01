"""Held-out evaluation corpus — human-labeled, frozen 2026-09-29.

Anti-overfitting guarantee: these sentences were written WITHOUT deriving
them from the SPEC patterns (R1-R6), and were labeled BEFORE the extractor
was ever run on them. Labels were proposed from linguistic judgment and
reviewed/approved by the project owner. This corpus measures generalization
to natural text; the pattern-derived conformance corpus lives in
`extraction_corpus.py`.

Frozen: do not edit expected values to match extractor output. If a label
seems wrong, raise it explicitly and record the change here.

Labeling schema (FORMAT convention; content is the human's decision):

- Triplet: ``(source, verb, target)``.
- ``verb``: English lemma/infinitive ("was" -> "be", "painted" -> "paint").
- ``source``/``target``: singular lemma with full compounds ("marine
  biologist", "solar-powered satellite"); proper nouns as written
  ("Mona Lisa", "Maria Santos"); articles/possessives dropped ("her
  first novel" -> "novel").
- Questions: the wh-word stands for the queried entity
  ("Who painted X?" -> ("who", "paint", "Mona Lisa")); circumstantial
  wh-words (where/when/how) are not part of the triplet.
- No explicit positive subject-verb-object relation -> ``[]``.
- Several relations (coordination, multiple sentences) -> several triplets.

Approved labeling decisions:
- Linking verbs keep their real verb: "The soup tastes delicious." ->
  ("soup", "taste", "delicious").
- Coordinated attributes/verbs yield one triplet per conjunct.
- Relative clauses yield their own triplet.
- n01: polarity is NOT representable in the v2 triplet schema (DISC-016),
  so a negated sentence affirms no positive relation -> []. Representation
  of negation is pending work for v3.

Change log (each entry raised explicitly and approved):
- 2026-10-02, v4.1.0 (ADR-0008, DISC-016 resolved): polarity is now
  representable. n01 relabeled [] -> [("committee", "not:approve",
  "budget")]. n02 unchanged ("cannot fly" is intransitive — no object, so
  no triplet even with polarity marking; FR-EXT3-3). The `not:` label
  convention follows SPEC FR-EXT3-2.
"""

from __future__ import annotations

#: (id, text, expected triplets)
HELDOUT: list[tuple[str, str, list[tuple[str, str, str]]]] = [
    # --- declarative ---
    ("d01", "The marine biologist discovered a new species near the coast of Norway.",
     [("marine biologist", "discover", "species")]),
    ("d02", "Maria Santos published her first novel in 2019.",
     [("Maria Santos", "publish", "novel")]),
    ("d03", "The solar-powered satellite orbits the Earth every ninety minutes.",
     [("solar-powered satellite", "orbit", "Earth")]),
    ("d04", "Two engineers from Berlin designed a bridge made of recycled steel.",
     [("engineer", "design", "bridge")]),
    ("d05", "The bakery on Main Street sells fresh bread every morning.",
     [("bakery", "sell", "bread")]),
    ("d06", "Heavy rain flooded the village during the night.",
     [("rain", "flood", "village")]),
    # --- passive ---
    ("p01", "The bridge was designed by two engineers from Berlin.",
     [("engineer", "design", "bridge")]),
    ("p02", "The Mona Lisa was painted by Leonardo da Vinci.",
     [("Leonardo da Vinci", "paint", "Mona Lisa")]),
    ("p03", "The letter was delivered on Tuesday.", []),
    ("p04", "Mistakes were made.", []),
    # --- copula / linking ---
    ("c01", "The Amazon is the largest river in the world.",
     [("Amazon", "be", "river")]),
    ("c02", "Her brother is an excellent surgeon.",
     [("brother", "be", "surgeon")]),
    ("c03", "The soup tastes delicious.",
     [("soup", "taste", "delicious")]),
    ("c04", "The winners were tired but happy.",
     [("winner", "be", "tired"), ("winner", "be", "happy")]),
    # --- questions ---
    ("q01", "Who painted the Mona Lisa?",
     [("who", "paint", "Mona Lisa")]),
    ("q02", "What did the committee approve?",
     [("committee", "approve", "what")]),
    ("q03", "Where did the expedition find the ruins?",
     [("expedition", "find", "ruin")]),
    ("q04", "When did humans first reach the Moon?",
     [("human", "reach", "Moon")]),
    ("q05", "Whom did the board appoint as director?",
     [("board", "appoint", "whom")]),
    ("q06", "How did the firefighters rescue the cat?",
     [("firefighter", "rescue", "cat")]),
    # --- negation ---
    ("n01", "The committee did not approve the budget.",
     [("committee", "not:approve", "budget")]),  # relabeled in v4.1 (see change log)
    ("n02", "Penguins cannot fly.", []),
    # --- coordination / complex syntax ---
    ("x01", "The chef chopped the onions and sliced the tomatoes.",
     [("chef", "chop", "onion"), ("chef", "slice", "tomato")]),
    ("x02", "The company that acquired the startup announced layoffs.",
     [("company", "acquire", "startup"), ("company", "announce", "layoff")]),
    # --- multi-sentence ---
    ("m01", "The storm destroyed the harvest. The farmers lost their income.",
     [("storm", "destroy", "harvest"), ("farmer", "lose", "income")]),
    # --- no explicit relation ---
    ("e01", "The baby slept peacefully.", []),
    ("e02", "Time flies.", []),
]
