"""Decision benchmark for ADR-0007: is a centroid⊕WL hybrid justified?

Two measurement levels:

1. **Similarity ranking.** Labeled (query, candidates) cases with gold
   pairwise orderings (role inversion, synonym tolerance, partial overlap,
   unrelated). Reported: raw similarities for centroid / WL / blends, and
   pairwise accuracy per embedder.

2. **Guided decoding.** Three deterministic scenarios where the two pure
   embedders disagree or fail:
   - A: toy-bigram early-exit decoy (centroid wins, WL loses — observed
     during the v3 example redesign);
   - B: scripted exact-tie role inversion (WL wins by construction of the
     R channel; centroid ties because the word multiset is identical);
   - C: scripted synonym answer (relation label differs from the query;
     centroid tolerates it, WL is lexically strict per FR-EMB2-6).

Hybrid similarity: convex blend  alpha*cos_centroid + (1-alpha)*cos_wl,
swept over alpha in {0, .25, .5, .75, 1} (alpha=1 == pure centroid).

Run from the repository root:  python experiments/hybrid_benchmark.py
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "tests"))
sys.path.insert(0, str(_ROOT / "examples"))

from toy_backend import ToyLanguageModel, ToyTokenizer  # noqa: E402

import vextor  # noqa: E402
from helpers.scripted_lm import build_scenario  # noqa: E402
from vextor import DecoderConfig, VextorDecoder  # noqa: E402

ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)

extractor = vextor.RobustSpacyGraphExtractor()
CENTROID = vextor.SpacyCentroidEmbedder(extractor.nlp)
WL = vextor.WLGraphEmbedder()


def _unit(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def sims(graph, target_graph, alpha: float) -> tuple[float, float, float]:
    """(cos_centroid, cos_wl, blend) for one graph against the target."""
    c = vextor.cosine_similarity(CENTROID.embed(graph), CENTROID.embed(target_graph))
    w = vextor.cosine_similarity(WL.embed(graph), WL.embed(target_graph))
    return c, w, alpha * c + (1.0 - alpha) * w


@dataclass(frozen=True)
class Case:
    name: str
    query: str
    candidates: tuple[str, ...]
    # gold pairwise constraints as (better_index, worse_index) pairs
    constraints: tuple[tuple[int, int], ...]


CASES = (
    Case(
        "INV-1 role inversion (invent)",
        "Who invented the Quantum-Flux Engine?",
        (
            "Kaelen Voss invented the Quantum-Flux Engine.",   # 0 correct
            "The Quantum-Flux Engine invented Kaelen Voss.",   # 1 inverted
            "The energy crisis was solved.",                   # 2 unrelated
        ),
        ((0, 1), (0, 2), (1, 2)),
    ),
    Case(
        "INV-2 role inversion (eat)",
        "What did the cat eat?",
        (
            "The cat ate the fish.",     # 0 correct
            "The fish ate the cat.",     # 1 inverted
            "The dog buried the bone.",  # 2 unrelated
        ),
        ((0, 1), (0, 2), (1, 2)),
    ),
    Case(
        "SYN-1 synonym relation (create~invent)",
        "Who invented the Quantum-Flux Engine?",
        (
            "Kaelen Voss created the Quantum-Flux Engine.",  # 0 synonym
            "The energy crisis was solved.",                 # 1 unrelated
        ),
        ((0, 1),),
    ),
    Case(
        "SYN-2 synonym relation (consume~eat)",
        "What did the cat eat?",
        (
            "The cat consumed the fish.",  # 0 synonym
            "The dog buried the bone.",    # 1 unrelated
        ),
        ((0, 1),),
    ),
    Case(
        "PART-1 wrong subject vs wrong object",
        "Who invented the Quantum-Flux Engine?",
        (
            "Mira Chen invented the Quantum-Flux Engine.",  # 0 wrong subject
            "Kaelen Voss invented the Star Drive.",         # 1 wrong object
            "The energy crisis was solved.",                # 2 unrelated
        ),
        ((0, 2), (1, 2)),
    ),
)


def level1() -> dict[float, tuple[int, int]]:
    """Print raw sims; return {alpha: (satisfied, total)} pairwise accuracy."""
    results = {a: [0, 0] for a in ALPHAS}
    for case in CASES:
        target = vextor.transform_query_graph(extractor.extract(case.query))
        graphs = [extractor.extract(s) for s in case.candidates]
        print(f"\n[{case.name}]  target <- {case.query!r}")
        rows = []
        for sent, graph in zip(case.candidates, graphs, strict=True):
            c, w, _ = sims(graph, target, 0.0)
            rows.append((c, w))
            print(f"  {sent!r:55s} centroid={c:.4f} wl={w:.4f}")
        for better, worse in case.constraints:
            for a in ALPHAS:
                sb = a * rows[better][0] + (1 - a) * rows[better][1]
                sw = a * rows[worse][0] + (1 - a) * rows[worse][1]
                results[a][1] += 1
                if sb > sw:
                    results[a][0] += 1
    print("\nPairwise accuracy (gold constraints satisfied):")
    for a in ALPHAS:
        ok, total = results[a]
        label = {0.0: "pure WL", 1.0: "pure centroid"}.get(a, f"blend a={a}")
        print(f"  alpha={a:.2f} ({label:13s}): {ok}/{total}")
    return {a: (ok, total) for a, (ok, total) in results.items()}


class _HybridEmbedder:
    """Concatenation of unit-norm centroid and WL embeddings, weighted so
    cosine of the concat equals the alpha-blend of the two cosines."""

    def __init__(self, nlp, alpha: float) -> None:
        self._centroid = vextor.SpacyCentroidEmbedder(nlp)
        self._wl = vextor.WLGraphEmbedder()
        self._alpha = alpha

    def embed(self, graph) -> np.ndarray:
        c = _unit(self._centroid.embed(graph)) * self._alpha
        w = _unit(self._wl.embed(graph)) * (1.0 - self._alpha)
        return np.concatenate([c, w])


def _decode(embedder, context, query, script, **cfg) -> str:
    tokenizer, model = build_scenario(context, query, script)
    decoder = VextorDecoder(model, tokenizer, extractor, embedder)
    return decoder.generate(context, query, DecoderConfig(**cfg)).text


def scenario_a(embedder) -> str:
    """Toy-bigram early-exit decoy: cleft context + fluent unrelated answer."""
    context = (
        "In the remote galaxy of Xylos, the energy crisis was solved in the year 3042. "
        "While many attempted to harness star power, it was the engineer Kaelen Voss "
        "who invented the Quantum-Flux Engine. This engine allowed ships to travel "
        "without fuel."
    )
    query = "Who invented the Quantum-Flux Engine?"
    appendix = (
        " Answer: Kaelen Voss invented the Quantum-Flux Engine."
        " Answer: The energy crisis was solved."
    )
    tokenizer = ToyTokenizer()
    model = ToyLanguageModel(tokenizer, training_text=context + appendix)
    decoder = VextorDecoder(model, tokenizer, extractor, embedder)
    cfg = DecoderConfig(beam_width=3, max_new_tokens=20, alpha_start=0.8, alpha_end=0.2)
    return decoder.generate(context, query, cfg).text


_MIRROR_CONTEXT = "The engineer Kaelen Voss invented the Quantum-Flux Engine in 3042."
_MIRROR_QUERY = "Who invented the Quantum-Flux Engine?"
_MIRROR_SCRIPT = {
    "": [(" The", 5.0), (" Kaelen", 5.0)],
    " The": [(" Quantum", 5.0)],
    " The Quantum": [("-", 5.0)],
    " The Quantum-": [("Flux", 5.0)],
    " The Quantum-Flux": [(" Engine", 5.0)],
    " The Quantum-Flux Engine": [(" invented", 5.0)],
    " The Quantum-Flux Engine invented": [(" Kaelen", 5.0)],
    " The Quantum-Flux Engine invented Kaelen": [(" Voss", 5.0)],
    " The Quantum-Flux Engine invented Kaelen Voss": [(".", 5.0)],
    " Kaelen": [(" Voss", 5.0)],
    " Kaelen Voss": [(" invented", 5.0)],
    " Kaelen Voss invented": [(" the", 5.0)],
    " Kaelen Voss invented the": [(" Quantum", 5.0)],
    " Kaelen Voss invented the Quantum": [("-", 5.0)],
    " Kaelen Voss invented the Quantum-": [("Flux", 5.0)],
    " Kaelen Voss invented the Quantum-Flux": [(" Engine", 5.0)],
    " Kaelen Voss invented the Quantum-Flux Engine": [(".", 5.0)],
}


def scenario_b(embedder) -> str:
    """Exact-tie role inversion: identical logits, identical words/timing."""
    return _decode(
        embedder, _MIRROR_CONTEXT, _MIRROR_QUERY, _MIRROR_SCRIPT,
        beam_width=2, max_new_tokens=12, alpha_start=0.8, alpha_end=0.2,
    )


_SYN_CONTEXT = "The engineer Kaelen Voss created the Quantum-Flux Engine in 3042."
_SYN_QUERY = "Who invented the Quantum-Flux Engine?"
_SYN_SCRIPT = {
    "": [(" The", 5.0), (" Kaelen", 5.0)],
    " The": [(" energy", 5.0)],
    " The energy": [(" crisis", 5.0)],
    " The energy crisis": [(" was", 5.0)],
    " The energy crisis was": [(" solved", 5.0)],
    " The energy crisis was solved": [(".", 5.0)],
    " Kaelen": [(" Voss", 5.0)],
    " Kaelen Voss": [(" created", 5.0)],
    " Kaelen Voss created": [(" the", 5.0)],
    " Kaelen Voss created the": [(" Quantum", 5.0)],
    " Kaelen Voss created the Quantum": [("-", 5.0)],
    " Kaelen Voss created the Quantum-": [("Flux", 5.0)],
    " Kaelen Voss created the Quantum-Flux": [(" Engine", 5.0)],
    " Kaelen Voss created the Quantum-Flux Engine": [(".", 5.0)],
}


def scenario_c(embedder) -> str:
    """Synonym answer: query says 'invented', the only aligned path says
    'created'. The decoy is unrelated but lexically exact-free."""
    return _decode(
        embedder, _SYN_CONTEXT, _SYN_QUERY, _SYN_SCRIPT,
        beam_width=2, max_new_tokens=12, alpha_start=0.8, alpha_end=0.2,
    )


ALIGNED = " Kaelen Voss invented the Quantum-Flux Engine."
DECOY = " The energy crisis was solved."
SYN_ANSWER = " Kaelen Voss created the Quantum-Flux Engine."


def level2() -> None:
    print("\n--- Level 2: guided decoding ---")
    embedders: list[tuple[str, object]] = [
        ("pure WL       ", WL),
        ("pure centroid ", CENTROID),
    ] + [(f"blend a={a:.2f}   ", _HybridEmbedder(extractor.nlp, a)) for a in (0.25, 0.5, 0.75)]
    for name, emb in embedders:
        a = scenario_a(emb)
        b = scenario_b(emb)
        c = scenario_c(emb)
        ok_a = "OK " if a == ALIGNED else "XX "
        ok_b = "OK " if b == ALIGNED else "XX "
        ok_c = "OK " if c == SYN_ANSWER else "XX "
        print(f"{name}: A(decoy)={ok_a} B(inversion)={ok_b} C(synonym)={ok_c}")
        if not (a == ALIGNED and b == ALIGNED and c == SYN_ANSWER):
            print(f"    A-> {a!r}\n    B-> {b!r}\n    C-> {c!r}")


if __name__ == "__main__":
    print("=== Level 1: similarity ranking ===")
    level1()
    level2()
