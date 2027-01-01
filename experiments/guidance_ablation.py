"""Compare the experimental guidance switches with real GPT-2 (ADR-0017).

Runs the bundled evaluation questions, the transfer cases and the GPT-2 duel
with each variant, and writes every answer and the per-step beam scores as
JSON. Model revision, torch threads and seed are fixed, so that two runs can
be compared with ``--compare``:

    python experiments/guidance_ablation.py --out run1.json
    python experiments/guidance_ablation.py --out run2.json
    python experiments/guidance_ablation.py --compare run1.json run2.json

``--heldout`` uses ``heldout_cases.json`` instead: texts written after the
guidance was developed, with their scoring rules fixed before any run.
``--score`` applies those rules to recorded runs.

Needs the ``huggingface`` extra.
"""

from __future__ import annotations

import argparse
import json
import re
from importlib import resources
from pathlib import Path
from typing import Any

#: Hub commit of ``gpt2`` used for the recorded results.
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"

VARIANTS: dict[str, dict[str, bool]] = {
    "base": {},
    "rescore": {"rescore_finished_beams": True},
    "novelty": {"persistent_novelty": True},
    "both": {"rescore_finished_beams": True, "persistent_novelty": True},
}

DUEL = {
    "id": "duel",
    "query": "Who invented the Quantum-Flux Engine?",
    "context": (
        "\nIn the remote galaxy of Xylos, the energy crisis was solved in the year 3042.\n"
        "While many attempted to harness star power, it was the engineer Kaelen Voss "
        "who invented the Quantum-Flux Engine.\n"
        "This engine allowed ships to travel without fuel.\n"
    ),
}


def parse_args() -> argparse.Namespace:
    """Parse the CLI flags."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("guidance_ablation.json"))
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("A", "B"))
    parser.add_argument("--heldout", action="store_true")
    parser.add_argument("--score", nargs="+", type=Path, metavar="RUN")
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--case", help="Run one case by id.")
    parser.add_argument("--beam-width", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=30)
    parser.add_argument("--alpha-start", type=float, default=0.3)
    parser.add_argument("--alpha-end", type=float, default=0.1)
    parser.add_argument("--threads", type=int, default=1)
    return parser.parse_args()


def load_cases() -> list[dict[str, str]]:
    """Return the 20 bundled questions, the 3 transfer cases and the duel."""
    data = resources.files("vextor").joinpath("demo_data")
    bundled = json.loads(data.joinpath("benchmark_cases.json").read_text(encoding="utf-8"))
    cases = [
        {
            "id": case["id"],
            "query": case["query"],
            "context": data.joinpath(case["file"]).read_text(encoding="utf-8"),
        }
        for case in bundled
    ]
    transfer = Path(__file__).parents[1] / "examples/context_guidance/generalization_cases.json"
    return [*cases, *json.loads(transfer.read_text(encoding="utf-8")), DUEL]


def load_heldout() -> list[dict[str, Any]]:
    """Return the held-out cases with their scoring rules."""
    path = Path(__file__).with_name("heldout_cases.json")
    cases: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    return cases


def score_answer(case: dict[str, Any], text: str) -> dict[str, bool]:
    """Apply the fixed rules of a held-out case to one answer.

    ``correct``: every required detail is present. ``mixed``: a detail of
    another fact of the text appears. ``invented``: a number, or a capitalized
    word after the first, is in neither the text nor the question. ``cut``: no
    final punctuation.
    """
    lowered = text.lower()

    def has(term: str) -> bool:
        return re.search(rf"\b{re.escape(term.lower())}", lowered) is not None

    source = set(re.findall(r"\w+", f"{case['context']} {case['query']}".lower()))
    words = re.findall(r"\w+", text)
    invented = any(
        word.lower() not in source
        for index, word in enumerate(words)
        if word[0].isdigit() or (index and word[0].isupper())
    )
    correct = all(any(has(option) for option in group) for group in case["required"])
    mixed = any(has(term) for term in case["foreign"])
    return {
        "correct": correct,
        "clean": correct and not mixed and not invented,
        "mixed": mixed,
        "invented": invented,
        "cut": not text.rstrip().endswith((".", "!")),
    }


def score(paths: list[Path]) -> None:
    """Print the totals per variant of one or more held-out runs."""
    cases = {case["id"]: case for case in load_heldout()}
    rows = [row for path in paths for row in json.loads(path.read_text(encoding="utf-8"))]
    for sentences in (1, 2):
        for variant in VARIANTS:
            scores = [
                score_answer(cases[row["case"]], row["text"])
                for row in rows
                if row["variant"] == variant and cases[row["case"]]["sentences"] == sentences
            ]
            if scores:
                totals = {name: sum(item[name] for item in scores) for name in scores[0]}
                print(f"{sentences}-sentence {variant:8} n={len(scores)} {totals}")


def compare(left: Path, right: Path) -> None:
    """Report whether two runs gave the same answers and the same scores."""
    runs = [
        {(row["case"], row["variant"]): row for row in json.loads(path.read_text(encoding="utf-8"))}
        for path in (left, right)
    ]
    shared = sorted(runs[0].keys() & runs[1].keys())
    answers = scores = 0
    for key in shared:
        a, b = runs[0][key], runs[1][key]
        scores += a["trace"] != b["trace"]
        if a["text"] != b["text"]:
            answers += 1
            print(f"{key}: {a['text']!r} != {b['text']!r}")
    print(f"{len(shared)} shared runs, {answers} different answers, {scores} different traces")


def main() -> None:
    """Run the selected cases and variants, or compare two recorded runs."""
    args = parse_args()
    if args.compare:
        compare(*args.compare)
        return

    if args.score:
        score(args.score)
        return

    import torch
    from transformers import GPT2LMHeadModel, GPT2Tokenizer

    from vextor import DecoderConfig, VextorDecoder
    from vextor.backends.huggingface import HuggingFaceModel, HuggingFaceTokenizerAdapter

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2", revision=GPT2_REVISION)
    model = GPT2LMHeadModel.from_pretrained("gpt2", revision=GPT2_REVISION)
    decoder = VextorDecoder(HuggingFaceModel(model, "cpu"), HuggingFaceTokenizerAdapter(tokenizer))

    rows: list[dict[str, Any]] = []
    for case in load_heldout() if args.heldout else load_cases():
        if args.case and case["id"] != args.case:
            continue
        for variant in args.variants.split(","):
            result = decoder.generate(
                case["context"],
                case["query"],
                DecoderConfig(
                    beam_width=args.beam_width,
                    max_new_tokens=args.max_new_tokens,
                    alpha_start=args.alpha_start,
                    alpha_end=args.alpha_end,
                    collect_trace=True,
                    **VARIANTS[variant],
                ),
            )
            rows.append(
                {
                    "case": case["id"],
                    "variant": variant,
                    "text": result.text,
                    "trace": [
                        [step.step, step.alpha, step.winning_texts, step.winning_scores]
                        for step in result.trace or ()
                    ],
                }
            )
            print(f"{case['id']:26} {variant:8} {result.text!r}", flush=True)
            args.out.write_text(json.dumps(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
