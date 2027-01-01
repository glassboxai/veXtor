"""Compare raw GPT-2 with veXtor soft contextual semantic guidance."""

from __future__ import annotations

import argparse
import json
import os
from importlib import resources
from pathlib import Path
from typing import Any

from demo_runtime import bootstrap_demo, missing_huggingface_message, print_context_chunks

_PROJECT_ROOT = bootstrap_demo(Path(__file__))

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ModuleNotFoundError as exc:
    if exc.name == "transformers":
        raise SystemExit(missing_huggingface_message(_PROJECT_ROOT)) from exc
    raise

from vextor import DecoderConfig, VextorDecoder  # noqa: E402
from vextor.backends.huggingface import HuggingFaceModel, HuggingFaceTokenizerAdapter  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse the CLI flags for the demo."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.getenv("VEXTOR_MODEL_ID", "gpt2"))
    parser.add_argument("--device", default=os.getenv("VEXTOR_DEVICE", "cpu"))
    parser.add_argument("--case", help="Run one bundled public-source case by id.")
    parser.add_argument("--cases-file", type=Path, help="JSON cases with id, query and context fields.")
    parser.add_argument("--beam-width", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=30)
    parser.add_argument("--alpha-start", type=float, default=0.3)
    parser.add_argument("--alpha-end", type=float, default=0.1)
    parser.add_argument("--debug", action="store_true", help="Show final beam scores.")
    parser.add_argument("--debug-full", action="store_true", help="Show all inspected candidates.")
    return parser.parse_args()


def raw_answer(model: Any, tokenizer: Any, prompt: str, args: argparse.Namespace) -> str:
    """Generate with ordinary beam search and return only the new text."""
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(args.device)
    output_ids = model.generate(
        input_ids,
        max_new_tokens=args.max_new_tokens,
        num_beams=args.beam_width,
        early_stopping=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(output_ids[0][input_ids.shape[1] :], skip_special_tokens=True).strip()


def report_trace(result: Any, full: bool) -> None:
    """Print the final beam scores, and every candidate when ``full`` is set."""
    if result.trace is None:
        return
    final = result.trace[-1]
    print(f"Final beam scores: {[round(score, 3) for score in final.winning_scores]}")
    if full:
        for step in result.trace:
            print(f"step={step.step} alpha={step.alpha:.3f} winners={step.winning_texts}")
            for candidate in step.candidates:
                print(
                    "  "
                    f"token={candidate.token!r} filtered={candidate.filtered} "
                    f"query={candidate.query_score} context={candidate.context_score} "
                    f"support={candidate.soft_support_score} "
                    f"precision={candidate.evidence_precision_score} "
                    f"completion={candidate.completion_score} "
                    f"novelty={candidate.incremental_novelty_score} "
                    f"evidence-injected={candidate.evidence_injected} "
                    f"score={candidate.new_score}"
                )


def main() -> None:
    """Run each selected case through the raw and guided paths."""
    args = parse_args()
    data = resources.files("vextor").joinpath("demo_data")
    cases = json.loads(data.joinpath("benchmark_cases.json").read_text(encoding="utf-8"))
    if args.cases_file:
        cases = json.loads(args.cases_file.read_text(encoding="utf-8"))
    if args.case:
        cases = [case for case in cases if case["id"] == args.case]
        if not cases:
            raise ValueError(f"unknown case id: {args.case}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(args.device)
    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    decoder = VextorDecoder(
        HuggingFaceModel(model, args.device), HuggingFaceTokenizerAdapter(tokenizer)
    )

    for case in cases:
        context = case["context"] if "context" in case else data.joinpath(case["file"]).read_text(encoding="utf-8")
        prompt = decoder.build_prompt(context, case["query"])
        raw = raw_answer(model, tokenizer, prompt, args)
        guided = decoder.generate(
            context,
            case["query"],
            DecoderConfig(
                beam_width=args.beam_width,
                max_new_tokens=args.max_new_tokens,
                alpha_start=args.alpha_start,
                alpha_end=args.alpha_end,
                collect_trace=args.debug or args.debug_full,
            ),
        )
        print("=" * 72)
        print(f"Case: {case['id']}")
        print(f"Query: {case['query']}")
        print_context_chunks(context)
        print(f"Raw GPT-2: {raw!r}")
        print(f"veXtor: {guided.text.strip()!r}")
        print(
            "Semantic alignment: "
            f"query={guided.query_score:.3f}, "
            f"context={guided.context_score:.3f}, "
            f"soft-support={guided.soft_support_score:.3f}, "
            f"evidence-precision={guided.evidence_precision_score:.3f}, "
            f"completion={guided.completion_score:.3f}, "
            f"final-token-novelty={guided.incremental_novelty_score:.3f}"
        )
        if args.debug or args.debug_full:
            report_trace(guided, args.debug_full)
    print("=" * 72)


if __name__ == "__main__":
    main()
