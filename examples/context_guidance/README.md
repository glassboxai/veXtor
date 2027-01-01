# Context guidance demo

This is a real-model demonstration: it loads Hugging Face GPT-2 and compares
ordinary beam generation with veXtor using bundled summaries linked to
public NASA, NIST, and CISA/FBI sources. It does not use a scripted model or
claim that either output is factually verified.

The scripts automatically switch to the repository's `.venv` interpreter when
that virtual environment exists, so the normal `python ...` commands below
work even if the shell itself was opened outside `.venv`.

Prepare the demo environment once (the optional dependency remains outside
the framework-independent veXtor core). The commands on this page are for
Windows PowerShell; on macOS/Linux use `.venv/bin/python` and forward slashes:

```powershell
python -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\.venv\Scripts\python.exe" -m pip install -e ".[huggingface]"
& ".\.venv\Scripts\python.exe" -m spacy download en_core_web_md
```

Then run either public demo:

```powershell
python examples\context_guidance\run_demo.py
python examples\context_guidance\run_benchmark.py
```

The default alpha schedule is 0.3 to 0.1, retaining a model-likelihood
contribution through the last step. General guidance uses context-local
term discrimination, answer-detail coverage, repetition discounting and
decoded-word novelty. These are graded search signals; they cannot guarantee
that GPT-2 answers every question correctly. Use identical explicit alpha
arguments when comparing decoder revisions.

Additional domain-transfer cases use real GPT-2 with the same prompt:

```powershell
python examples\context_guidance\run_demo.py --cases-file examples\context_guidance\generalization_cases.json --beam-width 1 --max-new-tokens 24
```

Supply a JSON list with `id`, `query` and `context` to evaluate new contexts
without changing the decoder. The bundled transfer cases are synthetic
contexts; the language model in this command is the real GPT-2 model.

To constrain the output to one case or inspect ranking decisions:

```powershell
python examples\context_guidance\run_demo.py --case nasa_02_launch_date --debug
python examples\context_guidance\run_demo.py --case nasa_02_launch_date --debug-full
```

The public comparison uses the same semantic-first defaults
(`--alpha-start 0.3 --alpha-end 0.1`). Both can be overridden to inspect a
more likelihood-dominant decoding schedule.

For each case, both scripts print every paragraph chunk sent in the `Text:`
field of the prompt. Raw GPT-2 and veXtor receive exactly the same chunks,
so the output can be assessed against the actual input context. The report
also prints final query, context, soft-support, evidence-precision,
completion, and final-token novelty ranking scores.
