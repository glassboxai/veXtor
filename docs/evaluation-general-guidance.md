# General semantic guidance evaluation — 2026-11-29

This is development evidence, not a guarantee of correctness. Production
changes contain no NASA/NIST/CISA names, case IDs, answer strings, or query
templates. ADR-0016 records the general objective and its limitations.

## Mechanism and limits

The earlier objective rewarded covered query words even if the missing answer
detail was absent, and precision-only completion could reward empty headers.
Token-piece novelty penalized unfinished valid words. Local retrieval could
select a sentence about the subject instead of the requested action.

The new objective rewards residual evidence coverage, discounts repeated
content occurrences, uses context-local discriminative terms and a soft verb
emphasis for retrieval, reconstructs words for novelty and proposals, and
retains an LLM contribution in the public demos. These remain approximate
ranking signals. A wrong anchor, one-step candidate scoring, synonym gaps,
role confusion, or early beam pruning can still produce a wrong answer.

## Validation

Before changes: characterization/integration = 162 passed, 1 failed.
After changes: full fast suite = 309 passed, 1 failed. The same historical
`test_hybrid_escapes_early_exit_decoy` fails with context guidance disabled.
No assertion was weakened, and no extraction/embedding golden was re-recorded.
Ruff and strict mypy pass; wheel and sdist build successfully.

## Real GPT-2 probes

Model: gpt2; CPU; Python 3.12.8. The public raw and guided generators receive
the identical prompt/context. Guided alpha=0.3→0.1. Outputs below are actually
observed, not scripted-model results. They are not a controlled old/new
decoder comparison: earlier user runs had different alpha/search settings.

With 3 beams / 30 tokens, `nist_02_guidance` generated:

> Cybersecurity Framework 2.0 provides guidance to organizations to manage cybersecurity risks.

The three synthetic transfer contexts in
`examples/context_guidance/generalization_cases.json` were run with real
GPT-2, 3 beams and 30 tokens:

| Probe | Guided output |
| --- | --- |
| sensor_detail | The coastal sensor measures salinity in seawater. |
| library_date | The library reopened on October 12, 2032. |
| logistics_recipient | The depot reserves insulated containers for medical teams and laboratories. |

These are development transfer probes, not a large independent held-out test.
Earlier exploratory runs with 1 beam failed on logistics; beam width matters.
The sensor output can be correct while internal anchor-based scores are low:
internal similarity scores must not be treated as factual accuracy estimates.

## Full original-case sweep (1 beam, 30 tokens)

This sweep uses the final implementation and a common configuration for all
20 queries. Manual observations below distinguish a response containing the
requested detail from an incomplete or wrong response; they are not automatic
fact-verification labels. Raw GPT-2 is printed by the same public command.

| Case | Guided output / observation |
| --- | --- |
| nasa_01_lifeboat | Lunar Module as a lifeboat during the return trip; complete sentence. |
| nasa_02_launch_date | Apollo 13 launched on April 11, 1970. |
| nasa_03_explosion | The Apollo 13 Service Module exploded. Wrong subject: misses oxygen tank. |
| nasa_04_tanks | The explosion caused the oxygen tank to fail. Omits both tanks. |
| nasa_05_power | The explosion caused the oxygen tank to fail. Wrong requested detail. |
| nasa_06_shutdown | The Apollo 13 crew shut down the Command Module. |
| nasa_07_return | On April 17, 1970. Concise date answer without the earlier repeated tail. |
| nist_01_release | NIST released Cybersecurity Framework 2.0 on February 26, 2024. |
| nist_02_guidance | Cybersecurity Framework 2.0 provides guidance to organizations to manage cybersecurity risks. |
| nist_03_risks | The framework provides guidance to organizations to manage cybersecurity risks. |
| nist_04_guidance_update | NIST updated the framework's core guidance. |
| nist_05_resources | NIST created the following resources for organizations: The NIST Cybersecurity Framework. Adds unsupported specificity. |
| nist_06_govern | Lists Protect, Detect, Respond, Recover, Govern; omits Identify and does not isolate the new function. The supplied context itself does not mark which function is new. |
| cisa_01_upgrade | The FBI and CISA recommend organizations upgrade PaperCut to the latest version. |
| cisa_02_version | The FBI recommends the latest version of PaperCut. Omits CISA. |
| cisa_03_mfa | The FBI and CISA recommend that organizations implement a multifactor authentication for staff. Omits services. |
| cisa_04_staff | The FBI and CISA recommend organizations implement multifactor authentication. Does not answer for whom. |
| cisa_05_servers | The FBI and CISA recommend organizations upgrade PaperCut to the latest version. Wrong requested fact. |
| cisa_06_practices | The FBI and CISA recommend best practices in production environments. Omits cybersecurity modifier. |
| cisa_07_program | The FBI and CISA recommend organizations implement a comprehensive information security program based on the NIST Cybersecurity Framework. |

The 20-case sweep completed with exit code 0. This means execution succeeded,
not that every answer was correct. Important residual failures concern query
focus, incomplete answer slots, and early pruning. Multi-sentence questions
remain limited by single-anchor guidance. Further work should evaluate a
query-conditioned distribution of answer spans and bounded continuation
lookahead, with controlled ablations, before claiming improved accuracy.

Full sweep and quality gates:

```powershell
.\.venv\Scripts\python.exe examples\context_guidance\run_demo.py --beam-width 1 --max-new-tokens 30
.\.venv\Scripts\python.exe -m pytest -m "not slow" -q
.\.venv\Scripts\python.exe -m ruff check src tests examples
.\.venv\Scripts\python.exe -m mypy
.\.venv\Scripts\python.exe -m build
```

## Changed files

- [Decoder](../src/vextor/decoding.py)
- [Text signals](../src/vextor/text_semantics.py)
- [Deterministic contracts](../tests/integration/test_general_answer_guidance.py)
- [Specification](../docs/specification/SPEC.md)
- [Traceability](../docs/specification/traceability.md)
- [Discrepancies](../docs/specification/discrepancies.md)
- [ADR-0016](../docs/adr/0016-query-conditioned-answer-coverage.md)
- [Demo](../examples/context_guidance/run_demo.py)
- [Benchmark](../examples/context_guidance/run_benchmark.py)
- [Transfer contexts](../examples/context_guidance/generalization_cases.json)
- [Demo instructions](../examples/context_guidance/README.md)
- [Changelog](../CHANGELOG.md)
- This evaluation report.

Reproduce:

```powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
.\.venv\Scripts\python.exe examples\context_guidance\run_demo.py --case nist_02_guidance --beam-width 3 --max-new-tokens 30
.\.venv\Scripts\python.exe examples\context_guidance\run_demo.py --cases-file examples\context_guidance\generalization_cases.json --beam-width 3 --max-new-tokens 30
```
