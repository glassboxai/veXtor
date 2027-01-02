# Finished-beam rescoring evaluation — 2027-01-01

Development evidence for [ADR-0017](adr/0017-finished-beam-rescoring.md), not
a guarantee of correctness. Since 11.1.0 the library uses `rescore` with alpha
0.3 to 0.1. "Library defaults" below means those of 11.0.0. The `novelty` and
`both` variants need commit `6d44537`; their switch was later removed.

## Setup

GPT-2 (Hub commit `607a30d7`), CPU, torch 2.9.0, transformers 4.57.3,
spaCy `en_core_web_md` 3.8.0, Python 3.13 on Linux. 24 cases: the 20 bundled
questions, the 3 transfer cases and the GPT-2 duel. Reproduce with
[`experiments/guidance_ablation.py`](../experiments/guidance_ablation.py).

| Variant | Switches |
| --- | --- |
| `base` | none (11.0.0 behavior) |
| `rescore` | `rescore_finished_beams` |
| `novelty` | `persistent_novelty` |
| `both` | both |

## Repeatability

The decoder never samples. Every rerun was a new process that loaded the
model again.

| Comparison | Runs compared | Different answers | Largest score difference |
| --- | --- | --- | --- |
| Same settings, 3 beams | 48 | 0 | 5e-12 |
| Same settings, 1 beam | 24 | 0 | 9e-12 |
| 1 thread against 4 threads | 48 | 0 | 8e-6 |

The selected beams were also the same at every step. The 1-beam answers agree
with the 20 observations recorded on 2026-11-29 with Python 3.12.8 on another
machine ([report](evaluation-general-guidance.md)).

The 5e-12 differences have a known source: `load_gpt2` adds a `[PAD]` token
whose embedding is drawn at random, and its tiny probability enters the
softmax. The ablation script does not add that token. Another model revision,
library version or hardware can still change an answer when two beams are
nearly tied.

## Cause

Trace of the duel (alpha 0.8 to 0.2, 20 tokens), score of each beam:

| Step | `…by Kaelen Voss.` `base` | `…by Kaelen Voss.` `rescore` | Best beam with the year, same in both while it survives |
| --- | --- | --- | --- |
| 14 | -0.146 | -0.146 | -0.184 (`… Voss in`) |
| 16 | -0.146 | -0.005 | -0.221 (`… in the year`) |
| 18 | -0.146 | 0.135 | -0.098 (`… in the year 3042`) |
| 19 | -0.146 | 0.206 | 0.116 (`… in the year 3042.`) |

The finished answer keeps the score of step 14 while the growing one is scored
with an ever lower alpha. `rescore` uses the alpha of the current step for
both, and the answer without the year wins. In this trace the year was already
pruned at step 14 with `rescore`; its later scores come from `base`.

The second suspected cause is real but not sufficient: the penalty for `3042`
does disappear at the full stop, yet `novelty` alone leaves this answer
unchanged.

## Answers that change

`=` means the same answer as `base`. Line breaks are shown as spaces.

### Demo settings: 3 beams, 30 tokens, alpha 0.3 to 0.1

| Case | `base` | `rescore` | `novelty` | `both` |
| --- | --- | --- | --- | --- |
| nasa_03_explosion | The Apollo 13 Service Module exploded on April 17, 1970. | = | The Apollo 13 Service Module exploded on April 13. | The Apollo 13 Service Module exploded on April 13. |
| nist_02_guidance | Cybersecurity Framework 2.0 provides guidance to organizations to manage cybersecurity risks. | The framework provides guidance to organizations to manage cybersecurity risks. | The framework provides guidance to organizations to manage cybersecurity risks. | The framework provides guidance to organizations to manage cybersecurity risks. |
| nist_05_resources | NIST created the following resources for organizations. | = | NIST created the following resources for organizations: Identify, Protect, Detect, Respond, Recover, and Govern. | = |
| nist_06_govern | The framework includes the functions Protect, Protect, Detect, Respond, Recover, and Govern. | The framework includes the functions Protect, Detect, Respond, Recover, and Govern. | The framework includes the functions Identify, Protect, Detect, Respond, Recover, and Govern. | The framework includes the functions Identify, Protect, Detect, Respond, Recover, and Govern. |
| cisa_05_servers | The FBI and CISA recommend that servers should not be accessible over the internet when organizations cannot immediately patch them, or when the server is vulnerable. | The FBI and CISA recommend that servers should not be accessible over the internet when organizations cannot immediately patch them. | A server should not be accessible over the internet when organizations cannot immediately patch them. | A server should not be accessible over the internet when organizations cannot immediately patch them. |
| duel | The Quantum-Flux Engine was invented by the engineer Kaelen Voss, who was the first to harness the power of stars. | The Quantum-Flux Engine was invented by the engineer Kaelen Voss. | The Quantum-Flux Engine was invented by the engineer Kaelen Voss, who was the engineer of the Quantum-flux engine. | The Quantum-Flux Engine was invented by the engineer Kaelen Voss. |

### Library defaults: 3 beams, 30 tokens, alpha 0.9 to 0.2

| Case | `base` | `rescore` | `novelty` | `both` |
| --- | --- | --- | --- | --- |
| nasa_01_lifeboat | The Apollo 13 crew used the Lunar Module as a lifeboat during the return trip to Earth on April 17, 1970. | The Apollo 13 crew used the Lunar Module as a lifeboat during the return trip to Earth. | The Apollo 13 crew used the Lunar Module as a lifeboat during the return trip to Earth. | The Apollo 13 crew used the Lunar Module as a lifeboat during the return trip to Earth. |
| nasa_02_launch_date | Apollo 13 was launched on April 11, 1970, from the Space Launch Complex at Cape Canaveral, Florida, at a time when the Apollo 13 launch was | Apollo 13 launched on April 11, 1970. | Apollo 13 was launched on April 11, 1970, from the Space Launch Complex 39A at Cape Canaveral Air Force Station, Florida, at approximately 1: | Apollo 13 launched on April 11, 1970. |
| nasa_03_explosion | The Apollo 13 Service Module exploded on April 17, 1970, at a rate of about 1,000,000 pounds per minute. | The Apollo 13 Service Module exploded on April 17, 1970. | The Apollo 13 Service Module exploded on April 17, 1970. | The Apollo 13 Service Module exploded on April 17, 1970. |
| nasa_04_tanks | The Apollo 13 crew used the Lunar Module as a lifeboat during the return trip to Earth on April 17, 1970, and the oxygen tank failed. | The explosion caused a loss of electrical power. | = | The explosion caused a loss of electrical power. |
| nasa_06_shutdown | The Apollo 13 crew used the Lunar Module as a lifeboat during the return trip to Earth on April 17, 1970, and the command module was shut | The Apollo 13 crew used the Lunar Module as a lifeboat during the return trip to Earth. | = | The Apollo 13 crew shut down the Command Module. |
| nist_01_release | NIST released Cybersecurity Framework 2.0 on February 26, 2024, and NIST updated the framework's core guidance on February 20, 2024. | NIST released Cybersecurity Framework 2.0 on February 26, 2024. | NIST released Cybersecurity Framework 2.0 on February 26, 2024, and NIST updated the framework's core guidance on February 27, 2024. | NIST released Cybersecurity Framework 2.0 on February 26, 2024. |
| nist_02_guidance | Cybersecurity Framework 2.0 provides a framework for organizations to manage cybersecurity risks, including: • Managing the risk of a cyberattack; | Cybersecurity Framework 2.0 provides a framework for organizations to manage cybersecurity risks. | Cybersecurity Framework 2.0 provides the following: Identify, Protect, Detect, Respond, Recover, and Govern Protect, Detect | Cybersecurity Framework 2.0 provides a framework for organizations to manage cybersecurity risks. |
| nist_03_risks | The framework provides guidance to organizations to manage cybersecurity risks, including: Identify, Protect, Detect, Respond, Recover, and Govern. | The framework provides guidance to organizations to manage cybersecurity risks. | The framework provides guidance to organizations to manage cybersecurity risks. | The framework provides guidance to organizations to manage cybersecurity risks. |
| nist_04_guidance_update | NIST updated the framework's core guidance. | = | NIST updated the framework's core guidance in the following ways: Identify, Protect, Detect, Respond, Recover, and Govern. | = |
| nist_05_resources | NIST created Cybersecurity Framework 2.0 for organizations. | NIST created Cybersecurity Framework 2.0. | = | NIST created Cybersecurity Framework 2.0. |
| nist_06_govern | The framework includes the following functions: Identify, Protect, Detect, Respond, Recover, and Govern Protect, Detect and Respond. | The framework includes the following functions: Identify, Protect, Detect, Respond, Recover, and Govern. | = | The framework includes the following functions: Identify, Protect, Detect, Respond, Recover, and Govern. |
| cisa_01_upgrade | The FBI and CISA recommend organizations upgrade PaperCut to the latest version of the NIST Cybersecurity Framework, which is a version of PaperCut that | The FBI and CISA recommend organizations upgrade PaperCut to the latest version. | The FBI and CISA recommend organizations upgrade PaperCut to the latest version of the NIST Cybersecurity Framework, which is a fully-featured, | The FBI and CISA recommend organizations upgrade PaperCut to the latest version. |
| cisa_03_mfa | The FBI and CISA recommend that organizations upgrade PaperCut to the latest version of the NIST Cybersecurity Framework, which is the latest in the FBI | The FBI and CISA recommend that organizations upgrade PaperCut to the latest version. | The FBI and CISA recommend that organizations upgrade PaperCut to the latest version of the NIST Cybersecurity Framework, which is the most recent version of | The FBI and CISA recommend that organizations upgrade PaperCut to the latest version. |
| cisa_04_staff | The FBI and CISA recommend organizations upgrade PaperCut to the latest version of the NIST Cybersecurity Framework. | The FBI and CISA recommend organizations upgrade PaperCut to the latest version. | The FBI and CISA recommend that organizations implement multifactor authentication for staff and services. | The FBI and CISA recommend organizations upgrade PaperCut to the latest version. |
| cisa_05_servers | The FBI and CISA recommend best security practices in production and enterprise environments, including: - The NIST Cybersecurity Framework should not be accessible | The FBI and CISA recommend best security practices in production and enterprise environments. | The FBI and CISA recommend best security practices in production and enterprise environments. | The FBI and CISA recommend best security practices in production and enterprise environments. |
| sensor_detail | The sensor measures salinity in seawater. | The coastal sensor measures salinity in seawater. | = | The coastal sensor measures salinity in seawater. |
| library_date | The library closed on October 12, 2032, and the library reopened on October 13, 2033. | The library closed on October 12, 2032. | The library closed on October 12, 2032. | The library closed on October 12, 2032. |
| duel | Kaelen Voss The Quantum-Flux Engine was invented by the engineer, Kaelene Voss, who was a member of | Kaelen Voss. | Kaelen Voss The Quantum-Flux Engine was invented by the engineer, Kaelene Voss, who was an engineer at | Kaelen Voss. |

### One beam, 30 tokens, alpha 0.3 to 0.1

`rescore` changes nothing: with one beam there is no competing answer.
`novelty` changes only `cisa_05_servers`, from one wrong answer to another.

## Reading

Manual, non-blind labels by the author of the change.

- **Library defaults, `rescore`:** 17 of 24 answers change. Answers with a
  claim that the context does not support go from 12 to 3 (`nasa_03`,
  `nist_05` and `library_date` remain). Answers cut by the token limit go from
  7 to 0.
- **It does not choose better facts.** Several answers become true but still do
  not answer the question (`nasa_04`, `nasa_06`, `cisa_03`, `cisa_04`,
  `cisa_05`). In `nasa_04` and `nasa_06` the long `base` answer mentioned part
  of the requested fact and the short one does not.
- **Demo settings, `rescore`:** 4 of 24 answers change and none gets worse.
- **`novelty` alone is not reliable:** it removes some wrong data but adds the
  list of functions to `nist_05` (demo) and `nist_04` (defaults).
- **`both`** improves `nasa_03` and `nist_06` (demo) and `nasa_06` (defaults)
  over `rescore`, and is worse in none. That is three answers, too few to
  justify a second parameter yet.

The bundled questions come from three short texts that were used to develop
the guidance, so they are not an independent test.

## Held-out texts

30 questions on 11 invented texts
([`heldout_cases.json`](../experiments/heldout_cases.json)). Texts, questions
and scoring rules were committed before any run on them, and were not changed
afterwards. 24 questions need one sentence and 6 need two.
Run with `--heldout`, then `--score`.

*Clean* means that the requested detail is present and that the rules find no
detail of another fact, and no number or name absent from the text.

| Alpha | Variant | Correct, 1 sentence (24) | Clean, 1 sentence (24) | Correct, 2 sentences (6) | Cut (30) |
| --- | --- | --- | --- | --- | --- |
| 0.9 to 0.2 (library) | `base` | 23 | 17 | 3 | 4 |
| | `rescore` | 22 | 22 | 1 | 0 |
| | `novelty` | 22 | 16 | 2 | 4 |
| | `both` | 21 | 21 | 1 | 0 |
| 0.3 to 0.1 (demos) | `base` | 23 | 22 | 2 | 0 |
| | `rescore` | 23 | 22 | 2 | 0 |
| | `novelty` | 23 | 21 | 2 | 0 |
| | `both` | 23 | 22 | 2 | 0 |

- **`rescore` is confirmed with the library defaults**, with a cost: answers
  stop earlier, so two of the three correct two-sentence answers lose their
  second half (`orchestra_two_people`, `reactor_two_use`).
- **Alpha matters as much as the switch.** The demo values give 22 clean
  answers even without it. With them, `rescore` changes only two answers; it
  removes an invented university from `vaccine_leader` and a repetition from
  `library_app_release`, and loses nothing.
- **`novelty` and `both` are not supported:** neither beats `rescore`.
- **The rules are imperfect.** They count "Dr" as an invented name
  (`vaccine_leader`), and miss the wrong "one ton" in the `base` answer of
  `farm_honey` and the invented "family" in the `rescore` answer of
  `farm_panels`. These do not change the conclusions.

The set is small, and its short invented texts resemble the development ones.
