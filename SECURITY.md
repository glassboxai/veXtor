# Security Policy

## Scope and trust boundaries

veXtor is an inference-time decoding library. Its trust boundaries are:

1. **Untrusted text input.** `context` and `query` strings, and any text the
   wrapped language model generates, are treated strictly as data: they are
   dependency-parsed, embedded, and interpolated into an LLM prompt
   (`vextor.PROMPT_TEMPLATE`). veXtor never evaluates, executes, or
   deserializes input text (`no eval`/`exec`/`pickle` anywhere in `src/`).

2. **Prompt injection downstream.** veXtor builds an LLM prompt by plain
   string interpolation. It constrains *decoding*, not the wrapped model's
   robustness: a malicious `context` can still inject instructions into the
   underlying LLM. If you expose veXtor in a service, sanitize/whitelist
   contexts at your application boundary. veXtor does not claim
   prompt-injection resistance.

3. **Local model artifacts.** The spaCy pipeline (`en_core_web_md`) and any
   Hugging Face models are loaded from local installs/caches. veXtor performs
   no network access itself; model downloads happen only through the
   optional `vextor[huggingface]` adapter when you instantiate it.

4. **Resource exhaustion.** Guided decoding costs up to `beam_width` model
   forward passes and up to `beam_width² · (candidate_pool_multiplier + 1)`
   graph extractions per generated token, bounded by `max_new_tokens` (SPEC
   NFR-4). Configuration is validated (`beam_width >= 1`,
   `max_new_tokens >= 1`, alphas and semantic weights in `[0, 1]`,
   `no_repeat_ngram_size >= 2`, `candidate_pool_multiplier >= 1`). Callers
   embedding veXtor in a service must impose their own limits on input size
   and request rate — very long contexts/queries increase parse and
   inference time linearly.

5. **Secrets.** veXtor reads no environment variables and no credentials,
   and logs no secrets. Logging (the `vextor` logger) and the opt-in
   `GenerationResult.trace` contain only generated text and numeric scores,
   bounded by `beam_width × max_new_tokens` entries.

## Supported versions

| Version | Supported |
|---------|-----------|
| 11.0.x  | yes       |

Security fixes are applied to the latest minor release.

## Reporting a vulnerability

Please **do not** open a public GitHub issue for security reports.
Use [GitHub private vulnerability reporting](https://github.com/glassboxai/veXtor/security/advisories/new).
If that form is not available, open an issue that only asks for a private
contact channel, without any detail of the problem. Include in the private
report:

- a description of the issue and its impact;
- reproduction steps or a proof of concept;
- the veXtor version and dependency versions involved.

We aim to acknowledge reports within 7 days and will coordinate disclosure
after a fix is available.
