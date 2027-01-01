---
name: security-review
description: Security review procedure for veXtor — trust boundaries, forbidden constructs, and publication-blocking findings
whenToUse: When changing input handling, file/network access, dependency sets, logging, or anything reachable by untrusted data
---

# Security review procedure (veXtor)

Canonical requirements: SPEC §10 (SEC-1…6). User-facing boundaries:
`SECURITY.md`.

## Checklist

1. **Forbidden constructs in `src/`**: `eval`, `exec`, `pickle`,
   `subprocess`/shell invocation, dynamic imports of user-controlled names,
   network calls, environment-variable reads, credential handling.
   Verify: `ruff check src tests` and
   `grep -rnE "eval\(|exec\(|pickle|subprocess|os\.environ" src/`.
2. **Untrusted text** (context/query/generated text) stays inert: parsed and
   embedded only — never used as a path, command, or code.
3. **Resource bounds**: new loops must be bounded (cf. NFR-4); configuration
   validation lives in `DecoderConfig.__post_init__` (ERR-1).
4. **Logging/traces**: no secrets; bounded size (SEC-6).
5. **Dependencies**: justify any new runtime dependency (ADR required); keep
   the core at numpy + spacy.
6. **Prompt construction**: plain interpolation only (SEC-4); do not claim
   prompt-injection resistance anywhere in docs.

## Stop conditions (block publication)

- Any critical unresolved finding (code execution, secret leakage, unsafe
  deserialization).
- A new trust boundary without a `SECURITY.md` update.
