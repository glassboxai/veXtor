"""Library exception hierarchy (SPEC §8, ERR-4)."""

from __future__ import annotations


class VextorError(Exception):
    """Base class for all veXtor exceptions."""


class ConfigurationError(VextorError, ValueError):
    """Invalid decoder configuration (SPEC ERR-1)."""


class TokenizerContractError(VextorError):
    """A tokenizer violates the documented contract (SPEC ERR-2)."""


class ModelContractError(VextorError):
    """A language model violates the documented contract (SPEC ERR-3)."""


class DecodingError(VextorError):
    """Decoding could not produce a result (SPEC ERR-5)."""
