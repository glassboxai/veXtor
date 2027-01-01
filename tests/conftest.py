"""Shared fixtures for the test suite."""

from __future__ import annotations

import os
import platform

# The golden files pin embeddings byte for byte. OpenBLAS picks its kernels by
# CPU model and some of them (AVX-512) round the last bit differently, so the
# suite fixes the AVX2 kernel family before numpy is first imported. Library
# behavior is unaffected; export OPENBLAS_CORETYPE yourself to override it.
if platform.machine().lower() in {"x86_64", "amd64"}:
    os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")

import pytest

from vextor import SpacyCentroidEmbedder, SpacyGraphExtractor
from vextor.extraction import load_default_nlp


@pytest.fixture(scope="session")
def shared_nlp():
    """Shared spaCy pipeline (one model load per test session)."""
    return load_default_nlp()


@pytest.fixture(scope="session")
def extractor() -> SpacyGraphExtractor:
    return SpacyGraphExtractor()


@pytest.fixture(scope="session")
def legacy(shared_nlp) -> SpacyGraphExtractor:
    """The v1 extractor, kept for equivalence and regression tests."""
    return SpacyGraphExtractor(shared_nlp)


@pytest.fixture(scope="session")
def embedder(extractor: SpacyGraphExtractor) -> SpacyCentroidEmbedder:
    return SpacyCentroidEmbedder(extractor.nlp)
