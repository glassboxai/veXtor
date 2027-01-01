"""Unit tests for the optional Hugging Face adapter (NFR-API-2, NFR-API-3).

The adapter is exercised with lightweight fakes so the fast suite never
downloads a model or requires the ``huggingface`` extra at import time.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import ClassVar

import pytest

try:
    import torch
except ImportError:  # pragma: no cover - exercised only without the extra
    pytest.skip(
        "the Hugging Face adapter tests require the 'huggingface' extra",
        allow_module_level=True,
    )

from vextor import VextorError
from vextor.backends.huggingface import (
    HuggingFaceModel,
    HuggingFaceTokenizerAdapter,
    load_causal_lm,
)


class FakeTokenizer:
    """Minimal ``transformers`` tokenizer surface used by the adapter."""

    def __init__(self, eos_token_id: int | None = 0, vocab_size: int = 5) -> None:
        self.eos_token_id = eos_token_id
        self.vocab_size = vocab_size
        self.pad_token = None
        self.decoded_with: list[int] | None = None

    def encode(self, text: str) -> list[int]:
        return [1, 2, 3]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        self.decoded_with = list(token_ids)
        return "decoded text"


class FakeCausalLM:
    """Minimal causal LM returning a fixed ``(1, 1, vocab)`` logits tensor."""

    def __init__(self, vocab_size: int = 5) -> None:
        self.vocab_size = vocab_size
        self.device: torch.device | None = None
        self.eval_called = False

    def to(self, device: torch.device) -> FakeCausalLM:
        self.device = device
        return self

    def eval(self) -> FakeCausalLM:
        self.eval_called = True
        return self

    def __call__(self, input_ids: torch.Tensor) -> SimpleNamespace:
        logits = torch.zeros((1, 1, self.vocab_size), dtype=torch.float32)
        logits[0, 0, 1] = 3.0
        return SimpleNamespace(logits=logits)


class TestTokenizerAdapter:
    def test_eos_token_id_is_exposed(self) -> None:
        adapter = HuggingFaceTokenizerAdapter(FakeTokenizer(eos_token_id=7))
        assert adapter.eos_token_id == 7

    def test_missing_eos_token_id_raises(self) -> None:
        adapter = HuggingFaceTokenizerAdapter(FakeTokenizer(eos_token_id=None))
        with pytest.raises(VextorError):
            _ = adapter.eos_token_id

    def test_encode_returns_a_list_of_ids(self) -> None:
        adapter = HuggingFaceTokenizerAdapter(FakeTokenizer())
        assert adapter.encode("hello") == [1, 2, 3]

    def test_decode_skips_special_tokens(self) -> None:
        tokenizer = FakeTokenizer()
        adapter = HuggingFaceTokenizerAdapter(tokenizer)
        assert adapter.decode((4, 5)) == "decoded text"
        assert tokenizer.decoded_with == [4, 5]


class TestModelAdapter:
    def test_model_is_moved_to_device_and_switched_to_eval(self) -> None:
        model = FakeCausalLM()
        HuggingFaceModel(model, "cpu")
        assert model.device == torch.device("cpu")
        assert model.eval_called is True

    def test_next_token_logits_returns_full_vocabulary(self) -> None:
        adapter = HuggingFaceModel(FakeCausalLM(vocab_size=5), "cpu")
        logits = adapter.next_token_logits([1, 2, 3])
        assert len(logits) == 5
        assert logits[1] == 3.0
        assert all(isinstance(value, float) for value in logits)


class FakeAutoTokenizer:
    """Stand-in for ``transformers.AutoTokenizer`` (no download, no network)."""

    calls: ClassVar[list[str]] = []
    last: FakeAutoTokenizer | None = None
    pad_token_default: str | None = None

    def __init__(self) -> None:
        self.pad_token: str | None = type(self).pad_token_default
        self.eos_token: str | None = "<eos>"
        self.added: dict[str, str] | None = None
        self.vocab_size = 5

    @classmethod
    def from_pretrained(cls, model_id: str) -> FakeAutoTokenizer:
        cls.calls.append(model_id)
        cls.last = cls()
        return cls.last

    def add_special_tokens(self, mapping: dict[str, str]) -> int:
        self.added = dict(mapping)
        self.pad_token = mapping["pad_token"]
        return 1

    def __len__(self) -> int:
        return self.vocab_size + (1 if self.added is not None else 0)


class FakeAutoModelForCausalLM:
    """Stand-in for ``transformers.AutoModelForCausalLM``."""

    calls: ClassVar[list[str]] = []
    last: FakeAutoModelForCausalLM | None = None

    def __init__(self) -> None:
        self.resized_to: int | None = None
        self.device: torch.device | None = None
        self.eval_called = False

    @classmethod
    def from_pretrained(cls, model_id: str) -> FakeAutoModelForCausalLM:
        cls.calls.append(model_id)
        cls.last = cls()
        return cls.last

    def resize_token_embeddings(self, size: int) -> FakeAutoModelForCausalLM:
        self.resized_to = size
        return self

    def to(self, device: torch.device) -> FakeAutoModelForCausalLM:
        self.device = device
        return self

    def eval(self) -> FakeAutoModelForCausalLM:
        self.eval_called = True
        return self


@pytest.fixture
def fake_transformers(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Install a fake ``transformers`` module for the duration of a test."""
    FakeAutoTokenizer.calls = []
    FakeAutoTokenizer.last = None
    FakeAutoTokenizer.pad_token_default = None
    FakeAutoModelForCausalLM.calls = []
    FakeAutoModelForCausalLM.last = None
    module = SimpleNamespace(
        AutoTokenizer=FakeAutoTokenizer,
        AutoModelForCausalLM=FakeAutoModelForCausalLM,
    )
    monkeypatch.setitem(sys.modules, "transformers", module)
    return module


class TestLoadCausalLM:
    def test_requested_model_id_reaches_both_auto_factories(
        self, fake_transformers: SimpleNamespace
    ) -> None:
        load_causal_lm("HuggingFaceTB/SmolLM2-135M", "cpu")
        assert FakeAutoTokenizer.calls == ["HuggingFaceTB/SmolLM2-135M"]
        assert FakeAutoModelForCausalLM.calls == ["HuggingFaceTB/SmolLM2-135M"]

    def test_default_model_id_is_gpt2(self, fake_transformers: SimpleNamespace) -> None:
        load_causal_lm(device="cpu")
        assert FakeAutoTokenizer.calls == ["gpt2"]
        assert FakeAutoModelForCausalLM.calls == ["gpt2"]

    def test_missing_pad_token_falls_back_to_eos_and_resizes(
        self, fake_transformers: SimpleNamespace
    ) -> None:
        load_causal_lm("distilgpt2", "cpu")
        tokenizer = FakeAutoTokenizer.last
        model = FakeAutoModelForCausalLM.last
        assert tokenizer is not None and model is not None
        assert tokenizer.added == {"pad_token": "<eos>"}
        assert model.resized_to == len(tokenizer) == 6

    def test_explicit_pad_token_is_used(self, fake_transformers: SimpleNamespace) -> None:
        load_causal_lm("gpt2", "cpu", pad_token="[PAD]")
        tokenizer = FakeAutoTokenizer.last
        assert tokenizer is not None
        assert tokenizer.added == {"pad_token": "[PAD]"}

    def test_existing_pad_token_is_not_resized(
        self, fake_transformers: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(FakeAutoTokenizer, "pad_token_default", "<pad>")
        load_causal_lm("gpt2", "cpu")
        assert FakeAutoTokenizer.last is not None
        assert FakeAutoTokenizer.last.added is None
        assert FakeAutoModelForCausalLM.last is not None
        assert FakeAutoModelForCausalLM.last.resized_to is None

    def test_adapters_are_returned_and_ready(
        self, fake_transformers: SimpleNamespace
    ) -> None:
        model, tokenizer = load_causal_lm("gpt2", "cpu")
        assert isinstance(model, HuggingFaceModel)
        assert isinstance(tokenizer, HuggingFaceTokenizerAdapter)
        assert FakeAutoModelForCausalLM.last is not None
        assert FakeAutoModelForCausalLM.last.eval_called is True

    def test_missing_extra_names_the_install_command(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "transformers", None)
        with pytest.raises(ImportError, match=r"vextor\[huggingface\]"):
            load_causal_lm("gpt2", "cpu")
