"""Tests for the public demo interpreter bootstrap."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest


def _load_runtime() -> ModuleType:
    path = Path("examples/context_guidance/demo_runtime.py").resolve()
    spec = importlib.util.spec_from_file_location("demo_runtime", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("windows", "interpreter", "create_command"),
    [
        (True, ("Scripts", "python.exe"), "py -3.12 -m venv .venv"),
        (False, ("bin", "python"), "python3 -m venv .venv"),
    ],
)
def test_missing_huggingface_message_has_one_project_local_install_command(
    tmp_path: Path, windows: bool, interpreter: tuple[str, str], create_command: str
) -> None:
    runtime = _load_runtime()

    message = runtime.missing_huggingface_message(tmp_path, windows=windows)

    assert "ModuleNotFoundError" not in message
    assert str(tmp_path.joinpath(".venv", *interpreter)) in message
    assert create_command in message
    assert "pip install --upgrade pip" in message
    assert 'pip install -e ".[huggingface]"' in message


def test_context_chunks_preserve_each_paragraph_sent_to_the_llm() -> None:
    runtime = _load_runtime()

    chunks = runtime.context_chunks("First paragraph.\nStill first.\n\nSecond paragraph.")

    assert chunks == ("First paragraph.\nStill first.", "Second paragraph.")


def test_bootstrap_relaunches_with_existing_project_venv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _load_runtime()
    script = tmp_path.resolve() / "examples" / "context_guidance" / "run_demo.py"
    expected_python = runtime.venv_python_path(tmp_path.resolve())
    expected_python.parent.mkdir(parents=True)
    expected_python.touch()

    calls: list[tuple[list[str], bool]] = []

    class Completed:
        returncode = 0

    def fake_run(arguments: list[str], *, check: bool) -> Completed:
        calls.append((arguments, check))
        return Completed()

    monkeypatch.setattr(runtime.subprocess, "run", fake_run)
    monkeypatch.setattr(runtime.sys, "argv", [str(script)])

    with pytest.raises(SystemExit, match="0"):
        runtime.bootstrap_demo(script)

    assert calls == [([str(expected_python), str(script)], False)]

    # Already inside that environment: no relaunch, the source tree is used.
    monkeypatch.setattr(runtime.sys, "prefix", str(tmp_path.resolve() / ".venv"))
    monkeypatch.setattr(runtime.sys, "path", list(runtime.sys.path))
    assert runtime.bootstrap_demo(script) == tmp_path.resolve()
    assert len(calls) == 1
