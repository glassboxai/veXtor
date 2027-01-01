"""Runtime bootstrap shared by the public GPT-2 context-guidance examples.

The library itself intentionally does not depend on Hugging Face.  These
examples do, so running them with a global Python must reliably select the
project virtual environment before optional dependencies are imported.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path


def venv_python_path(project_root: Path, *, windows: bool | None = None) -> Path:
    """Return the interpreter path of the checkout's ``.venv`` on this platform."""
    if windows is None:
        windows = os.name == "nt"
    if windows:
        return project_root / ".venv" / "Scripts" / "python.exe"
    return project_root / ".venv" / "bin" / "python"


def bootstrap_demo(script_path: Path) -> Path:
    """Select the checkout's virtual environment and source tree.

    When ``.venv`` exists and another interpreter is running, rerun the script
    with it before importing Transformers.  This keeps a globally installed
    Python from accidentally determining which optional packages a demo uses.
    """
    project_root = script_path.resolve().parents[2]
    venv_python = venv_python_path(project_root)

    # Compare prefixes, not executables: on POSIX ``.venv/bin/python`` is a
    # symlink that resolves to the base interpreter.
    running_in_venv = Path(sys.prefix).resolve() == (project_root / ".venv").resolve()
    if venv_python.is_file() and not running_in_venv:
        # ``os.execv`` has platform-specific replacement behaviour on Windows
        # that can suppress the child program's console output.  A subprocess
        # preserves the command's output and return code reliably.
        completed = subprocess.run(
            [str(venv_python), str(script_path.resolve()), *sys.argv[1:]],
            check=False,
        )
        raise SystemExit(completed.returncode)

    project_src = project_root / "src"
    if str(project_src) not in sys.path:
        sys.path.insert(0, str(project_src))
    return project_root


def missing_huggingface_message(project_root: Path, *, windows: bool | None = None) -> str:
    """Return the stable remediation shown when the optional demo extra is absent."""
    if windows is None:
        windows = os.name == "nt"
    python_path = venv_python_path(project_root, windows=windows)
    run = f'& "{python_path}"' if windows else f'"{python_path}"'
    create = "py -3.12 -m venv .venv" if windows else "python3 -m venv .venv"
    if not python_path.is_file():
        return (
            "The public GPT-2 demos need a project virtual environment and the "
            "optional Hugging Face extra. This checkout has no `.venv` yet.\n\n"
            "Create it with Python 3.10 or newer, then prepare it once from "
            "the repository root:\n"
            f"  {create}\n"
            f"  {run} -m pip install --upgrade pip\n"
            f'  {run} -m pip install -e ".[huggingface]"\n'
            f"  {run} -m spacy download en_core_web_md\n\n"
            "Then rerun the same command. The veXtor core deliberately remains "
            "free of Transformers and Torch."
        )
    return (
        "The public GPT-2 demos need the optional Hugging Face extra, which is "
        "not installed in this project's virtual environment.\n\n"
        "Install it once from the repository root:\n"
        f'  {run} -m pip install -e ".[huggingface]"\n\n'
        "Then rerun the same command. The veXtor core deliberately remains "
        "free of Transformers and Torch."
    )


def context_chunks(context: str) -> tuple[str, ...]:
    """Return the paragraph chunks inserted unchanged into the LLM Text field."""
    return tuple(chunk.strip() for chunk in re.split(r"\n\s*\n", context) if chunk.strip())


def print_context_chunks(context: str) -> None:
    """Show every context chunk shared by the raw and guided prompts."""
    print("LLM context chunks (identical for raw GPT-2 and veXtor):")
    for index, chunk in enumerate(context_chunks(context), start=1):
        print(f"  [{index}] {chunk}")
