"""Command-line export of a veXtor graph for the NeXis viewer.

Usage::

    python -m vextor_nexis export --query "Who developed relativity?" --out graph.json

The command only reads the public veXtor API and writes one JSON file; it
never starts a decoder or a server (SPEC NFR-API-6).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .export import build_export, write_export


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, build the export and write it to ``--out``."""
    parser = argparse.ArgumentParser(prog="vextor-nexis")
    subcommands = parser.add_subparsers(dest="command", required=True)
    export = subcommands.add_parser("export", help="Export a veXtor graph as JSON")
    export.add_argument("--query", required=True, help="Query whose graph is exported")
    export.add_argument("--context", default=None, help="Optional context to extract as well")
    export.add_argument("--out", type=Path, required=True, help="Destination JSON file")
    args = parser.parse_args(argv)

    payload = build_export(args.query, args.context)
    written = write_export(args.out, payload)
    print(
        f"{written} nodes={payload['metadata']['node_count']} "
        f"edges={payload['metadata']['edge_count']}"
    )
    return 0
