#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""Generate or check codemeta.json at the repository root from CITATION.cff via cffconvert."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CITATION = ROOT / "CITATION.cff"
CODEMETA = ROOT / "codemeta.json"


def expected_codemeta() -> str:
    proc = subprocess.run(
        ["cffconvert", "-f", "codemeta", "-i", str(CITATION)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(proc.stdout)
    return json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--write", action="store_true", help="write codemeta.json from CITATION.cff"
    )
    group.add_argument(
        "--check",
        action="store_true",
        help="fail when codemeta.json differs from CITATION.cff",
    )
    args = parser.parse_args()

    rendered = expected_codemeta()
    if args.write:
        CODEMETA.write_text(rendered, encoding="utf-8")
        print(f"wrote {CODEMETA.relative_to(ROOT)} from {CITATION.relative_to(ROOT)}")
        return 0

    if not CODEMETA.is_file():
        print(
            "codemeta.json is missing; run 'pixi run -e docs python scripts/gen_codemeta.py --write'",
            file=sys.stderr,
        )
        return 1

    current = CODEMETA.read_text(encoding="utf-8")
    if current != rendered:
        print(
            "codemeta.json differs from CITATION.cff; run 'pixi run -e docs python scripts/gen_codemeta.py --write'",
            file=sys.stderr,
        )
        return 1

    print("codemeta.json matches CITATION.cff")
    return 0


if __name__ == "__main__":
    sys.exit(main())
