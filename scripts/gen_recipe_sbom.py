#!/usr/bin/env python3
"""Generate the optional recipe SBOM with eb-stack package inspect."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import tempfile
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eb-stack", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sha", type=Path, required=True)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="gpridge-recipe-sbom-") as directory:
        generated = Path(directory) / "recipe.cdx.json"
        subprocess.run(
            [
                args.eb_stack,
                "package",
                "inspect",
                "--source",
                str(args.source),
                "--sbom-out",
                str(generated),
            ],
            check=True,
        )
        if not generated.is_file():
            raise FileNotFoundError(f"eb-stack did not write {generated}")
        args.output.write_bytes(generated.read_bytes())
    args.sha.write_text(
        hashlib.sha256(args.output.read_bytes()).hexdigest() + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
