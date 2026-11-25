#!/usr/bin/env python3
"""Generate the optional recipe-level SBOM with eb-stack package inspect."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eb-stack", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--format", default="spack")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sha", type=Path, required=True)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="gpridge-recipe-sbom-") as directory:
        out_dir = Path(directory)
        subprocess.run(
            [
                args.eb_stack,
                "package",
                "inspect",
                "--source",
                str(args.source),
                "--format",
                args.format,
                "--toolchain",
                "system",
                "--out-dir",
                str(out_dir),
            ],
            check=True,
        )
        generated = out_dir / "package.sbom.cdx.json"
        if not generated.is_file():
            raise FileNotFoundError(f"eb-stack did not write {generated}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(generated, args.output)
    args.sha.parent.mkdir(parents=True, exist_ok=True)
    args.sha.write_text(
        hashlib.sha256(args.output.read_bytes()).hexdigest() + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
