#!/usr/bin/env python3
"""Generate the optional recipe SBOM with eb-stack package inspect."""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import tempfile
from pathlib import Path


def inspect_output_option(tool: str) -> str | None:
    result = subprocess.run(
        [tool, "package", "inspect", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        for option in ("--out-dir", "--sbom-out"):
            if re.search(rf"(?m)^\s*{option}(?:[\s=]|$)", result.stdout):
                return option
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eb-stack", required=True)
    parser.add_argument(
        "--probe", action="store_true", help="Check for a supported inspect CLI"
    )
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sha", type=Path)
    args = parser.parse_args()

    option = inspect_output_option(args.eb_stack)
    if args.probe:
        raise SystemExit(0 if option else 1)
    if not (args.source and args.output and args.sha):
        parser.error("--source, --output and --sha are required for generation")
    if option is None:
        parser.error("eb-stack package inspect needs --out-dir or --sbom-out")

    command = [args.eb_stack, "package", "inspect", "--source", str(args.source)]
    with tempfile.TemporaryDirectory(prefix="gpridge-recipe-sbom-") as directory:
        if option == "--out-dir":
            command.extend(["--toolchain", "system", option, directory])
            generated = Path(directory) / "package.sbom.cdx.json"
        else:
            generated = Path(directory) / "recipe.cdx.json"
            command.extend([option, str(generated)])
        subprocess.run(command, check=True)
        if not generated.is_file():
            raise FileNotFoundError(f"eb-stack did not write {generated}")
        payload = generated.read_bytes()
    args.output.write_bytes(payload)
    args.sha.write_text(hashlib.sha256(payload).hexdigest() + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
