#!/usr/bin/env python3
"""Ask eb-stack for the Spack, EasyBuild, and conda recipe SBOMs.

The recipe documents are the planned CycloneDX 1.5 SBOM and the SPDX
documents ``package inspect`` writes. This script does not parse the recipes.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def eb_stack() -> str:
    chosen = os.environ.get("EB_STACK", "eb-stack")
    if os.path.sep in chosen or Path(chosen).is_file():
        return chosen
    found = shutil.which(chosen)
    if found is None:
        raise SystemExit(f"eb-stack not found: {chosen}")
    return found


def inspect(binary: str, source: Path, recipe_format: str, out_dir: Path, toolchain: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    command = [
        binary,
        "package",
        "inspect",
        "--source",
        str(source),
        "--format",
        recipe_format,
        "--toolchain",
        toolchain,
        "--out-dir",
        str(out_dir),
    ]
    print(" ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "build" / "recipe-sbom")
    parser.add_argument("--toolchain", default="foss/2026.1")
    args = parser.parse_args()
    binary = eb_stack()
    inspect(
        binary,
        ROOT / "packaging" / "spack" / "packages" / "gpridge" / "package.py",
        "spack",
        args.out_dir / "spack",
        args.toolchain,
    )
    recipe = ROOT / "packaging" / "conda" / "recipe.yaml"
    if recipe.is_file():
        inspect(binary, recipe, "conda-forge", args.out_dir / "conda", args.toolchain)
    easyconfigs = sorted(ROOT.glob("**/*.eb"))
    if not easyconfigs:
        print(
            "no checked-in .eb file; EasyBuild SBOM is produced by "
            "`eb-stack package inspect --format easybuild` after "
            "easybuild/generate_easyconfig.py writes one",
            file=sys.stderr,
        )
    for easyconfig in easyconfigs:
        name = easyconfig.stem
        inspect(binary, easyconfig, "easybuild", args.out_dir / "easybuild" / name, args.toolchain)


if __name__ == "__main__":
    main()
