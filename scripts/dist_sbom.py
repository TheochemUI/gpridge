#!/usr/bin/env python3
"""Put the build SBOM in a meson dist tree when eb-stack is available.

meson sets MESON_DIST_ROOT, MESON_SOURCE_ROOT, and MESON_BUILD_ROOT.
A configure that disabled the SBOM leaves the archive without these files.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    dist = Path(os.environ["MESON_DIST_ROOT"])
    source = Path(os.environ.get("MESON_SOURCE_ROOT", ROOT))
    build = Path(os.environ["MESON_BUILD_ROOT"])
    mode_file = build / "sbom-mode.txt"
    mode = mode_file.read_text(encoding="utf-8").strip() if mode_file.is_file() else "auto"
    if mode == "disabled":
        return
    if shutil.which(os.environ.get("EB_STACK", "eb-stack")) is None and "EB_STACK" not in os.environ:
        if mode == "enabled":
            raise SystemExit("sbom is enabled but eb-stack is not on PATH")
        print("dist_sbom: eb-stack is not on PATH; sdist has no SBOM", file=sys.stderr)
        return
    out = dist / "share" / "gpridge" / "sbom"
    out.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(ROOT / "scripts" / "gen_build_sbom.py"),
        "--source-root",
        str(source),
        "--name",
        "gpr_optim",
        "--version",
        _version(source),
        "--license",
        "MIT",
        "--cdx",
        str(out / "gpridge.cdx.json"),
        "--spdx",
        str(out / "gpridge.spdx.json"),
        "--spdx3",
        str(out / "gpridge.spdx3.json"),
        "--sha",
        str(out / "gpridge.sbom.sha256"),
        "--header",
        str(out / "gpr_sbom_digest.h"),
    ]
    if os.environ.get("EB_STACK"):
        command.extend(["--eb-stack", os.environ["EB_STACK"]])
    subprocess.run(command, check=True)
    package = dist / "python" / "gpr_optim" / "sbom"
    package.mkdir(parents=True, exist_ok=True)
    for name in (
        "gpridge.cdx.json",
        "gpridge.spdx.json",
        "gpridge.spdx3.json",
        "gpridge.sbom.sha256",
    ):
        shutil.copyfile(out / name, package / name)


def _version(source: Path) -> str:
    for line in (source / "meson.build").read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("version:"):
            return stripped.split("'")[1]
    return "0"


if __name__ == "__main__":
    main()
