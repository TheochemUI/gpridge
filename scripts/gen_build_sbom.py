#!/usr/bin/env python3
"""Write gpridge's build SBOM by calling eb-stack.

eb-stack owns the documents. This script selects the inputs eb-stack's
``inventory sbom`` command reads, copies the three documents to the names
meson installs, and writes the digest the C library embeds. The digest is
the SHA-256 of the CycloneDX, SPDX 2.3, and SPDX 3.0 bytes concatenated in
that order. It is not stored inside the documents.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def epoch() -> str:
    value = os.environ.get("SOURCE_DATE_EPOCH", "").strip()
    if not value:
        return "0"
    if value.startswith("-") or not value.isdigit():
        raise SystemExit(f"SOURCE_DATE_EPOCH is not a non-negative integer: {value}")
    return value


def existing_dir(path: Path) -> Path | None:
    return path if path.is_dir() else None


def vendor_dirs(root: Path) -> list[Path]:
    """Cargo vendor trees. A missing tree is skipped, not an error."""
    found: list[Path] = []
    cargo_home = root / "subprojects" / "cargo-home"
    if cargo_home.is_dir():
        found.append(cargo_home)
    subprojects = root / "subprojects"
    if not subprojects.is_dir():
        return found
    seen = {cargo_home.resolve()} if cargo_home.is_dir() else set()
    for checksum in subprojects.rglob(".cargo-checksum.json"):
        vendor = checksum.parent
        if vendor.name == "vendor":
            candidate = vendor
        else:
            candidate = vendor.parent if vendor.parent.name == "vendor" else vendor
        resolved = candidate.resolve()
        if resolved in seen or not candidate.is_dir():
            continue
        seen.add(resolved)
        found.append(candidate)
    return found


def depfile_escape(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace(" ", "\\ ")


def write_depfile(path: Path, target: Path, deps: list[Path]) -> None:
    unique = []
    seen = set()
    for dep in deps:
        if not dep.exists():
            continue
        key = str(dep.resolve())
        if key in seen:
            continue
        seen.add(key)
        unique.append(dep)
    body = depfile_escape(target) + ": " + " ".join(depfile_escape(dep) for dep in unique)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body + "\n", encoding="utf-8")


def collect_deps(root: Path) -> list[Path]:
    deps = [
        root / "meson.build",
        root / "pyproject.toml",
        root / "pixi.lock",
    ]
    wraps = root / "subprojects"
    if wraps.is_dir():
        deps.extend(wraps.glob("*.wrap"))
    python_root = root / "python" / "gpr_optim"
    if python_root.is_dir():
        deps.extend(path for path in python_root.rglob("*") if path.is_file())
    for vendor in vendor_dirs(root):
        deps.extend(path for path in vendor.rglob(".cargo-checksum.json") if path.is_file())
    return deps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eb-stack", default=os.environ.get("EB_STACK", "eb-stack"))
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--license", default="MIT")
    parser.add_argument("--cdx", type=Path, required=True)
    parser.add_argument("--spdx", type=Path, required=True)
    parser.add_argument("--spdx3", type=Path, required=True)
    parser.add_argument("--sha", type=Path, required=True)
    parser.add_argument("--header", type=Path, required=True)
    parser.add_argument("--depfile", type=Path)
    parser.add_argument("--meson-info", type=Path)
    args = parser.parse_args()

    root = args.source_root.resolve()
    eb_stack = args.eb_stack
    if os.path.sep not in eb_stack and not Path(eb_stack).is_file():
        found = shutil.which(eb_stack)
        if found is None:
            raise SystemExit(f"eb-stack not found: {eb_stack}")
        eb_stack = found

    stamp = epoch()
    command = [
        eb_stack,
        "inventory",
        "sbom",
        "--name",
        args.name,
        "--version",
        args.version,
        "--license",
        args.license,
        "--source-root",
        str(root),
        "--source-date-epoch",
        stamp,
        "--out-dir",
    ]
    with tempfile.TemporaryDirectory(prefix="gpridge-sbom-") as staging:
        command.append(staging)
        wraps = existing_dir(root / "subprojects")
        if wraps is not None and any(wraps.glob("*.wrap")):
            command.extend(["--meson-wraps", str(wraps)])
        meson_build = root / "meson.build"
        if meson_build.is_file():
            command.extend(["--meson-build", str(meson_build)])
        info = args.meson_info
        if info is None:
            info = root / "meson-info"
        if (info / "intro-dependencies.json").is_file():
            command.extend(["--meson-info", str(info)])
        lock = root / "pixi.lock"
        if lock.is_file():
            command.extend(["--pixi-lock", str(lock)])
        project = root / "pyproject.toml"
        if project.is_file():
            command.extend(["--pyproject", str(project)])
        python_root = existing_dir(root / "python" / "gpr_optim")
        if python_root is not None:
            command.extend(["--python-root", str(python_root)])
        for vendor in vendor_dirs(root):
            command.extend(["--vendor-dir", str(vendor)])
        subprocess.run(command, check=True)
        stage = Path(staging)
        documents = [
            (stage / "inventory.cdx.json", args.cdx),
            (stage / "inventory.spdx.json", args.spdx),
            (stage / "inventory.spdx3.json", args.spdx3),
        ]
        digest = hashlib.sha256()
        for source, _dest in documents:
            digest.update(source.read_bytes())
        hexdigest = digest.hexdigest()
        for source, dest in documents:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(source.read_bytes())
    args.sha.parent.mkdir(parents=True, exist_ok=True)
    args.sha.write_text(hexdigest + "\n", encoding="utf-8")
    args.header.parent.mkdir(parents=True, exist_ok=True)
    args.header.write_text(
        "\n".join(
            [
                "#ifndef GPR_SBOM_DIGEST_H",
                "#define GPR_SBOM_DIGEST_H",
                f'#define GPR_SBOM_SHA256 "{hexdigest}"',
                f'#define GPR_SOURCE_DATE_EPOCH "{stamp}"',
                "#endif",
                "",
            ]
        ),
        encoding="utf-8",
    )
    if args.depfile is not None:
        write_depfile(args.depfile, args.cdx, collect_deps(root))


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from error
