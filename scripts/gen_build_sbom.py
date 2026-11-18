#!/usr/bin/env python3
"""Install the build SBOM and the digest the C library embeds.

``gpr_optim.component_registry`` is the only reader of the component
record. This script copies the three documents to the names meson
installs and writes the digest header. The digest is the SHA-256 of the
CycloneDX, SPDX 2.3, and SPDX 3.0 bytes concatenated in that order. It is
not stored inside the documents.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import tempfile
from pathlib import Path


def epoch() -> str:
    value = os.environ.get("SOURCE_DATE_EPOCH", "").strip()
    if not value:
        return "0"
    if value.startswith("-") or not value.isdigit():
        raise SystemExit(f"SOURCE_DATE_EPOCH is not a non-negative integer: {value}")
    return value


def registry_module():
    path = Path(__file__).resolve().parents[1] / "python" / "gpr_optim" / "component_registry.py"
    spec = importlib.util.spec_from_file_location("gpr_component_registry", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def collect_deps(root: Path, vendor_dirs) -> list[Path]:
    deps = [
        root / "meson.build",
        root / "pyproject.toml",
        root / "pixi.lock",
        root / "python" / "gpr_optim" / "component_registry.py",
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

    registry = registry_module()
    root = args.source_root.resolve()
    stamp = epoch()
    with tempfile.TemporaryDirectory(prefix="gpridge-sbom-") as staging:
        stage = Path(staging)
        registry.write_documents(
            root=root,
            name=args.name,
            version=args.version,
            license_text=args.license,
            epoch=stamp,
            eb_stack=args.eb_stack,
            out_dir=stage,
            meson_info=args.meson_info,
        )
        documents = [
            (stage / "inventory.cdx.json", args.cdx),
            (stage / "inventory.spdx.json", args.spdx),
            (stage / "inventory.spdx3.json", args.spdx3),
        ]
        hexdigest = registry.document_digest([source for source, _dest in documents])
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
        write_depfile(args.depfile, args.cdx, collect_deps(root, registry.vendor_dirs))


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from error
    except FileNotFoundError as error:
        executable = error.filename or "required executable"
        raise SystemExit(f"SBOM generation could not find {executable}") from error
