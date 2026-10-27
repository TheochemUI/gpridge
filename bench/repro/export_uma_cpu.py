#!/usr/bin/env python3
"""Compile a UMA oracle for AVX2 independently of the build host's ISA."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
import time
import zipfile


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exporter", type=Path, required=True)
    parser.add_argument("--compiler", required=True)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("export_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    export_args = args.export_args
    if export_args[:1] == ["--"]:
        export_args = export_args[1:]
    if "--out" not in export_args:
        parser.error("the exporter arguments must include --out")
    package = Path(export_args[export_args.index("--out") + 1]).resolve()
    if package.exists():
        raise FileExistsError(package)
    compiler = shutil.which(args.compiler)
    if compiler is None:
        parser.error("C++ compiler was not found")
    exporter = args.exporter.resolve(strict=True)
    args.record.parent.mkdir(parents=True, exist_ok=True)
    build = args.record.parent / "build"
    build.mkdir(exist_ok=True)
    wrapper = build / "cxx-avx2"
    # AOTInductor emits -march=native for the wrapper as well as its kernels.
    # Selecting 256-bit vectors alone does not constrain wrapper instructions.
    wrapper.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "arguments = sys.argv[1:]\n"
        "if any('avx512' in arg.lower() for arg in arguments):\n"
        "    raise SystemExit('AVX-512 flags contradict the AVX2 target')\n"
        "arguments = [arg for arg in arguments if not arg.startswith(('-march=', '-mtune='))]\n"
        f"os.execv({compiler!r}, [{compiler!r}, *arguments, '-march=x86-64-v3', '-mtune=generic'])\n"
    )
    wrapper.chmod(0o755)
    os.environ["CXX"] = str(wrapper.resolve())
    os.environ["ATEN_CPU_CAPABILITY"] = "avx2"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str((build / "inductor").resolve())
    os.environ["TMPDIR"] = str(build.resolve())
    import torch
    from torch._inductor import config

    config.cpp.simdlen = 256
    config.cpp.cxx = (str(wrapper.resolve()),)
    record = {
        "target": "x86-64-v3",
        "simd_bits": 256,
        "compiler": compiler,
        "exporter": str(exporter),
        "exporter_sha256": sha(exporter),
        "compiler_wrapper_sha256": sha(wrapper),
        "arguments": export_args,
        "torch": torch.__version__,
        "fairchem_core": importlib.metadata.version("fairchem-core"),
    }
    with args.record.open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    started = time.monotonic()
    sys.argv = [str(exporter), *export_args]
    code = 1
    try:
        runpy.run_path(str(exporter), run_name="__main__")
        code = 0
    except SystemExit as exc:
        code = exc.code or 0
    finally:
        record["wall_s"] = time.monotonic() - started
        record["exit_code"] = code
        if package.exists():
            record["package_sha256"] = sha(package)
            with zipfile.ZipFile(package) as archive:
                metadata = {
                    name: json.loads(archive.read(name))
                    for name in archive.namelist()
                    if name.endswith("_metadata.json")
                }
            record["metadata"] = metadata
            if any(
                "AVX512" in value.get("AOTI_CPU_ISA", "").upper()
                for value in metadata.values()
            ):
                code = record["exit_code"] = 2
        args.record.write_text(json.dumps(record, indent=2) + "\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
