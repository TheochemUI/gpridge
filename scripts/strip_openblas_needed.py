#!/usr/bin/env python3
"""Copy a DSO and drop DT_NEEDED libopenblas*.

libira.so from the campaign IRA tree DT_NEEDs libopenblas.so.0. That
maps cblas_sgemm_batch into gprn even after libgpr_optim static-includes
libopenblas.a, and torch AOTI then SIGSEGVs at 0x160. The copy lives in
the build dir so the prebuilt IRA tree is not mutated.

Usage: strip_openblas_needed.py <src.so> <dst.so>
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

NEEDED_RE = re.compile(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]")
OPENBLAS_RE = re.compile(r"^libopenblas", re.IGNORECASE)


def _run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, check=False, capture_output=True, text=True)


def _needed(binary: Path) -> list[str]:
    proc = _run(["readelf", "-d", str(binary)])
    if proc.returncode != 0:
        raise SystemExit(
            f"{binary}: readelf -d failed: "
            + (proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}")
        )
    return NEEDED_RE.findall(proc.stdout)


def _openblas_needed(binary: Path) -> list[str]:
    return [name for name in _needed(binary) if OPENBLAS_RE.search(name)]


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(f"usage: {argv[0]} <src.so> <dst.so>", file=sys.stderr)
        return 2
    src = Path(argv[1])
    dst = Path(argv[2])
    if not src.is_file():
        print(f"{src}: not a file", file=sys.stderr)
        return 1
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    leftover = _openblas_needed(dst)
    if not leftover:
        print(f"{dst}: no DT_NEEDED libopenblas")
        return 0
    patchelf = shutil.which("patchelf")
    if patchelf is None:
        print(
            f"{src} DT_NEEDs {leftover}; patchelf is required to drop it "
            "for use_openblas + UMA/IRA (or keep use_openblas=false)",
            file=sys.stderr,
        )
        return 1
    for name in leftover:
        proc = _run([patchelf, "--remove-needed", name, str(dst)])
        if proc.returncode != 0:
            print(
                f"patchelf --remove-needed {name} {dst} failed: "
                + (
                    proc.stderr.strip()
                    or proc.stdout.strip()
                    or f"exit {proc.returncode}"
                ),
                file=sys.stderr,
            )
            return 1
    still = _openblas_needed(dst)
    if still:
        print(f"{dst}: still DT_NEEDs {still}", file=sys.stderr)
        return 1
    print(f"{dst}: dropped {leftover}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
