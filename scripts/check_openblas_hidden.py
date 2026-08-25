#!/usr/bin/env python3
"""Fail if a UMA/metatomic binary still exports OpenBLAS CBLAS.

Shared libopenblas.so.0 on gprn/libgpr_optim makes torch AOTI bind
cblas_sgemm_batch to OpenBLAS inner_small_matrix_thread, which SIGSEGVs
at 0x160 on the first UmaPot force. The UMA+OpenBLAS link must therefore
static-include libopenblas.a and keep cblas_sgemm_batch out of .dynsym.

Pass when every given binary has no DT_NEEDED libopenblas and no dynamic
cblas_sgemm_batch. Used for use_rgpot_uma / use_rgpot_metatomic builds.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

NEEDED_RE = re.compile(
    r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]"
)
OPENBLAS_NEEDED_RE = re.compile(r"^libopenblas", re.IGNORECASE)
CBLAS_BATCH_RE = re.compile(r"\bcblas_sgemm_batch\b")


def _needed(binary: Path) -> list[str]:
    proc = subprocess.run(
        ["readelf", "-d", str(binary)],
        check=True,
        capture_output=True,
        text=True,
    )
    return NEEDED_RE.findall(proc.stdout)


def _dynsym(binary: Path) -> str:
    proc = subprocess.run(
        ["nm", "-D", str(binary)],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return ""
    return proc.stdout


def _check(binary: Path) -> list[str]:
    errors: list[str] = []
    if not binary.is_file():
        return [f"{binary}: not a file"]
    needed = [name for name in _needed(binary) if OPENBLAS_NEEDED_RE.search(name)]
    if needed:
        errors.append(f"{binary}: DT_NEEDED {needed}")
    dyn = _dynsym(binary)
    if CBLAS_BATCH_RE.search(dyn):
        errors.append(f"{binary}: dynsym still exports cblas_sgemm_batch")
    return errors


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(f"usage: {argv[0]} <binary> [binary...]", file=sys.stderr)
        return 2
    errors: list[str] = []
    for raw in argv[1:]:
        errors.extend(_check(Path(raw)))
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print("openblas cblas hidden: " + " ".join(argv[1:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
