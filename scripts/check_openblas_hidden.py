#!/usr/bin/env python3
"""Fail if a UMA/metatomic binary still exposes OpenBLAS CBLAS.

Shared libopenblas.so.0 on gprn/libgpr_optim makes torch AOTI bind
cblas_sgemm_batch to OpenBLAS inner_small_matrix_thread, which SIGSEGVs
at 0x160 on the first UmaPot force. The UMA+OpenBLAS link must therefore
static-include libopenblas.a and keep cblas_sgemm_batch out of .dynsym.

Pass when every given binary has no DT_NEEDED libopenblas, no ldd
libopenblas, and no dynamic cblas_sgemm_batch. Used for use_rgpot_uma
and use_rgpot_metatomic builds.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

NEEDED_RE = re.compile(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]")
OPENBLAS_NEEDED_RE = re.compile(r"^libopenblas", re.IGNORECASE)
CBLAS_BATCH_RE = re.compile(r"\bcblas_sgemm_batch\b")
LDD_OPENBLAS_RE = re.compile(r"libopenblas", re.IGNORECASE)


def _run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, check=False, capture_output=True, text=True)


def _needed(binary: Path) -> tuple[list[str], str | None]:
    proc = _run(["readelf", "-d", str(binary)])
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        return [], f"{binary}: readelf -d failed: {err}"
    return NEEDED_RE.findall(proc.stdout), None


def _dynsym(binary: Path) -> tuple[str, str | None]:
    proc = _run(["nm", "-D", str(binary)])
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        return "", f"{binary}: nm -D failed: {err}"
    return proc.stdout, None


def _ldd_openblas(binary: Path) -> tuple[list[str], str | None]:
    proc = _run(["ldd", str(binary)])
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        return [], f"{binary}: ldd failed: {err}"
    hits = [line.strip() for line in proc.stdout.splitlines() if LDD_OPENBLAS_RE.search(line)]
    return hits, None


def _check(binary: Path) -> list[str]:
    errors: list[str] = []
    if not binary.is_file():
        return [f"{binary}: not a file"]
    needed, needed_err = _needed(binary)
    if needed_err:
        errors.append(needed_err)
    else:
        ob_needed = [name for name in needed if OPENBLAS_NEEDED_RE.search(name)]
        if ob_needed:
            errors.append(f"{binary}: DT_NEEDED {ob_needed}")
    dyn, dyn_err = _dynsym(binary)
    if dyn_err:
        errors.append(dyn_err)
    elif CBLAS_BATCH_RE.search(dyn):
        errors.append(f"{binary}: dynsym still exports cblas_sgemm_batch")
    ldd_hits, ldd_err = _ldd_openblas(binary)
    if ldd_err:
        errors.append(ldd_err)
    elif ldd_hits:
        errors.append(f"{binary}: ldd still maps OpenBLAS: {ldd_hits}")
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
