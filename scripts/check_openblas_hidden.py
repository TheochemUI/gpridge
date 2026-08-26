#!/usr/bin/env python3
"""Fail if a UMA/metatomic binary still exposes OpenBLAS CBLAS.

Shared libopenblas.so.0 on gprn/libgpr_optim makes torch AOTI bind
cblas_sgemm_batch to OpenBLAS inner_small_matrix_thread, which SIGSEGVs
at 0x160 on the first UmaPot force. The UMA+OpenBLAS link must therefore
static-include libopenblas.a and keep cblas_sgemm_batch out of .dynsym.

Pass when every given binary has no DT_NEEDED libopenblas and no
dynamic cblas_sgemm_batch. For gprn, also inspect the libira.so
that ldd maps: an unstripped campaign IRA still DT_NEEDs
libopenblas and remaps cblas_sgemm_batch. Transitive ldd mappings
through libtorch itself are ignored.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

NEEDED_RE = re.compile(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]")
OPENBLAS_NEEDED_RE = re.compile(r"^libopenblas", re.IGNORECASE)
CBLAS_BATCH_RE = re.compile(r"\bcblas_sgemm_batch\b")
LDD_IRA_RE = re.compile(r"libira\.so\S*\s+=>\s+(\S+)")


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


def _mapped_ira(binary: Path) -> tuple[Path | None, str | None]:
    proc = _run(["ldd", str(binary)])
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        return None, f"{binary}: ldd failed: {err}"
    match = LDD_IRA_RE.search(proc.stdout)
    if match is None or match.group(1) in {"not", "not-found"}:
        return None, None
    return Path(match.group(1)), None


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
    if binary.name.startswith("gprn"):
        ira, ira_err = _mapped_ira(binary)
        if ira_err:
            errors.append(ira_err)
        elif ira is not None:
            ira_needed, ira_needed_err = _needed(ira)
            if ira_needed_err:
                errors.append(ira_needed_err)
            else:
                ob_needed = [
                    name for name in ira_needed if OPENBLAS_NEEDED_RE.search(name)
                ]
                if ob_needed:
                    errors.append(f"{binary}: mapped {ira} DT_NEEDED {ob_needed}")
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
