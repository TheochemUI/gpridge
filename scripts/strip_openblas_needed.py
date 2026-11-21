#!/usr/bin/env python3
"""Copy a DSO and drop DT_NEEDED libopenblas*.

libira.so from the campaign IRA tree DT_NEEDs libopenblas.so.0. That
maps cblas_sgemm_batch into gprn even after libgpr_optim static-includes
libopenblas.a, and torch AOTI then SIGSEGVs at 0x160. The copy lives in
the build dir so the prebuilt IRA tree is not mutated.

An explicit runtime directory replaces the donor's library search path,
so the copy resolves its Fortran dependencies in the host environment.
An empty one, as a build outside a conda environment passes, keeps the
donor's search path behind $ORIGIN, as an RPATH: an EasyBuild build gives
the donor the run path of each library it links, FlexiBLAS among them, and
the copy must not lose them. An RUNPATH there would also stop the run path
of the program that loads the copy from applying to the copy's own needs.

Usage: strip_openblas_needed.py <src.so> <dst.so> [runtime-library-directory]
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
    if len(argv) not in (3, 4):
        print(
            f"usage: {argv[0]} <src.so> <dst.so> [runtime-library-directory]",
            file=sys.stderr,
        )
        return 2
    src = Path(argv[1])
    dst = Path(argv[2])
    runtime_directory = argv[3] if len(argv) == 4 else None
    if not src.is_file():
        print(f"{src}: not a file", file=sys.stderr)
        return 1
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    # copy2 keeps the source mode. A CVMFS library is 0444, and patchelf
    # then fails with "open: Permission denied".
    dst.chmod(dst.stat().st_mode | 0o200)
    leftover = _openblas_needed(dst)
    if not leftover and runtime_directory is None:
        print(f"{dst}: no DT_NEEDED libopenblas")
        return 0
    patchelf = shutil.which("patchelf")
    if patchelf is None:
        print(
            f"{src}: patchelf is required to adapt the library dependencies "
            "and runtime search path for use_openblas + UMA/IRA",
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
    if runtime_directory is not None:
        set_rpath = [patchelf, "--set-rpath"]
        if runtime_directory:
            search = "$ORIGIN:" + runtime_directory
        else:
            donor = _run([patchelf, "--print-rpath", str(src)])
            if donor.returncode != 0:
                print(
                    f"patchelf --print-rpath {src} failed: "
                    + (donor.stderr.strip() or f"exit {donor.returncode}"),
                    file=sys.stderr,
                )
                return 1
            kept = [d for d in donor.stdout.strip().split(":") if d and d != "$ORIGIN"]
            search = ":".join(["$ORIGIN", *kept])
            set_rpath = [patchelf, "--force-rpath", "--set-rpath"]
        proc = _run([*set_rpath, search, str(dst)])
        if proc.returncode != 0:
            print(
                f"patchelf --set-rpath {search} {dst} failed: "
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
