#!/usr/bin/env python3
"""Validate gprd's MPI runtime resolution without rejecting valid prefixes.

A pixi/conda gcc does not treat /usr/lib as a system library dir, so meson
embeds absolute /usr/lib/*.so hits (system HDF5) in DT_RPATH. That path is
searched before $CONDA_PREFIX/lib and libmpi.so.40 then resolves to the
distro Open MPI (opal_memchecker abort). LD_PRELOAD of the pixi libmpi is
the workaround this check exists to retire.

Pass when either:

* readelf -d reports no host /usr/lib (or /usr/lib64, /lib, /lib64) in
  RPATH/RUNPATH, or
* ldd, with LD_PRELOAD and LD_LIBRARY_PATH cleared, resolves libmpi to
  $CONDA_PREFIX.

Outside conda, any absolute prefix is valid when every linked library resolves.
OpenBLAS is checked only when the binary has a corresponding dynamic dependency.
A non-MPI binary exits 0 once its dynamic dependencies have resolved.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

HOST_LIBDIRS = frozenset({"/lib", "/lib64", "/usr/lib", "/usr/lib64"})
RPATH_RE = re.compile(
    r"\((?:RPATH|RUNPATH)\)\s+Library (?:rpath|runpath):\s+\[([^\]]*)\]"
)
LDD_LIBRARY_RE = re.compile(r"^\s*(\S+)\s+=>\s+(/[^\s]+)", re.MULTILINE)
LDD_MISSING_RE = re.compile(r"^\s*(\S+)\s+=>\s+not found\s*$", re.MULTILINE)


def _host_libdir(entry: str) -> bool:
    normalized = os.path.normpath(entry)
    if normalized in HOST_LIBDIRS:
        return True
    return normalized.startswith("/usr/lib/") or normalized.startswith("/lib/")


def _rpath_entries(binary: Path) -> list[str]:
    proc = subprocess.run(
        ["readelf", "-d", str(binary)],
        check=True,
        capture_output=True,
        text=True,
    )
    entries: list[str] = []
    for match in RPATH_RE.finditer(proc.stdout):
        entries.extend(part for part in match.group(1).split(":") if part)
    return entries


def _ldd_report(binary: Path) -> tuple[dict[str, str], list[str]]:
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    env.pop("LD_LIBRARY_PATH", None)
    proc = subprocess.run(
        ["ldd", str(binary)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    return (
        dict(LDD_LIBRARY_RE.findall(proc.stdout)),
        LDD_MISSING_RE.findall(proc.stdout),
    )


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(f"usage: {argv[0]} <gprd>", file=sys.stderr)
        return 2
    binary = Path(argv[1])
    if not binary.is_file():
        print(f"{binary} is not a file", file=sys.stderr)
        return 2

    entries = _rpath_entries(binary)
    host_entries = [entry for entry in entries if _host_libdir(entry)]
    conda_prefix = os.environ.get("CONDA_PREFIX", "").rstrip("/")
    libraries, missing = _ldd_report(binary)
    if missing:
        print(
            f"{binary}: unresolved dynamic libraries: {', '.join(missing)}",
            file=sys.stderr,
        )
        return 1
    libmpi = next(
        (path for name, path in libraries.items() if name.startswith("libmpi")), None
    )

    if libmpi is None:
        print(f"{binary}: no libmpi NEEDED; skip")
        return 0
    if not conda_prefix:
        openblas = next(
            (
                path
                for name, path in libraries.items()
                if name.startswith("libopenblas")
            ),
            None,
        )
        suffix = f", OpenBLAS -> {openblas}" if openblas is not None else ""
        print(f"{binary}: MPI -> {libmpi}{suffix}")
        return 0
    if not host_entries:
        print(f"{binary}: RPATH/RUNPATH has no host /usr/lib")
        return 0
    if conda_prefix and libmpi.startswith(conda_prefix + "/"):
        print(f"{binary}: ldd libmpi -> {libmpi}")
        return 0

    print(
        f"{binary}: host libdir in RPATH/RUNPATH {host_entries} "
        f"and ldd libmpi -> {libmpi}",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
