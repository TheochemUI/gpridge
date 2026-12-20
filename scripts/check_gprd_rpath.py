#!/usr/bin/env python3
"""Validate gprd's MPI runtime resolution without rejecting valid prefixes.

A pixi/conda gcc does not treat /usr/lib as a system library dir, so meson
embeds absolute /usr/lib/*.so hits (system HDF5) in DT_RPATH. That path is
searched before $CONDA_PREFIX/lib and libmpi.so.40 then resolves to the
distro Open MPI (opal_memchecker abort). LD_PRELOAD of the pixi libmpi is
the workaround this check exists to retire.

Pixi/conda only (CONDA_PREFIX set and no EBROOT* or Spack view): pass when
readelf -d has no host lib dir in RPATH/RUNPATH, or ldd with LD_PRELOAD and
LD_LIBRARY_PATH cleared resolves libmpi under $CONDA_PREFIX. Host dirs are
/lib, /lib64, /usr/lib, /usr/lib64 and any subdirectory (multiarch included).

EasyBuild/EESSI (EBROOT*) and Spack (SPACK_ENV_VIEW, SPACK_VIEW) publish
shared libraries in prefix/lib or prefix/lib64, not a pixi layout. Those
directories are searched with LD_LIBRARY_PATH kept, and libmpi must resolve
under one of those prefixes (or under $CONDA_PREFIX when that is also set).
A host libmpi fails.

With neither kind of prefix, any absolute path is valid when every linked
library resolves. OpenBLAS is checked only when the binary has that
dependency. A non-MPI binary exits 0 once its dynamic dependencies resolve.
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


def _toolchain_roots() -> list[str]:
    """EasyBuild/EESSI and Spack prefixes. Pixi/conda is not one of these."""
    roots: list[str] = []
    seen: set[str] = set()
    for key, value in os.environ.items():
        if not value:
            continue
        if key.startswith("EBROOT") or key in {"SPACK_ENV_VIEW", "SPACK_VIEW"}:
            root = os.path.normpath(value.rstrip("/"))
            if root not in seen:
                seen.add(root)
                roots.append(root)
    return roots


def _toolchain_libdirs(roots: list[str]) -> list[str]:
    libdirs: list[str] = []
    for root in roots:
        for name in ("lib", "lib64"):
            libdir = root + "/" + name
            if os.path.isdir(libdir) and libdir not in libdirs:
                libdirs.append(libdir)
    return libdirs


def _under(path: str, root: str) -> bool:
    path = os.path.normpath(path)
    root = os.path.normpath(root)
    return path == root or path.startswith(root + "/")


def _host_libdir(entry: str) -> bool:
    normalized = os.path.normpath(entry)
    for root in HOST_LIBDIRS:
        if normalized == root or normalized.startswith(root + "/"):
            return True
    return False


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
    conda_prefix = os.environ.get("CONDA_PREFIX", "").rstrip("/")
    roots = _toolchain_roots()
    # Pixi/conda must resolve from RPATH alone. A toolchain prefix is not a
    # conda lib dir; dropping LD_LIBRARY_PATH there reports every EB/Spack
    # NEEDED entry as "not found".
    if conda_prefix and not roots:
        env.pop("LD_LIBRARY_PATH", None)
    else:
        parts = [part for part in env.get("LD_LIBRARY_PATH", "").split(":") if part]
        for libdir in _toolchain_libdirs(roots):
            if libdir not in parts:
                parts.append(libdir)
        if parts:
            env["LD_LIBRARY_PATH"] = ":".join(parts)
        else:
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
    roots = _toolchain_roots()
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
    if roots:
        owned = (conda_prefix and _under(libmpi, conda_prefix)) or any(
            _under(libmpi, root) for root in roots
        )
        if not owned or _host_libdir(os.path.dirname(libmpi)):
            print(
                f"{binary}: libmpi -> {libmpi} is outside the toolchain prefix {roots}",
                file=sys.stderr,
            )
            return 1
        openblas = next(
            (
                path
                for name, path in libraries.items()
                if name.startswith("libopenblas")
            ),
            None,
        )
        if openblas is not None and (
            _host_libdir(os.path.dirname(openblas))
            or not (
                (conda_prefix and _under(openblas, conda_prefix))
                or any(_under(openblas, root) for root in roots)
            )
        ):
            print(
                f"{binary}: OpenBLAS -> {openblas} is outside the toolchain "
                f"prefix {roots}",
                file=sys.stderr,
            )
            return 1
        print(f"{binary}: MPI -> {libmpi}")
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
    if conda_prefix and _under(libmpi, conda_prefix):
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
