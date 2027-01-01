#!/usr/bin/env python3
"""Copy a DSO and drop DT_NEEDED libopenblas* (and BLAS/LAPACK aliases to it).

libira.so from the campaign IRA tree DT_NEEDs libopenblas.so.0, and
conda-forge libscalapack.so DT_NEEDs libblas.so.3/liblapack.so.3 which
symlink to libopenblasp-*.so. Either maps cblas_sgemm_batch into gprn
even after libgpridge static-includes libopenblas.a, and torch AOTI then
SIGSEGVs at 0x160. The copy lives in the build dir so the donor tree is
not mutated. Rename the copy's BLAS imports to private aliases so loading
it cannot redirect a model's Fortran BLAS calls into the static archive.

An explicit runtime directory replaces the donor's library search path,
so the copy resolves its Fortran dependencies in the host environment.
An empty one, as a build outside a conda environment passes, keeps the
donor's search path behind $ORIGIN, as an RPATH: an EasyBuild build gives
the donor the run path of each library it links, FlexiBLAS among them, and
the copy must not lose them. An RUNPATH there would also stop the run path
of the program that loads the copy from applying to the copy's own needs.

Usage: strip_openblas_needed.py [--archive PATH --write-undef-rsp PATH]
           <src.so> <dst.so> [runtime-library-directory]
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from openblas_symbols import PREFIX, archive_symbols, dynamic_symbols, write_response

NEEDED_RE = re.compile(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]")
OPENBLAS_RE = re.compile(r"^libopenblas", re.IGNORECASE)
BLAS_ALIAS_RE = re.compile(r"^lib(?:c?blas|lapacke?)\.so(?:\.|$)", re.IGNORECASE)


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


def _resolves_to_openblas(name: str, search_dirs: list[Path]) -> bool:
    if OPENBLAS_RE.search(name):
        return True
    if not BLAS_ALIAS_RE.search(name):
        return False
    for directory in search_dirs:
        candidate = directory / name
        if candidate.exists():
            try:
                resolved = candidate.resolve()
            except OSError:
                continue
            if OPENBLAS_RE.search(resolved.name):
                return True
    return False


def _openblas_needed(binary: Path, search_dirs: list[Path]) -> list[str]:
    return [
        name for name in _needed(binary) if _resolves_to_openblas(name, search_dirs)
    ]


def _symbols(binary: Path) -> tuple[set[str], set[str]]:
    """A stripped library retains its dynamic symbol table."""
    proc = _run(["nm", "-D", str(binary)])
    if proc.returncode:
        raise SystemExit(f"{binary}: nm -D failed: {proc.stderr}")
    return dynamic_symbols(proc.stdout)


def _bind_private(
    dst: Path, archive: Path, rsp_path: Path, patchelf: str, dropped: bool
) -> None:
    defined = archive_symbols(archive)
    imports, exports = _symbols(dst)
    # Leave imports from an independent provider such as FlexiBLAS intact.
    names = imports & defined if dropped else set()
    # ScaLAPACK defines some LAPACK auxiliaries itself. Its internal
    # references must still select its own routines, distinct from the
    # archive aliases that libgpridge supplies to its callers.
    shadow = exports & defined
    owner = re.sub(r"[^A-Za-z0-9_]", "_", dst.stem)
    rename = {name: PREFIX + name for name in names}
    rename.update({name: f"gpridge_{owner}_{name}" for name in shadow})
    if rename:
        with TemporaryDirectory(dir=dst.parent) as directory:
            mapping = Path(directory) / "symbols"
            mapping.write_text(
                "".join(f"{name} {rename[name]}\n" for name in sorted(rename)),
                encoding="utf-8",
            )
            proc = _run([patchelf, "--rename-dynamic-symbols", str(mapping), str(dst)])
            if proc.returncode:
                raise SystemExit(
                    f"{dst}: patchelf with --rename-dynamic-symbols is required: "
                    + proc.stderr.strip()
                )
        actual = _symbols(dst)
        expected = tuple(
            {rename.get(name, name) for name in group} for group in (imports, exports)
        )
        if actual != expected:
            raise SystemExit(f"{dst}: unexpected symbols after BLAS renaming")
    write_response(names, rsp_path)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog=argv[0],
        description="Copy a DSO and strip DT_NEEDED libopenblas* entries.",
        add_help=False,
    )
    parser.add_argument("--archive", type=Path, default=None)
    parser.add_argument("--write-undef-rsp", type=Path, default=None)
    parser.add_argument("positional", nargs="*")
    try:
        ns = parser.parse_args(argv[1:])
    except SystemExit:
        return 2
    if len(ns.positional) not in (2, 3):
        print(
            f"usage: {argv[0]} [--archive PATH --write-undef-rsp PATH] "
            "<src.so> <dst.so> [runtime-library-directory]",
            file=sys.stderr,
        )
        return 2
    if (ns.archive is None) != (ns.write_undef_rsp is None):
        print(
            f"usage: {argv[0]} --archive and --write-undef-rsp must be passed together",
            file=sys.stderr,
        )
        return 2
    src = Path(ns.positional[0])
    dst = Path(ns.positional[1])
    runtime_directory = ns.positional[2] if len(ns.positional) == 3 else None
    if not src.is_file():
        print(f"{src}: not a file", file=sys.stderr)
        return 1
    search_dirs: list[Path] = []
    if runtime_directory:
        search_dirs.append(Path(runtime_directory))
    search_dirs.append(src.resolve().parent)
    if src.parent not in search_dirs:
        search_dirs.append(src.parent)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    # copy2 keeps the source mode. A CVMFS library is 0444, and patchelf
    # then fails with "open: Permission denied".
    dst.chmod(dst.stat().st_mode | 0o200)
    leftover = _openblas_needed(dst, search_dirs)
    if not leftover and runtime_directory is None and ns.archive is None:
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
    still = _openblas_needed(dst, search_dirs)
    if still:
        print(f"{dst}: still DT_NEEDs {still}", file=sys.stderr)
        return 1
    if ns.write_undef_rsp is not None:
        _bind_private(dst, ns.archive, ns.write_undef_rsp, patchelf, bool(leftover))
    print(f"{dst}: dropped {leftover}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
