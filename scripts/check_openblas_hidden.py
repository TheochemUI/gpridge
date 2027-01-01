#!/usr/bin/env python3
"""Fail if a UMA/metatomic binary still exposes the static OpenBLAS archive.

Shared libopenblas.so.0 on gprn/libgpridge makes torch AOTI bind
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

from openblas_symbols import archive_symbols, dynamic_symbols

NEEDED_RE = re.compile(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]")
OPENBLAS_NEEDED_RE = re.compile(r"^libopenblas", re.IGNORECASE)
BLAS_ALIAS_NEEDED_RE = re.compile(r"^lib(?:c?blas|lapacke?)\.so(?:\.|$)", re.IGNORECASE)
CBLAS_BATCH_RE = re.compile(r"\bcblas_sgemm_batch\b")
LDD_IRA_ARROW_RE = re.compile(r"libira\.so\S*\s+=>\s+(\S+)")
# Absolute DT_NEEDED libira.so has no soname arrow:
#   /build/subprojects/ira_stripped/libira.so (0x...)
LDD_IRA_ABS_RE = re.compile(
    r"(?:^|\s)(/[^\s]*libira\.so\S*)(?:\s+\(0x|\s*$)", re.MULTILINE
)
LDD_SCALAPACK_ARROW_RE = re.compile(r"libscalapack\S*\.so\S*\s+=>\s+(\S+)")
LDD_SCALAPACK_ABS_RE = re.compile(
    r"(?:^|\s)(/[^\s]*libscalapack\S*\.so\S*)(?:\s+\(0x|\s*$)", re.MULTILINE
)
LDD_OPENBLAS_LINE_RE = re.compile(
    r"^\s*(\S+)\s+=>\s+(\S*libopenblas\S*)\s+\(", re.MULTILINE | re.IGNORECASE
)
LDD_OPENBLAS_ABS_RE = re.compile(
    r"(?:^|\s)(/[^\s]*libopenblas\S*)(?:\s+\(0x|\s*$)", re.MULTILINE | re.IGNORECASE
)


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


def _ira_from_needed(needed: list[str]) -> Path | None:
    """Return an absolute DT_NEEDED libira.so path, if the link recorded one."""
    for name in needed:
        if "libira.so" not in Path(name).name:
            continue
        path = Path(name)
        if path.is_absolute():
            return path
    return None


def mapped_ira_from_ldd(ldd_text: str) -> Path | None:
    """Parse ldd output for the libira.so the loader maps.

    Meson find_library often writes an absolute DT_NEEDED, so ldd prints
    the path with no '=>' arrow. Campaign IRA still uses the soname form.
    """
    match = LDD_IRA_ARROW_RE.search(ldd_text)
    if match is not None and match.group(1) not in {"not", "not-found"}:
        return Path(match.group(1))
    match = LDD_IRA_ABS_RE.search(ldd_text)
    if match is not None:
        return Path(match.group(1))
    return None


def mapped_scalapack_from_ldd(ldd_text: str) -> Path | None:
    """Parse ldd output for the libscalapack.so the loader maps."""
    match = LDD_SCALAPACK_ARROW_RE.search(ldd_text)
    if match is not None and match.group(1) not in {"not", "not-found"}:
        return Path(match.group(1))
    match = LDD_SCALAPACK_ABS_RE.search(ldd_text)
    if match is not None:
        return Path(match.group(1))
    return None


def mapped_openblas_from_ldd(ldd_text: str) -> list[str]:
    """Return every libopenblas shared library mapped by ldd."""
    hits: list[str] = []
    for soname, target in LDD_OPENBLAS_LINE_RE.findall(ldd_text):
        hits.append(f"{soname} => {target}")
    for path in LDD_OPENBLAS_ABS_RE.findall(ldd_text):
        if not any(path in h for h in hits):
            hits.append(path)
    return hits


def _mapped_ira(
    binary: Path, needed: list[str] | None = None, ldd_text: str | None = None
) -> tuple[Path | None, str | None]:
    if needed:
        abs_needed = _ira_from_needed(needed)
        if abs_needed is not None:
            return abs_needed, None
    if ldd_text is None:
        proc = _run(["ldd", str(binary)])
        if proc.returncode != 0:
            err = (
                proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
            )
            return None, f"{binary}: ldd failed: {err}"
        ldd_text = proc.stdout
    return mapped_ira_from_ldd(ldd_text), None


def _check_dso_no_openblas(owner: Path, dep: Path) -> list[str]:
    errors: list[str] = []
    dep_needed, dep_needed_err = _needed(dep)
    if dep_needed_err:
        return [dep_needed_err]
    ob_needed = [name for name in dep_needed if OPENBLAS_NEEDED_RE.search(name)]
    if ob_needed:
        errors.append(f"{owner}: mapped {dep} DT_NEEDED {ob_needed}")
    # Also catch BLAS/LAPACK alias SONAMEs (e.g. conda libblas.so.3 -> libopenblasp.so).
    alias_needed = [name for name in dep_needed if BLAS_ALIAS_NEEDED_RE.search(name)]
    if alias_needed:
        ldd_proc = _run(["ldd", str(dep)])
        if ldd_proc.returncode == 0:
            mapped_ob = mapped_openblas_from_ldd(ldd_proc.stdout)
            if mapped_ob:
                errors.append(
                    f"{owner}: mapped {dep} resolves {alias_needed} to {mapped_ob}"
                )
    return errors


def _exports(dyn: str, private: set[str]) -> set[str]:
    """A dynamic definition can interpose on a subsequently loaded model."""
    _, exports = dynamic_symbols(dyn)
    return exports & private


def _check(binary: Path, private: set[str]) -> list[str]:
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
    if leaked := sorted(_exports(dyn, private)):
        errors.append(f"{binary}: exports {len(leaked)} OpenBLAS symbols: {leaked[:8]}")
    # Inspect ldd mappings on drivers and libraries that can pull libopenblas
    # transitively (e.g., via libira.so or libscalapack.so -> libblas.so.3).
    needs_ldd = binary.name.startswith(
        ("gprn", "gprd", "libgpridge", "libscalapack", "libira")
    )
    if needs_ldd:
        ldd_proc = _run(["ldd", str(binary)])
        if ldd_proc.returncode != 0:
            err = (
                ldd_proc.stderr.strip()
                or ldd_proc.stdout.strip()
                or f"exit {ldd_proc.returncode}"
            )
            errors.append(f"{binary}: ldd failed: {err}")
        else:
            ldd_text = ldd_proc.stdout
            mapped_ob = mapped_openblas_from_ldd(ldd_text)
            if mapped_ob:
                errors.append(f"{binary}: ldd maps {mapped_ob}")
            if binary.name.startswith("gprn"):
                ira, ira_err = _mapped_ira(
                    binary, needed if not needed_err else None, ldd_text
                )
                if ira_err:
                    errors.append(ira_err)
                elif ira is not None:
                    errors.extend(_check_dso_no_openblas(binary, ira))
            scalapack = mapped_scalapack_from_ldd(ldd_text)
            if scalapack is not None:
                errors.extend(_check_dso_no_openblas(binary, scalapack))
    return errors


def main(argv: list[str]) -> int:
    private: set[str] = set()
    if len(argv) >= 3 and argv[1] == "--archive":
        private = archive_symbols(Path(argv[2]))
        argv = [argv[0], *argv[3:]]
    if len(argv) < 2:
        print(
            f"usage: {argv[0]} [--archive PATH] <binary> [binary...]", file=sys.stderr
        )
        return 2
    errors: list[str] = []
    for raw in argv[1:]:
        errors.extend(_check(Path(raw), private))
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print("openblas cblas hidden: " + " ".join(argv[1:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
