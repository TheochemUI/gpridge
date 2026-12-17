#!/usr/bin/env python3
"""Load every production engine plugin and verify its exact ABI stamp.

The expected stamp is the triple defined by the pinned rgpot header passed
on the command line. This tree's copy of that header, when given, must
define the same three macros and the same declarations: every macro, struct,
enum and entry point, not only the version numbers. Plugins must match that
triple exactly.
"""

from __future__ import annotations

import ctypes
import difflib
import os
import re
import subprocess
import sys
from pathlib import Path

ENGINE_LIBRARIES = {
    "libclassical_engine.so",
    "libcp2k_engine.so",
    "libcpmd_engine.so",
    "libgpr_engine.so",
    "liblammps_engine.so",
    "liblj_engine.so",
    "libmetatomic_engine.so",
    "libmopac_engine.so",
    "libnative_lj_engine.so",
    "libnwchem_engine.so",
    "libopenmm_engine.so",
    "libskala_engine.so",
    "libuma_engine.so",
    "libxtb_engine.so",
}

_STAMP_MACROS = (
    "RGPOT_ENGINE_ABI_VERSION",
    "RGPOT_ENGINE_ABI_MINOR",
    "RGPOT_ENGINE_ABI_LAYOUT_REVISION",
)


class Stamp(ctypes.Structure):
    _fields_ = [
        ("abi_major", ctypes.c_ushort),
        ("abi_minor", ctypes.c_ushort),
        ("layout_revision", ctypes.c_ushort),
    ]


def exports_engine_abi(library: Path, nm: str) -> bool:
    result = subprocess.run(
        [nm, "-D", "--defined-only", str(library)],
        check=True,
        capture_output=True,
        text=True,
    )
    return any(
        line.split()[-1] == "rgpot_engine_abi_version"
        for line in result.stdout.splitlines()
        if line.split()
    )


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text)


def declaration_surface(path: Path) -> list[str]:
    """Macros, records, enums and entry points, independent of layout."""
    text = _strip_comments(path.read_text())
    parts: list[str] = []
    for match in re.finditer(r"(?m)^[ \t]*#define[ \t]+(\w+)[ \t]+(.+)$", text):
        parts.append(f"#define {match.group(1)} {_compact(match.group(2))}")
    for match in re.finditer(r"typedef struct\s*\{(.*?)\}\s*(\w+)\s*;", text, re.S):
        parts.append(f"struct {match.group(2)} {_compact(match.group(1))}")
    for match in re.finditer(r"typedef enum\s*\{(.*?)\}\s*(\w+)\s*;", text, re.S):
        parts.append(f"enum {match.group(2)} {_compact(match.group(1))}")
    for match in re.finditer(
        r"typedef\s+int\s*\(\s*\*\s*rgpot_engine_coord_transform\s*\)\s*\(.*?\);",
        text,
        re.S,
    ):
        parts.append(_compact(match.group(0)))
    for match in re.finditer(r"RGPOT_ENGINE_API\b.*?;", text, re.S):
        parts.append(_compact(match.group(0)))
    return sorted(parts)


def declaration_mismatch(pinned: Path, host: Path) -> str:
    left = declaration_surface(pinned)
    right = declaration_surface(host)
    if left == right:
        return ""
    diff = "\n".join(
        difflib.unified_diff(
            left,
            right,
            fromfile=str(pinned),
            tofile=str(host),
            lineterm="",
        )
    )
    return f"{host}: engine ABI declarations differ from {pinned}\n{diff}"


def stamp_macros(path: Path) -> tuple[int, int, int]:
    try:
        text = path.read_text()
    except OSError as exc:
        print(f"{path}: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    found: dict[str, int] = {}
    for name in _STAMP_MACROS:
        match = re.search(
            rf"^[ \t]*#define[ \t]+{name}[ \t]+([0-9]+)\b",
            text,
            re.MULTILINE,
        )
        if match is None:
            print(f"{path}: missing {name}", file=sys.stderr)
            raise SystemExit(2)
        found[name] = int(match.group(1))
    return (
        found["RGPOT_ENGINE_ABI_VERSION"],
        found["RGPOT_ENGINE_ABI_MINOR"],
        found["RGPOT_ENGINE_ABI_LAYOUT_REVISION"],
    )


def main() -> int:
    argv = sys.argv[1:]
    checker: str | None = None
    if len(argv) >= 2 and argv[0] == "--checker":
        checker = argv[1]
        argv = argv[2:]
    if len(argv) not in (3, 4):
        print(
            "usage: check_engine_abi_stamps.py [--checker PATH] "
            "BUILD_ROOT NM PINNED_HEADER [HOST_HEADER]",
            file=sys.stderr,
        )
        return 2
    expected = stamp_macros(Path(argv[2]))
    if len(argv) == 4:
        host = stamp_macros(Path(argv[3]))
        if host != expected:
            print(
                f"{argv[3]}: stamp is {host}, pinned header {argv[2]} is {expected}",
                file=sys.stderr,
            )
            return 1
        mismatch = declaration_mismatch(Path(argv[2]), Path(argv[3]))
        if mismatch:
            print(mismatch, file=sys.stderr)
            return 1
    build_root = Path(argv[0])
    pruned_dirs = {
        "cinstall-root",
        "cinstall-out",
        "meson-logs",
        "meson-private",
        "rgpot-host-loader-target",
        "target",
        ".git",
    }
    candidates: list[Path] = []
    for root, dirs, files in os.walk(build_root):
        dirs[:] = sorted(d for d in dirs if d not in pruned_dirs)
        for name in files:
            if name in ENGINE_LIBRARIES:
                path = Path(root) / name
                if exports_engine_abi(path, argv[1]):
                    candidates.append(path)
    candidates.sort()
    if not candidates:
        print("no rgpot engine plugins found", file=sys.stderr)
        return 2

    if checker is not None:
        result = subprocess.run(
            [checker, *(str(path) for path in candidates)],
            check=False,
        )
        if result.returncode == 0:
            for library in candidates:
                print(f"{library}: ok")
        return result.returncode

    failed = False
    for library in candidates:
        engine = ctypes.CDLL(str(library))
        try:
            stamp_fn = engine.rgpot_engine_abi_stamp
        except AttributeError:
            print(f"{library}: missing rgpot_engine_abi_stamp", file=sys.stderr)
            failed = True
            continue
        stamp_fn.argtypes = []
        stamp_fn.restype = Stamp
        stamp = stamp_fn()
        found = (stamp.abi_major, stamp.abi_minor, stamp.layout_revision)
        if found != expected:
            print(
                f"{library}: stamp is {found}, expected {expected}",
                file=sys.stderr,
            )
            failed = True
        else:
            print(f"{library}: {found}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
