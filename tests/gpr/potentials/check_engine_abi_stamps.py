#!/usr/bin/env python3
"""Load every production engine plugin and verify its exact ABI stamp."""

from __future__ import annotations

import ctypes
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
EXPECTED = (1, 5, 1)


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


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: check_engine_abi_stamps.py BUILD_ROOT NM", file=sys.stderr)
        return 2
    build_root = Path(sys.argv[1])
    candidates = sorted(
        path
        for path in build_root.rglob("*.so")
        if path.name in ENGINE_LIBRARIES and exports_engine_abi(path, sys.argv[2])
    )
    if not candidates:
        print("no rgpot engine plugins found", file=sys.stderr)
        return 2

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
        if found != EXPECTED:
            print(
                f"{library}: stamp is {found}, expected {EXPECTED}",
                file=sys.stderr,
            )
            failed = True
        else:
            print(f"{library}: {found}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
