#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.
"""Prove the SymPy version gate of radial_kernel_jets.py in both directions.

The generator's committed output is reproducible only under one SymPy release
(PINNED_SYMPY_VERSION in the generator). This check needs no SymPy: it drives
the gate with the generator's own version override and requires

  * the pinned version to pass the gate (exit 0),
  * any other version, and a missing SymPy, to exit 77 before generating,
  * the override to be ignored outside --gate-only, so a real mismatch still
    skips the actual check,
  * the pinned version to be the one pixi.lock resolves.

    python3 scripts/codegen/check_radial_kernel_jets_gate.py
"""

import importlib.metadata
import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "scripts" / "codegen" / "radial_kernel_jets.py"
OVERRIDE = "RADIAL_KERNEL_JETS_SYMPY_VERSION"
SKIP = 77


def run(args, override=None):
    env = dict(os.environ)
    env.pop(OVERRIDE, None)
    if override is not None:
        env[OVERRIDE] = override
    return subprocess.run(
        [sys.executable, str(GENERATOR), *args],
        capture_output=True,
        text=True,
        check=False,
        env=env,
        cwd=ROOT,
    )


def expect(failures, label, proc, code, needle=None):
    ok = proc.returncode == code and (needle is None or needle in proc.stdout)
    status = "ok  " if ok else "FAIL"
    print(f"{status} {label}: exit {proc.returncode} (want {code})")
    if not ok:
        failures.append(label)
        print(proc.stdout + proc.stderr)


def main():
    failures = []
    pin_proc = run(["--print-pin"])
    pin = pin_proc.stdout.strip()
    if pin_proc.returncode != 0 or not re.fullmatch(r"\d+(\.\d+)*", pin):
        print(f"FAIL --print-pin: {pin_proc.stdout!r}{pin_proc.stderr}")
        return 1
    print(f"pinned sympy version: {pin}")

    expect(failures, "pinned version passes", run(["--gate-only"], pin), 0)
    other = "0.0.0" if pin != "0.0.0" else "0.0.1"
    for label, version in (
        ("other version skips", other),
        ("older release skips", "1.13.3"),
        ("pre-release of the pin skips", pin + ".dev0"),
        ("longer version skips", pin + ".1"),
        ("missing sympy skips", ""),
    ):
        expect(failures, label, run(["--gate-only"], version), SKIP, "skipped")

    real = None
    try:
        real = importlib.metadata.version("sympy")
    except importlib.metadata.PackageNotFoundError:
        pass
    if real != pin:
        expect(
            failures,
            f"override is inert for the real check (installed: {real})",
            run(["--check"], pin),
            SKIP,
            "skipped",
        )
    else:
        print(f"skip override-inertness case: installed sympy is the pin ({pin})")

    lock = (ROOT / "pixi.lock").read_text()
    locked = set(re.findall(r"sympy-(\d+(?:\.\d+)*)(?:-py3|-pyh)", lock))
    print(f"pixi.lock sympy versions: {sorted(locked)}")
    if locked != {pin}:
        failures.append("pixi.lock")
        print(f"FAIL pixi.lock resolves {sorted(locked)}, the generator pins {pin}")

    if failures:
        print(f"{len(failures)} failure(s): {', '.join(failures)}")
        return 1
    print("sympy gate behaves as documented")
    return 0


if __name__ == "__main__":
    sys.exit(main())
