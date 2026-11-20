#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""Check that the GP-NEB test bands repeat bit for bit.

test_capi_gp_neb prints, for each GP band, its oracle-call count, a 64-bit
FNV-1a digest of every oracle evaluation in call order (coordinates, energy
and gradient, as bits) and a digest of the final band (image coordinates and
energies). test_fortran_gp_neb prints the counts of its bands. This script
runs every executable it is given and fails unless all runs of executables
with the same name report the same counts and digests.

Pass the executables of builds that differ only in simd_baseline or
use_highway to check that the instruction set does not reach the results.
Every executable name needs at least two runs, and a run that exits nonzero
or omits a count or digest is a failure, not a skip.
"""

import argparse
import os
import re
import subprocess
import sys

LABELS = r"GP-OIE NEB \(potential\)|GP-OIE NEB|OCINEB"
COUNT = re.compile(
    rf"^({LABELS}):\s+barrier\s+[-\d.]+\s+after\s+(\d+)\s+(?:oracle\s+)?calls",
    re.MULTILINE,
)
DIGEST = re.compile(rf"^({LABELS}) (trajectory|path) ([0-9a-f]{{16}})$", re.MULTILINE)

# What each test prints. A run that reports less fails.
EXPECTED = {
    "test_capi_gp_neb": (
        ["GP-OIE NEB", "GP-OIE NEB (potential)", "OCINEB"],
        ["trajectory", "path"],
    ),
    "test_fortran_gp_neb": (["GP-OIE NEB", "OCINEB"], []),
}


def observe(output, name):
    """Counts and digests of one run, keyed by band and quantity."""
    bands, digests = EXPECTED[name]
    found = {}
    for label, value in COUNT.findall(output):
        found.setdefault(f"{label} calls", value)
    for label, kind, value in DIGEST.findall(output):
        found.setdefault(f"{label} {kind}", value)
    missing = [f"{b} calls" for b in bands if f"{b} calls" not in found]
    missing += [f"{b} {k}" for b in bands for k in digests if f"{b} {k}" not in found]
    return found, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executables", nargs="+")
    args = parser.parse_args()

    runs = {}
    failures = []
    for exe in args.executables:
        name = os.path.basename(exe)
        if name not in EXPECTED:
            failures.append(f"{exe}: not a GP-NEB test ({', '.join(EXPECTED)})")
            continue
        env = dict(os.environ)
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        run = subprocess.run(
            [exe], env=env, capture_output=True, text=True, timeout=1200
        )
        found, missing = observe(run.stdout + run.stderr, name)
        print(f"{exe}: rc={run.returncode}")
        for key in sorted(found):
            print(f"  {key}: {found[key]}")
        if run.returncode != 0:
            failures.append(f"{exe}: exit status {run.returncode}")
        if missing:
            failures.append(f"{exe}: no {', '.join(missing)} in the output")
        runs.setdefault(name, []).append((exe, found))

    for name, observed in sorted(runs.items()):
        if len(observed) < 2:
            failures.append(f"{name}: one run, nothing to compare it with")
            continue
        reference_exe, reference = observed[0]
        for exe, found in observed[1:]:
            for key in sorted(set(reference) | set(found)):
                if reference.get(key) != found.get(key):
                    failures.append(
                        f"{key}: {found.get(key)} from {exe}, "
                        f"{reference.get(key)} from {reference_exe}"
                    )

    for failure in failures:
        print("FAIL", failure, file=sys.stderr)
    if not failures:
        print(f"{sum(len(v) for v in runs.values())} runs agree")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
