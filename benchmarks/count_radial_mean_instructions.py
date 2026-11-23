#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.
"""Instructions per posterior-mean HVP or Hessian, by method, under callgrind.

Each point runs bench_radial_mean_derivatives --evaluate twice, with REPS
and 0 repetitions, and reports (Ir(REPS) - Ir(0)) / REPS. Instruction counts
are deterministic for a fixed binary, seed and input; they are not timings.

Usage:
    python3 benchmarks/count_radial_mean_instructions.py BUILD/benchmarks/bench_radial_mean_derivatives
"""

import re
import subprocess
import sys
import tempfile

PROFILES = ("se", "m32", "m52")
METHODS = ("analytic", "generated", "hyperdual", "jet")
KINDS = ("hvp", "hessian")
NS = (8, 32, 128)
MS = (3, 9, 27)
REPS = 4
SEED = 1


def instructions(binary: str, args: list[str]) -> int:
    with tempfile.NamedTemporaryFile() as out:
        run = subprocess.run(
            [
                "valgrind",
                "--tool=callgrind",
                f"--callgrind-out-file={out.name}",
                binary,
                "--evaluate",
                *args,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
    match = re.search(r"Collected\s*:\s*(\d+)", run.stderr)
    if not match:
        raise RuntimeError(f"no callgrind total for {args}:\n{run.stderr}")
    return int(match.group(1))


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    binary = sys.argv[1]
    print("profile\tmethod\tkind\tn\tm\tinstructions")
    for profile in PROFILES:
        for kind in KINDS:
            for n in NS:
                for m in MS:
                    base = [profile, None, kind, str(n), str(m)]
                    for method in METHODS:
                        base[1] = method
                        full = instructions(binary, [*base, str(REPS), str(SEED)])
                        empty = instructions(binary, [*base, "0", str(SEED)])
                        print(
                            f"{profile}\t{method}\t{kind}\t{n}\t{m}\t"
                            f"{(full - empty) // REPS}",
                            flush=True,
                        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
