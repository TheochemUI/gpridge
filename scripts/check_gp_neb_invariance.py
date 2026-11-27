#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""Check that the GP-NEB test bands repeat bit for bit.

test_capi_gp_neb prints, for each GP band, its oracle-call count, a 64-bit
FNV-1a digest of every oracle evaluation in call order (coordinates, energy
and gradient, as bits) and a digest of the final band (image coordinates and
energies). test_fortran_gp_neb prints the counts of its bands. Under more
than one MPI rank every rank prints the global counts of the band report and
the band digest, and no trajectory digest: each rank evaluates its own share
of the oracle calls.

The script runs every executable it is given once per combination of the
OPENBLAS_CORETYPE values and thread counts asked for (the tests pass
OMP_NUM_THREADS to gpr_set_linalg_threads), and once per MPI rank count,
launched with --mpiexec, at the first of those. It fails unless all runs of
executables with the same name, and all ranks of a run, report the same
counts and digests, and unless each count matches the pin given with
--expect. A run that exits nonzero or omits a count or digest is a failure,
not a skip, and so is an executable name with a single run.

Pass the executables of builds that differ only in simd_baseline or
use_highway to check that the instruction set does not reach the results.
"""

import argparse
import itertools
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


def observe(output, name, ranks):
    """Counts and digests of one run, and what disagrees or is missing."""
    bands, digests = EXPECTED[name]
    if ranks > 1:
        digests = [kind for kind in digests if kind != "trajectory"]
    values = {}
    for label, value in COUNT.findall(output):
        values.setdefault(f"{label} calls", set()).add(value)
    for label, kind, value in DIGEST.findall(output):
        values.setdefault(f"{label} {kind}", set()).add(value)
    problems = [
        f"ranks disagree on {key}: {', '.join(sorted(seen))}"
        for key, seen in sorted(values.items())
        if len(seen) > 1
    ]
    expected = [f"{b} calls" for b in bands]
    expected += [f"{b} {k}" for b in bands for k in digests]
    problems += [f"no {key} in the output" for key in expected if key not in values]
    return {key: min(seen) for key, seen in values.items()}, problems


def parse_pin(text):
    label, _, value = text.rpartition("=")
    if label not in {"GP-OIE NEB", "GP-OIE NEB (potential)", "OCINEB"}:
        raise argparse.ArgumentTypeError(f"--expect names no band: {text}")
    if not value.isdigit():
        raise argparse.ArgumentTypeError(f"--expect needs a count: {text}")
    return f"{label} calls", value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executables", nargs="+")
    parser.add_argument(
        "--coretype",
        action="append",
        default=[],
        help="OPENBLAS_CORETYPE of a variant; 'default' leaves it unset",
    )
    parser.add_argument(
        "--threads", action="append", type=int, default=[], help="thread count"
    )
    parser.add_argument(
        "--ranks", action="append", type=int, default=[], help="MPI rank count"
    )
    parser.add_argument("--mpiexec", help="launcher for the --ranks variants")
    parser.add_argument(
        "--expect",
        action="append",
        type=parse_pin,
        default=[],
        metavar="BAND=CALLS",
        help="pinned oracle calls of a band, e.g. OCINEB=53",
    )
    args = parser.parse_args()
    if args.ranks and not args.mpiexec:
        parser.error("--ranks needs --mpiexec")

    coretypes = args.coretype or ["default"]
    thread_counts = args.threads or [1]
    variants = list(itertools.product(coretypes, thread_counts, [0]))
    variants += [(coretypes[0], thread_counts[0], ranks) for ranks in args.ranks]
    runs = {}
    failures = []
    for exe in args.executables:
        name = os.path.basename(exe)
        if name not in EXPECTED:
            failures.append(f"{exe}: not a GP-NEB test ({', '.join(EXPECTED)})")
            continue
        for coretype, threads, ranks in variants:
            env = dict(os.environ)
            env["OMP_NUM_THREADS"] = str(threads)
            env["OPENBLAS_NUM_THREADS"] = str(threads)
            # The ranks share one pipe. The C test writes its stdout by
            # lines, and this makes the Fortran runtime write each record
            # whole, so no line is split between two ranks.
            env["GFORTRAN_UNBUFFERED_PRECONNECTED"] = "y"
            env.pop("OPENBLAS_CORETYPE", None)
            if coretype != "default":
                env["OPENBLAS_CORETYPE"] = coretype
            command = [exe]
            if ranks:
                command = [args.mpiexec, "-np", str(ranks), "--oversubscribe", exe]
            tag = f"{exe} coretype={coretype} threads={threads}"
            if ranks:
                tag += f" ranks={ranks}"
            run = subprocess.run(
                command, env=env, capture_output=True, text=True, timeout=1200
            )
            found, problems = observe(run.stdout + run.stderr, name, max(ranks, 1))
            print(f"{tag}: rc={run.returncode}")
            for key in sorted(found):
                print(f"  {key}: {found[key]}")
            if run.returncode != 0:
                problems.append(f"exit status {run.returncode}")
            failures += [f"{tag}: {problem}" for problem in problems]
            runs.setdefault(name, []).append((tag, found))

    for name, observed in sorted(runs.items()):
        if len(observed) < 2:
            failures.append(f"{name}: one run, nothing to compare it with")
        reference_tag, reference = observed[0]
        for tag, found in observed[1:]:
            for key in sorted(set(reference) & set(found)):
                if reference[key] != found[key]:
                    failures.append(
                        f"{key}: {found[key]} from {tag}, "
                        f"{reference[key]} from {reference_tag}"
                    )
        for key, value in args.expect:
            for tag, found in observed:
                if key in found and found[key] != value:
                    failures.append(
                        f"{key}: {found[key]} from {tag}, pinned at {value}"
                    )

    for failure in failures:
        print("FAIL", failure, file=sys.stderr)
    if not failures:
        print(f"{sum(len(v) for v in runs.values())} runs agree")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
