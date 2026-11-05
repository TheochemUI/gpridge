#!/usr/bin/env python3
"""Fresh process per cell. Round-robin mixes panel, library, and base."""
import argparse
import itertools
import subprocess
import sys
from pathlib import Path


def cells(sizes, threads):
    panel = [("panel", n, t) for n in sizes for t in threads]
    library = [("library", n, 1) for n in sizes]
    base = [("base", n, 1) for n in sizes]
    return panel + library + base


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="32,64,128,256")
    parser.add_argument("--threads", default="1,2,4,8")
    parser.add_argument("--reps", type=int, default=6)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2183)
    parser.add_argument("--cell", default="build-omp/cell")
    parser.add_argument("--base-cell", default="build-base/base_cell")
    parser.add_argument("--converged-reps", type=int, default=1)
    args = parser.parse_args()
    sizes = [int(x) for x in args.sizes.split(",") if x]
    threads = [int(x) for x in args.threads.split(",") if x]
    root = Path(__file__).resolve().parents[2]
    order = cells(sizes, threads)
    failures = 0
    runs = 0
    print("cmd python3 bench/omp/run_scale.py " + " ".join(sys.argv[1:]))
    for rep in range(-1, args.reps):
        shift = order[rep % len(order):] + order[: rep % len(order)] if rep >= 0 else order
        for kind, n, t in shift:
            if kind == "base":
                cmd = [str(root / args.base_cell), "--n", str(n), "--seed", str(args.seed),
                       "--steps", str(args.steps)]
            else:
                cmd = [str(root / args.cell), "--n", str(n), "--threads", str(t),
                       "--library", "1" if kind == "library" else "0",
                       "--seed", str(args.seed), "--steps", str(args.steps),
                       "--converged", "0"]
            proc = subprocess.run(cmd, cwd=root, text=True, capture_output=True)
            line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("status ")), "")
            if "status 1" in line:
                failures += 1
            if rep >= 0 and line:
                runs += 1
                print(f"rep {rep} kind {kind} {line}")
            sys.stderr.write(proc.stderr)
    for n in sizes:
        cmd = [str(root / args.cell), "--n", str(n), "--threads", "1", "--library", "0",
               "--seed", str(args.seed), "--converged", "1"]
        proc = subprocess.run(cmd, cwd=root, text=True, capture_output=True)
        line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("status ")), "")
        if "status 1" in line:
            failures += 1
        print(f"rep 0 kind converged {line}")
        sys.stderr.write(proc.stderr)
    print(f"failures {failures}")
    print(f"timed_rows {runs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
