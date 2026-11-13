#!/usr/bin/env python3
"""Run one published argv file without changing its gpridge flags.

The Zenodo archive records the full command, including the srun launcher
and absolute paths. This host has no SLURM. The gpridge argument vector
after the recorded binary is executed unchanged. The only substitution is
the executable path. Data prefixes are created at the absolute paths named
in the file so those strings do not have to be rewritten.

Birkholz certificate index is the saddle stage (gprd.argv.json). Baker
cells in the 0.5.0 archive have a band argv only.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def gpridge_vector(argv: list[str], binary: Path) -> list[str]:
    start = 0
    for i, token in enumerate(argv):
        if token.endswith("/gprn") or token.endswith("/gprd"):
            start = i
            break
    else:
        raise SystemExit("argv file has no gprn/gprd token")
    return [str(binary), *argv[start + 1 :]]


def main() -> int:
    if len(sys.argv) != 3:
        print(f"usage: {sys.argv[0]} ARGV.json BINARY", file=sys.stderr)
        return 2
    recorded = json.loads(Path(sys.argv[1]).read_text())
    binary = Path(sys.argv[2]).resolve()
    vector = gpridge_vector(recorded, binary)
    # Refuse a second option. The published flags are the whole command.
    extra = [a for a in sys.argv[3:] if a.startswith("--")]
    if extra:
        raise SystemExit(f"refusing to add flags: {extra}")
    print(" ".join(vector), flush=True)
    env = os.environ.copy()
    # The recorded --linalg-threads does not license extra BLAS threads.
    # configureLinalgThreads pins Eigen and OpenBLAS at one thread; these
    # variables keep the loader from starting a pool before that call.
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    completed = subprocess.run(vector, env=env)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
