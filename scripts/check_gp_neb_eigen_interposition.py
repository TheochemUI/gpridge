#!/usr/bin/env python3
"""Verify a vectorized Eigen consumer cannot change GP-NEB oracle calls."""

import re
import subprocess
import sys


def ocineb_calls(executable: str) -> int:
    completed = subprocess.run(
        [executable], check=True, text=True, stdout=subprocess.PIPE
    )
    match = re.search(r"^OCINEB:.* after (\d+) calls", completed.stdout, re.MULTILINE)
    if match is None:
        raise RuntimeError(f"{executable} did not report its OCINEB call count")
    return int(match.group(1))


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit(f"usage: {sys.argv[0]} BASELINE VECTORIZED")
    baseline = ocineb_calls(sys.argv[1])
    vectorized = ocineb_calls(sys.argv[2])
    if baseline != vectorized:
        raise SystemExit(
            "vectorized Eigen interposed libgpr_optim symbols: "
            f"baseline took {baseline} calls, vectorized took {vectorized}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
