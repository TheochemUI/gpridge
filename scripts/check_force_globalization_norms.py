#!/usr/bin/env python3
"""Require every symbolic identity and force-norm interval certificate."""

from collections import Counter
from pathlib import Path
import subprocess
import sys


EXPECTED = Counter(
    atom_below_threshold=3,
    total_above_basin_threshold=3,
    accumulated_rounding=3,
    higher_index_small_force=3,
    higher_index_residual_increase=9,
    mixed_direction_positive_rayleigh=3,
    mixed_direction_residual_increase=3,
    saddle_merit_dyadic_decision=15,
    saddle_merit_transverse_escape=3,
    positive_inverse_residual_ascent=3,
    positive_inverse_merit_descent=3,
    restarted_residual_descent=3,
    scaled_residual_descent=9,
    indefinite_force_root_descent=9,
)


def verify_certificates(output: str) -> int:
    seen = Counter()
    for line in output.splitlines():
        if not line.startswith("CHECK "):
            continue
        fields = line.split()
        if len(fields) != 3 or fields[2] != "true":
            raise ValueError(f"Invalid force-norm interval certificate: {line}")
        seen[fields[1]] += 1
    if seen != EXPECTED:
        raise ValueError(f"Force-norm certificate counts differ: {seen}")
    return seen.total()


def main() -> None:
    scripts = Path(__file__).resolve().parent
    subprocess.run(
        [sys.executable, str(scripts / "derive_force_globalization_norms.py")],
        check=True,
    )
    result = subprocess.run(
        ["sollya", "--flush", str(scripts / "verify_force_globalization_norms.sollya")],
        capture_output=True,
        text=True,
        check=True,
    )
    count = verify_certificates(result.stdout)
    print(f"{count} force-norm interval certificates verified")


if __name__ == "__main__":
    main()
