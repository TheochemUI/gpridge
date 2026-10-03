#!/usr/bin/env python3
"""Require the exact tied-length derivation and every rounded certificate."""

if not __debug__:
    raise RuntimeError("mathematical verification requires assertions; omit -O")

from collections import Counter
from pathlib import Path
import subprocess
import sys


EXPECTED = Counter(
    positive_tied_weights=6,
    grouped_distance=6,
    grouped_left=6,
    grouped_right=6,
    grouped_mixed=6,
    fine_derivative_absolute_error=6,
    group_derivative_absolute_error=6,
    derivative_order_difference=6,
    fine_rounding_example=3,
    group_rounding_example=3,
    regrouping_is_not_bitwise=3,
    cancellation_absolute_error=3,
    normal_multiplier_lower=6,
    normal_multiplier_upper=6,
)


def verify_certificates(output):
    seen = Counter()
    for line in output.splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 3 or fields[0] != "CHECK" or fields[2] != "true":
            raise ValueError(f"Invalid grouped kernel certificate: {line}")
        seen[fields[1]] += 1
    if seen != EXPECTED:
        raise ValueError(f"Grouped kernel certificate counts differ: {seen}")
    return seen.total()


def main():
    scripts = Path(__file__).resolve().parent
    subprocess.run(
        [sys.executable, str(scripts / "derive_tied_length_scales.py")], check=True
    )
    result = subprocess.run(
        ["sollya", "--flush", str(scripts / "verify_grouped_pair_contraction.sollya")],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.stderr:
        sys.stderr.write(result.stderr)
    try:
        result.check_returncode()
        count = verify_certificates(result.stdout)
    except (subprocess.CalledProcessError, ValueError):
        sys.stderr.write(result.stdout)
        raise
    print(f"{count} grouped kernel certificates verified")


if __name__ == "__main__":
    main()
