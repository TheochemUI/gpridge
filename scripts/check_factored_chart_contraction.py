#!/usr/bin/env python3
"""Verify exact chart identities and the full rounding certificate set."""

from collections import Counter
from pathlib import Path
import subprocess
import sys


EXPECTED = Counter(
    normal_path_lower=12,
    normal_path_upper=12,
    product_pair_budget=3,
    product_final_budget=3,
    compensated_unit=3,
    mixed_cancellation=1,
    metric_direction_cancellation=1,
    gradient_length_absolute_error=1,
    square_underflows=4,
    directional_rescue=4,
    length_directional_rescue=3,
    subnormal_directional_rescue=1,
    subnormal_is_nonzero=1,
)


def verify_certificates(output: str) -> int:
    seen = Counter()
    for line in output.splitlines():
        if line.startswith("CHECK "):
            fields = line.split()
            if len(fields) != 3 or fields[2] != "true":
                raise ValueError(f"Invalid chart contraction certificate: {line}")
            seen[fields[1]] += 1
    if seen != EXPECTED:
        raise ValueError(f"Chart contraction certificate counts differ: {seen}")
    return seen.total()


def main() -> None:
    scripts = Path(__file__).resolve().parent
    subprocess.run(
        [sys.executable, str(scripts / "derive_factored_chart_contraction.py")],
        check=True,
    )
    result = subprocess.run(
        [
            "sollya",
            "--flush",
            str(scripts / "verify_factored_chart_contraction.sollya"),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    count = verify_certificates(result.stdout)
    print(f"{count} chart contraction interval certificates verified")


if __name__ == "__main__":
    main()
