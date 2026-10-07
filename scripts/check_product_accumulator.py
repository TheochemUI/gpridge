#!/usr/bin/env python3
"""Require every symbolic bound and rounding check for the product accumulator."""

from pathlib import Path
import subprocess

from derive_product_accumulator import main as check_bounds


def main():
    check_bounds()
    script = Path(__file__).with_name("verify_product_accumulator.sollya")
    result = subprocess.run(
        ["sollya", str(script)], check=True, text=True, capture_output=True
    )
    checks = [line for line in result.stdout.splitlines() if line.startswith("CHECK ")]
    if len(checks) != 9 or any(not line.endswith(" true") for line in checks):
        raise RuntimeError(result.stdout + result.stderr)
    print(result.stdout, end="")


if __name__ == "__main__":
    main()
