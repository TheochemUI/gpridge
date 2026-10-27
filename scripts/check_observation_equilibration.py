#!/usr/bin/env python3
"""Run exact algebra and reject missing or false Sollya interval checks."""

from pathlib import Path
import subprocess

from derive_observation_equilibration import verify


def main() -> None:
    identities = verify()
    source = Path(__file__).with_name("verify_observation_equilibration.sollya")
    result = subprocess.run(
        ["sollya", "--flush", str(source)], capture_output=True, text=True, check=True
    )
    expected = {
        "normalized_condition_upper",
        "normalized_condition_lower",
        "dyadic_condition_upper",
        "raw_condition_lower",
        "covariance_positive",
        "small_energy_amplitude",
        "large_force_magnitude",
        "exact_center_force",
        "rms_hides_hot_component",
        "maximum_detects_hot_component",
    }
    seen = {}
    for line in result.stdout.splitlines():
        if line.startswith("CHECK "):
            _, name, value = line.split()
            if name in seen:
                raise AssertionError(f"duplicate interval check: {name}")
            seen[name] = value
    if set(seen) != expected or any(value != "true" for value in seen.values()):
        raise AssertionError(
            f"Sollya certificate failed: {result.stdout}\n{result.stderr}"
        )
    print(f"{len(identities)} exact identities; {len(seen)} certified interval checks")


if __name__ == "__main__":
    main()
