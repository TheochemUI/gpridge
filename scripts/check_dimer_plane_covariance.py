#!/usr/bin/env python3
"""Require all exact algebra and finite precision dimer certificates."""

if not __debug__:
    raise RuntimeError("mathematical verification requires assertions; omit -O")

from collections import Counter
from pathlib import Path
import subprocess
import sys


EXPECTED = Counter(
    plane_unit=3,
    plane_eigen_residual=3,
    plane_curvature=3,
    plane_lower_bound=12,
    exact_input_contrast=4,
    projected_contrast=4,
    independent_projection_loss=4,
    wide_reconstruction=4,
    endpoint_cubic_correction=3,
    weighted_error_identity=3,
    retained_linear_error=3,
    orthogonal_error_nonzero=3,
    model_floor_is_normal=3,
    measured_span_stops=3,
    weak_hint_is_acquired=6,
    measured_guard_suppresses_hint=6,
    complement_acquisition_margin=6,
    flatness_floor_blocks_hint=3,
    roundoff_floor_blocks_hint=3,
    positive_measurement_rejects_escape=3,
)


def verify_certificates(output: str) -> int:
    seen = Counter()
    for line in output.splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 3 or fields[0] != "CHECK" or fields[2] != "true":
            raise ValueError(f"Invalid dimer algebra certificate: {line}")
        seen[fields[1]] += 1
    if seen != EXPECTED:
        raise ValueError(f"Dimer algebra certificate counts differ: {seen}")
    return seen.total()


def verify_sollya(script: Path) -> int:
    result = subprocess.run(
        ["sollya", "--flush", str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.stderr:
        sys.stderr.write(result.stderr)
    try:
        result.check_returncode()
        return verify_certificates(result.stdout)
    except (subprocess.CalledProcessError, ValueError):
        sys.stderr.write(result.stdout)
        raise


def main() -> None:
    scripts = Path(__file__).resolve().parent
    subprocess.run(
        [sys.executable, str(scripts / "derive_dimer_plane_covariance.py")],
        check=True,
    )
    count = verify_sollya(scripts / "verify_dimer_plane_covariance.sollya")
    print(f"{count} dimer algebra certificates verified")


if __name__ == "__main__":
    main()
