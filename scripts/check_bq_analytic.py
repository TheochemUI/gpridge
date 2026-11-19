#!/usr/bin/env python3
"""Require every SymPy/mpmath identity and Sollya certificate behind the
analytic Bayesian quadrature (derivative kernel means and the Matern mixture)."""

if not __debug__:
    raise RuntimeError("mathematical verification requires assertions; omit -O")

from collections import Counter
from pathlib import Path
import subprocess
import sys


EXPECTED_DERIVATION = {
    "box_mean_derivative_M32": 1,
    "box_mean_derivative_M52": 1,
    "box_mean_derivative_SE": 2,
    "continued_fraction_M0": 4,
    "continued_fraction_ratio": 4,
    "directional_cov_11": 1,
    "directional_cov_12": 1,
    "directional_cov_22": 1,
    "directional_cov_sign": 1,
    "erfcx_representation": 7,
    "gamma_integral_log_substitution": 1,
    "gaussian_matern_mean_M32": 2,
    "gaussian_matern_mean_M52": 2,
    "gaussian_matern_slope_M32": 2,
    "gaussian_matern_slope_M52": 2,
    "jet_first_M32": 1,
    "jet_first_M52": 1,
    "jet_first_SE": 1,
    "jet_second_M32": 1,
    "jet_second_M52": 1,
    "jet_second_SE": 1,
    "log_substitution_jacobian": 1,
    "m32_second_at_origin": 1,
    "m52_second_at_origin": 1,
    "matern_halfinteger_closed_form_3/2": 1,
    "matern_halfinteger_closed_form_5/2": 1,
    "matern_scale_mixture_nu_1.5": 3,
    "matern_scale_mixture_nu_2.333": 3,
    "matern_scale_mixture_nu_2.5": 3,
    "moment_recurrence_1": 7,
    "moment_recurrence_2": 7,
    "se_gaussian_complete_square": 1,
    "se_gaussian_double": 1,
    "se_gaussian_mean": 1,
    "se_gaussian_mean_derivative": 1,
}

SOLLYA_CHECKS = (
    "aliasing_within_part",
    "left_tail_within_part",
    "left_tail_region_increasing",
    "right_tail_within_part",
    "right_tail_region_decreasing",
    "kernel_bound_within_tol",
    "grid_error_within_bound",
)
SOLLYA_ORDERS = ("1.5", "2.5")


def verify_derivation(output: str) -> int:
    seen = Counter()
    for line in output.splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 3 or fields[0] != "CHECK" or fields[2] != "True":
            raise ValueError(f"Invalid derivation certificate: {line}")
        seen[fields[1]] += 1
    if dict(seen) != EXPECTED_DERIVATION:
        raise ValueError(f"Derivation certificate counts differ: {dict(seen)}")
    return seen.total()


def verify_sollya_output(output: str) -> int:
    seen = Counter()
    for line in output.splitlines():
        fields = line.split()
        if not fields or fields[0] == "INFO":
            continue
        if len(fields) != 4 or fields[0] != "CHECK" or fields[3] != "true":
            raise ValueError(f"Invalid Sollya certificate: {line}")
        seen[(fields[1], fields[2])] += 1
    expected = {(name, nu): 1 for name in SOLLYA_CHECKS for nu in SOLLYA_ORDERS}
    if dict(seen) != expected:
        raise ValueError(f"Sollya certificate counts differ: {dict(seen)}")
    return seen.total()


def run(command):
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.stderr:
        sys.stderr.write(result.stderr)
    if result.returncode != 0:
        sys.stderr.write(result.stdout)
        raise subprocess.CalledProcessError(result.returncode, command)
    return result.stdout


def main() -> None:
    scripts = Path(__file__).resolve().parent
    derived = verify_derivation(
        run([sys.executable, str(scripts / "derive_bq_derivative_means.py")])
    )
    mixture = verify_sollya_output(
        run(["sollya", "--flush", str(scripts / "verify_matern_mixture.sollya")])
    )
    print(f"{derived} derivation and {mixture} mixture certificates verified")


if __name__ == "__main__":
    main()
