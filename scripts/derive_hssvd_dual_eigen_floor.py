#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["sympy>=1.12"]
# ///
"""Derive the HS-SVD dual-kernel eigenvalue floor used for variance projectors."""

from __future__ import annotations

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main() -> None:
    eps, n, s0, sigma2, z = sp.symbols("eps n S0 sigma2 z", positive=True, finite=True)
    gamma_n = n * eps / (1 - n * eps)
    lambda_floor = gamma_n * s0**2
    singular_floor = sp.sqrt(lambda_floor)
    assert sp.simplify(singular_floor**2 - gamma_n * s0**2) == 0

    lam = sp.symbols("lambda", nonnegative=True, finite=True)
    range_quad_term = z**2 / (lam + sigma2)
    unresolved_limit = sp.limit(range_quad_term, lam, 0, dir="+")
    assert sp.simplify(unresolved_limit - z**2 / sigma2) == 0

    print("gamma_n =", gamma_n)
    print("singular_floor =", singular_floor)
    print("lim_{lambda->0+} z^2/(lambda+sigma2) =", unresolved_limit)
    print(
        "A numerical-nullspace mode has finite variance-projector leverage, "
        "so PSD eigenvalues below the backward-error floor must be omitted."
    )


if __name__ == "__main__":
    main()
