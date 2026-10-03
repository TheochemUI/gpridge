# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.12"]
# ///
"""Derive the GP fixed-point trap force-resolution gate.

The GP inner relaxation stops when the surrogate force is below eps_inner. A
true-force mismatch is only actionable as a separate dimer trap when the oracle
force exceeds the outer convergence force by more than that inner resolution:

    F_oracle - F_tol > eps_inner.

This uses existing force tolerances and is invariant to positive force-unit
rescaling.
"""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main() -> None:
    force, tol, eps = sp.symbols("F_oracle F_tol eps_inner", positive=True)
    residual = force - tol
    gate = residual - eps
    assert sp.simplify(gate - (force - (tol + eps))) == 0
    assert sp.simplify(gate.subs(force, tol + eps)) == 0

    scale = sp.symbols("a", positive=True)
    scaled_gate = sp.simplify((scale * force - scale * tol) - scale * eps)
    assert scaled_gate == scale * gate

    print("gp fixed-point trap gate: F_oracle - F_tol > eps_inner")


if __name__ == "__main__":
    main()
