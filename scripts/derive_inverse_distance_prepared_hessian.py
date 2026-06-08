#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy"]
# ///
"""Check the prepared inverse-distance directional Hessian formula.

For one descriptor feature phi(delta)=1/||delta|| with
delta = x_a - x_b and probe s = v_a - v_b, the Cartesian Jacobian row for
the first moving atom is

    J_a = -delta / ||delta||^3.

The prepared operator stores delta, ||delta||^-3, and ||delta||^-5.  Each
Hessian-vector application only contracts the direction-dependent vector

    D_s(delta / ||delta||^3)
      = s / ||delta||^3 - 3 delta (delta.s) / ||delta||^5.

The second atom has the opposite sign; moving-frozen pairs use s=v_a.
"""

import sympy as sp


def main() -> None:
    dx, dy, dz, sx, sy, sz = sp.symbols("dx dy dz sx sy sz", real=True)
    delta = sp.Matrix([dx, dy, dz])
    direction = sp.Matrix([sx, sy, sz])
    r2 = delta.dot(delta)
    phi = r2 ** sp.Rational(-1, 2)

    jacobian_a = sp.Matrix([sp.diff(phi, q) for q in delta])
    expected_jacobian_a = -delta * r2 ** sp.Rational(-3, 2)
    assert sp.simplify(jacobian_a - expected_jacobian_a) == sp.zeros(3, 1)

    hessian_a_times_s = jacobian_a.jacobian(delta) * direction
    prepared_grad_derivative = (
        direction * r2 ** sp.Rational(-3, 2)
        - 3 * delta * delta.dot(direction) * r2 ** sp.Rational(-5, 2)
    )
    expected_hvp_a = -prepared_grad_derivative
    assert sp.simplify(hessian_a_times_s - expected_hvp_a) == sp.zeros(3, 1)

    jacobian_b = -jacobian_a
    hessian_b_times_s = -hessian_a_times_s
    assert sp.simplify(hessian_b_times_s - prepared_grad_derivative) == sp.zeros(
        3, 1
    )

    print("prepared inverse-distance directional Hessian identities: OK")


if __name__ == "__main__":
    main()
