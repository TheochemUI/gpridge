#!/usr/bin/env python3
"""Exact Cartesian Hessian of a Hermite squared-exponential expansion."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as s


def main():
    x, y = s.symbols("x y", real=True)
    q = s.Matrix([x * x + y, x - y * y])
    a, b, c0, c1, w, l0, l1 = s.symbols("a b c0 c1 w l0 l1", real=True)
    inv = s.diag(l0, l1)
    delta = s.Matrix([a, b]) - q
    c = s.Matrix([c0, c1])
    kernel = s.exp(-(delta.T * inv * delta)[0])
    scalar = w - 2 * (delta.T * inv * c)[0]
    t = 2 * inv * delta
    z = 2 * inv * c
    j = q.jacobian([x, y])
    u, v = j.T * t, j.T * z
    gradient_coeff = kernel * (scalar * t + z)
    result = kernel * (
        scalar * u * u.T + v * u.T + u * v.T - 2 * scalar * j.T * inv * j
    )
    for p in range(2):
        result += gradient_coeff[p] * s.hessian(q[p], [x, y])
    difference = s.hessian(kernel * scalar, [x, y]) - result
    assert difference.applyfunc(s.simplify) == s.zeros(2)
    assert (result - result.T).applyfunc(s.simplify) == s.zeros(2)

    # Each pair acts on relative Cartesian velocity, including the radial
    # second derivative. Uniform translation therefore vanishes exactly.
    pair_gradient = s.Matrix(s.symbols("g0:3"))
    radial_hessian = s.Matrix(3, 3, s.symbols("h0:9"))
    pair_operator = s.BlockMatrix(
        [
            [radial_hessian, -radial_hessian],
            [-radial_hessian, radial_hessian],
        ]
    ).as_explicit()
    translations = s.Matrix.vstack(s.eye(3), s.eye(3))
    assert pair_operator * translations == s.zeros(6, 3)
    pair_covector = s.Matrix.vstack(pair_gradient, -pair_gradient)
    assert pair_covector.T * translations == s.zeros(1, 3)
    print(
        "Hermite Hessian rank contractions, nonlinear pullback, symmetry, "
        "and translation nullspace: exact"
    )


if __name__ == "__main__":
    main()
