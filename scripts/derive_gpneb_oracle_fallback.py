#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy"]
# ///
"""Derive the GP-OIE true-force fallback step identities."""

import sympy as sp


def is_zero(expr):
    return sp.simplify(expr) == 0


def is_zero_matrix(mat):
    return all(is_zero(entry) for entry in sp.Matrix(mat))


def is_zero_polynomial(expr, gens):
    poly = sp.Poly(sp.expand(expr), *gens)
    return all(sp.simplify(coeff) == 0 for coeff in poly.coeffs())


def main():
    theta, phi = sp.symbols("theta phi", real=True)
    dt, kappa, error = sp.symbols("dt kappa error", positive=True)
    tau = sp.Matrix(
        [sp.sin(theta) * sp.cos(phi), sp.sin(theta) * sp.sin(phi), sp.cos(theta)]
    )
    grad = sp.Matrix(sp.symbols("g0 g1 g2", real=True))
    identity = sp.eye(3)
    householder = identity - 2 * tau * tau.T
    climbing_force = householder * (-grad)

    assert is_zero(tau.dot(tau) - 1)
    assert is_zero_matrix(householder.T * householder - identity)
    assert is_zero_matrix(householder * householder - identity)
    assert is_zero_polynomial(
        climbing_force.dot(climbing_force) - grad.dot(grad), list(grad)
    )

    next_error = sp.simplify(error + dt * (-kappa * error))
    assert is_zero(next_error - (1 - dt * kappa) * error)

    print("GP-OIE fallback: Householder CI force is norm-preserving")
    print("linear residual update: e_next = (1 - dt*kappa) e")


if __name__ == "__main__":
    main()
