#!/usr/bin/env python3
"""Check the measured dimer objective and the sphere pullback derivative."""

import sympy as sp


def main():
    h = sp.symbols("h", positive=True)
    r = sp.Matrix(sp.symbols("r0:2", real=True))
    v = sp.Matrix(sp.symbols("v0:2", real=True))
    x = sp.Matrix(sp.symbols("x0:2", real=True))
    energy = sp.Function("E")(*x)
    g0 = sp.Matrix([sp.diff(energy, xi).subs(dict(zip(x, r))) for xi in x])
    endpoint = dict(zip(x, r + h * v))
    objective = (energy.subs(endpoint) - energy.subs(dict(zip(x, r)))) / h**2 - g0.dot(v) / h
    gradient = sp.Matrix([sp.diff(objective, vi) for vi in v])
    measured = sp.Matrix([sp.diff(energy, xi).subs(endpoint) for xi in x])
    assert (gradient - (measured - g0) / h).applyfunc(sp.simplify) == sp.zeros(2, 1)

    norm = sp.sqrt(x.dot(x))
    unit = x / norm
    jacobian = unit.jacobian(x)
    projector = sp.eye(2) - unit * unit.T
    assert (jacobian - projector / norm).applyfunc(sp.simplify) == sp.zeros(2)
    g = sp.Matrix(sp.symbols("g0:2", real=True))
    assert (jacobian.T * g - projector * g / norm).applyfunc(sp.simplify) == sp.zeros(2, 1)

    # A mass-weighted complement preserves inertia under congruence, but
    # does not solve the Cartesian unit-sphere eigenproblem.
    m1, m2 = sp.symbols("m1 m2", positive=True)
    hessian = sp.Matrix([[-1, 1], [1, -1]])
    weighted = sp.Matrix([m2, -m1]) / sp.sqrt(m1**2 + m2**2)
    curvature = weighted.dot(hessian * weighted)
    assert sp.simplify(curvature + (m1 + m2)**2 / (m1**2 + m2**2)) == 0
    assert curvature.subs({m1: 1, m2: 12}) == -sp.Rational(169, 145)
    cartesian = sp.Matrix([1, -1]) / sp.sqrt(2)
    assert hessian * cartesian == -2 * cartesian
    print("measured sphere gradient and normalized pullback Jacobian: exact")
    print("Cartesian mode and mass-weighted congruence differ: exact")


if __name__ == "__main__":
    main()
