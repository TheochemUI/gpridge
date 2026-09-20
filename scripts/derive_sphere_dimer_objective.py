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
    print("measured sphere gradient and normalized pullback Jacobian: exact")


if __name__ == "__main__":
    main()
