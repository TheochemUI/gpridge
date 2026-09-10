#!/usr/bin/env python3
"""Verify why a rotated finite dimer requires the gradient at its endpoint."""

import sympy as sp


def main():
    x, y, delta = sp.symbols("x y delta", real=True)
    energy = 17 - x**2 / 2 + y**2 / 2 + 1000 * x**4
    gradient = sp.Matrix([sp.diff(energy, q) for q in (x, y)])
    assert gradient.subs({x: 0, y: 0}) == sp.zeros(2, 1)
    assert sp.hessian(energy, (x, y)).subs({x: 0, y: 0}) == sp.diag(-1, 1)
    axis = sp.Matrix([1, 0])
    tangent = sp.Matrix([0, 1])
    rotated = (axis + tangent) / sp.sqrt(2)

    def action(direction):
        return gradient.subs({x: delta * direction[0], y: delta * direction[1]}) / delta

    reconstructed = (action(axis) + action(tangent)) / sp.sqrt(2)
    difference = sp.simplify(action(rotated) - reconstructed)
    assert difference == sp.Matrix([-1000 * sp.sqrt(2) * delta**2, 0])
    assert energy.subs({x: 0, y: 0}) == 17
    print("Verified: exact Hessian is linear; finite dimer differences are not")


if __name__ == "__main__":
    main()
