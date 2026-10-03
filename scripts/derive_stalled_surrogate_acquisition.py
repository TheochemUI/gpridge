#!/usr/bin/env python3
"""Check covariance reduction for a stalled two-image surrogate.

This is an information-gain identity, not a convergence theorem for NEB.
The scalar channels can represent individual force components.
"""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main():
    ci, tail, noise = sp.symbols("ci tail noise", positive=True)
    cross = sp.symbols("cross", real=True)
    covariance = sp.Matrix([[ci, cross], [cross, tail]])
    for column in range(2):
        covariance_column = covariance[:, column]
        reduction = (
            covariance_column
            * covariance_column.T
            / (covariance[column, column] + noise)
        )
        vector = sp.Matrix(sp.symbols("x y", real=True))
        assert (
            sp.simplify(
                (vector.T * reduction * vector)[0]
                - (vector.dot(covariance_column)) ** 2
                / (covariance[column, column] + noise)
            )
            == 0
        )
        posterior = covariance - reduction
        assert (
            sp.simplify(
                posterior.det()
                - noise * covariance.det() / (covariance[column, column] + noise)
            )
            == 0
        )

    independent = covariance.subs(cross, 0)
    repetitions = sp.symbols("repetitions", positive=True, integer=True)
    ci_only = (independent.inv() + sp.diag(repetitions / noise, 0)).inv()
    assert ci_only[1, 1] == tail
    tail_measurement = (ci_only.inv() + sp.diag(0, 1 / noise)).inv()
    assert sp.simplify(tail_measurement[1, 1] - tail * noise / (tail + noise)) == 0
    assert sp.simplify(tail - tail_measurement[1, 1]) == tail**2 / (tail + noise)
    print("Exact covariance reduction and CI-only starvation identities verified.")


if __name__ == "__main__":
    main()
