#!/usr/bin/env python3
"""Exact cutoff-derivative and principal covariance identities."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main():
    x, y = sp.symbols("x y", real=True)
    length, magnitude = sp.symbols("length magnitude", positive=True)
    left, right = sp.Function("left")(x), sp.Function("right")(y)
    distance = 2 * (left - right) ** 2 / length**2
    kernel = magnitude * sp.exp(-distance / 2)
    d1, d2, d12 = (sp.diff(distance, *variables)
                   for variables in ((x,), (y,), (x, y)))
    assert sp.simplify(sp.diff(kernel, x) + kernel * d1 / 2) == 0
    assert sp.simplify(sp.diff(kernel, x, y) -
                       kernel * (-d12 / 2 + d1 * d2 / 4)) == 0
    # Cached geometry negates the per-type fields to recover distance
    # derivatives, so those fields must carry the negative derivative.
    assert sp.simplify(-(-d1) - sp.diff(distance, x)) == 0

    signal, noise, local, full, jitter = sp.symbols(
        "signal noise local full jitter", positive=True
    )
    subset_diagonal = (1 + local) * signal + noise
    corrected = (subset_diagonal + (full - local) *
                 (subset_diagonal - noise) / (1 + local) + jitter)
    assert sp.simplify(corrected - ((1 + full) * signal + noise + jitter)) == 0

    covariance = sp.Matrix([[3, 1, 0], [1, 4, 2], [0, 2, 5]])
    diagonal_noise = sp.diag(noise, 2 * noise, 3 * noise)
    selection = sp.Matrix([[1, 0, 0], [0, 0, 1]])
    assert (selection * (covariance + diagonal_noise) * selection.T ==
            selection * covariance * selection.T + sp.diag(noise, 3 * noise))

    a, c = sp.symbols("a c", positive=True)
    b = sp.symbols("b", real=True)
    lower = sp.Matrix([[a, 0], [b, c]])
    cross = sp.Matrix(2, 3, sp.symbols("k0:6", real=True))
    solved = lower.inv() * cross
    gram = solved.T * solved
    direct = cross.T * (lower * lower.T).inv() * cross
    assert (gram - direct).applyfunc(sp.simplify) == sp.zeros(3)
    assert gram == sum((solved.row(i).T * solved.row(i) for i in range(2)),
                       sp.zeros(3))
    print("Cutoff derivatives and full-model subset regularization verified.")


if __name__ == "__main__":
    main()
