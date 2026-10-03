#!/usr/bin/env python3
"""Exact contractions for streamed joint-observation admission scores."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main():
    a, c, noise = sp.symbols("a c noise", positive=True)
    b = sp.symbols("b", real=True)
    lower = sp.Matrix([[a, 0], [b, c]])
    cross = sp.Matrix(3, 2, sp.symbols("x0:6", real=True))
    candidate = lower * lower.T + noise * sp.eye(2)
    precision = candidate.inv()
    direct = sp.trace(cross * precision * cross.T)
    streamed = sum(
        (cross.row(i) * precision * cross.row(i).T)[0] for i in range(3)
    )
    assert sp.simplify(direct - streamed) == 0

    # Derivative-major channels [E0,E1,E2,G0,G1,G2] select the entire
    # candidate observation while the target trace contains forces alone.
    generator = sp.Matrix(6, 6, lambda i, j: sp.Rational(1, i + j + 1))
    background = generator * generator.T + sp.eye(6)
    residual_cross = sp.Matrix(2, 6, lambda i, j: sp.Rational(i + 1, j + 2))
    residual_prior = 2 * background
    anchor = sp.Matrix([[2, 0], [sp.Rational(1, 3), 3]])
    whitened = anchor.inv() * residual_cross
    residual = residual_prior - whitened.T * whitened
    active = sp.Matrix(2, 6, lambda i, j: sp.Rational(i + 1, j + 9))
    posterior = background + residual - active.T * active
    candidates, targets = [2, 5], [3, 4]
    candidate_block = posterior.extract(candidates, candidates)
    cross_block = posterior.extract(targets, candidates)
    target_trace = sum(posterior[i, i] for i in targets)
    for i in targets:
        assert posterior[i, i] == (
            background[i, i] + residual_prior[i, i]
            - whitened.col(i).dot(whitened.col(i))
            - active.col(i).dot(active.col(i))
        )
    full_reduction = (
        cross_block * (candidate_block + sp.eye(2) / 20).inv() * cross_block.T
    )
    assert full_reduction.trace() > 0
    assert full_reduction.trace() < target_trace
    print("Joint candidate conditioning and streamed force-trace identities verified.")


if __name__ == "__main__":
    main()
