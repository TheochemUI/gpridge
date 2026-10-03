#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Derive the HS-SVD dual query variance cross-covariance blocks."""

from __future__ import annotations

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main() -> None:
    sigma = sp.symbols("sigma", positive=True, finite=True)
    s, t = sp.symbols("s t", real=True)
    u1, u2, v1, v2 = sp.symbols("u1 u2 v1 v2", real=True)
    a1, a2, b1, b2 = sp.symbols("a1 a2 b1 b2", real=True)

    u = sp.Matrix([u1, u2])
    v = sp.Matrix([v1, v2])
    a = sp.Matrix([a1, a2])
    b = sp.Matrix([b1, b2])
    r = u - v
    us = u + s * a
    vt = v + t * b
    rst = us - vt
    k = sigma * sp.exp(-(rst.dot(rst)))
    k0 = sigma * sp.exp(-(r.dot(r)))

    train_energy_query_energy = sp.simplify(k.subs({s: 0, t: 0}) - k0)
    train_grad_query_energy = sp.simplify(
        sp.diff(k, s).subs({s: 0, t: 0}) - (-2 * k0 * r.dot(a))
    )
    train_energy_query_grad = sp.simplify(
        sp.diff(k, t).subs({s: 0, t: 0}) - (2 * k0 * r.dot(b))
    )
    train_grad_query_grad = sp.simplify(
        sp.diff(k, s, t).subs({s: 0, t: 0})
        - k0 * (2 * a.dot(b) - 4 * r.dot(a) * r.dot(b))
    )
    diagonal_grad_prior = sp.simplify(
        (k0 * (2 * a.dot(a) - 4 * r.dot(a) * r.dot(a))).subs({u1: v1, u2: v2})
        - 2 * sigma * a.dot(a)
    )

    residuals = [
        train_energy_query_energy,
        train_grad_query_energy,
        train_energy_query_grad,
        train_grad_query_grad,
        diagonal_grad_prior,
    ]
    for residual in residuals:
        assert sp.simplify(residual) == 0, residual

    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
