#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Minimum-norm linear steps versus step-following retraction.

The C++ test RetractionIsStepFollowingNotMinimumNorm measures that the linearized
retraction keeps a non-zero constraint-nullspace component in its displacement, so
it is not the minimum-norm linearized step. This script proves the underlying
linear algebra in a full-row-rank example:

Let J (m x d, full row rank m < d) be the active internal-coordinate Jacobian and
dq the requested internal change. Any displacement realizing the change solves
J x = dq; the solution set is x = x_min + n, n in null(J).

Proved:
  (1) the minimum-norm linearized step x_min = J^+ dq satisfies J x_min = dq and
      lies in the row space, N^T x_min = 0 (no nullspace component);
  (2) the step-following retraction x_sf = x_min + P_null s (it preserves the
      requested step s's nullspace projection P_null = N N^T) also solves
      J x_sf = dq, but carries the nullspace component N^T x_sf = N^T s;
  (3) Pythagoras: ||x_sf||^2 = ||x_min||^2 + ||P_null s||^2, so ||x_sf|| >= ||x_min||
      with equality iff N^T s = 0. Hence the linear minimum-norm step is strictly shorter
      whenever the requested step has nullspace mass. This does not establish a
      shortest nonlinear geodesic, or convergence of a finite-step retraction.
"""

from __future__ import annotations

if not __debug__:
    raise RuntimeError("symbolic verification requires assertions; omit -O")

import sympy as sp


def require(name: str, cond) -> None:
    if cond is not True and cond is not sp.true:
        raise AssertionError(f"{name} FAILED ({cond!r})")
    print(f"{name}: ok")


def main() -> None:
    # A full-row-rank active Jacobian (m=1 constraint, d=3 dof) -> 2D nullspace.
    J = sp.Matrix([[1, 1, 0]])
    dq = sp.Symbol("dq", real=True)
    s1, s2, s3 = sp.symbols("s1 s2 s3", real=True)
    s = sp.Matrix([s1, s2, s3])

    # orthonormal nullspace basis N (columns span null(J)): x + y = 0, and z free.
    N = sp.Matrix([[1, 0], [-1, 0], [0, 1]]) * sp.Matrix.diag(1 / sp.sqrt(2), 1)
    require("nullspace_in_kernel", sp.simplify(J * N) == sp.zeros(1, 2))
    require("nullspace_orthonormal", sp.simplify(N.T * N - sp.eye(2)) == sp.zeros(2, 2))

    # (1) minimum-norm linearized step via the pseudoinverse.
    x_min = J.pinv() * sp.Matrix([dq])
    require(
        "min_norm_realizes_change",
        sp.simplify(J * x_min - sp.Matrix([dq])) == sp.zeros(1, 1),
    )
    require(
        "min_norm_has_no_nullspace_component",
        sp.simplify(N.T * x_min) == sp.zeros(2, 1),
    )

    # (2) step-following retraction keeps the requested nullspace projection.
    P_null = N * N.T
    x_sf = x_min + P_null * s
    require(
        "step_following_realizes_change",
        sp.simplify(J * x_sf - sp.Matrix([dq])) == sp.zeros(1, 1),
    )
    require(
        "step_following_keeps_requested_nullspace",
        sp.simplify(N.T * x_sf - N.T * s) == sp.zeros(2, 1),
    )

    # (3) Pythagoras: ||x_sf||^2 = ||x_min||^2 + ||P_null s||^2 (cross term zero).
    cross = sp.simplify((x_min.T * (P_null * s))[0])
    require("orthogonal_decomposition_cross_term_zero", cross == 0)
    excess = sp.simplify(
        (x_sf.T * x_sf)[0] - (x_min.T * x_min)[0] - ((P_null * s).T * (P_null * s))[0]
    )
    require("pythagorean_length_split", excess == 0)
    # the excess length is exactly the nullspace mass, >= 0, zero iff N^T s = 0.
    null_mass = sp.simplify(((P_null * s).T * (P_null * s))[0])
    require("excess_is_nonneg", null_mass.is_nonnegative)
    require(
        "linear_minimum_norm_strictly_shorter_when_nullspace_mass",
        sp.simplify(null_mass.subs({s1: 1, s2: -1, s3: 0})) > 0,
    )
    require(
        "equality_iff_no_nullspace_mass",
        sp.simplify(null_mass.subs({s1: 1, s2: 1, s3: 0})) == 0,
    )

    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
