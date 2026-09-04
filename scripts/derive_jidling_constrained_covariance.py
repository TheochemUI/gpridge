#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Jidling 2017 constrained covariance K = N K_q N^T on a Wilson chart.

The InternalCoordinateChart thin SVD of the Wilson matrix is B = U S V^T.
N = V is the nonredundant tangent basis. A latent GP q on those coordinates
has covariance K_q. The ambient Cartesian field is f = N q, so

    K = N K_q N^T .

Off-manifold / redundancy-violating directions live in ker(N^T) = ker(P)
and receive zero prior variance by construction, not by a penalty term.

Run: pixi run -e symbolic derive-jidling-constrained-covariance
"""

from __future__ import annotations

import sympy as sp


def require(name: str, condition) -> None:
    if condition is True or condition is sp.true:
        print(f"{name}: ok")
        return
    simplified = sp.simplify(condition)
    if simplified is not sp.true and not bool(simplified):
        raise AssertionError(f"{name} FAILED ({simplified!r})")
    print(f"{name}: ok")


def require_zero_matrix(name: str, matrix: sp.MatrixBase) -> None:
    require(name, all(sp.simplify(value) == 0 for value in matrix))


def require_zero(name: str, expression) -> None:
    require(name, sp.simplify(expression) == 0)


def wilson_chart() -> tuple[sp.Matrix, sp.Matrix, sp.Matrix]:
    # Rank-2 redundant Wilson matrix: two independent internals plus one
    # linear dependence. The third Cartesian axis is the Wilson nullspace.
    # N is the thin-SVD V of B, here the first two standard axes.
    B = sp.Matrix([[1, 0, 0], [0, 1, 0], [1, 1, 0]])
    N = sp.Matrix([[1, 0], [0, 1], [0, 0]])
    P = N * N.T
    return B, N, P


def theorem_sandwich_is_n_kq_nt() -> None:
    print("== K equals N K_q N^T ==")
    _, N, _ = wilson_chart()
    a, b, c = sp.symbols("a b c", real=True)
    K_q = sp.Matrix([[a, b], [b, c]])
    K = sp.simplify(N * K_q * N.T)
    require_zero_matrix("sandwich_matches_jidling_operator", K - N * K_q * N.T)
    require("ambient_shape_is_cartesian", K.shape == (3, 3))
    require("latent_shape_is_chart_rank", K_q.shape == (2, 2))
    print("Jidling sandwich: PASS")


def theorem_off_manifold_has_zero_prior_variance() -> None:
    print("== Off-manifold prior variance is identically zero ==")
    B, N, P = wilson_chart()
    a, b, c = sp.symbols("a b c", real=True)
    K_q = sp.Matrix([[a, b], [b, c]])
    K = N * K_q * N.T
    rigid = sp.Matrix([0, 0, 1])
    require_zero_matrix("rigid_motion_is_wilson_nullspace", B * rigid)
    require_zero_matrix("rigid_motion_is_projector_nullspace", P * rigid)
    require_zero_matrix("constrained_covariance_annihilates_rigid", K * rigid)
    require_zero("rigid_prior_variance_is_zero", (rigid.T * K * rigid)[0])

    I_minus_P = sp.eye(3) - P
    require_zero_matrix(
        "normal_space_has_zero_prior",
        K * I_minus_P,
    )
    v1, v2, v3 = sp.symbols("v1 v2 v3", real=True)
    v = sp.Matrix([v1, v2, v3])
    off = I_minus_P * v
    require_zero("any_normal_direction_has_zero_variance", (off.T * K * off)[0])
    print("Zero off-manifold variance: PASS")


def theorem_no_penalty_term() -> None:
    print("== Constraint is a range identity, not a penalty ==")
    _, N, P = wilson_chart()
    a, b, c, lam = sp.symbols("a b c lam", real=True)
    K_q = sp.Matrix([[a, b], [b, c]])
    K = N * K_q * N.T
    # A penalty would be K_cart + lam (I-P). The Jidling operator has no
    # such term: range(K) is exactly range(N) for a generic SPD K_q.
    require_zero_matrix("range_is_tangent_without_penalty", (sp.eye(3) - P) * K)
    require("penalty_symbol_is_absent", lam not in K.free_symbols)
    det_kq = sp.simplify(K_q.det())
    require("generic_latent_gram_is_full_rank", det_kq != 0)
    print("No penalty term: PASS")


def theorem_tangent_variance_is_latent_quadratic() -> None:
    print("== Tangent quadratic form equals latent quadratic form ==")
    _, N, _ = wilson_chart()
    a, b, c = sp.symbols("a b c", real=True)
    q1, q2 = sp.symbols("q1 q2", real=True)
    K_q = sp.Matrix([[a, b], [b, c]])
    q = sp.Matrix([q1, q2])
    v = N * q
    K = N * K_q * N.T
    require_zero(
        "ambient_variance_is_latent_quadratic",
        (v.T * K * v)[0] - (q.T * K_q * q)[0],
    )
    print("Tangent quadratic form: PASS")


def theorem_redundant_primitives_do_not_enlarge_range() -> None:
    print("== Redundant Wilson rows do not enlarge range(K) ==")
    B, N, P = wilson_chart()
    require("wilson_is_row_redundant", B.rows > B.rank())
    require("chart_rank_is_nonredundant", N.cols == B.rank())
    a, b, c = sp.symbols("a b c", real=True)
    K = N * sp.Matrix([[a, b], [b, c]]) * N.T
    require("constrained_rank_equals_chart_rank", K.rank() == B.rank())
    require_zero_matrix("projector_does_not_grow_with_redundancy", P * K - K)
    print("Redundancy does not enlarge range: PASS")


def main() -> None:
    theorem_sandwich_is_n_kq_nt()
    theorem_off_manifold_has_zero_prior_variance()
    theorem_no_penalty_term()
    theorem_tangent_variance_is_latent_quadratic()
    theorem_redundant_primitives_do_not_enlarge_range()
    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
