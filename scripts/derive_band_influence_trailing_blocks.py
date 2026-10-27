# SPDX-License-Identifier: MIT
"""Diagonal precision blocks from trailing triangular solves.

The band influence of observation j needs the precision block

    G_j = E_j^T C^{-1} E_j,

where E_j selects the b = D + 1 rows (energy and gradient) of geometry j.
Whitening E_j against the whole factor, V = L^{-1} E_j, costs order^2 b
per geometry and order^3 over all of them.

Order the rows by observation, so the rows of geometry j are the
contiguous range [s, s + b), s = j b. With Q the permutation from the
channel-major layout, C' = Q C Q^T = L' L'^T and E_j' = Q E_j, so

    G_j = E_j'^T C'^{-1} E_j' = (L'^{-1} E_j')^T (L'^{-1} E_j').

Forward substitution against a lower-triangular L' leaves every entry of
L'^{-1} e_c above row c exactly zero, so V = L'^{-1} E_j' vanishes above
row s and its trailing rows solve the trailing system

    L'[s:, s:] V[s:] = [I_b; 0].

The cost per geometry falls to (order - s)^2 b and over all geometries to
about order^3 / 3. The quantities taken from the permuted factor (alpha,
the band weights W and every G_j) equal the channel-major ones in exact
arithmetic; in floating point they differ by the rounding of a different
summation order, O(eps kappa(C)).

Checks:
1. Symbolic (SymPy): for a generic 6x6 Cholesky factor with b = 2, the
   rows of L^{-1} E_j above s vanish and the trailing solves reproduce
   the diagonal blocks of C^{-1} exactly.
2. Symbolic: Q^T X Q inverts C exactly when X inverts Q C Q^T.
3. Numeric: a channel-major SPD covariance with n_obs = 6, D = 3; every
   G_j from trailing solves matches E_j^T C^{-1} E_j to 1e-12 relative.
"""

import numpy as np
import sympy as sp


def check_symbolic_blocks() -> None:
    # Every SPD matrix is M M^T for a lower-triangular M with positive
    # diagonal, and M is then its Cholesky factor. With M generic the
    # trailing solves must reproduce the diagonal blocks of
    # C^{-1} = M^{-T} M^{-1} identically.
    n, b = 6, 2
    M = sp.zeros(n, n)
    for i in range(n):
        for k in range(i + 1):
            M[i, k] = sp.Symbol(f"m{i}{k}", positive=(i == k), real=True)
    M_inv = M.lower_triangular_solve(sp.eye(n))
    P = M_inv.T * M_inv
    for j in range(n // b):
        s = j * b
        rhs = sp.zeros(n - s, b)
        rhs[:b, :b] = sp.eye(b)
        V = M[s:, s:].lower_triangular_solve(rhs)
        # Rows of M^{-1} E_j above s vanish identically.
        full = M_inv[:, s : s + b]
        assert full[:s, :] == sp.zeros(s, b), j
        assert sp.simplify(full[s:, :] - V) == sp.zeros(n - s, b), j
        G = V.T * V
        assert sp.simplify(G - P[s : s + b, s : s + b]) == sp.zeros(b, b), j
    print("trailing_block_identity (symbolic): ok")


def check_symbolic_permuted_solve() -> None:
    # alpha from the observation-major factor equals C^{-1} y: Q is a
    # permutation, so Q^T (Q C Q^T)^{-1} Q = C^{-1} for any invertible C.
    n_obs, b = 3, 2
    n = n_obs * b
    Q = sp.zeros(n, n)
    for j in range(n_obs):
        for c in range(b):
            Q[j * b + c, j + c * n_obs] = 1
    assert Q * Q.T == sp.eye(n)
    C = sp.Matrix(n, n, lambda i, k: sp.Symbol(f"c{min(i, k)}{max(i, k)}"))
    Cp = Q * C * Q.T
    X = sp.Matrix(n, n, lambda i, k: sp.Symbol(f"x{i}{k}"))
    # Q^T X Q inverts C exactly when X inverts Q C Q^T.
    lhs = (Q.T * X * Q) * C - sp.eye(n)
    rhs = Q.T * (X * Cp - sp.eye(n)) * Q
    assert sp.expand(lhs - rhs) == sp.zeros(n, n)
    print("permuted_solve_identity (symbolic): ok")


def check_numeric_channel_major() -> None:
    rng = np.random.default_rng(20261010)
    n_obs, d = 6, 3
    b = d + 1
    n = n_obs * b
    A = rng.standard_normal((n, n))
    C = A @ A.T + 0.1 * np.eye(n)
    P = np.linalg.inv(C)
    perm = np.empty(n, dtype=int)  # channel-major -> observation-major
    for j in range(n_obs):
        for c in range(b):
            perm[j + c * n_obs] = j * b + c
    Cp = np.empty_like(C)
    Cp[np.ix_(perm, perm)] = C
    Lp = np.linalg.cholesky(Cp)
    for j in range(n_obs):
        idx = [j + c * n_obs for c in range(b)]
        expected = P[np.ix_(idx, idx)]
        s = j * b
        rhs = np.zeros((n - s, b))
        rhs[:b] = np.eye(b)
        V = np.linalg.solve(Lp[s:, s:], rhs)
        G = V.T @ V
        err = np.linalg.norm(G - expected) / np.linalg.norm(expected)
        assert err < 1e-12, (j, err)
    flops_full = n_obs * n * n * b
    flops_trailing = sum((n - j * b) ** 2 * b for j in range(n_obs))
    print(
        "channel_major_blocks (numeric): ok, "
        f"trailing/full solve work = {flops_trailing / flops_full:.3f}"
    )


if __name__ == "__main__":
    check_symbolic_blocks()
    check_symbolic_permuted_solve()
    check_numeric_channel_major()
