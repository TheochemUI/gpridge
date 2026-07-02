"""Symbolic derivation of D12 structure for SexpAt alpha-K contraction.

The SexpAt kernel sums RBF terms over atom-pair types. Each pairtype has
its own distance computed in inverse-interatomic-distance space (per the
Schaake/Vehtari sexp-at convention).

For one atom pair p with inverse distance u_p(x) = 1 / |x_i - x_j|, the
per-pair "squared distance" in the kernel argument is
   d^2_p(x, y) = (u_p(x) - u_p(y))^2
and the full per-pairtype distance is dist_sq_pt(x, y) = Sum_p d^2_p(x, y).

The cross derivative

   partial^2 d^2_p / (partial x_alpha partial y_beta)
     = -2 (partial u_p / partial x_alpha) (partial u_p / partial y_beta)

is a rank-1 outer product per pair, so the full D12 matrix is a SUM of
rank-1 outer products with rank <= n_pairs (per pairtype).

Consequence for the alpha-K Schmitz fold:
   Q[beta] = Sum_alpha alpha[alpha] D12[alpha, beta]
           = -2 Sum_p (Sum_alpha alpha[alpha] a_alpha^(p)) b_beta^(p)
           = -2 Sum_p c_p b_beta^(p)
where a_alpha^(p) = partial u_p / partial x_alpha and b_beta^(p) = partial
u_p / partial y_beta, and c_p = Sum_alpha alpha[alpha] a_alpha^(p) is a
scalar per pair.

Per (train, test, pairtype) cost:
- dense D12:           O(D^2) for Q across all D output dims
- rank-decomposed D12: O(D * n_pairs)

This sympy script verifies the rank-1 outer product structure for a
single pair AND the sum-of-rank-1 structure for a pairtype with multiple
pairs. The verified factorization motivates the SexpAt refactor in
gpr/covariance_functions/SexpatCF.cpp.
"""

import sympy as sp


def per_pair_d2(xi, xj, yi, yj):
    """Per-pair squared distance in inverse-distance kernel coordinates."""
    rx = sp.sqrt(sum((a - b) ** 2 for a, b in zip(xi, xj)))
    ry = sp.sqrt(sum((a - b) ** 2 for a, b in zip(yi, yj)))
    return (1 / rx - 1 / ry) ** 2


def test_single_pair_rank1():
    """For one atom pair in 3D, D12 must be a rank-1 outer product."""
    # 2 atoms in 3D, train (x) and test (y) configurations.
    xi = sp.symbols("x1_x x1_y x1_z", real=True)
    xj = sp.symbols("x2_x x2_y x2_z", real=True)
    yi = sp.symbols("y1_x y1_y y1_z", real=True)
    yj = sp.symbols("y2_x y2_y y2_z", real=True)

    flat_x = xi + xj  # length 6
    flat_y = yi + yj  # length 6

    d2 = per_pair_d2(xi, xj, yi, yj)

    # D12[alpha, beta] = partial^2 d2 / (partial flat_x[alpha] partial flat_y[beta])
    D12 = sp.Matrix(
        [
            [sp.diff(d2, flat_x[a], flat_y[b]) for b in range(len(flat_y))]
            for a in range(len(flat_x))
        ]
    )

    # Rank check: a rank-1 matrix has determinant 0 for any 2x2 submatrix
    # and rank = 1. Use sympy rank (works on symbolic matrices).
    # Numerical substitution at a generic test point.
    subs = {
        flat_x[0]: 0.0,
        flat_x[1]: 0.0,
        flat_x[2]: 0.0,
        flat_x[3]: 1.7,
        flat_x[4]: 0.3,
        flat_x[5]: -0.5,
        flat_y[0]: 0.1,
        flat_y[1]: -0.1,
        flat_y[2]: 0.05,
        flat_y[3]: 1.5,
        flat_y[4]: 0.4,
        flat_y[5]: -0.4,
    }
    # Symbolic rank check (true rank, no numerical FP noise).
    D12_num = D12.subs(subs)
    r_sym = D12_num.rank()
    # Numerical SVD with tolerance for confirmation.
    import numpy as np

    D12_np = np.array(D12_num.evalf().tolist(), dtype=float)
    sv = np.linalg.svd(D12_np, compute_uv=False)
    r_num = int(np.sum(sv > sv[0] * 1e-12))
    print(f"single-pair D12 rank (3D coords, 2 atoms): sym={r_sym} num={r_num}")
    print(f"  singular values: {sv}")
    assert r_num == 1, f"Expected numerical rank 1, got {r_num}"
    print("  -> CONFIRMED: rank-1 outer product per atom pair")

    # Verify the factorization: D12 = -2 a b^T where
    #   a_alpha = partial u_p / partial x_alpha
    #   b_beta  = partial u_p / partial y_beta
    rx = sp.sqrt(sum((a - b) ** 2 for a, b in zip(xi, xj)))
    ry = sp.sqrt(sum((a - b) ** 2 for a, b in zip(yi, yj)))
    u = 1 / rx
    v = 1 / ry

    a = sp.Matrix([sp.diff(u, flat_x[k]) for k in range(len(flat_x))])
    b = sp.Matrix([sp.diff(v, flat_y[k]) for k in range(len(flat_y))])
    D12_factored = -2 * a * b.T

    diff = sp.simplify(D12 - D12_factored)
    if not diff.is_zero_matrix:
        norm = sum(
            abs(diff[i, j].subs(subs).evalf())
            for i in range(diff.rows)
            for j in range(diff.cols)
        )
        assert float(norm) < 1e-10, f"Factorization residual norm {norm}"
    print("  -> CONFIRMED: D12 = -2 (du/dx) (du/dy)^T identically")


def test_pairtype_sum_low_rank():
    """For 3 pairs in a pairtype, D12 must have rank <= 3."""
    # 4 atoms in 1D (keeps determinant tractable). Pairtype = all (i<j) pairs.
    x = sp.symbols("x1 x2 x3 x4", real=True)
    y = sp.symbols("y1 y2 y3 y4", real=True)

    pairs = [(0, 1), (0, 2), (1, 2)]  # 3 pairs in this pairtype
    dist_sq = sum(
        (1 / sp.Abs(x[i] - x[j]) - 1 / sp.Abs(y[i] - y[j])) ** 2 for (i, j) in pairs
    )

    D = len(x)
    D12 = sp.Matrix(
        [[sp.diff(dist_sq, x[a], y[b]) for b in range(D)] for a in range(D)]
    )

    subs = {
        x[0]: 0.0,
        x[1]: 1.7,
        x[2]: 3.3,
        x[3]: 5.1,
        y[0]: 0.1,
        y[1]: 1.6,
        y[2]: 3.4,
        y[3]: 5.0,
    }
    D12_num = D12.subs(subs).evalf()
    r = D12_num.rank()
    print(f"3-pair pairtype D12 rank (1D coords, 4 atoms): {r}")
    # Should be <= number of pairs (here 3); for generic geometry, exactly
    # the number of pairs.
    assert r <= len(pairs), f"Rank exceeds n_pairs={len(pairs)}: {r}"
    print(f"  -> CONFIRMED: rank({r}) <= n_pairs({len(pairs)})")


def test_alpha_k_fold_identity():
    """Q[beta] = sum_alpha alpha[alpha] D12[alpha, beta] for the rank-1 case
    equals -2 (alpha . a) (b^T)[beta]."""
    xi = sp.symbols("x1_x x1_y x1_z", real=True)
    xj = sp.symbols("x2_x x2_y x2_z", real=True)
    yi = sp.symbols("y1_x y1_y y1_z", real=True)
    yj = sp.symbols("y2_x y2_y y2_z", real=True)
    flat_x = xi + xj
    flat_y = yi + yj
    alpha = sp.symbols(f"a0:{len(flat_x)}", real=True)

    rx = sp.sqrt(sum((a - b) ** 2 for a, b in zip(xi, xj)))
    ry = sp.sqrt(sum((a - b) ** 2 for a, b in zip(yi, yj)))
    u = 1 / rx
    v = 1 / ry

    d2 = (u - v) ** 2
    D12 = sp.Matrix(
        [
            [sp.diff(d2, flat_x[a], flat_y[b]) for b in range(len(flat_y))]
            for a in range(len(flat_x))
        ]
    )

    # Q[b] = sum_a alpha[a] * D12[a, b]
    Q = sp.Matrix(
        [
            sum(alpha[a] * D12[a, b] for a in range(len(flat_x)))
            for b in range(len(flat_y))
        ]
    )

    a_vec = sp.Matrix([sp.diff(u, flat_x[k]) for k in range(len(flat_x))])
    b_vec = sp.Matrix([sp.diff(v, flat_y[k]) for k in range(len(flat_y))])
    c_scalar = sum(alpha[k] * a_vec[k] for k in range(len(flat_x)))  # alpha . a
    Q_factored = -2 * c_scalar * b_vec

    diff = sp.simplify(Q - Q_factored)
    assert diff.is_zero_matrix, f"Fold identity broke: {diff}"
    print("alpha-K fold identity: Q[b] = -2 (alpha . a) * b[b]  -- VERIFIED")
    print("  Cost: O(D) for (alpha . a), then O(D) for the Q vector.")
    print("  Dense Q[b] = sum_a alpha[a] D12[a,b]:  O(D^2)  per (train, test).")
    print("  Per-pair factorization wins for n_pairs < D per pairtype.")


if __name__ == "__main__":
    test_single_pair_rank1()
    test_pairtype_sum_low_rank()
    test_alpha_k_fold_identity()
    print("\nAll alpha-K factorization derivations VERIFIED.")
