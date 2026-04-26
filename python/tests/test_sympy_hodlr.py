"""SymPy validation of the HODLR (Hierarchically Off-Diagonal Low-Rank)
factorisation identities used by gpr/linalg/hodlr/.

The HODLR backend partitions the kernel matrix K (N x N, SPD) into a
binary tree of leaves of size <= leaf_size. At each internal node the
matrix is decomposed as

    K = D + U V^T,                                                   (1)

where D is block-diagonal in the children's blocks and (U, V) carry the
two off-diagonal blocks compressed via partial-pivoted ACA. The factor
exposes solve(v), solve_mat(B), log_det(), and trace_inv_times(B); each
of these reduces to repeated application of the Woodbury and matrix-
determinant identities to the children, recursively.

Pinned identities:

  H1: Sherman-Morrison-Woodbury identity for K = D + U V^T.
  H2: Matrix-determinant lemma: det(K) = det(D) * det(I + V^T D^{-1} U).
  H3: trace_inv_times: tr(K^{-1} B) = sum(diag(K^{-1} B)).
  H4: Solve recursion correctness: if D is block-diagonal with blocks
      D_1, D_2 then D^{-1} v = [D_1^{-1} v_1; D_2^{-1} v_2].
  H5: Symmetric ACA off-diagonal: for SPD K, K[J, I] = K[I, J]^T so the
      lower-off-diagonal compression is the transpose of the upper.
  H6: Recursive log_det: log_det(K) = log_det(D) + log_det(I + V^T D^{-1} U).

These prove the *numerical scheme*; ACA convergence (the rank choice) is
an empirical bound -- verified separately in C++ tests against dense LLT.

Run via:

    pixi run -e symbolic pytest python/tests/test_sympy_hodlr.py -v
"""
import sympy as sp


def _spd_block(n, sym):
    """Return an n x n symbolic SPD matrix built from a Cholesky factor of
    independent variables, so its inverse and determinant exist symbolically."""
    L_entries = sp.symbols(f"{sym}0:{n*n}", real=True)
    L = sp.Matrix(n, n, lambda i, j: L_entries[i * n + j] if j <= i else 0)
    # Force unit diagonal so L is non-singular generically.
    for i in range(n):
        L[i, i] = sp.Symbol(f"{sym}d{i}", positive=True)
    return L * L.T


# ----------------------------------------------------------------------
# H1: Sherman-Morrison-Woodbury identity for K = D + U V^T.
#
#   (D + U V^T)^{-1}
#     = D^{-1} - D^{-1} U (I + V^T D^{-1} U)^{-1} V^T D^{-1}.
# ----------------------------------------------------------------------
def test_woodbury_identity():
    # 4x4 with block-diagonal D = diag(D_1, D_2), each 2x2 SPD.
    D1 = _spd_block(2, "a")
    D2 = _spd_block(2, "b")
    D = sp.Matrix.zeros(4, 4)
    D[0:2, 0:2] = D1
    D[2:4, 2:4] = D2

    # Off-diagonal low-rank: U = [[U_L; 0], [0; U_R]], V = [[0; V_R]; [V_L; 0]]
    # so that U V^T puts U_L V_L^T in the upper-right block and U_R V_R^T in
    # the lower-left -- the canonical HODLR off-diagonal pattern.
    u_L = sp.Matrix(2, 1, sp.symbols("uL0:2"))
    u_R = sp.Matrix(2, 1, sp.symbols("uR0:2"))
    v_L = sp.Matrix(2, 1, sp.symbols("vL0:2"))
    v_R = sp.Matrix(2, 1, sp.symbols("vR0:2"))

    U = sp.Matrix.zeros(4, 2)
    U[0:2, 0] = u_L
    U[2:4, 1] = u_R
    V = sp.Matrix.zeros(4, 2)
    V[2:4, 0] = v_L  # lower-left block carries v_L
    V[0:2, 1] = v_R  # upper-right block carries v_R

    K = D + U * V.T
    # Force K invertible by adding small ridge symbol on the diagonal.
    eps = sp.Symbol("eps", positive=True)
    K = K + eps * sp.eye(4)
    D_e = D + eps * sp.eye(4)

    # Direct inverse.
    K_inv_direct = K.inv()

    # Woodbury inverse.
    Dinv = D_e.inv()
    inner = sp.eye(2) + V.T * Dinv * U
    K_inv_wood = Dinv - Dinv * U * inner.inv() * V.T * Dinv

    diff = sp.simplify(K_inv_direct - K_inv_wood)
    # Term-by-term check.
    for i in range(4):
        for j in range(4):
            assert sp.simplify(diff[i, j]) == 0, f"Woodbury fails at ({i}, {j})"


# ----------------------------------------------------------------------
# H2: Matrix-determinant lemma:
#
#   det(D + U V^T) = det(D) * det(I + V^T D^{-1} U).
# ----------------------------------------------------------------------
def test_matrix_determinant_lemma():
    D1 = _spd_block(2, "a")
    D2 = _spd_block(2, "b")
    D = sp.Matrix.zeros(4, 4)
    D[0:2, 0:2] = D1
    D[2:4, 2:4] = D2

    u_L = sp.Matrix(2, 1, sp.symbols("uL0:2"))
    u_R = sp.Matrix(2, 1, sp.symbols("uR0:2"))
    v_L = sp.Matrix(2, 1, sp.symbols("vL0:2"))
    v_R = sp.Matrix(2, 1, sp.symbols("vR0:2"))
    U = sp.Matrix.zeros(4, 2)
    U[0:2, 0] = u_L
    U[2:4, 1] = u_R
    V = sp.Matrix.zeros(4, 2)
    V[2:4, 0] = v_L
    V[0:2, 1] = v_R

    eps = sp.Symbol("eps", positive=True)
    K = D + U * V.T + eps * sp.eye(4)
    D_e = D + eps * sp.eye(4)

    det_direct = K.det()
    det_lemma = D_e.det() * (sp.eye(2) + V.T * D_e.inv() * U).det()
    assert sp.simplify(det_direct - det_lemma) == 0


# ----------------------------------------------------------------------
# H3: trace_inv_times = sum(diag(K^{-1} B)).
# ----------------------------------------------------------------------
def test_trace_inv_times_equals_diagonal_sum():
    K = _spd_block(3, "k")
    eps = sp.Symbol("eps", positive=True)
    K = K + eps * sp.eye(3)

    B = sp.Matrix(3, 3, sp.symbols("b0:9", real=True))

    direct_trace = (K.inv() * B).trace()
    diag_sum = sum((K.inv() * B)[i, i] for i in range(3))

    assert sp.simplify(direct_trace - diag_sum) == 0


# ----------------------------------------------------------------------
# H4: Block-diagonal solve splits cleanly per block.
# ----------------------------------------------------------------------
def test_block_diagonal_solve_splits():
    D1 = _spd_block(2, "a")
    D2 = _spd_block(3, "b")
    eps = sp.Symbol("eps", positive=True)
    D1 = D1 + eps * sp.eye(2)
    D2 = D2 + eps * sp.eye(3)
    D = sp.Matrix.zeros(5, 5)
    D[0:2, 0:2] = D1
    D[2:5, 2:5] = D2

    v = sp.Matrix(5, 1, sp.symbols("v0:5", real=True))
    direct = D.inv() * v
    block = sp.Matrix.vstack(D1.inv() * v[0:2, :], D2.inv() * v[2:5, :])
    diff = sp.simplify(direct - block)
    for i in range(5):
        assert sp.simplify(diff[i, 0]) == 0


# ----------------------------------------------------------------------
# H5: For symmetric K, K[J, I] = K[I, J]^T -- HODLR exploits this so the
# lower-off-diagonal compression equals the transpose of the upper.
# ----------------------------------------------------------------------
def test_symmetric_off_diagonal_blocks_are_transposes():
    K = _spd_block(4, "k")
    upper = K[0:2, 2:4]
    lower = K[2:4, 0:2]
    diff = sp.simplify(lower - upper.T)
    for i in range(2):
        for j in range(2):
            assert sp.simplify(diff[i, j]) == 0


# ----------------------------------------------------------------------
# H6: Recursive log_det:
#
#   log det(D + U V^T) = log det(D) + log det(I + V^T D^{-1} U).
#
# This is the determinant lemma in log space; we verify additivity.
# ----------------------------------------------------------------------
def test_recursive_log_det():
    D1 = _spd_block(2, "a")
    D2 = _spd_block(2, "b")
    D = sp.Matrix.zeros(4, 4)
    D[0:2, 0:2] = D1
    D[2:4, 2:4] = D2

    u_L = sp.Matrix(2, 1, sp.symbols("uL0:2"))
    u_R = sp.Matrix(2, 1, sp.symbols("uR0:2"))
    v_L = sp.Matrix(2, 1, sp.symbols("vL0:2"))
    v_R = sp.Matrix(2, 1, sp.symbols("vR0:2"))
    U = sp.Matrix.zeros(4, 2)
    U[0:2, 0] = u_L
    U[2:4, 1] = u_R
    V = sp.Matrix.zeros(4, 2)
    V[2:4, 0] = v_L
    V[0:2, 1] = v_R

    eps = sp.Symbol("eps", positive=True)
    K = D + U * V.T + eps * sp.eye(4)
    D_e = D + eps * sp.eye(4)

    log_det_direct = sp.log(K.det())
    log_det_recursive = sp.log(D_e.det()) + sp.log(
        (sp.eye(2) + V.T * D_e.inv() * U).det()
    )

    # Equality holds modulo log of complex / sign arguments; symbolic
    # subtraction zeroes only when both arguments are positive. We
    # assert the *exponentiated* difference is 1 instead.
    diff = sp.simplify(sp.exp(log_det_direct - log_det_recursive))
    assert sp.simplify(diff - 1) == 0
