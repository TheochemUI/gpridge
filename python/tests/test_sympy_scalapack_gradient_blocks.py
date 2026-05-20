"""Symbolic and numeric validation for ScaLAPACK gradient block contractions.

These tests validate the algebra used by the distributed training-gradient
path without depending on the Python extension module. They prove that the
blockwise contractions used in the MPI code are exactly equivalent to the dense
GP gradient formulas for both the trace term and the quadratic term.
"""

import numpy as np
import pytest
import sympy as sp


def _block_matrix(a00, a01, a10, a11):
    """Assemble a 4x4 matrix from four 2x2 SymPy blocks."""
    top = a00.row_join(a01)
    bot = a10.row_join(a11)
    return top.col_join(bot)


def _dense_trace_from_blocks(inv_c, dk):
    return sp.simplify(sp.trace(inv_c * dk))


def _blockwise_trace_from_blocks(inv00, inv01, inv10, inv11, dk00, dk01, dk10, dk11):
    return sp.simplify(
        sum((inv00.multiply_elementwise(dk00)).reshape(4, 1))
        + sum((inv01.multiply_elementwise(dk01)).reshape(4, 1))
        + sum((inv10.multiply_elementwise(dk10)).reshape(4, 1))
        + sum((inv11.multiply_elementwise(dk11)).reshape(4, 1))
    )


def _dense_quadratic_from_blocks(vec, dk):
    return sp.simplify((vec.T * dk * vec)[0, 0])


def _blockwise_quadratic_from_blocks(b0, b1, dk00, dk01, dk10, dk11):
    return sp.simplify(
        (b0.T * dk00 * b0)[0, 0]
        + (b0.T * dk01 * b1)[0, 0]
        + (b1.T * dk10 * b0)[0, 0]
        + (b1.T * dk11 * b1)[0, 0]
    )


def test_trace_block_contraction_matches_dense_formula_symbolically():
    """Sum of block Frobenius products equals trace(invC * dK) exactly."""
    a = sp.Matrix([[sp.Symbol("a00"), sp.Symbol("a01")],
                   [sp.Symbol("a01"), sp.Symbol("a11")]])
    b = sp.Matrix([[sp.Symbol("b00"), sp.Symbol("b01")],
                   [sp.Symbol("b10"), sp.Symbol("b11")]])
    d = sp.Matrix([[sp.Symbol("d00"), sp.Symbol("d01")],
                   [sp.Symbol("d01"), sp.Symbol("d11")]])

    p = sp.Matrix([[sp.Symbol("p00"), sp.Symbol("p01")],
                   [sp.Symbol("p01"), sp.Symbol("p11")]])
    q = sp.Matrix([[sp.Symbol("q00"), sp.Symbol("q01")],
                   [sp.Symbol("q10"), sp.Symbol("q11")]])
    r = sp.Matrix([[sp.Symbol("r00"), sp.Symbol("r01")],
                   [sp.Symbol("r01"), sp.Symbol("r11")]])

    inv_c = _block_matrix(a, b, b.T, d)
    dk = _block_matrix(p, q, q.T, r)

    dense = _dense_trace_from_blocks(inv_c, dk)
    blockwise = _blockwise_trace_from_blocks(a, b, b.T, d, p, q, q.T, r)

    assert sp.simplify(dense - blockwise) == 0


def test_trace_cholesky_operator_matches_inverse_trace_symbolically():
    """The trace term can be written with solves, without materializing C^-1."""
    l11, l21, l22 = sp.symbols("l11 l21 l22", nonzero=True)
    d00, d01, d11 = sp.symbols("d00 d01 d11")

    L = sp.Matrix([[l11, 0], [l21, l22]])
    C = L * L.T
    D = sp.Matrix([[d00, d01], [d01, d11]])

    inverse_trace = sp.simplify(sp.trace(C.inv() * D))
    solve_trace = sp.simplify(sp.trace(L.inv() * D * L.T.inv()))

    assert sp.simplify(inverse_trace - solve_trace) == 0


def test_cached_lower_triangle_symmetric_trace_matches_dense_symbolically():
    """Lower-triangle inverse storage is enough for trace(invC * dK)."""
    a00, a10, a11, a20, a21, a22 = sp.symbols("a00 a10 a11 a20 a21 a22")
    d00, d10, d11, d20, d21, d22 = sp.symbols("d00 d10 d11 d20 d21 d22")

    inv_c = sp.Matrix(
        [
            [a00, a10, a20],
            [a10, a11, a21],
            [a20, a21, a22],
        ]
    )
    dk = sp.Matrix(
        [
            [d00, d10, d20],
            [d10, d11, d21],
            [d20, d21, d22],
        ]
    )

    dense = sp.trace(inv_c * dk)
    lower = (
        a00 * d00
        + a11 * d11
        + a22 * d22
        + 2 * (a10 * d10 + a20 * d20 + a21 * d21)
    )

    assert sp.simplify(dense - lower) == 0


def test_quadratic_block_contraction_matches_dense_formula_symbolically():
    """Sum of block vector contractions equals b^T dK b exactly."""
    p = sp.Matrix([[sp.Symbol("p00"), sp.Symbol("p01")],
                   [sp.Symbol("p01"), sp.Symbol("p11")]])
    q = sp.Matrix([[sp.Symbol("q00"), sp.Symbol("q01")],
                   [sp.Symbol("q10"), sp.Symbol("q11")]])
    r = sp.Matrix([[sp.Symbol("r00"), sp.Symbol("r01")],
                   [sp.Symbol("r01"), sp.Symbol("r11")]])

    dk = _block_matrix(p, q, q.T, r)
    b0 = sp.Matrix([[sp.Symbol("u0")], [sp.Symbol("u1")]])
    b1 = sp.Matrix([[sp.Symbol("v0")], [sp.Symbol("v1")]])
    vec = b0.col_join(b1)

    dense = _dense_quadratic_from_blocks(vec, dk)
    blockwise = _blockwise_quadratic_from_blocks(b0, b1, p, q, q.T, r)

    assert sp.simplify(dense - blockwise) == 0


def test_blockwise_numeric_accumulation_matches_dense_reference():
    """Concrete numeric check for a larger symmetric block-partitioned system."""
    rng = np.random.default_rng(7)
    block_size = 2
    n_blocks = 3
    n = block_size * n_blocks

    m = rng.normal(size=(n, n))
    inv_c = m.T @ m + np.eye(n)

    raw = rng.normal(size=(n, n))
    dk = raw + raw.T
    b = rng.normal(size=n)

    dense_trace = float(np.trace(inv_c @ dk))
    dense_quad = float(b @ dk @ b)

    block_trace = 0.0
    block_quad = 0.0
    for i in range(n_blocks):
        row = slice(i * block_size, (i + 1) * block_size)
        b_row = b[row]
        for j in range(n_blocks):
            col = slice(j * block_size, (j + 1) * block_size)
            block_trace += float(np.sum(inv_c[row, col] * dk[row, col]))
            block_quad += float(b_row @ dk[row, col] @ b[col])

    assert block_trace == pytest.approx(dense_trace, rel=1e-12, abs=1e-12)
    assert block_quad == pytest.approx(dense_quad, rel=1e-12, abs=1e-12)


def test_permuted_lower_triangle_cached_inverse_matches_unpermuted_trace():
    """Permutation-mapped lower-triangular inverse gives the same trace sum."""
    rng = np.random.default_rng(17)
    n_obs = 3
    n_blocks = 3
    n = n_obs * n_blocks

    raw = rng.normal(size=(n, n))
    inv_c = raw.T @ raw + np.eye(n)

    # Observation-tiled permutation used by the ScaLAPACK path.
    perm = []
    for row in range(n_obs):
        for block in range(n_blocks):
            perm.append(block * n_obs + row)
    inv_perm = np.empty(n, dtype=int)
    for idx, original in enumerate(perm):
        inv_perm[original] = idx

    inv_c_perm = inv_c[np.ix_(perm, perm)]
    inv_c_cached = np.tril(inv_c_perm)

    row_block = 0
    col_block = 2
    row = slice(row_block * n_obs, (row_block + 1) * n_obs)
    col = slice(col_block * n_obs, (col_block + 1) * n_obs)

    dk_block = rng.normal(size=(n_obs, n_obs))
    dense = float(np.sum(inv_c[row, col] * dk_block))

    mapped = 0.0
    for local_i in range(n_obs):
        for local_j in range(n_obs):
            global_i = row.start + local_i
            global_j = col.start + local_j
            perm_i = int(inv_perm[global_i])
            perm_j = int(inv_perm[global_j])

            if perm_i >= perm_j:
                cached_value = inv_c_cached[perm_i, perm_j]
                field_value = dk_block[local_i, local_j]
            else:
                cached_value = inv_c_cached[perm_j, perm_i]
                field_value = dk_block[local_i, local_j]
            mapped += float(cached_value * field_value)

    assert mapped == pytest.approx(dense, rel=1e-12, abs=1e-12)
