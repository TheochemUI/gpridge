// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

// Dense kernels whose rounding is a function of the operand values alone.
// Every output entry is formed by one fixed sequence of binary64 operations
// (inner index ascending, no reassociation, no fused multiply-add: the
// build passes -ffp-contract=off). The loops run over independent entries,
// so vectorization, alignment, blocking and threading cannot change a
// result. They carry the panel and diagonal work of the reproducible
// factorizations next to the exact Scheme II products.

#include <cmath>
#include <cstdint>

namespace gpr::linalg::fixed {

/// Cholesky factor of the lower triangle of the n x n block a (column-major,
/// leading dimension lda), in place. Left-looking: column j receives
/// a(j:, j) -= a(j:, l) a(j, l) for l = 0 .. j-1 in ascending order, then
/// is scaled by its pivot. Returns false at the first pivot that is not
/// positive and finite; the block is then partly overwritten.
inline bool choleskyLower(double* a, std::int64_t lda, std::int64_t n)
{
    for (std::int64_t j = 0; j < n; ++j) {
        double* column = a + j * lda;
        for (std::int64_t l = 0; l < j; ++l) {
            const double* source = a + l * lda;
            const double factor = source[j];
            for (std::int64_t i = j; i < n; ++i)
                column[i] -= source[i] * factor;
        }
        const double pivot = column[j];
        if (!(pivot > 0.0) || !std::isfinite(pivot)) return false;
        const double root = std::sqrt(pivot);
        column[j] = root;
        for (std::int64_t i = j + 1; i < n; ++i)
            column[i] /= root;
    }
    return true;
}

/// X := X L^-T for X (rows x n, leading dimension ldx) and the lower
/// triangle of L (n x n). Column c of X is
/// (X(:, c) - sum_{l<c} X(:, l) L(c, l)) / L(c, c), terms in ascending l.
inline void solveRightLowerTranspose(const double* l, std::int64_t ldl,
                                     std::int64_t n, double* x,
                                     std::int64_t ldx, std::int64_t rows)
{
    for (std::int64_t c = 0; c < n; ++c) {
        double* column = x + c * ldx;
        for (std::int64_t q = 0; q < c; ++q) {
            const double factor = l[c + q * ldl];
            const double* source = x + q * ldx;
            for (std::int64_t i = 0; i < rows; ++i)
                column[i] -= source[i] * factor;
        }
        const double pivot = l[c + c * ldl];
        for (std::int64_t i = 0; i < rows; ++i)
            column[i] /= pivot;
    }
}

/// B := T^-1 B for the lower (lower == true) or upper triangle of T (n x n)
/// and B (n x cols): forward or back substitution, one right-hand side at a
/// time, row r taking the terms of the solved rows in order of solution.
inline void solveLeftTriangular(const double* t, std::int64_t ldt,
                                std::int64_t n, bool lower, double* b,
                                std::int64_t ldb, std::int64_t cols)
{
    for (std::int64_t j = 0; j < cols; ++j) {
        double* x = b + j * ldb;
        if (lower) {
            for (std::int64_t r = 0; r < n; ++r) {
                x[r] /= t[r + r * ldt];
                const double solved = x[r];
                const double* below = t + r * ldt;
                for (std::int64_t i = r + 1; i < n; ++i)
                    x[i] -= below[i] * solved;
            }
        } else {
            for (std::int64_t r = n - 1; r >= 0; --r) {
                x[r] /= t[r + r * ldt];
                const double solved = x[r];
                const double* above = t + r * ldt;
                for (std::int64_t i = 0; i < r; ++i)
                    x[i] -= above[i] * solved;
            }
        }
    }
}

/// C -= op(A) B with op(A) = A (m x k) or A^T (A stored k x m), B (k x n):
/// entry (i, j) subtracts its k terms one at a time in ascending order.
/// For products too narrow to amortize a Scheme II reconstruction.
inline void subtractProduct(const double* a, std::int64_t lda, bool transpose_a,
                            const double* b, std::int64_t ldb, double* c,
                            std::int64_t ldc, std::int64_t m, std::int64_t n,
                            std::int64_t k)
{
    for (std::int64_t j = 0; j < n; ++j) {
        double* out = c + j * ldc;
        for (std::int64_t l = 0; l < k; ++l) {
            const double factor = b[l + j * ldb];
            if (!transpose_a) {
                const double* column = a + l * lda;
                for (std::int64_t i = 0; i < m; ++i)
                    out[i] -= column[i] * factor;
            } else {
                for (std::int64_t i = 0; i < m; ++i)
                    out[i] -= a[l + i * lda] * factor;
            }
        }
    }
}

/// C -= A Bt^T with A (m x k, leading dimension lda) and Bt (n x k,
/// leading dimension ldbt): entry (i, j) subtracts A(i, l) Bt(j, l) one
/// term at a time, l ascending.
inline void subtractProductTransposed(const double* a, std::int64_t lda,
                                      const double* bt, std::int64_t ldbt,
                                      double* c, std::int64_t ldc,
                                      std::int64_t m, std::int64_t n,
                                      std::int64_t k)
{
    for (std::int64_t j = 0; j < n; ++j) {
        double* out = c + j * ldc;
        for (std::int64_t l = 0; l < k; ++l) {
            const double factor = bt[j + l * ldbt];
            const double* column = a + l * lda;
            for (std::int64_t i = 0; i < m; ++i)
                out[i] -= column[i] * factor;
        }
    }
}

}  // namespace gpr::linalg::fixed
