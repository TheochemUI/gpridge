// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#ifndef GPR_LINALG_TRIANGULAR_INVERSE_H_
#define GPR_LINALG_TRIANGULAR_INVERSE_H_

#include <Eigen/Dense>

#include "../../backend/Macros.h"

namespace gpr::linalg {

namespace triangular_detail {

// Recursive halving down to single entries: only the lower triangle is read
// or written, and the off-diagonal blocks go through Eigen's triangular
// products.

// Lower triangle of X: L on entry, L^{-1} on exit (LAPACK dtrtri, n^3/3).
inline void invertLowerInPlace(Eigen::Ref<EigenMatrix> X)
{
    const Eigen::Index n = X.rows();
    if (n == 1) {
        X(0, 0) = 1.0 / X(0, 0);
        return;
    }
    const Eigen::Index head = n / 2;
    const Eigen::Index tail = n - head;
    auto A = X.topLeftCorner(head, head);
    auto B = X.bottomLeftCorner(tail, head);
    auto C = X.bottomRightCorner(tail, tail);
    invertLowerInPlace(A);
    invertLowerInPlace(C);
    // [[A, 0], [B, C]]^{-1} = [[A^{-1}, 0], [-C^{-1} B A^{-1}, C^{-1}]].
    const EigenMatrix scaled = B * A.triangularView<Eigen::Lower>();
    B.noalias() = -(C.triangularView<Eigen::Lower>() * scaled);
}

// Lower triangle of X: lower-triangular M on entry, the lower triangle of
// M^T M on exit (LAPACK dlauum, n^3/3).
inline void lowerGramInPlace(Eigen::Ref<EigenMatrix> X)
{
    const Eigen::Index n = X.rows();
    if (n == 1) {
        X(0, 0) *= X(0, 0);
        return;
    }
    const Eigen::Index head = n / 2;
    const Eigen::Index tail = n - head;
    auto A = X.topLeftCorner(head, head);
    auto B = X.bottomLeftCorner(tail, head);
    auto C = X.bottomRightCorner(tail, tail);
    // [[A, 0], [B, C]]^T [[A, 0], [B, C]]
    //   = [[A^T A + B^T B, B^T C], [C^T B, C^T C]].
    lowerGramInPlace(A);
    A.selfadjointView<Eigen::Lower>().rankUpdate(B.transpose());
    const EigenMatrix projected =
        C.triangularView<Eigen::Lower>().transpose() * B;
    B = projected;
    lowerGramInPlace(C);
}

}  // namespace triangular_detail

/**
 * @brief Inverse of a lower-triangular factor through triangular structure.
 *
 * Reads only the lower triangle of @p L. The strictly upper triangle of the
 * result is zero.
 */
inline EigenMatrix lower_triangular_inverse(const EigenMatrix& L)
{
    EigenMatrix X = L;
    if (X.rows() == 0) return X;
    triangular_detail::invertLowerInPlace(X);
    X.triangularView<Eigen::StrictlyUpper>().setZero();
    return X;
}

/**
 * @brief @f$ C^{-1} = L^{-T} L^{-1} @f$ from the triangular inverse and a
 *        triangular Gram (LAPACK dpotri).
 *
 * About @f$ 2n^3/3 @f$ flops against @f$ 3n^3 @f$ for a dense solve against
 * the identity followed by a full product. The result is exactly symmetric.
 */
inline EigenMatrix structured_cholesky_inverse(const EigenMatrix& L)
{
    EigenMatrix X = L;
    const Eigen::Index n = X.rows();
    if (n == 0) return X;
    triangular_detail::invertLowerInPlace(X);
    triangular_detail::lowerGramInPlace(X);
    for (Eigen::Index j = 1; j < n; ++j)
        X.col(j).head(j) = X.row(j).head(j).transpose();
    return X;
}

/**
 * @brief Diagonal of @f$ C^{-1} @f$: the squared column norms of
 *        @f$ L^{-1} @f$.
 */
inline Eigen::VectorXd structured_cholesky_inverse_diagonal(
    const EigenMatrix& L)
{
    EigenMatrix X = L;
    const Eigen::Index n = X.rows();
    Eigen::VectorXd diagonal(n);
    if (n == 0) return diagonal;
    triangular_detail::invertLowerInPlace(X);
    for (Eigen::Index j = 0; j < n; ++j)
        diagonal(j) = X.col(j).tail(n - j).squaredNorm();
    return diagonal;
}

}  // namespace gpr::linalg

#endif  // GPR_LINALG_TRIANGULAR_INVERSE_H_
