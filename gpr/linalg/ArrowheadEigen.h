// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_LINALG_ARROWHEADEIGEN_H_
#define GPR_LINALG_ARROWHEADEIGEN_H_

#include <Eigen/Core>

namespace gpr::linalg {

/// Eigenpairs of a symmetric diagonal-plus-border matrix.
///
///     M = [ diag(d)   B ]      d in R^p,  B in R^{p x k},  A in R^{k x k}
///         [ B^T       A ]
///
/// This is the shape the HS-SVD append builds: the old basis already
/// diagonalises the old kernel, so the leading block is diagonal and the
/// appended observations are a narrow border. A dense eigensolver costs
/// O((p+k)^3) on it; the structure costs O(k (p+k)^2), and k is one or
/// two because that is how many rows an acquisition adds.
///
/// Accuracy is the whole difficulty, not speed. Two things are needed and
/// both are done here:
///
///   - the secular equation is solved in a SHIFTED variable, so the
///     quantity that decides an eigenvector is a difference of nearby
///     diagonal entries rather than a difference of a diagonal entry and
///     a nearly equal eigenvalue;
///   - the coupling vector is reconstructed from the computed eigenvalues
///     through Lowner's theorem before eigenvectors are formed. Forming
///     them from the original coupling gives vectors that lose
///     orthogonality when eigenvalues cluster, which is exactly what an
///     eight-decade flat spectrum produces.
///
/// Deflation handles the two degenerate directions: a negligible border
/// entry means its diagonal entry is already an eigenvalue, and two equal
/// diagonal entries are rotated so that one coupling entry becomes zero
/// and deflates. The zero block that the residual directions contribute
/// deflates through the first of those by construction.
///
/// Returns false when the structure or the arguments do not hold, leaving
/// the outputs untouched so a caller falls back to a dense solve.
///
/// @param d   diagonal of the leading block, any order.
/// @param B   border, p x k.
/// @param A   trailing block, k x k, symmetrised internally.
/// @param evals_asc  ascending eigenvalues, size p + k.
/// @param evecs      matching eigenvectors as columns, (p+k) x (p+k).
bool arrowheadEigen(const Eigen::VectorXd& d, const Eigen::MatrixXd& B,
                    const Eigen::MatrixXd& A, Eigen::VectorXd& evals_asc,
                    Eigen::MatrixXd& evecs);

/// Single-border case, the primitive the block version iterates.
/// M = [diag(d), z; z^T, alpha].
bool arrowheadEigenRankOne(const Eigen::VectorXd& d, const Eigen::VectorXd& z,
                           double alpha, Eigen::VectorXd& evals_asc,
                           Eigen::MatrixXd& evecs);

}  // namespace gpr::linalg

#endif
