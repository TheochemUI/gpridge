// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

// TU-private leaf helpers shared across the GP module .cpp split.
// All functions are inline so the header can be included from multiple
// translation units without ODR violations. None of these helpers cache
// state or own resources; each takes its inputs as const references and
// returns by value.

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../../backend/Macros.h"
#include "../../../structures/Structures.h"
#include "../../prior/PriorBase.h"
#include "../GaussianProcessRegression.h"

#ifdef GPR_LINALG_SCALAPACK
#include "../../linalg/Backend.h"
#include "../../linalg/DistributedState.h"
#endif

namespace gpr::detail {

inline ScgCurvatureMode parseScgCurvatureMode(const std::string& value)
{
    if (value == "exact") return ScgCurvatureMode::EXACT;
    if (value == "finite_difference")
        return ScgCurvatureMode::FINITE_DIFFERENCE;
    if (value == "nlml_hessian_vector")
        return ScgCurvatureMode::NLML_HESSIAN_VECTOR;
    throw std::invalid_argument("Unknown SCG curvature_mode: " + value);
}

inline double localTraceProduct(const EigenMatrix& A, const EigenMatrix& B)
{
    if (A.rows() != B.rows() || A.cols() != B.cols()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    double sum = 0.0;
    const Eigen::Index size = A.size();
    const double* a = A.data();
    const double* b = B.data();
    for (Eigen::Index i = 0; i < size; ++i)
        sum += a[i] * b[i];
    return sum;
}

inline Eigen::Index leadingDerivativeBlockSize(const Eigen::VectorXd& indices,
                                               const double block_value)
{
    Eigen::Index count = 0;
    while (count < indices.size() && indices(count) == block_value)
        ++count;
    return count;
}

inline void addConstantCovarianceBlock(ConstantCF* const_cov_fun,
                                       const Eigen::VectorXd& row_indices,
                                       const Eigen::VectorXd& col_indices,
                                       EigenMatrix& matrix)
{
    if (const_cov_fun == nullptr || matrix.size() == 0) return;
    const double const_sigma2 = const_cov_fun->getConstSigma2();
    if (const_sigma2 == 0.0) return;

    const Eigen::Index row_block = leadingDerivativeBlockSize(row_indices, 0.0);
    const Eigen::Index col_block = leadingDerivativeBlockSize(col_indices, 0.0);
    if (row_block <= 0 || col_block <= 0 || row_block > matrix.rows() ||
        col_block > matrix.cols()) {
        return;
    }
    matrix.topLeftCorner(row_block, col_block).array() += const_sigma2;
}

/// The column u with u u^T = sigma2 on the energy block, which the solvers add
/// to a factor as one rank-one update. A negative or non-finite sigma2 is not
/// a variance and has no such column. Its square root is NaN or infinite, the
/// update refuses the column, and the factorization fails; a zero column would
/// leave the term out of the factor while the predictions still carry it.
inline Eigen::VectorXd constantCovarianceUpdate(ConstantCF* constant,
                                                const Eigen::VectorXd& indices)
{
    Eigen::VectorXd update = Eigen::VectorXd::Zero(indices.size());
    if (constant != nullptr) {
        const double amplitude = std::sqrt(constant->getConstSigma2());
        for (Eigen::Index row = 0; row < indices.size(); ++row)
            if (indices(row) == 0.0) update(row) = amplitude;
    }
    return update;
}

inline void addSeparatedConstantNugget(ConstantCF* constant,
                                       const Eigen::VectorXd& indices,
                                       const double eta, EigenMatrix& matrix)
{
    if (constant == nullptr || !std::isfinite(eta) || eta == 0.0) return;
    const Eigen::Index count = leadingDerivativeBlockSize(indices, 0.0);
    const Eigen::Index diag_n = std::min(matrix.rows(), matrix.cols());
    if (count <= 0 || count > diag_n) return;
    const double sigma2 = constant->getConstSigma2();
    if (!std::isfinite(sigma2)) return;
    matrix.diagonal().head(count).array() += eta * sigma2;
}

inline bool symmetrizeObservedInformation(Eigen::MatrixXd& H)
{
    if (H.rows() == 0 || H.rows() != H.cols() || !H.allFinite()) {
        return false;
    }
    H = (0.5 * (H + H.transpose())).eval();
    return H.allFinite();
}

// When the triangles disagree, replace the matrix by 0.5*(C+C^T) and
// factor that copy. The product is evaluated first: assigning the
// expression over the same matrix reads entries that the write has
// already replaced. A symmetric matrix is factored as stored. No jitter.
// A symmetric part that will not factor fails, and a symmetric input
// stays unchanged.
template <typename Factor>
inline bool factorCovarianceOrSymmetricPart(EigenMatrix& covariance,
                                            Factor&& factor)
{
    if (covariance.rows() != covariance.cols() || !covariance.allFinite())
        return false;
    if ((covariance - covariance.transpose())
            .template lpNorm<Eigen::Infinity>() > 0.0) {
        covariance = (0.5 * (covariance + covariance.transpose())).eval();
        if (!covariance.allFinite()) return false;
    }
    return static_cast<bool>(factor(covariance));
}

inline Eigen::VectorXd inlaClipToLogBox(const Eigen::VectorXd& theta,
                                        const Eigen::VectorXd& lower,
                                        const Eigen::VectorXd& upper)
{
    if (lower.size() != theta.size() || upper.size() != theta.size()) {
        throw std::invalid_argument("inlaClipToLogBox: bound size mismatch");
    }
    Eigen::VectorXd clipped = theta;
    for (Eigen::Index i = 0; i < clipped.size(); ++i) {
        if (!std::isfinite(lower(i)) || !std::isfinite(upper(i)) ||
            !std::isfinite(clipped(i))) {
            clipped(i) = std::numeric_limits<double>::quiet_NaN();
            continue;
        }
        clipped(i) = std::min(upper(i), std::max(lower(i), clipped(i)));
    }
    return clipped;
}

inline void appendScalarColumn(FieldMatrixd& row, const double value)
{
    if (row.size() == 0) {
        row.resize(1, 1);
        row(0, 0) = value;
        return;
    }
    const Eigen::Index old_cols = row.cols();
    row.conservativeResize(1, old_cols + 1);
    row(0, old_cols) = value;
}

inline Eigen::Vector3d priorParametersVector(const PriorBase& prior)
{
    Eigen::Vector3d out;
    out << prior.getMu(), prior.getS2(), prior.getNu();
    return out;
}

inline void writePredictionVectorToObservation(const Observation& query,
                                               const Eigen::VectorXd& values,
                                               Observation& out)
{
    const Index_t n = query.R.rows();
    const Index_t D = query.R.cols();
    const Eigen::Index n_im = static_cast<Eigen::Index>(n);
    const Eigen::Index n_dim = static_cast<Eigen::Index>(D);
    if (n_im < 0 || n_dim < 0 ||
        (n_dim > 0 &&
         n_im > std::numeric_limits<Eigen::Index>::max() / (n_dim + 1)) ||
        values.size() != n_im * (n_dim + 1)) {
        throw std::invalid_argument(
            "writePredictionVectorToObservation: prediction size does not "
            "match the query");
    }
    out = query;
    out.E.resize(1, n);
    out.E = Eigen::Map<const Eigen::RowVectorXd>(values.data(), n);
    out.G.resize(n, D);
    out.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                           Eigen::Dynamic, Eigen::ColMajor>>(
        values.data() + n, n, D);
}

// In-place variant used by the BMA and PSIS predict paths: image1 is
// the destination for a flattened (N_im * (D + 1)) prediction vector.
// Differs from writePredictionVectorToObservation in that it does not
// reset image1 from a separate query (the caller already has the query
// shape on image1).
inline void writeBMAOutput(const Eigen::VectorXd& flat, Index_t N_im, Index_t D,
                           Observation& image1)
{
    const Eigen::Index n_im = static_cast<Eigen::Index>(N_im);
    const Eigen::Index n_dim = static_cast<Eigen::Index>(D);
    if (n_im < 0 || n_dim < 0 ||
        (n_dim > 0 &&
         n_im > std::numeric_limits<Eigen::Index>::max() / (n_dim + 1)) ||
        flat.size() != n_im * (n_dim + 1)) {
        throw std::invalid_argument(
            "writeBMAOutput: flattened prediction has the wrong length");
    }
    image1.E.resize(1, N_im);
    image1.E = Eigen::Map<const Eigen::RowVectorXd>(flat.data(), N_im);
    image1.G.resize(N_im, D);
    image1.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                              Eigen::Dynamic, Eigen::ColMajor>>(
        flat.data() + N_im, N_im, D);
}

template <typename EigenObject>
inline bool reduce_laplace_factor_vectors_in_grid_order(
    std::vector<EigenObject>& factor_values, linalg::BackendContext& context)
{
    if (factor_values.empty()) return true;

    const Eigen::Index n_values = factor_values.front().size();
    for (const auto& values: factor_values) {
        if (values.size() != n_values) return false;
    }
    const Eigen::Index n_factors =
        static_cast<Eigen::Index>(factor_values.size());
    const Eigen::Index n_total = n_values * n_factors;
    if (n_total > std::numeric_limits<int>::max()) return false;

#ifdef GPR_LINALG_SCALAPACK
    if (context.mpi().nprocs > 1 && n_total > 0) {
        std::vector<double> buffer(static_cast<std::size_t>(n_total), 0.0);
        for (Eigen::Index k = 0; k < n_factors; ++k) {
            std::copy_n(factor_values[static_cast<std::size_t>(k)].data(),
                        static_cast<std::size_t>(n_values),
                        buffer.data() + static_cast<std::size_t>(k * n_values));
        }

        context.ordered_sum_bcast(buffer.data(), static_cast<int>(n_total));

        for (Eigen::Index k = 0; k < n_factors; ++k) {
            std::copy_n(buffer.data() + static_cast<std::size_t>(k * n_values),
                        static_cast<std::size_t>(n_values),
                        factor_values[static_cast<std::size_t>(k)].data());
        }
    }
#endif

    return true;
}

// --- Marchildon & Zingg principled nugget (arXiv:2307.05855, GpGradPy) ---
//
// Bounds cond(K_tilde + eta I) <= kappa_max for the (gradient-enhanced)
// kernel via a DATA-DRIVEN nugget, with no tuned scale. K_tilde =
// P^{-1} K P^{-1}, P = sqrt(diag(K)) is the symmetric Jacobi preconditioner
// that turns K into a unit-diagonal correlation matrix.

// Numerical-stability ceiling for cond(K_tilde + eta I). An SPD Cholesky
// solve has relative error ~ eps * cond; capping cond at 1/sqrt(eps)
// ~ 6.7e7 keeps the relative solve error near sqrt(eps) ~ 1.5e-8, i.e. it
// preserves half of the 16 double-precision digits. This is a stability
// BOUND derived from machine epsilon, not a tuned length/scale parameter.
inline double principledKappaMaxDefault()
{
    return 1.0 / std::sqrt(std::numeric_limits<double>::epsilon());
}

// eta = n_x (d+1) / (kappa_max - 1) for the gradient-enhanced kernel
// (matrix dimension N = n_x (d+1)); eta = n_x / (kappa_max - 1) gradient-
// free. After symmetric Jacobi preconditioning K_tilde has unit diagonal,
// so trace(K_tilde) = N and lambda_max(K_tilde) <= N; adding eta I gives
// cond <= (N + eta) / eta = 1 + N/eta, and eta = N/(kappa_max - 1) makes
// this <= kappa_max.
inline double computePrincipledNugget(Eigen::Index n_x, Eigen::Index d,
                                      double kappa_max,
                                      bool gradient_enhanced = true)
{
    if (!(kappa_max > 1.0) || n_x <= 0) return 0.0;
    const double N = gradient_enhanced
                         ? static_cast<double>(n_x) * static_cast<double>(d + 1)
                         : static_cast<double>(n_x);
    return N / (kappa_max - 1.0);
}

// Symmetric Jacobi preconditioner P = sqrt(diag(K)); returns the unit-
// diagonal correlation matrix K_tilde = P^{-1} K P^{-1} and P. Used for the
// condition-number diagnostic and the proof. The production solve uses the
// algebraically folded form below.
inline bool symmetricJacobiPrecondition(const EigenMatrix& K,
                                        EigenMatrix& K_tilde,
                                        Eigen::VectorXd& P)
{
    if (K.rows() != K.cols() || K.rows() == 0) return false;
    const Eigen::Index n = K.rows();
    P.resize(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        const double dd = K(i, i);
        if (!(dd > 0.0)) return false;
        P(i) = std::sqrt(dd);
    }
    const Eigen::VectorXd inv = P.cwiseInverse();
    K_tilde = inv.asDiagonal() * K * inv.asDiagonal();
    return true;
}

// Apply the principled nugget in place, folding the preconditioner back
// onto the original kernel:
//   K_tilde + eta I = P^{-1} (K + eta P^2) P^{-1},  P^2 = diag(K),
// so K(i,i) += eta * K(i,i) regularizes K such that its symmetric Jacobi
// preconditioning is exactly K_tilde + eta I. Cholesky is invariant under
// symmetric diagonal scaling (chol(D A D) = D chol(A), van der Sluis 1969),
// so the folded factor inherits the kappa_max-bounded backward stability,
// and the standard solve alpha = (K + eta diag(K))^{-1} y is already the
// un-preconditioned mean weight (the P factors cancel). Returns eta.
inline double applyPrincipledDiagonalNugget(EigenMatrix& K, Eigen::Index n_x,
                                            Eigen::Index d, double kappa_max,
                                            bool gradient_enhanced = true)
{
    if (K.rows() != K.cols() || K.rows() == 0) return 0.0;
    const double eta =
        computePrincipledNugget(n_x, d, kappa_max, gradient_enhanced);
    if (!(eta > 0.0)) return 0.0;
    for (Eigen::Index i = 0; i < K.rows(); ++i) {
        if (!std::isfinite(K(i, i)) || !(K(i, i) > 0.0)) return 0.0;
    }
    for (Eigen::Index i = 0; i < K.rows(); ++i)
        K(i, i) += eta * K(i, i);
    return eta;
}

}  // namespace gpr::detail
