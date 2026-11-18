// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file ExactSchur.h
 * @brief Correctly rounded Schur-complement diagonals from Cholesky solves.
 */

#ifndef GPR_LINALG_EXACT_SCHUR_H_
#define GPR_LINALG_EXACT_SCHUR_H_

#include <Eigen/Core>
#include <atomic>
#include <stdexcept>

#include "../../backend/Macros.h"
#include "ExactSum.h"

namespace gpr::linalg {

inline std::atomic_bool stable_posterior_variance{false};

inline void configureStablePosteriorVariance(bool enabled) noexcept
{
    stable_posterior_variance.store(enabled, std::memory_order_relaxed);
}

[[nodiscard]] inline bool stablePosteriorVarianceEnabled() noexcept
{
    return stable_posterior_variance.load(std::memory_order_relaxed);
}

/**
 * @brief Squared final pivots of bordered Cholesky factorizations.
 *
 * If @p whitened is @f$W=L^{-1}K_{tq}@f$, entry @f$j@f$ is
 *
 * @f[
 *   \ell_j^2 = K_{qq,jj} - \sum_i W_{ij}^2,
 * @f]
 *
 * the square of the last diagonal in the Cholesky factor of
 * @f$\begin{bmatrix}LL^T&K_{tq}\\K_{tq}^T&K_{qq,jj}\end{bmatrix}@f$.
 * ExactSum accumulates the prior and every negative square without rounding;
 * only the final result is rounded to binary64. Consequently the reduction
 * error is at most one rounding of the local posterior variance, rather than
 * @f$\gamma_n K_{qq,jj}@f$ from a length-@f$n@f$ dot product followed by a
 * cancellation.
 */
template <typename Derived>
[[nodiscard]] Eigen::VectorXd borderedCholeskyDiagonal(
    const Eigen::VectorXd& prior, const Eigen::MatrixBase<Derived>& whitened)
{
    if (prior.size() != whitened.cols())
        throw std::invalid_argument(
            "bordered Cholesky prior and cross covariance disagree");
    if (!stablePosteriorVarianceEnabled())
        return prior - whitened.colwise().squaredNorm().transpose();
    Eigen::VectorXd diagonal(prior.size());
    for (Eigen::Index column = 0; column < whitened.cols(); ++column) {
        ExactSum pivot;
        pivot.add(prior(column));
        for (Eigen::Index row = 0; row < whitened.rows(); ++row) {
            const double value = whitened(row, column);
            pivot.addProduct(-value, value);
        }
        diagonal(column) = pivot.value();
    }
    return diagonal;
}

/**
 * @brief Variance of a linear query action from its bordered Cholesky solve.
 *
 * The prior action @f$w^T K_{qq}w@f$ and the negative squared entries of
 * @f$L^{-1}K_{tq}w@f$ share one exact accumulator. This is the scalar
 * bordered-Cholesky pivot for a directional or integrated observation.
 */
template <typename PriorDerived, typename WeightDerived, typename SolvedDerived>
[[nodiscard]] double borderedCholeskyActionVariance(
    const Eigen::MatrixBase<PriorDerived>& prior,
    const Eigen::MatrixBase<WeightDerived>& weights,
    const Eigen::MatrixBase<SolvedDerived>& whitened_action)
{
    if (prior.rows() != prior.cols() || prior.rows() != weights.size())
        throw std::invalid_argument(
            "bordered Cholesky action prior and weights disagree");
    if (!stablePosteriorVarianceEnabled()) {
        const long double prior_variance = weights.template cast<long double>()
                                               .dot(prior.template cast<long double>() *
                                                    weights.template cast<long double>());
        const long double projected_variance =
            whitened_action.template cast<long double>().squaredNorm();
        return static_cast<double>(prior_variance - projected_variance);
    }
    ExactSum pivot;
    for (Eigen::Index column = 0; column < prior.cols(); ++column)
        for (Eigen::Index row = 0; row < prior.rows(); ++row)
            pivot.addTripleProduct(weights(row), prior(row, column),
                                   weights(column));
    for (Eigen::Index row = 0; row < whitened_action.size(); ++row) {
        const double value = whitened_action(row);
        pivot.addProduct(-value, value);
    }
    return pivot.value();
}

}  // namespace gpr::linalg

#endif  // GPR_LINALG_EXACT_SCHUR_H_
