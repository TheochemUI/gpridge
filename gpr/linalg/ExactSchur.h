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
#include <cmath>
#include <limits>
#include <stdexcept>

#include "../../backend/Macros.h"
#include "ExactSum.h"

namespace gpr::linalg {

/// @brief Process-wide switch for stable posterior variance reductions.
/// Off by default; set through configureStablePosteriorVariance.
inline std::atomic_bool stable_posterior_variance{false};

/// @brief Turn stable posterior variance reductions on or off for the
/// process.
/// @param enabled True selects ExactSum reductions and the checks of
///        requireStablePosteriorVariance; false restores the default paths.
inline void configureStablePosteriorVariance(bool enabled) noexcept
{
    stable_posterior_variance.store(enabled, std::memory_order_relaxed);
}

/// @brief Whether stable posterior variance reductions are enabled.
[[nodiscard]] inline bool stablePosteriorVarianceEnabled() noexcept
{
    return stable_posterior_variance.load(std::memory_order_relaxed);
}

/// @brief Ulps of the signal variance that a compensated posterior variance
/// may sit below zero.
///
/// Higham's bound on compensated summation is about
/// 2*eps*sum|terms|. A prior and the squares that cancel it are at most
/// two copies of the signal variance, so a mathematical zero rounds no
/// lower than -4*eps*sigma2. The constant does not grow with the number
/// of training rows.
inline constexpr int kStablePosteriorVarianceRoundoffUlps = 4;

/// @brief Raised when a stable posterior variance is not finite, is
/// materially negative, or its operands do not match.
class StableVarianceError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// @brief Accept one stable posterior variance.
///
/// A nonnegative finite value is unchanged. A negative value at or above
/// -kStablePosteriorVarianceRoundoffUlps * eps * signal_variance is
/// replaced by 0. Any more negative value, and any NaN or infinity, is
/// rejected. signal_variance is the variance of the diagonal that entered
/// the reduction: the kernel signal k(x,x), plus observation noise when
/// that noise was added to the same diagonal. For the training-row latent
/// identity the same role is the noise variance that bounds the identity.
/// signal_variance is read only for a negative value.
/// @param variance Variance to check; a roundoff negative becomes 0.
/// @param signal_variance Variance of the diagonal that entered the sum.
/// @return False when the value is rejected.
[[nodiscard]] inline bool acceptStablePosteriorVariance(
    double& variance, double signal_variance) noexcept
{
    if (!std::isfinite(variance)) return false;
    if (variance >= 0.0) return true;
    if (!(signal_variance > 0.0) || !std::isfinite(signal_variance))
        return false;
    const double allowance =
        static_cast<double>(kStablePosteriorVarianceRoundoffUlps) *
        std::numeric_limits<double>::epsilon() * signal_variance;
    if (variance >= -allowance) {
        variance = 0.0;
        return true;
    }
    return false;
}

/// @brief Accept every entry of a stable posterior variance vector.
/// @return False when the sizes differ or any entry is rejected by the
///         scalar overload; entries before the rejected one may already be
///         clamped.
[[nodiscard]] inline bool acceptStablePosteriorVariance(
    Eigen::VectorXd& variance, const Eigen::VectorXd& signal) noexcept
{
    if (variance.size() != signal.size()) return false;
    for (Eigen::Index i = 0; i < variance.size(); ++i)
        if (!acceptStablePosteriorVariance(variance(i), signal(i)))
            return false;
    return true;
}

/// @brief Accept one stable posterior variance or throw.
/// @throws StableVarianceError when acceptStablePosteriorVariance rejects
///         the value.
inline void requireStablePosteriorVariance(double& variance,
                                           double signal_variance)
{
    if (!acceptStablePosteriorVariance(variance, signal_variance))
        throw StableVarianceError(
            "stable posterior variance is not finite and nonnegative");
}

/// @brief Accept every entry of a stable posterior variance vector or throw.
/// @throws StableVarianceError when the sizes differ or any entry is
///         rejected.
inline void requireStablePosteriorVariance(Eigen::VectorXd& variance,
                                           const Eigen::VectorXd& signal)
{
    if (variance.size() != signal.size())
        throw StableVarianceError(
            "stable posterior variance and signal variance disagree");
    for (Eigen::Index i = 0; i < variance.size(); ++i)
        requireStablePosteriorVariance(variance(i), signal(i));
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
        requireStablePosteriorVariance(diagonal(column), prior(column));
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
        const long double prior_variance =
            weights.template cast<long double>().dot(
                prior.template cast<long double>() *
                weights.template cast<long double>());
        const long double projected_variance =
            whitened_action.template cast<long double>().squaredNorm();
        return static_cast<double>(prior_variance - projected_variance);
    }
    ExactSum pivot;
    ExactSum signal;
    for (Eigen::Index column = 0; column < prior.cols(); ++column)
        for (Eigen::Index row = 0; row < prior.rows(); ++row) {
            pivot.addTripleProduct(weights(row), prior(row, column),
                                   weights(column));
            signal.addTripleProduct(weights(row), prior(row, column),
                                    weights(column));
        }
    for (Eigen::Index row = 0; row < whitened_action.size(); ++row) {
        const double value = whitened_action(row);
        pivot.addProduct(-value, value);
    }
    double variance = pivot.value();
    requireStablePosteriorVariance(variance, signal.value());
    return variance;
}

}  // namespace gpr::linalg

#endif  // GPR_LINALG_EXACT_SCHUR_H_
