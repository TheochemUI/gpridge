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
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "../../backend/Macros.h"
#include "ExactSum.h"
#include "TileParallel.h"

namespace gpr::linalg {

/// @brief Ulps of the signal variance that a compensated posterior variance
/// may sit below zero.
///
/// Higham's bound on compensated summation is about
/// 2*eps*sum|terms|. A prior and the squares that cancel it are at most
/// two copies of the signal variance, so a mathematical zero rounds no
/// lower than -4*eps*sigma2. The constant does not grow with the number
/// of training rows.
inline constexpr int kStablePosteriorVarianceRoundoffUlps = 4;
inline constexpr double kCompensatedVarianceAllowance =
    kStablePosteriorVarianceRoundoffUlps *
    std::numeric_limits<double>::epsilon();

/// @brief Raised when a stable posterior variance is not finite, is
/// materially negative, or its operands do not match.
class StableVarianceError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// @brief Accept one stable posterior variance.
///
/// A nonnegative finite value is unchanged. A negative value at or above
/// -relative_allowance * signal_variance is replaced by 0. Any more negative
/// value, and any NaN or infinity, is rejected. signal_variance is the
/// variance of the diagonal that entered the reduction: the kernel signal
/// k(x,x), plus observation noise when that noise was added to the same
/// diagonal. For the training-row latent identity the same role is the noise
/// variance that bounds the identity. signal_variance is read only for a
/// negative value.
///
/// The default relative allowance, kStablePosteriorVarianceRoundoffUlps
/// machine epsilons, covers the rounding of a compensated sum. A Schur
/// complement that follows a rounded Cholesky factorization and triangular
/// solve carries the conditioning of the factor as well; its allowance is
/// choleskySchurRelativeError.
/// @param variance Variance to check; a roundoff negative becomes 0.
/// @param signal_variance Variance of the diagonal that entered the sum.
/// @param relative_allowance Forward error of the reduction relative to
///        signal_variance. A negative value is accepted only when this is
///        finite and below 1: an error of the size of the signal certifies no
///        digit, so clamping to 0 would be a guess. Infinity, NaN and 1 or
///        more reject every negative value.
/// @return False when the value is rejected.
[[nodiscard]] inline bool acceptStablePosteriorVariance(
    double& variance, double signal_variance,
    double relative_allowance) noexcept
{
    if (!std::isfinite(variance)) return false;
    if (variance >= 0.0) return true;
    if (!(signal_variance > 0.0) || !std::isfinite(signal_variance) ||
        !std::isfinite(relative_allowance) || !(relative_allowance >= 0.0) ||
        !(relative_allowance < 1.0))
        return false;
    const double allowance = relative_allowance * signal_variance;
    if (variance >= -allowance) {
        variance = 0.0;
        return true;
    }
    return false;
}

/// @brief acceptStablePosteriorVariance with the compensated-sum allowance.
[[nodiscard]] inline bool acceptStablePosteriorVariance(
    double& variance, double signal_variance) noexcept
{
    return acceptStablePosteriorVariance(variance, signal_variance,
                                         kCompensatedVarianceAllowance);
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
                                           double signal_variance,
                                           double relative_allowance)
{
    if (acceptStablePosteriorVariance(variance, signal_variance,
                                      relative_allowance))
        return;
    std::ostringstream reason;
    reason.precision(std::numeric_limits<double>::max_digits10);
    reason << "posterior variance rejected (variance=" << variance
           << ", signal=" << signal_variance
           << ", relative allowance=" << relative_allowance << ')';
    throw StableVarianceError(reason.str());
}

inline void requireStablePosteriorVariance(double& variance,
                                           double signal_variance)
{
    requireStablePosteriorVariance(variance, signal_variance,
                                   kCompensatedVarianceAllowance);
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
 * @brief requireStablePosteriorVariance over a Schur diagonal whose
 *        allowance is the forward error of a solve.
 *
 * @p relative_error is called once, and only when an entry is negative,
 * because it may cost triangular solves or a collective. It must return the
 * same value on every rank that reaches this call. Each entry is then
 * accepted down to -relative_error * signal; NaN, infinity and anything more
 * negative raise StableVarianceError. This is the one check for diagonals
 * that come from a rounded Cholesky solve, whatever holds the factor.
 */
template <typename RelativeError>
void requireStableSchurDiagonal(Eigen::VectorXd& variance,
                                const Eigen::VectorXd& signal,
                                RelativeError&& relative_error)
{
    if (variance.size() != signal.size())
        throw StableVarianceError(
            "stable posterior variance and signal sizes disagree");
    double error = 0.0;
    if ((variance.array() < 0.0).any()) error = relative_error();
    for (Eigen::Index i = 0; i < variance.size(); ++i)
        requireStablePosteriorVariance(variance(i), signal(i), error);
}

/**
 * @brief Estimate of ||L^-1||_1 for a lower triangular L (Hager, with
 *        Higham's alternating-sign probe).
 *
 * @p solve applies L^-1 to a vector and @p solve_transpose applies L^-T. The
 * estimate is a lower bound on the norm, as in LAPACK's xTRCON, and in
 * practice within a small factor of it. It costs at most ten triangular
 * solves. Infinite when a solve is not finite, which is a singular factor.
 */
template <typename Solve, typename SolveTranspose>
[[nodiscard]] double estimateLowerInverseNorm1(Eigen::Index order,
                                               Solve&& solve,
                                               SolveTranspose&& solve_transpose)
{
    const double infinity = std::numeric_limits<double>::infinity();
    if (order <= 0) return 0.0;
    Eigen::VectorXd x = Eigen::VectorXd::Constant(order, 1.0 / order);
    double estimate = 0.0;
    for (int iteration = 0; iteration < 5; ++iteration) {
        const Eigen::VectorXd y = solve(x);
        if (!y.allFinite()) return infinity;
        estimate = std::max(estimate, y.lpNorm<1>());
        Eigen::VectorXd signs(order);
        for (Eigen::Index i = 0; i < order; ++i)
            signs(i) = y(i) >= 0.0 ? 1.0 : -1.0;
        const Eigen::VectorXd z = solve_transpose(signs);
        if (!z.allFinite()) return infinity;
        Eigen::Index largest = 0;
        const double bound = z.cwiseAbs().maxCoeff(&largest);
        if (bound <= z.dot(x)) break;
        x = Eigen::VectorXd::Zero(order);
        x(largest) = 1.0;
    }
    if (order > 1) {
        Eigen::VectorXd alternating(order);
        for (Eigen::Index i = 0; i < order; ++i)
            alternating(i) = (i % 2 == 0 ? 1.0 : -1.0) *
                             (1.0 + static_cast<double>(i) / (order - 1));
        const Eigen::VectorXd y = solve(alternating);
        if (!y.allFinite()) return infinity;
        estimate = std::max(estimate, 2.0 * y.lpNorm<1>() / (3.0 * order));
    }
    return estimate;
}

/**
 * @brief Relative forward error of a Schur complement computed from a rounded
 *        Cholesky factor and triangular solve.
 *
 * Let L be the computed factor of order m, K + dK = L L^T its backward
 * error, w = L^-1 b the exact solve and w^ the rounded one, and
 * nu = ||L||_F ||L^-1||_1, which bounds kappa_2(L) / sqrt(m) because
 * ||L||_2 <= ||L||_F and ||L^-1||_2 <= sqrt(m) ||L^-1||_1.
 * inverse_norm1 is an upper bound on ||L^-1||_1. A lower bound makes nu,
 * and this allowance, a lower bound on the forward error, so a pivot whose
 * negativity is real roundoff is rejected. With
 * u = eps / 2 and gamma_k = k u / (1 - k u):
 *
 *  - substitution solves (L + dL) w^ = b with abs(dL) <= gamma_m abs(L)
 *    (Higham, Accuracy and Stability, Thm 8.5), so
 *    ||w^ - w||_2 <= a ||w^||_2 with a = gamma_m m nu;
 *  - Cholesky has abs(dK) <= gamma_{m+1} abs(L) abs(L^T) (Thm 10.3),
 *    which moves b^T K^-1 b by at most b_f ||w||^2 with
 *    b_f = gamma_{m+1} m^2 nu^2.
 *
 * A valid Schur complement has ||w||^2 <= prior, so the computed one
 * prior - ||w^||^2 is off by at most
 * (a (2 + a) + b_f) / (1 - a - b_f)^2 of the prior, plus one rounding of
 * the result, eps. The value is infinite when a + b_f >= 1 or when the
 * bound itself is 1 or more: an error as large as the signal leaves no
 * certified digit. A particular column can still pass SchurQueryBound.
 */
[[nodiscard]] inline double choleskySchurRelativeError(
    Eigen::Index order, double factor_frobenius_norm,
    double inverse_norm1) noexcept
{
    const double infinity = std::numeric_limits<double>::infinity();
    const double eps = std::numeric_limits<double>::epsilon();
    if (order <= 0) return eps;
    const double u = 0.5 * eps;
    const double m = static_cast<double>(order);
    const double nu = factor_frobenius_norm * inverse_norm1;
    if (!std::isfinite(nu) || !(nu >= 0.0) || !((m + 1.0) * u < 1.0))
        return infinity;
    const double gamma_m = m * u / (1.0 - m * u);
    const double gamma_m1 = (m + 1.0) * u / (1.0 - (m + 1.0) * u);
    const double a = gamma_m * m * nu;
    const double b = gamma_m1 * m * m * nu * nu;
    const double total = a + b;
    if (!std::isfinite(total) || !(total < 1.0)) return infinity;
    const double rest = 1.0 - total;
    const double bound = (a * (2.0 + a) + b) / (rest * rest) + eps;
    return std::isfinite(bound) && bound < 1.0 ? bound : infinity;
}

/// @brief Upper bound on ||L^-1||_1 from a computed inverse's 1-norm.
///
/// Column sums of a computed inverse can round down, so the value passed to
/// choleskySchurRelativeError is lifted by the unit roundoff of an
/// order-length sum. This is not estimateLowerInverseNorm1: that function is
/// a lower bound and is not an error bound.
[[nodiscard]] inline double upperInverseNorm1FromComputed(
    double computed_norm, Eigen::Index order) noexcept
{
    const double infinity = std::numeric_limits<double>::infinity();
    if (order <= 0) return 0.0;
    if (!std::isfinite(computed_norm) || !(computed_norm >= 0.0))
        return infinity;
    const double eps = std::numeric_limits<double>::epsilon();
    const double unit = static_cast<double>(order) * eps;
    if (!(unit < 1.0)) return infinity;
    const double upper = computed_norm / (1.0 - unit);
    return std::isfinite(upper) ? upper : infinity;
}

/// @brief Upper bound on ||L^-1||_1 from a computed triangular solve.
///
/// `computed_norm` is ||Y||_1 for Y solving L Y = I, `residual_norm` is
/// ||I - L Y||_1, and `factor_abs_norm` is ||L||_1. The residual is enlarged
/// by the rounding of I - L Y (Higham), and the result is lifted by
/// upperInverseNorm1FromComputed. A column-sum lift alone is not a
/// certificate: it leaves out the triangular-solve error. A non-finite
/// argument or a residual bound of 1 or more is infinite.
[[nodiscard]] inline double upperInverseNorm1FromResidual(
    double computed_norm, double residual_norm, double factor_abs_norm,
    Eigen::Index order) noexcept
{
    const double infinity = std::numeric_limits<double>::infinity();
    if (order <= 0) return 0.0;
    if (!std::isfinite(computed_norm) || !(computed_norm >= 0.0) ||
        !std::isfinite(residual_norm) || !(residual_norm >= 0.0) ||
        !std::isfinite(factor_abs_norm) || !(factor_abs_norm >= 0.0))
        return infinity;
    const double eps = std::numeric_limits<double>::epsilon();
    const double unit = static_cast<double>(order) * eps;
    if (!(unit < 1.0)) return infinity;
    const double gamma = unit / (1.0 - unit);
    const double theta =
        residual_norm + gamma * (1.0 + factor_abs_norm * computed_norm);
    if (!std::isfinite(theta) || !(theta < 1.0)) return infinity;
    return upperInverseNorm1FromComputed(computed_norm / (1.0 - theta), order);
}

/// @brief Upper bound on ||L^-1||_1 for an explicit lower-triangular factor.
///
/// Y solves L Y = I. The bound is upperInverseNorm1FromResidual. A singular
/// or non-finite solve is infinite.
template <typename Derived>
[[nodiscard]] double upperInverseNorm1(const Eigen::MatrixBase<Derived>& factor)
{
    const double infinity = std::numeric_limits<double>::infinity();
    const Eigen::Index order = factor.rows();
    if (order <= 0) return 0.0;
    if (factor.cols() != order) return infinity;
    Eigen::MatrixXd lower = factor.derived().template cast<double>();
    lower.triangularView<Eigen::StrictlyUpper>().setZero();
    const Eigen::MatrixXd identity = Eigen::MatrixXd::Identity(order, order);
    const Eigen::MatrixXd inverse =
        lower.triangularView<Eigen::Lower>().solve(identity);
    if (!inverse.allFinite()) return infinity;
    const double norm = inverse.cwiseAbs().colwise().sum().maxCoeff();
    const Eigen::MatrixXd residual = identity - lower * inverse;
    const double residual_norm =
        residual.allFinite() ? residual.cwiseAbs().colwise().sum().maxCoeff()
                             : infinity;
    const double factor_norm = lower.cwiseAbs().colwise().sum().maxCoeff();
    return upperInverseNorm1FromResidual(norm, residual_norm, factor_norm,
                                         order);
}

/// @brief choleskySchurRelativeError of a dense lower Cholesky factor.
///
/// The inverse norm is upperInverseNorm1, an upper bound. The Hager estimate
/// is a lower bound and is not used here.
template <typename Derived>
[[nodiscard]] double denseCholeskySchurRelativeError(
    const Eigen::MatrixBase<Derived>& factor)
{
    if (factor.rows() != factor.cols() || factor.rows() == 0)
        return std::numeric_limits<double>::infinity();
    const Eigen::MatrixXd lower = factor.derived().template cast<double>();
    return choleskySchurRelativeError(lower.rows(), lower.norm(),
                                      upperInverseNorm1(lower));
}

/// Schur relative error of a variance-subset factor. An empty host matrix
/// means the factor resides on the distributed backend.
/// conditioning. `order` is the cached factor's dimension.
template <typename Backend, typename Derived>
[[nodiscard]] double subsetFactorSchurRelativeError(
    Backend& backend, const Eigen::MatrixBase<Derived>& factor, int order)
{
    if (factor.size() == 0)
        return backend.cached_factor_schur_relative_error(order);
    return denseCholeskySchurRelativeError(factor);
}

/// @brief Add every square on the product lattice before rounding a column.
template <typename Derived>
inline void addColumnSquares(ExactAccumulator<2>& sum,
                             const Eigen::MatrixBase<Derived>& column,
                             bool negative)
{
    for (Eigen::Index i = 0; i < column.rows(); ++i)
        sum.addSquare(column(i, 0), negative);
}

/// @brief Round each squared column norm once, including subnormal products.
template <typename Derived>
[[nodiscard]] Eigen::VectorXd columnSquaredNormsExact(
    const Eigen::MatrixBase<Derived>& matrix)
{
    Eigen::VectorXd norms(matrix.cols());
    parallelFor(static_cast<long>(matrix.cols()), [&](long j) {
        ExactAccumulator<2> sum;
        addColumnSquares(sum, matrix.col(j), false);
        norms(j) = sum.value();
    });
    return norms;
}

/**
 * @brief A bound for one negative Schur pivot, using one trial predictor.
 *
 * For K = L L^T + E, cross column b and w from L w = b, the posterior
 * variance is at most p - 2 z^T b + z^T K z for any z. Subtracting the
 * computed pivot p - w^T w leaves
 *
 *     ||L^T z - w||^2 + 2 z^T (L w - b) + z^T E z.
 *
 * Write u = abs(L)^T abs(z). The triangular and Cholesky backward error bounds
 * (Higham, Theorems 8.5 and 10.3) bound the last two terms above by
 * 2 gamma_m abs(w)^T u + gamma_{m+1} u^T u. Using z from the transpose solve
 * makes the first term small. The certificate measures that residual
 * explicitly, so even an inaccurate z gives a valid bound. No norm of
 * the inverse enters. A direction orthogonal to this query can be close
 * to singular without obscuring the sign of its pivot.
 */
class SchurQueryBound {
public:
    explicit SchurQueryBound(Eigen::Index m)
        : rows_(static_cast<std::size_t>(m) * 2)
    {
    }

    /// @brief Include one lower triangular entry and its predictor weight.
    void add(Eigen::Index col, double entry, double weight)
    {
        auto* pair = rows_.data() + 2 * col;
        pair[0].addProduct(entry, weight);
        pair[1].addProduct(std::abs(entry), std::abs(weight));
    }

    /// @brief Exact sums that distributed owners combine before rounding.
    [[nodiscard]] auto& sums()
    {
        return rows_;
    }

    /// @brief Test a finite negative pivot against the absolute error bound.
    [[nodiscard]] bool encloses(const Eigen::Ref<const Eigen::VectorXd>& w,
                                double pivot, double prior) const
    {
        const double inf = std::numeric_limits<double>::infinity();
        if (!(pivot < 0.0 && prior > 0.0) || !std::isfinite(pivot) ||
            !std::isfinite(prior) ||
            rows_.size() != 2 * static_cast<std::size_t>(w.size()))
            return false;
        // (m+1) eps bounds both gammas for (m+1) eps < 1.
        const double gamma = (static_cast<double>(w.size()) + 1.0) *
                             std::numeric_limits<double>::epsilon();
        if (!(gamma < 1.0)) return false;
        ExactTripleSum bound;
        for (Eigen::Index i = 0; i < w.size(); ++i) {
            const auto* pair = rows_.data() + 2 * i;
            auto residual = pair[0];
            residual.add(-w(i));
            const double r = std::nextafter(std::abs(residual.value()), inf);
            const double u = std::nextafter(pair[1].value(), inf);
            if (!std::isfinite(r) || !std::isfinite(u)) return false;
            bound.addProduct(r, r);
            bound.addTripleProduct(2.0 * gamma, std::abs(w(i)), u);
            bound.addTripleProduct(gamma, u, u);
        }
        const double upper = std::nextafter(bound.value(), inf);
        return upper < prior && -pivot <= upper;
    }

private:
    std::vector<ExactAccumulator<2>> rows_;
};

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
template <typename Derived, typename RelativeError,
          typename ColumnBound = std::nullptr_t>
[[nodiscard]] Eigen::VectorXd borderedCholeskyDiagonalWith(
    const Eigen::VectorXd& prior, const Eigen::MatrixBase<Derived>& whitened,
    RelativeError&& relative_error, ColumnBound column_bound = nullptr)
{
    if (prior.size() != whitened.cols())
        throw std::invalid_argument(
            "bordered Cholesky prior and cross covariance disagree");
    Eigen::VectorXd diagonal(prior.size());
    bool have_error = false;
    double error = 0.0;
    for (Eigen::Index column = 0; column < whitened.cols(); ++column) {
        ExactAccumulator<2> pivot;
        pivot.add(prior(column));
        addColumnSquares(pivot, whitened.col(column), true);
        diagonal(column) = pivot.value();
        // A column certificate can avoid forming the entire inverse.
        if constexpr (!std::is_null_pointer_v<ColumnBound>) {
            if (diagonal(column) < 0.0 &&
                column_bound(column, diagonal(column), prior(column))) {
                diagonal(column) = 0.0;
                continue;
            }
        }
        if (diagonal(column) < 0.0 && !have_error) {
            error = relative_error();
            have_error = true;
        }
        requireStablePosteriorVariance(diagonal(column), prior(column),
                                       have_error ? error : 0.0);
    }
    return diagonal;
}

/// @brief borderedCholeskyDiagonal for a whitened block L^-1 K_tq with no
///        factor in hand: the allowance is the rounding of the compensated
///        sum alone.
template <typename Derived>
[[nodiscard]] Eigen::VectorXd borderedCholeskyDiagonal(
    const Eigen::VectorXd& prior, const Eigen::MatrixBase<Derived>& whitened)
{
    return borderedCholeskyDiagonalWith(prior, whitened, [] {
        return static_cast<double>(kStablePosteriorVarianceRoundoffUlps) *
               std::numeric_limits<double>::epsilon();
    });
}

/// @brief borderedCholeskyDiagonal for W = L^-1 K_tq solved with the dense
///        lower factor @p factor. A negative pivot first uses a trial
///        predictor, then the normwise allowance if the query is unresolved.
///
/// An empty factor means the factor is not held on the host (it is resident
/// on a device), so its conditioning cannot be read; the allowance is then
/// that of the two-argument form.
template <typename Derived, typename FactorDerived>
[[nodiscard]] Eigen::VectorXd borderedCholeskyDiagonal(
    const Eigen::VectorXd& prior, const Eigen::MatrixBase<Derived>& whitened,
    const Eigen::MatrixBase<FactorDerived>& factor)
{
    if (factor.size() == 0) return borderedCholeskyDiagonal(prior, whitened);
    if (factor.rows() != factor.cols() || factor.rows() != whitened.rows())
        throw std::invalid_argument(
            "Schur factor and whitened row counts disagree");
    return borderedCholeskyDiagonalWith(
        prior, whitened,
        [&] { return denseCholeskySchurRelativeError(factor); },
        [&](Eigen::Index column, double pivot, double signal) {
            if (!(factor.diagonal().array() > 0.0).all()) return false;
            const Eigen::VectorXd w = whitened.col(column);
            const Eigen::VectorXd z =
                factor.transpose()
                    .template triangularView<Eigen::Upper>()
                    .solve(w);
            if (!z.allFinite()) return false;
            SchurQueryBound bound(w.size());
            for (Eigen::Index col = 0; col < w.size(); ++col)
                for (Eigen::Index row = col; row < w.size(); ++row)
                    bound.add(col, factor(row, col), z(row));
            return bound.encloses(w, pivot, signal);
        });
}

/// @brief Accumulate w^T K w without rounding any of the weighted entries.
template <typename Covariance, typename Weights>
[[nodiscard]] ExactTripleSum exactCovarianceAction(
    const Eigen::MatrixBase<Covariance>& matrix,
    const Eigen::MatrixBase<Weights>& weights)
{
    if (matrix.rows() != matrix.cols() || matrix.rows() != weights.size())
        throw std::invalid_argument("covariance and weights disagree");
    ExactTripleSum sum;
    for (Eigen::Index column = 0; column < matrix.cols(); ++column)
        for (Eigen::Index row = 0; row < matrix.rows(); ++row)
            sum.addTripleProduct(weights(row), matrix(row, column),
                                 weights(column));
    return sum;
}

/**
 * @brief Variance of a linear query action from its bordered Cholesky solve.
 *
 * The prior action @f$w^T K_{qq}w@f$ and the negative squared entries of
 * @f$L^{-1}K_{tq}w@f$ share one exact accumulator. This is the scalar
 * bordered-Cholesky pivot for a directional or integrated observation.
 */
template <typename PriorDerived, typename WeightDerived, typename SolvedDerived,
          typename RelativeError>
[[nodiscard]] double borderedCholeskyActionVarianceWith(
    const Eigen::MatrixBase<PriorDerived>& prior,
    const Eigen::MatrixBase<WeightDerived>& weights,
    const Eigen::MatrixBase<SolvedDerived>& whitened_action,
    RelativeError&& relative_error)
{
    const auto signal = exactCovarianceAction(prior, weights);
    ExactTripleSum pivot = signal;
    for (Eigen::Index row = 0; row < whitened_action.size(); ++row) {
        const double value = whitened_action(row);
        pivot.addProduct(-value, value);
    }
    double variance = pivot.value();
    requireStablePosteriorVariance(variance, signal.value(),
                                   variance < 0.0 ? relative_error() : 0.0);
    return variance;
}

/// @brief borderedCholeskyActionVariance with the compensated-sum allowance.
template <typename PriorDerived, typename WeightDerived, typename SolvedDerived>
[[nodiscard]] double borderedCholeskyActionVariance(
    const Eigen::MatrixBase<PriorDerived>& prior,
    const Eigen::MatrixBase<WeightDerived>& weights,
    const Eigen::MatrixBase<SolvedDerived>& whitened_action)
{
    return borderedCholeskyActionVarianceWith(
        prior, weights, whitened_action, [] {
            return static_cast<double>(kStablePosteriorVarianceRoundoffUlps) *
                   std::numeric_limits<double>::epsilon();
        });
}

/// @brief borderedCholeskyActionVariance for L^-1 K_tq w solved with the
///        dense lower factor @p factor, with the allowance of
///        choleskySchurRelativeError.
template <typename PriorDerived, typename WeightDerived, typename SolvedDerived,
          typename FactorDerived>
[[nodiscard]] double borderedCholeskyActionVariance(
    const Eigen::MatrixBase<PriorDerived>& prior,
    const Eigen::MatrixBase<WeightDerived>& weights,
    const Eigen::MatrixBase<SolvedDerived>& whitened_action,
    const Eigen::MatrixBase<FactorDerived>& factor)
{
    if (factor.size() == 0)
        return borderedCholeskyActionVariance(prior, weights, whitened_action);
    return borderedCholeskyActionVarianceWith(
        prior, weights, whitened_action,
        [&] { return denseCholeskySchurRelativeError(factor); });
}

}  // namespace gpr::linalg

#endif  // GPR_LINALG_EXACT_SCHUR_H_
