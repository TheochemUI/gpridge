// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file ScalarHyperparameterFit.h
 * @brief Log marginal likelihood of the scalar GP and its maximization.
 *
 * The hyperparameters are one length scale per axis, the signal variance
 * and, when the rows carry no variance of their own, one noise variance.
 * The objective and its gradient follow Rasmussen and Williams (2006),
 * section 5.4.1, equations (5.8) and (5.9). With a mean basis the
 * coefficients are integrated out under a vague prior, section 2.7,
 * equation (2.45).
 */

#ifndef GPR_BO_SCALAR_HYPERPARAMETER_FIT_H_
#define GPR_BO_SCALAR_HYPERPARAMETER_FIT_H_

#include <Eigen/Dense>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "gpr/bo/StationaryKernel.h"
#include "gpr/linalg/Backend.h"

namespace gpr {
namespace bo {

/// @brief Hyperparameters of a stationary scalar GP.
struct ScalarHyperparameters {
    /// One length scale per axis.
    Eigen::VectorXd length_scales;
    double signal_variance = 1.0;
    /// Noise variance shared by every row. Not used when the rows carry
    /// their own variances.
    double noise_variance = 0.0;
};

/// @brief Observations the marginal likelihood is evaluated on.
struct ScalarLikelihoodData {
    /// Row i is the parameter vector of observation i.
    Eigen::MatrixXd x;
    Eigen::VectorXd y;
    /// One noise variance per row. Empty: every row shares the
    /// noise_variance hyperparameter, which is then fitted.
    Eigen::VectorXd noise_variances;
    /// Row i is phi(x_i)^T of the mean basis. Zero columns: zero mean.
    Eigen::MatrixXd basis;
    RadialKind radial = RadialKind::SquaredExponential;
    /// One flag per axis: true for an axis of unordered labels, compared
    /// as in ScaledEuclideanDistance. Empty: every axis is ordered.
    std::vector<bool> categorical;
};

/// @brief Number of fitted parameters: the length scales, the signal
/// variance and, without per-row variances, the noise variance.
inline Eigen::Index scalarParameterCount(const ScalarLikelihoodData& data)
{
    return data.x.cols() + 1 + (data.noise_variances.size() == 0 ? 1 : 0);
}

namespace detail {

inline void requireLikelihoodInputs(const ScalarLikelihoodData& data,
                                    const ScalarHyperparameters& hyper)
{
    const Eigen::Index n = data.x.rows();
    if (n == 0 || data.x.cols() == 0 || data.y.size() != n) {
        throw std::invalid_argument("likelihood observations are invalid");
    }
    if (!data.x.allFinite() || !data.y.allFinite()) {
        throw std::invalid_argument("likelihood observations are invalid");
    }
    if (data.noise_variances.size() != 0 && data.noise_variances.size() != n) {
        throw std::invalid_argument(
            "observation noise count differs from observations");
    }
    if (data.noise_variances.size() != 0 &&
        (!data.noise_variances.allFinite() ||
         (data.noise_variances.array() < 0.0).any())) {
        throw std::invalid_argument(
            "observation noise variances must be non-negative");
    }
    if (data.basis.cols() != 0 && data.basis.rows() != n) {
        throw std::invalid_argument("mean basis rows differ from observations");
    }
    if (data.basis.cols() != 0 && !data.basis.allFinite()) {
        throw std::invalid_argument("mean basis entries must be finite");
    }
    if (hyper.length_scales.size() != data.x.cols()) {
        throw std::invalid_argument("length scales do not match the vector");
    }
    if (!data.categorical.empty() &&
        static_cast<Eigen::Index>(data.categorical.size()) != data.x.cols()) {
        throw std::invalid_argument(
            "categorical flags do not match the length scales");
    }
    for (Eigen::Index dim = 0; dim < hyper.length_scales.size(); ++dim) {
        if (!(hyper.length_scales[dim] > 0.0) ||
            !std::isfinite(hyper.length_scales[dim])) {
            throw std::invalid_argument("length scale must be positive");
        }
    }
    if (!(hyper.signal_variance > 0.0) ||
        !std::isfinite(hyper.signal_variance)) {
        throw std::invalid_argument("signal variance must be positive");
    }
    if (data.noise_variances.size() == 0 &&
        (!(hyper.noise_variance >= 0.0) ||
         !std::isfinite(hyper.noise_variance))) {
        throw std::invalid_argument("noise variance must be non-negative");
    }
}

}  // namespace detail

/**
 * @brief Log marginal likelihood log p(y | X, theta) and its gradient.
 *
 * With K = k(X, X) + diag(noise), the value is
 * -1/2 y^T K^-1 y - 1/2 log|K| - n/2 log(2 pi). With a basis H of p
 * columns it is -1/2 y^T P y - 1/2 log|K| - 1/2 log|H^T K^-1 H|
 * - (n - p)/2 log(2 pi), P = K^-1 - K^-1 H (H^T K^-1 H)^-1 H^T K^-1.
 *
 * @param data Training inputs, targets, kernel choice, and optional
 * basis/noise.
 * @param hyper Candidate length scales, signal variance, and noise variance.
 * @param gradient Optional. Receives scalarParameterCount() derivatives
 *        with respect to the logarithms of the length scales, of the
 *        signal variance and, without per-row variances, of the noise
 *        variance, in that order: 1/2 tr((a a^T - P) dK/dtheta), a = P y.
 * @return The value, or minus infinity when K or H^T K^-1 H is not
 *         positive definite. The gradient is then not written.
 */
inline double scalarLogMarginalLikelihood(const ScalarLikelihoodData& data,
                                          const ScalarHyperparameters& hyper,
                                          Eigen::VectorXd* gradient = nullptr)
{
    detail::requireLikelihoodInputs(data, hyper);
    const Eigen::Index n = data.x.rows();
    const Eigen::Index dimension = data.x.cols();
    const Eigen::Index basis_count = data.basis.cols();
    const bool shared_noise = data.noise_variances.size() == 0;
    const double failed = -std::numeric_limits<double>::infinity();
    const RadialShape radial(data.radial, hyper.signal_variance);

    // Separation of rows i and j on one axis, in length-scale units.
    auto scaledDelta = [&](Eigen::Index i, Eigen::Index j, Eigen::Index dim) {
        const double delta =
            !data.categorical.empty() &&
                    data.categorical[static_cast<std::size_t>(dim)]
                ? (data.x(i, dim) != data.x(j, dim) ? 1.0 : 0.0)
                : data.x(i, dim) - data.x(j, dim);
        return delta / hyper.length_scales[dim];
    };
    auto squaredDistance = [&](Eigen::Index i, Eigen::Index j) {
        double squared = 0.0;
        for (Eigen::Index dim = 0; dim < dimension; ++dim) {
            const double scaled = scaledDelta(i, j, dim);
            squared += scaled * scaled;
        }
        return squared;
    };

    EigenMatrix signal(n, n);
    for (Eigen::Index j = 0; j < n; ++j) {
        for (Eigen::Index i = j; i < n; ++i) {
            const double value = radial(squaredDistance(i, j));
            signal(i, j) = value;
            signal(j, i) = value;
        }
    }
    EigenMatrix covariance = signal;
    for (Eigen::Index i = 0; i < n; ++i) {
        covariance(i, i) +=
            shared_noise ? hyper.noise_variance : data.noise_variances[i];
    }
    EigenMatrix factor;
    if (!covariance.allFinite() || !gpr::linalg::cholesky(covariance, factor)) {
        return failed;
    }
    const EigenMatrix identity = EigenMatrix::Identity(n, n);
    // P starts as K^-1 and loses the span of the basis below.
    EigenMatrix projector = gpr::linalg::back_solve_mat(
        factor, gpr::linalg::forward_solve_mat(factor, identity));
    projector = 0.5 * (projector + projector.transpose()).eval();
    double basis_log_determinant = 0.0;
    if (basis_count > 0) {
        const Eigen::MatrixXd precision_basis = projector * data.basis;
        Eigen::MatrixXd information = data.basis.transpose() * precision_basis;
        information = 0.5 * (information + information.transpose()).eval();
        const Eigen::LLT<Eigen::MatrixXd> information_factor(information);
        if (information_factor.info() != Eigen::Success) return failed;
        const Eigen::MatrixXd lower = information_factor.matrixL();
        basis_log_determinant = 2.0 * lower.diagonal().array().log().sum();
        projector -= precision_basis *
                     information_factor.solve(precision_basis.transpose());
    }
    const Eigen::VectorXd alpha = projector * data.y;
    const double two_pi = 2.0 * std::acos(-1.0);
    const double value =
        -0.5 * data.y.dot(alpha) - gpr::linalg::log_det_cholesky(factor) -
        0.5 * basis_log_determinant -
        0.5 * static_cast<double>(n - basis_count) * std::log(two_pi);
    if (!std::isfinite(value)) return failed;
    if (gradient == nullptr) return value;

    // weight = a a^T - P, so each derivative is 1/2 sum_ij weight_ij dK_ij.
    const EigenMatrix weight = alpha * alpha.transpose() - projector;
    gradient->setZero(scalarParameterCount(data));
    for (Eigen::Index j = 0; j < n; ++j) {
        for (Eigen::Index i = j + 1; i < n; ++i) {
            const double slope = radial.derivative(squaredDistance(i, j));
            for (Eigen::Index dim = 0; dim < dimension; ++dim) {
                const double scaled = scaledDelta(i, j, dim);
                // d r^2 / d log(l_dim) = -2 (delta_dim / l_dim)^2, and the
                // pair (i, j) appears twice in the symmetric sum.
                (*gradient)[dim] +=
                    weight(i, j) * slope * (-2.0 * scaled * scaled);
            }
        }
    }
    (*gradient)[dimension] = 0.5 * weight.cwiseProduct(signal).sum();
    if (shared_noise) {
        (*gradient)[dimension + 1] =
            0.5 * hyper.noise_variance * weight.diagonal().sum();
    }
    return value;
}

/// @brief Box of the fit in natural units. An empty vector or a
/// non-positive scalar selects the default of defaultScalarFitBounds().
struct ScalarFitBounds {
    Eigen::VectorXd length_scale_lower;
    Eigen::VectorXd length_scale_upper;
    double signal_variance_lower = 0.0;
    double signal_variance_upper = 0.0;
    double noise_variance_lower = 0.0;
    double noise_variance_upper = 0.0;
};

/// @brief Settings of fitScalarHyperparameters().
struct ScalarFitConfig {
    /// Starting points: the caller's hyperparameters, then starts - 1
    /// draws that are uniform in the logarithm inside the box.
    int starts = 8;
    int max_iterations = 200;
    /// Gradient-norm tolerance of the L-BFGS runs.
    double tolerance = 1e-6;
    std::uint64_t seed = 0x5ca1ab1eULL;
    ScalarFitBounds bounds;
};

/// @brief Result of fitScalarHyperparameters().
struct ScalarFitResult {
    ScalarHyperparameters hyperparameters;
    double log_marginal_likelihood = -std::numeric_limits<double>::infinity();
    int starts = 0;
    /// Starts whose L-BFGS run met its tolerance.
    int converged_starts = 0;
    /// Likelihood evaluations summed over the starts.
    int evaluations = 0;
};

/**
 * @brief Default box of the fit, from the spread of the observations.
 *
 * Length scale of an ordered axis: 0.02 to 20 times the range of that
 * column of x. A categorical axis uses range one, the mismatch distance,
 * not the span of its labels. Signal variance: 1e-4 to 1e3 times the
 * sample variance of y. Noise variance: 1e-8 to 10 times the sample
 * variance of y. A column or a y without spread uses one as its scale.
 */
ScalarFitBounds defaultScalarFitBounds(const ScalarLikelihoodData& data);

/**
 * @brief Maximize the log marginal likelihood over the hyperparameters.
 *
 * Every start runs the rgmin L-BFGS solver on the logarithms of the
 * hyperparameters with the analytic gradient, inside the box. The start
 * with the largest likelihood is returned. A noise variance supplied per
 * row is kept and only the length scales and the signal variance move.
 *
 * @param data Training inputs, targets, kernel choice, and optional
 * basis/noise.
 * @param initial First start, clipped into the box. A single length
 *        scale applies to every axis.
 * @param config Multi-start optimizer settings and optional parameter bounds.
 * @throws std::invalid_argument for inconsistent sizes or an empty box.
 * @throws std::runtime_error when no start has a finite likelihood.
 */
ScalarFitResult fitScalarHyperparameters(const ScalarLikelihoodData& data,
                                         const ScalarHyperparameters& initial,
                                         const ScalarFitConfig& config = {});

}  // namespace bo
}  // namespace gpr

#endif  // GPR_BO_SCALAR_HYPERPARAMETER_FIT_H_
