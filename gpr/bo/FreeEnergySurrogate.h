// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file FreeEnergySurrogate.h
 * @brief Gaussian process surrogate of a free energy F(s) on collective
 *        variables, with optional observed gradients.
 *
 * The observations are free energies F at points s of a d-dimensional
 * collective-variable space, each with its own noise variance, and
 * optionally the gradient of F at some of those points. The prior is a
 * squared-exponential covariance of the scaled distance (one length scale,
 * or one per coordinate) around a constant mean equal to the arithmetic mean
 * of the F observations. Every covariance between values, gradients and
 * Hessians of F is a derivative of the radial profile of
 * gpr/derivatives/RadialMeanDerivatives.h, taken with the nested forward
 * automatic differentiation of gpr/derivatives/NestedAutoDiff.h; the mean
 * gradient and Hessian are that header's radial-mean expansion.
 *
 * The surrogate never sees a bias potential: callers convert biased sampling
 * into F and its uncertainty before training.
 */

#ifndef GPR_BO_FREE_ENERGY_SURROGATE_H_
#define GPR_BO_FREE_ENERGY_SURROGATE_H_

#include <Eigen/Dense>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpr::bo {

/// The training covariance did not factor at the fitted hyperparameters.
class FreeEnergyCholeskyError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// Hyperparameter inference produced no usable posterior.
class FreeEnergyInferenceError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// The posterior does not support the requested rate: the saddle of the
/// posterior mean is not above the reactant, or too few draws had a
/// positive-definite reactant Hessian, an index-one saddle and a positive
/// barrier.
class FreeEnergyRateUnsupportedError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// The saddle search found no stationary point of the posterior mean with
/// exactly one negative Hessian eigenvalue on the path between reactant and
/// product.
class FreeEnergySaddleNotFoundError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct FreeEnergySurrogateConfig {
    /// One length scale per coordinate when true, else one shared scale.
    bool ard = false;
    /// Added to every value noise variance, in the units of F squared.
    double noise_variance = 1e-4;
    /// Added to the value diagonal with the noise.
    double jitter_variance = 1e-4;
    /// Added to component k of every observed gradient, in the units of F
    /// squared per unit of coordinate k squared; one entry per coordinate.
    /// Empty selects (noise_variance + jitter_variance) / spread_k^2, with
    /// spread_k the standard deviation of the training points along k, so
    /// the default follows the unit of each coordinate.
    Eigen::VectorXd gradient_noise_variance;
    /// Signal variance; zero fits it with the length scales.
    double signal_variance = 0.0;
    /// SCG iterations; zero keeps the initial hyperparameters.
    int max_iter = 400;
    double tol_func = 1e-3;
    double tol_sol = 1e-3;
    /// Optimizer report level in [0, 255].
    int report_level = 0;
};

/// Training data. points is n x d. gradients and gradient_noise are n x d
/// and gradient_present has n entries, or all three are empty. A row whose
/// gradient_present entry is false contributes its value only; its gradient
/// entries are not read.
struct FreeEnergyObservations {
    Eigen::MatrixXd points;
    Eigen::VectorXd values;
    Eigen::VectorXd value_noise;
    Eigen::MatrixXd gradients;
    Eigen::MatrixXd gradient_noise;
    std::vector<bool> gradient_present;
};

/// Last hyperparameter fit.
struct FreeEnergyFitReport {
    /// The function the fit minimised, at the fitted hyperparameters:
    /// FreeEnergySurrogate::mapObjective when max_iter > 0, and the negative
    /// log marginal likelihood when max_iter is 0 and nothing is fitted.
    double objective = 0.0;
    /// Negative log marginal likelihood at the fitted hyperparameters.
    double negative_log_marginal_likelihood = 0.0;
    int iterations = 0;
    std::string stop_reason;
};

/// Joint Gaussian posterior of F and of the upper triangle of its Hessian at
/// each path point. Point p holds F at index p * stride and the Hessian
/// entries (i, j), i <= j in row order, at the next d(d+1)/2 indices.
struct FreeEnergyPathPosterior {
    int dimension = 0;
    Eigen::VectorXd mean;
    Eigen::MatrixXd covariance;
};

struct KramersRateConfig {
    int posterior_samples = 2048;
    std::uint64_t seed = 0;
    double beta = 0.0;
    /// Diagonal of the diffusion tensor, one positive entry per coordinate,
    /// each in the squared unit of its coordinate per time.
    Eigen::VectorXd diffusion;
    double credible_mass = 0.95;
    /// The saddle search converges when abs(l .* grad F) <= saddle_tolerance *
    /// sqrt(signal variance), with grad F the gradient of the posterior mean
    /// and l the length scales: a gradient in length-scale units relative to
    /// the prior standard deviation, which no unit of a coordinate changes.
    double saddle_tolerance = 1e-6;
};

/// Summaries over the accepted posterior draws. Intervals are equal-tailed,
/// from the type-7 (linear interpolation) quantiles of the draws.
struct KramersRateSummary {
    /// Index-one stationary point of the posterior mean used as the saddle,
    /// and its gradient norm in the units of KramersRateConfig::
    /// saddle_tolerance.
    Eigen::VectorXd saddle;
    double saddle_gradient_norm = 0.0;
    double barrier_mean = 0.0;
    double barrier_std = 0.0;
    double barrier_lower = 0.0;
    double barrier_upper = 0.0;
    double prefactor_mean = 0.0;
    double prefactor_std = 0.0;
    double rate_mean = 0.0;
    double rate_std = 0.0;
    double rate_lower = 0.0;
    double rate_upper = 0.0;
    int samples_requested = 0;
    int samples_accepted = 0;
};

/// noise[i] = reference * max(w) / max(w[i], min_relative * max(w)).
/// Scale-invariant in the weights. Every weight is positive and finite,
/// reference is positive and finite, and min_relative lies in (0, 1].
/// Throws std::domain_error when a noise variance overflows.
Eigen::VectorXd freeEnergyNoiseFromWeights(const Eigen::VectorXd& weights,
                                           double reference_variance,
                                           double min_relative_weight);

class FreeEnergySurrogate {
public:
    FreeEnergySurrogate(int dimension, const FreeEnergySurrogateConfig& config);

    [[nodiscard]] int dimension() const noexcept
    {
        return dimension_;
    }
    [[nodiscard]] int observationCount() const noexcept
    {
        return static_cast<int>(points_.rows());
    }
    [[nodiscard]] bool trained() const noexcept
    {
        return trained_;
    }
    [[nodiscard]] const FreeEnergySurrogateConfig& config() const noexcept
    {
        return config_;
    }

    /// Replace the training data and refit. On an exception the previous
    /// posterior is kept.
    void train(const FreeEnergyObservations& observations);

    /// Negative log marginal likelihood of observations at log
    /// hyperparameters [log signal variance, log length scale...] (one
    /// length scale unless ard), with its gradient when requested. Infinite
    /// where the covariance does not factor.
    [[nodiscard]] double marginalObjective(
        const FreeEnergyObservations& observations,
        const Eigen::VectorXd& log_hyperparameters,
        Eigen::VectorXd* gradient) const;

    /// The objective train() hands to SCG: marginalObjective plus the MAP
    /// penalty of funcmin::applyMapPenalty, weighted by the barrier
    /// strength min(1e-4 + 1e-3 n, 0.5) for n training rows. The penalty
    /// holds a half-Cauchy prior on the signal standard deviation, a
    /// half-Student-t (4 degrees of freedom) prior on each length scale over
    /// the standard deviation of the points along its coordinates, and,
    /// when the signal variance is fitted, a log barrier below a ceiling set
    /// by the data. The gradient covers the fitted parameters only (zero for
    /// a fixed signal variance). Infinite outside the barrier or where the
    /// covariance does not factor.
    [[nodiscard]] double mapObjective(
        const FreeEnergyObservations& observations,
        const Eigen::VectorXd& log_hyperparameters,
        Eigen::VectorXd* gradient) const;

    /// Posterior mean of F at each query row; optionally its gradient
    /// (n x d) and the latent posterior variance of F.
    void predict(const Eigen::MatrixXd& queries, Eigen::VectorXd& value,
                 Eigen::MatrixXd* gradient, Eigen::VectorXd* variance) const;

    /// Posterior mean Hessian of F at one point.
    [[nodiscard]] Eigen::MatrixXd meanHessian(
        const Eigen::VectorXd& point) const;

    [[nodiscard]] FreeEnergyPathPosterior pathPosterior(
        const Eigen::MatrixXd& path) const;

    /// Overdamped Kramers-Langer rate from reactant to product along path,
    /// sampled from the joint posterior of F and its Hessians at the reactant
    /// path point and at the saddle of the posterior mean.
    ///
    /// The saddle search starts at the interior path point with the highest
    /// posterior mean and takes Newton steps on the mean, uphill along the
    /// lowest Hessian mode and downhill along the others, each at most half
    /// a length scale, for at most 100 steps. It succeeds at a point whose
    /// gradient meets config.saddle_tolerance, whose mean Hessian has
    /// exactly one negative eigenvalue, and whose nearest point on the path
    /// between reactant and product lies within one length scale and is not
    /// an end of that stretch; otherwise it throws
    /// FreeEnergySaddleNotFoundError. A saddle whose mean F is not above
    /// the reactant throws FreeEnergyRateUnsupportedError.
    ///
    /// Each draw's rate is abs(kappa) / (2 pi) sqrt(det H_reactant /
    /// abs(det H_saddle)) exp(-beta barrier), with kappa the negative
    /// eigenvalue of beta D H_saddle and D = diag(config.diffusion).
    [[nodiscard]] KramersRateSummary pathRate(
        const Eigen::MatrixXd& path, int reactant, int product,
        const KramersRateConfig& config) const;

    [[nodiscard]] const Eigen::VectorXd& lengthscales() const noexcept
    {
        return lengthscales_;
    }
    [[nodiscard]] double signalVariance() const noexcept
    {
        return signal_variance_;
    }
    [[nodiscard]] double priorMean() const noexcept
    {
        return prior_mean_;
    }
    /// Variance added to each gradient component in the last train, one
    /// entry per coordinate; empty when that train observed no gradient.
    [[nodiscard]] const Eigen::VectorXd& gradientNoiseVariance() const noexcept
    {
        return gradient_noise_variance_;
    }
    [[nodiscard]] const FreeEnergyFitReport& fitReport() const noexcept
    {
        return fit_report_;
    }

    /// Prior covariance between a derivative of F at x and one at y. Each
    /// axis list holds zero, one or two coordinate indices: the value, a
    /// gradient component or a Hessian entry.
    [[nodiscard]] static double priorCovariance(
        const std::vector<int>& left_axes, const Eigen::VectorXd& x,
        const std::vector<int>& right_axes, const Eigen::VectorXd& y,
        const Eigen::VectorXd& lengthscales, double signal_variance);

private:
    /// Index-one stationary point of the posterior mean on the stretch of
    /// path between reactant and product; see pathRate.
    [[nodiscard]] Eigen::VectorXd locateSaddle(const Eigen::MatrixXd& path,
                                               int reactant, int product,
                                               double tolerance,
                                               double& gradient_norm) const;

    int dimension_;
    FreeEnergySurrogateConfig config_;
    Eigen::MatrixXd points_;
    std::vector<int> gradient_rows_;
    Eigen::VectorXd lengthscales_;
    double signal_variance_ = 0.0;
    double prior_mean_ = 0.0;
    Eigen::VectorXd gradient_noise_variance_;
    Eigen::MatrixXd factor_;
    Eigen::VectorXd alpha_;
    FreeEnergyFitReport fit_report_;
    bool trained_ = false;
};

}  // namespace gpr::bo

#endif  // GPR_BO_FREE_ENERGY_SURROGATE_H_
