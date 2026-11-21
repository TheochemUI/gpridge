// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "PriorAlgebra.h"

#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#ifdef USE_RGMIN
#include <rgmin/optimize.hpp>

#include "../ml/RgminAbi.h"
#endif

#include "../AtomicDimer.h"
#include "../covariance_functions/KernelOperator.h"
#include "../covariance_functions/RadialProfile.h"
#include "../linalg/Backend.h"

namespace gpr {
namespace {

ExpertPrediction mergeExpertsWeighted(
    const std::vector<GaussianExpert>& experts, const std::vector<double>& beta,
    bool include_prior_correction, GaussianExpert prior)
{
    if (experts.empty() || beta.size() != experts.size()) {
        throw std::invalid_argument("expert merge needs one weight per expert");
    }
    double precision = 0.0;
    double weighted_mean = 0.0;
    double beta_sum = 0.0;
    for (std::size_t i = 0; i < experts.size(); ++i) {
        if (!(experts[i].variance > 0.0) || !std::isfinite(experts[i].mean) ||
            !std::isfinite(experts[i].variance) || !std::isfinite(beta[i]) ||
            beta[i] < 0.0) {
            throw std::invalid_argument("expert prediction is not usable");
        }
        const double w = beta[i] / experts[i].variance;
        precision += w;
        weighted_mean += w * experts[i].mean;
        beta_sum += beta[i];
    }
    if (include_prior_correction) {
        if (!(prior.variance > 0.0) || !std::isfinite(prior.mean) ||
            !std::isfinite(prior.variance)) {
            throw std::invalid_argument("committee prior is not usable");
        }
        const double prior_coeff = (1.0 - beta_sum) / prior.variance;
        precision += prior_coeff;
        weighted_mean += prior_coeff * prior.mean;
        // Guard roundoff near cancellation when experts match the prior.
        const double min_floor =
            std::numeric_limits<double>::epsilon() / prior.variance;
        if (precision <= min_floor) {
            precision = 1.0 / prior.variance;
            weighted_mean = prior.mean / prior.variance;
        }
    }
    if (!(precision > 0.0) || !std::isfinite(precision) ||
        !std::isfinite(weighted_mean)) {
        throw std::invalid_argument("expert merge precision is not positive");
    }
    return ExpertPrediction{weighted_mean / precision, 1.0 / precision};
}

Eigen::VectorXd stackEnergyGradient(const Eigen::VectorXd& energy,
                                    const Eigen::MatrixXd& gradient,
                                    bool include_gradients)
{
    const Eigen::Index n = energy.size();
    if (!include_gradients) return energy;
    const Eigen::Index dim = gradient.cols();
    Eigen::VectorXd out(n * (1 + dim));
    out.head(n) = energy;
    for (Eigen::Index d = 0; d < dim; ++d) {
        out.segment(n + d * n, n) = gradient.col(d);
    }
    return out;
}

Eigen::VectorXd evaluateSurfaceStacked(const priors::SurfacePriorMean& surface,
                                       const Eigen::MatrixXd& positions,
                                       bool include_gradients)
{
    const Eigen::Index n = positions.rows();
    const Eigen::Index dim = positions.cols();
    Eigen::VectorXd e(n);
    Eigen::MatrixXd g(n, include_gradients ? dim : 0);
    for (Eigen::Index i = 0; i < n; ++i) {
        double ei = 0.0;
        Eigen::VectorXd gi;
        surface.evaluate(positions.row(i).transpose(), ei, gi);
        e[i] = ei;
        if (include_gradients) {
            if (gi.size() != dim) {
                throw std::invalid_argument(
                    "surface prior gradient dimension disagrees");
            }
            g.row(i) = gi.transpose();
        }
    }
    return stackEnergyGradient(e, g, include_gradients);
}

radial::Family radialFamily(KohKernelFamily family)
{
    return family == KohKernelFamily::Matern52
               ? radial::Family::Matern52
               : radial::Family::SquaredExponential;
}

// Scaled separation z_d = (x_d - y_d) / l_d of one row pair and its norm.
// Every block below multiplies the profile into z before dividing by a length
// scale, so no overflowing polynomial meets an underflowed exponential.
struct ScaledPair {
    Eigen::VectorXd z;
    double r = 0.0;
};

ScaledPair scaledPair(const Eigen::VectorXd& lengths,
                      const Eigen::MatrixXd& left, Eigen::Index i,
                      const Eigen::MatrixXd& right, Eigen::Index j)
{
    ScaledPair pair;
    const Eigen::Index dim = left.cols();
    pair.z.resize(dim);
    for (Eigen::Index d = 0; d < dim; ++d) {
        const double l = lengths.size() == 1 ? lengths[0] : lengths[d];
        pair.z[d] = (left(i, d) - right(j, d)) / l;
    }
    pair.r = radial::scaledNorm(pair.z);
    return pair;
}

Eigen::MatrixXd assembleRadialCovariance(KohKernelFamily family,
                                         double variance,
                                         const Eigen::VectorXd& lengths,
                                         const Eigen::MatrixXd& left,
                                         const Eigen::MatrixXd& right,
                                         bool include_gradients)
{
    const Eigen::Index nl = left.rows();
    const Eigen::Index nr = right.rows();
    const Eigen::Index dim = left.cols();
    const Eigen::Index ml = include_gradients ? nl * (1 + dim) : nl;
    const Eigen::Index mr = include_gradients ? nr * (1 + dim) : nr;
    Eigen::MatrixXd K = Eigen::MatrixXd::Zero(ml, mr);

    const auto length = [&](Eigen::Index d) {
        return lengths.size() == 1 ? lengths[0] : lengths[d];
    };

    for (Eigen::Index i = 0; i < nl; ++i) {
        for (Eigen::Index j = 0; j < nr; ++j) {
            const ScaledPair pair = scaledPair(lengths, left, i, right, j);
            // Beyond the largest double every entry is exactly zero.
            if (!(pair.r < std::numeric_limits<double>::infinity())) continue;
            const radial::Profile p =
                radial::evaluate(radialFamily(family), variance, pair.r);
            const Eigen::VectorXd& z = pair.z;
            K(i, j) = p.f0;
            if (!include_gradients) continue;
            // dq/dx_a = 2 z_a / l_a.
            for (Eigen::Index a = 0; a < dim; ++a) {
                const double ge = 2.0 * (p.f1 * z[a]) / length(a);
                K(nl + a * nl + i, j) = ge;
                K(i, nr + a * nr + j) = -ge;
            }
            for (Eigen::Index a = 0; a < dim; ++a) {
                for (Eigen::Index b = 0; b < dim; ++b) {
                    double numerator = -4.0 * ((p.f2 * z[a]) * z[b]);
                    if (a == b) numerator -= 2.0 * p.f1;
                    K(nl + a * nl + i, nr + b * nr + j) =
                        numerator / length(a) / length(b);
                }
            }
        }
    }
    return K;
}

std::vector<Eigen::MatrixXd> assembleRadialLogLengthDerivatives(
    KohKernelFamily family, double variance, const Eigen::VectorXd& lengths,
    const Eigen::MatrixXd& left, const Eigen::MatrixXd& right,
    bool include_gradients)
{
    const Eigen::Index nl = left.rows();
    const Eigen::Index nr = right.rows();
    const Eigen::Index dim = left.cols();
    const Eigen::Index n_len = lengths.size();
    const Eigen::Index ml = include_gradients ? nl * (1 + dim) : nl;
    const Eigen::Index mr = include_gradients ? nr * (1 + dim) : nr;

    std::vector<Eigen::MatrixXd> dK(static_cast<std::size_t>(n_len),
                                    Eigen::MatrixXd::Zero(ml, mr));

    const auto length = [&](Eigen::Index d) {
        return n_len == 1 ? lengths[0] : lengths[d];
    };

    for (Eigen::Index i = 0; i < nl; ++i) {
        for (Eigen::Index j = 0; j < nr; ++j) {
            const ScaledPair pair = scaledPair(lengths, left, i, right, j);
            if (!(pair.r < std::numeric_limits<double>::infinity())) continue;
            const radial::Profile p =
                radial::evaluate(radialFamily(family), variance, pair.r);
            const Eigen::VectorXd& z = pair.z;

            for (Eigen::Index k = 0; k < n_len; ++k) {
                auto& mat = dK[static_cast<std::size_t>(k)];
                // q_k = dq / d(-log l_k) / 2 is r^2 for one shared length and
                // z_k^2 per axis; products X q_k are formed as (X r_k) r_k.
                const double rk = (n_len == 1) ? pair.r : z[k];
                const auto times_qk = [rk](double value) {
                    return (value * rk) * rk;
                };
                mat(i, j) = -2.0 * times_qk(p.f1);
                if (!include_gradients) continue;

                for (Eigen::Index a = 0; a < dim; ++a) {
                    const bool ak = (n_len == 1) || (a == k);
                    const double numerator = (ak ? -4.0 * (p.f1 * z[a]) : 0.0) -
                                             4.0 * times_qk(p.f2 * z[a]);
                    mat(nl + a * nl + i, j) = numerator / length(a);
                    mat(i, nr + a * nr + j) = -numerator / length(a);
                }

                for (Eigen::Index a = 0; a < dim; ++a) {
                    const bool ak = (n_len == 1) || (a == k);
                    for (Eigen::Index b = 0; b < dim; ++b) {
                        const bool bk = (n_len == 1) || (b == k);
                        const double ind_sum =
                            (ak ? 1.0 : 0.0) + (bk ? 1.0 : 0.0);
                        double numerator = 0.0;
                        if (pair.r > 0.0) {
                            const double f3_z_a =
                                p.f3_times_r * (z[a] / pair.r);
                            numerator += 8.0 * times_qk(f3_z_a * z[b]);
                        }
                        numerator += 8.0 * ind_sum * ((p.f2 * z[a]) * z[b]);
                        if (a == b) numerator += 4.0 * times_qk(p.f2);
                        if (a == b && ak) numerator += 4.0 * p.f1;
                        mat(nl + a * nl + i, nr + b * nr + j) =
                            numerator / length(a) / length(b);
                    }
                }
            }
        }
    }
    return dK;
}

// Root mean square of the pairwise coordinate differences per axis, which is
// sqrt(2) times the sample standard deviation. Coordinates are divided by
// their largest magnitude first, so neither the differences nor their
// squares overflow or underflow for any finite input.
Eigen::VectorXd pairwiseSpreadScales(const Eigen::MatrixXd& X, bool ard)
{
    const Eigen::Index dim = X.cols();
    Eigen::VectorXd scales = Eigen::VectorXd::Ones(ard ? dim : Eigen::Index{1});
    const Eigen::Index n = X.rows();
    if (n <= 1) return scales;

    Eigen::VectorXd coord_spread = Eigen::VectorXd::Zero(dim);
    for (Eigen::Index d = 0; d < dim; ++d) {
        const double largest = X.col(d).cwiseAbs().maxCoeff();
        if (!(largest > 0.0)) continue;
        const Eigen::ArrayXd unit = X.col(d).array() / largest;
        const double sum_sq = (unit - unit.mean()).square().sum();
        coord_spread[d] =
            largest * std::sqrt(2.0 * sum_sq / static_cast<double>(n - 1));
    }
    const double widest = coord_spread.maxCoeff();
    if (!ard) {
        if (widest > 0.0) {
            scales[0] =
                widest * std::sqrt((coord_spread / widest).squaredNorm() /
                                   static_cast<double>(dim));
        }
        return scales;
    }
    const double fallback = widest > 0.0 ? widest : 1.0;
    for (Eigen::Index d = 0; d < dim; ++d) {
        scales[d] = coord_spread[d] > 0.0 ? coord_spread[d] : fallback;
    }
    return scales;
}

double sampleVarianceOrUnit(const Eigen::VectorXd& values)
{
    if (values.size() <= 1) return 1.0;
    const double mean = values.mean();
    const double var = (values.array() - mean).square().sum() /
                       static_cast<double>(values.size() - 1);
    return (std::isfinite(var) && var > 0.0) ? var : 1.0;
}

template <typename EvalGrad>
void minimizeSmoothObjective(Eigen::VectorXd& x,
                             const Eigen::VectorXd& lower_bounds,
                             const Eigen::VectorXd& upper_bounds,
                             std::size_t max_iterations, double grad_tol,
                             EvalGrad&& eval_grad)
{
    const std::size_t dim = static_cast<std::size_t>(x.size());
    if (dim == 0 || max_iterations == 0) return;

    Eigen::VectorXd best_x = x;
    Eigen::VectorXd g_init(x.size());
    double best_val = eval_grad(x, &g_init);

#ifdef USE_RGMIN
    ::gpr::rgmin_abi::requireCompatibleLibrary();
    rgmin::Control ctrl;
    ctrl.maxiter = max_iterations;
    ctrl.gtol = grad_tol;
    ctrl.istep = 0.1;
    ctrl.memory = 10;
    ctrl.maxmove = 2.0;

    struct Context {
        EvalGrad* fn;
        Eigen::VectorXd* best_x;
        double* best_val;
        std::size_t n;
    } ctx{&eval_grad, &best_x, &best_val, dim};

    auto cb = [](void* user, const DLManagedTensorVersioned* xt,
                 double* val_out,
                 DLManagedTensorVersioned* gt) -> rgmin_status_t {
        auto* c = static_cast<Context*>(user);
        const auto* xp = static_cast<const double*>(xt->dl_tensor.data);
        auto* gp = static_cast<double*>(gt->dl_tensor.data);
        Eigen::Map<const Eigen::VectorXd> x_vec(
            xp, static_cast<Eigen::Index>(c->n));
        Eigen::VectorXd grad(static_cast<Eigen::Index>(c->n));
        const double val = (*c->fn)(x_vec, &grad);
        if (!std::isfinite(val) || !grad.allFinite()) {
            *val_out = 1e100;
            Eigen::Map<Eigen::VectorXd>(gp, static_cast<Eigen::Index>(c->n))
                .setZero();
            return RGMIN_SUCCESS;
        }
        if (val < *c->best_val) {
            *c->best_val = val;
            *c->best_x = x_vec;
        }
        *val_out = val;
        Eigen::Map<Eigen::VectorXd>(gp, static_cast<Eigen::Index>(c->n)) = grad;
        return RGMIN_SUCCESS;
    };

    rgmin::Solver solver(rgmin::Method::Lbfgs, ctrl, dim);
    (void)solver.set_lbfgs_wolfe();
    solver.set_geometry_step(false);
    if (lower_bounds.size() == x.size() && upper_bounds.size() == x.size()) {
        (void)solver.set_box(lower_bounds.data(), upper_bounds.data(), dim);
    }
    std::unique_ptr<DLManagedTensorVersioned, decltype(&rgmin_tensor_free)>
        x_tensor(rgmin_tensor_borrow_cpu_f64(x.data(), dim), rgmin_tensor_free);
    for (std::size_t iter = 0; iter < max_iterations; ++iter) {
        try {
            const auto rep = solver.step_fg(cb, &ctx, x_tensor.get());
            if (rep.grad_norm <= grad_tol || rep.stop != RGMIN_STOP_BUDGET) {
                break;
            }
        } catch (const std::exception&) {
            break;
        }
    }
#else
    Eigen::VectorXd grad = g_init;
    double step = 0.05;
    for (std::size_t iter = 0; iter < max_iterations; ++iter) {
        if (!grad.allFinite() || grad.norm() <= grad_tol) break;
        Eigen::VectorXd trial = x - step * grad.normalized();
        if (lower_bounds.size() == x.size() &&
            upper_bounds.size() == x.size()) {
            trial = trial.cwiseMax(lower_bounds).cwiseMin(upper_bounds);
        }
        Eigen::VectorXd trial_grad(x.size());
        const double val = eval_grad(trial, &trial_grad);
        if (std::isfinite(val) && val < best_val) {
            best_val = val;
            best_x = trial;
            x = trial;
            grad = trial_grad;
            step = std::min(1.0, step * 1.2);
        } else {
            step *= 0.5;
            if (step < std::numeric_limits<double>::epsilon()) break;
        }
    }
#endif
    x = best_x;
}

// Each fidelity block of the co-kriging covariance carries a diagonal floor
// proportional to the mean diagonal of its noise-free part, floor =
// kDiagonalFloor * trace(K_block) / m_block. The floor caps the condition
// number of a block near 1 / kDiagonalFloor, so the NLML and its gradient keep
// about six significant digits on near-duplicate data. Per-block floors keep
// the levels exactly decoupled at rho = 0. The floor is a smooth function of
// the hyperparameters and its derivative enters the NLML gradient, so the
// analytic gradient is the gradient of the objective that is minimized.
constexpr double kDiagonalFloor = 1e-10;

double diagonalFloor(double signal_trace, Eigen::Index m)
{
    return kDiagonalFloor * signal_trace /
           static_cast<double>(std::max<Eigen::Index>(1, m));
}

EigenMatrix solveCholeskyColumns(const EigenMatrix& factor,
                                 const EigenMatrix& rhs)
{
    EigenMatrix out(rhs.rows(), rhs.cols());
    for (Eigen::Index c = 0; c < rhs.cols(); ++c) {
        out.col(c) = gpr::linalg::back_solve(
            factor, gpr::linalg::forward_solve(factor, rhs.col(c)));
    }
    return out;
}

}  // namespace

ExpertPrediction productOfExperts(const std::vector<GaussianExpert>& experts)
{
    return mergeExpertsWeighted(
        experts, std::vector<double>(experts.size(), 1.0), false, {});
}

ExpertPrediction generalizedProductOfExperts(
    const std::vector<GaussianExpert>& experts, const std::vector<double>& beta)
{
    return mergeExpertsWeighted(experts, beta, false, {});
}

ExpertPrediction bayesianCommitteeMachine(
    const std::vector<GaussianExpert>& experts, GaussianExpert prior)
{
    return mergeExpertsWeighted(
        experts, std::vector<double>(experts.size(), 1.0), true, prior);
}

std::vector<double> differentialEntropyWeights(
    const std::vector<GaussianExpert>& experts, double prior_variance,
    bool normalize)
{
    if (experts.empty() || !(prior_variance > 0.0) ||
        !std::isfinite(prior_variance)) {
        throw std::invalid_argument(
            "differential-entropy weights require positive prior variance");
    }
    std::vector<double> beta(experts.size(), 0.0);
    double sum = 0.0;
    for (std::size_t i = 0; i < experts.size(); ++i) {
        if (!(experts[i].variance > 0.0) ||
            !std::isfinite(experts[i].variance)) {
            throw std::invalid_argument("expert variance must be positive");
        }
        beta[i] =
            std::max(0.0, 0.5 * std::log(prior_variance / experts[i].variance));
        sum += beta[i];
    }
    if (normalize) {
        if (sum > 0.0) {
            for (double& b: beta)
                b /= sum;
        } else {
            std::fill(beta.begin(), beta.end(),
                      1.0 / static_cast<double>(experts.size()));
        }
    }
    return beta;
}

ExpertPrediction robustBayesianCommitteeMachine(
    const std::vector<GaussianExpert>& experts, GaussianExpert prior,
    const std::vector<double>& beta)
{
    const std::vector<double> weights =
        beta.empty()
            ? differentialEntropyWeights(experts, prior.variance, false)
            : beta;
    return mergeExpertsWeighted(experts, weights, true, prior);
}

Eigen::VectorXd learnExpertWeights(const Eigen::VectorXd& targets,
                                   const Eigen::MatrixXd& expert_means,
                                   const Eigen::MatrixXd& expert_variances,
                                   std::size_t max_iterations)
{
    const Eigen::Index n_obs = targets.size();
    const Eigen::Index m_exp = expert_means.cols();
    if (n_obs <= 0 || m_exp <= 0 || expert_means.rows() != n_obs ||
        expert_variances.rows() != n_obs || expert_variances.cols() != m_exp ||
        !targets.allFinite() || !expert_means.allFinite() ||
        !expert_variances.allFinite()) {
        throw std::invalid_argument(
            "expert weight calibration inputs are invalid");
    }
    for (Eigen::Index j = 0; j < m_exp; ++j) {
        for (Eigen::Index i = 0; i < n_obs; ++i) {
            if (!(expert_variances(i, j) > 0.0)) {
                throw std::invalid_argument(
                    "expert calibration variances must be positive");
            }
        }
    }
    if (m_exp == 1) return Eigen::VectorXd::Ones(1);

    auto softmax = [](const Eigen::VectorXd& logits) -> Eigen::VectorXd {
        const double shift = logits.maxCoeff();
        Eigen::VectorXd w = (logits.array() - shift).exp();
        return w / w.sum();
    };

    Eigen::VectorXd u = Eigen::VectorXd::Zero(m_exp);
    Eigen::VectorXd lo = Eigen::VectorXd::Constant(m_exp, -15.0);
    Eigen::VectorXd hi = Eigen::VectorXd::Constant(m_exp, 15.0);

    const double two_pi_log = std::log(2.0 * M_PI);
    minimizeSmoothObjective(
        u, lo, hi, max_iterations, 1e-7,
        [&](const Eigen::VectorXd& logits, Eigen::VectorXd* grad) -> double {
            const Eigen::VectorXd beta = softmax(logits);
            double nlpd = 0.0;
            Eigen::VectorXd d_beta = Eigen::VectorXd::Zero(m_exp);
            for (Eigen::Index i = 0; i < n_obs; ++i) {
                double tau = 0.0;
                double eta = 0.0;
                for (Eigen::Index m = 0; m < m_exp; ++m) {
                    const double prec_m = 1.0 / expert_variances(i, m);
                    tau += beta[m] * prec_m;
                    eta += beta[m] * prec_m * expert_means(i, m);
                }
                const double var = 1.0 / tau;
                const double mu = var * eta;
                const double diff = targets[i] - mu;
                nlpd += 0.5 * (two_pi_log - std::log(tau) + tau * diff * diff);
                if (grad) {
                    for (Eigen::Index m = 0; m < m_exp; ++m) {
                        const double prec_m = 1.0 / expert_variances(i, m);
                        const double dtau = prec_m;
                        const double dmu =
                            var * prec_m * (expert_means(i, m) - mu);
                        d_beta[m] += 0.5 * (-dtau / tau + dtau * diff * diff -
                                            2.0 * tau * diff * dmu);
                    }
                }
            }
            if (grad) {
                // Jacobian of softmax: dL/du_k = beta_k * (dL/dbeta_k - beta .
                // dL/dbeta).
                const double dot = beta.dot(d_beta);
                *grad = (beta.array() * (d_beta.array() - dot)).matrix();
            }
            return nlpd;
        });

    return softmax(u);
}

KennedyOHaganModel::KennedyOHaganModel(KennedyOHaganConfig config)
    : config_(config),
      rho_(config.rho),
      low_variance_(config.low_variance),
      discrepancy_variance_(config.discrepancy_variance),
      low_noise_variance_(config.low_noise_variance),
      high_noise_variance_(config.high_noise_variance)
{
    if (!std::isfinite(rho_) || !(low_variance_ > 0.0) ||
        !std::isfinite(low_variance_) || !(discrepancy_variance_ > 0.0) ||
        !std::isfinite(discrepancy_variance_) ||
        !(low_noise_variance_ >= 0.0) || !std::isfinite(low_noise_variance_) ||
        !(high_noise_variance_ >= 0.0) ||
        !std::isfinite(high_noise_variance_)) {
        throw std::invalid_argument(
            "Kennedy-O'Hagan configuration parameters are invalid");
    }
}

bool KennedyOHaganModel::activeLowStochastic(bool learn_rho,
                                             double rho_val) const noexcept
{
    return !surface_mode_ && (learn_rho || rho_val != 0.0);
}

void KennedyOHaganModel::initializeDefaultScales()
{
    const Eigen::Index n_len = config_.ard ? dim_ : Eigen::Index{1};
    if (!surface_mode_ && x_low_.rows() > 0) {
        low_lengths_ = pairwiseSpreadScales(x_low_, config_.ard);
        low_variance_ = sampleVarianceOrUnit(y_low_.head(x_low_.rows()));
    } else {
        low_lengths_ = Eigen::VectorXd::Ones(n_len);
    }
    discrepancy_lengths_ = pairwiseSpreadScales(x_high_, config_.ard);
    discrepancy_variance_ = sampleVarianceOrUnit(y_high_.head(x_high_.rows()));

    anchor_low_log_lengths_ = low_lengths_.array().log();
    anchor_disc_log_lengths_ = discrepancy_lengths_.array().log();
    anchor_low_log_var_ = std::log(low_variance_);
    anchor_disc_log_var_ = std::log(discrepancy_variance_);
}

void KennedyOHaganModel::setScalarData(const Eigen::MatrixXd& x_low,
                                       const Eigen::VectorXd& e_low,
                                       const Eigen::MatrixXd& x_high,
                                       const Eigen::VectorXd& e_high)
{
    if (x_low.rows() <= 0 || x_high.rows() <= 0 || x_low.cols() <= 0 ||
        x_low.cols() != x_high.cols() || e_low.size() != x_low.rows() ||
        e_high.size() != x_high.rows() || !x_low.allFinite() ||
        !e_low.allFinite() || !x_high.allFinite() || !e_high.allFinite()) {
        throw std::invalid_argument(
            "Kennedy-O'Hagan scalar training data has invalid shape or values");
    }
    dim_ = x_high.cols();
    has_gradients_ = false;
    surface_mode_ = false;
    low_surface_.reset();
    x_low_ = x_low;
    y_low_ = e_low;
    x_high_ = x_high;
    y_high_ = e_high;
    fitted_ = false;
    initializeDefaultScales();
}

void KennedyOHaganModel::setData(const Eigen::MatrixXd& x_low,
                                 const Eigen::VectorXd& e_low,
                                 const Eigen::MatrixXd& g_low,
                                 const Eigen::MatrixXd& x_high,
                                 const Eigen::VectorXd& e_high,
                                 const Eigen::MatrixXd& g_high)
{
    if (x_low.rows() <= 0 || x_high.rows() <= 0 || x_low.cols() <= 0 ||
        x_low.cols() != x_high.cols() || e_low.size() != x_low.rows() ||
        e_high.size() != x_high.rows() || g_low.rows() != x_low.rows() ||
        g_low.cols() != x_low.cols() || g_high.rows() != x_high.rows() ||
        g_high.cols() != x_high.cols() || !x_low.allFinite() ||
        !e_low.allFinite() || !g_low.allFinite() || !x_high.allFinite() ||
        !e_high.allFinite() || !g_high.allFinite()) {
        throw std::invalid_argument(
            "Kennedy-O'Hagan joint [E; G] training data is invalid");
    }
    dim_ = x_high.cols();
    has_gradients_ = true;
    surface_mode_ = false;
    low_surface_.reset();
    x_low_ = x_low;
    y_low_ = stackEnergyGradient(e_low, g_low, true);
    x_high_ = x_high;
    y_high_ = stackEnergyGradient(e_high, g_high, true);
    fitted_ = false;
    initializeDefaultScales();
}

void KennedyOHaganModel::setSurfaceScalarData(
    std::shared_ptr<const priors::SurfacePriorMean> low_surface,
    const Eigen::MatrixXd& x_high, const Eigen::VectorXd& e_high)
{
    if (!low_surface || !low_surface->active() || x_high.rows() <= 0 ||
        x_high.cols() <= 0 || e_high.size() != x_high.rows() ||
        !x_high.allFinite() || !e_high.allFinite()) {
        throw std::invalid_argument(
            "Kennedy-O'Hagan surface scalar data is invalid");
    }
    dim_ = x_high.cols();
    has_gradients_ = false;
    surface_mode_ = true;
    low_surface_ = std::move(low_surface);
    x_low_.resize(0, dim_);
    y_low_.resize(0);
    x_high_ = x_high;
    y_high_ = e_high;
    surface_on_high_ = evaluateSurfaceStacked(*low_surface_, x_high_, false);
    fitted_ = false;
    initializeDefaultScales();
}

void KennedyOHaganModel::setSurfaceData(
    std::shared_ptr<const priors::SurfacePriorMean> low_surface,
    const Eigen::MatrixXd& x_high, const Eigen::VectorXd& e_high,
    const Eigen::MatrixXd& g_high)
{
    if (!low_surface || !low_surface->active() || x_high.rows() <= 0 ||
        x_high.cols() <= 0 || e_high.size() != x_high.rows() ||
        g_high.rows() != x_high.rows() || g_high.cols() != x_high.cols() ||
        !x_high.allFinite() || !e_high.allFinite() || !g_high.allFinite()) {
        throw std::invalid_argument(
            "Kennedy-O'Hagan surface [E; G] data is invalid");
    }
    dim_ = x_high.cols();
    has_gradients_ = true;
    surface_mode_ = true;
    low_surface_ = std::move(low_surface);
    x_low_.resize(0, dim_);
    y_low_.resize(0);
    x_high_ = x_high;
    y_high_ = stackEnergyGradient(e_high, g_high, true);
    surface_on_high_ = evaluateSurfaceStacked(*low_surface_, x_high_, true);
    fitted_ = false;
    initializeDefaultScales();
}

Eigen::VectorXd KennedyOHaganModel::packParameters() const
{
    if (dim_ <= 0) {
        throw std::logic_error("Kennedy-O'Hagan model has no training data");
    }
    const bool use_low = activeLowStochastic(config_.learn_rho, rho_);
    const Eigen::Index n_len = config_.ard ? dim_ : Eigen::Index{1};
    std::vector<double> packed;
    if (!surface_mode_ && config_.learn_rho) packed.push_back(rho_);
    if (use_low) {
        packed.push_back(std::log(low_variance_));
        for (Eigen::Index k = 0; k < n_len; ++k) {
            packed.push_back(std::log(low_lengths_[k]));
        }
    }
    packed.push_back(std::log(discrepancy_variance_));
    for (Eigen::Index k = 0; k < n_len; ++k) {
        packed.push_back(std::log(discrepancy_lengths_[k]));
    }
    const double noise_floor = std::numeric_limits<double>::epsilon();
    if (config_.learn_noise) {
        if (use_low)
            packed.push_back(
                std::log(std::max(noise_floor, low_noise_variance_)));
        packed.push_back(std::log(std::max(noise_floor, high_noise_variance_)));
    }
    return Eigen::Map<const Eigen::VectorXd>(
        packed.data(), static_cast<Eigen::Index>(packed.size()));
}

void KennedyOHaganModel::unpackParameters(const Eigen::VectorXd& theta)
{
    const Eigen::VectorXd current = packParameters();
    if (theta.size() != current.size() || !theta.allFinite()) {
        throw std::invalid_argument(
            "Kennedy-O'Hagan parameter vector has invalid length or values");
    }
    const bool use_low = activeLowStochastic(config_.learn_rho, rho_);
    const Eigen::Index n_len = config_.ard ? dim_ : Eigen::Index{1};
    Eigen::Index idx = 0;
    if (!surface_mode_ && config_.learn_rho) rho_ = theta[idx++];
    if (use_low) {
        low_variance_ = std::exp(theta[idx++]);
        low_lengths_.resize(n_len);
        for (Eigen::Index k = 0; k < n_len; ++k) {
            low_lengths_[k] = std::exp(theta[idx++]);
        }
    }
    discrepancy_variance_ = std::exp(theta[idx++]);
    discrepancy_lengths_.resize(n_len);
    for (Eigen::Index k = 0; k < n_len; ++k) {
        discrepancy_lengths_[k] = std::exp(theta[idx++]);
    }
    if (config_.learn_noise) {
        if (use_low) low_noise_variance_ = std::exp(theta[idx++]);
        high_noise_variance_ = std::exp(theta[idx++]);
    }
    fitted_ = false;
}

double KennedyOHaganModel::negativeLogMarginalLikelihood(
    const Eigen::VectorXd& theta, Eigen::VectorXd* gradient) const
{
    if (dim_ <= 0) {
        throw std::logic_error("Kennedy-O'Hagan model has no training data");
    }
    const bool use_low = activeLowStochastic(config_.learn_rho, rho_);
    const Eigen::Index n_len = config_.ard ? dim_ : Eigen::Index{1};

    Eigen::Index idx = 0;
    double rho_val = rho_;
    if (!surface_mode_ && config_.learn_rho) rho_val = theta[idx++];

    double low_var = low_variance_;
    Eigen::VectorXd low_len = low_lengths_;
    if (use_low) {
        low_var = std::exp(theta[idx++]);
        low_len.resize(n_len);
        for (Eigen::Index k = 0; k < n_len; ++k) {
            low_len[k] = std::exp(theta[idx++]);
        }
    }

    const double disc_var = std::exp(theta[idx++]);
    Eigen::VectorXd disc_len(n_len);
    for (Eigen::Index k = 0; k < n_len; ++k) {
        disc_len[k] = std::exp(theta[idx++]);
    }

    double low_noise = low_noise_variance_;
    double high_noise = high_noise_variance_;
    if (config_.learn_noise) {
        if (use_low) low_noise = std::exp(theta[idx++]);
        high_noise = std::exp(theta[idx++]);
    }
    if (idx != theta.size()) {
        throw std::invalid_argument(
            "Kennedy-O'Hagan parameter vector size mismatch");
    }

    const double log_two_pi = std::log(2.0 * M_PI);

    // Case 1: surface mode or decoupled single-fidelity (M_H x M_H system).
    if (!use_low) {
        const Eigen::Index nh = x_high_.rows();
        const Eigen::Index mh = y_high_.size();
        const Eigen::MatrixXd K_disc = assembleRadialCovariance(
            config_.discrepancy_kernel, disc_var, disc_len, x_high_, x_high_,
            has_gradients_);
        const double floor = diagonalFloor(K_disc.trace(), mh);
        EigenMatrix K = K_disc;
        K.diagonal().array() += high_noise + floor;

        EigenMatrix L;
        if (!gpr::linalg::cholesky(K, L)) {
            if (gradient) gradient->setZero(theta.size());
            return std::numeric_limits<double>::infinity();
        }

        Eigen::MatrixXd H;
        Eigen::VectorXd y_eff = y_high_;
        if (surface_mode_ && config_.learn_rho) {
            H = Eigen::MatrixXd::Zero(mh, 2);
            H.col(0) = surface_on_high_;
            H.col(1).head(nh).setOnes();
        } else {
            if (surface_mode_) y_eff -= rho_val * surface_on_high_;
            H = Eigen::MatrixXd::Zero(mh, 1);
            H.col(0).head(nh).setOnes();
        }

        const EigenMatrix W_H = solveCholeskyColumns(L, H);
        const EigenMatrix wy_mat = solveCholeskyColumns(L, y_eff);
        const Eigen::VectorXd wy = wy_mat.col(0);
        const Eigen::MatrixXd A = H.transpose() * W_H;
        const Eigen::VectorXd beta = A.ldlt().solve(H.transpose() * wy);
        const Eigen::VectorXd r = y_eff - H * beta;
        const Eigen::VectorXd alpha = wy - W_H * beta;

        double log_det = 0.0;
        for (Eigen::Index i = 0; i < mh; ++i) {
            log_det += 2.0 * std::log(L(i, i));
        }
        const double nlml = 0.5 * (r.dot(alpha) + log_det +
                                   static_cast<double>(mh) * log_two_pi);

        if (gradient) {
            gradient->resize(theta.size());
            const EigenMatrix K_inv =
                solveCholeskyColumns(L, EigenMatrix::Identity(mh, mh));
            const Eigen::MatrixXd W = K_inv - alpha * alpha.transpose();
            // d floor / d theta_p = floor(trace(dK_signal / d theta_p)).
            const double trace_w = 0.5 * W.trace();
            Eigen::Index g_idx = 0;
            (*gradient)[g_idx++] =
                0.5 * (W.cwiseProduct(K_disc)).sum() + trace_w * floor;
            const auto dK_len = assembleRadialLogLengthDerivatives(
                config_.discrepancy_kernel, disc_var, disc_len, x_high_,
                x_high_, has_gradients_);
            for (Eigen::Index k = 0; k < n_len; ++k) {
                const auto& dk = dK_len[static_cast<std::size_t>(k)];
                (*gradient)[g_idx++] = 0.5 * (W.cwiseProduct(dk)).sum() +
                                       trace_w * diagonalFloor(dk.trace(), mh);
            }
            if (config_.learn_noise) {
                (*gradient)[g_idx++] = 0.5 * high_noise * W.diagonal().sum();
            }
        }
        return nlml;
    }

    // Case 2: joint two-level stochastic Kennedy-O'Hagan ((M_L + M_H) system).
    const Eigen::Index nl = x_low_.rows();
    const Eigen::Index nh = x_high_.rows();
    const Eigen::Index ml = y_low_.size();
    const Eigen::Index mh = y_high_.size();
    const Eigen::Index m_total = ml + mh;

    const Eigen::MatrixXd K_LL = assembleRadialCovariance(
        config_.low_kernel, low_var, low_len, x_low_, x_low_, has_gradients_);
    const Eigen::MatrixXd K_LH = assembleRadialCovariance(
        config_.low_kernel, low_var, low_len, x_low_, x_high_, has_gradients_);
    const Eigen::MatrixXd K_HH_low = assembleRadialCovariance(
        config_.low_kernel, low_var, low_len, x_high_, x_high_, has_gradients_);
    const Eigen::MatrixXd K_disc =
        assembleRadialCovariance(config_.discrepancy_kernel, disc_var, disc_len,
                                 x_high_, x_high_, has_gradients_);

    const double low_floor = diagonalFloor(K_LL.trace(), ml);
    const double high_floor = diagonalFloor(
        rho_val * rho_val * K_HH_low.trace() + K_disc.trace(), mh);
    EigenMatrix K(m_total, m_total);
    K.topLeftCorner(ml, ml) = K_LL;
    K.topLeftCorner(ml, ml).diagonal().array() += low_noise;
    K.topRightCorner(ml, mh) = rho_val * K_LH;
    K.bottomLeftCorner(mh, ml) = rho_val * K_LH.transpose();
    K.bottomRightCorner(mh, mh) = (rho_val * rho_val) * K_HH_low + K_disc;
    K.topLeftCorner(ml, ml).diagonal().array() += low_floor;
    K.bottomRightCorner(mh, mh).diagonal().array() += high_noise + high_floor;

    EigenMatrix L;
    if (!gpr::linalg::cholesky(K, L)) {
        if (gradient) gradient->setZero(theta.size());
        return std::numeric_limits<double>::infinity();
    }

    Eigen::MatrixXd F = Eigen::MatrixXd::Zero(m_total, 2);
    F.col(0).head(nl).setOnes();
    F.col(1).segment(ml, nh).setOnes();

    Eigen::VectorXd y_all(m_total);
    y_all.head(ml) = y_low_;
    y_all.tail(mh) = y_high_;

    const EigenMatrix W_F = solveCholeskyColumns(L, F);
    const EigenMatrix wy_mat = solveCholeskyColumns(L, y_all);
    const Eigen::VectorXd wy = wy_mat.col(0);
    const Eigen::Matrix2d A = F.transpose() * W_F;
    const Eigen::Vector2d beta = A.ldlt().solve(F.transpose() * wy);
    const Eigen::VectorXd r = y_all - F * beta;
    const Eigen::VectorXd alpha = wy - W_F * beta;

    double log_det = 0.0;
    for (Eigen::Index i = 0; i < m_total; ++i) {
        log_det += 2.0 * std::log(L(i, i));
    }
    const double nlml = 0.5 * (r.dot(alpha) + log_det +
                               static_cast<double>(m_total) * log_two_pi);

    if (gradient) {
        gradient->resize(theta.size());
        const EigenMatrix K_inv =
            solveCholeskyColumns(L, EigenMatrix::Identity(m_total, m_total));
        const Eigen::MatrixXd W = K_inv - alpha * alpha.transpose();
        const auto W_LL = W.topLeftCorner(ml, ml);
        const auto W_LH = W.topRightCorner(ml, mh);
        const auto W_HH = W.bottomRightCorner(mh, mh);

        // Each block floor is linear in its block trace, so
        // d floor / d theta_p = floor(trace(dK_block / d theta_p)).
        const double trace_w_low = 0.5 * W_LL.trace();
        const double trace_w_high = 0.5 * W_HH.trace();
        const auto floor_term = [&](double low_trace_derivative,
                                    double high_trace_derivative) {
            return trace_w_low * diagonalFloor(low_trace_derivative, ml) +
                   trace_w_high * diagonalFloor(high_trace_derivative, mh);
        };

        Eigen::Index g_idx = 0;
        if (config_.learn_rho) {
            const double d_rho =
                (W_LH.cwiseProduct(K_LH)).sum() +
                rho_val * (W_HH.cwiseProduct(K_HH_low)).sum() +
                floor_term(0.0, 2.0 * rho_val * K_HH_low.trace());
            (*gradient)[g_idx++] = d_rho;
        }

        // d / d(log low_var)
        const double d_low_var =
            0.5 * ((W_LL.cwiseProduct(K_LL)).sum() +
                   2.0 * rho_val * (W_LH.cwiseProduct(K_LH)).sum() +
                   (rho_val * rho_val) * (W_HH.cwiseProduct(K_HH_low)).sum()) +
            floor_term(K_LL.trace(), rho_val * rho_val * K_HH_low.trace());
        (*gradient)[g_idx++] = d_low_var;

        const auto dK_LL = assembleRadialLogLengthDerivatives(
            config_.low_kernel, low_var, low_len, x_low_, x_low_,
            has_gradients_);
        const auto dK_LH = assembleRadialLogLengthDerivatives(
            config_.low_kernel, low_var, low_len, x_low_, x_high_,
            has_gradients_);
        const auto dK_HH_low = assembleRadialLogLengthDerivatives(
            config_.low_kernel, low_var, low_len, x_high_, x_high_,
            has_gradients_);
        for (Eigen::Index k = 0; k < n_len; ++k) {
            const auto sk = static_cast<std::size_t>(k);
            (*gradient)[g_idx++] =
                0.5 * ((W_LL.cwiseProduct(dK_LL[sk])).sum() +
                       2.0 * rho_val * (W_LH.cwiseProduct(dK_LH[sk])).sum() +
                       (rho_val * rho_val) *
                           (W_HH.cwiseProduct(dK_HH_low[sk])).sum()) +
                floor_term(dK_LL[sk].trace(),
                           rho_val * rho_val * dK_HH_low[sk].trace());
        }

        // Discrepancy variance and length scales.
        (*gradient)[g_idx++] = 0.5 * (W_HH.cwiseProduct(K_disc)).sum() +
                               floor_term(0.0, K_disc.trace());
        const auto dK_disc = assembleRadialLogLengthDerivatives(
            config_.discrepancy_kernel, disc_var, disc_len, x_high_, x_high_,
            has_gradients_);
        for (Eigen::Index k = 0; k < n_len; ++k) {
            const auto& dk = dK_disc[static_cast<std::size_t>(k)];
            (*gradient)[g_idx++] = 0.5 * (W_HH.cwiseProduct(dk)).sum() +
                                   floor_term(0.0, dk.trace());
        }

        if (config_.learn_noise) {
            (*gradient)[g_idx++] = 0.5 * low_noise * W_LL.diagonal().sum();
            (*gradient)[g_idx++] = 0.5 * high_noise * W_HH.diagonal().sum();
        }
    }
    return nlml;
}

bool KennedyOHaganModel::fit()
{
    fitted_ = false;
    if (dim_ <= 0) return false;

    const bool use_low = activeLowStochastic(config_.learn_rho, rho_);
    decoupled_single_fidelity_ = !use_low;

    if (!use_low) {
        const Eigen::Index nh = x_high_.rows();
        const Eigen::Index mh = y_high_.size();
        EigenMatrix K = assembleRadialCovariance(
            config_.discrepancy_kernel, discrepancy_variance_,
            discrepancy_lengths_, x_high_, x_high_, has_gradients_);
        K.diagonal().array() +=
            high_noise_variance_ + diagonalFloor(K.trace(), mh);
        if (!gpr::linalg::cholesky(K, chol_factor_)) return false;

        Eigen::MatrixXd H;
        Eigen::VectorXd y_eff = y_high_;
        if (surface_mode_ && config_.learn_rho) {
            H = Eigen::MatrixXd::Zero(mh, 2);
            H.col(0) = surface_on_high_;
            H.col(1).head(nh).setOnes();
        } else {
            if (surface_mode_) y_eff -= rho_ * surface_on_high_;
            H = Eigen::MatrixXd::Zero(mh, 1);
            H.col(0).head(nh).setOnes();
        }

        const EigenMatrix W_H = solveCholeskyColumns(chol_factor_, H);
        const EigenMatrix wy_mat = solveCholeskyColumns(chol_factor_, y_eff);
        const Eigen::VectorXd wy = wy_mat.col(0);
        const Eigen::MatrixXd A = H.transpose() * W_H;
        const Eigen::VectorXd beta = A.ldlt().solve(H.transpose() * wy);
        if (surface_mode_ && config_.learn_rho) {
            rho_ = beta[0];
            mu_delta_ = beta[1];
        } else {
            mu_delta_ = beta[0];
        }
        mu_low_ = 0.0;
        alpha_ = wy - W_H * beta;
        fitted_ = alpha_.allFinite();
        return fitted_;
    }

    const Eigen::Index nl = x_low_.rows();
    const Eigen::Index nh = x_high_.rows();
    const Eigen::Index ml = y_low_.size();
    const Eigen::Index mh = y_high_.size();
    const Eigen::Index m_total = ml + mh;

    const Eigen::MatrixXd K_LL =
        assembleRadialCovariance(config_.low_kernel, low_variance_,
                                 low_lengths_, x_low_, x_low_, has_gradients_);
    const Eigen::MatrixXd K_LH =
        assembleRadialCovariance(config_.low_kernel, low_variance_,
                                 low_lengths_, x_low_, x_high_, has_gradients_);
    const Eigen::MatrixXd K_HH_low = assembleRadialCovariance(
        config_.low_kernel, low_variance_, low_lengths_, x_high_, x_high_,
        has_gradients_);
    const Eigen::MatrixXd K_disc = assembleRadialCovariance(
        config_.discrepancy_kernel, discrepancy_variance_, discrepancy_lengths_,
        x_high_, x_high_, has_gradients_);

    EigenMatrix K(m_total, m_total);
    K.topLeftCorner(ml, ml) = K_LL;
    K.topLeftCorner(ml, ml).diagonal().array() += low_noise_variance_;
    K.topRightCorner(ml, mh) = rho_ * K_LH;
    K.bottomLeftCorner(mh, ml) = rho_ * K_LH.transpose();
    K.bottomRightCorner(mh, mh) = (rho_ * rho_) * K_HH_low + K_disc;
    K.topLeftCorner(ml, ml).diagonal().array() +=
        diagonalFloor(K_LL.trace(), ml);
    K.bottomRightCorner(mh, mh).diagonal().array() +=
        high_noise_variance_ +
        diagonalFloor(rho_ * rho_ * K_HH_low.trace() + K_disc.trace(), mh);

    if (!gpr::linalg::cholesky(K, chol_factor_)) return false;

    Eigen::MatrixXd F = Eigen::MatrixXd::Zero(m_total, 2);
    F.col(0).head(nl).setOnes();
    F.col(1).segment(ml, nh).setOnes();

    Eigen::VectorXd y_all(m_total);
    y_all.head(ml) = y_low_;
    y_all.tail(mh) = y_high_;

    const EigenMatrix W_F = solveCholeskyColumns(chol_factor_, F);
    const EigenMatrix wy_mat = solveCholeskyColumns(chol_factor_, y_all);
    const Eigen::VectorXd wy = wy_mat.col(0);
    const Eigen::Matrix2d A = F.transpose() * W_F;
    const Eigen::Vector2d beta = A.ldlt().solve(F.transpose() * wy);
    mu_low_ = beta[0];
    mu_delta_ = beta[1] - rho_ * beta[0];
    alpha_ = wy - W_F * beta;
    fitted_ = alpha_.allFinite();
    return fitted_;
}

bool KennedyOHaganModel::optimizeHyperparameters()
{
    if (dim_ <= 0) return false;
    Eigen::VectorXd theta = packParameters();
    const bool use_low = activeLowStochastic(config_.learn_rho, rho_);
    const Eigen::Index n_len = config_.ard ? dim_ : Eigen::Index{1};

    Eigen::VectorXd lo(theta.size());
    Eigen::VectorXd hi(theta.size());
    const double log_bound =
        0.5 * std::log(1.0 / std::numeric_limits<double>::epsilon());
    const double half_w = config_.log_lengthscale_half_width;
    Eigen::Index idx = 0;
    if (!surface_mode_ && config_.learn_rho) {
        lo[idx] = -config_.max_abs_rho;
        hi[idx] = config_.max_abs_rho;
        ++idx;
    }
    if (use_low) {
        lo[idx] = anchor_low_log_var_ - log_bound;
        hi[idx] = anchor_low_log_var_ + log_bound;
        ++idx;
        for (Eigen::Index k = 0; k < n_len; ++k) {
            lo[idx] = anchor_low_log_lengths_[k] - half_w;
            hi[idx] = anchor_low_log_lengths_[k] + half_w;
            ++idx;
        }
    }
    lo[idx] = anchor_disc_log_var_ - log_bound;
    hi[idx] = anchor_disc_log_var_ + log_bound;
    ++idx;
    for (Eigen::Index k = 0; k < n_len; ++k) {
        lo[idx] = anchor_disc_log_lengths_[k] - half_w;
        hi[idx] = anchor_disc_log_lengths_[k] + half_w;
        ++idx;
    }
    if (config_.learn_noise) {
        if (use_low) {
            lo[idx] = std::log(std::numeric_limits<double>::epsilon());
            hi[idx] = anchor_low_log_var_ + half_w;
            ++idx;
        }
        lo[idx] = std::log(std::numeric_limits<double>::epsilon());
        hi[idx] = anchor_disc_log_var_ + half_w;
        ++idx;
    }

    const double len_s2 = config_.log_lengthscale_prior_variance;
    const double amp_s2 = config_.log_amplitude_prior_variance;

    minimizeSmoothObjective(
        theta, lo, hi, config_.max_iterations, config_.gradient_tolerance,
        [&](const Eigen::VectorXd& p, Eigen::VectorXd* grad) -> double {
            double obj = negativeLogMarginalLikelihood(p, grad);
            if (!std::isfinite(obj) || !config_.map_regularization) return obj;

            Eigen::Index r_idx = (!surface_mode_ && config_.learn_rho) ? 1 : 0;
            auto add_gauss = [&](Eigen::Index slot, double anchor, double s2) {
                const double diff = p[slot] - anchor;
                obj += 0.5 * diff * diff / s2;
                if (grad) (*grad)[slot] += diff / s2;
            };
            if (use_low) {
                add_gauss(r_idx++, anchor_low_log_var_, amp_s2);
                for (Eigen::Index k = 0; k < n_len; ++k) {
                    add_gauss(r_idx++, anchor_low_log_lengths_[k], len_s2);
                }
            }
            add_gauss(r_idx++, anchor_disc_log_var_, amp_s2);
            for (Eigen::Index k = 0; k < n_len; ++k) {
                add_gauss(r_idx++, anchor_disc_log_lengths_[k], len_s2);
            }
            return obj;
        });

    unpackParameters(theta);
    return fit();
}

void KennedyOHaganModel::predictScalar(const Eigen::MatrixXd& queries,
                                       Eigen::VectorXd& energy_mean,
                                       Eigen::VectorXd& energy_variance) const
{
    Eigen::MatrixXd grad_mean;
    Eigen::MatrixXd grad_var;
    predict(queries, energy_mean, energy_variance, grad_mean, grad_var);
}

void KennedyOHaganModel::predict(const Eigen::MatrixXd& queries,
                                 Eigen::VectorXd& energy_mean,
                                 Eigen::VectorXd& energy_variance,
                                 Eigen::MatrixXd& gradient_mean,
                                 Eigen::MatrixXd& gradient_variance) const
{
    if (!fitted_) {
        throw std::logic_error("Kennedy-O'Hagan model is not fitted");
    }
    if (queries.cols() != dim_ || !queries.allFinite()) {
        throw std::invalid_argument(
            "Kennedy-O'Hagan query matrix has invalid shape or values");
    }
    const Eigen::Index nq = queries.rows();
    if (nq == 0) {
        energy_mean.resize(0);
        energy_variance.resize(0);
        gradient_mean.resize(0, dim_);
        gradient_variance.resize(0, dim_);
        return;
    }

    const bool predict_grads = has_gradients_;
    const Eigen::Index mq = predict_grads ? nq * (1 + dim_) : nq;

    Eigen::MatrixXd cross;
    Eigen::VectorXd prior_diag(mq);

    if (decoupled_single_fidelity_) {
        cross = assembleRadialCovariance(
            config_.discrepancy_kernel, discrepancy_variance_,
            discrepancy_lengths_, x_high_, queries, predict_grads);
        const Eigen::MatrixXd k_qq = assembleRadialCovariance(
            config_.discrepancy_kernel, discrepancy_variance_,
            discrepancy_lengths_, queries, queries, predict_grads);
        prior_diag = k_qq.diagonal();
    } else {
        const Eigen::Index ml = y_low_.size();
        const Eigen::Index mh = y_high_.size();
        cross.resize(ml + mh, mq);
        cross.topRows(ml) =
            rho_ * assembleRadialCovariance(config_.low_kernel, low_variance_,
                                            low_lengths_, x_low_, queries,
                                            predict_grads);
        cross.bottomRows(mh) =
            (rho_ * rho_) * assembleRadialCovariance(
                                config_.low_kernel, low_variance_, low_lengths_,
                                x_high_, queries, predict_grads) +
            assembleRadialCovariance(
                config_.discrepancy_kernel, discrepancy_variance_,
                discrepancy_lengths_, x_high_, queries, predict_grads);
        const Eigen::MatrixXd k_qq_low = assembleRadialCovariance(
            config_.low_kernel, low_variance_, low_lengths_, queries, queries,
            predict_grads);
        const Eigen::MatrixXd k_qq_disc = assembleRadialCovariance(
            config_.discrepancy_kernel, discrepancy_variance_,
            discrepancy_lengths_, queries, queries, predict_grads);
        prior_diag = (rho_ * rho_) * k_qq_low.diagonal() + k_qq_disc.diagonal();
    }

    Eigen::VectorXd stacked_mean = cross.transpose() * alpha_;
    if (surface_mode_ && low_surface_) {
        stacked_mean += rho_ * evaluateSurfaceStacked(*low_surface_, queries,
                                                      predict_grads);
        stacked_mean.head(nq).array() += mu_delta_;
    } else {
        stacked_mean.head(nq).array() += rho_ * mu_low_ + mu_delta_;
    }

    const Eigen::VectorXd explained =
        gpr::linalg::forward_solve_mat_colwise_squared_norm(chol_factor_,
                                                            cross);
    const Eigen::VectorXd stacked_var = (prior_diag - explained).cwiseMax(0.0);

    energy_mean = stacked_mean.head(nq);
    energy_variance = stacked_var.head(nq);
    if (predict_grads) {
        gradient_mean.resize(nq, dim_);
        gradient_variance.resize(nq, dim_);
        for (Eigen::Index d = 0; d < dim_; ++d) {
            gradient_mean.col(d) = stacked_mean.segment(nq + d * nq, nq);
            gradient_variance.col(d) = stacked_var.segment(nq + d * nq, nq);
        }
    } else {
        gradient_mean = Eigen::MatrixXd::Zero(nq, dim_);
        gradient_variance = Eigen::MatrixXd::Zero(nq, dim_);
    }
}

PosteriorCommittee::PosteriorCommittee(ExpertMergeRule rule,
                                       std::vector<double> weights)
    : rule_(rule), weights_(std::move(weights))
{
}

void PosteriorCommittee::addExpert(
    std::shared_ptr<GaussianProcessRegression> expert)
{
    if (!expert) {
        throw std::invalid_argument("committee expert GP pointer is null");
    }
    experts_.push_back(std::move(expert));
}

void PosteriorCommittee::setWeights(std::vector<double> weights)
{
    weights_ = std::move(weights);
}

void PosteriorCommittee::predict(const Eigen::VectorXd& positions,
                                 double& energy, Eigen::VectorXd& gradient,
                                 double& energy_variance,
                                 Eigen::VectorXd& gradient_variance) const
{
    if (experts_.empty()) {
        throw std::logic_error("posterior committee has no expert models");
    }
    if (!weights_.empty() && weights_.size() != experts_.size()) {
        throw std::invalid_argument(
            "posterior committee weight count disagrees with expert count");
    }

    const Eigen::Index dim = positions.size();
    const std::size_t m_exp = experts_.size();

    std::vector<GaussianExpert> e_experts(m_exp);
    std::vector<std::vector<GaussianExpert>> g_experts(
        static_cast<std::size_t>(dim), std::vector<GaussianExpert>(m_exp));

    double prior_e_mean_sum = 0.0;
    double prior_e_var_max = 0.0;
    Eigen::VectorXd prior_g_mean_sum = Eigen::VectorXd::Zero(dim);
    Eigen::VectorXd prior_g_var_max = Eigen::VectorXd::Zero(dim);

    for (std::size_t m = 0; m < m_exp; ++m) {
        auto& gp = *experts_[m];
        Observation obs;
        obs.R = positions.transpose();
        gp.calculatePotentialDispatched(obs);
        Observation var_obs;
        var_obs.R = obs.R;
        gp.calculateVarianceDispatched(var_obs);

        const double eps = std::numeric_limits<double>::epsilon();
        const double scale = gp.outputScale();
        const double scale_sq = scale * scale;
        const double var_floor = eps * std::max(1.0, scale_sq);
        const double noise_var =
            std::max(var_floor, gp.likelihoodNoiseVariance());
        const double prior_pad = 1.0 + std::sqrt(eps);

        double ev = (var_obs.E.size() > 0 && std::isfinite(var_obs.E(0, 0)))
                        ? std::max(var_floor, var_obs.E(0, 0))
                        : noise_var;
        e_experts[m] = {obs.E(0, 0), ev};

        Eigen::VectorXd prior_diag = Sexpat(gp.getSexpAtCovarianceFunction())
                                         .jointEnergyGradientDiagonal(obs.R) *
                                     scale_sq;
        double p_e_mean = gp.outputMean();
        Eigen::VectorXd p_g_mean = Eigen::VectorXd::Zero(dim);
        double pm_e = 0.0;
        Eigen::VectorXd pm_g;
        gp.evaluatePriorMeanTargets(positions, pm_e, pm_g);
        p_e_mean += pm_e;
        if (pm_g.size() == dim) p_g_mean += pm_g;

        prior_e_mean_sum += p_e_mean;
        prior_e_var_max =
            std::max(prior_e_var_max,
                     std::max(ev * prior_pad, prior_diag[0] + noise_var));
        prior_g_mean_sum += p_g_mean;

        for (Eigen::Index d = 0; d < dim; ++d) {
            const double gv =
                (var_obs.G.cols() > d && std::isfinite(var_obs.G(0, d)))
                    ? std::max(var_floor, var_obs.G(0, d))
                    : noise_var;
            g_experts[static_cast<std::size_t>(d)][m] = {obs.G(0, d), gv};
            prior_g_var_max[d] = std::max(
                prior_g_var_max[d],
                std::max(gv * prior_pad, prior_diag[1 + d] + noise_var));
        }
    }

    const double min_prior_var = std::numeric_limits<double>::epsilon();
    const GaussianExpert e_prior{prior_e_mean_sum / static_cast<double>(m_exp),
                                 std::max(min_prior_var, prior_e_var_max)};

    auto merge_one = [&](const std::vector<GaussianExpert>& channel_experts,
                         GaussianExpert channel_prior) -> ExpertPrediction {
        switch (rule_) {
            case ExpertMergeRule::PoE:
                return productOfExperts(channel_experts);
            case ExpertMergeRule::GPoE: {
                const auto w =
                    weights_.empty()
                        ? differentialEntropyWeights(
                              channel_experts, channel_prior.variance, true)
                        : weights_;
                return generalizedProductOfExperts(channel_experts, w);
            }
            case ExpertMergeRule::BCM:
                return bayesianCommitteeMachine(channel_experts, channel_prior);
            case ExpertMergeRule::RBCM:
            default:
                return robustBayesianCommitteeMachine(channel_experts,
                                                      channel_prior, weights_);
        }
    };

    const ExpertPrediction merged_e = merge_one(e_experts, e_prior);
    energy = merged_e.mean;
    energy_variance = merged_e.variance;

    gradient.resize(dim);
    gradient_variance.resize(dim);
    for (Eigen::Index d = 0; d < dim; ++d) {
        const GaussianExpert g_prior{
            prior_g_mean_sum[d] / static_cast<double>(m_exp),
            std::max(min_prior_var, prior_g_var_max[d])};
        const ExpertPrediction merged_g =
            merge_one(g_experts[static_cast<std::size_t>(d)], g_prior);
        gradient[d] = merged_g.mean;
        gradient_variance[d] = merged_g.variance;
    }
}

Eigen::VectorXd PosteriorCommittee::learnWeights(
    const Observation& calibration_data)
{
    if (experts_.empty() || calibration_data.R.rows() <= 0) {
        throw std::invalid_argument(
            "committee weight learning requires experts and calibration rows");
    }
    const Eigen::Index n_rows = calibration_data.R.rows();
    const Eigen::Index dim = calibration_data.R.cols();
    const bool use_grads =
        calibration_data.G.rows() == n_rows && calibration_data.G.cols() == dim;
    const Eigen::Index n_targets =
        n_rows * (1 + (use_grads ? dim : Eigen::Index{0}));
    const Eigen::Index m_exp = static_cast<Eigen::Index>(experts_.size());

    Eigen::VectorXd targets(n_targets);
    Eigen::MatrixXd means(n_targets, m_exp);
    Eigen::MatrixXd vars(n_targets, m_exp);

    for (Eigen::Index i = 0; i < n_rows; ++i) {
        targets[i] = calibration_data.E(i);
        if (use_grads) {
            for (Eigen::Index d = 0; d < dim; ++d) {
                targets[n_rows + d * n_rows + i] = calibration_data.G(i, d);
            }
        }
    }

    for (Eigen::Index m = 0; m < m_exp; ++m) {
        auto& gp = *experts_[static_cast<std::size_t>(m)];
        for (Eigen::Index i = 0; i < n_rows; ++i) {
            Observation obs;
            obs.R = calibration_data.R.row(i);
            gp.calculatePotentialDispatched(obs);
            Observation var_obs;
            var_obs.R = obs.R;
            gp.calculateVarianceDispatched(var_obs);
            const double floor_v =
                std::max(std::numeric_limits<double>::epsilon(),
                         gp.likelihoodNoiseVariance());
            means(i, m) = obs.E(0, 0);
            vars(i, m) = (var_obs.E.size() > 0 && var_obs.E(0, 0) > 0.0)
                             ? var_obs.E(0, 0)
                             : floor_v;
            if (use_grads) {
                for (Eigen::Index d = 0; d < dim; ++d) {
                    const Eigen::Index row_idx = n_rows + d * n_rows + i;
                    means(row_idx, m) = obs.G(0, d);
                    vars(row_idx, m) =
                        (var_obs.G.cols() > d && var_obs.G(0, d) > 0.0)
                            ? var_obs.G(0, d)
                            : floor_v;
                }
            }
        }
    }

    const Eigen::VectorXd w = learnExpertWeights(targets, means, vars);
    weights_.assign(w.data(), w.data() + w.size());
    return w;
}

pot::PotentialWrapper PosteriorCommittee::asPotentialWrapper(
    const AtomsConfiguration& configuration) const
{
    priors::PriorPairFrame frame(configuration);
    const PosteriorCommittee copy = *this;
    return pot::PotentialWrapper::from_force_with_uncertainty(
        [copy, frame = std::move(frame)](
            long N, const double* R, const int*, double* F, double* U,
            double* energy_noise_rms, double* force_noise_rms, const double*) {
            const Eigen::Index moving =
                static_cast<Eigen::Index>(frame.moving_numbers.size());
            const Eigen::Index total =
                moving + static_cast<Eigen::Index>(frame.fixed_numbers.size());
            if (N != total || moving <= 0) {
                throw std::invalid_argument(
                    "committee PotentialWrapper atom count disagrees");
            }
            Eigen::VectorXd mov_pos(3 * moving);
            for (Eigen::Index i = 0; i < 3 * moving; ++i)
                mov_pos[i] = R[i];

            double energy = 0.0;
            double e_var = 0.0;
            Eigen::VectorXd grad;
            Eigen::VectorXd g_var;
            copy.predict(mov_pos, energy, grad, e_var, g_var);

            if (U) *U = energy;
            if (F) {
                std::fill_n(F, 3 * N, 0.0);
                for (Eigen::Index i = 0; i < 3 * moving; ++i)
                    F[i] = -grad[i];
            }
            if (energy_noise_rms) {
                *energy_noise_rms = std::sqrt(std::max(0.0, e_var));
            }
            if (force_noise_rms) {
                *force_noise_rms =
                    g_var.size() > 0
                        ? std::sqrt(std::max(0.0, g_var.maxCoeff()))
                        : 0.0;
            }
        });
}

std::shared_ptr<const priors::SurfacePriorMean> PriorExpr::surfaceMean(
    const AtomsConfiguration& atoms) const
{
    if (kind_ != Kind::Surface) return nullptr;
    if (backend_.empty()) return surface_;
    return priors::PriorMean::rgpot(backend_, atoms, rho_).get();
}

void PriorExpr::apply(GaussianProcessRegression& gp) const
{
    switch (kind_) {
        case Kind::ProductOfExperts:
        case Kind::GeneralizedProductOfExperts:
        case Kind::BayesianCommittee:
        case Kind::RobustBayesianCommittee:
            throw UnsupportedPriorError(
                "an expert merge combines several GPs; build a "
                "PosteriorCommittee "
                "or call mergeExperts instead of applying it to one GP");
        case Kind::MultiFidelity:
            throw UnsupportedPriorError(
                "a multi-fidelity prior is fitted as a KennedyOHaganModel, not "
                "applied to one GP");
        case Kind::Carry:
            throw UnsupportedPriorError(
                "carry needs Prior::carryPosterior().apply(dimer, band)");
        case Kind::Zero:
        case Kind::Surface:
        case Kind::Hierarchical:
            break;
    }

    if (kernel_) {
        const auto dimension =
            static_cast<Eigen::Index>(3 * gp.getSexpAtCovarianceFunction()
                                              .getConfInfo()
                                              .atoms_mov.type.size());
        if (dimension <= 0) {
            throw std::invalid_argument(
                "a prior kernel needs an initialized GP with moving atoms");
        }
        const bool fits = kernel_.inputDimension() >= 0
                              ? kernel_.inputDimension() == dimension
                              : kernel_.minInputDimension() <= dimension;
        if (!fits) {
            throw std::invalid_argument(
                "prior kernel input dimension differs from the moving-atom "
                "Cartesian dimension of the GP");
        }
    }

    // Applying a prior replaces every part of the previous one.
    gp.setSurfacePriorMean(surfaceMean(gp.getAtomsConfig()));
    gp.clearHierarchicalPrior();
    if (kind_ == Kind::Hierarchical) gp.setHierarchicalPrior(mu_log_, s2_log_);
    gp.setPriorKernel(kernel_ ? kernel_.get() : nullptr);
}

void PriorExpr::apply(atmd::AtomicDimer& dimer,
                      GaussianProcessRegression& band) const
{
    if (kind_ != Kind::Carry) {
        throw std::invalid_argument(
            "only a carry-posterior prior borrows the band model");
    }
    dimer.attachExternalGP(&band);
}

PriorExpr Prior::zero()
{
    return PriorExpr{};
}

PriorExpr Prior::constantMean(double value)
{
    return mean(priors::PriorMean::constant(value));
}

PriorExpr Prior::linearMean(Eigen::VectorXd slope, double intercept)
{
    return mean(priors::PriorMean::linear(std::move(slope), intercept));
}

PriorExpr Prior::mean(RgpotLjTag)
{
    return mean(std::string("lj"), 1.0);
}

PriorExpr Prior::mean(RgpotEamAlTag)
{
    return mean(std::string("eam_al"), 1.0);
}

PriorExpr Prior::mean(const std::string& rgpot_backend, double scale)
{
    if (rgpot_backend.empty()) {
        throw std::invalid_argument("rgpot backend name is empty");
    }
    if (!std::isfinite(scale)) {
        throw std::invalid_argument("rgpot prior scale must be finite");
    }
    PriorExpr prior;
    prior.kind_ = PriorExpr::Kind::Surface;
    prior.backend_ = rgpot_backend;
    prior.rho_ = scale;
    return prior;
}

PriorExpr Prior::mean(std::shared_ptr<const priors::SurfacePriorMean> surface)
{
    if (!surface) throw std::invalid_argument("prior mean surface is empty");
    PriorExpr prior;
    prior.kind_ = PriorExpr::Kind::Surface;
    prior.surface_ = std::move(surface);
    return prior;
}

PriorExpr Prior::mean(const priors::PriorMeanExpr& surface)
{
    return mean(surface.get());
}

PriorExpr Prior::multifidelity(double rho, KernelExpr low, KernelExpr delta)
{
    PriorExpr prior;
    prior.kind_ = PriorExpr::Kind::MultiFidelity;
    prior.rho_ = rho;
    prior.koh_ =
        std::make_shared<KennedyOHagan>(rho, std::move(low), std::move(delta));
    return prior;
}

PriorExpr Prior::productOfExperts()
{
    PriorExpr prior;
    prior.kind_ = PriorExpr::Kind::ProductOfExperts;
    return prior;
}

PriorExpr Prior::generalizedProductOfExperts(std::vector<double> beta)
{
    if (beta.empty()) {
        throw std::invalid_argument(
            "generalized product of experts has no weights");
    }
    PriorExpr prior;
    prior.kind_ = PriorExpr::Kind::GeneralizedProductOfExperts;
    prior.beta_ = std::move(beta);
    return prior;
}

PriorExpr Prior::bayesianCommittee()
{
    PriorExpr prior;
    prior.kind_ = PriorExpr::Kind::BayesianCommittee;
    return prior;
}

PriorExpr Prior::robustBayesianCommittee(std::vector<double> beta)
{
    PriorExpr prior;
    prior.kind_ = PriorExpr::Kind::RobustBayesianCommittee;
    prior.beta_ = std::move(beta);
    return prior;
}

PriorExpr Prior::hierarchical(Eigen::VectorXd mu_log, double s2_log)
{
    if (mu_log.size() == 0 || !mu_log.allFinite() || !(s2_log > 0.0) ||
        !std::isfinite(s2_log)) {
        throw std::invalid_argument("hierarchical hyperprior is not usable");
    }
    PriorExpr prior;
    prior.kind_ = PriorExpr::Kind::Hierarchical;
    prior.mu_log_ = std::move(mu_log);
    prior.s2_log_ = s2_log;
    return prior;
}

PriorExpr Prior::carryPosterior()
{
    PriorExpr prior;
    prior.kind_ = PriorExpr::Kind::Carry;
    return prior;
}

PriorExpr operator+(const PriorExpr& prior, const KernelExpr& kernel)
{
    if (!kernel) throw std::invalid_argument("prior kernel is empty");
    PriorExpr sum = prior;
    sum.kernel_ = prior.kernel_ ? prior.kernel_ + kernel : kernel;
    return sum;
}

void applyPriorMerge(std::string_view name, GaussianProcessRegression& gp)
{
    if (name.empty() || name == "off") {
        Prior::zero().apply(gp);
        return;
    }
    if (name == "physics-lj") {
        Prior::mean(rgpot_lj).apply(gp);
        return;
    }
    if (name == "physics-eam") {
        Prior::mean(rgpot_eam_al).apply(gp);
        return;
    }
    if (name == "physics-morse") {
        Prior::mean(std::string("morse")).apply(gp);
        return;
    }
    if (name == "physics-zbl") {
        Prior::mean(std::string("zbl")).apply(gp);
        return;
    }
    if (name.rfind("physics:", 0) == 0 && name.size() > 8) {
        Prior::mean(std::string(name.substr(8))).apply(gp);
        return;
    }
    if (name == "poe" || name == "gpoe" || name == "bcm" || name == "rbcm") {
        throw UnsupportedPriorError(
            "expert merges combine several GPs and are not a prior merge of "
            "one model");
    }
    if (name == "hierarchical") {
        throw std::invalid_argument(
            "hierarchical prior merge needs Prior::hierarchical(mu, s2); "
            "MAP, LOO and INLA stay with the hyperparameter estimator");
    }
    if (name == "carry") {
        throw std::invalid_argument(
            "carry needs Prior::carryPosterior().apply(dimer, band)");
    }
    throw std::invalid_argument("unknown prior merge");
}

}  // namespace gpr
