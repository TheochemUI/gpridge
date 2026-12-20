// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// INLA (Integrated Nested Laplace Approximation) hyperparameter
// optimisation. Three methods that bracket the log-box, find the
// posterior mode under the bracket, and run the full optimization
// loop with the INLA-specific stopping criteria.

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../../prior/CovalentBondPrior.h"
#include "../GaussianProcessRegression.h"
#include "../LaplaceINLA.h"
#include "../MapObjective.h"
#include "../laplace/ScopedKernelState.h"
#include "Helpers.h"

#if defined(__has_include)
#if !__has_include(<rgmin.h>)
#error "gpridge requires rgmin include/rgmin.h"
#endif
#endif
#include <rgmin.h>

#include <rgmin/optimize.hpp>

#include "../RgminAbi.h"
#include "../RgminObjective.h"

namespace gpr {

using detail::inlaClipToLogBox;

namespace {

inline double* destTensorData(DLManagedTensorVersioned* t)
{
    return reinterpret_cast<double*>(
        static_cast<uint8_t*>(t->dl_tensor.data) +
        static_cast<std::size_t>(t->dl_tensor.byte_offset));
}

struct InlaDestCtx {
    GaussianProcessRegression* gp = nullptr;
    const EigenMatrix* x = nullptr;
    const Eigen::VectorXd* x_ind = nullptr;
    const Eigen::VectorXd* y = nullptr;
    const TrainingKernelGeometry* geom = nullptr;
    int p = 0;
    Eigen::VectorXd cached_theta;
    Eigen::VectorXd cached_grad;
    Eigen::MatrixXd cached_hessian;
    double cached_energy = 0.0;
    bool cache_ok = false;
    bool factor_ok = false;
    bool hessian_ok = false;
    funcmin::RgminCallbackFailure failure;

    void evalAt(const Eigen::VectorXd& theta)
    {
        if (gp != nullptr && gp->wallClockLimitReached())
            throw WallClockLimitReached{};
        if (cache_ok && cached_theta.size() == theta.size() &&
            (cached_theta - theta).lpNorm<Eigen::Infinity>() == 0.0) {
            return;
        }
        cache_ok = false;
        factor_ok = false;
        cached_theta = theta;
        cached_grad.resize(theta.size());
        cached_energy = 0.0;
        hessian_ok = false;
        EnergyAndGradient eg(cached_energy, cached_grad);
        if (geom != nullptr) {
            gp->evaluateEnergyAndGradientFromGeometry(theta, *geom, *x, *x_ind,
                                                      *y, eg);
        } else {
            gp->evaluateEnergyAndGradient(theta, *x, *x_ind, *y, eg);
        }
        cached_grad = eg.gradient;
        cache_ok = true;
        factor_ok =
            std::isfinite(cached_energy) && gp->isDecomposedSuccessfully() &&
            cached_grad.size() == theta.size() && cached_grad.allFinite();
    }
};

rgmin_status_t inlaEvalGrad(void* user, const DLManagedTensorVersioned* x,
                            double* value_out,
                            DLManagedTensorVersioned* grad_out) noexcept
{
    auto* ctx = static_cast<InlaDestCtx*>(user);
    auto gout = funcmin::tensorToVec(grad_out);
    *value_out = std::numeric_limits<double>::infinity();
    gout.setConstant(std::numeric_limits<double>::quiet_NaN());
    return ctx->failure.invoke("INLA objective", [&] {
        ctx->evalAt(funcmin::tensorToVec(x));
        if (!ctx->factor_ok) return RGMIN_SUCCESS;
        *value_out = ctx->cached_energy;
        gout = ctx->cached_grad;
        return RGMIN_SUCCESS;
    });
}

rgmin_status_t inlaHess(void* user, const DLManagedTensorVersioned* x,
                        DLManagedTensorVersioned* hess_out) noexcept
{
    auto* ctx = static_cast<InlaDestCtx*>(user);
    Eigen::Map<
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
        hout(destTensorData(hess_out), ctx->p, ctx->p);
    hout.setConstant(std::numeric_limits<double>::quiet_NaN());
    return ctx->failure.invoke("INLA Hessian", [&] {
        ctx->evalAt(funcmin::tensorToVec(x));
        Eigen::MatrixXd H;
        const bool assembled = ctx->factor_ok &&
                               ctx->gp->assembleExactHessian(
                                   *ctx->x_ind, *ctx->x, *ctx->y, ctx->p, H) &&
                               H.rows() == ctx->p && H.cols() == ctx->p &&
                               H.allFinite();
        if (assembled) {
            ctx->cached_hessian = H;
            ctx->hessian_ok = true;
        } else {
            H = Eigen::MatrixXd::Identity(ctx->p, ctx->p);
            ctx->hessian_ok = false;
        }
        hout = H;
        return RGMIN_SUCCESS;
    });
}

}  // namespace

double GaussianProcessRegression::inlaMinimumLengthScale(double range_x) const
{
    double floor = std::max(1.0e-6, range_x * 1.0e-3);
    if (!ls_seed_chemical_floor_ || !std::isfinite(floor)) return floor;
    const priors::CovalentBondPrior bond_prior(atoms_config);
    const Eigen::VectorXd chemical =
        bond_prior.lengthScalePerPairtype().cwiseInverse();
    double covalent = 0.0;
    for (Eigen::Index k = 0; k < chemical.size(); ++k) {
        if (!std::isfinite(chemical(k)) || !(chemical(k) > 0.0)) continue;
        covalent =
            covalent == 0.0 ? chemical(k) : std::min(covalent, chemical(k));
    }
    if (covalent > 0.0) floor = std::max(floor, covalent);
    return floor;
}

// The ceiling on log(magnSigma2) the MAP objective places over the same
// targets: log(100 v), v the larger of the robust energy variance and the
// force-implied variance (MapObjective.h). A fixed ceiling holds the fitted
// amplitude below what the targets need wherever they span more than it
// allows, and the fit then shortens every length scale to reach the forces.
double GaussianProcessRegression::inlaMaxLogMagnSigma2(
    const EigenMatrix& x, const Eigen::VectorXd& y,
    const Eigen::VectorXd& theta_seed) const
{
    const Eigen::Index columns = x.cols();
    Eigen::Index energies = columns > 0 ? y.size() / columns : 0;
    if (!(energies > 0 && energies < y.size() &&
          energies * columns == y.size()))
        energies = y.size();
    const Eigen::Index covariance_parameters =
        hasTrailingLikelihoodNoiseParameter(theta_seed) ? theta_seed.size() - 1
                                                        : theta_seed.size();
    return funcmin::mapMaxLogMagnSigma2(funcmin::mapRobustSignalVarianceAnchor(
        x, energies, y, theta_seed.head(covariance_parameters)));
}

void GaussianProcessRegression::calculateInlaModeLogBounds(
    const Eigen::VectorXd& theta_seed, const double min_lengthscale,
    const double max_log_magn_sigma2, Eigen::VectorXd& lower,
    Eigen::VectorXd& upper) const
{
    lower.resize(0);
    upper.resize(0);
    if (theta_seed.size() == 0 || sexpat_cov_func == nullptr) return;

    lower.resize(theta_seed.size());
    upper.resize(theta_seed.size());

    const PriorBase amplitude_prior =
        sexpat_cov_func->getPriorParametersSqrtt();
    const double amplitude_scale2 =
        (amplitude_prior.getS2() > 0.0) ? amplitude_prior.getS2() : 1.0;
    lower(0) = std::log(std::max(1.0e-12, 1.0e-6 * amplitude_scale2));
    upper(0) = max_log_magn_sigma2;
    if (lower(0) >= upper(0)) lower(0) = upper(0) - std::log(1.0e6);

    const PriorBase length_prior =
        sexpat_cov_func->getPriorParametersGaussian();
    const double prior_length_scale =
        (length_prior.getS2() > 0.0) ? std::sqrt(length_prior.getS2()) : 1.0;
    const double length_center = std::abs(length_prior.getMu());
    const double lower_length = std::max(1.0e-6, min_lengthscale);
    const double upper_length =
        std::max({10.0 * lower_length,
                  length_center + 30.0 * prior_length_scale, 1.0e-2});

    const bool has_noise = hasTrailingLikelihoodNoiseParameter(theta_seed);
    const Eigen::Index length_end =
        has_noise ? theta_seed.size() - 1 : theta_seed.size();
    for (Eigen::Index i = 1; i < length_end; ++i) {
        lower(i) = std::log(lower_length);
        upper(i) = std::log(upper_length);
        if (lower(i) >= upper(i)) lower(i) = upper(i) - std::log(1.0e6);
    }

    if (has_noise) {
        const Eigen::Index noise_idx = theta_seed.size() - 1;
        const double seed_noise = std::exp(theta_seed(noise_idx));
        const double lower_noise =
            std::max(1.0e-12, std::min(seed_noise * 1.0e-4, 1.0e-8));
        const double upper_noise =
            std::max({1.0e-2, seed_noise * 1.0e4, lower_noise * 1.0e6});
        lower(noise_idx) = std::log(lower_noise);
        upper(noise_idx) = std::log(upper_noise);
        if (lower(noise_idx) >= upper(noise_idx)) {
            lower(noise_idx) = upper(noise_idx) - std::log(1.0e6);
        }
    }
}

bool GaussianProcessRegression::computeInlaPosteriorMode(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    const Eigen::VectorXd& y, Eigen::VectorXd& theta_mode,
    const TrainingKernelGeometry* training_geom)
{
    theta_mode.resize(0);
    if (wallClockLimitReached()) return false;
    last_inla_iterations_ = 0;
    last_inla_met_gradient_tolerance_ = false;
    last_inla_exhausted_step_cap_ = false;
    if (sexpat_cov_func == nullptr || y.rows() != x.rows()) return false;

    laplace::ScopedKernelState kernel_guard(*sexpat_cov_func, sigma2,
                                            lik_gaussian.get());
    Eigen::VectorXd theta_seed = packInlaHyperparameters();
    if (theta_seed.size() == 0 || !theta_seed.allFinite()) return false;

    aux::Distance distance;
    FieldMatrixd unit_lengthscale(1, 1);
    unit_lengthscale.setConstant(1.0);
    const double range_x = distance.range_at(x, atoms_config, unit_lengthscale);
    const double min_lengthscale = inlaMinimumLengthScale(range_x);
    Eigen::VectorXd lower;
    Eigen::VectorXd upper;
    calculateInlaModeLogBounds(theta_seed, min_lengthscale * 1.05,
                               inlaMaxLogMagnSigma2(x, y, theta_seed), lower,
                               upper);
    const int p = static_cast<int>(theta_seed.size());
    if (lower.size() != p || upper.size() != p) return false;

    auto clip_to_bounds = [&](const Eigen::VectorXd& theta) {
        return inlaClipToLogBox(theta, lower, upper);
    };

    // Warm-start from the last successful mode. Newton/RFO rebuilds H
    // each step.
    const bool can_warm_start = inla_warm_valid_ &&
                                inla_warm_theta_.size() == p &&
                                inla_warm_theta_.allFinite();
    Eigen::VectorXd theta =
        clip_to_bounds(can_warm_start ? inla_warm_theta_ : theta_seed);
    if (theta.size() != p || !theta.allFinite()) return false;
    if (can_warm_start) {
        ++inla_warm_start_hits_for_testing_;
    } else {
        ++inla_warm_start_misses_for_testing_;
    }

    constexpr int kMaxIterations = 10;
    constexpr double kGradientTolerance = 1.0e-4;
    constexpr double kTrustRadius = 3.0;

    std::vector<double> wbuf(static_cast<std::size_t>(p));
    Eigen::Map<Eigen::VectorXd>(wbuf.data(), p) = theta;
    ::gpr::rgmin_abi::requireCompatibleLibrary();
    const funcmin::RgminTensorHandle xt(
        rgmin_tensor_borrow_cpu_f64(wbuf.data(), wbuf.size()));
    if (!xt) return false;

    InlaDestCtx ctx;
    ctx.gp = this;
    ctx.x = &x;
    ctx.x_ind = &x_ind;
    ctx.y = &y;
    ctx.geom = training_geom;
    ctx.p = p;

    rgmin::Control ctrl;
    ctrl.maxiter = static_cast<std::size_t>(kMaxIterations);
    ctrl.gtol = kGradientTolerance;
    ctrl.istep = 1.0;
    ctrl.memory = 0;
    // Hyperparameters, not atoms: no step cap of any kind.
    ctrl.maxmove = -1.0;

    Eigen::VectorXd best_theta = theta;
    double best_phi = std::numeric_limits<double>::infinity();
    Eigen::MatrixXd inverse_hessian = Eigen::MatrixXd::Identity(p, p);
    ctx.failure.invoke("INLA initial objective", [&] {
        ctx.evalAt(theta);
        return RGMIN_SUCCESS;
    });
    if (ctx.failure.failed() || !ctx.factor_ok) {
        ctx.failure.report();
        return false;
    }
    best_phi = ctx.cached_energy;
    try {
        rgmin::Solver session(rgmin::Method::Rfo, ctrl,
                              static_cast<std::size_t>(p));
        session.set_accept(RGMIN_ACCEPT_ENERGY);
        if (session.set_highs(true) != 0 ||
            session.set_box(lower.data(), upper.data(),
                            static_cast<std::size_t>(p)) != 0) {
            return false;
        }
        session.set_trust(kTrustRadius);

        rgmin::Report report{};
        for (int iter = 0; iter < kMaxIterations; ++iter) {
            if (wallClockLimitReached()) return false;
            last_inla_iterations_ = static_cast<std::size_t>(iter + 1);
            report =
                session.step_hess_fg(&inlaEvalGrad, &inlaHess, &ctx, xt.get());
            if (ctx.failure.failed()) {
                ctx.failure.report();
                return false;
            }
            Eigen::Map<const Eigen::VectorXd> walked(wbuf.data(), p);
            if (walked.size() == p && walked.allFinite() &&
                std::isfinite(report.value) && report.value < best_phi) {
                best_phi = report.value;
                best_theta = walked;
            }
            if (std::isfinite(report.grad_norm) &&
                std::isfinite(report.value) &&
                report.grad_norm <=
                    kGradientTolerance * (1.0 + std::abs(report.value))) {
                last_inla_met_gradient_tolerance_ = true;
                break;
            }
        }
        last_inla_exhausted_step_cap_ =
            !last_inla_met_gradient_tolerance_ &&
            last_inla_iterations_ == static_cast<std::size_t>(kMaxIterations);
    } catch (...) {
        ctx.failure.report();
        return false;
    }
    // dest set_box owns the log-box. A walk that leaves it is a dest
    // failure, not a reason to clip the iterate after the fact.
    if (best_theta.size() != p || !best_theta.allFinite()) {
        return false;
    }
    for (int i = 0; i < p; ++i) {
        if (best_theta(i) < lower(i) - 1.0e-12 ||
            best_theta(i) > upper(i) + 1.0e-12) {
            return false;
        }
    }

    if (!std::isfinite(best_phi) || best_theta.size() != p ||
        !best_theta.allFinite()) {
        return false;
    }

    setParameters(best_theta);
    const double phi_mode = evaluateEnergy(x, x_ind, y);
    if (!std::isfinite(phi_mode) || !is_decomposed_succesfully) {
        return false;
    }
    theta_mode = best_theta;
    if (retain_fitted_hyperparameter_density_) {
        funcmin::MapObjectiveConfig density_config;
        density_config.barrier_strength = 0.0;
        density_config.weight_mode = MapPriorWeightMode::Annealed;
        density_config.parameter_lower = lower;
        density_config.parameter_upper = upper;
        const Eigen::Index configurations = (x_ind.array() == 0.0).count();
        const Eigen::Index dimensions =
            static_cast<Eigen::Index>(x_ind.maxCoeff());
        Coord fit_positions;
        if (dimensions > 0 && dimensions <= x.cols())
            fit_positions = x.topLeftCorner(configurations, dimensions);
        captureFittedHyperparameterDensity(fit_positions, y, theta_mode,
                                           density_config, 1.0, false);
    }
    if (best_theta.size() == p && best_theta.allFinite() &&
        inverse_hessian.rows() == p && inverse_hessian.cols() == p &&
        inverse_hessian.allFinite()) {
        inla_warm_theta_ = best_theta;
        inla_warm_inverse_hessian_ = inverse_hessian;
        inla_warm_valid_ = true;
    }
    return true;
}

void GaussianProcessRegression::optimizeLaplaceINLA(
    const Observation& observation)
{
    failedOptimizer = false;
    const Eigen::VectorXd fallback_parameters = packInlaHyperparameters();
    if (wallClockLimitReached()) {
        failedOptimizer = true;
        last_fit_stop_reason_ = "wall-clock limit";
        return;
    }

    Observation optimization_observation =
        selectOptimizationSubset(observation);

    aux::AuxiliaryFunctionality aux_func;
    EigenMatrix opt_R_matrix;
    Eigen::VectorXd opt_R_indices;
    Eigen::VectorXd opt_energy_and_gradient;
    aux_func.assembleMatrixOfRepetitiveCoordinates(optimization_observation.R,
                                                   opt_R_matrix, opt_R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(optimization_observation,
                                                 opt_energy_and_gradient);
    subtractPriorMeanFromTargets(optimization_observation.R,
                                 optimization_observation.E.size(),
                                 opt_energy_and_gradient);
    standardizeTargets(opt_energy_and_gradient,
                       optimization_observation.E.size());

    // The dest Newton/RFO mode-finder (computeInlaPosteriorMode) walks
    // through NLML + Hessian evaluations per outer dimer iter on the
    // optimisation subset. Each evaluateEnergy rebuilds the training
    // covariance matrix; without a distance cache, every rebuild
    // recomputes the per-pair inverse distances even though the subset
    // coordinates are fixed across the inner loop. Mirror the SCG
    // path's cacheDistances / clearDistanceCache discipline (see
    // performHyperparameterOptimization in Optimize.cpp) so the inner
    // NLML evals hit the dist_calculator_ cache. Only the
    // hyperparameters change between inner iters; positions are
    // constant. RgminScg is the SCG waist.
    if (sexpat_cov_func != nullptr) {
        sexpat_cov_func->cacheDistances(optimization_observation.R,
                                        optimization_observation.R);
    }

    // Build the same per-outer-iter geometry handle the SCG driver uses
    // (Optimize.cpp). The INLA dest Newton/RFO mode finder also evaluates
    // the marginal log likelihood + gradient + Hessian at fixed training
    // inputs, so the K-assembly and dK/dtheta geometry path applies.
    TrainingKernelGeometry inla_geom;
    const bool inla_geom_ready =
        canUseTrainingGeometryObjective() &&
        prepareTrainingKernelGeometry(opt_R_matrix, opt_R_indices, inla_geom);
    const TrainingKernelGeometry* inla_geom_ptr =
        inla_geom_ready ? &inla_geom : nullptr;

    Eigen::VectorXd theta_mode;
    const bool mode_ok = computeInlaPosteriorMode(opt_R_matrix, opt_R_indices,
                                                  opt_energy_and_gradient,
                                                  theta_mode, inla_geom_ptr);

    if (sexpat_cov_func != nullptr) {
        sexpat_cov_func->clearDistanceCache();
    }

    // The public iteration count and stop reason describe this mode search.
    // A previous rgmin budget must not stay attached to the INLA point.
    // "budget" is the step cap without the gradient test; "library" is that
    // test, or a search that failed before the cap.
    const auto publishInlaStop = [&](bool failed) {
        failedOptimizer = failed;
        last_fit_iterations_ = static_cast<int>(last_inla_iterations_);
        last_fit_restarts_ = 0;
        last_scg_exhausted_iteration_budget_ = last_inla_exhausted_step_cap_;
        last_fit_stop_reason_ =
            last_inla_exhausted_step_cap_ ? "budget" : "library";
    };

    if (!mode_ok) {
        failedOptimizer = true;
        setParameters(fallback_parameters);
        if (wallClockLimitReached()) {
            last_fit_stop_reason_ = "wall-clock limit";
            is_decomposed_succesfully = false;
            updateModelWithFullData(observation);
            return;
        }
        publishInlaStop(true);
        updateModelWithFullData(observation);
        return;
    }

    setParameters(theta_mode);
    if (wallClockLimitReached()) {
        failedOptimizer = true;
        last_fit_stop_reason_ = "wall-clock limit";
        setParameters(fallback_parameters);
        is_decomposed_succesfully = false;
        updateModelWithFullData(observation);
        return;
    }
    updateModelWithFullData(observation);
    if (!is_decomposed_succesfully) {
        setParameters(fallback_parameters);
        updateModelWithFullData(observation);
        publishInlaStop(true);
        return;
    }
    publishInlaStop(false);
}

}  // namespace gpr
