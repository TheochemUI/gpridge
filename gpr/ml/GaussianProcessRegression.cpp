// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/*
 * GaussianProcessRegression.cpp
 *
 *  Created on: 3 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "GaussianProcessRegression.h"

#include <cstdio>

#include "../numerics/PortableMath.h"
#include "../prior/PotentialPriorMean.h"
#include "../prior/PriorMeanHessian.h"
#include "AtomicInducingPosterior.h"
#include "HyperparameterDomain.h"
#include "PhaseTimers.h"
#include "gp/ScalapackState.h"

#ifdef GPR_PREDICT_VIA_PCG
#include "../linalg/IterativeSolver.h"
#endif

#include "../covariance_functions/GeodesicCovarianceEvidence.h"
#include "../covariance_functions/GeodesicHeatEnergyForceKernel.h"
#include "BayesianModelAveraging.h"
#include "FactorizedLikelihood.h"
#include "JointObservation.h"
#include "LaplaceINLA.h"
#include "NoiseGridSearch.h"
#include "gp/Helpers.h"
#include "gp/KernelGeometryIdentity.h"
#include "gp/LaplacePosteriorTypes.h"
#include "gp/OptimizerState.h"
#include "gpr/Enums.h"
#include "gpr/auxiliary/AdditionalFunctionality.h"
#include "gpr/auxiliary/MinImage.h"
#include "gpr/linalg/Backend.h"
#include "gpr/linalg/CusolverEigh.h"
#include "gpr/linalg/CutlassGemm.h"
#include "gpr/linalg/KernelInverse.h"
#include "gpr/linalg/MpiContext.h"
#include "gpr/linalg/ProbeExecutor.h"
#include "gpr/prior/CovalentBondPrior.h"
#include "gpr/prior/PriorScale.h"
#include "laplace/ScopedKernelState.h"
#include "laplace/SliceSampler.h"
#include "laplace/SteinVariational.h"
#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>

#include "gpr/linalg/DistributedState.h"
#endif

#define EIGEN_NO_DEBUG
#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <vector>

#include "../../backend/DistributionFunctions.h"
#include "../../managers/io/ErrorManager.h"
#include "../auxiliary/InverseDistanceDescriptor.h"

namespace gpr {

void GaussianProcessRegression::configureDistributedTrainingGrid() noexcept
{
#ifdef GPR_LINALG_SCALAPACK
    // The training paths pass the observation stride to initialize; it
    // describes the derivative layout. SLATE and the reproducible tile
    // kernels compute on the automatic computation tile unless the caller
    // chooses a block, and the ScaLAPACK library routines keep the stride.
    backend().distributed().configure(scalapack_block_size_, scalapack_nprow_,
                                      /*computation_tile=*/true);
#endif
}

using namespace detail;

// Definitions of LaplacePosteriorStamp, LaplacePosteriorSignature,
// LaplacePosteriorState, and SliceLaplaceState live in
// gp/LaplacePosteriorTypes.h (included above).

GaussianProcessRegression::GaussianProcessRegression()
    : scalapack_state_(std::make_unique<DistributedFactorState>()),
      optimizer_state_(std::make_unique<OptimizerState>()),
      backend_context_(std::make_shared<linalg::BackendContext>())
{
    hssvd_basis_ = StableBasisND(backend_context_);
    sigma2 = 1e-7;
    jitter_sigma2 = 1e-6;
    optimization_alg = INLA_opt;
    report_level = 0;

    lik_gaussian = std::make_unique<LikGaussian>();
    const_cov_fun = std::make_unique<ConstantCF>();
    sexpat_cov_func = std::make_unique<SexpatCF>();

    is_training_cov_matrix_evaluated = false;
    is_decomposed_succesfully = false;
    num_of_potential_calls = 0;
    failedOptimizer = false;
    fps_options.history = 5;
    fps_options.latest_points = 2;
    fps_options.metric = DistanceMetricType::EMD;
    selectHyperparameterOptimizer(hyperparameter_optimization_mode_);
}

GaussianProcessRegression::~GaussianProcessRegression() = default;

bool GaussianProcessRegression::optimizationDeadlineReached(
    const std::shared_ptr<const WallClockLimit>& limit,
    const std::shared_ptr<linalg::BackendContext>& execution)
{
    if (!limit || !limit->enabled()) return false;
#ifdef GPR_LINALG_SCALAPACK
    (void)execution->distributed();
    return collectiveWallClockLimitReached(limit, execution->mpi());
#else
    (void)execution;
    return limit->reached();
#endif
}

void GaussianProcessRegression::clearHssvdPendingCovariance() const
{
    hssvd_objective_pending_covariance_.resize(0, 0);
#ifdef GPR_LINALG_SCALAPACK
    if (scalapack_state_) {
        std::vector<double>().swap(
            scalapack_state_->hssvd_objective_pending_owned);
        scalapack_state_->hssvd_objective_pending_descriptor.fill(0);
    }
#endif
}

#ifdef GPR_LINALG_SCALAPACK
std::size_t
GaussianProcessRegression::hssvdObjectivePendingDistributedCapacityForTesting()
    const noexcept
{
    return scalapack_state_
               ? scalapack_state_->hssvd_objective_pending_owned.capacity()
               : 0;
}
#endif

void GaussianProcessRegression::setMapMeanKernelForTesting(
    std::shared_ptr<const KernelOperator> kernel)
{
    optimizer_state_->mean_hessian.map_kernel = std::move(kernel);
}

void GaussianProcessRegression::setMapMeanKernelOverridesHssvdForTesting(
    bool override) noexcept
{
    optimizer_state_->mean_hessian.map_kernel_overrides_hssvd = override;
}

bool GaussianProcessRegression::installActivePosteriorHessianActionsForTesting(
    MeanHessianPreparation background, bool background_exact,
    MeanHessianPreparation residual, bool residual_exact)
{
    if (!active_posterior_ || !background) return false;
    auto& hook = optimizer_state_->mean_hessian;
    hook.active_posterior_actions = true;
    hook.background = std::move(background);
    hook.background_exact = background_exact;
    hook.residual = std::move(residual);
    hook.residual_exact = residual_exact;
    return true;
}

void GaussianProcessRegression::setHssvdHessianBlockApplyFailsForTesting(
    bool fail) const noexcept
{
    optimizer_state_->mean_hessian.hssvd_block_apply_fails = fail;
}

void GaussianProcessRegression::resetDispatchedMapMeanHessianActionsForTesting()
    const noexcept
{
    optimizer_state_->mean_hessian.dispatched_map_hessian_actions = 0;
}

std::size_t
GaussianProcessRegression::getDispatchedMapMeanHessianActionsForTesting()
    const noexcept
{
    return optimizer_state_->mean_hessian.dispatched_map_hessian_actions;
}

void GaussianProcessRegression::setConditionedHessian(
    const Eigen::VectorXd& point, const Eigen::MatrixXd& hessian)
{
    if (!optimizer_state_) return;
    auto& entries = optimizer_state_->conditioned_hessians;
    for (auto& entry: entries) {
        if (entry.point.size() == point.size() &&
            (entry.point - point).lpNorm<Eigen::Infinity>() <=
                1e-12 * std::max(1.0, point.lpNorm<Eigen::Infinity>())) {
            entry.point = point;
            entry.hessian = hessian;
            return;
        }
    }
    entries.push_back({point, hessian});
}

void GaussianProcessRegression::clearConditionedHessians() noexcept
{
    if (optimizer_state_) optimizer_state_->conditioned_hessians.clear();
}

bool GaussianProcessRegression::findConditionedHessian(
    const Eigen::VectorXd& point, Eigen::MatrixXd& hessian_out) const
{
    if (!optimizer_state_) return false;
    const auto& entries = optimizer_state_->conditioned_hessians;
    for (auto it = entries.rbegin(); it != entries.rend(); ++it) {
        if (it->point.size() == point.size() &&
            (it->point - point).lpNorm<Eigen::Infinity>() <=
                1e-12 * std::max(1.0, point.lpNorm<Eigen::Infinity>())) {
            hessian_out = it->hessian;
            return true;
        }
    }
    return false;
}

GaussianProcessRegression::GaussianProcessRegression(
    std::shared_ptr<const linalg::MpiCommunicator> communication)
    : GaussianProcessRegression()
{
    backend_context_ = std::make_shared<linalg::BackendContext>(communication);
    rff_model_ = RFFModel(std::move(communication));
    hssvd_basis_ = StableBasisND(backend_context_);
}

static_assert(RGMIN_LBFGS == 3,
              "rgmin_method_ stores RGMIN_LBFGS as the integer 3");

void GaussianProcessRegression::setRgminMethod(rgmin_method_t method) noexcept
{
    rgmin_method_ = method;
    rgmin_method_set_ = true;
    if (auto* optimizer =
            std::get_if<funcmin::RgminOpt>(&optimizer_state_->optimizer))
        optimizer->setMethod(method);
}

const char* GaussianProcessRegression::getHyperparameterOptimizerBackend()
    const noexcept
{
    const auto& optimizer = optimizer_state_->optimizer;
    if (std::holds_alternative<funcmin::RgminScg>(optimizer) ||
        std::holds_alternative<funcmin::RgminOpt>(optimizer))
        return "rgmin";
#ifdef USE_CERES
    if (std::holds_alternative<funcmin::Ceres>(optimizer)) return "ceres";
#endif
    return "builtin";
}

void GaussianProcessRegression::selectHyperparameterOptimizer(
    HyperparameterOptimizationMode mode) noexcept
{
    hyperparameter_optimization_mode_ = mode;
    scg_stalled_ = false;
    scg_stall_scope_ = {};
    optimization_alg =
        mode == HyperparameterOptimizationMode::INLA ? INLA_opt : SCG_opt;
    if (mode == HyperparameterOptimizationMode::MAP_LBFGS ||
        mode == HyperparameterOptimizationMode::RGMIN_OPT) {
        optimizer_state_->optimizer.emplace<funcmin::RgminOpt>();
        std::get<funcmin::RgminOpt>(optimizer_state_->optimizer)
            .setMethod(mode == HyperparameterOptimizationMode::RGMIN_OPT &&
                               rgmin_method_set_
                           ? static_cast<rgmin_method_t>(rgmin_method_)
                           : RGMIN_LBFGS);
    } else {
        optimizer_state_->optimizer.emplace<funcmin::RgminScg>();
    }
}

void GaussianProcessRegression::setHyperparameterOptimizationMode(
    HyperparameterOptimizationMode mode) noexcept
{
    hyperparameter_mode_override_ = mode;
    selectHyperparameterOptimizer(mode);
    ++laplace_model_revision_;
}

void GaussianProcessRegression::invalidateLikelihoodNoiseDependentState()
{
    // A caller-supplied physical Hessian is not a likelihood-noise cache.
    // gpr_htst_half keeps using it after set_sigma2.
    full_cartesian_training_dimension_ = -1;
    if (atomic_environment_posterior_)
        atomic_environment_posterior_->invalidate();
    ++laplace_model_revision_;
    laplace_posterior_.reset();
    slice_laplace_state_.reset();
    invalidateObjectiveStationarityHessian();
    objective_stationarity_bb_dimension_ = 0;
    objective_stationarity_bb_inverse_scale_ = 0.0;
    objective_stationarity_bb_valid_ = false;
    inla_warm_theta_.resize(0);
    inla_warm_inverse_hessian_.resize(0, 0);
    inla_warm_valid_ = false;
    clearHssvdBasisState();
    hssvd_objective_trace_via_cholesky_ = false;
    ++factor_epoch_;
    variance_solve_cache_.clear();
    variance_subset_epoch_ = 0;
    variance_subset_ids_.clear();
    variance_subset_backend_.reset();
    variance_subset_factor_.resize(0, 0);
    variance_subset_rows_.resize(0, 0);
    variance_subset_indices_.resize(0);
    rff_features_ = 0;
    rff_replaces_exact_ = false;
    rff_standardized_targets_ = false;
    rff_model_.discardBuiltState();
    invalidateTrainingFactorCache();
}

void GaussianProcessRegression::restandardizeFittedTargets(
    RestandardizeDivision division)
{
    // restoreOutputTransform divides by every positive non-unit y_scale_,
    // as updateModelWithFullData does. setHyperparameters keeps the
    // unit-conversion guard.
    if (division == RestandardizeDivision::OnlyWhenScaleConvertsUnits &&
        !outputScaleConvertsUnits()) {
        return;
    }
    const Eigen::Index n = full_fit_observations_.R.rows();
    const Eigen::Index dof = full_fit_observations_.R.cols();
    if (n <= 0 || dof <= 0 || full_fit_observations_.E.size() != n ||
        full_fit_observations_.G.rows() != n ||
        full_fit_observations_.G.cols() != dof ||
        R_matrix.rows() != n * (dof + 1)) {
        return;
    }
    aux::AuxiliaryFunctionality aux_func;
    Eigen::VectorXd updated;
    aux_func.assembleVectorFromEnergyAndGradient(full_fit_observations_,
                                                 updated);
    subtractPriorMeanFromTargets(full_fit_observations_.R,
                                 full_fit_observations_.E.size(), updated);
    standardizeTargets(updated, full_fit_observations_.E.size());
    energy_and_gradient = std::move(updated);
}

double GaussianProcessRegression::fittedLikelihoodNoiseVariance() const noexcept
{
    if (lik_gaussian != nullptr) {
        const double live_training = lik_gaussian->getSigma2();
        if (std::isfinite(live_training) && live_training > 0.0 &&
            !(std::isfinite(last_effective_training_sigma2_) &&
              live_training == last_effective_training_sigma2_)) {
            const double live_physical =
                trainingToPhysicalNoiseVariance(live_training);
            if (std::isfinite(live_physical) && live_physical > 0.0) {
                return live_physical;
            }
        }
    }
    if (std::isfinite(fitted_likelihood_sigma2_) &&
        fitted_likelihood_sigma2_ > 0.0) {
        return fitted_likelihood_sigma2_;
    }
    if (lik_gaussian != nullptr) {
        const double live_training = lik_gaussian->getSigma2();
        if (std::isfinite(live_training) && live_training > 0.0) {
            const double live_physical =
                trainingToPhysicalNoiseVariance(live_training);
            if (std::isfinite(live_physical) && live_physical > 0.0) {
                return live_physical;
            }
        }
    }
    return std::isfinite(sigma2) && sigma2 > 0.0
               ? sigma2
               : std::numeric_limits<double>::quiet_NaN();
}

double GaussianProcessRegression::effectiveFromFitted(
    double fitted) const noexcept
{
    const bool fitted_valid = std::isfinite(fitted) && fitted > 0.0;
    const bool floor_valid =
        std::isfinite(external_likelihood_noise_floor_sigma2_) &&
        external_likelihood_noise_floor_sigma2_ > 0.0;
    if (floor_valid && fitted_valid) {
        return std::max(fitted, external_likelihood_noise_floor_sigma2_);
    }
    if (floor_valid) return external_likelihood_noise_floor_sigma2_;
    return fitted;
}

double GaussianProcessRegression::effectiveLikelihoodNoiseVariance()
    const noexcept
{
    return effectiveFromFitted(fittedLikelihoodNoiseVariance());
}

GaussianProcessRegression::LikelihoodNoiseVarianceUpdate
GaussianProcessRegression::synchronizeEffectiveLikelihoodNoise(
    double fitted_physical, const Observation* full_observation)
{
    if (lik_gaussian == nullptr) {
        return LikelihoodNoiseVarianceUpdate::Invalid;
    }

    if (std::isfinite(fitted_physical) && fitted_physical > 0.0) {
        fitted_likelihood_sigma2_ = fitted_physical;
    }
    const double effective_physical_sigma2 =
        effectiveFromFitted(fitted_likelihood_sigma2_);
    if (!std::isfinite(effective_physical_sigma2) ||
        !(effective_physical_sigma2 > 0.0)) {
        return LikelihoodNoiseVarianceUpdate::Invalid;
    }

    const double training_sigma2 =
        physicalToTrainingNoiseVariance(effective_physical_sigma2);
    if (!std::isfinite(training_sigma2) || !(training_sigma2 > 0.0)) {
        return LikelihoodNoiseVarianceUpdate::Invalid;
    }

    const double current_training_sigma2 = lik_gaussian->getSigma2();
    const bool representations_match =
        std::isfinite(sigma2) && sigma2 == effective_physical_sigma2 &&
        std::isfinite(current_training_sigma2) &&
        current_training_sigma2 == training_sigma2;
    if (representations_match) {
        last_effective_training_sigma2_ = training_sigma2;
        return LikelihoodNoiseVarianceUpdate::Unchanged;
    }

    const bool rebuild_layered_rff =
        rff_features_ > 0 && !rff_replaces_exact_ && rff_model_.isBuilt();
    lik_gaussian->setSigma2(training_sigma2);
    sigma2 = effective_physical_sigma2;
    last_effective_training_sigma2_ = training_sigma2;
    if (atomic_environment_model_ && atomic_environment_parameters_.size() >= 2)
        atomic_environment_parameters_.tail(2).setConstant(
            std::log(effective_physical_sigma2));
    invalidateLikelihoodNoiseDependentState();

    if (full_observation == nullptr) {
        return LikelihoodNoiseVarianceUpdate::Updated;
    }

    updateModelWithFullData(*full_observation);
    // buildRFFModel fits the residual of every prior mean, so no prior keeps
    // the layered features from being rebuilt on the new noise.
    if (rebuild_layered_rff && !rff_replaces_exact_ &&
        is_decomposed_succesfully && rff_features_requested_ > 0 &&
        full_observation->E.size() > 0) {
        buildRFFModel(*full_observation, rff_features_requested_);
    }
    // A failed Cholesky logs and leaves the factor dropped. Rebuilt means
    // the observation-backed posterior is the one the caller can use.
    if (!atomic_environment_model_ && !is_decomposed_succesfully &&
        !rff_model_.isBuilt()) {
        return LikelihoodNoiseVarianceUpdate::Updated;
    }
    return LikelihoodNoiseVarianceUpdate::Rebuilt;
}

GaussianProcessRegression::LikelihoodNoiseVarianceUpdate
GaussianProcessRegression::setLikelihoodNoiseVariance(
    double physical_sigma2, const Observation* full_observation)
{
    if (!std::isfinite(physical_sigma2) || !(physical_sigma2 > 0.0) ||
        lik_gaussian == nullptr) {
        return LikelihoodNoiseVarianceUpdate::Invalid;
    }

    const double training_sigma2 =
        physicalToTrainingNoiseVariance(physical_sigma2);
    if (!std::isfinite(training_sigma2) || !(training_sigma2 > 0.0)) {
        return LikelihoodNoiseVarianceUpdate::Invalid;
    }

    return synchronizeEffectiveLikelihoodNoise(physical_sigma2,
                                               full_observation);
}

GaussianProcessRegression::LikelihoodNoiseVarianceUpdate
GaussianProcessRegression::setExternalLikelihoodNoiseVarianceFloor(
    double floor_sigma2, const Observation* full_observation)
{
    if (lik_gaussian == nullptr) {
        return LikelihoodNoiseVarianceUpdate::Invalid;
    }

    // Preserve the model's current fitted likelihood before updating the floor
    // so later floor decreases can relax back toward max(fitted, floor).
    const double current_fitted = fittedLikelihoodNoiseVariance();

    external_likelihood_noise_floor_sigma2_ =
        (std::isfinite(floor_sigma2) && floor_sigma2 > 0.0)
            ? floor_sigma2
            : std::numeric_limits<double>::quiet_NaN();

    return synchronizeEffectiveLikelihoodNoise(current_fitted,
                                               full_observation);
}

bool GaussianProcessRegression::applyLikelihoodNoiseVarianceFloor(
    double floor_sigma2, const Observation& full_observation)
{
    if (!std::isfinite(floor_sigma2) || !(floor_sigma2 > 0.0) ||
        lik_gaussian == nullptr) {
        return false;
    }

    const double current_training_sigma2 = lik_gaussian->getSigma2();
    double effective_physical_sigma2 = floor_sigma2;
    if (std::isfinite(current_training_sigma2) &&
        current_training_sigma2 > 0.0) {
        const double current_physical_sigma2 =
            trainingToPhysicalNoiseVariance(current_training_sigma2);
        if (std::isfinite(current_physical_sigma2) &&
            current_physical_sigma2 > effective_physical_sigma2) {
            effective_physical_sigma2 = current_physical_sigma2;
        }
    }

    return setLikelihoodNoiseVariance(effective_physical_sigma2,
                                      full_observation) ==
           LikelihoodNoiseVarianceUpdate::Rebuilt;
}

void GaussianProcessRegression::recordEnergyProfileSplit(
    const double covariance_seconds, const double factor_seconds,
    const double posterior_seconds) noexcept
{
    ++profile_split_totals_.energy_calls;
    profile_split_totals_.energy_covariance_seconds += covariance_seconds;
    profile_split_totals_.energy_factor_seconds += factor_seconds;
    profile_split_totals_.energy_posterior_seconds += posterior_seconds;
}

void GaussianProcessRegression::recordGradientProfileSplit(
    const double alpha_seconds, const double inverse_seconds,
    const double const_seconds, const double sexpat_seconds) noexcept
{
    ++profile_split_totals_.gradient_calls;
    profile_split_totals_.gradient_alpha_seconds += alpha_seconds;
    profile_split_totals_.gradient_inverse_seconds += inverse_seconds;
    profile_split_totals_.gradient_const_seconds += const_seconds;
    profile_split_totals_.gradient_sexpat_seconds += sexpat_seconds;
}

void GaussianProcessRegression::logProfileSplitSummary()
{
    if (profile_split_totals_.energy_calls == 0 &&
        profile_split_totals_.gradient_calls == 0) {
        return;
    }

#ifdef GPR_LINALG_SCALAPACK
    if (!backend().distributed().is_root()) return;
#endif

    log_man << "GP profile split summary:\n";
    log_man << " Energy objective: covariance="
            << profile_split_totals_.energy_covariance_seconds
            << "s factor=" << profile_split_totals_.energy_factor_seconds
            << "s posterior=" << profile_split_totals_.energy_posterior_seconds
            << "s energy_calls=" << profile_split_totals_.energy_calls << "\n";
    log_man << " Gradient objective: alpha_solve="
            << profile_split_totals_.gradient_alpha_seconds
            << "s inverse_cache="
            << profile_split_totals_.gradient_inverse_seconds
            << "s const_cf=" << profile_split_totals_.gradient_const_seconds
            << "s sexpat_cf=" << profile_split_totals_.gradient_sexpat_seconds
            << "s gradient_calls=" << profile_split_totals_.gradient_calls
            << "\n";
}

void GaussianProcessRegression::prepareTrainingPermutation(
    const Eigen::VectorXd& x_ind)
{
#ifdef GPR_LINALG_SCALAPACK
    // Match the observation-tile size so the trainstep gradient can take the
    // observation-tiled fast path (one row per stored channel). Grid
    // shape stays the DistributedState default (near-square): a forced 1D
    // nprow=nprocs grid was measured to anti-scale the pure-CPU HostTask
    // trainstep at np>=8 relative to the square grid.
    const int tile_size =
        static_cast<int>(detail::storedObservationChannelCount(x_ind));
    if (tile_size > 0) backend().distributed().initialize(tile_size);
    prepareTrainingPermutationLocal(x_ind);
#else
    prepareTrainingPermutationLocal(x_ind);
#endif
}

void GaussianProcessRegression::prepareTrainingPermutationLocal(
    const Eigen::VectorXd& x_ind)
{
    if (x_ind.size() == 0) {
        training_permutation_ = {};
        has_training_permutation_ = false;
        return;
    }
    training_permutation_ = buildObservationTiledPermutation(x_ind);
    has_training_permutation_ =
        static_cast<Eigen::Index>(training_permutation_.perm.size()) ==
        x_ind.size();
}

bool GaussianProcessRegression::hasTrainingPermutation() const
{
    return has_training_permutation_;
}

Eigen::Index GaussianProcessRegression::covarianceParameterCount() const
{
    if (sexpat_cov_func == nullptr) return 0;
    return 1 + sexpat_cov_func->getLengthScaleRef().size();
}

bool GaussianProcessRegression::hasTrailingLikelihoodNoiseParameter(
    const Eigen::VectorXd& w) const
{
    const Eigen::Index n_cov = covarianceParameterCount();
    return n_cov > 0 && w.size() > n_cov;
}

bool GaussianProcessRegression::currentThetaIncludesLikelihoodNoise()
    const noexcept
{
    return theta_includes_likelihood_noise_;
}

double GaussianProcessRegression::likelihoodNoiseVariance() const noexcept
{
    const double lik_noise =
        lik_gaussian != nullptr ? lik_gaussian->getSigma2() : 0.0;
    if (std::isfinite(lik_noise) && lik_noise > 0.0) return lik_noise;
    const double physical = physicalToTrainingNoiseVariance(sigma2);
    // A finite non-positive likelihood keeps the physical fallback, including
    // zero. +inf and NaN are not a variance.
    if (std::isfinite(lik_noise))
        return std::isfinite(physical) ? physical : 0.0;
    if (std::isfinite(physical) && physical > 0.0) return physical;
    return std::numeric_limits<double>::quiet_NaN();
}

Eigen::VectorXd GaussianProcessRegression::packInlaHyperparameters() const
{
    if (sexpat_cov_func == nullptr) return {};
    Eigen::VectorXd theta = sexpat_cov_func->combineParameters();
    if (!theta_includes_likelihood_noise_) return theta;

    const double noise = likelihoodNoiseVariance();
    if (!std::isfinite(noise) || !(noise > 0.0)) return {};

    Eigen::VectorXd packed(theta.size() + 1);
    packed.head(theta.size()) = theta;
    packed(packed.size() - 1) = numerics::log(noise);
    return packed;
}

void GaussianProcessRegression::setRigidNullDeflation(bool enabled)
{
    detail::validateRigidNullDeflationConfiguration(enabled,
                                                    principled_nugget_);
    if (enabled == use_rigid_null_deflation_) return;
    use_rigid_null_deflation_ = enabled;
    ++factor_epoch_;
    variance_solve_cache_.clear();
    variance_subset_epoch_ = 0;
    variance_subset_ids_.clear();
    variance_subset_backend_.reset();
    variance_subset_factor_.resize(0, 0);
    variance_subset_rows_.resize(0, 0);
    variance_subset_indices_.resize(0);
    invalidateTrainingFactorCache();
    // Prediction factors the training rows again under the new deflation
    // setting while this signature still names them. The setter leaves the
    // model without a posterior until the next factorization, so drop the
    // rows and the kernel parameters with the factor.
    serial_factor_signature_.rows.resize(0, 0);
    serial_factor_signature_.theta.resize(0);
    clearHssvdBasisState();
    hssvd_basis_ = StableBasisND{};
    rigid_deflation_diag_ = RigidDeflationDiagnostic{};
    active_posterior_.reset();
    ++laplace_model_revision_;
}

void GaussianProcessRegression::setPrincipledNugget(bool use)
{
    detail::validateRigidNullDeflationConfiguration(use_rigid_null_deflation_,
                                                    use);
    principled_nugget_ = use;
}

void GaussianProcessRegression::appendLikelihoodNoiseGradient(
    const Eigen::VectorXd& alpha, const EigenMatrix& invC,
    const EigenMatrix& L_factor, const bool use_solve_based_trace,
    FieldMatrixd& gdata, FieldMatrixd& gprior,
    const detail::RigidDeflationState* deflation_override) const
{
    if (!theta_includes_likelihood_noise_ || alpha.size() == 0) return;

    const detail::RigidDeflationState& active_deflation =
        deflation_override != nullptr ? *deflation_override : rigid_deflation_;

    // A dense factor takes the rank-local Eigen trace below, so this
    // flag only selects the collective cache trace.
#if !defined(GPR_LINALG_SCALAPACK)
    (void)use_solve_based_trace;
#endif
    const double noise = likelihoodNoiseVariance();
    if (!std::isfinite(noise)) {
        // Theta still has a noise coordinate. A missing column is shorter
        // than w, and the geometry gradient then replaces that vector with
        // zeros and can report the step as finite.
        appendScalarColumn(gdata, std::numeric_limits<double>::quiet_NaN());
        appendScalarColumn(gprior, 0.0);
        return;
    }
    if (!(noise > 0.0)) return;

    double trace_inv = std::numeric_limits<double>::quiet_NaN();
    if (hssvd_trace_basis_ != nullptr &&
        hssvd_trace_weighted_basis_ != nullptr &&
        (hssvd_trace_inv_noise_ > 0.0 || hssvd_trace_direct_inverse_) &&
        hssvd_trace_basis_->rows() == alpha.size() &&
        hssvd_trace_weighted_basis_->rows() == alpha.size() &&
        hssvd_trace_basis_->cols() == hssvd_trace_weighted_basis_->cols()) {
        const double shrink_sum =
            (hssvd_trace_basis_->array() * hssvd_trace_weighted_basis_->array())
                .sum();
        trace_inv = hssvd_trace_direct_inverse_
                        ? shrink_sum
                        : hssvd_trace_inv_noise_ *
                              (static_cast<double>(alpha.size()) - shrink_sum);
    } else if (hutch_trace_W_ != nullptr && hutch_trace_Z_ != nullptr &&
               hutch_trace_W_->rows() == alpha.size() &&
               hutch_trace_Z_->rows() == alpha.size() &&
               hutch_trace_W_->cols() == hutch_trace_Z_->cols() &&
               hutch_trace_W_->cols() > 0) {
        trace_inv = (hutch_trace_W_->array() * hutch_trace_Z_->array()).sum() /
                    static_cast<double>(hutch_trace_W_->cols());
    } else if (active_deflation.isActiveForFullOrder(alpha.size()) &&
               L_factor.rows() == active_deflation.deflated_rows &&
               L_factor.cols() == active_deflation.deflated_rows &&
               L_factor.size() != 0) {
        trace_inv = linalg::dense_factor_inverse_trace(L_factor) +
                    active_deflation.rigid_inv_trace;
    } else if (L_factor.rows() == alpha.size() &&
               L_factor.cols() == alpha.size() && L_factor.size() != 0) {
        // A dense factor is rank-local. Eigen's triangular solve does
        // not scatter it into DistributedState::cache_L. The ScaLAPACK
        // and SLATE solves do, and they are collective across ranks that
        // may be holding different SVGD particles.
        trace_inv = linalg::dense_factor_inverse_trace(L_factor);
#if defined(GPR_LINALG_SCALAPACK)
    } else if (use_solve_based_trace && L_factor.size() == 0) {
        // The distributed factor lives in the process cache. Every rank
        // enters this collective together; a dense rank-local factor
        // must not.
        trace_inv =
            backend().trace_inverse(L_factor, static_cast<int>(alpha.size()));
#endif
#ifndef GPR_LINALG_CHOLMOD
    } else if (invC.rows() == invC.cols() && invC.rows() == alpha.size()) {
        trace_inv = invC.trace();
#else
    } else {
        (void)invC;
        (void)use_solve_based_trace;
#endif
    }
    const double alpha_sq =
        active_deflation.isActiveForFullOrder(alpha.size())
            ? (alpha.squaredNorm() + active_deflation.rigid_alpha_sq_norm)
            : alpha.squaredNorm();
    const double noise_derivative = 0.5 * noise * (trace_inv - alpha_sq);
    if (!std::isfinite(trace_inv) || !std::isfinite(alpha_sq) ||
        !std::isfinite(noise_derivative)) {
        appendScalarColumn(gdata, std::numeric_limits<double>::quiet_NaN());
        appendScalarColumn(gprior, 0.0);
        return;
    }
    appendScalarColumn(gdata, noise_derivative);
    appendScalarColumn(gprior, 0.0);
}

EigenMatrix GaussianProcessRegression::permuteTrainingRows(
    const EigenMatrix& input) const
{
    if (!hasTrainingPermutation()) return input;
    return gpr::permuteMatrixRows(input, training_permutation_);
}

Eigen::VectorXd GaussianProcessRegression::permuteTrainingVector(
    const Eigen::VectorXd& input) const
{
    if (!hasTrainingPermutation()) return input;
    return gpr::permuteVector(input, training_permutation_);
}

Eigen::VectorXd GaussianProcessRegression::unpermuteTrainingVector(
    const Eigen::VectorXd& input) const
{
    if (!hasTrainingPermutation()) return input;
    return gpr::unpermuteVector(input, training_permutation_);
}

EigenMatrix GaussianProcessRegression::rowsInTrainingFactorLayout(
    const EigenMatrix& input) const
{
    return permuteTrainingRows(input);
}

void GaussianProcessRegression::configureZBLPriorMean(
    const AtomsConfiguration& conf_info)
{
    if (use_zbl_prior_mean_ && !prior_mean_potential_.empty())
        throw std::invalid_argument(
            "a potential prior mean cannot be combined with the ZBL prior "
            "mean");
    if (!use_zbl_prior_mean_) {
        if (!zbl_prior_mean_) return;
        zbl_prior_mean_.reset();
        // The factor signature records the kernel, not this prior. Prediction
        // adds the mean back onto alpha, so a changed mean has to rebuild the
        // standardized targets and drop that factor together.
        if (is_decomposed_succesfully || energy_and_gradient.size() != 0 ||
            active_posterior_ || rff_model_.isBuilt() || laplace_posterior_) {
            const Eigen::Index fitted_rows = full_fit_observations_.R.rows();
            const Eigen::Index fitted_dof = full_fit_observations_.R.cols();
            const bool can_restandardize =
                outputScaleConvertsUnits() && fitted_rows > 0 &&
                fitted_dof > 0 &&
                full_fit_observations_.E.size() == fitted_rows &&
                full_fit_observations_.G.rows() == fitted_rows &&
                full_fit_observations_.G.cols() == fitted_dof &&
                R_matrix.rows() == fitted_rows * (fitted_dof + 1);
            try {
                if (!can_restandardize)
                    energy_and_gradient.resize(0);
                else
                    restandardizeFittedTargets(
                        RestandardizeDivision::OnlyWhenScaleConvertsUnits);
            } catch (...) {
                energy_and_gradient.resize(0);
                active_posterior_.reset();
                invalidateLikelihoodNoiseDependentState();
                throw;
            }
            active_posterior_.reset();
            invalidateLikelihoodNoiseDependentState();
        }
        return;
    }

    const bool had_prior = static_cast<bool>(zbl_prior_mean_);
    auto prior = std::make_unique<priors::ZBLPriorMean>(conf_info);
    if (prior->active()) {
        zbl_prior_mean_ = std::move(prior);
    } else {
        zbl_prior_mean_.reset();
    }
    if (!had_prior && !zbl_prior_mean_) return;
    // The factor signature records the kernel, not this prior. Prediction
    // adds the mean back onto alpha, so a changed mean has to rebuild the
    // standardized targets and drop that factor together.
    if (is_decomposed_succesfully || energy_and_gradient.size() != 0 ||
        active_posterior_ || rff_model_.isBuilt() || laplace_posterior_) {
        const Eigen::Index fitted_rows = full_fit_observations_.R.rows();
        const Eigen::Index fitted_dof = full_fit_observations_.R.cols();
        const bool can_restandardize =
            outputScaleConvertsUnits() && fitted_rows > 0 && fitted_dof > 0 &&
            full_fit_observations_.E.size() == fitted_rows &&
            full_fit_observations_.G.rows() == fitted_rows &&
            full_fit_observations_.G.cols() == fitted_dof &&
            R_matrix.rows() == fitted_rows * (fitted_dof + 1);
        try {
            if (!can_restandardize)
                energy_and_gradient.resize(0);
            else
                restandardizeFittedTargets(
                    RestandardizeDivision::OnlyWhenScaleConvertsUnits);
        } catch (...) {
            energy_and_gradient.resize(0);
            active_posterior_.reset();
            invalidateLikelihoodNoiseDependentState();
            throw;
        }
        active_posterior_.reset();
        invalidateLikelihoodNoiseDependentState();
    }
}

GaussianProcessRegression::LengthScaleFitState
GaussianProcessRegression::lengthScaleFitState() const
{
    LengthScaleFitState state;
    state.ties = length_scale_ties_;
    state.enabled = use_length_scale_ties_;
    return state;
}

void GaussianProcessRegression::restoreLengthScaleFitState(
    const LengthScaleFitState& state)
{
    if (length_scale_ties_ == state.ties &&
        use_length_scale_ties_ == state.enabled)
        return;
    if (state.ties.valid &&
        (state.ties.parent != atoms_config.pair_type_parent ||
         state.ties.base_count != atoms_config.n_base_pt)) {
        throw std::invalid_argument(
            "length-scale fit state requires the same chemical pair types");
    }
    length_scale_ties_ = state.ties;
    use_length_scale_ties_ = state.enabled;
    if (sexpat_cov_func)
        sexpat_cov_func->setLengthScalePriorWeights(Eigen::VectorXd());
    refreshLengthScaleLeaders();
    ++laplace_model_revision_;
    laplace_posterior_.reset();
    // Curvature pairs are expressed in the parameter groups of their fit.
    forgetRgminSessions();
}

void GaussianProcessRegression::setLengthScaleTies(bool enabled)
{
    if (enabled == use_length_scale_ties_) return;
    auto state = lengthScaleFitState();
    state.enabled = enabled;
    restoreLengthScaleFitState(state);
}

void GaussianProcessRegression::configureLengthScaleTies(
    const AtomsConfiguration& configuration)
{
    length_scale_ties_ = LengthScaleTies{};
    if (sexpat_cov_func != nullptr)
        sexpat_cov_func->setLengthScalePriorWeights(Eigen::VectorXd());
    const auto& parent = configuration.pair_type_parent;
    if (configuration.n_base_pt == 0 || parent.empty() ||
        static_cast<Index_t>(parent.size()) != configuration.n_pt)
        return;
    for (const auto base: parent)
        if (base >= configuration.n_base_pt) return;
    length_scale_ties_.parent = parent;
    length_scale_ties_.released.assign(parent.size(), false);
    length_scale_ties_.evidence.assign(parent.size(), 0.0);
    length_scale_ties_.base_count = configuration.n_base_pt;
    length_scale_ties_.valid = true;
    refreshLengthScaleLeaders();
}

void GaussianProcessRegression::refreshLengthScaleLeaders()
{
    auto& ties = length_scale_ties_;
    if (!ties.valid) return;
    // Index_t is unsigned: the count itself marks a base without a leader.
    const Index_t none = ties.count();
    ties.leader.assign(ties.parent.size(), none);
    std::vector<Index_t> first(static_cast<std::size_t>(ties.base_count), none);
    for (std::size_t t = 0; t < ties.parent.size(); ++t) {
        if (ties.released[t]) {
            ties.leader[t] = static_cast<Index_t>(t);
            continue;
        }
        auto& lead = first[static_cast<std::size_t>(ties.parent[t])];
        if (lead == none) lead = static_cast<Index_t>(t);
        ties.leader[t] = lead;
    }
    // The covariance function's own prior counts each group once.
    if (sexpat_cov_func != nullptr && use_length_scale_ties_) {
        Eigen::VectorXd weight(ties.count());
        for (Index_t t = 0; t < ties.count(); ++t)
            weight(t) = ties.leader[t] == t ? 1.0 : 0.0;
        sexpat_cov_func->setLengthScalePriorWeights(weight);
    }
}

void GaussianProcessRegression::tieLengthScaleParameters(
    Eigen::VectorXd& theta) const
{
    const auto& ties = length_scale_ties_;
    if (!use_length_scale_ties_ || !ties.valid ||
        theta.size() < 1 + ties.count())
        return;
    for (Index_t t = 0; t < ties.count(); ++t)
        theta(1 + t) = theta(1 + ties.leader[static_cast<std::size_t>(t)]);
}

void GaussianProcessRegression::poolDescriptorScaleByTies(
    Eigen::VectorXd& scales) const
{
    const auto& ties = length_scale_ties_;
    if (!use_length_scale_ties_ || !ties.valid || scales.size() != ties.count())
        return;
    std::vector<double> variance(ties.parent.size(), 0.0);
    std::vector<int> members(ties.parent.size(), 0);
    for (Index_t t = 0; t < ties.count(); ++t) {
        const auto lead = static_cast<std::size_t>(ties.leader[t]);
        ++members[lead];
        const double scale = scales(t);
        if (std::isfinite(scale) && scale > 0.0)
            variance[lead] += scale * scale;
    }
    for (Index_t t = 0; t < ties.count(); ++t) {
        const auto lead = static_cast<std::size_t>(ties.leader[t]);
        // A group of one keeps its scale bit for bit.
        if (members[lead] == 1) continue;
        scales(t) = std::sqrt(variance[lead]);
    }
}

void GaussianProcessRegression::reduceTiedLengthScaleGradient(
    Eigen::VectorXd& gradient) const
{
    // J^T g: each leader's entry becomes the sum over its group, the
    // derivative of the objective restricted to the tied subspace; the
    // members, held by the fit, carry none.
    const auto& ties = length_scale_ties_;
    if (!use_length_scale_ties_ || !ties.valid ||
        gradient.size() < 1 + ties.count())
        return;
    std::vector<double> sum(ties.parent.size(), 0.0);
    for (Index_t t = 0; t < ties.count(); ++t)
        sum[static_cast<std::size_t>(ties.leader[t])] += gradient(1 + t);
    for (Index_t t = 0; t < ties.count(); ++t)
        gradient(1 + t) =
            ties.leader[t] == t ? sum[static_cast<std::size_t>(t)] : 0.0;
}

void GaussianProcessRegression::configureFFPriorMean(
    const AtomsConfiguration& conf_info)
{
    if (use_ff_prior_mean_ && !prior_mean_potential_.empty())
        throw std::invalid_argument(
            "a potential prior mean cannot be combined with the Morse prior "
            "mean");
    if (!use_ff_prior_mean_) {
        if (!ff_prior_mean_) return;
        ff_prior_mean_.reset();
        // The factor signature records the kernel, not this prior. Prediction
        // adds the mean back onto alpha, so a changed mean has to rebuild the
        // standardized targets and drop that factor together.
        if (is_decomposed_succesfully || energy_and_gradient.size() != 0 ||
            active_posterior_ || rff_model_.isBuilt() || laplace_posterior_) {
            const Eigen::Index fitted_rows = full_fit_observations_.R.rows();
            const Eigen::Index fitted_dof = full_fit_observations_.R.cols();
            const bool can_restandardize =
                outputScaleConvertsUnits() && fitted_rows > 0 &&
                fitted_dof > 0 &&
                full_fit_observations_.E.size() == fitted_rows &&
                full_fit_observations_.G.rows() == fitted_rows &&
                full_fit_observations_.G.cols() == fitted_dof &&
                R_matrix.rows() == fitted_rows * (fitted_dof + 1);
            try {
                if (!can_restandardize)
                    energy_and_gradient.resize(0);
                else
                    restandardizeFittedTargets(
                        RestandardizeDivision::OnlyWhenScaleConvertsUnits);
            } catch (...) {
                energy_and_gradient.resize(0);
                active_posterior_.reset();
                invalidateLikelihoodNoiseDependentState();
                throw;
            }
            active_posterior_.reset();
            invalidateLikelihoodNoiseDependentState();
        }
        return;
    }

    const bool had_prior = static_cast<bool>(ff_prior_mean_);
    auto prior = std::make_unique<priors::MorsePriorMean>(conf_info);
    if (prior->active()) {
        ff_prior_mean_ = std::move(prior);
    } else {
        ff_prior_mean_.reset();
    }
    if (!had_prior && !ff_prior_mean_) return;
    // The factor signature records the kernel, not this prior. Prediction
    // adds the mean back onto alpha, so a changed mean has to rebuild the
    // standardized targets and drop that factor together.
    if (is_decomposed_succesfully || energy_and_gradient.size() != 0 ||
        active_posterior_ || rff_model_.isBuilt() || laplace_posterior_) {
        const Eigen::Index fitted_rows = full_fit_observations_.R.rows();
        const Eigen::Index fitted_dof = full_fit_observations_.R.cols();
        const bool can_restandardize =
            outputScaleConvertsUnits() && fitted_rows > 0 && fitted_dof > 0 &&
            full_fit_observations_.E.size() == fitted_rows &&
            full_fit_observations_.G.rows() == fitted_rows &&
            full_fit_observations_.G.cols() == fitted_dof &&
            R_matrix.rows() == fitted_rows * (fitted_dof + 1);
        try {
            if (!can_restandardize)
                energy_and_gradient.resize(0);
            else
                restandardizeFittedTargets(
                    RestandardizeDivision::OnlyWhenScaleConvertsUnits);
        } catch (...) {
            energy_and_gradient.resize(0);
            active_posterior_.reset();
            invalidateLikelihoodNoiseDependentState();
            throw;
        }
        active_posterior_.reset();
        invalidateLikelihoodNoiseDependentState();
    }
}

void GaussianProcessRegression::dropFactorForPriorMeanChange()
{
    if (!(is_decomposed_succesfully || energy_and_gradient.size() != 0 ||
          active_posterior_ || rff_model_.isBuilt() || laplace_posterior_))
        return;
    const Eigen::Index fitted_rows = full_fit_observations_.R.rows();
    const Eigen::Index fitted_dof = full_fit_observations_.R.cols();
    const bool can_restandardize =
        outputScaleConvertsUnits() && fitted_rows > 0 && fitted_dof > 0 &&
        full_fit_observations_.E.size() == fitted_rows &&
        full_fit_observations_.G.rows() == fitted_rows &&
        full_fit_observations_.G.cols() == fitted_dof &&
        R_matrix.rows() == fitted_rows * (fitted_dof + 1);
    try {
        if (!can_restandardize)
            energy_and_gradient.resize(0);
        else
            restandardizeFittedTargets(
                RestandardizeDivision::OnlyWhenScaleConvertsUnits);
    } catch (...) {
        energy_and_gradient.resize(0);
        active_posterior_.reset();
        invalidateLikelihoodNoiseDependentState();
        throw;
    }
    active_posterior_.reset();
    invalidateLikelihoodNoiseDependentState();
}

void GaussianProcessRegression::setPriorMeanPotential(const std::string& spec)
{
    prior_mean_potential_ = spec;
    configurePotentialPriorMean(atoms_config);
}

std::uint64_t GaussianProcessRegression::priorMeanEvaluations() const noexcept
{
    return potential_prior_mean_ ? potential_prior_mean_->evaluations() : 0;
}

double GaussianProcessRegression::priorMeanSeconds() const noexcept
{
    return potential_prior_mean_ ? potential_prior_mean_->seconds() : 0.0;
}

void GaussianProcessRegression::configurePotentialPriorMean(
    const AtomsConfiguration& conf_info)
{
    if (prior_mean_potential_.empty()) {
        if (!potential_prior_mean_) return;
        potential_prior_mean_.reset();
        dropFactorForPriorMeanChange();
        return;
    }
    if (use_zbl_prior_mean_ || use_ff_prior_mean_)
        throw std::invalid_argument(
            "a potential prior mean cannot be combined with the ZBL or Morse "
            "prior mean");
    const bool had_prior = static_cast<bool>(potential_prior_mean_);
    auto prior = std::make_unique<priors::PotentialPriorMean>(
        conf_info, prior_mean_potential_);
    if (prior->active())
        potential_prior_mean_ = std::move(prior);
    else
        potential_prior_mean_.reset();
    if (!had_prior && !potential_prior_mean_) return;
    dropFactorForPriorMeanChange();
}

void GaussianProcessRegression::setSecantQuadraticPrior(
    const Eigen::VectorXd& position, const Eigen::VectorXd& gradient,
    const Eigen::MatrixXd& hessian, double reference_energy)
{
    if (position.size() == 0 || gradient.size() != position.size() ||
        hessian.rows() != position.size() ||
        hessian.cols() != position.size() || !position.allFinite() ||
        !gradient.allFinite() || !hessian.allFinite() ||
        !std::isfinite(reference_energy))
        throw std::invalid_argument(
            "secant quadratic mean requires a finite matching Hessian");
    const Eigen::MatrixXd symmetric = 0.5 * (hessian + hessian.transpose());
    if (secant_quadratic_prior_active_ &&
        secant_reference_energy_ == reference_energy &&
        secant_reference_position_.size() == position.size() &&
        (secant_reference_position_.array() == position.array()).all() &&
        secant_reference_gradient_.size() == gradient.size() &&
        (secant_reference_gradient_.array() == gradient.array()).all() &&
        secant_hessian_.rows() == symmetric.rows() &&
        secant_hessian_.cols() == symmetric.cols() &&
        (secant_hessian_.array() == symmetric.array()).all())
        return;
    secant_reference_position_ = position;
    secant_reference_gradient_ = gradient;
    secant_hessian_ = symmetric;
    secant_reference_energy_ = reference_energy;
    secant_quadratic_prior_active_ = true;
    // The factor signature records the kernel, not this prior. Prediction
    // adds the mean back onto alpha, so a changed mean has to rebuild the
    // standardized targets and drop that factor together.
    if (is_decomposed_succesfully || energy_and_gradient.size() != 0 ||
        active_posterior_ || rff_model_.isBuilt() || laplace_posterior_) {
        const Eigen::Index fitted_rows = full_fit_observations_.R.rows();
        const Eigen::Index fitted_dof = full_fit_observations_.R.cols();
        const bool can_restandardize =
            outputScaleConvertsUnits() && fitted_rows > 0 && fitted_dof > 0 &&
            full_fit_observations_.E.size() == fitted_rows &&
            full_fit_observations_.G.rows() == fitted_rows &&
            full_fit_observations_.G.cols() == fitted_dof &&
            R_matrix.rows() == fitted_rows * (fitted_dof + 1);
        try {
            if (!can_restandardize)
                energy_and_gradient.resize(0);
            else
                restandardizeFittedTargets(
                    RestandardizeDivision::OnlyWhenScaleConvertsUnits);
        } catch (...) {
            energy_and_gradient.resize(0);
            active_posterior_.reset();
            invalidateLikelihoodNoiseDependentState();
            throw;
        }
        active_posterior_.reset();
        invalidateLikelihoodNoiseDependentState();
    }
}

void GaussianProcessRegression::clearSecantQuadraticPrior() noexcept
{
    if (!secant_quadratic_prior_active_) {
        secant_reference_position_.resize(0);
        secant_reference_gradient_.resize(0);
        secant_hessian_.resize(0, 0);
        secant_reference_energy_ = 0.0;
        return;
    }
    secant_quadratic_prior_active_ = false;
    secant_reference_position_.resize(0);
    secant_reference_gradient_.resize(0);
    secant_hessian_.resize(0, 0);
    secant_reference_energy_ = 0.0;
    try {
        if (is_decomposed_succesfully || energy_and_gradient.size() != 0 ||
            active_posterior_ || rff_model_.isBuilt() || laplace_posterior_) {
            const Eigen::Index fitted_rows = full_fit_observations_.R.rows();
            const Eigen::Index fitted_dof = full_fit_observations_.R.cols();
            const bool can_restandardize =
                outputScaleConvertsUnits() && fitted_rows > 0 &&
                fitted_dof > 0 &&
                full_fit_observations_.E.size() == fitted_rows &&
                full_fit_observations_.G.rows() == fitted_rows &&
                full_fit_observations_.G.cols() == fitted_dof &&
                R_matrix.rows() == fitted_rows * (fitted_dof + 1);
            try {
                if (!can_restandardize)
                    energy_and_gradient.resize(0);
                else
                    restandardizeFittedTargets(
                        RestandardizeDivision::OnlyWhenScaleConvertsUnits);
            } catch (...) {
                energy_and_gradient.resize(0);
            }
            active_posterior_.reset();
            invalidateLikelihoodNoiseDependentState();
        }
    } catch (...) {
        is_decomposed_succesfully = false;
        is_training_cov_matrix_evaluated = false;
        serial_factor_signature_.predictive = false;
        serial_factor_signature_.valid = false;
        solved_weights_signature_.predictive = false;
        active_posterior_.reset();
    }
}

GaussianProcessRegression::SecantQuadraticPriorState
GaussianProcessRegression::retainSecantQuadraticPrior() const
{
    return {secant_quadratic_prior_active_, secant_reference_position_,
            secant_reference_gradient_, secant_hessian_,
            secant_reference_energy_};
}

void GaussianProcessRegression::restoreSecantQuadraticPrior(
    const SecantQuadraticPriorState& state)
{
    if (!state.active) {
        clearSecantQuadraticPrior();
        return;
    }
    setSecantQuadraticPrior(state.position, state.gradient, state.hessian,
                            state.energy);
}

bool GaussianProcessRegression::samplePhysicalPriorMean(
    const Eigen::VectorXd& position, double& energy,
    Eigen::VectorXd& gradient) const
{
    if (position.size() == 0 || !position.allFinite())
        throw std::invalid_argument(
            "secant quadratic mean requires a finite geometry");
    const auto accept = [&](double prior_energy,
                            const Eigen::RowVectorXd& prior_gradient,
                            const char* name) {
        if (prior_gradient.size() != position.size() ||
            !std::isfinite(prior_energy) || !prior_gradient.allFinite())
            throw std::runtime_error(std::string(name) +
                                     " prior mean has no finite gradient for "
                                     "the secant");
        energy = prior_energy;
        gradient = prior_gradient.transpose();
    };
    if (potentialPriorMeanActive()) {
        const auto evaluation =
            potential_prior_mean_->evaluate(position.transpose());
        accept(evaluation.energy, evaluation.gradient, "potential");
        return true;
    }
    if (ffPriorMeanActive()) {
        const auto evaluation = ff_prior_mean_->evaluate(position.transpose());
        accept(evaluation.energy, evaluation.gradient, "Morse");
        return true;
    }
    if (zblPriorMeanActive()) {
        const auto evaluation = zbl_prior_mean_->evaluate(position.transpose());
        accept(evaluation.energy, evaluation.gradient, "ZBL");
        return true;
    }
    return false;
}

const Eigen::MatrixXd& GaussianProcessRegression::secantQuadraticHessian() const
{
    if (!secant_quadratic_prior_active_)
        throw std::logic_error("secant quadratic mean is not active");
    return secant_hessian_;
}

void GaussianProcessRegression::addLayeredPriorHessianAction(
    const Eigen::VectorXd& position, const Eigen::VectorXd& direction,
    Eigen::VectorXd& action) const
{
    if (direction.size() != position.size() || !position.allFinite() ||
        !direction.allFinite())
        throw std::invalid_argument(
            "secant quadratic mean requires a finite Hessian direction");
    if (secant_quadratic_prior_active_ &&
        secant_reference_position_.size() != position.size())
        throw std::logic_error(
            "secant quadratic mean requires a matching query");
    Eigen::VectorXd result = Eigen::VectorXd::Zero(position.size());
    if (potentialPriorMeanActive())
        result = gpr::priors::applyPriorHessianPairs(
            potential_prior_mean_->hessianPairs(position.transpose()),
            direction);
    else if (ffPriorMeanActive())
        result = gpr::priors::applyPriorHessianPairs(
            ff_prior_mean_->hessianPairs(position.transpose()), direction);
    else if (zblPriorMeanActive())
        result = gpr::priors::applyPriorHessianPairs(
            zbl_prior_mean_->hessianPairs(position.transpose()), direction);
    if (secant_quadratic_prior_active_) result += secant_hessian_ * direction;
    // Coincident atoms publish a NaN pair block and leave the gradient at
    // its zero initialization. Do not hand that action to the caller.
    if (result.size() != position.size() || !result.allFinite())
        throw std::runtime_error("layered prior Hessian action is not finite");
    action = std::move(result);
}

void GaussianProcessRegression::applySecantQuadraticPrior(
    const Coord& positions, Eigen::Index energy_count,
    Eigen::VectorXd& targets) const
{
    if (!secant_quadratic_prior_active_) return;
    if (positions.rows() != energy_count ||
        positions.cols() != secant_reference_position_.size() ||
        targets.size() < energy_count + positions.rows() * positions.cols())
        throw std::logic_error(
            "secant quadratic mean cannot be applied to these targets");
    Eigen::VectorXd updated = targets;
    for (Eigen::Index row = 0; row < positions.rows(); ++row) {
        const Eigen::VectorXd displacement =
            positions.row(row).transpose() - secant_reference_position_;
        const Eigen::VectorXd gradient =
            secant_reference_gradient_ + secant_hessian_ * displacement;
        const double energy =
            secant_reference_energy_ +
            secant_reference_gradient_.dot(displacement) +
            0.5 * displacement.dot(secant_hessian_ * displacement);
        if (!std::isfinite(energy) || !gradient.allFinite())
            throw std::runtime_error(
                "secant quadratic mean produced a non-finite target");
        updated(row) -= energy;
        for (Eigen::Index component = 0; component < positions.cols();
             ++component) {
            const Eigen::Index target_index =
                energy_count + row + component * positions.rows();
            updated(target_index) -= gradient(component);
        }
    }
    targets.swap(updated);
    ++secant_quadratic_prior_uses_;
}

void GaussianProcessRegression::addSecantQuadraticPrior(
    Observation& observation) const
{
    if (!secant_quadratic_prior_active_) return;
    const bool write_energy_column =
        observation.E.rows() == observation.R.rows() &&
        observation.E.cols() >= 1;
    const bool write_energy_row = observation.E.rows() == 1 &&
                                  observation.E.cols() == observation.R.rows();
    const bool write_gradient = observation.G.rows() == observation.R.rows() &&
                                observation.G.cols() == observation.R.cols();
    if (observation.R.cols() != secant_reference_position_.size() ||
        (observation.E.size() > 0 && !write_energy_column &&
         !write_energy_row) ||
        (observation.G.size() > 0 && !write_gradient))
        throw std::logic_error(
            "secant quadratic mean cannot be added to this observation");
    const bool write_energy = write_energy_column || write_energy_row;
    if (!write_energy && !write_gradient) return;
    auto energy = observation.E;
    auto gradient_out = observation.G;
    for (Eigen::Index row = 0; row < observation.R.rows(); ++row) {
        const Eigen::VectorXd displacement =
            observation.R.row(row).transpose() - secant_reference_position_;
        const Eigen::VectorXd gradient =
            secant_reference_gradient_ + secant_hessian_ * displacement;
        const double prior_energy =
            secant_reference_energy_ +
            secant_reference_gradient_.dot(displacement) +
            0.5 * displacement.dot(secant_hessian_ * displacement);
        if (!std::isfinite(prior_energy) || !gradient.allFinite())
            throw std::runtime_error(
                "secant quadratic mean produced a non-finite prediction");
        if (write_energy_column)
            energy(row, 0) += prior_energy;
        else if (write_energy_row)
            energy(0, row) += prior_energy;
        if (write_gradient) gradient_out.row(row) += gradient.transpose();
    }
    if (write_energy) observation.E = std::move(energy);
    if (write_gradient) observation.G = std::move(gradient_out);
    ++secant_quadratic_prior_uses_;
}

void GaussianProcessRegression::addPhysicalPriorToObservation(
    Observation& observation) const
{
    if (!potentialPriorMeanActive() && !ffPriorMeanActive() &&
        !zblPriorMeanActive())
        return;
    const bool write_energy_column =
        observation.E.rows() == observation.R.rows() &&
        observation.E.cols() >= 1;
    const bool write_energy_row = observation.E.rows() == 1 &&
                                  observation.E.cols() == observation.R.rows();
    const bool write_gradient = observation.G.rows() == observation.R.rows() &&
                                observation.G.cols() == observation.R.cols();
    if ((observation.E.size() > 0 && !write_energy_column &&
         !write_energy_row) ||
        (observation.G.size() > 0 && !write_gradient))
        throw std::logic_error(
            "physical prior mean cannot be added to this observation");
    const bool write_energy = write_energy_column || write_energy_row;
    if (!write_energy && !write_gradient) return;
    auto energy = observation.E;
    auto gradient_out = observation.G;
    for (Eigen::Index row = 0; row < observation.R.rows(); ++row) {
        double prior_energy = 0.0;
        Eigen::VectorXd prior_gradient;
        if (!samplePhysicalPriorMean(observation.R.row(row).transpose(),
                                     prior_energy, prior_gradient))
            throw std::logic_error(
                "physical prior mean disappeared during composition");
        if (write_energy_column)
            energy(row, 0) += prior_energy;
        else if (write_energy_row)
            energy(0, row) += prior_energy;
        if (write_gradient) gradient_out.row(row) += prior_gradient.transpose();
    }
    if (write_energy) observation.E = std::move(energy);
    if (write_gradient) observation.G = std::move(gradient_out);
}

namespace {

// Same guards as the header subtraction. A non-finite evaluation is
// refused before that write, as the secant mean is.
template <typename Prior>
void refuseNonFinitePriorTargets(const Prior& prior, const Coord& positions,
                                 Eigen::Index energy_count,
                                 const Eigen::VectorXd& targets,
                                 const char* name)
{
    if (!prior.active() || positions.rows() != energy_count) return;
    const Eigen::Index required =
        energy_count + positions.rows() * positions.cols();
    if (targets.size() < required) return;
    for (Eigen::Index row = 0; row < positions.rows(); ++row) {
        const Eigen::VectorXd geometry = positions.row(row).transpose();
        const auto evaluation = prior.evaluate(geometry.transpose());
        if (!std::isfinite(evaluation.energy))
            throw std::runtime_error(std::string(name) +
                                     " prior mean produced a non-finite "
                                     "target");
        for (Eigen::Index component = 0; component < evaluation.gradient.size();
             ++component) {
            if (std::isfinite(evaluation.gradient(component))) continue;
            throw std::runtime_error(std::string(name) +
                                     " prior mean produced a non-finite "
                                     "target");
        }
    }
}

}  // namespace

void GaussianProcessRegression::subtractPriorMeanFromTargets(
    const Coord& positions, Eigen::Index energy_count,
    Eigen::VectorXd& targets) const
{
    if (potentialPriorMeanActive())
        refuseNonFinitePriorTargets(*potential_prior_mean_, positions,
                                    energy_count, targets, "potential");
    else if (ffPriorMeanActive())
        refuseNonFinitePriorTargets(*ff_prior_mean_, positions, energy_count,
                                    targets, "Morse");
    else if (zblPriorMeanActive())
        refuseNonFinitePriorTargets(*zbl_prior_mean_, positions, energy_count,
                                    targets, "ZBL");
    if (secant_quadratic_prior_active_)
        applySecantQuadraticPrior(positions, energy_count, targets);
    if (potentialPriorMeanActive()) {
        potential_prior_mean_->subtractFromTargets(positions, energy_count,
                                                   targets);
        return;
    }
    if (ffPriorMeanActive()) {
        ff_prior_mean_->subtractFromTargets(positions, energy_count, targets);
        return;
    }
    if (!zblPriorMeanActive()) return;
    zbl_prior_mean_->subtractFromTargets(positions, energy_count, targets);
}

void GaussianProcessRegression::addPriorMeanToObservation(
    Observation& observation) const
{
    auto saved_energy = observation.E;
    auto saved_gradient = observation.G;
    try {
        if (secant_quadratic_prior_active_) {
            addSecantQuadraticPrior(observation);
            addPhysicalPriorToObservation(observation);
            return;
        }
        if (!potentialPriorMeanActive() && !ffPriorMeanActive() &&
            !zblPriorMeanActive())
            return;
        const bool write_energy_column =
            observation.E.rows() == observation.R.rows() &&
            observation.E.cols() >= 1;
        const bool write_energy_row =
            observation.E.rows() == 1 &&
            observation.E.cols() == observation.R.rows();
        const bool write_gradient =
            observation.G.rows() == observation.R.rows() &&
            observation.G.cols() == observation.R.cols();
        // ZBL and Morse addToObservation leave a one-sided layout untouched.
        // samplePhysicalPriorMean refuses the +inf coincident-atom energy
        // that those writers would otherwise store.
        if (!write_gradient || (!write_energy_column && !write_energy_row))
            return;
        for (Eigen::Index row = 0; row < observation.R.rows(); ++row) {
            double prior_energy = 0.0;
            Eigen::VectorXd prior_gradient;
            if (!samplePhysicalPriorMean(observation.R.row(row).transpose(),
                                         prior_energy, prior_gradient))
                throw std::logic_error(
                    "physical prior mean disappeared during composition");
            if (write_energy_column)
                observation.E(row, 0) += prior_energy;
            else
                observation.E(0, row) += prior_energy;
            observation.G.row(row) += prior_gradient.transpose();
        }
    } catch (...) {
        observation.E = std::move(saved_energy);
        observation.G = std::move(saved_gradient);
        throw;
    }
}

void GaussianProcessRegression::evaluatePriorMeanTargets(
    const Eigen::VectorXd& positions, double& energy,
    Eigen::VectorXd& gradient) const
{
    energy = 0.0;
    gradient = Eigen::VectorXd::Zero(positions.size());
    const auto accept_physical = [&](const auto& evaluation, const char* name) {
        if (evaluation.gradient.size() != positions.size() ||
            !std::isfinite(evaluation.energy) ||
            !evaluation.gradient.allFinite())
            throw std::runtime_error(std::string(name) +
                                     " prior mean produced a non-finite "
                                     "target");
        energy += evaluation.energy;
        gradient += evaluation.gradient.transpose();
    };
    if (secant_quadratic_prior_active_) {
        if (positions.size() != secant_reference_position_.size() ||
            !positions.allFinite())
            throw std::logic_error(
                "secant quadratic mean requires a matching query");
        const Eigen::VectorXd displacement =
            positions - secant_reference_position_;
        gradient = secant_reference_gradient_ + secant_hessian_ * displacement;
        energy = secant_reference_energy_ +
                 secant_reference_gradient_.dot(displacement) +
                 0.5 * displacement.dot(secant_hessian_ * displacement);
        if (!std::isfinite(energy) || !gradient.allFinite())
            throw std::runtime_error(
                "secant quadratic mean produced a non-finite target");
        ++secant_quadratic_prior_uses_;
    }
    if (potentialPriorMeanActive()) {
        accept_physical(potential_prior_mean_->evaluate(positions.transpose()),
                        "potential");
        return;
    }
    if (ffPriorMeanActive()) {
        accept_physical(ff_prior_mean_->evaluate(positions.transpose()),
                        "Morse");
        return;
    }
    if (!zblPriorMeanActive()) return;
    accept_physical(zbl_prior_mean_->evaluate(positions.transpose()), "ZBL");
}

void GaussianProcessRegression::residualEnergyStatistics(
    const Observation& observation, double& mean, double& variance) const
{
    double maximum = 0.0;
    residualEnergyStatistics(observation, mean, variance, maximum);
}

void GaussianProcessRegression::residualEnergyStatistics(
    const Observation& observation, double& mean, double& variance,
    double& maximum) const
{
    mean = 0.0;
    variance = 0.0;
    maximum = 0.0;
    const Eigen::Index n = observation.E.size();
    if (n <= 0) return;

    const bool rows_match = observation.R.rows() == n;
    const bool subtract_secant =
        secant_quadratic_prior_active_ && rows_match &&
        observation.R.cols() == secant_reference_position_.size();
    const bool subtract_potential = potentialPriorMeanActive() && rows_match;
    const bool subtract_ff =
        !subtract_potential && ffPriorMeanActive() && rows_match;
    const bool subtract_zbl = !subtract_potential && !subtract_ff &&
                              zblPriorMeanActive() && rows_match;
    auto residual_energy = [&](Eigen::Index i) {
        double energy = observation.E(i);
        if (subtract_secant) {
            const Eigen::VectorXd displacement =
                observation.R.row(i).transpose() - secant_reference_position_;
            energy -= secant_reference_energy_ +
                      secant_reference_gradient_.dot(displacement) +
                      0.5 * displacement.dot(secant_hessian_ * displacement);
        }
        if (subtract_potential)
            energy -= potential_prior_mean_->energy(observation.R.row(i));
        else if (subtract_ff)
            energy -= ff_prior_mean_->energy(observation.R.row(i));
        else if (subtract_zbl)
            energy -= zbl_prior_mean_->energy(observation.R.row(i));
        return energy;
    };

    // sum(y^2) - (sum y)^2/n subtracts two quantities of size n*E_abs^2.
    // A 1e5 eV offset on a millielectronvolt sample cancels that difference
    // down to zero, and the output scale collapses with it. The second
    // moment about the mean never forms those products.
    // A non-finite residual stores 0, the RFF fallback. An all-finite
    // sum that overflows is recentered as scale * (scaled_sum / n).
    Eigen::VectorXd residual(n);
    double sum = 0.0;
    bool any_non_finite = false;
    maximum = -std::numeric_limits<double>::infinity();
    for (Eigen::Index i = 0; i < n; ++i) {
        residual(i) = residual_energy(i);
        if (!std::isfinite(residual(i))) any_non_finite = true;
        sum += residual(i);
        maximum = std::max(maximum, residual(i));
    }
    if (any_non_finite) {
        mean = 0.0;
        variance = 0.0;
        maximum = 0.0;
        return;
    }
    mean = sum / static_cast<double>(n);
    if (!std::isfinite(mean)) {
        double scale = 0.0;
        for (Eigen::Index i = 0; i < n; ++i)
            scale = std::max(scale, std::abs(residual(i)));
        if (std::isfinite(scale) && scale > 0.0) {
            double scaled_sum = 0.0;
            for (Eigen::Index i = 0; i < n; ++i)
                scaled_sum += residual(i) / scale;
            mean = scale * (scaled_sum / static_cast<double>(n));
        }
        if (!std::isfinite(mean)) {
            mean = 0.0;
            variance = 0.0;
            maximum = 0.0;
            return;
        }
    }
    if (n > 1) {
        double centered_sumsq = 0.0;
        for (Eigen::Index i = 0; i < n; ++i) {
            const double delta = residual(i) - mean;
            centered_sumsq += delta * delta;
        }
        variance = centered_sumsq > 0.0
                       ? centered_sumsq / static_cast<double>(n - 1)
                       : 0.0;
    }
}

EigenMatrix GaussianProcessRegression::symmetricMatrixInTrainingFactorLayout(
    const EigenMatrix& input) const
{
    if (!hasTrainingPermutation()) return input;
    return gpr::permuteSymmetricMatrix(input, training_permutation_);
}

void GaussianProcessRegression::initialize(const InputParameters& parameters,
                                           const AtomsConfiguration& conf_info)
{
    requireFiniteJitter(parameters.jitter_sigma2.value);
    if (!std::isfinite(parameters.gp_sigma2.value) ||
        !std::isfinite(parameters.sigma2.value) ||
        !std::isfinite(parameters.magnSigma2.value) ||
        !std::isfinite(parameters.constSigma2.value))
        throw std::invalid_argument(
            "covariance and likelihood variances must be finite");
    clearConditionedHessians();
    if (atomic_environment_model_) invalidateLikelihoodNoiseDependentState();
    atomic_environment_cutoff_ = std::isfinite(parameters.actdist_fro.value) &&
                                         parameters.actdist_fro.value > 0.0
                                     ? parameters.actdist_fro.value
                                     : 4.0;
    this->atoms_config = conf_info;
    configureLengthScaleTies(conf_info);
    if (parameters.gp_nonperiodic.value) {
        std::fill(std::begin(this->atoms_config.cell),
                  std::end(this->atoms_config.cell), 0.0);
    } else if (geometry::cellIsZero(this->atoms_config.cell)) {
        geometry::copyMicLattice(this->atoms_config.cell,
                                 parameters.cell_dimensions.value);
    }
    // Open axes carry zero rows, which every PairBox reads as open.
    geometry::zeroOpenAxes(this->atoms_config.cell,
                           {parameters.cell_periodic.value[0] != 0,
                            parameters.cell_periodic.value[1] != 0,
                            parameters.cell_periodic.value[2] != 0});
    configureZBLPriorMean(this->atoms_config);
    configureFFPriorMean(this->atoms_config);
    configurePotentialPriorMean(this->atoms_config);
    setOptimizationSubsetHistory(parameters.fps_history.value);
    fps_options.metric = parameters.fps_metric.value;
    // Classic joint [E, F] profiles evaluate PriorSqrtt, which divides by nu,
    // and both profiles read s2 for prior scales.
    if (usesClassicJointEnergyForcePrior(model_profile_) &&
        (!sexpat_cov_func || !sexpat_cov_func->useLogNormalMagnPrior())) {
        requirePositiveFinitePriorParameter("prior", "nu",
                                            parameters.prior_nu.value);
    }
    requirePositiveFinitePriorParameter("prior", "s2",
                                        parameters.prior_s2.value);
    PriorBase prior_parameters;

    use_precision_ = parameters.use_precision.value;
    sigma2 = parameters.gp_sigma2.value;
    jitter_sigma2 = parameters.jitter_sigma2.value;
    report_level = parameters.report_level.value;
    linalg::CusolverEighLib::setVerbose(report_level >= 3);
    use_alpha_k_predict_mean_ = parameters.use_alpha_k_predict_mean.value;
    use_alpha_k_laplace_mean_ = parameters.use_alpha_k_laplace_mean.value;
    laplace_skip_scg_threshold_ = parameters.laplace_skip_scg_threshold.value;
    use_training_geometry_handle_ =
        parameters.use_training_geometry_handle.value;
    detail::validateRigidNullDeflationConfiguration(
        parameters.use_rigid_null_deflation.value, principled_nugget_);
    use_rigid_null_deflation_ = parameters.use_rigid_null_deflation.value;
    rigid_deflation_.reset();
    rigid_deflation_diag_ = RigidDeflationDiagnostic{};
    profile_predict_mean_ = parameters.profile_predict_mean.value;
    profile_energy_split_ = parameters.profile_energy_split.value;
    profile_gradient_split_ = parameters.profile_gradient_split.value;
    log_training_geometry_ = parameters.log_training_geometry.value;
    log_rank_block_cholesky_ = false;
    if (parameters.log_rank_block_cholesky.value) {
        std::fprintf(stderr,
                     "warning: logRankBlockCholesky is deprecated and "
                     "ignored; rank-block Cholesky logging was removed\n");
    }
    scalapack_block_size_ = parameters.scalapack_block_size.value;
    scalapack_nprow_ = parameters.scalapack_nprow.value;
    cutlass_plugin_path_ = parameters.cutlass_plugin_path.value;
    configureDistributedTrainingGrid();
    linalg::cutlass::setPluginPath(cutlass_plugin_path_);

    if (hyperparameter_mode_override_.has_value()) {
        setHyperparameterOptimizationMode(*hyperparameter_mode_override_);
    } else {
        const auto mode = parameters.optimization_alg.value == "INLA_opt"
                              ? HyperparameterOptimizationMode::INLA
                          : parameters.optimization_alg.value == "MAP_LBFGS_opt"
                              ? HyperparameterOptimizationMode::MAP_LBFGS
                              : HyperparameterOptimizationMode::SCG;
        selectHyperparameterOptimizer(mode);
#ifdef USE_CERES
        if (parameters.optimization_alg.value == "Ceres_opt")
            optimizer_state_->optimizer.emplace<funcmin::Ceres>();
#endif
    }

    // Initialize Gaussian likelihood
    prior_parameters.setMu(parameters.prior_mu.value);
    prior_parameters.setNu(parameters.prior_nu.value);
    prior_parameters.setS2(parameters.prior_s2.value);
    lik_gaussian->setSigma2(parameters.sigma2.value);
    fitted_likelihood_sigma2_ = (std::isfinite(parameters.sigma2.value) &&
                                 parameters.sigma2.value > 0.0)
                                    ? parameters.sigma2.value
                                    : std::numeric_limits<double>::quiet_NaN();
    external_likelihood_noise_floor_sigma2_ =
        std::numeric_limits<double>::quiet_NaN();
    last_effective_training_sigma2_ = parameters.sigma2.value;

    // Initialize constant covariance function
    //    Field<double> lengthScale; <----- ? is it calculated or is in initial
    //    data?

    sexpat_cov_func->setMagnSigma2(parameters.magnSigma2.value);
    sexpat_cov_func->setConfInfo(this->atoms_config);
    auto& length_scales = sexpat_cov_func->getLengthScaleRef();
    if (!sexpat_cov_func->usesManifoldChart() &&
        length_scales.size() != conf_info.n_pt) {
        // The parameter domain follows the pair map even before a fit or
        // imported kernel supplies its physical length scales.
        length_scales = FieldMatrixd::Ones(1, conf_info.n_pt);
    }
    sexpat_cov_func->setPriorParametersSqrtt(prior_parameters);
    sexpat_cov_func->setPriorParametersGaussian(prior_parameters);
    sexpat_cov_func->setPriorParametersLogNormal(prior_parameters);

    // Initialize constant covariance function
    const_cov_fun->setConstSigma2(parameters.constSigma2.value);

    const bool check_derivative = parameters.check_derivative.value == "true";
    scg_opt_settings.common.check_derivative = check_derivative;
    scg_opt_settings.common.report_level = parameters.report_level.value;
    scg_opt_settings.common.max_iter = parameters.max_iter.value;
    scg_opt_settings.common.tolerance_func = parameters.tolerance_func.value;
    scg_opt_settings.common.tolerance_sol = parameters.tolerance_sol.value;
    scg_opt_settings.lambda_limit = parameters.lambda_limit.value;
    scg_opt_settings.lambda = parameters.lambda.value;
    scg_opt_settings.curvature_mode =
        parseScgCurvatureMode(parameters.curvature_mode.value);

    ceres_opt_settings.common.check_derivative = check_derivative;
    ceres_opt_settings.common.report_level = parameters.report_level.value;
    ceres_opt_settings.common.max_iter = parameters.max_iter.value;
    ceres_opt_settings.common.tolerance_func = parameters.tolerance_func.value;
    ceres_opt_settings.common.tolerance_sol = parameters.tolerance_sol.value;

    forgetRgminSessions();
    scg_stalled_ = false;
    scg_stall_scope_ = {};
    initialized_ = true;
    // Re-initialization updates optimizer settings and the kernel parameters
    // the caller just copied. A fitted posterior, including a Student-t
    // prefactor and alpha, stays until the next fit. Dropping it here both
    // changes predictions and leaves calculatePotential on an empty factor.
    ++laplace_model_revision_;
    laplace_posterior_.reset();
}

void GaussianProcessRegression::setModelProfile(GPModelProfile profile)
{
    if (usesClassicJointEnergyForcePrior(profile) && initialized_ &&
        sexpat_cov_func && !sexpat_cov_func->useLogNormalMagnPrior()) {
        requirePositiveFinitePriorParameter(
            "prior", "nu", sexpat_cov_func->getPriorParametersSqrtt().getNu());
    }
    if (atomic_environment_model_ && model_profile_ != profile)
        invalidateLikelihoodNoiseDependentState();
    model_profile_ = profile;
    scg_opt_settings.model_profile = profile;

    if (sexpat_cov_func) {
        sexpat_cov_func->setModelProfile(profile);
    }

    if (!usesClassicJointEnergyForcePrior(profile)) {
        // EXTENDED: leave solver, objective, normalization, and prior
        // knobs under their existing independent controls.
        return;
    }

    // Classic joint [E, F] profiles (CHEMGP, GPRD_ZBL): published Sexpat prior
    // density on raw targets with NLML/SCG. Clear experimental local/
    // RFF/PC overlays. A live InternalCoordinateChart stays attached so the
    // global tensor can be ManifoldEnergyForceKernel. Keep HS-SVD dual factor
    // if the caller enabled it.
    // Caller retains principled-nugget / ls-prior: forcing both off left the
    // classic posterior overconfident (Baker05 chain_var~1e-7 while true force
    // rose 1.3->2.1 under rejected recovery). 01-03 force_pass used NLML;
    // nugget defaults on in main_neb and is needed on larger Baker cells.
    setHyperparameterOptimizationMode(HyperparameterOptimizationMode::SCG);
    setHyperparameterObjectiveMode(HyperparameterObjectiveMode::NLML);
    setHssvdLocalActiveSetSize(0);
    setHssvdLocalPosteriorActiveSetSize(0);
    setDisableOutputNormalization(true);
    setRFFFeaturesRequested(0);
    clearHierarchicalPrior();
    if (sexpat_cov_func && (sexpat_cov_func->usesManifoldChart() ||
                            sexpat_cov_func->usesGeodesicHeatKernel()))
        configureExactCompositeKernel();
    // Refits use the objective stationarity test (Newton decrement under
    // SCG's solution tolerance), and fits stop at that same step scale.
    setFitStepStop(true);
    setObjectiveStationaritySkipAuto(true);

    // Residual ZBL prior mean stays an independent CLI/config flag: the
    // frozen gprd_zbl input.dat defaults leave it off; enabling it is a
    // deliberate residual-mean choice on top of the classic kernel.
    ++laplace_model_revision_;
    laplace_posterior_.reset();
}

// Per-pairtype descriptor spread (see the declaration in
// GaussianProcessRegression.h for the physical meaning). Shared by
// setHyperparameters (length-scale seeding) and
// performHyperparameterOptimization (scale-free MAP lengthscale-prior
// anchor rho0, see MapObjective.h) so there is one computation, not two
// that could silently drift apart.
bool GaussianProcessRegression::computePairtypeDescriptorScale(
    const Coord& R, const AtomsConfiguration& conf_info, Eigen::VectorXd& ls_k)
{
    return InverseDistanceDescriptor::pairtypeMotionScales(R, conf_info, ls_k);
}

void GaussianProcessRegression::applyPopulationPrior(
    const AtomsConfiguration& conf_info, const Eigen::VectorXd& ls_k,
    double own_s2_log)
{
    if (population_prior_.empty() || sexpat_cov_func == nullptr ||
        conf_info.n_pt <= 0)
        return;
    const auto entries = population_prior_.perPairtype(conf_info);
    const Eigen::Index count = conf_info.n_pt + 1;
    Eigen::VectorXd mu_log = sexpat_cov_func->hierarchicalPriorMu();
    if (mu_log.size() != count) {
        // No prior of the run's own: the population supplies the anchored
        // types, the others carry no term (a zero width) and the
        // amplitude keeps its own prior.
        mu_log = Eigen::VectorXd::Zero(count);
        const double magn = sexpat_cov_func->getMagnSigma2();
        mu_log(0) =
            std::isfinite(magn) && magn > 0.0 ? numerics::log(magn) : 0.0;
        for (Index_t k = 0; k < conf_info.n_pt; ++k) {
            const double lk = k < ls_k.size() ? ls_k(k) : 0.0;
            mu_log(k + 1) =
                std::isfinite(lk) && lk > 0.0 ? numerics::log(lk) : 0.0;
        }
    }
    Eigen::VectorXd s2_log_per = Eigen::VectorXd::Constant(count, own_s2_log);
    if (!(own_s2_log > 0.0)) s2_log_per(0) = 0.0;
    std::vector<char> anchored(static_cast<std::size_t>(conf_info.n_pt), 0);
    Index_t anchored_count = 0;
    for (Index_t k = 0; k < conf_info.n_pt; ++k) {
        const auto* entry = entries[static_cast<std::size_t>(k)];
        if (entry == nullptr || !(entry->log_length_sigma > 0.0)) continue;
        mu_log(k + 1) = entry->log_length_mu;
        s2_log_per(k + 1) = entry->log_length_sigma * entry->log_length_sigma;
        anchored[static_cast<std::size_t>(k)] = 1;
        ++anchored_count;
    }
    if (anchored_count == 0) return;
    sexpat_cov_func->setHierarchicalPrior(mu_log, own_s2_log, s2_log_per);
    sexpat_cov_func->setHierarchicalAnchorMask(std::move(anchored));
    if (!population_prior_reported_ && report_level >= 1) {
        log_man << "Population prior: " << anchored_count << " of "
                << conf_info.n_pt
                << " pair types anchored at the campaign's length scales.\n";
        population_prior_reported_ = true;
    }
}

double GaussianProcessRegression::gradientImpliedOutputScaleFloor(
    const Observation& all_obs) const
{
    if (all_obs.E.size() == 0 || all_obs.R.rows() <= 1 ||
        all_obs.G.rows() != all_obs.R.rows() || all_obs.G.cols() <= 0 ||
        !(jitter_sigma2 > 0.0) || !std::isfinite(jitter_sigma2))
        return 0.0;
    double gradient_sumsq = 0.0;
    Eigen::Index gradient_rows = 0;
    for (Eigen::Index row = 0; row < all_obs.G.rows(); ++row) {
        const double squared = all_obs.G.row(row).squaredNorm();
        if (!std::isfinite(squared)) continue;
        gradient_sumsq += squared;
        ++gradient_rows;
    }
    const Eigen::VectorXd centroid = all_obs.R.colwise().mean();
    double spread_sumsq = 0.0;
    for (Eigen::Index row = 0; row < all_obs.R.rows(); ++row)
        spread_sumsq +=
            (all_obs.R.row(row).transpose() - centroid).squaredNorm();
    const double candidate =
        std::sqrt(jitter_sigma2) *
        std::sqrt(gradient_sumsq / static_cast<double>(std::max<Eigen::Index>(
                                       gradient_rows, 1))) *
        std::sqrt(spread_sumsq / static_cast<double>(all_obs.R.rows()));
    if (!(std::isfinite(candidate) && candidate > 0.0)) return 0.0;
    return candidate;
}

// calculation for R_all2 should be moved out
void GaussianProcessRegression::setHyperparameters(
    const Observation& all_obs, const AtomsConfiguration& conf_info,
    const bool update_sexpat_cf_param, const bool update_const_cf_param,
    const bool update_sqrt_prior_param)
{
    ScopedPhaseTimer setup_timer(PhaseTimers::setup_seconds);
    detail::requireJointTrainingObservation(
        all_obs, "GaussianProcessRegression::setHyperparameters",
        /*allow_empty=*/true);
    if (atomic_environment_model_) {
        updateConfiguration(conf_info);
        clearModeRefitHint();
        invalidateLikelihoodNoiseDependentState();
        return;
    }
    if ((hasPendingActivePosteriorRefit() || hasPendingResidualModelRefit()) &&
        !update_sexpat_cf_param && !update_const_cf_param &&
        !update_sqrt_prior_param && canConditionActivePosterior(all_obs)) {
        active_refit_setup_skipped_ = true;
        return;
    }
    if (hasPendingActivePosteriorRefit() || hasPendingResidualModelRefit())
        clearModeRefitHint();
    active_posterior_.reset();
    const bool fixed_chart =
        sexpat_cov_func != nullptr && sexpat_cov_func->usesManifoldChart();
    const bool update_sexpat = update_sexpat_cf_param && !fixed_chart;
    const bool update_constant = update_const_cf_param && !fixed_chart;
    const bool update_sqrt_prior = update_sqrt_prior_param && !fixed_chart;
    if (update_sexpat || update_constant || update_sqrt_prior) {
        invalidateObjectiveStationarityHessian();
    }
    configureZBLPriorMean(conf_info);
    configureFFPriorMean(conf_info);
    configurePotentialPriorMean(conf_info);

    PriorBase prior_parameters;

    const bool has_energy = all_obs.E.size() > 0;
    const bool has_positions = all_obs.R.rows() > 0 && all_obs.R.cols() > 0;
    // The energy mean is the constant prior mean, needed in BOTH branches:
    // a zero-mean GP on raw absolute energies reverts every extrapolation
    // toward 0 eV absolute and inflates the signal-variance seed to
    // mean(y^2) ~ E_abs^2.
    const bool needs_output_statistics = true;
    const bool needs_prior_scale_update =
        sexpat_cov_func != nullptr && !fixed_chart;

    // Every later use of the kernel assumes it is allocated. Reject a
    // missing one before the first dereference, including the classic
    // nu check below.
    if (sexpat_cov_func == nullptr) {
        throw std::invalid_argument(
            "Sexpat covariance function is not allocated");
    }
    if (const_cov_fun == nullptr) {
        throw std::invalid_argument(
            "Constant covariance function is not allocated");
    }

#ifndef NDEBUG
    gpr::assertMsg(const_cov_fun != nullptr,
                   "Object of constant covariance function is not allocated!");
    gpr::assertMsg(sexpat_cov_func != nullptr,
                   "Object of sexpAt covariance function is not allocated!");
#endif

    // OUTPUT standardization (transform-at-the-GP-boundary): the GP trains on
    // standardized targets E~=(E-mean_E)/sigma_E and the Cartesian gradient
    // G~=G/sigma_E (= grad_R of the standardized energy; derived in
    // scripts/derive_gp_normalization.py). y_mean_/y_scale_ un-normalize
    // predictions. The signal scale is the unbiased target variance when a
    // Bayesian hyperparameter bracketing path needs it.
    const double captured_fitted_likelihood =
        lik_gaussian != nullptr ? fittedLikelihoodNoiseVariance()
                                : std::numeric_limits<double>::quiet_NaN();
    if (std::isfinite(captured_fitted_likelihood) &&
        captured_fitted_likelihood > 0.0) {
        fitted_likelihood_sigma2_ = captured_fitted_likelihood;
    }
    const double physical_likelihood_variance =
        lik_gaussian != nullptr
            ? ((std::isfinite(effectiveLikelihoodNoiseVariance()) &&
                effectiveLikelihoodNoiseVariance() > 0.0)
                   ? effectiveLikelihoodNoiseVariance()
                   : trainingToPhysicalNoiseVariance(lik_gaussian->getSigma2()))
            : 0.0;
    const double physical_signal_variance =
        trainingToPhysicalNoiseVariance(sexpat_cov_func->getMagnSigma2());
    const double physical_constant_variance =
        trainingToPhysicalNoiseVariance(const_cov_fun->getConstSigma2());
    const double previous_output_mean = y_mean_;
    const double previous_output_scale = y_scale_;
    double mean_y = 0.0;
    double target_variance = 0.0;
    double sigma_E = 0.0;
    if (needs_output_statistics && has_energy) {
        double max_y = 0.0;
        residualEnergyStatistics(all_obs, mean_y, target_variance, max_y);
        if (prior_mean_statistic_ == PriorMeanStatistic::Maximum &&
            std::isfinite(max_y))
            mean_y = max_y;
    }
    if (needs_output_statistics && has_energy && all_obs.E.size() > 1) {
        if (std::isfinite(target_variance) && target_variance > 0.0)
            sigma_E = std::sqrt(target_variance);
    }
    // The floor depends on the training rows only: the energy scale the
    // gradient data imply bounds the amplification of the standardized
    // gradient targets. It is covariant under an energy rescaling E -> cE
    // (the gradient scale and sigma_E both scale by c) and invariant under a
    // geometry rescaling R -> aR (|G| scales by 1/a, the spread by a).
    double scale_floor = 0.0;
    if ((output_scale_floor_ || output_scale_floor_once_) && has_energy)
        scale_floor = gradientImpliedOutputScaleFloor(all_obs);
    const bool have_scale =
        (std::isfinite(sigma_E) && sigma_E > 0.0) || scale_floor > 0.0;
    // Config-gated: the HS-SVD stable basis solves at cond=1 regardless of
    // target scale, so output standardization is optional there. Leaving raw
    // targets (y_scale_=1, y_mean_=0) exposes whether the prediction
    // cancellation actually harms the forces on the HS-SVD path.
    if (disable_output_normalization_) {
        // The flag disables SCALE standardization only (the HS-SVD stable
        // basis solves at cond=1 regardless of target scale). Mean
        // centering is a different object: the constant prior mean. The
        // constant-offset kernel is zeroed below under the assumption the
        // targets are centered, so the mean must be centered here too.
        //
        // FROZEN after the first data-bearing fit: any constant m is a
        // valid prior mean (posterior mean = m + k^T alpha); what matters
        // is that every row in the model is centered by the SAME m. The
        // HS-SVD basis appends rows incrementally between full rebuilds,
        // so a per-refit drifting mean labels same-region rows with
        // different targets -- an O(eV) drift against a 1e-2 eV noise
        // scale is a thousand-sigma self-contradiction the optimizer can
        // only explain by inflating the signal variance.
        if (!y_mean_frozen_ && has_energy && std::isfinite(mean_y)) {
            y_mean_ = mean_y;
            y_mean_frozen_ = true;
        }
        y_scale_ = 1.0;
    } else {
        if (!has_energy || std::isfinite(mean_y)) y_mean_ = mean_y;
        y_scale_ = have_scale ? std::max(sigma_E, scale_floor) : 1.0;
    }
    publishVirtualObservationNoiseScale();

    const bool output_transform_changed =
        y_mean_ != previous_output_mean || y_scale_ != previous_output_scale;
    bool invalidated_noise_state = false;
    if (lik_gaussian != nullptr &&
        std::isfinite(physical_likelihood_variance) &&
        physical_likelihood_variance >= 0.0) {
        const double training_variance =
            physicalToTrainingNoiseVariance(physical_likelihood_variance);
        if (std::isfinite(training_variance) && training_variance >= 0.0 &&
            training_variance != lik_gaussian->getSigma2()) {
            // Likelihood variance follows the same output transformation as
            // energies and Cartesian gradients, preserving its physical units.
            lik_gaussian->setSigma2(training_variance);
            invalidateLikelihoodNoiseDependentState();
            invalidated_noise_state = true;
        }
        last_effective_training_sigma2_ = lik_gaussian->getSigma2();
        if (std::isfinite(external_likelihood_noise_floor_sigma2_) &&
            external_likelihood_noise_floor_sigma2_ > 0.0 &&
            physical_likelihood_variance > 0.0) {
            sigma2 = physical_likelihood_variance;
        }
    }
    if (output_transform_changed) {
        if (!invalidated_noise_state) invalidateLikelihoodNoiseDependentState();
        restandardizeFittedTargets(
            RestandardizeDivision::OnlyWhenScaleConvertsUnits);
        // Targets changed, so representer weights for the previous y are stale
        // even when the kernel operator is unchanged.
        a.resize(0);
        is_decomposed_succesfully = false;
        solved_weights_signature_.predictive = false;
        serial_factor_signature_.predictive = false;
        serial_factor_signature_.valid = false;
        variance_solve_cache_.clear();
        invalidateTrainingFactorCache();
    }

    const double output_scale_ratio =
        (std::isfinite(previous_output_scale) && previous_output_scale > 0.0 &&
         std::isfinite(y_scale_) && y_scale_ > 0.0)
            ? previous_output_scale / y_scale_
            : 1.0;
    sexpat_cov_func->rescaleGeodesicHeatCovariance(output_scale_ratio *
                                                   output_scale_ratio);

    // A warm kernel retains its covariance in physical output units.
    // Signal and constant variances follow the same transform as noise.
    if (!(update_sexpat && update_constant)) {
        const double training_signal =
            physicalToTrainingNoiseVariance(physical_signal_variance);
        if (std::isfinite(training_signal) && training_signal >= 0.0)
            sexpat_cov_func->setMagnSigma2(training_signal);
    }
    if (!update_constant) {
        const double training_constant =
            physicalToTrainingNoiseVariance(physical_constant_variance);
        if (std::isfinite(training_constant) && training_constant >= 0.0)
            const_cov_fun->setConstSigma2(training_constant);
    }

    if (update_constant) {
        // Energy is mean-centred by the y_mean_ transform, so the GP models a
        // zero-mean residual; the constant-offset kernel contributes nothing.
        const_cov_fun->setConstSigma2(0.0);
    }

    if (update_sexpat) {
        if (update_constant) {
            sexpat_cov_func->setMagnSigma2(1.0);
        }
        sexpat_cov_func->getLengthScaleRef().resize(1, conf_info.n_pt);

        // INPUT standardization in the kernel's OWN inverse-distance feature
        // space (BoTorch/GPyTorch standard: scale inputs so the SE
        // length-scale prior is correct). Per pairtype l_k = std of descriptor
        // dimension k over the training set. This is the dimensionally correct
        // length scale (a Cartesian scale like sigma_E/sigma_G is the wrong
        // units for a descriptor-space kernel). The descriptor spread depends
        // on the sampled geometries, NOT the NEB image count, so l_k is
        // image-count-free and carries no Cartesian range divisor.
        // rho0_k anchor (per-pairtype descriptor std): shared with
        // performHyperparameterOptimization's scale-free MAP lengthscale
        // prior via computePairtypeDescriptorScale (see MapObjective.h).
        Eigen::VectorXd ls_k;
        bool have_descriptor_scale =
            computePairtypeDescriptorScale(all_obs.R, conf_info, ls_k);
        if (have_descriptor_scale) poolDescriptorScaleByTies(ls_k);
        // Data-derived width of the two-sided length-scale prior
        // (use_ls_prior_): the mean squared coefficient of variation of the
        // descriptors, i.e. the data's own relative log-scale spread. No magic
        // number.
        double ls_prior_s2_log = 0.0;
        if (has_positions && all_obs.R.rows() > 0) {
            Eigen::VectorXd phi;
            std::vector<Eigen::VectorXd> phi_rows;
            phi_rows.reserve(static_cast<size_t>(all_obs.R.rows()));
            for (Eigen::Index r = 0; r < all_obs.R.rows(); ++r) {
                Coord xr = all_obs.R.row(r);
                InverseDistanceDescriptor::compute(xr, conf_info, phi);
                phi_rows.push_back(phi);
            }
            // Prior width = var(log pairwise descriptor distance): the actual
            // spread of length scales present in the band, NOT the per-pairtype
            // descriptor-value CV^2. CV^2 collapses for a rigid simple system
            // (01 HCN) -> pins l -> flat posterior variance -> the acquisition
            // admits near-duplicates to the wall cap. Pairwise distances stay
            // informative even when each descriptor value barely varies. Data-
            // derived, no magic number.
            double dlog_sum = 0.0, dlog_sq = 0.0;
            long npair = 0;
            for (size_t a = 0; a < phi_rows.size(); ++a)
                for (size_t b = a + 1; b < phi_rows.size(); ++b) {
                    const double d = (phi_rows[a] - phi_rows[b]).norm();
                    if (d > 0.0 && std::isfinite(d)) {
                        const double ld = numerics::log(d);
                        dlog_sum += ld;
                        dlog_sq += ld * ld;
                        ++npair;
                    }
                }
            if (npair > 1) {
                const double m = dlog_sum / static_cast<double>(npair);
                const double v = dlog_sq / static_cast<double>(npair) - m * m;
                if (std::isfinite(v) && v > 0.0) ls_prior_s2_log = v;
            }
        }

        // Each pair type keeps its measured descriptor motion. Types with
        // no sampled motion use the inverse covalent bond length because
        // the kernel acts on 1/r, in inverse Angstrom.
        const priors::CovalentBondPrior bond_prior(conf_info);
        const Eigen::VectorXd chemical_scales =
            bond_prior.lengthScalePerPairtype().cwiseInverse();
        if (ls_k.size() != conf_info.n_pt) ls_k = chemical_scales;
        for (Index_t k = 0; k < conf_info.n_pt; ++k) {
            if (!std::isfinite(ls_k(k)) || ls_k(k) <= 0.0)
                ls_k(k) = chemical_scales(k);
            else if (ls_seed_chemical_floor_ &&
                     std::isfinite(chemical_scales(k)) &&
                     chemical_scales(k) > 0.0)
                ls_k(k) = std::max(ls_k(k), chemical_scales(k));
            sexpat_cov_func->getLengthScaleRef()(0, k) = ls_k(k);
        }
        if (conf_info.n_pt > 0) {
            // One scale per fitted parameter: each tie group counts once.
            const auto& ties = length_scale_ties_;
            if (ties.valid && ties.count() == conf_info.n_pt) {
                double sum = 0.0;
                int groups = 0;
                for (Index_t k = 0; k < conf_info.n_pt; ++k) {
                    if (ties.leader[k] != k) continue;
                    sum += ls_k(k);
                    ++groups;
                }
                seed_length_scale_ = sum / static_cast<double>(groups);
            } else {
                seed_length_scale_ = ls_k.mean();
            }
        }

        // use_ls_prior_: TWO-SIDED log-Gaussian length-scale prior centred on
        // the chemistry scale rho0_k (per-pairtype descriptor std) with width
        // ls_prior_s2_log = var(log pairwise descriptor distance), computed
        // above. It penalises BOTH collapse (l<<rho0 -> posterior variance
        // pins at prior, system 20) and over-smoothing (l>>rho0 -> mislocated
        // saddle/drift, system 10), with NO magic tail probability. Reuses
        // the hierarchical-Gaussian prior (log(theta) ~ N(mu_log, s2_log I));
        // mu_log[0]=log(magnSigma2) anchors the amplitude at the robust
        // energy spread. The log-distance width stays informative even on a
        // rigid simple system whose per-descriptor CV collapses (01 HCN),
        // because pairwise row distances span the fine-step-to-full-path
        // ratio structure. Opt-in via use_ls_prior_ (--ls-prior).
        const bool use_ls_prior =
            use_ls_prior_ && conf_info.n_pt > 0 && have_descriptor_scale &&
            ls_prior_s2_log > 0.0 && std::isfinite(ls_prior_s2_log);
        if (use_ls_prior) {
            Eigen::VectorXd mu_log(conf_info.n_pt + 1);
            // Anchor the magnSigma2 (signal-variance) prior MEAN to the data's
            // energy spread -- a STABLE scale -- not the drifting current
            // magnSigma2. Re-centering the prior on getMagnSigma2() each refit
            // imposes no constraint on the amplitude: SCG ratchets magnSigma2
            // up on a rough PES and the posterior variance (proportional to
            // magnSigma2) blows up unboundedly (system 20: max posterior var ->
            // 1e5, the band steps into extrapolation and never relaxes so the
            // CI never activates). var(observed energies) is the textbook GP
            // signal- variance scale and is data-derived (no magic number); the
            // prior now pulls the amplitude back toward the data scale instead
            // of chasing it. Falls back to the current magnSigma2 only if the
            // energy spread is unavailable/degenerate. ROBUST energy signal
            // variance (sigma = 1.4826 * MAD), matching the SCG magnSigma2
            // ceiling: a plain Var(E) is inflated by the transient clash
            // geometries the band samples during active learning, which would
            // push the magnSigma2 prior mean up and let the posterior variance
            // blow up. The MAD tracks the barrier-scale spread of the reaction
            // path and ignores the clash tail. No tunable.
            std::vector<double> evals;
            evals.reserve(static_cast<std::size_t>(all_obs.E.size()));
            for (Eigen::Index r = 0; r < all_obs.E.rows(); ++r)
                for (Eigen::Index c = 0; c < all_obs.E.cols(); ++c) {
                    const double ev = all_obs.E(r, c);
                    if (std::isfinite(ev)) evals.push_back(ev);
                }
            const long e_n = static_cast<long>(evals.size());
            double signal_var = 0.0;
            if (e_n > 1) {
                std::vector<double> s = evals;
                std::sort(s.begin(), s.end());
                const auto med = [](std::vector<double>& v) {
                    const std::size_t m = v.size();
                    return (m % 2) ? v[m / 2] : 0.5 * (v[m / 2 - 1] + v[m / 2]);
                };
                const double e_median = med(s);
                std::vector<double> ad(evals.size());
                for (std::size_t i = 0; i < evals.size(); ++i)
                    ad[i] = std::abs(evals[i] - e_median);
                std::sort(ad.begin(), ad.end());
                const double mad = med(ad);
                const double robust_var = (1.4826 * mad) * (1.4826 * mad);
                // When more than half the energies tie, as the two
                // symmetry-equivalent endpoints of a three-row band do, the
                // MAD is their round-off. A robust spread inside the
                // likelihood noise does not resolve the signal, so the plain
                // variance anchors it.
                const double noise_variance =
                    std::isfinite(physical_likelihood_variance)
                        ? std::max(physical_likelihood_variance, 0.0)
                        : 0.0;
                if (std::isfinite(robust_var) && robust_var > noise_variance) {
                    signal_var = robust_var;
                } else {
                    double e_mean = 0.0;
                    for (double v: evals)
                        e_mean += v;
                    e_mean /= static_cast<double>(e_n);
                    for (double v: evals)
                        signal_var += (v - e_mean) * (v - e_mean);
                    signal_var /= static_cast<double>(e_n);
                }
            }
            const double ms2 = sexpat_cov_func->getMagnSigma2();
            mu_log(0) =
                (std::isfinite(signal_var) && signal_var > 0.0)
                    ? numerics::log(signal_var)
                    : ((std::isfinite(ms2) && ms2 > 0.0) ? numerics::log(ms2)
                                                         : 0.0);
            // Anchor the length-scale prior MEAN to the STABLE per-pairtype
            // descriptor std ls_k(k) (the data's own natural length scale,
            // computed above as the seed), NOT the drifting current length
            // scale. Re-centering mu_log on getLengthScaleRef() each refit
            // imposed no constraint: SCG ratchets l upward on the sparse early
            // band, the surface over-smooths, the posterior variance collapses
            // to ~1e-4 (confidently wrong) and the band wanders to a spurious
            // high saddle (hard Baker cells 04/09/16/20). ls_k is the length-
            // scale analogue of the var(energies) magnSigma2 anchor above:
            // data-derived, no magic number, measured from the actual band
            // (including strained/partial saddle bonds).
            for (Index_t k = 0; k < conf_info.n_pt; ++k) {
                const double lk = ls_k(k);
                mu_log(k + 1) =
                    (std::isfinite(lk) && lk > 0.0) ? numerics::log(lk) : 0.0;
            }
            sexpat_cov_func->clearPcLengthScalePrior();
            sexpat_cov_func->setHierarchicalPrior(mu_log, ls_prior_s2_log);
        } else {
            sexpat_cov_func->clearHierarchicalPrior();
            sexpat_cov_func->clearPcLengthScalePrior();
        }
        // The population prior (the campaign's fits of the same element
        // pair) anchors the pair types it has seen at its location with
        // its width, the hierarchy's second level, whether or not the
        // run's own hierarchical prior is in force: the anchored types
        // carry a log-Gaussian in every prior branch of the kernel
        // (setHierarchicalAnchorMask), the others keep what they had.
        applyPopulationPrior(conf_info, ls_k,
                             use_ls_prior ? ls_prior_s2_log : 0.0);
    }

    // nu is the configured degrees of freedom of the classic Student-t
    // prior, not a data-seeded hyperparameter. The magnitude density
    // divides by it whenever that prior is active, including when this
    // call does not rescale s2. Only a classic profile evaluates that
    // density, so a non-positive nu is rejected there rather than
    // replaced. An extended model, and a classic model on the log-normal
    // magnitude prior, keeps its unused prior untouched. The covariance
    // function was rejected above when missing, before this dereference.
    if (usesClassicJointEnergyForcePrior(model_profile_) &&
        !sexpat_cov_func->useLogNormalMagnPrior()) {
        requirePositiveFinitePriorParameter(
            "Student-t prior", "nu",
            sexpat_cov_func->getPriorParametersSqrtt().getNu());
    }

    if (update_sqrt_prior && std::isfinite(target_variance) &&
        target_variance > 0.0) {
        prior_parameters = sexpat_cov_func->getPriorParametersSqrtt();
        prior_parameters.setS2(target_variance);
        sexpat_cov_func->setPriorParametersSqrtt(prior_parameters);
    }

    if (needs_prior_scale_update && std::isfinite(seed_length_scale_) &&
        seed_length_scale_ > 0.0) {
        prior_parameters = sexpat_cov_func->getPriorParametersGaussian();
        prior_parameters.setS2(seed_length_scale_ * seed_length_scale_);
        sexpat_cov_func->setPriorParametersGaussian(prior_parameters);
    }

    ++laplace_model_revision_;
    laplace_posterior_.reset();
    // Laplace / integrated variance depends on the prior and the targets.
    // The solve cache key does not, so a prior-only update would replay it.
    variance_solve_cache_.clear();
}

GaussianProcessRegression::LaplacePosteriorStamp
GaussianProcessRegression::currentLaplacePosteriorStamp() const
{
    LaplacePosteriorStamp stamp;
    stamp.model_revision = laplace_model_revision_;
    stamp.theta_includes_likelihood_noise = theta_includes_likelihood_noise_;
    stamp.model_profile = model_profile_;
    stamp.zbl_mean = use_zbl_prior_mean_;
    stamp.ff_mean = use_ff_prior_mean_;
    stamp.potential_mean = prior_mean_potential_;
    stamp.sigma2_value = sigma2;
    stamp.likelihood_sigma2 = lik_gaussian ? lik_gaussian->getSigma2() : 0.0;
    stamp.jitter_sigma2_value = jitter_sigma2;
    stamp.theta_star = packInlaHyperparameters();
    stamp.const_parameters =
        const_cov_fun ? const_cov_fun->combineParameters() : Eigen::VectorXd{};
    stamp.lik_parameters =
        lik_gaussian ? lik_gaussian->combineParameters() : Eigen::VectorXd{};
    if (sexpat_cov_func) {
        stamp.chart = sexpat_cov_func->manifoldChart();
        stamp.heat = sexpat_cov_func->geodesicHeatKernel();
        stamp.sexpat_gaussian_prior = priorParametersVector(
            sexpat_cov_func->getPriorParametersGaussian());
        stamp.sexpat_sqrtt_prior =
            priorParametersVector(sexpat_cov_func->getPriorParametersSqrtt());
        stamp.sexpat_pair_cutoff = sexpat_cov_func->getConfInfo().pair_cutoff;
        stamp.sexpat_pair_cutoff_width =
            sexpat_cov_func->getConfInfo().pair_cutoff_width;
    }
    stamp.R_rows = R_matrix.rows();
    stamp.R_cols = R_matrix.cols();
    stamp.R_indices_size = R_indices.size();
    stamp.y_train_size = energy_and_gradient.size();
    stamp.atom_n_pt = atoms_config.n_pt;

#ifdef GPR_LINALG_SCALAPACK
    int mpi_init = 0;
    MPI_Initialized(&mpi_init);
    if (mpi_init) {
        MPI_Comm_rank(mpiContext().comm, &stamp.mpi_rank);
        MPI_Comm_size(mpiContext().comm, &stamp.mpi_size);
    }
#endif

    return stamp;
}

GaussianProcessRegression::LaplacePosteriorSignature
GaussianProcessRegression::currentLaplacePosteriorSignature(
    const LaplacePosteriorStamp& stamp) const
{
    ++laplace_posterior_signature_builds_for_testing_;
    LaplacePosteriorSignature signature;
    signature.stamp = stamp;
    signature.mpi_rank = stamp.mpi_rank;
    signature.mpi_size = stamp.mpi_size;
    signature.theta_includes_likelihood_noise =
        stamp.theta_includes_likelihood_noise;
    signature.sigma2_value = stamp.sigma2_value;
    signature.likelihood_sigma2 = stamp.likelihood_sigma2;
    signature.jitter_sigma2_value = stamp.jitter_sigma2_value;
    signature.theta_star = stamp.theta_star;
    signature.const_parameters = stamp.const_parameters;
    signature.lik_parameters = stamp.lik_parameters;
    signature.sexpat_gaussian_prior = stamp.sexpat_gaussian_prior;
    signature.sexpat_sqrtt_prior = stamp.sexpat_sqrtt_prior;
    signature.R_matrix_snapshot = R_matrix;
    signature.R_indices_snapshot = R_indices;
    signature.y_train = energy_and_gradient;
    signature.atom_positions = atoms_config.positions;
    signature.atom_is_frozen = atoms_config.is_frozen;
    signature.atom_id = atoms_config.id;
    signature.atom_atomic_nrs = atoms_config.atomicNrs;
    signature.atom_type = atoms_config.type;
    signature.atom_pairtype = atoms_config.pairtype;
    signature.atom_n_pt = atoms_config.n_pt;
    signature.atoms_froz_active_positions =
        atoms_config.atoms_froz_active.positions;
    signature.atoms_froz_active_type = atoms_config.atoms_froz_active.type;
    signature.atoms_froz_inactive_positions =
        atoms_config.atoms_froz_inactive.positions;
    signature.atoms_froz_inactive_type = atoms_config.atoms_froz_inactive.type;
    signature.atoms_mov_positions = atoms_config.atoms_mov.positions;
    signature.atoms_mov_type = atoms_config.atoms_mov.type;

    return signature;
}

GaussianProcessRegression::LaplacePosteriorSignature
GaussianProcessRegression::currentLaplacePosteriorSignature() const
{
    return currentLaplacePosteriorSignature(currentLaplacePosteriorStamp());
}

bool GaussianProcessRegression::recallCachedVarianceSolve(Observation& query)
{
    if (query.R.rows() <= 0 || query.R.cols() <= 0) return false;
    const double calibration = reportedVarianceCalibrationFactor();
    for (auto it = variance_solve_cache_.rbegin();
         it != variance_solve_cache_.rend(); ++it) {
        const auto& cached = *it;
        const double sigma2 =
            lik_gaussian != nullptr ? lik_gaussian->getSigma2() : 0.0;
        const std::uint64_t noise_revision =
            lik_gaussian != nullptr ? lik_gaussian->geometryNoiseRevision() : 0;
        if (cached.epoch != factor_epoch_ ||
            cached.active != static_cast<bool>(active_posterior_) ||
            cached.hssvd != use_hssvd_backend_ ||
            cached.stable_variance !=
                linalg::stablePosteriorVarianceEnabled() ||
            cached.rff != rff_replaces_exact_ ||
            cached.convention != variance_convention_ ||
            cached.mode != uncertainty_mode_ ||
            cached.precision != use_precision_ ||
            cached.subset_footprint != variance_subset_footprint_ ||
            cached.subset_configurations != variance_subset_configurations_ ||
            cached.subset_ids != variance_subset_forced_ids_ ||
            cached.sigma2 != sigma2 ||
            cached.predictive_scale != predictiveVarianceScale() ||
            cached.geometry_noise_revision != noise_revision ||
            cached.output_scale != y_scale_ ||
            cached.calibration != calibration ||
            cached.positions.rows() != query.R.rows() ||
            cached.positions.cols() != query.R.cols() ||
            !(cached.positions.array() == query.R.array()).all())
            continue;
        query.E = cached.energy;
        query.G = cached.gradient;
        ++variance_solve_cache_hits_for_testing_;
        return true;
    }
    return false;
}

void GaussianProcessRegression::storeCachedVarianceSolve(
    const Observation& query)
{
    if (query.R.rows() <= 0 || query.E.size() == 0 || query.G.size() == 0 ||
        !query.E.allFinite() || !query.G.allFinite() ||
        (query.E.array() < 0.0).any() || (query.G.array() < 0.0).any())
        return;
    CachedVarianceSolve cached;
    cached.epoch = factor_epoch_;
    cached.output_scale = y_scale_;
    cached.calibration = reportedVarianceCalibrationFactor();
    cached.convention = variance_convention_;
    cached.mode = uncertainty_mode_;
    cached.active = static_cast<bool>(active_posterior_);
    cached.hssvd = use_hssvd_backend_;
    cached.stable_variance = linalg::stablePosteriorVarianceEnabled();
    cached.rff = rff_replaces_exact_;
    cached.precision = use_precision_;
    cached.subset_footprint = variance_subset_footprint_;
    cached.subset_configurations = variance_subset_configurations_;
    cached.subset_ids = variance_subset_forced_ids_;
    cached.sigma2 = lik_gaussian != nullptr ? lik_gaussian->getSigma2() : 0.0;
    cached.predictive_scale = predictiveVarianceScale();
    cached.geometry_noise_revision =
        lik_gaussian != nullptr ? lik_gaussian->geometryNoiseRevision() : 0;
    cached.positions = query.R;
    cached.energy = query.E;
    cached.gradient = query.G;
    variance_solve_cache_.push_back(std::move(cached));
    if (variance_solve_cache_.size() > 8)
        variance_solve_cache_.erase(variance_solve_cache_.begin());
}

void GaussianProcessRegression::captureSerialFactorSignature(
    SerialFactorSignature& signature) const
{
    signature = SerialFactorSignature{};
    EigenMatrix rows = R_matrix;
    Eigen::VectorXd indices = R_indices;
    if (hasTrainingPermutation()) {
        rows = rowsInTrainingFactorLayout(R_matrix);
        indices = permuteTrainingVector(R_indices);
    }
    signature.rows = rows;
    signature.indices = indices;
    signature.constant = permuteTrainingVector(
        detail::constantCovarianceUpdate(const_cov_fun.get(), R_indices));
    signature.jitter_sigma2 = jitter_sigma2;
    signature.nugget_coefficient = kernelNuggetCoefficient(rows.rows());
    if (lik_gaussian != nullptr)
        signature.noise = lik_gaussian->evaluateTrainingVariance(rows);
    if (sexpat_cov_func != nullptr) {
        signature.theta = sexpat_cov_func->combineParameters();
        signature.manifold_chart = sexpat_cov_func->usesManifoldChart();
        signature.geodesic_heat = sexpat_cov_func->usesGeodesicHeatKernel();
        signature.chart_identity = sexpat_cov_func->manifoldChart();
        signature.heat_identity = sexpat_cov_func->geodesicHeatKernel();
        signature.kernel_geometry = sexpat_cov_func->getConfInfo();
        signature.far_field_radius = sexpat_cov_func->farFieldRadius();
    }
    signature.correction = use_correction_;
    signature.rigid = use_rigid_null_deflation_;
    signature.rff = rff_replaces_exact_;
    signature.rff_features = rff_features_;
    signature.hssvd = use_hssvd_backend_;
}

bool GaussianProcessRegression::serialFactorOperatorMatches(
    const SerialFactorSignature& signature) const
{
    if (sexpat_cov_func == nullptr || lik_gaussian == nullptr) return false;
    if (signature.correction != use_correction_ ||
        signature.rigid != use_rigid_null_deflation_ ||
        signature.jitter_sigma2 != jitter_sigma2)
        return false;
    const Eigen::Index n = R_matrix.rows();
    if (n <= 0 || R_indices.size() != n || signature.rows.rows() != n ||
        signature.rows.cols() != R_matrix.cols() ||
        signature.indices.size() != n || signature.noise.size() != n ||
        signature.constant.size() != n || signature.theta.size() == 0)
        return false;
    const EigenMatrix rows = rowsInTrainingFactorLayout(R_matrix);
    const Eigen::VectorXd indices = permuteTrainingVector(R_indices);
    if (!(signature.rows.array() == rows.array()).all() ||
        !(signature.indices.array() == indices.array()).all())
        return false;
    if (sexpat_cov_func->usesManifoldChart() != signature.manifold_chart ||
        sexpat_cov_func->usesGeodesicHeatKernel() != signature.geodesic_heat ||
        signature.chart_identity != sexpat_cov_func->manifoldChart() ||
        signature.heat_identity != sexpat_cov_func->geodesicHeatKernel() ||
        !detail::sameSexpatGeometry(
            signature.kernel_geometry, sexpat_cov_func->getConfInfo(),
            signature.far_field_radius, sexpat_cov_func->farFieldRadius()))
        return false;
    if (signature.theta != sexpat_cov_func->combineParameters() ||
        signature.nugget_coefficient != kernelNuggetCoefficient(n))
        return false;
    const Eigen::VectorXd noise = lik_gaussian->evaluateTrainingVariance(rows);
    const Eigen::VectorXd constant = permuteTrainingVector(
        detail::constantCovarianceUpdate(const_cov_fun.get(), R_indices));
    // Zero signal variance packs as -inf. That value compares equal and is a
    // real kernel. NaN does not compare equal, so a non-finite length misses.
    return noise.size() == n && constant.size() == n &&
           (noise.array() == signature.noise.array()).all() &&
           (constant.array() == signature.constant.array()).all() &&
           noise.allFinite() && std::isfinite(signature.jitter_sigma2) &&
           signature.jitter_sigma2 >= 0.0 &&
           std::isfinite(signature.nugget_coefficient) &&
           signature.nugget_coefficient >= 0.0 &&
           std::isfinite(signature.far_field_radius);
}

bool GaussianProcessRegression::serialFactorSignatureMatches(
    const SerialFactorSignature& signature) const
{
    // The objective factor records the operator and leaves predictive false.
    // hssvd on that record is not the backend flag: a resident Cholesky stays
    // the predictive factor until the operator itself changes.
    return signature.predictive && signature.hssvd == use_hssvd_backend_ &&
           signature.rff == rff_replaces_exact_ &&
           signature.rff_features == rff_features_ &&
           serialFactorOperatorMatches(signature);
}

bool GaussianProcessRegression::predictivePosteriorReady() const
{
    if (rff_replaces_exact_) return rff_features_ > 0 && rff_model_.isBuilt();
#ifdef GPR_LINALG_KOKKOS
    if (hasDevicePosterior() && !device_targets_placeholder_) return true;
#endif
    const bool spectral =
        use_hssvd_backend_ && hssvd_basis_valid_ && hssvd_basis_.rank() > 0 &&
        hssvd_basis_.numObs() == energy_and_gradient.size() &&
        hssvd_p_.size() == hssvd_basis_.rank() && hssvd_p_.allFinite();
    if (spectral && hssvd_dual_kernel_)
        return hssvd_dual_predict_weights_.size() == R_matrix.rows() &&
               hssvd_dual_predict_weights_.allFinite();
    // A non-dual basis without its reduced weights is the descriptor
    // fallback after a rank-zero kernel factorize. Those empty weights are
    // not a posterior. The dense representer weights have to be present
    // before that basis may be treated as current.
    if (spectral) return a.size() == R_matrix.rows() && a.allFinite();
    return a.size() == R_matrix.rows() && a.size() > 0 && a.allFinite() &&
           hasTrainingCholeskyFactor(R_matrix.rows());
}

bool GaussianProcessRegression::livePredictiveOperatorFinite() const
{
    if (sexpat_cov_func == nullptr || lik_gaussian == nullptr) return false;
    // The packed theta is a logarithm. A zero signal variance is a usable
    // kernel and packs as -inf, so finiteness is judged on the values that
    // enter K. A NaN length or a non-positive length is not usable.
    const double magn = sexpat_cov_func->getMagnSigma2();
    const auto& lengths = sexpat_cov_func->getLengthScaleRef();
    if (!std::isfinite(magn) || magn < 0.0 || lengths.size() == 0 ||
        !lengths.allFinite() || (lengths.array() <= 0.0).any() ||
        !std::isfinite(jitter_sigma2) || jitter_sigma2 < 0.0)
        return false;
    if (const_cov_fun != nullptr) {
        const double const_s2 = const_cov_fun->getConstSigma2();
        if (!std::isfinite(const_s2) || const_s2 < 0.0) return false;
    }
    const double nugget = kernelNuggetCoefficient(R_matrix.rows());
    if (!std::isfinite(nugget) || nugget < 0.0 ||
        !std::isfinite(sexpat_cov_func->farFieldRadius()))
        return false;
    const Eigen::VectorXd noise =
        lik_gaussian->evaluateTrainingVariance(R_matrix);
    return noise.size() == R_matrix.rows() && noise.allFinite();
}

bool GaussianProcessRegression::predictiveWeightsSolvedForLiveOperator() const
{
    return solved_weights_signature_.predictive &&
           serialFactorOperatorMatches(solved_weights_signature_);
}

void GaussianProcessRegression::noteSolvedWeightsForResidentFactor()
{
    // The representer weights were just solved against the resident factor.
    // A later factorization records a new operator and leaves those weights
    // in place, so this stamp has to name the factor that produced them.
    // A solve against any other factor drops the stamp.
    if (a.size() == R_matrix.rows() && a.size() > 0 && a.allFinite() &&
        hasTrainingCholeskyFactor(R_matrix.rows()) &&
        serialFactorOperatorMatches(serial_factor_signature_)) {
        solved_weights_signature_ = serial_factor_signature_;
        solved_weights_signature_.predictive = true;
        return;
    }
    solved_weights_signature_.predictive = false;
}

void GaussianProcessRegression::notePredictiveFactorSignature()
{
    const bool cholesky_resident = !rff_replaces_exact_ &&
                                   hasTrainingCholeskyFactor(R_matrix.rows()) &&
                                   !use_correction_;
    captureSerialFactorSignature(serial_factor_signature_);
    const bool theta_comparable = serial_factor_signature_.theta.size() > 0 &&
                                  (serial_factor_signature_.theta.array() ==
                                   serial_factor_signature_.theta.array())
                                      .all();
    serial_factor_signature_.predictive =
        predictivePosteriorReady() && sexpat_cov_func != nullptr &&
        lik_gaussian != nullptr && serial_factor_signature_.rows.rows() > 0 &&
        theta_comparable;
    serial_factor_signature_.valid = cholesky_resident &&
                                     serial_factor_signature_.predictive &&
                                     theta_comparable;
    serial_factor_rigid_deflation_enabled_ = use_rigid_null_deflation_;
    // A predictive capture was just solved for this operator, or the
    // shortcut already matched the weights to it, so the stamp follows
    // that capture. A capture that is not predictive clears the stamp.
    // A later factor that is not the posterior does not keep the previous
    // weights marked current.
    if (serial_factor_signature_.predictive)
        solved_weights_signature_ = serial_factor_signature_;
    else
        solved_weights_signature_.predictive = false;
}

void GaussianProcessRegression::discardStalePredictiveFactor(
    const bool keep_random_features)
{
    // The variance cache and the subset factor are keyed by the factor
    // epoch, not by the kernel. Drop both, and drop the spectral weights,
    // so the next prediction cannot solve a new cross-covariance against
    // the previous factor. The signature stays predictive-false until the
    // rebuild notes it, so a failed rebuild is tried again.
    ++factor_epoch_;
    ++laplace_model_revision_;
    variance_solve_cache_.clear();
    variance_subset_epoch_ = 0;
    variance_subset_ids_.clear();
    variance_subset_backend_.reset();
    variance_subset_factor_.resize(0, 0);
    variance_subset_rows_.resize(0, 0);
    variance_subset_indices_.resize(0);
    clearHssvdBasisState();
    if (!keep_random_features) {
        rff_replaces_exact_ = false;
        rff_features_ = 0;
        rff_standardized_targets_ = false;
        rff_model_.discardBuiltState();
    }
    serial_factor_signature_.predictive = false;
    serial_factor_signature_.valid = false;
    solved_weights_signature_.predictive = false;
    invalidateTrainingFactorCache();
}

void GaussianProcessRegression::reconcilePredictiveFactorWithHyperparameters()
{
    // An active posterior freezes its own kernel copy. An atomic model has
    // its own posterior. A rebuild already on the stack must not discard
    // the factor it is installing.
    if (atomic_environment_model_ || active_posterior_ ||
        predictive_reconcile_depth_ > 0)
        return;
    if (R_matrix.rows() <= 0 || R_indices.size() != R_matrix.rows() ||
        energy_and_gradient.size() != R_matrix.rows())
        return;
    // No factor has been recorded. Weights installed by the caller, including
    // the feature selector's exact Gram, stay in place. An empty model
    // predicts NaN.
    if (serial_factor_signature_.theta.size() == 0 &&
        serial_factor_signature_.rows.rows() == 0)
        return;
    if (serialFactorSignatureMatches(serial_factor_signature_)) return;
    if (sexpat_cov_func == nullptr || lik_gaussian == nullptr) return;

    PredictiveReconcileGuard guard(*this);
    // A factor recorded for operator S validates only weights solved for S.
    // decomposeCovarianceMatrix records S and leaves the previous representer
    // weights and dual basis in place. Weights already solved for S stay:
    // refreshing them recomputes the leave-one-out calibration. A mismatch
    // does not re-solve against that factor. The objective's factor can
    // carry a rescue shift that is not the predictive posterior, so the
    // weights and the HS-SVD basis are rebuilt below.
    if (!rff_replaces_exact_ && predictiveWeightsSolvedForLiveOperator() &&
        predictivePosteriorReady() &&
        serialFactorOperatorMatches(serial_factor_signature_) &&
        hasTrainingCholeskyFactor(R_matrix.rows()) &&
        livePredictiveOperatorFinite()) {
        is_decomposed_succesfully = true;
        notePredictiveFactorSignature();
        return;
    }
    if (!livePredictiveOperatorFinite()) {
        // A non-finite operator must not keep serving the previous factor,
        // and it must not throw: the minimizer and the dimer treat a
        // non-finite prediction as a stop. The approximation mode stays, so
        // the next finite operator rebuilds the same posterior.
        const bool weights_resident =
            serial_factor_signature_.predictive || is_decomposed_succesfully ||
            a.size() != 0 || hssvd_p_.size() != 0 || rff_model_.isBuilt() ||
            hasTrainingCholeskyFactor(R_matrix.rows());
        if (weights_resident) {
            discardStalePredictiveFactor(true);
            rff_model_.discardBuiltState();
        }
        return;
    }
    const bool rebuild_rff = rff_replaces_exact_ && rff_features_ > 0 &&
                             full_fit_observations_.R.rows() > 0;
    const bool layered_rff = !rebuild_rff && rff_features_ > 0 &&
                             rff_model_.isBuilt() &&
                             full_fit_observations_.R.rows() > 0;
    const bool rff_standardized = rff_standardized_targets_;
    const int rff_count = rff_features_;
    discardStalePredictiveFactor(rebuild_rff || layered_rff);
    if (R_matrix.rows() <= 0 || R_indices.size() != R_matrix.rows() ||
        energy_and_gradient.size() != R_matrix.rows())
        throw std::logic_error("fitted posterior rows are inconsistent");
    if (rebuild_rff) {
        if (rff_standardized)
            buildValidatedRFFModel(full_fit_observations_, rff_count);
        else
            buildRFFModel(full_fit_observations_, rff_count);
        rff_replaces_exact_ = true;
        is_decomposed_succesfully = true;
        if (!predictivePosteriorReady())
            throw std::runtime_error("cannot materialize the fitted posterior");
        notePredictiveFactorSignature();
        return;
    }
    if (layered_rff) {
        if (rff_standardized)
            buildValidatedRFFModel(full_fit_observations_, rff_count);
        else
            buildRFFModel(full_fit_observations_, rff_count);
    }
    // refreshFullDataPosteriorHssvd returns false for a non-dual basis and
    // leaves its reduced weights empty. canUseHssvdVariance can still be
    // true because the basis kept A_train. That is not a fitted posterior.
    if (use_hssvd_backend_ && refreshFullDataPosteriorHssvd() &&
        predictivePosteriorReady()) {
        is_decomposed_succesfully = true;
        notePredictiveFactorSignature();
        return;
    }
    // ensurePosteriorFactorForPrediction returns immediately when the
    // decomposed flag is clear. Discard clears that flag, so the rebuild
    // has to factor the training covariance itself. The non-dual basis,
    // when one was built, receives its weights from this refresh.
    if (!decomposeCovarianceMatrix(R_matrix, R_indices))
        throw std::runtime_error("cannot materialize the fitted posterior");
    refreshPosteriorWeights(energy_and_gradient);
    is_decomposed_succesfully = true;
    if (!predictivePosteriorReady())
        throw std::runtime_error("cannot materialize the fitted posterior");
    notePredictiveFactorSignature();
}

void GaussianProcessRegression::calculateVarianceDispatched(Observation& image1)
{
    ScopedPredictTimer predict_timer;
    reconcilePredictiveFactorWithHyperparameters();
    if (recallCachedVarianceSolve(image1)) return;
    ScopedVarianceTimer variance_timer;
    if (atomic_environment_model_) {
        calculateAtomicEnvironmentVariance(image1);
        return;
    }
    if (active_posterior_) {
        calculateActivePosteriorVariance(image1);
        return;
    }
    // RFF-replace path: above the design cutoff the exact dual-kernel
    // eigensolve was skipped (rff_replaces_exact_), so the RFF Bayesian
    // linear-regression posterior is the only model -- take the variance
    // from it. Gated on rff_replaces_exact_ so below-cutoff systems fall
    // through to the exact dispatch unchanged.
    if (rff_replaces_exact_ && rff_model_.isBuilt()) {
        calculateVarianceRFF(image1);
        return;
    }
    // MAP variance uses the fitted stable basis and its physical output
    // units. Integrated modes include hyperparameter uncertainty through
    // their own posterior operators.
    if (uncertainty_mode_ == UncertaintyMode::MAP && canUseHssvdVariance()) {
        calculateVarianceHssvd(image1);
        const double scale = predictiveVarianceScale();
        if (scale != 1.0 && std::isfinite(scale)) {
            if (image1.E.size() > 0) image1.E.array() *= scale;
            if (image1.G.size() > 0) image1.G.array() *= scale;
        }
        return;
    }
    switch (uncertainty_mode_) {
        case UncertaintyMode::SVGD:
            calculateVarianceSVGD(image1);
            break;
        case UncertaintyMode::LAPLACE:
        case UncertaintyMode::EB:
            // Empirical Bayes uses MAP for the mean (fast, no Taylor
            // correction risk on small data) but the LAPLACE mixture
            // for the variance, which is the calibrated Bayesian
            // estimate including hyperparameter uncertainty. This is the
            // standard EB approach (Carlin & Louis 2008; INLA's
            // approx hyperpar.dist mode), and is the right default for
            // small-data regimes where the TCOV correction on the mean
            // is unreliable but the K-grid mixture variance is still
            // informative.
            calculateVarianceLaplace(image1);
            break;
        case UncertaintyMode::LAPLACE_SLICE:
            if (use_delta_method_) {
                calculateVarianceLaplaceDelta(image1);
            } else {
                calculateVarianceLaplaceSlice(image1);
            }
            break;
        case UncertaintyMode::BMA:
            calculateVarianceBMA(image1);
            break;
        case UncertaintyMode::MAP:
        default:
            ensurePosteriorFactorForPrediction();
            calculateVariance(image1);
            break;
    }
    // Un-normalize posterior variance from standardized to physical units:
    // var(E) = y_scale_^2 var(E~), var(grad) = y_scale_^2 var(grad~).
    if (std::isfinite(y_scale_) && y_scale_ > 0.0 && y_scale_ != 1.0) {
        const double s2 = y_scale_ * y_scale_;
        if (image1.E.size() > 0) image1.E.array() *= s2;
        if (image1.G.size() > 0) image1.G.array() *= s2;
    }
    // No factor means this solve is the prior stand-in. decompose rebuilds
    // the posterior without advancing factor_epoch_, so storing that
    // stand-in would be replayed as the rebuilt posterior. A negative
    // energy variance is returned as computed: admission distinguishes a
    // material negative calibration from round-off.
    if (uncertainty_mode_ == UncertaintyMode::MAP && !active_posterior_ &&
        !rff_replaces_exact_ && !canUseHssvdVariance() &&
        !hasTrainingCholeskyFactor(R_matrix.rows()))
        return;
    storeCachedVarianceSolve(image1);
}

void GaussianProcessRegression::setHierarchicalPrior(
    const Eigen::VectorXd& mu_log, double s2_log)
{
    if (sexpat_cov_func != nullptr) {
        sexpat_cov_func->setHierarchicalPrior(mu_log, s2_log);
        ++laplace_model_revision_;
        laplace_posterior_.reset();
        variance_solve_cache_.clear();
    }
}

void GaussianProcessRegression::clearHierarchicalPrior()
{
    if (sexpat_cov_func != nullptr) {
        sexpat_cov_func->clearHierarchicalPrior();
        ++laplace_model_revision_;
        laplace_posterior_.reset();
        variance_solve_cache_.clear();
    }
}

void GaussianProcessRegression::synchronizeOutputTransformFrom(
    const GaussianProcessRegression& source)
{
    restoreOutputTransform(source.y_mean_, source.y_scale_,
                           source.y_mean_frozen_);
}

void GaussianProcessRegression::restoreOutputTransform(double mean,
                                                       double scale,
                                                       bool frozen_mean)
{
    if (!std::isfinite(mean) || !std::isfinite(scale) || !(scale > 0.0)) {
        throw std::invalid_argument(
            "GP output transform requires a finite mean and positive scale");
    }
    if (y_mean_ == mean && y_scale_ == scale && y_mean_frozen_ == frozen_mean) {
        return;
    }

    const double previous_mean = y_mean_;
    const double previous_scale = y_scale_;
    y_mean_ = mean;
    y_scale_ = scale;
    y_mean_frozen_ = frozen_mean;
    publishVirtualObservationNoiseScale();
    invalidateLikelihoodNoiseDependentState();
    // A same-mean, same-scale restore only toggles the frozen flag and
    // leaves the fitted targets in place. Every other restore rebuilds
    // them from the raw observations at the caller's mean and scale, as
    // updateModelWithFullData does, so the restored model is the rebuilt
    // one at every positive scale. The decision does not read sigma2,
    // which callers such as the optimizer snapshot restore set afterwards.
    if (!(previous_mean == mean && previous_scale == scale)) {
        restandardizeFittedTargets(
            RestandardizeDivision::EvenWhenScaleDoesNotConvertUnits);
        a.resize(0);
        is_decomposed_succesfully = false;
        solved_weights_signature_.predictive = false;
        serial_factor_signature_.predictive = false;
        serial_factor_signature_.valid = false;
        variance_solve_cache_.clear();
        invalidateTrainingFactorCache();
        ++laplace_model_revision_;
        laplace_posterior_.reset();
    }
}

void GaussianProcessRegression::restorePhysicalLikelihoodNoise() noexcept
{
    if (lik_gaussian == nullptr) return;
    const double training = lik_gaussian->getSigma2();
    if (!std::isfinite(training) || training < 0.0) return;
    const double physical = trainingToPhysicalNoiseVariance(training);
    if (!std::isfinite(physical) || physical < 0.0) return;
    sigma2 = physical;
}

void GaussianProcessRegression::setParameters(const Eigen::VectorXd& w)
{
    if (w.rows() == 0) return;
    if (sexpat_cov_func == nullptr || const_cov_fun == nullptr ||
        lik_gaussian == nullptr) {
        throw std::invalid_argument(
            "GP covariance or likelihood is not allocated");
    }
    if (atomic_environment_model_) invalidateLikelihoodNoiseDependentState();
    pending_hyperparameter_posterior_ = {};

#ifndef NDEBUG
    gpr::assertMsg(sexpat_cov_func != nullptr,
                   "Object of Gausian likelihood is not allocated!");
    gpr::assertMsg(const_cov_fun != nullptr,
                   "Object of Gausian likelihood is not allocated!");
    gpr::assertMsg(lik_gaussian != nullptr,
                   "Object of Gausian likelihood is not allocated!");
#endif

    const double previous_lik_sigma = lik_gaussian->getSigma2();
    last_objective_theta_.resize(0);
    sexpat_cov_func->setParameters(w);
    const_cov_fun->setParameters(w);
    lik_gaussian->setParameters(w);
    theta_includes_likelihood_noise_ = hasTrailingLikelihoodNoiseParameter(w);
    if (theta_includes_likelihood_noise_) {
        const double noise = numerics::exp(w(w.rows() - 1));
        const double fitted_physical = trainingToPhysicalNoiseVariance(noise);
        if (std::isfinite(fitted_physical) && fitted_physical > 0.0) {
            fitted_likelihood_sigma2_ = fitted_physical;
        }
        const double effective_physical = effectiveFromFitted(fitted_physical);
        if (std::isfinite(effective_physical) && effective_physical > 0.0) {
            const double effective_training =
                physicalToTrainingNoiseVariance(effective_physical);
            if (std::isfinite(effective_training) &&
                effective_training >= 0.0) {
                sigma2 = effective_physical;
                lik_gaussian->setSigma2(effective_training);
                last_effective_training_sigma2_ = effective_training;
            } else if (std::isfinite(previous_lik_sigma) &&
                       previous_lik_sigma >= 0.0) {
                lik_gaussian->setSigma2(previous_lik_sigma);
            }
        } else if (std::isfinite(noise) && noise >= 0.0 &&
                   std::isfinite(fitted_physical) && fitted_physical >= 0.0) {
            sigma2 = fitted_physical;
            lik_gaussian->setSigma2(noise);
            last_effective_training_sigma2_ = noise;
        } else if (std::isfinite(previous_lik_sigma) &&
                   previous_lik_sigma >= 0.0) {
            lik_gaussian->setSigma2(previous_lik_sigma);
        }
    }
    // The factor signature compares theta on the next decompose. Clearing it
    // here drops a same-theta reuse, resets rigid deflation out from under
    // the local objective, and advances factor_epoch_ for a parameter write
    // that callers treat as epoch-neutral.
}

void GaussianProcessRegression::setInternalCoordinateChart(
    std::shared_ptr<const geometry::InternalCoordinateChart> chart,
    double length_scale)
{
    if (!sexpat_cov_func) {
        throw std::logic_error(
            "internal coordinate chart requires an initialized GP");
    }
    sexpat_cov_func->setManifoldChart(std::move(chart), length_scale);
    configureExactCompositeKernel();
}

void GaussianProcessRegression::configureExactCompositeKernel()
{
    if (!base_kernel_execution_config_.has_value()) {
        base_kernel_execution_config_ = BaseKernelExecutionConfig{
            use_hssvd_backend_,
            use_hssvd_objective_contractions_,
            use_alpha_k_predict_mean_,
            use_alpha_k_laplace_mean_,
            use_training_geometry_handle_,
            rff_features_requested_,
            uncertainty_mode_,
            rff_auto_,
            rff_force_tol_fraction_,
        };
    }
    use_hssvd_backend_ = false;
    use_hssvd_objective_contractions_ = false;
    use_alpha_k_predict_mean_ = false;
    use_alpha_k_laplace_mean_ = false;
    use_training_geometry_handle_ = false;
    rff_features_requested_ = 0;
    rff_auto_ = false;
    rff_features_ = 0;
    rff_standardized_targets_ = false;
    rff_replaces_exact_ = false;
    uncertainty_mode_ = UncertaintyMode::MAP;
    active_training_geom_ = nullptr;
    clearHssvdBasisState();
    is_training_cov_matrix_evaluated = false;
    a.resize(0);
    is_decomposed_succesfully = false;
    solved_weights_signature_.predictive = false;
    serial_factor_signature_.predictive = false;
    serial_factor_signature_.valid = false;
    variance_solve_cache_.clear();
    ++factor_epoch_;
    invalidateTrainingFactorCache();
    ++laplace_model_revision_;
    laplace_posterior_.reset();
}

void GaussianProcessRegression::restoreBaseKernelExecutionConfig()
{
    if (!base_kernel_execution_config_.has_value()) return;
    const BaseKernelExecutionConfig config = *base_kernel_execution_config_;
    base_kernel_execution_config_.reset();
    use_hssvd_backend_ = config.use_hssvd_backend;
    use_hssvd_objective_contractions_ = config.use_hssvd_objective_contractions;
    use_alpha_k_predict_mean_ = config.use_alpha_k_predict_mean;
    use_alpha_k_laplace_mean_ = config.use_alpha_k_laplace_mean;
    use_training_geometry_handle_ = config.use_training_geometry_handle;
    rff_features_requested_ = config.rff_features_requested;
    rff_auto_ = config.rff_auto;
    rff_force_tol_fraction_ = config.rff_force_tol_fraction;
    rff_features_ = 0;
    rff_standardized_targets_ = false;
    rff_replaces_exact_ = false;
    uncertainty_mode_ = config.uncertainty_mode;
    active_training_geom_ = nullptr;
    clearHssvdBasisState();
    is_training_cov_matrix_evaluated = false;
    a.resize(0);
    is_decomposed_succesfully = false;
    solved_weights_signature_.predictive = false;
    serial_factor_signature_.predictive = false;
    serial_factor_signature_.valid = false;
    variance_solve_cache_.clear();
    ++factor_epoch_;
    invalidateTrainingFactorCache();
    ++laplace_model_revision_;
    laplace_posterior_.reset();
}

void GaussianProcessRegression::setGeodesicHeatPrior(
    std::shared_ptr<const GeodesicHeatEnergyForceKernel> kernel)
{
    if (!sexpat_cov_func)
        throw std::logic_error(
            "geodesic heat prior requires an initialized GP");
    sexpat_cov_func->setGeodesicHeatKernel(std::move(kernel));
    if (sexpat_cov_func->usesManifoldChart() ||
        sexpat_cov_func->usesGeodesicHeatKernel())
        configureExactCompositeKernel();
    else
        restoreBaseKernelExecutionConfig();
}

void GaussianProcessRegression::clearGeodesicHeatPrior()
{
    if (sexpat_cov_func)
        setGeodesicHeatPrior(nullptr);
    else
        restoreBaseKernelExecutionConfig();
}

double GaussianProcessRegression::fitGeodesicHeatPrior(
    const Coord& reference_path, const Observation& training_data)
{
    detail::requireJointTrainingObservation(
        training_data, "GaussianProcessRegression::fitGeodesicHeatPrior");
    if (!sexpat_cov_func) {
        throw std::logic_error(
            "geodesic heat prior requires an initialized GP");
    }
    // An amplitude fit holds the heat metric fixed independently of fitted
    // base lengths. The first attachment derives only its initial metric.
    const auto retained_heat = sexpat_cov_func->geodesicHeatKernel();
    const FieldMatrixd heat_lengths =
        retained_heat ? retained_heat->atomisticLengthScales()
                      : sexpat_cov_func->getAtomisticLengthScaleRef();
    clearGeodesicHeatPrior();
    aux::AuxiliaryFunctionality auxiliary;
    EigenMatrix training_rows;
    Eigen::VectorXd training_indices;
    Eigen::VectorXd targets;
    auxiliary.assembleMatrixOfRepetitiveCoordinates(
        training_data.R, training_rows, training_indices);
    auxiliary.assembleVectorFromEnergyAndGradient(training_data, targets);
    subtractPriorMeanFromTargets(training_data.R, training_data.E.size(),
                                 targets);
    standardizeTargets(targets, training_data.E.size());

    EigenMatrix base_covariance;
    evaluateTrainingCovarianceMatrix(training_rows, training_indices,
                                     base_covariance,
                                     /*serial_per_rank=*/true);
    const GeodesicHeatEnergyForceKernel unit_geodesic(
        reference_path, atoms_config, heat_lengths,
        /*covariance_weight=*/1.0);
    const EigenMatrix unit_geodesic_features =
        unit_geodesic.jointEnergyGradientFeatures(training_data.R);
    double weight = 0.0;
    if (kernelNuggetCoefficient(training_rows.rows()) > 0.0) {
        EigenMatrix unit_geodesic_covariance =
            unit_geodesic_features * unit_geodesic_features.transpose();
        applyKernelNugget(unit_geodesic_covariance, training_rows.rows());
        weight = GeodesicCovarianceEvidence::selectWeight(
            base_covariance, unit_geodesic_covariance, targets);
    } else {
        weight = GeodesicCovarianceEvidence::selectWeightFromFeatures(
            base_covariance, unit_geodesic_features, targets);
    }
    if (report_level >= 2) {
        std::fprintf(stderr,
                     "[GPR_TRACE_GEODESIC] rows=%lld path=%lld weight=%.17g "
                     "mean=%.17g scale=%.17g\n",
                     static_cast<long long>(training_data.R.rows()),
                     static_cast<long long>(reference_path.rows()), weight,
                     y_mean_, y_scale_);
    }

    if (weight > 0.0) {
        setGeodesicHeatPrior(
            std::make_shared<const GeodesicHeatEnergyForceKernel>(
                unit_geodesic.withCovarianceWeight(weight)));
    }
    updateModelWithFullData(training_data);
    return weight;
}

std::optional<double>
GaussianProcessRegression::inferInternalCoordinateLengthScale(
    const geometry::InternalCoordinateChart& chart) const
{
    if (!sexpat_cov_func || !chart.valid() ||
        sexpat_cov_func->getLengthScaleRef().size() <= 0) {
        return std::nullopt;
    }
    // Allocated unit lengths reserve parameter slots. A data-derived seed or
    // a fitted background supplies the physical metric for a local chart.
    if (!(seed_length_scale_ > 0.0) && !has_been_optimized_ &&
        full_fit_observations_.R.rows() == 0) {
        return std::nullopt;
    }
    const Eigen::Index dimensions = chart.anchor().size();
    const Eigen::Index rank = chart.rank();
    if (dimensions <= 0 || rank <= 0 ||
        chart.tangentBasis().rows() != dimensions) {
        return std::nullopt;
    }

    EigenMatrix positions(1, dimensions);
    positions.row(0) = chart.anchor().transpose();
    // The chart length belongs to the base component. An independently
    // weighted heat covariance cannot change its force-variance match.
    EigenMatrix prior;
    if (sexpat_cov_func->usesManifoldChart())
        prior =
            sexpat_cov_func->manifoldJointEnergyGradientCovariance(positions);
    else
        prior =
            Sexpat(*sexpat_cov_func).jointEnergyGradientCovariance(positions);
    if (prior.rows() != dimensions + 1 || prior.cols() != dimensions + 1 ||
        !prior.allFinite()) {
        return std::nullopt;
    }

    const EigenMatrix force_covariance =
        prior.block(1, 1, dimensions, dimensions);
    const EigenMatrix tangent_covariance = chart.tangentBasis().transpose() *
                                           force_covariance *
                                           chart.tangentBasis();
    const double tangent_trace = tangent_covariance.trace();
    const double signal_variance = sexpat_cov_func->getMagnSigma2();
    if (!(tangent_trace > 0.0) || !std::isfinite(tangent_trace) ||
        !(signal_variance > 0.0) || !std::isfinite(signal_variance)) {
        return std::nullopt;
    }
    const double length_squared =
        signal_variance * static_cast<double>(rank) / tangent_trace;
    if (!(length_squared > 0.0) || !std::isfinite(length_squared)) {
        return std::nullopt;
    }
    return std::sqrt(length_squared);
}

double GaussianProcessRegression::evaluateEnergyLocalOnly(
    const Eigen::VectorXd& w, const EigenMatrix& x,
    const Eigen::VectorXd& x_ind, const Eigen::VectorXd& y)
{
    if (!detail::logParametersAreRepresentable(w)) {
        return std::numeric_limits<double>::infinity();
    }
    setParameters(w);

    const Eigen::Index n = x.rows();
    if (n <= 0 || y.rows() != n) {
        return std::numeric_limits<double>::infinity();
    }

    EigenMatrix C_local;
    evaluateTrainingCovarianceMatrix(x, x_ind, C_local,
                                     /*serial_per_rank=*/true);
    if (jitter_sigma2 > 0.0) {
        if (!std::isfinite(jitter_sigma2))
            return std::numeric_limits<double>::infinity();
        C_local.diagonal().array() += jitter_sigma2;
    }
    if (!C_local.allFinite()) return std::numeric_limits<double>::infinity();

    Eigen::LLT<EigenMatrix> llt(C_local);
    if (llt.info() != Eigen::Success) {
        return std::numeric_limits<double>::infinity();
    }

    const auto& matrix_llt = llt.matrixLLT();
    const auto lower = matrix_llt.template triangularView<Eigen::Lower>();
    const Eigen::VectorXd b_local = lower.solve(y);
    const double y_dot_alpha = b_local.squaredNorm();
    const double log_det = 2.0 * matrix_llt.diagonal().array().log().sum();

    const double e_data =
        0.5 * (static_cast<double>(n) * numerics::log(2.0 * M_PI) + log_det +
               y_dot_alpha);
    double e_prior = 0.0;
    if (const_cov_fun) e_prior -= const_cov_fun->calculateLogPrior();
    if (sexpat_cov_func) e_prior -= sexpat_cov_func->calculateLogPrior();
    if (lik_gaussian) e_prior -= lik_gaussian->evaluateLogPrior();

    const double energy = e_data + e_prior;
    return std::isfinite(energy) ? energy
                                 : std::numeric_limits<double>::infinity();
}

} /* namespace gpr */
