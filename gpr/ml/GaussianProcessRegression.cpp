// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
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

#ifdef GPR_PREDICT_VIA_PCG
#include "../linalg/IterativeSolver.h"
#endif

#include "BayesianModelAveraging.h"
#include "FactorizedLikelihood.h"
#include "JointObservation.h"
#include "LaplaceINLA.h"
#include "NoiseGridSearch.h"
#include "../covariance_functions/GeodesicCovarianceEvidence.h"
#include "../covariance_functions/GeodesicHeatEnergyForceKernel.h"
#include "gp/Helpers.h"
#include "gp/LaplacePosteriorTypes.h"
#include "gpr/Enums.h"
#include "gpr/auxiliary/AdditionalFunctionality.h"
#include "gpr/linalg/Backend.h"
#include "gpr/linalg/CusolverEigh.h"
#include "gpr/linalg/CutlassGemm.h"
#include "gpr/linalg/KernelInverse.h"
#include "gpr/linalg/MpiContext.h"
#include "gpr/linalg/ProbeExecutor.h"
#include "gpr/prior/CovalentBondPrior.h"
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

using namespace detail;

// Definitions of LaplacePosteriorStamp, LaplacePosteriorSignature,
// LaplacePosteriorState, and SliceLaplaceState live in
// gp/LaplacePosteriorTypes.h (included above).

GaussianProcessRegression::GaussianProcessRegression()
{
    sigma2 = 1e-7;
    jitter_sigma2 = 1e-6;
    optimization_alg = INLA_opt;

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
}

GaussianProcessRegression::~GaussianProcessRegression() = default;

void GaussianProcessRegression::invalidateLikelihoodNoiseDependentState()
{
    ++laplace_model_revision_;
    laplace_posterior_.reset();
    slice_laplace_state_.reset();
    local_llt_cached_theta_.resize(0);
    local_llt_cached_L_.resize(0, 0);
    local_llt_cache_valid_ = false;
    invalidateObjectiveStationarityHessian();
    objective_stationarity_bb_theta_.resize(0);
    objective_stationarity_bb_gradient_.resize(0);
    objective_stationarity_bb_dimension_ = 0;
    objective_stationarity_bb_inverse_scale_ = 0.0;
    objective_stationarity_bb_valid_ = false;
    inla_warm_theta_.resize(0);
    inla_warm_inverse_hessian_.resize(0, 0);
    inla_warm_valid_ = false;
    incremental_cholesky_cache_valid_ = false;
    clearHssvdBasisState();
    hssvd_objective_trace_via_cholesky_ = false;

    is_training_cov_matrix_evaluated = false;
    is_decomposed_succesfully = false;
    C.resize(0, 0);
    L.resize(0, 0);
    a.resize(0);
    b.resize(0);
    rff_features_ = 0;
    rff_replaces_exact_ = false;

#ifdef GPR_LINALG_SCALAPACK
    auto& distributed_state = linalg::DistributedState::instance();
    if (distributed_state.cached_L_owned_by(this)) {
        distributed_state.invalidate_L();
    }
    distributed_state.invalidate_inv();
    training_cholesky_is_distributed_ = false;
    parked_training_cholesky_.clear();
#endif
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

    const double current_training_sigma2 = lik_gaussian->getSigma2();
    const bool representations_match =
        std::isfinite(sigma2) && sigma2 == physical_sigma2 &&
        std::isfinite(current_training_sigma2) &&
        current_training_sigma2 == training_sigma2;
    if (representations_match) {
        return LikelihoodNoiseVarianceUpdate::Unchanged;
    }

    const bool rebuild_layered_rff =
        rff_features_ > 0 && !rff_replaces_exact_ && rff_model_.isBuilt();
    lik_gaussian->setSigma2(training_sigma2);
    sigma2 = physical_sigma2;
    invalidateLikelihoodNoiseDependentState();

    if (full_observation == nullptr) {
        return LikelihoodNoiseVarianceUpdate::Updated;
    }

    updateModelWithFullData(*full_observation);
    if (rebuild_layered_rff && !rff_replaces_exact_ &&
        is_decomposed_succesfully && rff_features_requested_ > 0 &&
        full_observation->E.size() > 0 && !zblPriorMeanActive()) {
        buildRFFModel(*full_observation, rff_features_requested_);
    }
    return LikelihoodNoiseVarianceUpdate::Rebuilt;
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
    if (!linalg::DistributedState::instance().is_root()) return;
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
    // observation-tiled fast path (block_size == 1 + max pair index). Grid
    // shape stays the DistributedState default (near-square): a forced 1D
    // nprow=nprocs grid was measured to anti-scale the pure-CPU HostTask
    // trainstep at np>=8 relative to the square grid.
    const int tile_size = static_cast<int>(x_ind.maxCoeff()) + 1;
    linalg::DistributedState::instance().initialize(tile_size);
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
    return (lik_noise > 0.0) ? lik_noise
                             : physicalToTrainingNoiseVariance(sigma2);
}

Eigen::VectorXd GaussianProcessRegression::packInlaHyperparameters() const
{
    if (sexpat_cov_func == nullptr) return {};
    Eigen::VectorXd theta = sexpat_cov_func->combineParameters();
    if (!theta_includes_likelihood_noise_) return theta;

    const double noise = likelihoodNoiseVariance();
    if (!(noise > 0.0)) return {};

    Eigen::VectorXd packed(theta.size() + 1);
    packed.head(theta.size()) = theta;
    packed(packed.size() - 1) = std::log(noise);
    return packed;
}

void GaussianProcessRegression::appendLikelihoodNoiseGradient(
    const Eigen::VectorXd& alpha, const EigenMatrix& invC,
    const EigenMatrix& L_factor, const bool use_solve_based_trace,
    FieldMatrixd& gdata, FieldMatrixd& gprior) const
{
#ifndef GPR_LINALG_SCALAPACK
    (void)L_factor;
#endif
    if (!theta_includes_likelihood_noise_ || alpha.size() == 0) return;

    const double noise = likelihoodNoiseVariance();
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
    } else if (use_solve_based_trace) {
#ifdef GPR_LINALG_SCALAPACK
        const Eigen::Index n = alpha.size();
        const EigenMatrix identity = EigenMatrix::Identity(n, n);
        trace_inv = linalg::trace_cholesky_solve_scalapack(L_factor, identity);
#else
        trace_inv = invC.trace();
#endif
    } else {
        if (invC.rows() == invC.cols() && invC.rows() == alpha.size()) {
            trace_inv = invC.trace();
        }
    }
    if (!std::isfinite(trace_inv)) return;

    appendScalarColumn(gdata, 0.5 * noise * (trace_inv - alpha.squaredNorm()));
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
    if (!use_zbl_prior_mean_) {
        zbl_prior_mean_.reset();
        return;
    }

    auto prior = std::make_unique<priors::ZBLPriorMean>(conf_info);
    if (prior->active()) {
        zbl_prior_mean_ = std::move(prior);
        log_man << "ZBL prior mean active over "
                << conf_info.atomicNrs.size() << " atomic numbers.\n";
    } else {
        zbl_prior_mean_.reset();
        log_man << "ZBL prior mean requested but INACTIVE: "
                << conf_info.atomicNrs.size()
                << " atomic numbers in the configuration.\n";
    }
}

void GaussianProcessRegression::subtractPriorMeanFromTargets(
    const Coord& positions, Eigen::Index energy_count,
    Eigen::VectorXd& targets) const
{
    if (!zblPriorMeanActive()) return;
    zbl_prior_mean_->subtractFromTargets(positions, energy_count, targets);
}

void GaussianProcessRegression::addPriorMeanToObservation(
    Observation& observation) const
{
    if (!zblPriorMeanActive()) return;
    zbl_prior_mean_->addToObservation(observation);
}

void GaussianProcessRegression::evaluatePriorMeanTargets(
    const Eigen::VectorXd& positions, double& energy,
    Eigen::VectorXd& gradient) const
{
    energy = 0.0;
    gradient = Eigen::VectorXd::Zero(positions.size());
    if (!zblPriorMeanActive()) return;
    const auto evaluation =
        zbl_prior_mean_->evaluate(positions.transpose());
    energy = evaluation.energy;
    gradient = evaluation.gradient.transpose();
}

void GaussianProcessRegression::residualEnergyStatistics(
    const Observation& observation, double& mean, double& variance) const
{
    mean = 0.0;
    variance = 0.0;
    const Eigen::Index n = observation.E.size();
    if (n <= 0) return;

    double sum = 0.0;
    double sumsq = 0.0;
    const bool subtract_prior =
        zblPriorMeanActive() && observation.R.rows() == n;
    for (Eigen::Index i = 0; i < n; ++i) {
        double energy = observation.E(i);
        if (subtract_prior)
            energy -= zbl_prior_mean_->energy(observation.R.row(i));
        sum += energy;
        sumsq += energy * energy;
    }
    mean = sum / static_cast<double>(n);
    if (n > 1) {
        const double centered_sumsq =
            sumsq - (sum * sum) / static_cast<double>(n);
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
    this->atoms_config = conf_info;
    // Re-initializing defines a new system, so the latched output transform
    // from any previous one is released here; the next data-bearing fit
    // defines it afresh.
    y_mean_ = 0.0;
    y_scale_ = 1.0;
    y_transform_frozen_ = false;
    configureZBLPriorMean(conf_info);
    fps_options.history = parameters.fps_history.value;
    fps_options.metric = parameters.fps_metric.value;
    PriorBase prior_parameters;

    sigma2 = parameters.gp_sigma2.value;
    jitter_sigma2 = parameters.jitter_sigma2.value;
    report_level = parameters.report_level.value;
    linalg::CusolverEighLib::setVerbose(report_level >= 3);
    use_alpha_k_predict_mean_ = parameters.use_alpha_k_predict_mean.value;
    use_alpha_k_laplace_mean_ = parameters.use_alpha_k_laplace_mean.value;
    laplace_skip_scg_threshold_ = parameters.laplace_skip_scg_threshold.value;
    use_training_geometry_handle_ =
        parameters.use_training_geometry_handle.value;
    profile_predict_mean_ = parameters.profile_predict_mean.value;
    profile_energy_split_ = parameters.profile_energy_split.value;
    profile_gradient_split_ = parameters.profile_gradient_split.value;
    log_training_geometry_ = parameters.log_training_geometry.value;
    log_rank_block_cholesky_ = parameters.log_rank_block_cholesky.value;
    scalapack_block_size_ = parameters.scalapack_block_size.value;
    scalapack_nprow_ = parameters.scalapack_nprow.value;
    cutlass_plugin_path_ = parameters.cutlass_plugin_path.value;
#ifdef GPR_LINALG_SCALAPACK
    linalg::DistributedState::instance().configure(scalapack_block_size_,
                                                   scalapack_nprow_);
#endif
    linalg::cutlass::setPluginPath(cutlass_plugin_path_);

    if (parameters.optimization_alg.value == "INLA_opt") {
        hyperparameter_optimization_mode_ =
            HyperparameterOptimizationMode::INLA;
        optimization_alg = INLA_opt;
        popt.emplace<funcmin::SCG>();
    } else if (parameters.optimization_alg.value == "MAP_LBFGS_opt") {
        hyperparameter_optimization_mode_ =
            HyperparameterOptimizationMode::MAP_LBFGS;
        optimization_alg = SCG_opt;
        popt.emplace<funcmin::MapLBFGS>();
    } else if (parameters.optimization_alg.value == "SCG_opt") {
        hyperparameter_optimization_mode_ = HyperparameterOptimizationMode::SCG;
        optimization_alg = SCG_opt;
        popt.emplace<funcmin::SCG>();
#ifdef USE_CERES
    } else if (parameters.optimization_alg.value == "Ceres_opt") {
        hyperparameter_optimization_mode_ = HyperparameterOptimizationMode::SCG;
        optimization_alg = SCG_opt;
        popt.emplace<funcmin::Ceres>();
#endif
    } else {
        hyperparameter_optimization_mode_ = HyperparameterOptimizationMode::SCG;
        optimization_alg = SCG_opt;
        popt.emplace<funcmin::SCG>();
    }

    // Initialize Gaussian likelihood
    prior_parameters.setMu(parameters.prior_mu.value);
    prior_parameters.setNu(parameters.prior_nu.value);
    prior_parameters.setS2(parameters.prior_s2.value);
    lik_gaussian->setSigma2(parameters.sigma2.value);

    // Initialize constant covariance function
    //    Field<double> lengthScale; <----- ? is it calculated or is in initial
    //    data?

    sexpat_cov_func->setMagnSigma2(parameters.magnSigma2.value);
    configured_magn_sigma2_ = parameters.magnSigma2.value;
    sexpat_cov_func->setConfInfo(conf_info);
    sexpat_cov_func->setPriorParametersSqrtt(prior_parameters);
    sexpat_cov_func->setPriorParametersGaussian(prior_parameters);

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

    ++laplace_model_revision_;
    laplace_posterior_.reset();
}

void GaussianProcessRegression::setModelProfile(GPModelProfile profile)
{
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
    // density on raw targets with NLML/SCG. Clear experimental local/geodesic/
    // RFF/PC overlays. Keep HS-SVD dual factor if the caller enabled it.
    // Caller retains principled-nugget / ls-prior: forcing both off left the
    // classic posterior overconfident (Baker05 chain_var~1e-7 while true force
    // rose 1.3->2.1 under rejected recovery). 01-03 force_pass used NLML;
    // nugget defaults on in main_neb and is needed on larger Baker cells.
    setHyperparameterOptimizationMode(HyperparameterOptimizationMode::SCG);
    setHyperparameterObjectiveMode(HyperparameterObjectiveMode::NLML);
    // The published objective applies the sqrt-t magnitude and Gaussian
    // length-scale priors at weight 1 always; the annealed weight leaves
    // the classic fit near-pure-ML at small N (capped at 0.5 even under
    // the barrier floor) and the optimizer then dumps the signal variance
    // (measured: second fit 0.13 against the published 1.93 from the same
    // reseeded start).
    scg_opt_settings.map_prior_weight_mode = gpr::MapPriorWeightMode::Full;
    setHssvdLocalActiveSetSize(0);
    setHssvdLocalPosteriorActiveSetSize(0);
    setDisableOutputNormalization(true);
    setRFFFeaturesRequested(0);
    clearHierarchicalPrior();
    clearGeodesicHeatPrior();
    // Refits are gated by the objective stationarity test (Newton
    // decrement under SCG's own solution tolerance): theta holds while
    // the optimum has not moved and re-optimizes the moment it has.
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
    if (conf_info.n_pt <= 0 || R.rows() <= 0 || R.cols() <= 0) return false;

    const std::vector<int> fpt =
        InverseDistanceDescriptor::featurePairtypes(conf_info);
    const int d_feat = static_cast<int>(fpt.size());
    Eigen::VectorXd sum = Eigen::VectorXd::Zero(conf_info.n_pt);
    Eigen::VectorXd sumsq = Eigen::VectorXd::Zero(conf_info.n_pt);
    Eigen::VectorXi cnt = Eigen::VectorXi::Zero(conf_info.n_pt);
    Eigen::VectorXd phi;
    for (Eigen::Index r = 0; r < R.rows(); ++r) {
        Coord xr = R.row(r);
        InverseDistanceDescriptor::compute(xr, conf_info, phi);
        for (int f = 0; f < d_feat && f < phi.size(); ++f) {
            const int k = fpt[f];
            if (k < 0 || k >= static_cast<int>(conf_info.n_pt)) continue;
            sum(k) += phi(f);
            sumsq(k) += phi(f) * phi(f);
            cnt(k) += 1;
        }
    }

    ls_k.resize(conf_info.n_pt);
    bool have_descriptor_scale = true;
    for (Index_t k = 0; k < conf_info.n_pt; ++k) {
        double s = 0.0;
        if (cnt(k) > 1) {
            const double mk = sum(k) / cnt(k);
            const double vk = sumsq(k) / cnt(k) - mk * mk;
            s = vk > 0.0 ? std::sqrt(vk) : 0.0;
        }
        ls_k(k) = s;
        if (!(std::isfinite(s) && s > 0.0)) have_descriptor_scale = false;
    }
    return have_descriptor_scale;
}

// calculation for R_all2 should be moved out
void GaussianProcessRegression::setHyperparameters(
    const Observation& all_obs, const AtomsConfiguration& conf_info,
    const bool update_sexpat_cf_param, const bool update_const_cf_param,
    const bool update_sqrt_prior_param)
{
    detail::requireJointTrainingObservation(
        all_obs, "GaussianProcessRegression::setHyperparameters",
        /*allow_empty=*/true);
    const bool fixed_chart =
        sexpat_cov_func != nullptr && sexpat_cov_func->usesManifoldChart();
    const bool update_sexpat = update_sexpat_cf_param && !fixed_chart;
    const bool update_constant = update_const_cf_param && !fixed_chart;
    const bool update_sqrt_prior = update_sqrt_prior_param && !fixed_chart;
    if (update_sexpat || update_constant || update_sqrt_prior) {
        invalidateObjectiveStationarityHessian();
    }
    configureZBLPriorMean(conf_info);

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
    double mean_y = 0.0;
    double target_variance = 0.0;
    double sigma_E = 0.0;
    if (needs_output_statistics && has_energy) {
        residualEnergyStatistics(all_obs, mean_y, target_variance);
    }
    if (needs_output_statistics && has_energy && all_obs.E.size() > 1) {
        if (std::isfinite(target_variance) && target_variance > 0.0)
            sigma_E = std::sqrt(target_variance);
    }
    const bool have_scale = std::isfinite(sigma_E) && sigma_E > 0.0;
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
        //
        // The argument above licenses freezing the MEAN, because any
        // constant is a valid prior mean. It does NOT extend to the
        // scale: a scale latched from the first two observations is a
        // wrong scale, not an arbitrary-but-valid one, and it mis-sets
        // the signal-to-noise ratio for every later fit. Holding the
        // transform fixed across incremental appends while re-deriving it
        // at full rebuilds is the shape that would serve both, and it is
        // not what either branch does today.
        if (!y_transform_frozen_ && has_energy) {
            y_mean_ = mean_y;
            y_transform_frozen_ = true;
        }
        y_scale_ = 1.0;
    } else {
        y_mean_ = mean_y;
        y_scale_ = have_scale ? sigma_E : 1.0;
    }

    if (update_constant) {
        // Energy is mean-centred by the y_mean_ transform, so the GP models a
        // zero-mean residual; the constant-offset kernel contributes nothing.
        const_cov_fun->setConstSigma2(0.0);
    }

    if (update_sexpat) {
        if (update_constant) {
            // Standardized output -> unit signal variance. With output
            // normalization disabled the targets stay in physical units and
            // the optimization frame rescales this seed by 1/rms^2, turning
            // 1.0 into an ~1e4 effective start that a flat few-observation
            // objective never recovers from (measured: magnSigma2 1.6e4 at
            // N=2 against the published stack's O(1) from its configured
            // seed). The configured value is the correct anchor there.
            const bool use_configured_seed =
                disable_output_normalization_ &&
                std::isfinite(configured_magn_sigma2_) &&
                configured_magn_sigma2_ > 0.0;
            sexpat_cov_func->setMagnSigma2(
                use_configured_seed ? configured_magn_sigma2_ : 1.0);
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
                        const double ld = std::log(d);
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

        if (have_descriptor_scale) {
            for (Index_t k = 0; k < conf_info.n_pt; ++k)
                sexpat_cov_func->getLengthScaleRef()(0, k) = ls_k(k);
            seed_length_scale_ = ls_k.mean();
        } else {
            // Cold start / degenerate descriptor: Cordero 2008
            // covalent-radius length per pairtype -- physical, no magic.
            const priors::CovalentBondPrior bond_prior(conf_info);
            const Eigen::VectorXd ls = bond_prior.lengthScalePerPairtype();
            double acc = 0.0;
            for (Index_t k = 0; k < conf_info.n_pt; ++k) {
                sexpat_cov_func->getLengthScaleRef()(0, k) = ls(k);
                acc += ls(k);
            }
            if (conf_info.n_pt > 0) seed_length_scale_ = acc / conf_info.n_pt;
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
                if (std::isfinite(robust_var) && robust_var > 0.0) {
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
                    ? std::log(signal_var)
                    : ((std::isfinite(ms2) && ms2 > 0.0) ? std::log(ms2) : 0.0);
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
                    (std::isfinite(lk) && lk > 0.0) ? std::log(lk) : 0.0;
            }
            sexpat_cov_func->clearPcLengthScalePrior();
            sexpat_cov_func->setHierarchicalPrior(mu_log, ls_prior_s2_log);
        } else {
            sexpat_cov_func->clearHierarchicalPrior();
            sexpat_cov_func->clearPcLengthScalePrior();
        }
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

    // Classic joint [E, F] profiles: the published data-driven seeds and
    // prior widths, verbatim. The published stack reinitializes theta from
    // the current data spread before optimizing -- magnSigma2 from the
    // energy range, every length scale from the descriptor-distance range,
    // and both prior widths floored at 1 -- and its SCG stays near those
    // seeds (first fit 1.235 against seed ~1.26 on the reference cell).
    // Seeding from the configured value or the per-pairtype descriptor std
    // starts the optimizer four orders of magnitude away in a basin it
    // never leaves (measured: magnSigma2 1.2e-4 with length scales 0.03
    // against the published 1.24 with 0.6, and the walk then bounces).
    if (usesClassicJointEnergyForcePrior(model_profile_) && !fixed_chart &&
        has_energy && has_positions && all_obs.E.size() > 1) {
        const double inv75 = 0.674489750196082;
        // RAW energy range, ZBL prior mean or not: the published stack
        // seeds from all_obs.E directly in its ZBL variant too, and the
        // residual range under-seeds the signal variance (measured 0.72
        // first fit against the published 1.235 from identical inputs).
        double e_min = std::numeric_limits<double>::infinity();
        double e_max = -std::numeric_limits<double>::infinity();
        for (Eigen::Index i = 0; i < all_obs.E.size(); ++i) {
            const double energy = all_obs.E(i);
            e_min = std::min(e_min, energy);
            e_max = std::max(e_max, energy);
        }
        double range_y = e_max - e_min;
        // range/3 is an estimate of the energy spread, and max-minus-min is
        // the least robust one available: a single clash geometry sampled by
        // one overshooting phase raises it permanently, because a range never
        // shrinks as observations accumulate. The signal variance seeded from
        // it then ratchets with it and the walk grows more confident about a
        // larger amplitude, which produces further overshoots (measured on
        // singlet/032: range_y 0.003 -> 10.6 -> 23.4 -> 23.8 eV over the
        // search, magnSigma2 settling near 27 against the 1.93 the reference
        // reaches on the same system). The scaled median absolute deviation
        // estimates the same spread and agrees with range/3 on an outlier-free
        // sample, so the robust seed reproduces the reference trajectory where
        // the reference walks and refuses to follow a single excursion.
        if (robust_magn_seed_ && all_obs.E.size() > 3) {
            std::vector<double> e(static_cast<std::size_t>(all_obs.E.size()));
            for (Eigen::Index i = 0; i < all_obs.E.size(); ++i)
                e[static_cast<std::size_t>(i)] = all_obs.E(i);
            std::sort(e.begin(), e.end());
            const auto med = [](std::vector<double>& v) {
                const std::size_t m = v.size();
                return (m % 2) ? v[m / 2] : 0.5 * (v[m / 2 - 1] + v[m / 2]);
            };
            const double e_med = med(e);
            std::vector<double> ad(e.size());
            for (std::size_t i = 0; i < e.size(); ++i)
                ad[i] = std::abs(e[i] - e_med);
            std::sort(ad.begin(), ad.end());
            const double sigma = 1.4826 * med(ad);
            if (std::isfinite(sigma) && sigma > 0.0)
                range_y = std::min(range_y, 3.0 * sigma);
        }
        double range_x = 0.0;
        {
            Eigen::VectorXd phi;
            std::vector<Eigen::VectorXd> rows;
            rows.reserve(static_cast<size_t>(all_obs.R.rows()));
            for (Eigen::Index r = 0; r < all_obs.R.rows(); ++r) {
                Coord xr = all_obs.R.row(r);
                InverseDistanceDescriptor::compute(xr, conf_info, phi);
                rows.push_back(phi);
            }
            for (size_t a = 0; a < rows.size(); ++a)
                for (size_t b = a + 1; b < rows.size(); ++b)
                    range_x =
                        std::max(range_x, (rows[a] - rows[b]).norm());
        }
        std::fprintf(stderr,
                     "[SEED] n=%ld range_y=%.6g range_x=%.6g upd=%d\n",
                     static_cast<long>(all_obs.E.size()), range_y, range_x,
                     update_sexpat ? 1 : 0);
        if (update_sexpat && std::isfinite(range_y) && range_y > 0.0) {
            const double seed = inv75 * range_y / 3.0;
            sexpat_cov_func->setMagnSigma2(seed * seed);
        }
        if (update_sexpat && std::isfinite(range_x) && range_x > 0.0) {
            const double ls_seed = inv75 * range_x / 3.0;
            for (Index_t k = 0; k < conf_info.n_pt; ++k)
                sexpat_cov_func->getLengthScaleRef()(0, k) = ls_seed;
            seed_length_scale_ = ls_seed;
        }
        if (update_sqrt_prior && std::isfinite(range_y) && range_y > 0.0) {
            prior_parameters = sexpat_cov_func->getPriorParametersSqrtt();
            prior_parameters.setS2(
                std::max(1.0, (range_y / 3.0) * (range_y / 3.0)));
            sexpat_cov_func->setPriorParametersSqrtt(prior_parameters);
        }
        if (std::isfinite(range_x) && range_x > 0.0) {
            prior_parameters = sexpat_cov_func->getPriorParametersGaussian();
            prior_parameters.setS2(
                std::max(1.0, (range_x / 3.0) * (range_x / 3.0)));
            sexpat_cov_func->setPriorParametersGaussian(prior_parameters);
        }
    }

    ++laplace_model_revision_;
    laplace_posterior_.reset();
}

GaussianProcessRegression::LaplacePosteriorStamp
GaussianProcessRegression::currentLaplacePosteriorStamp() const
{
    LaplacePosteriorStamp stamp;
    stamp.model_revision = laplace_model_revision_;
    stamp.theta_includes_likelihood_noise = theta_includes_likelihood_noise_;
    stamp.sigma2_value = sigma2;
    stamp.likelihood_sigma2 = lik_gaussian ? lik_gaussian->getSigma2() : 0.0;
    stamp.jitter_sigma2_value = jitter_sigma2;
    stamp.theta_star = packInlaHyperparameters();
    stamp.const_parameters =
        const_cov_fun ? const_cov_fun->combineParameters() : Eigen::VectorXd{};
    stamp.lik_parameters =
        lik_gaussian ? lik_gaussian->combineParameters() : Eigen::VectorXd{};
    if (sexpat_cov_func) {
        stamp.sexpat_gaussian_prior = priorParametersVector(
            sexpat_cov_func->getPriorParametersGaussian());
        stamp.sexpat_sqrtt_prior =
            priorParametersVector(sexpat_cov_func->getPriorParametersSqrtt());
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
        MPI_Comm_rank(MPI_COMM_WORLD, &stamp.mpi_rank);
        MPI_Comm_size(MPI_COMM_WORLD, &stamp.mpi_size);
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

void GaussianProcessRegression::calculateVarianceDispatched(Observation& image1)
{
    // RFF-replace path: above the design cutoff the exact dual-kernel
    // eigensolve was skipped (rff_replaces_exact_), so the RFF Bayesian
    // linear-regression posterior is the only model -- take the variance
    // from it. Gated on rff_replaces_exact_ so below-cutoff systems fall
    // through to the exact dispatch unchanged.
    if (rff_replaces_exact_ && rff_model_.isBuilt()) {
        calculateVarianceRFF(image1);
        return;
    }
    // When the HS-SVD stable basis supplies the mean, take the variance from
    // the SAME factorization so it stays consistent and well-conditioned.
    // Routing the mean through the stable basis while the variance came from
    // the Laplace/Cholesky path left the variance over-confident at
    // extrapolation (var ~ 0 where the band wandered far from data), letting
    // the band escape. Needs the serial cross-covariance; otherwise fall
    // through.
    if (canUseHssvdVariance()) {
        calculateVarianceHssvd(image1);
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
            calculateVariance(image1);
            break;
    }
    // Un-normalize posterior variance from standardized to physical units:
    // var(E) = y_scale_^2 var(E~), var(grad) = y_scale_^2 var(grad~).
    if (y_scale_ != 1.0) {
        const double s2 = y_scale_ * y_scale_;
        if (image1.E.size() > 0) image1.E.array() *= s2;
        if (image1.G.size() > 0) image1.G.array() *= s2;
    }
}

void GaussianProcessRegression::setHierarchicalPrior(
    const Eigen::VectorXd& mu_log, double s2_log)
{
    if (sexpat_cov_func != nullptr) {
        sexpat_cov_func->setHierarchicalPrior(mu_log, s2_log);
    }
}

void GaussianProcessRegression::clearHierarchicalPrior()
{
    if (sexpat_cov_func != nullptr) {
        sexpat_cov_func->clearHierarchicalPrior();
    }
}

void GaussianProcessRegression::synchronizeOutputTransformFrom(
    const GaussianProcessRegression& source)
{
    if (!std::isfinite(source.y_mean_) || !std::isfinite(source.y_scale_) ||
        !(source.y_scale_ > 0.0)) {
        throw std::invalid_argument(
            "GP output transform requires a finite mean and positive scale");
    }
    if (y_mean_ == source.y_mean_ && y_scale_ == source.y_scale_ &&
        y_transform_frozen_ == source.y_transform_frozen_) {
        return;
    }

    y_mean_ = source.y_mean_;
    y_scale_ = source.y_scale_;
    y_transform_frozen_ = source.y_transform_frozen_;
    invalidateLikelihoodNoiseDependentState();
}

void GaussianProcessRegression::setParameters(const Eigen::VectorXd& w)
{
    if (w.rows() == 0) return;

#ifndef NDEBUG
    gpr::assertMsg(sexpat_cov_func != nullptr,
                   "Object of Gausian likelihood is not allocated!");
    gpr::assertMsg(const_cov_fun != nullptr,
                   "Object of Gausian likelihood is not allocated!");
    gpr::assertMsg(lik_gaussian != nullptr,
                   "Object of Gausian likelihood is not allocated!");
#endif

    sexpat_cov_func->setParameters(w);
    const_cov_fun->setParameters(w);
    lik_gaussian->setParameters(w);
    theta_includes_likelihood_noise_ = hasTrailingLikelihoodNoiseParameter(w);
    if (theta_includes_likelihood_noise_) {
        const double noise = std::exp(w(w.rows() - 1));
        sigma2 = trainingToPhysicalNoiseVariance(noise);
        lik_gaussian->setSigma2(noise);
    }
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
        };
    }
    use_hssvd_backend_ = false;
    use_hssvd_objective_contractions_ = false;
    use_alpha_k_predict_mean_ = false;
    use_alpha_k_laplace_mean_ = false;
    use_training_geometry_handle_ = false;
    rff_features_requested_ = 0;
    rff_features_ = 0;
    rff_replaces_exact_ = false;
    uncertainty_mode_ = UncertaintyMode::MAP;
    active_training_geom_ = nullptr;
    clearHssvdBasisState();
    is_training_cov_matrix_evaluated = false;
    ++laplace_model_revision_;
    laplace_posterior_.reset();
}

void GaussianProcessRegression::restoreBaseKernelExecutionConfig()
{
    if (!base_kernel_execution_config_.has_value()) return;
    const BaseKernelExecutionConfig config = *base_kernel_execution_config_;
    base_kernel_execution_config_.reset();
    use_hssvd_backend_ = config.use_hssvd_backend;
    use_hssvd_objective_contractions_ =
        config.use_hssvd_objective_contractions;
    use_alpha_k_predict_mean_ = config.use_alpha_k_predict_mean;
    use_alpha_k_laplace_mean_ = config.use_alpha_k_laplace_mean;
    use_training_geometry_handle_ = config.use_training_geometry_handle;
    rff_features_requested_ = config.rff_features_requested;
    rff_features_ = 0;
    rff_replaces_exact_ = false;
    uncertainty_mode_ = config.uncertainty_mode;
    active_training_geom_ = nullptr;
    clearHssvdBasisState();
    is_training_cov_matrix_evaluated = false;
    ++laplace_model_revision_;
    laplace_posterior_.reset();
}

void GaussianProcessRegression::clearGeodesicHeatPrior()
{
    if (sexpat_cov_func != nullptr) {
        sexpat_cov_func->clearGeodesicHeatKernel();
    }
    restoreBaseKernelExecutionConfig();
}

double GaussianProcessRegression::fitGeodesicHeatPrior(
    const Coord& reference_path, const Observation& training_data)
{
    detail::requireJointTrainingObservation(
        training_data,
        "GaussianProcessRegression::fitGeodesicHeatPrior");
    if (!sexpat_cov_func) {
        throw std::logic_error(
            "geodesic heat prior requires an initialized GP");
    }
    if (sexpat_cov_func->usesManifoldChart()) {
        throw std::logic_error(
            "fixed manifold and soft geodesic kernels are mutually exclusive");
    }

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
        reference_path, atoms_config, sexpat_cov_func->getLengthScaleRef(),
        /*covariance_weight=*/1.0);
    const EigenMatrix unit_geodesic_features =
        unit_geodesic.jointEnergyGradientFeatures(training_data.R);
    const double weight =
        GeodesicCovarianceEvidence::selectWeightFromFeatures(
            base_covariance, unit_geodesic_features, targets);
    if (report_level >= 2) {
        std::fprintf(stderr,
                     "[GPR_TRACE_GEODESIC] rows=%lld path=%lld weight=%.17g "
                     "mean=%.17g scale=%.17g\n",
                     static_cast<long long>(training_data.R.rows()),
                     static_cast<long long>(reference_path.rows()), weight,
                     y_mean_, y_scale_);
    }

    if (weight > 0.0) {
        sexpat_cov_func->setGeodesicHeatReferencePath(reference_path, weight);
        configureExactCompositeKernel();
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
    const Eigen::Index dimensions = chart.anchor().size();
    const Eigen::Index rank = chart.rank();
    if (dimensions <= 0 || rank <= 0 ||
        chart.tangentBasis().rows() != dimensions) {
        return std::nullopt;
    }

    EigenMatrix positions(1, dimensions);
    positions.row(0) = chart.anchor().transpose();
    EigenMatrix observation_rows;
    Eigen::VectorXd observation_indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        positions, observation_rows, observation_indices);
    EigenMatrix prior;
    evaluateCovarianceMatrix(observation_rows, observation_rows,
                             observation_indices, observation_indices, prior,
                             /*serial_per_rank=*/true);
    if (prior.rows() != dimensions + 1 ||
        prior.cols() != dimensions + 1 || !prior.allFinite()) {
        return std::nullopt;
    }

    const EigenMatrix force_covariance =
        prior.block(1, 1, dimensions, dimensions);
    const EigenMatrix tangent_covariance =
        chart.tangentBasis().transpose() * force_covariance *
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
    setParameters(w);

    const Eigen::Index n = x.rows();
    if (n <= 0 || y.rows() != n) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    EigenMatrix C_local;
    evaluateTrainingCovarianceMatrix(x, x_ind, C_local,
                                     /*serial_per_rank=*/true);
    if (jitter_sigma2 > 0.0) C_local.diagonal().array() += jitter_sigma2;

    Eigen::LLT<EigenMatrix> llt(C_local);
    if (llt.info() != Eigen::Success) {
        local_llt_cache_valid_ = false;
        return std::numeric_limits<double>::quiet_NaN();
    }

    const auto& matrix_llt = llt.matrixLLT();
    const auto lower = matrix_llt.template triangularView<Eigen::Lower>();
    const Eigen::VectorXd b_local = lower.solve(y);
    const double y_dot_alpha = b_local.squaredNorm();
    const double log_det = 2.0 * matrix_llt.diagonal().array().log().sum();

    // Stash the L factor so a subsequent same-theta alpha_fn call
    // (slice sampler's accept path) can skip its own Cholesky. Cleared
    // on any LLT failure above.
    local_llt_cached_theta_ = w;
    local_llt_cached_L_ = matrix_llt.template triangularView<Eigen::Lower>();
    local_llt_cache_valid_ = true;

    const double e_data = 0.5 * (static_cast<double>(n) * std::log(2.0 * M_PI) +
                                 log_det + y_dot_alpha);
    double e_prior = 0.0;
    if (const_cov_fun) e_prior -= const_cov_fun->calculateLogPrior();
    if (sexpat_cov_func) e_prior -= sexpat_cov_func->calculateLogPrior();
    if (lik_gaussian) e_prior -= lik_gaussian->evaluateLogPrior();

    const double energy = e_data + e_prior;
    return std::isfinite(energy) ? energy
                                 : std::numeric_limits<double>::quiet_NaN();
}

} /* namespace gpr */
