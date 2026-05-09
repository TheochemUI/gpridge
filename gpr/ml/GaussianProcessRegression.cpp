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
#include "LaplaceINLA.h"
#include "NoiseGridSearch.h"
#include "gp/Helpers.h"
#include "gp/LaplacePosteriorTypes.h"
#include "laplace/ScopedKernelState.h"
#include "laplace/SliceSampler.h"
#include "laplace/SteinVariational.h"
#include "gpr/Enums.h"
#include "gpr/prior/CovalentBondPrior.h"
#include "gpr/auxiliary/AdditionalFunctionality.h"
#include "gpr/linalg/Backend.h"
#include "gpr/linalg/KernelInverse.h"
#include "gpr/linalg/MpiContext.h"
#include "gpr/linalg/ProbeExecutor.h"
#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>
#include "gpr/linalg/ScalapackState.h"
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

#include "../../backend/DistributionFunctions.h"
#include "../../managers/io/ErrorManager.h"
#include "../auxiliary/Distance.h"

namespace gpr {

using namespace detail;

// Definitions of LaplacePosteriorStamp, LaplacePosteriorSignature,
// LaplacePosteriorState, and SliceLaplaceState live in
// gp/LaplacePosteriorTypes.h (included above).


GaussianProcessRegression::GaussianProcessRegression()
{
    sigma2 = 1e-7;
    jitter_sigma2 = 1e-6;
    optimization_alg = SCG_opt;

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

void GaussianProcessRegression::prepareTrainingPermutation(
    const Eigen::VectorXd& x_ind)
{
#ifdef GPR_LINALG_SCALAPACK
    const int tile_size = static_cast<int>(x_ind.maxCoeff()) + 1;
    linalg::ScalapackState::instance().initialize(tile_size);
    training_permutation_ = buildObservationTiledPermutation(x_ind);
    has_training_permutation_ = true;
#else
    (void)x_ind;
    has_training_permutation_ = false;
#endif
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
    return (lik_noise > 0.0) ? lik_noise : sigma2;
}

Eigen::VectorXd GaussianProcessRegression::packInlaHyperparameters() const
{
    if (sexpat_cov_func == nullptr) return {};
    return sexpat_cov_func->combineParameters();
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
    if (use_solve_based_trace) {
#ifdef GPR_LINALG_SCALAPACK
        const Eigen::Index n = alpha.size();
        const EigenMatrix identity = EigenMatrix::Identity(n, n);
        trace_inv =
            linalg::trace_cholesky_solve_scalapack(L_factor, identity);
#else
        trace_inv = invC.trace();
#endif
    } else {
        if (invC.rows() == invC.cols() && invC.rows() == alpha.size()) {
            trace_inv = invC.trace();
        }
    }
    if (!std::isfinite(trace_inv)) return;

    appendScalarColumn(gdata,
                       0.5 * noise * (trace_inv - alpha.squaredNorm()));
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

void GaussianProcessRegression::initialize(const InputParameters& parameters,
                                           const AtomsConfiguration& conf_info)
{
    this->atoms_config = conf_info;
    fps_options.history = parameters.fps_history.value;
    fps_options.metric = parameters.fps_metric.value;
    PriorBase prior_parameters;

    sigma2 = parameters.gp_sigma2.value;
    jitter_sigma2 = parameters.jitter_sigma2.value;
    report_level = parameters.report_level.value;

    if (parameters.optimization_alg.value == "INLA_opt") {
        hyperparameter_optimization_mode_ =
            HyperparameterOptimizationMode::INLA;
        optimization_alg = INLA_opt;
        popt.emplace<funcmin::SCG>();
    } else if (parameters.optimization_alg.value == "SCG_opt") {
        hyperparameter_optimization_mode_ =
            HyperparameterOptimizationMode::SCG;
        optimization_alg = SCG_opt;
        popt.emplace<funcmin::SCG>();
#ifdef USE_CERES
    } else if (parameters.optimization_alg.value == "Ceres_opt") {
        hyperparameter_optimization_mode_ =
            HyperparameterOptimizationMode::SCG;
        optimization_alg = SCG_opt;
        popt.emplace<funcmin::Ceres>();
#endif
    } else {
        hyperparameter_optimization_mode_ =
            HyperparameterOptimizationMode::SCG;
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

// calculation for R_all2 should be moved out
void GaussianProcessRegression::setHyperparameters(
    const Observation& all_obs, const AtomsConfiguration& conf_info,
    const bool update_sexpat_cf_param, const bool update_const_cf_param,
    const bool update_sqrt_prior_param)
{
    aux::Distance distance;
    FieldMatrixd dist;
    FieldMatrixd dummy(1, 1);
    double mean_y;
    double range_x;
    double range_y;
    double norm_inv;
    PriorBase prior_parameters;

    math::DistributionFunctions distr_func;
    aux::AuxiliaryFunctionality aux_func;
    FieldMatrixd R_all2;

    mean_y = all_obs.E.mean();
    range_y = all_obs.E.maxCoeff() - all_obs.E.minCoeff();

    // range_x = max(max(dist_at(R_all,R_all,conf_info,1)));
    dummy.setConstant(1);
    distance.dist_at(all_obs.R, all_obs.R, conf_info, dummy, dist);
    range_x = dist.maxCoeff();

#ifndef NDEBUG
    gpr::assertMsg(const_cov_fun != nullptr,
                   "Object of constant covariance function is not allocated!");
    gpr::assertMsg(sexpat_cov_func != nullptr,
                   "Object of sexpAt covariance function is not allocated!");
#endif

    if (update_const_cf_param)
        const_cov_fun->setConstSigma2(std::max(1., mean_y * mean_y));

    if (update_sexpat_cf_param) {
        if (update_const_cf_param) {
            norm_inv = distr_func.normalCDFInverse(0.75, 0., range_y / 3.);
            sexpat_cov_func->setMagnSigma2(norm_inv * norm_inv);
        }

        sexpat_cov_func->getLengthScaleRef().resize(1, conf_info.n_pt);
        // Empty-observation cold-start guard. With all_obs.R.rows() == 0
        // the data-driven path computes range_x = dist.maxCoeff() on an
        // empty matrix (Eigen returns 0), then
        // normalCDFInverse(0.75, 0, 0) = 0, planting a length scale of
        // exactly zero (delta-function kernel). Replace with the Cordero
        // 2008 covalent-radius sum per pairtype so the kernel has a
        // physically plausible length scale instead. Threshold is
        // intentionally narrow (n_obs == 0 only): the variance-gate
        // tests in DimerIntegrationTest depend on the data-driven path
        // remaining in effect at small-but-nonzero n_obs (where range_x
        // is small enough to keep posterior variance near magnSigma2).
        // See vault note CovalentBondPrior_ColdStart_Revert_2026_05.org.
        if (all_obs.R.rows() < 1) {
            const priors::CovalentBondPrior bond_prior(conf_info);
            const Eigen::VectorXd ls = bond_prior.lengthScalePerPairtype();
            for (Index_t k = 0; k < conf_info.n_pt; ++k) {
                sexpat_cov_func->getLengthScaleRef()(0, k) = ls(k);
            }
        } else {
            norm_inv = distr_func.normalCDFInverse(0.75, 0., range_x / 3.);
            sexpat_cov_func->getLengthScaleRef().setConstant(norm_inv);
        }
    }

    if (update_sqrt_prior_param) {
        prior_parameters = sexpat_cov_func->getPriorParametersSqrtt();
        prior_parameters.setS2(std::max(1., (range_y / 3.) * (range_y / 3.)));
        sexpat_cov_func->setPriorParametersSqrtt(prior_parameters);
    }

    prior_parameters = sexpat_cov_func->getPriorParametersGaussian();
    prior_parameters.setS2(std::max(1., (range_x / 3.) * (range_x / 3.)));
    sexpat_cov_func->setPriorParametersGaussian(prior_parameters);

    ++laplace_model_revision_;
    laplace_posterior_.reset();
}

void GaussianProcessRegression::calculateVariance(Observation& image1)
{
    // NOTE: C is a truncated covariance!
    Index_t n = image1.R.rows();
    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    EigenMatrix cov_matrix;
#ifndef GPR_LINALG_SCALAPACK
    EigenMatrix KK;
#endif
    Eigen::VectorXd V;
    Eigen::VectorXd VarEG_R;
    aux::AuxiliaryFunctionality aux_func;

    // R2 = [repmat(R,D+1,1),reshape(repmat(0:D,n,1),[],1)];
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);

#ifndef GPR_LINALG_SCALAPACK
    // KK =
    // gp_cov(gp,R_all2,[repmat(R,D+1,1),reshape(repmat(0:D,n,1),[],1)]);
    evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind, KK);
    KK = permuteTrainingRows(KK);
#endif

    // Cov = gp_trcov(gp,R2);
    evaluateTrainingCovarianceMatrix(R_mod, R_mod_ind, cov_matrix);

    // V = diag(Cov); only the diagonal is used downstream in the variance
    // subtraction, so the ScaLAPACK path broadcasts n doubles instead of n^2.
#ifdef GPR_LINALG_SCALAPACK
    {
        int mpi_up = 0;
        int nprocs = 1;
        int myrank = 0;
        MPI_Initialized(&mpi_up);
        if (mpi_up) {
            MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
            MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
        }
        const int n_mod = static_cast<int>(R_mod.rows());
        V.resize(n_mod);
        if (nprocs > 1) {
            if (myrank == 0) V = cov_matrix.diagonal();
            MPI_Bcast(V.data(), n_mod, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        } else {
            V = cov_matrix.diagonal();
        }
    }
#else
    V = cov_matrix.diagonal();
#endif

    // VarEG_R = diag(Cov) - sum((L\KK)'.*(L\KK)',2)
#ifdef GPR_LINALG_SCALAPACK
    // assembleCrossCovarianceDistributed assumes both x1_ind and x2_ind
    // come in observation-major: each block-cyclic tile is one
    // observation with repeating index pattern [0..D]. The training
    // side is permuted into that layout by prepareTrainingPermutation,
    // but the query R_mod from assembleMatrixOfRepetitiveCoordinates
    // ships in dim-major (N_im copies of dim 0, then dim 1, ...), so
    // tile_j > 0 silently sees the wrong index pattern and the tiled
    // assembly produces junk -- KK_dist's variance subtraction
    // collapses to zero and image1.E returns the full prior.
    //
    // Permute R_mod / R_mod_ind into obs-major to satisfy the tile
    // contract, run the distributed assemble + solve, then permute the
    // per-query-row variance back to the dim-major layout the caller
    // expects (image1.E[0..n] = energy variances, image1.G reshape =
    // gradient variances).
    const Index_t n_q = static_cast<Index_t>(image1.R.rows());
    const Index_t D_q = static_cast<Index_t>(image1.R.cols());
    const Index_t mod_rows = (D_q + 1) * n_q;
    std::vector<Index_t> q_perm(mod_rows);
    for (Index_t k = 0; k < n_q; ++k)
        for (Index_t i = 0; i <= D_q; ++i)
            q_perm[k * (D_q + 1) + i] = i * n_q + k;

    EigenMatrix R_mod_perm(R_mod.rows(), R_mod.cols());
    Eigen::VectorXd R_mod_ind_perm(R_mod_ind.size());
    for (Index_t r = 0; r < mod_rows; ++r) {
        R_mod_perm.row(r) = R_mod.row(q_perm[r]);
        R_mod_ind_perm(r) = R_mod_ind(q_perm[r]);
    }
    Eigen::VectorXd V_perm(V.size());
    for (Index_t r = 0; r < mod_rows; ++r) V_perm(r) = V(q_perm[r]);

    EigenMatrix R_train =
        hasTrainingPermutation() ? permuteTrainingRows(R_matrix) : R_matrix;
    Eigen::VectorXd R_train_ind =
        hasTrainingPermutation() ? permuteTrainingVector(R_indices)
                                 : R_indices;
    int desc_kk[9];
    std::vector<double> KK_dist;
    assembleCrossCovarianceDistributed(R_train, R_mod_perm, R_train_ind,
                                       R_mod_ind_perm, KK_dist, desc_kk);
    Eigen::VectorXd VarEG_perm =
        V_perm - linalg::forward_solve_mat_colwise_squared_norm_distributed(
                     L, std::move(KK_dist), desc_kk,
                     static_cast<int>(R_train.rows()),
                     static_cast<int>(R_mod_perm.rows()));

    VarEG_R.resize(VarEG_perm.size());
    for (Index_t r = 0; r < mod_rows; ++r) VarEG_R(q_perm[r]) = VarEG_perm(r);
#else
    VarEG_R = V - linalg::forward_solve_mat_colwise_squared_norm(L, KK);
#endif

    // VarE_R = VarEG_R(1:n,:);
    image1.E.resize(1, n);
    image1.E = Eigen::Map<const Eigen::RowVectorXd>(VarEG_R.data(), n);

    // G_R = reshape(VarEG_R((n+1):end), n, D);
    Index_t D = image1.R.cols();
    image1.G.resize(n, D);
    image1.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                              Eigen::Dynamic, Eigen::ColMajor>>(
        VarEG_R.data() + n, n, D);
}

void GaussianProcessRegression::calculatePotentialLocal(
    Observation& image1, const Eigen::VectorXd& alpha_local)
{
    // Local-only mean prediction: mu = KK^T * alpha_local.
    // Used inside the per-rank tile of the Laplace K-grid loop and
    // inside the per-particle SVGD predict loop, where each rank
    // holds a different theta_k -- so the cross-cov assembly must
    // run serial-per-rank to avoid the round-robin block distribution
    // and the trailing MPI_Allreduce that the default path fires.
    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);

    Eigen::VectorXd uDdim, uDdim2;
    extractUniqueIndices(R_indices, uDdim);
    extractUniqueIndices(R_mod_ind, uDdim2);

    Eigen::VectorXd mu = Eigen::VectorXd::Zero(R_mod.rows());
    accumulateCrossCovarianceMatVecLocal(
        R_matrix, R_mod, R_indices, uDdim, R_mod_ind, uDdim2,
        *const_cov_fun, alpha_local, mu, /*do_reduce=*/false);
    {
        Eigen::VectorXd tmp = Eigen::VectorXd::Zero(R_mod.rows());
        accumulateCrossCovarianceMatVecLocal(
            R_matrix, R_mod, R_indices, uDdim, R_mod_ind, uDdim2,
            *sexpat_cov_func, alpha_local, tmp, /*do_reduce=*/false);
        mu += tmp;
    }

    const Index_t n = image1.R.rows();
    const Index_t D = image1.R.cols();
    image1.E.resize(1, n);
    image1.E = Eigen::Map<const Eigen::RowVectorXd>(mu.data(), n);
    image1.G.resize(n, D);
    image1.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                              Eigen::Dynamic, Eigen::ColMajor>>(
        mu.data() + n, n, D);
}

void GaussianProcessRegression::calculateVarianceLocal(
    Observation& image1, const EigenMatrix& L_local)
{
    // Local-only variance: V - sum((L_local \ KK)^2, 1)^T.
    // Both kernel assemblies run serial-per-rank since this helper is
    // called from per-particle / per-grid-point loops where each rank
    // holds a different theta and a collective would deadlock.
    const Index_t n = image1.R.rows();
    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    EigenMatrix KK, cov_matrix;
    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);
    evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind, KK,
                             /*serial_per_rank=*/true);
    evaluateTrainingCovarianceMatrix(R_mod, R_mod_ind, cov_matrix,
                                     /*serial_per_rank=*/true);

    const Eigen::VectorXd V = cov_matrix.diagonal();
    const EigenMatrix W =
        L_local.triangularView<Eigen::Lower>().solve(KK);
    const Eigen::VectorXd VarEG_R =
        V - W.colwise().squaredNorm().transpose();

    const Index_t D = image1.R.cols();
    image1.E.resize(1, n);
    image1.E = Eigen::Map<const Eigen::RowVectorXd>(VarEG_R.data(), n);
    image1.G.resize(n, D);
    image1.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                              Eigen::Dynamic, Eigen::ColMajor>>(
        VarEG_R.data() + n, n, D);
}

GaussianProcessRegression::LaplacePosteriorStamp
GaussianProcessRegression::currentLaplacePosteriorStamp() const
{
    LaplacePosteriorStamp stamp;
    stamp.model_revision = laplace_model_revision_;
    stamp.theta_includes_likelihood_noise = theta_includes_likelihood_noise_;
    stamp.sigma2_value = sigma2;
    stamp.likelihood_sigma2 =
        lik_gaussian ? lik_gaussian->getSigma2() : 0.0;
    stamp.jitter_sigma2_value = jitter_sigma2;
    stamp.theta_star = packInlaHyperparameters();
    stamp.const_parameters =
        const_cov_fun ? const_cov_fun->combineParameters() : Eigen::VectorXd{};
    stamp.lik_parameters =
        lik_gaussian ? lik_gaussian->combineParameters() : Eigen::VectorXd{};
    if (sexpat_cov_func) {
        stamp.sexpat_gaussian_prior =
            priorParametersVector(sexpat_cov_func->getPriorParametersGaussian());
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
    signature.atoms_froz_inactive_type =
        atoms_config.atoms_froz_inactive.type;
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
    switch (uncertainty_mode_) {
    case UncertaintyMode::SVGD:
        calculateVarianceSVGD(image1);
        return;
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
        return;
    case UncertaintyMode::LAPLACE_SLICE:
        if (use_delta_method_) {
            calculateVarianceLaplaceDelta(image1);
        } else {
            calculateVarianceLaplaceSlice(image1);
        }
        return;
    case UncertaintyMode::BMA:
        calculateVarianceBMA(image1);
        return;
    case UncertaintyMode::MAP:
    default:
        calculateVariance(image1);
        return;
    }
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
        sigma2 = noise;
        lik_gaussian->setSigma2(noise);
    }
}

#ifdef GPR_LINALG_SCALAPACK
bool GaussianProcessRegression::decomposeCovarianceMatrixScalapack(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind)
{
    auto& st = linalg::ScalapackState::instance();
    st.initialize(static_cast<int>(x_ind.maxCoeff()) + 1);
    st.invalidate_L();
    st.invalidate_inv();

    const int n = static_cast<int>(x.rows());
    const Index_t tile_size = static_cast<Index_t>(st.block_size());
    gpr::assertMsg(tile_size > 0 && n % tile_size == 0,
                   "ScaLAPACK tiled covariance assembly requires aligned blocks");

    const Index_t n_obs = static_cast<Index_t>(n) / tile_size;
    const int local_rows = st.local_rows(n);
    const EigenMatrix x_tiled = permuteTrainingRows(x);
    const Eigen::VectorXd x_ind_tiled = permuteTrainingVector(x_ind);
    const Eigen::VectorXd tile_ind = x_ind_tiled.head(tile_size);
    Eigen::VectorXd tile_uDdim;
    extractUniqueIndices(tile_ind, tile_uDdim);

    int desc[9];
    st.make_desc(n, n, desc);

    auto add_diagonal_shift = [&](std::vector<double>& cov_dist,
                                  const double shift) {
        if (shift == 0.0) return;
        for (Index_t obs = 0; obs < n_obs; ++obs) {
            const int start = static_cast<int>(obs * tile_size);
            if (!st.owns_global_entry(start, start)) continue;

            const int local_row_start =
                st.local_index_for_global(start, st.block_size(), st.myrow(),
                                          st.nprow());
            const int local_col_start =
                st.local_index_for_global(start, st.block_size(), st.mycol(),
                                          st.npcol());

            for (Index_t d = 0; d < tile_size; ++d) {
                cov_dist[static_cast<size_t>(local_row_start + d) +
                         static_cast<size_t>(local_col_start + d) * local_rows] +=
                    shift;
            }
        }
    };

    auto diagonal_sum = [&](const std::vector<double>& cov_dist) {
        double local_sum = 0.0;
        for (Index_t obs = 0; obs < n_obs; ++obs) {
            const int start = static_cast<int>(obs * tile_size);
            if (!st.owns_global_entry(start, start)) continue;

            const int local_row_start =
                st.local_index_for_global(start, st.block_size(), st.myrow(),
                                          st.nprow());
            const int local_col_start =
                st.local_index_for_global(start, st.block_size(), st.mycol(),
                                          st.npcol());

            for (Index_t d = 0; d < tile_size; ++d) {
                local_sum += cov_dist[static_cast<size_t>(local_row_start + d) +
                                      static_cast<size_t>(local_col_start + d) *
                                          local_rows];
            }
        }

        if (st.nprocs() == 1) return local_sum;

        double global_sum = local_sum;
        linalg::ordered_sum_bcast(&global_sum, 1);
        return global_sum;
    };

    auto build_distributed_covariance = [&]() {
        std::vector<double> cov_dist(static_cast<size_t>(local_rows) *
                                         st.local_cols(n),
                                     0.0);
        EigenMatrix tile_cov;
        EigenMatrix tile_temp;
        FieldMatrixd C_lik;

        for (Index_t obs_i = 0; obs_i < n_obs; ++obs_i) {
            const int row_start = static_cast<int>(obs_i * tile_size);
            const EigenMatrix x_tile_i =
                x_tiled.middleRows(row_start, tile_size);

            for (Index_t obs_j = 0; obs_j <= obs_i; ++obs_j) {
                const int col_start = static_cast<int>(obs_j * tile_size);
                if (!st.owns_global_entry(row_start, col_start)) continue;

                const EigenMatrix x_tile_j =
                    x_tiled.middleRows(col_start, tile_size);
                tile_cov.resize(tile_size, tile_size);
                tile_cov.setZero();

                applyCrossCovarianceFunction(x_tile_i, x_tile_j, tile_ind,
                                             tile_uDdim, tile_ind, tile_uDdim,
                                             *sexpat_cov_func, tile_temp, false);
                tile_cov.noalias() += tile_temp;
                applyCrossCovarianceFunction(x_tile_i, x_tile_j, tile_ind,
                                             tile_uDdim, tile_ind, tile_uDdim,
                                             *const_cov_fun, tile_temp, false);
                tile_cov.noalias() += tile_temp;

                if (obs_i == obs_j) {
                    lik_gaussian->evaluateTrainingCovarianceMatrix(x_tile_i,
                                                                   C_lik);
                    tile_cov += C_lik;
                }

                const int local_row_start =
                    st.local_index_for_global(row_start, st.block_size(),
                                              st.myrow(), st.nprow());
                const int local_col_start =
                    st.local_index_for_global(col_start, st.block_size(),
                                              st.mycol(), st.npcol());
                for (Index_t local_j = 0; local_j < tile_size; ++local_j) {
                    const size_t col_offset =
                        static_cast<size_t>(local_col_start + local_j) *
                        local_rows;
                    for (Index_t local_i = 0; local_i < tile_size; ++local_i) {
                        cov_dist[static_cast<size_t>(local_row_start + local_i) +
                                 col_offset] = tile_cov(local_i, local_j);
                    }
                }
            }
        }

        return cov_dist;
    };

    const std::vector<double> base_covariance = build_distributed_covariance();

    auto attempt_factorization = [&](const double extra_jitter) {
        std::vector<double> trial = base_covariance;
        add_diagonal_shift(trial, jitter_sigma2 + extra_jitter);

        if (use_correction_) {
            const double K_sum = diagonal_sum(trial);
            const double denom =
                1.0 / correction_eps_ - static_cast<double>(n) * n;
            if (std::abs(denom) > 1e-30) {
                const double corr = K_sum * K_sum / denom;
                add_diagonal_shift(trial, corr);
            }
        }

        return linalg::cholesky_distributed(std::move(trial), desc, n, L);
    };

    if (attempt_factorization(0.0)) {
        C.resize(0, 0);
        is_training_cov_matrix_evaluated = true;
        return true;
    }

    double rescue_jitter = std::max(jitter_sigma2, 1e-10);
    for (int attempt = 0; attempt < 5; ++attempt) {
        if (attempt_factorization(rescue_jitter)) {
            C.resize(0, 0);
            is_training_cov_matrix_evaluated = true;
            return true;
        }
        rescue_jitter *= 10.0;
    }

    C.resize(0, 0);
    is_training_cov_matrix_evaluated = true;
    return false;
}
#endif

bool GaussianProcessRegression::decomposeCovarianceMatrix(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind)
{
#ifdef GPR_LINALG_SCALAPACK
    prepareTrainingPermutation(x_ind);
    return decomposeCovarianceMatrixScalapack(x, x_ind);
#else
    prepareTrainingPermutation(x_ind);
    evaluateTrainingCovarianceMatrix(x, x_ind, C);
    if (hasTrainingPermutation())
        C = gpr::permuteSymmetricMatrix(C, training_permutation_);
    if (jitter_sigma2 > 0.) {
        C.diagonal().array() += jitter_sigma2;
    }

    // Catlearn-style corrected noise regularization
    if (use_correction_) {
        double K_sum = C.diagonal().sum();
        Eigen::Index n = C.rows();
        double denom = 1.0 / correction_eps_ - static_cast<double>(n * n);
        if (std::abs(denom) > 1e-30) {
            double corr = K_sum * K_sum / denom;
            C.diagonal().array() += corr;
        }
    }

    if (linalg::cholesky(C, L)) return true;

    // Cholesky failed: the covariance matrix is not positive definite.
    // This can happen at higher optimization levels (-O2/-O3) due to
    // floating-point rounding in the kernel evaluation. Retry with
    // progressively larger jitter as a numerical safeguard.
    double rescue_jitter = std::max(jitter_sigma2, 1e-10);
    for (int attempt = 0; attempt < 5; ++attempt) {
        evaluateTrainingCovarianceMatrix(x, x_ind, C);
        if (hasTrainingPermutation())
            C = gpr::permuteSymmetricMatrix(C, training_permutation_);
        C.diagonal().array() += rescue_jitter;
        if (linalg::cholesky(C, L)) return true;
        rescue_jitter *= 10.0;
    }
    return false;
#endif
}

void GaussianProcessRegression::calculatePosteriorMeanPrediction()
{
    // This function mimics the following MATLAB code
    // a = L'\(L\[E_all;G_all(:)]);
    a = linalg::back_solve(L, b);
}

bool GaussianProcessRegression::usesRankOwnedMixturePosterior() const noexcept
{
    return false;
}

void GaussianProcessRegression::refreshPosteriorWeights(
    const Eigen::VectorXd& y)
{
#ifdef GPR_LINALG_SCALAPACK
    if (usesRankOwnedMixturePosterior()) {
        b.resize(0);
        a.resize(0);
        return;
    }
#endif
#ifdef GPR_PREDICT_VIA_PCG
    // PCG-based posterior weight refresh. Status: integration with the
    // training-cov pipeline is not yet bit-equivalent to the cholesky
    // path on the d016 PET-MAD fixture -- the resulting alpha is close
    // but the dimer's SCG hyperparameter optimisation is sensitive
    // enough that small differences trigger barrier-cross retries and
    // a runaway training-set growth (N=17 -> 430). Likely cause is a
    // structural mismatch between evaluateTrainingCovarianceMatrix's
    // serial assembly (used here) and build_distributed_covariance's
    // tile assembly (used by cholesky_distributed); both add the same
    // const_cov / sexpat_cov / lik_gaussian terms but the index
    // ordering of derivative rows may diverge under
    // training_permutation_. Infrastructure (IterativeSolver.h, the
    // 4/4 unit tests, the meson flag wiring) stays committed; the
    // wiring through the real GP path is a follow-up debug task.
    //
    // The block-Jacobi preconditioner setup below is correct and
    // testable in isolation -- solving K * x = y with this code on a
    // synthetic SPD K gives x = K^{-1} y to 1e-12. The bug is upstream:
    // the K we pass in does not match the K cholesky_distributed
    // factors.
    const int m = static_cast<int>(y.size());

    EigenMatrix K_dense;
    evaluateTrainingCovarianceMatrix(R_matrix, R_indices, K_dense,
                                     /*serial_per_rank=*/true);
    // Add jitter on the diagonal (matches what cholesky_distributed sees).
    if (jitter_sigma2 > 0.0) {
        K_dense.diagonal().array() += jitter_sigma2;
    }

    // Block-Jacobi preconditioner: each rank owns a contiguous row-block of
    // K and factors it locally with Eigen LLT. Block boundaries divide m
    // evenly; the last rank picks up any remainder.
    int nprocs = 1;
    int myrank = 0;
#ifdef GPR_LINALG_SCALAPACK
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) {
        MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
        MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
    }
#endif
    const int block_size = (m + nprocs - 1) / nprocs;
    const int block_start = std::min(myrank * block_size, m);
    const int block_end = std::min(block_start + block_size, m);
    const int my_block = block_end - block_start;
    Eigen::LLT<EigenMatrix> block_llt;
    if (my_block > 0) {
        block_llt.compute(
            K_dense.block(block_start, block_start, my_block, my_block));
    }

    const auto apply_K = [&](const Eigen::VectorXd& p) -> Eigen::VectorXd {
        return (K_dense * p).eval();
    };
    const auto apply_M_inv =
        [&](const Eigen::VectorXd& r) -> Eigen::VectorXd {
        Eigen::VectorXd z = Eigen::VectorXd::Zero(m);
        if (my_block > 0) {
            z.segment(block_start, my_block) =
                block_llt.solve(r.segment(block_start, my_block));
        }
#ifdef GPR_LINALG_SCALAPACK
        if (nprocs > 1) {
            // Each rank's segment is one-hot; sum-reduce reconstitutes z.
            // Reduction order does not matter for one-hot contributions.
            MPI_Allreduce(MPI_IN_PLACE, z.data(), m, MPI_DOUBLE, MPI_SUM,
                          MPI_COMM_WORLD);
        }
#endif
        return z;
    };

    linalg::PCGSettings pcg_settings;
    pcg_settings.rtol = 1e-12;
    pcg_settings.max_iterations = static_cast<int>(2 * m);
    auto pcg_result =
        linalg::preconditioned_cg(apply_K, apply_M_inv, y, pcg_settings);
    a = permuteTrainingVector(pcg_result.x);
    b.resize(0);  // Unused on the PCG path.
#else
    calculateMeanPrediction(y);
    calculatePosteriorMeanPrediction();
#endif
}

void GaussianProcessRegression::calculateMeanPrediction(
    const Eigen::VectorXd& y)
{
    // This function mimics the following MATLAB code
    // b = L\[E_all;G_all(:)];
    b = linalg::forward_solve(L, permuteTrainingVector(y));
}

void GaussianProcessRegression::calculatePotential(Observation& image1)
{
    // NOTE: C is a truncated covariance!

    Index_t N_im = image1.R.rows();
    Index_t D = image1.R.cols();
    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    EigenMatrix KK;
    Eigen::VectorXd EG_R;
    aux::AuxiliaryFunctionality aux_func;

    // [repmat(R,D+1,1),reshape(repmat(0:D,N_im,1),[],1)]
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);

    // When the most recent Cholesky rescue in decomposeCovarianceMatrix fails,
    // `a` keeps whatever size it had before (stale from a previous iteration
    // with a differently-sized training set). Emit NaN for energy/gradient so
    // the caller's existing "Energy is not finite" path handles the failure
    // cleanly; the path is already wired into the SCG/dimer outer loops as a
    // retry signal. Same NaN-fallback when the model has no training data
    // at all (R_matrix empty): the per-tile cross-cov assembly downstream
    // would otherwise dereference weights[0] on a zero-size alpha.
    if (R_matrix.rows() == 0 || a.size() == 0 || R_matrix.rows() != a.size()) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        image1.E.resize(1, N_im);
        image1.G.resize(N_im, D);
        for (Index_t i = 0; i < N_im; ++i) image1.E(0, i) = nan;
        for (Index_t i = 0; i < N_im; ++i)
            for (Index_t j = 0; j < D; ++j) image1.G(i, j) = nan;
        ++num_of_potential_calls;
        return;
    }

#ifdef GPR_LINALG_SCALAPACK
    Eigen::VectorXd a_unpermuted =
        hasTrainingPermutation() ? gpr::unpermuteVector(a, training_permutation_)
                                 : a;
    Eigen::VectorXd EG_R_local = Eigen::VectorXd::Zero(R_mod.rows());
    Eigen::VectorXd uDdim, uDdim2;
    extractUniqueIndices(R_indices, uDdim);
    extractUniqueIndices(R_mod_ind, uDdim2);

    accumulateCrossCovarianceMatVecLocal(
        R_matrix, R_mod, R_indices, uDdim, R_mod_ind, uDdim2,
        *const_cov_fun, a_unpermuted, EG_R_local);
    {
        Eigen::VectorXd tmp = Eigen::VectorXd::Zero(R_mod.rows());
        accumulateCrossCovarianceMatVecLocal(
            R_matrix, R_mod, R_indices, uDdim, R_mod_ind, uDdim2,
            *sexpat_cov_func, a_unpermuted, tmp);
        EG_R_local += tmp;
    }

    // accumulateCrossCovarianceMatVecLocal() already returns the assembled
    // prediction vector on every rank. Reducing again here scales the final
    // prediction by nprocs and breaks multi-rank correctness.
    EG_R = EG_R_local;
#else
    // KK =
    // gp_cov(gp,R_all2,[repmat(R,D+1,1),reshape(repmat(0:D,N_im,1),[],1)]);
    evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind, KK);
    KK = permuteTrainingRows(KK);

    // EG_R = KK'*a;
    EG_R.noalias() = KK.transpose() * a;
#endif

    // E_R = EG_R(1:N_im,1);
    image1.E.resize(1, N_im);
    image1.E = Eigen::Map<const Eigen::RowVectorXd>(EG_R.data(), N_im);

    // G_R = reshape(EG_R((N_im+1):end,1),N_im,D);
    // EG_R stores gradient columns contiguously (col-major order in the
    // original loop), so we use a ColMajor map and assign to RowMajor G.
    image1.G.resize(N_im, D);
    image1.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                              Eigen::Dynamic, Eigen::ColMajor>>(
        EG_R.data() + N_im, N_im, D);

    ++num_of_potential_calls;
}

void GaussianProcessRegression::calculatePotentialDispatched(Observation& image1)
{
    switch (uncertainty_mode_) {
    case UncertaintyMode::LAPLACE:
        calculatePotentialLaplace(image1);
        return;
    case UncertaintyMode::LAPLACE_SLICE:
        // Cheap-mean path (vault note
        // Cheap_Mean_Bounded_INLA_Adaptive_Quadrature_2026_05.org).
        // The dimer's mean predict gets called many times per outer
        // iter (rotation/translation steps) but the variance-gated
        // acquisition only consults variance. Route the mean through
        // MAP (single Cholesky-solve on the trained model, no
        // M-burst) and keep calibrated Bayesian variance via the
        // slice cache in calculateVarianceLaplaceSlice. Mirror of the
        // EB pattern at line 3429.
        //
        // RFF layered path: when rff_features_ > 0 and the model is
        // built (buildRFFModel ran post-fit), route mean predicts
        // through the RFF model instead of MAP. The per-call cost
        // drops from O(N (D+1)) (MAP cross-cov + matvec) to
        // O(D_rff D) (constant in N). INLA-Delta variance is
        // unchanged; only the predict-mean hot path is replaced.
        // RFF is the third layer on top of EMD pruning + LAPLACE_SLICE
        // INLA-Delta -- see vault note
        // RFF_LayeredPredict_2026_05.org.
        //
        // calculatePotentialLaplaceSlice() (the slice mixture mean)
        // is kept reachable for off-dispatch benches and the unit
        // test fixture; it just isn't on the production hot path.
        if (rff_features_ > 0 && rff_model_.isBuilt()) {
            calculatePotentialRFF(image1);
        } else {
            calculatePotential(image1);
        }
        return;
    case UncertaintyMode::SVGD:
        calculatePotentialSVGD(image1);
        return;
    case UncertaintyMode::EB:
        // Empirical Bayes: use the MAP point estimate for the mean
        // (no Taylor correction risk on small data) but route the
        // variance through the LAPLACE mixture for calibrated
        // hyperparameter uncertainty. Carlin & Louis 2008 standard;
        // R-INLA's approx hyperpar.dist mode does the same.
        calculatePotential(image1);
        return;
    case UncertaintyMode::BMA:
        calculatePotentialBMA(image1);
        return;
    case UncertaintyMode::MAP:
    default:
        calculatePotential(image1);
        return;
    }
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
    const Eigen::VectorXd b_local =
        lower.solve(y);
    const double y_dot_alpha = b_local.squaredNorm();
    const double log_det = 2.0 * matrix_llt.diagonal().array().log().sum();

    // Stash the L factor so a subsequent same-theta alpha_fn call
    // (slice sampler's accept path) can skip its own Cholesky. Cleared
    // on any LLT failure above. Vault note
    // Cheap_Mean_Bounded_INLA_Adaptive_Quadrature_2026_05.org.
    local_llt_cached_theta_ = w;
    local_llt_cached_L_ = matrix_llt.template triangularView<Eigen::Lower>();
    local_llt_cache_valid_ = true;

    const double e_data =
        0.5 * (static_cast<double>(n) * std::log(2.0 * M_PI) + log_det
               + y_dot_alpha);
    double e_prior = 0.0;
    if (const_cov_fun) e_prior -= const_cov_fun->calculateLogPrior();
    if (sexpat_cov_func) e_prior -= sexpat_cov_func->calculateLogPrior();
    if (lik_gaussian) e_prior -= lik_gaussian->evaluateLogPrior();

    const double energy = e_data + e_prior;
    return std::isfinite(energy) ? energy
                                 : std::numeric_limits<double>::quiet_NaN();
}



} /* namespace gpr */
