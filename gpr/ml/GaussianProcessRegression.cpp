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

namespace {

ScgCurvatureMode parseScgCurvatureMode(const std::string& value)
{
    if (value == "exact") return ScgCurvatureMode::EXACT;
    if (value == "finite_difference")
        return ScgCurvatureMode::FINITE_DIFFERENCE;

    throw std::invalid_argument("Unknown SCG curvature_mode: " + value);
}

constexpr double kInlaMaxLogMagnSigma2 = 0.6931471805599453 - 1e-3;
constexpr Eigen::Index kDistributedExactHessianConsistencyLimit = 1024;

double localTraceProduct(const EigenMatrix& A, const EigenMatrix& B)
{
    if (A.rows() != B.rows() || A.cols() != B.cols()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    double sum = 0.0;
    const Eigen::Index size = A.size();
    const double* a = A.data();
    const double* b = B.data();
    for (Eigen::Index i = 0; i < size; ++i) sum += a[i] * b[i];
    return sum;
}

Eigen::Index leadingDerivativeBlockSize(const Eigen::VectorXd& indices,
                                        const double block_value)
{
    Eigen::Index count = 0;
    while (count < indices.size() && indices(count) == block_value) ++count;
    return count;
}

void addConstantCovarianceBlock(ConstantCF* const_cov_fun,
                                const Eigen::VectorXd& row_indices,
                                const Eigen::VectorXd& col_indices,
                                EigenMatrix& matrix)
{
    if (const_cov_fun == nullptr || matrix.size() == 0) return;
    const double const_sigma2 = const_cov_fun->getConstSigma2();
    if (const_sigma2 == 0.0) return;

    const Eigen::Index row_block =
        leadingDerivativeBlockSize(row_indices, 0.0);
    const Eigen::Index col_block =
        leadingDerivativeBlockSize(col_indices, 0.0);
    if (row_block <= 0 || col_block <= 0 || row_block > matrix.rows() ||
        col_block > matrix.cols()) {
        return;
    }
    matrix.topLeftCorner(row_block, col_block).array() += const_sigma2;
}

bool symmetrizeObservedInformation(Eigen::MatrixXd& H)
{
    if (H.rows() == 0 || H.rows() != H.cols() || !H.allFinite()) {
        return false;
    }
    H = 0.5 * (H + H.transpose());
    return H.allFinite();
}

Eigen::VectorXd inlaClipToLogBox(const Eigen::VectorXd& theta,
                                 const Eigen::VectorXd& lower,
                                 const Eigen::VectorXd& upper)
{
    Eigen::VectorXd clipped = theta;
    for (Eigen::Index i = 0; i < clipped.size(); ++i) {
        clipped(i) = std::min(upper(i), std::max(lower(i), clipped(i)));
    }
    return clipped;
}

void appendScalarColumn(FieldMatrixd& row, const double value)
{
    if (row.size() == 0) {
        row.resize(1, 1);
        row(0, 0) = value;
        return;
    }
    const Eigen::Index old_cols = row.cols();
    row.conservativeResize(1, old_cols + 1);
    row(0, old_cols) = value;
}

template <typename Lhs, typename Rhs>
bool matrixExactlyEqual(const Lhs& lhs, const Rhs& rhs)
{
    if (lhs.rows() != rhs.rows() || lhs.cols() != rhs.cols()) return false;
    if (lhs.size() == 0) return true;
    return (lhs.array() == rhs.array()).all();
}

Eigen::Vector3d priorParametersVector(const PriorBase& prior)
{
    Eigen::Vector3d out;
    out << prior.getMu(), prior.getS2(), prior.getNu();
    return out;
}

void writePredictionVectorToObservation(const Observation& query,
                                        const Eigen::VectorXd& values,
                                        Observation& out)
{
    const Index_t n = query.R.rows();
    const Index_t D = query.R.cols();
    out = query;
    out.E.resize(1, n);
    out.E = Eigen::Map<const Eigen::RowVectorXd>(values.data(), n);
    out.G.resize(n, D);
    out.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                           Eigen::Dynamic, Eigen::ColMajor>>(
        values.data() + n, n, D);
}

template <typename EigenObject>
bool reduce_laplace_factor_vectors_in_grid_order(
    std::vector<EigenObject>& factor_values)
{
    if (factor_values.empty()) return true;

    const Eigen::Index n_values = factor_values.front().size();
    for (const auto& values: factor_values) {
        if (values.size() != n_values) return false;
    }
    const Eigen::Index n_factors =
        static_cast<Eigen::Index>(factor_values.size());
    const Eigen::Index n_total = n_values * n_factors;
    if (n_total > std::numeric_limits<int>::max()) return false;

#ifdef GPR_LINALG_SCALAPACK
    if (gpr::linalg::ScalapackState::instance().nprocs() > 1 &&
        n_total > 0) {
        std::vector<double> buffer(static_cast<std::size_t>(n_total), 0.0);
        for (Eigen::Index k = 0; k < n_factors; ++k) {
            std::copy_n(factor_values[static_cast<std::size_t>(k)].data(),
                        static_cast<std::size_t>(n_values),
                        buffer.data() +
                            static_cast<std::size_t>(k * n_values));
        }

        linalg::ordered_sum_bcast(buffer.data(), static_cast<int>(n_total));

        for (Eigen::Index k = 0; k < n_factors; ++k) {
            std::copy_n(buffer.data() + static_cast<std::size_t>(k * n_values),
                        static_cast<std::size_t>(n_values),
                        factor_values[static_cast<std::size_t>(k)].data());
        }
    }
#endif

    return true;
}

}  // namespace

struct GaussianProcessRegression::LaplacePosteriorStamp {
    std::uint64_t model_revision = 0;
    int mpi_rank = 0;
    int mpi_size = 1;
    bool theta_includes_likelihood_noise = false;
    double sigma2_value = 0.0;
    double likelihood_sigma2 = 0.0;
    double jitter_sigma2_value = 0.0;
    Index_t atom_n_pt = 0;
    Eigen::Index R_rows = 0;
    Eigen::Index R_cols = 0;
    Eigen::Index R_indices_size = 0;
    Eigen::Index y_train_size = 0;
    Eigen::VectorXd theta_star;
    Eigen::VectorXd const_parameters;
    Eigen::VectorXd lik_parameters;
    Eigen::Vector3d sexpat_gaussian_prior = Eigen::Vector3d::Zero();
    Eigen::Vector3d sexpat_sqrtt_prior = Eigen::Vector3d::Zero();

    [[nodiscard]] bool validForPosterior() const noexcept
    {
        return theta_star.size() > 0 && R_rows > 0 && R_cols > 0 &&
               R_indices_size > 0 && y_train_size > 0;
    }

    [[nodiscard]] bool matches(const LaplacePosteriorStamp& other) const
    {
        return model_revision == other.model_revision &&
               mpi_rank == other.mpi_rank && mpi_size == other.mpi_size &&
               theta_includes_likelihood_noise ==
                   other.theta_includes_likelihood_noise &&
               sigma2_value == other.sigma2_value &&
               likelihood_sigma2 == other.likelihood_sigma2 &&
               jitter_sigma2_value == other.jitter_sigma2_value &&
               atom_n_pt == other.atom_n_pt &&
               R_rows == other.R_rows && R_cols == other.R_cols &&
               R_indices_size == other.R_indices_size &&
               y_train_size == other.y_train_size &&
               matrixExactlyEqual(theta_star, other.theta_star) &&
               matrixExactlyEqual(const_parameters, other.const_parameters) &&
               matrixExactlyEqual(lik_parameters, other.lik_parameters) &&
               matrixExactlyEqual(sexpat_gaussian_prior,
                                  other.sexpat_gaussian_prior) &&
               matrixExactlyEqual(sexpat_sqrtt_prior,
                                  other.sexpat_sqrtt_prior);
    }
};

struct GaussianProcessRegression::LaplacePosteriorSignature {
    LaplacePosteriorStamp stamp;
    int mpi_rank = 0;
    int mpi_size = 1;
    bool theta_includes_likelihood_noise = false;
    double sigma2_value = 0.0;
    double likelihood_sigma2 = 0.0;
    double jitter_sigma2_value = 0.0;
    Index_t atom_n_pt = 0;
    Eigen::VectorXd theta_star;
    Eigen::VectorXd const_parameters;
    Eigen::VectorXd lik_parameters;
    Eigen::Vector3d sexpat_gaussian_prior = Eigen::Vector3d::Zero();
    Eigen::Vector3d sexpat_sqrtt_prior = Eigen::Vector3d::Zero();
    EigenMatrix R_matrix_snapshot;
    Eigen::VectorXd R_indices_snapshot;
    Eigen::VectorXd y_train;
    Coord atom_positions;
    FieldMatrixU8 atom_is_frozen;
    FieldMatrixIdx atom_id;
    FieldMatrixi atom_atomic_nrs;
    FieldMatrixIdx atom_type;
    FieldMatrixi atom_pairtype;
    Coord atoms_froz_active_positions;
    FieldMatrixIdx atoms_froz_active_type;
    Coord atoms_froz_inactive_positions;
    FieldMatrixIdx atoms_froz_inactive_type;
    Coord atoms_mov_positions;
    FieldMatrixIdx atoms_mov_type;

    [[nodiscard]] bool matches(const LaplacePosteriorSignature& other) const
    {
        return stamp.matches(other.stamp) && mpi_rank == other.mpi_rank &&
               mpi_size == other.mpi_size &&
               theta_includes_likelihood_noise ==
                   other.theta_includes_likelihood_noise &&
               sigma2_value == other.sigma2_value &&
               likelihood_sigma2 == other.likelihood_sigma2 &&
               jitter_sigma2_value == other.jitter_sigma2_value &&
               atom_n_pt == other.atom_n_pt &&
               matrixExactlyEqual(theta_star, other.theta_star) &&
               matrixExactlyEqual(const_parameters, other.const_parameters) &&
               matrixExactlyEqual(lik_parameters, other.lik_parameters) &&
               matrixExactlyEqual(sexpat_gaussian_prior,
                                  other.sexpat_gaussian_prior) &&
               matrixExactlyEqual(sexpat_sqrtt_prior,
                                  other.sexpat_sqrtt_prior) &&
               matrixExactlyEqual(R_matrix_snapshot,
                                  other.R_matrix_snapshot) &&
               matrixExactlyEqual(R_indices_snapshot,
                                  other.R_indices_snapshot) &&
               matrixExactlyEqual(y_train, other.y_train) &&
               matrixExactlyEqual(atom_positions, other.atom_positions) &&
               matrixExactlyEqual(atom_is_frozen, other.atom_is_frozen) &&
               matrixExactlyEqual(atom_id, other.atom_id) &&
               matrixExactlyEqual(atom_atomic_nrs, other.atom_atomic_nrs) &&
               matrixExactlyEqual(atom_type, other.atom_type) &&
               matrixExactlyEqual(atom_pairtype, other.atom_pairtype) &&
               matrixExactlyEqual(atoms_froz_active_positions,
                                  other.atoms_froz_active_positions) &&
               matrixExactlyEqual(atoms_froz_active_type,
                                  other.atoms_froz_active_type) &&
               matrixExactlyEqual(atoms_froz_inactive_positions,
                                  other.atoms_froz_inactive_positions) &&
               matrixExactlyEqual(atoms_froz_inactive_type,
                                  other.atoms_froz_inactive_type) &&
               matrixExactlyEqual(atoms_mov_positions,
                                  other.atoms_mov_positions) &&
               matrixExactlyEqual(atoms_mov_type, other.atoms_mov_type);
    }
};

struct GaussianProcessRegression::LaplacePosteriorState {
    LaplacePosteriorSignature signature;
    LaplaceINLA laplace;
    std::vector<LaplacePosteriorFactor> factors;
    bool valid = false;
};

struct GaussianProcessRegression::SliceLaplaceState {
    // Stamp used for cache-validity checks. Defined out of line because
    // LaplacePosteriorStamp is private to the .cpp.
    LaplacePosteriorStamp stamp;
    // M = slice_laplace_opts_.n_samples posterior samples drawn by the
    // doubling slice (Neal 2003) on the GP NLML target. theta_samples[k]
    // is the hyperparameter sample, alpha_samples[k] = K(theta_k)^-1 y
    // is the cached predict-side coefficient.
    std::vector<Eigen::VectorXd> theta_samples;
    std::vector<Eigen::VectorXd> alpha_samples;
    // Lower-triangular Cholesky factor of K(theta_k) + jitter, cached
    // per accepted sample (Commit S, vissue GPOptim-z1r2). Used by the
    // proper law-of-total-variance estimator in
    // calculateVarianceLaplaceSlice: each per-sample within-sample
    // variance sigma^2_k(x*) = k_diag - k_cross^T K(theta_k)^-1 k_cross
    // is computed via two triangular solves on L_k -- O(n^2) per query
    // per sample vs O(n^3) full Cholesky if we recomputed.
    //
    // Memory: M * n^2 * 8B doubles. At PET-MAD M = 16, n_eff ~ 1080
    // this is ~150 MB; bounded by the per-fit cache lifetime (cleared
    // when the LaplacePosteriorStamp invalidates).
    std::vector<EigenMatrix> L_samples;
    // Per-sample posterior weights, summing to 1. The slice arm leaves
    // this empty (uniform 1/M is implied); the PSIS-Laplace arm
    // populates it with the self-normalised importance weights from
    // q = N(theta_MAP, H^{-1}) so the predict path forms the weighted
    // LOTV (sympy proof: python/tests/test_sympy_psis_laplace.py).
    std::vector<double> sample_weights;
    // Pareto k_hat diagnostic from the PSIS arm (Vehtari 2024). 0 for
    // the slice arm. > 0.7 means the proposal under-covers the
    // posterior tails and the predict should fall back to MAP.
    double k_hat = 0.0;
    bool psis_reliable = true;
    // Delta-method INLA cache (Rue 2009 sec 3.2; GPstuff INLA mode 0
    // 'gaussian'). Populated by ensureLaplaceDeltaCache when the
    // delta_method flag is set; replaces the LOTV sampling loop with
    // the analytical formula
    //   Var[mu(x*) | y] = Var_MAP(x*) + g(x*)^T H^{-1} g(x*),
    //   g(x*)_j = k_cross^T * dalpha/dtheta_j  (j = 1..p)
    // SymPy proof D1-D7 in python/tests/test_sympy_inla_delta.py.
    bool delta_method = false;
    // Upper-triangular Cholesky factor U of the Hessian H = U^T U at
    // theta_MAP. The between-sample variance per query x* is
    // ||U^{-T} g(x*)||^2; precomputing U avoids per-query Cholesky.
    EigenMatrix hessian_chol_U;
    // dalpha/dtheta_j = -K^{-1} (dK/dtheta_j) alpha for j = 1..p,
    // computed once at theta_MAP via the cached training-cov
    // Cholesky L. Per-query g_j = k_cross^T dalpha_dtheta[j] is a
    // single matvec, so per-call delta-method cost is O(p N n_q)
    // (no per-call Cholesky, no per-call sampling loop).
    std::vector<Eigen::VectorXd> dalpha_dtheta;
    // Sampling diagnostics (target-eval count, accepted/stuck counts,
    // total slice steps). Surfaced via getter for the test harness; not
    // load-bearing for predict correctness.
    int n_target_evals = 0;
    int n_accepted = 0;
    int n_stuck = 0;
    int n_steps = 0;
    bool valid = false;
};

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

bool GaussianProcessRegression::ensureLaplacePosterior()
{
    const LaplacePosteriorStamp stamp = currentLaplacePosteriorStamp();
    if (!stamp.validForPosterior()) {
        laplace_posterior_.reset();
        return false;
    }

    if (laplace_posterior_ && laplace_posterior_->valid &&
        laplace_posterior_->signature.stamp.matches(stamp)) {
        return true;
    }

    const LaplacePosteriorSignature signature =
        currentLaplacePosteriorSignature(stamp);
    if (signature.theta_star.size() == 0 ||
        signature.R_matrix_snapshot.size() == 0 ||
        signature.y_train.size() == 0) {
        laplace_posterior_.reset();
        return false;
    }

    LaplaceINLA local_laplace;
    const bool saved_theta_includes_noise =
        theta_includes_likelihood_noise_;
    laplace::ScopedKernelState fit_guard(*sexpat_cov_func, sigma2,
                                         lik_gaussian.get());
    const bool laplace_fit_ok = fitLaplaceFromScratch(local_laplace);
    fit_guard.restore();
    theta_includes_likelihood_noise_ = saved_theta_includes_noise;
    if (!laplace_fit_ok) {
        laplace_posterior_.reset();
        return false;
    }

    LaplacePosteriorState candidate;
    if (!buildLaplacePosteriorState(local_laplace, signature, candidate)) {
        laplace_posterior_.reset();
        return false;
    }

    laplace_posterior_.reset(
        new LaplacePosteriorState(std::move(candidate)));
    return true;
}

bool GaussianProcessRegression::buildRankOwnedPosteriorFactor(
    const LaplacePosteriorSignature& signature,
    LaplacePosteriorFactor& factor,
    const LaplaceTrainingCovarianceGeometry* geometry)
{
    factor.valid = false;
    factor.weight = 0.0;
    factor.phi = std::numeric_limits<double>::infinity();
    factor.y_dot_alpha = 0.0;
    factor.alpha.resize(0);
    factor.L.resize(0, 0);

    if (!factor.owned || signature.y_train.size() == 0 ||
        factor.theta.size() == 0) {
        return false;
    }

#ifdef GPR_LINALG_SCALAPACK
    if (!hasTrainingPermutation() && R_indices.size() > 0) {
        prepareTrainingPermutation(R_indices);
    }
#endif

    laplace::ScopedKernelState kernel_guard(*sexpat_cov_func, sigma2,
                                            lik_gaussian.get());
    kernel_guard.applyTheta(factor.theta);

    EigenMatrix C_local;
    if (geometry != nullptr && geometry->valid) {
        if (!assembleLaplaceTrainingCovarianceFromGeometry(
                *geometry, factor.theta, C_local)) {
            return false;
        }
    } else {
        evaluateTrainingCovarianceMatrix(R_matrix, R_indices, C_local,
                                         /*serial_per_rank=*/true);
    }
    if (jitter_sigma2 > 0.0) {
        C_local.diagonal().array() += jitter_sigma2;
    }

    double e_prior = 0.0;
    if (const_cov_fun) e_prior -= const_cov_fun->calculateLogPrior();
    if (sexpat_cov_func) e_prior -= sexpat_cov_func->calculateLogPrior();
    if (lik_gaussian) e_prior -= lik_gaussian->evaluateLogPrior();

    Eigen::LLT<EigenMatrix> llt(C_local);
    if (llt.info() != Eigen::Success) return false;
    factor.L = llt.matrixL();
    const Eigen::VectorXd b_local =
        factor.L.triangularView<Eigen::Lower>().solve(signature.y_train);
    factor.alpha =
        factor.L.triangularView<Eigen::Lower>().adjoint().solve(b_local);
    factor.y_dot_alpha = signature.y_train.dot(factor.alpha);
    factor.phi =
        0.5 * (static_cast<double>(signature.y_train.size()) *
                   std::log(2.0 * M_PI) +
               factor.L.diagonal().array().log().sum() * 2.0 +
               factor.y_dot_alpha) +
        e_prior;
    if (!std::isfinite(factor.phi) ||
        !std::isfinite(factor.y_dot_alpha)) {
        return false;
    }
    factor.valid = true;
    return true;
}

bool GaussianProcessRegression::buildLaplaceTrainingCovarianceGeometry(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    LaplaceTrainingCovarianceGeometry& geometry) const
{
    geometry = LaplaceTrainingCovarianceGeometry{};
    if (sexpat_cov_func == nullptr || x.rows() <= 0 ||
        x.rows() != x_ind.rows() || x.cols() < 2) {
        return false;
    }

    geometry.indices = x_ind;
    geometry.rows = x.rows();
    geometry.repetitive_block_size = getNumberOfRepetitiveIndices(x_ind);
    if (geometry.repetitive_block_size <= 0) return false;
    extractUniqueIndices(x_ind, geometry.unique_derivative_indices);

    Eigen::Map<const Eigen::ArrayXd> ind_array(x_ind.data(), x_ind.size());
    FieldMatrixd x_loc_0, x_loc_1, x_loc_2;
    FieldMatrixIdx dims1(1, 1), dims2(1, 1);
    x_loc_0.resize((Index_t)(ind_array == 0).count(),
                   (Index_t)x.cols() + 1);
    x_loc_0.setZero();
    if (x_loc_0.rows() <= 0) return false;
    extractCoordinatesByIndex(x, x_ind, 0, x_loc_0);

    auto append_block =
        [&](const FieldMatrixd& left, const FieldMatrixd& right,
            const Index_t row_value, const Index_t col_value,
            const FieldMatrixIdx& left_dims, const FieldMatrixIdx& right_dims,
            const uint8_t derivative_options,
            const bool has_transpose_mirror,
            const Index_t mirror_row_value,
            const Index_t mirror_col_value) -> bool {
        LaplaceTrainingCovarianceGeometry::Block block;
        block.row_value = row_value;
        block.col_value = col_value;
        block.has_transpose_mirror = has_transpose_mirror;
        block.mirror_row_value = mirror_row_value;
        block.mirror_col_value = mirror_col_value;
        if (!sexpat_cov_func->buildCrossBlockGeometry(
                left, right, derivative_options, left_dims, right_dims,
                block.sexpat)) {
            return false;
        }
        geometry.blocks.push_back(std::move(block));
        return true;
    };

    if (!append_block(x_loc_0, x_loc_0, 0, 0, dims1, dims2, 0,
                      /*has_transpose_mirror=*/false, 0, 0)) {
        return false;
    }

    for (Index_t n = 0; n < geometry.unique_derivative_indices.size(); ++n) {
        const Index_t row_value =
            static_cast<Index_t>(geometry.unique_derivative_indices[n]);
        dims1(0, 0) = row_value;
        x_loc_1.resize((Index_t)(ind_array == row_value).count(),
                       (Index_t)x.cols() + 1);
        x_loc_1.setZero();
        extractCoordinatesByIndex(x, x_ind, row_value, x_loc_1);
        if (x_loc_1.rows() <= 0) return false;

        if (!append_block(x_loc_1, x_loc_0, row_value, 0, dims1, dims2,
                          OptionsForGradCalculation::D1,
                          /*has_transpose_mirror=*/true, 0, row_value)) {
            return false;
        }

        if (!append_block(x_loc_1, x_loc_1, row_value, row_value, dims1,
                          dims1,
                          OptionsForGradCalculation::D1 |
                              OptionsForGradCalculation::D2 |
                              OptionsForGradCalculation::D12,
                          /*has_transpose_mirror=*/false, row_value,
                          row_value)) {
            return false;
        }

        for (Index_t m = n + 1; m < geometry.unique_derivative_indices.size();
             ++m) {
            const Index_t col_value =
                static_cast<Index_t>(geometry.unique_derivative_indices[m]);
            dims2(0, 0) = col_value;
            x_loc_2.resize((Index_t)(ind_array == col_value).count(),
                           (Index_t)x.cols() + 1);
            x_loc_2.setZero();
            extractCoordinatesByIndex(x, x_ind, col_value, x_loc_2);
            if (x_loc_2.rows() <= 0) return false;
            if (!append_block(x_loc_1, x_loc_2, row_value, col_value, dims1,
                              dims2,
                              OptionsForGradCalculation::D1 |
                                  OptionsForGradCalculation::D2 |
                                  OptionsForGradCalculation::D12,
                              /*has_transpose_mirror=*/true, col_value,
                              row_value)) {
                return false;
            }
        }
    }

    geometry.valid = true;
    return true;
}

bool GaussianProcessRegression::assembleLaplaceTrainingCovarianceFromGeometry(
    const LaplaceTrainingCovarianceGeometry& geometry,
    const Eigen::VectorXd& theta, EigenMatrix& cov_matrix) const
{
    cov_matrix.resize(0, 0);
    if (!geometry.valid || sexpat_cov_func == nullptr || theta.size() < 2 ||
        geometry.rows <= 0 || geometry.indices.rows() != geometry.rows) {
        return false;
    }

    cov_matrix.resize(geometry.rows, geometry.rows);
    cov_matrix.setZero();
    addConstantCovarianceBlock(const_cov_fun.get(), geometry.indices,
                               geometry.indices, cov_matrix);

    auto add_geometry_block =
        [&](const Index_t row_value, const Index_t col_value,
            const FieldMatrixd& field, const bool transpose_field) -> bool {
        const Index_t block_size = geometry.repetitive_block_size;
        const Index_t row_start = row_value * block_size;
        const Index_t col_start = col_value * block_size;
        if (block_size <= 0 || row_start + block_size > cov_matrix.rows() ||
            col_start + block_size > cov_matrix.cols()) {
            return false;
        }
        if (!transpose_field) {
            if (field.rows() < block_size || field.cols() < block_size) {
                return false;
            }
            cov_matrix.block(row_start, col_start, block_size, block_size)
                .noalias() += field.block(0, 0, block_size, block_size);
        } else {
            if (field.rows() < block_size || field.cols() < block_size) {
                return false;
            }
            cov_matrix.block(row_start, col_start, block_size, block_size)
                .noalias() +=
                field.block(0, 0, block_size, block_size).transpose();
        }
        return true;
    };

    FieldMatrixd block_covariance;
    for (const auto& block: geometry.blocks) {
        if (!sexpat_cov_func->evaluateCrossBlockGeometry(
                block.sexpat, theta, block_covariance)) {
            return false;
        }
        if (!add_geometry_block(block.row_value, block.col_value,
                                block_covariance,
                                /*transpose_field=*/false)) {
            return false;
        }
        if (block.has_transpose_mirror) {
            if (!add_geometry_block(block.mirror_row_value,
                                    block.mirror_col_value, block_covariance,
                                    /*transpose_field=*/true)) {
                return false;
            }
        }
    }

    double noise = lik_gaussian != nullptr ? lik_gaussian->getSigma2() : 0.0;
    const Eigen::Index n_cov = covarianceParameterCount();
    if (theta_includes_likelihood_noise_ && n_cov > 0 &&
        theta.size() > n_cov) {
        noise = std::exp(theta(theta.size() - 1));
    }
    if (noise != 0.0) cov_matrix.diagonal().array() += noise;
    return true;
}

bool GaussianProcessRegression::buildLaplacePosteriorState(
    const LaplaceINLA& local_laplace,
    const LaplacePosteriorSignature& signature,
    LaplacePosteriorState& state)
{
    const std::vector<Eigen::VectorXd>& theta_grid =
        local_laplace.gridPoints();
    const Eigen::VectorXd& w_grid = local_laplace.gridWeights();
    const int K = static_cast<int>(theta_grid.size());
    if (K == 0 || w_grid.size() != K || signature.y_train.size() == 0) {
        return false;
    }

    const Eigen::MatrixXd precision = local_laplace.precisionMatrix();
    if (precision.rows() != theta_grid.front().size() ||
        precision.cols() != theta_grid.front().size()) {
        return false;
    }

    state = LaplacePosteriorState{};
    state.signature = signature;
    state.laplace = local_laplace;
    state.factors.resize(static_cast<std::size_t>(K));
    for (int k = 0; k < K; ++k) {
        state.factors[static_cast<std::size_t>(k)].theta = theta_grid[k];
        state.factors[static_cast<std::size_t>(k)].owner_rank =
            k % signature.mpi_size;
        state.factors[static_cast<std::size_t>(k)].owned =
            state.factors[static_cast<std::size_t>(k)].owner_rank ==
            signature.mpi_rank;
    }

    bool rank_owns_factor = false;
    for (const auto& factor: state.factors) {
        if (factor.owned) {
            rank_owns_factor = true;
            break;
        }
    }

    LaplaceTrainingCovarianceGeometry training_geometry;
    const LaplaceTrainingCovarianceGeometry* training_geometry_ptr = nullptr;
    if (rank_owns_factor &&
        buildLaplaceTrainingCovarianceGeometry(R_matrix, R_indices,
                                               training_geometry)) {
        training_geometry_ptr = &training_geometry;
    }

    std::vector<double> phi_buf(K, std::numeric_limits<double>::infinity());
    std::vector<int> valid_buf(K, 0);

    for (int k = signature.mpi_rank; k < K; k += signature.mpi_size) {
        auto& factor = state.factors[static_cast<std::size_t>(k)];
        if (!buildRankOwnedPosteriorFactor(signature, factor,
                                           training_geometry_ptr)) {
            continue;
        }
        phi_buf[static_cast<std::size_t>(k)] = factor.phi;
        valid_buf[static_cast<std::size_t>(k)] = 1;
    }

#ifdef GPR_LINALG_SCALAPACK
    if (signature.mpi_size > 1) {
        MPI_Allreduce(MPI_IN_PLACE, phi_buf.data(), K, MPI_DOUBLE, MPI_MIN,
                      MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, valid_buf.data(), K, MPI_INT, MPI_MAX,
                      MPI_COMM_WORLD);
    }
#endif

    if (!valid_buf.front() || !std::isfinite(phi_buf.front())) {
        return false;
    }
    for (int k = 0; k < K; ++k) {
        if (!valid_buf[static_cast<std::size_t>(k)] ||
            !std::isfinite(phi_buf[static_cast<std::size_t>(k)])) {
            state.factors[static_cast<std::size_t>(k)].valid = false;
            state.factors[static_cast<std::size_t>(k)].weight = 0.0;
            continue;
        }
        state.factors[static_cast<std::size_t>(k)].phi =
            phi_buf[static_cast<std::size_t>(k)];
        state.factors[static_cast<std::size_t>(k)].valid = true;
    }

    const Eigen::VectorXd theta_star = theta_grid.front();
    const double phi_star = phi_buf.front();
    std::vector<double> delta_phi(K, std::numeric_limits<double>::infinity());
    double delta_min = std::numeric_limits<double>::infinity();
    for (int k = 0; k < K; ++k) {
        if (!state.factors[static_cast<std::size_t>(k)].valid) continue;
        const Eigen::VectorXd dtheta = theta_grid[k] - theta_star;
        const double quad = 0.5 * dtheta.dot(precision * dtheta);
        delta_phi[static_cast<std::size_t>(k)] =
            phi_buf[static_cast<std::size_t>(k)] - phi_star - quad;
        if (!std::isfinite(delta_phi[static_cast<std::size_t>(k)])) {
            return false;
        }
        delta_min =
            std::min(delta_min, delta_phi[static_cast<std::size_t>(k)]);
    }
    if (!std::isfinite(delta_min)) return false;

    double Z = 0.0;
    for (int k = 0; k < K; ++k) {
        if (!state.factors[static_cast<std::size_t>(k)].valid) continue;
        const double weight =
            w_grid(k) *
            std::exp(-(delta_phi[static_cast<std::size_t>(k)] - delta_min));
        if (!std::isfinite(weight)) return false;
        state.factors[static_cast<std::size_t>(k)].weight = weight;
        Z += weight;
    }
    if (!(Z > 0.0)) return false;
    for (auto& factor: state.factors) factor.weight /= Z;

#ifdef GPR_LINALG_SCALAPACK
    if (signature.mpi_size > 1 &&
        signature.y_train.size() <= std::numeric_limits<int>::max()) {
        const int alpha_count = static_cast<int>(signature.y_train.size());
        for (auto& factor: state.factors) {
            if (!factor.valid) continue;
            if (factor.alpha.size() != signature.y_train.size()) {
                factor.alpha.resize(signature.y_train.size());
            }
            MPI_Bcast(factor.alpha.data(), alpha_count, MPI_DOUBLE,
                      factor.owner_rank, MPI_COMM_WORLD);
        }
    }
#endif

    state.valid = true;
    return true;
}

bool GaussianProcessRegression::buildUniformParticlePosteriorState(
    const std::vector<Eigen::VectorXd>& particles,
    const LaplacePosteriorSignature& signature,
    LaplacePosteriorState& state)
{
    const int K = static_cast<int>(particles.size());
    if (K == 0 || signature.y_train.size() == 0) return false;

    state = LaplacePosteriorState{};
    state.signature = signature;
    state.factors.resize(static_cast<std::size_t>(K));
    for (int k = 0; k < K; ++k) {
        auto& factor = state.factors[static_cast<std::size_t>(k)];
        factor.theta = particles[static_cast<std::size_t>(k)];
        factor.owner_rank = k % signature.mpi_size;
        factor.owned = factor.owner_rank == signature.mpi_rank;
    }

    std::vector<int> valid_buf(K, 0);
    for (int k = signature.mpi_rank; k < K; k += signature.mpi_size) {
        auto& factor = state.factors[static_cast<std::size_t>(k)];
        if (!buildRankOwnedPosteriorFactor(signature, factor)) continue;
        valid_buf[static_cast<std::size_t>(k)] = 1;
    }

#ifdef GPR_LINALG_SCALAPACK
    if (signature.mpi_size > 1) {
        MPI_Allreduce(MPI_IN_PLACE, valid_buf.data(), K, MPI_INT, MPI_MAX,
                      MPI_COMM_WORLD);
    }
#endif

    int n_valid = 0;
    for (int k = 0; k < K; ++k) {
        auto& factor = state.factors[static_cast<std::size_t>(k)];
        factor.valid = valid_buf[static_cast<std::size_t>(k)] != 0;
        if (factor.valid) ++n_valid;
    }
    if (n_valid == 0) return false;

    const double weight = 1.0 / static_cast<double>(n_valid);
    for (auto& factor: state.factors) {
        factor.weight = factor.valid ? weight : 0.0;
    }
    state.valid = true;
    return true;
}

bool GaussianProcessRegression::calculateRankOwnedMapPosteriorMoments(
    const Observation& query, Observation& mean_out,
    Observation* variance_out)
{
    const LaplacePosteriorSignature signature =
        currentLaplacePosteriorSignature();
    if (signature.theta_star.size() == 0 || signature.y_train.size() == 0) {
        return false;
    }

    LaplacePosteriorState state;
    state.signature = signature;
    state.factors.resize(1);
    auto& factor = state.factors.front();
    factor.theta = signature.theta_star;
    factor.owner_rank = 0;
    factor.owned = signature.mpi_rank == 0;

    int valid = 0;
    if (factor.owned && buildRankOwnedPosteriorFactor(signature, factor)) {
        valid = 1;
    }
#ifdef GPR_LINALG_SCALAPACK
    if (signature.mpi_size > 1) {
        MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MAX,
                      MPI_COMM_WORLD);
    }
#endif
    if (valid == 0) return false;

    factor.valid = true;
    factor.weight = 1.0;
    state.valid = true;
    return calculateLaplacePosteriorMoments(state, query, mean_out,
                                            variance_out);
}

bool GaussianProcessRegression::calculateLaplacePosteriorMean(
    const LaplacePosteriorState& state, const Observation& query,
    Observation& mean_out,
    std::vector<Eigen::VectorXd>* owned_factor_mean_vectors)
{
    if (!state.valid) return false;
    const Index_t N_im = query.R.rows();
    const Index_t D = query.R.cols();
    if (N_im <= 0 || D <= 0) return false;

    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(query.R, R_mod, R_mod_ind);

    Eigen::VectorXd uDdim, uDdim2;
    extractUniqueIndices(R_indices, uDdim);
    extractUniqueIndices(R_mod_ind, uDdim2);

    const Index_t num_rep1 = getNumberOfRepetitiveIndices(R_indices);
    const Index_t num_rep2 = getNumberOfRepetitiveIndices(R_mod_ind);
    if (num_rep1 <= 0 || num_rep2 <= 0) return false;

    Eigen::VectorXd local_mean = Eigen::VectorXd::Zero(R_mod.rows());
    std::vector<Eigen::VectorXd> deterministic_factor_mean_vectors;
    std::vector<Eigen::VectorXd>* factor_mean_vectors =
        owned_factor_mean_vectors;
#ifdef GPR_LINALG_SCALAPACK
    const bool reduce_factor_means_in_grid_order = state.signature.mpi_size > 1;
    if (reduce_factor_means_in_grid_order && factor_mean_vectors == nullptr) {
        factor_mean_vectors = &deterministic_factor_mean_vectors;
    }
#else
    const bool reduce_factor_means_in_grid_order = false;
#endif
    if (factor_mean_vectors != nullptr) {
        factor_mean_vectors->assign(state.factors.size(),
                                    Eigen::VectorXd::Zero(R_mod.rows()));
    }

    const Eigen::Index alpha_size = R_matrix.rows();
    bool all_valid_alphas_available = alpha_size > 0;
    for (const auto& factor: state.factors) {
        if (factor.valid && factor.alpha.size() != alpha_size) {
            all_valid_alphas_available = false;
            break;
        }
    }
    const bool use_block_partition =
        factor_mean_vectors == nullptr &&
        !force_factor_owner_laplace_mean_for_testing_ &&
        all_valid_alphas_available;
    if (use_block_partition) {
        ++laplace_mean_block_partition_calls_for_testing_;
    }
    std::size_t mean_block_index = 0;
    auto rank_owns_mean_block = [&]() {
        if (!use_block_partition) return true;
        const bool owned =
            static_cast<int>(mean_block_index % state.signature.mpi_size) ==
            state.signature.mpi_rank;
        ++mean_block_index;
        return owned;
    };
    auto factor_contributes = [&](const LaplacePosteriorFactor& factor) {
        if (!factor.valid || !(factor.weight > 0.0)) return false;
        if (use_block_partition) return factor.alpha.size() == alpha_size;
        return factor.owned;
    };

    auto add_block_contribution =
        [&](const LaplacePosteriorFactor& factor,
            const std::size_t factor_idx, const Index_t row_val,
            const Index_t col_val, const FieldMatrixd& field,
            const bool transpose_field) -> bool {
            const Index_t row_start = row_val * num_rep1;
            const Index_t col_start = col_val * num_rep2;
            if (row_start + num_rep1 > factor.alpha.size() ||
                col_start + num_rep2 > local_mean.size()) {
                return false;
            }
            if ((!transpose_field &&
                 (field.rows() != num_rep1 || field.cols() != num_rep2)) ||
                (transpose_field &&
                 (field.rows() != num_rep2 || field.cols() != num_rep1))) {
                return false;
            }

            const Eigen::Map<const Eigen::VectorXd> weight_block(
                factor.alpha.data() + row_start, num_rep1);
            Eigen::VectorXd contribution;
            if (transpose_field) {
                contribution = field * weight_block;
            } else {
                contribution = field.transpose() * weight_block;
            }
            local_mean.segment(col_start, num_rep2).noalias() +=
                factor.weight * contribution;
            if (factor_mean_vectors != nullptr) {
                (*factor_mean_vectors)[factor_idx]
                    .segment(col_start, num_rep2)
                    .noalias() += contribution;
            }
            return true;
        };

    Eigen::Map<const Eigen::ArrayXd> ind_Ddim_copy(R_indices.data(),
                                                   R_indices.size());
    Eigen::Map<const Eigen::ArrayXd> ind_Ddim2_copy(R_mod_ind.data(),
                                                    R_mod_ind.size());

    FieldMatrixd x1_loc_0, x2_loc_0, x1_loc_1, x2_loc_1;
    FieldMatrixd C_temp;
    FieldMatrixIdx dims1(1, 1), dims2(1, 1);

    x1_loc_0.resize((Index_t)(ind_Ddim_copy == 0).count(),
                    (Index_t)R_matrix.cols() + 1);
    x1_loc_0.setZero();
    x2_loc_0.resize((Index_t)(ind_Ddim2_copy == 0).count(),
                    (Index_t)R_mod.cols() + 1);
    x2_loc_0.setZero();
    extractCoordinatesByIndex(R_matrix, R_indices, 0, x1_loc_0);
    extractCoordinatesByIndex(R_mod, R_mod_ind, 0, x2_loc_0);

    if (const_cov_fun && x1_loc_0.rows() > 0 && x2_loc_0.rows() > 0) {
        if (rank_owns_mean_block()) {
            const_cov_fun->calculateCovarianceMatrix(x1_loc_0, x2_loc_0,
                                                     C_temp);
            for (std::size_t k = 0; k < state.factors.size(); ++k) {
                const auto& factor = state.factors[k];
                if (!factor_contributes(factor)) continue;
                if (!add_block_contribution(factor, k, 0, 0, C_temp,
                                            /*transpose_field=*/false)) {
                    return false;
                }
            }
        }
    }

    if (sexpat_cov_func) {
        auto process_sexpat_block =
            [&](FieldMatrixd& x_left, FieldMatrixd& x_right,
                const Index_t row_val, const Index_t col_val,
                FieldMatrixIdx& dim_left, FieldMatrixIdx& dim_right,
                const uint8_t derivative_options,
                const bool transpose_field) -> bool {
                if (x_left.rows() == 0 || x_right.rows() == 0) return true;
                if (!rank_owns_mean_block()) return true;

                SexpatCF::CrossBlockGeometry block_geometry;
                if (!sexpat_cov_func->buildCrossBlockGeometry(
                        x_left, x_right, derivative_options, dim_left,
                        dim_right, block_geometry)) {
                    return false;
                }
                for (std::size_t k = 0; k < state.factors.size(); ++k) {
                    const auto& factor = state.factors[k];
                    if (!factor_contributes(factor)) continue;

                    const Index_t row_start = row_val * num_rep1;
                    const Index_t col_start = col_val * num_rep2;
                    if (row_start + num_rep1 > factor.alpha.size() ||
                        col_start + num_rep2 > local_mean.size()) {
                        return false;
                    }

                    const Eigen::Map<const Eigen::VectorXd> weight_block(
                        factor.alpha.data() + row_start, num_rep1);
                    Eigen::VectorXd contribution;
                    if (!sexpat_cov_func->applyCrossBlockGeometryToVector(
                            block_geometry, factor.theta, weight_block,
                            transpose_field, contribution)) {
                        return false;
                    }
                    local_mean.segment(col_start, num_rep2).noalias() +=
                        factor.weight * contribution;
                    if (factor_mean_vectors != nullptr) {
                        (*factor_mean_vectors)[k]
                            .segment(col_start, num_rep2)
                            .noalias() += contribution;
                    }
                }
                return true;
            };

        if (!process_sexpat_block(x1_loc_0, x2_loc_0, 0, 0, dims1, dims2,
                                  0, /*transpose_field=*/false)) {
            return false;
        }

        if ((ind_Ddim_copy == 0).count() > 0) {
            for (Index_t i = 0; i < uDdim2.size(); ++i) {
                const Index_t pred_block = static_cast<Index_t>(uDdim2[i]);
                dims2(0, 0) = pred_block;
                x2_loc_1.resize(
                    (Index_t)(ind_Ddim2_copy == pred_block).count(),
                    (Index_t)R_mod.cols() + 1);
                x2_loc_1.setZero();
                extractCoordinatesByIndex(R_mod, R_mod_ind, pred_block,
                                          x2_loc_1);
                if (!process_sexpat_block(
                        x2_loc_1, x1_loc_0, 0, pred_block, dims2, dims1,
                        OptionsForGradCalculation::D1,
                        /*transpose_field=*/true)) {
                    return false;
                }
            }
        }

        if ((ind_Ddim2_copy == 0).count() > 0) {
            for (Index_t i = 0; i < uDdim.size(); ++i) {
                const Index_t obs_block = static_cast<Index_t>(uDdim[i]);
                dims1(0, 0) = obs_block;
                x1_loc_1.resize(
                    (Index_t)(ind_Ddim_copy == obs_block).count(),
                    (Index_t)R_matrix.cols() + 1);
                x1_loc_1.setZero();
                extractCoordinatesByIndex(R_matrix, R_indices, obs_block,
                                          x1_loc_1);
                if (!process_sexpat_block(
                        x1_loc_1, x2_loc_0, obs_block, 0, dims1, dims2,
                        OptionsForGradCalculation::D1,
                        /*transpose_field=*/false)) {
                    return false;
                }
            }
        }

        for (Index_t i = 0; i < uDdim.size(); ++i) {
            const Index_t obs_block = static_cast<Index_t>(uDdim[i]);
            dims1(0, 0) = obs_block;
            x1_loc_1.resize((Index_t)(ind_Ddim_copy == obs_block).count(),
                            (Index_t)R_matrix.cols() + 1);
            x1_loc_1.setZero();
            extractCoordinatesByIndex(R_matrix, R_indices, obs_block,
                                      x1_loc_1);
            for (Index_t j = 0; j < uDdim2.size(); ++j) {
                const Index_t pred_block = static_cast<Index_t>(uDdim2[j]);
                dims2(0, 0) = pred_block;
                x2_loc_1.resize(
                    (Index_t)(ind_Ddim2_copy == pred_block).count(),
                    (Index_t)R_mod.cols() + 1);
                x2_loc_1.setZero();
                extractCoordinatesByIndex(R_mod, R_mod_ind, pred_block,
                                          x2_loc_1);
                if (!process_sexpat_block(
                        x1_loc_1, x2_loc_1, obs_block, pred_block, dims1,
                        dims2,
                        OptionsForGradCalculation::D1 |
                            OptionsForGradCalculation::D2 |
                            OptionsForGradCalculation::D12,
                        /*transpose_field=*/false)) {
                    return false;
                }
            }
        }
    }

#ifdef GPR_LINALG_SCALAPACK
    if (state.signature.mpi_size > 1) {
        if (reduce_factor_means_in_grid_order) {
            if (factor_mean_vectors == nullptr ||
                !reduce_laplace_factor_vectors_in_grid_order(
                    *factor_mean_vectors)) {
                return false;
            }
            local_mean.setZero();
            for (std::size_t k = 0; k < state.factors.size(); ++k) {
                const auto& factor =
                    state.factors[static_cast<std::size_t>(k)];
                if (!factor.valid || !(factor.weight > 0.0)) continue;
                local_mean.noalias() += factor.weight *
                                        (*factor_mean_vectors)[k];
            }
        } else {
            if (local_mean.size() > std::numeric_limits<int>::max()) {
                return false;
            }
            linalg::ordered_sum_bcast(local_mean.data(),
                                      static_cast<int>(local_mean.size()));
        }
    }
#endif

    writePredictionVectorToObservation(query, local_mean, mean_out);
    return true;
}

bool GaussianProcessRegression::calculateLaplacePosteriorMoments(
    const LaplacePosteriorState& state, const Observation& query,
    Observation& mean_out, Observation* variance_out)
{
    if (!state.valid) return false;
    const int N_im = static_cast<int>(query.R.rows());
    const int D = static_cast<int>(query.R.cols());
    if (N_im <= 0 || D <= 0) return false;

    std::vector<Eigen::VectorXd> owned_factor_mean_vectors;
    const bool need_factor_means = variance_out != nullptr;
    if (!calculateLaplacePosteriorMean(
            state, query, mean_out,
            need_factor_means ? &owned_factor_mean_vectors : nullptr)) {
        return false;
    }

    if (variance_out != nullptr) {
        variance_out->R = query.R;
        variance_out->E = FieldMatrixd::Zero(1, N_im);
        variance_out->G = FieldMatrixd::Zero(N_im, D);
        std::vector<FieldMatrixd> factor_variance_E(
            state.factors.size(), FieldMatrixd::Zero(1, N_im));
        std::vector<FieldMatrixd> factor_variance_G(
            state.factors.size(), FieldMatrixd::Zero(N_im, D));

        laplace::ScopedKernelState kernel_guard(*sexpat_cov_func, sigma2,
                                                lik_gaussian.get());
        for (std::size_t k = 0; k < state.factors.size(); ++k) {
            const auto& factor = state.factors[k];
            if (!factor.owned || !factor.valid || !(factor.weight > 0.0)) {
                continue;
            }
            kernel_guard.applyTheta(factor.theta);
            Observation scratch_mu = query;
            writePredictionVectorToObservation(query,
                                               owned_factor_mean_vectors[k],
                                               scratch_mu);

            Observation scratch_var = query;
            calculateVarianceLocal(scratch_var, factor.L);
            const double variance_prefactor =
                localVariancePrefactorFromQuadratic(
                    state.signature.y_train, factor.y_dot_alpha);
            if (!std::isfinite(variance_prefactor) ||
                !(variance_prefactor > 0.0)) {
                return false;
            }
            scratch_var.E.array() *= variance_prefactor;
            scratch_var.G.array() *= variance_prefactor;

            const FieldMatrixd dE = scratch_mu.E - mean_out.E;
            const FieldMatrixd dG = scratch_mu.G - mean_out.G;
            factor_variance_E[k].noalias() =
                scratch_var.E + dE.cwiseProduct(dE);
            factor_variance_G[k].noalias() =
                scratch_var.G + dG.cwiseProduct(dG);
        }

        if (!reduce_laplace_factor_vectors_in_grid_order(factor_variance_E) ||
            !reduce_laplace_factor_vectors_in_grid_order(factor_variance_G)) {
            return false;
        }
        for (std::size_t k = 0; k < state.factors.size(); ++k) {
            const auto& factor = state.factors[k];
            if (!factor.valid || !(factor.weight > 0.0)) continue;
            variance_out->E.noalias() += factor.weight * factor_variance_E[k];
            variance_out->G.noalias() += factor.weight * factor_variance_G[k];
        }
        variance_out->E = variance_out->E.cwiseMax(0.0);
        variance_out->G = variance_out->G.cwiseMax(0.0);
    }

    return true;
}

bool GaussianProcessRegression::calculateLaplaceGridMoments(
    const LaplaceINLA& local_laplace, const Observation& query,
    Observation& mean_out, Observation* variance_out)
{
    const LaplacePosteriorSignature signature =
        currentLaplacePosteriorSignature();
    LaplacePosteriorState state;
    if (!buildLaplacePosteriorState(local_laplace, signature, state)) {
        return false;
    }
    return calculateLaplacePosteriorMoments(state, query, mean_out,
                                            variance_out);
}

void GaussianProcessRegression::calculateVarianceLaplace(Observation& image1)
{
    if (!ensureLaplacePosterior()) {
        calculateVariance(image1);
        return;
    }

    Observation mean_out = image1;
    Observation variance_out = image1;
    if (!calculateLaplacePosteriorMoments(*laplace_posterior_, image1,
                                          mean_out, &variance_out)) {
        calculateVariance(image1);
        return;
    }
    image1.E = variance_out.E;
    image1.G = variance_out.G;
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

void GaussianProcessRegression::evaluateTrainingCovarianceMatrix(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind, EigenMatrix& cov_matrix,
    bool serial_per_rank)
{
    Index_t n = (Index_t)x.rows();
    Eigen::VectorXd uDdim;  // unique derivatives' dimensions
    EigenMatrix Ktemp;

    cov_matrix.resize(n, n);
    cov_matrix.setZero();

    extractUniqueIndices(x_ind, uDdim);

#ifdef GPR_LINALG_SCALAPACK
    if (serial_per_rank) {
        // Local path required by callers that hold rank-divergent kernel
        // state (e.g. SVGD per-particle predict, evaluateEnergyAnd-
        // GradientLocal): every rank assembles the full kernel without
        // touching MPI / BLACS. applyCovarianceFunction with
        // serial_per_rank=true skips both the round-robin block
        // distribution and the Allreduce. The LikGaussian noise diagonal
        // is rank-local already.
        addConstantCovarianceBlock(const_cov_fun.get(), x_ind, x_ind,
                                   cov_matrix);
        applyCovarianceFunction(x, x_ind, uDdim, *sexpat_cov_func, Ktemp,
                                /*do_reduce=*/false, /*serial_per_rank=*/true);
        cov_matrix.noalias() += Ktemp;
        FieldMatrixd C_lik;
        lik_gaussian->evaluateTrainingCovarianceMatrix(x, C_lik);
        cov_matrix += C_lik;
    } else {
        // Fused distributed path: compute both kernels without reduction,
        // accumulate into cov_matrix, then reduce only to the root rank
        // which hands the matrix to ScaLAPACK for factorization. Avoids
        // replicating the dense training covariance on every rank before
        // immediately redistributing it.
        auto& _st = linalg::ScalapackState::instance();
        const int tile_size = static_cast<int>(x_ind.maxCoeff()) + 1;
        _st.initialize(tile_size);
        if (_st.nprocs() <= 1 || _st.myrank() == 0) {
            addConstantCovarianceBlock(const_cov_fun.get(), x_ind, x_ind,
                                       cov_matrix);
        }
        applyCovarianceFunction(x, x_ind, uDdim, *sexpat_cov_func, Ktemp,
                                false /* no reduce */);

        // Accumulate both partial results into the rank-local dense buffer.
        cov_matrix.noalias() += Ktemp;

        if (_st.nprocs() > 1) {
            EigenMatrix root_cov =
                _st.is_root() ? EigenMatrix::Zero(n, n) : EigenMatrix();
            MPI_Reduce(cov_matrix.data(),
                       _st.is_root() ? root_cov.data() : nullptr,
                       static_cast<int>(cov_matrix.size()), MPI_DOUBLE,
                       MPI_SUM, 0, MPI_COMM_WORLD);

            if (_st.is_root()) {
                FieldMatrixd C_lik;
                lik_gaussian->evaluateTrainingCovarianceMatrix(x, C_lik);
                root_cov += C_lik;
                cov_matrix = std::move(root_cov);
            }
        } else {
            FieldMatrixd C_lik;
            lik_gaussian->evaluateTrainingCovarianceMatrix(x, C_lik);
            cov_matrix += C_lik;
        }
    }
#else
    (void)serial_per_rank;
    // Non-MPI path: sequential dense assembly.
    addConstantCovarianceBlock(const_cov_fun.get(), x_ind, x_ind, cov_matrix);

    applyCovarianceFunction(x, x_ind, uDdim, *sexpat_cov_func, Ktemp);
    cov_matrix.noalias() += Ktemp;

    FieldMatrixd C_lik;

#ifndef NDEBUG
    gpr::assertMsg(lik_gaussian != nullptr,
                   "Object of Gausian likelihood is not allocated!");
#endif
    lik_gaussian->evaluateTrainingCovarianceMatrix(x, C_lik);

    cov_matrix += C_lik;
#endif

    // log_man << "Training covariance matrix is " << cov_matrix.size() << "
    // over ( " << cov_matrix.rows() << ", " << cov_matrix.cols() << " )" <<
    // "\n";
    is_training_cov_matrix_evaluated = true;
}

void GaussianProcessRegression::evaluateCovarianceMatrix(
    const EigenMatrix& x1, const EigenMatrix& x2, const Eigen::VectorXd& x1_ind,
    const Eigen::VectorXd& x2_ind, EigenMatrix& C, bool serial_per_rank) const
{
    Index_t n = (Index_t)x1.rows();
    Index_t n1 = (Index_t)x2.rows();
    EigenMatrix Ktemp;
    Eigen::VectorXd uDdim, uDdim2;

    C.resize(n, n1);

    C.setZero();
    extractUniqueIndices(x1_ind, uDdim);
    extractUniqueIndices(x2_ind, uDdim2);

    // applyCrossCovarianceFunction's GPR_OWN_BLOCK gating already
    // becomes a no-op when do_reduce=false (see the inl-side macro);
    // the do_reduce=false branch also skips the trailing MPI_Allreduce.
    // serial_per_rank=true therefore translates to do_reduce=false
    // here, giving every rank the full kernel without any collective.
    const bool do_reduce = !serial_per_rank;
    applyCrossCovarianceFunction(x1, x2, x1_ind, uDdim, x2_ind, uDdim2,
                                 *sexpat_cov_func, Ktemp, do_reduce);
    C.noalias() += Ktemp;

    addConstantCovarianceBlock(const_cov_fun.get(), x1_ind, x2_ind, C);
}

#ifdef GPR_LINALG_SCALAPACK
void GaussianProcessRegression::assembleCrossCovarianceDistributed(
    const EigenMatrix& x1, const EigenMatrix& x2,
    const Eigen::VectorXd& x1_ind, const Eigen::VectorXd& x2_ind,
    std::vector<double>& cov_dist, int* desc)
{
    auto& st = linalg::ScalapackState::instance();
    st.initialize(static_cast<int>(x1_ind.maxCoeff()) + 1);

    const int m = static_cast<int>(x1.rows());
    const int n = static_cast<int>(x2.rows());
    const Index_t tile_size = static_cast<Index_t>(st.block_size());
    gpr::assertMsg(tile_size > 0 && m % tile_size == 0 && n % tile_size == 0,
                   "ScaLAPACK cross-covariance assembly requires aligned blocks");

    st.make_desc(m, n, desc);
    const int local_rows = st.local_rows(m);
    cov_dist.assign(static_cast<size_t>(local_rows) * st.local_cols(n), 0.0);

    const Index_t n_obs1 = static_cast<Index_t>(m) / tile_size;
    const Index_t n_obs2 = static_cast<Index_t>(n) / tile_size;
    const Eigen::VectorXd tile_ind1 = x1_ind.head(tile_size);
    const Eigen::VectorXd tile_ind2 = x2_ind.head(tile_size);
    Eigen::VectorXd tile_uDdim1, tile_uDdim2;
    extractUniqueIndices(tile_ind1, tile_uDdim1);
    extractUniqueIndices(tile_ind2, tile_uDdim2);

    EigenMatrix tile_cov;
    EigenMatrix tile_temp;
    for (Index_t obs_i = 0; obs_i < n_obs1; ++obs_i) {
        const int row_start = static_cast<int>(obs_i * tile_size);
        const EigenMatrix x_tile_i = x1.middleRows(row_start, tile_size);

        for (Index_t obs_j = 0; obs_j < n_obs2; ++obs_j) {
            const int col_start = static_cast<int>(obs_j * tile_size);
            if (!st.owns_global_entry(row_start, col_start)) continue;

            const EigenMatrix x_tile_j = x2.middleRows(col_start, tile_size);
            tile_cov.resize(tile_size, tile_size);
            tile_cov.setZero();

            applyCrossCovarianceFunction(x_tile_i, x_tile_j, tile_ind1,
                                         tile_uDdim1, tile_ind2, tile_uDdim2,
                                         *sexpat_cov_func, tile_temp, false);
            tile_cov.noalias() += tile_temp;
            addConstantCovarianceBlock(const_cov_fun.get(), tile_ind1,
                                       tile_ind2, tile_cov);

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
}
#endif

void GaussianProcessRegression::assignBlockToMatrix(
    const Eigen::VectorXd& ind_Ddim1, const Eigen::VectorXd& ind_Ddim2,
    const Index_t row_val, const Index_t col_val, const FieldMatrixd& field,
    EigenMatrix& matrix, bool transpose_field) const
{
    Index_t Ddim1_rows = (Index_t)ind_Ddim1.rows();
    Index_t Ddim2_rows = (Index_t)ind_Ddim2.rows();
    Index_t num_rep_Ddim1 = Ddim1_rows / (ind_Ddim1(Ddim1_rows - 1) + 1);
    Index_t num_rep_Ddim2 = Ddim2_rows / (ind_Ddim2(Ddim2_rows - 1) + 1);

    Index_t i_start = row_val * num_rep_Ddim1;
    Index_t j_start = col_val * num_rep_Ddim2;
    Index_t block_rows = num_rep_Ddim1;
    Index_t block_cols = num_rep_Ddim2;

    if (!transpose_field) {
        matrix.block(i_start, j_start, block_rows, block_cols) =
            field.block(0, 0, block_rows, block_cols);
    } else {
        matrix.block(i_start, j_start, block_rows, block_cols) =
            field.block(0, 0, block_cols, block_rows).transpose();
    }
}

void GaussianProcessRegression::accumulateBlockContribution(
    const Eigen::VectorXd& ind_Ddim1, const Eigen::VectorXd& ind_Ddim2,
    const Index_t row_val, const Index_t col_val, const FieldMatrixd& field,
    const EigenMatrix& invC, const Eigen::VectorXd& b, double& trace_accum,
    double& quad_accum, bool transpose_field)
{
    Index_t Ddim1_rows = (Index_t)ind_Ddim1.rows();
    Index_t Ddim2_rows = (Index_t)ind_Ddim2.rows();
    Index_t num_rep_Ddim1 = Ddim1_rows / (ind_Ddim1(Ddim1_rows - 1) + 1);
    Index_t num_rep_Ddim2 = Ddim2_rows / (ind_Ddim2(Ddim2_rows - 1) + 1);

    Index_t i_start = row_val * num_rep_Ddim1;
    Index_t j_start = col_val * num_rep_Ddim2;
    Index_t block_rows = num_rep_Ddim1;
    Index_t block_cols = num_rep_Ddim2;

    const auto b_row = b.segment(i_start, block_rows);
    const auto b_col = b.segment(j_start, block_cols);

    const auto inv_block = invC.block(i_start, j_start, block_rows, block_cols);

    if (!transpose_field) {
        const auto field_block = field.block(0, 0, block_rows, block_cols);
        trace_accum += (inv_block.array() * field_block.array()).sum();
        quad_accum += b_row.dot(field_block * b_col);
    } else {
        const EigenMatrix field_block =
            field.block(0, 0, block_cols, block_rows).transpose();
        trace_accum += (inv_block.array() * field_block.array()).sum();
        quad_accum += b_row.dot(field_block * b_col);
    }
}

void GaussianProcessRegression::extractCoordinatesByIndex(
    const EigenMatrix& x, [[maybe_unused]] const Eigen::VectorXd& ind_Ddim,
    const Index_t ind, FieldMatrixd& x_loc) const
{
    const Eigen::Index block_size = x_loc.rows();
    const Eigen::Index n_cols = x.cols();
    const Eigen::Index start = ind * block_size;
    x_loc.block(0, 0, block_size, n_cols) =
        x.block(start, 0, block_size, n_cols);
}

void GaussianProcessRegression::removeColumn(const Index_t column_ind,
                                             EigenMatrix& matrix)
{
    Index_t num_rows = (Index_t)matrix.rows();
    Index_t num_cols = (Index_t)matrix.cols() - 1;

    if (column_ind < num_cols)
        matrix.block(0, column_ind, num_rows, num_cols - column_ind) =
            matrix.block(0, column_ind + 1, num_rows, num_cols - column_ind);

    matrix.conservativeResize(num_rows, num_cols);
}

void GaussianProcessRegression::extractUniqueIndices(
    const Eigen::VectorXd& input_ind, Eigen::VectorXd& output_ind) const
{
    // NOTE: O(n log n) scan; fine for typical sizes (n < 1000)
    std::vector<double> unique_ind_loc;

    unique_ind_loc.insert(unique_ind_loc.begin(), input_ind.data(),
                          input_ind.data() + input_ind.size());

    // Erase all non-positive values
    auto it = std::remove_if(unique_ind_loc.begin(), unique_ind_loc.end(),
                             [](const double value) { return value <= 0; });
    unique_ind_loc.erase(it, unique_ind_loc.end());

    // erase all duplicates and sort
    sort(unique_ind_loc.begin(), unique_ind_loc.end());
    unique_ind_loc.erase(unique(unique_ind_loc.begin(), unique_ind_loc.end()),
                         unique_ind_loc.end());

    Eigen::Map<Eigen::VectorXd> map(unique_ind_loc.data(),
                                    unique_ind_loc.size());
    output_ind = map;
}

void GaussianProcessRegression::evaluateEnergyAndGradient(
    const Eigen::VectorXd& w, const EigenMatrix& x,
    const Eigen::VectorXd& x_ind, const Eigen::VectorXd& y,
    EnergyAndGradient& energy_and_gradient)
{
    setParameters(w);

    energy_and_gradient.energy = evaluateEnergy(x, x_ind, y);

    if (!std::isfinite(energy_and_gradient.energy) ||
        fabs(energy_and_gradient.energy) <= DBL_EPSILON) {
        if (report_level >= 1) {
            if (!std::isfinite(energy_and_gradient.energy)) {
                log_man << "Energy is not finite; skipping gradient "
                           "evaluation.\n";
            } else {
                log_man << "Energy field is empty!\n";
            }
        }
        // When energy is non-finite, fall back to a sized zero gradient.
        // setConstant(NaN) cascades through SCG's evaluate_penalized retry
        // loop and corrupts the next iteration's gamma = (p.dot(r_new - r))
        // / sigma step (per source-branch fix 352edc83).
        energy_and_gradient.gradient.resize(w.size());
        energy_and_gradient.gradient.setZero();
    } else {
        evaluateGradient(x, x_ind, y, energy_and_gradient.gradient);
    }
}

void GaussianProcessRegression::evaluateEnergyAndGradientLocal(
    const Eigen::VectorXd& w, const EigenMatrix& x,
    const Eigen::VectorXd& x_ind, const Eigen::VectorXd& y,
    EnergyAndGradient& energy_and_gradient)
{
    // Local-only NLML + gradient evaluator. Uses Eigen LLT on a stack-
    // local copy of the training kernel; never enters the ScaLAPACK
    // collective Cholesky path. Required by the SVGD particle oracle
    // distributed across MPI ranks (Commit D): each rank holds a
    // different theta_k and a collective Cholesky would either deadlock
    // or feed different matrices into the same global call.
    setParameters(w);

    const Eigen::Index n = x.rows();

    // Build the training kernel matrix on this rank only:
    // serial_per_rank=true skips the round-robin block distribution
    // and the MPI_Reduce that the default assembly fires. Required by
    // the SVGD per-rank oracle (each rank holds a different theta_k;
    // a collective would deadlock on mismatched matrices).
    EigenMatrix C_local;
    evaluateTrainingCovarianceMatrix(x, x_ind, C_local,
                                     /*serial_per_rank=*/true);
    prepareTrainingPermutation(x_ind);
    EigenMatrix C_factor = C_local;
    Eigen::VectorXd y_factor = y;
    if (hasTrainingPermutation()) {
        C_factor = gpr::permuteSymmetricMatrix(C_factor,
                                               training_permutation_);
        y_factor = permuteTrainingVector(y_factor);
    }
    if (jitter_sigma2 > 0.0) C_factor.diagonal().array() += jitter_sigma2;
    Eigen::VectorXd uDdim_local;
    extractUniqueIndices(x_ind, uDdim_local);

    Eigen::VectorXd alpha_local;
    Eigen::VectorXd alpha_factor;
    Eigen::VectorXd b_local;
    EigenMatrix invC;
    EigenMatrix invC_factor;
    double log_det = 0.0;
    bool factorise_ok = true;

    Eigen::LLT<EigenMatrix> llt(C_factor);
    if (llt.info() != Eigen::Success) {
        factorise_ok = false;
    } else {
        const auto& matrix_llt = llt.matrixLLT();
        const auto lower = matrix_llt.template triangularView<Eigen::Lower>();
        b_local = lower.solve(y_factor);
        alpha_factor =
            lower.adjoint().solve(b_local);
        log_det = matrix_llt.diagonal().array().log().sum();
        // invC = L^{-T} L^{-1}; cf. gpr/linalg/EigenBackend.h.
        const EigenMatrix L_inv =
            lower.solve(EigenMatrix::Identity(C_factor.rows(),
                                              C_factor.cols()));
        invC_factor.noalias() = L_inv.transpose() * L_inv;
        if (hasTrainingPermutation()) {
            alpha_local =
                gpr::unpermuteVector(alpha_factor, training_permutation_);
            invC = gpr::unpermuteSymmetricMatrix(invC_factor,
                                                 training_permutation_);
        } else {
            alpha_local = alpha_factor;
            invC = invC_factor;
        }
    }

    if (!factorise_ok) {
        // Non-PD kernel -- fall back to NaN energy + zero gradient,
        // mirroring the distributed evaluator's failure path so SVGD
        // (and other consumers) treat both backends identically.
        energy_and_gradient.energy = std::numeric_limits<double>::quiet_NaN();
        energy_and_gradient.gradient.resize(w.size());
        energy_and_gradient.gradient.setZero();
        return;
    }

    // log marginal likelihood: 0.5 n log(2 pi) + sum(log diag(L))
    //                          + 0.5 ||L^{-1} y||^2 - log p(theta).
    const double e_data =
        0.5 * static_cast<double>(n) * std::log(2.0 * M_PI) + log_det +
        0.5 * b_local.squaredNorm();
    double e_prior = 0.0;
    if (const_cov_fun) e_prior -= const_cov_fun->calculateLogPrior();
    if (sexpat_cov_func) e_prior -= sexpat_cov_func->calculateLogPrior();
    if (lik_gaussian) e_prior -= lik_gaussian->evaluateLogPrior();

    const double energy = e_data + e_prior;
    energy_and_gradient.energy = energy;

    if (!std::isfinite(energy) ||
        std::fabs(energy) <= std::numeric_limits<double>::epsilon()) {
        // Mirror evaluateEnergyAndGradient: SCG's evaluate_penalized
        // retry loop expects a sized zero gradient (not NaN) on
        // degenerate energies.
        energy_and_gradient.gradient.resize(w.size());
        energy_and_gradient.gradient.setZero();
        return;
    }

    // Gradient w.r.t. hyperparameters via calculateGradientWithCovFunc,
    // using local alpha + invC computed above.
    FieldMatrixd gdata;
    FieldMatrixd gprior;
    calculateGradientWithCovFunc(x, x_ind, uDdim_local, alpha_local, invC,
                                 *const_cov_fun, gdata, gprior,
                                 /*serial_per_rank=*/true);
    calculateGradientWithCovFunc(x, x_ind, uDdim_local, alpha_local, invC,
                                 *sexpat_cov_func, gdata, gprior,
                                 /*serial_per_rank=*/true);

    FieldMatrixd gprior_lik;
    if (lik_gaussian) lik_gaussian->evaluateLogPriorGradient(gprior_lik);
    if (gprior_lik.size() != 0) {
        gprior_lik *= -1.;
        gpr::field::appendRows(gprior, gprior_lik);
    }

    appendLikelihoodNoiseGradient(alpha_local, invC, EigenMatrix{},
                                  /*use_solve_based_trace=*/false, gdata,
                                  gprior);

    if (gprior.size() != 0) {
        if (energy_and_gradient.gradient.rows() != gprior.size()) {
            energy_and_gradient.gradient.resize(gprior.size());
        }
        energy_and_gradient.gradient =
            Eigen::Map<const Eigen::VectorXd>(gdata.data(), gdata.size()) +
            Eigen::Map<const Eigen::VectorXd>(gprior.data(), gprior.size());
    } else {
        energy_and_gradient.gradient.resize(w.size());
        energy_and_gradient.gradient.setZero();
    }
}

double GaussianProcessRegression::evaluateEnergy(const EigenMatrix& x,
                                                 const Eigen::VectorXd& x_ind,
                                                 const Eigen::VectorXd& y)
{
    const bool profile_energy_split =
        std::getenv("GPR_PROFILE_ENERGY_SPLIT") != nullptr;
    auto reduce_max_seconds = [&](const double local_seconds) {
#ifdef GPR_LINALG_SCALAPACK
        int mpi_up = 0;
        MPI_Initialized(&mpi_up);
        if (!mpi_up) return local_seconds;

        int nprocs = 1;
        MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
        if (nprocs == 1) return local_seconds;

        const double send_seconds = local_seconds;
        double global_seconds = 0.0;
        MPI_Allreduce(&send_seconds, &global_seconds, 1,
                      MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        return global_seconds;
#else
        return local_seconds;
#endif
    };
    auto elapsed_seconds =
        [&](const std::chrono::steady_clock::time_point& start) {
            return std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - start)
                .count();
        };

    Index_t n = (Index_t)x.rows();
    double zc = 0., edata = 0., eprior = 0.;
    double energy = 0.;

    const auto decompose_start = std::chrono::steady_clock::now();
    is_decomposed_succesfully = decomposeCovarianceMatrix(x, x_ind);
    const double decompose_seconds =
        profile_energy_split ? reduce_max_seconds(elapsed_seconds(decompose_start))
                             : 0.0;

    // Test if the matrix is positive definite
    if (!is_decomposed_succesfully) {
        if (report_level >= 1)
            log_man << "Warning! Matrix L is not positive definite\n";
        energy = std::numeric_limits<double>::quiet_NaN();
        ;
    } else {
        const auto posterior_start = std::chrono::steady_clock::now();
        calculateMeanPrediction(y);

        zc = linalg::log_det_cholesky(L);
        edata = 0.5 * n * log(2 * M_PI) + zc +
                0.5 * b.dot(b);  // Line 7, zc should be negative

        // Evaluate the prior contribution to the error from covariance
        // functions
#ifndef NDEBUG
        gpr::assertMsg(const_cov_fun != nullptr,
                       "Object of Gausian likelihood is not allocated!");
        gpr::assertMsg(sexpat_cov_func != nullptr,
                       "Object of Gausian likelihood is not allocated!");
#endif

        eprior -= const_cov_fun->calculateLogPrior();

        eprior -= sexpat_cov_func->calculateLogPrior();

        // Evaluate the prior contribution to the error from Gaussian likelihood
        eprior -= lik_gaussian->evaluateLogPrior();

        energy = edata + eprior;
        const double posterior_seconds =
            profile_energy_split
                ? reduce_max_seconds(elapsed_seconds(posterior_start))
                : 0.0;
        if (profile_energy_split) {
#ifdef GPR_LINALG_SCALAPACK
            if (linalg::ScalapackState::instance().is_root())
#endif
            {
                log_man << "Energy phase split: decompose="
                        << decompose_seconds << "s posterior="
                        << posterior_seconds << "s\n";
            }
        }
    }

    if (profile_energy_split && !is_decomposed_succesfully) {
#ifdef GPR_LINALG_SCALAPACK
        if (linalg::ScalapackState::instance().is_root())
#endif
        {
            log_man << "Energy phase split: decompose=" << decompose_seconds
                    << "s posterior=skipped\n";
        }
    }
    //    std::cout << "\n in evaluateEnergy(): \n" << y << "\n\n";
    return energy;
}

void GaussianProcessRegression::evaluateGradient(const EigenMatrix& x,
                                                 const Eigen::VectorXd& x_ind,
                                                 const Eigen::VectorXd& y,
                                                 Eigen::VectorXd& gradient)
{
    const bool profile_gradient_split =
        std::getenv("GPR_PROFILE_GRADIENT_SPLIT") != nullptr;
    auto reduce_max_seconds = [&](const double local_seconds) {
#ifdef GPR_LINALG_SCALAPACK
        int mpi_up = 0;
        MPI_Initialized(&mpi_up);
        if (!mpi_up) return local_seconds;

        int nprocs = 1;
        MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
        if (nprocs == 1) return local_seconds;

        const double send_seconds = local_seconds;
        double global_seconds = 0.0;
        MPI_Allreduce(&send_seconds, &global_seconds, 1,
                      MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        return global_seconds;
#else
        return local_seconds;
#endif
    };
    auto elapsed_seconds =
        [&](const std::chrono::steady_clock::time_point& start) {
            return std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - start)
                .count();
        };

    EigenMatrix invC;
    Eigen::VectorXd alpha;
    Eigen::VectorXd uDdim;
    FieldMatrixd gdata;
    FieldMatrixd gprior;

    // Note: the calculateTrainingCovarianceMatrix() method is always called in
    // the evaluateEnergy() method, and we always call for the
    // evaluateGradient() method after evaluateEnergy() being called (see
    // evaluateEnergyAndGradient(). So, there is no point to re-evaluate
    // covariance metrix here. However, we keep it hear guarded by an
    // if-statement for sake of unit tests. Otherwise, the matrix C will not be
    // allocated.
    if (!is_training_cov_matrix_evaluated) {
        prepareTrainingPermutation(x_ind);
        evaluateTrainingCovarianceMatrix(x, x_ind, C);
        if (hasTrainingPermutation())
            C = gpr::permuteSymmetricMatrix(C, training_permutation_);
    }

    if (b.rows() != y.rows()) {
        calculateMeanPrediction(y);
    }

    // Keep the SCG algebra in terms of the Cholesky factor and solves:
    // alpha = C^{-1} y is obtained as alpha = L^{-T} (L^{-1} y).
    const auto alpha_start = std::chrono::steady_clock::now();
    alpha = linalg::back_solve(L, b);
    const double alpha_seconds =
        profile_gradient_split ? reduce_max_seconds(elapsed_seconds(alpha_start))
                               : 0.0;

#ifdef GPR_LINALG_SCALAPACK
    const double inverse_seconds = 0.0;
#else
    invC = linalg::cholesky_inverse(L);
    const double inverse_seconds = 0.0;
#endif

    if (hasTrainingPermutation()) {
#ifndef GPR_LINALG_SCALAPACK
        alpha = gpr::unpermuteVector(alpha, training_permutation_);
        invC = gpr::unpermuteSymmetricMatrix(invC, training_permutation_);
#endif
    }

    // Gradient with respect to covariance function parameters
    extractUniqueIndices(x_ind, uDdim);

    const auto const_start = std::chrono::steady_clock::now();
    calculateGradientWithCovFunc(x, x_ind, uDdim, alpha, invC, *const_cov_fun,
                                 gdata, gprior);
    const double const_seconds =
        profile_gradient_split ? reduce_max_seconds(elapsed_seconds(const_start))
                               : 0.0;

    const auto sexpat_start = std::chrono::steady_clock::now();
    calculateGradientWithCovFunc(x, x_ind, uDdim, alpha, invC,
                                 *sexpat_cov_func, gdata, gprior);
    const double sexpat_seconds =
        profile_gradient_split
            ? reduce_max_seconds(elapsed_seconds(sexpat_start))
            : 0.0;

    // Gradient with respect to Gaussian likelihood function parameters
    // Evaluate the gradient from Gaussian likelihood
    FieldMatrixd gprior_lik;

#ifndef NDEBUG
    gpr::assertMsg(lik_gaussian != nullptr,
                   "Object of Gausian likelihood is not allocated!");
#endif
    lik_gaussian->evaluateLogPriorGradient(gprior_lik);

    if (gprior_lik.size() != 0) {
        gprior_lik *= -1.;
        gpr::field::appendRows(gprior, gprior_lik);
    }

#ifdef GPR_LINALG_SCALAPACK
    constexpr bool use_solve_based_trace = true;
#else
    constexpr bool use_solve_based_trace = false;
#endif
    appendLikelihoodNoiseGradient(alpha, invC, L, use_solve_based_trace, gdata,
                                  gprior);

    if (gprior.size() != 0) {
        if (gradient.rows() != gprior.size()) gradient.resize(gprior.size());
        gradient =
            Eigen::Map<const Eigen::VectorXd>(gdata.data(), gdata.size()) +
            Eigen::Map<const Eigen::VectorXd>(gprior.data(), gprior.size());
    }

    if (profile_gradient_split) {
#ifdef GPR_LINALG_SCALAPACK
        if (linalg::ScalapackState::instance().is_root())
#endif
        {
            log_man << "Gradient phase split: alpha_solve=" << alpha_seconds
                    << "s inverse_cache=" << inverse_seconds
                    << "s const_cf=" << const_seconds
                    << "s sexpat_cf=" << sexpat_seconds << "s\n";
        }
    }
}

bool GaussianProcessRegression::evaluateDirectionalCurvature(
    const Eigen::VectorXd& x_ind, const EigenMatrix& x,
    const Eigen::VectorXd& y, const Eigen::VectorXd& direction,
    double& curvature)
{
    curvature = std::numeric_limits<double>::quiet_NaN();

    if (!is_decomposed_succesfully || direction.size() == 0) return false;
    if (sexpat_cov_func == nullptr) return false;
    // The analytic oracle is valid for single-pair-type systems:
    // the closed-form derivation
    // (Williams-Rasmussen 5.9: -(1/2) tr(ADAD) + (1/2) tr(AE)
    //  + alpha^T DAD alpha - (1/2) alpha^T E alpha) is well-defined for
    // any n_ls >= 0; assembleDirectionalCovarianceDerivatives + the
    // SexpatCF kernels handle n_ls=1 correctly.

    // alpha = back_solve(L, b) = K_perm^{-1} (P y) lives in the same permuted
    // frame as L. The directional derivatives below are assembled in the
    // original (un-permuted) atom order, so we permute them to match L before
    // doing the trace algebra. All traces here are basis-invariant under the
    // symmetric similarity P (·) P^T, so the final scalar curvature is
    // unaffected by which frame we operate in - what matters is that alpha,
    // first, second, and L all agree.
    Eigen::VectorXd uDdim;
    extractUniqueIndices(x_ind, uDdim);

    EigenMatrix first, second;
    assembleDirectionalCovarianceDerivatives(x, x_ind, uDdim, direction, first,
                                             second);

    if (first.size() == 0 || second.size() == 0) return false;

    if (hasTrainingPermutation()) {
        first = gpr::permuteSymmetricMatrix(first, training_permutation_);
        second = gpr::permuteSymmetricMatrix(second, training_permutation_);
    }

#ifdef GPR_LINALG_SCALAPACK
    const bool use_solve_based_trace =
        linalg::ScalapackState::instance().nprocs() > 1;
#else
    const bool use_solve_based_trace = false;
#endif

    const double prior_curvature =
        -sexpat_cov_func->calculateDirectionalLogPriorCurvature(direction);

    if (b.rows() != y.rows()) calculateMeanPrediction(y);

    Eigen::VectorXd alpha = linalg::back_solve(L, b);
    EigenMatrix solve_first =
        linalg::back_solve_mat(L, linalg::forward_solve_mat(L, first));
    const double trace_adad =
        linalg::trace_product(solve_first, solve_first.transpose());
    const Eigen::VectorXd v = first * alpha;
    const Eigen::VectorXd z = linalg::back_solve(L, linalg::forward_solve(L, v));

    double trace_ae = 0.0;
    if (use_solve_based_trace) {
#ifdef GPR_LINALG_SCALAPACK
        trace_ae = linalg::trace_cholesky_solve_scalapack(L, second);
#endif
    } else {
        EigenMatrix invC = linalg::cholesky_inverse(L);
        trace_ae = linalg::trace_product(invC, second);
    }

    const double quad = v.dot(z);
    const double alpha_e_alpha = alpha.dot(second * alpha);

    curvature = 0.5 * (-trace_adad + trace_ae + 2.0 * quad - alpha_e_alpha) +
                prior_curvature;
    return std::isfinite(curvature);
}

bool GaussianProcessRegression::assembleExactHessian(
    const Eigen::VectorXd& x_ind, const EigenMatrix& x,
    const Eigen::VectorXd& y, int n_hyperparameters, Eigen::MatrixXd& H)
{
    // Polarisation identity, symbolically validated in
    // python/tests/test_sympy_laplace.py::test_polarisation_identity_recovers_off_diagonal.
    // Uses p(p+1)/2 directional probes at theta*: p for the diagonal,
    // p(p-1)/2 for the off-diagonal recovered via
    //   H_ij = ( (e_i+e_j)^T H (e_i+e_j) - H_ii - H_jj ) / 2.
    //
    // alpha = K^{-1} y and (in the Eigen backend) invC = K^{-1} are
    // loop-invariants of the polarisation -- they depend on the
    // training-set Cholesky, not on the probe direction. They are
    // computed once at the top of this function and reused for every
    // probe inside the inner loop. There is no across-call state;
    // the entire Hessian is built from scratch each call.
    //
    // The INLA curvature defines the hyperparameter quadrature geometry.
    // Keep this Hessian on the exact distributed Cholesky path even when
    // prediction uses a structured backend.
    const int p = n_hyperparameters;
    H = Eigen::MatrixXd::Constant(p, p,
                                  std::numeric_limits<double>::quiet_NaN());
    if (p <= 0) return false;
    if (sexpat_cov_func == nullptr) return false;
    if (!is_decomposed_succesfully) return false;
    if (b.rows() != y.rows()) calculateMeanPrediction(y);

    int mpi_nprocs = 1;
#ifdef GPR_LINALG_SCALAPACK
    mpi_nprocs = linalg::ScalapackState::instance().nprocs();
    const bool use_solve_based_trace = mpi_nprocs > 1;
#else
    constexpr bool use_solve_based_trace = false;
#endif

    Eigen::VectorXd alpha = linalg::back_solve(L, b);
    EigenMatrix invC;
    if (!use_solve_based_trace) invC = linalg::cholesky_inverse(L);
    Eigen::VectorXd uDdim;
    extractUniqueIndices(x_ind, uDdim);

    auto probe = [&](const Eigen::VectorXd& direction) -> double {
        EigenMatrix first, second;
        assembleDirectionalCovarianceDerivatives(x, x_ind, uDdim, direction,
                                                 first, second,
                                                 /*serial_per_rank=*/false);
        if (first.size() == 0 || second.size() == 0) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        if (hasTrainingPermutation()) {
            first = gpr::permuteSymmetricMatrix(first, training_permutation_);
            second = gpr::permuteSymmetricMatrix(second, training_permutation_);
        }

        const double prior_curvature =
            -sexpat_cov_func->calculateDirectionalLogPriorCurvature(direction);

        const EigenMatrix solve_first =
            linalg::back_solve_mat(L, linalg::forward_solve_mat(L, first));
        const double trace_adad =
            linalg::trace_product(solve_first, solve_first.transpose());
        const Eigen::VectorXd v = first * alpha;
        const Eigen::VectorXd z =
            linalg::back_solve(L, linalg::forward_solve(L, v));

        double trace_ae = 0.0;
        if (use_solve_based_trace) {
#ifdef GPR_LINALG_SCALAPACK
            trace_ae = linalg::trace_cholesky_solve_scalapack(L, second);
#endif
        } else {
            trace_ae = linalg::trace_product(invC, second);
        }

        const double quad = v.dot(z);
        const double alpha_e_alpha = alpha.dot(second * alpha);

        const double curvature =
            0.5 * (-trace_adad + trace_ae + 2.0 * quad - alpha_e_alpha) +
            prior_curvature;
        return std::isfinite(curvature)
                   ? curvature
                   : std::numeric_limits<double>::quiet_NaN();
    };

    // Layout of the flat probe vector (length n_probes = p(p+1)/2):
    //   [0 .. p)               -> H(i, i) diagonal probes (one per i)
    //   [p .. p + p(p-1)/2)    -> H(i, j) off-diagonal sum probes
    //                             ordered (0,1), (0,2), .., (0,p-1),
    //                                     (1,2), .., (p-2, p-1).
    const int n_diag = p;
    const int n_off = p * (p - 1) / 2;
    const int n_probes = n_diag + n_off;

    auto direction_for_probe = [p, n_diag](int probe_idx) {
        Eigen::VectorXd direction = Eigen::VectorXd::Zero(p);
        if (probe_idx < n_diag) {
            direction(probe_idx) = 1.0;
            return direction;
        }

        int off_idx = probe_idx - n_diag;
        for (int i = 0; i < p; ++i) {
            const int row_count = p - i - 1;
            if (off_idx < row_count) {
                const int j = i + 1 + off_idx;
                direction(i) = 1.0;
                direction(j) = 1.0;
                return direction;
            }
            off_idx -= row_count;
        }

        return direction;
    };

    const std::function<double(int)> probe_by_index = [&](int probe_idx) {
        return probe(direction_for_probe(probe_idx));
    };

    linalg::MpiContext probe_ctx = linalg::MpiContext::local();
    linalg::KernelInverse::Kind probe_kind =
        linalg::KernelInverse::Kind::RankLocal;
#ifdef GPR_LINALG_SCALAPACK
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) {
        probe_ctx = linalg::MpiContext::world();
        if (use_solve_based_trace) {
            probe_kind = linalg::KernelInverse::Kind::Distributed;
        }
    }
#endif

    const linalg::ProbeExecutor probe_exec;
    const Eigen::VectorXd probe_values =
        probe_exec.run(n_probes, probe_by_index, probe_kind, probe_ctx);
    if (probe_values.size() != n_probes || !probe_values.allFinite()) {
        return false;
    }

    // Assemble the symmetric H from the flat probe vector.
    for (int i = 0; i < p; ++i) {
        H(i, i) = probe_values(i);
    }
    int off_idx = 0;
    for (int i = 0; i < p; ++i) {
        for (int j = i + 1; j < p; ++j, ++off_idx) {
            const double h_sum = probe_values(n_diag + off_idx);
            const double h_ij = 0.5 * (h_sum - H(i, i) - H(j, j));
            H(i, j) = h_ij;
            H(j, i) = h_ij;
        }
    }

    return true;
}

bool GaussianProcessRegression::assembleExactHessianLocalDense(
    const Eigen::VectorXd& x_ind, const EigenMatrix& x,
    const Eigen::VectorXd& y, int n_hyperparameters, Eigen::MatrixXd& H)
{
    const int p = n_hyperparameters;
    H = Eigen::MatrixXd::Constant(p, p,
                                  std::numeric_limits<double>::quiet_NaN());
    if (p <= 0 || sexpat_cov_func == nullptr || y.rows() != x.rows()) {
        return false;
    }

    EigenMatrix C_local;
    evaluateTrainingCovarianceMatrix(x, x_ind, C_local,
                                     /*serial_per_rank=*/true);
    if (jitter_sigma2 > 0.0) C_local.diagonal().array() += jitter_sigma2;

    Eigen::LLT<EigenMatrix> llt(C_local);
    if (llt.info() != Eigen::Success) return false;

    const Eigen::VectorXd alpha = llt.solve(y);
    const EigenMatrix invC =
        llt.solve(EigenMatrix::Identity(C_local.rows(), C_local.cols()));

    Eigen::VectorXd uDdim;
    extractUniqueIndices(x_ind, uDdim);

    auto probe = [&](const Eigen::VectorXd& direction) -> double {
        EigenMatrix first, second;
        assembleDirectionalCovarianceDerivatives(x, x_ind, uDdim, direction,
                                                 first, second,
                                                 /*serial_per_rank=*/true);
        if (first.size() == 0 || second.size() == 0) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        const double prior_curvature =
            -sexpat_cov_func->calculateDirectionalLogPriorCurvature(direction);
        const EigenMatrix solve_first = llt.solve(first);
        const double trace_adad =
            localTraceProduct(solve_first, solve_first.transpose());
        const double trace_ae = localTraceProduct(invC, second);
        const Eigen::VectorXd v = first * alpha;
        const Eigen::VectorXd z = llt.solve(v);
        const double quad = v.dot(z);
        const double alpha_e_alpha = alpha.dot(second * alpha);
        const double curvature =
            0.5 * (-trace_adad + trace_ae + 2.0 * quad - alpha_e_alpha) +
            prior_curvature;
        return std::isfinite(curvature)
                   ? curvature
                   : std::numeric_limits<double>::quiet_NaN();
    };

    const int n_diag = p;
    const int n_off = p * (p - 1) / 2;
    const int n_probes = n_diag + n_off;

    auto direction_for_probe = [p, n_diag](int probe_idx) {
        Eigen::VectorXd direction = Eigen::VectorXd::Zero(p);
        if (probe_idx < n_diag) {
            direction(probe_idx) = 1.0;
            return direction;
        }

        int off_idx = probe_idx - n_diag;
        for (int i = 0; i < p; ++i) {
            const int row_count = p - i - 1;
            if (off_idx < row_count) {
                const int j = i + 1 + off_idx;
                direction(i) = 1.0;
                direction(j) = 1.0;
                return direction;
            }
            off_idx -= row_count;
        }
        return direction;
    };

    const std::function<double(int)> probe_by_index = [&](int probe_idx) {
        return probe(direction_for_probe(probe_idx));
    };

    linalg::MpiContext probe_ctx = linalg::MpiContext::local();
#ifdef GPR_LINALG_SCALAPACK
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) probe_ctx = linalg::MpiContext::world();
#endif

    const linalg::ProbeExecutor probe_exec;
    const Eigen::VectorXd probe_values =
        probe_exec.run(n_probes, probe_by_index,
                       linalg::KernelInverse::Kind::RankLocal, probe_ctx);
    if (probe_values.size() != n_probes || !probe_values.allFinite()) {
        return false;
    }

    for (int i = 0; i < p; ++i) H(i, i) = probe_values(i);
    int off_idx = 0;
    for (int i = 0; i < p; ++i) {
        for (int j = i + 1; j < p; ++j, ++off_idx) {
            const double h_sum = probe_values(n_diag + off_idx);
            const double h_ij = 0.5 * (h_sum - H(i, i) - H(j, j));
            H(i, j) = h_ij;
            H(j, i) = h_ij;
        }
    }

    return true;
}

bool GaussianProcessRegression::fitSVGDFromScratch(
    const LaplaceINLA& laplace, laplace::SteinVariational& out)
{
    // Initialise particles from the CCD pattern in z-space then map
    // through L_scale. theta_star + L_scale come from the caller-owned
    // LaplaceINLA fit (the dimer fits Laplace fresh once per call and
    // hands the resulting object here).
    const auto& theta_star = laplace.theta0();
    const auto& L_scale = laplace.lScale();
    if (theta_star.size() == 0 || L_scale.rows() == 0) return false;
    try {
        out.initFromCCD(theta_star, L_scale);
    } catch (const std::exception&) {
        return false;
    }

    // Capture training data + targets for the SVGD gradient oracle. The
    // oracle returns the log-posterior gradient (= -NLML gradient).
    // y_capture is moved into the closure so the lambda owns its
    // training-target snapshot for the duration of the fit -- the
    // closure outlives the local y_capture variable.
    //
    // Routing through evaluateEnergyAndGradientLocal (Eigen LLT, no
    // collectives) is mandatory: SteinVariational::fit distributes
    // particles round-robin across MPI ranks, so each grad_oracle call
    // happens on a different theta_k per rank. The distributed
    // evaluateEnergyAndGradient would call ScaLAPACK's pdpotrf as a
    // collective and either deadlock or feed mismatched matrices into
    // the same global call.
    Eigen::VectorXd y_capture = energy_and_gradient;
    const auto grad_oracle =
        [this, y_capture = std::move(y_capture)](
            const Eigen::VectorXd& theta) -> Eigen::VectorXd {
        double e_buf = 0.0;
        Eigen::VectorXd g_buf;
        EnergyAndGradient eg(e_buf, g_buf);
        evaluateEnergyAndGradientLocal(theta, R_matrix, R_indices,
                                       y_capture, eg);
        if (!std::isfinite(eg.energy) ||
            eg.gradient.size() != theta.size() ||
            !eg.gradient.allFinite()) {
            return Eigen::VectorXd::Zero(theta.size());
        }
        // log-posterior gradient = -NLML gradient.
        return Eigen::VectorXd(-eg.gradient);
    };

    // Snapshot + restore kernel state across the SVGD fit -- the
    // gradient oracle mutates (magn, ls, sigma2) at each particle.
    laplace::ScopedKernelState guard(*sexpat_cov_func, sigma2,
                                     lik_gaussian.get());

    // RAII flip: gpr::sexpat_local_oracle_active = true for the
    // duration of the SVGD fit. The flag gates the OpenMP pragma in
    // SexpatCF::calculateGradOfCovMatrixWithDerivatives* so the per-
    // pair derivative kernel parallelises only on this rank-local
    // gradient compute, never inside the SCG/MAP distributed Cholesky
    // path. Active only when use_openmp_local_oracle was enabled at
    // build time; otherwise the pragma compiles out and the flag is
    // an inert thread-local bool.
    SexpatLocalOracleScope omp_scope;

    const int t_done = out.fit(grad_oracle, svgd_config_);
    (void)t_done;
    return out.fitted();
}

void GaussianProcessRegression::calculatePotentialSVGD(Observation& image1)
{
    // Predict using SVGD particles as a uniformly weighted mixture.
    LaplaceINLA local_laplace;
    if (!fitLaplaceFromScratch(local_laplace)) {
        Observation mean_out = image1;
        if (usesRankOwnedMixturePosterior() &&
            calculateRankOwnedMapPosteriorMoments(image1, mean_out,
                                                  nullptr)) {
            image1.E = mean_out.E;
            image1.G = mean_out.G;
            ++num_of_potential_calls;
            return;
        }
        calculatePotential(image1);
        return;
    }
    laplace::SteinVariational local_svgd;
    if (!fitSVGDFromScratch(local_laplace, local_svgd)) {
        Observation mean_out = image1;
        if (usesRankOwnedMixturePosterior() &&
            calculateRankOwnedMapPosteriorMoments(image1, mean_out,
                                                  nullptr)) {
            image1.E = mean_out.E;
            image1.G = mean_out.G;
            ++num_of_potential_calls;
            return;
        }
        calculatePotential(image1);
        return;
    }
    const auto& particles = local_svgd.particles();
    if (particles.empty() || R_matrix.size() == 0 ||
        energy_and_gradient.size() == 0) {
        Observation mean_out = image1;
        if (usesRankOwnedMixturePosterior() &&
            calculateRankOwnedMapPosteriorMoments(image1, mean_out,
                                                  nullptr)) {
            image1.E = mean_out.E;
            image1.G = mean_out.G;
            ++num_of_potential_calls;
            return;
        }
        calculatePotential(image1);
        return;
    }
    const LaplacePosteriorSignature signature =
        currentLaplacePosteriorSignature();
    LaplacePosteriorState state;
    if (!buildUniformParticlePosteriorState(particles, signature, state)) {
        Observation mean_out = image1;
        if (usesRankOwnedMixturePosterior() &&
            calculateRankOwnedMapPosteriorMoments(image1, mean_out,
                                                  nullptr)) {
            image1.E = mean_out.E;
            image1.G = mean_out.G;
            ++num_of_potential_calls;
            return;
        }
        calculatePotential(image1);
        return;
    }
    Observation mean_out = image1;
    if (!calculateLaplacePosteriorMoments(state, image1, mean_out, nullptr)) {
        if (usesRankOwnedMixturePosterior() &&
            calculateRankOwnedMapPosteriorMoments(image1, mean_out,
                                                  nullptr)) {
            image1.E = mean_out.E;
            image1.G = mean_out.G;
            ++num_of_potential_calls;
            return;
        }
        calculatePotential(image1);
        return;
    }
    image1.E = mean_out.E;
    image1.G = mean_out.G;
    ++num_of_potential_calls;
}

void GaussianProcessRegression::calculateVarianceSVGD(Observation& image1)
{
    // Variance via the law of total variance over SVGD particles.
    LaplaceINLA local_laplace;
    if (!fitLaplaceFromScratch(local_laplace)) {
        Observation mean_out = image1;
        Observation variance_out = image1;
        if (usesRankOwnedMixturePosterior() &&
            calculateRankOwnedMapPosteriorMoments(image1, mean_out,
                                                  &variance_out)) {
            image1.E = variance_out.E;
            image1.G = variance_out.G;
            return;
        }
        calculateVariance(image1);
        return;
    }
    laplace::SteinVariational local_svgd;
    if (!fitSVGDFromScratch(local_laplace, local_svgd)) {
        Observation mean_out = image1;
        Observation variance_out = image1;
        if (usesRankOwnedMixturePosterior() &&
            calculateRankOwnedMapPosteriorMoments(image1, mean_out,
                                                  &variance_out)) {
            image1.E = variance_out.E;
            image1.G = variance_out.G;
            return;
        }
        calculateVariance(image1);
        return;
    }
    const auto& particles = local_svgd.particles();
    if (particles.empty() || R_matrix.size() == 0 ||
        energy_and_gradient.size() == 0) {
        Observation mean_out = image1;
        Observation variance_out = image1;
        if (usesRankOwnedMixturePosterior() &&
            calculateRankOwnedMapPosteriorMoments(image1, mean_out,
                                                  &variance_out)) {
            image1.E = variance_out.E;
            image1.G = variance_out.G;
            return;
        }
        calculateVariance(image1);
        return;
    }
    const LaplacePosteriorSignature signature =
        currentLaplacePosteriorSignature();
    LaplacePosteriorState state;
    if (!buildUniformParticlePosteriorState(particles, signature, state)) {
        Observation mean_out = image1;
        Observation variance_out = image1;
        if (usesRankOwnedMixturePosterior() &&
            calculateRankOwnedMapPosteriorMoments(image1, mean_out,
                                                  &variance_out)) {
            image1.E = variance_out.E;
            image1.G = variance_out.G;
            return;
        }
        calculateVariance(image1);
        return;
    }
    Observation mean_out = image1;
    Observation variance_out = image1;
    if (!calculateLaplacePosteriorMoments(state, image1, mean_out,
                                          &variance_out)) {
        if (usesRankOwnedMixturePosterior() &&
            calculateRankOwnedMapPosteriorMoments(image1, mean_out,
                                                  &variance_out)) {
            image1.E = variance_out.E;
            image1.G = variance_out.G;
            return;
        }
        calculateVariance(image1);
        return;
    }
    image1.E = variance_out.E;
    image1.G = variance_out.G;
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

namespace {

// Pack an (N_im * (D + 1)) flattened prediction vector into the
// (E row vector, G matrix) layout that Observation expects, matching
// the ColMajor reshape used elsewhere for MAP / Laplace outputs.
void writeBMAOutput(const Eigen::VectorXd& flat, Index_t N_im, Index_t D,
                    Observation& image1)
{
    image1.E.resize(1, N_im);
    image1.E = Eigen::Map<const Eigen::RowVectorXd>(flat.data(), N_im);
    image1.G.resize(N_im, D);
    image1.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                              Eigen::Dynamic, Eigen::ColMajor>>(
        flat.data() + N_im, N_im, D);
}

}  // namespace

bool GaussianProcessRegression::runBMAGrid(Observation& image1,
                                           BMAPrediction& pred_out)
{
    // Bayesian Model Averaging gold-standard reference path. Marginalises
    // the predictive distribution over a 2D log10 grid
    // (lengthscale x noise_var) weighted by p(theta_k | D) ~
    // exp(-NLML(theta_k)). The mean and variance fields of the returned
    // BMAPrediction are paired (E[mu | y], E[var | y] + Var[mu | y]).
    //
    // Per-call cost is n_grid noiseless Cholesky decompositions over
    // R_matrix (intentional: BMA is the validation reference for the
    // LAPLACE mixture, not the production predict path).
    //
    // Returns false if the grid cannot be evaluated (no training data,
    // missing kernel, empty y, mismatched output shape); the caller is
    // expected to fall back to MAP in that case.
    if (R_matrix.size() == 0 || sexpat_cov_func == nullptr) return false;

    const Index_t N_im = static_cast<Index_t>(image1.R.rows());
    const Index_t D = static_cast<Index_t>(image1.R.cols());
    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);

    // Snapshot kernel state; the builder lambda mutates (lengthScale,
    // sigma2) per grid point and the dtor restores at scope exit so
    // MAP-path callers see the original kernel.
    laplace::ScopedKernelState guard(*sexpat_cov_func, sigma2,
                                     lik_gaussian.get());

    // Centre the BMA grid on the current MAP theta_*. Log10 spans:
    //   lengthScale in [log10(ls*) - 1, log10(ls*) + 1]   (5 points)
    //   noise       in [log10(sn^2*) - 2, log10(sn^2*) + 0] (5 points)
    // n_grid = 25 grid points = 25 Cholesky decompositions per BMA
    // call. The grid is evaluated fresh on every invocation.
    const auto& ls_ref = sexpat_cov_func->getLengthScaleRef();
    const double ls_star = (ls_ref.size() > 0 && ls_ref(0, 0) > 0.0)
                               ? ls_ref(0, 0)
                               : 1.0;
    const double sn2_star = (sigma2 > 0.0) ? sigma2 : 1e-6;
    const double log_ls_centre = std::log10(ls_star);
    const double log_sn_centre = std::log10(sn2_star);
    BayesianModelAveraging bma;
    bma.setGrid(log_ls_centre - 1.0, log_ls_centre + 1.0, 5,
                log_sn_centre - 2.0, log_sn_centre + 0.0, 5);

    // KernelBuilder: for each (ls, noise_var) pair, set the kernel
    // hyperparameters then assemble the noiseless training kernel,
    // the cross-covariance to the query points, and the test diagonal.
    // BMA::predict adds the noise diagonal itself.
    auto builder = [this, &R_mod, &R_mod_ind](
        double ls, double noise_var)
        -> std::tuple<EigenMatrix, EigenMatrix, Eigen::VectorXd> {
        sexpat_cov_func->setLengthScale(ls);
        sigma2 = noise_var;

        EigenMatrix K_train;
        evaluateTrainingCovarianceMatrix(R_matrix, R_indices, K_train);

        EigenMatrix K_train_query;
        evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind,
                                 K_train_query);
        // BMA expects (n_query x n_train); evaluateCovarianceMatrix
        // returns (n_train x n_query). Transpose into the expected
        // shape.
        EigenMatrix K_cross = K_train_query.transpose();

        EigenMatrix K_query_query;
        evaluateTrainingCovarianceMatrix(R_mod, R_mod_ind, K_query_query);
        Eigen::VectorXd k_diag = K_query_query.diagonal();

        return {K_train, K_cross, k_diag};
    };

    Eigen::VectorXd y = energy_and_gradient;
    if (y.size() == 0) return false;

    bma.fit(y, builder);
    pred_out = bma.predict(y, builder);

    const Eigen::Index expected = static_cast<Eigen::Index>(N_im) * (D + 1);
    if (pred_out.mean.size() != expected ||
        pred_out.variance.size() != expected) {
        return false;
    }
    return true;
}

void GaussianProcessRegression::calculatePotentialBMA(Observation& image1)
{
    BMAPrediction pred;
    if (!runBMAGrid(image1, pred)) {
        calculatePotential(image1);
        return;
    }
    const Index_t N_im = static_cast<Index_t>(image1.R.rows());
    const Index_t D = static_cast<Index_t>(image1.R.cols());
    writeBMAOutput(pred.mean, N_im, D, image1);
}

void GaussianProcessRegression::calculateVarianceBMA(Observation& image1)
{
    BMAPrediction pred;
    if (!runBMAGrid(image1, pred)) {
        calculateVariance(image1);
        return;
    }
    const Index_t N_im = static_cast<Index_t>(image1.R.rows());
    const Index_t D = static_cast<Index_t>(image1.R.cols());
    // BMA-averaged variance includes both the within-model predictive
    // variance and the between-model spread of the predictive means
    // (law of total variance). Clip non-negative since round-off can
    // produce small negatives near zero-uncertainty query points.
    Eigen::VectorXd v = pred.variance.cwiseMax(0.0);
    writeBMAOutput(v, N_im, D, image1);
}

bool GaussianProcessRegression::ensureSliceLaplacePosterior()
{
    // Route to the PSIS-Laplace path when use_psis_laplace_ is set.
    // Same cache, same downstream predict, different sampler. The
    // PSIS path produces the same SliceLaplaceState shape (theta /
    // alpha / L per sample) plus the per-sample importance weights
    // and the Pareto k_hat diagnostic. Vault note
    // PSIS_Laplace_Design_2026_05.org.
    if (use_psis_laplace_) return ensurePsisLaplacePosterior();

    // Reuse the LAPLACE-CCD arm's stamp/signature so the slice cache and
    // the CCD cache invalidate at the same boundaries (training-data
    // change, theta_* shift, kernel-state mutation, MPI rank change).
    // Mirrors ensureLaplacePosterior structurally.
    const LaplacePosteriorStamp stamp = currentLaplacePosteriorStamp();
    if (!stamp.validForPosterior()) {
        slice_laplace_state_.reset();
        return false;
    }
    if (slice_laplace_state_ && slice_laplace_state_->valid &&
        slice_laplace_state_->stamp.matches(stamp)) {
        return true;
    }

    if (R_matrix.size() == 0 || sexpat_cov_func == nullptr) {
        slice_laplace_state_.reset();
        return false;
    }
    const Eigen::VectorXd theta_init = packInlaHyperparameters();
    if (theta_init.size() == 0 || !theta_init.allFinite()) {
        slice_laplace_state_.reset();
        return false;
    }
    Eigen::VectorXd y_train = energy_and_gradient;
    if (y_train.size() == 0) {
        slice_laplace_state_.reset();
        return false;
    }

    // Snapshot kernel state; both log-target and alpha_fn mutate
    // (magn, ls, sigma2) per slice step. Restored at scope exit so
    // MAP-path callers see the original kernel.
    laplace::ScopedKernelState fit_guard(*sexpat_cov_func, sigma2,
                                         lik_gaussian.get());
    const bool saved_theta_includes_noise =
        theta_includes_likelihood_noise_;

    // log-target: -NLML(theta). evaluateEnergyLocalOnly does an Eigen
    // LLT internally (no MPI collectives). Slice burst must be local-
    // per-rank like the SVGD per-particle oracle in
    // fitSVGDFromScratch -- the slice chain on rank k diverges from
    // rank k+1, so a collective inside the target would deadlock.
    auto log_target = [this, &y_train](const Eigen::VectorXd& theta) {
        const double e = evaluateEnergyLocalOnly(theta, R_matrix,
                                                 R_indices, y_train);
        if (!std::isfinite(e)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return -e;  // log p(theta | y) = -NLML
    };

    // alpha_fn: K(theta_k)^-1 y at the accepted theta_k. Slice
    // sampler's accept path always calls this immediately after a
    // log_target(theta) evaluation that succeeded with the SAME
    // theta. evaluateEnergyLocalOnly stashes the L factor into
    // local_llt_cached_* (Commit Q); reuse it here when theta matches
    // (the common case) -- 2 Cholesky factorisations per accepted
    // sample collapse to 1, additive on top of Commit P's chain
    // distribution.
    //
    // Side channel L_per_sample (Commit S, GPOptim-z1r2): per accepted
    // sample we also push the lower-triangular Cholesky factor used
    // for the alpha solve into a parallel vector. Consumed downstream
    // for the law-of-total-variance estimator in
    // calculateVarianceLaplaceSlice (within-sample variance term needs
    // K^{-1} k_cross per query, computed via two triangular solves
    // against the cached L_k).
    std::vector<EigenMatrix> L_per_sample;
    auto alpha_fn = [this, &y_train, &L_per_sample](
                        const Eigen::VectorXd& theta) {
        if (local_llt_cache_valid_ &&
            local_llt_cached_theta_.size() == theta.size() &&
            local_llt_cached_L_.rows() == y_train.size() &&
            local_llt_cached_theta_.isApprox(theta)) {
            // Same theta as the most recent successful local LLT;
            // reuse the cached L factor for K^{-1} y.
            const Eigen::VectorXd b =
                local_llt_cached_L_
                    .template triangularView<Eigen::Lower>()
                    .solve(y_train);
            const Eigen::VectorXd alpha =
                local_llt_cached_L_.transpose()
                    .template triangularView<Eigen::Upper>()
                    .solve(b);
            L_per_sample.push_back(local_llt_cached_L_);
            return alpha;
        }
        // Cache miss: fall back to a full local Cholesky.
        setParameters(theta);
        EigenMatrix C_local;
        evaluateTrainingCovarianceMatrix(R_matrix, R_indices, C_local,
                                         /*serial_per_rank=*/true);
        if (jitter_sigma2 > 0.0) {
            C_local.diagonal().array() += jitter_sigma2;
        }
        Eigen::LLT<EigenMatrix> llt(C_local);
        if (llt.info() != Eigen::Success) {
            return Eigen::VectorXd();  // signals failure to the sampler
        }
        EigenMatrix L =
            llt.matrixLLT().template triangularView<Eigen::Lower>();
        L_per_sample.push_back(L);
        return Eigen::VectorXd(llt.solve(y_train));
    };

    // Distribute M slice chains round-robin across MPI ranks (mirror of
    // Commit D's per-particle SVGD distribution). Each rank runs an
    // independent slice chain (different seed = different sample
    // trajectory; chains are independent by construction) producing
    // ~M / mpi_size samples; an Allgatherv at the end collects them
    // into the global cache. Per-rank wall on the slice burst drops
    // from M * burst to (M / mpi_size) * burst -- ideal mpi_size-x
    // speedup since chains have no cross-dependencies.
    int mpi_rank = 0;
    int mpi_size = 1;
#ifdef GPR_LINALG_SCALAPACK
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) {
        MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
        MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
    }
#endif

    const int M_total = std::max(1, slice_laplace_opts_.n_samples);
    const int M_per_rank =
        (M_total + mpi_size - 1) / mpi_size;  // ceil(M / mpi_size)

    laplace::SliceSamplerOptions per_rank_opts = slice_laplace_opts_;
    per_rank_opts.n_samples = M_per_rank;
    // Distinct seed per rank so chains diverge into different parts of
    // the posterior. Same logic as Commit D's seed offset by rank.
    per_rank_opts.seed = slice_laplace_opts_.seed +
                         static_cast<std::uint64_t>(mpi_rank) * 1009ULL;

    laplace::SliceSampler sampler(per_rank_opts);
    laplace::SliceSamplerState sampler_state;
    const bool ok_local = sampler.sample(theta_init, log_target, alpha_fn,
                                         sampler_state);
    fit_guard.restore();
    theta_includes_likelihood_noise_ = saved_theta_includes_noise;

    bool any_failed = !ok_local || sampler_state.theta_samples.empty() ||
                      sampler_state.alpha_cache.size() !=
                          sampler_state.theta_samples.size();

#ifdef GPR_LINALG_SCALAPACK
    if (mpi_up && mpi_size > 1) {
        // OR-reduce per-rank failure flag so any rank's failure aborts
        // the whole Allgather (avoids gathering uninitialised buffers).
        int local_fail = any_failed ? 1 : 0;
        int global_fail = 0;
        MPI_Allreduce(&local_fail, &global_fail, 1, MPI_INT, MPI_MAX,
                      MPI_COMM_WORLD);
        any_failed = (global_fail != 0);
    }
#endif

    if (any_failed) {
        slice_laplace_state_.reset();
        return false;
    }

#ifdef GPR_LINALG_SCALAPACK
    if (mpi_up && mpi_size > 1) {
        const Eigen::Index p = theta_init.size();
        const Eigen::Index n = y_train.size();
        // Stack all M_per_rank theta and alpha samples into contiguous
        // buffers, then Allgatherv into the global stack. Use Allgather
        // (fixed M_per_rank per rank) -- the M_total = M_per_rank *
        // mpi_size convention pads up to the next multiple of mpi_size
        // so all ranks contribute the same count. The trailing
        // overshoot (if M_total > slice_laplace_opts_.n_samples) is
        // accepted; it just gives a slightly larger cache than asked.
        std::vector<double> theta_send(static_cast<size_t>(M_per_rank) *
                                       static_cast<size_t>(p));
        std::vector<double> alpha_send(static_cast<size_t>(M_per_rank) *
                                       static_cast<size_t>(n));
        for (int k = 0; k < M_per_rank; ++k) {
            const auto& theta_k = sampler_state.theta_samples[k];
            const auto& alpha_k = sampler_state.alpha_cache[k];
            std::copy(theta_k.data(), theta_k.data() + p,
                      theta_send.data() + static_cast<size_t>(k) * p);
            std::copy(alpha_k.data(), alpha_k.data() + n,
                      alpha_send.data() + static_cast<size_t>(k) * n);
        }

        std::vector<double> theta_recv(static_cast<size_t>(M_per_rank) *
                                       static_cast<size_t>(mpi_size) *
                                       static_cast<size_t>(p));
        std::vector<double> alpha_recv(static_cast<size_t>(M_per_rank) *
                                       static_cast<size_t>(mpi_size) *
                                       static_cast<size_t>(n));
        MPI_Allgather(theta_send.data(),
                      static_cast<int>(M_per_rank * p), MPI_DOUBLE,
                      theta_recv.data(),
                      static_cast<int>(M_per_rank * p), MPI_DOUBLE,
                      MPI_COMM_WORLD);
        MPI_Allgather(alpha_send.data(),
                      static_cast<int>(M_per_rank * n), MPI_DOUBLE,
                      alpha_recv.data(),
                      static_cast<int>(M_per_rank * n), MPI_DOUBLE,
                      MPI_COMM_WORLD);

        const int M_global = M_per_rank * mpi_size;
        sampler_state.theta_samples.clear();
        sampler_state.alpha_cache.clear();
        sampler_state.theta_samples.reserve(M_global);
        sampler_state.alpha_cache.reserve(M_global);
        for (int k = 0; k < M_global; ++k) {
            Eigen::VectorXd theta_k(p);
            Eigen::VectorXd alpha_k(n);
            std::copy(theta_recv.data() + static_cast<size_t>(k) * p,
                      theta_recv.data() + static_cast<size_t>(k + 1) * p,
                      theta_k.data());
            std::copy(alpha_recv.data() + static_cast<size_t>(k) * n,
                      alpha_recv.data() + static_cast<size_t>(k + 1) * n,
                      alpha_k.data());
            sampler_state.theta_samples.push_back(std::move(theta_k));
            sampler_state.alpha_cache.push_back(std::move(alpha_k));
        }
    }
#endif

    // L_samples (Commit S, GPOptim-z1r2): kept LOCAL only (per rank),
    // not Allgathered (each L is n x n doubles -- gathering across
    // ranks would cost mpi_size * M_per_rank * n^2 bytes Bcast, which
    // dominates the slice burst itself at PET-MAD scale). Each rank
    // owns L's for its OWN slice samples (theta_samples indices
    // [mpi_rank * M_per_rank, (mpi_rank+1) * M_per_rank)) and computes
    // its piece of the within-sample variance during predict, then
    // Reduce-averages across ranks. theta/alpha are globally
    // available everywhere; L's are partitioned.
    auto state = std::make_unique<SliceLaplaceState>();
    state->stamp = stamp;
    state->theta_samples = std::move(sampler_state.theta_samples);
    state->alpha_samples = std::move(sampler_state.alpha_cache);
    state->L_samples = std::move(L_per_sample);
    state->n_target_evals = sampler_state.n_target_evals;
    state->n_accepted = sampler_state.n_accepted;
    state->n_stuck = sampler_state.n_stuck;
    state->n_steps = sampler_state.n_steps;
    state->valid = true;
    slice_laplace_state_ = std::move(state);
    return true;
}

bool GaussianProcessRegression::ensurePsisLaplacePosterior()
{
    // PSIS-Laplace path: replaces the slice burst with K importance
    // samples drawn from the standard Laplace proposal q(theta) =
    // N(theta_MAP, H^{-1}). PSIS smooths the upper tail of the
    // weights and reports k_hat as the reliability diagnostic. SymPy
    // proof of the weighted LOTV identity used downstream:
    // python/tests/test_sympy_psis_laplace.py (P1-P6).
    //
    // Same cache-validity machinery as the slice path so the same
    // invalidation triggers (training-data, theta_*, kernel-state,
    // MPI rank) wipe both.
    const LaplacePosteriorStamp stamp = currentLaplacePosteriorStamp();
    if (!stamp.validForPosterior()) {
        slice_laplace_state_.reset();
        return false;
    }
    if (slice_laplace_state_ && slice_laplace_state_->valid &&
        slice_laplace_state_->stamp.matches(stamp)) {
        return true;
    }

    if (R_matrix.size() == 0 || sexpat_cov_func == nullptr) {
        slice_laplace_state_.reset();
        return false;
    }
    const Eigen::VectorXd theta_map = packInlaHyperparameters();
    if (theta_map.size() == 0 || !theta_map.allFinite()) {
        slice_laplace_state_.reset();
        return false;
    }
    Eigen::VectorXd y_train = energy_and_gradient;
    if (y_train.size() == 0) {
        slice_laplace_state_.reset();
        return false;
    }

    // Hessian H = -d^2 log p(theta | y) / dtheta^2 |_{theta_MAP}.
    // Use the same assembleExactHessian path the LAPLACE-CCD arm
    // uses (Williams-Rasmussen 5.9 directional curvature with
    // polarisation-identity recovery of the off-diagonal entries).
    const int p_dim = static_cast<int>(theta_map.size());
    Eigen::VectorXd y_for_curv =
        energy_and_gradient.size() > 0 ? energy_and_gradient : b;
    Eigen::MatrixXd H;
    if (!assembleExactHessian(R_indices, R_matrix, y_for_curv, p_dim, H)) {
        slice_laplace_state_.reset();
        return false;
    }
    if (!symmetrizeObservedInformation(H)) {
        slice_laplace_state_.reset();
        return false;
    }

    // Snapshot kernel state; log_target / alpha_fn mutate the kernel
    // per-sample and the dtor restores at scope exit.
    laplace::ScopedKernelState fit_guard(*sexpat_cov_func, sigma2,
                                         lik_gaussian.get());
    const bool saved_theta_includes_noise =
        theta_includes_likelihood_noise_;

    auto log_target = [this, &y_train](const Eigen::VectorXd& theta) {
        const double e = evaluateEnergyLocalOnly(theta, R_matrix,
                                                 R_indices, y_train);
        if (!std::isfinite(e)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return -e;  // log p(theta | y) = -NLML(theta)
    };

    std::vector<EigenMatrix> L_per_sample;
    auto alpha_fn = [this, &y_train, &L_per_sample](
                        const Eigen::VectorXd& theta) {
        if (local_llt_cache_valid_ &&
            local_llt_cached_theta_.size() == theta.size() &&
            local_llt_cached_L_.rows() == y_train.size() &&
            local_llt_cached_theta_.isApprox(theta)) {
            const Eigen::VectorXd b_solve =
                local_llt_cached_L_
                    .template triangularView<Eigen::Lower>()
                    .solve(y_train);
            const Eigen::VectorXd alpha =
                local_llt_cached_L_.transpose()
                    .template triangularView<Eigen::Upper>()
                    .solve(b_solve);
            L_per_sample.push_back(local_llt_cached_L_);
            return alpha;
        }
        setParameters(theta);
        EigenMatrix C_local;
        evaluateTrainingCovarianceMatrix(R_matrix, R_indices, C_local,
                                         /*serial_per_rank=*/true);
        if (jitter_sigma2 > 0.0) {
            C_local.diagonal().array() += jitter_sigma2;
        }
        Eigen::LLT<EigenMatrix> llt(C_local);
        if (llt.info() != Eigen::Success) return Eigen::VectorXd();
        EigenMatrix L =
            llt.matrixLLT().template triangularView<Eigen::Lower>();
        L_per_sample.push_back(L);
        return Eigen::VectorXd(llt.solve(y_train));
    };

    // Distribute the K samples across MPI ranks the same way the
    // slice burst does: each rank draws K_per_rank samples with a
    // distinct RNG seed (rank * 1009 offset), evaluates them locally,
    // then Allgathers theta + alpha + log_w. L_samples stay local
    // (memory: avoid mpi_size * K_per_rank * n^2 Bcast).
    int mpi_rank = 0;
    int mpi_size = 1;
#ifdef GPR_LINALG_SCALAPACK
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) {
        MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
        MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
    }
#endif

    // Sample distribution: random IS draws split across ranks for
    // ideal scaling; deterministic axial grid runs the same K = 1 +
    // 2 p samples on every rank (no Allgather, no per-rank seed
    // offset) so the predict variance is bit-stable across np. The
    // np-fragility of the random PSIS path was traced to the rank
    // seed offset producing different sample sets at np=4 vs np=16
    // that fired the variance gate on different points. With a
    // deterministic grid every rank computes the SAME 9 NLML values
    // and gets the SAME variance gate decision -- np-reproducible by
    // construction.
    const bool deterministic = psis_laplace_opts_.deterministic_axial_grid;
    const int K_total = std::max(1, psis_laplace_opts_.n_samples);
    const int K_per_rank =
        deterministic ? K_total : (K_total + mpi_size - 1) / mpi_size;

    laplace::PsisLaplaceOptions per_rank_opts = psis_laplace_opts_;
    per_rank_opts.n_samples = K_per_rank;
    per_rank_opts.seed =
        deterministic
            ? psis_laplace_opts_.seed
            : (psis_laplace_opts_.seed +
               static_cast<std::uint64_t>(mpi_rank) * 1009ULL);

    laplace::PsisLaplace sampler(per_rank_opts);
    laplace::PsisLaplaceState psis_state;
    const bool ok_local =
        sampler.fit(theta_map, H, log_target, alpha_fn, psis_state);

    fit_guard.restore();
    theta_includes_likelihood_noise_ = saved_theta_includes_noise;

    bool any_failed = !ok_local || !psis_state.valid ||
                      psis_state.theta_samples.empty();

#ifdef GPR_LINALG_SCALAPACK
    if (mpi_up && mpi_size > 1) {
        int local_fail = any_failed ? 1 : 0;
        int global_fail = 0;
        MPI_Allreduce(&local_fail, &global_fail, 1, MPI_INT, MPI_MAX,
                      MPI_COMM_WORLD);
        any_failed = (global_fail != 0);
    }
#endif

    if (any_failed) {
        slice_laplace_state_.reset();
        return false;
    }

    auto state = std::make_unique<SliceLaplaceState>();
    state->stamp = stamp;
    state->theta_samples = std::move(psis_state.theta_samples);
    state->alpha_samples = std::move(psis_state.alpha_samples);
    state->L_samples = std::move(L_per_sample);

#ifdef GPR_LINALG_SCALAPACK
    if (!deterministic && mpi_up && mpi_size > 1) {
        const Eigen::Index p_h = theta_map.size();
        const Eigen::Index n_y = y_train.size();
        // Allgather theta, alpha, and log-weights across ranks. Same
        // pattern as the slice path.
        std::vector<double> theta_send(static_cast<size_t>(K_per_rank) *
                                       static_cast<size_t>(p_h));
        std::vector<double> alpha_send(static_cast<size_t>(K_per_rank) *
                                       static_cast<size_t>(n_y));
        std::vector<double> logw_send(static_cast<size_t>(K_per_rank));
        for (int k = 0; k < K_per_rank; ++k) {
            const auto& theta_k = state->theta_samples[k];
            const auto& alpha_k = state->alpha_samples[k];
            std::copy(theta_k.data(), theta_k.data() + p_h,
                      theta_send.data() + static_cast<size_t>(k) * p_h);
            if (alpha_k.size() == n_y) {
                std::copy(
                    alpha_k.data(), alpha_k.data() + n_y,
                    alpha_send.data() + static_cast<size_t>(k) * n_y);
            }
            logw_send[k] = psis_state.log_weights_raw[k];
        }
        std::vector<double> theta_recv(static_cast<size_t>(K_per_rank) *
                                       static_cast<size_t>(mpi_size) *
                                       static_cast<size_t>(p_h));
        std::vector<double> alpha_recv(static_cast<size_t>(K_per_rank) *
                                       static_cast<size_t>(mpi_size) *
                                       static_cast<size_t>(n_y));
        std::vector<double> logw_recv(static_cast<size_t>(K_per_rank) *
                                      static_cast<size_t>(mpi_size));
        MPI_Allgather(theta_send.data(),
                      static_cast<int>(K_per_rank * p_h), MPI_DOUBLE,
                      theta_recv.data(),
                      static_cast<int>(K_per_rank * p_h), MPI_DOUBLE,
                      MPI_COMM_WORLD);
        MPI_Allgather(alpha_send.data(),
                      static_cast<int>(K_per_rank * n_y), MPI_DOUBLE,
                      alpha_recv.data(),
                      static_cast<int>(K_per_rank * n_y), MPI_DOUBLE,
                      MPI_COMM_WORLD);
        MPI_Allgather(logw_send.data(), K_per_rank, MPI_DOUBLE,
                      logw_recv.data(), K_per_rank, MPI_DOUBLE,
                      MPI_COMM_WORLD);

        const int K_global = K_per_rank * mpi_size;
        state->theta_samples.clear();
        state->alpha_samples.clear();
        state->theta_samples.reserve(K_global);
        state->alpha_samples.reserve(K_global);
        std::vector<double> log_w_global(K_global);
        for (int k = 0; k < K_global; ++k) {
            Eigen::VectorXd theta_k(p_h);
            Eigen::VectorXd alpha_k(n_y);
            std::copy(theta_recv.data() + static_cast<size_t>(k) * p_h,
                      theta_recv.data() + static_cast<size_t>(k + 1) * p_h,
                      theta_k.data());
            std::copy(alpha_recv.data() + static_cast<size_t>(k) * n_y,
                      alpha_recv.data() + static_cast<size_t>(k + 1) * n_y,
                      alpha_k.data());
            log_w_global[k] = logw_recv[k];
            state->theta_samples.push_back(std::move(theta_k));
            state->alpha_samples.push_back(std::move(alpha_k));
        }
        // Re-normalise weights across the global K. PSIS k_hat is
        // computed locally on each rank's K_per_rank; for the cache
        // we re-derive it from the global weights.
        state->sample_weights = laplace::selfNormalisedWeights(log_w_global);
        std::vector<double> w_sorted = state->sample_weights;
        std::sort(w_sorted.begin(), w_sorted.end(),
                  std::greater<double>());
        const int M_pareto = std::min(
            std::max(K_global / 5, 4), K_global - 1);
        state->k_hat =
            laplace::estimateParetoKHat(w_sorted, M_pareto);
    } else
#endif
    {
        state->sample_weights = std::move(psis_state.weights);
        state->k_hat = psis_state.k_hat;
    }
    state->psis_reliable = (state->k_hat <= psis_laplace_opts_.k_hat_threshold);
    state->n_target_evals = psis_state.n_target_evals;
    state->valid = true;
    slice_laplace_state_ = std::move(state);
    return true;
}

bool GaussianProcessRegression::runSliceLaplacePredict(Observation& image1,
                                                       bool want_variance)
{
    if (!ensureSliceLaplacePosterior()) return false;
    if (!slice_laplace_state_ || !slice_laplace_state_->valid) return false;

    const Index_t N_im = static_cast<Index_t>(image1.R.rows());
    const Index_t D = static_cast<Index_t>(image1.R.cols());
    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);

    const Eigen::Index n_query = R_mod.rows();
    const Eigen::Index expected =
        static_cast<Eigen::Index>(N_im) * (D + 1);
    if (n_query != expected) return false;

    // Snapshot kernel state; per-sample setParameters mutates and we
    // restore at scope exit so subsequent MAP-path predicts see the
    // original kernel.
    laplace::ScopedKernelState predict_guard(*sexpat_cov_func, sigma2,
                                             lik_gaussian.get());

    const auto& thetas = slice_laplace_state_->theta_samples;
    const auto& alphas = slice_laplace_state_->alpha_samples;
    const std::size_t M = thetas.size();
    if (M == 0 || alphas.size() != M) return false;

    // Per-sample posterior weights. Slice arm leaves sample_weights
    // empty -> treat as uniform 1/M (the unweighted LOTV form). PSIS
    // arm provides the importance weights from N(theta_MAP, H^{-1});
    // sympy proof of the weighted LOTV identity P2/P3 in
    // python/tests/test_sympy_psis_laplace.py.
    const auto& w_in = slice_laplace_state_->sample_weights;
    std::vector<double> w(M);
    if (w_in.size() == M) {
        std::copy(w_in.begin(), w_in.end(), w.begin());
    } else {
        std::fill(w.begin(), w.end(), 1.0 / static_cast<double>(M));
    }

    // Per-sample mean: mu_k = K_train_query(theta_k)^T * alpha_k.
    // Weighted posterior predictive mean = sum_k w_k mu_k.
    // For variance: also accumulate sum_k w_k mu_k^2 so we can form
    // the between-sample variance Var_theta[mu(theta)] in one pass.
    Eigen::VectorXd mu_sum = Eigen::VectorXd::Zero(n_query);
    Eigen::VectorXd mu_sq_sum =
        want_variance ? Eigen::VectorXd::Zero(n_query)
                      : Eigen::VectorXd();

    for (std::size_t k = 0; k < M; ++k) {
        if (thetas[k].size() == 0 || alphas[k].size() == 0) continue;
        setParameters(thetas[k]);

        EigenMatrix K_train_query;
        evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind,
                                 K_train_query);
        // K_train_query is (n_train x n_query); align dims with alpha_k.
        if (K_train_query.rows() != alphas[k].size()) continue;

        const Eigen::VectorXd mu_k =
            K_train_query.transpose() * alphas[k];
        if (mu_k.size() != n_query) continue;

        mu_sum += w[k] * mu_k;
        if (want_variance)
            mu_sq_sum.array() += w[k] * mu_k.array().square();
    }

    const Eigen::VectorXd mu_avg = mu_sum;

    if (want_variance) {
        // Law-of-total-variance estimator (Commit S, GPOptim-z1r2):
        //   Var(y* | y) = E_theta[ Var(y* | y, theta) ]
        //              + Var_theta[ E(y* | y, theta) ]
        // The first term (within-sample) needs K(theta_k)^-1 k_cross
        // per cached theta per query point; computed via two
        // triangular solves on the cached L_k (Commit S extends
        // SliceLaplaceState to hold L per local sample). The second
        // term (between-sample) is the same one Commit J computed.
        //
        // Within-sample term is partitioned across MPI ranks: each
        // rank owns L_samples for its M_per_rank local slice samples
        // and contributes its piece of the average; MPI_Allreduce
        // sum + divide by M_global gives the global average. Between-
        // sample term uses the global theta/alpha already Allgathered
        // by Commit P, so each rank can compute it independently.
        const auto& L_local = slice_laplace_state_->L_samples;
        const std::size_t M_local = L_local.size();

        // Local within-sample accumulator. Each rank's L_local[i]
        // corresponds to global theta_samples[mpi_rank * M_per_rank + i]
        // (per the partitioning convention in ensureSliceLaplacePosterior).
        Eigen::VectorXd within_sample_local =
            Eigen::VectorXd::Zero(n_query);
        int mpi_rank = 0;
        int mpi_size = 1;
#ifdef GPR_LINALG_SCALAPACK
        int mpi_up = 0;
        MPI_Initialized(&mpi_up);
        if (mpi_up) {
            MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
            MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
        }
#endif
        // Deterministic-grid mode: every rank holds ALL M samples
        // (no rank partition; each rank has the same L_local), so
        // the within-sample loop iterates ALL M samples on every
        // rank. The kernel evaluation runs distributed (do_reduce =
        // true) with consistent iteration counts across ranks. The
        // trailing Allreduce on within_sample_local is skipped --
        // all ranks already compute the same value redundantly.
        const bool deterministic_layout =
            use_psis_laplace_ &&
            psis_laplace_opts_.deterministic_axial_grid;
        const std::size_t M_per_rank =
            deterministic_layout
                ? M
                : (M + static_cast<std::size_t>(mpi_size) - 1) /
                      static_cast<std::size_t>(mpi_size);
        const std::size_t local_base =
            deterministic_layout
                ? 0
                : static_cast<std::size_t>(mpi_rank) * M_per_rank;

        for (std::size_t i = 0; i < M_local; ++i) {
            const std::size_t k_global = local_base + i;
            if (k_global >= M) break;
            const auto& theta_k = thetas[k_global];
            const auto& L_k = L_local[i];
            if (theta_k.size() == 0 || L_k.rows() == 0) continue;
            setParameters(theta_k);

            // Cross-cov K(X_train, X_query; theta_k): n_train x n_query.
            EigenMatrix K_train_query;
            evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind,
                                     K_train_query);

            // Within-sample variance per query point:
            //   sigma2_k(x*) = k(x*, x*; theta_k)
            //                - k_cross^T K(theta_k)^-1 k_cross
            // Compute K(theta_k)^-1 k_cross via two triangular solves
            // on cached L_k. Then take per-column squared norms of the
            // intermediate forward-solve vector for the quadratic
            // term: ||L^-1 k_cross||^2 = k_cross^T K^-1 k_cross.
            const EigenMatrix beta = L_k
                .template triangularView<Eigen::Lower>()
                .solve(K_train_query);
            // Per query point j: k_diag(j) - sum_i beta(i,j)^2
            const Eigen::VectorXd quad_form =
                beta.colwise().squaredNorm().transpose();

            // Diagonal kernel evaluation at the query points.
            EigenMatrix K_query_query;
            evaluateTrainingCovarianceMatrix(R_mod, R_mod_ind, K_query_query,
                                             /*serial_per_rank=*/true);
            const Eigen::VectorXd k_diag = K_query_query.diagonal();

            const Eigen::VectorXd sigma2_k =
                (k_diag - quad_form).cwiseMax(0.0);
            // Weighted sum: w_k * sigma_k^2. Slice arm w_k = 1/M
            // recovers the unweighted average post-Allreduce. PSIS arm
            // uses the per-sample importance weight directly.
            within_sample_local += w[k_global] * sigma2_k;
        }

#ifdef GPR_LINALG_SCALAPACK
        // Sum-reduce the per-rank within-sample contribution. The
        // alpha + theta global cache means every rank computes the
        // same between-sample variance independently below; only the
        // within-sample term needs a collective. Skipped in
        // deterministic-grid layout because every rank already
        // computed the same total over all M samples (no rank
        // partition).
        if (!deterministic_layout && mpi_up && mpi_size > 1) {
            MPI_Allreduce(MPI_IN_PLACE, within_sample_local.data(),
                          static_cast<int>(n_query), MPI_DOUBLE,
                          MPI_SUM, MPI_COMM_WORLD);
        }
#endif
        // Weights already contain the 1/M factor (uniform when slice,
        // PSIS-normalised when PSIS) so the within_sample_local sum is
        // already the weighted average after Allreduce.
        Eigen::VectorXd within_sample_avg = within_sample_local;

        // Between-sample variance: sum_k w_k mu_k^2 - (sum_k w_k mu_k)^2.
        // Sympy proof: test_P2_weighted_LOTV_identity_K3.
        Eigen::VectorXd between_sample =
            mu_sq_sum - mu_avg.array().square().matrix();
        between_sample = between_sample.cwiseMax(0.0);

        Eigen::VectorXd var_avg = within_sample_avg + between_sample;
        var_avg = var_avg.cwiseMax(0.0);  // clip round-off negatives
        writeBMAOutput(var_avg, N_im, D, image1);
    } else {
        writeBMAOutput(mu_avg, N_im, D, image1);
    }
    return true;
}

void GaussianProcessRegression::calculatePotentialLaplaceSlice(
    Observation& image1)
{
    if (!runSliceLaplacePredict(image1, /*want_variance=*/false)) {
        calculatePotential(image1);
        return;
    }
    ++num_of_potential_calls;
}

void GaussianProcessRegression::calculateVarianceLaplaceSlice(
    Observation& image1)
{
    if (!runSliceLaplacePredict(image1, /*want_variance=*/true)) {
        calculateVariance(image1);
        return;
    }
}

bool GaussianProcessRegression::ensureLaplaceDeltaCache()
{
    // INLA Gaussian-mode delta-method variance cache (Rue 2009 sec
    // 3.2; GPstuff INLA mode 0 'gaussian'). Stores at theta_MAP:
    //   - U_H : upper-triangular Cholesky of the Hessian H = U^T U
    //   - dalpha_dtheta[j] = -K^{-1} (dK/dtheta_j) alpha for j=1..p
    // Per-call delta variance per query x*:
    //   g(x*)_j = k_cross(X, x*; theta_MAP)^T dalpha_dtheta[j]
    //   delta_var = ||U^{-T} g||^2
    // (Drops the (dk_cross/dtheta)^T alpha term; this is exact for
    // noise hyperparameters and a controlled approximation for
    // length-scale hyperparameters in the sharply-peaked-posterior
    // regime that the Laplace approximation already assumes.)
    //
    // Cache is keyed on the same LaplacePosteriorStamp as the slice/
    // PSIS path so it invalidates on training-data, theta_MAP, kernel
    // state, or MPI rank changes.

    const LaplacePosteriorStamp stamp = currentLaplacePosteriorStamp();
    if (!stamp.validForPosterior()) {
        slice_laplace_state_.reset();
        return false;
    }
    if (slice_laplace_state_ && slice_laplace_state_->valid &&
        slice_laplace_state_->delta_method &&
        slice_laplace_state_->stamp.matches(stamp)) {
        return true;
    }

    if (R_matrix.size() == 0 || sexpat_cov_func == nullptr) {
        slice_laplace_state_.reset();
        return false;
    }
    const Eigen::VectorXd theta_map = packInlaHyperparameters();
    if (theta_map.size() == 0 || !theta_map.allFinite()) {
        slice_laplace_state_.reset();
        return false;
    }
    const Eigen::Index p = theta_map.size();

    // Need MAP-side training Cholesky L and alpha (b). Both are
    // populated by the standard MAP fit path. If they are missing,
    // call calculateMeanPrediction to populate b.
    if (energy_and_gradient.size() == 0) {
        slice_laplace_state_.reset();
        return false;
    }
    if (b.size() != energy_and_gradient.size() || L.rows() == 0) {
        calculateMeanPrediction(energy_and_gradient);
    }
    if (b.size() == 0 || L.rows() == 0) {
        slice_laplace_state_.reset();
        return false;
    }

    // Hessian H = -d^2 log p(theta | y) / dtheta^2 |_{theta_MAP}.
    Eigen::MatrixXd H;
    if (!assembleExactHessian(R_indices, R_matrix, energy_and_gradient,
                              static_cast<int>(p), H)) {
        slice_laplace_state_.reset();
        return false;
    }
    if (!symmetrizeObservedInformation(H)) {
        slice_laplace_state_.reset();
        return false;
    }

    // Cholesky H = U^T U, with jitter retry for borderline-PD H.
    Eigen::LLT<Eigen::MatrixXd> llt_H(H);
    if (llt_H.info() != Eigen::Success) {
        double jitter = 1.0e-9;
        bool ok = false;
        while (jitter <= 1.0e-3) {
            Eigen::MatrixXd Hj = H;
            Hj.diagonal().array() += jitter;
            llt_H.compute(Hj);
            if (llt_H.info() == Eigen::Success) { ok = true; break; }
            jitter *= 10.0;
        }
        if (!ok) {
            slice_laplace_state_.reset();
            return false;
        }
    }
    const Eigen::MatrixXd U_H = llt_H.matrixU();

    // dK/dtheta_j on training cov. calculateGradOfCovMatrix returns
    // the analytical kernel partials in log-space (matching the SCG
    // gradient convention). Note: this uses the value-only cov
    // gradient; for derivative-augmented training observations the
    // partial w.r.t. the value-block dominates and the derivative-
    // block correction is small in the well-conditioned regime
    // (sympy proof D2: delta method is the leading O(sigma^2) Taylor
    // term, higher-order corrections are O(sigma^4)).
    laplace::ScopedKernelState fit_guard(*sexpat_cov_func, sigma2,
                                         lik_gaussian.get());
    setParameters(theta_map);
    // calculateGradOfCovMatrix returns FieldMatrixd (RowMajor) per
    // parameter; the matvec dKj * b works regardless of storage
    // since Eigen handles mixed-layout binary ops.
    std::vector<FieldMatrixd> dK_dtheta;
    {
        Coord R_train_coord = R_matrix;
        Coord R_train_coord_copy = R_matrix;
        sexpat_cov_func->calculateGradOfCovMatrix(R_train_coord,
                                                  R_train_coord_copy,
                                                  dK_dtheta);
    }

    // dalpha/dtheta_j = -L^{-T} L^{-1} (dK/dtheta_j alpha).
    // Cached training Cholesky L gives both solves in O(N^2) each.
    std::vector<Eigen::VectorXd> dalpha_dtheta;
    dalpha_dtheta.reserve(dK_dtheta.size());
    const Eigen::Index n_train = b.size();
    const auto L_lower = L.template triangularView<Eigen::Lower>();
    const auto L_upper_T = L.transpose().template triangularView<Eigen::Upper>();
    for (std::size_t j = 0; j < dK_dtheta.size(); ++j) {
        const FieldMatrixd& dKj = dK_dtheta[j];
        if (dKj.rows() != n_train || dKj.cols() != n_train) {
            // Kernel partial dim mismatch (likely a derivative-aware
            // kernel that uses a different layout); fall back to MAP.
            slice_laplace_state_.reset();
            return false;
        }
        const Eigen::VectorXd v = dKj * b;          // (dK/dtheta_j) alpha
        const Eigen::VectorXd t = L_lower.solve(v);  // L^{-1} v
        Eigen::VectorXd dalpha_j = L_upper_T.solve(t);  // L^{-T} L^{-1} v
        dalpha_j *= -1.0;
        dalpha_dtheta.push_back(std::move(dalpha_j));
    }
    fit_guard.restore();

    auto state = std::make_unique<SliceLaplaceState>();
    state->stamp = stamp;
    state->delta_method = true;
    state->theta_samples = {theta_map};
    state->alpha_samples = {b};
    state->L_samples = {L};
    state->hessian_chol_U = U_H;
    state->dalpha_dtheta = std::move(dalpha_dtheta);
    state->valid = true;
    slice_laplace_state_ = std::move(state);
    return true;
}

void GaussianProcessRegression::calculateVarianceLaplaceDelta(
    Observation& image1)
{
    // Step 1: standard MAP within-sample variance (writes per-query
    // variance into image1.E and image1.G). This is the sigma^2 at
    // theta_MAP, accounting for the GP's epistemic uncertainty given
    // a fixed theta.
    calculateVariance(image1);

    // Step 2: add the delta-method between-sample variance from the
    // INLA Gaussian quadrature. Cheap analytical formula -- per-query
    // cost is p matvecs of size n_train against cached
    // dalpha/dtheta_j vectors plus a p^2 quadratic form via U_H.
    if (!ensureLaplaceDeltaCache()) {
        // Cache build failed (e.g. derivative-aware kernel partial
        // not supported); fall back to within-sample-only variance,
        // already written by calculateVariance above.
        return;
    }
    const auto& state = *slice_laplace_state_;
    const std::size_t p = state.dalpha_dtheta.size();
    if (p == 0) return;

    // Cross-covariance K(X_train, X_query; theta_MAP). Reuse the
    // standard predict path to assemble.
    Index_t N_im = static_cast<Index_t>(image1.R.rows());
    Index_t D = static_cast<Index_t>(image1.R.cols());
    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);

    laplace::ScopedKernelState predict_guard(*sexpat_cov_func, sigma2,
                                             lik_gaussian.get());
    setParameters(state.theta_samples[0]);

    EigenMatrix K_train_query;
    evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind,
                             K_train_query);

    // Layout note: K_train_query is (n_train x n_query). The query
    // axis (columns) is what assembleMatrixOfRepetitiveCoordinates
    // lays out as (N_im energies, then N_im * D gradient components,
    // col-major) -- so the first N_im entries of delta_var (a
    // n_query-length vector) are the per-atom energy variance and
    // the trailing N_im * D entries are the per-atom-component
    // gradient variance. The gate consumes image1.E only, but
    // image1.G is updated alongside for consistency with the slice/
    // PSIS predict path's writeBMAOutput convention.
    const Eigen::Index n_query = K_train_query.cols();

    // g matrix (n_query x p): g(:, j) = K_train_query^T dalpha_dtheta[j].
    // Per-query g_q is a p-vector; delta_var_q = ||U_H^{-T} g_q||^2.
    Eigen::MatrixXd G(n_query, p);
    for (std::size_t j = 0; j < p; ++j) {
        const auto& da = state.dalpha_dtheta[j];
        if (da.size() != K_train_query.rows()) return;
        G.col(static_cast<Eigen::Index>(j)) = K_train_query.transpose() * da;
    }

    // Solve U_H^T u = g(q, :) for each query q. Equivalently, solve
    // the entire (n_query x p) system at once: U_H^T U_dummy^T = G^T,
    // i.e. (U_H_lower) X = G^T  -> X has same shape as G^T (p x n_q).
    // Then delta_var(q) = ||X(:, q)||^2.
    const auto U_H_T_lower =
        state.hessian_chol_U.transpose().template triangularView<Eigen::Lower>();
    const Eigen::MatrixXd X = U_H_T_lower.solve(G.transpose());  // (p x n_q)
    Eigen::VectorXd delta_var =
        X.colwise().squaredNorm().transpose();  // (n_query)
    delta_var = delta_var.cwiseMax(0.0);

    // Add delta_var to image1.E (energy variance per atom) and
    // image1.G (gradient variance per atom-component). The gate
    // currently only consults image1.E but image1.G stays consistent.
    // Layout follows the BMA writer: first N_im entries = energy,
    // next N_im * D entries = gradient (col-major).
    if (delta_var.size() < static_cast<Eigen::Index>(N_im)) return;
    for (Index_t i = 0; i < N_im; ++i) {
        image1.E(0, i) += delta_var(static_cast<Eigen::Index>(i));
    }
    if (delta_var.size() ==
        static_cast<Eigen::Index>(N_im) * (D + 1)) {
        for (Index_t i = 0; i < N_im; ++i) {
            for (Index_t d = 0; d < D; ++d) {
                const Eigen::Index idx =
                    static_cast<Eigen::Index>(N_im) +
                    static_cast<Eigen::Index>(d) *
                        static_cast<Eigen::Index>(N_im) +
                    static_cast<Eigen::Index>(i);
                if (idx < delta_var.size()) {
                    image1.G(i, d) += delta_var(idx);
                }
            }
        }
    }
}

bool GaussianProcessRegression::fitLaplaceFromScratch(LaplaceINLA& out)
{
    // Extract theta_star from the current kernel state. The Laplace
    // mixture over hyperparameters sits in LOG-space to match the SCG
    // parameterisation (SCG optimises in log-space; eigendecomposition
    // and CCD grid stretch the Gaussian approximation there).
    //
    // Convention: theta = (log magnSigma2, log lengthscales...).
    if (sexpat_cov_func == nullptr) return false;
    const Eigen::VectorXd theta_star = packInlaHyperparameters();
    if (theta_star.size() == 0 || !theta_star.allFinite()) return false;

    // Hessian at MAP via polarisation on evaluateDirectionalCurvature.
    // Pass the actual training targets (energy_and_gradient) so the
    // directional oracle's `if (b.rows() != y.rows())
    // calculateMeanPrediction(y)` guard fires correctly when b is stale.
    const int p = static_cast<int>(theta_star.size());
    Eigen::VectorXd y_for_curv;
    if (energy_and_gradient.size() > 0) y_for_curv = energy_and_gradient;
    else if (b.size() > 0) y_for_curv = b;  // solved target fallback
    Eigen::MatrixXd H;
    const bool hessian_ok =
        assembleExactHessian(R_indices, R_matrix, y_for_curv, p, H);
    if (!hessian_ok) return false;
    if (!symmetrizeObservedInformation(H)) return false;

    try {
        out.setTheta0(theta_star);
        out.setHessian(H);
        // Axial-only CCD grid (1 + 2p points = 9 at p = 4) instead of
        // the full 1 + 2p + 2^p (= 25) grid. Drops 16 of the 25
        // per-call Cholesky factorisations the LAPLACE-mixture predict
        // path used to do, at the cost of the off-diagonal covariance
        // information the corner points carry. Vault note
        // Cheap_Mean_Bounded_INLA_Adaptive_Quadrature_2026_05.org;
        // Commit M of the K -> L -> M chain.
        out.buildGrid(/*f0=*/-1.0, /*include_corners=*/false);
        // fit() needs a KernelBuilder + y; the predict-site does that
        // step so the closure captures the right training data at call
        // time. The structural setup (theta0 + H + CCD grid) is enough
        // for the LAPLACE-mixture predict path.
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

void GaussianProcessRegression::calculatePotentialLaplace(Observation& image1)
{
    if (!ensureLaplacePosterior()) {
        calculatePotential(image1);
        return;
    }

    Observation mean_out = image1;
    if (!calculateLaplacePosteriorMoments(*laplace_posterior_, image1,
                                          mean_out, nullptr)) {
        calculatePotential(image1);
        return;
    }
    image1.E = mean_out.E;
    image1.G = mean_out.G;
    ++num_of_potential_calls;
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

void GaussianProcessRegression::calculateInlaModeLogBounds(
    const Eigen::VectorXd& theta_seed, const double min_lengthscale,
    Eigen::VectorXd& lower, Eigen::VectorXd& upper) const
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
    upper(0) = kInlaMaxLogMagnSigma2;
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
    const Eigen::VectorXd& y, Eigen::VectorXd& theta_mode)
{
    theta_mode.resize(0);
    if (sexpat_cov_func == nullptr || y.rows() != x.rows()) return false;

    laplace::ScopedKernelState kernel_guard(*sexpat_cov_func, sigma2,
                                            lik_gaussian.get());
    Eigen::VectorXd theta_seed = packInlaHyperparameters();
    if (theta_seed.size() == 0 || !theta_seed.allFinite()) return false;

    aux::Distance distance;
    FieldMatrixd dist;
    FieldMatrixd unit_lengthscale(1, 1);
    unit_lengthscale.setConstant(1.0);
    distance.dist_at(x, x, atoms_config, unit_lengthscale, dist);
    const double range_x = dist.size() == 0 ? 0.0 : dist.maxCoeff();
    const double min_lengthscale = std::max(1.0e-6, range_x * 1.0e-3);
    Eigen::VectorXd lower;
    Eigen::VectorXd upper;
    calculateInlaModeLogBounds(theta_seed, min_lengthscale * 1.05, lower,
                               upper);
    const int p = static_cast<int>(theta_seed.size());
    if (lower.size() != p || upper.size() != p) return false;

    auto clip_to_bounds = [&](const Eigen::VectorXd& theta) {
        return inlaClipToLogBox(theta, lower, upper);
    };

    // Warm-start: if the previous successful call left a feasible
    // (theta_star, H^{-1}) pair, seed the BFGS loop from it. Subsequent
    // outer dimer iters add at most a handful of observations; the mode
    // moves only slightly, so a near-optimal seed lets the gradient-norm
    // check exit in one or two iterations instead of paying the full
    // cold-start budget. Falls back to theta_seed + identity if cached
    // state is unusable.
    const bool can_warm_start = inla_warm_valid_ &&
        inla_warm_theta_.size() == p && inla_warm_theta_.allFinite() &&
        inla_warm_inverse_hessian_.rows() == p &&
        inla_warm_inverse_hessian_.cols() == p &&
        inla_warm_inverse_hessian_.allFinite();
    Eigen::VectorXd theta = clip_to_bounds(
        can_warm_start ? inla_warm_theta_ : theta_seed);
    if (theta.size() != p || !theta.allFinite()) return false;
    if (can_warm_start) {
        ++inla_warm_start_hits_for_testing_;
    } else {
        ++inla_warm_start_misses_for_testing_;
    }

    Eigen::VectorXd best_theta = theta;
    double best_phi = std::numeric_limits<double>::infinity();
    Eigen::MatrixXd inverse_hessian =
        can_warm_start ? inla_warm_inverse_hessian_
                       : Eigen::MatrixXd::Identity(p, p);
    Eigen::VectorXd pending_step;
    Eigen::VectorXd pending_gradient;
    bool has_pending_bfgs_update = false;
    double trust_radius = 3.0;
    constexpr int kMaxIterations = 10;
    constexpr int kMaxLineSearch = 12;
    constexpr double kArmijo = 1.0e-4;
    constexpr double kGradientTolerance = 1.0e-4;
    constexpr double kStepTolerance = 1.0e-6;
    constexpr double kMinTrustRadius = 1.0e-4;
    constexpr double kMaxTrustRadius = 6.0;

    auto bounded_line_search =
        [&](const Eigen::VectorXd& theta_current, const double phi_current,
            const Eigen::VectorXd& gradient,
            const Eigen::VectorXd& proposed_step,
            Eigen::VectorXd& accepted_theta, double& accepted_phi) -> bool {
        if (proposed_step.size() != p || !proposed_step.allFinite()) {
            return false;
        }
        double alpha = 1.0;
        for (int ls = 0; ls < kMaxLineSearch; ++ls) {
            const Eigen::VectorXd candidate =
                clip_to_bounds(theta_current + alpha * proposed_step);
            const Eigen::VectorXd actual_step = candidate - theta_current;
            if (actual_step.norm() <=
                kStepTolerance * (1.0 + theta_current.norm())) {
                break;
            }
            const double directional_derivative =
                gradient.dot(actual_step);
            if (std::isfinite(directional_derivative) &&
                directional_derivative < 0.0) {
                const double phi_candidate =
                    evaluateEnergyLocalOnly(candidate, x, x_ind, y);
                if (std::isfinite(phi_candidate) &&
                    phi_candidate <=
                        phi_current + kArmijo * directional_derivative) {
                    accepted_theta = candidate;
                    accepted_phi = phi_candidate;
                    return true;
                }
            }
            alpha *= 0.5;
        }
        return false;
    };

    for (int iter = 0; iter < kMaxIterations; ++iter) {
        double phi_iter = 0.0;
        Eigen::VectorXd gradient_iter(p);
        EnergyAndGradient eg(phi_iter, gradient_iter);
        evaluateEnergyAndGradient(theta, x, x_ind, y, eg);
        if (!std::isfinite(phi_iter) || !is_decomposed_succesfully ||
            eg.gradient.size() != p || !eg.gradient.allFinite()) {
            return false;
        }
        gradient_iter = eg.gradient;
        if (phi_iter < best_phi) {
            best_phi = phi_iter;
            best_theta = theta;
        }

        if (gradient_iter.norm() <=
            kGradientTolerance * (1.0 + std::abs(phi_iter))) {
            break;
        }

        if (has_pending_bfgs_update) {
            const Eigen::VectorXd y_update =
                gradient_iter - pending_gradient;
            const double sy = pending_step.dot(y_update);
            const double scale =
                pending_step.norm() * y_update.norm();
            if (std::isfinite(sy) && std::isfinite(scale) &&
                sy > 1.0e-10 * std::max(1.0, scale)) {
                const double rho = 1.0 / sy;
                const Eigen::MatrixXd identity =
                    Eigen::MatrixXd::Identity(p, p);
                const Eigen::MatrixXd V =
                    identity - rho * pending_step * y_update.transpose();
                inverse_hessian =
                    V * inverse_hessian * V.transpose() +
                    rho * pending_step * pending_step.transpose();
                inverse_hessian =
                    0.5 * (inverse_hessian + inverse_hessian.transpose());
                if (!inverse_hessian.allFinite()) {
                    inverse_hessian =
                        Eigen::MatrixXd::Identity(p, p);
                }
            } else {
                inverse_hessian = Eigen::MatrixXd::Identity(p, p);
            }
            has_pending_bfgs_update = false;
        }

        Eigen::VectorXd step = -inverse_hessian * gradient_iter;
        if (step.size() != p || !step.allFinite() ||
            !(gradient_iter.dot(step) < 0.0)) {
            step = -gradient_iter;
            inverse_hessian = Eigen::MatrixXd::Identity(p, p);
        }
        const double step_norm = step.norm();
        if (!(step_norm > 0.0) || !std::isfinite(step_norm)) break;
        if (step_norm > trust_radius) {
            step *= trust_radius / step_norm;
        }

        Eigen::VectorXd accepted_theta = theta;
        double accepted_phi = phi_iter;
        const bool accepted =
            bounded_line_search(theta, phi_iter, gradient_iter, step,
                                accepted_theta, accepted_phi);
        if (!accepted) break;

        const double actual_step_norm = (accepted_theta - theta).norm();
        pending_step = accepted_theta - theta;
        pending_gradient = gradient_iter;
        has_pending_bfgs_update = true;
        theta = accepted_theta;
        if (accepted_phi < best_phi) {
            best_phi = accepted_phi;
            best_theta = theta;
        }
        if (actual_step_norm <= kStepTolerance * (1.0 + theta.norm())) {
            break;
        }
        if (accepted_phi <= phi_iter - 1.0e-3 * (1.0 + std::abs(phi_iter))) {
            trust_radius = std::min(kMaxTrustRadius, 1.5 * trust_radius);
        } else {
            trust_radius = std::max(kMinTrustRadius, 0.5 * trust_radius);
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

    Observation optimization_observation =
        selectOptimizationSubset(observation);

    aux::AuxiliaryFunctionality aux_func;
    EigenMatrix opt_R_matrix;
    Eigen::VectorXd opt_R_indices;
    Eigen::VectorXd opt_energy_and_gradient;
    aux_func.assembleMatrixOfRepetitiveCoordinates(optimization_observation.R,
                                                   opt_R_matrix,
                                                   opt_R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(optimization_observation,
                                                 opt_energy_and_gradient);

    Eigen::VectorXd theta_mode;
    if (!computeInlaPosteriorMode(opt_R_matrix, opt_R_indices,
                                  opt_energy_and_gradient, theta_mode)) {
        failedOptimizer = true;
        setParameters(fallback_parameters);
        updateModelWithFullData(observation);
        return;
    }

    setParameters(theta_mode);
    updateModelWithFullData(observation);
    if (!is_decomposed_succesfully) {
        failedOptimizer = true;
        setParameters(fallback_parameters);
        updateModelWithFullData(observation);
    }
}

/**
 * @brief Main function to optimize the Gaussian Process hyperparameters.
 *
 * This function orchestrates the optimization process. It runs in a loop to
 * ensure that the resulting hyperparameters are stable.
 *
 * 1. Selects a representative subset of data.
 * 2. Performs numerical optimization of hyperparameters on this subset.
 * 3. Monitors the new parameters for instability.
 * 4. If instability is detected, the history size for the subset is increased,
 * and the entire process is repeated.
 * 5. If the parameters are stable, the loop terminates, and the final model is
 * updated with the full dataset.
 *
 * @param observation The full set of observed data (coordinates, energies,
 * gradients).
 */
void GaussianProcessRegression::optimize(const Observation& observation)
{
    has_been_optimized_ = true;

    if (hyperparameter_optimization_mode_ ==
        HyperparameterOptimizationMode::INLA) {
        optimizeLaplaceINLA(observation);
        return;
    }

    const int max_retries = 3;  // To prevent potential infinite loops
    int retry_count = 0;
    const Eigen::VectorXd fallback_parameters =
        sexpat_cov_func->combineParameters();

    // Bounded INLA-style trust update via SCG cap. Once we have a
    // previous accepted optimisation (post-warmup), cap SCG's NLML
    // budget to warm_start_max_iter_ (default 3) so each subsequent
    // outer dimer iter does at most 2-3 NLML evaluations instead of
    // the full ~10. The previous theta_* is the warm-start seed; SCG
    // refines it with a small budget. If SCG returns failedOptimizer
    // the cap is dropped once and we retry with the original budget
    // (warm_start_recently_failed_ stays high for the next call so we
    // don't oscillate). Vault note
    // Cheap_Mean_Bounded_INLA_Adaptive_Quadrature_2026_05.org.
    const int saved_max_iter = scg_opt_settings.common.max_iter;
    bool warm_start_capped = false;
    if (prev_optimization_succeeded_ && !warm_start_recently_failed_ &&
        warm_start_max_iter_ > 0 &&
        warm_start_max_iter_ < saved_max_iter) {
        scg_opt_settings.common.max_iter = warm_start_max_iter_;
        warm_start_capped = true;
        if (report_level >= 1) {
            log_man << "Warm-start trust update active: SCG capped at "
                    << warm_start_max_iter_ << " iters.\n";
        }
    }

    while (retry_count <= max_retries) {
        // 1. Select a subset of data for efficient optimization based on the
        // current history size.
        Observation optimization_observation =
            selectOptimizationSubset(observation);

        // 2. Run the numerical optimization on the subset.
        // Pre-cache inverse distances: positions are fixed during optimization,
        // only lengthscales change.  This avoids redundant coordinate
        // extractions and norm computations on every iteration.
        sexpat_cov_func->cacheDistances(optimization_observation.R,
                                        optimization_observation.R);
        Eigen::VectorXd optimized_parameters =
            performHyperparameterOptimization(optimization_observation);
        sexpat_cov_func->clearDistanceCache();

        // Warm-start retry: if the cap was active and SCG failed,
        // drop the cap once and rerun with the full max_iter budget
        // before falling through to the FPS-history retry below.
        if (failedOptimizer && warm_start_capped) {
            warm_start_capped = false;
            warm_start_recently_failed_ = true;
            scg_opt_settings.common.max_iter = saved_max_iter;
            failedOptimizer = false;
            if (report_level >= 1) {
                log_man << "Warm-start trust step failed; retrying SCG with "
                           "full max_iter = "
                        << saved_max_iter << ".\n";
            }
            continue;  // do not increment retry_count
        }

        // If the numerical optimization itself fails, retrying with more data
        // is unlikely to help. We break the loop and proceed with the failed
        // state.
        if (failedOptimizer) {
            if (report_level >= 1) {
                log_man << "Numerical optimization failed. Aborting "
                           "optimization attempts.\n";
            }
            setParameters(fallback_parameters);
            break;
        }

        // 3. Set the new parameters so they can be monitored.
        setParameters(optimized_parameters);

        // 4. Monitor for instability. If it returns true, we need to retry.
        if (use_hod) {
            bool should_retry =
                monitorAndAdaptHyperparameters(optimized_parameters);

            if (should_retry) {
                retry_count++;
                if (report_level >= 1) {
                    log_man << "Instability detected. Re-running optimization "
                               "with an increased dataset. Attempt "
                            << retry_count << "/" << max_retries << ".\n";
                }
            } else {
                // Stability is acceptable, optimization is complete.
                if (report_level >= 1) {
                    log_man << "Hyperparameters appear stable. Finalizing "
                               "optimization.\n";
                }
                break;  // Exit the while loop
            }
        } else {
            // no oscillation check, just exit
            break;  // Exit the while loop
        }
    }

    if (retry_count > max_retries) {
        if (report_level >= 1) {
            log_man << "Warning: Reached max retries for optimization due to "
                       "persistent instability.\n";
        }
    }

    // 5. Update the model's internal state using the full dataset and the last
    // successful set of hyperparameters.
    updateModelWithFullData(observation);

    if (!is_decomposed_succesfully) {
        if (report_level >= 1) {
            log_man << "Reverting to the last feasible hyperparameters after "
                       "full-dataset factorization failed.\n";
        }
        setParameters(fallback_parameters);
        updateModelWithFullData(observation);
    }

    // RFF layered predict: rebuild the random-feature model on the
    // freshly-fit kernel hyperparameters. Per-fit cost O(N D D_rff +
    // D_rff^3); per-call mean predict cost then drops from O(N (D+1))
    // to O(D_rff D), constant in N. Skipped when D_rff <= 0
    // (default; bit-identical to main). The LaplacePosteriorStamp
    // policy invalidates the slice/PSIS cache on the same boundary
    // so RFF stays in sync with the variance arm. Vault note
    // RFF_LayeredPredict_2026_05.org.
    if (rff_features_requested_ > 0 && is_decomposed_succesfully &&
        observation.E.size() > 0) {
        // Overdetermined-BLR guard: the RFF design matrix has
        // n_obs * (1 + D) rows and D_rff columns. The Bayesian linear
        // regression needs the system to be at least 2x overdetermined
        // for the BLR posterior mean to be well-conditioned (otherwise
        // the predict mean is dominated by the prior and produces NaN
        // gradients downstream of the dimer). Skip the build until
        // the observation count crosses that threshold; the dispatch
        // then falls back to the cheap-mean MAP predict for the
        // early outer iters (when N is small enough that MAP is
        // already cheap anyway).
        const Eigen::Index n_obs = observation.R.rows();
        const Eigen::Index D = observation.R.cols();
        const Eigen::Index n_design = n_obs * (1 + D);
        if (n_design < 2 * static_cast<Eigen::Index>(rff_features_requested_)) {
            if (report_level >= 1) {
                log_man << "RFF layered predict: skipping build (n_design="
                        << n_design << " < 2 * D_rff="
                        << 2 * rff_features_requested_
                        << "); MAP cross-cov path retained for this iter.\n";
            }
            rff_features_ = 0;
        } else {
            try {
                buildRFFModel(observation, rff_features_requested_);
                if (report_level >= 1) {
                    log_man << "RFF layered predict: built D_rff="
                            << rff_features_requested_
                            << " features on " << n_obs
                            << " observations (n_design=" << n_design
                            << ", backend="
                            << rff_model_.normalEquationBackendName()
                            << ").\n";
                }
            } catch (const std::exception& ex) {
                // RFF build failure is non-fatal: the dispatch falls
                // back to MAP cross-cov + matvec. Log and continue.
                rff_features_ = 0;
                if (report_level >= 1) {
                    log_man << "RFF build failed: " << ex.what()
                            << "; falling back to exact GP predict.\n";
                }
            }
        }
    }

    // Restore the SCG max_iter override (if any) and update the
    // warm-start eligibility flags for the next call.
    scg_opt_settings.common.max_iter = saved_max_iter;
    if (!failedOptimizer && is_decomposed_succesfully) {
        prev_optimization_succeeded_ = true;
        // One successful re-run with the full budget clears the recent-
        // failure flag so the next call gets the warm-start cap again.
        warm_start_recently_failed_ = false;
    } else {
        prev_optimization_succeeded_ = false;
    }
}

/**
 * @brief Selects a subset of observations for hyperparameter optimization using
 * Farthest Point Sampling (FPS), after filtering out high-force configurations.
 *
 * This function first filters the full dataset to exclude any points where the
 * maximum force component exceeds a defined threshold. It then uses a combined
 * strategy on the remaining valid points:
 * 1. Selects the most recent valid points.
 * 2. Selects the rest using Farthest Point Sampling (FPS) for diversity.
 *
 * @param full_observation The complete set of observations.
 * @return An Observation object containing the selected subset.
 */
Observation GaussianProcessRegression::selectOptimizationSubset(
    const Observation& full_observation) const
{
    Observation optimization_observation;
    const int num_optimization_points = fps_options.history;
    const int num_latest_points = fps_options.latest_points;
    const int num_total_points = full_observation.R.rows();
    const bool energy_is_row_vector =
        full_observation.E.rows() == 1 &&
        full_observation.E.cols() == num_total_points;
    auto resize_subset = [&](const int num_rows) {
        optimization_observation.R.resize(num_rows, full_observation.R.cols());
        optimization_observation.R.setZero();
        if (energy_is_row_vector) {
            optimization_observation.E.resize(1, num_rows);
        } else {
            optimization_observation.E.resize(num_rows,
                                              full_observation.E.cols());
        }
        optimization_observation.E.setZero();
        optimization_observation.G.resize(num_rows, full_observation.G.cols());
        optimization_observation.G.setZero();
    };
    auto copy_subset_row = [&](const int dest_row_idx,
                               const int src_row_idx) {
        optimization_observation.R.row(dest_row_idx) =
            full_observation.R.row(src_row_idx);
        if (energy_is_row_vector) {
            optimization_observation.E(0, dest_row_idx) =
                full_observation.E(0, src_row_idx);
        } else {
            optimization_observation.E.row(dest_row_idx) =
                full_observation.E.row(src_row_idx);
        }
        optimization_observation.G.row(dest_row_idx) =
            full_observation.G.row(src_row_idx);
    };
    // TODO(rg): Make this a configurable parameter
    const double force_threshold = std::numeric_limits<double>::infinity();
    std::vector<int> valid_indices;
    valid_indices.reserve(num_total_points);

    for (int i = 0; i < num_total_points; ++i) {
        double max_force = 0.0;
        for (int j = 0; j < full_observation.G.cols(); ++j) {
            max_force = std::max(max_force, std::abs(full_observation.G(i, j)));
        }
        if (max_force < force_threshold) {
            valid_indices.push_back(i);
        }
    }

    const int num_valid_points = valid_indices.size();

    if (num_valid_points <= num_optimization_points) {
        // Take all valid points
        resize_subset(num_valid_points);

        for (int i = 0; i < num_valid_points; ++i) {
            int idx = valid_indices[i];
            copy_subset_row(i, idx);
        }
        return optimization_observation;
    }

    // --- Combined Latest + Farthest Point Sampling (FPS) on VALID points ---
    aux::Distance distance_calculator;
    std::vector<int> selected_indices;
    std::unordered_set<int> selected_indices_set;

    // 1. Start with the 'num_latest_points' most recent *valid* points.
    int actual_latest_points = std::min(num_latest_points, num_valid_points);
    int num_fps_points_to_select =
        std::max(0, num_optimization_points - actual_latest_points);

    for (int i = 0; i < actual_latest_points; ++i) {
        int current_idx = valid_indices[num_valid_points - 1 - i];
        selected_indices.push_back(current_idx);
        selected_indices_set.insert(current_idx);
    }

    if (num_fps_points_to_select > 0) {
        // --- FPS Implementation for the remaining points ---
        std::unordered_map<int, double> min_dists_map;
        const Eigen::Index n_cols = full_observation.R.cols();

        // Pre-allocate reusable buffers outside loops
        FieldMatrixd candidate_coord(1, n_cols);
        FieldMatrixd ref_coord(1, n_cols);
        FieldMatrixd dist_matrix;

        // Helper lambda to compute distance between two single-row coords
        auto compute_dist = [&](const FieldMatrixd& c1,
                                const FieldMatrixd& c2) -> double {
            switch (fps_options.metric) {
                case DistanceMetricType::MAX_1D_LOG:
                    distance_calculator.dist_max1Dlog(
                        c1, c2, this->atoms_config, dist_matrix);
                    break;
                case DistanceMetricType::EMD:
                    distance_calculator.dist_emd(c1, c2, this->atoms_config,
                                                 dist_matrix);
                    break;
                case DistanceMetricType::RMSD:
                    distance_calculator.dist_rmsd(c1, c2, this->atoms_config,
                                                  dist_matrix);
                    break;
                default:
                    throw("Invalid distance metric for FPS.");
            }
            return dist_matrix(0, 0);
        };

        // Initialize min_dists for all valid, unselected points
        for (int candidate_idx: valid_indices) {
            if (selected_indices_set.count(candidate_idx) == 0) {
                double current_min_dist = std::numeric_limits<double>::max();
                candidate_coord.row(0) = full_observation.R.row(candidate_idx);

                for (int latest_idx: selected_indices) {
                    ref_coord.row(0) = full_observation.R.row(latest_idx);
                    current_min_dist =
                        std::min(current_min_dist,
                                 compute_dist(candidate_coord, ref_coord));
                }
                min_dists_map[candidate_idx] = current_min_dist;
            }
        }

        // 2. Iteratively select the remaining FPS points.
        for (int i = 0; i < num_fps_points_to_select; ++i) {
            std::vector<std::pair<int, double>> candidate_distances;
            candidate_distances.reserve(min_dists_map.size());
            for (auto const& [idx, dist]: min_dists_map) {
                candidate_distances.emplace_back(idx, dist);
            }
            const int farthest_point_idx =
                chooseFarthestPointDeterministic(candidate_distances);

            if (farthest_point_idx != -1) {
                selected_indices.push_back(farthest_point_idx);
                selected_indices_set.insert(farthest_point_idx);
                min_dists_map.erase(farthest_point_idx);

                ref_coord.row(0) = full_observation.R.row(farthest_point_idx);

                for (auto& [candidate_idx, current_min_dist]: min_dists_map) {
                    candidate_coord.row(0) =
                        full_observation.R.row(candidate_idx);
                    current_min_dist =
                        std::min(current_min_dist,
                                 compute_dist(candidate_coord, ref_coord));
                }
            } else {
                break;
            }
        }
    }

    // 3. Build the final optimization_observation from the selected indices
    std::sort(selected_indices.begin(), selected_indices.end());
    int num_final = selected_indices.size();
    resize_subset(num_final);

    for (int i = 0; i < num_final; ++i) {
        int idx = selected_indices[i];
        copy_subset_row(i, idx);
    }

    return optimization_observation;
}

int GaussianProcessRegression::chooseFarthestPointDeterministic(
    const std::vector<std::pair<int, double>>& candidate_distances,
    double tolerance)
{
    double max_min_dist = -std::numeric_limits<double>::infinity();
    int farthest_point_idx = -1;

    for (const auto& [idx, dist]: candidate_distances) {
        if (dist > max_min_dist + tolerance) {
            max_min_dist = dist;
            farthest_point_idx = idx;
            continue;
        }

        if (std::abs(dist - max_min_dist) <= tolerance &&
            (farthest_point_idx == -1 || idx < farthest_point_idx)) {
            farthest_point_idx = idx;
        }
    }

    return farthest_point_idx;
}

/**
 * @brief Performs the numerical optimization of hyperparameters.
 *
 * This function assembles the necessary matrices from the observation subset,
 * invokes the chosen optimization algorithm, and returns the optimized
 * parameters.
 *
 * @param opt_observation The subset of data to use for optimization.
 * @return An Eigen::VectorXd containing the optimized hyperparameters.
 */
Eigen::VectorXd GaussianProcessRegression::performHyperparameterOptimization(
    const Observation& opt_observation)
{
    aux::AuxiliaryFunctionality aux_func;
    aux::Distance distance;
    Eigen::MatrixXd opt_R_matrix;
    Eigen::VectorXd opt_R_indices;
    Eigen::VectorXd opt_energy_and_gradient;
    FieldMatrixd dist;
    FieldMatrixd unit_lengthscale(1, 1);

    aux_func.assembleMatrixOfRepetitiveCoordinates(opt_observation.R,
                                                   opt_R_matrix, opt_R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(opt_observation,
                                                 opt_energy_and_gradient);

    // Get current parameters to serve as the initial guess
    Eigen::VectorXd parameters_cf = sexpat_cov_func->combineParameters();
    Eigen::VectorXd old_parameters_cf = parameters_cf;
    const double max_log_magnsigma2 = std::log(2.0);

    if (parameters_cf.size() > 0) {
        parameters_cf(0) = std::min(parameters_cf(0), max_log_magnsigma2 - 1e-3);
    }

    unit_lengthscale.setConstant(1.0);
    distance.dist_at(opt_observation.R, opt_observation.R, atoms_config,
                     unit_lengthscale, dist);
    const double range_x = dist.size() == 0 ? 0.0 : dist.maxCoeff();
    const double min_lengthscale = std::max(1e-6, range_x * 1e-3);
    if (parameters_cf.size() > 1) {
        scg_opt_settings.use_tail_lower_barrier = true;
        scg_opt_settings.tail_lower_barrier = std::log(min_lengthscale);
        const double feasible_tail_start =
            std::log(min_lengthscale * 1.05);
        parameters_cf.tail(parameters_cf.size() - 1) =
            parameters_cf.tail(parameters_cf.size() - 1)
                .array()
                .max(feasible_tail_start);
    } else {
        scg_opt_settings.use_tail_lower_barrier = false;
        scg_opt_settings.tail_lower_barrier =
            -std::numeric_limits<double>::infinity();
    }

    std::visit(
        [&](auto& opt) {
            using OptType = std::decay_t<decltype(opt)>;
            if constexpr (std::is_same_v<OptType, funcmin::SCG>) {
                opt.setAlgorithmSettings(scg_opt_settings);
            }
#ifdef USE_CERES
            else if constexpr (std::is_same_v<OptType, funcmin::Ceres>) {
                opt.setAlgorithmSettings(ceres_opt_settings);
            }
#endif
        },
        popt);

    if (this->report_level >= 2) {
        log_man << "Starting optimization with " << opt_R_matrix.rows()
                << " data points.\n";
        if (scg_opt_settings.use_tail_lower_barrier) {
            log_man << "Lengthscale lower barrier at exp("
                    << scg_opt_settings.tail_lower_barrier << ") = "
                    << std::exp(scg_opt_settings.tail_lower_barrier) << "\n";
        }
    }

    double initial_strength = 1e-4;
    double growth_factor = 1e-3;
    double current_barrier_strength =
        initial_strength +
        growth_factor * gpr::coord::numPoints(opt_observation.R);
    auto start = std::chrono::steady_clock::now();

    std::visit(
        [&](auto& _popt) {
            _popt.optimize(
                opt_R_matrix, opt_R_indices, opt_energy_and_gradient,
                parameters_cf,
                &gpr::GaussianProcessRegression::evaluateEnergyAndGradient,
                *this, current_barrier_strength);
            failedOptimizer =
                _popt.failedOptim;  // Set member flag based on result
        },
        popt);

    if (this->report_level >= 2) {
        auto elp_time = (std::chrono::steady_clock::now() - start);
        auto elp_seconds =
            std::chrono::duration_cast<std::chrono::duration<double>>(elp_time);

        log_man << "Optimization finished in: " << elp_seconds.count()
                << "s. Success: " << !failedOptimizer << "\n";
        log_man << "Parameter change norm: "
                << (old_parameters_cf - parameters_cf).norm() << "\n";
    }

    return parameters_cf;
}

/**
 * @brief Monitors hyperparameter history for oscillations and adapts the FPS
 * history size.
 *
 * If the ratio of sign flips in the recent history of hyperparameter updates
 * exceeds a threshold, it indicates instability. In response, the size of the
 * data subset for future optimizations is increased.
 *
 * @param new_parameters The latest vector of optimized hyperparameters.
 * @return bool Returns 'true' if the history size was increased (signaling a
 * need to retry), 'false' otherwise.
 */
bool GaussianProcessRegression::monitorAndAdaptHyperparameters(
    const Eigen::VectorXd& new_parameters)
{
    // 1. Store the latest hyperparameter vector and maintain history buffer
    // size.
    hyperparameter_history_.push_back(new_parameters);
    while (static_cast<int>(hyperparameter_history_.size()) > monitoring_window_ + 1) {
        hyperparameter_history_.pop_front();
    }

    // 2. Check for instability only if we have enough data and history is not
    // maxed out.
    if (static_cast<int>(hyperparameter_history_.size()) != monitoring_window_ + 1 ||
        fps_options.history >= max_history_) {
        return false;  // Not enough data or already maxed out, so no retry.
    }

    const int num_params = new_parameters.size();
    const int total_possible_flips = num_params * (monitoring_window_ - 1);
    if (total_possible_flips <= 0) {
        return false;  // Cannot compute flips, so no retry.
    }

    int sign_flips = 0;
    // Iterate through a 3-point sliding window to check for oscillations.
    for (int i = 0; i < monitoring_window_ - 1; ++i) {
        const Eigen::VectorXd& h_old = hyperparameter_history_[i];
        const Eigen::VectorXd& h_mid = hyperparameter_history_[i + 1];
        const Eigen::VectorXd& h_new = hyperparameter_history_[i + 2];

        Eigen::VectorXd delta1 = h_mid - h_old;
        Eigen::VectorXd delta2 = h_new - h_mid;

        // Check for sign flips for each hyperparameter component
        for (int j = 0; j < num_params; ++j) {
            if (delta1(j) * delta2(j) < -1e-9) {  // Using a small tolerance
                sign_flips++;
            }
        }
    }

    // 3. If instability is detected, increase the history size and signal for a
    // retry.
    double flip_ratio = static_cast<double>(sign_flips) / total_possible_flips;
    if (flip_ratio > flip_threshold_) {
        if (report_level >= 1) {
            log_man << "Hyperparameter instability detected! Flip ratio: "
                    << flip_ratio << " > " << flip_threshold_ << "\n";
        }

        int old_history = fps_options.history;
        fps_options.history =
            std::min(old_history + history_increment_, max_history_);

        if (report_level >= 1) {
            log_man << "Increasing FPS history size from " << old_history
                    << " to " << fps_options.history << "\n";
        }

        // Clear history after adjustment to start fresh monitoring on the next
        // attempt.
        hyperparameter_history_.clear();
        return true;  // Signal to retry
    }

    // No instability detected, no retry needed.
    return false;
}

/**
 * @brief Updates the GPR model's internal state using the full dataset.
 *
 * After hyperparameters are optimized, this function re-evaluates the
 * covariance matrix and its Cholesky decomposition using all available data
 * points.
 *
 * @param full_observation The complete set of observations.
 */
void GaussianProcessRegression::updateModelWithFullData(
    const Observation& full_observation)
{
    aux::AuxiliaryFunctionality aux_func;

    // Assemble matrices with the full dataset.
    aux_func.assembleMatrixOfRepetitiveCoordinates(full_observation.R, R_matrix,
                                                   R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(full_observation,
                                                 energy_and_gradient);
    ++laplace_model_revision_;
    laplace_posterior_.reset();

    // Re-decompose the covariance matrix with new hyperparameters and full data
    is_decomposed_succesfully = decomposeCovarianceMatrix(R_matrix, R_indices);

    if (!is_decomposed_succesfully) {
        if (report_level >= 1) {
            log_man << "Warning! Matrix L is not positive definite after "
                       "re-evaluation with full dataset.\n";
        }
    } else {
        refreshPosteriorWeights(energy_and_gradient);
    }

    if (this->report_level >= 2) {
        log_man << "Final model updated with " << full_observation.R.rows()
                << " data points.\n";
        log_man << "magnSigma2: " << sexpat_cov_func->getMagnSigma2() << "\n";
        log_man << "lengthScales:\n"
                << Eigen::Map<Eigen::VectorXd>(
                       sexpat_cov_func->getLengthScaleRef().data(),
                       sexpat_cov_func->getLengthScaleRef().size())
                << "\n";
    }
}

void GaussianProcessRegression::updateConfiguration(
    const AtomsConfiguration& conf_info)
{
    this->atoms_config = conf_info;

    if (sexpat_cov_func != nullptr) {
        sexpat_cov_func->setConfInfo(conf_info);
    }

    is_training_cov_matrix_evaluated = false;
    ++laplace_model_revision_;
    laplace_posterior_.reset();
}

void GaussianProcessRegression::optimizeFactorized(
    const Observation& observation)
{
    // For ARD (multiple lengthscales per pairtype), the factorized path
    // does not apply. Fall back to the SCG-based optimizer.
    if (sexpat_cov_func->getLengthScaleRef().cols() > 1) {
        optimize(observation);
        return;
    }

    aux::AuxiliaryFunctionality aux_func;
    EigenMatrix opt_R_matrix;
    Eigen::VectorXd opt_R_indices;
    Eigen::VectorXd opt_energy_and_gradient;

    // Assemble training coordinates and targets
    aux_func.assembleMatrixOfRepetitiveCoordinates(observation.R, opt_R_matrix,
                                                    opt_R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(observation,
                                                  opt_energy_and_gradient);

    // Build the noiseless covariance matrix K_XX
    EigenMatrix K_XX;
    evaluateTrainingCovarianceMatrix(opt_R_matrix, opt_R_indices, K_XX);

    // Eigendecompose K_XX
    Eigen::SelfAdjointEigenSolver<EigenMatrix> solver(K_XX);
    Eigen::VectorXd eigenvalues = solver.eigenvalues();
    EigenMatrix eigenvectors = solver.eigenvectors();

    // Use FactorizedLikelihood + NoiseGridSearch to find optimal noise
    FactorizedLikelihood fl;
    fl.setEigendecomposition(eigenvalues, eigenvectors,
                             opt_energy_and_gradient);

    NoiseGridSearch searcher;
    NoiseSearchResult result = searcher.searchGP(fl);

    // Set the optimized parameters back
    sexpat_cov_func->setMagnSigma2(result.best_prefactor);
    lik_gaussian->setSigma2(result.best_noise);

    if (this->report_level >= 2) {
        log_man << "Factorized optimization: noise=" << result.best_noise
                << " prefactor=" << result.best_prefactor
                << " NLML=" << result.best_likelihood
                << " evals=" << result.total_evaluations << "\n";
    }

    // Rebuild the model with optimal parameters using the full dataset
    updateModelWithFullData(observation);
}

void GaussianProcessRegression::buildRFFModel(
    const Observation& training_data, int D_rff)
{
    // Layered RFF predict: build the random-feature model on the
    // SCG-trained kernel hyperparameters. Per-fit cost O(N D D_rff +
    // D_rff^3), per-predict cost O(D_rff D) -- constant in N. The
    // LAPLACE_SLICE arm's INLA-Delta variance is unchanged; only the
    // predict-mean cost path is replaced. Caller is expected to call
    // this after optimize() so magnSigma2 / lengthScale are set, and
    // before the first calculatePotentialRFF.
    // ChemGP-tuned BLR noise: noise_e = 1e-6, noise_g = 1e-4 (per
    // crates/chemgp-core/src/predict.rs build_pred_model defaults).
    // The C++ GPR's sigma2 / jitter_sigma2 are tuned for the exact-GP
    // Cholesky (typically sigma2 ~ 1e-7, jitter ~ 1e-6) which is too
    // tight for the RFF BLR -- the Bayesian posterior mean overfits
    // the random features and produces noisy gradient predictions
    // that the dimer's curvature finite-difference step turns into
    // NaN. Floor the noise at the ChemGP-validated values; if the
    // GP's own noise estimate is larger (rare), use that.
    constexpr double kRFFNoiseEFloor = 1e-6;
    constexpr double kRFFNoiseGFloor = 1e-4;
    const double rff_noise_e = std::max(sigma2, kRFFNoiseEFloor);
    const double rff_noise_g = std::max(jitter_sigma2, kRFFNoiseGFloor);
    rff_model_.build(*sexpat_cov_func, atoms_config, training_data, D_rff,
                     rff_noise_e, rff_noise_g);
    rff_features_ = D_rff;
}

void GaussianProcessRegression::calculatePotentialRFF(Observation& image1)
{
    // Pass-through: RFFModel writes the predict mean (energy +
    // gradient) into image1.E / image1.G via Bayesian linear
    // regression in the random-feature space. Bumps the GP's call
    // counter to keep diagnostic parity with the exact-GP predict.
    rff_model_.calculatePotential(image1);
    ++num_of_potential_calls;
}

void GaussianProcessRegression::calculateVarianceRFF(Observation& image1)
{
    // Pass-through: RFFModel writes the BLR predictive variance into
    // image1.E / image1.G. For the LAPLACE_SLICE + INLA-Delta arm the
    // dispatch routes variance through calculateVarianceLaplaceDelta
    // instead (calibrated hyperparameter posterior) and only uses the
    // RFF variance on the bare-GP arm. Kept for completeness so the
    // RFF path is self-contained.
    rff_model_.calculateVariance(image1);
}

} /* namespace gpr */
