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

#include "BayesianModelAveraging.h"
#include "FactorizedLikelihood.h"
#include "LaplaceINLA.h"
#include "NoiseGridSearch.h"
#include "../linalg/hodlr/HodlrFactor.h"
#include "../linalg/nystrom/NystromFactor.h"
#include "laplace/HodlrCurvatureProbe.h"
#include "laplace/ScopedKernelState.h"
#include "laplace/SteinVariational.h"
#include "gpr/Enums.h"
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

constexpr int kInlaAnchorNodesPerDimension = 7;
constexpr double kInlaMaxLogMagnSigma2 = 0.6931471805599453 - 1e-3;
constexpr double kInlaDuplicateTolerance = 1e-12;
constexpr int kGprHodlrLeafSize = 64;
constexpr int kGprHodlrMaxRank = 120;
constexpr double kGprHodlrAcaTolerance = 1e-12;
constexpr double kGprHodlrPosteriorResidualTolerance = 1e-6;
constexpr Eigen::Index kDistributedExactHessianConsistencyLimit = 1024;

bool factoriseGprHodlr(gpr::linalg::hodlr::HodlrFactor& factor,
                       const EigenMatrix& kernel)
{
    return factor.factoriseDense(kernel, kGprHodlrLeafSize,
                                 kGprHodlrMaxRank,
                                 kGprHodlrAcaTolerance);
}

struct LocalNystromApproximation {
    Eigen::VectorXd alpha;
    EigenMatrix invC;
    double log_det = std::numeric_limits<double>::quiet_NaN();
    double y_dot_alpha = std::numeric_limits<double>::quiet_NaN();
    std::unique_ptr<gpr::linalg::nystrom::NystromFactor> factor;
    bool ok = false;
};

std::size_t chooseLocalNystromRank(const int requested_rank,
                                   const Eigen::Index n)
{
    if (n <= 0) return 0;
    std::size_t m =
        requested_rank > 0
            ? static_cast<std::size_t>(requested_rank)
            : std::min<std::size_t>(64, static_cast<std::size_t>(n) / 2);
    m = std::min(m, static_cast<std::size_t>(n));
    return m;
}

LocalNystromApproximation factoriseLocalNystromApproximation(
    const EigenMatrix& C_local, const EigenMatrix& x,
    const Eigen::VectorXd& y, const double likelihood_sigma2,
    const double jitter_sigma2, const int requested_rank,
    const bool build_inverse)
{
    LocalNystromApproximation out;
    const Eigen::Index n = C_local.rows();
    if (n <= 0 || C_local.cols() != n || x.rows() != n || y.rows() != n) {
        return out;
    }

    const std::size_t m = chooseLocalNystromRank(requested_rank, n);
    if (m == 0) return out;

    const auto idx = gpr::linalg::nystrom::farthestPointSample(x, m);
    if (idx.size() != m) return out;

    const double sigma2_in_C = likelihood_sigma2 + jitter_sigma2;
    EigenMatrix K_mm(static_cast<Eigen::Index>(m),
                     static_cast<Eigen::Index>(m));
    EigenMatrix K_nm(n, static_cast<Eigen::Index>(m));
    for (std::size_t j = 0; j < m; ++j) {
        const Eigen::Index col_idx = static_cast<Eigen::Index>(idx[j]);
        K_nm.col(static_cast<Eigen::Index>(j)) = C_local.col(col_idx);
        for (std::size_t i = 0; i < m; ++i) {
            K_mm(static_cast<Eigen::Index>(i),
                 static_cast<Eigen::Index>(j)) =
                C_local(static_cast<Eigen::Index>(idx[i]), col_idx);
        }
    }
    for (std::size_t j = 0; j < m; ++j) {
        K_mm(static_cast<Eigen::Index>(j),
             static_cast<Eigen::Index>(j)) -= sigma2_in_C;
        K_nm(static_cast<Eigen::Index>(idx[j]),
             static_cast<Eigen::Index>(j)) -= sigma2_in_C;
    }

    {
        Eigen::LLT<EigenMatrix> trial(K_mm);
        if (trial.info() != Eigen::Success) {
            const double k_mm_jitter =
                std::max(1e-10,
                         1e-8 * K_mm.norm() / static_cast<double>(m));
            K_mm.diagonal().array() += k_mm_jitter;
        }
    }

    const double k_nm_fro2 = K_nm.squaredNorm();
    const double sigma2_floor =
        std::max(1e-12, 1e-8 * k_nm_fro2 / static_cast<double>(m));
    const double sigma2 = std::max(sigma2_in_C, sigma2_floor);

    auto factor =
        std::make_unique<gpr::linalg::nystrom::NystromFactor>();
    if (!factor->factorise(K_nm, K_mm, sigma2, m)) return out;

    try {
        out.alpha = factor->solve(y);
        out.log_det = factor->log_det();
        out.y_dot_alpha = y.dot(out.alpha);
        if (build_inverse) {
            out.invC = factor->solve_mat(EigenMatrix::Identity(n, n));
        }
    } catch (const std::exception&) {
        return LocalNystromApproximation{};
    }

    if (!out.alpha.allFinite() || !std::isfinite(out.log_det) ||
        !std::isfinite(out.y_dot_alpha) ||
        (build_inverse && !out.invC.allFinite())) {
        return LocalNystromApproximation{};
    }
    out.factor = std::move(factor);
    out.ok = true;
    return out;
}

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

bool projectObservedInformationToSpd(Eigen::MatrixXd& H)
{
    if (H.rows() == 0 || H.rows() != H.cols() || !H.allFinite()) {
        return false;
    }
    H = 0.5 * (H + H.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(H);
    if (solver.info() != Eigen::Success) return false;
    Eigen::VectorXd lambda = solver.eigenvalues();
    const double lambda_max = lambda.maxCoeff();
    if (!(lambda_max > 0.0) || !std::isfinite(lambda_max)) return false;
    const double floor = std::max(lambda_max * 1.0e-6, 1.0e-8);
    for (Eigen::Index i = 0; i < lambda.size(); ++i) {
        lambda(i) = std::max(lambda(i), floor);
    }
    H = solver.eigenvectors() * lambda.asDiagonal() *
        solver.eigenvectors().transpose();
    return H.allFinite();
}

std::vector<double> inlaClenshawCurtisLogNodes(double lower, double upper)
{
    if (!std::isfinite(lower) || !std::isfinite(upper)) return {};
    if (upper < lower) std::swap(lower, upper);
    if (std::abs(upper - lower) <= kInlaDuplicateTolerance) return {lower};

    const double center = 0.5 * (lower + upper);
    const double radius = 0.5 * (upper - lower);
    const double pi = std::acos(-1.0);
    std::vector<double> nodes;
    nodes.reserve(kInlaAnchorNodesPerDimension);
    for (int i = 0; i < kInlaAnchorNodesPerDimension; ++i) {
        const double z =
            std::cos(pi * static_cast<double>(i) /
                     static_cast<double>(kInlaAnchorNodesPerDimension - 1));
        nodes.push_back(center + radius * z);
    }
    std::sort(nodes.begin(), nodes.end());
    nodes.erase(
        std::unique(nodes.begin(), nodes.end(),
                    [](double a, double b) {
                        return std::abs(a - b) <= kInlaDuplicateTolerance;
                    }),
        nodes.end());
    return nodes;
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

void inlaAddUniqueTheta(std::vector<Eigen::VectorXd>& candidates,
                        const Eigen::VectorXd& theta)
{
    if (!theta.allFinite()) return;
    for (const auto& existing: candidates) {
        if (existing.size() == theta.size() &&
            (existing - theta).cwiseAbs().maxCoeff() <
                kInlaDuplicateTolerance) {
            return;
        }
    }
    candidates.push_back(theta);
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

class ScopedApproxModeOverride {
public:
    ScopedApproxModeOverride(ApproxMode& mode_ref, ApproxMode replacement)
        : mode_ref_(mode_ref), saved_(mode_ref)
    {
        mode_ref_ = replacement;
    }

    ~ScopedApproxModeOverride() { mode_ref_ = saved_; }

    ScopedApproxModeOverride(const ScopedApproxModeOverride&) = delete;
    ScopedApproxModeOverride& operator=(const ScopedApproxModeOverride&) =
        delete;

private:
    ApproxMode& mode_ref_;
    ApproxMode saved_;
};

}  // namespace

struct GaussianProcessRegression::LaplacePosteriorSignature {
    ApproxMode approx_mode = ApproxMode::NONE;
    int nystrom_rank = 0;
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
        return approx_mode == other.approx_mode &&
               nystrom_rank == other.nystrom_rank &&
               mpi_rank == other.mpi_rank && mpi_size == other.mpi_size &&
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
    const Eigen::VectorXd theta_cov = sexpat_cov_func->combineParameters();
    const double noise = likelihoodNoiseVariance();
    if (theta_cov.size() == 0 || !(noise > 0.0)) return theta_cov;

    Eigen::VectorXd theta(theta_cov.size() + 1);
    theta.head(theta_cov.size()) = theta_cov;
    theta(theta.size() - 1) = std::log(noise);
    return theta;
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

        norm_inv = distr_func.normalCDFInverse(0.75, 0., range_x / 3.);
        sexpat_cov_func->getLengthScaleRef().resize(1, conf_info.n_pt);
        sexpat_cov_func->getLengthScaleRef().setConstant(norm_inv);
    }

    if (update_sqrt_prior_param) {
        prior_parameters = sexpat_cov_func->getPriorParametersSqrtt();
        prior_parameters.setS2(std::max(1., (range_y / 3.) * (range_y / 3.)));
        sexpat_cov_func->setPriorParametersSqrtt(prior_parameters);
    }

    prior_parameters = sexpat_cov_func->getPriorParametersGaussian();
    prior_parameters.setS2(std::max(1., (range_x / 3.) * (range_x / 3.)));
    sexpat_cov_func->setPriorParametersGaussian(prior_parameters);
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

void GaussianProcessRegression::calculateVarianceLocal(
    Observation& image1,
    const gpr::linalg::hodlr::HodlrFactor& hodlr_local)
{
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
    const EigenMatrix KK_factor_basis =
        hasTrainingPermutation() ? permuteTrainingRows(KK) : KK;
    const EigenMatrix Kinv_KK = hodlr_local.solve_mat(KK_factor_basis);
    const Eigen::RowVectorXd diag_reduction =
        (KK_factor_basis.array() * Kinv_KK.array()).colwise().sum();
    const Eigen::VectorXd VarEG_R = V - diag_reduction.transpose();

    const Index_t D = image1.R.cols();
    image1.E.resize(1, n);
    image1.E = Eigen::Map<const Eigen::RowVectorXd>(VarEG_R.data(), n);
    image1.G.resize(n, D);
    image1.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                              Eigen::Dynamic, Eigen::ColMajor>>(
        VarEG_R.data() + n, n, D);
}

void GaussianProcessRegression::calculateVarianceLocal(
    Observation& image1,
    const gpr::linalg::nystrom::NystromFactor& nystrom_local)
{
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
    const EigenMatrix Kinv_KK = nystrom_local.solve_mat(KK);
    const Eigen::RowVectorXd diag_reduction =
        (KK.array() * Kinv_KK.array()).colwise().sum();
    const Eigen::VectorXd VarEG_R = V - diag_reduction.transpose();

    const Index_t D = image1.R.cols();
    image1.E.resize(1, n);
    image1.E = Eigen::Map<const Eigen::RowVectorXd>(VarEG_R.data(), n);
    image1.G.resize(n, D);
    image1.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                              Eigen::Dynamic, Eigen::ColMajor>>(
        VarEG_R.data() + n, n, D);
}

GaussianProcessRegression::LaplacePosteriorSignature
GaussianProcessRegression::currentLaplacePosteriorSignature() const
{
    LaplacePosteriorSignature signature;
    signature.approx_mode = approx_mode_;
    signature.nystrom_rank = nystrom_rank_;
    signature.theta_includes_likelihood_noise =
        theta_includes_likelihood_noise_;
    signature.sigma2_value = sigma2;
    signature.likelihood_sigma2 =
        lik_gaussian ? lik_gaussian->getSigma2() : 0.0;
    signature.jitter_sigma2_value = jitter_sigma2;
    signature.theta_star = packInlaHyperparameters();
    signature.const_parameters =
        const_cov_fun ? const_cov_fun->combineParameters() : Eigen::VectorXd{};
    signature.lik_parameters =
        lik_gaussian ? lik_gaussian->combineParameters() : Eigen::VectorXd{};
    if (sexpat_cov_func) {
        signature.sexpat_gaussian_prior =
            priorParametersVector(sexpat_cov_func->getPriorParametersGaussian());
        signature.sexpat_sqrtt_prior =
            priorParametersVector(sexpat_cov_func->getPriorParametersSqrtt());
    }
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

#ifdef GPR_LINALG_SCALAPACK
    int mpi_init = 0;
    MPI_Initialized(&mpi_init);
    if (mpi_init) {
        MPI_Comm_rank(MPI_COMM_WORLD, &signature.mpi_rank);
        MPI_Comm_size(MPI_COMM_WORLD, &signature.mpi_size);
    }
#endif

    return signature;
}

bool GaussianProcessRegression::ensureLaplacePosterior()
{
    const LaplacePosteriorSignature signature =
        currentLaplacePosteriorSignature();
    if (signature.theta_star.size() == 0 ||
        signature.R_matrix_snapshot.size() == 0 ||
        signature.y_train.size() == 0) {
        laplace_posterior_.reset();
        return false;
    }

    if (laplace_posterior_ && laplace_posterior_->valid &&
        laplace_posterior_->signature.matches(signature)) {
        return true;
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
    LaplacePosteriorFactor& factor)
{
    factor.valid = false;
    factor.weight = 0.0;
    factor.phi = std::numeric_limits<double>::infinity();
    factor.y_dot_alpha = 0.0;
    factor.alpha.resize(0);
    factor.L.resize(0, 0);
    factor.hodlr.reset();
    factor.nystrom.reset();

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
    evaluateTrainingCovarianceMatrix(R_matrix, R_indices, C_local,
                                     /*serial_per_rank=*/true);
    if (jitter_sigma2 > 0.0) {
        C_local.diagonal().array() += jitter_sigma2;
    }

    double e_prior = 0.0;
    if (const_cov_fun) e_prior -= const_cov_fun->calculateLogPrior();
    if (sexpat_cov_func) e_prior -= sexpat_cov_func->calculateLogPrior();
    if (lik_gaussian) e_prior -= lik_gaussian->evaluateLogPrior();

    const bool use_hodlr_factor =
        approx_mode_ == ApproxMode::HODLR &&
        uncertainty_mode_ != UncertaintyMode::LAPLACE;

    if (use_hodlr_factor) {
        EigenMatrix C_hodlr = C_local;
        Eigen::VectorXd y_hodlr = signature.y_train;
        if (hasTrainingPermutation()) {
            C_hodlr = gpr::permuteSymmetricMatrix(C_hodlr,
                                                  training_permutation_);
            y_hodlr = permuteTrainingVector(y_hodlr);
        }

        auto hodlr = std::make_unique<gpr::linalg::hodlr::HodlrFactor>();
        if (factoriseGprHodlr(*hodlr, C_hodlr)) {
            Eigen::VectorXd alpha_hodlr = hodlr->solve(y_hodlr);
            const double residual =
                (C_hodlr * alpha_hodlr - y_hodlr).norm() /
                std::max(1.0, y_hodlr.norm());
            if (std::isfinite(residual) &&
                residual <= kGprHodlrPosteriorResidualTolerance) {
                factor.alpha = hasTrainingPermutation()
                                   ? unpermuteTrainingVector(alpha_hodlr)
                                   : alpha_hodlr;
                factor.y_dot_alpha = y_hodlr.dot(alpha_hodlr);
                factor.phi =
                    0.5 * (static_cast<double>(signature.y_train.size()) *
                               std::log(2.0 * M_PI) +
                           hodlr->log_det() + factor.y_dot_alpha) +
                    e_prior;
                if (std::isfinite(factor.phi) &&
                    std::isfinite(factor.y_dot_alpha)) {
                    factor.hodlr = std::move(hodlr);
                    factor.valid = true;
                    return true;
                }
            }
        }
    }

    if (signature.approx_mode == ApproxMode::NYSTROM) {
        LocalNystromApproximation nystrom =
            factoriseLocalNystromApproximation(
                C_local, R_matrix, signature.y_train,
                signature.likelihood_sigma2,
                signature.jitter_sigma2_value, signature.nystrom_rank,
                /*build_inverse=*/false);
        if (!nystrom.ok) return false;

        factor.alpha = std::move(nystrom.alpha);
        factor.y_dot_alpha = nystrom.y_dot_alpha;
        factor.phi =
            0.5 * (static_cast<double>(signature.y_train.size()) *
                       std::log(2.0 * M_PI) +
                   nystrom.log_det + factor.y_dot_alpha) +
            e_prior;
        if (!std::isfinite(factor.phi) ||
            !std::isfinite(factor.y_dot_alpha)) {
            return false;
        }
        factor.nystrom = std::move(nystrom.factor);
        factor.valid = true;
        return true;
    }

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

    std::vector<double> phi_buf(K, std::numeric_limits<double>::infinity());
    std::vector<int> valid_buf(K, 0);

    for (int k = signature.mpi_rank; k < K; k += signature.mpi_size) {
        auto& factor = state.factors[static_cast<std::size_t>(k)];
        if (!buildRankOwnedPosteriorFactor(signature, factor)) continue;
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

    if (!usesRankOwnedMixturePosterior()) {
        if (!decomposeCovarianceMatrix(R_matrix, R_indices)) return false;
        refreshPosteriorWeights(signature.y_train);
    }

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
    if (owned_factor_mean_vectors != nullptr) {
        owned_factor_mean_vectors->assign(
            state.factors.size(), Eigen::VectorXd::Zero(R_mod.rows()));
    }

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
            if (owned_factor_mean_vectors != nullptr) {
                (*owned_factor_mean_vectors)[factor_idx]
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
        const_cov_fun->calculateCovarianceMatrix(x1_loc_0, x2_loc_0,
                                                 C_temp);
        for (std::size_t k = 0; k < state.factors.size(); ++k) {
            const auto& factor = state.factors[k];
            if (!factor.owned || !factor.valid || !(factor.weight > 0.0)) {
                continue;
            }
            if (!add_block_contribution(factor, k, 0, 0, C_temp,
                                        /*transpose_field=*/false)) {
                return false;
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

                SexpatCF::CrossBlockGeometry block_geometry;
                if (!sexpat_cov_func->buildCrossBlockGeometry(
                        x_left, x_right, derivative_options, dim_left,
                        dim_right, block_geometry)) {
                    return false;
                }
                for (std::size_t k = 0; k < state.factors.size(); ++k) {
                    const auto& factor = state.factors[k];
                    if (!factor.owned || !factor.valid ||
                        !(factor.weight > 0.0)) {
                        continue;
                    }

                    if (!sexpat_cov_func->evaluateCrossBlockGeometry(
                            block_geometry, factor.theta, C_temp)) {
                        return false;
                    }
                    if (!add_block_contribution(factor, k, row_val, col_val,
                                                C_temp, transpose_field)) {
                        return false;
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
        if (local_mean.size() > std::numeric_limits<int>::max()) {
            return false;
        }
        MPI_Allreduce(MPI_IN_PLACE, local_mean.data(),
                      static_cast<int>(local_mean.size()), MPI_DOUBLE,
                      MPI_SUM, MPI_COMM_WORLD);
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

    auto allreduce_sum = [&](FieldMatrixd& values) -> bool {
#ifdef GPR_LINALG_SCALAPACK
        if (state.signature.mpi_size > 1) {
            if (values.size() > std::numeric_limits<int>::max()) return false;
            MPI_Allreduce(MPI_IN_PLACE, values.data(),
                          static_cast<int>(values.size()), MPI_DOUBLE,
                          MPI_SUM, MPI_COMM_WORLD);
        }
#endif
        return true;
    };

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
            if (factor.hodlr) {
                calculateVarianceLocal(scratch_var, *factor.hodlr);
            } else if (factor.nystrom) {
                calculateVarianceLocal(scratch_var, *factor.nystrom);
            } else {
                calculateVarianceLocal(scratch_var, factor.L);
            }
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
            variance_out->E.noalias() +=
                factor.weight * (scratch_var.E + dE.cwiseProduct(dE));
            variance_out->G.noalias() +=
                factor.weight * (scratch_var.G + dG.cwiseProduct(dG));
        }

        if (!allreduce_sum(variance_out->E) ||
            !allreduce_sum(variance_out->G)) {
            return false;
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
    const bool force_exact_laplace = approx_mode_ == ApproxMode::HODLR;
    std::unique_ptr<ScopedApproxModeOverride> approx_guard;
    if (force_exact_laplace) {
        approx_guard = std::make_unique<ScopedApproxModeOverride>(
            approx_mode_, ApproxMode::NONE);
    }

    if (!ensureLaplacePosterior()) {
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
    if (!calculateLaplacePosteriorMoments(*laplace_posterior_, image1,
                                          mean_out, &variance_out)) {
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
        EigenMatrix Ktemp_const;
        applyCovarianceFunction(x, x_ind, uDdim, *const_cov_fun, Ktemp_const,
                                /*do_reduce=*/false, /*serial_per_rank=*/true);
        applyCovarianceFunction(x, x_ind, uDdim, *sexpat_cov_func, Ktemp,
                                /*do_reduce=*/false, /*serial_per_rank=*/true);
        cov_matrix.noalias() += Ktemp_const;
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
        EigenMatrix Ktemp_const;
        applyCovarianceFunction(x, x_ind, uDdim, *const_cov_fun, Ktemp_const,
                                false /* no reduce */);
        applyCovarianceFunction(x, x_ind, uDdim, *sexpat_cov_func, Ktemp,
                                false /* no reduce */);

        // Accumulate both partial results into the rank-local dense buffer.
        cov_matrix.noalias() += Ktemp_const;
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
    // Non-MPI path: sequential, same as before
    applyCovarianceFunction(x, x_ind, uDdim, *const_cov_fun, Ktemp);
    cov_matrix.noalias() += Ktemp;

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

    applyCrossCovarianceFunction(x1, x2, x1_ind, uDdim, x2_ind, uDdim2,
                                 *const_cov_fun, Ktemp, do_reduce);
    C.noalias() += Ktemp;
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
            applyCrossCovarianceFunction(x_tile_i, x_tile_j, tile_ind1,
                                         tile_uDdim1, tile_ind2, tile_uDdim2,
                                         *const_cov_fun, tile_temp, false);
            tile_cov.noalias() += tile_temp;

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
    if (jitter_sigma2 > 0.0) C_local.diagonal().array() += jitter_sigma2;
    Eigen::VectorXd uDdim_local;
    extractUniqueIndices(x_ind, uDdim_local);

    // Approx-mode branch: HODLR or NYSTROM replaces the dense Eigen LLT
    // with a structured low-rank factor. The math layer (NLML formula,
    // gradient closed form) is unchanged; only the O(n^3) dense
    // Cholesky + O(n^3) explicit inverse get cheaper:
    //
    //   HODLR:    O(n log^2 n) factor + O(n^2 log n) inverse-via-solve_mat.
    //   NYSTROM:  O(n m^2 + m^3) factor + O(n^2 m) inverse-via-solve_mat.
    //
    // Factorisation, solve, and log_det all happen below on a stack-
    // local factor; the dense path is unchanged when approx_mode_ ==
    // NONE.
    Eigen::VectorXd alpha_local;
    EigenMatrix invC;
    double log_det = 0.0;
    bool factorise_ok = true;

    if (approx_mode_ == ApproxMode::NYSTROM) {
        const LocalNystromApproximation nystrom =
            factoriseLocalNystromApproximation(
                C_local, x, y, lik_gaussian ? lik_gaussian->getSigma2() : 0.0,
                jitter_sigma2, nystrom_rank_,
                /*build_inverse=*/true);
        if (!nystrom.ok) {
            factorise_ok = false;
        } else {
            alpha_local = nystrom.alpha;
            log_det = nystrom.log_det;
            invC = nystrom.invC;
        }
    } else if (approx_mode_ == ApproxMode::HODLR) {
        gpr::linalg::hodlr::HodlrFactor hodlr;
        // Defaults match the HodlrBackendTest fixture: leaf=64,
        // max_rank=120, tol=1e-12 keep ||K_HODLR - K||_F / ||K||_F
        // below 1e-7 on the (n_obs * (D+1)) stacked GP-with-derivatives
        // kernel for PET-MAD-style training data.
        if (!factoriseGprHodlr(hodlr, C_local)) {
            factorise_ok = false;
        } else {
            alpha_local = hodlr.solve(y);
            log_det = hodlr.log_det();
            invC = hodlr.solve_mat(EigenMatrix::Identity(n, n));
        }
    } else {
        Eigen::LLT<EigenMatrix> llt(C_local);
        if (llt.info() != Eigen::Success) {
            factorise_ok = false;
        } else {
            const EigenMatrix L_local = llt.matrixL();
            const Eigen::VectorXd b_local =
                L_local.triangularView<Eigen::Lower>().solve(y);
            alpha_local =
                L_local.triangularView<Eigen::Lower>().adjoint().solve(b_local);
            log_det = 2.0 * L_local.diagonal().array().log().sum();
            // invC = L^{-T} L^{-1}; cf. gpr/linalg/EigenBackend.h.
            const EigenMatrix L_inv =
                L_local.triangularView<Eigen::Lower>().solve(
                    EigenMatrix::Identity(n, n));
            invC.noalias() = L_inv.transpose() * L_inv;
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

    // log marginal likelihood: 0.5 [n log(2 pi) + log_det + y^T alpha]
    //                          - log p(theta).
    const double e_data =
        0.5 * (static_cast<double>(n) * std::log(2.0 * M_PI) + log_det
               + y.dot(alpha_local));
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
    // using local alpha + invC computed above (dense path: invC from
    // the explicit Eigen-backend formula L^{-T} L^{-1}; HODLR path:
    // invC from solve_mat(I) which costs O(n^2 log n) instead of
    // O(n^3)).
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
    //
    // HODLR short-circuit (non-SCALAPACK only): when approx_mode_ == HODLR
    // and decomposeCovarianceMatrix populated hodlr_factor_, both alpha
    // and invC are computed via HodlrFactor instead of dense back-solve
    // and dense cholesky_inverse. The dense L is still in scope for the
    // predict path but is bypassed here:
    //
    //   alpha_HODLR = HodlrFactor::solve(P y) = K_perm^{-1} (P y)
    //   invC_HODLR  = HodlrFactor::solve_mat(I) = K_perm^{-1}
    //
    // Math is invariant: alpha_HODLR == back_solve(L, b) up to ACA tol;
    // invC_HODLR == cholesky_inverse(L) up to ACA tol. The reciprocal
    // tol budget is set by the SCG tolerance_func/tolerance_sol; on the
    // PETMAD-style fixture HODLR ACA tol=1e-12 yields ||grad delta||
    // below 1e-4 (validated in HodlrSCGOracleTest).
    //
    // Cost split (n = n_obs * (D+1)):
    //   dense  : back_solve O(n^2)        + cholesky_inverse O(n^3).
    //   HODLR  : solve      O(n r log n)  + solve_mat(I)     O(n^2 r log n).
    //
    // For PETMAD n=430 with achieved ACA rank r~30, the inverse becomes
    // ~14x cheaper; net SCG inner-iter wall drop dominated by the cube
    // -> n^2 r factor on the inverse term.
    const auto alpha_start = std::chrono::steady_clock::now();
#ifdef GPR_LINALG_SCALAPACK
    const bool use_hodlr_solve = false;
#else
    const bool use_hodlr_solve =
        (approx_mode_ == ApproxMode::HODLR) && hodlr_factor_.factorised() &&
        hodlr_factor_.n() == static_cast<int>(L.rows());
#endif
    if (use_hodlr_solve) {
        // HodlrFactor::solve operates in the PERMUTED basis (factoriseDense
        // was fed the permuted C). Feed it the permuted y (== L*b after
        // calculateMeanPrediction): solve(b) is wrong here; we need to
        // solve against the permuted RHS. b is L^{-1} (P y), so the
        // direct permuted RHS is (P y) = L b. Simpler: rederive from y
        // through permuteTrainingVector to avoid an extra matmul.
        alpha = hodlr_factor_.solve(permuteTrainingVector(y));
    } else {
        alpha = linalg::back_solve(L, b);
    }
    const double alpha_seconds =
        profile_gradient_split ? reduce_max_seconds(elapsed_seconds(alpha_start))
                               : 0.0;

#ifdef GPR_LINALG_SCALAPACK
    const double inverse_seconds = 0.0;
#else
    if (use_hodlr_solve) {
        invC = hodlr_factor_.solve_mat(EigenMatrix::Identity(L.rows(), L.cols()));
    } else {
        invC = linalg::cholesky_inverse(L);
    }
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
        approx_mode_ != ApproxMode::HODLR &&
        linalg::ScalapackState::instance().nprocs() > 1;
#else
    const bool use_solve_based_trace = false;
#endif

    const double prior_curvature =
        -sexpat_cov_func->calculateDirectionalLogPriorCurvature(direction);

    // approx_mode_ == HODLR routes the four K^{-1} applications below
    // (one solve_mat on the symmetric D, one trace on the symmetric E,
    // one vector solve for K^{-1} v, and one solve for the alpha
    // initialisation) through a stack-local hierarchical factor.
    // Same SCALAPACK guard as assembleExactHessian: nprocs > 1 stays
    // on the dense pdpotrf path.
    const bool direction_has_likelihood_noise =
        direction.size() > covarianceParameterCount() &&
        std::abs(direction(direction.size() - 1)) > 0.0;
    if (approx_mode_ == ApproxMode::HODLR && !use_solve_based_trace &&
        !direction_has_likelihood_noise) {
        // Reuse the cached jittered K when the Eigen backend put it
        // there; rebuild from the kernel only when the SCALAPACK path
        // dropped C to (0, 0). Same rationale as the assembleExact-
        // Hessian site: serial_per_rank=true keeps the kernel
        // assembly off the BLACS collective.
        const EigenMatrix* K_for_hodlr = nullptr;
        EigenMatrix C_local;
        if (C.size() != 0 && C.rows() == R_matrix.rows()) {
            K_for_hodlr = &C;
        } else {
            evaluateTrainingCovarianceMatrix(x, x_ind, C_local,
                                             /*serial_per_rank=*/true);
            if (hasTrainingPermutation()) {
                C_local = gpr::permuteSymmetricMatrix(C_local,
                                                      training_permutation_);
            }
            if (jitter_sigma2 > 0.0) {
                C_local.diagonal().array() += jitter_sigma2;
            }
            K_for_hodlr = &C_local;
        }
        gpr::linalg::hodlr::HodlrFactor hodlr;
        if (factoriseGprHodlr(hodlr, *K_for_hodlr)) {
            const Eigen::VectorXd alpha_h =
                hodlr.solve(permuteTrainingVector(y));
            const double curv = laplace::directionalCurvatureViaHodlr(
                hodlr, alpha_h, first, second, prior_curvature);
            if (!std::isfinite(curv)) return false;
            curvature = curv;
            return true;
        }
        return false;
    }

    if (approx_mode_ == ApproxMode::HODLR) return false;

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

bool GaussianProcessRegression::assembleNystromHessianFiniteDifference(
    const Eigen::VectorXd& x_ind, const EigenMatrix& x,
    const Eigen::VectorXd& y, int n_hyperparameters, Eigen::MatrixXd& H)
{
    const int p = n_hyperparameters;
    H = Eigen::MatrixXd::Constant(p, p,
                                  std::numeric_limits<double>::quiet_NaN());
    if (p <= 0 || sexpat_cov_func == nullptr || y.rows() != x.rows()) {
        return false;
    }

    laplace::ScopedKernelState guard(*sexpat_cov_func, sigma2,
                                     lik_gaussian.get());
    const Eigen::VectorXd theta0 = packInlaHyperparameters();
    if (theta0.size() != p || !theta0.allFinite()) return false;

    const double f0 = evaluateEnergyLocalOnly(theta0, x, x_ind, y);
    if (!std::isfinite(f0)) return false;

    Eigen::VectorXd h(p);
    for (int i = 0; i < p; ++i) {
        h(i) = 1.0e-4 * std::max(1.0, std::abs(theta0(i)));
    }

    for (int i = 0; i < p; ++i) {
        Eigen::VectorXd plus = theta0;
        Eigen::VectorXd minus = theta0;
        plus(i) += h(i);
        minus(i) -= h(i);
        const double f_plus = evaluateEnergyLocalOnly(plus, x, x_ind, y);
        const double f_minus = evaluateEnergyLocalOnly(minus, x, x_ind, y);
        if (!std::isfinite(f_plus) || !std::isfinite(f_minus)) return false;
        H(i, i) = (f_plus - 2.0 * f0 + f_minus) / (h(i) * h(i));
    }

    for (int i = 0; i < p; ++i) {
        for (int j = i + 1; j < p; ++j) {
            Eigen::VectorXd pp = theta0;
            Eigen::VectorXd pm = theta0;
            Eigen::VectorXd mp = theta0;
            Eigen::VectorXd mm = theta0;
            pp(i) += h(i);
            pp(j) += h(j);
            pm(i) += h(i);
            pm(j) -= h(j);
            mp(i) -= h(i);
            mp(j) += h(j);
            mm(i) -= h(i);
            mm(j) -= h(j);
            const double f_pp = evaluateEnergyLocalOnly(pp, x, x_ind, y);
            const double f_pm = evaluateEnergyLocalOnly(pm, x, x_ind, y);
            const double f_mp = evaluateEnergyLocalOnly(mp, x, x_ind, y);
            const double f_mm = evaluateEnergyLocalOnly(mm, x, x_ind, y);
            if (!std::isfinite(f_pp) || !std::isfinite(f_pm) ||
                !std::isfinite(f_mp) || !std::isfinite(f_mm)) {
                return false;
            }
            const double hij =
                (f_pp - f_pm - f_mp + f_mm) / (4.0 * h(i) * h(j));
            H(i, j) = hij;
            H(j, i) = hij;
        }
    }

    H = 0.5 * (H + H.transpose());
    return H.allFinite();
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

    // Two-artifact build when approx_mode_ == HODLR: dense L is still
    // assembled so all downstream consumers keep working
    // (calculatePotential, calculateVariance, TCovSecondOrder,
    //  evaluateDirectionalCurvature, assembleExactHessian, StudentT). The
    // HODLR factor is the SECOND artifact, and it short-circuits the
    // O(n^3) cholesky_inverse(L) call inside evaluateGradient with an
    // O(n^2 r log(n/leaf)) HodlrFactor::solve_mat(Identity) instead.
    //
    // HODLR factor settings mirror the
    // HodlrSVGDOracle defaults; validated end-to-end in
    // tests/gpr/ml/laplace/HodlrSVGDOracleTest.cpp and tests/gpr/linalg/
    // HodlrBackendTest.cpp.
    //
    // If HODLR factorise fails (numerical rank exceeds max_rank, or any
    // leaf LLT is singular), approx_mode_ silently falls back to NONE for
    // this evaluator call: the dense L below carries the SCG iterate and
    // evaluateGradient sees hodlr_factor_.factorised() == false, taking
    // the dense cholesky_inverse(L) path. No state mutation outside the
    // factor object.
    if (linalg::cholesky(C, L)) {
        if (approx_mode_ == ApproxMode::HODLR) {
            (void)factoriseGprHodlr(hodlr_factor_, C);
        }
        return true;
    }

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
        if (linalg::cholesky(C, L)) {
            if (approx_mode_ == ApproxMode::HODLR) {
                (void)factoriseGprHodlr(hodlr_factor_, C);
            }
            return true;
        }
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
#ifdef GPR_LINALG_SCALAPACK
    return approx_mode_ == ApproxMode::NYSTROM ||
           (approx_mode_ == ApproxMode::HODLR &&
            uncertainty_mode_ == UncertaintyMode::SVGD);
#else
    return false;
#endif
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
    calculateMeanPrediction(y);
    calculatePosteriorMeanPrediction();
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

bool GaussianProcessRegression::fitLaplaceFromScratch(LaplaceINLA& out)
{
    // Extract theta_star from the current kernel state. The Laplace
    // mixture over hyperparameters sits in LOG-space to match the SCG
    // parameterisation (SCG optimises in log-space; eigendecomposition
    // and CCD grid stretch the Gaussian approximation there).
    //
    // Convention: theta = (log magnSigma2, log lengthscales..., log noise).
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
    else if (b.size() > 0) y_for_curv = b;  // legacy fallback
    Eigen::MatrixXd H;
    const bool hessian_ok =
        approx_mode_ == ApproxMode::NYSTROM
            ? assembleNystromHessianFiniteDifference(
                  R_indices, R_matrix, y_for_curv, p, H)
            : assembleExactHessian(R_indices, R_matrix, y_for_curv, p, H);
    if (!hessian_ok) return false;
    if (!projectObservedInformationToSpd(H)) return false;

    try {
        out.setTheta0(theta_star);
        out.setHessian(H);
        out.buildGrid();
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
    const bool force_exact_laplace = approx_mode_ == ApproxMode::HODLR;
    std::unique_ptr<ScopedApproxModeOverride> approx_guard;
    if (force_exact_laplace) {
        approx_guard = std::make_unique<ScopedApproxModeOverride>(
            approx_mode_, ApproxMode::NONE);
    }

    if (!ensureLaplacePosterior()) {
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
    if (!calculateLaplacePosteriorMoments(*laplace_posterior_, image1,
                                          mean_out, nullptr)) {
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

    if (approx_mode_ == ApproxMode::NYSTROM) {
        const LocalNystromApproximation nystrom =
            factoriseLocalNystromApproximation(
                C_local, x, y, lik_gaussian ? lik_gaussian->getSigma2() : 0.0,
                jitter_sigma2, nystrom_rank_,
                /*build_inverse=*/false);
        if (!nystrom.ok) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        const double e_data =
            0.5 * (static_cast<double>(n) * std::log(2.0 * M_PI) +
                   nystrom.log_det + nystrom.y_dot_alpha);
        double e_prior = 0.0;
        if (const_cov_fun) e_prior -= const_cov_fun->calculateLogPrior();
        if (sexpat_cov_func) e_prior -= sexpat_cov_func->calculateLogPrior();
        if (lik_gaussian) e_prior -= lik_gaussian->evaluateLogPrior();

        const double energy = e_data + e_prior;
        return std::isfinite(energy)
                   ? energy
                   : std::numeric_limits<double>::quiet_NaN();
    }

    Eigen::LLT<EigenMatrix> llt(C_local);
    if (llt.info() != Eigen::Success) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    const EigenMatrix L_local = llt.matrixL();
    const Eigen::VectorXd b_local =
        L_local.triangularView<Eigen::Lower>().solve(y);
    const Eigen::VectorXd alpha_local =
        L_local.triangularView<Eigen::Lower>().adjoint().solve(b_local);
    const double log_det = 2.0 * L_local.diagonal().array().log().sum();

    const double e_data =
        0.5 * (static_cast<double>(n) * std::log(2.0 * M_PI) + log_det
               + y.dot(alpha_local));
    double e_prior = 0.0;
    if (const_cov_fun) e_prior -= const_cov_fun->calculateLogPrior();
    if (sexpat_cov_func) e_prior -= sexpat_cov_func->calculateLogPrior();
    if (lik_gaussian) e_prior -= lik_gaussian->evaluateLogPrior();

    const double energy = e_data + e_prior;
    return std::isfinite(energy) ? energy
                                 : std::numeric_limits<double>::quiet_NaN();
}

std::vector<Eigen::VectorXd>
GaussianProcessRegression::buildInlaSparseSearchGrid(
    const Eigen::VectorXd& theta_seed, const double min_lengthscale) const
{
    std::vector<Eigen::VectorXd> candidates;
    if (theta_seed.size() == 0 || !theta_seed.allFinite()) return candidates;

    Eigen::VectorXd lower;
    Eigen::VectorXd upper;
    calculateInlaAnchorLogBounds(theta_seed, min_lengthscale, lower, upper);
    if (lower.size() != theta_seed.size() || upper.size() != theta_seed.size()) {
        return candidates;
    }

    std::vector<std::vector<double>> nodes(theta_seed.size());
    for (Eigen::Index i = 0; i < theta_seed.size(); ++i) {
        nodes[static_cast<size_t>(i)] =
            inlaClenshawCurtisLogNodes(lower(i), upper(i));
        if (nodes[static_cast<size_t>(i)].empty()) return {};
    }

    const Eigen::VectorXd center = 0.5 * (lower + upper);
    inlaAddUniqueTheta(candidates, center);
    inlaAddUniqueTheta(candidates,
                       inlaClipToLogBox(theta_seed, lower, upper));

    for (Eigen::Index dim = 0; dim < theta_seed.size(); ++dim) {
        for (double node: nodes[static_cast<size_t>(dim)]) {
            Eigen::VectorXd theta = center;
            theta(dim) = node;
            inlaAddUniqueTheta(candidates, theta);
        }
    }

    const bool has_noise = hasTrailingLikelihoodNoiseParameter(theta_seed);
    const Eigen::Index length_end =
        has_noise ? theta_seed.size() - 1 : theta_seed.size();
    if (length_end > 1) {
        for (double magn_node: nodes[0]) {
            for (double length_node: nodes[1]) {
                Eigen::VectorXd theta = center;
                theta(0) = magn_node;
                for (Eigen::Index dim = 1; dim < length_end; ++dim) {
                    theta(dim) = length_node;
                }
                inlaAddUniqueTheta(candidates, theta);
            }
        }
    }

    for (Eigen::Index first = 0; first < theta_seed.size(); ++first) {
        for (Eigen::Index second = first + 1; second < theta_seed.size();
             ++second) {
            for (double first_node: nodes[static_cast<size_t>(first)]) {
                for (double second_node: nodes[static_cast<size_t>(second)]) {
                    Eigen::VectorXd theta = center;
                    theta(first) = first_node;
                    theta(second) = second_node;
                    inlaAddUniqueTheta(candidates, theta);
                }
            }
        }
    }
    return candidates;
}

std::vector<Eigen::VectorXd>
GaussianProcessRegression::buildInlaTensorReferenceSearchGrid(
    const Eigen::VectorXd& theta_seed, const double min_lengthscale) const
{
    std::vector<Eigen::VectorXd> candidates;
    if (theta_seed.size() == 0 || !theta_seed.allFinite()) return candidates;

    Eigen::VectorXd lower;
    Eigen::VectorXd upper;
    calculateInlaAnchorLogBounds(theta_seed, min_lengthscale, lower, upper);
    if (lower.size() != theta_seed.size() || upper.size() != theta_seed.size()) {
        return candidates;
    }

    std::vector<std::vector<double>> nodes(theta_seed.size());
    for (Eigen::Index i = 0; i < theta_seed.size(); ++i) {
        nodes[static_cast<size_t>(i)] =
            inlaClenshawCurtisLogNodes(lower(i), upper(i));
        if (nodes[static_cast<size_t>(i)].empty()) return {};
    }

    Eigen::VectorXd theta(theta_seed.size());
    std::function<void(Eigen::Index)> visit = [&](Eigen::Index dim) {
        if (dim == theta_seed.size()) {
            candidates.push_back(theta);
            return;
        }
        for (double node: nodes[static_cast<size_t>(dim)]) {
            theta(dim) = node;
            visit(dim + 1);
        }
    };
    visit(0);
    return candidates;
}

void GaussianProcessRegression::calculateInlaAnchorLogBounds(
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

bool GaussianProcessRegression::selectInlaSparseGridAnchor(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    const Eigen::VectorXd& y, Eigen::VectorXd& theta_anchor)
{
    theta_anchor.resize(0);
    if (sexpat_cov_func == nullptr) return false;

    const Eigen::VectorXd theta_seed = packInlaHyperparameters();
    if (theta_seed.size() == 0 || !theta_seed.allFinite()) return false;

    aux::Distance distance;
    FieldMatrixd dist;
    FieldMatrixd unit_lengthscale(1, 1);
    unit_lengthscale.setConstant(1.0);
    distance.dist_at(x, x, atoms_config, unit_lengthscale, dist);
    const double range_x = dist.size() == 0 ? 0.0 : dist.maxCoeff();
    const double min_lengthscale = std::max(1.0e-6, range_x * 1.0e-3);

    const char* grid_rule_env = std::getenv("GPR_INLA_ANCHOR_GRID");
    // Production anchoring uses the full exponential tensor grid. The
    // anchored sparse rule is an explicit diagnostic for testing the
    // low-order subspace assumption against the tensor reference.
    const bool use_sparse_diagnostic =
        grid_rule_env != nullptr &&
        (std::string(grid_rule_env) == "sparse" ||
         std::string(grid_rule_env) == "anchored_sparse");
    const std::vector<Eigen::VectorXd> candidates =
        use_sparse_diagnostic
            ? buildInlaSparseSearchGrid(theta_seed, min_lengthscale * 1.05)
            : buildInlaTensorReferenceSearchGrid(theta_seed,
                                                 min_lengthscale * 1.05);
    const int K = static_cast<int>(candidates.size());
    if (K == 0) return false;

    int rank = 0;
    int nprocs = 1;
#ifdef GPR_LINALG_SCALAPACK
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    }
#endif

    std::vector<double> phi(K, std::numeric_limits<double>::infinity());
    for (int k = rank; k < K; k += nprocs) {
        phi[k] = evaluateEnergyLocalOnly(candidates[k], x, x_ind, y);
    }

#ifdef GPR_LINALG_SCALAPACK
    if (nprocs > 1) {
        MPI_Allreduce(MPI_IN_PLACE, phi.data(), K, MPI_DOUBLE, MPI_MIN,
                      MPI_COMM_WORLD);
    }
#endif

    int best = -1;
    double best_phi = std::numeric_limits<double>::infinity();
    for (int k = 0; k < K; ++k) {
        if (std::isfinite(phi[k]) &&
            (phi[k] < best_phi || (phi[k] == best_phi && k < best))) {
            best_phi = phi[k];
            best = k;
        }
    }
    if (best < 0) return false;

    theta_anchor = candidates[best];
    return theta_anchor.allFinite();
}

bool GaussianProcessRegression::computeInlaPosteriorMean(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    const Eigen::VectorXd& y, Eigen::VectorXd& theta_mean)
{
    theta_mean.resize(0);
    if (sexpat_cov_func == nullptr || y.rows() != x.rows()) return false;

    laplace::ScopedKernelState kernel_guard(*sexpat_cov_func, sigma2,
                                            lik_gaussian.get());
    const Eigen::VectorXd theta_seed = packInlaHyperparameters();
    if (theta_seed.size() == 0 || !theta_seed.allFinite()) return false;

    Eigen::VectorXd theta_anchor;
    if (!selectInlaSparseGridAnchor(x, x_ind, y, theta_anchor)) return false;
    const int p = static_cast<int>(theta_anchor.size());
    if (p <= 0 || !theta_anchor.allFinite()) return false;

    aux::Distance distance;
    FieldMatrixd dist;
    FieldMatrixd unit_lengthscale(1, 1);
    unit_lengthscale.setConstant(1.0);
    distance.dist_at(x, x, atoms_config, unit_lengthscale, dist);
    const double range_x = dist.size() == 0 ? 0.0 : dist.maxCoeff();
    const double min_lengthscale = std::max(1.0e-6, range_x * 1.0e-3);
    Eigen::VectorXd lower;
    Eigen::VectorXd upper;
    calculateInlaAnchorLogBounds(theta_seed, min_lengthscale * 1.05, lower,
                                 upper);
    if (lower.size() != p || upper.size() != p) return false;

    auto clip_to_bounds = [&](const Eigen::VectorXd& theta) {
        return inlaClipToLogBox(theta, lower, upper);
    };
    auto assemble_anchor_hessian = [&](Eigen::MatrixXd& H_out) {
        if (approx_mode_ == ApproxMode::NYSTROM) {
            return assembleNystromHessianFiniteDifference(x_ind, x, y, p,
                                                          H_out);
        }
        if (approx_mode_ == ApproxMode::HODLR) {
            return assembleExactHessianLocalDense(x_ind, x, y, p, H_out);
        }
        return assembleExactHessian(x_ind, x, y, p, H_out);
    };
    auto evaluate_local_energy_gradient_fd =
        [&](const Eigen::VectorXd& theta, EnergyAndGradient& eg) -> bool {
        laplace::ScopedKernelState fd_guard(*sexpat_cov_func, sigma2,
                                            lik_gaussian.get());
        const double f0 = evaluateEnergyLocalOnly(theta, x, x_ind, y);
        if (!std::isfinite(f0)) return false;

        Eigen::VectorXd grad = Eigen::VectorXd::Zero(p);
        for (int i = 0; i < p; ++i) {
            const double h =
                1.0e-4 * std::max(1.0, std::abs(theta(i)));
            Eigen::VectorXd plus = theta;
            Eigen::VectorXd minus = theta;
            plus(i) += h;
            minus(i) -= h;
            const double f_plus =
                evaluateEnergyLocalOnly(plus, x, x_ind, y);
            const double f_minus =
                evaluateEnergyLocalOnly(minus, x, x_ind, y);
            if (!std::isfinite(f_plus) || !std::isfinite(f_minus)) {
                return false;
            }
            grad(i) = (f_plus - f_minus) / (2.0 * h);
        }
        eg.energy = f0;
        eg.gradient = std::move(grad);
        return true;
    };

    double phi_anchor = evaluateEnergyLocalOnly(theta_anchor, x, x_ind, y);
    if (!std::isfinite(phi_anchor)) return false;

    constexpr int kNewtonMaxIterations = 4;
    constexpr int kNewtonMaxLineSearch = 10;
    for (int iter = 0; iter < kNewtonMaxIterations; ++iter) {
        double phi_iter = 0.0;
        Eigen::VectorXd gradient_iter(p);
        EnergyAndGradient eg(phi_iter, gradient_iter);
        if (approx_mode_ == ApproxMode::NYSTROM) {
            if (!evaluate_local_energy_gradient_fd(theta_anchor, eg)) {
                return false;
            }
        } else if (approx_mode_ == ApproxMode::HODLR) {
            const ApproxMode saved_approx_mode = approx_mode_;
            approx_mode_ = ApproxMode::NONE;
            evaluateEnergyAndGradientLocal(theta_anchor, x, x_ind, y, eg);
            approx_mode_ = saved_approx_mode;
        } else {
            evaluateEnergyAndGradient(theta_anchor, x, x_ind, y, eg);
        }
        if (!std::isfinite(phi_iter) || eg.gradient.size() != p ||
            !eg.gradient.allFinite()) {
            return false;
        }
        phi_anchor = phi_iter;

        Eigen::MatrixXd H_iter;
        if (!assemble_anchor_hessian(H_iter)) return false;

        Eigen::MatrixXd H_pd = H_iter;
        if (!projectObservedInformationToSpd(H_pd)) return false;
        const Eigen::VectorXd step = -H_pd.ldlt().solve(eg.gradient);
        if (step.size() != p || !step.allFinite()) return false;
        if (step.norm() <= 1.0e-5 * (1.0 + theta_anchor.norm())) break;

        bool accepted = false;
        double alpha = 1.0;
        for (int ls = 0; ls < kNewtonMaxLineSearch; ++ls) {
            const Eigen::VectorXd candidate =
                clip_to_bounds(theta_anchor + alpha * step);
            if ((candidate - theta_anchor).norm() <=
                1.0e-8 * (1.0 + theta_anchor.norm())) {
                break;
            }
            const double phi_candidate =
                evaluateEnergyLocalOnly(candidate, x, x_ind, y);
            if (std::isfinite(phi_candidate) &&
                phi_candidate < phi_anchor -
                                    1.0e-8 * (1.0 + std::abs(phi_anchor))) {
                theta_anchor = candidate;
                phi_anchor = phi_candidate;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) break;
    }

    setParameters(theta_anchor);
    if (approx_mode_ == ApproxMode::HODLR ||
        approx_mode_ == ApproxMode::NYSTROM) {
        phi_anchor = evaluateEnergyLocalOnly(theta_anchor, x, x_ind, y);
    } else {
        phi_anchor = evaluateEnergy(x, x_ind, y);
    }
    if (!std::isfinite(phi_anchor) ||
        (approx_mode_ != ApproxMode::HODLR &&
         approx_mode_ != ApproxMode::NYSTROM &&
         !is_decomposed_succesfully)) {
        return false;
    }

    Eigen::MatrixXd H;
    if (!assemble_anchor_hessian(H)) return false;
    if (!projectObservedInformationToSpd(H)) return false;

    LaplaceINLA local_laplace;
    try {
        local_laplace.setTheta0(theta_anchor);
        local_laplace.setHessian(H);
        local_laplace.buildGrid();
    } catch (const std::exception&) {
        return false;
    }

    const std::vector<Eigen::VectorXd>& theta_grid =
        local_laplace.gridPoints();
    const Eigen::VectorXd& w_grid = local_laplace.gridWeights();
    const Eigen::MatrixXd precision = local_laplace.precisionMatrix();
    const int K = static_cast<int>(theta_grid.size());
    if (K == 0 || w_grid.size() != K || precision.rows() != p ||
        precision.cols() != p) {
        return false;
    }

    int rank = 0;
    int nprocs = 1;
#ifdef GPR_LINALG_SCALAPACK
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    }
#endif

    std::vector<double> delta_phi(
        K, std::numeric_limits<double>::infinity());
    for (int k = rank; k < K; k += nprocs) {
        const double phi_k =
            evaluateEnergyLocalOnly(theta_grid[k], x, x_ind, y);
        if (!std::isfinite(phi_k)) continue;
        const Eigen::VectorXd dtheta = theta_grid[k] - theta_anchor;
        const double quad = 0.5 * dtheta.dot(precision * dtheta);
        delta_phi[k] = phi_k - phi_anchor - quad;
    }

#ifdef GPR_LINALG_SCALAPACK
    if (nprocs > 1) {
        MPI_Allreduce(MPI_IN_PLACE, delta_phi.data(), K, MPI_DOUBLE,
                      MPI_MIN, MPI_COMM_WORLD);
    }
#endif

    double delta_min = std::numeric_limits<double>::infinity();
    for (double value: delta_phi) {
        if (!std::isfinite(value)) return false;
        delta_min = std::min(delta_min, value);
    }
    if (!std::isfinite(delta_min)) return false;

    theta_mean = Eigen::VectorXd::Zero(p);
    double Z = 0.0;
    for (int k = 0; k < K; ++k) {
        const double weight =
            w_grid(k) * std::exp(-(delta_phi[k] - delta_min));
        if (!std::isfinite(weight)) return false;
        theta_mean.noalias() += weight * theta_grid[k];
        Z += weight;
    }
    if (!(Z > 0.0)) {
        theta_mean.resize(0);
        return false;
    }

    theta_mean /= Z;
    if (!theta_mean.allFinite()) {
        theta_mean.resize(0);
        return false;
    }

    const double phi_mean = evaluateEnergyLocalOnly(theta_mean, x, x_ind, y);
    if (!std::isfinite(phi_mean) || phi_mean > phi_anchor) {
        theta_mean = theta_anchor;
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

    Eigen::VectorXd theta_mean;
    if (!computeInlaPosteriorMean(opt_R_matrix, opt_R_indices,
                                  opt_energy_and_gradient, theta_mean)) {
        failedOptimizer = true;
        setParameters(fallback_parameters);
        updateModelWithFullData(observation);
        return;
    }

    setParameters(theta_mean);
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
    const bool force_exact_laplace = uncertainty_mode_ == UncertaintyMode::LAPLACE &&
                                     approx_mode_ == ApproxMode::HODLR;
    std::unique_ptr<ScopedApproxModeOverride> approx_guard;
    if (force_exact_laplace) {
        approx_guard = std::make_unique<ScopedApproxModeOverride>(
            approx_mode_, ApproxMode::NONE);
    }

    if (hyperparameter_optimization_mode_ ==
        HyperparameterOptimizationMode::INLA) {
        optimizeLaplaceINLA(observation);
        return;
    }

    const int max_retries = 3;  // To prevent potential infinite loops
    int retry_count = 0;
    const Eigen::VectorXd fallback_parameters =
        sexpat_cov_func->combineParameters();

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

    if (usesRankOwnedMixturePosterior()) {
        C.resize(0, 0);
        L.resize(0, 0);
        a.resize(0);
        b.resize(0);
        hodlr_factor_ = gpr::linalg::hodlr::HodlrFactor{};
#ifdef GPR_LINALG_SCALAPACK
        auto& st = gpr::linalg::ScalapackState::instance();
        st.invalidate_L();
        st.invalidate_inv();
#endif
        is_decomposed_succesfully = true;
        if (this->report_level >= 2) {
            log_man << "Final model updated with "
                    << full_observation.R.rows()
                    << " data points; posterior factors are built by the "
                       "rank-owned mixture path.\n";
        }
        return;
    }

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

    // Important: Invalidate the training covariance matrix so it gets
    // recomputed with the new neighbors.
    is_training_cov_matrix_evaluated = false;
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

} /* namespace gpr */
