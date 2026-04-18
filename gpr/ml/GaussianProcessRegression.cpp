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

#include "FactorizedLikelihood.h"
#include "LaplaceINLA.h"
#include "NoiseGridSearch.h"
#include "gpr/Enums.h"
#include "gpr/auxiliary/AdditionalFunctionality.h"
#include "gpr/linalg/Backend.h"
#include <stdexcept>
#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>
#include "gpr/linalg/ScalapackState.h"
#endif

#define EIGEN_NO_DEBUG
#include <Eigen/Core>
#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <limits>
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
    if (value == "finite_difference") return ScgCurvatureMode::FINITE_DIFFERENCE;

    throw std::invalid_argument("Unknown SCG curvature_mode: " + value);
}

}  // namespace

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

    if (parameters.optimization_alg.value == "SCG_opt") {
        popt.emplace<funcmin::SCG>();
#ifdef USE_CERES
    } else if (parameters.optimization_alg.value == "Ceres_opt") {
        popt.emplace<funcmin::Ceres>();
#endif
    } else {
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

// used to be update()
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
    EigenMatrix cov_matrix, KK;
    Eigen::VectorXd V;
    EigenMatrix v;
    Eigen::VectorXd VarEG_R;
    aux::AuxiliaryFunctionality aux_func;

    // R2 = [repmat(R,D+1,1),reshape(repmat(0:D,n,1),[],1)];
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);

    // KK =
    // gp_cov(gp,R_all2,[repmat(R,D+1,1),reshape(repmat(0:D,n,1),[],1)]);
    evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind, KK);

    // Cov = gp_trcov(gp,R2);
    evaluateTrainingCovarianceMatrix(R_mod, R_mod_ind, cov_matrix);

    // V = diag(Cov);
    V = cov_matrix.diagonal();

    // v = L\KK;
    v = linalg::forward_solve_mat(L, KK);

    // VarEG_R = V - sum(v'.*v',2);
    VarEG_R = V - v.colwise().squaredNorm().transpose();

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

void GaussianProcessRegression::calculateVarianceLaplace(Observation& image1)
{
    // Fall back to MAP variance if the Laplace grid cannot be built.
    if (!ensureLaplaceFit() || !laplace_cache_) {
        calculateVariance(image1);
        return;
    }

    const std::vector<Eigen::VectorXd>& theta_grid =
        laplace_cache_->gridPoints();
    const Eigen::VectorXd& w_grid = laplace_cache_->gridWeights();
    const int K = static_cast<int>(theta_grid.size());
    if (K == 0 || R_matrix.size() == 0) {
        calculateVariance(image1);
        return;
    }

    // Save + restore the primary kernel state across the loop (same pattern
    // as calculatePotentialLaplace). Law of total variance over theta_k:
    //   var_INLA(x*) = E_theta[var(x* | theta)] + Var_theta[mu(x* | theta)]
    // Split into the two terms as we iterate; assemble at end.
    const double saved_magn = sexpat_cov_func->getMagnSigma2();
    FieldMatrixd saved_ls = sexpat_cov_func->getLengthScaleRef();
    const double saved_sigma2 = sigma2;

    // b = L^{-1} y (forward-solve convention in calculateMeanPrediction), so
    // the training targets y are reconstructed via y = L * b, NOT
    // back_solve(L, b) which would return a = L^{-T} b = K^{-1} y.
    const Eigen::VectorXd y_train = b.size() > 0
        ? Eigen::VectorXd(L.triangularView<Eigen::Lower>() * b)
        : Eigen::VectorXd{};
    if (y_train.size() == 0) {
        sexpat_cov_func->setMagnSigma2(saved_magn);
        sexpat_cov_func->getLengthScaleRef() = saved_ls;
        sigma2 = saved_sigma2;
        calculateVariance(image1);
        return;
    }

    const int N_im = static_cast<int>(image1.R.rows());
    const int D = static_cast<int>(image1.R.cols());

    // Per-grid: predictive mean (from calculatePotential) and variance
    // (from calculateVariance). Accumulate first and second moments for
    // the law of total variance.
    std::vector<FieldMatrixd> mu_E_k(K), mu_G_k(K);
    std::vector<FieldMatrixd> var_E_k(K), var_G_k(K);
    std::vector<double> phi(K);
    bool any_valid = false;

    for (int k = 0; k < K; ++k) {
        const Eigen::VectorXd& th = theta_grid[k];
        sexpat_cov_func->setMagnSigma2(std::exp(th(0)));
        const int n_ls = static_cast<int>(saved_ls.size());
        for (int i = 0; i < n_ls && (1 + i) < th.size() - 1; ++i) {
            sexpat_cov_func->getLengthScaleRef()(0, i) = std::exp(th(1 + i));
        }
        sigma2 = std::exp(th(th.size() - 1));

        if (!decomposeCovarianceMatrix(R_matrix, R_indices)) {
            phi[k] = std::numeric_limits<double>::infinity();
            continue;
        }
        calculateMeanPrediction(y_train);
        calculatePosteriorMeanPrediction();
        phi[k] = 0.5 * (y_train.dot(a) + L.diagonal().array().log().sum() * 2.0
                        + y_train.size() * std::log(2.0 * M_PI));

        // Subclass hook: StudentTProcessRegression refreshes tp_prefactor_
        // from the per-grid-point b (i.e. S_k = y^T K_y(theta_k)^{-1} y) so
        // the subsequent virtual calculateVariance call uses a prefactor
        // consistent with theta_k, not the stale MAP prefactor.
        refreshVariancePrefactor(y_train);

        Observation scratch_mu = image1;
        Observation scratch_var = image1;
        calculatePotential(scratch_mu);
        calculateVariance(scratch_var);
        mu_E_k[k] = scratch_mu.E;
        mu_G_k[k] = scratch_mu.G;
        var_E_k[k] = scratch_var.E;
        var_G_k[k] = scratch_var.G;
        any_valid = true;
    }

    // Restore + re-decompose so the cached MAP state is intact.
    sexpat_cov_func->setMagnSigma2(saved_magn);
    sexpat_cov_func->getLengthScaleRef() = saved_ls;
    sigma2 = saved_sigma2;
    if (!decomposeCovarianceMatrix(R_matrix, R_indices)) {
        image1.E.resize(1, N_im);
        image1.G.resize(N_im, D);
        image1.E.setConstant(std::numeric_limits<double>::quiet_NaN());
        image1.G.setConstant(std::numeric_limits<double>::quiet_NaN());
        return;
    }
    calculateMeanPrediction(y_train);
    calculatePosteriorMeanPrediction();

    if (!any_valid) {
        calculateVariance(image1);
        return;
    }

    // Normalised mixture weights (max-shift for numerical stability).
    double phi_min = std::numeric_limits<double>::infinity();
    for (int k = 0; k < K; ++k)
        if (std::isfinite(phi[k])) phi_min = std::min(phi_min, phi[k]);
    Eigen::VectorXd w_final(K);
    double Z = 0.0;
    for (int k = 0; k < K; ++k) {
        const double rho = std::isfinite(phi[k]) ? std::exp(-(phi[k] - phi_min))
                                                 : 0.0;
        w_final(k) = w_grid(k) * rho;
        Z += w_final(k);
    }
    if (!(Z > 0.0)) {
        calculateVariance(image1);
        return;
    }
    w_final /= Z;

    // Mixture first moment of mu (needed for Var_theta[mu(x|theta)]).
    FieldMatrixd mu_bar_E = FieldMatrixd::Zero(1, N_im);
    FieldMatrixd mu_bar_G = FieldMatrixd::Zero(N_im, D);
    for (int k = 0; k < K; ++k) {
        if (!(w_final(k) > 0.0) || mu_E_k[k].size() == 0) continue;
        mu_bar_E += w_final(k) * mu_E_k[k];
        mu_bar_G += w_final(k) * mu_G_k[k];
    }

    // var_INLA = E[var_k] + Var[mu_k] = sum w_k (var_k + (mu_k - mu_bar)^2).
    image1.E.resize(1, N_im);
    image1.G.resize(N_im, D);
    image1.E.setZero();
    image1.G.setZero();
    for (int k = 0; k < K; ++k) {
        if (!(w_final(k) > 0.0) || var_E_k[k].size() == 0) continue;
        const FieldMatrixd dE = mu_E_k[k] - mu_bar_E;
        const FieldMatrixd dG = mu_G_k[k] - mu_bar_G;
        image1.E += w_final(k) * (var_E_k[k] + dE.cwiseProduct(dE));
        image1.G += w_final(k) * (var_G_k[k] + dG.cwiseProduct(dG));
    }
    // Numerical floor (variance cannot be negative).
    image1.E = image1.E.cwiseMax(0.0);
    image1.G = image1.G.cwiseMax(0.0);
}

void GaussianProcessRegression::calculateVarianceDispatched(Observation& image1)
{
    switch (uncertainty_mode_) {
    case UncertaintyMode::LAPLACE:
        calculateVarianceLaplace(image1);
        return;
    case UncertaintyMode::BMA:
    case UncertaintyMode::MAP:
    default:
        calculateVariance(image1);
        return;
    }
}

void GaussianProcessRegression::evaluateTrainingCovarianceMatrix(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind, EigenMatrix& cov_matrix)
{
    Index_t n = (Index_t)x.rows();
    Eigen::VectorXd uDdim;  // unique derivatives' dimensions
    EigenMatrix Ktemp;

    cov_matrix.resize(n, n);
    cov_matrix.setZero();

    extractUniqueIndices(x_ind, uDdim);

#ifdef GPR_LINALG_SCALAPACK
    // Fused path: compute both kernels without reduction, accumulate into
    // cov_matrix, then do a SINGLE Iallreduce overlapped with noise addition.
    {
        EigenMatrix Ktemp_const;
        applyCovarianceFunction(x, x_ind, uDdim, *const_cov_fun, Ktemp_const,
                                false /* no reduce */);
        applyCovarianceFunction(x, x_ind, uDdim, *sexpat_cov_func, Ktemp,
                                false /* no reduce */);

        // Accumulate both partial results into cov_matrix
        cov_matrix.noalias() += Ktemp_const;
        cov_matrix.noalias() += Ktemp;

        // Start non-blocking Allreduce
        auto& _st = linalg::ScalapackState::instance();
        MPI_Request req = MPI_REQUEST_NULL;
        if (_st.nprocs() > 1)
            MPI_Iallreduce(MPI_IN_PLACE, cov_matrix.data(),
                           static_cast<int>(cov_matrix.size()), MPI_DOUBLE,
                           MPI_SUM, MPI_COMM_WORLD, &req);

        // Overlap: compute noise term while Allreduce is in flight
        FieldMatrixd C_lik;
        FieldMatrixd x_coord = x;
        lik_gaussian->evaluateTrainingCovarianceMatrix(x_coord, C_lik);

        // Wait for Allreduce to complete
        if (_st.nprocs() > 1)
            MPI_Wait(&req, MPI_STATUS_IGNORE);

        cov_matrix += C_lik;
    }
#else
    // Non-MPI path: sequential, same as before
    applyCovarianceFunction(x, x_ind, uDdim, *const_cov_fun, Ktemp);
    cov_matrix.noalias() += Ktemp;

    applyCovarianceFunction(x, x_ind, uDdim, *sexpat_cov_func, Ktemp);
    cov_matrix.noalias() += Ktemp;

    FieldMatrixd C_lik;
    FieldMatrixd x_coord = x;

#ifndef NDEBUG
    gpr::assertMsg(lik_gaussian != nullptr,
                   "Object of Gausian likelihood is not allocated!");
#endif
    lik_gaussian->evaluateTrainingCovarianceMatrix(x_coord, C_lik);

    cov_matrix += C_lik;
#endif

    // log_man << "Training covariance matrix is " << cov_matrix.size() << "
    // over ( " << cov_matrix.rows() << ", " << cov_matrix.cols() << " )" <<
    // "\n";
    is_training_cov_matrix_evaluated = true;
}

void GaussianProcessRegression::evaluateCovarianceMatrix(
    const EigenMatrix& x1, const EigenMatrix& x2, const Eigen::VectorXd& x1_ind,
    const Eigen::VectorXd& x2_ind, EigenMatrix& C)
{
    Index_t n = (Index_t)x1.rows();
    Index_t n1 = (Index_t)x2.rows();
    EigenMatrix Ktemp;
    Eigen::VectorXd uDdim, uDdim2;

    C.resize(n, n1);

    C.setZero();
    Ktemp.setZero();

    extractUniqueIndices(x1_ind, uDdim);
    extractUniqueIndices(x2_ind, uDdim2);

    /* Evaluate all covariance matrices */
    applyCrossCovarianceFunction(x1, x2, x1_ind, uDdim, x2_ind, uDdim2,
                                 *sexpat_cov_func, Ktemp);
    C.noalias() += Ktemp;

    applyCrossCovarianceFunction(x1, x2, x1_ind, uDdim, x2_ind, uDdim2,
                                 *const_cov_fun, Ktemp);
    C.noalias() += Ktemp;
}

void GaussianProcessRegression::assignBlockToMatrix(
    const Eigen::VectorXd& ind_Ddim1, const Eigen::VectorXd& ind_Ddim2,
    const Index_t row_val, const Index_t col_val, const FieldMatrixd& field,
    EigenMatrix& matrix, bool transpose_field)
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

void GaussianProcessRegression::extractCoordinatesByIndex(
    const EigenMatrix& x, [[maybe_unused]] const Eigen::VectorXd& ind_Ddim,
    const Index_t ind, FieldMatrixd& x_loc)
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
    const Eigen::VectorXd& input_ind, Eigen::VectorXd& output_ind)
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
        io::ErrorManager err;
        if (!std::isfinite(energy_and_gradient.energy)) {
            err << "Energy is not finite; skipping gradient evaluation."
                << "\n";
        } else {
            err << "Energy field is empty!"
                << "\n";
        }
        energy_and_gradient.gradient.resize(w.size());
        energy_and_gradient.gradient.setZero();
    } else {
        evaluateGradient(x, x_ind, y, energy_and_gradient.gradient);
    }
}

double GaussianProcessRegression::evaluateEnergy(const EigenMatrix& x,
                                                 const Eigen::VectorXd& x_ind,
                                                 const Eigen::VectorXd& y)
{
    Index_t n = (Index_t)x.rows();
    double zc = 0., edata = 0., eprior = 0.;
    double energy = 0.;

    is_decomposed_succesfully = decomposeCovarianceMatrix(x, x_ind);
    alpha_valid_ = false;  // Invalidate cached alpha when covariance changes

    // Test if the matrix is positive definite
    if (!is_decomposed_succesfully) {
        log_man << "Warning! Matrix L is not positive definite"
                << "\n";
        energy = std::numeric_limits<double>::quiet_NaN();
        ;
    } else {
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
    }
    //    std::cout << "\n in evaluateEnergy(): \n" << y << "\n\n";
    return energy;
}

void GaussianProcessRegression::evaluateGradient(const EigenMatrix& x,
                                                 const Eigen::VectorXd& x_ind,
                                                 const Eigen::VectorXd& y,
                                                 Eigen::VectorXd& gradient)
{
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
        evaluateTrainingCovarianceMatrix(x, x_ind, C);
    }

    // Compute C^{-1} via the already-available Cholesky factor L:
    // L^{-1} via forward substitution, then C^{-1} = L^{-T} L^{-1}.
    // Under scalapack backend we skip materializing invC (O(n^2) memory,
    // expensive pdpotri) because trace_cholesky_solve handles the only
    // downstream consumer without needing a full inverse.
#ifndef GPR_LINALG_SCALAPACK
    invC = linalg::cholesky_inverse(L);
    // alpha = C^{-1} y via invC (original working method, preserves numerics
    // on the eigen-backend fast path).
    alpha.noalias() = invC * y;
#else
    // alpha = C^{-1} y via two triangular solves; equivalent to invC * y
    // but does not require the O(n^3) cholesky_inverse under MPI. This also
    // unblocks the np=1-under-scalapack code path which previously aborted
    // with an empty invC matrix (Eigen Product.h:96 assertion in the
    // alpha = invC * y line).
    alpha = linalg::back_solve(L, linalg::forward_solve(L, y));
#endif

    // Cache for directional curvature (uses the same alpha)
    alpha_ = alpha;
    alpha_valid_ = true;

    // Gradient with respect to covariance function parameters
    extractUniqueIndices(x_ind, uDdim);

    calculateGradientWithCovFunc(x, x_ind, uDdim, alpha, invC, *const_cov_fun,
                                 gdata, gprior);

    calculateGradientWithCovFunc(x, x_ind, uDdim, alpha, invC, *sexpat_cov_func,
                                 gdata, gprior);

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

    if (gprior.size() != 0) {
        if (gradient.rows() != gprior.size()) gradient.resize(gprior.size());
        gradient =
            Eigen::Map<const Eigen::VectorXd>(gdata.data(), gdata.size()) +
            Eigen::Map<const Eigen::VectorXd>(gprior.data(), gprior.size());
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
    // Note: previously guarded on getLengthScaleRef().size() <= 1. That
    // silently disabled the oracle on single-pair-type systems (e.g. pure
    // Pt) and made assembleExactHessian/calculatePotentialLaplace fall
    // back to MAP without warning. The closed-form curvature (Williams-
    // Rasmussen 5.9: -(1/2) tr(ADAD) + (1/2) tr(AE) + alpha^T DAD alpha
    // - (1/2) alpha^T E alpha) is well-defined for any n_ls >= 0, and
    // SexpatCF::unpack_direction + assembleDirectionalCovarianceDerivatives
    // both handle n_ls=1 correctly.

    if (b.rows() != y.rows()) {
        calculateMeanPrediction(y);
        alpha_valid_ = false;
    }

    // Reuse cached alpha_ if available (typically set by preceding evaluateGradient call)
    if (!alpha_valid_) {
        alpha_ = linalg::back_solve(L, b);
        alpha_valid_ = true;
    }
    const Eigen::VectorXd& alpha = alpha_;

    Eigen::VectorXd uDdim;
    extractUniqueIndices(x_ind, uDdim);

    EigenMatrix first, second;
    assembleDirectionalCovarianceDerivatives(x, x_ind, uDdim, direction, first,
                                             second);

    if (first.size() == 0 || second.size() == 0) return false;

    EigenMatrix solve_first =
        linalg::back_solve_mat(L, linalg::forward_solve_mat(L, first));
    const double trace_adad =
        linalg::trace_product(solve_first, solve_first.transpose());
    const Eigen::VectorXd v = first * alpha;
    const Eigen::VectorXd z = linalg::back_solve(L, linalg::forward_solve(L, v));

    // Compute tr(C^{-1} E) via solve-based trace, avoiding O(n^2) inverse.
    // ScaLAPACK has its own distributed version; other backends use
    // trace_cholesky_solve which is O(n^2 * k) instead of O(n^3).
#ifdef GPR_LINALG_SCALAPACK
    const double trace_ae =
        (linalg::ScalapackState::instance().nprocs() > 1)
            ? linalg::trace_cholesky_solve_scalapack(L, second)
            : linalg::trace_cholesky_solve(L, second);
#else
    const double trace_ae = linalg::trace_cholesky_solve(L, second);
#endif

    const double quad = v.dot(z);
    const double alpha_e_alpha = alpha.dot(second * alpha);
    const double prior_curvature =
        -sexpat_cov_func->calculateDirectionalLogPriorCurvature(direction);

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
    // Uses p(p+1)/2 directional oracle calls at theta* (each of which reuses
    // the cached Cholesky factor L and alpha): p for the diagonal and p(p-1)/2
    // for the off-diagonal, recovered via
    //   H_ij = ( (e_i+e_j)^T H (e_i+e_j) - H_ii - H_jj ) / 2.
    const int p = n_hyperparameters;
    H = Eigen::MatrixXd::Constant(p, p,
                                  std::numeric_limits<double>::quiet_NaN());
    if (p <= 0) return false;

    // Diagonal entries via e_i probes.
    for (int i = 0; i < p; ++i) {
        Eigen::VectorXd e_i = Eigen::VectorXd::Zero(p);
        e_i(i) = 1.0;
        double h_ii;
        if (!evaluateDirectionalCurvature(x_ind, x, y, e_i, h_ii)) {
            return false;
        }
        H(i, i) = h_ii;
    }

    // Off-diagonal entries via (e_i + e_j) probes.
    for (int i = 0; i < p; ++i) {
        for (int j = i + 1; j < p; ++j) {
            Eigen::VectorXd d = Eigen::VectorXd::Zero(p);
            d(i) = 1.0;
            d(j) = 1.0;
            double h_sum;
            if (!evaluateDirectionalCurvature(x_ind, x, y, d, h_sum)) {
                return false;
            }
            const double h_ij = 0.5 * (h_sum - H(i, i) - H(j, j));
            H(i, j) = h_ij;
            H(j, i) = h_ij;
        }
    }

    return true;
}

void GaussianProcessRegression::invalidateLaplaceFit()
{
    laplace_fit_valid_ = false;
}

void GaussianProcessRegression::setParameters(const Eigen::VectorXd& w)
{
    if (w.rows() == 0) return;
    // Hyperparameters changed: Laplace grid + Rue correction are stale.
    invalidateLaplaceFit();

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
}

bool GaussianProcessRegression::decomposeCovarianceMatrix(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind)
{
    evaluateTrainingCovarianceMatrix(x, x_ind, C);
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

    if (linalg::cholesky(C, L)) {
        return true;
    }

    // Cholesky failed: the covariance matrix is not positive definite.
    // This can happen at higher optimization levels (-O2/-O3) due to
    // floating-point rounding in the kernel evaluation. Retry with
    // progressively larger jitter as a numerical safeguard.
    double rescue_jitter = std::max(jitter_sigma2, 1e-10);
    for (int attempt = 0; attempt < 5; ++attempt) {
        evaluateTrainingCovarianceMatrix(x, x_ind, C);
        C.diagonal().array() += rescue_jitter;
        if (linalg::cholesky(C, L)) {
            return true;
        }
        rescue_jitter *= 10.0;
    }
    return false;
}

void GaussianProcessRegression::calculatePosteriorMeanPrediction()
{
    // This function mimics the following MATLAB code
    // a = L'\(L\[E_all;G_all(:)]);
    a = linalg::back_solve(L, b);
}

void GaussianProcessRegression::calculateMeanPrediction(
    const Eigen::VectorXd& y)
{
    // This function mimics the following MATLAB code
    // b = L\[E_all;G_all(:)];
    b = linalg::forward_solve(L, y);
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

    // KK =
    // gp_cov(gp,R_all2,[repmat(R,D+1,1),reshape(repmat(0:D,N_im,1),[],1)]);
    evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind, KK);

    // When the most recent Cholesky rescue in decomposeCovarianceMatrix fails,
    // `a` keeps whatever size it had before (stale from a previous iteration
    // with a differently-sized training set). KK is sized from the CURRENT
    // R_matrix, so KK.transpose() * a would be an invalid matrix product
    // (asserts at Eigen/src/Core/Product.h:96 in debug builds, silent UB in
    // release). Emit NaN for energy/gradient so the caller's existing
    // "Energy is not finite" path handles the failure cleanly; the path is
    // already wired into the SCG/dimer outer loops as a retry signal.
    if (KK.rows() != a.size()) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        image1.E.resize(1, N_im);
        image1.G.resize(N_im, D);
        for (Index_t i = 0; i < N_im; ++i) image1.E(0, i) = nan;
        for (Index_t i = 0; i < N_im; ++i)
            for (Index_t j = 0; j < D; ++j) image1.G(i, j) = nan;
        ++num_of_potential_calls;
        return;
    }

    // EG_R = KK'*a;
    EG_R.noalias() = KK.transpose() * a;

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
    case UncertaintyMode::BMA:
        // BMA path not yet wired at this call site; delegate to MAP so
        // --uncertainty-mode=bma runs an observably equivalent pipeline
        // to MAP on the dimer side (BMA is used as a reference in bench,
        // not in the production dispatch).
        calculatePotential(image1);
        return;
    case UncertaintyMode::MAP:
    default:
        calculatePotential(image1);
        return;
    }
}

bool GaussianProcessRegression::ensureLaplaceFit()
{
    // Fast path: already-valid cache for the current hyperparameters.
    if (laplace_fit_valid_ && laplace_cache_) return true;

    // Extract theta* from the current kernel state. The Laplace mixture
    // over hyperparameters sits in LOG-space to match the SCG
    // parameterisation (SCG optimises in log-space; eigendecomposition
    // and CCD grid stretch the Gaussian approximation there).
    //
    // Convention from the scope-lockdown spec: theta = (log magnSigma2,
    // log lengthscales..., log noise). Last element = log noise.
    if (sexpat_cov_func == nullptr) return false;
    const double magn_sigma2 = sexpat_cov_func->getMagnSigma2();
    const auto& ls_ref = sexpat_cov_func->getLengthScaleRef();
    const int n_ls = static_cast<int>(ls_ref.size());
    // Use GPR's own sigma2 member (initialized from
    // parameters.gp_sigma2.value in initialize(); tracked through setParameters).
    const double noise = sigma2;
    if (!(magn_sigma2 > 0.0) || !(noise > 0.0)) return false;

    Eigen::VectorXd theta_star(1 + n_ls + 1);
    theta_star(0) = std::log(magn_sigma2);
    for (int i = 0; i < n_ls; ++i) {
        const double lsi = ls_ref(0, i);
        if (!(lsi > 0.0)) return false;
        theta_star(1 + i) = std::log(lsi);
    }
    theta_star(theta_star.size() - 1) = std::log(noise);

    // Hessian at MAP via polarisation on evaluateDirectionalCurvature.
    // Requires the directional oracle to be usable (SexpatCF getLengthScaleRef
    // has size > 1, training cov matrix evaluated, alpha cached). If any
    // precondition fails, fall back to the MAP path.
    const int p = static_cast<int>(theta_star.size());
    Eigen::MatrixXd H;
    if (!assembleExactHessian(R_indices, R_matrix,
                              b.size() > 0 ? b : Eigen::VectorXd(),
                              p, H)) {
        return false;
    }

    try {
        if (!laplace_cache_) {
            laplace_cache_ = std::make_unique<LaplaceINLA>();
        }
        laplace_cache_->setTheta0(theta_star);
        laplace_cache_->setHessian(H);
        laplace_cache_->buildGrid();
        // Note: fit() requires a KernelBuilder + y. We defer fit to the
        // predict site so the closure captures the correct training data
        // at call time; mark the structural setup as valid.
        laplace_fit_valid_ = true;
        return true;
    } catch (const std::exception&) {
        laplace_fit_valid_ = false;
        return false;
    }
}

void GaussianProcessRegression::calculatePotentialLaplace(Observation& image1)
{
    // Fall back to MAP if the Laplace grid cannot be built (non-PD
    // Hessian, directional oracle guard, etc.). Safe to call at any
    // point in the GPR lifetime.
    if (!ensureLaplaceFit() || !laplace_cache_) {
        calculatePotential(image1);
        return;
    }

    const auto& theta_star = laplace_cache_->gridPoints().empty()
                                 ? Eigen::VectorXd{}
                                 : Eigen::VectorXd{};  // unused; cache stores grid
    (void)theta_star;
    const std::vector<Eigen::VectorXd>& theta_grid = laplace_cache_->gridPoints();
    const Eigen::VectorXd& w_grid = laplace_cache_->gridWeights();
    const int K = static_cast<int>(theta_grid.size());
    if (K == 0 || R_matrix.size() == 0) {
        calculatePotential(image1);
        return;
    }

    // ---- Save the current kernel state so grid iteration can reset it ----
    const double saved_magn = sexpat_cov_func->getMagnSigma2();
    FieldMatrixd saved_ls = sexpat_cov_func->getLengthScaleRef();
    const double saved_sigma2 = sigma2;

    // Targets needed by evaluateEnergy + calculateMeanPrediction.
    // Reassemble from the current training data (R_matrix holds the
    // assembled-with-repetition R; b was set by the most-recent MAP
    // decomposition and is the right-hand side for back_solve).
    // b = L^{-1} y (forward-solve convention in calculateMeanPrediction), so
    // the training targets y are reconstructed via y = L * b, NOT
    // back_solve(L, b) which would return a = L^{-T} b = K^{-1} y.
    const Eigen::VectorXd y_train = b.size() > 0
        ? Eigen::VectorXd(L.triangularView<Eigen::Lower>() * b)
        : Eigen::VectorXd{};
    if (y_train.size() == 0) {
        sexpat_cov_func->setMagnSigma2(saved_magn);
        sexpat_cov_func->getLengthScaleRef() = saved_ls;
        sigma2 = saved_sigma2;
        calculatePotential(image1);
        return;
    }
    // y_train here approximates the stacked [E; G] vector that the GPR
    // internally assembled; reusing b via L*alpha = L*(L'\b) = b is a
    // reconstruction of L * a = y (since a = L'\(L\y)). For our purpose
    // of re-evaluating calculateMeanPrediction at new hyperparameters
    // we just need a right-hand side that back_solves through L_new;
    // the exact y_train reconstruction works for Gaussian likelihood.

    // Prepare accumulators for mu_k, var_k, phi_k.
    const int N_im = static_cast<int>(image1.R.rows());
    const int D = static_cast<int>(image1.R.cols());
    std::vector<FieldMatrixd> mu_E(K), mu_G(K);
    std::vector<double> phi(K);
    bool any_valid = false;

    for (int k = 0; k < K; ++k) {
        const Eigen::VectorXd& th = theta_grid[k];
        // theta = (log magn, log ls..., log noise); apply to the kernel state.
        sexpat_cov_func->setMagnSigma2(std::exp(th(0)));
        const int n_ls = static_cast<int>(saved_ls.size());
        for (int i = 0; i < n_ls && (1 + i) < th.size() - 1; ++i) {
            sexpat_cov_func->getLengthScaleRef()(0, i) = std::exp(th(1 + i));
        }
        sigma2 = std::exp(th(th.size() - 1));

        // Refresh Cholesky + mean prediction at theta_k.
        if (!decomposeCovarianceMatrix(R_matrix, R_indices)) {
            phi[k] = std::numeric_limits<double>::infinity();
            continue;
        }
        calculateMeanPrediction(y_train);
        calculatePosteriorMeanPrediction();
        phi[k] = 0.5 * (y_train.dot(a) + L.diagonal().array().log().sum() * 2.0
                        + y_train.size() * std::log(2.0 * M_PI));

        // Per-grid predictive mean at image1. We call calculatePotential
        // into a scratch Observation so it does not stomp mu_E[k-1]'s slot.
        Observation scratch = image1;
        calculatePotential(scratch);
        mu_E[k] = scratch.E;
        mu_G[k] = scratch.G;
        any_valid = true;
    }

    // ---- Restore original state and cached MAP Cholesky ----
    sexpat_cov_func->setMagnSigma2(saved_magn);
    sexpat_cov_func->getLengthScaleRef() = saved_ls;
    sigma2 = saved_sigma2;
    if (!decomposeCovarianceMatrix(R_matrix, R_indices)) {
        // Unrecoverable; emit NaN and return.
        image1.E.resize(1, N_im);
        image1.G.resize(N_im, D);
        image1.E.setConstant(std::numeric_limits<double>::quiet_NaN());
        image1.G.setConstant(std::numeric_limits<double>::quiet_NaN());
        ++num_of_potential_calls;
        return;
    }
    calculateMeanPrediction(y_train);
    calculatePosteriorMeanPrediction();

    if (!any_valid) {
        calculatePotential(image1);
        return;
    }

    // Compute rho_k = exp(-Delta phi_k); Delta phi_k subtracts the
    // quadratic Laplace surrogate. We do a max-shift for numerical
    // stability (mirrors BMA and LaplaceINLA::fit).
    double phi_min = std::numeric_limits<double>::infinity();
    for (int k = 0; k < K; ++k)
        if (std::isfinite(phi[k])) phi_min = std::min(phi_min, phi[k]);
    Eigen::VectorXd w_final(K);
    double Z = 0.0;
    for (int k = 0; k < K; ++k) {
        const double rho = std::isfinite(phi[k]) ? std::exp(-(phi[k] - phi_min))
                                                 : 0.0;
        w_final(k) = w_grid(k) * rho;
        Z += w_final(k);
    }
    if (!(Z > 0.0)) {
        calculatePotential(image1);
        return;
    }
    w_final /= Z;

    // Accumulate mixture mean into image1.E / image1.G.
    image1.E.resize(1, N_im);
    image1.G.resize(N_im, D);
    image1.E.setZero();
    image1.G.setZero();
    for (int k = 0; k < K; ++k) {
        if (!(w_final(k) > 0.0) || mu_E[k].size() == 0) continue;
        image1.E += w_final(k) * mu_E[k];
        image1.G += w_final(k) * mu_G[k];
    }
    ++num_of_potential_calls;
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
    const int max_retries = 3;  // To prevent potential infinite loops
    int retry_count = 0;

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
            log_man << "Numerical optimization failed. Aborting optimization "
                       "attempts.\n";
            setParameters(
                optimized_parameters);  // Set the (likely poor) parameters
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
                log_man
                    << "Instability detected. Re-running optimization with an "
                       "increased dataset. Attempt "
                    << retry_count << "/" << max_retries << ".\n";
            } else {
                // Stability is acceptable, optimization is complete.
                log_man << "Hyperparameters appear stable. Finalizing "
                           "optimization.\n";
                break;  // Exit the while loop
            }
        } else {
            // no oscillation check, just exit
            break;  // Exit the while loop
        }
    }

    if (retry_count > max_retries) {
        log_man << "Warning: Reached max retries for optimization due to "
                   "persistent instability.\n";
    }

    // 5. Update the model's internal state using the full dataset and the last
    // successful set of hyperparameters.
    updateModelWithFullData(observation);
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
        optimization_observation.resizeToMatch(full_observation,
                                               num_valid_points);

        for (int i = 0; i < num_valid_points; ++i) {
            int idx = valid_indices[i];
            optimization_observation.copyRow(i, full_observation, idx);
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
            double max_min_dist = -1.0;
            int farthest_point_idx = -1;

            for (auto const& [idx, dist]: min_dists_map) {
                if (dist > max_min_dist) {
                    max_min_dist = dist;
                    farthest_point_idx = idx;
                }
            }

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
    optimization_observation.resizeToMatch(full_observation, num_final);

    for (int i = 0; i < num_final; ++i) {
        int idx = selected_indices[i];
        optimization_observation.copyRow(i, full_observation, idx);
    }

    return optimization_observation;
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
    Eigen::MatrixXd opt_R_matrix;
    Eigen::VectorXd opt_R_indices;
    Eigen::VectorXd opt_energy_and_gradient;

    aux_func.assembleMatrixOfRepetitiveCoordinates(opt_observation.R,
                                                   opt_R_matrix, opt_R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(opt_observation,
                                                 opt_energy_and_gradient);

    // Get current parameters to serve as the initial guess
    Eigen::VectorXd parameters_cf = sexpat_cov_func->combineParameters();
    Eigen::VectorXd old_parameters_cf = parameters_cf;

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
        log_man << "Hyperparameter instability detected! Flip ratio: "
                << flip_ratio << " > " << flip_threshold_ << "\n";

        int old_history = fps_options.history;
        fps_options.history =
            std::min(old_history + history_increment_, max_history_);

        log_man << "Increasing FPS history size from " << old_history << " to "
                << fps_options.history << "\n";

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

    // Assemble matrices with the full dataset
    aux_func.assembleMatrixOfRepetitiveCoordinates(full_observation.R, R_matrix,
                                                   R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(full_observation,
                                                 energy_and_gradient);

    // Re-decompose the covariance matrix with new hyperparameters and full data
    is_decomposed_succesfully = decomposeCovarianceMatrix(R_matrix, R_indices);
    alpha_valid_ = false;  // Invalidate cached alpha when covariance changes

    if (!is_decomposed_succesfully) {
        log_man << "Warning! Matrix L is not positive definite after "
                   "re-evaluation with full dataset.\n";
    } else {
        calculateMeanPrediction(energy_and_gradient);
        calculatePosteriorMeanPrediction();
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
