// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

// Bayesian Model Averaging predict path. Carved out of the monolithic
// GaussianProcessRegression.cpp; same translation-unit-private helpers,
// same public method definitions, no behaviour change.

#include "../GaussianProcessRegression.h"

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../BayesianModelAveraging.h"
#include "../laplace/ScopedKernelState.h"

#include <Eigen/Core>
#include <cmath>
#include <tuple>

namespace gpr {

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

}  // namespace gpr
