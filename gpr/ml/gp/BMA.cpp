// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Bayesian Model Averaging predict path. Carved out of the monolithic
// GaussianProcessRegression.cpp; same translation-unit-private helpers,
// same public method definitions, no behaviour change.

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <cmath>
#include <mutex>
#include <tuple>

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../BayesianModelAveraging.h"
#include "../GaussianProcessRegression.h"
#include "../laplace/ScopedKernelState.h"
#include "Helpers.h"

namespace gpr {

using detail::writeBMAOutput;

namespace {

// Five noise points on [log10(centre) - 2, log10(centre)], the span both
// centre sites pass to setGrid. Usable means pow(10, log10(centre)), the
// top endpoint, and every point setGrid stores are finite and positive.
// A finite centre can still rebuild as +inf, and the bottom point of a
// tiny centre can rebuild as zero.
bool modelAveragingNoiseGridIsUsable(double centre)
{
    if (!std::isfinite(centre) || !(centre > 0.0)) return false;
    const double log_centre = std::log10(centre);
    if (!std::isfinite(log_centre)) return false;
    const double rebuilt = std::pow(10.0, log_centre);
    if (!std::isfinite(rebuilt) || !(rebuilt > 0.0)) return false;

    const double log_min = log_centre - 2.0;
    const double log_max = log_centre + 0.0;
    if (!std::isfinite(log_min) || !std::isfinite(log_max) ||
        log_min > log_max) {
        return false;
    }
    constexpr int n_noise = 5;
    for (int i = 0; i < n_noise; ++i) {
        const double log_noise =
            log_min + (log_max - log_min) * i / (n_noise - 1);
        if (!std::isfinite(log_noise)) return false;
        const double noise = std::pow(10.0, log_noise);
        if (!std::isfinite(noise) || !(noise > 0.0)) return false;
    }
    const double top = std::pow(10.0, log_max);
    return std::isfinite(top) && top > 0.0;
}

// training_noise is sigma2 / y_scale^2. likelihood_noise is
// lik->getSigma2(), the value both diagonals subtract. Restoring the
// output scale without a rebuild leaves that value in the units of the
// last rebuild, so it is the physical variance only when that rebuild ran
// at unit scale. A non-positive physical variance keeps the unscaled 1e-6
// centre, and the grid does not follow a likelihood-only sigma2.
double modelAveragingNoiseCentre(double physical_sigma2, double training_noise,
                                 bool have_likelihood, double likelihood_noise)
{
    if (modelAveragingNoiseGridIsUsable(training_noise)) return training_noise;
    if (physical_sigma2 > 0.0 && have_likelihood &&
        modelAveragingNoiseGridIsUsable(likelihood_noise)) {
        return likelihood_noise;
    }
    return 1e-6;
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
    // sn^2* is the training-unit likelihood variance when that grid is
    // finite and positive, otherwise the likelihood noise subtracted
    // from both diagonals when that grid is finite and positive, and
    // otherwise the unscaled 1e-6 value. n_grid = 25. The grid is
    // evaluated fresh on every invocation.
    const auto& ls_ref = sexpat_cov_func->getLengthScaleRef();
    const double ls_star =
        (ls_ref.size() > 0 && std::isfinite(ls_ref(0, 0)) && ls_ref(0, 0) > 0.0)
            ? ls_ref(0, 0)
            : 1.0;
    const double training_noise = physicalToTrainingNoiseVariance(sigma2);
    const double sn2_star = modelAveragingNoiseCentre(
        sigma2, training_noise, lik_gaussian != nullptr,
        lik_gaussian ? lik_gaussian->getSigma2() : 0.0);
    const double log_ls_centre = std::log10(ls_star);
    const double log_sn_centre = std::log10(sn2_star);
    BayesianModelAveraging bma;
    bma.setGrid(log_ls_centre - 1.0, log_ls_centre + 1.0, 5,
                log_sn_centre - 2.0, log_sn_centre + 0.0, 5);

    // KernelBuilder: for each (ls, noise_var) pair, set the kernel
    // hyperparameters then assemble the noiseless training kernel,
    // the cross-covariance to the query points, and the test diagonal.
    // BMA::predict adds the noise diagonal itself.
    // BayesianModelAveraging::fit calls the builder from an OpenMP loop.
    // The assembly reads the model's kernel, its sigma2 and its geometry
    // caches, and a kernel cannot be copied per thread without copying the
    // model, so the builds take turns. Each grid point's factorization and
    // likelihood still run concurrently.
    std::mutex kernel_state;
    // Uniform likelihood variance is replaced by the grid value. The
    // excess over it is the virtual-row and robust-row noise. It stays
    // on the training kernel, and the predictive query prior adds the
    // same excess once.
    Eigen::VectorXd row_noise_excess = likelihoodDiagonal(R_matrix);
    Eigen::VectorXd query_noise_excess = likelihoodDiagonal(R_mod);
    if (lik_gaussian) {
        const double uniform = lik_gaussian->getSigma2();
        row_noise_excess.array() -= uniform;
        query_noise_excess.array() -= uniform;
    }
    auto builder = [this, &R_mod, &R_mod_ind, &kernel_state, &row_noise_excess,
                    &query_noise_excess](double ls, double noise_var)
        -> std::tuple<EigenMatrix, EigenMatrix, Eigen::VectorXd> {
        const std::lock_guard<std::mutex> lock(kernel_state);
        sexpat_cov_func->setLengthScale(ls);
        sigma2 = noise_var;

        // The log10 grid value is the observation noise. fit() adds it
        // inside the factorized likelihood and predict() adds it to the
        // training diagonal. The assembled kernel leaves out the
        // homoscedastic likelihood variance, which is not a second copy of
        // that parameter, and keeps the extra noise of virtual and robust
        // rows.
        EigenMatrix K_train;
        evaluateTrainingCovarianceMatrix(R_matrix, R_indices, K_train,
                                         /*serial_per_rank=*/false,
                                         /*include_constant=*/true,
                                         /*include_noise=*/false);
        K_train.diagonal() += row_noise_excess;

        EigenMatrix K_train_query;
        evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind,
                                 K_train_query);
        // BMA expects (n_query x n_train); evaluateCovarianceMatrix
        // returns (n_train x n_query). Transpose into the expected
        // shape.
        EigenMatrix K_cross = K_train_query.transpose();

        EigenMatrix K_query_query;
        evaluateTrainingCovarianceMatrix(R_mod, R_mod_ind, K_query_query,
                                         /*serial_per_rank=*/false,
                                         /*include_constant=*/true,
                                         /*include_noise=*/false);
        Eigen::VectorXd k_diag = K_query_query.diagonal();
        // include_noise is false, so this diagonal is the kernel prior
        // times (1 + eta). Dividing eta out leaves the kernel diagonal.
        // Predictive variance then adds this component's grid noise once,
        // then the extra noise of a query row that matches a robust or
        // virtual geometry. MAP adds that same extra through
        // likelihoodDiagonal, on top of its own likelihood variance.
        // Latent variance leaves both out.
        const double eta = kernelNuggetCoefficient(R_mod.rows());
        k_diag.array() /= 1.0 + eta;
        if (variance_convention_ == VarianceConvention::Predictive) {
            k_diag.array() += noise_var;
            k_diag += query_noise_excess;
        }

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
    if (!runBMAGrid(image1, pred) || !pred.mean.allFinite()) {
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
    if (!runBMAGrid(image1, pred) || !pred.variance.allFinite()) {
        calculateMapVarianceInTrainingUnits(image1);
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

GaussianProcessRegression::MixtureMeanHessianStatus
GaussianProcessRegression::calculateBmaMixtureMeanHessianVector(
    const Coord& R, const Eigen::VectorXd& direction,
    Eigen::VectorXd& hessian_vector)
{
    hessian_vector.resize(0);
    const Eigen::Index dof = R.cols();
    if (uncertainty_mode_ != UncertaintyMode::BMA ||
        atomic_environment_model_ || active_posterior_ ||
        sexpat_cov_func == nullptr || R.rows() != 1 ||
        direction.size() != dof || dof <= 0 || !R.allFinite() ||
        !direction.allFinite() || R_matrix.size() == 0 ||
        energy_and_gradient.size() == 0 || !energy_and_gradient.allFinite()) {
        return MixtureMeanHessianStatus::NotApplicable;
    }

    {
        laplace::ScopedKernelState guard(*sexpat_cov_func, sigma2,
                                         lik_gaussian.get());
        const auto& ls_ref = sexpat_cov_func->getLengthScaleRef();
        const double ls_star =
            (ls_ref.size() > 0 && std::isfinite(ls_ref(0, 0)) &&
             ls_ref(0, 0) > 0.0)
                ? ls_ref(0, 0)
                : 1.0;
        // Same centre as runBMAGrid.
        const double training_noise = physicalToTrainingNoiseVariance(sigma2);
        const double sn2_star = modelAveragingNoiseCentre(
            sigma2, training_noise, lik_gaussian != nullptr,
            lik_gaussian ? lik_gaussian->getSigma2() : 0.0);
        const double log_ls_min = std::log10(ls_star) - 1.0;
        const double log_ls_max = std::log10(ls_star) + 1.0;
        const double log_sn_min = std::log10(sn2_star) - 2.0;
        const double log_sn_max = std::log10(sn2_star);
        constexpr int n_ls = 5;
        constexpr int n_noise = 5;
        BayesianModelAveraging bma;
        bma.setGrid(log_ls_min, log_ls_max, n_ls, log_sn_min, log_sn_max,
                    n_noise);

        const Eigen::VectorXd y = energy_and_gradient;
        // The fit calls this from an OpenMP loop; see runBMAGrid.
        std::mutex kernel_state;
        Eigen::VectorXd row_noise_excess = likelihoodDiagonal(R_matrix);
        if (lik_gaussian) row_noise_excess.array() -= lik_gaussian->getSigma2();
        auto train_only = [this, &kernel_state, &row_noise_excess](
                              double ls, double noise_var)
            -> std::tuple<EigenMatrix, EigenMatrix, Eigen::VectorXd> {
            const std::lock_guard<std::mutex> lock(kernel_state);
            sexpat_cov_func->setLengthScale(ls);
            sigma2 = noise_var;
            EigenMatrix K_train;
            evaluateTrainingCovarianceMatrix(R_matrix, R_indices, K_train,
                                             /*serial_per_rank=*/false,
                                             /*include_constant=*/true,
                                             /*include_noise=*/false);
            K_train.diagonal() += row_noise_excess;
            return {std::move(K_train), EigenMatrix(), Eigen::VectorXd()};
        };
        bma.fit(y, train_only);
        const std::vector<double>& weights = bma.getWeights();
        if (weights.size() != static_cast<std::size_t>(n_ls * n_noise))
            return MixtureMeanHessianStatus::Refused;
        bool weights_finite = true;
        for (double weight: weights) {
            if (!std::isfinite(weight)) {
                weights_finite = false;
                break;
            }
        }

        const Eigen::VectorXd position = R.row(0).transpose();
        Eigen::VectorXd sum = Eigen::VectorXd::Zero(dof);
        bool visited = false;
        std::size_t idx = 0;
        for (int i = 0; i < n_ls && weights_finite; ++i) {
            const double log_ls =
                log_ls_min + (log_ls_max - log_ls_min) * i / (n_ls - 1);
            for (int j = 0; j < n_noise; ++j, ++idx) {
                if (weights[idx] < 1e-15) continue;
                const double log_noise =
                    log_sn_min + (log_sn_max - log_sn_min) * j / (n_noise - 1);
                const double ls = std::pow(10.0, log_ls);
                const double noise_var = std::pow(10.0, log_noise);
                sexpat_cov_func->setLengthScale(ls);
                sigma2 = noise_var;
                EigenMatrix K_XX;
                evaluateTrainingCovarianceMatrix(
                    R_matrix, R_indices, K_XX, /*serial_per_rank=*/false,
                    /*include_constant=*/true, /*include_noise=*/false);
                if (K_XX.rows() != y.size() || K_XX.cols() != y.size() ||
                    !K_XX.allFinite()) {
                    return MixtureMeanHessianStatus::Refused;
                }
                K_XX.diagonal() += row_noise_excess;
                K_XX.diagonal().array() += noise_var;
                Eigen::LLT<EigenMatrix> llt(K_XX);
                if (llt.info() != Eigen::Success)
                    return MixtureMeanHessianStatus::Refused;
                const Eigen::VectorXd alpha = llt.solve(y);
                Eigen::VectorXd action;
                if (!alpha.allFinite() ||
                    !kernelMixtureComponentHessian(alpha, position, direction,
                                                   action)) {
                    return MixtureMeanHessianStatus::Refused;
                }
                sum.noalias() += weights[idx] * action;
                visited = true;
            }
        }
        if (visited) {
            if (!finishMixtureMeanHessian(std::move(sum), R, direction,
                                          hessian_vector))
                return MixtureMeanHessianStatus::Refused;
            return MixtureMeanHessianStatus::Computed;
        }
    }
    // No component was visited, so calculatePotentialBMA uses the MAP
    // mean. Contract that mean after the grid has restored the kernel.
    return calculateMapFallbackMeanHessianVector(R, direction, hessian_vector);
}

}  // namespace gpr
