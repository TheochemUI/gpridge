// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <cmath>
#include <tuple>

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../BayesianModelAveraging.h"
#include "../GaussianProcessRegression.h"
#include "../laplace/ScopedKernelState.h"
#include "Helpers.h"

namespace gpr {

using detail::writeBMAOutput;

namespace {

constexpr int kNoisePoints = 5;

// Five noise points on [log10(centre) - 2, log10(centre)], the span
// passed to setGrid. Usable means pow(10, log10(centre)), the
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
    for (int i = 0; i < kNoisePoints; ++i) {
        const double log_noise =
            log_min + (log_max - log_min) * i / (kNoisePoints - 1);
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

Eigen::VectorXd GaussianProcessRegression::bmaNoiseExcess(
    const Coord& rows) const
{
    Eigen::VectorXd excess = likelihoodDiagonal(rows);
    if (lik_gaussian) excess.array() -= lik_gaussian->getSigma2();
    return excess;
}

EigenMatrix GaussianProcessRegression::bmaTrainingKernel(
    double length, const Eigen::VectorXd& excess)
{
    sexpat_cov_func->setLengthScale(length);
    EigenMatrix training;
    evaluateTrainingCovarianceMatrix(
        R_matrix, R_indices, training, /*serial_per_rank=*/false,
        /*include_constant=*/true, /*include_noise=*/false);
    training.diagonal() += excess;
    return training;
}

BayesianModelAveraging GaussianProcessRegression::fitBmaGrid(
    const Eigen::VectorXd& excess)
{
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
                log_sn_centre - 2.0, log_sn_centre, kNoisePoints);

    bma.fitNoiseSweep(energy_and_gradient, [&](double length) {
        return bmaTrainingKernel(length, excess);
    });
    return bma;
}

bool GaussianProcessRegression::runBMAGrid(Observation& image1,
                                           BMAPrediction& pred_out)
{
    if (R_matrix.size() == 0 || sexpat_cov_func == nullptr ||
        energy_and_gradient.size() == 0)
        return false;

    const Index_t N_im = static_cast<Index_t>(image1.R.rows());
    const Index_t D = static_cast<Index_t>(image1.R.cols());
    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);

    laplace::ScopedKernelState guard(*sexpat_cov_func, sigma2,
                                     lik_gaussian.get());
    const auto row_excess = bmaNoiseExcess(R_matrix);
    const auto query_excess = bmaNoiseExcess(R_mod);
    const auto bma = fitBmaGrid(row_excess);

    // Noise varies fastest. Keep just the current length scale's blocks
    // and add observation noise to copies, never to the cached diagonal.
    EigenMatrix training, cross;
    Eigen::VectorXd prior;
    double cached_length = 0.0;
    auto builder = [&](double length, double noise)
        -> std::tuple<EigenMatrix, EigenMatrix, Eigen::VectorXd> {
        if (training.size() == 0 || length != cached_length) {
            training = bmaTrainingKernel(length, row_excess);
            EigenMatrix train_query;
            evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind,
                                     train_query);
            cross = train_query.transpose();
            EigenMatrix query;
            evaluateTrainingCovarianceMatrix(
                R_mod, R_mod_ind, query, /*serial_per_rank=*/false,
                /*include_constant=*/true, /*include_noise=*/false);
            prior = query.diagonal();
            prior.array() /= 1.0 + kernelNuggetCoefficient(R_mod.rows());
            cached_length = length;
        }
        Eigen::VectorXd diagonal = prior;
        if (variance_convention_ == VarianceConvention::Predictive) {
            diagonal.array() += noise;
            diagonal += query_excess;
        }
        return {training, cross, std::move(diagonal)};
    };
    pred_out = bma.predict(energy_and_gradient, builder);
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
        const auto row_excess = bmaNoiseExcess(R_matrix);
        const auto bma = fitBmaGrid(row_excess);
        const auto& weights = bma.getWeights();
        const Eigen::VectorXd position = R.row(0).transpose();
        Eigen::VectorXd sum = Eigen::VectorXd::Zero(dof);
        bool visited = false;
        EigenMatrix training;
        double cached_length = 0.0;
        for (std::size_t i = 0; i < weights.size(); ++i) {
            if (!std::isfinite(weights[i]))
                return MixtureMeanHessianStatus::Refused;
            if (weights[i] < 1e-15) continue;
            const auto [length, noise] = bma.gridPoint(i);
            if (training.size() == 0 || length != cached_length) {
                training = bmaTrainingKernel(length, row_excess);
                cached_length = length;
            }
            EigenMatrix covariance = training;
            covariance.diagonal().array() += noise;
            Eigen::LLT<EigenMatrix> llt(covariance);
            if (llt.info() != Eigen::Success)
                return MixtureMeanHessianStatus::Refused;
            const Eigen::VectorXd alpha = llt.solve(energy_and_gradient);
            Eigen::VectorXd action;
            if (!alpha.allFinite() ||
                !kernelMixtureComponentHessian(alpha, position, direction,
                                               action))
                return MixtureMeanHessianStatus::Refused;
            sum.noalias() += weights[i] * action;
            visited = true;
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
