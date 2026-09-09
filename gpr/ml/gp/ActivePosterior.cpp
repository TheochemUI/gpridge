// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem
// See LICENSE for details.

#include <stdexcept>
#include <utility>

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../../covariance_functions/KernelOperator.h"
#include "../ConditionalPosterior.h"
#include "../GaussianProcessRegression.h"
#include "../JointObservation.h"
#include "LaplacePosteriorTypes.h"

namespace gpr {
namespace {

Eigen::VectorXd observationChannels(const Observation& observation)
{
    Eigen::VectorXd values;
    aux::AuxiliaryFunctionality{}.assembleVectorFromEnergyAndGradient(
        observation, values);
    return values;
}

void assignObservationChannels(const Eigen::VectorXd& values,
                               Observation& observation)
{
    const Eigen::Index n = observation.R.rows();
    observation.E.resize(1, n);
    observation.E.row(0) = values.head(n).transpose();
    observation.G.resize(n, observation.R.cols());
    for (Eigen::Index d = 0; d < observation.R.cols(); ++d)
        observation.G.col(d) = values.segment((d + 1) * n, n);
}

bool hasFullFitPrefix(const Observation& full, const Observation& background)
{
    const Eigen::Index n = background.R.rows();
    if (n == 0 || full.R.rows() <= n || full.R.cols() != background.R.cols())
        return false;
    if (!(full.R.topRows(n).array() == background.R.array()).all() ||
        !(full.G.topRows(n).array() == background.G.array()).all())
        return false;
    for (Eigen::Index row = 0; row < n; ++row)
        if (full.E.data()[row] != background.E.data()[row]) return false;
    return true;
}

}  // namespace

struct GaussianProcessRegression::ActivePosteriorState {
    Observation observations;
    std::shared_ptr<const KernelOperator> kernel;
    ConditionalPosterior posterior;
    LaplacePosteriorStamp background;
    double output_mean;
    double output_scale;
    bool hssvd;

    ActivePosteriorState(Observation data,
                         std::shared_ptr<const KernelOperator> active_kernel,
                         ConditionalPosterior fitted,
                         LaplacePosteriorStamp background_stamp, double mean,
                         double scale, bool use_hssvd)
        : observations(std::move(data)),
          kernel(std::move(active_kernel)),
          posterior(std::move(fitted)),
          background(std::move(background_stamp)),
          output_mean(mean),
          output_scale(scale),
          hssvd(use_hssvd)
    {
    }
};

Eigen::Index GaussianProcessRegression::activePosteriorObservationCount()
    const noexcept
{
    return active_posterior_ ? active_posterior_->observations.R.rows() : 0;
}

std::shared_ptr<const KernelOperator>
GaussianProcessRegression::makeActiveCovarianceOperator(
    const Eigen::VectorXd& theta,
    const std::vector<bool>& active_lengths) const
{
    if (!sexpat_cov_func || sexpat_cov_func->usesManifoldChart() ||
        theta.size() != sexpat_cov_func->getLengthScaleRef().size() + 1 ||
        active_lengths.size() + 1 != static_cast<std::size_t>(theta.size()) ||
        !theta.allFinite())
        throw std::invalid_argument("invalid active pair-kernel parameters");
    for (Eigen::Index i = 0; i < theta.size(); ++i) {
        if (i > 0 && !active_lengths[static_cast<std::size_t>(i - 1)]) continue;
        const double value = std::exp(theta(i));
        if (!(value > 0.0) || !std::isfinite(value))
            throw std::invalid_argument("invalid active pair-kernel scale");
    }
    auto primitive = std::make_shared<SexpatCF>(*sexpat_cov_func);
    primitive->clearDistanceCache();
    primitive->setParameters(theta);
    for (std::size_t i = 0; i < active_lengths.size(); ++i)
        if (!active_lengths[i])
            primitive->getLengthScaleRef().data()[i] =
                std::numeric_limits<double>::infinity();
    return std::make_shared<Sexpat>(std::move(primitive));
}

void GaussianProcessRegression::requireActivePosteriorBackground() const
{
    if (!active_posterior_ || !is_decomposed_succesfully ||
        uncertainty_mode_ != UncertaintyMode::MAP ||
        !active_posterior_->background.matches(
            currentLaplacePosteriorStamp()) ||
        active_posterior_->output_mean != y_mean_ ||
        active_posterior_->output_scale != y_scale_ ||
        active_posterior_->hssvd != use_hssvd_backend_)
        throw std::logic_error(
            "active posterior requires its unchanged fitted background");
}

bool GaussianProcessRegression::conditionActivePosterior(
    const Observation& full_observation,
    std::shared_ptr<const KernelOperator> active_kernel)
{
    detail::requireJointTrainingObservation(
        full_observation,
        "GaussianProcessRegression::conditionActivePosterior");
    if (!is_decomposed_succesfully ||
        uncertainty_mode_ != UncertaintyMode::MAP || rff_replaces_exact_ ||
        !lik_gaussian ||
        !hasFullFitPrefix(full_observation, full_fit_observations_))
        return false;
    if (active_posterior_) requireActivePosteriorBackground();

    const Eigen::Index n =
        full_observation.R.rows() - full_fit_observations_.R.rows();
    Observation added;
    added.R = full_observation.R.bottomRows(n);
    added.G = full_observation.G.bottomRows(n);
    added.E = Eigen::Map<const Eigen::VectorXd>(full_observation.E.data(),
                                                full_observation.E.size())
                  .tail(n);
    Observation background_mean;
    background_mean.R = added.R;
    calculateBackgroundPotentialDispatched(background_mean);
    EigenMatrix background_covariance;
    calculateBackgroundObservationPosteriorCovariance(
        added.R, background_covariance, false);

    EigenMatrix rows;
    Eigen::VectorXd indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        added.R, rows, indices);
    Eigen::VectorXd physical_noise = likelihoodDiagonal(rows);
    physical_noise.array() += jitter_sigma2;
    physical_noise *= outputVarianceScaleSquared();
    ConditionalPosterior posterior(
        std::move(background_covariance),
        observationChannels(added) - observationChannels(background_mean),
        std::move(physical_noise));
    EigenMatrix active = EigenMatrix::Zero(rows.rows(), rows.rows());
    if (active_kernel)
        active = active_kernel->jointEnergyGradientCovariance(added.R);
    if (!posterior.condition(active)) return false;

    active_posterior_ = std::make_shared<const ActivePosteriorState>(
        std::move(added), std::move(active_kernel), std::move(posterior),
        currentLaplacePosteriorStamp(), y_mean_, y_scale_, use_hssvd_backend_);
    ++factor_epoch_;
    return true;
}

void GaussianProcessRegression::activePosteriorCovarianceBlocks(
    const EigenMatrix& positions, EigenMatrix& prior, EigenMatrix& cross)
{
    requireActivePosteriorBackground();
    const auto& state = *active_posterior_;
    const Eigen::Index n = positions.rows();
    const Eigen::Index m = state.observations.R.rows();
    const Eigen::Index dimensions = positions.cols();
    if (dimensions != state.observations.R.cols() || !positions.allFinite())
        throw std::invalid_argument("invalid active posterior query geometry");
    if (n == 0) {
        prior.resize(0, 0);
        cross.resize(0, m * (dimensions + 1));
        return;
    }
    if (detail::matrixExactlyEqual(positions, state.observations.R)) {
        calculateBackgroundObservationPosteriorCovariance(positions, prior,
                                                          false);
        if (state.kernel)
            prior += state.kernel->jointEnergyGradientCovariance(positions);
        cross = prior;
        return;
    }

    EigenMatrix combined(n + m, dimensions), background;
    combined.topRows(n) = positions;
    combined.bottomRows(m) = state.observations.R;
    calculateBackgroundObservationPosteriorCovariance(combined, background,
                                                      false);
    prior.resize(n * (dimensions + 1), n * (dimensions + 1));
    cross.resize(n * (dimensions + 1), m * (dimensions + 1));
    for (Eigen::Index channel = 0; channel <= dimensions; ++channel) {
        for (Eigen::Index other = 0; other <= dimensions; ++other) {
            prior.block(channel * n, other * n, n, n) =
                background.block(channel * (n + m), other * (n + m), n, n);
            cross.block(channel * n, other * m, n, m) =
                background.block(channel * (n + m), other * (n + m) + n, n, m);
        }
    }
    if (state.kernel) {
        prior += state.kernel->jointEnergyGradientCovariance(positions);
        cross += state.kernel->jointEnergyGradientCrossCovariance(
            positions, state.observations.R);
    }
}

void GaussianProcessRegression::calculateActivePosteriorMean(
    Observation& observation)
{
    requireActivePosteriorBackground();
    if (observation.R.rows() == 0) {
        observation.E.resize(1, 0);
        observation.G.resize(0, observation.R.cols());
        return;
    }
    calculateBackgroundPotentialDispatched(observation);
    EigenMatrix prior, cross;
    activePosteriorCovarianceBlocks(observation.R, prior, cross);
    assignObservationChannels(active_posterior_->posterior.predictMean(
                                  observationChannels(observation), cross),
                              observation);
}

void GaussianProcessRegression::calculateActivePosteriorCovariance(
    const EigenMatrix& positions, EigenMatrix& covariance)
{
    EigenMatrix prior, cross;
    activePosteriorCovarianceBlocks(positions, prior, cross);
    covariance = active_posterior_->posterior.predictCovariance(prior, cross);
}

void GaussianProcessRegression::calculateActivePosteriorVariance(
    Observation& observation)
{
    EigenMatrix covariance;
    calculateActivePosteriorCovariance(observation.R, covariance);
    Eigen::VectorXd variance = covariance.diagonal();
    if (variance_convention_ == VarianceConvention::Predictive) {
        EigenMatrix rows;
        Eigen::VectorXd indices;
        aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
            observation.R, rows, indices);
        variance += likelihoodDiagonal(rows) * outputVarianceScaleSquared();
    }
    assignObservationChannels(variance, observation);
}

}  // namespace gpr
