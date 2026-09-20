// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.

#include "../GaussianProcessRegression.h"
#include "LaplacePosteriorTypes.h"

#include <memory>
#include <utility>

namespace gpr {

struct GaussianProcessRegression::HyperparameterPosterior::State {
    const GaussianProcessRegression* source = nullptr;
    Eigen::VectorXd mode;
    std::vector<Eigen::VectorXd> points;
    Eigen::VectorXd weights;
    LaplaceINLA laplace;
    LengthScaleFitState length_scales;
    FieldMatrixi pair_types;
    FieldMatrixi atomic_numbers;
    double mean = 0.0;
    double scale = 1.0;
    double likelihood_variance = 0.0;
    double constant_variance = 0.0;
    double jitter_variance = 0.0;
    bool charted = false;
};

std::span<const Eigen::VectorXd>
GaussianProcessRegression::HyperparameterPosterior::points() const noexcept
{
    return state_ ? std::span<const Eigen::VectorXd>(state_->points)
                  : std::span<const Eigen::VectorXd>();
}

std::span<const double>
GaussianProcessRegression::HyperparameterPosterior::weights() const noexcept
{
    return state_ ? std::span<const double>(state_->weights.data(),
                     static_cast<std::size_t>(state_->weights.size()))
                  : std::span<const double>();
}

GaussianProcessRegression::HyperparameterPosterior
GaussianProcessRegression::retainHyperparameterPosterior()
{
    if ((uncertainty_mode_ != UncertaintyMode::EB &&
         uncertainty_mode_ != UncertaintyMode::LAPLACE) ||
        !ensureLaplacePosterior())
        return {};
    return currentHyperparameterPosterior();
}

GaussianProcessRegression::HyperparameterPosterior
GaussianProcessRegression::currentHyperparameterPosterior() const
{
    HyperparameterPosterior result;
    if (uncertainty_mode_ != UncertaintyMode::EB &&
        uncertainty_mode_ != UncertaintyMode::LAPLACE)
        return result;
    if (!pending_hyperparameter_posterior_.empty() &&
        hyperparameterPosteriorCompatible(pending_hyperparameter_posterior_))
        return pending_hyperparameter_posterior_;
    if (!laplace_posterior_ || !laplace_posterior_->valid ||
        !laplace_posterior_->signature.stamp.matches(
            currentLaplacePosteriorStamp()))
        return result;
    auto state = std::make_shared<HyperparameterPosterior::State>();
    state->source = this;
    state->mode = packInlaHyperparameters();
    state->laplace = laplace_posterior_->laplace;
    state->length_scales = lengthScaleFitState();
    state->pair_types = atoms_config.pairtype;
    state->atomic_numbers = atoms_config.atomicNrs;
    state->mean = y_mean_;
    state->scale = y_scale_;
    state->likelihood_variance = likelihoodNoiseVariance();
    state->constant_variance = const_cov_fun->getConstSigma2();
    state->jitter_variance = jitter_sigma2;
    state->charted = sexpat_cov_func->usesManifoldChart();
    for (const auto& factor: laplace_posterior_->factors) {
        if (factor.valid && factor.weight > 0.0)
            state->points.push_back(factor.theta);
    }
    state->weights.resize(static_cast<Eigen::Index>(state->points.size()));
    Eigen::Index index = 0;
    for (const auto& factor: laplace_posterior_->factors) {
        if (factor.valid && factor.weight > 0.0)
            state->weights(index++) = factor.weight;
    }
    result.state_ = std::move(state);
    return result;
}

bool GaussianProcessRegression::hyperparameterPosteriorCompatible(
    const HyperparameterPosterior& posterior) const
{
    using detail::matrixExactlyEqual;
    if (!posterior.state_ || !sexpat_cov_func || !const_cov_fun)
        return false;
    const auto& source = *posterior.state_;
    if (source.source != this &&
        (source.charted || sexpat_cov_func->usesManifoldChart()))
        return false;
    if (!matrixExactlyEqual(source.mode, packInlaHyperparameters()) ||
        source.length_scales != lengthScaleFitState() ||
        !matrixExactlyEqual(source.pair_types, atoms_config.pairtype) ||
        !matrixExactlyEqual(source.atomic_numbers, atoms_config.atomicNrs) ||
        source.mean != y_mean_ || source.scale != y_scale_ ||
        source.likelihood_variance != likelihoodNoiseVariance() ||
        source.constant_variance != const_cov_fun->getConstSigma2() ||
        source.jitter_variance != jitter_sigma2)
        return false;
    return true;
}

bool GaussianProcessRegression::conditionOnHyperparameterPosterior(
    const HyperparameterPosterior& posterior)
{
    if (!hyperparameterPosteriorCompatible(posterior)) return false;
    pending_hyperparameter_posterior_ = posterior;
    laplace_posterior_.reset();
    ++laplace_model_revision_;
    return true;
}

bool GaussianProcessRegression::buildHyperparameterPosterior(
    const HyperparameterPosterior& posterior,
    const LaplacePosteriorSignature& signature, LaplacePosteriorState& candidate)
{
    if (!hyperparameterPosteriorCompatible(posterior) ||
        !signature.stamp.validForPosterior())
        return false;
    const auto& source = *posterior.state_;
    if (!buildUniformParticlePosteriorState(source.points, signature, candidate))
        return false;
    for (std::size_t k = 0; k < candidate.factors.size(); ++k) {
        if (!candidate.factors[k].valid) return false;
        candidate.factors[k].weight = source.weights(static_cast<Eigen::Index>(k));
    }
    candidate.laplace = source.laplace;
    return true;
}

}  // namespace gpr
