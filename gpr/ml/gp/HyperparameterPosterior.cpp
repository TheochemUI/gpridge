// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <algorithm>
#include <iterator>
#include <memory>
#include <utility>

#include "../GaussianProcessRegression.h"
#include "LaplacePosteriorTypes.h"

namespace gpr {

namespace {

// Moving coordinates belong to the conditioning rows. Atom roles, frozen
// geometry and the periodic descriptor domain define the random function.
bool sameDescriptorDomain(const AtomsConfiguration& lhs,
                          const AtomsConfiguration& rhs)
{
    using detail::matrixExactlyEqual;
    return lhs.n_pt == rhs.n_pt && lhs.pair_cutoff == rhs.pair_cutoff &&
           lhs.pair_cutoff_width == rhs.pair_cutoff_width &&
           std::equal(std::begin(lhs.cell), std::end(lhs.cell),
                      std::begin(rhs.cell)) &&
           matrixExactlyEqual(lhs.atomicNrs, rhs.atomicNrs) &&
           matrixExactlyEqual(lhs.is_frozen, rhs.is_frozen) &&
           matrixExactlyEqual(lhs.type, rhs.type) &&
           matrixExactlyEqual(lhs.pairtype, rhs.pairtype) &&
           matrixExactlyEqual(lhs.atoms_mov.type, rhs.atoms_mov.type) &&
           matrixExactlyEqual(lhs.atoms_froz_active.type,
                              rhs.atoms_froz_active.type) &&
           matrixExactlyEqual(lhs.atoms_froz_active.positions,
                              rhs.atoms_froz_active.positions) &&
           matrixExactlyEqual(lhs.atoms_froz_inactive.type,
                              rhs.atoms_froz_inactive.type) &&
           matrixExactlyEqual(lhs.atoms_froz_inactive.positions,
                              rhs.atoms_froz_inactive.positions);
}

}  // namespace

struct GaussianProcessRegression::HyperparameterPosterior::State {
    const GaussianProcessRegression* source = nullptr;
    Eigen::VectorXd mode;
    std::vector<Eigen::VectorXd> points;
    Eigen::VectorXd weights;
    LaplaceINLA laplace;
    LengthScaleFitState length_scales;
    AtomsConfiguration atoms;
    AtomsConfiguration kernel_atoms;
    GPModelProfile profile = GPModelProfile::EXTENDED;
    double mean = 0.0;
    double scale = 1.0;
    double likelihood_variance = 0.0;
    double constant_variance = 0.0;
    double jitter_variance = 0.0;
    bool zbl_mean = false;
    bool ff_mean = false;
    std::shared_ptr<const priors::SurfacePriorMean> surface_mean;
    bool learns_likelihood_noise = false;
    std::shared_ptr<const geometry::InternalCoordinateChart> chart;
    std::shared_ptr<const GeodesicHeatEnergyForceKernel> heat;
    std::shared_ptr<const KernelOperator> additive_kernel;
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
    return state_ ? std::span<const double>(
                        state_->weights.data(),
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
    state->atoms = atoms_config;
    state->kernel_atoms = sexpat_cov_func->getConfInfo();
    state->profile = model_profile_;
    state->mean = y_mean_;
    state->scale = y_scale_;
    state->likelihood_variance = likelihoodNoiseVariance();
    state->constant_variance = const_cov_fun->getConstSigma2();
    state->jitter_variance = jitter_sigma2;
    state->zbl_mean = use_zbl_prior_mean_;
    state->ff_mean = use_ff_prior_mean_;
    state->surface_mean = surface_prior_mean_;
    state->learns_likelihood_noise = theta_includes_likelihood_noise_;
    state->chart = sexpat_cov_func->manifoldChart();
    state->heat = sexpat_cov_func->geodesicHeatKernel();
    state->additive_kernel = sexpat_cov_func->additiveKernel();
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
    if (!posterior.state_ || !sexpat_cov_func || !const_cov_fun) return false;
    const auto& source = *posterior.state_;
    if (source.source != this &&
        (source.chart || sexpat_cov_func->usesManifoldChart()))
        return false;
    if (!matrixExactlyEqual(source.mode, packInlaHyperparameters()) ||
        source.length_scales != lengthScaleFitState() ||
        !sameDescriptorDomain(source.atoms, atoms_config) ||
        !sameDescriptorDomain(source.kernel_atoms,
                              sexpat_cov_func->getConfInfo()) ||
        source.profile != model_profile_ ||
        source.zbl_mean != use_zbl_prior_mean_ ||
        source.ff_mean != use_ff_prior_mean_ ||
        source.surface_mean != surface_prior_mean_ ||
        source.learns_likelihood_noise != theta_includes_likelihood_noise_ ||
        source.chart != sexpat_cov_func->manifoldChart() ||
        source.heat != sexpat_cov_func->geodesicHeatKernel() ||
        source.additive_kernel != sexpat_cov_func->additiveKernel() ||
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
    const LaplacePosteriorSignature& signature,
    LaplacePosteriorState& candidate)
{
    if (!hyperparameterPosteriorCompatible(posterior) ||
        !signature.stamp.validForPosterior())
        return false;
    const auto& source = *posterior.state_;
    if (!buildUniformParticlePosteriorState(source.points, signature,
                                            candidate))
        return false;
    for (std::size_t k = 0; k < candidate.factors.size(); ++k) {
        if (!candidate.factors[k].valid) return false;
        candidate.factors[k].weight =
            source.weights(static_cast<Eigen::Index>(k));
    }
    candidate.laplace = source.laplace;
    return true;
}

}  // namespace gpr
