// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../../linalg/MpiCommunicator.h"
#include "../AtomicInducingPosterior.h"
#include "../GaussianProcessRegression.h"
#include "../JointObservation.h"
#include "../PhaseTimers.h"
#include "LaplacePosteriorTypes.h"
#include "OptimizerState.h"
#if defined(GPR_HAS_RGDESC)
#include "../../covariance_functions/RgdescEnvironmentDescriptor.h"
#define GPR_HAS_ENVIRONMENT_DESCRIPTOR 1
namespace gpr {
using AtomicEnvironmentDescriptor = RgdescEnvironmentDescriptor;
}
#elif defined(GPR_USE_FEATOMIC)
#include "../../covariance_functions/FeatomicEnvironmentDescriptor.h"
#define GPR_HAS_ENVIRONMENT_DESCRIPTOR 1
namespace gpr {
using AtomicEnvironmentDescriptor = FeatomicEnvironmentDescriptor;
}
#endif

namespace gpr {
namespace {
#ifdef GPR_HAS_ENVIRONMENT_DESCRIPTOR

void shareAtomicSetupFailure(const linalg::MpiContext& context,
                             const std::exception_ptr& failure)
{
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    if (context.is_distributed()) {
        int failed = failure ? 1 : 0;
        if (MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX,
                          context.comm) != MPI_SUCCESS)
            throw std::runtime_error(
                "could not share atomic model setup status");
        if (failed && !failure)
            throw std::runtime_error(
                "atomic model setup failed on another rank");
    }
#else
    (void)context;
#endif
    if (failure) std::rethrow_exception(failure);
}

struct AtomicBasisSelection {
    AtomicInducingPosterior::Basis basis;
    SpeciesEnvironmentKernel::LengthScales lengths;
};

AtomicBasisSelection selectAtomicBasis(
    const Observation& observations,
    const SpeciesEnvironmentKernel::Descriptor& descriptor)
{
    std::map<int, std::vector<Eigen::VectorXd>> environments;
    Eigen::Index features = 0;
    for (Eigen::Index row = 0; row < observations.R.rows(); ++row) {
        const auto configuration =
            descriptor(observations.R.row(row).transpose());
        if (features == 0) features = configuration.values.cols();
        if (features <= 0 || configuration.values.cols() != features ||
            configuration.atomic_numbers.size() !=
                static_cast<std::size_t>(configuration.values.rows()) ||
            !configuration.values.allFinite())
            throw std::invalid_argument("invalid atomic inducing descriptors");
        for (Eigen::Index atom = 0; atom < configuration.values.rows(); ++atom)
            environments[configuration.atomic_numbers[atom]].push_back(
                configuration.values.row(atom).transpose());
    }
    AtomicBasisSelection selected;
    std::vector<Eigen::VectorXd> centers;
    for (const auto& [species, values]: environments) {
        // A deterministic sample estimates the same-species descriptor scale.
        // Every environment is considered by the leader pass, including those
        // of frozen atoms; the centers approximate functions, not physical
        // atoms.
        const std::size_t count = std::min<std::size_t>(256, values.size());
        std::vector<double> distances;
        for (std::size_t i = 0; i < count; ++i) {
            const std::size_t a =
                i * (values.size() - 1) / std::max<std::size_t>(1, count - 1);
            for (std::size_t j = 0; j < i; ++j) {
                const std::size_t b = j * (values.size() - 1) /
                                      std::max<std::size_t>(1, count - 1);
                const double distance = (values[a] - values[b]).norm();
                if (distance > 64.0 * std::numeric_limits<double>::epsilon())
                    distances.push_back(distance);
            }
        }
        double length = 1.0;
        if (!distances.empty()) {
            std::sort(distances.begin(), distances.end());
            const auto middle = distances.size() / 2;
            const double median =
                distances.size() % 2 != 0
                    ? distances[middle]
                    : 0.5 * (distances[middle - 1] + distances[middle]);
            length = 0.5 * median;
        }
        selected.lengths.emplace(species, length);
        std::vector<Eigen::Index> leaders;
        for (const auto& value: values) {
            const bool represented = std::any_of(
                leaders.begin(), leaders.end(), [&](Eigen::Index index) {
                    return (value - centers[index]).squaredNorm() <=
                           length * length;
                });
            if (represented) continue;
            leaders.push_back(static_cast<Eigen::Index>(centers.size()));
            centers.push_back(value);
            selected.basis.atomic_numbers.push_back(species);
        }
    }
    if (centers.empty())
        throw std::invalid_argument("atomic inducing basis is empty");
    selected.basis.values.resize(centers.size(), features);
    for (Eigen::Index row = 0; row < selected.basis.values.rows(); ++row)
        selected.basis.values.row(row) = centers[row].transpose();
    return selected;
}

void broadcastAtomicBasis(AtomicBasisSelection& selected,
                          const linalg::MpiContext& context)
{
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    if (!context.is_distributed()) return;
    long long shape[3] = {selected.basis.values.rows(),
                          selected.basis.values.cols(),
                          static_cast<long long>(selected.lengths.size())};
    if (MPI_Bcast(shape, 3, MPI_LONG_LONG, 0, context.comm) != MPI_SUCCESS)
        throw std::runtime_error("could not share atomic inducing dimensions");
    const long long index_max =
        static_cast<long long>(std::numeric_limits<Eigen::Index>::max());
    if (shape[0] <= 0 || shape[1] <= 0 || shape[2] <= 0 ||
        shape[0] > std::numeric_limits<int>::max() || shape[1] > index_max ||
        shape[2] > std::numeric_limits<int>::max() ||
        shape[0] > index_max / shape[1])
        throw std::length_error("invalid atomic inducing dimensions");
    std::exception_ptr allocation_failure;
    std::vector<int> species;
    std::vector<double> lengths;
    try {
        selected.basis.values.resize(shape[0], shape[1]);
        selected.basis.atomic_numbers.resize(
            static_cast<std::size_t>(shape[0]));
        species.resize(static_cast<std::size_t>(shape[2]));
        lengths.resize(static_cast<std::size_t>(shape[2]));
    } catch (...) {
        allocation_failure = std::current_exception();
    }
    shareAtomicSetupFailure(context, allocation_failure);
    if (context.rank == 0) {
        std::size_t index = 0;
        for (const auto& [element, length]: selected.lengths) {
            species[index] = element;
            lengths[index++] = length;
        }
    }
    if (MPI_Bcast(selected.basis.atomic_numbers.data(),
                  static_cast<int>(shape[0]), MPI_INT, 0,
                  context.comm) != MPI_SUCCESS ||
        MPI_Bcast(species.data(), static_cast<int>(shape[2]), MPI_INT, 0,
                  context.comm) != MPI_SUCCESS ||
        MPI_Bcast(lengths.data(), static_cast<int>(shape[2]), MPI_DOUBLE, 0,
                  context.comm) != MPI_SUCCESS)
        throw std::runtime_error("could not share atomic inducing species");
    constexpr Eigen::Index panel = 131072;
    for (Eigen::Index offset = 0; offset < selected.basis.values.size();
         offset += panel)
        if (MPI_Bcast(selected.basis.values.data() + offset,
                      static_cast<int>(std::min(
                          panel, selected.basis.values.size() - offset)),
                      MPI_DOUBLE, 0, context.comm) != MPI_SUCCESS)
            throw std::runtime_error("could not share atomic inducing values");
    selected.lengths.clear();
    for (std::size_t index = 0; index < species.size(); ++index)
        selected.lengths.emplace(species[index], lengths[index]);
#else
    (void)selected;
    (void)context;
#endif
}

struct AtomicFitObjective {
    AtomicInducingPosterior& posterior;
    Eigen::VectorXd cached_theta;
    std::optional<AtomicInducingPosterior::Objective> cached;
    std::size_t evaluations = 0;
    Eigen::Index configurations = 0;

    const AtomicInducingPosterior::Objective& evaluate(
        const Eigen::VectorXd& theta)
    {
        if (!cached || cached_theta.size() != theta.size() ||
            !(cached_theta.array() == theta.array()).all()) {
            ScopedPhaseTimer timer(PhaseTimers::objective_seconds);
            cached = posterior.evaluate(theta);
            cached_theta = theta;
            ++evaluations;
            ++PhaseTimers::objective_count;
            PhaseTimers::objective_rows += configurations;
            PhaseTimers::objective_channels += posterior.observationCount();
        }
        return *cached;
    }
    void evaluateEnergyAndGradient(const Eigen::VectorXd& theta,
                                   const EigenMatrix&, const Eigen::VectorXd&,
                                   const Eigen::VectorXd&,
                                   EnergyAndGradient& result)
    {
        const auto& value = evaluate(theta);
        result.energy = value.value;
        result.gradient = value.gradient;
    }
    double evaluateEnergy(const Eigen::VectorXd& theta, const EigenMatrix&,
                          const Eigen::VectorXd&, const Eigen::VectorXd&)
    {
        return evaluate(theta).value;
    }
    bool evaluateGradientAfterEnergy(const Eigen::VectorXd& theta,
                                     const EigenMatrix&, const Eigen::VectorXd&,
                                     const Eigen::VectorXd&,
                                     Eigen::VectorXd& gradient)
    {
        gradient = evaluate(theta).gradient;
        return gradient.allFinite();
    }
    bool evaluateDirectionalCurvature(const Eigen::VectorXd&,
                                      const EigenMatrix&,
                                      const Eigen::VectorXd&,
                                      const Eigen::VectorXd&, double&)
    {
        return false;
    }
};
#endif
}  // namespace

void GaussianProcessRegression::setAtomicEnvironmentModel(bool enabled)
{
#ifndef GPR_HAS_ENVIRONMENT_DESCRIPTOR
    if (enabled)
        throw std::invalid_argument(
            "atomic environment models require rgdesc or featomic support");
#endif
    if (atomic_environment_model_ == enabled) return;
    invalidateLikelihoodNoiseDependentState();
    atomic_environment_model_ = enabled;
    atomic_environment_posterior_.reset();
    atomic_environment_parameters_.resize(0);
    atomic_environment_parameter_species_.clear();
    active_posterior_.reset();
    full_fit_observations_.clear();
    clearModeRefitHint();
    has_been_optimized_ = false;
    ++factor_epoch_;
}

bool GaussianProcessRegression::atomicEnvironmentPosteriorBuilt() const
{
    return atomic_environment_model_ && atomic_environment_posterior_ &&
           atomic_environment_posterior_->built() &&
           !use_chem_factorized_hyper_ &&
           uncertainty_mode_ == UncertaintyMode::MAP &&
           hyperparameter_objective_mode_ ==
               HyperparameterObjectiveMode::NLML &&
           hyperparameter_optimization_mode_ !=
               HyperparameterOptimizationMode::INLA &&
           lik_gaussian && !lik_gaussian->getOptimizeSigma2() &&
           robust_nu_ == 0.0 &&
           atomic_environment_likelihood_sigma2_ == lik_gaussian->getSigma2() &&
           atomic_environment_noise_revision_ ==
               lik_gaussian->geometryNoiseRevision() &&
           atomic_environment_zbl_mean_ == use_zbl_prior_mean_ &&
           atomic_environment_ff_mean_ == use_ff_prior_mean_ &&
           atomic_environment_potential_mean_ == prior_mean_potential_ &&
           atomic_environment_prior_mean_statistic_ == prior_mean_statistic_;
}

Eigen::Index GaussianProcessRegression::atomicEnvironmentInducingCount() const
{
    return atomicEnvironmentPosteriorBuilt()
               ? atomic_environment_posterior_->inducingCount()
               : 0;
}

GaussianProcessRegression::AtomicEnvironmentParameterState
GaussianProcessRegression::atomicEnvironmentParameterState() const
{
    if (!atomic_environment_model_) return {};
    return {true, atomic_environment_parameter_species_,
            atomic_environment_parameters_};
}

void GaussianProcessRegression::restoreAtomicEnvironmentParameterState(
    const AtomicEnvironmentParameterState& state)
{
    if (state.enabled && state.theta.size() > 0) {
        if (state.species.empty() ||
            state.theta.size() !=
                static_cast<Eigen::Index>(state.species.size()) + 3 ||
            !state.theta.allFinite() || state.species.front() <= 0 ||
            !std::is_sorted(state.species.begin(), state.species.end()) ||
            std::adjacent_find(state.species.begin(), state.species.end()) !=
                state.species.end())
            throw std::invalid_argument("invalid atomic parameter state");
        for (Eigen::Index index = 0; index < state.theta.size(); ++index) {
            const double value = std::exp(state.theta(index));
            if (!(value > 0.0) || !std::isfinite(value))
                throw std::invalid_argument("invalid atomic parameter scale");
        }
    } else if (state.enabled && !state.species.empty()) {
        throw std::invalid_argument("incomplete atomic parameter state");
    }
    setAtomicEnvironmentModel(state.enabled);
    if (!state.enabled) return;
    invalidateLikelihoodNoiseDependentState();
    atomic_environment_parameter_species_ = state.species;
    atomic_environment_parameters_ = state.theta;
}

void GaussianProcessRegression::fitAtomicEnvironmentModel(
    const Observation& observations, bool optimize_parameters)
{
    detail::requireJointTrainingObservation(observations,
                                            "atomic environment model");
    invalidateLikelihoodNoiseDependentState();
    active_posterior_.reset();
    pending_hyperparameter_posterior_ = {};
    fitted_hyperparameter_density_.reset();
    clearModeRefitHint();
    full_fit_observations_ = observations;
    R_matrix.resize(0, 0);
    R_indices.resize(0);
    energy_and_gradient.resize(0);
    ++factor_epoch_;
    ++full_data_rebuilds_for_testing_;
#ifndef GPR_HAS_ENVIRONMENT_DESCRIPTOR
    (void)optimize_parameters;
    throw std::invalid_argument(
        "atomic environment models require rgdesc or featomic support");
#else
    if (use_chem_factorized_hyper_)
        throw std::invalid_argument(
            "atomic environment models do not support chemistry-factorized "
            "hyperparameter fitting");
    if (uncertainty_mode_ != UncertaintyMode::MAP)
        throw std::invalid_argument(
            "atomic environment models require MAP uncertainty");
    if (hyperparameter_objective_mode_ != HyperparameterObjectiveMode::NLML ||
        hyperparameter_optimization_mode_ ==
            HyperparameterOptimizationMode::INLA)
        throw std::invalid_argument(
            "atomic environment fitting requires the variational evidence "
            "objective");
    if (!lik_gaussian || lik_gaussian->virtualGeometryCount() > 0 ||
        lik_gaussian->geometryExtraNoise().size() > 0 || robust_nu_ > 0.0)
        throw std::invalid_argument(
            "atomic environment models do not support geometry-specific "
            "likelihood noise");
    if (lik_gaussian->getOptimizeSigma2())
        throw std::invalid_argument(
            "atomic environment models require fixed likelihood noise");
    const double noise =
        trainingToPhysicalNoiseVariance(lik_gaussian->getSigma2());
    if (!(noise > 0.0) || !std::isfinite(noise))
        throw std::invalid_argument(
            "atomic environment models require positive physical likelihood "
            "variance");
    if (scg_opt_settings.common.max_iter < 0)
        throw std::invalid_argument(
            "atomic fit iteration limit must be nonnegative");

    const auto context = backend().mpi();
    SpeciesEnvironmentKernel::Descriptor values_descriptor;
    SpeciesEnvironmentKernel::SupportedDescriptor supported_descriptor;
    AtomicBasisSelection selected;
    std::exception_ptr failure;
    try {
        supported_descriptor =
            AtomicEnvironmentDescriptor::forConfigurationSupported(
                atoms_config, atomic_environment_cutoff_);
        values_descriptor = AtomicEnvironmentDescriptor::forConfiguration(
            atoms_config, atomic_environment_cutoff_, false);
        if (context.rank == 0)
            selected = selectAtomicBasis(observations, values_descriptor);
    } catch (...) {
        failure = std::current_exception();
    }
    shareAtomicSetupFailure(context, failure);
    broadcastAtomicBasis(selected, context);
    if (!atomic_environment_posterior_) {
        std::shared_ptr<const linalg::MpiCommunicator> communication;
        if (context.comm != linalg::kMpiCommNull)
            communication =
                std::make_shared<linalg::MpiCommunicator>(context.comm);
        atomic_environment_posterior_ =
            std::make_unique<AtomicInducingPosterior>(communication);
    }
    Observation residual = observations;
    Eigen::VectorXd targets;
    const Eigen::Index count = observations.R.rows();
    double energy_reference = 0.0;
    std::exception_ptr layout_failure;
    try {
        aux::AuxiliaryFunctionality{}.assembleVectorFromEnergyAndGradient(
            observations, targets);
        subtractPriorMeanFromTargets(observations.R, observations.E.size(),
                                     targets);
        const Eigen::Index width = observations.R.cols();
        if (count <= 0 || width < 0 ||
            (width > 0 &&
             count > std::numeric_limits<Eigen::Index>::max() / (width + 1)) ||
            observations.E.size() != count || observations.G.rows() != count ||
            observations.G.cols() != width ||
            targets.size() != count * (width + 1))
            throw std::invalid_argument(
                "atomic target layout does not match positions");
        residual.E = targets.head(count).transpose();
        residual.G.resize(count, width);
        for (Eigen::Index column = 0; column < width; ++column)
            residual.G.col(column) =
                targets.segment(count * (column + 1), count);
        energy_reference = prior_mean_statistic_ == PriorMeanStatistic::Maximum
                               ? residual.E.maxCoeff()
                               : residual.E.mean();
        if (!std::isfinite(energy_reference))
            throw std::invalid_argument(
                "atomic energy reference is not finite");
    } catch (...) {
        layout_failure = std::current_exception();
    }
    shareAtomicSetupFailure(context, layout_failure);
    // Fixed relative jitter is differentiated with the magnitude variance.
    constexpr double relative_jitter = 1e-10;
    atomic_environment_posterior_->prepare(
        residual, {}, std::move(selected.basis), relative_jitter,
        energy_reference, std::move(values_descriptor),
        std::move(supported_descriptor));
    const auto species = atomic_environment_posterior_->parameterSpecies();
    if (atomic_environment_parameter_species_ != species ||
        atomic_environment_parameters_.size() !=
            static_cast<Eigen::Index>(species.size()) + 3 ||
        !atomic_environment_parameters_.allFinite()) {
        const double energy_mean = residual.E.mean();
        const double spread =
            (residual.E.array() - energy_mean).square().mean();
        const double configured_magnitude =
            sexpat_cov_func ? trainingToPhysicalNoiseVariance(
                                  sexpat_cov_func->getMagnSigma2())
                            : 0.0;
        const double magnitude =
            configured_magnitude > 0.0 && std::isfinite(configured_magnitude)
                ? configured_magnitude
                : std::max(spread, noise);
        atomic_environment_parameters_ =
            atomic_environment_posterior_->initialParameters(
                magnitude, selected.lengths, noise, noise);
        atomic_environment_parameter_species_ = species;
    }
    atomic_environment_parameters_.tail(2).setConstant(std::log(noise));
    AtomicFitObjective objective{
        *atomic_environment_posterior_, {}, {}, 0, count};
    const Eigen::VectorXd initial = atomic_environment_parameters_;
    const double initial_value = objective.evaluate(initial).value;
    if (!std::isfinite(initial_value))
        throw std::runtime_error(
            "atomic environment initial evidence is not finite");
    failedOptimizer = false;
    last_scg_exhausted_iteration_budget_ = false;
    if (optimize_parameters) {
        auto settings = scg_opt_settings;
        settings.active_parameters.assign(initial.size(), true);
        const bool fit_noise = lik_gaussian->getOptimizeSigma2();
        settings.active_parameters[initial.size() - 2] = fit_noise;
        settings.active_parameters[initial.size() - 1] = fit_noise;
        if (context.rank != 0) settings.common.report_level = 0;
        funcmin::MapObjectiveConfig config;
        config.active_parameters = settings.active_parameters;
        config.barrier_strength = 0.0;
        config.weight_mode = MapPriorWeightMode::Annealed;
        Eigen::VectorXd indices, unused_targets;
        std::visit(
            [&](auto& optimizer) {
                using Optimizer = std::decay_t<decltype(optimizer)>;
#ifdef USE_CERES
                if constexpr (std::is_same_v<Optimizer, funcmin::Ceres>) {
                    throw std::invalid_argument(
                        "atomic variational fitting does not support this "
                        "optimizer");
                } else
#endif
                {
                    optimizer.setAlgorithmSettings(settings);
                    if constexpr (std::is_same_v<Optimizer,
                                                 funcmin::RgminOpt>) {
                        optimizer.setBox({}, {});
                        optimizer.setPersistentSession(false);
                        optimizer.setInitialLogMove(rgmin_initial_log_move_);
                        optimizer.setInitialLogMoveWholeSession(
                            rgmin_initial_log_move_whole_session_);
                    }
                    optimizer.optimize(
                        observations.R, indices, unused_targets,
                        atomic_environment_parameters_,
                        &AtomicFitObjective::evaluateEnergyAndGradient,
                        objective, 0.0, {}, &config);
                    failedOptimizer = optimizer.failedOptim;
                    if constexpr (requires {
                                      optimizer.exhaustedIterationBudget;
                                      optimizer.completedIterations;
                                  }) {
                        last_scg_exhausted_iteration_budget_ =
                            optimizer.exhaustedIterationBudget;
                        last_fit_iterations_ = optimizer.completedIterations;
                        last_fit_restarts_ = 0;
                        last_fit_stop_reason_ =
                            optimizer.exhaustedIterationBudget ? "budget"
                                                               : "library";
                    }
                }
            },
            optimizer_state_->optimizer);
        const double fitted_value =
            objective.evaluate(atomic_environment_parameters_).value;
        if (!std::isfinite(fitted_value) || fitted_value > initial_value) {
            atomic_environment_parameters_ = initial;
            failedOptimizer = true;
        }
        has_been_optimized_ = true;
    }
    last_fit_evaluations_ = objective.evaluations;
    last_fit_budget_evaluations_ = objective.evaluations;
    last_refit_kind_ = optimize_parameters ? 2 : 0;
    {
        ScopedPhaseTimer timer(PhaseTimers::factorization_seconds);
        is_decomposed_succesfully =
            atomic_environment_posterior_->fit(atomic_environment_parameters_);
    }
    if (!is_decomposed_succesfully) {
        failedOptimizer = true;
        throw std::runtime_error(
            "atomic environment posterior conditioning failed");
    }
    atomic_environment_likelihood_sigma2_ = lik_gaussian->getSigma2();
    atomic_environment_noise_revision_ = lik_gaussian->geometryNoiseRevision();
    atomic_environment_zbl_mean_ = use_zbl_prior_mean_;
    atomic_environment_ff_mean_ = use_ff_prior_mean_;
    atomic_environment_potential_mean_ = prior_mean_potential_;
    atomic_environment_prior_mean_statistic_ = prior_mean_statistic_;
    if (report_level >= 1 && context.rank == 0)
        log_man << "Atomic environment posterior: configurations=" << count
                << " Cartesian_dimensions=" << observations.R.cols()
                << " observations="
                << atomic_environment_posterior_->observationCount()
                << " inducing="
                << atomic_environment_posterior_->inducingCount()
                << " cutoff=" << atomic_environment_cutoff_
                << " relative_jitter=" << relative_jitter
                << " optimized=" << (optimize_parameters ? 1 : 0)
                << " optimizer_converged="
                << (optimize_parameters && !failedOptimizer &&
                            !last_scg_exhausted_iteration_budget_
                        ? 1
                        : 0)
                << "\n";
#endif
}

void GaussianProcessRegression::calculateAtomicEnvironmentPotential(
    Observation& image)
{
    if (!atomicEnvironmentPosteriorBuilt())
        throw std::logic_error(
            "atomic environment posterior requires conditioning with the "
            "selected state");
    ScopedPredictTimer timer;
    atomic_environment_posterior_->calculatePotential(image);
    addPriorMeanToObservation(image);
    ++num_of_potential_calls;
}

void GaussianProcessRegression::calculateAtomicEnvironmentVariance(
    Observation& image)
{
    if (!atomicEnvironmentPosteriorBuilt())
        throw std::logic_error(
            "atomic environment posterior requires conditioning with the "
            "selected state");
    atomic_environment_posterior_->calculateVariance(image);
    if (variance_convention_ == VarianceConvention::Predictive) {
        const double noise =
            trainingToPhysicalNoiseVariance(lik_gaussian->getSigma2());
        image.E.array() += noise;
        image.G.array() += noise;
    }
    const double calibration = reportedVarianceCalibrationFactor();
    image.E *= calibration;
    image.G *= calibration;
}

void GaussianProcessRegression::calculateAtomicEnvironmentCovariance(
    const EigenMatrix& positions, EigenMatrix& covariance)
{
    if (!atomicEnvironmentPosteriorBuilt())
        throw std::logic_error(
            "atomic environment posterior requires conditioning with the "
            "selected state");
    atomic_environment_posterior_->calculateCovariance(positions, covariance);
}

double GaussianProcessRegression::calculateAtomicEnvironmentFunctionalVariance(
    const EigenMatrix& positions, const Eigen::VectorXd& weights)
{
    if (!atomicEnvironmentPosteriorBuilt())
        throw std::logic_error(
            "atomic environment posterior requires conditioning with the "
            "selected state");
    return atomic_environment_posterior_->functionalVariance(positions,
                                                             weights);
}

}  // namespace gpr
