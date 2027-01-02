// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../../covariance_functions/AdditivePairKernel.h"
#include "../../covariance_functions/ConditionedKernel.h"
#include "../../covariance_functions/KernelOperator.h"
#include "../../covariance_functions/SpeciesEnvironmentKernel.h"
#include "../../covariance_functions/SpectralMaternPullbackKernel.h"
#include "../../linalg/ExactSchur.h"
#include "../../linalg/ExactSum.h"
#if defined(GPR_HAS_RGDESC)
#include "../../covariance_functions/RgdescEnvironmentDescriptor.h"
#include "../../covariance_functions/RgdescPullbackChart.h"
#define GPR_HAS_ENVIRONMENT_DESCRIPTOR 1
namespace gpr {
using ActiveEnvironmentDescriptor = RgdescEnvironmentDescriptor;
}
#elif defined(GPR_USE_FEATOMIC)
#include "../../covariance_functions/FeatomicEnvironmentDescriptor.h"
#define GPR_HAS_ENVIRONMENT_DESCRIPTOR 1
namespace gpr {
using ActiveEnvironmentDescriptor = FeatomicEnvironmentDescriptor;
}
#endif
#include "../../prior/PotentialPriorMean.h"
#include "../AtomicInducingPosterior.h"
#include "../ConditionalPosterior.h"
#include "../GaussianProcessRegression.h"
#include "../JointObservation.h"
#include "../PhaseTimers.h"
#include "../RgminOpt.h"
#include "LaplacePosteriorTypes.h"
#include "OptimizerState.h"
#include "ScalapackState.h"

namespace gpr {
namespace {

class VarianceSubsetScope {
public:
    VarianceSubsetScope(int& count, std::vector<int>& ids,
                        const std::vector<int>& selected)
        : count_(count), ids_(ids), saved_count_(count), saved_ids_(selected)
    {
        count_ = 0;
        ids_.swap(saved_ids_);
    }

    ~VarianceSubsetScope()
    {
        count_ = saved_count_;
        ids_.swap(saved_ids_);
    }

    VarianceSubsetScope(const VarianceSubsetScope&) = delete;
    VarianceSubsetScope& operator=(const VarianceSubsetScope&) = delete;

private:
    int& count_;
    std::vector<int>& ids_;
    int saved_count_;
    std::vector<int> saved_ids_;
};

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
    if (full.G.rows() < n || background.G.rows() != n ||
        full.G.cols() != background.G.cols())
        return false;
    if (!(full.R.topRows(n).array() == background.R.array()).all() ||
        !(full.G.topRows(n).array() == background.G.array()).all())
        return false;
    return background.E.size() == n &&
           detail::energyVectorPrefixEquals(full.E, background.E);
}

/// Active objectives report work on their calling thread after workers join.
struct ActiveObjectiveTimer {
    ScopedPhaseTimer timer{PhaseTimers::objective_seconds};

    ActiveObjectiveTimer(Eigen::Index rows, Eigen::Index targets)
    {
        ++PhaseTimers::objective_count;
        PhaseTimers::objective_rows += rows;
        PhaseTimers::objective_channels += targets;
    }
};

struct ResidualFitConditioning {
    Coord anchors;
    Eigen::VectorXd noise;
    linalg::LocalExecutor execution;
    std::shared_ptr<linalg::DistributedState> factor_execution;
    // Anchors the candidate objectives condition on: the background rows
    // closest to the added observations under the correction kernel, as
    // many as the background's own hyperparameter fit uses. Every objective
    // evaluation factorises this block, so its size is the fit's cost. Empty
    // keeps every anchor. Final conditioning expands this set using the
    // selected covariance and checks the correction at omitted anchors.
    std::vector<Eigen::Index> fit_anchor_rows;

    [[nodiscard]] bool subsetActive() const noexcept
    {
        return !fit_anchor_rows.empty() &&
               static_cast<Eigen::Index>(fit_anchor_rows.size()) <
                   anchors.rows();
    }

    [[nodiscard]] Eigen::Index fitAnchorCount() const noexcept
    {
        return subsetActive()
                   ? static_cast<Eigen::Index>(fit_anchor_rows.size())
                   : anchors.rows();
    }

    [[nodiscard]] Coord fitAnchors() const
    {
        if (!subsetActive()) return anchors;
        Coord result(fitAnchorCount(), anchors.cols());
        for (Eigen::Index i = 0; i < result.rows(); ++i)
            result.row(i) =
                anchors.row(fit_anchor_rows[static_cast<std::size_t>(i)]);
        return result;
    }

    [[nodiscard]] Eigen::VectorXd fitNoise() const
    {
        if (!subsetActive()) return noise;
        const Eigen::Index channels = anchors.cols() + 1;
        const Eigen::Index count = fitAnchorCount();
        Eigen::VectorXd result(count * channels);
        for (Eigen::Index c = 0; c < channels; ++c)
            for (Eigen::Index i = 0; i < count; ++i)
                result(c * count + i) =
                    noise(c * anchors.rows() +
                          fit_anchor_rows[static_cast<std::size_t>(i)]);
        return result;
    }

    void includeCovarianceSupport(const KernelOperator& kernel,
                                  const Coord& added)
    {
        if (!subsetActive()) return;
        const EigenMatrix cross =
            kernel.covarianceBlock(added, anchors, -1, -1);
        if (cross.rows() != added.rows() || cross.cols() != anchors.rows() ||
            !cross.allFinite())
            throw std::invalid_argument("invalid residual support covariance");
        for (Eigen::Index row = 0; row < anchors.rows(); ++row)
            if (cross.col(row).cwiseAbs().maxCoeff() > noise(row))
                fit_anchor_rows.push_back(row);
        std::sort(fit_anchor_rows.begin(), fit_anchor_rows.end());
        fit_anchor_rows.erase(
            std::unique(fit_anchor_rows.begin(), fit_anchor_rows.end()),
            fit_anchor_rows.end());
    }

    bool includeChangedAnchors(const Eigen::VectorXd& correction)
    {
        if (correction.size() != noise.size() || !correction.allFinite())
            throw std::invalid_argument("invalid residual anchor correction");
        if (!subsetActive()) return false;
        const auto previous_size = fit_anchor_rows.size();
        for (Eigen::Index row = 0; row < anchors.rows(); ++row) {
            if (std::binary_search(fit_anchor_rows.begin(),
                                   fit_anchor_rows.begin() + previous_size,
                                   row))
                continue;
            for (Eigen::Index channel = 0; channel <= anchors.cols();
                 ++channel) {
                const auto index = channel * anchors.rows() + row;
                if (std::abs(correction(index)) > std::sqrt(noise(index))) {
                    fit_anchor_rows.push_back(row);
                    break;
                }
            }
        }
        std::sort(fit_anchor_rows.begin(), fit_anchor_rows.end());
        return fit_anchor_rows.size() != previous_size;
    }

    /// Fit anchors followed by the added rows: the rows every candidate
    /// objective assembles and conditions on.
    Coord positions(const Coord& added) const
    {
        return stack(fitAnchors(), added);
    }

    /// Every anchor followed by the added rows: the rows the selected
    /// correction is finally conditioned on.
    Coord allPositions(const Coord& added) const
    {
        return stack(anchors, added);
    }

    bool prepare(const EigenMatrix& joint,
                 ConditionalKernelProjection& projection,
                 EigenMatrix& covariance, const EigenMatrix& fixed = {}) const
    {
        return prepareWith(fitAnchorCount(), fitNoise(), joint, projection,
                           covariance, factor_execution, fixed);
    }

    /// One projection on every anchor, factorised locally: it outlives the
    /// fit, so it must not share the distributed workspace the posterior
    /// re-factorises on every conditioning.
    bool prepareAll(const EigenMatrix& joint,
                    ConditionalKernelProjection& projection,
                    EigenMatrix& covariance) const
    {
        return prepareWith(anchors.rows(), noise, joint, projection, covariance,
                           nullptr);
    }

    bool prepareKernel(const KernelOperator& kernel, const Coord& added,
                       ConditionalKernelProjection& projection,
                       EigenMatrix& covariance) const
    {
        ScopedPhaseTimer timer(PhaseTimers::factorization_seconds);
        ++PhaseTimers::factorization_count;
        PhaseTimers::factorization_rows +=
            fitAnchorCount() * (anchors.cols() + 1);
        std::shared_ptr<linalg::DistributedState> owned_execution;
#ifdef GPR_LINALG_SCALAPACK
        if (factor_execution) {
            owned_execution = std::make_shared<linalg::DistributedState>(
                factor_execution->communication());
            owned_execution->configure(factor_execution->block_size(),
                                       factor_execution->nprow());
        }
#endif
        return projection.prepare(kernel, fitAnchors(), added, fitNoise(),
                                  covariance, owned_execution);
    }

    static Coord stack(const Coord& top, const Coord& bottom)
    {
        Coord result(top.rows() + bottom.rows(), bottom.cols());
        result.topRows(top.rows()) = top;
        result.bottomRows(bottom.rows()) = bottom;
        return result;
    }

    bool prepareWith(Eigen::Index anchor_count,
                     const Eigen::VectorXd& anchor_noise,
                     const EigenMatrix& joint,
                     ConditionalKernelProjection& projection,
                     EigenMatrix& covariance) const
    {
        return prepareWith(anchor_count, anchor_noise, joint, projection,
                           covariance, factor_execution);
    }

    bool prepareWith(Eigen::Index anchor_count,
                     const Eigen::VectorXd& anchor_noise,
                     const EigenMatrix& joint,
                     ConditionalKernelProjection& projection,
                     EigenMatrix& covariance,
                     const std::shared_ptr<linalg::DistributedState>& execution,
                     const EigenMatrix& fixed = {}) const
    {
        const Eigen::Index channels = anchors.cols() + 1;
        ScopedPhaseTimer timer(PhaseTimers::factorization_seconds);
        ++PhaseTimers::factorization_count;
        PhaseTimers::factorization_rows += anchor_count * channels;
        return projection.prepare(
            joint, fixed, anchor_count, joint.rows() / channels - anchor_count,
            anchors.cols(), anchor_noise, covariance, execution);
    }

    bool condition(ConditionalPosterior& posterior,
                   const EigenMatrix& covariance) const
    {
        ScopedPhaseTimer timer(PhaseTimers::factorization_seconds);
        ++PhaseTimers::factorization_count;
        PhaseTimers::factorization_rows += covariance.rows();
        return posterior.conditionForLikelihood(covariance);
    }

    Eigen::VectorXd gradient(const ConditionalPosterior& posterior,
                             const ConditionalKernelProjection& projection,
                             const std::vector<EigenMatrix>& derivatives) const
    {
        ScopedPhaseTimer timer(PhaseTimers::gradient_seconds);
        ++PhaseTimers::gradient_count;
        const EigenMatrix weight = projection.adjoint(
            posterior.negativeLogLikelihoodWeight().transpose());
        Eigen::VectorXd result(derivatives.size());
        execution.forEach(derivatives.size(), [&](std::size_t index) {
            result(index) =
                0.5 * (weight.array() * derivatives[index].array()).sum();
        });
        return result;
    }
};

template <typename Evaluate>
bool improveMapStart(Eigen::VectorXd warm,
                     const funcmin::MapObjectiveConfig& config,
                     const Evaluate& evaluate, Eigen::VectorXd& theta,
                     double& value, Eigen::VectorXd& gradient)
{
    if (warm.size() != theta.size() || !warm.allFinite()) return false;
    if (config.parameter_lower.size() == warm.size())
        warm = warm.cwiseMax(config.parameter_lower);
    if (config.parameter_upper.size() == warm.size())
        warm = warm.cwiseMin(config.parameter_upper);
    funcmin::restoreMapAmplitudeFeasibility(warm, config);
    if (!funcmin::mapParametersInDomain(warm, config)) return false;
    double trial = 0.0;
    Eigen::VectorXd trial_gradient;
    evaluate(warm, trial, trial_gradient);
    if (std::isfinite(trial) && trial_gradient.allFinite() &&
        (!std::isfinite(value) || trial < value)) {
        theta = std::move(warm);
        value = trial;
        gradient = std::move(trial_gradient);
        return true;
    }
    // The objective also owns its factorized posterior. Restore the selected
    // point when the retained parameters do not improve the starting value.
    evaluate(theta, value, gradient);
    return false;
}

/// The optimizer's first step under the Barzilai-Borwein scale of the
/// secant between the fit's start and its warm point, against the
/// optimizer's own solution tolerance: below it, the optimizer's stopping
/// rule would end the fit after that step, so the warm point stands
/// (scripts/derive_bb_stationarity.py).
bool warmStartStationary(const Eigen::VectorXd& start,
                         const Eigen::VectorXd& start_gradient,
                         const Eigen::VectorXd& warm,
                         const Eigen::VectorXd& warm_gradient,
                         double tolerance_sol, double* step_out = nullptr)
{
    if (step_out) *step_out = std::numeric_limits<double>::infinity();
    if (start.size() != warm.size() || start_gradient.size() != warm.size() ||
        warm_gradient.size() != warm.size() || !start.allFinite() ||
        !start_gradient.allFinite() || !warm.allFinite() ||
        !warm_gradient.allFinite())
        return false;
    const Eigen::VectorXd s = warm - start;
    const Eigen::VectorXd y = warm_gradient - start_gradient;
    const double sy = s.dot(y);
    if (!(sy > 0.0) || !std::isfinite(sy)) return false;
    const double step = s.squaredNorm() / sy * warm_gradient.norm();
    if (step_out) *step_out = step;
    const double threshold = tolerance_sol * (1.0 + warm.norm());
    return std::isfinite(step) && threshold > 0.0 && step < threshold;
}

struct ChartFitObjective {
    ConditionalPosterior& posterior;
    const ResidualFitConditioning& conditioning;
    const EigenMatrix& positions;
    std::shared_ptr<const KernelOperator> fixed_kernel;
    const EigenMatrix* fixed_covariance = nullptr;
    std::shared_ptr<const geometry::CoordinateChart> chart;
    double log_output_variance;
    linalg::MpiContext communication;
    const linalg::LocalExecutor& execution;
    std::size_t evaluations = 0;
    ConditionalKernelProjection projection;
    Eigen::VectorXd cached_theta;
    Eigen::VectorXd cached_gradient;
    double cached_energy = std::numeric_limits<double>::quiet_NaN();

    // Each cache miss owns one ActiveObjectiveTimer increment.
    static constexpr std::size_t objective_cache_miss_work = 1;

    const Eigen::VectorXd* cachedObjectiveParameters() const
    {
        return std::isfinite(cached_energy) && posterior.valid() ? &cached_theta
                                                                 : nullptr;
    }

    void evaluate(const Eigen::VectorXd& theta, const EigenMatrix&,
                  const Eigen::VectorXd&, const Eigen::VectorXd&,
                  EnergyAndGradient& result)
    {
        // The projection and posterior belong to the most recently evaluated
        // point. Repeated optimizer callbacks can reuse them exactly; a
        // different point invalidates the cache before changing either state.
        if (cached_theta.size() == theta.size() &&
            std::isfinite(cached_energy) && posterior.valid() &&
            (cached_theta.array() == theta.array()).all()) {
            result.energy = cached_energy;
            result.gradient = cached_gradient;
            return;
        }
        cached_energy = std::numeric_limits<double>::quiet_NaN();
        ActiveObjectiveTimer objective_timer(
            positions.rows() * (positions.cols() + 1), posterior.channels());
        ScopedPhaseTimer chart_timer(PhaseTimers::chart_objective_seconds,
                                     "chart objective");
        ++PhaseTimers::chart_objective_count;
        PhaseTimers::chart_max_joint_rows = std::max(
            PhaseTimers::chart_max_joint_rows,
            static_cast<long>(positions.rows() * (positions.cols() + 1)));
        ++evaluations;
        result.energy = std::numeric_limits<double>::infinity();
        result.gradient = Eigen::VectorXd::Constant(
            2, std::numeric_limits<double>::quiet_NaN());
        const double magnitude = std::exp(theta(0) + log_output_variance);
        const double length = std::exp(theta(1));
        if (!theta.allFinite() || !(magnitude > 0.0) ||
            !std::isfinite(magnitude) || !(length > 0.0) ||
            !std::isfinite(length) || !std::isfinite(1.0 / (length * length)))
            return;
        auto kernel = std::make_shared<ManifoldEnergyForceKernel>(
            chart, magnitude, length);
        EigenMatrix covariance;
        if (fixed_covariance && fixed_covariance->size() > 0) {
            const EigenMatrix chart_joint =
                kernel->jointEnergyGradientCovariance(positions);
            if (!conditioning.prepare(chart_joint, projection, covariance,
                                      *fixed_covariance) ||
                !conditioning.condition(posterior, covariance))
                return;
        } else {
            std::shared_ptr<const KernelOperator> covariance_kernel =
                std::make_shared<Pullback>(kernel);
            if (fixed_kernel)
                covariance_kernel = std::make_shared<Sum>(
                    std::vector<std::shared_ptr<const KernelOperator>>{
                        fixed_kernel, covariance_kernel});
            const Coord added = positions.bottomRows(
                positions.rows() - conditioning.fitAnchorCount());
            if (!conditioning.prepareKernel(*covariance_kernel, added,
                                            projection, covariance) ||
                !conditioning.condition(posterior, covariance))
                return;
        }
        result.energy = posterior.negativeLogLikelihood();
        covariance.resize(0, 0);
        ScopedPhaseTimer timer(PhaseTimers::gradient_seconds);
        ++PhaseTimers::gradient_count;
        const EigenMatrix conditional_weight =
            posterior.negativeLogLikelihoodWeight().transpose();
        // The expensive conditional adjoint follows the kernel row ownership.
        // Each rank forms and contracts only its share of the joint weights.
        if (dynamic_cast<const geometry::AffineCoordinateChart*>(chart.get())) {
            const EigenMatrix weight =
                0.5 * (conditional_weight + conditional_weight.transpose());
            result.gradient =
                0.5 *
                kernel->contractJointLogHyperparameterDerivatives(
                    positions,
                    [&](Eigen::Index first, Eigen::Index count) -> EigenMatrix {
                        return projection.observationLiftRows(first, count) *
                               weight;
                    },
                    [&](Eigen::Index first, Eigen::Index count) {
                        return projection.observationLiftRows(first, count);
                    },
                    communication, execution);
        } else {
            result.gradient =
                0.5 * kernel->contractJointLogHyperparameterDerivatives(
                          positions,
                          [&](Eigen::Index first, Eigen::Index count) {
                              return projection.adjointRows(conditional_weight,
                                                            first, count);
                          },
                          communication, execution);
        }
        if (std::isfinite(result.energy) && result.gradient.allFinite()) {
            cached_theta = theta;
            cached_gradient = result.gradient;
            cached_energy = result.energy;
        }
    }
};

struct ActiveFitObjective {
    GaussianProcessRegression& model;
    ConditionalPosterior& posterior;
    const TrainingKernelGeometry& geometry;
    const Eigen::VectorXd& geometry_indices;
    const ResidualFitConditioning& conditioning;
    const EigenMatrix& fixed_covariance;
    const std::vector<bool>& active;
    Eigen::VectorXd background_theta;
    double log_output_variance;
    std::vector<Eigen::Index> parameters;
    std::vector<std::vector<Eigen::Index>> parameter_groups;
    std::size_t evaluations = 0;
    ConditionalKernelProjection projection;
    Eigen::VectorXd cached_parameters;
    Eigen::VectorXd cached_gradient;
    double cached_energy = std::numeric_limits<double>::quiet_NaN();

    // Each cache miss owns one ActiveObjectiveTimer increment.
    static constexpr std::size_t objective_cache_miss_work = 1;

    const Eigen::VectorXd* cachedObjectiveParameters() const
    {
        return std::isfinite(cached_energy) && posterior.valid()
                   ? &cached_parameters
                   : nullptr;
    }

    void selectParameters()
    {
        parameters = {0};
        parameter_groups = {{0}};
        std::vector<Eigen::Index> groups(active.size(), -1);
        const bool tied = model.lengthScaleTiesActive(active.size());
        for (std::size_t i = 0; i < active.size(); ++i) {
            if (!active[i]) continue;
            const auto leader = tied ? model.lengthScaleTies().leader[i] : i;
            auto& group = groups[leader];
            if (group < 0) {
                group = static_cast<Eigen::Index>(parameters.size());
                parameters.push_back(static_cast<Eigen::Index>(i + 1));
                parameter_groups.emplace_back();
            }
            parameter_groups[group].push_back(static_cast<Eigen::Index>(i + 1));
        }
    }

    Eigen::VectorXd physicalParameters(const Eigen::VectorXd& reduced) const
    {
        Eigen::VectorXd theta = background_theta;
        for (std::size_t i = 0; i < parameter_groups.size(); ++i)
            for (const auto parameter: parameter_groups[i])
                theta(parameter) = reduced(static_cast<Eigen::Index>(i));
        theta(0) += log_output_variance;
        return theta;
    }

    void evaluate(const Eigen::VectorXd& reduced, const EigenMatrix&,
                  const Eigen::VectorXd&, const Eigen::VectorXd&,
                  EnergyAndGradient& result)
    {
        if (cached_parameters.size() == reduced.size() &&
            std::isfinite(cached_energy) && posterior.valid() &&
            (cached_parameters.array() == reduced.array()).all()) {
            result.energy = cached_energy;
            result.gradient = cached_gradient;
            return;
        }
        cached_energy = std::numeric_limits<double>::quiet_NaN();
        ActiveObjectiveTimer objective_timer(geometry_indices.size(),
                                             posterior.channels());
        ScopedPhaseTimer pair_timer(PhaseTimers::pair_objective_seconds,
                                    "pair objective");
        ++PhaseTimers::pair_objective_count;
        PhaseTimers::pair_max_joint_rows =
            std::max(PhaseTimers::pair_max_joint_rows,
                     static_cast<long>(geometry_indices.size()));
        ++evaluations;
        result.energy = std::numeric_limits<double>::infinity();
        result.gradient = Eigen::VectorXd::Constant(
            reduced.size(), std::numeric_limits<double>::quiet_NaN());
        const Eigen::VectorXd theta = physicalParameters(reduced);
        const auto assemble = [&](EigenMatrix& covariance) {
            ScopedPhaseTimer timer(PhaseTimers::assembly_seconds);
            ScopedPhaseTimer pair_timer(PhaseTimers::pair_covariance_seconds,
                                        "pair covariance");
            return model.evaluateActiveCovarianceFromGeometry(
                geometry, geometry_indices, theta, active, covariance, false);
        };
        EigenMatrix covariance;
        if (!assemble(covariance)) return;
        if (fixed_covariance.size()) covariance += fixed_covariance;
        EigenMatrix projected_covariance;
        if (!conditioning.prepare(covariance, projection,
                                  projected_covariance) ||
            !conditioning.condition(posterior, projected_covariance))
            return;
        ScopedPhaseTimer gradient_timer(PhaseTimers::gradient_seconds);
        ++PhaseTimers::gradient_count;
        const EigenMatrix weight = projection.adjoint(
            posterior.negativeLogLikelihoodWeight().transpose());
        covariance.resize(0, 0);
        std::vector<Eigen::Index> selected;
        for (std::size_t i = 1; i < parameter_groups.size(); ++i)
            selected.insert(selected.end(), parameter_groups[i].begin(),
                            parameter_groups[i].end());
        Eigen::VectorXd products;
        {
            ScopedPhaseTimer timer(PhaseTimers::assembly_seconds);
            ScopedPhaseTimer contraction_timer(
                PhaseTimers::pair_contraction_seconds, "pair contraction");
            if (!model.contractActiveCovarianceDerivatives(
                    geometry, geometry_indices, theta, active, weight, selected,
                    products))
                return;
        }
        // Each independent log length moves every active member of its
        // chemical tie group. The chain rule sums their fine derivatives;
        // the MAP prior is applied once per independent parameter.
        result.gradient.setZero(reduced.size());
        Eigen::Index product = 0;
        for (std::size_t i = 0; i < parameter_groups.size(); ++i)
            for (std::size_t j = 0; j < parameter_groups[i].size(); ++j)
                result.gradient(static_cast<Eigen::Index>(i)) +=
                    0.5 * products(product++);
        result.energy = posterior.negativeLogLikelihood();
        if (std::isfinite(result.energy) && result.gradient.allFinite()) {
            cached_parameters = reduced;
            cached_gradient = result.gradient;
            cached_energy = result.energy;
        }
    }
};

/// Conditional MAP objective of the additive two-body correction: theta is
/// the log amplitude relative to the output variance followed by the log
/// length of every pair type that has pairs.
struct AdditivePairFitObjective {
    ConditionalPosterior& posterior;
    const ResidualFitConditioning& conditioning;
    const std::vector<AdditivePairKernel::PairFeatures>& features;
    const std::vector<AdditivePairKernel::Pair>& pairs;
    Eigen::Index dimensions;
    Eigen::Index length_count;
    const EigenMatrix& fixed_covariance;
    std::vector<Eigen::Index> types;
    double log_output_variance;
    linalg::MpiContext communication;
    const linalg::LocalExecutor& execution;
    std::size_t evaluations = 0;
    ConditionalKernelProjection projection;
    Eigen::VectorXd lengths(const Eigen::VectorXd& theta) const
    {
        Eigen::VectorXd result = Eigen::VectorXd::Ones(length_count);
        for (std::size_t index = 0; index < types.size(); ++index)
            result(types[index]) =
                std::exp(theta(static_cast<Eigen::Index>(index) + 1));
        return result;
    }
    void evaluate(const Eigen::VectorXd& theta, const EigenMatrix&,
                  const Eigen::VectorXd&, const Eigen::VectorXd&,
                  EnergyAndGradient& result)
    {
        ActiveObjectiveTimer objective_timer(
            static_cast<Eigen::Index>(features.size()) * (dimensions + 1),
            posterior.channels());
        ++evaluations;
        result.energy = std::numeric_limits<double>::infinity();
        result.gradient = Eigen::VectorXd::Constant(
            theta.size(), std::numeric_limits<double>::quiet_NaN());
        if (!theta.allFinite()) return;
        const double magnitude = std::exp(theta(0) + log_output_variance);
        const Eigen::VectorXd scales = lengths(theta);
        if (!(magnitude > 0.0) || !std::isfinite(magnitude) ||
            !scales.allFinite() || !(scales.array() > 0.0).all())
            return;
        const EigenMatrix joint = [&] {
            ScopedPhaseTimer assembly_timer(PhaseTimers::assembly_seconds);
            return AdditivePairKernel::jointWithLogLengthDerivatives(
                       features, pairs, dimensions, scales, magnitude, {},
                       communication, execution)
                .front();
        }();
        EigenMatrix covariance;
        if (!conditioning.prepare(joint, projection, covariance,
                                  fixed_covariance) ||
            !conditioning.condition(posterior, covariance))
            return;
        result.energy = posterior.negativeLogLikelihood();
        ScopedPhaseTimer gradient_timer(PhaseTimers::gradient_seconds);
        ++PhaseTimers::gradient_count;
        const EigenMatrix weight = projection.adjoint(
            posterior.negativeLogLikelihoodWeight().transpose());
        result.gradient =
            0.5 * AdditivePairKernel::contractJointLogLengthDerivatives(
                      features, pairs, dimensions, scales, magnitude, types,
                      weight, communication, execution);
    }
};

#if defined(GPR_HAS_ENVIRONMENT_DESCRIPTOR)
struct EnvironmentFitObjective {
    ConditionalPosterior& posterior;
    const ResidualFitConditioning& conditioning;
    const std::vector<AtomicEnvironments>& environments;
    const EigenMatrix& fixed_pair_covariance;
    /// Configurations that carry the residual process. Empty, or naming every
    /// configuration, fits the exact residual kernel; otherwise the prior is
    /// the Nystrom projection onto these configurations with each
    /// configuration's own energy/force block restored exactly.
    const std::vector<Eigen::Index>& inducing;
    std::vector<int> species;
    double log_output_variance;
    linalg::MpiContext communication;
    const linalg::LocalExecutor& execution;
    std::shared_ptr<const linalg::EnvironmentGpuExecutor> device;
    const SpeciesEnvironmentKernel::PreparedSparseJoint* prepared = nullptr;
    bool scale_pair_covariance = false;
    bool matern52 = detail::useMatern52EnvironmentKernel();
    std::size_t evaluations = 0;
    ConditionalKernelProjection projection;
    Eigen::VectorXd cached_theta;
    double cached_energy = std::numeric_limits<double>::quiet_NaN();
    Eigen::VectorXd cached_gradient;

    SpeciesEnvironmentKernel::LengthScales lengths(
        const Eigen::VectorXd& theta) const
    {
        SpeciesEnvironmentKernel::LengthScales result;
        for (std::size_t index = 0; index < species.size(); ++index)
            result[species[index]] = std::exp(theta(index + 1));
        return result;
    }

    double pairScale(const Eigen::VectorXd& theta) const
    {
        if (!scale_pair_covariance) return 1.0;
        const Eigen::Index idx = 1 + static_cast<Eigen::Index>(species.size());
        return std::exp(theta(idx));
    }

    void evaluate(const Eigen::VectorXd& theta, const EigenMatrix&,
                  const Eigen::VectorXd&, const Eigen::VectorXd&,
                  EnergyAndGradient& result)
    {
        if (cached_theta.size() == theta.size() &&
            std::isfinite(cached_energy) && posterior.valid() &&
            (cached_theta.array() == theta.array()).all()) {
            result.energy = cached_energy;
            result.gradient = cached_gradient;
            return;
        }
        ActiveObjectiveTimer objective_timer(
            static_cast<Eigen::Index>(environments.size()) *
                (conditioning.anchors.cols() + 1),
            posterior.channels());
        ++evaluations;
        cached_theta.resize(0);
        cached_energy = std::numeric_limits<double>::quiet_NaN();
        cached_gradient.resize(0);
        result.energy = std::numeric_limits<double>::infinity();
        result.gradient = Eigen::VectorXd::Constant(
            theta.size(), std::numeric_limits<double>::quiet_NaN());
        const double magnitude = std::exp(theta(0) + log_output_variance);
        const auto scales = lengths(theta);
        const double pair_scale = pairScale(theta);
        if (!theta.allFinite() || !(magnitude > 0.0) ||
            !std::isfinite(magnitude) || !(pair_scale > 0.0) ||
            !std::isfinite(pair_scale))
            return;
        for (const auto& [number, length]: scales)
            if (!(length > 0.0) || !std::isfinite(length) ||
                !std::isfinite(1.0 / (length * length)))
                return;
        auto derivatives = [&] {
            ScopedPhaseTimer assembly_timer(PhaseTimers::assembly_seconds);
            if (prepared != nullptr && prepared->active)
                return SpeciesEnvironmentKernel::evaluatePreparedSparseJoint(
                    *prepared, environments, inducing, scales, magnitude,
                    species, communication, execution, device, matern52);
            return SpeciesEnvironmentKernel::
                sparseJointWithLogLengthDerivatives(
                    environments, inducing, scales, magnitude, species,
                    communication, execution, device, matern52);
        }();
        EigenMatrix scaled_fixed;
        const EigenMatrix* fixed_ptr = &fixed_pair_covariance;
        if (scale_pair_covariance) {
            scaled_fixed = pair_scale * fixed_pair_covariance;
            fixed_ptr = &scaled_fixed;
        }
        EigenMatrix covariance;
        if (!conditioning.prepare(derivatives.front(), projection, covariance,
                                  *fixed_ptr) ||
            !conditioning.condition(posterior, covariance))
            return;
        result.energy = posterior.negativeLogLikelihood();
        if (scale_pair_covariance) derivatives.push_back(scaled_fixed);
        result.gradient =
            conditioning.gradient(posterior, projection, derivatives);
        cached_theta = theta;
        cached_energy = result.energy;
        cached_gradient = result.gradient;
    }
};

/// Minimum nonzero same-species descriptor separation, used as a smoothness
/// floor for the candidate residual kernels. Derivative observations carry
/// scale information below this separation; the floor regularizes candidate
/// fits toward coupling distinct sampled environments.
SpeciesEnvironmentKernel::LengthScales environmentSpacingFloors(
    const std::vector<AtomicEnvironments>& environments)
{
    std::map<int, std::vector<Eigen::VectorXd>> rows;
    for (const auto& environment: environments)
        for (Eigen::Index atom = 0; atom < environment.values.rows(); ++atom)
            rows[environment.atomic_numbers[atom]].push_back(
                environment.values.row(atom).transpose());
    SpeciesEnvironmentKernel::LengthScales floors;
    for (const auto& [number, values]: rows) {
        double spacing = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < values.size(); ++i)
            for (std::size_t j = i + 1; j < values.size(); ++j) {
                const double d = (values[i] - values[j]).norm();
                if (d > 0.0) spacing = std::min(spacing, d);
            }
        floors[number] = std::isfinite(spacing) ? spacing : 0.0;
    }
    return floors;
}

SpeciesEnvironmentKernel::LengthScales environmentMotionScales(
    const std::vector<AtomicEnvironments>& environments)
{
    struct Moment {
        Eigen::VectorXd mean;
        double squared_deviation = 0.0;
        std::size_t count = 0;
    };
    std::map<int, Moment> moments;
    for (const auto& environment: environments) {
        for (Eigen::Index atom = 0; atom < environment.values.rows(); ++atom) {
            auto& moment = moments[environment.atomic_numbers[atom]];
            const Eigen::VectorXd value =
                environment.values.row(atom).transpose();
            if (moment.count++ == 0) {
                moment.mean = value;
            } else {
                const Eigen::VectorXd difference = value - moment.mean;
                moment.mean += difference / static_cast<double>(moment.count);
                moment.squared_deviation += difference.dot(value - moment.mean);
            }
        }
    }
    SpeciesEnvironmentKernel::LengthScales scales;
    for (const auto& [number, moment]: moments) {
        const double variance = moment.squared_deviation / moment.count;
        scales[number] = variance > 0.0 ? std::sqrt(2.0 * variance) : 1.0;
    }
    return scales;
}
#endif

void subtractCholeskyCross(linalg::BackendContext& execution,
                           const EigenMatrix& factor, const EigenMatrix& left,
                           const EigenMatrix& right, EigenMatrix& covariance)
{
    if (right.cols() < left.cols()) {
        EigenMatrix solved = execution.forward_solve_mat(factor, right);
        solved = execution.back_solve_mat(factor, solved);
        covariance.noalias() -= left.transpose() * solved;
    } else if (left.cols() < right.cols()) {
        EigenMatrix solved = execution.forward_solve_mat(factor, left);
        solved = execution.back_solve_mat(factor, solved);
        covariance.noalias() -= solved.transpose() * right;
    } else {
        EigenMatrix joined(left.rows(), left.cols() + right.cols());
        joined.leftCols(left.cols()) = left;
        joined.rightCols(right.cols()) = right;
        const EigenMatrix solved = execution.forward_solve_mat(factor, joined);
        covariance.noalias() -= solved.leftCols(left.cols()).transpose() *
                                solved.rightCols(right.cols());
    }
}

}  // namespace

struct GaussianProcessRegression::ActivePosteriorState {
    Observation observations;
    Eigen::VectorXd observation_background_mean;
    std::vector<int> background_subset_ids;
    std::shared_ptr<const KernelOperator> kernel;
    std::shared_ptr<const SpeciesEnvironmentKernel> environment_kernel;
    std::shared_ptr<const ManifoldEnergyForceKernel> cartesian_kernel;
    std::shared_ptr<const AdditivePairKernel> additive_kernel;
    std::shared_ptr<const SpectralMaternPullbackKernel> metric_kernel;
    bool includes_pair = true;
    double pair_scale = 1.0;
    std::string kernel_name = "pair";
    ConditionalPosterior posterior;
    ResidualFitConditioning conditioning;
    ConditionalKernelProjection kernel_projection;
    Eigen::VectorXd fitted_lengths;
    Eigen::VectorXd fitted_theta;
    Coord mean_positions;
    Eigen::VectorXd mean_weights;
    KernelOperator::MeanFunction background_mean;
    KernelOperator::MeanHessianPreparation background_hessian;
    RefusalAwareHessianPreparation background_hessian_refusal;
    bool background_hessian_exact = false;
    KernelOperator::MeanHessianMatrixFunction background_hessian_matrix;
    double background_mean_offset = 0.0;
    KernelOperator::MeanFunction residual_mean;
    KernelOperator::CrossCovarianceFunction residual_cross;
    KernelOperator::MeanHessianPreparation residual_hessian;
    // True when the residual kernel implements a Hessian. A kernel whose
    // contraction is the unsupported default is not a refusal: the
    // Cartesian difference of the dispatched mean remains the derivative.
    // Written again when a Hessian is requested. The stored posterior is
    // const, so the deferred probe updates these through that const view.
    // Copies of the model share this state, so the probe runs once under
    // residual_hessian_probe_once; the flags are read only after it returns.
    mutable bool residual_hessian_analytic = false;
    // The meanHessianVector probe is deferred until a Hessian is requested.
    // Conditioning must not evaluate chart curvature.
    bool residual_hessian_probe_pending = false;
    mutable std::once_flag residual_hessian_probe_once;
    // A chart without directionalJacobian refuses the product; it is not
    // left for the Cartesian difference. The kernel and its components fix
    // this, so it is read from them and never recorded.
    [[nodiscard]] bool residualCurvatureRefused() const noexcept
    {
        return kernel && kernel->meanCurvature() ==
                             KernelOperator::MeanCurvature::Refused;
    }
    RefusalAwareHessianPreparation residual_hessian_refusal;
    bool residual_hessian_exact = false;
    KernelOperator::MeanHessianMatrixFunction residual_hessian_matrix;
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

struct GaussianProcessRegression::ActivePosteriorRestorePoint::State {
    const GaussianProcessRegression* owner;
    Observation background;
    std::shared_ptr<const ActivePosteriorState> posterior;
};

GaussianProcessRegression::ActivePosteriorRestorePoint
GaussianProcessRegression::retainActivePosterior() const
{
    ActivePosteriorRestorePoint point;
    if (active_posterior_) {
        point.state_ = std::make_shared<ActivePosteriorRestorePoint::State>(
            ActivePosteriorRestorePoint::State{this, full_fit_observations_,
                                               active_posterior_});
    }
    return point;
}

bool GaussianProcessRegression::restoreActivePosterior(
    const ActivePosteriorRestorePoint& point,
    const Observation& full_observation)
{
    if (!point.state_) return false;
    const auto& saved = *point.state_;
    if (saved.owner != this || saved.posterior->output_mean != y_mean_ ||
        saved.posterior->output_scale != y_scale_ ||
        saved.posterior->hssvd != use_hssvd_backend_ ||
        !hasFullFitPrefix(full_observation, saved.background)) {
        throw std::invalid_argument(
            "active posterior restoration requires its owning model, output "
            "coordinates, and full-fit prefix");
    }
    updateModelWithFullData(saved.background);
    if (!reconditionActivePosterior(full_observation, *saved.posterior)) {
        throw std::runtime_error(
            "retained active posterior could not be conditioned");
    }
    return true;
}

void GaussianProcessRegression::setEnvironmentResiduals(bool enabled)
{
#if !defined(GPR_HAS_ENVIRONMENT_DESCRIPTOR)
    if (enabled)
        throw std::invalid_argument(
            "environment residual fitting requires rgdesc or featomic support");
#endif
    if (enabled != environment_residuals_) {
        active_posterior_.reset();
        active_kernel_evidence_.clear();
        ++factor_epoch_;
    }
    environment_residuals_ = enabled;
    if (enabled) active_posterior_refits_ = true;
}

void GaussianProcessRegression::setEnvironmentResidualDescriptor(
    EnvironmentResidualDescriptor descriptor)
{
#if !defined(GPR_HAS_RGDESC)
    if (descriptor == EnvironmentResidualDescriptor::Ace)
        throw std::invalid_argument(
            "ACE environment residual fitting requires rgdesc support");
#endif
    if (descriptor != environment_residual_descriptor_) {
        active_posterior_.reset();
        active_kernel_evidence_.clear();
        ++factor_epoch_;
    }
    environment_residual_descriptor_ = descriptor;
}

void GaussianProcessRegression::setMetricKernel(MetricKernelChart chart,
                                                bool only)
{
#if !defined(GPR_HAS_RGDESC)
    if (chart != MetricKernelChart::Off)
        throw std::invalid_argument(
            "the pullback-metric kernel requires rgdesc support");
#endif
    if (chart != metric_kernel_chart_ || only != metric_kernel_only_) {
        active_posterior_.reset();
        active_kernel_evidence_.clear();
        ++factor_epoch_;
    }
    metric_kernel_chart_ = chart;
    metric_kernel_only_ = chart != MetricKernelChart::Off && only;
    if (chart != MetricKernelChart::Off) active_posterior_refits_ = true;
}

Eigen::Index GaussianProcessRegression::activePosteriorObservationCount()
    const noexcept
{
    return active_posterior_ ? active_posterior_->observations.R.rows() : 0;
}

std::shared_ptr<const KernelOperator>
GaussianProcessRegression::makeActiveCovarianceOperator(
    const Eigen::VectorXd& theta, const std::vector<bool>& active_lengths) const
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

std::shared_ptr<GaussianProcessRegression::ActivePosteriorState>
GaussianProcessRegression::prepareActivePosterior(
    const Observation& full_observation)
{
    detail::requireJointTrainingObservation(
        full_observation,
        "GaussianProcessRegression::conditionActivePosterior");
    if (!canConditionActivePosterior(full_observation)) return {};

    const Eigen::Index n =
        full_observation.R.rows() - full_fit_observations_.R.rows();
    Observation added;
    added.R = full_observation.R.bottomRows(n);
    added.G = full_observation.G.bottomRows(n);
    added.E = Eigen::Map<const Eigen::VectorXd>(full_observation.E.data(),
                                                full_observation.E.size())
                  .tail(n);
    std::vector<int> background_subset_ids;
    if (!canUseHssvdVariance() && hasTrainingCholeskyFactor(R_matrix.rows()) &&
        prepareVarianceSubset(added.R))
        background_subset_ids = variance_subset_ids_;
    Eigen::VectorXd background_mean;
    EigenMatrix background_covariance;
    const auto retained = active_posterior_;
    const Eigen::Index prefix = retained ? retained->observations.R.rows() : 0;
    const bool extend_background =
        prefix > 0 && prefix <= n && hssvd_local_active_set_size_ <= 0 &&
        retained->background_subset_ids == background_subset_ids &&
        (variance_subset_configurations_ <= 0 ||
         !variance_subset_forced_ids_.empty()) &&
        retained->observation_background_mean.size() ==
            prefix * (added.R.cols() + 1) &&
        retained->observations.R.cols() == added.R.cols() &&
        retained->background.matches(currentLaplacePosteriorStamp()) &&
        (retained->observations.R.array() == added.R.topRows(prefix).array())
            .all();
    if (extend_background) {
        // canConditionActivePosterior fixes the background parameter frame.
        // Its covariance and mean on a retained geometry therefore stay
        // unchanged as the independent correction acquires observations.
        const Eigen::Index channels = added.R.cols() + 1;
        const Eigen::Index appended = n - prefix;
        const Eigen::VectorXd& prefix_mean =
            retained->observation_background_mean;
        if (appended == 0) {
            background_mean = prefix_mean;
            background_covariance = retained->posterior.backgroundCovariance();
        } else {
            Observation new_mean;
            new_mean.R = added.R.bottomRows(appended);
            calculateBackgroundPotentialDispatched(new_mean);
            const Eigen::VectorXd new_mean_channels =
                observationChannels(new_mean);
            EigenMatrix cross, diagonal;
            calculateBackgroundObservationPosteriorCrossCovariance(
                retained->observations.R, new_mean.R, cross);
            calculateBackgroundObservationPosteriorCovariance(new_mean.R,
                                                              diagonal, false);
            background_mean.resize(n * channels);
            background_covariance.resize(n * channels, n * channels);
            const auto& previous = retained->posterior.backgroundCovariance();
            for (Eigen::Index left = 0; left < channels; ++left) {
                background_mean.segment(left * n, prefix) =
                    prefix_mean.segment(left * prefix, prefix);
                background_mean.segment(left * n + prefix, appended) =
                    new_mean_channels.segment(left * appended, appended);
                for (Eigen::Index right = 0; right < channels; ++right) {
                    background_covariance.block(left * n, right * n, prefix,
                                                prefix) =
                        previous.block(left * prefix, right * prefix, prefix,
                                       prefix);
                    background_covariance.block(left * n, right * n + prefix,
                                                prefix, appended) =
                        cross.block(left * prefix, right * appended, prefix,
                                    appended);
                    background_covariance.block(left * n + prefix, right * n,
                                                appended, prefix) =
                        cross
                            .block(right * prefix, left * appended, prefix,
                                   appended)
                            .transpose();
                    background_covariance.block(left * n + prefix,
                                                right * n + prefix, appended,
                                                appended) =
                        diagonal.block(left * appended, right * appended,
                                       appended, appended);
                }
            }
        }
    } else {
        Observation mean;
        mean.R = added.R;
        calculateBackgroundPotentialDispatched(mean);
        background_mean = observationChannels(mean);
        calculateBackgroundObservationPosteriorCovariance(
            added.R, background_covariance, false);
    }

    Eigen::VectorXd physical_noise = calculateObservationNoiseDiagonal(added.R);
    std::shared_ptr<linalg::DistributedState> factor_execution;
#ifdef GPR_LINALG_SCALAPACK
    auto& background_execution = backend().distributed();
    factor_execution = std::make_shared<linalg::DistributedState>(
        background_execution.communication());
    factor_execution->configure(background_execution.block_size(),
                                background_execution.nprow());
#endif
    ConditionalPosterior posterior(std::move(background_covariance),
                                   observationChannels(added) - background_mean,
                                   std::move(physical_noise), factor_execution);
    auto state = std::make_shared<ActivePosteriorState>(
        std::move(added), nullptr, std::move(posterior),
        currentLaplacePosteriorStamp(), y_mean_, y_scale_, use_hssvd_backend_);
    state->observation_background_mean = std::move(background_mean);
    state->background_subset_ids = std::move(background_subset_ids);
    state->conditioning.factor_execution = std::move(factor_execution);
    return state;
}

void GaussianProcessRegression::advanceActivePosteriorEpoch()
{
    requireActivePosteriorBackground();
    // Conditioning the active correction leaves the fitted background and
    // its subset covariance unchanged. Preserve only a factor that belongs
    // to that background; selection changes still miss the subset-ID key.
    if (variance_subset_epoch_ == factor_epoch_) ++variance_subset_epoch_;
    ++factor_epoch_;
}

bool GaussianProcessRegression::canConditionActivePosterior(
    const Observation& full_observation) const
{
    if (atomic_environment_model_) return false;
    if (!is_decomposed_succesfully ||
        uncertainty_mode_ != UncertaintyMode::MAP || rff_replaces_exact_ ||
        !lik_gaussian ||
        !hasFullFitPrefix(full_observation, full_fit_observations_))
        return false;
    // A moved factor stamp still allows a refit: the cached background
    // covariance is reused only while the stamp matches. Recomputing it
    // keeps a metric correction on its suffix instead of folding that
    // suffix into a full pair rebuild.
    return !active_posterior_ ||
           (active_posterior_->output_mean == y_mean_ &&
            active_posterior_->output_scale == y_scale_ &&
            active_posterior_->hssvd == use_hssvd_backend_);
}

bool GaussianProcessRegression::conditionActivePosterior(
    const Observation& full_observation,
    std::shared_ptr<const KernelOperator> active_kernel)
{
    auto state = prepareActivePosterior(full_observation);
    if (!state) return false;
    const Eigen::Index n = state->posterior.channels();
    EigenMatrix active = EigenMatrix::Zero(n, n);
    if (active_kernel)
        active =
            active_kernel->jointEnergyGradientCovariance(state->observations.R);
    if (!state->posterior.condition(active)) return false;
    state->kernel = std::move(active_kernel);
    state->includes_pair = false;
    state->kernel_name = state->kernel ? "fixed" : "background";
    prepareActivePosteriorMeanExpansion(*state);
    active_posterior_ = std::move(state);
    advanceActivePosteriorEpoch();
    return true;
}

bool GaussianProcessRegression::fitActivePosterior(
    const Observation& full_observation,
    const std::vector<bool>& active_lengths, bool compare_cartesian_residual)
{
    return fitActivePosteriorImpl(full_observation, active_lengths,
                                  compare_cartesian_residual, true);
}

std::vector<Eigen::Index> GaussianProcessRegression::selectActiveFitAnchors(
    const Coord& added, const Coord& anchors,
    const std::vector<bool>& active_lengths) const
{
    // The background fits its hyperparameters on fps_options.history rows;
    // the correction fits on as many anchors, the ones nearest the added
    // rows in the pair-distance metric of the current length scales (the
    // metric the admission rules use). Fewer anchors than that keep every
    // anchor, which leaves the small fixtures and the early outers exactly
    // as before.
    (void)active_lengths;
    std::vector<Eigen::Index> selected;
    const Eigen::Index limit = static_cast<Eigen::Index>(std::max(
        1, std::min(fps_options.history, std::numeric_limits<int>::max() / 2)));
    if (anchors.rows() <= limit || added.rows() <= 0 || !sexpat_cov_func)
        return selected;
    aux::Distance distance;
    FieldMatrixd dist;
    distance.dist_at(added, anchors, atoms_config,
                     sexpat_cov_func->getLengthScaleRef(), dist);
    if (dist.rows() != added.rows() || dist.cols() != anchors.rows() ||
        !dist.allFinite())
        return selected;
    const Eigen::VectorXd score = dist.colwise().minCoeff();
    std::vector<Eigen::Index> order(static_cast<std::size_t>(anchors.rows()));
    std::iota(order.begin(), order.end(), Eigen::Index{0});
    std::stable_sort(
        order.begin(), order.end(),
        [&](Eigen::Index a, Eigen::Index b) { return score(a) < score(b); });
    selected.assign(order.begin(), order.begin() + limit);
    std::sort(selected.begin(), selected.end());
    return selected;
}

bool GaussianProcessRegression::fitActivePosteriorImpl(
    const Observation& full_observation,
    const std::vector<bool>& active_lengths, bool compare_cartesian_residual,
    bool select_components)
{
    // The residual is conditioned near zero at the background's measured
    // rows, then fitted to the added observations with the background fixed.
    ScopedPhaseTimer correction_timer(PhaseTimers::correction_seconds);
    // Phase accumulators at entry; the fit reports their growth.
    const auto fit_started = std::chrono::steady_clock::now();
    const double entry_objective = PhaseTimers::objective_seconds;
    const double entry_assembly = PhaseTimers::assembly_seconds;
    const double entry_gradient = PhaseTimers::gradient_seconds;
    const double entry_pair = PhaseTimers::pair_objective_seconds;
    const double entry_chart = PhaseTimers::chart_objective_seconds;
    const double entry_support = PhaseTimers::support_seconds;
    const double entry_support_refit = PhaseTimers::support_refit_seconds;
    const double entry_factor = PhaseTimers::projection_factor_seconds;
    const double entry_solve = PhaseTimers::projection_solve_seconds;
    const double entry_residual = PhaseTimers::residual_seconds;
    const int entry_evaluations = PhaseTimers::objective_count;
    active_kernel_evidence_.clear();
    if (!sexpat_cov_func || sexpat_cov_func->usesManifoldChart() ||
        active_lengths.size() !=
            static_cast<std::size_t>(
                sexpat_cov_func->getLengthScaleRef().size()) ||
        std::none_of(active_lengths.begin(), active_lengths.end(),
                     [](bool active) { return active; }))
        return false;
    // Trusted updates optimize the active pair parameters inside the selected
    // model. Other components retain their fitted parameters. A model without
    // a pair component only needs conditioning on the extended suffix.
    const bool retain_components = !select_components && active_posterior_;
    if (retain_components && !active_posterior_->includes_pair) {
        if (!refreshActivePosterior(full_observation)) return false;
        active_kernel_evidence_.push_back(
            {active_posterior_->kernel_name,
             active_posterior_->posterior.negativeLogLikelihood(),
             active_posterior_->posterior.negativeLogLeaveOneGeometryOut(
                 active_posterior_->observations.R.rows()),
             false, true});
        failedOptimizer = false;
        return true;
    }
    auto state = prepareActivePosterior(full_observation);
    if (!state) return false;

    EigenMatrix rows;
    Eigen::VectorXd indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        state->observations.R, rows, indices);
    state->conditioning.anchors = full_fit_observations_.R;
    state->conditioning.execution = backend().local();
    EigenMatrix anchor_rows;
    Eigen::VectorXd anchor_indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        state->conditioning.anchors, anchor_rows, anchor_indices);
    state->conditioning.noise = likelihoodDiagonal(anchor_rows);
    state->conditioning.noise.array() += jitter_sigma2;
    state->conditioning.noise *= outputVarianceScaleSquared();
    state->conditioning.fit_anchor_rows = selectActiveFitAnchors(
        state->observations.R, state->conditioning.anchors, active_lengths);
    last_active_fit_anchor_count_ = state->conditioning.fitAnchorCount();
    EigenMatrix fit_rows;
    Eigen::VectorXd fit_indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        state->conditioning.positions(state->observations.R), fit_rows,
        fit_indices);
    TrainingKernelGeometry geometry;
    if (!prepareTrainingKernelGeometry(fit_rows, fit_indices, geometry))
        return false;
    std::vector<std::shared_ptr<const KernelOperator>> retained_components;
    EigenMatrix fixed_covariance;
    if (retain_components) {
        state->environment_kernel = active_posterior_->environment_kernel;
        state->cartesian_kernel = active_posterior_->cartesian_kernel;
        state->additive_kernel = active_posterior_->additive_kernel;
        state->metric_kernel = active_posterior_->metric_kernel;
        state->kernel_name = active_posterior_->kernel_name;
        if (state->environment_kernel)
            retained_components.push_back(state->environment_kernel);
        if (state->cartesian_kernel)
            retained_components.push_back(
                std::make_shared<Pullback>(state->cartesian_kernel));
        if (state->additive_kernel)
            retained_components.push_back(state->additive_kernel);
        if (state->metric_kernel)
            retained_components.push_back(state->metric_kernel);
        if (!retained_components.empty()) {
            ScopedPhaseTimer timer(PhaseTimers::assembly_seconds);
            fixed_covariance =
                Sum(retained_components)
                    .jointEnergyGradientCovariance(
                        state->conditioning.positions(state->observations.R));
        }
    }
    ActiveFitObjective objective{*this,
                                 state->posterior,
                                 geometry,
                                 fit_indices,
                                 state->conditioning,
                                 fixed_covariance,
                                 active_lengths,
                                 sexpat_cov_func->combineParameters(),
                                 std::log(outputVarianceScaleSquared())};
    objective.selectParameters();
    Eigen::VectorXd reduced(objective.parameters.size());
    for (Eigen::Index i = 0; i < reduced.size(); ++i)
        reduced(i) = objective.background_theta(
            objective.parameters[static_cast<std::size_t>(i)]);

    // MAP amplitudes use the background's training units. The likelihood
    // uses physical units; its constant Jacobian does not alter the gradient.
    const Eigen::VectorXd targets = state->posterior.residual() / y_scale_;
    Eigen::VectorXd rho0(reduced.size() - 1);
    for (Eigen::Index i = 1; i < reduced.size(); ++i)
        rho0(i - 1) = std::exp(reduced(i));
    ScgOptimizationSettings settings = scg_opt_settings;
    settings.active_parameters.clear();
    settings.use_tail_lower_barrier = false;
    const double strength = 1e-4 + 1e-3 * state->observations.R.rows();
    auto config = funcmin::makeMapObjectiveConfig(rows, targets, reduced,
                                                  strength, rho0, settings);
    Eigen::VectorXd lower = Eigen::VectorXd::Constant(
        reduced.size(), -std::numeric_limits<double>::infinity());
    Eigen::VectorXd upper = -lower;
    aux::Distance distance;
    FieldMatrixd distances;
    distance.dist_at(state->observations.R, state->observations.R, atoms_config,
                     FieldMatrixd::Ones(1, 1), distances);
    if (!distances.allFinite()) return false;
    const double floor = lengthscaleProjectionFloor(
        distances.size() ? distances.maxCoeff() : 0.0, lengthscale_floor_);
    if (floor > 0.0 && std::isfinite(floor))
        lower.tail(reduced.size() - 1).setConstant(std::log(floor));
    reduced = reduced.cwiseMax(lower);
    config.parameter_lower = lower;
    config.parameter_upper = upper;
    funcmin::restoreMapAmplitudeFeasibility(reduced, config);
    const auto evaluate_map = [&](const Eigen::VectorXd& point, double& value,
                                  Eigen::VectorXd& gradient) {
        EnergyAndGradient result(value, gradient);
        objective.evaluate(point, rows, indices, targets, result);
        funcmin::applyMapPenalty(point, config, value, &gradient);
    };
    double initial_value = 0.0;
    Eigen::VectorXd gradient;
    evaluate_map(reduced, initial_value, gradient);
    if (!std::isfinite(initial_value) || !gradient.allFinite()) return false;
    const double default_initial_value = initial_value;
    const Eigen::VectorXd background_start = reduced;
    const Eigen::VectorXd background_gradient = gradient;
    bool warm_start_used = false;

    // The correction kernel is refitted on every outer against the same
    // frozen background with a superset of the corrected observations, so
    // the previous fit's optimum is the warm start of that objective. The
    // background parameters remain the start whenever they sit lower; the
    // comparison costs one objective evaluation.
    if (active_posterior_ && active_posterior_->fitted_theta.size() ==
                                 objective.background_theta.size()) {
        Eigen::VectorXd warm = reduced;
        for (Eigen::Index i = 0; i < warm.size(); ++i) {
            const double value = active_posterior_->fitted_theta(
                objective.parameters[static_cast<std::size_t>(i)]);
            if (std::isfinite(value))
                warm(i) =
                    i == 0 ? value - objective.log_output_variance : value;
        }
        warm = warm.cwiseMax(lower);
        funcmin::restoreMapAmplitudeFeasibility(warm, config);
        double warm_value = 0.0;
        Eigen::VectorXd warm_gradient;
        evaluate_map(warm, warm_value, warm_gradient);
        if (std::isfinite(warm_value) && warm_gradient.allFinite() &&
            warm_value < initial_value) {
            reduced = warm;
            initial_value = warm_value;
            gradient = warm_gradient;
            warm_start_used = true;
        }
    }

    active_fit_start_for_testing_ = initial_value;

    // The two evaluations already made, at the background parameters and
    // at the warm start, are a secant of this objective. Its
    // Barzilai-Borwein scale gives the step the optimizer would take
    // first; when that step is below the optimizer's own solution
    // tolerance, its stopping rule would end the fit after that step, so
    // the fit is skipped and the warm start is conditioned as it stands
    // (scripts/derive_bb_stationarity.py).
    double secant_step = std::numeric_limits<double>::infinity();
    const bool stationary_warm_start =
        warm_start_used &&
        warmStartStationary(background_start, background_gradient, reduced,
                            gradient, settings.common.tolerance_sol,
                            &secant_step);
    if (report_level >= 1 && stationary_warm_start)
        log_man << "Active correction: warm start stationary (secant step "
                << secant_step << "); conditioning without a fit.\n";

    funcmin::RgminOpt optimizer;
    optimizer.setBox(lower, upper);
    optimizer.setMethod(rgmin_method_set_
                            ? static_cast<rgmin_method_t>(rgmin_method_)
                            : RGMIN_LBFGS);
    optimizer.setAlgorithmSettings(settings);
    const Eigen::VectorXd initial_reduced = reduced;
    // A model whose only correction is the metric kernel replaces the pair
    // correction below: its parameters are conditioned as they stand and
    // not optimised for a candidate that is then discarded.
    const bool pair_fit_discarded =
        metric_kernel_only_ && metric_kernel_chart_ != MetricKernelChart::Off;
    if (!stationary_warm_start && !pair_fit_discarded)
        optimizer.optimize(rows, indices, targets, reduced,
                           &ActiveFitObjective::evaluate, objective, strength,
                           rho0, &config);
    bool pair_optimized = stationary_warm_start ||
                          (!pair_fit_discarded && !optimizer.failedOptim);
    double value = initial_value;
    // The posterior is conditioned at the last evaluated point: the warm
    // start when the fit was skipped.
    if (!stationary_warm_start) evaluate_map(reduced, value, gradient);
    if (!std::isfinite(value) || !gradient.allFinite() ||
        value > initial_value || !state->posterior.valid()) {
        pair_optimized = false;
        reduced = initial_reduced;
        evaluate_map(reduced, value, gradient);
    }
    if (!state->posterior.valid()) return false;
    state->posterior.prepareLocalPrediction();
    state->kernel_projection = std::move(objective.projection);
    state->kernel = makeActiveCovarianceOperator(
        objective.physicalParameters(reduced), active_lengths);
    if (!retained_components.empty()) {
        retained_components.insert(retained_components.begin(), state->kernel);
        state->kernel = std::make_shared<Sum>(std::move(retained_components));
    }
    state->fitted_theta = objective.physicalParameters(reduced);
    state->fitted_lengths =
        state->fitted_theta.tail(active_lengths.size()).array().exp();
    for (std::size_t i = 0; i < active_lengths.size(); ++i)
        if (!active_lengths[i])
            state->fitted_lengths(static_cast<Eigen::Index>(i)) =
                std::numeric_limits<double>::infinity();
    active_kernel_evidence_.push_back(
        {state->kernel_name, state->posterior.negativeLogLikelihood(),
         state->posterior.negativeLogLeaveOneGeometryOut(
             state->observations.R.rows()),
         pair_optimized, true, default_initial_value, initial_value, value,
         warm_start_used, objective.evaluations});
    {
        ScopedPhaseTimer residual_timer(PhaseTimers::residual_seconds);
        if (select_components && environment_residuals_)
            selectEnvironmentResidual(*state);
        // A model whose only correction is the metric kernel discards
        // every other candidate, so the Cartesian ones are not fitted.
        const bool metric_only = metric_kernel_only_ &&
                                 metric_kernel_chart_ != MetricKernelChart::Off;
        if (select_components && compare_cartesian_residual && !metric_only) {
            const auto selected_kernel = state->kernel;
            selectCartesianResidual(*state, selected_kernel);
        }
        if (select_components && additive_pair_residuals_)
            selectAdditivePairResidual(*state);
        if (select_components && metric_kernel_chart_ != MetricKernelChart::Off)
            selectMetricKernel(*state);
    }
    if (std::none_of(active_kernel_evidence_.begin(),
                     active_kernel_evidence_.end(),
                     [](const auto& evidence) { return evidence.selected; }))
        return false;
    if (state->conditioning.subsetActive()) {
        // Energy covariance gives a cheap initial support set for the
        // selected kernel, including all its components. Derivative means
        // also depend on the fitted coefficients, so they require their own
        // check against the observation noise at every omitted anchor.
        ScopedPhaseTimer timer(PhaseTimers::assembly_seconds);
        ScopedPhaseTimer support_timer(PhaseTimers::support_seconds,
                                       "support expansion");
        state->conditioning.includeCovarianceSupport(*state->kernel,
                                                     state->observations.R);
        auto unconditioned = state->kernel;
        Eigen::Index fitted_anchor_count = last_active_fit_anchor_count_;
        bool expand = true;
        while (expand) {
            ++PhaseTimers::support_expansions;
            const Coord final_anchors = state->conditioning.fitAnchors();
            ConditionalKernelProjection projection;
            EigenMatrix covariance;
            if (!state->conditioning.prepareKernel(*unconditioned,
                                                   state->observations.R,
                                                   projection, covariance))
                return false;
            if (!state->conditioning.condition(state->posterior, covariance) ||
                !state->posterior.valid())
                return false;
            state->posterior.prepareLocalPrediction();
            state->kernel_projection = std::move(projection);
            state->kernel = unconditioned;
            if (select_components && state->cartesian_kernel &&
                final_anchors.rows() > fitted_anchor_count) {
                // A wider conditioning set changes the conditional
                // likelihood. Refit the selected chart against that set,
                // keeping every other fitted component fixed. A trusted
                // pair update retains all other component parameters.
                std::vector<std::shared_ptr<const KernelOperator>> fixed;
                if (state->includes_pair) {
                    auto pair_op = makeActiveCovarianceOperator(
                        state->fitted_theta, active_lengths);
                    if (state->pair_scale != 1.0)
                        pair_op = std::make_shared<Scaled>(std::move(pair_op),
                                                           state->pair_scale);
                    fixed.push_back(std::move(pair_op));
                }
                if (state->environment_kernel)
                    fixed.push_back(state->environment_kernel);
                if (state->additive_kernel)
                    fixed.push_back(state->additive_kernel);
                if (state->metric_kernel) fixed.push_back(state->metric_kernel);
                const std::shared_ptr<const KernelOperator> other =
                    fixed.empty() ? nullptr
                                  : std::make_shared<Sum>(std::move(fixed));
                {
                    ScopedPhaseTimer refit_timer(
                        PhaseTimers::support_refit_seconds,
                        "support chart refit");
                    ++PhaseTimers::support_refit_count;
                    selectCartesianResidual(*state, other, true);
                }
                fitted_anchor_count = final_anchors.rows();
                unconditioned = state->kernel;
            }
            state->kernel = std::move(state->kernel_projection)
                                .intoKernel(unconditioned, final_anchors);
            expand = false;
            if (state->conditioning.subsetActive()) {
                const auto correction =
                    makeKernelMean(state->kernel, state->observations.R,
                                   state->posterior.weights());
                expand = state->conditioning.includeChangedAnchors(
                    correction(state->conditioning.anchors));
            }
        }
    } else {
        state->kernel =
            std::move(state->kernel_projection)
                .intoKernel(state->kernel, state->conditioning.anchors);
    }
    last_active_fit_support_count_ = state->conditioning.fitAnchorCount();
    state->conditioning.fit_anchor_rows.clear();
    prepareActivePosteriorMeanExpansion(*state);
    const Eigen::Index fit_anchor_count = last_active_fit_anchor_count_;
    const Eigen::Index anchor_count = state->conditioning.anchors.rows();
    active_posterior_ = std::move(state);
    advanceActivePosteriorEpoch();
    failedOptimizer = false;
    has_been_optimized_ = true;
    if (report_level >= 1)
        log_man << "Active posterior fit: " << reduced.size() << " parameters, "
                << activePosteriorObservationCount()
                << " new configurations, fit anchors " << fit_anchor_count
                << " of " << anchor_count << ", support "
                << last_active_fit_support_count_ << ", MAP " << initial_value
                << " -> " << value << ", gradient norm " << gradient.norm()
                << "\n";
    if (report_level >= 1)
        log_man << "Active posterior fit time: wall "
                << std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - fit_started)
                       .count()
                << " s, evaluations "
                << PhaseTimers::objective_count - entry_evaluations
                << ", objective "
                << PhaseTimers::objective_seconds - entry_objective
                << " s, assembly "
                << PhaseTimers::assembly_seconds - entry_assembly
                << " s, gradient "
                << PhaseTimers::gradient_seconds - entry_gradient << " s, pair "
                << PhaseTimers::pair_objective_seconds - entry_pair
                << " s, chart "
                << PhaseTimers::chart_objective_seconds - entry_chart
                << " s, residual selection "
                << PhaseTimers::residual_seconds - entry_residual
                << " s, support "
                << PhaseTimers::support_seconds - entry_support << " s (refit "
                << PhaseTimers::support_refit_seconds - entry_support_refit
                << " s), anchor factor "
                << PhaseTimers::projection_factor_seconds - entry_factor
                << " s, anchor solve "
                << PhaseTimers::projection_solve_seconds - entry_solve
                << " s.\n";
    return true;
}

void GaussianProcessRegression::selectCartesianResidual(
    ActivePosteriorState& state,
    const std::shared_ptr<const KernelOperator>& pair_kernel,
    bool selected_component_only)
{
    const Eigen::Index count = state.observations.R.rows();
    const Eigen::Index dimension = state.observations.R.cols();
    if (dimension % 3 != 0 || dimension <= 0) return;
    const bool has_frozen_atoms =
        atoms_config.atoms_froz_active.positions.size() > 0 ||
        atoms_config.atoms_froz_inactive.positions.size() > 0 ||
        (atoms_config.is_frozen.size() > 0 &&
         (atoms_config.is_frozen.array() != MOVING_ATOM).any());
    EigenMatrix constraints =
        EigenMatrix::Zero(has_frozen_atoms ? 0 : 3, dimension);
    if (!has_frozen_atoms)
        for (Eigen::Index atom = 0; atom < dimension / 3; ++atom)
            constraints.middleCols(3 * atom, 3).setIdentity();
    const auto chart = std::make_shared<geometry::AffineCoordinateChart>(
        state.observations.R.colwise().mean().transpose(), constraints);
    if (!chart->valid()) return;

    double squared_motion = 0.0;
    std::vector<Eigen::VectorXd> chart_rows;
    chart_rows.reserve(static_cast<std::size_t>(count) + 1);
    for (Eigen::Index row = 0; row < count; ++row) {
        chart_rows.push_back(
            chart->coordinates(state.observations.R.row(row).transpose()));
        squared_motion += chart_rows.back().squaredNorm();
    }
    chart_rows.push_back(
        chart->coordinates(full_fit_observations_.R.bottomRows(1).transpose()));
    squared_motion += chart_rows.back().squaredNorm();
    const double motion =
        std::sqrt(2.0 * squared_motion / ((count + 1) * chart->rank()));
    const double initial_length = motion > 0.0 ? motion : 1.0;
    // Use the closest distinct chart rows as a smoothness floor for this
    // candidate's length scale.
    double chart_spacing = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < chart_rows.size(); ++i)
        for (std::size_t j = i + 1; j < chart_rows.size(); ++j) {
            const double d = (chart_rows[i] - chart_rows[j]).norm();
            if (d > 0.0) chart_spacing = std::min(chart_spacing, d);
        }
    const double chart_log_floor =
        std::isfinite(chart_spacing) && chart_spacing > 0.0
            ? std::log(chart_spacing)
            : -std::numeric_limits<double>::infinity();
    const Coord fit_positions =
        state.conditioning.positions(state.observations.R);
    const auto background = state.posterior;
    const double baseline_loo =
        selected_component_only
            ? state.posterior.negativeLogLeaveOneGeometryOut(count)
            : active_kernel_evidence_.front().geometry_loo;
    double best_nlml = state.posterior.negativeLogLikelihood();
    EigenMatrix rows;
    Eigen::VectorXd indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        state.observations.R, rows, indices);
    const Eigen::VectorXd targets = state.posterior.residual() / y_scale_;
    const double residual_amplitude_floor =
        std::log(likelihoodDiagonal(rows).mean() + jitter_sigma2);
    EigenMatrix residual_gradient(count, dimension);
    for (Eigen::Index channel = 0; channel < dimension; ++channel)
        residual_gradient.col(channel) =
            targets.segment((channel + 1) * count, count);
    const double gradient_magnitude =
        initial_length * initial_length *
        (residual_gradient * chart->tangentBasis()).squaredNorm() /
        (count * chart->rank());
    const double residual_magnitude =
        std::max(targets.head(count).squaredNorm() / count, gradient_magnitude);
    const double initial_log_magnitude =
        residual_magnitude > 0.0 ? std::log(residual_magnitude)
                                 : sexpat_cov_func->combineParameters()(0);
    const auto retained_environment = state.environment_kernel;
    const auto retained_additive = state.additive_kernel;
    const auto retained_cartesian = state.cartesian_kernel;
    const bool retained_pair = state.includes_pair;
    const double retained_pair_scale = state.pair_scale;
    std::string retained_name = "pair";
    for (const auto& evidence: active_kernel_evidence_)
        if (evidence.selected) retained_name = evidence.kernel;
    ScgOptimizationSettings settings = scg_opt_settings;
    settings.active_parameters.clear();
    settings.use_tail_lower_barrier = false;
    const double log_output_variance = std::log(outputVarianceScaleSquared());
    Eigen::VectorXd standalone_start;
    bool selected_projection = false;
    const EigenMatrix fixed_pair_covariance =
        (!state.conditioning.factor_execution && pair_kernel)
            ? pair_kernel->jointEnergyGradientCovariance(fit_positions)
            : EigenMatrix{};
    for (const bool include_pairs: {false, true}) {
        if (selected_component_only && include_pairs != bool(pair_kernel))
            continue;
        ConditionalPosterior posterior = background;
        ChartFitObjective objective{
            posterior,
            state.conditioning,
            fit_positions,
            include_pairs ? pair_kernel : nullptr,
            include_pairs && fixed_pair_covariance.size() > 0
                ? &fixed_pair_covariance
                : nullptr,
            chart,
            log_output_variance,
            backend().mpi(),
            backend().local()};
        // A component refit retains the baseline parameters and posterior.
        // Its trial owns the factor workspace; a rejected trial reconstructs
        // the baseline projection once, without overlapping two anchor factors.
        if (selected_component_only)
            objective.projection = std::move(state.kernel_projection);
        Eigen::VectorXd theta(2), rho0(1);
        theta << initial_log_magnitude, std::log(initial_length);
        rho0 << initial_length;
        const double strength = 1e-4 + 1e-3 * count;
        auto config = funcmin::makeMapObjectiveConfig(rows, targets, theta,
                                                      strength, rho0, settings);
        config.parameter_lower = Eigen::VectorXd::Constant(
            2, -std::numeric_limits<double>::infinity());
        config.parameter_lower(1) =
            std::max(std::log(initial_length) +
                         0.5 * std::log(std::numeric_limits<double>::epsilon()),
                     chart_log_floor);
        theta(1) = std::max(theta(1), config.parameter_lower(1));
        // A candidate whose amplitude falls below the observation noise
        // explains nothing, and below it the objective is flat in the
        // length scales: the fit walked that valley for hundreds of steps
        // (17_oxycope: amplitude to e^-85, one log length to 242). The
        // noise is the floor.
        config.parameter_lower(0) = residual_amplitude_floor;
        theta(0) = std::max(theta(0), residual_amplitude_floor);
        funcmin::restoreMapAmplitudeFeasibility(theta, config);
        double initial = 0.0;
        Eigen::VectorXd gradient;
        const auto evaluate_map = [&](const Eigen::VectorXd& point,
                                      double& value,
                                      Eigen::VectorXd& derivative) {
            EnergyAndGradient result(value, derivative);
            objective.evaluate(point, rows, indices, targets, result);
            funcmin::applyMapPenalty(point, config, value, &derivative);
        };
        evaluate_map(theta, initial, gradient);
        const double default_initial = initial;
        const Eigen::VectorXd fit_start = theta;
        const Eigen::VectorXd fit_start_gradient = gradient;
        bool warm_start_used = false;
        if (selected_component_only && retained_cartesian) {
            Eigen::VectorXd warm(2);
            warm << std::log(retained_cartesian->magnitudeVariance()) -
                        log_output_variance,
                std::log(retained_cartesian->lengthScale());
            warm_start_used =
                improveMapStart(std::move(warm), config, evaluate_map, theta,
                                initial, gradient);
        }
        if (active_posterior_ && active_posterior_->cartesian_kernel) {
            const auto& retained = *active_posterior_->cartesian_kernel;
            Eigen::VectorXd warm(2);
            warm << std::log(retained.magnitudeVariance()) -
                        log_output_variance,
                std::log(retained.lengthScale());
            warm_start_used =
                warm_start_used ||
                improveMapStart(std::move(warm), config, evaluate_map, theta,
                                initial, gradient);
        }
        // The standalone optimum seeds the sum only when it improves the
        // sum's own MAP objective. Its covariance changes in the sum, so
        // this start still goes through the composite optimizer.
        const bool component_start_used =
            include_pairs &&
            improveMapStart(standalone_start, config, evaluate_map, theta,
                            initial, gradient);
        warm_start_used = warm_start_used || component_start_used;
        // A stationary warm start keeps the retained candidate as it is.
        const bool stationary_warm_start =
            warm_start_used && !component_start_used &&
            !selected_component_only &&
            warmStartStationary(fit_start, fit_start_gradient, theta, gradient,
                                settings.common.tolerance_sol);
        bool optimized = std::isfinite(initial) && gradient.allFinite();
        if (optimized && !stationary_warm_start) {
            funcmin::RgminOpt optimizer;
            optimizer.setAlgorithmSettings(settings);
            optimizer.setMethod(rgmin_method_set_
                                    ? static_cast<rgmin_method_t>(rgmin_method_)
                                    : RGMIN_LBFGS);
            optimizer.optimize(rows, indices, targets, theta,
                               &ChartFitObjective::evaluate, objective,
                               strength, rho0, &config);
            optimized = !optimizer.failedOptim;
        }
        double value = initial;
        if (!stationary_warm_start) {
            EnergyAndGradient final_result(value, gradient);
            objective.evaluate(theta, rows, indices, targets, final_result);
            funcmin::applyMapPenalty(theta, config, value, &gradient);
        }
        optimized = optimized && std::isfinite(value) && value <= initial &&
                    gradient.allFinite() && posterior.valid();
        const bool feasible = std::isfinite(value) && value <= initial &&
                              gradient.allFinite() && posterior.valid();
        if (!include_pairs && feasible) standalone_start = theta;
        if (feasible) posterior.prepareLocalPrediction();
        const double nlml = feasible ? posterior.negativeLogLikelihood()
                                     : std::numeric_limits<double>::infinity();
        const double loo = feasible
                               ? posterior.negativeLogLeaveOneGeometryOut(count)
                               : std::numeric_limits<double>::infinity();
        // Model evidence compares feasible candidates. Optimizer stationarity
        // is reported separately from the value of the fitted posterior.
        // Require the same 0.5-nat marginal-likelihood gain when promoting a
        // Cartesian chart residual over the pair baseline so amplitude-floor
        // numerical jitter does not trigger full-anchor support chart refits.
        constexpr double kMinCartesianEvidenceNats = 0.5;
        const bool beats_best =
            (selected_component_only || state.cartesian_kernel)
                ? (nlml < best_nlml)
                : (nlml + kMinCartesianEvidenceNats < best_nlml);
        const bool selected =
            feasible && beats_best && loo < baseline_loo;
        if (selected) {
            for (auto& evidence: active_kernel_evidence_)
                evidence.selected = false;
            state.posterior = std::move(posterior);
            state.kernel_projection = std::move(objective.projection);
            selected_projection = true;
            state.environment_kernel =
                include_pairs ? retained_environment : nullptr;
            state.additive_kernel = include_pairs ? retained_additive : nullptr;
            state.includes_pair = include_pairs && retained_pair;
            state.pair_scale = state.includes_pair ? retained_pair_scale : 1.0;
            state.kernel_name =
                selected_component_only
                    ? retained_name
                    : (include_pairs ? retained_name + "+cartesian"
                                     : "cartesian");
            state.cartesian_kernel =
                std::make_shared<ManifoldEnergyForceKernel>(
                    chart, std::exp(theta(0) + log_output_variance),
                    std::exp(theta(1)));
            const auto cartesian =
                std::make_shared<Pullback>(state.cartesian_kernel);
            state.kernel =
                include_pairs
                    ? std::make_shared<Sum>(
                          std::vector<std::shared_ptr<const KernelOperator>>{
                              pair_kernel, cartesian})
                    : std::shared_ptr<const KernelOperator>(cartesian);
            best_nlml = nlml;
        }
        active_kernel_evidence_.push_back(
            {selected_component_only
                 ? retained_name
                 : (include_pairs ? retained_name + "+cartesian" : "cartesian"),
             nlml, loo, optimized, selected, default_initial, initial, value,
             warm_start_used, objective.evaluations});
    }
    if (selected_component_only && !selected_projection) {
        EigenMatrix covariance;
        if (!state.conditioning.prepareKernel(
                *state.kernel, state.observations.R, state.kernel_projection,
                covariance))
            throw std::runtime_error("selected residual projection is invalid");
    }
    if (report_level >= 1)
        for (const auto& evidence: active_kernel_evidence_)
            log_man << "Active kernel evidence: " << evidence.kernel << " NLML "
                    << evidence.nlml << " geometry_LOO "
                    << evidence.geometry_loo << " optimized "
                    << evidence.optimized << " selected " << evidence.selected
                    << " initial_MAP " << evidence.initial_map
                    << " default_initial_MAP " << evidence.default_initial_map
                    << " final_MAP " << evidence.final_map << " warm_start "
                    << evidence.warm_start_used << " evaluations "
                    << evidence.objective_evaluations << "\n";
}

void GaussianProcessRegression::selectEnvironmentResidual(
    ActivePosteriorState& state)
{
#if defined(GPR_HAS_ENVIRONMENT_DESCRIPTOR)
    const auto pair_kernel = state.kernel;
    const Eigen::Index count = state.observations.R.rows();
    const double baseline_nlml = state.posterior.negativeLogLikelihood();
    const double baseline_loo =
        state.posterior.negativeLogLeaveOneGeometryOut(count);
#if defined(GPR_HAS_RGDESC)
    const bool use_ace =
        environment_residual_descriptor_ == EnvironmentResidualDescriptor::Ace;
    const auto descriptor = ActiveEnvironmentDescriptor::forConfiguration(
        atoms_config, 4.0, true,
        use_ace ? RgdescEnvironmentDescriptor::Kind::Ace
                : RgdescEnvironmentDescriptor::Kind::Soap);
    const char* env_name = use_ace ? "ace" : "soap";
    const char* pair_env_name = use_ace ? "pair+ace" : "pair+soap";
#else
    const auto descriptor =
        ActiveEnvironmentDescriptor::forConfiguration(atoms_config);
    const char* env_name = "soap";
    const char* pair_env_name = "pair+soap";
#endif
    const Coord fit_positions =
        state.conditioning.positions(state.observations.R);
    std::vector<AtomicEnvironments> environments;
    environments.reserve(fit_positions.rows());
    for (Eigen::Index row = 0; row < fit_positions.rows(); ++row)
        environments.push_back(descriptor(fit_positions.row(row).transpose()));
    const auto motion_scales = environmentMotionScales(environments);
    const auto spacing_floors = environmentSpacingFloors(environments);
    const EigenMatrix pair_covariance =
        pair_kernel->jointEnergyGradientCovariance(fit_positions);
    EigenMatrix rows;
    Eigen::VectorXd indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        state.observations.R, rows, indices);
    const Eigen::VectorXd targets = state.posterior.residual() / y_scale_;
    const double residual_amplitude_floor =
        std::log(likelihoodDiagonal(rows).mean() + jitter_sigma2);
    const ConditionalPosterior background = state.posterior;
    // Configurations that carry the residual process. Every conditioning
    // anchor is one of them, so the residual still vanishes exactly at the
    // background's own rows and the anchor solve is the exact one; the added
    // rows contribute the same farthest-point subset the background's
    // hyperparameter fit uses, so no new size enters the model. Assembly
    // then costs one configuration pair per (configuration, inducing
    // configuration) rather than one per configuration pair.
    const Eigen::Index anchor_count = state.conditioning.fitAnchorCount();
    std::vector<Eigen::Index> inducing;
    inducing.reserve(static_cast<std::size_t>(anchor_count) +
                     static_cast<std::size_t>(count));
    for (Eigen::Index row = 0; row < anchor_count; ++row)
        inducing.push_back(row);
    for (const int row: selectOptimizationSubsetRows(state.observations))
        inducing.push_back(anchor_count + row);
    last_residual_inducing_count_ =
        static_cast<Eigen::Index>(inducing.size()) >= fit_positions.rows()
            ? fit_positions.rows()
            : static_cast<Eigen::Index>(inducing.size());
    last_residual_configuration_count_ = fit_positions.rows();
    if (report_level >= 1)
        log_man << "Environment residual: " << last_residual_inducing_count_
                << " inducing of " << last_residual_configuration_count_
                << " configurations; reported residual variance is the "
                   "sparse posterior's, exact per configuration.\n";
    const bool use_matern52 = detail::useMatern52EnvironmentKernel();
    const auto prepared_sparse = [&] {
        ScopedPhaseTimer assembly_timer(PhaseTimers::assembly_seconds);
        return SpeciesEnvironmentKernel::prepareSparseJoint(
            environments, inducing, backend().mpi(), backend().local(),
            backend().environmentGpu());
    }();
    double best_nlml = baseline_nlml;
    ScgOptimizationSettings settings = scg_opt_settings;
    settings.active_parameters.clear();
    settings.use_tail_lower_barrier = false;
    Eigen::VectorXd standalone_start;
    const double log_pair_scale_bound =
        -0.5 * std::log(std::numeric_limits<double>::epsilon());
    for (const bool include_pairs: {false, true}) {
        ConditionalPosterior posterior = background;
        const EigenMatrix fixed =
            include_pairs ? pair_covariance
                          : EigenMatrix::Zero(pair_covariance.rows(),
                                              pair_covariance.cols());
        EnvironmentFitObjective objective{
            posterior,
            state.conditioning,
            environments,
            fixed,
            inducing,
            {},
            std::log(outputVarianceScaleSquared()),
            backend().mpi(),
            backend().local(),
            backend().environmentGpu(),
            &prepared_sparse,
            include_pairs,
            use_matern52};
        const Eigen::Index n_species =
            static_cast<Eigen::Index>(motion_scales.size());
        Eigen::VectorXd theta(1 + n_species + (include_pairs ? 1 : 0)),
            rho0(n_species);
        const double atoms =
            static_cast<double>(environments.front().values.rows());
        theta(0) =
            sexpat_cov_func->combineParameters()(0) - 2.0 * std::log(atoms);
        for (const auto& [number, scale]: motion_scales) {
            const Eigen::Index index = objective.species.size();
            objective.species.push_back(number);
            rho0(index) = scale;
            theta(index + 1) = std::log(scale);
        }
        if (include_pairs) theta(1 + n_species) = 0.0;
        const double strength = 1e-4 + 1e-3 * count;
        auto config = funcmin::makeMapObjectiveConfig(rows, targets, theta,
                                                      strength, rho0, settings);
        config.lengthscale_count = n_species;
        config.parameter_lower = Eigen::VectorXd::Constant(
            theta.size(), -std::numeric_limits<double>::infinity());
        config.parameter_upper = Eigen::VectorXd::Constant(
            theta.size(), std::numeric_limits<double>::infinity());
        config.parameter_lower.segment(1, n_species) =
            rho0.array().log() +
            0.5 * std::log(std::numeric_limits<double>::epsilon());
        // Length scales no shorter than the data's own spacing per species.
        for (Eigen::Index index = 0; index < n_species; ++index) {
            const auto floor_it = spacing_floors.find(
                objective.species[static_cast<std::size_t>(index)]);
            if (floor_it == spacing_floors.end() || !(floor_it->second > 0.0))
                continue;
            const double log_floor = std::log(floor_it->second);
            config.parameter_lower(index + 1) =
                std::max(config.parameter_lower(index + 1), log_floor);
            theta(index + 1) = std::max(theta(index + 1), log_floor);
        }
        config.parameter_lower(0) = residual_amplitude_floor;
        theta(0) = std::max(theta(0), residual_amplitude_floor);
        if (include_pairs) {
            config.parameter_lower(1 + n_species) = -log_pair_scale_bound;
            config.parameter_upper(1 + n_species) = log_pair_scale_bound;
        }
        funcmin::restoreMapAmplitudeFeasibility(theta, config);
        double initial = 0.0;
        Eigen::VectorXd gradient;
        const auto evaluate_map = [&](const Eigen::VectorXd& point,
                                      double& value,
                                      Eigen::VectorXd& derivative) {
            EnergyAndGradient result(value, derivative);
            objective.evaluate(point, rows, indices, targets, result);
            funcmin::applyMapPenalty(point, config, value, &derivative);
        };
        evaluate_map(theta, initial, gradient);
        const double default_initial = initial;
        const Eigen::VectorXd fit_start = theta;
        const Eigen::VectorXd fit_start_gradient = gradient;
        bool warm_start_used = false;
        if (active_posterior_ && active_posterior_->environment_kernel) {
            const auto& retained = *active_posterior_->environment_kernel;
            Eigen::VectorXd warm = theta;
            warm(0) = std::log(retained.magnitudeVariance()) -
                      objective.log_output_variance;
            for (std::size_t i = 0; i < objective.species.size(); ++i) {
                const auto found =
                    retained.lengthScales().find(objective.species[i]);
                if (found != retained.lengthScales().end())
                    warm(i + 1) = std::log(found->second);
            }
            warm_start_used = improveMapStart(warm, config, evaluate_map, theta,
                                              initial, gradient);
        }
        // The standalone optimum seeds the sum only when it improves the
        // sum's own MAP objective. With learnable pair scale, try both unit
        // pair weight and attenuated pair weight so pair+soap strictly nests
        // standalone soap as well as pair.
        bool component_start_used = false;
        if (include_pairs && standalone_start.size() == 1 + n_species) {
            Eigen::VectorXd nested_unit = theta;
            nested_unit.head(1 + n_species) = standalone_start;
            nested_unit(1 + n_species) = 0.0;
            component_start_used =
                improveMapStart(nested_unit, config, evaluate_map, theta,
                                initial, gradient) ||
                component_start_used;
            Eigen::VectorXd nested_low = nested_unit;
            nested_low(1 + n_species) = -0.25 * log_pair_scale_bound;
            component_start_used =
                improveMapStart(nested_low, config, evaluate_map, theta,
                                initial, gradient) ||
                component_start_used;
        }
        warm_start_used = warm_start_used || component_start_used;
        // A stationary warm start keeps the retained candidate as it is.
        const bool stationary_warm_start =
            warm_start_used && !component_start_used &&
            warmStartStationary(fit_start, fit_start_gradient, theta, gradient,
                                settings.common.tolerance_sol);
        bool optimized = std::isfinite(initial) && gradient.allFinite();
        if (optimized && !stationary_warm_start) {
            funcmin::RgminOpt optimizer;
            optimizer.setAlgorithmSettings(settings);
            optimizer.setMethod(rgmin_method_set_
                                    ? static_cast<rgmin_method_t>(rgmin_method_)
                                    : RGMIN_LBFGS);
            optimizer.optimize(rows, indices, targets, theta,
                               &EnvironmentFitObjective::evaluate, objective,
                               strength, rho0, &config);
            optimized = !optimizer.failedOptim;
        }
        double value = initial;
        if (!stationary_warm_start) {
            EnergyAndGradient final_result(value, gradient);
            objective.evaluate(theta, rows, indices, targets, final_result);
            funcmin::applyMapPenalty(theta, config, value, &gradient);
        }
        optimized = optimized && std::isfinite(value) && value <= initial &&
                    gradient.allFinite() && posterior.valid();
        const bool feasible = std::isfinite(value) && value <= initial &&
                              gradient.allFinite() && posterior.valid();
        if (!include_pairs && feasible) standalone_start = theta;
        if (settings.common.report_level >= 2) {
            for (Eigen::Index i = 0; i < theta.size(); ++i)
                std::fprintf(stderr,
                             "[environment-fit] parameter=%lld theta=%.17g "
                             "gradient=%.17g lower=%.17g upper=%.17g\n",
                             static_cast<long long>(i), theta(i), gradient(i),
                             config.parameter_lower.size()
                                 ? config.parameter_lower(i)
                                 : -std::numeric_limits<double>::infinity(),
                             config.parameter_upper.size()
                                 ? config.parameter_upper(i)
                                 : std::numeric_limits<double>::infinity());
        }
        if (settings.common.check_derivative) {
            const Eigen::VectorXd analytical = gradient;
            const double center = value;
            for (Eigen::Index i = 0; i < theta.size(); ++i) {
                for (const double step: {1e-4, 1e-5, 1e-6}) {
                    const bool central =
                        theta(i) - step >= config.parameter_lower(i);
                    Eigen::VectorXd point = theta, ignored;
                    double first = 0.0, second = 0.0;
                    point(i) += step;
                    evaluate_map(point, first, ignored);
                    point(i) = theta(i) + (central ? -step : 2.0 * step);
                    evaluate_map(point, second, ignored);
                    const double numerical =
                        central ? (first - second) / (2.0 * step)
                                : (-3.0 * center + 4.0 * first - second) /
                                      (2.0 * step);
                    std::fprintf(
                        stderr,
                        "[environment-derivative] parameter=%lld "
                        "step=%.17g analytical=%.17g numerical=%.17g\n",
                        static_cast<long long>(i), step, analytical(i),
                        numerical);
                }
            }
            evaluate_map(theta, value, gradient);
        }
        if (feasible) posterior.prepareLocalPrediction();
        const double nlml = feasible ? posterior.negativeLogLikelihood()
                                     : std::numeric_limits<double>::infinity();
        const double loo = feasible
                               ? posterior.negativeLogLeaveOneGeometryOut(count)
                               : std::numeric_limits<double>::infinity();
        // Model evidence compares feasible candidates. Optimizer stationarity
        // is reported separately from the value of the fitted posterior.
        // Require a non-trivial marginal-likelihood gain over the pair
        // baseline (at least 0.5 nats) before adopting an environment kernel,
        // preventing amplitude-floor numerical jitter from triggering dense
        // environment covariance projection across all background anchors.
        constexpr double kMinEnvironmentEvidenceNats = 0.5;
        const bool beats_best =
            state.environment_kernel
                ? (nlml < best_nlml)
                : (nlml + kMinEnvironmentEvidenceNats < best_nlml);
        const bool selected =
            feasible && beats_best && loo < baseline_loo;
        if (selected) {
            for (auto& evidence: active_kernel_evidence_)
                evidence.selected = false;
            state.posterior = std::move(posterior);
            state.kernel_projection = std::move(objective.projection);
            state.includes_pair = include_pairs;
            state.kernel_name = include_pairs ? pair_env_name : env_name;
            state.environment_kernel =
                std::make_shared<SpeciesEnvironmentKernel>(
                    descriptor, objective.lengths(theta),
                    std::exp(theta(0) + objective.log_output_variance),
                    backend().local(), backend().environmentGpu(),
                    use_matern52);
            const double chosen_pair_scale = objective.pairScale(theta);
            state.pair_scale = include_pairs ? chosen_pair_scale : 1.0;
            const std::shared_ptr<const KernelOperator> scaled_pair =
                include_pairs
                    ? std::make_shared<Scaled>(pair_kernel, chosen_pair_scale)
                    : nullptr;
            state.kernel =
                include_pairs
                    ? std::make_shared<Sum>(
                          std::vector<std::shared_ptr<const KernelOperator>>{
                              scaled_pair, state.environment_kernel})
                    : std::shared_ptr<const KernelOperator>(
                          state.environment_kernel);
            best_nlml = nlml;
        }
        active_kernel_evidence_.push_back(
            {include_pairs ? pair_env_name : env_name, nlml, loo, optimized,
             selected, default_initial, initial, value, warm_start_used,
             objective.evaluations});
    }
    if (report_level >= 1)
        for (const auto& evidence: active_kernel_evidence_)
            log_man << "Active kernel evidence: " << evidence.kernel << " NLML "
                    << evidence.nlml << " geometry_LOO "
                    << evidence.geometry_loo << " optimized "
                    << evidence.optimized << " selected " << evidence.selected
                    << " initial_MAP " << evidence.initial_map
                    << " default_initial_MAP " << evidence.default_initial_map
                    << " final_MAP " << evidence.final_map << " warm_start "
                    << evidence.warm_start_used << " evaluations "
                    << evidence.objective_evaluations << "\n";
#else
    (void)state;
#endif
}

void GaussianProcessRegression::selectAdditivePairResidual(
    ActivePosteriorState& state)
{
    AtomsConfiguration additive_configuration = atoms_config;
    if (length_scale_ties_.valid) {
        // The independent pair process shares chemical parents; environment
        // refinements and released scales belong to the many-body component.
        for (Eigen::Index i = 0; i < additive_configuration.pairtype.size();
             ++i) {
            auto& type = additive_configuration.pairtype.data()[i];
            if (type < 0) continue;
            if (static_cast<std::size_t>(type) >=
                length_scale_ties_.parent.size())
                throw std::invalid_argument("invalid chemical pair parent");
            type = length_scale_ties_.parent[static_cast<std::size_t>(type)];
        }
        additive_configuration.n_pt = length_scale_ties_.base_count;
        additive_configuration.n_base_pt = 0;
        additive_configuration.pair_type_parent.clear();
    }
    const Eigen::Index length_count = additive_configuration.n_pt;
    if (length_count <= 0) return;
    const AdditivePairKernel prototype(
        additive_configuration, Eigen::VectorXd::Ones(length_count), 1.0);
    const auto& pairs = prototype.pairs();
    if (pairs.empty()) return;
    const auto retained_kernel = state.kernel;
    const bool retained_pair = state.includes_pair;
    const double retained_pair_scale = state.pair_scale;
    std::string retained_name = "pair";
    for (const auto& evidence: active_kernel_evidence_)
        if (evidence.selected) retained_name = evidence.kernel;
    const Eigen::Index count = state.observations.R.rows();
    const double baseline_nlml = state.posterior.negativeLogLikelihood();
    const double baseline_loo =
        state.posterior.negativeLogLeaveOneGeometryOut(count);
    const Coord fit_positions =
        state.conditioning.positions(state.observations.R);
    const auto features = prototype.rowFeatures(fit_positions);
    const Eigen::Index dimensions = prototype.dimensions();
    // Types with pairs, their inverse-distance spread over the fit rows
    // (the initial length scale) and the smallest nonzero separation of two
    // sampled inverse distances (the length-scale floor).
    std::vector<Eigen::Index> types;
    Eigen::VectorXd spread(length_count), spacing(length_count);
    for (Eigen::Index type = 0; type < length_count; ++type) {
        std::vector<double> values;
        for (const auto& row: features)
            for (std::size_t p = 0; p < pairs.size(); ++p)
                if (pairs[p].type == type)
                    values.push_back(row.u(static_cast<Eigen::Index>(p)));
        if (values.empty()) continue;
        double mean = 0.0;
        for (const double v: values)
            mean += v;
        mean /= static_cast<double>(values.size());
        double variance = 0.0;
        for (const double v: values)
            variance += (v - mean) * (v - mean);
        variance /= static_cast<double>(values.size());
        std::sort(values.begin(), values.end());
        double separation = std::numeric_limits<double>::infinity();
        for (std::size_t i = 1; i < values.size(); ++i) {
            const double d = values[i] - values[i - 1];
            if (d > 0.0) separation = std::min(separation, d);
        }
        types.push_back(type);
        spread(type) = variance > 0.0 ? std::sqrt(2.0 * variance) : 1.0;
        spacing(type) = std::isfinite(separation) ? separation : 0.0;
    }
    if (types.empty()) return;
    const EigenMatrix pair_covariance =
        retained_kernel->jointEnergyGradientCovariance(fit_positions);
    EigenMatrix rows;
    Eigen::VectorXd indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        state.observations.R, rows, indices);
    const Eigen::VectorXd targets = state.posterior.residual() / y_scale_;
    const double residual_amplitude_floor =
        std::log(likelihoodDiagonal(rows).mean() + jitter_sigma2);
    const ConditionalPosterior background = state.posterior;
    double best_nlml = baseline_nlml;
    ScgOptimizationSettings settings = scg_opt_settings;
    settings.active_parameters.clear();
    settings.use_tail_lower_barrier = false;
    Eigen::VectorXd standalone_start;
    for (const bool include_pairs: {false, true}) {
        ConditionalPosterior posterior = background;
        const EigenMatrix fixed =
            include_pairs ? pair_covariance
                          : EigenMatrix::Zero(pair_covariance.rows(),
                                              pair_covariance.cols());
        AdditivePairFitObjective objective{
            posterior,
            state.conditioning,
            features,
            pairs,
            dimensions,
            length_count,
            fixed,
            types,
            std::log(outputVarianceScaleSquared()),
            backend().mpi(),
            backend().local()};
        const Eigen::Index parameters =
            1 + static_cast<Eigen::Index>(types.size());
        Eigen::VectorXd theta(parameters), rho0(parameters - 1);
        // Every configuration sums one process per pair, so the residual
        // variance of a configuration is the pair-process variance times
        // the squared pair count.
        theta(0) = sexpat_cov_func->combineParameters()(0) -
                   2.0 * std::log(static_cast<double>(pairs.size()));
        for (std::size_t index = 0; index < types.size(); ++index) {
            const Eigen::Index i = static_cast<Eigen::Index>(index);
            rho0(i) = spread(types[index]);
            theta(i + 1) = std::log(rho0(i));
        }
        const double strength = 1e-4 + 1e-3 * count;
        auto config = funcmin::makeMapObjectiveConfig(rows, targets, theta,
                                                      strength, rho0, settings);
        config.parameter_lower = Eigen::VectorXd::Constant(
            theta.size(), -std::numeric_limits<double>::infinity());
        config.parameter_lower.tail(rho0.size()) =
            rho0.array().log() +
            0.5 * std::log(std::numeric_limits<double>::epsilon());
        for (std::size_t index = 0; index < types.size(); ++index) {
            const Eigen::Index i = static_cast<Eigen::Index>(index);
            const double floor = spacing(types[index]);
            if (!(floor > 0.0)) continue;
            const double log_floor = std::log(floor);
            config.parameter_lower(i + 1) =
                std::max(config.parameter_lower(i + 1), log_floor);
            theta(i + 1) = std::max(theta(i + 1), log_floor);
        }
        config.parameter_lower(0) = residual_amplitude_floor;
        theta(0) = std::max(theta(0), residual_amplitude_floor);
        funcmin::restoreMapAmplitudeFeasibility(theta, config);
        double initial = 0.0;
        Eigen::VectorXd gradient;
        const auto evaluate_map = [&](const Eigen::VectorXd& point,
                                      double& value,
                                      Eigen::VectorXd& derivative) {
            EnergyAndGradient result(value, derivative);
            objective.evaluate(point, rows, indices, targets, result);
            funcmin::applyMapPenalty(point, config, value, &derivative);
        };
        evaluate_map(theta, initial, gradient);
        const double default_initial = initial;
        const Eigen::VectorXd fit_start = theta;
        const Eigen::VectorXd fit_start_gradient = gradient;
        bool warm_start_used = false;
        if (active_posterior_ && active_posterior_->additive_kernel) {
            const auto& retained = *active_posterior_->additive_kernel;
            Eigen::VectorXd warm = theta;
            warm(0) = std::log(retained.magnitudeVariance()) -
                      objective.log_output_variance;
            if (retained.lengthScales().size() == length_count)
                for (std::size_t index = 0; index < types.size(); ++index)
                    warm(static_cast<Eigen::Index>(index) + 1) =
                        std::log(retained.lengthScales()(types[index]));
            warm_start_used = improveMapStart(warm, config, evaluate_map, theta,
                                              initial, gradient);
        }
        // The standalone optimum seeds the sum only when it improves the
        // sum's own MAP objective. Its covariance changes in the sum, so
        // this start still goes through the composite optimizer.
        const bool component_start_used =
            include_pairs &&
            improveMapStart(standalone_start, config, evaluate_map, theta,
                            initial, gradient);
        warm_start_used = warm_start_used || component_start_used;
        // A stationary warm start keeps the retained candidate as it is.
        const bool stationary_warm_start =
            warm_start_used && !component_start_used &&
            warmStartStationary(fit_start, fit_start_gradient, theta, gradient,
                                settings.common.tolerance_sol);
        bool optimized = std::isfinite(initial) && gradient.allFinite();
        if (optimized && !stationary_warm_start) {
            funcmin::RgminOpt optimizer;
            optimizer.setAlgorithmSettings(settings);
            optimizer.setMethod(rgmin_method_set_
                                    ? static_cast<rgmin_method_t>(rgmin_method_)
                                    : RGMIN_LBFGS);
            optimizer.optimize(rows, indices, targets, theta,
                               &AdditivePairFitObjective::evaluate, objective,
                               strength, rho0, &config);
            optimized = !optimizer.failedOptim;
        }
        double value = initial;
        if (!stationary_warm_start) {
            EnergyAndGradient final_result(value, gradient);
            objective.evaluate(theta, rows, indices, targets, final_result);
            funcmin::applyMapPenalty(theta, config, value, &gradient);
        }
        optimized = optimized && std::isfinite(value) && value <= initial &&
                    gradient.allFinite() && posterior.valid();
        const bool feasible = std::isfinite(value) && value <= initial &&
                              gradient.allFinite() && posterior.valid();
        if (!include_pairs && feasible) standalone_start = theta;
        if (feasible) posterior.prepareLocalPrediction();
        const double nlml = feasible ? posterior.negativeLogLikelihood()
                                     : std::numeric_limits<double>::infinity();
        const double loo = feasible
                               ? posterior.negativeLogLeaveOneGeometryOut(count)
                               : std::numeric_limits<double>::infinity();
        const bool selected =
            feasible && nlml < best_nlml && loo < baseline_loo;
        const std::string name =
            include_pairs ? retained_name + "+additive" : "additive";
        if (selected) {
            for (auto& evidence: active_kernel_evidence_)
                evidence.selected = false;
            state.posterior = std::move(posterior);
            state.kernel_projection = std::move(objective.projection);
            state.additive_kernel = std::make_shared<AdditivePairKernel>(
                additive_configuration, objective.lengths(theta),
                std::exp(theta(0) + objective.log_output_variance));
            if (!include_pairs) {
                state.environment_kernel = nullptr;
                state.cartesian_kernel = nullptr;
            }
            state.includes_pair = include_pairs && retained_pair;
            state.pair_scale = state.includes_pair ? retained_pair_scale : 1.0;
            state.kernel_name = name;
            state.kernel =
                include_pairs
                    ? std::make_shared<Sum>(
                          std::vector<std::shared_ptr<const KernelOperator>>{
                              retained_kernel, state.additive_kernel})
                    : std::shared_ptr<const KernelOperator>(
                          state.additive_kernel);
            best_nlml = nlml;
        }
        active_kernel_evidence_.push_back(
            {name, nlml, loo, optimized, selected, default_initial, initial,
             value, warm_start_used, objective.evaluations});
    }
    if (report_level >= 1)
        for (const auto& evidence: active_kernel_evidence_)
            log_man << "Active kernel evidence: " << evidence.kernel << " NLML "
                    << evidence.nlml << " geometry_LOO "
                    << evidence.geometry_loo << " optimized "
                    << evidence.optimized << " selected " << evidence.selected
                    << " initial_MAP " << evidence.initial_map
                    << " default_initial_MAP " << evidence.default_initial_map
                    << " final_MAP " << evidence.final_map << " warm_start "
                    << evidence.warm_start_used << " evaluations "
                    << evidence.objective_evaluations << "\n";
}

#if defined(GPR_HAS_RGDESC)
namespace {

/// Descriptor chart of the moving atoms for the pullback-metric kernel.
/// Frozen atoms stay at their configured positions and remain in every
/// neighbourhood. The SOAP settings are those of the environment residual.
std::shared_ptr<const geometry::CoordinateChart> makeMetricKernelChart(
    const AtomsConfiguration& configuration,
    GaussianProcessRegression::MetricKernelChart kind,
    const Eigen::VectorXd& moving_positions)
{
    using Chart = GaussianProcessRegression::MetricKernelChart;
    const Eigen::Index atoms = configuration.atomicNrs.size();
    const bool all_moving = configuration.atoms_mov.type.size() == atoms &&
                            configuration.is_frozen.size() == 0;
    if (atoms == 0 ||
        (!all_moving && (configuration.positions.size() != 3 * atoms ||
                         configuration.is_frozen.size() != atoms)))
        throw std::invalid_argument(
            "the pullback-metric kernel requires "
            "atomic numbers and frozen-atom flags");
    RgdescPullbackChart::SystemSpec spec;
    spec.atomic_numbers.resize(static_cast<std::size_t>(atoms));
    std::vector<Eigen::Index> moving;
    for (Eigen::Index atom = 0; atom < atoms; ++atom) {
        spec.atomic_numbers[static_cast<std::size_t>(atom)] =
            configuration.atomicNrs.data()[atom];
        if (all_moving || configuration.is_frozen.data()[atom] == MOVING_ATOM)
            moving.push_back(atom);
    }
    if (moving.empty() ||
        moving.size() !=
            static_cast<std::size_t>(configuration.atoms_mov.type.size()) ||
        moving_positions.size() != 3 * static_cast<Eigen::Index>(moving.size()))
        throw std::invalid_argument(
            "the pullback-metric chart does not match the moving atoms");
    spec.anchor_positions = Eigen::VectorXd::Zero(3 * atoms);
    if (configuration.positions.size() == 3 * atoms)
        spec.anchor_positions = Eigen::Map<const Eigen::VectorXd>(
            configuration.positions.data(), configuration.positions.size());
    for (std::size_t atom = 0; atom < moving.size(); ++atom)
        spec.anchor_positions.segment<3>(3 * moving[atom]) =
            moving_positions.segment<3>(3 * static_cast<Eigen::Index>(atom));
    if (!all_moving) {
        spec.moving_mask.assign(static_cast<std::size_t>(atoms), 0u);
        for (const Eigen::Index atom: moving)
            spec.moving_mask[static_cast<std::size_t>(atom)] = 1u;
    }
    if (geometry::cellIsMicLattice(configuration.cell)) {
        for (int axis = 0; axis < 3; ++axis) {
            for (int other = 0; other < 3; ++other)
                spec.cell(axis, other) = configuration.cell[3 * axis + other];
            spec.periodic[static_cast<std::size_t>(axis)] =
                spec.cell.row(axis).squaredNorm() > 0.0;
        }
    }
    switch (kind) {
        case Chart::Soap: {
            rgdesc_soap_config_t cfg = rgdesc_soap_config_default();
            cfg.cutoff = 4.0;
            cfg.smoothing_kind = RGDESC_SMOOTHING_SHIFTED_COSINE;
            cfg.smoothing_width = 0.5;
            cfg.radial_basis = RGDESC_RADIAL_GTO;
            cfg.gaussian_width = 0.3;
            cfg.max_radial = 5;
            cfg.max_angular = 4;
            cfg.include_l0 = 1u;
            cfg.off_diagonal_sqrt2 = 1u;
            cfg.center_atom_weight = 1.0;
            cfg.aggregation = RGDESC_AGG_PER_ATOM;
            cfg.normalization = RGDESC_NORM_L2_UNIT;
            return RgdescPullbackChart::soap(std::move(spec), cfg);
        }
        case Chart::Ace:
            return RgdescPullbackChart::ace(std::move(spec));
        case Chart::Morse:
            return RgdescPullbackChart::morse(std::move(spec));
        case Chart::Off:
            break;
    }
    throw std::invalid_argument("no pullback-metric chart is selected");
}

const char* metricKernelName(GaussianProcessRegression::MetricKernelChart kind)
{
    using Chart = GaussianProcessRegression::MetricKernelChart;
    switch (kind) {
        case Chart::Soap:
            return "metric-soap";
        case Chart::Ace:
            return "metric-ace";
        case Chart::Morse:
            return "metric-morse";
        case Chart::Off:
            break;
    }
    return "metric";
}

}  // namespace
#endif

void GaussianProcessRegression::selectMetricKernel(ActivePosteriorState& state)
{
#if defined(GPR_HAS_RGDESC)
    if (metric_kernel_chart_ == MetricKernelChart::Off) return;
    const Eigen::Index count = state.observations.R.rows();
    const Eigen::Index dimension = state.observations.R.cols();
    if (count <= 0 || dimension <= 0 || dimension % 3 != 0) return;
    const Coord fit_positions =
        state.conditioning.positions(state.observations.R);
    const Eigen::Index anchors = state.conditioning.fitAnchorCount();
    const Eigen::Index total = fit_positions.rows();
    if (total != anchors + count) return;
    const auto chart = makeMetricKernelChart(atoms_config, metric_kernel_chart_,
                                             fit_positions.row(0).transpose());
    const SpectralMaternPullbackKernel prior(
        chart, SpectralMaternPullbackKernel::Config{});

    // The correction vanishes at the anchors and matches the residual of the
    // background at the added rows. Chart values and Jacobians of those
    // rows are evaluated once, here, for every objective evaluation below.
    const SpectralMaternPullbackKernel::PreparedPullbackJoint prepared = [&] {
        ScopedPhaseTimer assembly_timer(PhaseTimers::assembly_seconds);
        return prior.prepareJoint(fit_positions);
    }();
    using Hyperparameters = SpectralMaternPullbackKernel::Hyperparameters;
    using Derivative = SpectralMaternPullbackKernel::Derivative;
    const double infinity = std::numeric_limits<double>::infinity();
    const auto toTheta = [](const Hyperparameters& h) -> Eigen::Vector4d {
        return Eigen::Vector4d(std::log(h.magnitude_variance),
                               std::log(h.length_scale),
                               std::log(std::max(h.residual_variance,
                                                 1e-12 * h.magnitude_variance)),
                               std::log(h.residual_length_scale));
    };
    const auto toHyperparameters =
        [](const Eigen::Vector4d& theta) -> Hyperparameters {
        Hyperparameters h;
        h.magnitude_variance = std::exp(theta(0));
        h.length_scale = std::exp(theta(1));
        h.residual_variance = std::exp(theta(2));
        h.residual_length_scale = std::exp(theta(3));
        return h;
    };
    const auto usable = [](const Hyperparameters& h) {
        return h.magnitude_variance > 0.0 &&
               std::isfinite(h.magnitude_variance) && h.length_scale > 0.0 &&
               std::isfinite(h.length_scale) && h.residual_variance > 0.0 &&
               std::isfinite(h.residual_variance) &&
               h.residual_length_scale > 0.0 &&
               std::isfinite(h.residual_length_scale);
    };

    // The objective is the likelihood the candidates are compared by: the
    // acquired rows under the background posterior plus the metric kernel
    // conditioned to vanish at the anchors, in physical units. The kernel's
    // own marginal likelihood of zeros at the anchors and the whole residual
    // at the acquired rows ignores the background covariance that already
    // explains part of that residual. Chart values and Jacobians come from
    // the prepared invariants: no evaluation repeats them.
    ConditionalPosterior trial = state.posterior;
    ConditionalKernelProjection trial_projection;
    std::size_t conditional_evaluations = 0;
    const auto conditionalValue = [&](const Eigen::Vector4d& theta,
                                      Eigen::Vector4d* gradient) -> double {
        ++conditional_evaluations;
        if (!theta.allFinite()) return infinity;
        const Hyperparameters h = toHyperparameters(theta);
        if (!usable(h)) return infinity;
        const SpectralMaternPullbackKernel kernel =
            prior.withHyperparameters(h);
        const EigenMatrix joint = [&] {
            ScopedPhaseTimer assembly_timer(PhaseTimers::assembly_seconds);
            return kernel.jointEnergyGradientCovariance(prepared,
                                                        Derivative::None);
        }();
        EigenMatrix covariance;
        if (!joint.allFinite() ||
            !state.conditioning.prepare(joint, trial_projection, covariance) ||
            !state.conditioning.condition(trial, covariance) || !trial.valid())
            return infinity;
        const double value = trial.negativeLogLikelihood();
        if (gradient && std::isfinite(value)) {
            std::vector<EigenMatrix> derivatives;
            derivatives.reserve(4);
            {
                ScopedPhaseTimer assembly_timer(PhaseTimers::assembly_seconds);
                for (const Derivative derivative:
                     {Derivative::LogMagnitudeVariance,
                      Derivative::LogLengthScale,
                      Derivative::LogResidualVariance,
                      Derivative::LogResidualLengthScale})
                    derivatives.push_back(kernel.jointEnergyGradientCovariance(
                        prepared, derivative));
            }
            const Eigen::VectorXd contracted = state.conditioning.gradient(
                trial, trial_projection, derivatives);
            if (contracted.size() != 4 || !contracted.allFinite())
                return infinity;
            *gradient = contracted;
        }
        return value;
    };

    // The rows identify a length scale only within their own extent: one far
    // above the largest separation, with the magnitude grown to match, is
    // the same low-order polynomial at every such length and leaves the
    // covariance singular to working precision. Each length stays within a
    // factor e^2 of the separations of the rows it is fitted on, in
    // descriptor units for the metric term and Cartesian units for the
    // residual term.
    Eigen::Vector4d length_lower = Eigen::Vector4d::Constant(-infinity);
    Eigen::Vector4d length_upper = Eigen::Vector4d::Constant(infinity);
    {
        double descriptor_min = infinity, descriptor_max = 0.0;
        double cartesian_min = infinity, cartesian_max = 0.0;
        for (const auto& pair: prepared.pairs) {
            if (pair.i == pair.j) continue;
            if (pair.desc_dist2 > 0.0 && std::isfinite(pair.desc_dist2)) {
                descriptor_min = std::min(descriptor_min, pair.desc_dist2);
                descriptor_max = std::max(descriptor_max, pair.desc_dist2);
            }
            if (pair.cart_dist2 > 0.0 && std::isfinite(pair.cart_dist2)) {
                cartesian_min = std::min(cartesian_min, pair.cart_dist2);
                cartesian_max = std::max(cartesian_max, pair.cart_dist2);
            }
        }
        if (descriptor_max > 0.0) {
            length_lower(1) = 0.5 * std::log(descriptor_min) - 2.0;
            length_upper(1) = 0.5 * std::log(descriptor_max) + 2.0;
        }
        if (cartesian_max > 0.0) {
            length_lower(3) = 0.5 * std::log(cartesian_min) - 2.0;
            length_upper(3) = 0.5 * std::log(cartesian_max) + 2.0;
        }
    }
    // A variance far above the noise of the rows it is conditioned on puts
    // the rounding error of the covariance above that noise. Each variance
    // keeps the conditioned system's condition number below the inverse
    // square root of the machine precision.
    {
        double noise_floor = infinity;
        for (Eigen::Index i = 0; i < state.conditioning.noise.size(); ++i) {
            const double value = state.conditioning.noise(i);
            if (value > 0.0 && std::isfinite(value))
                noise_floor = std::min(noise_floor, value);
        }
        if (std::isfinite(noise_floor)) {
            const double cap =
                std::log(noise_floor) -
                0.5 * std::log(std::numeric_limits<double>::epsilon());
            length_upper(0) = cap;
            length_upper(2) = cap;
        }
    }
    const auto withinLengths = [&](const Eigen::Vector4d& point) {
        return Eigen::Vector4d(
            point.cwiseMax(length_lower).cwiseMin(length_upper));
    };

    // The previous fit of the same correction is the warm start. Its length
    // is carried in descriptor units, since the chart scale follows the
    // anchor.
    Eigen::Vector4d theta = Eigen::Vector4d::Zero();
    Eigen::Vector4d slope = Eigen::Vector4d::Zero();
    double start_value = infinity;
    bool warm_start = false;
    bool fitted = false;
    if (active_posterior_ && active_posterior_->metric_kernel) {
        const auto& previous = *active_posterior_->metric_kernel;
        Hyperparameters h;
        h.magnitude_variance = previous.magnitudeVariance();
        h.length_scale =
            previous.lengthScale() * previous.chartScale() / prior.chartScale();
        h.residual_variance = previous.residualVariance();
        h.residual_length_scale = previous.residualLengthScale();
        if (usable(h)) {
            theta = withinLengths(toTheta(h));
            start_value = conditionalValue(theta, &slope);
            warm_start = std::isfinite(start_value);
            fitted = warm_start;
        }
    }
    double standalone_initial = std::numeric_limits<double>::quiet_NaN();
    double standalone_final = std::numeric_limits<double>::quiet_NaN();
    int standalone_evaluations = 0;
    bool standalone_converged = false;
    if (!warm_start) {
        // Cold start: the kernel's own marginal likelihood of the targets,
        // zero at the anchors, gives the scales the conditional fit opens at.
        const Eigen::VectorXd residual = state.posterior.residual() / y_scale_;
        Eigen::VectorXd targets =
            Eigen::VectorXd::Zero(total * (dimension + 1));
        targets.segment(anchors, count) = residual.head(count);
        for (Eigen::Index channel = 0; channel < dimension; ++channel)
            targets.segment((channel + 1) * total + anchors, count) =
                -residual.segment((channel + 1) * count, count);
        EigenMatrix rows;
        Eigen::VectorXd indices;
        aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
            state.observations.R, rows, indices);
        const double noise = likelihoodDiagonal(rows).mean() + jitter_sigma2;
        SpectralMaternPullbackKernel::HyperparameterOptimizationConfig opening;
        opening.max_iterations = 20;
        opening.grad_inf_tol = 1e-3;
        opening.relative_nlml_tol = 1e-8;
        const auto opened = prior.optimizeHyperparameters(
            prepared, targets, noise, noise, opening);
        standalone_initial = opened.initial_nlml;
        standalone_final = opened.final_nlml;
        standalone_evaluations = opened.function_evaluations;
        standalone_converged = opened.converged;
        if (std::isfinite(opened.final_nlml)) {
            // The likelihood is in physical units, the fit in training units.
            Hyperparameters h = opened.best_hyperparameters;
            h.magnitude_variance *= outputVarianceScaleSquared();
            h.residual_variance *= outputVarianceScaleSquared();
            h.residual_variance =
                std::max(h.residual_variance, 1e-12 * h.magnitude_variance);
            if (usable(h)) {
                // These scales stand when the conditional objective cannot
                // be evaluated at them; the candidates below still decide.
                theta = withinLengths(toTheta(h));
                fitted = true;
                start_value = conditionalValue(theta, &slope);
            }
        }
    }
    const bool conditional = std::isfinite(start_value);
    double final_value = start_value;
    bool conditional_converged = false;
    if (conditional) {
        // Quasi-Newton descent in the four log parameters. A step moves no
        // parameter by more than a factor e^2, and the box keeps each within
        // e^12 of its start and each length within the extent of the rows.
        const Eigen::Vector4d lower =
            (theta.array() - 12.0).matrix().cwiseMax(length_lower);
        const Eigen::Vector4d upper =
            (theta.array() + 12.0).matrix().cwiseMin(length_upper);
        Eigen::Matrix4d inverse = Eigen::Matrix4d::Identity();
        for (int iteration = 0; iteration < 12; ++iteration) {
            if (slope.cwiseAbs().maxCoeff() <
                1e-3 * (1.0 + std::abs(final_value))) {
                conditional_converged = true;
                break;
            }
            Eigen::Vector4d direction = -(inverse * slope);
            if (!direction.allFinite() || !(direction.dot(slope) < 0.0)) {
                inverse.setIdentity();
                direction = -slope;
            }
            const double longest = direction.cwiseAbs().maxCoeff();
            if (longest > 2.0) direction *= 2.0 / longest;
            Eigen::Vector4d next = theta;
            double next_value = infinity;
            bool accepted = false;
            double scale = 1.0;
            for (int trial_step = 0; trial_step < 6; ++trial_step) {
                next =
                    (theta + scale * direction).cwiseMax(lower).cwiseMin(upper);
                next_value = conditionalValue(next, nullptr);
                if (std::isfinite(next_value) &&
                    next_value <=
                        final_value + 1e-4 * slope.dot(next - theta)) {
                    accepted = true;
                    break;
                }
                scale *= 0.3;
            }
            if (!accepted) {
                conditional_converged = true;
                break;
            }
            Eigen::Vector4d next_slope = Eigen::Vector4d::Zero();
            const double confirmed = conditionalValue(next, &next_slope);
            if (!std::isfinite(confirmed)) break;
            const Eigen::Vector4d step = next - theta;
            const Eigen::Vector4d change = next_slope - slope;
            const double decrease = final_value - confirmed;
            theta = next;
            slope = next_slope;
            final_value = confirmed;
            const double curvature = step.dot(change);
            if (curvature > 1e-10 * step.norm() * change.norm()) {
                const Eigen::Matrix4d left =
                    Eigen::Matrix4d::Identity() -
                    step * change.transpose() / curvature;
                const Eigen::Matrix4d updated =
                    left * inverse * left.transpose() +
                    step * step.transpose() / curvature;
                inverse = updated;
            } else {
                inverse.setIdentity();
            }
            if (decrease < 1e-4 * (1.0 + std::abs(final_value))) {
                conditional_converged = true;
                break;
            }
        }
    }
    struct {
        double initial_nlml, final_nlml;
        int function_evaluations;
        bool converged;
    } fit{conditional ? start_value : standalone_initial,
          conditional ? final_value : standalone_final,
          standalone_evaluations + static_cast<int>(conditional_evaluations),
          conditional ? conditional_converged : standalone_converged};
    const double opening_nlml = fit.initial_nlml;
    const auto metric =
        fitted ? std::make_shared<const SpectralMaternPullbackKernel>(
                     prior.withHyperparameters(toHyperparameters(theta))
                         .retainingChartPoints())
               : nullptr;

    const std::string label = metricKernelName(metric_kernel_chart_);
    const auto selected_kernel = state.kernel;
    std::string retained_name = "pair";
    for (const auto& evidence: active_kernel_evidence_)
        if (evidence.selected) retained_name = evidence.kernel;
    const ConditionalPosterior background = state.posterior;
    const double baseline_loo = active_kernel_evidence_.front().geometry_loo;
    double best_nlml = state.posterior.negativeLogLikelihood();
    for (const bool include_selected: {false, true}) {
        if (include_selected && (metric_kernel_only_ || !selected_kernel))
            continue;
        const std::string name =
            include_selected ? retained_name + "+" + label : label;
        ConditionalPosterior posterior = background;
        ConditionalKernelProjection projection;
        bool feasible = false;
        if (metric) {
            const std::shared_ptr<const KernelOperator> candidate =
                include_selected
                    ? std::make_shared<Sum>(
                          std::vector<std::shared_ptr<const KernelOperator>>{
                              selected_kernel, metric})
                    : std::shared_ptr<const KernelOperator>(metric);
            EigenMatrix covariance;
            feasible =
                state.conditioning.prepareKernel(
                    *candidate, state.observations.R, projection, covariance) &&
                state.conditioning.condition(posterior, covariance) &&
                posterior.valid();
            if (feasible) posterior.prepareLocalPrediction();
            const double nlml = feasible
                                    ? posterior.negativeLogLikelihood()
                                    : std::numeric_limits<double>::infinity();
            const double loo =
                feasible ? posterior.negativeLogLeaveOneGeometryOut(count)
                         : std::numeric_limits<double>::infinity();
            const bool selected =
                feasible && (metric_kernel_only_ ||
                             (nlml < best_nlml && loo < baseline_loo));
            if (selected) {
                for (auto& evidence: active_kernel_evidence_)
                    evidence.selected = false;
                state.posterior = std::move(posterior);
                state.kernel_projection = std::move(projection);
                state.metric_kernel = metric;
                if (!include_selected) {
                    state.environment_kernel = nullptr;
                    state.cartesian_kernel = nullptr;
                    state.additive_kernel = nullptr;
                    state.includes_pair = false;
                    state.pair_scale = 1.0;
                }
                state.kernel_name = name;
                state.kernel = candidate;
                best_nlml = nlml;
            }
            active_kernel_evidence_.push_back(
                {name, nlml, loo, fit.converged, selected, opening_nlml,
                 fit.initial_nlml, fit.final_nlml, warm_start,
                 static_cast<std::size_t>(fit.function_evaluations)});
        } else {
            active_kernel_evidence_.push_back(
                {name, std::numeric_limits<double>::infinity(),
                 std::numeric_limits<double>::infinity(), false, false});
        }
    }
    if (report_level >= 1 && metric)
        log_man << "Metric kernel " << label << ": chart dimension "
                << chart->rank() << ", chart scale " << metric->chartScale()
                << ", magnitude " << metric->magnitudeVariance() << ", length "
                << metric->lengthScale() << ", residual variance "
                << metric->residualVariance() << ", residual length "
                << metric->residualLengthScale() << ", metric ridge "
                << metric->effectiveMetricRegularization()
                << ", conditional NLML " << fit.initial_nlml << " -> "
                << fit.final_nlml << " in " << fit.function_evaluations
                << " evaluations, warm start " << warm_start << ", rows "
                << count << " on " << anchors << " anchors.\n";
#else
    (void)state;
#endif
}

bool GaussianProcessRegression::refreshActivePosterior(
    const Observation& full_observation)
{
    if (atomic_environment_model_) return false;
    if (!active_posterior_) return false;
    const auto retained = active_posterior_;
    if (reconditionActivePosterior(full_observation, *retained)) return true;
    // Reconditioning keeps the previous correction. When that factor is not
    // positive definite on a longer suffix, a full rebuild would fold the
    // suffix into the pair background and the metric kernel would be left
    // with one new row. Refit it on the suffix against the unchanged
    // background instead.
    if (metric_kernel_chart_ == MetricKernelChart::Off || !sexpat_cov_func)
        return false;
    const bool metric_owned =
        metric_kernel_only_ || static_cast<bool>(retained->metric_kernel);
    if (!metric_owned) return false;
    if (report_level >= 1)
        log_man << "Metric kernel refresh: reconditioning failed; "
                   "refitting the acquired suffix.\n";
    const auto n_lengths = sexpat_cov_func->getLengthScaleRef().size();
    const std::vector<bool> active(static_cast<std::size_t>(n_lengths), true);
    return fitActivePosteriorImpl(
        full_observation, active,
        /*compare_cartesian_residual=*/!metric_kernel_only_,
        /*select_components=*/true);
}

bool GaussianProcessRegression::reconditionActivePosterior(
    const Observation& full_observation, const ActivePosteriorState& retained)
{
    auto state = prepareActivePosterior(full_observation);
    if (!state) return false;
    EigenMatrix covariance = EigenMatrix::Zero(state->posterior.channels(),
                                               state->posterior.channels());
    if (retained.kernel)
        covariance = retained.kernel->jointEnergyGradientCovariance(
            state->observations.R);
    if (!state->posterior.condition(covariance)) return false;
    state->kernel = retained.kernel;
    state->environment_kernel = retained.environment_kernel;
    state->cartesian_kernel = retained.cartesian_kernel;
    state->additive_kernel = retained.additive_kernel;
    state->metric_kernel = retained.metric_kernel;
    state->includes_pair = retained.includes_pair;
    state->pair_scale = retained.pair_scale;
    state->kernel_name = retained.kernel_name;
    state->fitted_lengths = retained.fitted_lengths;
    state->fitted_theta = retained.fitted_theta;
    prepareActivePosteriorMeanExpansion(*state);
    active_posterior_ = std::move(state);
    advanceActivePosteriorEpoch();
    return true;
}

void GaussianProcessRegression::prepareActivePosteriorMeanExpansion(
    ActivePosteriorState& state)
{
    const VarianceSubsetScope subset(variance_subset_configurations_,
                                     variance_subset_forced_ids_,
                                     state.background_subset_ids);
    state.residual_cross =
        state.kernel
            ? makeKernelCrossCovariance(state.kernel, state.observations.R)
            : KernelOperator::CrossCovarianceFunction{};
    state.residual_mean =
        state.kernel ? makeKernelMean(state.kernel, state.observations.R,
                                      state.posterior.weights())
                     : KernelOperator::MeanFunction{};
    state.residual_hessian = {};
    state.residual_hessian_analytic = false;
    state.residual_hessian_exact = false;
    if (state.kernel) {
        const auto& training = state.observations.R;
        const auto& weights = state.posterior.weights();
        // prepareMeanHessian / prepareMeanHessianVector return an empty
        // function when the kernel has no closed form. The virtual
        // meanHessianVector then distinguishes Pullback-style formulas,
        // which return a product, from the unsupported default.
        const bool prepared_hessian = static_cast<bool>(
            state.kernel->prepareMeanHessian(training, weights));
        const bool prepared_vector =
            !prepared_hessian &&
            static_cast<bool>(
                state.kernel->prepareMeanHessianVector(training, weights));
        const bool implemented = prepared_hessian || prepared_vector;
        // Do not call meanHessianVector here. Curvature at a collinear
        // valence angle is undefined, and conditioning has not asked for a
        // Hessian.
        state.residual_hessian_probe_pending =
            !implemented && training.rows() > 0 && training.cols() > 0 &&
            weights.size() == training.rows() * (training.cols() + 1);
        state.residual_hessian_analytic = implemented;
        state.residual_hessian_exact = prepared_hessian;
        state.residual_hessian =
            makeKernelMeanHessian(state.kernel, training, weights);
        state.residual_hessian_refusal = makeRefusalAwareKernelMeanHessian(
            state.kernel, training, weights, &state.residual_hessian_exact);
    }
    state.mean_weights.resize(0);
    state.background_mean = {};
    state.background_hessian = {};
    state.background_hessian_refusal = {};
    state.background_hessian_exact = false;
    state.residual_hessian_matrix =
        state.kernel
            ? makeKernelMeanHessianMatrix(state.kernel, state.observations.R,
                                          state.posterior.weights())
            : KernelOperator::MeanHessianMatrixFunction{};
    state.background_hessian_matrix = {};
    if (!sexpat_cov_func ||
        (use_hssvd_backend_ &&
         (!hssvd_dual_kernel_ || hssvd_local_active_set_size_ > 0)))
        return;
    const Eigen::Index old_count = full_fit_observations_.R.rows();
    const Eigen::Index added_count = state.observations.R.rows();
    const Eigen::Index count = old_count + added_count;
    const Eigen::Index dof = state.observations.R.cols();
#ifdef GPR_LINALG_KOKKOS
    materializeDeviceAlpha();
#endif
    const Eigen::VectorXd alpha =
        (use_hssvd_backend_ || descriptor_predictor_ready_)
            ? hssvd_dual_predict_weights_
            : unpermuteTrainingVector(a);
    if (alpha.size() != old_count * (dof + 1)) return;
    const Eigen::VectorXd correction = conditionalBackgroundMeanWeights(
        state.observations.R, state.posterior.weights());
    if (correction.size() != alpha.size() || !correction.allFinite()) return;
    // m = k_X (s alpha - s^2 S K_XA w) + k_A s^2 w + k_residual w.
    // These are fitted mean coefficients; no query state is retained.
    const Eigen::VectorXd old_weights =
        y_scale_ * alpha - outputVarianceScaleSquared() * correction;
    const Eigen::VectorXd added_weights =
        outputVarianceScaleSquared() * state.posterior.weights();
    state.mean_positions.resize(count, dof);
    state.mean_positions.topRows(old_count) = full_fit_observations_.R;
    state.mean_positions.bottomRows(added_count) = state.observations.R;
    state.mean_weights.resize(count * (dof + 1));
    for (Eigen::Index channel = 0; channel <= dof; ++channel) {
        state.mean_weights.segment(channel * count, old_count) =
            old_weights.segment(channel * old_count, old_count);
        state.mean_weights.segment(channel * count + old_count, added_count) =
            added_weights.segment(channel * added_count, added_count);
    }
    auto primitive = std::make_shared<SexpatCF>(*sexpat_cov_func);
    primitive->clearDistanceCache();
    auto background = primitive->assembledOperator();
    if (!background)
        background = std::make_shared<Sexpat>(std::move(primitive));
    state.background_mean =
        makeKernelMean(background, state.mean_positions, state.mean_weights);
    // An assembled operator refers to this copy of the primitive, and a
    // composition without a preparation evaluates it at each query.
    auto background_hessian = background->prepareMeanHessian(
        state.mean_positions, state.mean_weights);
    state.background_hessian_exact = static_cast<bool>(background_hessian);
    state.background_hessian_refusal = makeRefusalAwareKernelMeanHessian(
        background, state.mean_positions, state.mean_weights,
        &state.background_hessian_exact);
    if (!background_hessian)
        background_hessian = makeKernelMeanHessian(
            background, state.mean_positions, state.mean_weights);
    state.background_hessian =
        [owner = primitive, hessian = std::move(background_hessian)](
            const Eigen::VectorXd& position) { return hessian(position); };
    state.background_hessian_matrix = makeKernelMeanHessianMatrix(
        background, state.mean_positions, state.mean_weights);
    const double constant =
        const_cov_fun ? const_cov_fun->getConstSigma2() : 0.0;
    state.background_mean_offset = static_cast<double>(
        static_cast<long double>(y_mean_) +
        constant * state.mean_weights.head(count).cast<long double>().sum());
}

void GaussianProcessRegression::resolveResidualHessianProbe(
    const ActivePosteriorState& state)
{
    if (!state.residual_hessian_probe_pending || !state.kernel) return;
    std::call_once(state.residual_hessian_probe_once, [&state] {
        const auto& training = state.observations.R;
        const auto& weights = state.posterior.weights();
        if (training.rows() <= 0 || training.cols() <= 0 ||
            weights.size() != training.rows() * (training.cols() + 1))
            return;
        // The kernel and its components report a chart's capability, so
        // a chart nested in a sum or a conditioning is seen as well as one
        // at the top. A chart that cannot supply curvature refuses the
        // product instead of falling through to a four-point difference.
        switch (state.kernel->meanCurvature()) {
            case KernelOperator::MeanCurvature::Refused:
                state.residual_hessian_analytic = false;
                return;
            case KernelOperator::MeanCurvature::Exact:
                state.residual_hessian_analytic = true;
                return;
            case KernelOperator::MeanCurvature::Unknown:
                break;
        }
        try {
            Eigen::VectorXd probe;
            Eigen::VectorXd axis = Eigen::VectorXd::Zero(training.cols());
            axis(0) = 1.0;
            state.residual_hessian_analytic = state.kernel->meanHessianVector(
                training, weights, training.row(0).transpose(), axis, probe);
        } catch (const geometry::UndefinedInternalCoordinate&) {
            // A formula that is undefined at this row is implemented. The
            // row says nothing about a query, which is judged where it is
            // contracted.
            state.residual_hessian_analytic = true;
        }
    });
}

GaussianProcessRegression::MeanHessianAction
GaussianProcessRegression::prepareMeanHessian(const Coord& R)
{
    return prepareMeanHessianAction(R, false);
}

GaussianProcessRegression::MeanHessianAction
GaussianProcessRegression::prepareAnalyticMeanHessian(const Coord& R)
{
    return prepareMeanHessianAction(R, true);
}

GaussianProcessRegression::MeanHessianAction
GaussianProcessRegression::prepareMeanHessianAction(const Coord& R,
                                                    bool analytic_only)
{
    if (R.rows() != 1 || R.cols() == 0 || !R.allFinite()) return {};
    // The analytic action copies the kernel and the current weights. Those
    // weights have to belong to the live operator; the stencil fallback is
    // not reached when this preparation succeeds.
    reconcilePredictiveFactorWithHyperparameters();
    // The feature mean is exact in the cosine features. It owns the action
    // on the same arms as calculateMeanHessianVectorDispatched, including
    // the analytic-only batch Hessian, which otherwise has no operator once
    // the exact factor has been cleared.
    if (!atomic_environment_model_ && !active_posterior_ &&
        rff_model_.isBuilt() &&
        (rff_replaces_exact_ ||
         (uncertainty_mode_ == UncertaintyMode::LAPLACE_SLICE &&
          rff_features_ > 0))) {
        return [this, R](const Eigen::VectorXd& direction,
                         Eigen::VectorXd& action) {
            return calculateMeanHessianVectorDispatched(R, direction, action);
        };
    }
    if (atomic_environment_model_) {
        if (analytic_only) return {};
        return [this, R](const Eigen::VectorXd& direction,
                         Eigen::VectorXd& action) {
            return calculateMeanHessianVectorDispatched(R, direction, action);
        };
    }
    bool add_physical_prior = false;
    // An operator the kernel prepares itself owns the answer, including a
    // refusal. An empty action at the query is that refusal, as is an
    // action that returns false. The generic directional wrapper refuses
    // for kernels without an analytic contraction, which the dispatched
    // stencil then serves.
    bool exact = false;
    // A step reports a refusal through the bool of the call that invoked
    // it. The bool lives on that call's stack, so another direction, thread,
    // or model cannot observe it.
    using HessianStep = std::function<bool(
        const Eigen::VectorXd&, Eigen::VectorXd&, bool& exact_refusal)>;
    HessianStep step;
    const auto refused = [](const Eigen::VectorXd&, Eigen::VectorXd& action) {
        action.resize(0);
        return false;
    };
    if (active_posterior_ && active_posterior_->mean_weights.size() > 0 &&
        active_posterior_->background_hessian) {
        requireActivePosteriorBackground();
        resolveResidualHessianProbe(*active_posterior_);
        if (active_posterior_->residualCurvatureRefused()) {
            return
                [](const Eigen::VectorXd& direction, Eigen::VectorXd& action) {
                    (void)direction;
                    action.resize(0);
                    return false;
                };
        }
        const auto& state = *active_posterior_;
        const auto& hook = optimizer_state_->mean_hessian;
        const auto* background_prepare = &state.background_hessian;
        const auto* residual_prepare = &state.residual_hessian;
        bool background_exact = state.background_hessian_exact;
        bool residual_stored_exact = state.residual_hessian_exact;
        if (hook.active_posterior_actions) {
            background_prepare = &hook.background;
            residual_prepare = &hook.residual;
            background_exact = hook.background_exact;
            residual_stored_exact = hook.residual_exact;
            const bool residual_exact =
                static_cast<bool>(state.kernel) && residual_stored_exact;
            auto background = *background_prepare
                                  ? (*background_prepare)(R.row(0).transpose())
                                  : MeanHessianAction{};
            auto residual = *residual_prepare
                                ? (*residual_prepare)(R.row(0).transpose())
                                : MeanHessianAction{};
            const bool residual_ready =
                !state.kernel || static_cast<bool>(residual);
            if ((background_exact && !background) ||
                (residual_exact && !residual_ready))
                return refused;
            if (background && residual_ready) {
                step = [background = std::move(background),
                        residual = std::move(residual), dof = R.cols(),
                        background_exact, residual_exact](
                           const Eigen::VectorXd& direction,
                           Eigen::VectorXd& action, bool& exact_refusal) {
                    if (direction.size() != dof || !direction.allFinite())
                        return false;
                    if (!background(direction, action) ||
                        action.size() != dof) {
                        if (background_exact) exact_refusal = true;
                        return false;
                    }
                    if (residual) {
                        Eigen::VectorXd term;
                        if (!residual(direction, term) || term.size() != dof) {
                            if (residual_exact) exact_refusal = true;
                            return false;
                        }
                        action += term;
                    }
                    if (!action.allFinite()) {
                        if (background_exact || residual_exact)
                            exact_refusal = true;
                        return false;
                    }
                    return true;
                };
                add_physical_prior = true;
            }
        } else {
            const bool residual_exact =
                static_cast<bool>(state.kernel) && residual_stored_exact;
            bool query_refused = false;
            auto background = state.background_hessian_refusal
                                  ? state.background_hessian_refusal(
                                        R.row(0).transpose(), query_refused)
                                  : RefusalAwareHessianAction{};
            auto residual = state.residual_hessian_refusal
                                ? state.residual_hessian_refusal(
                                      R.row(0).transpose(), query_refused)
                                : RefusalAwareHessianAction{};
            const bool residual_ready =
                !state.kernel || static_cast<bool>(residual);
            // One exact term and one generic term is not an all-exact mean,
            // but a refusal of an exact child still owns the composed operator.
            if (query_refused || (background_exact && !background) ||
                (residual_exact && !residual_ready))
                return refused;
            if (background && residual_ready) {
                step = [background = std::move(background),
                        residual = std::move(residual), dof = R.cols(),
                        background_exact, residual_exact](
                           const Eigen::VectorXd& direction,
                           Eigen::VectorXd& action, bool& exact_refusal) {
                    if (direction.size() != dof || !direction.allFinite())
                        return false;
                    if (!background(direction, action, exact_refusal) ||
                        action.size() != dof) {
                        if (background_exact) exact_refusal = true;
                        if (!exact_refusal && residual) {
                            Eigen::VectorXd unused;
                            (void)residual(direction, unused, exact_refusal);
                        }
                        return false;
                    }
                    if (residual) {
                        Eigen::VectorXd term;
                        if (!residual(direction, term, exact_refusal) ||
                            term.size() != dof) {
                            if (residual_exact) exact_refusal = true;
                            return false;
                        }
                        action += term;
                    }
                    if (!action.allFinite()) {
                        if (background_exact || residual_exact)
                            exact_refusal = true;
                        return false;
                    }
                    return true;
                };
                add_physical_prior = true;
            }
        }
    }
    if (!step && !optimizer_state_->mean_hessian.map_kernel_overrides_hssvd) {
        auto hessian = std::make_shared<PreparedHssvdHessianVector>();
        if (prepareMeanHessianVectorHssvd(R, *hessian)) {
            // A prepared block owns every direction. A failed apply is a
            // refusal, so the hard wrapper does not stencil a substitute.
            exact = true;
            step = [this, hessian = std::move(hessian)](
                       const Eigen::VectorXd& direction,
                       Eigen::VectorXd& action, bool& exact_refusal) {
                if (!applyMeanHessianVectorHssvd(*hessian, direction, action)) {
                    exact_refusal = true;
                    return false;
                }
                return true;
            };
        }
    }
    if (!step) {
        Eigen::VectorXd weights;
        auto kernel = mapSexpatMeanKernel(R.cols(), weights, analytic_only);
        if (kernel) {
            const auto& positions = full_fit_observations_.R;
            auto prepare = makeRefusalAwareKernelMeanHessian(kernel, positions,
                                                             weights, &exact);
            bool query_refused = false;
            auto action = prepare ? prepare(R.row(0).transpose(), query_refused)
                                  : RefusalAwareHessianAction{};
            if (query_refused || (exact && !action)) return refused;
            if (action) {
                step = [action = std::move(action)](
                           const Eigen::VectorXd& direction,
                           Eigen::VectorXd& result, bool& exact_refusal) {
                    return action(direction, result, exact_refusal);
                };
                add_physical_prior = true;
            }
        }
    }
    if (step && add_physical_prior) {
        const auto prior_pairs =
            potentialPriorMeanActive()
                ? potential_prior_mean_->hessianPairs(R.row(0))
            : ffPriorMeanActive()  ? ff_prior_mean_->hessianPairs(R.row(0))
            : zblPriorMeanActive() ? zbl_prior_mean_->hessianPairs(R.row(0))
                                   : std::vector<priors::PriorHessianPair>{};
        const Eigen::MatrixXd secant_hessian = secantQuadraticPriorActive()
                                                   ? secantQuadraticHessian()
                                                   : Eigen::MatrixXd();
        if (!prior_pairs.empty() || secant_hessian.size() > 0)
            step = [mean = std::move(step), prior_pairs, secant_hessian](
                       const Eigen::VectorXd& direction,
                       Eigen::VectorXd& action, bool& exact_refusal) {
                if (!mean(direction, action, exact_refusal)) return false;
                if (!prior_pairs.empty())
                    action +=
                        priors::applyPriorHessianPairs(prior_pairs, direction);
                if (secant_hessian.size() > 0) {
                    if (secant_hessian.cols() != direction.size()) return false;
                    action += secant_hessian * direction;
                }
                return action.allFinite();
            };
    }
    // An analytic-only action never reaches the stencil of the mean gradient.
    if (analytic_only && !step) return {};
    if (step && (exact || analytic_only))
        return [dof = R.cols(), step = std::move(step)](
                   const Eigen::VectorXd& direction, Eigen::VectorXd& action) {
            bool exact_refusal = false;
            if (direction.size() != dof || !direction.allFinite() ||
                !step(direction, action, exact_refusal)) {
                action.resize(0);
                return false;
            }
            return true;
        };
    return [this, R, step = std::move(step)](const Eigen::VectorXd& direction,
                                             Eigen::VectorXd& action) {
        // The refusal belongs to this call. It is not kept for the next
        // direction, and it is not visible to another thread or model.
        bool exact_refusal = false;
        if (direction.size() != R.cols() || !direction.allFinite()) {
            action.resize(0);
            return false;
        }
        if (step && step(direction, action, exact_refusal)) return true;
        // Refusal of an exact term is final. A generic term that misses
        // still falls through to the stencil.
        if (exact_refusal) {
            action.resize(0);
            return false;
        }
        return calculateMeanHessianVectorDispatched(R, direction, action);
    };
}

std::shared_ptr<const KernelOperator>
GaussianProcessRegression::mapSexpatMeanKernel(Eigen::Index dof,
                                               Eigen::VectorXd& weights,
                                               bool cholesky_under_hssvd)
{
    const bool cholesky_weights =
        use_hssvd_backend_ && cholesky_under_hssvd && !hssvd_basis_valid_;
    if (active_posterior_ || !sexpat_cov_func || !is_decomposed_succesfully ||
        rff_replaces_exact_ ||
        (uncertainty_mode_ == UncertaintyMode::LAPLACE_SLICE &&
         rff_features_ > 0 && rff_model_.isBuilt()) ||
        uncertainty_mode_ != UncertaintyMode::MAP ||
        (use_hssvd_backend_ && !cholesky_weights &&
         (!hssvd_dual_kernel_ || hssvd_local_active_set_size_ != 0)))
        return nullptr;
    const auto& positions = full_fit_observations_.R;
#ifdef GPR_LINALG_KOKKOS
    materializeDeviceAlpha();
#endif
    const bool basis_weights = use_hssvd_backend_ && !cholesky_weights;
    weights = y_scale_ * ((basis_weights || descriptor_predictor_ready_)
                              ? hssvd_dual_predict_weights_
                              : unpermuteTrainingVector(a));
    if (positions.rows() == 0 || positions.cols() != dof ||
        weights.size() != positions.rows() * (dof + 1))
        return nullptr;
    if (optimizer_state_->mean_hessian.map_kernel)
        return optimizer_state_->mean_hessian.map_kernel;
    auto primitive = std::make_shared<SexpatCF>(*sexpat_cov_func);
    primitive->clearDistanceCache();
    auto kernel = primitive->assembledOperator();
    if (!kernel) kernel = std::make_shared<Sexpat>(std::move(primitive));
    return kernel;
}

bool GaussianProcessRegression::calculateMeanHessian(const Coord& R,
                                                     Eigen::MatrixXd& hessian)
{
    reconcilePredictiveFactorWithHyperparameters();
    hessian.resize(0, 0);
    if (R.rows() != 1 || R.cols() == 0 || !R.allFinite()) return false;
    const Eigen::Index dof = R.cols();
    const Eigen::VectorXd position = R.row(0).transpose();
    const auto columns = [dof](const MeanHessianAction& action,
                               Eigen::MatrixXd& result) {
        if (!action) return false;
        result.resize(dof, dof);
        Eigen::VectorXd column;
        for (Eigen::Index j = 0; j < dof; ++j) {
            if (!action(Eigen::VectorXd::Unit(dof, j), column) ||
                column.size() != dof)
                return false;
            result.col(j) = column;
        }
        return true;
    };
    using Status = KernelOperator::MeanHessianStatus;
    // A computed kernel matrix takes the physical prior; a refusal is final.
    // Unavailable leaves the matrix to the action columns below, whose
    // generic miss reaches the stencil.
    const auto finish_kernel_matrix =
        [&](Status status) -> std::optional<bool> {
        if (status == Status::Unavailable) return std::nullopt;
        if (status == Status::Computed && hessian.rows() == dof &&
            hessian.cols() == dof) {
            if (potentialPriorMeanActive())
                priors::addPriorHessianPairs(
                    potential_prior_mean_->hessianPairs(R.row(0)), hessian);
            else if (ffPriorMeanActive())
                priors::addPriorHessianPairs(
                    ff_prior_mean_->hessianPairs(R.row(0)), hessian);
            else if (zblPriorMeanActive())
                priors::addPriorHessianPairs(
                    zbl_prior_mean_->hessianPairs(R.row(0)), hessian);
            if (secantQuadraticPriorActive()) {
                const Eigen::MatrixXd& secant = secantQuadraticHessian();
                if (secant.rows() != dof || secant.cols() != dof) {
                    hessian.resize(0, 0);
                    return false;
                }
                hessian += secant;
            }
            if (hessian.allFinite()) return true;
        }
        hessian.resize(0, 0);
        return false;
    };
    if (!atomic_environment_model_ && active_posterior_ &&
        active_posterior_->mean_weights.size() > 0 &&
        active_posterior_->background_hessian) {
        requireActivePosteriorBackground();
        const auto& state = *active_posterior_;
        if (state.background_hessian_exact &&
            (!state.kernel || state.residual_hessian_exact)) {
            Status status = state.background_hessian_matrix(position, hessian);
            if (status == Status::Computed && state.kernel) {
                Eigen::MatrixXd residual;
                status = state.residual_hessian_matrix(position, residual);
                if (status == Status::Computed) hessian += residual;
            }
            if (const auto done = finish_kernel_matrix(status)) return *done;
        }
    }
    if (!atomic_environment_model_ && !active_posterior_ &&
        !optimizer_state_->mean_hessian.map_kernel_overrides_hssvd) {
        PreparedHssvdHessianVector prepared;
        if (prepareMeanHessianVectorHssvd(R, prepared)) {
            if (applyMeanHessianBlockHssvd(
                    prepared, Eigen::MatrixXd::Identity(dof, dof), hessian) &&
                hessian.rows() == dof && hessian.cols() == dof &&
                hessian.allFinite())
                return true;
            // A prepared block that does not apply has refused. The action
            // columns, and the stencil behind them, are not a substitute.
            hessian.resize(0, 0);
            return false;
        }
    }
    if (Eigen::VectorXd weights;
        !atomic_environment_model_ && !active_posterior_) {
        if (auto kernel = mapSexpatMeanKernel(dof, weights)) {
            const auto dense = makeKernelMeanHessianMatrix(
                kernel, full_fit_observations_.R, weights);
            if (const auto done =
                    finish_kernel_matrix(dense(position, hessian)))
                return *done;
        }
    }
    if (columns(prepareMeanHessian(R), hessian) && hessian.allFinite())
        return true;
    hessian.resize(0, 0);
    return false;
}

bool GaussianProcessRegression::calculateExactDirectionalCurvature(
    const Coord& R, const Eigen::VectorXd& direction, double& curvature)
{
    reconcilePredictiveFactorWithHyperparameters();
    curvature = std::numeric_limits<double>::quiet_NaN();
    if (atomic_environment_model_ || R.rows() != 1 || R.cols() == 0 ||
        direction.size() != R.cols() || !R.allFinite() ||
        !direction.allFinite())
        return false;
    // Laplace, SVGD, and BMA predictive means are factor mixtures. The
    // HS-SVD and MAP kernel contractions below differentiate the MAP mean
    // only, so they are not this mean's curvature.
    if (!active_posterior_ && (uncertainty_mode_ == UncertaintyMode::LAPLACE ||
                               uncertainty_mode_ == UncertaintyMode::SVGD ||
                               uncertainty_mode_ == UncertaintyMode::BMA))
        return false;

    const Eigen::VectorXd position = R.row(0).transpose();
    // The caller already holds the contraction. Rebuilding the dense matrix
    // here would replace an exact action with a second assembly.
    auto finish = [&](const Eigen::VectorXd& hessian_vector) {
        if (hessian_vector.size() != direction.size() ||
            !hessian_vector.allFinite())
            return false;
        const double value = direction.dot(hessian_vector);
        if (!std::isfinite(value)) return false;
        curvature = value;
        return true;
    };
    auto add_prior = [&](Eigen::VectorXd& hessian_vector) {
        if (potentialPriorMeanActive())
            hessian_vector += priors::applyPriorHessianPairs(
                potential_prior_mean_->hessianPairs(R.row(0)), direction);
        else if (ffPriorMeanActive())
            hessian_vector += priors::applyPriorHessianPairs(
                ff_prior_mean_->hessianPairs(R.row(0)), direction);
        else if (zblPriorMeanActive())
            hessian_vector += priors::applyPriorHessianPairs(
                zbl_prior_mean_->hessianPairs(R.row(0)), direction);
        // The secant quadratic is part of the same posterior mean. The
        // Hessian-vector product adds its Hessian on every analytic path.
        if (secantQuadraticPriorActive())
            hessian_vector += secantQuadraticHessian() * direction;
    };

    const auto mean_is_exact = [](const KernelOperator& kernel) {
        return kernel.meanCurvature() == KernelOperator::MeanCurvature::Exact;
    };
    // Ownership is the kernel's meanCurvature, not whether
    // prepareMeanHessian is non-empty. A pullback with a directional
    // Jacobian is Exact, and ConditionedKernel reports its child, so
    // conditioned geodesic heat is Exact too. Inverse-distance Sexpat has
    // no assembled chart or heat operator and reports Exact itself.
    const auto background_is_exact = [&] {
        if (!sexpat_cov_func) return false;
        if (const auto kernel = sexpat_cov_func->assembledOperator())
            return mean_is_exact(*kernel);
        const Sexpat inverse_distance(*sexpat_cov_func);
        return mean_is_exact(inverse_distance);
    };

    // An active posterior owns the mean. A residual or background that is
    // not Exact cannot be replaced by a stencil here.
    if (active_posterior_) {
        if (active_posterior_->mean_weights.size() == 0) return false;
        requireActivePosteriorBackground();
        const auto& state = *active_posterior_;
        if (!state.background_hessian_refusal || !background_is_exact() ||
            (state.kernel && (!state.residual_hessian_refusal ||
                              !mean_is_exact(*state.kernel))))
            return false;
        // One direction, one action. The stored matrix functions walk every
        // Cartesian axis and are the dense assembly this query does not make.
        bool refused = false;
        const auto background =
            state.background_hessian_refusal(position, refused);
        const auto residual =
            state.kernel ? state.residual_hessian_refusal(position, refused)
                         : RefusalAwareHessianAction{};
        if (refused || !background || (state.kernel && !residual)) return false;
        Eigen::VectorXd hessian_vector;
        if (!background(direction, hessian_vector, refused) || refused ||
            hessian_vector.size() != direction.size())
            return false;
        if (residual) {
            Eigen::VectorXd term;
            if (!residual(direction, term, refused) || refused ||
                term.size() != direction.size())
                return false;
            hessian_vector += term;
        }
        add_prior(hessian_vector);
        return finish(hessian_vector);
    }

    // Chart and geodesic means are not the inverse-distance Sexpat Hessian.
    // Exactness is the assembled operator's meanCurvature. A query the
    // operator refuses stays refused; it is not replaced by a stencil.
    if (sexpat_cov_func && (sexpat_cov_func->usesManifoldChart() ||
                            sexpat_cov_func->usesGeodesicHeatKernel())) {
        if (!is_decomposed_succesfully ||
            uncertainty_mode_ != UncertaintyMode::MAP ||
            R_matrix.rows() != a.size() || R_matrix.cols() < R.cols() ||
            a.size() == 0 || a.size() % (R.cols() + 1) != 0)
            return false;
        const Eigen::Index count = a.size() / (R.cols() + 1);
        const Coord training = R_matrix.topRows(count).leftCols(R.cols());
        const Eigen::VectorXd weights = y_scale_ * unpermuteTrainingVector(a);
        const auto kernel = sexpat_cov_func->assembledOperator();
        if (!kernel || !mean_is_exact(*kernel)) return false;
        Eigen::VectorXd hessian_vector;
        bool applied = false;
        try {
            applied = kernel->meanHessianVector(training, weights, position,
                                                direction, hessian_vector);
        } catch (const geometry::UndefinedInternalCoordinate&) {
            return false;
        }
        if (!applied) return false;
        add_prior(hessian_vector);
        return finish(hessian_vector);
    }

    // A dual HS-SVD model and the MAP kernel expansion share one mean. The
    // spectral contraction takes precedence, as in calculateMeanHessian,
    // unless a MAP test kernel overrides it.
    if (!optimizer_state_->mean_hessian.map_kernel_overrides_hssvd) {
        Eigen::VectorXd hessian_vector;
        switch (meanHessianProductHssvd(R, direction, hessian_vector)) {
            case MeanHessianProductStatus::Computed:
                return finish(hessian_vector);
            case MeanHessianProductStatus::Refused:
                return false;
            case MeanHessianProductStatus::Unavailable:
                break;
        }
    }
    if (Eigen::VectorXd weights;
        auto kernel = mapSexpatMeanKernel(R.cols(), weights)) {
        if (!mean_is_exact(*kernel)) return false;
        auto prepare = makeRefusalAwareKernelMeanHessian(
            kernel, full_fit_observations_.R, weights);
        bool refused = false;
        const auto action = prepare(position, refused);
        Eigen::VectorXd hessian_vector;
        if (refused || !action || !action(direction, hessian_vector, refused) ||
            refused || hessian_vector.size() != direction.size())
            return false;
        add_prior(hessian_vector);
        return finish(hessian_vector);
    }
    return false;
}

bool GaussianProcessRegression::hasAnalyticMeanHessianAt(const Coord& R)
{
    reconcilePredictiveFactorWithHyperparameters();
    if (R.rows() != 1 || R.cols() < 1 || !R.allFinite()) return false;
    return static_cast<bool>(
        prepareMeanHessianAction(R, /*analytic_only=*/true));
}

bool GaussianProcessRegression::calculateMeanHessianVectorDispatched(
    const Coord& R, const Eigen::VectorXd& direction,
    Eigen::VectorXd& hessian_vector)
{
    reconcilePredictiveFactorWithHyperparameters();
    // calculatePotentialDispatched returns the random-feature mean on these
    // arms before any uncertainty-mode arm, so the Hessian takes this route
    // first; its Hessian is exact in the features and the descriptor.
    if (!atomic_environment_model_ && !active_posterior_ &&
        rff_model_.isBuilt() &&
        (rff_replaces_exact_ ||
         (uncertainty_mode_ == UncertaintyMode::LAPLACE_SLICE &&
          rff_features_ > 0))) {
        hessian_vector.resize(0);
        if (R.rows() != 1 || R.cols() != direction.size() || !R.allFinite() ||
            !direction.allFinite() || !sexpat_cov_func)
            return false;
        if (direction.norm() == 0.0) {
            hessian_vector = Eigen::VectorXd::Zero(direction.size());
            return true;
        }
        if (!rff_model_.meanHessianVector(R.row(0).transpose(), direction,
                                          hessian_vector))
            return false;
        if (rff_standardized_targets_ && std::isfinite(y_scale_) &&
            y_scale_ > 0.0)
            hessian_vector *= y_scale_;
        if (potentialPriorMeanActive())
            hessian_vector += priors::applyPriorHessianPairs(
                potential_prior_mean_->hessianPairs(R.row(0)), direction);
        else if (ffPriorMeanActive())
            hessian_vector += priors::applyPriorHessianPairs(
                ff_prior_mean_->hessianPairs(R.row(0)), direction);
        else if (zblPriorMeanActive())
            hessian_vector += priors::applyPriorHessianPairs(
                zbl_prior_mean_->hessianPairs(R.row(0)), direction);
        if (secantQuadraticPriorActive())
            hessian_vector += secantQuadraticHessian() * direction;
        return hessian_vector.allFinite();
    }
    // Laplace, SVGD, and BMA predictive means are factor mixtures, including
    // when an HSSVD factor of the MAP mean is also available. A mixture that
    // refuses is not replaced by the stencil below.
    if (!atomic_environment_model_ && !active_posterior_ &&
        (uncertainty_mode_ == UncertaintyMode::LAPLACE ||
         uncertainty_mode_ == UncertaintyMode::SVGD ||
         uncertainty_mode_ == UncertaintyMode::BMA)) {
        const auto mixture = uncertainty_mode_ == UncertaintyMode::LAPLACE
                                 ? calculateLaplaceMixtureMeanHessianVector(
                                       R, direction, hessian_vector)
                             : uncertainty_mode_ == UncertaintyMode::SVGD
                                 ? calculateSvgdMixtureMeanHessianVector(
                                       R, direction, hessian_vector)
                                 : calculateBmaMixtureMeanHessianVector(
                                       R, direction, hessian_vector);
        if (mixture == MixtureMeanHessianStatus::Computed)
            return hessian_vector.allFinite();
        if (mixture == MixtureMeanHessianStatus::Refused) return false;
    }
    if (!atomic_environment_model_ && !active_posterior_ &&
        !optimizer_state_->mean_hessian.map_kernel_overrides_hssvd) {
        switch (meanHessianProductHssvd(R, direction, hessian_vector)) {
            case MeanHessianProductStatus::Computed:
                return true;
            case MeanHessianProductStatus::Refused:
                hessian_vector.resize(0);
                return false;
            case MeanHessianProductStatus::Unavailable:
                break;
        }
    }
    hessian_vector.resize(0);
    if (R.rows() != 1 || R.cols() != direction.size() || !R.allFinite() ||
        !direction.allFinite() ||
        (!atomic_environment_model_ && !sexpat_cov_func))
        return false;
    if (atomic_environment_model_ && !atomicEnvironmentPosteriorBuilt())
        return false;
    // Build the exact MAP kernel action only when the spectral or prepared
    // descriptor contraction did not already consume the call.
    if (!atomic_environment_model_ && !active_posterior_) {
        Eigen::VectorXd weights;
        if (auto kernel = mapSexpatMeanKernel(direction.size(), weights)) {
            bool all_exact = false;
            bool has_exact_or_refusal = false;
            auto prepare = makeRefusalAwareKernelMeanHessian(
                kernel, full_fit_observations_.R, weights, &all_exact,
                &has_exact_or_refusal);
            if (all_exact || has_exact_or_refusal) {
                ++optimizer_state_->mean_hessian.dispatched_map_hessian_actions;
                bool exact_refusal = false;
                const auto action =
                    prepare ? prepare(R.row(0).transpose(), exact_refusal)
                            : RefusalAwareHessianAction{};
                const bool ok =
                    action &&
                    action(direction, hessian_vector, exact_refusal) &&
                    hessian_vector.size() == direction.size() &&
                    hessian_vector.allFinite();
                if (!ok) {
                    if (all_exact || exact_refusal) {
                        hessian_vector.resize(0);
                        return false;
                    }
                    hessian_vector.resize(0);
                } else {
                    if (potentialPriorMeanActive())
                        hessian_vector += priors::applyPriorHessianPairs(
                            potential_prior_mean_->hessianPairs(R.row(0)),
                            direction);
                    else if (ffPriorMeanActive())
                        hessian_vector += priors::applyPriorHessianPairs(
                            ff_prior_mean_->hessianPairs(R.row(0)), direction);
                    else if (zblPriorMeanActive())
                        hessian_vector += priors::applyPriorHessianPairs(
                            zbl_prior_mean_->hessianPairs(R.row(0)), direction);
                    if (secantQuadraticPriorActive())
                        hessian_vector += secantQuadraticHessian() * direction;
                    if (!hessian_vector.allFinite()) {
                        hessian_vector.resize(0);
                        return false;
                    }
                    return true;
                }
            }
        }
    }
    const double norm = direction.norm();
    if (!std::isfinite(norm)) return false;
    if (norm == 0.0) {
        hessian_vector = Eigen::VectorXd::Zero(direction.size());
        return true;
    }
    if (!atomic_environment_model_ && !active_posterior_ &&
        !optimizer_state_->mean_hessian.map_kernel &&
        is_decomposed_succesfully &&
        uncertainty_mode_ == UncertaintyMode::MAP &&
        (sexpat_cov_func->usesManifoldChart() ||
         sexpat_cov_func->usesGeodesicHeatKernel()) &&
        R_matrix.rows() == a.size() && R_matrix.cols() >= R.cols() &&
        a.size() > 0 && a.size() % (R.cols() + 1) == 0) {
        const Eigen::Index count = a.size() / (R.cols() + 1);
        const Coord training = R_matrix.topRows(count).leftCols(R.cols());
        const Eigen::VectorXd weights = y_scale_ * unpermuteTrainingVector(a);
        if (!sexpat_cov_func->meanHessianVector(training, weights,
                                                R.row(0).transpose(), direction,
                                                hessian_vector))
            return false;
        if (potentialPriorMeanActive())
            hessian_vector += priors::applyPriorHessianPairs(
                potential_prior_mean_->hessianPairs(R.row(0)), direction);
        else if (ffPriorMeanActive())
            hessian_vector += priors::applyPriorHessianPairs(
                ff_prior_mean_->hessianPairs(R.row(0)), direction);
        else if (zblPriorMeanActive())
            hessian_vector += priors::applyPriorHessianPairs(
                zbl_prior_mean_->hessianPairs(R.row(0)), direction);
        if (secantQuadraticPriorActive())
            hessian_vector += secantQuadraticHessian() * direction;
        return hessian_vector.allFinite();
    }
    if (!atomic_environment_model_ && active_posterior_ &&
        active_posterior_->mean_weights.size() > 0) {
        requireActivePosteriorBackground();
        resolveResidualHessianProbe(*active_posterior_);
        if (active_posterior_->residualCurvatureRefused()) {
            hessian_vector.resize(0);
            return false;
        }
        const auto& state = *active_posterior_;
        bool exact_refusal = false;
        const auto residual_action =
            state.residual_hessian_refusal
                ? state.residual_hessian_refusal(R.row(0).transpose(),
                                                 exact_refusal)
                : RefusalAwareHessianAction{};
        const auto background_action =
            state.background_hessian_refusal
                ? state.background_hessian_refusal(R.row(0).transpose(),
                                                   exact_refusal)
                : RefusalAwareHessianAction{};
        const bool background_exact = state.background_hessian_exact;
        const bool residual_exact =
            static_cast<bool>(state.kernel) && state.residual_hessian_exact;
        // A missing action from an exact term refuses the whole mean, even
        // when the other term is a generic stencil.
        if (exact_refusal || (background_exact && !background_action) ||
            (residual_exact && !residual_action)) {
            hessian_vector.resize(0);
            return false;
        }
        Eigen::VectorXd residual = Eigen::VectorXd::Zero(direction.size());
        const bool residual_ok =
            !state.kernel ||
            (residual_action &&
             residual_action(direction, residual, exact_refusal) &&
             residual.size() == direction.size());
        const bool background_ok =
            background_action &&
            background_action(direction, hessian_vector, exact_refusal) &&
            hessian_vector.size() == direction.size();
        if (residual_ok && background_ok) {
            hessian_vector += residual;
            if (potentialPriorMeanActive())
                hessian_vector += priors::applyPriorHessianPairs(
                    potential_prior_mean_->hessianPairs(R.row(0)), direction);
            else if (ffPriorMeanActive())
                hessian_vector += priors::applyPriorHessianPairs(
                    ff_prior_mean_->hessianPairs(R.row(0)), direction);
            else if (zblPriorMeanActive())
                hessian_vector += priors::applyPriorHessianPairs(
                    zbl_prior_mean_->hessianPairs(R.row(0)), direction);
            if (secantQuadraticPriorActive())
                hessian_vector += secantQuadraticHessian() * direction;
            if (hessian_vector.allFinite()) return true;
        }
        // An exact term that misses or returns false refuses the composed
        // mean. A generic partner that misses does not: the stencil below
        // still serves a mean with no exact term in the failure.
        if (exact_refusal || (background_exact && !background_ok) ||
            (residual_exact && !residual_ok) ||
            ((background_exact || residual_exact) && residual_ok &&
             background_ok)) {
            hessian_vector.resize(0);
            return false;
        }
    }
    const Eigen::VectorXd unit = direction / norm;
    double inverse_step_scale = 0.0;
    if (atomic_environment_model_) {
        inverse_step_scale =
            atomic_environment_posterior_->inverseCartesianLengthScale(
                R.row(0).transpose());
    } else {
        Eigen::VectorXd features, rate, gradient_norms;
        std::vector<int> types;
        InverseDistanceDescriptor::computeDirectionalFeatures(
            R, atoms_config, unit, features, rate, types, &gradient_norms);
        const auto& lengths = sexpat_cov_func->getLengthScaleRef();
        // A tangent direction can have zero descriptor rate and finite
        // curvature. Full Cartesian gradient norms keep its stencil on the
        // molecular scale.
        for (Eigen::Index i = 0; i < rate.size(); ++i) {
            const Eigen::Index type = lengths.size() == 1 ? 0 : types[i];
            if (type >= lengths.size() || !(lengths.data()[type] > 0.0))
                return false;
            inverse_step_scale = std::max(
                inverse_step_scale, gradient_norms(i) / lengths.data()[type]);
            if (features(i) > 0.0)
                inverse_step_scale = std::max(inverse_step_scale,
                                              gradient_norms(i) / features(i));
            if (active_posterior_ &&
                type < active_posterior_->fitted_lengths.size())
                inverse_step_scale =
                    std::max(inverse_step_scale,
                             gradient_norms(i) /
                                 active_posterior_->fitted_lengths(type));
        }
        if (active_posterior_ && active_posterior_->environment_kernel)
            inverse_step_scale = std::max(
                inverse_step_scale,
                active_posterior_->environment_kernel->directionalInverseLength(
                    R.row(0).transpose(), unit));
        if (active_posterior_ && active_posterior_->cartesian_kernel) {
            const auto& kernel = *active_posterior_->cartesian_kernel;
            inverse_step_scale = std::max(
                inverse_step_scale,
                (kernel.chart().jacobian(R.row(0).transpose()) * unit).norm() /
                    kernel.lengthScale());
        }
        if (active_posterior_ && active_posterior_->metric_kernel) {
            const auto& kernel = *active_posterior_->metric_kernel;
            inverse_step_scale = std::max(
                inverse_step_scale,
                (kernel.chart().jacobian(R.row(0).transpose()) * unit).norm() /
                    (kernel.chartScale() * kernel.lengthScale()));
            if (kernel.residualVariance() > 0.0)
                inverse_step_scale = std::max(
                    inverse_step_scale, 1.0 / kernel.residualLengthScale());
        }
    }
    if (!std::isfinite(inverse_step_scale)) return false;
    // Laplace, SVGD, and BMA already returned above, including a failed
    // mixture whose MAP mean has a pair-kernel product. What remains is a
    // mean with no analytic Hessian: an active-posterior residual, an
    // atomic environment, or a gradient-only arc model.
    const double step = std::pow(std::numeric_limits<double>::epsilon(), 0.2) /
                        (inverse_step_scale > 0.0 ? inverse_step_scale : 1.0);
    Observation stencil;
    stencil.R.resize(4, R.cols());
    constexpr double shifts[] = {-2.0, -1.0, 1.0, 2.0};
    for (Eigen::Index i = 0; i < 4; ++i)
        stencil.R.row(i) = R.row(0) + shifts[i] * step * unit.transpose();
    calculatePotentialDispatched(stencil);
    if (stencil.G.rows() != 4 || stencil.G.cols() != R.cols() ||
        !stencil.G.allFinite())
        return false;
    hessian_vector =
        (norm / (12.0 * step)) * (8.0 * (stencil.G.row(2) - stencil.G.row(1)) -
                                  (stencil.G.row(3) - stencil.G.row(0)))
                                     .transpose();
    return hessian_vector.allFinite();
}

void GaussianProcessRegression::activePosteriorCovarianceBlocks(
    const EigenMatrix& positions, EigenMatrix& prior, EigenMatrix& cross)
{
    requireActivePosteriorBackground();
    const auto& state = *active_posterior_;
    // Every block belongs to the background used by the conditioning factor;
    // choosing another subset at a query does not define that posterior.
    const VarianceSubsetScope subset(variance_subset_configurations_,
                                     variance_subset_forced_ids_,
                                     state.background_subset_ids);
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

    calculateBackgroundObservationPosteriorCovariance(positions, prior, false);
    calculateBackgroundObservationPosteriorCrossCovariance(
        positions, state.observations.R, cross);
    if (state.kernel) {
        prior += state.kernel->jointEnergyGradientCovariance(positions);
        cross += state.residual_cross(positions);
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
    const auto& state = *active_posterior_;
    // Coincident background channels retain the statistical-noise identities
    // used by the spectral covariance. Other queries contract the immutable
    // mean expansion without rebuilding cross tensors or solving a factor.
    bool coincident = false;
    if (state.background_mean && canUseHssvdVariance()) {
        for (Eigen::Index i = 0; i < observation.R.rows() && !coincident; ++i)
            for (Eigen::Index j = 0; j < state.mean_positions.rows(); ++j)
                if ((observation.R.row(i).array() ==
                     state.mean_positions.row(j).array())
                        .all()) {
                    coincident = true;
                    break;
                }
    }
    if (state.background_mean && !coincident) {
        Eigen::VectorXd mean = state.background_mean(observation.R);
        mean.head(observation.R.rows()).array() += state.background_mean_offset;
        if (state.kernel) mean += state.residual_mean(observation.R);
        if (!mean.allFinite())
            throw std::invalid_argument("nonfinite fitted conditional mean");
        assignObservationChannels(mean, observation);
        addPriorMeanToObservation(observation);
        return;
    }
    const VarianceSubsetScope subset(variance_subset_configurations_,
                                     variance_subset_forced_ids_,
                                     state.background_subset_ids);
    calculateBackgroundPotentialDispatched(observation);
    const Eigen::VectorXd& weights = state.posterior.weights();
    EigenMatrix cross;
    calculateBackgroundObservationPosteriorCrossCovariance(
        observation.R, state.observations.R, cross, &weights);
    Eigen::VectorXd mean = observationChannels(observation) + cross.col(0);
    if (state.kernel) mean += state.residual_mean(observation.R);
    if (!mean.allFinite())
        throw std::invalid_argument("nonfinite conditional posterior mean");
    assignObservationChannels(mean, observation);
}

void GaussianProcessRegression::calculateActivePosteriorCovariance(
    const EigenMatrix& positions, EigenMatrix& covariance)
{
    EigenMatrix prior, cross;
    activePosteriorCovarianceBlocks(positions, prior, cross);
    covariance = active_posterior_->posterior.predictCovariance(prior, cross);
}

std::optional<JointObservationVarianceReduction>
GaussianProcessRegression::calculateObservationForceVarianceReduction(
    const EigenMatrix& positions, const Eigen::Index candidate_query,
    const std::vector<Eigen::Index>& target_queries,
    const double noise_variance, const bool allow_hssvd_local)
{
    const Eigen::Index count = positions.rows();
    const Eigen::Index dimensions = positions.cols();
    const Eigen::Index channels = dimensions + 1;
    if (count <= 0 || dimensions <= 0 || candidate_query < 0 ||
        candidate_query >= count || target_queries.empty() ||
        !positions.allFinite() || !std::isfinite(noise_variance) ||
        noise_variance < 0.0)
        return std::nullopt;
    std::vector<bool> seen(static_cast<std::size_t>(count), false);
    for (const Eigen::Index target: target_queries) {
        if (target < 0 || target >= count || seen[target]) return std::nullopt;
        seen[target] = true;
    }
    if (!active_posterior_ || !active_posterior_->kernel ||
        detail::matrixExactlyEqual(positions,
                                   active_posterior_->observations.R)) {
        EigenMatrix covariance;
        calculateObservationPosteriorCovariance(positions, covariance,
                                                allow_hssvd_local);
        return jointObservationForceVarianceReduction(
            covariance, count, dimensions, candidate_query, target_queries,
            noise_variance);
    }

    requireActivePosteriorBackground();
    const auto& state = *active_posterior_;
    const VarianceSubsetScope subset(variance_subset_configurations_,
                                     variance_subset_forced_ids_,
                                     state.background_subset_ids);
    if (dimensions != state.observations.R.cols())
        throw std::invalid_argument("invalid active posterior query geometry");
    EigenMatrix background, whitened;
    calculateBackgroundObservationPosteriorCovariance(positions, background,
                                                      false);
    {
        EigenMatrix cross;
        calculateBackgroundObservationPosteriorCrossCovariance(
            positions, state.observations.R, cross);
        cross += state.residual_cross(positions);
        whitened = state.posterior.whitenPredictionCrossCovariance(cross);
    }
    if (!background.allFinite()) return std::nullopt;

    const Coord candidate_position = positions.middleRows(candidate_query, 1);
    EigenMatrix candidate =
        state.kernel->jointEnergyGradientCovariance(candidate_position);
    EigenMatrix candidate_whitened(whitened.rows(), channels);
    for (Eigen::Index channel = 0; channel < channels; ++channel)
        candidate_whitened.col(channel) =
            whitened.col(channel * count + candidate_query);
    candidate.noalias() -= candidate_whitened.transpose() * candidate_whitened;
    for (Eigen::Index row = 0; row < channels; ++row)
        for (Eigen::Index column = 0; column < channels; ++column)
            candidate(row, column) +=
                background(row * count + candidate_query,
                           column * count + candidate_query);

    // The same candidate precision weights serve every reference geometry.
    // Residual self blocks contribute only their force diagonal to the trace.
    const auto candidate_cross =
        makeKernelCrossCovariance(state.kernel, candidate_position);
    EigenMatrix target_candidate(target_queries.size() * dimensions, channels);
    linalg::ExactSum target_pivot;
    linalg::ExactSum target_signal;
    Eigen::Index first = 0;
    for (const Eigen::Index target: target_queries) {
        const Coord target_position = positions.middleRows(target, 1);
        const EigenMatrix residual_self =
            state.kernel->jointEnergyGradientCovariance(target_position);
        target_candidate.middleRows(first, dimensions) =
            candidate_cross(target_position).bottomRows(dimensions);
        for (Eigen::Index channel = 1; channel < channels; ++channel) {
            const Eigen::Index source = channel * count + target;
            target_pivot.add(background(source, source));
            target_pivot.add(residual_self(channel, channel));
            target_signal.add(background(source, source));
            target_signal.add(residual_self(channel, channel));
            for (Eigen::Index row = 0; row < whitened.rows(); ++row)
                target_pivot.addProduct(-whitened(row, source),
                                        whitened(row, source));
            target_candidate.row(first + channel - 1).noalias() -=
                whitened.col(source).transpose() * candidate_whitened;
            for (Eigen::Index column = 0; column < channels; ++column)
                target_candidate(first + channel - 1, column) +=
                    background(source, column * count + candidate_query);
        }
        first += dimensions;
    }
    double target_variance = target_pivot.value();
    // The reduction subtracts squares of the active posterior's solve, so
    // the allowance is that factor's, asked for only if the value is
    // negative.
    if (!linalg::acceptStablePosteriorVariance(
            target_variance, target_signal.value(),
            target_variance < 0.0 ? state.posterior.schurRelativeError() : 0.0))
        return std::nullopt;
    return jointObservationVarianceReduction(std::move(candidate),
                                             target_candidate, target_variance,
                                             noise_variance);
}

double GaussianProcessRegression::calculateActivePosteriorFunctionalVariance(
    const EigenMatrix& positions, const Eigen::VectorXd& weights)
{
    requireActivePosteriorBackground();
    const auto& state = *active_posterior_;
    const VarianceSubsetScope subset(variance_subset_configurations_,
                                     variance_subset_forced_ids_,
                                     state.background_subset_ids);
    if (positions.cols() != state.observations.R.cols())
        throw std::invalid_argument("invalid active posterior query geometry");
    if (detail::matrixExactlyEqual(positions, state.observations.R)) {
        EigenMatrix covariance;
        calculateActivePosteriorCovariance(positions, covariance);
        return static_cast<double>(weights.cast<long double>().dot(
            covariance.cast<long double>() * weights.cast<long double>()));
    }
    EigenMatrix prior(1, 1), cross;
    prior(0, 0) =
        calculateBackgroundObservationFunctionalVariance(positions, weights);
    calculateBackgroundObservationPosteriorCrossCovariance(
        state.observations.R, positions, cross, &weights);
    if (state.kernel) {
        const EigenMatrix residual_prior =
            state.kernel->jointEnergyGradientCovariance(positions);
        prior(0, 0) += static_cast<double>(weights.cast<long double>().dot(
            residual_prior.cast<long double>() * weights.cast<long double>()));
        cross.col(0) +=
            (state.residual_cross(positions).transpose().cast<long double>() *
             weights.cast<long double>())
                .cast<double>();
    }
    return state.posterior.predictCovariance(prior, cross.transpose())(0, 0);
}

bool GaussianProcessRegression::tryActivePosteriorEnergyVariance(
    const EigenMatrix& positions, Eigen::VectorXd& energy_variance)
{
    energy_variance.resize(0);
    requireActivePosteriorBackground();
    const auto& state = *active_posterior_;
    const Eigen::Index n = positions.rows();
    const Eigen::Index dimensions = positions.cols();
    if (n <= 0 || dimensions <= 0 || !positions.allFinite() ||
        dimensions != state.observations.R.cols() ||
        state.observations.R.rows() <= 0)
        return false;
    // On the conditioning rows the joint path uses the stable noise identity.
    // Anywhere else only the energy columns are consumed.
    if (positions.rows() == state.observations.R.rows() &&
        (positions.array() == state.observations.R.array()).all())
        return false;
    if (canUseHssvdVariance() || !hasTrainingCholeskyFactor(R_matrix.rows()) ||
        variance_subset_configurations_ > 0 ||
        !variance_subset_forced_ids_.empty())
        return false;
#ifdef GPR_LINALG_SCALAPACK
    if (scalapack_state_->training_cholesky_is_distributed) return false;
#endif
    const Eigen::Index channels = dimensions + 1;
    const Eigen::Index active_rows = state.observations.R.rows();
    if (state.posterior.channels() != active_rows * channels) return false;

    EigenMatrix energy_rows(n, dimensions + 1);
    energy_rows.leftCols(dimensions) = positions;
    energy_rows.col(dimensions).setZero();
    const Eigen::VectorXd energy_index = Eigen::VectorXd::Zero(n);

    EigenMatrix energy_gram;
    evaluateCovarianceMatrix(energy_rows, energy_rows, energy_index,
                             energy_index, energy_gram,
                             /*serial_per_rank=*/true);
    if (energy_gram.rows() != n || energy_gram.cols() != n ||
        !energy_gram.allFinite())
        return false;
    const Eigen::VectorXd prior_diag = energy_gram.diagonal();

    EigenMatrix training_energy;
    evaluateCovarianceMatrix(R_matrix, energy_rows, R_indices, energy_index,
                             training_energy, /*serial_per_rank=*/true);
    training_energy = permuteTrainingRows(training_energy);
    if (training_energy.rows() != R_matrix.rows() ||
        training_energy.cols() != n || !training_energy.allFinite() ||
        !hasTrainingCholeskyFactor(training_energy.rows()))
        return false;
    const bool deflated_active =
        rigid_deflation_.isActiveForFullOrder(training_energy.rows());
    const EigenMatrix energy_proj =
        deflated_active ? rigid_deflation_.projectRows(training_energy)
                        : training_energy;
    Eigen::VectorXd variance =
        trainingSolver().posteriorVarianceDiagonal(energy_proj, prior_diag);
    if (variance.size() != n || !variance.allFinite()) return false;
    variance *= outputVarianceScaleSquared();

    aux::AuxiliaryFunctionality layout;
    EigenMatrix active_rows_rep;
    Eigen::VectorXd active_index;
    layout.assembleMatrixOfRepetitiveCoordinates(state.observations.R,
                                                 active_rows_rep, active_index);
    EigenMatrix cross;
    evaluateCovarianceMatrix(energy_rows, active_rows_rep, energy_index,
                             active_index, cross, /*serial_per_rank=*/true);
    EigenMatrix training_active;
    evaluateCovarianceMatrix(R_matrix, active_rows_rep, R_indices, active_index,
                             training_active, /*serial_per_rank=*/true);
    training_active = permuteTrainingRows(training_active);
    if (cross.rows() != n || cross.cols() != active_rows * channels ||
        training_active.rows() != training_energy.rows() ||
        training_active.cols() != cross.cols() || !cross.allFinite() ||
        !training_active.allFinite())
        return false;
#ifdef GPR_LINALG_KOKKOS
    materializeDeviceFactor();
#endif
    if (deflated_active) {
        const EigenMatrix active_proj =
            rigid_deflation_.projectRows(training_active);
        subtractCholeskyCross(backend(), L, energy_proj, active_proj, cross);
    } else {
        subtractCholeskyCross(backend(), L, training_energy, training_active,
                              cross);
    }
    cross *= outputVarianceScaleSquared();

    if (state.kernel) {
        variance += state.kernel->energyDiagonal(positions);
        for (Eigen::Index channel = -1; channel < dimensions; ++channel) {
            const Eigen::Index column0 = (channel + 1) * active_rows;
            cross.block(0, column0, n, active_rows) +=
                state.kernel->covarianceBlock(positions, state.observations.R,
                                              -1, channel);
        }
    }
    if (!variance.allFinite() || !cross.allFinite()) return false;
    variance = state.posterior.predictVariance(variance, cross);
    if (variance_convention_ == VarianceConvention::Predictive) {
        variance +=
            likelihoodDiagonal(energy_rows) * outputVarianceScaleSquared();
    }
    variance *= reportedVarianceCalibrationFactor();
    if (variance.size() != n || !variance.allFinite()) return false;
    ++active_energy_variance_solves_for_testing_;
    energy_variance = std::move(variance);
    return true;
}

void GaussianProcessRegression::calculateActivePosteriorVariance(
    Observation& observation)
{
    ScopedVarianceTimer variance_timer;
    requireActivePosteriorBackground();
    const auto& state = *active_posterior_;
    const VarianceSubsetScope subset(variance_subset_configurations_,
                                     variance_subset_forced_ids_,
                                     state.background_subset_ids);
    Eigen::VectorXd variance;
    if (detail::matrixExactlyEqual(observation.R, state.observations.R)) {
        EigenMatrix covariance;
        calculateActivePosteriorCovariance(observation.R, covariance);
        variance = covariance.diagonal();
    } else {
        if (observation.R.cols() != state.observations.R.cols() ||
            !observation.R.allFinite())
            throw std::invalid_argument(
                "invalid active posterior query geometry");
        if (observation.R.rows() == 0) {
            observation.E.resize(1, 0);
            observation.G.resize(0, observation.R.cols());
            return;
        }
        EigenMatrix diagonal, cross;
        calculateBackgroundObservationMarginalAndCrossCovariance(
            observation.R, state.observations.R, diagonal, cross);
        variance = diagonal.col(0);
        if (state.kernel) {
            variance +=
                state.kernel->jointEnergyGradientDiagonal(observation.R);
            cross += state.residual_cross(observation.R);
        }
        variance = state.posterior.predictVariance(variance, cross);
    }
    if (variance_convention_ == VarianceConvention::Predictive) {
        EigenMatrix rows;
        Eigen::VectorXd indices;
        aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
            observation.R, rows, indices);
        variance += likelihoodDiagonal(rows) * outputVarianceScaleSquared();
    }
    // Reported uncertainty retains the background's calibration convention;
    // the joint covariance operator carries the latent statistical covariance.
    variance *= reportedVarianceCalibrationFactor();
    assignObservationChannels(variance, observation);
}

}  // namespace gpr
