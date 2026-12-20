// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <algorithm>
#include <cmath>
#include <optional>

#include "ArcTailOptimizer.h"
#include "FixedTimeArc.h"
#include "GPBandNodeAcquisition.h"
#include "ReflectionEvenBand.h"

namespace gpr::quantum {
struct GPArcTailOptions {
    ArcTailSearchOptions native;
    bool fixedTimeQuadrature{false};
    std::size_t maximumTrainingSites{}, maximumConditionedArchiveSites{};
    std::size_t maximumOuterIterations{64}, innerIterations{64},
        maximumAttempts{8};
    double maximumProposalDisplacement{.05};
    double surrogateHessianStep{1e-4};
    std::size_t maximumLearningBatches{}, learningBatchSize{1};
    bool reflectionEvenProposals{false};
    std::vector<Eigen::VectorXd> initialNativePoints;
    std::vector<PotentialEvaluation> initialNativeValues;
    std::vector<Eigen::VectorXd> initialNativeTrialPoints;
};
struct GPArcTailResult {
    ArcTailSearchResult native;
    std::size_t outerIterations{}, refits{}, surrogateEvaluations{};
    std::size_t nativeEvaluations{}, nativeBatches{}, rejectedProposals{},
        physicalHessianActions{};
    std::size_t surrogateHessianEvaluations{}, surrogateHessianActions{};
    std::size_t surrogateFiniteDifferenceHessians{};
    std::size_t fittedObservations{}, conditionedArchiveObservations{};
    std::size_t learningBatches{}, learningNativeValues{};
    std::size_t reflectedProposals{};
    double maximumReflectionCorrection{};
    std::size_t initialNativeObservations{};
    std::size_t resumedNativeTrials{}, acceptedResumedNativeTrials{};
};

namespace detail {
// Search curvature belongs to the fitted posterior. Prepared mean-Hessian
// actions include its mass metric; models without this operation use their
// own gradient predictions at displaced coordinates.
template <class Model, class Evaluate>
std::vector<Eigen::MatrixXd> gpArcTailSearchHessians(
    Model& model, const std::vector<Eigen::VectorXd>& points,
    const Evaluate& evaluate, double step, GPArcTailResult& counts)
{
    using V = Eigen::VectorXd;
    using M = Eigen::MatrixXd;
    if (!(step > 0) || !std::isfinite(step))
        throw std::invalid_argument("Positive finite GP Hessian step required");
    std::vector<M> result(points.size());
    std::vector<std::size_t> fallback;
    std::vector<V> probes;
    for (std::size_t j = 0; j < points.size(); ++j) {
        const auto& point = points[j];
        const auto d = point.size();
        if (d == 0 || !point.allFinite())
            throw std::invalid_argument(
                "Finite nonempty GP Hessian coordinates required");
        bool prepared = false;
        if constexpr (requires { model.prepareHessian(point); }) {
            auto apply = model.prepareHessian(point);
            if (!apply)
                throw std::runtime_error("GP posterior Hessian is unavailable");
            M hessian(d, d);
            for (Eigen::Index column = 0; column < d; ++column) {
                V direction = V::Zero(d), response;
                direction[column] = 1.;
                ++counts.surrogateHessianActions;
                if (!apply(direction, response) || response.size() != d ||
                    !response.allFinite())
                    throw std::runtime_error(
                        "GP posterior Hessian action failed");
                hessian.col(column) = response;
            }
            if ((hessian - hessian.transpose()).norm() >
                1e-5 * std::max(1., hessian.norm()))
                throw std::runtime_error(
                    "GP posterior Hessian violates derivative symmetry");
            result[j] = .5 * (hessian + hessian.transpose());
            prepared = true;
        }
        if (!prepared) {
            fallback.push_back(j);
            for (Eigen::Index column = 0; column < d; ++column) {
                V plus = point, minus = point;
                plus[column] += step;
                minus[column] -= step;
                if (!std::isfinite(plus[column]) ||
                    !std::isfinite(minus[column]) ||
                    plus[column] == point[column] ||
                    minus[column] == point[column])
                    throw std::domain_error(
                        "GP Hessian displacement is not a finite nonzero "
                        "step");
                probes.push_back(std::move(plus));
                probes.push_back(std::move(minus));
            }
        }
    }
    if (!probes.empty()) {
        const auto values = evaluate(probes);
        if (values.size() != probes.size())
            throw std::runtime_error(
                "GP Hessian prediction batch shape differs");
        std::size_t offset = 0;
        for (const auto j: fallback) {
            const auto d = points[j].size();
            M hessian(d, d);
            for (Eigen::Index column = 0; column < d; ++column, offset += 2) {
                const auto& plus = values[offset];
                const auto& minus = values[offset + 1];
                if (plus.gradient.size() != d || minus.gradient.size() != d ||
                    !plus.gradient.allFinite() || !minus.gradient.allFinite() ||
                    !std::isfinite(plus.energy) || !std::isfinite(minus.energy))
                    throw std::runtime_error(
                        "GP Hessian prediction is nonfinite or has a different "
                        "dimension");
                const double spacing =
                    probes[offset][column] - probes[offset + 1][column];
                if (!std::isfinite(spacing) || spacing == 0.)
                    throw std::domain_error(
                        "GP Hessian displacement is not a finite nonzero "
                        "step");
                hessian.col(column) =
                    (plus.gradient - minus.gradient) / spacing;
            }
            if (!hessian.allFinite() || (hessian - hessian.transpose()).norm() >
                                            1e-5 * std::max(1., hessian.norm()))
                throw std::runtime_error(
                    "GP gradient-difference Hessian violates derivative "
                    "symmetry");
            result[j] = .5 * (hessian + hessian.transpose());
        }
        counts.surrogateFiniteDifferenceHessians += fallback.size();
    }
    counts.surrogateHessianEvaluations += points.size();
    return result;
}
}  // namespace detail

// Both native and model paths use the same fixed thermal period and exact
// harmonic dwell. Model stationarity supplies proposals, never a rate or a
// native convergence certificate. Every returned force remains training data.
template <class Model, class Action>
GPArcTailResult optimizeGPArcTail(
    const Action& action, const std::vector<Eigen::VectorXd>& initial,
    double duration, const PathConstraints& constraints,
    const ArcTailPotential& potential, Model& model,
    const GPArcTailOptions& options = {},
    const std::function<void(const GPArcTailResult&)>& retain = {})
{
    if (!potential.evaluate || !potential.searchHessians ||
        !(options.maximumProposalDisplacement > 0) ||
        !std::isfinite(options.maximumProposalDisplacement) ||
        options.maximumAttempts == 0 || !(options.surrogateHessianStep > 0) ||
        !std::isfinite(options.surrogateHessianStep) || initial.size() < 2 ||
        !(duration > 0) || !std::isfinite(duration))
        throw std::invalid_argument(
            "Native callbacks, a band of at least two nodes, and positive "
            "finite GP arc search scales are required");
    if (options.maximumLearningBatches &&
        (!options.fixedTimeQuadrature ||
         options.native.referenceForceGradient ||
         options.learningBatchSize == 0))
        throw std::invalid_argument(
            "Band learning requires primitive fixed-time action and a positive "
            "batch size");
    if (options.reflectionEvenProposals) {
        if (!options.fixedTimeQuadrature ||
            options.native.referenceForceGradient)
            throw std::invalid_argument(
                "Outgoing reflection requires primitive fixed-time proposals");
        if constexpr (requires { action.arcWeights(); })
            validateReflectionEvenBand(initial, action.arcWeights(),
                                       constraints,
                                       options.native.constraintTolerance);
        else
            throw std::invalid_argument(
                "Reflection search requires explicit imaginary-time links");
    }
    GPArcTailResult result;
    if (options.initialNativePoints.size() !=
            options.initialNativeValues.size() ||
        (!options.initialNativePoints.empty() && initial.empty()))
        throw std::invalid_argument(
            "Matching initial native observations and a nonempty band "
            "required");
    for (std::size_t i = 0; i < options.initialNativePoints.size(); ++i)
        if (options.initialNativePoints[i].size() != initial.front().size() ||
            options.initialNativeValues[i].gradient.size() !=
                initial.front().size() ||
            !options.initialNativePoints[i].allFinite() ||
            !options.initialNativeValues[i].gradient.allFinite() ||
            !std::isfinite(options.initialNativeValues[i].energy))
            throw std::invalid_argument(
                "Initial native observations must match the finite band "
                "metric");
    if (!options.initialNativeTrialPoints.empty()) {
        if (!options.fixedTimeQuadrature ||
            options.initialNativeTrialPoints.size() != initial.size())
            throw std::invalid_argument(
                "A resumed native trial requires a complete fixed-time band");
        for (const auto& point: options.initialNativeTrialPoints)
            if (point.size() != initial.front().size() || !point.allFinite())
                throw std::invalid_argument(
                    "A resumed native trial must match the finite band metric");
        if (options.reflectionEvenProposals) {
            if constexpr (requires { action.arcWeights(); })
                validateReflectionEvenBand(options.initialNativeTrialPoints,
                                           action.arcWeights(), constraints,
                                           options.native.constraintTolerance);
        }
    }
    auto initialRequiredPoints = options.initialNativePoints;
    auto initialRequiredValues = options.initialNativeValues;
    std::vector<Eigen::VectorXd> observedPoints = initialRequiredPoints;
    std::vector<PotentialEvaluation> observedValues = initialRequiredValues;
    bool initialMandatory = !observedPoints.empty();
    if (initialMandatory) model.addObservations(observedPoints, observedValues);
    result.initialNativeObservations = observedPoints.size();
    auto observe = [&](const std::vector<Eigen::VectorXd>& q) {
        auto values = potential.evaluate(q);
        if (values.size() != q.size())
            throw std::runtime_error("Native GP arc batch shape differs");
        for (std::size_t j = 0; j < q.size(); ++j)
            if (values[j].gradient.size() != q[j].size() ||
                !values[j].gradient.allFinite() ||
                !std::isfinite(values[j].energy))
                throw std::runtime_error("Native GP arc return is nonfinite");
        model.addObservations(q, values);
        observedPoints.insert(observedPoints.end(), q.begin(), q.end());
        observedValues.insert(observedValues.end(), values.begin(),
                              values.end());
        result.nativeEvaluations += q.size();
        ++result.nativeBatches;
        return values;
    };
    ArcTailPotential owned{observe, potential.searchHessians,
                           potential.physicalHessianActions};
    auto measuredOptions = options.native;
    measuredOptions.maximumIterations = 0;
    auto measure = [&](const auto& q, double t) {
        auto state = options.fixedTimeQuadrature
                         ? optimizeFixedTimeArc(action, q, t, constraints,
                                                owned, measuredOptions)
                         : optimizeArcTail(action, q, t, constraints, owned,
                                           measuredOptions);
        result.physicalHessianActions += state.physicalHessianActionEvaluations;
        return state;
    };
    auto merit = [&](const ArcTailSearchResult& state,
                     double referenceDuration) {
        const double force = options.native.requireFullStationarity
                                 ? state.fullForce
                                 : state.conditionalForce;
        if (!(referenceDuration > 0) || !std::isfinite(referenceDuration) ||
            !std::isfinite(force) || !std::isfinite(state.arcDuration) ||
            !std::isfinite(state.energyResidual) ||
            !std::isfinite(state.constraintResidual))
            return std::nan("");
        return std::hypot(
            std::hypot(
                force * state.arcDuration /
                    (referenceDuration * options.native.forceTolerance),
                options.fixedTimeQuadrature
                    ? 0.
                    : state.energyResidual / options.native.energyTolerance),
            state.constraintResidual / options.native.constraintTolerance);
    };
    result.native = measure(initial, duration);
    auto publish = [&]() {
        result.native.evaluations = result.nativeEvaluations;
        result.native.batchEvaluations = result.nativeBatches;
        result.native.physicalHessianActionEvaluations =
            result.physicalHessianActions;
        if (retain) retain(result);
    };
    publish();
    if (!result.native.converged && !options.initialNativeTrialPoints.empty()) {
        auto trial = measure(options.initialNativeTrialPoints, duration);
        ++result.resumedNativeTrials;
        const double trialMerit = merit(trial, duration);
        const double currentMerit = merit(result.native, duration);
        const double trialForce = options.native.requireFullStationarity
                                      ? trial.fullForce
                                      : trial.conditionalForce;
        if (std::isfinite(trialMerit) &&
            ((trial.converged && std::isfinite(trialForce)) ||
             !std::isfinite(currentMerit) || trialMerit < currentMerit)) {
            trial.acceptedSteps = result.native.acceptedSteps + 1;
            result.native = std::move(trial);
            initialMandatory = false;
            ++result.acceptedResumedNativeTrials;
        } else {
            initialRequiredPoints.insert(initialRequiredPoints.end(),
                                         trial.path.begin(), trial.path.end());
            initialRequiredValues.insert(initialRequiredValues.end(),
                                         trial.native.begin(),
                                         trial.native.end());
            initialMandatory = true;
            ++result.rejectedProposals;
        }
        publish();
    }
    for (std::size_t outer = 0;
         outer < options.maximumOuterIterations && !result.native.converged;
         ++outer) {
        result.outerIterations = outer + 1;
        double radius = options.maximumProposalDisplacement;
        bool accepted = false;
        using LearningSample = std::pair<Eigen::VectorXd, PotentialEvaluation>;
        std::vector<std::optional<LearningSample>> latestLearning(
            initial.size());
        std::size_t learningBatches = 0;
        for (std::size_t attempt = 0; attempt < options.maximumAttempts;) {
            auto fittingPoints = result.native.path;
            auto fittingValues = result.native.native;
            if (options.maximumLearningBatches || initialMandatory ||
                std::any_of(
                    latestLearning.begin(), latestLearning.end(),
                    [](const auto& sample) { return sample.has_value(); })) {
                fittingPoints.clear();
                fittingValues.clear();
                auto append = [&](const auto& point, const auto& value) {
                    if (std::none_of(fittingPoints.begin(), fittingPoints.end(),
                                     [&](const auto& q) {
                                         return sameGPBandPoint(q, point);
                                     })) {
                        fittingPoints.push_back(point);
                        fittingValues.push_back(value);
                    }
                };
                for (std::size_t j = 0; j < result.native.path.size(); ++j)
                    append(result.native.path[j], result.native.native[j]);
                if (initialMandatory)
                    for (std::size_t j = 0; j < initialRequiredPoints.size();
                         ++j)
                        append(initialRequiredPoints[j],
                               initialRequiredValues[j]);
                for (const auto& sample: latestLearning)
                    if (sample) append(sample->first, sample->second);
            }
            if (options.maximumTrainingSites) {
                if constexpr (requires {
                                  model.refitLocal(result.native.path,
                                                   result.native.native,
                                                   std::size_t{});
                              })
                    model.refitLocal(fittingPoints, fittingValues,
                                     std::max(options.maximumTrainingSites,
                                              fittingPoints.size()));
                else
                    throw std::invalid_argument(
                        "The GP model does not support bounded local fitting");
            } else
                model.refit(observedPoints, observedValues);
            ++result.refits;
            if constexpr (requires { model.fittedObservations(); })
                result.fittedObservations = model.fittedObservations();
            if (options.maximumConditionedArchiveSites) {
                if constexpr (requires {
                                  model.conditionArchivedAround(
                                      result.native.path, std::size_t{});
                              })
                    result.conditionedArchiveObservations =
                        model.conditionArchivedAround(
                            result.native.path,
                            options.maximumConditionedArchiveSites);
                else
                    throw std::invalid_argument(
                        "The GP model does not support archived native "
                        "conditioning");
            }
            ArcTailPotential surrogate;
            surrogate.evaluate = [&](const auto& q) {
                result.surrogateEvaluations += q.size();
                return model.evaluate(q);
            };
            surrogate.searchHessians = [&](const auto& q) {
                return detail::gpArcTailSearchHessians(
                    model, q, surrogate.evaluate, options.surrogateHessianStep,
                    result);
            };
            auto inner = options.native;
            inner.reflectionEvenPath = options.reflectionEvenProposals;
            inner.maximumIterations = options.innerIterations;
            const auto proposal =
                options.fixedTimeQuadrature
                    ? optimizeFixedTimeArc(
                          action, result.native.path, result.native.arcDuration,
                          constraints, surrogate, inner, {}, radius)
                    : optimizeArcTail(action, result.native.path,
                                      result.native.arcDuration, constraints,
                                      surrogate, inner);
            if (proposal.path.size() != result.native.path.size())
                throw std::invalid_argument(
                    "GP proposal band length does not match the native band");
            double displacement = 0;
            bool nonfiniteProposal = !std::isfinite(proposal.arcDuration) ||
                                     !std::isfinite(result.native.arcDuration);
            for (std::size_t j = 0; j < proposal.path.size(); ++j) {
                const double length =
                    (proposal.path[j] - result.native.path[j]).norm();
                if (!std::isfinite(length))
                    nonfiniteProposal = true;
                else
                    displacement = std::max(displacement, length);
            }
            if (nonfiniteProposal) {
                ++result.rejectedProposals;
                ++attempt;
                radius *= .5;
                continue;
            }
            const double dt = proposal.arcDuration - result.native.arcDuration;
            if (displacement <= 1e-14 && std::abs(dt) <= 1e-14) break;
            double fraction =
                displacement > radius ? radius / displacement : 1.;
            if (dt != 0 && std::isfinite(dt)) {
                const double slack =
                    std::min(result.native.arcDuration,
                             action.period() - result.native.arcDuration);
                if (slack > 0) {
                    const double durationFraction =
                        options.native.maximumDurationFraction * slack /
                        std::abs(dt);
                    if (std::isfinite(durationFraction))
                        fraction =
                            std::min(fraction, std::max(0., durationFraction));
                } else
                    fraction = 0.;
            }
            if (!(fraction > 0) || fraction > 1. || !std::isfinite(fraction)) {
                ++result.rejectedProposals;
                ++attempt;
                radius *= .5;
                continue;
            }
            auto candidate = result.native.path;
            for (std::size_t j = 0; j < candidate.size(); ++j)
                candidate[j] += fraction * (proposal.path[j] - candidate[j]);
            const double candidateDuration =
                result.native.arcDuration + fraction * dt;
            if (!(candidateDuration > 0) || !std::isfinite(candidateDuration)) {
                ++result.rejectedProposals;
                ++attempt;
                radius *= .5;
                continue;
            }
            if (options.reflectionEvenProposals) {
                result.maximumReflectionCorrection =
                    std::max(result.maximumReflectionCorrection,
                             projectReflectionEvenBand(candidate));
                ++result.reflectedProposals;
            }
            if (learningBatches < options.maximumLearningBatches) {
                if constexpr (requires {
                                  action.arcWeights();
                                  model.posteriorPointVariance(candidate)
                                      .front()
                                      .massGradientTrace;
                              }) {
                    const auto uncertainty =
                        model.posteriorPointVariance(candidate);
                    if (uncertainty.size() != candidate.size())
                        throw std::runtime_error(
                            "Band variance batch dimensions differ");
                    std::vector<double> trace;
                    for (const auto& item: uncertainty)
                        trace.push_back(item.massGradientTrace);
                    Eigen::VectorXd weights =
                        Eigen::VectorXd::Zero(candidate.size());
                    const auto& links = action.arcWeights();
                    if (links.size() + 1 != candidate.size())
                        throw std::runtime_error(
                            "Band acquisition action dimensions differ");
                    for (std::size_t j = 0; j < links.size(); ++j) {
                        const double w = .5 * candidateDuration * links[j];
                        weights[j] += w;
                        weights[j + 1] += w;
                    }
                    const auto selected = selectGPBandNodes(
                        candidate, trace, weights, observedPoints,
                        options.learningBatchSize);
                    if (!selected.empty()) {
                        std::vector<Eigen::VectorXd> queries;
                        for (const auto& item: selected) {
                            if (item.node >= candidate.size() ||
                                item.node >= latestLearning.size())
                                throw std::runtime_error(
                                    "Band acquisition node is outside the "
                                    "path");
                            queries.push_back(candidate[item.node]);
                        }
                        const auto values = observe(queries);
                        for (std::size_t j = 0; j < selected.size(); ++j)
                            latestLearning[selected[j].node] =
                                LearningSample{queries[j], values[j]};
                        ++learningBatches;
                        ++result.learningBatches;
                        result.learningNativeValues += queries.size();
                        publish();
                        continue;
                    }
                } else
                    throw std::invalid_argument(
                        "Band learning requires mass-gradient posterior "
                        "variance");
            }
            const bool useAgreement =
                options.native.indexOneSearch && options.fixedTimeQuadrature;
            double predictedChange = 0;
            if (useAgreement) {
                auto predictedAction = [&](const auto& q, double duration) {
                    const auto values = surrogate.evaluate(q);
                    const auto correction = prepareArcTailForceGradient(
                        action, q, duration, values, surrogate, options.native,
                        surrogate.evaluate);
                    return evaluateArcTailForceGradient(action, q, values,
                                                        duration, correction)
                        .action;
                };
                const auto predictedCurrent = predictedAction(
                    result.native.path, result.native.arcDuration);
                const auto predictedNext =
                    predictedAction(candidate, candidateDuration);
                predictedChange = predictedNext - predictedCurrent;
            }
            // Native observations invalidate a fitted model. The prediction
            // belongs to the fit that proposed this displacement.
            auto next = measure(candidate, candidateDuration);
            const bool agreement =
                useAgreement &&
                arcActionChangeAgrees(
                    next.evaluation.action - result.native.evaluation.action,
                    predictedChange, result.native.evaluation.action);
            const double nextMerit = merit(next, result.native.arcDuration);
            const double haveMerit =
                merit(result.native, result.native.arcDuration);
            const bool improved =
                std::isfinite(nextMerit) &&
                (!std::isfinite(haveMerit) || nextMerit < haveMerit);
            const bool agreed = std::isfinite(nextMerit) && agreement &&
                                std::isfinite(predictedChange);
            if (improved || agreed) {
                next.acceptedSteps = result.native.acceptedSteps + 1;
                result.native = std::move(next);
                initialMandatory = false;
                accepted = true;
                publish();
                break;
            }
            // Rejected native bands are mandatory observations in local refits.
            if (next.path.size() != latestLearning.size() ||
                next.native.size() != next.path.size())
                throw std::runtime_error(
                    "Rejected GP band does not match the path");
            for (std::size_t j = 0; j < next.path.size(); ++j)
                latestLearning[j] =
                    LearningSample{next.path[j], next.native[j]};
            ++result.rejectedProposals;
            ++attempt;
            radius *= .5;
        }
        if (!accepted) {
            result.native.failure =
                "No native residual decrease from GP fixed-period proposals";
            publish();
            return result;
        }
    }
    if (result.native.converged)
        result.native.failure.clear();
    else
        result.native.failure =
            "Maximum GP fixed-period arc iterations reached";
    publish();
    return result;
}
}  // namespace gpr::quantum
