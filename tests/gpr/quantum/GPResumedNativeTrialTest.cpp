// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/GPArcTailOptimizer.h"
#include "gpr/quantum/PositiveArcAction.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
struct ResumeModel {
    bool retainedRejectedTrial = false;
    std::size_t fits = 0, predictions = 0;
    void addObservations(const std::vector<V>&,
                         const std::vector<PotentialEvaluation>&)
    {
    }
    void refitLocal(const std::vector<V>& q,
                    const std::vector<PotentialEvaluation>& values,
                    std::size_t budget)
    {
        ++fits;
        if (q.size() != values.size() || budget < q.size())
            throw std::runtime_error(
                "A resumed native fit exceeds its mandatory budget");
        for (std::size_t j = 0; j < q.size(); ++j) {
            retainedRejectedTrial =
                retainedRejectedTrial || std::abs(q[j][0] - 1.) < 1e-14;
            if (std::abs(values[j].energy - .5 * q[j].squaredNorm()) > 1e-14 ||
                (values[j].gradient - q[j]).norm() > 1e-14)
                throw std::runtime_error(
                    "A resumed native fit contains predicted data");
        }
        if (!retainedRejectedTrial)
            throw std::runtime_error(
                "A rejected pending native band is omitted from the initial "
                "refit");
    }
    void refit(const std::vector<V>& q,
               const std::vector<PotentialEvaluation>& values)
    {
        refitLocal(q, values, q.size());
    }
    std::vector<PotentialEvaluation> evaluate(const std::vector<V>& q)
    {
        predictions += q.size();
        std::vector<PotentialEvaluation> out;
        for (const auto& p: q)
            out.push_back({.5 * p.squaredNorm(), p});
        return out;
    }
};
int main()
try {
    constexpr std::size_t n = 5;
    const PositiveArcAction action(M::Identity(1, 1), 150., .05,
                                   std::vector<double>(n - 1, .25), true);
    std::vector<V> seed;
    for (std::size_t j = 0; j < n; ++j)
        seed.push_back(V::Constant(1, .2 + .1 * j));
    PathConstraints phase;
    phase.normals.assign(n, M::Zero(1, 1));
    phase.normals[0](0, 0) = 1.;
    phase.target = seed[0];
    std::size_t nativeValues = 0;
    ArcTailPotential native;
    native.evaluate = [&](const auto& q) {
        std::vector<PotentialEvaluation> out;
        for (const auto& p: q) {
            ++nativeValues;
            out.push_back({.5 * p.squaredNorm(), p});
        }
        return out;
    };
    native.searchHessians = [](const auto& q) {
        return std::vector<M>(q.size(), M::Identity(1, 1));
    };
    GPArcTailOptions options;
    options.fixedTimeQuadrature = true;
    options.native = fixedTimeArcOptions();
    options.native.requireFullStationarity = false;
    options.maximumOuterIterations = 0;
    options.initialNativeTrialPoints.assign(n, V::Constant(1, .2));
    ResumeModel acceptedModel;
    const auto accepted = optimizeGPArcTail(action, seed, 4., phase, native,
                                            acceptedModel, options);
    if (accepted.resumedNativeTrials != 1 ||
        accepted.acceptedResumedNativeTrials != 1 ||
        accepted.native.acceptedSteps != 1 ||
        accepted.nativeEvaluations != 2 * n || nativeValues != 2 * n ||
        accepted.refits != 0 || acceptedModel.fits != 0 ||
        acceptedModel.predictions != 0)
        throw std::runtime_error(
            "A pending native band is rebuilt or accepted without its complete "
            "native measurement");
    for (const auto& point: accepted.native.path)
        if (std::abs(point[0] - .2) > 1e-14)
            throw std::runtime_error(
                "The accepted pending native geometry changes");
    options.initialNativeTrialPoints.assign(n, V::Constant(1, 1.));
    options.initialNativeTrialPoints[0] = seed[0];
    options.maximumOuterIterations = 1;
    options.innerIterations = 0;
    options.maximumAttempts = 1;
    options.maximumTrainingSites = n;
    ResumeModel rejectedModel;
    nativeValues = 0;
    const auto rejected = optimizeGPArcTail(action, seed, 4., phase, native,
                                            rejectedModel, options);
    // The initial band and the pending trial are each measured once (2n native
    // values). The outer iteration refits on the rejected trial, but with no
    // inner iteration its surrogate proposal cannot move, so no further band
    // reaches the native oracle.
    if (rejected.resumedNativeTrials != 1 ||
        rejected.acceptedResumedNativeTrials != 0 ||
        rejected.native.acceptedSteps != 0 || rejectedModel.fits != 1 ||
        !rejectedModel.retainedRejectedTrial || nativeValues != 2 * n)
        throw std::runtime_error(
            "Native rejection, mandatory conditioning or resumed call "
            "accounting differs");
    for (std::size_t j = 0; j < n; ++j)
        if ((rejected.native.path[j] - seed[j]).norm() > 1e-14)
            throw std::runtime_error(
                "A rejected pending band replaces the native incumbent");
    auto invalid = options;
    invalid.initialNativeTrialPoints.pop_back();
    const auto before = nativeValues;
    bool refused = false;
    try {
        ResumeModel model;
        optimizeGPArcTail(action, seed, 4., phase, native, model, invalid);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    if (!refused || nativeValues != before)
        throw std::runtime_error(
            "A partial resumed band reaches the native oracle");
    std::cout
        << "pending_native_acceptance=true rejected_trial_conditioned=true "
           "proposal_rebuilds_before_resume=0 partial_band_refused=true\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
