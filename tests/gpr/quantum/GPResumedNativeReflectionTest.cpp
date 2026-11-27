// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/GPArcTailOptimizer.h"
#include "gpr/quantum/PositiveArcAction.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
struct ReflectionResumeModel {
    void addObservations(const std::vector<V>&,
                         const std::vector<PotentialEvaluation>&)
    {
    }
    void refitLocal(const std::vector<V>&,
                    const std::vector<PotentialEvaluation>&, std::size_t)
    {
    }
    void refit(const std::vector<V>&, const std::vector<PotentialEvaluation>&)
    {
    }
    std::vector<PotentialEvaluation> evaluate(const std::vector<V>& q)
    {
        std::vector<PotentialEvaluation> out;
        for (const auto& x: q)
            out.push_back({.5 * x.squaredNorm(), x});
        return out;
    }
};
int main()
try {
    const PositiveArcAction action(M::Identity(1, 1), 150., .05, {.5, .5},
                                   true);
    const std::vector<V> initial{V::Constant(1, .2), V::Constant(1, .3),
                                 V::Constant(1, .2)};
    PathConstraints phase;
    phase.normals.assign(3, M::Zero(1, 1));
    phase.target = V::Zero(1);
    phase.normals[0](0, 0) = 1 / std::sqrt(2.);
    phase.normals[2](0, 0) = -1 / std::sqrt(2.);
    std::size_t nativeCalls = 0;
    ArcTailPotential native;
    native.evaluate = [&](const auto& q) {
        ++nativeCalls;
        ReflectionResumeModel model;
        return model.evaluate(q);
    };
    native.searchHessians = [](const auto& q) {
        return std::vector<M>(q.size(), M::Identity(1, 1));
    };
    GPArcTailOptions options;
    options.native = fixedTimeArcOptions();
    options.fixedTimeQuadrature = true;
    options.reflectionEvenProposals = true;
    options.initialNativeTrialPoints = initial;
    options.initialNativeTrialPoints.back()[0] += .01;
    bool refused = false;
    try {
        ReflectionResumeModel model;
        optimizeGPArcTail(action, initial, 4., phase, native, model, options);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    if (!refused || nativeCalls != 0)
        throw std::runtime_error(
            "A nonreflected resumed band reaches the native oracle");
    std::cout << "nonreflected_pending_band_refused_before_native_calls=true\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
