// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/GPArcTailOptimizer.h"
#include "gpr/quantum/PositiveArcAction.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
struct InitialNativeModel {
    std::vector<bool> checkpointInFit;
    void addObservations(const std::vector<V>&,
                         const std::vector<PotentialEvaluation>&)
    {
    }
    void refitLocal(const std::vector<V>& q,
                    const std::vector<PotentialEvaluation>& values,
                    std::size_t budget)
    {
        if (q.size() != values.size() || budget < q.size())
            throw std::runtime_error(
                "Mandatory checkpoint observations exceed the fit budget");
        bool checkpoint = false;
        for (std::size_t j = 0; j < q.size(); ++j) {
            checkpoint = checkpoint || std::abs(q[j][0] - .8) < 1e-14;
            if (std::abs(values[j].energy - .5 * q[j].squaredNorm()) > 1e-14 ||
                (values[j].gradient - q[j]).norm() > 1e-14)
                throw std::runtime_error(
                    "A resumed fit contains a surrogate observation");
        }
        if (checkpointInFit.empty() && !checkpoint)
            throw std::runtime_error(
                "An initial native checkpoint is omitted from the bounded fit");
        checkpointInFit.push_back(checkpoint);
    }
    void refit(const std::vector<V>& q,
               const std::vector<PotentialEvaluation>& values)
    {
        refitLocal(q, values, q.size());
    }
    std::vector<PotentialEvaluation> evaluate(const std::vector<V>& q) const
    {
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
            if (std::abs(p[0] - .8) < 1e-14)
                throw std::runtime_error(
                    "A checkpoint measurement is repeated as a new force call");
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
    options.maximumOuterIterations = 2;
    options.maximumTrainingSites = n;
    options.maximumProposalDisplacement = .05;
    options.initialNativePoints = {V::Constant(1, .8)};
    options.initialNativeValues = {{.32, V::Constant(1, .8)}};
    InitialNativeModel model;
    const auto result =
        optimizeGPArcTail(action, seed, 4., phase, native, model, options);
    if (result.initialNativeObservations != 1 || result.nativeBatches != 3 ||
        result.nativeEvaluations != 3 * n || nativeValues != 3 * n ||
        result.native.acceptedSteps != 2 ||
        model.checkpointInFit != std::vector<bool>({true, false}))
        throw std::runtime_error(
            "Initial conditioning, native-call accounting or accepted-band "
            "release differs");
    auto invalid = options;
    invalid.initialNativeValues.clear();
    const auto calls = nativeValues;
    bool refused = false;
    try {
        InitialNativeModel other;
        optimizeGPArcTail(action, seed, 4., phase, native, other, invalid);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    if (!refused || nativeValues != calls)
        throw std::runtime_error(
            "Invalid initial native data reaches the force oracle");
    std::cout
        << "initial_native_observations=1 new_native_values=" << nativeValues
        << " mandatory_first_fit=true released_after_native_acceptance=true "
           "surrogate_values_in_fit=0\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
