// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/FixedTimeArc.h"
#include "gpr/quantum/PositiveArcAction.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
int main()
try {
    constexpr std::size_t n = 5;
    const PositiveArcAction action(M::Identity(2, 2), 150., .05,
                                   std::vector<double>(n - 1, .25), true);
    std::vector<V> seed(n, V::Zero(2));
    seed[0] << .1, .02;
    seed[1] << .2, .03;
    seed[2] << .3, .04;
    seed[3] = seed[1];
    seed[4] = seed[0];
    PathConstraints phase;
    phase.normals.assign(n, M::Zero(2, 1));
    phase.target = V::Zero(1);
    phase.normals[0](0, 0) = 1 / std::sqrt(2.);
    phase.normals[4](0, 0) = -1 / std::sqrt(2.);
    auto trial = seed;
    trial[0][0] += .02;
    trial[4][1] -= .03;
    const auto before = trial;
    double radius = 0;
    for (std::size_t j = 0; j < n; ++j)
        radius = std::max(radius, (before[j] - seed[j]).norm());
    const double correction = projectReflectionEvenBand(trial);
    for (std::size_t j = 0; j < n; ++j) {
        const V expected = (.5 * before[j] + .5 * before[n - 1 - j]).eval();
        if ((trial[j] - expected).norm() > 1e-14 ||
            (trial[j] - trial[n - 1 - j]).norm() != 0 ||
            (trial[j] - seed[j]).norm() > radius + 1e-14)
            throw std::runtime_error(
                "Reflection projection is not orthogonal or leaves the native "
                "trust bound");
    }
    std::size_t checked = 0;
    ArcTailPotential native;
    native.evaluate = [&](const auto& q) {
        for (std::size_t j = 0; j < n; ++j)
            if ((q[j] - q[n - 1 - j]).norm() != 0)
                throw std::runtime_error(
                    "An antisymmetric model iterate reaches the native oracle");
        ++checked;
        std::vector<PotentialEvaluation> out;
        for (const auto& p: q)
            out.push_back({.5 * p.squaredNorm(), p});
        return out;
    };
    native.searchHessians = [](const auto& q) {
        std::vector<M> out;
        for (std::size_t j = 0; j < q.size(); ++j)
            out.push_back((1 + .001 * j) * M::Identity(2, 2));
        return out;
    };
    auto options = fixedTimeArcOptions();
    options.reflectionEvenPath = true;
    options.maximumStep = 1.;
    options.maximumIterations = 16;
    const auto result =
        optimizeFixedTimeArc(action, seed, 4., phase, native, options);
    if (!result.fullStationarityQualified || checked < 2)
        throw std::runtime_error(
            "Reflection-constrained search does not retain complete native "
            "gradient stationarity");
    std::cout << "projected_native_batches=" << checked
              << " projection_correction=" << correction
              << " full_native_force=" << result.fullForce
              << " native_stationarity=" << result.fullStationarityQualified
              << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
