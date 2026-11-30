// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/AffineGaussianArcModel.h"
#include "gpr/quantum/GPArcTailOptimizer.h"
#include "gpr/quantum/PositiveArcAction.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
int main()
try {
    std::vector<V> points{V::Constant(1, 0.), V::Constant(1, 1.),
                          V::Constant(1, 2.), V::Constant(1, 1.)};
    V weights(4);
    weights << 1., 2., 3., 4.;
    const auto scores =
        selectGPBandNodes(points, {100., 1., 2., 1.}, weights, {points[0]}, 2);
    if (scores.size() != 2 || scores[0].node != 1 ||
        scores[0].forceVariance != 20. || scores[1].node != 2 ||
        scores[1].forceVariance != 18.)
        throw std::runtime_error(
            "Band weights, reflected grouping or measured-node exclusion "
            "differ");
    bool refused = false;
    try {
        (void)selectGPBandNodes(points, {1., -1., 1., 1.}, weights, {}, 2);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    if (!refused)
        throw std::runtime_error(
            "A negative force covariance trace is accepted");
    const std::size_t n = 5;
    const PositiveArcAction action(M::Identity(1, 1), 150., .05,
                                   std::vector<double>(n - 1, .25), true);
    std::vector<V> seed;
    for (std::size_t j = 0; j < n; ++j)
        seed.push_back(V::Constant(1, .2 + .1 * std::sin(.7 * j)));
    PathConstraints phase;
    phase.normals.assign(n, M::Zero(1, 1));
    phase.normals[0](0, 0) = 1.;
    phase.target = seed[0];
    AffineGaussianArcOptions fit;
    fit.initialLength = fit.minimumLength = fit.maximumLength = 1.;
    fit.maximumFitEvaluations = 1;
    AffineGaussianArcModel model(MassMetric(V::Ones(1), V::Zero(1)),
                                 M::Identity(1, 1), fit);
    std::size_t calls = 0;
    std::vector<std::size_t> batches;
    ArcTailPotential native;
    native.evaluate = [&](const auto& q) {
        calls += q.size();
        batches.push_back(q.size());
        std::vector<PotentialEvaluation> values;
        for (const auto& x: q)
            values.push_back({.5 * x.squaredNorm(), x});
        return values;
    };
    native.searchHessians = [](const auto& q) {
        return std::vector<M>(q.size(), M::Identity(1, 1));
    };
    GPArcTailOptions options;
    options.fixedTimeQuadrature = true;
    options.native = fixedTimeArcOptions();
    options.native.indexOneSearch = true;
    options.native.requireFullStationarity = false;
    options.maximumOuterIterations = 1;
    options.maximumAttempts = 1;
    options.maximumTrainingSites = 12;
    options.maximumProposalDisplacement = .005;
    options.maximumLearningBatches = 3;
    options.learningBatchSize = 2;
    const auto result =
        optimizeGPArcTail(action, seed, 4., phase, native, model, options);
    if (result.learningBatches == 0 || result.learningBatches > 3 ||
        result.learningNativeValues > 2 * result.learningBatches ||
        result.nativeEvaluations != calls ||
        result.nativeBatches != batches.size() ||
        calls != 2 * n + result.learningNativeValues || batches.front() != n ||
        batches.back() != n || batches.size() != 2 + result.learningBatches)
        throw std::runtime_error(
            "Native learning budget or complete-band verification is lost");
    for (std::size_t j = 1; j + 1 < batches.size(); ++j)
        if (batches[j] == 0 || batches[j] > 2)
            throw std::runtime_error(
                "An acquisition exceeds its native batch budget");
    if (result.native.fullStationarityQualified || result.native.converged)
        throw std::runtime_error(
            "Model uncertainty substitutes for native stationarity");
    for (std::size_t j = 0; j < n; ++j)
        if ((result.native.native[j].gradient - result.native.path[j]).norm() >
                1e-14 ||
            std::abs(result.native.native[j].energy -
                     .5 * result.native.path[j].squaredNorm()) > 1e-14)
            throw std::runtime_error(
                "Published native state contains a model force or energy");
    std::cout << "weighted_group_score=" << scores[0].forceVariance
              << " native_values=" << calls
              << " learning_values=" << result.learningNativeValues
              << " learning_batches=" << result.learningBatches
              << " full_native_batches=2 model_stationarity_accepted=0\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
