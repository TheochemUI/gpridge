// SPDX-License-Identifier: MIT
#include <Eigen/Eigenvalues>
#include <iostream>

#include "gpr/quantum/AffineGaussianArcModel.h"
#include "gpr/quantum/GPArcTailOptimizer.h"
using namespace gpr::quantum;
using M = Eigen::MatrixXd;
using V = Eigen::VectorXd;
int main()
try {
    const std::size_t n = 5;
    const double duration = 4., radius = .005;
    const ArcTailAction action(M::Identity(1, 1), 150., .05,
                               std::vector<double>(n - 1, .25));
    auto harmonic = [](const std::vector<V>& q) {
        std::vector<PotentialEvaluation> values;
        for (const auto& x: q)
            values.push_back({.5 * x.squaredNorm(), x});
        return values;
    };
    std::vector<V> zeros(n, V::Zero(1));
    const auto quadratic = action.evaluate(
        zeros, harmonic(zeros), duration, std::vector<M>(n, M::Identity(1, 1)));
    M h = M::Zero(n, n);
    for (std::size_t j = 0; j < n; ++j) {
        const auto next = (j + 1) % n;
        const auto& link = quadratic.fluctuationSegments[j];
        h(j, j) += link.A(0, 0);
        h(next, next) += link.rightEndpoint()(0, 0);
        h(j, next) -= link.L(0, 0);
        h(next, j) -= link.L(0, 0);
    }
    const M restricted = h.bottomRightCorner(n - 1, n - 1);
    const Eigen::SelfAdjointEigenSolver<M> spectrum(restricted);
    if (spectrum.info() != Eigen::Success || spectrum.eigenvalues()[0] <= 0)
        throw std::runtime_error(
            "Independent harmonic section is not positive");
    V mode = V::Zero(n);
    mode.tail(n - 1) = spectrum.eigenvectors().col(0);
    std::vector<V> initial;
    for (std::size_t j = 0; j < n; ++j)
        initial.push_back(V::Constant(1, mode[j]));
    PathConstraints constraints;
    constraints.normals.assign(n, M::Zero(1, 1));
    constraints.normals[0](0, 0) = 1.;
    constraints.target = V::Zero(1);
    AffineGaussianArcOptions fit;
    fit.initialLength = fit.minimumLength = fit.maximumLength = 1.;
    fit.maximumFitEvaluations = 1;
    AffineGaussianArcModel model(MassMetric(V::Ones(1), V::Zero(1)),
                                 M::Identity(1, 1), fit);
    std::size_t nativeValues = 0, nativeHessians = 0;
    ArcTailPotential native;
    native.evaluate = [&](const auto& q) {
        nativeValues += q.size();
        return harmonic(q);
    };
    native.searchHessians = [&](const auto& q) {
        nativeHessians += q.size();
        return std::vector<M>(q.size(), M::Identity(1, 1));
    };
    GPArcTailOptions control;
    control.fixedTimeQuadrature = true;
    control.native = fixedTimeArcOptions();
    control.native.indexOneSearch = true;
    control.native.requireFullStationarity = false;
    control.maximumTrainingSites = n;
    control.maximumOuterIterations = 1;
    control.maximumAttempts = 1;
    control.maximumProposalDisplacement = radius;
    const auto result = optimizeGPArcTail(action, initial, duration,
                                          constraints, native, model, control);
    if (result.native.acceptedSteps != 1 || nativeValues != 2 * n ||
        nativeHessians != 0 || result.native.converged)
        throw std::runtime_error(
            "Saddle agreement requires a frozen predictor across the native "
            "observation update");
    if (model.fittedObservations() != 5 || model.spanDimension() != 1 ||
        model.tangentFactorDimension() != 10 ||
        model.normalFactorDimension() != 5)
        throw std::runtime_error(
            "Native observations erase the last fitted model's provenance "
            "dimensions");
    bool invalid = false;
    try {
        (void)model.evaluate(initial);
    } catch (const std::invalid_argument&) {
        invalid = true;
    }
    if (!invalid)
        throw std::runtime_error(
            "A predictor invalidated by new native observations must require "
            "refitting");
    std::cout << "real_affine_model_native_values=" << nativeValues
              << " accepted_steps=" << result.native.acceptedSteps
              << " predictor_invalidated=1 last_fit_sites="
              << model.fittedObservations()
              << " last_fit_rank=" << model.spanDimension() << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
