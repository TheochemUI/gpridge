// SPDX-License-Identifier: MIT
#include <Eigen/Eigenvalues>
#include <iostream>

#include "gpr/quantum/GPArcTailOptimizer.h"
using namespace gpr::quantum;
using M = Eigen::MatrixXd;
using V = Eigen::VectorXd;
struct HarmonicModel {
    void addObservations(const std::vector<V>&,
                         const std::vector<PotentialEvaluation>&)
    {
    }
    void refit(const std::vector<V>&, const std::vector<PotentialEvaluation>&)
    {
    }
    std::vector<PotentialEvaluation> evaluate(const std::vector<V>& q)
    {
        std::vector<PotentialEvaluation> values;
        for (const auto& x: q)
            values.push_back({.5 * x.squaredNorm(), x});
        return values;
    }
    std::function<bool(const V&, V&)> prepareHessian(const V&)
    {
        return [](const V& direction, V& result) {
            result = direction;
            return true;
        };
    }
};
int main()
try {
    const std::size_t n = 5;
    const double duration = 4., radius = .005;
    const ArcTailAction action(M::Identity(1, 1), 150., .05,
                               std::vector<double>(n - 1, .25));
    HarmonicModel model;
    std::vector<V> zeros(n, V::Zero(1));
    const auto quadratic =
        action.evaluate(zeros, model.evaluate(zeros), duration,
                        std::vector<M>(n, M::Identity(1, 1)));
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
    V initialMode = V::Zero(n);
    initialMode.tail(n - 1) = spectrum.eigenvectors().col(0);
    std::vector<V> initial;
    for (std::size_t j = 0; j < n; ++j)
        initial.push_back(V::Constant(1, initialMode[j]));
    const double originalAction =
        action.evaluate(initial, model.evaluate(initial), duration).action;
    PathConstraints constraints;
    constraints.normals.assign(n, M::Zero(1, 1));
    constraints.normals[0](0, 0) = 1.;
    constraints.target = V::Zero(1);
    std::size_t forceValues = 0, nativeHessians = 0;
    ArcTailPotential native;
    native.evaluate = [&](const auto& q) {
        forceValues += q.size();
        return model.evaluate(q);
    };
    native.searchHessians = [&](const auto& q) {
        nativeHessians += q.size();
        return std::vector<M>(q.size(), M::Identity(1, 1));
    };
    GPArcTailOptions options;
    options.fixedTimeQuadrature = true;
    options.native = fixedTimeArcOptions();
    options.native.indexOneSearch = true;
    options.native.requireFullStationarity = false;
    options.maximumOuterIterations = 1;
    options.maximumAttempts = 1;
    options.maximumProposalDisplacement = radius;
    const auto result = optimizeGPArcTail(action, initial, duration,
                                          constraints, native, model, options);
    double maximum = 0;
    for (std::size_t j = 0; j < n; ++j)
        maximum =
            std::max(maximum, (result.native.path[j] - initial[j]).norm());
    if (result.native.acceptedSteps != 1 ||
        result.native.evaluation.action <= originalAction ||
        maximum > radius * (1 + 1e-10) || forceValues != 2 * n ||
        nativeHessians != 0 || result.native.converged)
        throw std::runtime_error(
            "Native saddle acceptance rejects an exact uphill model or "
            "confuses search curvature with physical evidence");
    if ((result.native.path[1] - initial[1]).dot(initial[1]) <= 0)
        throw std::runtime_error(
            "The index-targeted mode descends instead of climbing");
    std::cout << "native_values=" << forceValues
              << " native_hessians=" << nativeHessians
              << " accepted_native_steps=" << result.native.acceptedSteps
              << " original_action=" << originalAction
              << " accepted_action=" << result.native.evaluation.action
              << " trust_displacement=" << maximum << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
