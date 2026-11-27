// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/GPArcTailOptimizer.h"
#include "gpr/quantum/PositiveArcAction.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
struct RequiredBandModel {
    std::vector<V> returned;
    std::size_t fits{}, requiredSites{};
    void addObservations(const std::vector<V>& q,
                         const std::vector<PotentialEvaluation>&)
    {
        returned = q;
    }
    void refitLocal(const std::vector<V>& q,
                    const std::vector<PotentialEvaluation>& values,
                    std::size_t budget)
    {
        if (q.size() != values.size() || budget < q.size())
            throw std::runtime_error(
                "The mandatory local fit exceeds its declared budget");
        for (const auto& point: returned)
            if (std::none_of(q.begin(), q.end(), [&](const auto& candidate) {
                    return sameGPBandPoint(point, candidate);
                }))
                throw std::runtime_error(
                    "A measured rejected band is absent from the mandatory "
                    "local fit");
        for (std::size_t j = 0; j < q.size(); ++j)
            if (std::abs(values[j].energy - .5 * q[j].squaredNorm()) > 1e-14 ||
                (values[j].gradient - q[j]).norm() > 1e-14)
                throw std::runtime_error(
                    "A mandatory observation contains a surrogate value");
        ++fits;
        requiredSites = q.size();
    }
    void refit(const std::vector<V>& q,
               const std::vector<PotentialEvaluation>& values)
    {
        refitLocal(q, values, q.size());
    }
    std::vector<PotentialEvaluation> evaluate(const std::vector<V>& q) const
    {
        const double shift = fits == 1 ? 10. : 0.;
        std::vector<PotentialEvaluation> result;
        for (const auto& point: q) {
            const V delta = point - V::Constant(1, shift);
            result.push_back({.5 * delta.squaredNorm(), delta});
        }
        return result;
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
    ArcTailPotential native;
    native.evaluate = [](const auto& q) {
        std::vector<PotentialEvaluation> result;
        for (const auto& point: q)
            result.push_back({.5 * point.squaredNorm(), point});
        return result;
    };
    native.searchHessians = [](const auto& q) {
        return std::vector<M>(q.size(), M::Identity(1, 1));
    };
    GPArcTailOptions options;
    options.fixedTimeQuadrature = true;
    options.native = fixedTimeArcOptions();
    options.native.requireFullStationarity = false;
    options.maximumOuterIterations = 1;
    options.maximumAttempts = 2;
    options.maximumTrainingSites = n;
    options.maximumProposalDisplacement = .05;
    RequiredBandModel model;
    const auto result =
        optimizeGPArcTail(action, seed, 4., phase, native, model, options);
    if (result.rejectedProposals != 1 || result.native.acceptedSteps != 1 ||
        model.fits != 2 || model.requiredSites <= n)
        throw std::runtime_error(
            "The corrected local model does not use the measured rejected "
            "band");
    std::cout << "rejected_native_bands=" << result.rejectedProposals
              << " mandatory_fit_sites=" << model.requiredSites
              << " accepted_native_steps=" << result.native.acceptedSteps
              << " surrogate_values_in_fit=0\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
