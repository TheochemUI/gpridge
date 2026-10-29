// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/GeodesicProposalTrust.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
int main()
{
    try {
        std::size_t checks = 0, calls = 0;
        auto check = [&](bool yes) {
            ++checks;
            if (!yes)
                throw std::runtime_error("Geodesic trust check " +
                                         std::to_string(checks));
        };
        const double radius = .01, trust = .005;
        std::vector<V> seed;
        for (int j = 0; j < 9; ++j) {
            const double t = j / 8.;
            V q(2);
            q << radius + (1 - radius) * t, .01 * std::sin(std::acos(-1.) * t);
            seed.push_back(q);
        }
        ZeroEnergyGeodesicPotential model;
        model.evaluate = [&](const auto& points) {
            std::vector<PotentialEvaluation> result;
            for (const auto& q: points) {
                V g(2);
                g << q[0] - 1.5 * q[0] * q[0], 2 * q[1];
                result.push_back(
                    {.5 * q[0] * q[0] * (1 - q[0]) + q[1] * q[1], g});
                ++calls;
            }
            return result;
        };
        model.searchHessians = [](const auto& points) {
            std::vector<M> result;
            for (const auto& q: points) {
                M h = M::Zero(2, 2);
                h(0, 0) = 1 - 3 * q[0];
                h(1, 1) = 2;
                result.push_back(h);
            }
            return result;
        };
        auto bounded = restrictGeodesicProposal(model, seed, trust);
        auto outside = seed;
        outside[4][1] += 2 * trust;
        bool refused = false;
        try {
            bounded.evaluate(outside);
        } catch (const std::domain_error&) {
            refused = true;
        }
        check(refused && calls == 0);
        refused = false;
        try {
            bounded.searchHessians(outside);
        } catch (const std::domain_error&) {
            refused = true;
        }
        check(refused && calls == 0);
        M omega = M::Zero(2, 2);
        omega(0, 0) = 1;
        omega(1, 1) = std::sqrt(2.);
        const auto initial = evaluateZeroEnergyGeodesic(omega, radius, seed,
                                                        bounded.evaluate(seed));
        const auto before = calls;
        ZeroEnergyGeodesicOptions options;
        options.maximumStep = .02;
        options.forceTolerance = 1e-8;
        options.maximumBacktracks = 24;
        const auto result =
            optimizeZeroEnergyGeodesic(omega, radius, seed, bounded, options);
        check(!result.converged && result.acceptedSteps > 0);
        check(result.evaluations == calls - before);
        double maximum = 0;
        for (std::size_t j = 0; j < seed.size(); ++j)
            maximum = std::max(maximum, (result.path[j] - seed[j]).norm());
        check(maximum <= trust * (1 + 1e-12));
        check(result.evaluation.forceResidual < initial.forceResidual);

        std::size_t retryProposals = 0, retryHessians = 0;
        ZeroEnergyGeodesicPotential retrying;
        retrying.evaluate = [](const auto& points) {
            std::vector<PotentialEvaluation> result;
            for (const auto& q: points) {
                V g(2);
                g << q[0] - 1.5 * q[0] * q[0], 200 * q[1];
                result.push_back(
                    {.5 * q[0] * q[0] * (1 - q[0]) + 100 * q[1] * q[1], g});
            }
            return result;
        };
        retrying.searchHessians = [&](const auto&) {
            ++retryHessians;
            throw std::runtime_error(
                "A backtracked GP proposal must precede native curvature");
            return std::vector<M>{};
        };
        retrying.propose = [&](const auto& state) {
            ++retryProposals;
            auto proposed = state.path;
            for (auto& q: proposed)
                q[1] = 0;
            return proposed;
        };
        auto retryingBounded = restrictGeodesicProposal(retrying, seed, trust);
        const auto retryInitial = evaluateZeroEnergyGeodesic(
            omega, radius, seed, retryingBounded.evaluate(seed));
        auto retryOptions = options;
        retryOptions.maximumIterations = 1;
        const auto retried = optimizeZeroEnergyGeodesic(
            omega, radius, seed, retryingBounded, retryOptions);
        check(retried.acceptedSteps == 1);
        check(retried.modelProposals == 1 && retryProposals == 1);
        check(retried.rejectedModelProposals == 0 && retryHessians == 0);
        check(retried.evaluation.forceResidual < retryInitial.forceResidual);
        double retryDisplacement = 0;
        for (std::size_t j = 0; j < seed.size(); ++j)
            retryDisplacement =
                std::max(retryDisplacement, (retried.path[j] - seed[j]).norm());
        check(retryDisplacement <= trust * (1 + 1e-12));
        check(retryDisplacement > 0);

        auto residual = [](double x, double y) {
            return (1 - x) * (1 - x) + 100 * std::pow(y - x * (1 - x), 2);
        };
        check(residual(0, 0) == 1 && residual(1, 0) == 0);
        check(residual(.05, 0) > 1);
        const double x = 1. / 32, y = x * (1 - x);
        check(std::hypot(x, y) < .05 && residual(x, y) < 1);
        std::cout << checks
                  << " native-domain, bounded inner trajectory and "
                     "terminal-chord counterexample checks pass; maximum="
                  << maximum << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
