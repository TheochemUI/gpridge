// SPDX-License-Identifier: MIT
#include <Eigen/Geometry>
#include <chrono>
#include <iomanip>
#include <iostream>

#include "gpr/quantum/LineIntegralNEB.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
int main()
{
    try {
        int checks = 0;
        auto check = [&](bool ok) {
            ++checks;
            if (!ok)
                throw std::runtime_error("LI-NEB check " +
                                         std::to_string(checks));
        };
        const double angle = .37, pi = std::acos(-1.);
        Eigen::Matrix2d rotate;
        rotate << std::cos(angle), -std::sin(angle), std::sin(angle),
            std::cos(angle);
        auto potential = [&](const std::vector<V>& points) {
            std::vector<PotentialEvaluation> values;
            for (const auto& p: points) {
                const V x = rotate.transpose() * p;
                V g(2);
                g << -x[0], 4 * x[1];
                values.push_back(
                    {1 - .5 * x[0] * x[0] + 2 * x[1] * x[1], V(rotate * g)});
            }
            return values;
        };
        std::cout << std::setprecision(15);
        for (int n: {9, 17, 33}) {
            std::vector<V> seed;
            for (int j = 0; j < n; ++j) {
                const double s = double(j) / (n - 1);
                V x(2);
                x << -1.2 + 2.4 * s, .04 * (1 + .2 * std::sin(pi * s));
                seed.push_back(rotate * x);
            }
            const auto started = std::chrono::steady_clock::now();
            std::size_t native = 0;
            auto counted = [&](const auto& q) {
                native += q.size();
                return potential(q);
            };
            LineIntegralNEBOptions options;
            options.spring = 2;
            options.contour = 5;
            const auto result = optimizeLineIntegralNEB(seed, counted, options);
            std::cout << "images=" << n << " converged=" << result.converged
                      << " iterations=" << result.iterations
                      << " native_calls=" << native
                      << " residual=" << result.state.maximumForce
                      << " endpoint_error=" << result.state.endpointEnergyError
                      << " failure=" << result.failure << '\n';
            check(result.converged);
            check(result.evaluations == native);
            for (const auto& p: result.path)
                check(std::abs((rotate.transpose() * p)[1]) < 2e-6);
            check(std::abs((rotate.transpose() * result.path.front())[0] +
                           std::sqrt(2.)) < 1e-8);
            check(std::abs((rotate.transpose() * result.path.back())[0] -
                           std::sqrt(2.)) < 1e-8);
            const auto orbit = lineIntegralOrbit(result, 0., 128);
            check(std::abs(orbit.abbreviatedAction - 2 * pi) < .3);
            check(std::abs(orbit.period - 2 * pi) < .2);
            check(orbit.euclideanAction == orbit.abbreviatedAction);
            check(std::abs(orbit.temperature * orbit.period - 1) < 1e-14);
            check(orbit.ring.front().isApprox(result.path.front(), 1e-12));
            check(orbit.ring[64].isApprox(result.path.back(), 1e-12));
            for (int j = 1; j < 64; ++j)
                check(orbit.ring[j].isApprox(orbit.ring[128 - j], 1e-12));
            std::cout << "action=" << orbit.abbreviatedAction
                      << " period=" << orbit.period << " exact=" << 2 * pi
                      << " seconds="
                      << std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - started)
                             .count()
                      << '\n';
        }
        // The unprojected trapezoidal action derivative is checked
        // independently.
        std::vector<V> q;
        for (int j = 0; j < 5; ++j) {
            V x(2);
            x << -1.4 + .7 * j, .04 * std::cos(j);
            q.push_back(x);
        }
        auto v = potential(q);
        const auto base = evaluateLineIntegralNEB(q, v, 0.);
        check(base.force.front().dot(v.front().gradient) * (v.front().energy) <
              0);
        auto invalid = v;
        invalid[2].energy = -1;
        bool refused = false;
        try {
            evaluateLineIntegralNEB(q, invalid, 0.);
        } catch (const std::domain_error&) {
            refused = true;
        }
        check(refused);
        auto duplicate = q;
        duplicate[2] = duplicate[1];
        refused = false;
        try {
            evaluateLineIntegralNEB(duplicate, potential(duplicate), 0.);
        } catch (const std::domain_error&) {
            refused = true;
        }
        check(refused);
        std::vector<V> resumedPath(3, V(1));
        resumedPath[0] << 0.;
        resumedPath[1] << 1.;
        resumedPath[2] << 3.;
        auto resumedPotential = [](const std::vector<V>& points) {
            std::vector<PotentialEvaluation> values;
            for (std::size_t j = 0; j < points.size(); ++j) {
                V gradient(1);
                gradient[0] = j == 0 ? 1. : (j + 1 == points.size() ? -1. : 0.);
                values.push_back({j == 1 ? 1. : 0., gradient});
            }
            return values;
        };
        LineIntegralNEBOptions resumedOptions;
        resumedOptions.jctcCompatible = true;
        resumedOptions.forceTolerance = 1.;
        resumedOptions.transverseForceSumTolerance = 1.;
        resumedOptions.maximumIterations = 0;
        resumedOptions.constraintUpdateInterval = 20;
        LineIntegralFIREState resumedState;
        resumedState.initialized = true;
        resumedState.constraintsInitialized = true;
        resumedState.velocity.assign(3, V::Zero(1));
        resumedState.timeStep = resumedOptions.timeStep;
        resumedState.mixing = resumedOptions.initialMixing;
        resumedState.spring = .3;
        resumedState.contourLeft = 2.;
        resumedState.contourRight = 3.;
        resumedState.steps = 1;
        const auto resumed = optimizeLineIntegralNEB(
            resumedPath, resumedPotential, resumedOptions, {}, &resumedState);
        check(resumed.converged);
        check(resumedState.spring == .3);
        check(resumedState.contourLeft == 2. &&
              resumedState.contourRight == 3.);
        auto scheduledOptions = resumedOptions;
        scheduledOptions.forceTolerance = 1e-12;
        scheduledOptions.transverseForceSumTolerance = 1e-12;
        scheduledOptions.maximumIterations = 0;
        LineIntegralFIREState scheduledState;
        scheduledState.initialized = true;
        scheduledState.constraintsInitialized = true;
        scheduledState.velocity.assign(3, V::Zero(1));
        scheduledState.timeStep = scheduledOptions.timeStep;
        scheduledState.mixing = scheduledOptions.initialMixing;
        scheduledState.spring = .3;
        scheduledState.contourLeft = 2.;
        scheduledState.contourRight = 3.;
        scheduledState.steps = 19;
        optimizeLineIntegralNEB(resumedPath, resumedPotential, scheduledOptions,
                                {}, &scheduledState);
        check(scheduledState.steps == 19);
        check(scheduledState.spring == .3 && scheduledState.contourLeft == 2. &&
              scheduledState.contourRight == 3.);
        scheduledOptions.maximumIterations = 1;
        scheduledState.steps = 20;
        optimizeLineIntegralNEB(resumedPath, resumedPotential, scheduledOptions,
                                {}, &scheduledState);
        check(scheduledState.steps == 21);
        check(scheduledState.spring != .3 && scheduledState.contourLeft != 2. &&
              scheduledState.contourRight != 3.);
        std::cout << checks
                  << " LI-NEB rotation, native convergence, forbidden-region "
                     "and orbit checks pass\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
