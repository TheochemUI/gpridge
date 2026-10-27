// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/ZeroEnergyGeodesic.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
int main()
{
    try {
        const double radius = .01;
        std::vector<V> seed, target;
        for (int j = 0; j < 9; ++j) {
            const double t = j / 8.;
            V q(2);
            q << radius + (1 - radius) * t, .01 * std::sin(std::acos(-1.) * t);
            seed.push_back(q);
            q[1] = 0;
            target.push_back(q);
        }
        seed.front()[0] = radius * 1.02;
        std::size_t calls = 0;
        ZeroEnergyGeodesicPotential potential;
        potential.evaluate = [&](const std::vector<V>& points) {
            if (std::abs(points.front().norm() - radius) > 1e-14)
                throw std::runtime_error(
                    "Initial native force is requested before matching-sphere "
                    "restoration");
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
        potential.searchHessians = [](const auto& points) {
            std::vector<M> result;
            for (const auto& q: points) {
                M h = M::Zero(2, 2);
                h(0, 0) = 1 - 3 * q[0];
                h(1, 1) = 2;
                result.push_back(h);
            }
            return result;
        };
        potential.propose = [&](const auto&) { return target; };
        M omega = M::Zero(2, 2);
        omega(0, 0) = 1;
        omega(1, 1) = std::sqrt(2.);
        ZeroEnergyGeodesicOptions options;
        options.maximumStep = .005;
        options.forceTolerance = 1e-8;
        const auto result =
            optimizeZeroEnergyGeodesic(omega, radius, seed, potential, options);
        if (!result.converged || result.evaluations != calls ||
            result.evaluation.radiusResidual > 1e-14)
            throw std::runtime_error(
                "Initially feasible native geodesic fails stationarity or "
                "callback ownership");
        std::cout << "converged=" << result.converged
                  << " native_values=" << calls
                  << " radius_residual=" << result.evaluation.radiusResidual
                  << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
