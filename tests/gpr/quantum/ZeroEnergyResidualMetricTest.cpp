// SPDX-License-Identifier: MIT
#include <Eigen/Eigenvalues>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#include "gpr/quantum/ZeroEnergyGeodesic.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
int main()
{
    try {
        int checks = 0;
        auto check = [&](bool value) {
            ++checks;
            if (!value)
                throw std::runtime_error("Residual metric check " +
                                         std::to_string(checks));
        };
        const double pi = std::acos(-1.), amplitude = .05, radius = .01;
        auto values = [&](const std::vector<V>& points) {
            std::vector<PotentialEvaluation> result;
            for (const auto& q: points) {
                const double x = q[0], z = q[1] - amplitude * std::sin(pi * x),
                             df = amplitude * pi * std::cos(pi * x);
                V gradient(2);
                gradient << x - 1.5 * x * x - z * df, z;
                result.push_back({.5 * x * x * (1 - x) + .5 * z * z, gradient});
            }
            return result;
        };
        auto hessians = [&](const std::vector<V>& points) {
            std::vector<M> result;
            for (const auto& q: points) {
                const double x = q[0], f = amplitude * std::sin(pi * x),
                             z = q[1] - f,
                             df = amplitude * pi * std::cos(pi * x);
                M h(2, 2);
                h << 1 - 3 * x + df * df + z * pi * pi * f, -df, -df, 1;
                result.push_back(h);
            }
            return result;
        };
        const M well = hessians({V::Zero(2)}).front();
        Eigen::SelfAdjointEigenSolver<M> eigen(well);
        check(eigen.info() == Eigen::Success &&
              eigen.eigenvalues().minCoeff() > 0);
        const M omega = eigen.eigenvectors() *
                        eigen.eigenvalues().cwiseSqrt().asDiagonal() *
                        eigen.eigenvectors().transpose();
        std::vector<V> seed;
        for (int j = 0; j < 9; ++j) {
            const double x = radius + (1 - radius) * double(j) / 8;
            V q(2);
            q << x, amplitude * std::sin(pi * x);
            seed.push_back(q);
        }
        seed.front() *= radius / seed.front().norm();
        // Analytic derivatives establish the curved valley independently of the
        // solver.
        const double epsilon = 1e-6;
        for (const auto& q: seed)
            for (int coordinate = 0; coordinate < 2; ++coordinate) {
                V plus = q, minus = q;
                plus[coordinate] += epsilon;
                minus[coordinate] -= epsilon;
                const auto measured = values({plus, minus}),
                           center = values({q});
                check(std::abs((measured[0].energy - measured[1].energy) /
                                   (2 * epsilon) -
                               center[0].gradient[coordinate]) < 1e-8);
                check(((measured[0].gradient - measured[1].gradient) /
                           (2 * epsilon) -
                       hessians({q})[0].col(coordinate))
                          .norm() < 1e-8);
            }
        ZeroEnergyGeodesicOptions options;
        options.maximumIterations = 1;
        options.maximumBacktracks = 6;
        options.maximumStep = .05;
        options.forceTolerance = 1e-5;
        options.momentumTolerance = 1e-7;
        options.meshTolerance = 1e-8;
        options.energyTolerance = 1e-8;
        ZeroEnergyGeodesicPotential potential{values, hessians};
        const auto first =
            optimizeZeroEnergyGeodesic(omega, radius, seed, potential, options);
        check(first.acceptedSteps == 1);
        options.maximumIterations = 64;
        const auto solved =
            optimizeZeroEnergyGeodesic(omega, radius, seed, potential, options);
        check(solved.converged);
        check(solved.failure.empty());
        check(solved.evaluation.forceResidual <= options.forceTolerance);
        check(solved.evaluation.momentumResidual <= options.momentumTolerance);
        check(solved.evaluation.radiusResidual <= options.radiusTolerance);
        check(solved.evaluation.meshResidual <= options.meshTolerance);
        check(solved.evaluation.turningEnergyResidual <=
              options.energyTolerance);
        check(solved.evaluation.tailPointsOutward &&
              solved.evaluation.turningPointsInward);
        std::cout << std::setprecision(17)
                  << "accepted_steps=" << solved.acceptedSteps
                  << " force=" << solved.evaluation.forceResidual << '\n';
        std::cout << checks
                  << " curved valley derivative and residual metric "
                     "convergence checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
