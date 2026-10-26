// SPDX-License-Identifier: MIT
#include <Eigen/Geometry>
#include <iomanip>
#include <iostream>

#include "gpr/quantum/JacobiAction.h"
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
                throw std::runtime_error("Geodesic check " +
                                         std::to_string(checks));
        };
        const double angle = .37;
        M rotation(2, 2);
        rotation << std::cos(angle), -std::sin(angle), std::sin(angle),
            std::cos(angle);
        M diagonal = M::Zero(2, 2);
        diagonal(0, 0) = 1;
        diagonal(1, 1) = 2;
        const M omega = rotation * diagonal * rotation.transpose();
        auto values = [&](const std::vector<V>& q) {
            std::vector<PotentialEvaluation> result;
            for (const auto& p: q) {
                const V x = rotation.transpose() * p;
                V g(2);
                g << x[0] - 1.5 * x[0] * x[0], 4 * x[1] + .3 * x[1] * x[1];
                result.push_back({.5 * x[0] * x[0] * (1 - x[0]) +
                                      2 * x[1] * x[1] + .1 * x[1] * x[1] * x[1],
                                  V(rotation * g)});
            }
            return result;
        };
        auto hessians = [&](const std::vector<V>& q) {
            std::vector<M> result;
            for (const auto& p: q) {
                const V x = rotation.transpose() * p;
                M h = M::Zero(2, 2);
                h(0, 0) = 1 - 3 * x[0];
                h(1, 1) = 4 + .6 * x[1];
                result.push_back(rotation * h * rotation.transpose());
            }
            return result;
        };
        std::vector<V> q;
        for (int j = 0; j < 5; ++j) {
            V x(2);
            x << .01 + double(j) / 4,
                .001 + .01 * std::sin(std::acos(-1.) * j / 4);
            q.push_back(rotation * x);
        }
        const auto base = evaluateZeroEnergyGeodesic(omega, .01, q, values(q),
                                                     1., hessians(q));
        const double step = 1e-7;
        for (std::size_t node = 0; node < q.size(); ++node)
            for (int coordinate = 0; coordinate < 2; ++coordinate) {
                auto plus = q, minus = q;
                plus[node][coordinate] += step;
                minus[node][coordinate] -= step;
                const auto a = evaluateZeroEnergyGeodesic(omega, .01, plus,
                                                          values(plus)),
                           b = evaluateZeroEnergyGeodesic(omega, .01, minus,
                                                          values(minus));
                for (std::size_t row = 0; row < q.size(); ++row) {
                    V expected = V::Zero(2);
                    if (row == node)
                        expected = base.diagonal[row].col(coordinate);
                    if (row + 1 == node)
                        expected = base.upper[row].col(coordinate);
                    if (row == node + 1)
                        expected = base.lower[row].col(coordinate);
                    const V measured =
                        (a.residual[row] - b.residual[row]) / (2 * step);
                    check((measured - expected).norm() < 2e-6);
                }
            }
        const auto newton = solveZeroEnergyGeodesicStep(base);
        for (std::size_t j = 0; j < q.size(); ++j) {
            V r = base.diagonal[j] * newton[j] + base.residual[j];
            if (j) r += base.lower[j] * newton[j - 1];
            if (j + 1 < q.size()) r += base.upper[j] * newton[j + 1];
            check(r.norm() < 1e-9);
        }
        std::cout << std::setprecision(16);
        for (int n: {17, 33}) {
            std::vector<V> seed;
            for (int j = 0; j < n; ++j) {
                double s = double(j) / (n - 1);
                V x(2);
                x << .01 + s, .0002 + .012 * std::sin(std::acos(-1.) * s);
                seed.push_back(rotation * x);
            }
            std::size_t calls = 0, retained = 0;
            ZeroEnergyGeodesicPotential potential;
            potential.evaluate = [&](const auto& p) {
                calls += p.size();
                return values(p);
            };
            potential.searchHessians = hessians;
            ZeroEnergyGeodesicOptions options;
            options.forceTolerance = 1e-8;
            options.momentumTolerance = 1e-10;
            options.radiusTolerance = 1e-11;
            options.meshTolerance = 1e-11;
            options.energyTolerance = 1e-11;
            const auto result =
                optimizeZeroEnergyGeodesic(omega, .01, seed, potential, options,
                                           [&](const auto&) { ++retained; });
            std::cout << "nodes=" << n << " converged=" << result.converged
                      << " force=" << result.evaluation.forceResidual
                      << " momentum=" << result.evaluation.momentumResidual
                      << " energy=" << result.evaluation.turningEnergyResidual
                      << " evaluations=" << result.evaluations
                      << " failure=" << result.failure << '\n';
            check(result.converged);
            check(result.evaluation.tailPointsOutward &&
                  result.evaluation.turningPointsInward);
            check(result.evaluations == calls);
            check(retained == result.acceptedSteps + 1);
            for (const auto& p: result.path)
                check(std::abs((rotation.transpose() * p)[1]) < 1e-8);
            check(std::abs(result.path.front().norm() - .01) <
                  options.radiusTolerance);
            check(std::abs((rotation.transpose() * result.path.back())[0] - 1) <
                  1e-9);
            auto native = result.native;
            // The action is evaluated on the explicitly constrained turning
            // surface. Its measured energy residual is checked independently
            // above.
            native.back().energy = 0.;
            const auto arc = evaluateJacobiPath(result.path, native, 0.);
            const double action =
                2 * arc.action +
                result.path.front().dot(omega * result.path.front());
            check(std::abs(action - 8. / 15) < .002);
            std::cout << "bounce_action=" << action
                      << " exact_action=" << 8. / 15
                      << " error=" << std::abs(action - 8. / 15) << '\n';
        }
        std::vector<V> collapsed;
        for (int j = 0; j < 9; ++j) {
            V x = V::Zero(2);
            x[0] = .01 * (1 - double(j) / 8);
            collapsed.push_back(rotation * x);
        }
        const auto invalid = evaluateZeroEnergyGeodesic(omega, .01, collapsed,
                                                        values(collapsed));
        check(!invalid.tailPointsOutward);
        check(!invalid.turningPointsInward);
        ZeroEnergyGeodesicPotential collapsedPotential{values, hessians};
        const auto refused = optimizeZeroEnergyGeodesic(omega, .01, collapsed,
                                                        collapsedPotential);
        check(!refused.converged);
        std::cout << checks
                  << " full block Jacobian, independent Newton equations, "
                     "rotated geodesic and owned callback checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
