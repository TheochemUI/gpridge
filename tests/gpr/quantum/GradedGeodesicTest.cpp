// SPDX-License-Identifier: MIT
#include <cmath>
#include <iostream>
#include <limits>

#include "gpr/quantum/ZeroEnergyGeodesic.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
int main()
{
    try {
        std::size_t checks = 0;
        auto check = [&](bool value) {
            ++checks;
            if (!value)
                throw std::runtime_error("Graded geodesic check " +
                                         std::to_string(checks));
        };
        const M omega = M::Identity(2, 2);
        const double hm = .2, hp = .5, c = .4;
        std::vector<V> q;
        for (double t: {-hm, 0., hp}) {
            V p(2);
            p << 2 + t, 1 + c * t * t;
            q.push_back(p);
        }
        V gradient(2);
        gradient << .3, 8 * c;
        auto values = [&](const std::vector<V>& path) {
            std::vector<PotentialEvaluation> result;
            for (const auto& p: path)
                result.push_back({2 + gradient.dot(p - q[1]), gradient});
            return result;
        };
        const std::vector<M> hessian(3, M::Zero(2, 2));
        const std::vector<double> weights{hm, hp};
        const auto state = evaluateZeroEnergyGeodesic(omega, .1, q, values(q),
                                                      1., hessian, weights);
        // A quadratic curve has exact first and second three-point derivatives.
        // Its central normal force is zero for gradient_y = 2 V curvature_y.
        check(std::abs(state.residual[1][1]) < 1e-12);
        const auto equal = evaluateZeroEnergyGeodesic(omega, .1, q, values(q));
        check(std::abs(equal.residual[1][1]) > 1e-3);
        const auto scaled = evaluateZeroEnergyGeodesic(
            omega, .1, q, values(q), 1., hessian, {7 * hm, 7 * hp});
        for (std::size_t row = 0; row < q.size(); ++row) {
            check((scaled.residual[row] - state.residual[row]).norm() < 1e-12);
            check((scaled.lower[row] - state.lower[row]).norm() < 1e-11);
            check((scaled.diagonal[row] - state.diagonal[row]).norm() < 1e-11);
            check((scaled.upper[row] - state.upper[row]).norm() < 1e-11);
        }
        double maximumDerivativeError = 0;
        for (std::size_t node = 0; node < q.size(); ++node)
            for (int axis = 0; axis < 2; ++axis) {
                auto plus = q, minus = q;
                const double step = 1e-6;
                plus[node][axis] += step;
                minus[node][axis] -= step;
                const auto a = evaluateZeroEnergyGeodesic(
                    omega, .1, plus, values(plus), 1., {}, weights);
                const auto b = evaluateZeroEnergyGeodesic(
                    omega, .1, minus, values(minus), 1., {}, weights);
                for (std::size_t row = 0; row < q.size(); ++row) {
                    V expected = V::Zero(2);
                    if (row == node) expected = state.diagonal[row].col(axis);
                    if (row + 1 == node) expected = state.upper[row].col(axis);
                    if (row == node + 1) expected = state.lower[row].col(axis);
                    const double error =
                        ((a.residual[row] - b.residual[row]) / (2 * step) -
                         expected)
                            .norm();
                    maximumDerivativeError =
                        std::max(maximumDerivativeError, error);
                    check(error < 3e-6);
                }
            }
        for (const std::vector<double>& invalid:
             std::vector<std::vector<double>>{
                 {1.},
                 {0., 1.},
                 {-1., 1.},
                 {1., std::numeric_limits<double>::infinity()}}) {
            bool rejected = false;
            try {
                evaluateZeroEnergyGeodesic(omega, .1, q, values(q), 1., {},
                                           invalid);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            check(rejected);
        }
        const double angle = .37;
        M rotation(2, 2);
        rotation << std::cos(angle), -std::sin(angle), std::sin(angle),
            std::cos(angle);
        M diagonal = M::Identity(2, 2);
        diagonal(1, 1) = 2;
        auto native = [&](const std::vector<V>& path) {
            std::vector<PotentialEvaluation> result;
            for (const auto& p: path) {
                const V x = rotation.transpose() * p;
                V g(2);
                g << x[0] - 1.5 * x[0] * x[0], 4 * x[1];
                result.push_back(
                    {.5 * x[0] * x[0] * (1 - x[0]) + 2 * x[1] * x[1],
                     V(rotation * g)});
            }
            return result;
        };
        auto curvature = [&](const std::vector<V>& path) {
            std::vector<M> result;
            for (const auto& p: path) {
                const V x = rotation.transpose() * p;
                M h = M::Zero(2, 2);
                h(0, 0) = 1 - 3 * x[0];
                h(1, 1) = 4;
                result.push_back(rotation * h * rotation.transpose());
            }
            return result;
        };
        for (int n: {17, 33}) {
            std::vector<V> seed;
            std::vector<double> mesh;
            double previous = 0;
            for (int j = 0; j < n; ++j) {
                const double s = double(j) / (n - 1),
                             x = .01 + std::expm1(3 * s) / std::expm1(3.);
                V p(2);
                p << x, 1e-5 + 1e-4 * std::sin(std::acos(-1.) * s);
                seed.push_back(rotation * p);
                if (j) mesh.push_back(x - previous);
                previous = x;
            }
            std::size_t calls = 0, retained = 0;
            ZeroEnergyGeodesicPotential potential;
            potential.evaluate = [&](const auto& path) {
                calls += path.size();
                return native(path);
            };
            potential.searchHessians = curvature;
            ZeroEnergyGeodesicOptions options;
            options.meshWeights = mesh;
            options.forceTolerance = 1e-8;
            options.momentumTolerance = 1e-10;
            options.radiusTolerance = 1e-11;
            options.meshTolerance = 1e-11;
            options.energyTolerance = 1e-11;
            const auto result = optimizeZeroEnergyGeodesic(
                rotation * diagonal * rotation.transpose(), .01, seed,
                potential, options, [&](const auto&) { ++retained; });
            std::cout << "nodes=" << n << " converged=" << result.converged
                      << " force=" << result.evaluation.forceResidual
                      << " mesh=" << result.evaluation.meshResidual
                      << " energy=" << result.evaluation.turningEnergyResidual
                      << " failure=" << result.failure << '\n';
            check(result.converged);
            check(result.evaluations == calls);
            check(retained == result.acceptedSteps + 1);
            check(result.evaluation.tailPointsOutward &&
                  result.evaluation.turningPointsInward);
            check(std::abs(result.path.front().norm() - .01) <
                  options.radiusTolerance);
            check(std::abs((rotation.transpose() * result.path.back())[0] - 1) <
                  1e-9);
            for (const auto& p: result.path)
                check(std::abs((rotation.transpose() * p)[1]) < 1e-8);
            check((result.path.back() - result.path[result.path.size() - 2])
                      .norm() > 10 * (result.path[1] - result.path[0]).norm());
        }
        std::cout
            << checks
            << " graded curvature, analytic Jacobian, scale invariance and "
               "rotated stationary path checks pass; max_derivative_error="
            << maximumDerivativeError << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
