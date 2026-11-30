// SPDX-License-Identifier: MIT
#include <iomanip>
#include <iostream>

#include "gpr/quantum/FixedTimeArc.h"
#include "gpr/quantum/HarmonicPathCorrection.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
int main()
try {
    const double period = 150., arcDuration = 24., hbar = .05;
    const double actionExact = 8. / 15.,
                 rateExact =
                     std::sqrt(30 * actionExact / (std::acos(-1.) * hbar)) *
                     std::exp(-actionExact / hbar);
    double lastActionError = 0, lastRateError = 0;
    std::cout << std::setprecision(17)
              << "nodes,action,force,negative,rate,relative_rate_error,end_"
                 "position,accepted_steps\n";
    for (const std::size_t n: {33, 65, 129, 257}) {
        const double dt = arcDuration / double(n - 1);
        std::vector<V> initial;
        std::vector<double> times;
        M phase(n, 1);
        for (std::size_t j = 0; j < n; ++j) {
            const double t = dt * j - arcDuration / 2;
            const double q = 1 / std::pow(std::cosh(t / 2), 2);
            initial.push_back(V::Constant(1, q));
            times.push_back(dt * j);
            phase(j, 0) = -q * std::tanh(t / 2);
        }
        phase /= phase.norm();
        PathConstraints constraint;
        constraint.target = V::Zero(1);
        constraint.normals.assign(n, M::Zero(1, 1));
        for (std::size_t j = 0; j < n; ++j)
            constraint.normals[j](0, 0) = phase(j, 0);
        ArcTailAction action(M::Identity(1, 1), period, hbar,
                             std::vector<double>(n - 1, 1. / double(n - 1)));
        ArcTailPotential potential;
        potential.evaluate = [](const std::vector<V>& q) {
            std::vector<PotentialEvaluation> out;
            for (const auto& x: q)
                out.push_back({.5 * x[0] * x[0] * (1 - x[0]),
                               V::Constant(1, x[0] - 1.5 * x[0] * x[0])});
            return out;
        };
        potential.searchHessians = [](const std::vector<V>& q) {
            std::vector<M> out;
            for (const auto& x: q)
                out.push_back(M::Constant(1, 1, 1 - 3 * x[0]));
            return out;
        };
        potential.physicalHessianActions = [](const std::vector<V>& q,
                                              const std::vector<V>& v) {
            std::vector<V> out;
            for (std::size_t j = 0; j < q.size(); ++j)
                out.push_back((1 - 3 * q[j][0]) * v[j]);
            return out;
        };
        auto options = fixedTimeArcOptions();
        options.referenceForceGradient = true;
        options.forceTolerance = 1e-10;
        options.maximumStep = .1;
        const auto result = optimizeFixedTimeArc(
            action, initial, arcDuration, constraint, potential, options);
        if (!result.converged) throw std::runtime_error(result.failure);
        std::vector<HarmonicPointCurvature> updates;
        for (std::size_t j = 0; j < n; ++j) {
            const double weight = dt * ((j == 0 || j + 1 == n) ? .5 : 1.);
            const double q = result.path[j][0];
            updates.push_back(
                {j, V::Ones(1), weight * (-3 * q + 9. * dt * dt * q * q / 8.)});
        }
        HarmonicPathCorrection correction(V::Ones(1), period, times, updates,
                                          phase);
        V velocity = V::Zero(n);
        for (std::size_t j = 0; j < n; ++j) {
            const auto next = (j + 1) % n;
            const HarmonicReference reference(
                M::Identity(1, 1), j + 1 == n ? period - arcDuration : dt);
            const auto& kernel = reference.kernel();
            velocity[j] += .5 * (kernel.L(0, 0) * result.path[next][0] -
                                 kernel.A(0, 0) * result.path[j][0]);
            velocity[next] += .5 * (kernel.A(0, 0) * result.path[next][0] -
                                    kernel.L(0, 0) * result.path[j][0]);
        }
        const double jacobian = std::abs(phase.col(0).dot(velocity));
        const double logRate = std::log(jacobian) -
                               .5 * std::log(2 * std::acos(-1.) * hbar) -
                               .5 * correction.logAbsDeterminantRatio() -
                               result.evaluation.action / hbar;
        const double rate = std::exp(logRate);
        lastActionError = std::abs(result.evaluation.action / actionExact - 1);
        lastRateError = std::abs(rate / rateExact - 1);
        std::cout << n << ',' << result.evaluation.action << ','
                  << result.fullForce << ',' << correction.inertia().negative
                  << ',' << rate << ',' << lastRateError << ','
                  << result.path.front()[0] << ',' << result.acceptedSteps
                  << '\n';
        if (correction.inertia().negative != 1 ||
            correction.inertia().unresolved != 0)
            throw std::runtime_error(
                "Cubic bounce lacks one resolved unstable fluctuation");
    }
    if (lastActionError > 2e-4 || lastRateError > .005)
        throw std::runtime_error(
            "Compact cubic bounce misses its analytic action or prefactor "
            "limit");
    std::cout << "analytic_action=" << actionExact
              << " analytic_rate=" << rateExact
              << " force_gradient_bounce=passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
