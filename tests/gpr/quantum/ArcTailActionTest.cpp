// SPDX-License-Identifier: MIT
#include <Eigen/Geometry>
#include <functional>
#include <iostream>

#include "gpr/quantum/ArcTailAction.h"
#include "gpr/quantum/GaussianTwistedTrace.h"
using M = Eigen::MatrixXd;
using V = Eigen::VectorXd;
int count = 0;
void check(bool value)
{
    ++count;
    if (!value)
        throw std::runtime_error("Arc-tail assertion " + std::to_string(count) +
                                 " failed");
}
void reject(const std::function<void()>& call)
{
    bool rejected = false;
    try {
        call();
    } catch (const std::exception&) {
        rejected = true;
    }
    check(rejected);
}
int main()
{
    try {
        const M rotation =
            Eigen::AngleAxisd(.43, Eigen::Vector3d(2, 1, 3).normalized())
                .toRotationMatrix();
        const V omega = Eigen::Vector3d(.2, 1, 6);
        const M h = rotation * omega.array().square().matrix().asDiagonal() *
                    rotation.transpose();
        const std::vector<double> weights{.2, .3, .5};
        std::vector<V> q{
            Eigen::Vector3d(.1, .2, -.1), Eigen::Vector3d(.3, -.1, .2),
            Eigen::Vector3d(-.1, .4, .2), Eigen::Vector3d(.2, -.1, .1)};
        constexpr double hbar = .06465415129579072;
        auto points = [&](const std::vector<V>& coordinates, bool anharmonic) {
            std::vector<gpr::quantum::PotentialEvaluation> result;
            for (const auto& p: coordinates) {
                V g = h * p;
                double energy = .5 * p.dot(g);
                if (anharmonic) {
                    energy += .7 * std::pow(p[0], 4);
                    g[0] += 2.8 * std::pow(p[0], 3);
                }
                result.push_back({energy, g});
            }
            return result;
        };
        for (const double period: {3., 150., 1500.}) {
            const gpr::quantum::ArcTailAction action(h, period, hbar, weights);
            const auto result = action.evaluate(q, points(q, false), 2.,
                                                std::vector<M>(q.size(), h));
            const auto trace = gpr::quantum::gaussian::traceDeterminant(
                result.fluctuationSegments, M::Identity(3, 3));
            double independent = 0;
            for (double w: omega) {
                const double x = w * period / 2;
                independent -= x + std::log(-std::expm1(-2 * x));
            }
            check(std::abs(trace.logPositiveTrace() - independent) < 1e-8);
            check(result.fluctuationSegments.size() == q.size());
            check(trace.inertia.negative == 0 && trace.inertia.zero == 0);
        }
        const gpr::quantum::ArcTailAction action(h, 4., hbar, weights);
        std::vector<M> curvatures(q.size(), h);
        for (std::size_t j = 0; j < q.size(); ++j)
            curvatures[j](0, 0) += 8.4 * q[j][0] * q[j][0];
        const auto base = action.evaluate(q, points(q, true), 2., curvatures);
        M assembled = M::Zero(12, 12);
        for (std::size_t j = 0; j < q.size(); ++j) {
            const auto k = (j + 1) % q.size();
            const auto& s = base.fluctuationSegments[j];
            assembled.block(3 * j, 3 * j, 3, 3) += s.A;
            assembled.block(3 * k, 3 * k, 3, 3) += s.rightEndpoint();
            assembled.block(3 * j, 3 * k, 3, 3) -= s.L;
            assembled.block(3 * k, 3 * j, 3, 3) -= s.L.transpose();
        }
        constexpr double step = 1e-6;
        for (std::size_t j = 0; j < q.size(); ++j)
            for (Eigen::Index a = 0; a < 3; ++a) {
                auto qp = q, qm = q;
                qp[j][a] += step;
                qm[j][a] -= step;
                const auto plus = action.evaluate(qp, points(qp, true), 2.);
                const auto minus = action.evaluate(qm, points(qm, true), 2.);
                check(std::abs((plus.action - minus.action) / (2 * step) -
                               base.gradient[j][a]) < 3e-9);
                check(
                    std::abs((plus.durationGradient - minus.durationGradient) /
                                 (2 * step) -
                             base.durationCrossGradient[j][a]) < 3e-9);
                for (std::size_t k = 0; k < q.size(); ++k)
                    for (Eigen::Index b = 0; b < 3; ++b)
                        check(std::abs(
                                  (plus.gradient[k][b] - minus.gradient[k][b]) /
                                      (2 * step) -
                                  assembled(3 * k + b, 3 * j + a)) < 1e-8);
            }
        const auto longer = action.evaluate(q, points(q, true), 2. + step),
                   shorter = action.evaluate(q, points(q, true), 2. - step);
        check(std::abs((longer.action - shorter.action) / (2 * step) -
                       base.durationGradient) < 3e-9);
        check(std::abs((longer.durationGradient - shorter.durationGradient) /
                           (2 * step) -
                       base.durationHessian) < 3e-9);
        for (std::size_t j = 0; j < q.size(); ++j)
            check(((longer.gradient[j] - shorter.gradient[j]) / (2 * step) -
                   base.durationCrossGradient[j])
                      .norm() < 1e-8);
        reject(
            [&] { gpr::quantum::ArcTailAction invalid(-h, 4, hbar, weights); });
        reject([&] {
            gpr::quantum::ArcTailAction invalid(M::Zero(0, 0), 4, hbar,
                                                weights);
        });
        reject([&] {
            gpr::quantum::ArcTailAction invalid(M::Zero(2, 3), 4, hbar,
                                                weights);
        });
        reject([&] {
            gpr::quantum::ArcTailAction invalid(h, 4, hbar, {.2, .3});
        });
        reject([&] { action.evaluate(q, points(q, true), 4.); });
        reject([&] { action.evaluate(q, {}, 2.); });
        std::cout << count
                  << " arc-tail action, time matching, native residual, "
                     "Hessian and normalized trace checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
