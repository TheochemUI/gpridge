// SPDX-License-Identifier: MIT
#include <iomanip>
#include <iostream>

#include "gpr/quantum/WellJetCorrection.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
int main()
{
    try {
        int checks = 0;
        auto check = [&](bool valid) {
            ++checks;
            if (!valid)
                throw std::runtime_error("Well jet check " +
                                         std::to_string(checks));
        };
        auto raw = [](const V& q) {
            const double x = q[0], y = q[1];
            V g(2);
            g << -.3 + 2 * x + .6 * y + .3 * x * x + .05 * y * y,
                .5 + .6 * x + 4 * y + .1 * x * y + .12 * y * y * y;
            return PotentialEvaluation{
                .7 - .3 * x + .5 * y + x * x + .6 * x * y + 2 * y * y +
                    .1 * x * x * x + .05 * x * y * y + .03 * y * y * y * y,
                g};
        };
        auto rawH = [](const V& q) {
            M h(2, 2);
            h << 2 + .6 * q[0], .6 + .1 * q[1], .6 + .1 * q[1],
                4 + .1 * q[0] + .36 * q[1] * q[1];
            return h;
        };
        const V zero = V::Zero(2);
        M reference(2, 2);
        reference << 1, .2, .2, 3;
        WellJetCorrection jet(raw(zero), rawH(zero), {0, zero}, reference, .5,
                              1.5);
        const auto origin = jet.evaluate(zero, raw(zero));
        check(std::abs(origin.energy) < 1e-14);
        check(origin.gradient.norm() < 1e-14);
        check((jet.hessian(zero, rawH(zero)) - reference).norm() < 1e-14);
        V inner(2);
        inner << .1, -.2;
        const auto inside = jet.evaluate(inner, raw(inner));
        V innerG(2);
        innerG << .065, -.58296;
        M innerH(2, 2);
        innerH << 1.06, .18, .18, 3.0244;
        check(std::abs(inside.energy - .061348) < 1e-13);
        check((inside.gradient - innerG).norm() < 1e-13);
        check((jet.hessian(inner, rawH(inner)) - innerH).norm() < 1e-13);
        V annulus(2);
        annulus << .75, .5;
        const auto middle = jet.evaluate(annulus, raw(annulus));
        V exactG(2);
        exactG << 96458367. / 41943040., 1119369021. / 419430400.;
        M exactH(2, 2);
        exactH << 343072843. / 41943040., 186601387. / 41943040.,
            186601387. / 41943040., 1713013833. / 209715200.;
        check(std::abs(middle.energy - 12925259019. / 13421772800.) < 1e-12);
        check((middle.gradient - exactG).norm() < 1e-12);
        check((jet.hessian(annulus, rawH(annulus)) - exactH).norm() < 1e-12);
        std::vector<V> points{inner, annulus};
        V outer(2), other(2);
        outer << 2, -.5;
        other << -.6, .8;
        points.push_back(outer);
        points.push_back(other);
        double maxGradientError = 0, maxHessianError = 0;
        const double h = 1e-5;
        for (const auto& q: points) {
            const auto center = jet.evaluate(q, raw(q));
            const auto curvature = jet.hessian(q, rawH(q));
            for (int k = 0; k < 2; ++k) {
                V plus = q, minus = q;
                plus[k] += h;
                minus[k] -= h;
                const auto a = jet.evaluate(plus, raw(plus)),
                           b = jet.evaluate(minus, raw(minus));
                const double gradientError = std::abs(
                    (a.energy - b.energy) / (2 * h) - center.gradient[k]);
                const double hessianError =
                    ((a.gradient - b.gradient) / (2 * h) - curvature.col(k))
                        .norm();
                maxGradientError = std::max(maxGradientError, gradientError);
                maxHessianError = std::max(maxHessianError, hessianError);
                check(gradientError < 2e-6);
                check(hessianError < 2e-6);
            }
        }
        check(jet.evaluate(outer, raw(outer)).energy == raw(outer).energy);
        check((jet.evaluate(outer, raw(outer)).gradient - raw(outer).gradient)
                  .norm() == 0);
        check((jet.hessian(outer, rawH(outer)) - rawH(outer)).norm() == 0);
        for (double radius: {.5, 1.5}) {
            V q(2);
            q << radius, 0;
            const auto center = jet.evaluate(q, raw(q));
            const M curvature = jet.hessian(q, rawH(q));
            for (double sign: {-1., 1.}) {
                V nearby = q;
                nearby[0] += sign * 1e-12;
                check(std::abs(jet.evaluate(nearby, raw(nearby)).energy -
                               center.energy) < 1e-8);
                check((jet.evaluate(nearby, raw(nearby)).gradient -
                       center.gradient)
                          .norm() < 1e-8);
                check((jet.hessian(nearby, rawH(nearby)) - curvature).norm() <
                      1e-8);
            }
        }
        M rotation(2, 2);
        rotation << std::cos(.37), -std::sin(.37), std::sin(.37), std::cos(.37);
        const auto base = raw(zero);
        WellJetCorrection rotated(
            {base.energy, V(rotation * base.gradient)},
            M(rotation * rawH(zero) * rotation.transpose()), {0, zero},
            M(rotation * reference * rotation.transpose()), .5, 1.5);
        for (const auto& q: points) {
            const auto original = raw(q);
            const auto a = jet.evaluate(q, original);
            const auto b = rotated.evaluate(
                V(rotation * q),
                {original.energy, V(rotation * original.gradient)});
            check(std::abs(a.energy - b.energy) < 1e-12);
            check((rotation * a.gradient - b.gradient).norm() < 1e-12);
            check((rotation * jet.hessian(q, rawH(q)) * rotation.transpose() -
                   rotated.hessian(V(rotation * q), M(rotation * rawH(q) *
                                                      rotation.transpose())))
                      .norm() < 1e-11);
        }
        bool rejected = false;
        try {
            WellJetCorrection invalid(raw(zero), rawH(zero), {0, zero},
                                      reference, 1., 1.);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected);
        std::cout << std::setprecision(17)
                  << "maximum_gradient_error=" << maxGradientError
                  << " maximum_Hessian_error=" << maxHessianError << '\n';
        std::cout << checks
                  << " exact well jet, rational oracle, independent "
                     "derivatives, compact support and rotation checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
