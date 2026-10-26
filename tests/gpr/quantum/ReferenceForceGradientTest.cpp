#include <Eigen/Eigenvalues>
#include <iostream>
#include <nlohmann/json.hpp>

#include "gpr/quantum/GaussianTwistedTrace.h"
#include "gpr/quantum/ReferenceForceGradient.h"
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
using nlohmann::json;
namespace g = gpr::quantum::gaussian;
int main()
{
    try {
        std::size_t checks = 0;
        auto check = [&](bool value) {
            ++checks;
            if (!value)
                throw std::runtime_error("Reference force-gradient check " +
                                         std::to_string(checks));
        };
        M rotation(2, 2);
        const double theta = .63;
        rotation << std::cos(theta), -std::sin(theta), std::sin(theta),
            std::cos(theta);
        M frequencies = M::Zero(2, 2);
        frequencies(0, 0) = .7 * .7;
        frequencies(1, 1) = 1.9 * 1.9;
        const M native = rotation * frequencies * rotation.transpose();
        M reference(2, 2);
        reference << .32, .09, .09, 1.1;
        check((native * reference - reference * native).norm() > .01);
        const double period = 3.5;
        double exact = 0;
        for (double omega: {.7, 1.9})
            exact -= std::log(2 * std::sinh(period * omega / 2));
        json trace = json::array();
        double basePrevious = 0, correctedPrevious = 0;
        for (std::size_t n: {8, 16, 32, 64, 128}) {
            const double h = period / n;
            auto one = [&](bool corrected, const M& curvature,
                           const M& baseline) {
                return g::traceDeterminant(
                    std::vector<g::Segment>(
                        n, gpr::quantum::referenceForceGradientQuadratic(
                               curvature, baseline, h, corrected)),
                    M::Identity(2, 2));
            };
            const auto base = one(false, native, reference),
                       corrected = one(true, native, reference);
            check(base.inertia.negative == 0 && base.inertia.zero == 0);
            check(corrected.inertia.negative == 0 &&
                  corrected.inertia.zero == 0);
            const double baseError = std::abs(base.logPositiveTrace() - exact),
                         error = std::abs(corrected.logPositiveTrace() - exact);
            check(error < baseError);
            if (basePrevious > 0) {
                check(baseError < basePrevious);
                check(error < correctedPrevious);
            }
            const auto matched = one(true, native, native);
            check(std::abs(matched.logPositiveTrace() - exact) < 1e-10);
            M turn(2, 2);
            turn << 0., -1., 1., 0.;
            check(std::abs(one(true, turn * native * turn.transpose(),
                               turn * reference * turn.transpose())
                               .logPositiveTrace() -
                           corrected.logPositiveTrace()) < 1e-10);
            trace.push_back(
                {{"nodes", n},
                 {"base_log_trace_error", baseError},
                 {"corrected_log_trace_error", error},
                 {"base_error_ratio", basePrevious > 0
                                          ? json(basePrevious / baseError)
                                          : json(nullptr)},
                 {"corrected_error_ratio", correctedPrevious > 0
                                               ? json(correctedPrevious / error)
                                               : json(nullptr)}});
            basePrevious = baseError;
            correctedPrevious = error;
        }
        V axis(2);
        axis << .7, -.2;
        const double lambda = .6, h = .37;
        auto residual = [&](const V& q) -> V {
            return (native - reference) * q +
                   lambda * std::pow(axis.dot(q), 3) * axis;
        };
        auto correction = [&](const V& q) {
            const V r = residual(q);
            const M curvature =
                native - reference +
                3 * lambda * std::pow(axis.dot(q), 2) * axis * axis.transpose();
            return gpr::quantum::referenceForceGradient(
                r, [curvature](const V& v) -> V { return curvature * v; }, h);
        };
        double maximumDerivativeError = 0;
        for (const auto& point: std::vector<V>{(V(2) << .4, -.3).finished(),
                                               (V(2) << -.7, .8).finished()}) {
            const auto actual = correction(point);
            for (int k = 0; k < 2; ++k) {
                V left = point, right = point;
                left[k] -= 1e-5;
                right[k] += 1e-5;
                const double finite = (correction(right).potentialCorrection -
                                       correction(left).potentialCorrection) /
                                      2e-5;
                maximumDerivativeError =
                    std::max(maximumDerivativeError,
                             std::abs(finite - actual.gradientCorrection[k]));
                check(std::abs(finite - actual.gradientCorrection[k]) < 1e-9);
            }
        }
        const auto zero = gpr::quantum::referenceForceGradient(
            V::Zero(2), [](const V& v) -> V { return v; }, h);
        check(zero.potentialCorrection == 0 &&
              zero.gradientCorrection.norm() == 0);
        std::cout << json{{"checks", checks},
                          {"coupled_trace_controls", trace},
                          {"maximum_nonlinear_gradient_FD_error",
                           maximumDerivativeError},
                          {"open_arc_boundary_corrected", false},
                          {"material_rate_computed", false}}
                         .dump(2)
                  << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
