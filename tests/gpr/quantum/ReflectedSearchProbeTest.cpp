// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/ReflectedPotentialPath.h"

using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;

namespace {
void check(bool value, const char* message)
{
    if (!value) throw std::runtime_error(message);
}
struct Run {
    PotentialPathResult path;
    std::size_t native{}, probes{}, accepted{}, reused{};
};
Run quartic(double contraction, bool inaccurate)
{
    Run out;
    MassMetric metric(V::Ones(1), V::Zero(1));
    PathPotential potential;
    potential.evaluate = [&](const V& x) {
        ++out.native;
        const double t = x[0] * x[0] - 1;
        return PotentialEvaluation{t * t, V::Constant(1, 4 * x[0] * t)};
    };
    potential.searchHessian = [&](const V& x) {
        return M::Constant(1, 1, inaccurate ? 10. : 12 * x[0] * x[0] - 4.);
    };
    std::vector<V> initial;
    PathConstraints gauge;
    gauge.target = V::Zero(0);
    for (int j = 0; j < 8; ++j) {
        initial.push_back(
            V::Constant(1, .5 * std::cos(2 * std::acos(-1.) * (j + .5) / 16)));
        gauge.normals.push_back(M(1, 0));
    }
    PotentialPathOptions options;
    options.duration = 3.3;
    options.maximumStep = .2;
    options.forceTolerance = 1e-10;
    options.nativeJacobianRefinement = true;
    options.nativeJacobianProbeContraction = contraction;
    options.maximumIterations = 1;
    std::size_t accounted = 0;
    for (std::size_t iteration = 0; iteration < 64; ++iteration) {
        ReflectedSearchCache cache;
        out.path = optimizeReflectedPotentialPath(initial, metric, potential,
                                                  gauge, options, &cache);
        out.probes += cache.probes();
        out.accepted += cache.acceptedProbes();
        out.reused += cache.reusedProbes();
        accounted += out.path.evaluations;
        if (out.path.converged) break;
        check(out.path.acceptedSteps == 1,
              "A single-step quartic search must retain native progress");
        initial.assign(out.path.path.begin(), out.path.path.begin() + 8);
    }
    check(out.path.converged && out.path.fullForce <= options.forceTolerance &&
              out.path.fullStationarityQualified,
          "Search probes must retain the full native stationarity gate");
    check(
        out.path.path.size() == 16 && out.path.path.front()[0] > .1 &&
            out.path.path[8][0] < -.1,
        "Search probes must retain the noncollapsed reflected quartic branch");
    check(accounted == out.native,
          "Every probe and native Jacobian measurement must retain callback "
          "accounting");
    const double h = options.duration / out.path.path.size();
    double action = 0, maximum = 0;
    for (std::size_t j = 0; j < out.path.path.size(); ++j) {
        const auto next = (j + 1) % out.path.path.size(),
                   previous =
                       (j + out.path.path.size() - 1) % out.path.path.size();
        const double x = out.path.path[j][0], t = x * x - 1;
        const double residual =
            4 * x * t +
            (2 * x - out.path.path[previous][0] - out.path.path[next][0]) /
                (h * h);
        maximum = std::max(maximum, std::abs(residual));
        action += h * t * t + std::pow(out.path.path[next][0] - x, 2) / (2 * h);
    }
    check(maximum < 2e-10 && std::abs(action - out.path.action) < 1e-12,
          "Independent full-ring action and force checks must match the "
          "retained solution");
    return out;
}
}  // namespace

int main()
{
    try {
        const auto baseline = quartic(0., false);
        const auto probed = quartic(.8, false);
        check(baseline.probes == 0 && baseline.accepted == 0,
              "The default must preserve the always-refined search path");
        check(probed.accepted > 0 && probed.native < baseline.native,
              "Native-accepted search probes must reduce measured force calls "
              "for accurate curvature");
        check(std::abs(probed.path.action - baseline.path.action) < 1e-9,
              "The cheaper probe path must retain the same native stationary "
              "action");
        for (std::size_t j = 0; j < baseline.path.path.size(); ++j)
            check((probed.path.path[j] - baseline.path.path[j]).norm() < 1e-8,
                  "Native force savings must not replace the converged orbit");
        const auto corrected = quartic(.8, true);
        check(corrected.probes > corrected.accepted,
              "An inaccurate search model must invoke native correction when "
              "its contraction is insufficient");

        constexpr std::size_t nodes = 4;
        std::size_t native = 0;
        MassMetric metric(V::Ones(1), V::Zero(1));
        PathPotential potential;
        potential.evaluate = [&](const V& x) {
            ++native;
            return PotentialEvaluation{.5 * x.squaredNorm(), x};
        };
        potential.searchHessian = [](const V&) {
            return M::Identity(1, 1).eval();
        };
        PathConstraints gauge;
        gauge.target = V::Zero(0);
        gauge.normals.assign(nodes, M(1, 0));
        PotentialPathOptions options;
        options.duration = 4.;
        options.maximumIterations = 1;
        options.maximumStep = .05;
        options.forceTolerance = 1e-10;
        options.nativeJacobianRefinement = true;
        options.nativeJacobianProbeContraction = .1;
        ReflectedSearchCache cache;
        const auto result = optimizeReflectedPotentialPath(
            std::vector<V>(nodes, V::Ones(1)), metric, potential, gauge,
            options, &cache);
        check(cache.probes() == 1 && cache.acceptedProbes() == 0 &&
                  cache.reusedProbes() == 1,
              "An identical line-search trial must reuse its rejected "
              "contraction probe");
        check(native == 4 * nodes && result.evaluations == native &&
                  result.acceptedSteps == 1,
              "Probe reuse must save its native band while preserving the "
              "accepted trial");
        check(std::abs(result.path.front()[0] - .95) < 1e-12,
              "The reused native trial must retain its bounded harmonic "
              "displacement");

        std::cout << "always_refined_native=" << baseline.native
                  << " probed_native=" << probed.native
                  << " accepted_probes=" << probed.accepted
                  << " corrected_native=" << corrected.native
                  << " reused_probe_bands=" << cache.reusedProbes() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
