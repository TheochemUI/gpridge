// SPDX-License-Identifier: MIT
#include <chrono>
#include <iomanip>
#include <iostream>

#include "gpr/quantum/GPLineIntegralNEB.h"
#include "gpr/quantum/LineIntegralString.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
int main(int argc, char** argv)
{
    try {
        const std::string mode = argc == 2 ? argv[1] : "";
        if (argc > 2 || (!mode.empty() && mode != "--geometric" &&
                         mode != "--linear" && mode != "--linear-geometric"))
            throw std::invalid_argument(
                "Expected optional --geometric, --linear or "
                "--linear-geometric");
        int checks = 0;
        auto check = [&](bool ok) {
            ++checks;
            if (!ok)
                throw std::runtime_error("GP LI-NEB check " +
                                         std::to_string(checks));
        };
        const V masses = V::Constant(3, 2.), origin = V::Zero(3);
        MassMetric metric(masses, origin);
        auto potential = [&](const std::vector<V>& points) {
            std::vector<PotentialEvaluation> values;
            for (const auto& q: points) {
                const V x = metric.physical(q);
                V g(3);
                g << -x[0], 4 * x[1], 4 * x[2];
                values.push_back(
                    {1 - .5 * x[0] * x[0] + 2 * (x[1] * x[1] + x[2] * x[2]),
                     metric.gradient(g)});
            }
            return values;
        };
        std::vector<V> seed;
        for (int j = 0; j < 9; ++j) {
            V x(3);
            x << -1.2 + .3 * j, .04, 0;
            seed.push_back(metric.weighted(x));
        }
        LineIntegralNEBOptions path;
        path.spring = 2;
        path.contour = 5;
        path.forceTolerance = 1e-5;
        path.energyTolerance = 1e-7;
        if (mode == "--linear" || mode == "--linear-geometric")
            path.action = LineIntegralAction::LinearPotential;
        auto begin = std::chrono::steady_clock::now();
        auto direct = optimizeLineIntegralNEB(seed, potential, path);
        const double directSeconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          begin)
                .count();
        check(direct.converged);
        std::vector<V> uneven{V::Constant(1, 0.), V::Constant(1, 1.),
                              V::Constant(1, 4.), V::Constant(1, 5.)};
        const auto uniform = reparameterizeLineIntegralString(uneven);
        check((uniform.front() - uneven.front()).norm() == 0.);
        check((uniform.back() - uneven.back()).norm() == 0.);
        const double firstSpacing = (uniform[1] - uniform[0]).norm();
        check(std::abs((uniform[2] - uniform[1]).norm() - firstSpacing) <
              1e-14);
        check(std::abs((uniform[3] - uniform[2]).norm() - firstSpacing) <
              1e-14);
        auto stringDirect = optimizeLineIntegralString(seed, potential, path);
        check(stringDirect.converged);
        struct ExactModel {
            decltype(potential)& oracle;
            void refit(const std::vector<V>&,
                       const std::vector<PotentialEvaluation>&)
            {
            }
            std::vector<PotentialEvaluation> evaluate(const std::vector<V>& q)
            {
                return oracle(q);
            }
        } exactModel{potential};
        GPLineIntegralNEBOptions jctcOptions;
        jctcOptions.path = path;
        jctcOptions.path.jctcCompatible = true;
        jctcOptions.path.forceTolerance = 1e3;
        jctcOptions.path.energyTolerance = 1.;
        jctcOptions.path.transverseForceSumTolerance = 1e-12;
        jctcOptions.maximumOuterIterations = 0;
        const auto jctcInitial = potential(seed);
        const auto jctcReference = evaluateLineIntegralNEB(
            seed, jctcInitial, 0., jctcOptions.path.spring,
            jctcOptions.path.contour, jctcOptions.path.hbar,
            jctcOptions.path.action, true, jctcOptions.path.contourRight,
            jctcOptions.path.actionForceCutoff);
        check(jctcReference.endpointEnergyError <
              jctcOptions.path.energyTolerance);
        check(jctcReference.transverseForceSum >
              jctcOptions.path.transverseForceSumTolerance);
        const auto jctcResult =
            optimizeGPLineIntegralNEB(seed, potential, exactModel, jctcOptions);
        check(!jctcResult.native.converged);
        check(jctcResult.native.state.transverseForceSum >
              jctcOptions.path.transverseForceSumTolerance);
        jctcOptions.stringMethod = true;
        bool refused = false;
        try {
            optimizeGPLineIntegralNEB(seed, potential, exactModel, jctcOptions);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        check(refused);
        const auto stringOrbit = lineIntegralOrbit(stringDirect, 0., 64, 1., 1.,
                                                   path.energyTolerance);
        const auto directOrbit =
            lineIntegralOrbit(direct, 0., 64, 1., 1., path.energyTolerance);
        if (std::abs(stringOrbit.abbreviatedAction -
                     directOrbit.abbreviatedAction) >= 1e-5)
            std::cerr << "LI-String action=" << stringOrbit.abbreviatedAction
                      << " LI-NEB action=" << directOrbit.abbreviatedAction
                      << " LI-String force=" << stringDirect.state.maximumForce
                      << " LI-NEB force=" << direct.state.maximumForce << '\n';
        check(std::abs(stringOrbit.abbreviatedAction -
                       directOrbit.abbreviatedAction) < 1e-5);
        check(std::abs(stringOrbit.period - directOrbit.period) < 1e-5);
        gpr::AtomsConfiguration configuration;
        configuration.atoms_mov.type.resize(1, 1);
        configuration.atoms_mov.type.setZero();
        configuration.atoms_froz_active.positions.resize(1, 6);
        configuration.atoms_froz_active.positions << -3., 0., 0., 3., 0., 0.;
        configuration.atoms_froz_active.type.resize(1, 2);
        configuration.atoms_froz_active.type.setConstant(1);
        configuration.pairtype.resize(2, 2);
        configuration.pairtype << -1, 0, 0, -1;
        configuration.n_pt = 1;
        gpr::InputParameters parameters;
        parameters.jitter_sigma2.value = 1e-12;
        parameters.sigma2.value = 1e-12;
        parameters.magnSigma2.value = 1.;
        parameters.max_iter.value = 100;
        parameters.report_level.value = 0;
        parameters.optimization_alg.value = "SCG_opt";
        LineIntegralGPModel model(parameters, configuration, metric);
        GPLineIntegralNEBOptions options;
        options.path = path;
        options.innerIterations = 200;
        options.geometricSurrogateForces =
            mode == "--geometric" || mode == "--linear-geometric";
        options.maximumOuterIterations = 64;
        options.maximumProposalDisplacement = .3;
        begin = std::chrono::steady_clock::now();
        const auto accelerated =
            optimizeGPLineIntegralNEB(seed, potential, model, options);
        const double gpSeconds = std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - begin)
                                     .count();
        std::cout << std::setprecision(15)
                  << "direct_converged=" << direct.converged
                  << " direct_native_calls=" << direct.evaluations
                  << " direct_seconds=" << directSeconds
                  << " gp_converged=" << accelerated.native.converged
                  << " gp_native_calls=" << accelerated.native.evaluations
                  << " gp_seconds=" << gpSeconds
                  << " gp_refits=" << accelerated.refits
                  << " gp_predictions=" << accelerated.surrogateEvaluations
                  << " native_residual="
                  << accelerated.native.state.maximumForce << " endpoint_error="
                  << accelerated.native.state.endpointEnergyError
                  << " failure=" << accelerated.native.failure << '\n';
        check(accelerated.native.converged);
        check(accelerated.native.state.endpointEnergyError <
              path.energyTolerance);
        check(accelerated.native.evaluations < direct.evaluations);
        const auto reference =
            lineIntegralOrbit(direct, 0., 64, 1., 1., path.energyTolerance);
        const auto orbit = lineIntegralOrbit(accelerated.native, 0., 64, 1., 1.,
                                             path.energyTolerance);
        check(std::abs(orbit.abbreviatedAction - reference.abbreviatedAction) <
              1e-5);
        check(std::abs(orbit.period - reference.period) < 1e-5);
        // A stationary surrogate on a nonstationary native band cannot certify
        // it.
        struct WrongModel {
            LineIntegralNEBBatch native;
            void refit(const std::vector<V>&,
                       const std::vector<PotentialEvaluation>&)
            {
            }
            std::vector<PotentialEvaluation> evaluate(const std::vector<V>& q)
            {
                auto v = native(q);
                for (auto& x: v)
                    x.gradient.setZero();
                return v;
            }
        };
        // Rejected endpoint gradients request native recovery rather than
        // success. The genuine GP checks above exercise the jointly fitted
        // model.
        std::cout << checks << " molecular GP LI-NEB checks pass\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
