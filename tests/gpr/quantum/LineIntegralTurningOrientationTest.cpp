// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/GPLineIntegralNEB.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
int main()
{
    try {
        std::size_t checks = 0;
        auto check = [&](bool yes) {
            ++checks;
            if (!yes)
                throw std::runtime_error("LI-NEB turning orientation check " +
                                         std::to_string(checks));
        };
        auto point = [](double x, double y) {
            V q(2);
            q << x, y;
            return q;
        };
        const std::vector<V> folded{point(0, -1), point(1, 0), point(0, 1)};
        auto potential = [&](const std::vector<V>& q) {
            std::vector<PotentialEvaluation> values;
            for (const auto& p: q) {
                const double x = p[0], y = p[1];
                values.push_back(
                    {-5 * x * x * x + 7.5 * x * x - x - .5 + .5 * y * y,
                     point(-15 * x * x + 15 * x - 1, y)});
            }
            return values;
        };
        const auto native = potential(folded);
        check(native.front().energy == 0 && native.back().energy == 0 &&
              native[1].energy == 1);
        check(potential({.1 * folded[1] + .9 * folded[0]}).front().energy < 0);
        struct Model {
            std::size_t fits{};
            void refit(const std::vector<V>&,
                       const std::vector<PotentialEvaluation>&)
            {
                ++fits;
                throw std::runtime_error("Unexpected GP fit");
            }
            std::vector<PotentialEvaluation> evaluate(const std::vector<V>&)
            {
                throw std::runtime_error("Unexpected GP prediction");
            }
        };
        for (const auto action: {LineIntegralAction::MomentumTrapezoid,
                                 LineIntegralAction::LinearPotential}) {
            LineIntegralNEBOptions options;
            options.action = action;
            const auto state =
                evaluateLineIntegralNEB(folded, native, 0, 1, 10, 1, action);
            check(state.maximumForce < 1e-13 && state.endpointEnergyError == 0);
            const auto result =
                optimizeLineIntegralNEB(folded, potential, options);
            check(!result.converged);
            check(result.failure.find("orientation") != std::string::npos);
            check(result.evaluations == 3);
            Model model;
            GPLineIntegralNEBOptions gp;
            gp.path = options;
            const auto accelerated =
                optimizeGPLineIntegralNEB(folded, potential, model, gp);
            check(!accelerated.native.converged);
            check(accelerated.native.failure.find("orientation") !=
                  std::string::npos);
            check(accelerated.native.evaluations == 3 && model.fits == 0);
            auto forged = result;
            forged.converged = true;
            bool refused = false;
            try {
                lineIntegralOrbit(forged, 0, 16);
            } catch (const std::domain_error&) {
                refused = true;
            }
            check(refused);
            const std::vector<V> physical{V::Constant(1, -1), V::Zero(1),
                                          V::Ones(1)};
            auto barrier = [](const auto& q) {
                std::vector<PotentialEvaluation> values;
                for (const auto& p: q)
                    values.push_back(
                        {1 - p[0] * p[0], V::Constant(1, -2 * p[0])});
                return values;
            };
            const auto valid =
                optimizeLineIntegralNEB(physical, barrier, options);
            check(valid.converged);
            check(valid.evaluations == 3);
            const auto orbit = lineIntegralOrbit(valid, 0, 16);
            check(std::abs(orbit.period - 4 * std::sqrt(2.)) < 1e-12);
            Model validModel;
            const auto validGP =
                optimizeGPLineIntegralNEB(physical, barrier, validModel, gp);
            check(validGP.native.converged && validModel.fits == 0 &&
                  validGP.native.evaluations == 3);
        }
        auto grazing = LineIntegralNEBResult{};
        grazing.converged = true;
        grazing.path = folded;
        grazing.native = native;
        grazing.native.front().gradient = point(-1, 1);
        bool refused = false;
        try {
            lineIntegralOrbit(grazing, 0, 16);
        } catch (const std::domain_error&) {
            refused = true;
        }
        check(refused);
        std::cout << checks
                  << " smooth folded-path refusal, native call bounds, "
                     "independent orbit guards and valid-turn controls pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
