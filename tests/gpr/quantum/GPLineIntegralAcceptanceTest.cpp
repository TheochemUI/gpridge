// SPDX-License-Identifier: MIT
#include <cmath>
#include <iostream>
#include <stdexcept>

#include "gpr/quantum/GPLineIntegralNEB.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
int main()
{
    try {
        auto values = [](const std::vector<V>& points, double bias) {
            std::vector<PotentialEvaluation> out;
            for (const auto& q: points) {
                const double y = q[1] - bias;
                V g(3);
                g << -q[0], 4 * y, 4 * q[2];
                out.push_back(
                    {1 - .5 * q[0] * q[0] + 2 * (y * y + q[2] * q[2]), g});
            }
            return out;
        };
        struct Model {
            decltype(values)& potential;
            std::size_t fits{};
            void refit(const std::vector<V>& q,
                       const std::vector<PotentialEvaluation>& v)
            {
                if (q.size() != v.size())
                    throw std::runtime_error(
                        "Native training dimensions differ");
                ++fits;
            }
            std::vector<PotentialEvaluation> evaluate(const std::vector<V>& q)
            {
                return potential(q, fits == 1 ? .3 : 0.);
            }
        };
        GPLineIntegralNEBOptions options;
        options.path.forceTolerance = 1e-5;
        options.path.energyTolerance = 1e-7;
        options.path.spring = 2;
        options.path.contour = 5;
        options.innerIterations = 200;
        options.maximumOuterIterations = 64;
        options.maximumProposalDisplacement = .3;
        if (options.proposalAcceptance !=
            LineIntegralProposalAcceptance::ForceDescent)
            throw std::runtime_error("Default acceptance contract differs");
        std::vector<V> seed;
        for (int j = 0; j < 9; ++j) {
            V q(3);
            q << -1.2 + .3 * j, .04, 0;
            seed.push_back(q);
        }
        double referenceAction = 0, referencePeriod = 0;
        for (const auto policy:
             {LineIntegralProposalAcceptance::ForceDescent,
              LineIntegralProposalAcceptance::AdmissibleBand}) {
            Model model{values};
            std::size_t calls = 0;
            double initialForce = -1;
            bool nativeForceRises = false;
            auto native = [&](const std::vector<V>& q) {
                calls += q.size();
                return values(q, 0.);
            };
            options.proposalAcceptance = policy;
            const auto result = optimizeGPLineIntegralNEB(
                seed, native, model, options, [&](const auto& state) {
                    const double force = state.native.state.maximumForce;
                    if (initialForce < 0)
                        initialForce = force;
                    else if (force > 1.1 * initialForce)
                        nativeForceRises = true;
                });
            if (!result.native.converged ||
                result.native.state.maximumForce >=
                    options.path.forceTolerance ||
                result.native.state.endpointEnergyError >=
                    options.path.energyTolerance)
                throw std::runtime_error(
                    "Native convergence conditions are not satisfied");
            if (calls != result.native.evaluations ||
                model.fits != result.refits)
                throw std::runtime_error(
                    "Native evaluation or fit accounting differs");
            const auto orbit = lineIntegralOrbit(result.native, 0., 64, 1., 1.,
                                                 options.path.energyTolerance);
            if (policy == LineIntegralProposalAcceptance::ForceDescent) {
                if (nativeForceRises)
                    throw std::runtime_error(
                        "Force-descent policy accepts a force increase");
                referenceAction = orbit.abbreviatedAction;
                referencePeriod = orbit.period;
            } else {
                if (!nativeForceRises)
                    throw std::runtime_error(
                        "Admissible-band control does not exercise a native "
                        "force increase");
                if (std::abs(orbit.abbreviatedAction - referenceAction) >
                        1e-5 ||
                    std::abs(orbit.period - referencePeriod) > 1e-4)
                    throw std::runtime_error(
                        "Policies disagree on the converged action or period");
            }
            std::cout << "policy="
                      << (policy == LineIntegralProposalAcceptance::ForceDescent
                              ? "force_descent"
                              : "admissible_band")
                      << " native_calls=" << calls << " refits=" << model.fits
                      << " native_force=" << result.native.state.maximumForce
                      << " contour_error="
                      << result.native.state.endpointEnergyError
                      << " retained_force_increase=" << nativeForceRises
                      << '\n';
        }
        std::cout << "Native acceptance policies preserve identical "
                     "convergence requirements\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
