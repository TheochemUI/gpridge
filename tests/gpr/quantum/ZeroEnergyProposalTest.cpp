// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/ZeroEnergyGeodesic.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
int main()
{
    try {
        int checks = 0;
        auto check = [&](bool ok) {
            ++checks;
            if (!ok)
                throw std::runtime_error("Native proposal check " +
                                         std::to_string(checks));
        };
        auto values = [](const std::vector<V>& points) {
            std::vector<PotentialEvaluation> out;
            for (const auto& p: points) {
                V g(2);
                g << p[0] - 1.5 * p[0] * p[0], 4 * p[1];
                out.push_back(
                    {.5 * p[0] * p[0] * (1 - p[0]) + 2 * p[1] * p[1], g});
            }
            return out;
        };
        auto curvature = [](const std::vector<V>& points) {
            std::vector<M> out;
            for (const auto& p: points) {
                M h = M::Zero(2, 2);
                h(0, 0) = 1 - 3 * p[0];
                h(1, 1) = 4;
                out.push_back(h);
            }
            return out;
        };
        M omega = M::Zero(2, 2);
        omega(0, 0) = 1;
        omega(1, 1) = 2;
        std::vector<V> seed;
        for (int j = 0; j < 17; ++j) {
            const double s = double(j) / 16;
            V p(2);
            p << .01 + s, .0002 + .012 * std::sin(std::acos(-1.) * s);
            seed.push_back(p);
        }
        ZeroEnergyGeodesicOptions options;
        options.forceTolerance = 1e-8;
        options.energyTolerance = 1e-11;
        options.radiusTolerance = 1e-11;
        options.momentumTolerance = 1e-10;
        options.meshTolerance = 1e-11;
        ZeroEnergyGeodesicPotential plain;
        plain.evaluate = values;
        plain.searchHessians = curvature;
        const auto direct =
            optimizeZeroEnergyGeodesic(omega, .01, seed, plain, options);
        check(direct.converged);
        auto aided = plain;
        std::size_t proposals = 0, inside = 0;
        aided.propose = [&](const auto& state) {
            ++proposals;
            auto cheap = plain;
            cheap.evaluate = [&](const auto& q) {
                inside += q.size();
                return values(q);
            };
            return optimizeZeroEnergyGeodesic(omega, .01, state.path, cheap,
                                              options)
                .path;
        };
        const auto solved =
            optimizeZeroEnergyGeodesic(omega, .01, seed, aided, options);
        check(solved.converged);
        check(solved.evaluations < direct.evaluations);
        check(solved.modelProposals == proposals);
        check(solved.rejectedModelProposals == 0);
        check(inside > 0);
        for (std::size_t j = 0; j < seed.size(); ++j)
            check((solved.path[j] - direct.path[j]).norm() < 1e-10);
        auto hostile = plain;
        hostile.propose = [](const auto& state) {
            auto p = state.path;
            p.front()[0] = -.1;
            return p;
        };
        const auto recovered =
            optimizeZeroEnergyGeodesic(omega, .01, seed, hostile, options);
        check(recovered.converged);
        check(recovered.rejectedModelProposals > 0);
        check(recovered.evaluation.tailPointsOutward &&
              recovered.evaluation.turningPointsInward);
        auto malformed = plain;
        malformed.propose = [](const auto& state) {
            auto p = state.path;
            p.pop_back();
            return p;
        };
        bool rejected = false;
        try {
            optimizeZeroEnergyGeodesic(omega, .01, seed, malformed, options);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected);
        std::cout << "native_direct=" << direct.evaluations
                  << " native_aided=" << solved.evaluations
                  << " cheap_predictions=" << inside
                  << " rejected_hostile=" << recovered.rejectedModelProposals
                  << '\n';
        std::cout << checks
                  << " native geodesic proposal, ownership and fallback checks "
                     "pass\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
