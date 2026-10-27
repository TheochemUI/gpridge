// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/ZeroEnergyGeodesic.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
int main()
{
    try {
        auto values = [](const std::vector<V>& q) {
            std::vector<PotentialEvaluation> out;
            for (const auto& p: q) {
                V g(2);
                g << p[0] - 1.5 * p[0] * p[0], 4 * p[1];
                out.push_back(
                    {.5 * p[0] * p[0] * (1 - p[0]) + 2 * p[1] * p[1], g});
            }
            return out;
        };
        auto curvature = [](const std::vector<V>& q) {
            std::vector<M> out;
            for (const auto& p: q) {
                M h = M::Zero(2, 2);
                h(0, 0) = 1 - 3 * p[0];
                h(1, 1) = 4;
                out.push_back(h);
            }
            return out;
        };
        std::vector<V> seed;
        for (int j = 0; j < 17; ++j) {
            const double s = j / 16.;
            V p(2);
            p << .01 + s, .0002 + .012 * std::sin(std::acos(-1.) * s);
            seed.push_back(p);
        }
        M omega = M::Zero(2, 2);
        omega(0, 0) = 1;
        omega(1, 1) = 2;
        ZeroEnergyGeodesicOptions options;
        options.forceTolerance = 1e-8;
        options.energyTolerance = 1e-11;
        options.radiusTolerance = 1e-11;
        options.momentumTolerance = 1e-10;
        options.meshTolerance = 1e-11;
        std::size_t batches = 0, proposals = 0, nativeHessians = 0;
        ZeroEnergyGeodesicPotential native;
        native.evaluate = [&](const auto& q) {
            ++batches;
            return values(q);
        };
        native.searchHessians = [&](const auto& q) {
            ++nativeHessians;
            return curvature(q);
        };
        native.propose = [&](const auto& state) {
            if (++proposals == 1) {
                auto q = state.path;
                q.front()[0] = -.1;
                return q;
            }
            if (batches != 2 || nativeHessians != 0)
                throw std::runtime_error(
                    "Rejected native batch is not learned before further "
                    "probes");
            ZeroEnergyGeodesicPotential model;
            model.evaluate = values;
            model.searchHessians = curvature;
            return optimizeZeroEnergyGeodesic(omega, .01, state.path, model,
                                              options)
                .path;
        };
        const auto result =
            optimizeZeroEnergyGeodesic(omega, .01, seed, native, options);
        if (!result.converged || result.rejectedModelProposals != 1 ||
            result.modelProposals != 2 || proposals != 2 || batches != 3 ||
            nativeHessians != 0)
            throw std::runtime_error(
                "Native proposal learning fails convergence or bounded probe "
                "ownership");
        std::cout << "converged=" << result.converged
                  << " native_batches=" << batches
                  << " model_proposals=" << proposals
                  << " rejected=" << result.rejectedModelProposals << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
