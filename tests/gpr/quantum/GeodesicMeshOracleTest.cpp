// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/GeodesicMeshProjection.h"
#include "gpr/quantum/ZeroEnergyGeodesic.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
void require(bool value, const char* message)
{
    if (!value) throw std::runtime_error(message);
}
int main()
{
    try {
        ZeroEnergyGeodesicOptions options;
        options.forceTolerance = 1e-8;
        options.momentumTolerance = 1e-10;
        options.radiusTolerance = 1e-11;
        options.meshTolerance = 1e-10;
        options.energyTolerance = 1e-11;
        std::vector<V> seed, accepted;
        for (int j = 0; j < 17; ++j) {
            const double s = double(j) / 16;
            V q(2);
            q << .01 + s, .004 * std::sin(std::acos(-1.) * s);
            seed.push_back(q);
        }
        seed = retractGeodesicMesh(seed, {}, 1e-13);
        std::size_t calls = 0;
        ZeroEnergyGeodesicPotential potential;
        potential.evaluate = [&](const std::vector<V>& q) {
            double mesh = 0.;
            for (std::size_t j = 1; j + 1 < q.size(); ++j)
                mesh = std::max(mesh, std::abs((q[j] - q[j - 1]).norm() -
                                               (q[j + 1] - q[j]).norm()));
            require(mesh <= options.meshTolerance / 8.,
                    "A force call receives an inadmissible mesh");
            if (!accepted.empty())
                for (std::size_t j = 0; j < q.size(); ++j)
                    require((q[j] - accepted[j]).norm() <=
                                options.maximumStep * (1 + 1e-12),
                            "Mesh retraction exceeds the native displacement "
                            "bound");
            std::vector<PotentialEvaluation> result;
            for (const auto& p: q) {
                V g(2);
                g << p[0] - 1.5 * p[0] * p[0], 4 * p[1];
                result.push_back(
                    {.5 * p[0] * p[0] * (1 - p[0]) + 2 * p[1] * p[1], g});
            }
            calls += q.size();
            return result;
        };
        potential.searchHessians = [](const std::vector<V>& q) {
            std::vector<M> result;
            for (const auto& p: q) {
                M h = M::Zero(2, 2);
                h(0, 0) = 1 - 3 * p[0];
                h(1, 1) = 4.;
                result.push_back(h);
            }
            return result;
        };
        M omega = M::Zero(2, 2);
        omega(0, 0) = 1.;
        omega(1, 1) = 2.;
        const auto result = optimizeZeroEnergyGeodesic(
            omega, .01, seed, potential, options,
            [&](const ZeroEnergyGeodesicResult& state) {
                accepted = state.path;
            });
        std::cout << "converged=" << result.converged
                  << " force=" << result.evaluation.forceResidual
                  << " mesh=" << result.evaluation.meshResidual
                  << " accepted=" << result.acceptedSteps << " calls=" << calls
                  << " failure=" << result.failure << '\n';
        require(result.converged,
                "The geometrically constrained force oracle does not converge");
        require(result.evaluations == calls,
                "Mesh projection hides or duplicates a force evaluation");
        require(result.acceptedSteps > 0,
                "A curved geodesic seed takes no accepted native step");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
