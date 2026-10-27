// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/ReflectedPotentialPath.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
int main()
{
    try {
        std::size_t calls = 0, physicalHessians = 0, searchHessians = 0;
        MassMetric metric(V::Constant(1, 4), V::Zero(1));
        PathPotential potential;
        potential.evaluate = [&](const V& x) {
            ++calls;
            return PotentialEvaluation{-.5 * x.squaredNorm(), V(-x)};
        };
        potential.hessian = [&](const V&) {
            ++physicalHessians;
            return M::Constant(1, 1, -1);
        };
        potential.searchHessian = [&](const V&) {
            ++searchHessians;
            return M::Constant(1, 1, 1);
        };
        std::vector<V> initial(8, V::Constant(1, .4));
        PathConstraints gauge;
        gauge.normals.assign(8, M(1, 0));
        gauge.target = V::Zero(0);
        PotentialPathOptions options;
        options.duration = 10;
        options.maximumStep = 1;
        options.forceTolerance = 1e-11;
        const auto result = optimizeReflectedPotentialPath(
            initial, metric, potential, gauge, options);
        if (!result.converged || result.fullForce > 1e-11 ||
            result.path.size() != 16)
            throw std::runtime_error(
                "Native merit safeguard must resolve curvature with the wrong "
                "sign");
        if (physicalHessians != 0 || searchHessians != 8 ||
            calls <= 8 * (options.maximumBacktracks + 1) ||
            result.acceptedSteps != 1)
            throw std::runtime_error(
                "Native directional batches must safeguard the search without "
                "physical Hessians");
        for (const auto& point: result.physicalPath)
            if (point.norm() > 1e-10)
                throw std::runtime_error(
                    "The retained full ring must solve the native equations");
        if (result.evaluations != calls || !result.fullStationarityQualified)
            throw std::runtime_error(
                "Safeguard evaluations and native qualification must be "
                "retained");
        std::cout << "Wrong-sign search curvature, native directional descent "
                     "and full-ring qualification checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
