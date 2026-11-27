// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/GeodesicMeshProjection.h"
#include "gpr/quantum/ZeroEnergyGeodesic.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
int main()
try {
    auto require = [](bool value, const char* message) {
        if (!value) throw std::runtime_error(message);
    };
    ZeroEnergyGeodesicOptions options;
    options.forceTolerance = 1e-8;
    options.energyTolerance = 1e-11;
    options.radiusTolerance = 1e-11;
    options.momentumTolerance = 1e-10;
    options.meshTolerance = 1e-11;
    options.maximumStep = .1;
    options.maximumIterations = 1;
    std::vector<V> initial;
    for (unsigned j = 0; j < 17; ++j) {
        const double s = double(j) / 16.;
        V q(2);
        q << .01 + .99 * s,
            j == 0 || j == 16 ? 0. : .012 * std::sin(std::acos(-1.) * s);
        initial.push_back(q);
    }
    initial = retractGeodesicMesh(initial, {}, options.meshTolerance / 32.);
    std::size_t nativeBatches = 0, proposals = 0, searchCalls = 0;
    ZeroEnergyGeodesicPotential potential;
    potential.evaluate = [&](const std::vector<V>& path) {
        require(geodesicMeshConstraints(path).cwiseAbs().maxCoeff() <=
                    options.meshTolerance,
                "A damped native proposal leaves its feasible mesh");
        ++nativeBatches;
        std::vector<PotentialEvaluation> result;
        for (const auto& q: path) {
            V g(2);
            g << q[0] - 1.5 * q[0] * q[0], 4 * q[1];
            result.push_back(
                {.5 * q[0] * q[0] * (1 - q[0]) + 2 * q[1] * q[1], g});
        }
        return result;
    };
    potential.searchHessians = [&](const std::vector<V>& path) {
        ++searchCalls;
        std::vector<M> result;
        for (const auto& q: path) {
            M h = M::Zero(2, 2);
            h(0, 0) = 1 - 3 * q[0];
            h(1, 1) = 4.;
            result.push_back(h);
        }
        return result;
    };
    potential.propose = [&](const ZeroEnergyGeodesicResult& state) {
        auto result = state.path;
        ++proposals;
        for (auto& q: result)
            q[1] *= proposals == 1 ? -1. : -2.;
        return retractGeodesicMesh(result, {}, options.meshTolerance / 32.);
    };
    M omega = M::Identity(2, 2);
    omega(1, 1) = 2.;
    const auto result =
        optimizeZeroEnergyGeodesic(omega, .01, initial, potential, options);
    require(result.acceptedSteps == 1,
            "Changed rejected proposal does not produce a damped step");
    require(proposals == 2 && nativeBatches == 3,
            "Native proposal ownership differs");
    require(result.rejectedModelProposals == 1,
            "Symmetry-equivalent proposal is accepted");
    require(searchCalls == 0,
            "Native fallback replaces the feasible damped proposal");
    require(result.evaluation.meshResidual <= options.meshTolerance,
            "Accepted mesh is infeasible");
    std::cout << "changed_proposal_damping=passed native_batches="
              << nativeBatches << " mesh=" << result.evaluation.meshResidual
              << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
