// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/NativeNewtonKrylov.h"
#include "gpr/quantum/ReflectedPotentialPath.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
int main()
{
    try {
        M a = M::Zero(6, 6);
        a.diagonal() << -3, -.2, 1, 2, 4, 7;
        for (int j = 1; j < 6; ++j)
            a(j - 1, j) = a(j, j - 1) = .1;
        V rhs(6);
        rhs << 1, 2, -1, .3, -.8, 2.1;
        auto apply = [&](const V& v) -> V { return a * v; };
        auto precondition = [](const V& v) -> V { return .5 * v; };
        const auto solved = refineNativeNewtonStep(apply, precondition, rhs,
                                                   V::Zero(6), 1e-12, 6);
        if (!solved.converged || (a * solved.step - rhs).norm() > 1e-11 ||
            solved.iterations > 6 || solved.operatorCalls > 8)
            throw std::runtime_error(
                "Native Krylov must solve an indefinite system with inaccurate "
                "search curvature");
        const auto bounded = refineNativeNewtonStep(apply, precondition, rhs,
                                                    V::Zero(6), 1e-12, 1);
        if (bounded.converged || bounded.iterations != 1 ||
            bounded.residualNorm <= 1e-12 * rhs.norm())
            throw std::runtime_error(
                "An exhausted native action budget must retain its unresolved "
                "residual");
        MassMetric metric(V::Ones(1), V::Zero(1));
        PathPotential potential;
        std::size_t calls = 0, searchCalls = 0;
        potential.evaluate = [&](const V& x) {
            ++calls;
            double t = x[0] * x[0] - 1;
            return PotentialEvaluation{t * t, V::Constant(1, 4 * x[0] * t)};
        };
        potential.searchHessian = [&](const V&) {
            ++searchCalls;
            return M::Constant(1, 1, 10);
        };
        std::vector<V> initial;
        PathConstraints gauge;
        gauge.target = V::Zero(0);
        for (int j = 0; j < 8; ++j) {
            initial.push_back(V::Constant(
                1, .5 * std::cos(2 * std::acos(-1.) * (j + .5) / 16)));
            gauge.normals.push_back(M(1, 0));
        }
        PotentialPathOptions options;
        options.duration = 3.3;
        options.maximumStep = .2;
        options.forceTolerance = 1e-10;
        options.nativeJacobianRefinement = true;
        const auto path = optimizeReflectedPotentialPath(
            initial, metric, potential, gauge, options);
        if (!path.converged || path.fullForce > 1e-10 ||
            path.path.front()[0] < .1 || path.path[8][0] > -.1)
            throw std::runtime_error(
                "Native Krylov must retain the noncollapsed quartic orbit");
        if (path.evaluations != calls || path.hessianEvaluations != 0 ||
            searchCalls >= 8 * path.iterations)
            throw std::runtime_error(
                "Native action ownership and search-matrix reuse must be "
                "retained");
        std::cout << "Indefinite native solve, bounded residual, noncollapsed "
                     "orbit and cached GP preconditioner checks pass\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
