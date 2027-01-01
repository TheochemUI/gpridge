// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/NativeNewtonKrylov.h"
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
        std::cout
            << "Indefinite native solve and bounded residual checks pass\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
