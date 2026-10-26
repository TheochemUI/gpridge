// SPDX-License-Identifier: MIT
#include <Eigen/LU>
#include <functional>
#include <iostream>

#include "gpr/quantum/ArcTailNewton.h"
using namespace gpr::quantum;
using M = Eigen::MatrixXd;
using V = Eigen::VectorXd;
namespace {
int checks = 0;
void check(bool value)
{
    ++checks;
    if (!value)
        throw std::runtime_error("Arc-tail joint Newton check " +
                                 std::to_string(checks));
}
void reject(const std::function<void()>& call)
{
    bool caught = false;
    try {
        call();
    } catch (const std::exception&) {
        caught = true;
    }
    check(caught);
}
void compare(int n, int d)
{
    M well = M::Identity(d, d);
    for (int a = 0; a < d; ++a)
        well(a, a) = 1 + .7 * a;
    std::vector<V> nodes;
    std::vector<PotentialEvaluation> native;
    std::vector<M> hessians;
    for (int j = 0; j < n; ++j) {
        V q(d);
        for (int a = 0; a < d; ++a)
            q[a] = .2 + .17 * j - .09 * a;
        V gradient = well * q;
        gradient[0] += .4 * std::pow(q[0], 3);
        M hessian = well;
        hessian(0, 0) += 1.2 * q[0] * q[0];
        native.push_back(
            {.5 * q.dot(well * q) + .1 * std::pow(q[0], 4), gradient});
        nodes.push_back(q);
        hessians.push_back(hessian);
    }
    std::vector<double> weights(n - 1, 1. / (n - 1));
    ArcTailAction action(well, 4., .06465415129579072, weights);
    const auto state = action.evaluate(nodes, native, 1.3, hessians);
    std::vector<M> normals(n, M::Zero(d, 1));
    normals[0](0, 0) = 1;
    const V correction = V::Constant(1, .013);
    const auto result = solveArcTailNewton(state, normals, correction);
    M matrix = M::Zero(n * d + 2, n * d + 2);
    V rhs = V::Zero(n * d + 2);
    for (int j = 0; j < n; ++j) {
        const int k = (j + 1) % n;
        const auto& link = state.fluctuationSegments[j];
        matrix.block(j * d, j * d, d, d) += link.A;
        matrix.block(k * d, k * d, d, d) += link.rightEndpoint();
        matrix.block(j * d, k * d, d, d) -= link.L;
        matrix.block(k * d, j * d, d, d) -= link.L.transpose();
        matrix.block(j * d, n * d, d, 1) = state.durationCrossGradient[j];
        matrix.block(n * d, j * d, 1, d) =
            state.durationCrossGradient[j].transpose();
        matrix.block(j * d, n * d + 1, d, 1) = normals[j];
        matrix.block(n * d + 1, j * d, 1, d) = normals[j].transpose();
        rhs.segment(j * d, d) = -state.gradient[j];
    }
    matrix(n * d, n * d) = state.durationHessian;
    rhs[n * d] = -state.durationGradient;
    rhs[n * d + 1] = correction[0];
    Eigen::FullPivLU<M> dense(matrix);
    check(dense.isInvertible());
    const V expected = dense.solve(rhs);
    check((matrix * expected - rhs).norm() < 1e-10);
    V actual(n * d + 2);
    for (int j = 0; j < n; ++j)
        actual.segment(j * d, d) = result.displacement[j];
    actual[n * d] = result.durationDisplacement;
    actual[n * d + 1] = result.multipliers[0];
    check((actual - expected).norm() < 1e-9 * std::max(1., expected.norm()));
    check(result.relativeEquationResidual < 1e-10);
    check(result.constraintResidual < 1e-12);
    check(std::abs(actual[0] - correction[0]) < 1e-12);
    auto unresolved = state;
    unresolved.durationHessian = 0;
    for (auto& cross: unresolved.durationCrossGradient)
        cross.setZero();
    reject([&] { solveArcTailNewton(unresolved, normals, correction); });
    reject([&] { solveArcTailNewton(state, {}, correction); });
    auto invalid = normals;
    invalid[0] *= 2;
    reject([&] { solveArcTailNewton(state, invalid, correction); });
}
}  // namespace
int main()
{
    try {
        compare(2, 1);
        compare(4, 3);
        compare(7, 2);
        std::cout << checks
                  << " joint spatial/time, nonzero constraint, dense bordered "
                     "and singularity checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
