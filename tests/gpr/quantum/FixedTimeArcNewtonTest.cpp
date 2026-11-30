// SPDX-License-Identifier: MIT
#include <Eigen/LU>
#include <iostream>

#include "gpr/quantum/FixedTimeArc.h"
using namespace gpr::quantum;
using M = Eigen::MatrixXd;
using V = Eigen::VectorXd;
int main()
try {
    for (const int n: {2, 5, 8})
        for (const int d: {1, 3}) {
            const M well = M::Identity(d, d);
            std::vector<V> nodes;
            std::vector<PotentialEvaluation> values;
            std::vector<M> hessians, normals(n, M::Zero(d, 1));
            normals.front()(0, 0) = 1;
            for (int j = 0; j < n; ++j) {
                const V q = V::Constant(d, .2 + .13 * j);
                nodes.push_back(q);
                values.push_back(
                    {.5 * q.squaredNorm() + .1 * std::pow(q[0], 4),
                     V(q + .4 * std::pow(q[0], 3) * V::Unit(d, 0))});
                M h = well;
                h(0, 0) += 1.2 * q[0] * q[0];
                hessians.push_back(h);
            }
            ArcTailAction action(
                well, 150., .05,
                std::vector<double>(n - 1, 1. / double(n - 1)));
            auto state = action.evaluate(nodes, values, 3.5, hessians);
            state.durationHessian = 0;
            state.durationGradient = 1.;
            for (auto& q: state.durationCrossGradient)
                q.setZero();
            const auto actual =
                solveFixedTimeArcNewton(state, normals, V::Constant(1, .013));
            M matrix = M::Zero(n * d + 1, n * d + 1);
            V rhs = V::Zero(n * d + 1);
            for (int j = 0; j < n; ++j) {
                const int next = (j + 1) % n;
                const auto& link = state.fluctuationSegments[j];
                matrix.block(j * d, j * d, d, d) += link.A;
                matrix.block(next * d, next * d, d, d) += link.rightEndpoint();
                matrix.block(j * d, next * d, d, d) -= link.L;
                matrix.block(next * d, j * d, d, d) -= link.L.transpose();
                matrix.block(j * d, n * d, d, 1) = normals[j];
                matrix.block(n * d, j * d, 1, d) = normals[j].transpose();
                rhs.segment(j * d, d) = -state.gradient[j];
            }
            rhs[n * d] = .013;
            const V expected = matrix.fullPivLu().solve(rhs);
            V combined(n * d + 1);
            for (int j = 0; j < n; ++j)
                combined.segment(j * d, d) = actual.displacement[j];
            combined[n * d] = actual.multipliers[0];
            if ((matrix * expected - rhs).norm() > 1e-10 ||
                (combined - expected).norm() > 1e-9 ||
                actual.durationDisplacement != 0)
                throw std::runtime_error(
                    "Fixed-time arc differs from the independent dense "
                    "bordered equations");
        }
    std::cout
        << "fixed_time_dense_bordered=passed two_node_periodic_links=passed "
           "duration_not_optimized=passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
