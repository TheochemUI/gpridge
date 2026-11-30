// SPDX-License-Identifier: MIT
#include <Eigen/Eigenvalues>
#include <iostream>

#include "gpr/quantum/FixedTimeArc.h"
using namespace gpr::quantum;
using M = Eigen::MatrixXd;
using V = Eigen::VectorXd;
M dense(const std::vector<gaussian::Segment>& links)
{
    const Eigen::Index d = links.front().A.rows(), n = links.size();
    M h = M::Zero(n * d, n * d);
    for (Eigen::Index j = 0; j < n; ++j) {
        const auto next = (j + 1) % n;
        const auto& link = links[j];
        h.block(j * d, j * d, d, d) += link.A;
        h.block(next * d, next * d, d, d) += link.rightEndpoint();
        h.block(j * d, next * d, d, d) -= link.L;
        h.block(next * d, j * d, d, d) -= link.L.transpose();
    }
    return h;
}
int main()
try {
    std::vector<gaussian::Segment> links(3);
    for (auto& link: links) {
        link.A = M::Identity(2, 2);
        link.L = .01 * M::Identity(2, 2);
        link.logDetL = 2 * std::log(.01);
        link.duration = 1.;
    }
    links[0].A.diagonal() << -2., -.7;
    links[0].rightA = .4 * M::Identity(2, 2);
    links[1].A.diagonal() << 1., 2.;
    links[2].A.diagonal() << 3., 4.;
    links[2].rightA = .4 * M::Identity(2, 2);
    M normal = M::Zero(6, 1);
    normal(5, 0) = 1.;
    const M basis = M::Identity(6, 6).leftCols(5);
    std::size_t checks = 0;
    for (const bool positive: {false, true}) {
        auto original = links;
        if (positive)
            for (auto& link: original) {
                const M right = link.rightEndpoint();
                link.rightA = right;
                link.A.diagonal().array() += 4.;
            }
        const M h = dense(original), restricted = basis.transpose() * h * basis;
        const Eigen::SelfAdjointEigenSolver<M> before(restricted);
        if ((before.eigenvalues().array() < 0).count() != (positive ? 0 : 2))
            throw std::runtime_error(
                "Independent fixture inertia is incorrect");
        const auto result = indexOneArcKernel(original, normal);
        const M shifted = dense(result.segments);
        if ((shifted - h - result.shift * M::Identity(6, 6)).norm() > 1e-12)
            throw std::runtime_error(
                "The kernel shift changes an implicit endpoint twice");
        const Eigen::SelfAdjointEigenSolver<M> after(basis.transpose() *
                                                     shifted * basis);
        if (after.info() != Eigen::Success ||
            (after.eigenvalues().array() < 0).count() != 1 ||
            (positive ? result.shift >= 0 : result.shift <= 0))
            throw std::runtime_error(
                "The shifted search kernel has the wrong index or shift sign");
        ArcTailEvaluation state;
        state.fluctuationSegments = result.segments;
        const V gradient = V::LinSpaced(6, .1, .6);
        std::vector<M> normals(3, M::Zero(2, 1));
        for (Eigen::Index j = 0; j < 3; ++j) {
            state.gradient.push_back(gradient.segment(2 * j, 2));
            normals[j] = normal.middleRows(2 * j, 2);
        }
        const V correction = V::Constant(1, .23);
        const auto step = solveFixedTimeArcNewton(state, normals, correction);
        M kkt = M::Zero(7, 7);
        kkt.topLeftCorner(6, 6) = shifted;
        kkt.topRightCorner(6, 1) = normal;
        kkt.bottomLeftCorner(1, 6) = normal.transpose();
        V rhs(7);
        rhs.head(6) = -gradient;
        rhs[6] = correction[0];
        const V exact = kkt.fullPivLu().solve(rhs);
        V actual(6);
        for (Eigen::Index j = 0; j < 3; ++j)
            actual.segment(2 * j, 2) = step.displacement[j];
        if ((actual - exact.head(6)).norm() > 1e-10 ||
            step.relativeEquationResidual > 1e-10 ||
            step.constraintResidual > 1e-12)
            throw std::runtime_error(
                "The shifted kernel step disagrees with the independent dense "
                "constrained solve");
        std::cout << "original_negative=" << (positive ? 0 : 2)
                  << " shifted_negative=1 shift=" << result.shift
                  << " factorizations=" << result.factorizations << '\n';
        checks += 5;
    }
    if (!arcActionChangeAgrees(.9, 1., 2.) ||
        !arcActionChangeAgrees(-.9, -1., 2.) ||
        arcActionChangeAgrees(-1., 1., 2.) || arcActionChangeAgrees(0., 0., 2.))
        throw std::runtime_error(
            "Saddle model agreement loses the physical action-change sign");
    std::cout << "independent_kernel_and_saddle_agreement_checks=" << checks + 4
              << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
