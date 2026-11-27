// SPDX-License-Identifier: MIT
#include <Eigen/LU>
#include <iostream>

#include "gpr/quantum/ArcTailOptimizer.h"
#include "gpr/quantum/PositiveArcAction.h"
#include "gpr/quantum/ReflectionEvenBand.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
int main()
try {
    constexpr std::size_t n = 5, m = 2;
    constexpr Eigen::Index d = 2;
    const std::vector<double> weights{.1, .4, .4, .1};
    M well(2, 2);
    well << 1., .2, .2, 4.;
    const PositiveArcAction action(well, 50., .06465415129579072, weights,
                                   true);
    std::vector<V> q(5, V::Zero(2));
    q[0] << .01, .02;
    q[1] << .2, .03;
    q[2] << 1., .1;
    q[3] = q[1];
    q[4] = q[0];
    PathConstraints phase;
    phase.normals.assign(n, M::Zero(2, 1));
    phase.target = V::Zero(1);
    phase.normals[0] << .1, .2;
    phase.normals[1] << .3, -.1;
    phase.normals[3] = -phase.normals[1];
    phase.normals[4] = -phase.normals[0];
    validateReflectionEvenBand(q, weights, phase, 1e-10);
    auto values = [&](const auto& points) {
        std::vector<PotentialEvaluation> result;
        for (const auto& p: points) {
            const double x = p[0], y = p[1];
            V gradient = well * p;
            gradient[0] += -1.5 * x * x + .02 * x * y * y;
            gradient[1] += .02 * x * x * y;
            result.push_back(
                {.5 * p.dot(well * p) - .5 * x * x * x + .01 * x * x * y * y,
                 gradient});
        }
        return result;
    };
    std::vector<M> hessians;
    for (const auto& p: q) {
        M h = well;
        h(0, 0) += -3 * p[0] + .02 * p[1] * p[1];
        h(0, 1) += .04 * p[0] * p[1];
        h(1, 0) += .04 * p[0] * p[1];
        h(1, 1) += .02 * p[0] * p[0];
        hessians.push_back(h);
    }
    const auto evaluated = action.evaluate(q, values(q), 3., hessians);
    M full = M::Zero(n * d, n * d), reversal = M::Zero(n * d, n * d);
    for (std::size_t j = 0; j < n; ++j) {
        const auto k = (j + 1) % n;
        const auto& link = evaluated.fluctuationSegments[j];
        full.block(j * d, j * d, d, d) += link.A;
        full.block(k * d, k * d, d, d) += link.rightEndpoint();
        full.block(j * d, k * d, d, d) -= link.L;
        full.block(k * d, j * d, d, d) -= link.L.transpose();
        reversal.block(j * d, (n - 1 - j) * d, d, d).setIdentity();
    }
    M even = M::Zero(n * d, (m + 1) * d), odd = M::Zero(n * d, m * d);
    for (std::size_t j = 0; j < m; ++j) {
        even.block(j * d, j * d, d, d) = M::Identity(d, d) / std::sqrt(2.);
        even.block((n - 1 - j) * d, j * d, d, d) =
            M::Identity(d, d) / std::sqrt(2.);
        odd.block(j * d, j * d, d, d) = M::Identity(d, d) / std::sqrt(2.);
        odd.block((n - 1 - j) * d, j * d, d, d) =
            -M::Identity(d, d) / std::sqrt(2.);
    }
    even.block(m * d, m * d, d, d).setIdentity();
    M orthogonal(n * d, n * d);
    orthogonal << even, odd;
    const M plus = even.transpose() * full * even,
            minus = odd.transpose() * full * odd;
    const double commutator = (full * reversal - reversal * full).norm(),
                 cross = (even.transpose() * full * odd).norm();
    const double determinant =
        std::abs(full.determinant() -
                 plus.determinant() * minus.determinant()) /
        std::max(1., std::abs(full.determinant()));
    if ((orthogonal.transpose() * orthogonal - M::Identity(n * d, n * d))
                .norm() > 1e-12 ||
        commutator > 1e-11 || cross > 1e-11 || determinant > 1e-10)
        throw std::runtime_error(
            "Even and odd sectors do not reproduce the full fluctuation "
            "operator");
    V direction = V::LinSpaced((m + 1) * d, -.3, .4);
    direction.normalize();
    const V lifted = even * direction;
    auto left = q, right = q;
    const double h = 1e-5;
    for (std::size_t j = 0; j < n; ++j) {
        left[j] += h * lifted.segment(j * d, d);
        right[j] -= h * lifted.segment(j * d, d);
    }
    const auto a = action.evaluate(left, values(left), 3.),
               b = action.evaluate(right, values(right), 3.);
    V measured(n * d);
    for (std::size_t j = 0; j < n; ++j)
        measured.segment(j * d, d) = (a.gradient[j] - b.gradient[j]) / (2 * h);
    const double derivative =
        (even.transpose() * measured - plus * direction).norm();
    if (derivative > 1e-7)
        throw std::runtime_error(
            "Even fluctuation curvature disagrees with independent gradient "
            "differences");
    auto trial = q;
    trial[4][0] += .003;
    trial[3][1] -= .002;
    const auto before = trial;
    const double correction = reflectOutgoingBand(trial);
    for (std::size_t j = 0; j <= m; ++j)
        if ((trial[j] - before[j]).norm() != 0 ||
            (trial[j] - trial[n - 1 - j]).norm() != 0)
            throw std::runtime_error(
                "Outgoing reflection changes a retained native coordinate");
    bool refused = false;
    try {
        validateReflectionEvenBand(q, {.1, .3, .4, .2}, phase, 1e-10);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    if (!refused)
        throw std::runtime_error(
            "A nonpalindromic imaginary-time mesh is accepted");
    auto incompatible = phase;
    incompatible.normals[4](0, 0) += .01;
    refused = false;
    try {
        validateReflectionEvenBand(q, weights, incompatible, 1e-10);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    if (!refused)
        throw std::runtime_error("An incompatible phase section is accepted");
    std::cout << "full_fluctuation_dimension=" << n * d
              << " even_dimension=" << (m + 1) * d << " odd_dimension=" << m * d
              << " commutator_error=" << commutator
              << " parity_cross_error=" << cross
              << " determinant_relative_error=" << determinant
              << " derivative_error=" << derivative
              << " restored_return_leg=" << correction << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
