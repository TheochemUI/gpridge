// SPDX-License-Identifier: MIT
#include <Eigen/LU>
#include <Eigen/QR>
#include <cmath>
#include <iostream>
#include <stdexcept>

#include "gpr/quantum/TwistedConstraintNewton.h"

namespace {
using M = Eigen::MatrixXd;
using V = Eigen::VectorXd;
int checks = 0;
void require(bool ok, const char *message)
{
    ++checks;
    if (!ok) throw std::runtime_error(message);
}
void compare(std::size_t n, int k, bool singular, bool nontrivialTwist)
{
    const int d = 3, total = n * d;
    const double coupling = .7;
    M twist = M::Identity(d, d);
    if (nontrivialTwist) {
        twist(0, 0) = twist(1, 1) = std::cos(.53);
        twist(0, 1) = -std::sin(.53);
        twist(1, 0) = std::sin(.53);
    }
    M raw(total, k);
    for (int row = 0; row < total; ++row)
        for (int col = 0; col < k; ++col)
            raw(row, col) = singular ? (row % d == col ? 1. : 0.)
                                     : std::sin(.31 + row * .71 + col * .47) +
                                           (row == col ? 1. : 0.);
    Eigen::HouseholderQR<M> qr(raw);
    M q = qr.householderQ() * M::Identity(total, k);
    if (singular) {
        // Mix null directions: every constraint overlaps several physical null
        // modes.
        M mix = M::Identity(k, k);
        mix(0, 0) = mix(1, 1) = std::cos(.39);
        mix(0, 1) = -std::sin(.39);
        mix(1, 0) = std::sin(.39);
        q = q * mix;
    }
    std::vector<M> diagonal, normals;
    std::vector<V> gradient;
    M full = M::Zero(total + k, total + k);
    V right(total + k), correction(k);
    for (int a = 0; a < k; ++a)
        correction[a] = .03 * (a + 1);
    for (std::size_t j = 0; j < n; ++j) {
        M block = 2 * coupling * M::Identity(d, d);
        if (!singular) {
            V a(d);
            a << .4 + j * .1, .7, -.2;
            block += a * a.transpose() + .6 * M::Identity(d, d);
        } else if (k == 2)
            block(2, 2) += .8;
        diagonal.push_back(block);
        normals.push_back(q.middleRows(j * d, d));
        V g(d);
        for (int a = 0; a < d; ++a)
            g[a] = std::cos(.7 + j + a * .3);
        gradient.push_back(g);
        right.segment(j * d, d) = -g;
        full.block(j * d, j * d, d, d) += block;
        M left = M::Zero(d, total), next = M::Zero(d, total);
        left.block(0, j * d, d, d) = M::Identity(d, d);
        if (j + 1 < n)
            next.block(0, (j + 1) * d, d, d) = M::Identity(d, d);
        else
            next.leftCols(d) = twist;
        full.topLeftCorner(total, total) -=
            coupling * (left.transpose() * next + next.transpose() * left);
    }
    full.topRightCorner(total, k) = q;
    full.bottomLeftCorner(k, total) = q.transpose();
    right.tail(k) = correction;
    Eigen::FullPivLU<M> oracle(full);
    require(oracle.isInvertible(), "Independent dense KKT is invertible");
    const V expected = oracle.solve(right);
    const auto solved = gpr::quantum::solveTwistedConstraints(
        diagonal, gradient, normals, coupling, twist, correction);
    require(solved.invertible, "Cyclic constraint solve is invertible");
    for (std::size_t j = 0; j < n; ++j)
        require((solved.displacement[j] - expected.segment(j * d, d)).norm() <
                    3e-11,
                "Dense displacement agreement");
    require((solved.multipliers - expected.tail(k)).norm() < 3e-11,
            "Dense multiplier agreement");
    require(solved.relativeResidual < 3e-12,
            "Original physical equation residual");
    require(solved.constraintResidual < 3e-12,
            "All original constraint residuals");
    if (singular)
        require(!Eigen::FullPivLU<M>(full.topLeftCorner(total, total))
                     .isInvertible(),
                "Physical Hessian is genuinely singular");
    normals[0].col(0) *= 2;
    bool rejected = false;
    try {
        gpr::quantum::solveTwistedConstraints(diagonal, gradient, normals,
                                              coupling, twist, correction);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "Nonorthonormal constraints are rejected");
}
}  // namespace
int main()
{
    try {
        for (std::size_t n: {1, 2, 6})
            for (int k: {2, 3}) {
                compare(n, k, false, true);
                compare(n, k, true, false);
            }
        std::cout << checks
                  << " independent multi-constraint cyclic checks passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
