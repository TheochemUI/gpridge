// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <deque>
#include <limits>
#include <vector>

#include "../../../gpr/optimization/LBFGS.h"

TEST(LBFGSTest, EmptyHistory)
{
    gpr::optim::LBFGS lbfgs;

    gpr::FieldMatrixd F(1, 3);
    F(0, 0) = 1.0;
    F(0, 1) = 2.0;
    F(0, 2) = 3.0;

    gpr::LBFGSInfo info;
    info.deltaOrient.resize(0, 3);
    info.deltaF.resize(0, 3);

    Eigen::VectorXd z;
    lbfgs.execute(F, info, z);

    ASSERT_EQ(z.size(), 3);
    EXPECT_NEAR(z(0), -0.01, 1e-15);
    EXPECT_NEAR(z(1), -0.02, 1e-15);
    EXPECT_NEAR(z(2), -0.03, 1e-15);
}

TEST(LBFGSTest, DegenerateHistoryFallsBackToDefaultScale)
{
    gpr::optim::LBFGS lbfgs;

    gpr::FieldMatrixd F(1, 3);
    F(0, 0) = 1.0;
    F(0, 1) = -2.0;
    F(0, 2) = 3.0;

    gpr::LBFGSInfo info;
    info.deltaOrient.resize(1, 3);
    info.deltaF.resize(1, 3);
    info.deltaOrient << 1.0, 0.0, 0.0;
    info.deltaF.setZero();

    Eigen::VectorXd z;
    lbfgs.execute(F, info, z);

    ASSERT_EQ(z.size(), 3);
    EXPECT_NEAR(z(0), -0.01, 1e-15);
    EXPECT_NEAR(z(1), 0.02, 1e-15);
    EXPECT_NEAR(z(2), -0.03, 1e-15);
}

TEST(LBFGSTest, DescentDirection)
{
    gpr::optim::LBFGS lbfgs;

    gpr::FieldMatrixd F(1, 3);
    F(0, 0) = 1.0;
    F(0, 1) = -2.0;
    F(0, 2) = 0.5;

    // Build 3 rows of history with valid delta pairs.
    // For L-BFGS to work correctly, each (s, y) pair must satisfy s^T y > 0
    // where s = deltaOrient row and y = -deltaF row.
    gpr::LBFGSInfo info;
    info.deltaOrient.resize(3, 3);
    info.deltaF.resize(3, 3);

    // Pair 0: s = (0.1, 0.2, 0.3), deltaF = (-0.5, -1.0, -1.5)
    //   y = -deltaF = (0.5, 1.0, 1.5), s^T y = 0.05 + 0.2 + 0.45 = 0.7 > 0
    info.deltaOrient(0, 0) = 0.1;
    info.deltaOrient(0, 1) = 0.2;
    info.deltaOrient(0, 2) = 0.3;
    info.deltaF(0, 0) = -0.5;
    info.deltaF(0, 1) = -1.0;
    info.deltaF(0, 2) = -1.5;

    // Pair 1: s = (0.3, 0.1, 0.2), deltaF = (-0.6, -0.2, -0.4)
    //   y = (0.6, 0.2, 0.4), s^T y = 0.18 + 0.02 + 0.08 = 0.28 > 0
    info.deltaOrient(1, 0) = 0.3;
    info.deltaOrient(1, 1) = 0.1;
    info.deltaOrient(1, 2) = 0.2;
    info.deltaF(1, 0) = -0.6;
    info.deltaF(1, 1) = -0.2;
    info.deltaF(1, 2) = -0.4;

    // Pair 2: s = (0.2, 0.3, 0.1), deltaF = (-0.4, -0.6, -0.2)
    //   y = (0.4, 0.6, 0.2), s^T y = 0.08 + 0.18 + 0.02 = 0.28 > 0
    info.deltaOrient(2, 0) = 0.2;
    info.deltaOrient(2, 1) = 0.3;
    info.deltaOrient(2, 2) = 0.1;
    info.deltaF(2, 0) = -0.4;
    info.deltaF(2, 1) = -0.6;
    info.deltaF(2, 2) = -0.2;

    Eigen::VectorXd z;
    lbfgs.execute(F, info, z);

    ASSERT_EQ(z.size(), 3);

    // L-BFGS computes z = H * (-F) where H is the approximate inverse Hessian
    // (SPD). The result z should satisfy z dot F < 0 (descent direction),
    // since z ~ -H*F and F^T H F > 0 for any SPD H.
    Eigen::VectorXd F_vec =
        Eigen::Map<const Eigen::VectorXd>(F.data(), F.size());
    EXPECT_LT(z.dot(F_vec), 0.0);
}

// Index-order Nocedal-Wright 7.4, q starting at -g. Independent of
// twoLoopRecursion so a dropped pair cannot satisfy the comparison.
Eigen::VectorXd referenceTwoLoop(const std::deque<Eigen::VectorXd>& s_hist,
                                 const std::deque<Eigen::VectorXd>& y_hist,
                                 const std::deque<double>& rho_hist,
                                 const Eigen::VectorXd& force, double H0)
{
    const int m = static_cast<int>(s_hist.size());
    Eigen::VectorXd q = -force;
    std::vector<double> alpha(static_cast<std::size_t>(m));
    for (int i = m - 1; i >= 0; --i) {
        const auto k = static_cast<std::size_t>(i);
        alpha[k] = rho_hist[k] * s_hist[k].dot(q);
        q -= alpha[k] * y_hist[k];
    }
    Eigen::VectorXd z = H0 * q;
    for (int i = 0; i < m; ++i) {
        const auto k = static_cast<std::size_t>(i);
        const double beta = rho_hist[k] * y_hist[k].dot(z);
        z += s_hist[k] * (alpha[k] - beta);
    }
    return z;
}

TEST(LBFGSTest, WeakCurvaturePairStaysInTheTwoLoop)
{
    // s·y is positive and far below 1e-8 ||s|| ||y||. rgmin 0.6's
    // push_rho declines that pair. The reference recursion keeps it.
    Eigen::VectorXd s(4), y(4), force(4);
    s << 1.0, 0.0, 0.0, 0.0;
    y << 1.0e-12, 1.0, 0.0, 0.0;
    force << 0.2, -0.4, 0.1, 0.3;
    const double sy = s.dot(y);
    ASSERT_GT(sy, 0.0);
    ASSERT_LT(sy, 1.0e-8 * s.norm() * y.norm());
    const double rho = 1.0 / sy;
    const double H0 = sy / y.squaredNorm();
    std::deque<Eigen::VectorXd> s_hist{s}, y_hist{y};
    std::deque<double> rho_hist{rho};
    const Eigen::VectorXd direction =
        gpr::optim::twoLoopRecursion(s_hist, y_hist, rho_hist, force, H0);
    const Eigen::VectorXd reference =
        referenceTwoLoop(s_hist, y_hist, rho_hist, force, H0);
    const double scale = std::numeric_limits<double>::epsilon() *
                         direction.size() *
                         std::max(direction.norm(), reference.norm());
    EXPECT_LT((direction - reference).norm(), scale);
    EXPECT_GT((direction + H0 * force).norm(), scale);
}
