// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>

#include "gpr/irc/IRCTubeKernel.h"

using Eigen::MatrixXd;
using Eigen::VectorXd;
using gpr::irc::IRCTubeKernel;

namespace {

TEST(IRCTubeKernel, DensePosteriorAndPositiveNoise)
{
    MatrixXd Q(4, 3), G(4, 3);
    Q << -0.7, 0.1, 0.2, -0.4, -0.2, 0.01, -0.4, -0.2, 0.01, 0.0, 0.0, 0.0;
    G << 0.2, 0.3, -0.1, 0.4, 0.5, 0.2, 0.3, 0.1, 0.1, 0.0, 0.0, 0.0;
    VectorXd E(4), t(3), q(3);
    E << 0.2, 0.1, 0.11, 0.0;
    t << 1.0, 2.0, 3.0;
    t.normalize();
    q << 0.2, -0.1, 0.05;
    const double noise = 0.05;

    IRCTubeKernel model(Q, E, G, t, noise);
    MatrixXd K(16, 16), C(4, 16);
    VectorXd y(16);
    for (int i = 0; i < 4; ++i) {
        y(i * 4) = E(i);
        y.segment(i * 4 + 1, 3) = G.row(i).transpose();
        C.middleCols(i * 4, 4) =
            IRCTubeKernel::jointBlock(q, Q.row(i).transpose(), t);
        for (int j = 0; j < 4; ++j) {
            K.block(i * 4, j * 4, 4, 4) = IRCTubeKernel::jointBlock(
                Q.row(i).transpose(), Q.row(j).transpose(), t);
        }
    }
    EXPECT_LT((K - K.transpose()).norm(), 1e-12);
    K.diagonal().array() += noise * noise;
    Eigen::SelfAdjointEigenSolver<MatrixXd> eig(K);
    EXPECT_GE(eig.eigenvalues().minCoeff(), noise * noise - 1e-12);

    const VectorXd ref = C * K.llt().solve(y);
    const auto [e, g] = model.evaluate(q);
    EXPECT_NEAR(e, ref(0), 1e-12);
    EXPECT_LT((g - ref.tail(3)).norm(), 1e-12);

    const auto [anchor_e, anchor_g] = model.evaluate(VectorXd::Zero(3));
    EXPECT_NEAR(anchor_e, 0.0, 1e-12);
    EXPECT_LT(anchor_g.norm(), 1e-12);

    const double h = 1e-5;
    const VectorXd fd =
        (model.evaluate(h * t).second - model.evaluate(-h * t).second) /
        (2.0 * h);
    EXPECT_LT((fd - model.hess0(t)).norm(), 1e-7);
    EXPECT_LT((model.hess0() * t - model.hess0(t)).norm(), 1e-12);
}

TEST(IRCTubeKernel, DistinctAbscissasLatentSPD)
{
    const VectorXd t = VectorXd::Unit(3, 0);
    MatrixXd Q(4, 3);
    Q << -0.8, 0.1, 0.2, -0.3, -0.2, 0.01, 0.4, -0.2, 0.01, 0.9, 0.0, 0.0;
    MatrixXd K(16, 16);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            K.block(i * 4, j * 4, 4, 4) = IRCTubeKernel::jointBlock(
                Q.row(i).transpose(), Q.row(j).transpose(), t);
        }
    }
    Eigen::SelfAdjointEigenSolver<MatrixXd> eig(K);
    EXPECT_GT(eig.eigenvalues().minCoeff(), 0.0);
}

TEST(IRCTubeKernel, RejectInvalidNoise)
{
    const MatrixXd Q = MatrixXd::Ones(2, 3);
    const MatrixXd G = Q;
    const VectorXd E = VectorXd::Zero(2);
    const VectorXd t = VectorXd::Unit(3, 0);
    EXPECT_THROW(IRCTubeKernel(Q, E, G, t, 0.0), std::invalid_argument);
    EXPECT_THROW(IRCTubeKernel(Q, E, G, t, -1.0), std::invalid_argument);
}

TEST(IRCTubeKernel, RigidFrameCovariance)
{
    const VectorXd t = VectorXd::Unit(3, 0);
    VectorXd q(3), r(3);
    q << 0.5, 0.8, 0.1;
    r << -0.1, 0.2, 0.3;
    MatrixXd R(3, 3);
    R << 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0;
    MatrixXd T = MatrixXd::Identity(4, 4);
    T.bottomRightCorner(3, 3) = R;
    const MatrixXd before = IRCTubeKernel::jointBlock(q, r, t);
    const MatrixXd after = IRCTubeKernel::jointBlock(R * q, R * r, R * t);
    EXPECT_LT((after - T * before * T.transpose()).norm(), 1e-12);
}

}  // namespace
