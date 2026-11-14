// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "gpr/auxiliary/InverseDistanceDescriptor.h"
#include "gpr/covariance_functions/SexpatCF.h"
#include "gpr/ml/gp/DescriptorMetric.h"
#include "gpr/ml/gp/PairLocalKernel.h"

namespace {

gpr::AtomsConfiguration twoAtoms()
{
    gpr::AtomsConfiguration conf;
    conf.atoms_mov.type.resize(1, 2);
    conf.atoms_mov.type.setZero();
    conf.pairtype.resize(1, 1);
    conf.pairtype(0, 0) = 0;
    conf.n_pt = 1;
    return conf;
}

gpr::Coord pairPositions()
{
    gpr::Coord x(2, 6);
    x.row(0) << 0.0, 0.0, 0.0, 1.4, 0.1, 0.0;
    x.row(1) << 0.05, 0.02, -0.01, 1.2, -0.05, 0.03;
    return x;
}

}  // namespace

TEST(DescriptorMetric, ActiveSubspaceFollowsTheObservedGradient)
{
    gpr::FeatureColumns frame;
    frame.ok = true;
    frame.q_left = Eigen::MatrixXd::Zero(2, 3);
    frame.j_left.assign(1, Eigen::MatrixXd::Zero(2, 3));
    frame.j_left[0].col(0).setOnes();
    Eigen::MatrixXd gradients(2, 1);
    gradients << 1.0, -2.0;
    const Eigen::MatrixXd basis = gpr::activeSubspaceBasis(frame, gradients, 1);
    ASSERT_EQ(basis.rows(), 3);
    ASSERT_EQ(basis.cols(), 1);
    EXPECT_NEAR(std::abs(basis(0, 0)), 1.0, 1e-8);
    EXPECT_NEAR(basis(1, 0), 0.0, 1e-8);
    EXPECT_NEAR(basis(2, 0), 0.0, 1e-8);
}

TEST(DescriptorMetric, QrRetractionIsOrthonormalWithPositiveDiagonal)
{
    Eigen::MatrixXd seed = Eigen::MatrixXd::Random(6, 2);
    const Eigen::MatrixXd U =
        gpr::stiefelRetract(seed, gpr::StiefelRetraction::Qr);
    const Eigen::MatrixXd gram = U.transpose() * U;
    EXPECT_NEAR((gram - Eigen::Matrix2d::Identity()).norm(), 0.0, 1e-12);
    const Eigen::MatrixXd factor = U.transpose() * seed;
    for (Eigen::Index row = 0; row < factor.rows(); ++row) {
        EXPECT_GT(factor(row, row), 0.0);
        for (Eigen::Index col = 0; col < row; ++col)
            EXPECT_NEAR(factor(row, col), 0.0, 1e-10);
    }
}

TEST(DescriptorMetric, PolarRetractionIsOrthonormal)
{
    const Eigen::MatrixXd U = gpr::stiefelRetract(Eigen::MatrixXd::Random(5, 3),
                                                  gpr::StiefelRetraction::Polar);
    EXPECT_NEAR((U.transpose() * U - Eigen::Matrix3d::Identity()).norm(), 0.0,
                1e-10);
}

TEST(DescriptorMetric, SpdRetractionsStayPositive)
{
    Eigen::MatrixXd S(2, 2);
    S << 1.5, 0.2, 0.2, 0.8;
    Eigen::MatrixXd tangent(2, 2);
    tangent << 0.3, -0.1, -0.1, 0.2;
    for (const auto geometry:
         {gpr::SpdGeometry::LogEuclidean, gpr::SpdGeometry::AffineInvariant}) {
        const Eigen::MatrixXd retracted = gpr::spdRetract(S, tangent, 0.4, geometry);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(retracted);
        EXPECT_GT(solver.eigenvalues().minCoeff(), 0.0);
    }
}

TEST(DescriptorMetric, ParallelTransportKeepsTheStiefelTangent)
{
    gpr::DescriptorMetricPoint point;
    point.U = gpr::stiefelRetract(Eigen::MatrixXd::Random(4, 2),
                                  gpr::StiefelRetraction::Qr);
    point.S = Eigen::Matrix2d::Identity();
    point.momentum_U = gpr::stiefelProject(point.U, Eigen::MatrixXd::Random(4, 2));
    point.momentum_S = Eigen::Matrix2d::Identity();
    const Eigen::MatrixXd U_new = gpr::stiefelRetract(
        point.U + 0.1 * point.momentum_U, gpr::StiefelRetraction::Qr);
    const Eigen::MatrixXd S_new =
        gpr::spdRetract(point.S, point.momentum_S, 0.1, gpr::SpdGeometry::AffineInvariant);
    gpr::parallelTransportMomentum(point, U_new, S_new,
                                   gpr::SpdGeometry::AffineInvariant);
    const Eigen::MatrixXd sym = point.U.transpose() * point.momentum_U;
    EXPECT_NEAR((sym + sym.transpose()).norm(), 0.0, 1e-10);
    EXPECT_NEAR((point.U.transpose() * point.U - Eigen::Matrix2d::Identity()).norm(),
                0.0, 1e-10);
}

TEST(DescriptorMetric, LowRankDifferentialMatchesFiniteDifferences)
{
    const int d = 4;
    const int n_coord = 3;
    Eigen::VectorXd q_left = Eigen::VectorXd::LinSpaced(d, 0.2, 1.1);
    Eigen::VectorXd q_right = Eigen::VectorXd::LinSpaced(d, -0.3, 0.7);
    Eigen::MatrixXd J_left = Eigen::MatrixXd::Random(d, n_coord);
    Eigen::MatrixXd J_right = Eigen::MatrixXd::Random(d, n_coord);
    Eigen::MatrixXd U =
        gpr::stiefelRetract(Eigen::MatrixXd::Random(d, 2), gpr::StiefelRetraction::Qr);
    Eigen::MatrixXd S(2, 2);
    S << 0.4, 0.05, 0.05, 0.2;
    double extra = 0.0;
    Eigen::VectorXd d1, d2;
    Eigen::MatrixXd d12;
    gpr::LowRankDifferentials grad;
    gpr::lowRankDifferentialsAt(q_left, q_right, J_left, J_right, U, S, n_coord,
                                extra, d1, d2, d12, grad);
    const double eps = 1e-6;
    Eigen::MatrixXd dU = gpr::stiefelProject(U, Eigen::MatrixXd::Random(d, 2));
    Eigen::MatrixXd dS(2, 2);
    dS << 0.02, -0.01, -0.01, 0.03;
    auto evaluate = [&](const Eigen::MatrixXd& U_at, const Eigen::MatrixXd& S_at,
                        double& e, Eigen::VectorXd& slope) {
        gpr::LowRankDifferentials unused;
        Eigen::VectorXd other;
        Eigen::MatrixXd mixed;
        gpr::lowRankDifferentialsAt(q_left, q_right, J_left, J_right, U_at, S_at,
                                    n_coord, e, slope, other, mixed, unused);
    };
    double e_plus = 0.0, e_minus = 0.0;
    Eigen::VectorXd slope_plus, slope_minus;
    evaluate(U + eps * dU, S + eps * dS, e_plus, slope_plus);
    evaluate(U - eps * dU, S - eps * dS, e_minus, slope_minus);
    const double predicted =
        (grad.grad_U_e.array() * dU.array()).sum() +
        (grad.grad_S_e.array() * dS.array()).sum();
    EXPECT_NEAR((e_plus - e_minus) / (2.0 * eps), predicted, 1e-6);
    for (int coord = 0; coord < n_coord; ++coord) {
        const double slope_predicted =
            (grad.grad_U_d1[static_cast<std::size_t>(coord)].array() * dU.array())
                .sum() +
            (grad.grad_S_d1[static_cast<std::size_t>(coord)].array() * dS.array())
                .sum();
        EXPECT_NEAR((slope_plus(coord) - slope_minus(coord)) / (2.0 * eps),
                    slope_predicted, 1e-5);
    }
}

TEST(DescriptorMetric, SexpatValueKernelMatchesTheLowRankFactor)
{
    gpr::SexpatCF kernel;
    kernel.setConfInfo(twoAtoms());
    kernel.setMagnSigma2(1.3);
    kernel.getLengthScaleRef().resize(1, 1);
    kernel.getLengthScaleRef()(0, 0) = 0.8;
    gpr::Coord positions = pairPositions();
    gpr::Coord copy = positions;
    gpr::FieldMatrixd plain;
    kernel.calculateCovarianceMatrix(positions, copy, plain);
    const auto features = gpr::descriptorFeatures(
        positions, positions, twoAtoms(), 0.0);
    ASSERT_TRUE(features.ok);
    Eigen::MatrixXd U =
        gpr::stiefelRetract(Eigen::MatrixXd::Ones(features.q_left.cols(), 1),
                            gpr::StiefelRetraction::Qr);
    Eigen::MatrixXd S(1, 1);
    S << 0.7;
    kernel.setLowRankMetric(U, S);
    gpr::FieldMatrixd with_metric;
    copy = positions;
    kernel.calculateCovarianceMatrix(positions, copy, with_metric);
    Eigen::MatrixXd extra;
    gpr::lowRankSquaredDistance(features, U, S, extra);
    for (Eigen::Index i = 0; i < plain.rows(); ++i) {
        for (Eigen::Index j = 0; j < plain.cols(); ++j) {
            const double expected = plain(i, j) * std::exp(-0.5 * extra(i, j));
            EXPECT_NEAR(with_metric(i, j), expected, 1e-10 * std::abs(expected));
        }
    }
    const double eps = 1e-6;
    Eigen::MatrixXd step = gpr::stiefelProject(U, Eigen::MatrixXd::Random(U.rows(), 1));
    kernel.setLowRankMetric(U + eps * step, S);
    gpr::FieldMatrixd shifted;
    copy = positions;
    kernel.calculateCovarianceMatrix(positions, copy, shifted);
    double extra_at = 0.0;
    Eigen::VectorXd d1, d2;
    Eigen::MatrixXd d12;
    gpr::LowRankDifferentials grad;
    Eigen::MatrixXd J_left(U.rows(), positions.cols());
    Eigen::MatrixXd J_right(U.rows(), positions.cols());
    for (Eigen::Index coord = 0; coord < positions.cols(); ++coord) {
        J_left.col(coord) =
            features.j_left[static_cast<std::size_t>(coord)].row(0).transpose();
        J_right.col(coord) =
            features.j_right[static_cast<std::size_t>(coord)].row(1).transpose();
    }
    gpr::lowRankDifferentialsAt(features.q_left.row(0).transpose(),
                                features.q_right.row(1).transpose(), J_left,
                                J_right, U, S, static_cast<int>(positions.cols()),
                                extra_at, d1, d2, d12, grad);
    const double predicted =
        with_metric(0, 1) * (-0.5) *
        (grad.grad_U_e.array() * step.array()).sum();
    EXPECT_NEAR((shifted(0, 1) - with_metric(0, 1)) / eps, predicted, 1e-5);
}

TEST(DescriptorMetric, OffAxisMetricBeatsArdOnLeaveOneOut)
{
    const int n = 12;
    Eigen::MatrixXd q(n, 3);
    Eigen::VectorXd y(n);
    for (int i = 0; i < n; ++i) {
        const double along = -1.0 + 2.0 * i / (n - 1);
        const double across = (i % 2 == 0) ? 1.5 : -1.5;
        q(i, 0) = (along + across) / std::sqrt(2.0);
        q(i, 1) = (along - across) / std::sqrt(2.0);
        q(i, 2) = 0.1 * i;
        y(i) = std::sin(2.5 * along);
    }
    auto kernel = [](const Eigen::MatrixXd& left, const Eigen::MatrixXd& right,
                     const Eigen::VectorXd& length, const Eigen::MatrixXd& U,
                     const Eigen::MatrixXd& S) {
        Eigen::MatrixXd K(left.rows(), right.rows());
        for (Eigen::Index i = 0; i < left.rows(); ++i) {
            for (Eigen::Index j = 0; j < right.rows(); ++j) {
                const Eigen::VectorXd delta = left.row(i) - right.row(j);
                double quad = 0.0;
                for (Eigen::Index f = 0; f < delta.size(); ++f)
                    quad += delta(f) * delta(f) / (length(f) * length(f));
                if (U.size() > 0 && S.size() > 0) {
                    const Eigen::VectorXd z = U.transpose() * delta;
                    quad += z.dot(S * z);
                }
                K(i, j) = std::exp(-0.5 * quad);
            }
        }
        return K;
    };
    auto loo = [](const Eigen::MatrixXd& K, const Eigen::VectorXd& target) {
        double error = 0.0;
        for (Eigen::Index held = 0; held < target.size(); ++held) {
            std::vector<Eigen::Index> keep;
            for (Eigen::Index row = 0; row < target.size(); ++row)
                if (row != held) keep.push_back(row);
            Eigen::MatrixXd train(keep.size(), keep.size());
            Eigen::VectorXd y_train(keep.size());
            Eigen::VectorXd cross(keep.size());
            for (Eigen::Index a = 0; a < static_cast<Eigen::Index>(keep.size());
                 ++a) {
                y_train(a) = target(keep[static_cast<std::size_t>(a)]);
                cross(a) = K(keep[static_cast<std::size_t>(a)], held);
                for (Eigen::Index b = 0; b < static_cast<Eigen::Index>(keep.size());
                     ++b) {
                    train(a, b) = K(keep[static_cast<std::size_t>(a)],
                                    keep[static_cast<std::size_t>(b)]);
                }
            }
            train.diagonal().array() += 1e-6;
            const Eigen::VectorXd alpha = train.ldlt().solve(y_train);
            error += std::pow(cross.dot(alpha) - target(held), 2);
        }
        return error;
    };
    Eigen::VectorXd ard = Eigen::VectorXd::Constant(3, 1.0);
    double best_ard = loo(kernel(q, q, ard, {}, {}), y);
    for (double scale: {0.3, 0.6, 1.0, 1.6, 2.5, 4.0}) {
        Eigen::VectorXd trial = Eigen::VectorXd::Constant(3, scale);
        best_ard = std::min(best_ard, loo(kernel(q, q, trial, {}, {}), y));
    }
    Eigen::MatrixXd U(3, 1);
    U << 1.0 / std::sqrt(2.0), 1.0 / std::sqrt(2.0), 0.0;
    Eigen::MatrixXd S(1, 1);
    S << 4.0;
    Eigen::VectorXd metric_length = Eigen::VectorXd::Constant(3, 4.0);
    const double metric_error = loo(kernel(q, q, metric_length, U, S), y);
    EXPECT_LT(metric_error, best_ard);
}

TEST(DescriptorMetric, CompletionGateRejectsAnObservedBlockChange)
{
    Eigen::MatrixXd exact(2, 2);
    exact << 1.0, 0.2, 0.2, 1.0;
    Eigen::MatrixXd bad = exact;
    bad(0, 1) = bad(1, 0) = 0.9;
    Eigen::VectorXd y(2);
    y << 0.3, -0.1;
    Eigen::MatrixXd cross(2, 1);
    cross << 0.4, 0.1;
    EXPECT_TRUE(gpr::lowRankCompletionPreservesPrediction(
        exact, y, cross, exact, exact, 1e-6, 1e-8));
    EXPECT_FALSE(gpr::lowRankCompletionPreservesPrediction(
        exact, y, cross, exact, bad, 1e-6, 1e-8));
}

TEST(DescriptorMetric, BackfillUsesThePosteriorAndTheLowRankMarginal)
{
    Eigen::VectorXd length(2);
    length << 1.0, 0.2;
    Eigen::VectorXd variance(2);
    variance << 0.01, 4.0;
    std::vector<int> types = {0, 1, 1};
    Eigen::MatrixXd U(3, 1);
    U << 0.0, 1.0, 0.0;
    Eigen::MatrixXd S(1, 1);
    S << 3.0;
    gpr::backfillLengthScales(length, variance, types, U, S);
    EXPECT_NEAR(length(0), 1.0, 1e-12);
    EXPECT_GT(length(1), 0.2);
}

TEST(DescriptorMetric, BackfillWritesTheLiveLengthScales)
{
    gpr::SexpatCF kernel;
    kernel.setConfInfo(twoAtoms());
    kernel.getLengthScaleRef().resize(1, 2);
    Eigen::VectorXd parameters(3);
    parameters << 0.0, std::log(1.0), std::log(0.2);
    kernel.setParameters(parameters);
    EXPECT_NEAR(kernel.getLengthScaleRef()(0), 1.0, 1e-12);
    EXPECT_NEAR(kernel.getLengthScaleRef()(1), 0.2, 1e-12);
    Eigen::VectorXd length(2);
    length << kernel.getLengthScaleRef()(0), kernel.getLengthScaleRef()(1);
    Eigen::VectorXd variance(2);
    variance << 0.01, 4.0;
    Eigen::MatrixXd U(3, 1);
    U << 0.0, 1.0, 0.0;
    Eigen::MatrixXd S(1, 1);
    S << 3.0;
    gpr::backfillLengthScales(length, variance, {0, 1, 1}, U, S);
    EXPECT_NEAR(kernel.getLengthScaleRef()(1), 0.2, 1e-12);
    parameters(1) = std::log(length(0));
    parameters(2) = std::log(length(1));
    kernel.setParameters(parameters);
    EXPECT_NEAR(kernel.getLengthScaleRef()(0), length(0), 1e-12);
    EXPECT_NEAR(kernel.getLengthScaleRef()(1), length(1), 1e-12);
    EXPECT_GT(length(1), 0.2);
}

TEST(DescriptorMetric, OffDiagonalMetricChangesTheProductionPosterior)
{
    gpr::pairlocal::Geometry train;
    ASSERT_TRUE(gpr::pairlocal::buildGeometry(twoAtoms(), pairPositions(), train,
                                              0.0));
    gpr::Coord query(1, pairPositions().cols());
    query.row(0) << 0.02, -0.03, 0.01, 1.05, 0.2, -0.04;
    gpr::pairlocal::Geometry query_geometry;
    ASSERT_TRUE(gpr::pairlocal::buildGeometry(twoAtoms(), query, query_geometry,
                                              0.0));
    Eigen::VectorXd theta(2);
    theta << 0.0, std::log(0.7);
    const gpr::pairlocal::Weights weights =
        gpr::pairlocal::weightsFromLogParameters(theta, train.n_pt);
    ASSERT_TRUE(weights.valid);
    const Eigen::Index tile = train.dof + 1;
    const Eigen::Index n = train.n_conf * tile;
    auto assemble = [&](const Eigen::MatrixXd* U, const Eigen::MatrixXd* S,
                        Eigen::MatrixXd& joint, Eigen::VectorXd& cross) {
        gpr::pairlocal::TileEvaluator evaluator(train, weights);
        if (U != nullptr) evaluator.adoptMetric(U, S);
        joint.setZero(n, n);
        Eigen::MatrixXd block;
        for (Eigen::Index i = 0; i < train.n_conf; ++i) {
            for (Eigen::Index j = 0; j < train.n_conf; ++j) {
                evaluator.prepare(i, j);
                evaluator.tile(0, block);
                for (Eigen::Index c = 0; c < tile; ++c)
                    for (Eigen::Index cc = 0; cc < tile; ++cc)
                        joint(c * train.n_conf + i, cc * train.n_conf + j) =
                            block(c, cc);
            }
        }
        joint.diagonal().array() += 1e-8;
        gpr::pairlocal::TileEvaluator cross_tile(query_geometry, train, weights);
        if (U != nullptr) cross_tile.adoptMetric(U, S);
        cross.setZero(n);
        cross_tile.prepare(0, 0);
        cross_tile.tile(0, block);
        for (Eigen::Index c = 0; c < tile; ++c)
            cross(c * train.n_conf + 0) = block(0, c);
        cross_tile.prepare(0, 1);
        cross_tile.tile(0, block);
        for (Eigen::Index c = 0; c < tile; ++c)
            cross(c * train.n_conf + 1) = block(0, c);
    };
    Eigen::VectorXd y = Eigen::VectorXd::Zero(n);
    y(0) = 0.4;
    y(1) = -0.3;
    Eigen::MatrixXd plain_joint, metric_joint;
    Eigen::VectorXd plain_cross, metric_cross;
    assemble(nullptr, nullptr, plain_joint, plain_cross);
    Eigen::MatrixXd U(train.pairs.size(), 1);
    U.setZero();
    U(0, 0) = 1.0;
    Eigen::MatrixXd S(1, 1);
    S << 4.0;
    assemble(&U, &S, metric_joint, metric_cross);
    const double plain_mean =
        plain_cross.dot(plain_joint.ldlt().solve(y));
    const double metric_mean =
        metric_cross.dot(metric_joint.ldlt().solve(y));
    EXPECT_GT(std::abs(metric_mean - plain_mean), 1e-8);

    gpr::pairlocal::TileEvaluator check(train, weights);
    check.adoptMetric(&U, &S);
    check.prepare(0, 1);
    Eigen::MatrixXd weight =
        Eigen::MatrixXd::Random(tile, static_cast<Eigen::Index>(tile));
    weight = 0.5 * (weight + weight.transpose());
    Eigen::MatrixXd gU = Eigen::MatrixXd::Zero(U.rows(), U.cols());
    Eigen::MatrixXd gS = Eigen::MatrixXd::Zero(1, 1);
    check.accumulateMetricDerivative(weight, gU, gS);
    const double eps = 1e-6;
    const double direction = 0.3;
    auto contracted = [&](const Eigen::MatrixXd& U_at, double S_at) {
        Eigen::MatrixXd trial_S(1, 1);
        trial_S << S_at;
        gpr::pairlocal::TileEvaluator trial(train, weights);
        trial.adoptMetric(&U_at, &trial_S);
        trial.prepare(0, 1);
        Eigen::MatrixXd block;
        trial.tile(0, block);
        return (weight.array() * block.array()).sum();
    };
    const double scale_fd =
        (contracted(U, S(0, 0) + eps) - contracted(U, S(0, 0) - eps)) /
        (2.0 * eps);
    EXPECT_NEAR(gS(0, 0), scale_fd, 1e-5);
    Eigen::MatrixXd step = Eigen::MatrixXd::Zero(U.rows(), 1);
    step(0, 0) = direction;
    const double frame_fd =
        (contracted(U + eps * step, S(0, 0)) -
         contracted(U - eps * step, S(0, 0))) /
        (2.0 * eps);
    EXPECT_NEAR((gU.array() * step.array()).sum(), frame_fd, 1e-5);
}
