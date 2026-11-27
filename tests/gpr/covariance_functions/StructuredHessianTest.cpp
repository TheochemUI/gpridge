// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

#include "../../../gpr/auxiliary/InternalCoordinates.h"
#include "../../../gpr/auxiliary/InverseDistanceDescriptor.h"
#include "../../../gpr/auxiliary/MinImage.h"
#include "../../../gpr/covariance_functions/KernelOperator.h"
#include "../../../gpr/covariance_functions/Matern52.h"
#include "../../../gpr/covariance_functions/SexpatCF.h"
#include "../../../gpr/ml/GaussianProcessRegression.h"

namespace {

class KernelWithoutMeanHessian final : public gpr::KernelOperator {
public:
    Eigen::MatrixXd covarianceBlock(const Eigen::MatrixXd& left_positions,
                                    const Eigen::MatrixXd& right_positions,
                                    Eigen::Index, Eigen::Index) const override
    {
        return Eigen::MatrixXd::Zero(left_positions.rows(),
                                     right_positions.rows());
    }
};

gpr::AtomsConfiguration makeSystemConfig(bool with_frozen, bool periodic,
                                         double pair_cutoff = 0.0)
{
    gpr::AtomsConfiguration conf;
    conf.atoms_mov.type.resize(1, 3);
    conf.atoms_mov.type.setZero();
    conf.atoms_mov.positions.resize(1, 9);
    conf.atoms_mov.positions << 0.0, 0.0, 0.0, 1.2, 0.1, -0.1, -0.1, 1.3, 0.2;
    if (with_frozen) {
        conf.atoms_froz_active.positions.resize(1, 6);
        conf.atoms_froz_active.positions << -2.5, 0.3, -0.2, 2.7, -0.4, 0.5;
        conf.atoms_froz_active.type.resize(1, 2);
        conf.atoms_froz_active.type.setConstant(1);
        conf.pairtype.resize(2, 2);
        conf.pairtype << 0, 1, 1, EMPTY;
        conf.n_pt = 2;
    } else {
        conf.atoms_froz_active.positions.resize(0, 0);
        conf.atoms_froz_active.type.resize(0, 0);
        conf.pairtype.resize(1, 1);
        conf.pairtype << 0;
        conf.n_pt = 1;
    }
    if (periodic) {
        conf.cell[0] = 9.0;
        conf.cell[3] = 1.2;
        conf.cell[4] = 8.5;
        conf.cell[6] = 0.6;
        conf.cell[7] = 0.8;
        conf.cell[8] = 9.2;
    }
    conf.pair_cutoff = pair_cutoff;
    return conf;
}

std::pair<double, Eigen::VectorXd> pairPotential(
    const Eigen::VectorXd& x, const gpr::AtomsConfiguration& conf)
{
    const Eigen::Index n_mov = conf.atoms_mov.type.size();
    const Eigen::Index n_fro = conf.atoms_froz_active.type.size();
    const gpr::geometry::PairBox box(conf.cell);
    double energy = 0.0;
    Eigen::VectorXd grad = Eigen::VectorXd::Zero(3 * n_mov);
    for (Eigen::Index j = 0; j < n_mov; ++j) {
        const Eigen::Vector3d xj = x.segment<3>(3 * j);
        for (Eigen::Index i = j + 1; i < n_mov; ++i) {
            const Eigen::Vector3d xi = x.segment<3>(3 * i);
            const Eigen::Vector3d delta = box.displacement(xi, xj);
            const double r = delta.norm();
            const double inv = 1.0 / r;
            energy += inv * inv - 0.5 * inv;
            const double dEdr_over_r =
                (-2.0 * inv * inv * inv + 0.5 * inv * inv) * inv;
            grad.segment<3>(3 * j) += dEdr_over_r * delta;
            grad.segment<3>(3 * i) -= dEdr_over_r * delta;
        }
        for (Eigen::Index f = 0; f < n_fro; ++f) {
            const Eigen::Vector3d xf(
                conf.atoms_froz_active.positions(0, 3 * f + 0),
                conf.atoms_froz_active.positions(0, 3 * f + 1),
                conf.atoms_froz_active.positions(0, 3 * f + 2));
            const Eigen::Vector3d delta = box.displacement(xf, xj);
            const double r = delta.norm();
            const double inv = 1.0 / r;
            energy += 0.7 * inv;
            grad.segment<3>(3 * j) -= (0.7 * inv * inv * inv) * delta;
        }
    }
    return {energy, grad};
}

gpr::Observation makeTrainingSet(const gpr::AtomsConfiguration& conf)
{
    const Eigen::Index dof = conf.atoms_mov.positions.cols();
    const Eigen::Index n = 5;
    gpr::Observation obs;
    obs.R.resize(n, dof);
    obs.E.resize(n, 1);
    obs.G.resize(n, dof);
    const Eigen::VectorXd base = conf.atoms_mov.positions.row(0).transpose();
    for (Eigen::Index i = 0; i < n; ++i) {
        Eigen::VectorXd x = base;
        for (Eigen::Index d = 0; d < dof; ++d) {
            x(d) += 0.04 * static_cast<double>(i - 2) *
                    std::cos(static_cast<double>((i + 1) * (d + 1)));
        }
        const auto [e, g] = pairPotential(x, conf);
        obs.R.row(i) = x.transpose();
        obs.E(i, 0) = e;
        obs.G.row(i) = g.transpose();
    }
    return obs;
}

struct SexpatHessianPaths {
    Eigen::MatrixXd from_vector, block, matrix;
};

// A near-duplicate pair, dx apart, with opposite Hermite coefficients of
// size W: the mean Hessian is of size W * dx, built from terms of size W.
// The vector action always contracts in long double, so it is the reference.
SexpatHessianPaths cancellingPairHessianPaths(bool with_frozen, double W,
                                              double dx)
{
    const auto conf = makeSystemConfig(with_frozen, /*periodic=*/false);
    const Eigen::Index dof = conf.atoms_mov.positions.cols();
    auto primitive = std::make_shared<gpr::SexpatCF>();
    primitive->setMagnSigma2(1.5);
    primitive->getLengthScaleRef().resize(1, conf.n_pt);
    primitive->getLengthScaleRef().setConstant(0.9);
    primitive->setConfInfo(conf);
    gpr::Sexpat op(primitive);

    const Eigen::Index n = 2;
    const Eigen::VectorXd base = conf.atoms_mov.positions.row(0).transpose();
    Eigen::VectorXd offset(dof);
    for (Eigen::Index d = 0; d < dof; ++d)
        offset(d) = std::sin(1.7 * static_cast<double>(d) + 0.3);
    gpr::Coord training(n, dof);
    training.row(0) = base.transpose();
    training.row(1) = (base + dx * offset).transpose();
    Eigen::VectorXd weights(n * (dof + 1));
    for (Eigen::Index k = 0; k <= dof; ++k) {
        const double c = std::cos(2.3 * static_cast<double>(k) + 0.1);
        weights(k * n) = W * c;
        weights(k * n + 1) = -W * c;
    }
    Eigen::VectorXd query = base;
    query(1) += 0.3;
    query(5) -= 0.21;

    SexpatHessianPaths paths;
    const auto vec_action = op.prepareMeanHessian(training, weights)(query);
    const auto block_action =
        op.prepareMeanHessianBlock(training, weights)(query);
    const auto mat_fn = op.prepareMeanHessianMatrix(training, weights);
    EXPECT_TRUE(static_cast<bool>(vec_action));
    EXPECT_TRUE(static_cast<bool>(block_action));
    EXPECT_TRUE(static_cast<bool>(mat_fn));
    if (!vec_action || !block_action || !mat_fn) return paths;
    paths.from_vector.resize(dof, dof);
    for (Eigen::Index j = 0; j < dof; ++j) {
        Eigen::VectorXd col;
        EXPECT_TRUE(vec_action(Eigen::VectorXd::Unit(dof, j), col));
        paths.from_vector.col(j) = col;
    }
    EXPECT_TRUE(block_action(Eigen::MatrixXd::Identity(dof, dof), paths.block));
    EXPECT_EQ(mat_fn(query, paths.matrix),
              gpr::KernelOperator::MeanHessianStatus::Computed);
    return paths;
}

Eigen::MatrixXd finiteDifferenceHessian(gpr::GaussianProcessRegression& gp,
                                        const gpr::Coord& query, double step)
{
    const Eigen::Index dof = query.cols();
    Eigen::MatrixXd H(dof, dof);
    for (Eigen::Index j = 0; j < dof; ++j) {
        gpr::Observation stencil;
        stencil.R.resize(4, dof);
        constexpr double shifts[] = {-2.0, -1.0, 1.0, 2.0};
        for (int s = 0; s < 4; ++s) {
            stencil.R.row(s) = query.row(0);
            stencil.R(s, j) += shifts[s] * step;
        }
        gp.calculatePotentialDispatched(stencil);
        H.col(j) = (8.0 * (stencil.G.row(2) - stencil.G.row(1)) -
                    (stencil.G.row(3) - stencil.G.row(0)))
                       .transpose() /
                   (12.0 * step);
    }
    return H;
}

TEST(StructuredHessianTest, SexpatBlockAndMatrixMatchVectorAction)
{
    struct Case {
        bool with_frozen;
        bool periodic;
        double cutoff;
    };
    for (const Case& c: std::vector<Case>{{false, false, 0.0},
                                          {true, false, 0.0},
                                          {true, true, 0.0},
                                          {true, false, 4.0}}) {
        const auto conf = makeSystemConfig(c.with_frozen, c.periodic, c.cutoff);
        const auto obs = makeTrainingSet(conf);
        const Eigen::Index n = obs.R.rows();
        const Eigen::Index dof = obs.R.cols();

        auto primitive = std::make_shared<gpr::SexpatCF>();
        primitive->setMagnSigma2(1.5);
        primitive->getLengthScaleRef().resize(1, conf.n_pt);
        for (Eigen::Index p = 0; p < conf.n_pt; ++p)
            primitive->getLengthScaleRef()(0, p) =
                0.75 + 0.3 * static_cast<double>(p);
        primitive->setConfInfo(conf);

        gpr::Sexpat op(primitive);
        Eigen::VectorXd weights(n * (dof + 1));
        for (Eigen::Index k = 0; k < weights.size(); ++k)
            weights(k) = 0.2 * std::sin(0.37 * static_cast<double>(k + 1));

        Eigen::VectorXd query = conf.atoms_mov.positions.row(0).transpose();
        query(0) += 0.025;
        query(4) -= 0.018;
        query(7) += 0.031;

        const auto vec_action = op.prepareMeanHessian(obs.R, weights)(query);
        const auto block_action =
            op.prepareMeanHessianBlock(obs.R, weights)(query);
        const auto mat_fn = op.prepareMeanHessianMatrix(obs.R, weights);
        ASSERT_TRUE(static_cast<bool>(vec_action));
        ASSERT_TRUE(static_cast<bool>(block_action));
        ASSERT_TRUE(static_cast<bool>(mat_fn));

        Eigen::MatrixXd H_from_vec(dof, dof);
        for (Eigen::Index j = 0; j < dof; ++j) {
            Eigen::VectorXd col;
            ASSERT_TRUE(vec_action(Eigen::VectorXd::Unit(dof, j), col));
            H_from_vec.col(j) = col;
        }
        Eigen::MatrixXd H_direct;
        ASSERT_EQ(mat_fn(query, H_direct),
                  gpr::KernelOperator::MeanHessianStatus::Computed);
        EXPECT_NEAR((H_direct - H_direct.transpose()).norm(), 0.0, 1.0e-12);
        EXPECT_NEAR((H_direct - H_from_vec).norm(), 0.0,
                    1.0e-10 * std::max(1.0, H_from_vec.norm()));

        Eigen::MatrixXd dirs(dof, 4);
        for (Eigen::Index r = 0; r < dof; ++r)
            for (Eigen::Index col = 0; col < 4; ++col)
                dirs(r, col) =
                    std::cos(static_cast<double>((r + 1) * (col + 2)));
        Eigen::MatrixXd HQ_block;
        ASSERT_TRUE(block_action(dirs, HQ_block));
        EXPECT_NEAR((HQ_block - H_from_vec * dirs).norm(), 0.0,
                    1.0e-10 * std::max(1.0, HQ_block.norm()));

        if (!c.with_frozen) {
            Eigen::VectorXd shift = Eigen::VectorXd::Zero(dof);
            for (Eigen::Index a = 0; a < dof / 3; ++a)
                shift(3 * a + 1) = 1.0;
            Eigen::MatrixXd shift_mat = shift;
            Eigen::MatrixXd hshift;
            ASSERT_TRUE(block_action(shift_mat, hshift));
            EXPECT_NEAR(hshift.norm(), 0.0,
                        1.0e-11 * std::max(1.0, H_direct.norm()));
            EXPECT_NEAR((H_direct * shift).norm(), 0.0,
                        1.0e-11 * std::max(1.0, H_direct.norm()));
        }
    }
}

TEST(StructuredHessianTest, SexpatOperatorsAcceptEmptyTraining)
{
    for (const bool with_frozen: {false, true}) {
        const auto conf = makeSystemConfig(with_frozen, /*periodic=*/false);
        const Eigen::Index dof = conf.atoms_mov.positions.cols();
        auto primitive = std::make_shared<gpr::SexpatCF>();
        primitive->setMagnSigma2(1.5);
        primitive->getLengthScaleRef().resize(1, conf.n_pt);
        primitive->getLengthScaleRef().setConstant(0.9);
        primitive->setConfInfo(conf);
        gpr::Sexpat op(primitive);

        const Eigen::MatrixXd training(0, dof);
        const Eigen::VectorXd weights(0);
        const Eigen::VectorXd query =
            conf.atoms_mov.positions.row(0).transpose();
        const auto vec_action = op.prepareMeanHessian(training, weights)(query);
        const auto block_action =
            op.prepareMeanHessianBlock(training, weights)(query);
        const auto mat_fn = op.prepareMeanHessianMatrix(training, weights);
        ASSERT_TRUE(static_cast<bool>(vec_action));
        ASSERT_TRUE(static_cast<bool>(block_action));
        ASSERT_TRUE(static_cast<bool>(mat_fn));

        const Eigen::MatrixXd dirs = Eigen::MatrixXd::Ones(dof, 3);
        Eigen::MatrixXd HQ;
        ASSERT_TRUE(block_action(dirs, HQ));
        EXPECT_EQ(HQ.rows(), dof);
        EXPECT_EQ(HQ.cols(), 3);
        EXPECT_EQ(HQ.cwiseAbs().maxCoeff(), 0.0);
        Eigen::VectorXd hv;
        ASSERT_TRUE(vec_action(dirs.col(0), hv));
        EXPECT_EQ(hv.cwiseAbs().maxCoeff(), 0.0);
        Eigen::MatrixXd H;
        ASSERT_EQ(mat_fn(query, H),
                  gpr::KernelOperator::MeanHessianStatus::Computed);
        EXPECT_EQ(H.rows(), dof);
        EXPECT_EQ(H.cols(), dof);
        EXPECT_EQ(H.cwiseAbs().maxCoeff(), 0.0);
    }
}

TEST(StructuredHessianTest, SexpatMatrixKeepsCancellingHermiteTerms)
{
    for (const bool with_frozen: {false, true}) {
        SCOPED_TRACE(with_frozen ? "frozen" : "isolated");
        const auto paths = cancellingPairHessianPaths(with_frozen, 1e12, 1e-12);
        ASSERT_GT(paths.from_vector.size(), 0);
        const double scale = paths.from_vector.norm();
        ASSERT_GT(scale, 0.0);
        EXPECT_LT((paths.block - paths.from_vector).norm(), 1e-10 * scale);
        EXPECT_LT((paths.matrix - paths.from_vector).norm(), 1e-10 * scale);
    }
}

TEST(StructuredHessianTest, SexpatCancellationGuardIsRelativeToTheResult)
{
    // Terms of size 1e5 cancel to a Hessian of size 1e-5: an absolute
    // roundoff threshold keeps the double contraction, which then carries a
    // relative error far above 1e-10.
    for (const bool with_frozen: {false, true}) {
        SCOPED_TRACE(with_frozen ? "frozen" : "isolated");
        const auto paths = cancellingPairHessianPaths(with_frozen, 1e5, 1e-10);
        ASSERT_GT(paths.from_vector.size(), 0);
        const double scale = paths.from_vector.norm();
        ASSERT_GT(scale, 0.0);
        EXPECT_LT((paths.block - paths.from_vector).norm(), 1e-10 * scale);
        EXPECT_LT((paths.matrix - paths.from_vector).norm(), 1e-10 * scale);
    }
}

TEST(StructuredHessianTest, PredictMeanHessianMatchesFDForExactHssvdAndRff)
{
    const auto conf =
        makeSystemConfig(/*with_frozen=*/true, /*periodic=*/false);
    const auto obs = makeTrainingSet(conf);
    const Eigen::Index dof = obs.R.cols();

    gpr::Coord query(1, dof);
    query.row(0) = conf.atoms_mov.positions.row(0);
    query(0, 0) += 0.017;
    query(0, 3) -= 0.022;
    query(0, 8) += 0.014;

    gpr::InputParameters params;
    params.sigma2.value = 1e-8;
    params.jitter_sigma2.value = 1e-8;
    params.magnSigma2.value = 1.0;
    params.max_iter.value = 50;
    params.report_level.value = 0;
    params.optimization_alg.value = "SCG_opt";

    for (const bool use_hssvd: {false, true}) {
        gpr::GaussianProcessRegression gp;
        gp.initialize(params, conf);
        gp.setHssvdBackend(use_hssvd);
        gp.setHyperparameters(obs, conf);
        gp.optimize(obs);

        Eigen::MatrixXd H_analytic;
        ASSERT_TRUE(gp.predictMeanHessian(query, H_analytic));
        const Eigen::MatrixXd H_fd = finiteDifferenceHessian(gp, query, 1.0e-4);
        EXPECT_NEAR((H_analytic - H_analytic.transpose()).norm(), 0.0, 1.0e-12);
        EXPECT_NEAR((H_analytic - H_fd).norm(), 0.0,
                    1.0e-6 * std::max(1.0, H_fd.norm()));

        Eigen::MatrixXd Q(dof, 3);
        for (Eigen::Index r = 0; r < dof; ++r)
            for (Eigen::Index c = 0; c < 3; ++c)
                Q(r, c) = std::sin(static_cast<double>(r + 3 * c + 1));
        const auto block_action = gp.prepareMeanHessianBlock(query);
        ASSERT_TRUE(static_cast<bool>(block_action));
        Eigen::MatrixXd HQ;
        ASSERT_TRUE(block_action(Q, HQ));
        EXPECT_NEAR((HQ - H_analytic * Q).norm(), 0.0,
                    1.0e-10 * std::max(1.0, HQ.norm()));
    }

    // RFF dispatched path uses analytic Hessian (no 4-point FD fallback).
    {
        gpr::GaussianProcessRegression gp;
        gp.initialize(params, conf);
        gp.setHyperparameters(obs, conf);
        gp.optimize(obs);
        gp.setUncertaintyMode(gpr::UncertaintyMode::LAPLACE_SLICE);
        gp.buildRFFModel(obs, 64);

        Eigen::MatrixXd H_rff;
        ASSERT_TRUE(gp.predictMeanHessian(query, H_rff));
        const Eigen::MatrixXd H_fd = finiteDifferenceHessian(gp, query, 1.0e-4);
        EXPECT_NEAR((H_rff - H_rff.transpose()).norm(), 0.0, 1.0e-12);
        EXPECT_NEAR((H_rff - H_fd).norm(), 0.0,
                    1.0e-6 * std::max(1.0, H_fd.norm()));

        Eigen::VectorXd v = Eigen::VectorXd::LinSpaced(dof, -0.4, 0.7);
        Eigen::VectorXd hv;
        ASSERT_TRUE(gp.calculateMeanHessianVectorDispatched(query, v, hv));
        EXPECT_NEAR((hv - H_rff * v).norm(), 0.0,
                    1.0e-10 * std::max(1.0, hv.norm()));
    }
}

TEST(StructuredHessianTest, WeightedPairCurvatureBlocksMatchDirectionalHessian)
{
    for (const double far_radius: {0.0, 2.0}) {
        const auto conf = makeSystemConfig(/*with_frozen=*/true,
                                           /*periodic=*/false);
        const Eigen::Index dof = conf.atoms_mov.positions.cols();
        gpr::Coord x(1, dof);
        x.row(0) = conf.atoms_mov.positions.row(0);
        x(0, 1) += 0.05;
        x(0, 6) -= 0.04;
        const int d_feat =
            gpr::InverseDistanceDescriptor::featureDimension(conf, far_radius);
        Eigen::VectorXd weights(d_feat);
        for (int k = 0; k < d_feat; ++k)
            weights(k) = 0.5 - 0.13 * static_cast<double>(k);

        const auto blocks =
            gpr::InverseDistanceDescriptor::weightedPairCurvatureBlocks(
                x, conf, weights, far_radius);

        Eigen::MatrixXd dirs(dof, 3);
        for (Eigen::Index r = 0; r < dof; ++r)
            for (Eigen::Index c = 0; c < 3; ++c)
                dirs(r, c) = std::cos(static_cast<double>(r + 5 * c + 1));

        Eigen::MatrixXd out_sparse = Eigen::MatrixXd::Zero(dof, 3);
        gpr::InverseDistanceDescriptor::addWeightedPairCurvatureAction(
            blocks, dirs, out_sparse);

        Eigen::MatrixXd out_dense(dof, 3);
        for (Eigen::Index c = 0; c < 3; ++c) {
            gpr::EigenMatrix HJ;
            gpr::InverseDistanceDescriptor::computeDirectionalHessian(
                x, conf, dirs.col(c), HJ, far_radius);
            out_dense.col(c) = HJ.transpose() * weights;
        }
        EXPECT_NEAR((out_sparse - out_dense).norm(), 0.0,
                    1.0e-13 * std::max(1.0, out_dense.norm()));

        Eigen::MatrixXd mat = Eigen::MatrixXd::Zero(dof, dof);
        gpr::InverseDistanceDescriptor::addWeightedPairCurvatureMatrix(blocks,
                                                                       mat);
        EXPECT_NEAR((mat - mat.transpose()).norm(), 0.0, 1.0e-13);
        EXPECT_NEAR((mat * dirs - out_dense).norm(), 0.0,
                    1.0e-13 * std::max(1.0, out_dense.norm()));
    }
}

TEST(StructuredHessianTest,
     UnsupportedMeanHessianBlockUsesFiniteDifferenceFallback)
{
    constexpr Eigen::Index dof = 3;
    gpr::Coord training(1, dof);
    training << 0.1, -0.2, 0.4;
    const Eigen::VectorXd weights = Eigen::VectorXd::Zero(dof + 1);
    auto kernel = std::make_shared<KernelWithoutMeanHessian>();
    const auto prepare =
        gpr::makeKernelMeanHessianBlock(kernel, training, weights);
    auto block_action = prepare(training.row(0).transpose());
    ASSERT_TRUE(block_action);

    Eigen::MatrixXd directions(dof, 2);
    directions << 0.2, -0.7, 0.5, 0.3, -0.4, 0.8;
    Eigen::MatrixXd actions;
    EXPECT_FALSE(block_action(directions, actions));

    const Eigen::VectorXd position = training.row(0).transpose();
    const auto gradient = [](const Eigen::VectorXd& x) {
        Eigen::VectorXd result(3);
        result << std::cos(x(0)) + x(1) * x(1), 2.0 * x(0) * x(1),
            std::exp(x(2));
        return result;
    };
    constexpr double step = 1.0e-4;
    Eigen::MatrixXd finite_difference(dof, dof);
    for (Eigen::Index c = 0; c < dof; ++c) {
        Eigen::VectorXd delta = Eigen::VectorXd::Zero(dof);
        delta(c) = step;
        finite_difference.col(c) = (-gradient(position + 2.0 * delta) +
                                    8.0 * gradient(position + delta) -
                                    8.0 * gradient(position - delta) +
                                    gradient(position - 2.0 * delta)) /
                                   (12.0 * step);
    }
    auto fallback = [finite_difference](const Eigen::VectorXd& direction,
                                        Eigen::VectorXd& action) {
        action = finite_difference * direction;
        return true;
    };
    auto with_fallback = gpr::withMeanHessianBlockFallback(
        std::move(block_action), std::move(fallback), dof);
    ASSERT_TRUE(with_fallback);
    ASSERT_TRUE(with_fallback(directions, actions));
    EXPECT_NEAR((actions - finite_difference * directions).norm(), 0.0,
                1.0e-13);
}

class ChartWithoutDirectionalJacobian final
    : public gpr::geometry::CoordinateChart {
public:
    explicit ChartWithoutDirectionalJacobian(Eigen::Index dof)
        : anchor_(Eigen::VectorXd::Zero(dof)),
          basis_(Eigen::MatrixXd::Identity(dof, dof)),
          projector_(basis_)
    {
    }
    [[nodiscard]] Eigen::Index rank() const noexcept override
    {
        return anchor_.size();
    }
    [[nodiscard]] const Eigen::VectorXd& anchor() const noexcept override
    {
        return anchor_;
    }
    [[nodiscard]] const Eigen::MatrixXd& tangentBasis() const noexcept override
    {
        return basis_;
    }
    [[nodiscard]] const Eigen::MatrixXd& tangentProjector()
        const noexcept override
    {
        return projector_;
    }
    [[nodiscard]] Eigen::VectorXd coordinates(
        const Eigen::VectorXd& positions) const override
    {
        return positions - anchor_;
    }
    [[nodiscard]] Eigen::MatrixXd jacobian(
        const Eigen::VectorXd&) const override
    {
        return basis_;
    }

private:
    Eigen::VectorXd anchor_;
    Eigen::MatrixXd basis_;
    Eigen::MatrixXd projector_;
};

// A chart that refuses the Cartesian Hessian must refuse the dense matrix
// and every action. The block used to answer through HS-SVD after the
// kernel had already refused.
TEST(StructuredHessianTest, RefusedChartKernelDoesNotReplaceTheDenseRefusal)
{
    const auto conf =
        makeSystemConfig(/*with_frozen=*/false, /*periodic=*/false);
    const auto obs = makeTrainingSet(conf);
    const Eigen::Index dof = obs.R.cols();

    gpr::InputParameters params;
    params.sigma2.value = 1e-8;
    params.jitter_sigma2.value = 1e-8;
    params.magnSigma2.value = 1.0;
    params.report_level.value = 0;

    gpr::Coord query(1, dof);
    query.row(0) = obs.R.row(0);
    query(0, 0) += 0.02;
    const Eigen::VectorXd direction =
        Eigen::VectorXd::LinSpaced(dof, -0.3, 0.4);
    const auto chart = std::make_shared<ChartWithoutDirectionalJacobian>(dof);
    const std::shared_ptr<const gpr::KernelOperator> kernels[] = {
        std::make_shared<gpr::Matern52>(chart, 1.0, 0.8),
        std::make_shared<gpr::Pullback>(chart, 1.0, 0.8),
    };

    for (const auto& kernel: kernels) {
        ASSERT_EQ(kernel->meanCurvature(),
                  gpr::KernelOperator::MeanCurvature::Refused);
        gpr::GaussianProcessRegression gp;
        gp.initialize(params, conf);
        gp.setHssvdBackend(true);
        gp.setHyperparameters(obs, conf);
        gp.updateModelWithFullData(obs);

        Eigen::MatrixXd answered;
        ASSERT_TRUE(gp.predictMeanHessian(query, answered));

        gp.setMapMeanKernelForTesting(kernel);
        gp.setMapMeanKernelOverridesHssvdForTesting(true);
        const auto calls_before = gp.getNumberOfPotentialCalls();

        Eigen::MatrixXd dense;
        EXPECT_FALSE(gp.calculateMeanHessian(query, dense));
        EXPECT_EQ(dense.size(), 0);

        Eigen::VectorXd action_out(dof);
        action_out.setConstant(1.0);
        const auto vector_action = gp.prepareMeanHessian(query);
        ASSERT_TRUE(static_cast<bool>(vector_action));
        EXPECT_FALSE(vector_action(direction, action_out));
        EXPECT_EQ(action_out.size(), 0);

        Eigen::MatrixXd block_out(dof, dof);
        block_out.setConstant(1.0);
        const auto block = gp.prepareMeanHessianBlock(query);
        ASSERT_TRUE(static_cast<bool>(block));
        EXPECT_FALSE(block(Eigen::MatrixXd::Identity(dof, dof), block_out));

        Eigen::MatrixXd predicted(dof, dof);
        predicted.setConstant(1.0);
        EXPECT_FALSE(gp.predictMeanHessian(query, predicted));
        EXPECT_EQ(gp.getNumberOfPotentialCalls(), calls_before);
    }
}

TEST(StructuredHessianTest, MissingPairTypeLengthScaleThrows)
{
    auto conf = makeSystemConfig(/*with_frozen=*/false, /*periodic=*/false);
    conf.pairtype(0, 0) = 3;
    conf.n_pt = 3;
    auto primitive = std::make_shared<gpr::SexpatCF>();
    primitive->setMagnSigma2(1.5);
    primitive->getLengthScaleRef().resize(1, conf.n_pt);
    primitive->getLengthScaleRef().setConstant(0.9);
    primitive->setConfInfo(conf);
    const gpr::Sexpat op(primitive);

    const Eigen::Index dof = conf.atoms_mov.positions.cols();
    gpr::Coord training(1, dof);
    training.row(0) = conf.atoms_mov.positions.row(0);
    Eigen::VectorXd weights = Eigen::VectorXd::Ones(dof + 1);
    EXPECT_THROW((void)op.prepareMeanHessian(training, weights),
                 std::invalid_argument);
}

}  // namespace
