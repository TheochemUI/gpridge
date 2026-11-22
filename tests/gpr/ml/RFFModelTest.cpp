// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>

#include "../../../gpr/auxiliary/InverseDistanceDescriptor.h"
#include "../../../gpr/linalg/CutlassGemm.h"
#include "../../../gpr/ml/RFFModel.h"
#include "../../../structures/Structures.h"

namespace gpr {
namespace tests {

// Helper: build a minimal AtomsConfiguration for 3 moving atoms, no frozen.
// All atoms same type (type 0), one pairtype (0-0 = 0).
static AtomsConfiguration makeSimpleConfig3()
{
    AtomsConfiguration conf;
    conf.atoms_mov.positions.resize(1, 9);  // 3 atoms * 3 coords
    conf.atoms_mov.type.resize(1, 3);
    conf.atoms_mov.type.setConstant(0);
    conf.atoms_froz_active.positions.resize(0, 0);
    conf.atoms_froz_active.type.resize(0, 0);
    conf.pairtype.resize(1, 1);
    conf.pairtype(0, 0) = 0;
    conf.n_pt = 1;
    return conf;
}

// Helper: build config for 2 moving + 1 frozen atom.
// 2 atom types: moving=0, frozen=1. Pairtypes: (0,0)=0, (0,1)=(1,0)=1.
static AtomsConfiguration makeConfigWithFrozen()
{
    AtomsConfiguration conf;
    conf.atoms_mov.positions.resize(1, 6);  // 2 atoms * 3 coords
    conf.atoms_mov.type.resize(1, 2);
    conf.atoms_mov.type.setConstant(0);

    conf.atoms_froz_active.positions.resize(1, 3);  // 1 frozen atom
    conf.atoms_froz_active.positions << 0.0, 0.0, 3.0;
    conf.atoms_froz_active.type.resize(1, 1);
    conf.atoms_froz_active.type(0, 0) = 1;

    conf.pairtype.resize(2, 2);
    conf.pairtype(0, 0) = 0;  // mov-mov
    conf.pairtype(0, 1) = 1;  // mov-fro
    conf.pairtype(1, 0) = 1;
    conf.pairtype(1, 1) = EMPTY;
    conf.n_pt = 2;
    return conf;
}

// Two moving atoms of one type whose only pairtype is EMPTY.
static AtomsConfiguration makeLoneEmptyMovingPair()
{
    AtomsConfiguration conf;
    conf.atoms_mov.positions.resize(1, 6);
    conf.atoms_mov.type.resize(1, 2);
    conf.atoms_mov.type.setConstant(0);
    conf.atoms_froz_active.positions.resize(0, 0);
    conf.atoms_froz_active.type.resize(0, 0);
    conf.pairtype.resize(1, 1);
    conf.pairtype(0, 0) = EMPTY;
    conf.n_pt = 1;
    return conf;
}

// Three moving atoms: the type-0 pair is EMPTY; cross-type pairs stay active.
static AtomsConfiguration makeMixedEmptyMovingPairs()
{
    AtomsConfiguration conf;
    conf.atoms_mov.positions.resize(1, 9);
    conf.atoms_mov.type.resize(1, 3);
    conf.atoms_mov.type(0, 0) = 0;
    conf.atoms_mov.type(0, 1) = 0;
    conf.atoms_mov.type(0, 2) = 1;
    conf.atoms_froz_active.positions.resize(0, 0);
    conf.atoms_froz_active.type.resize(0, 0);
    conf.pairtype.resize(2, 2);
    conf.pairtype(0, 0) = EMPTY;
    conf.pairtype(0, 1) = 0;
    conf.pairtype(1, 0) = 0;
    conf.pairtype(1, 1) = EMPTY;
    conf.n_pt = 1;
    return conf;
}

TEST(InverseDistanceDescriptor, Dimension)
{
    auto conf = makeSimpleConfig3();
    // 3 moving atoms: 3*(3-1)/2 = 3 pairs, 0 frozen
    EXPECT_EQ(InverseDistanceDescriptor::featureDimension(conf), 3);

    auto conf2 = makeConfigWithFrozen();
    // 2 moving: 1 pair; 2 moving * 1 frozen = 2; total = 3
    EXPECT_EQ(InverseDistanceDescriptor::featureDimension(conf2), 3);
}

TEST(InverseDistanceDescriptor, TopologyOnlyMovingAtomsRetainEveryDerivative)
{
    for (const double cutoff: {0.0, 5.0}) {
        auto conf = makeConfigWithFrozen();
        conf.atoms_mov.positions.resize(0, 0);
        conf.pair_cutoff = cutoff;
        Coord x(1, 6);
        x << 1.0, 0.5, 0.0, 2.0, 0.0, 0.5;
        Eigen::VectorXd direction(6);
        direction << 0.2, -0.3, 0.4, -0.5, 0.1, 0.7;
        ASSERT_EQ(InverseDistanceDescriptor::featureDimension(conf), 3);
        const std::vector<int> expected_types{0, 1, 1};
        EXPECT_EQ(InverseDistanceDescriptor::featurePairtypes(conf),
                  expected_types);
        Eigen::VectorXd phi;
        EigenMatrix jacobian, hessian;
        InverseDistanceDescriptor::computeWithJacobianAndDirectionalHessian(
            x, conf, direction, phi, jacobian, hessian);
        ASSERT_EQ(phi.size(), 3);
        ASSERT_EQ(jacobian.rows(), 3);
        ASSERT_EQ(jacobian.cols(), 6);
        EXPECT_NEAR(phi(0), 1.0 / std::sqrt(1.5), 1e-14);
        EXPECT_NEAR(phi(1), 1.0 / std::sqrt(10.25), 1e-14);
        EXPECT_NEAR(phi(2), 1.0 / std::sqrt(10.25), 1e-14);
        constexpr double step = 1e-6;
        for (Eigen::Index column = 0; column < x.cols(); ++column) {
            Coord plus = x, minus = x;
            plus(0, column) += step;
            minus(0, column) -= step;
            Eigen::VectorXd value_plus, value_minus;
            InverseDistanceDescriptor::compute(plus, conf, value_plus);
            InverseDistanceDescriptor::compute(minus, conf, value_minus);
            EXPECT_LT((jacobian.col(column) -
                       (value_plus - value_minus) / (2.0 * step))
                          .norm(),
                      1e-6);
        }
        const Coord plus = x + step * direction.transpose();
        const Coord minus = x - step * direction.transpose();
        Eigen::VectorXd value_plus, value_minus;
        EigenMatrix jacobian_plus, jacobian_minus;
        InverseDistanceDescriptor::computeWithJacobian(plus, conf, value_plus,
                                                       jacobian_plus);
        InverseDistanceDescriptor::computeWithJacobian(minus, conf, value_minus,
                                                       jacobian_minus);
        const EigenMatrix expected_hessian =
            (jacobian_plus - jacobian_minus) / (2.0 * step);
        EXPECT_LT((hessian - expected_hessian).norm(), 1e-6);
        EigenMatrix standalone_hessian;
        InverseDistanceDescriptor::computeDirectionalHessian(
            x, conf, direction, standalone_hessian);
        EXPECT_LT((standalone_hessian - expected_hessian).norm(), 1e-6);
        Eigen::VectorXd directional_phi, rates;
        std::vector<int> types;
        InverseDistanceDescriptor::computeDirectionalFeatures(
            x, conf, direction, directional_phi, rates, types);
        EXPECT_LT((rates - (value_plus - value_minus) / (2.0 * step)).norm(),
                  1e-6);
        EXPECT_EQ(types, expected_types);
    }
}

TEST(InverseDistanceDescriptor, Compute)
{
    auto conf = makeSimpleConfig3();
    Coord x(1, 9);
    // 3 atoms at (0,0,0), (1,0,0), (0,2,0)
    x << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0;

    Eigen::VectorXd phi;
    InverseDistanceDescriptor::compute(x, conf, phi);

    ASSERT_EQ(phi.size(), 3);

    // Pair (0,1): r = 1.0, 1/r = 1.0
    EXPECT_NEAR(phi(0), 1.0, 1e-12);

    // Pair (0,2): r = 2.0, 1/r = 0.5
    EXPECT_NEAR(phi(1), 0.5, 1e-12);

    // Pair (1,2): r = sqrt(1+4) = sqrt(5), 1/r ~ 0.4472
    EXPECT_NEAR(phi(2), 1.0 / std::sqrt(5.0), 1e-12);
}

TEST(InverseDistanceDescriptor, Jacobian)
{
    auto conf = makeSimpleConfig3();
    Coord x(1, 9);
    x << 1.0, 0.5, 0.0, 2.0, 0.0, 0.5, 0.5, 1.5, 1.0;

    Eigen::VectorXd phi;
    EigenMatrix J_phi;
    InverseDistanceDescriptor::computeWithJacobian(x, conf, phi, J_phi);

    // Verify Jacobian against finite differences
    double eps = 1e-6;
    Eigen::Index D = x.cols();
    int d_feat = static_cast<int>(phi.size());

    for (Eigen::Index d = 0; d < D; ++d) {
        Coord x_plus = x;
        Coord x_minus = x;
        *(x_plus.data() + d) += eps;
        *(x_minus.data() + d) -= eps;

        Eigen::VectorXd phi_plus, phi_minus;
        InverseDistanceDescriptor::compute(x_plus, conf, phi_plus);
        InverseDistanceDescriptor::compute(x_minus, conf, phi_minus);

        for (int f = 0; f < d_feat; ++f) {
            double fd = (phi_plus(f) - phi_minus(f)) / (2.0 * eps);
            EXPECT_NEAR(J_phi(f, d), fd, 1e-6)
                << "Feature " << f << ", dim " << d;
        }
    }
}

TEST(InverseDistanceDescriptor, JacobianWithFrozen)
{
    auto conf = makeConfigWithFrozen();
    Coord x(1, 6);
    x << 1.0, 0.5, 0.0, 2.0, 0.0, 0.5;

    Eigen::VectorXd phi;
    EigenMatrix J_phi;
    InverseDistanceDescriptor::computeWithJacobian(x, conf, phi, J_phi);

    double eps = 1e-6;
    Eigen::Index D = x.cols();
    int d_feat = static_cast<int>(phi.size());

    for (Eigen::Index d = 0; d < D; ++d) {
        Coord x_plus = x;
        Coord x_minus = x;
        *(x_plus.data() + d) += eps;
        *(x_minus.data() + d) -= eps;

        Eigen::VectorXd phi_plus, phi_minus;
        InverseDistanceDescriptor::compute(x_plus, conf, phi_plus);
        InverseDistanceDescriptor::compute(x_minus, conf, phi_minus);

        for (int f = 0; f < d_feat; ++f) {
            double fd = (phi_plus(f) - phi_minus(f)) / (2.0 * eps);
            EXPECT_NEAR(J_phi(f, d), fd, 1e-6)
                << "Feature " << f << ", dim " << d;
        }
    }
}

TEST(InverseDistanceDescriptor, DirectionalHessianWithFrozen)
{
    auto conf = makeConfigWithFrozen();
    Coord x(1, 6);
    x << 1.0, 0.5, 0.0, 2.0, 0.0, 0.5;
    Eigen::VectorXd direction(6);
    direction << 0.2, -0.3, 0.4, -0.5, 0.1, 0.7;

    Eigen::VectorXd phi;
    EigenMatrix J_phi;
    EigenMatrix HJ_phi;
    InverseDistanceDescriptor::computeWithJacobianAndDirectionalHessian(
        x, conf, direction, phi, J_phi, HJ_phi);

    double eps = 1e-6;
    Coord x_plus = x;
    Coord x_minus = x;
    for (Eigen::Index d = 0; d < x.cols(); ++d) {
        *(x_plus.data() + d) += eps * direction(d);
        *(x_minus.data() + d) -= eps * direction(d);
    }

    Eigen::VectorXd phi_plus, phi_minus;
    EigenMatrix J_plus, J_minus;
    InverseDistanceDescriptor::computeWithJacobian(x_plus, conf, phi_plus,
                                                   J_plus);
    InverseDistanceDescriptor::computeWithJacobian(x_minus, conf, phi_minus,
                                                   J_minus);

    const EigenMatrix fd = (J_plus - J_minus) / (2.0 * eps);
    ASSERT_EQ(HJ_phi.rows(), fd.rows());
    ASSERT_EQ(HJ_phi.cols(), fd.cols());
    EXPECT_TRUE(HJ_phi.isApprox(fd, 1e-6));
}

TEST(InverseDistanceDescriptor, CubicCellPairAtHalfPlusEpsWraps)
{
    AtomsConfiguration conf;
    conf.atoms_mov.positions.resize(1, 6);
    conf.atoms_mov.type.resize(1, 2);
    conf.atoms_mov.type.setZero();
    conf.pairtype.resize(1, 1);
    conf.pairtype.setZero();
    conf.n_pt = 1;
    const double L = 10.0;
    const double eps = 0.1;
    conf.cell[0] = L;
    conf.cell[4] = L;
    conf.cell[8] = L;

    Coord x(1, 6);
    x << 0.0, 0.0, 0.0, L / 2.0 + eps, 0.0, 0.0;
    Eigen::VectorXd phi;
    InverseDistanceDescriptor::compute(x, conf, phi);
    ASSERT_EQ(phi.size(), 1);
    EXPECT_NEAR(phi(0), 1.0 / (L / 2.0 - eps), 1.0e-12);
    EXPECT_GT(std::abs(phi(0) - 1.0 / (L / 2.0 + eps)), 1.0e-6);
}

TEST(InverseDistanceDescriptor, Pairtypes)
{
    auto conf = makeConfigWithFrozen();
    auto pt = InverseDistanceDescriptor::featurePairtypes(conf);

    // 2 moving atoms: 1 mov-mov pair (pairtype 0)
    // 2 mov-fro pairs (pairtype 1 each)
    ASSERT_EQ(pt.size(), 3u);
    EXPECT_EQ(pt[0], 0);  // mov-mov
    EXPECT_EQ(pt[1], 1);  // mov0-fro0
    EXPECT_EQ(pt[2], 1);  // mov1-fro0
}

TEST(InverseDistanceDescriptor, LoneEmptyMovingPairHasDimensionZero)
{
    auto conf = makeLoneEmptyMovingPair();
    EXPECT_EQ(InverseDistanceDescriptor::featureDimension(conf), 0);
    EXPECT_TRUE(InverseDistanceDescriptor::featurePairtypes(conf).empty());

    Coord x(1, 6);
    x << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    Eigen::VectorXd phi;
    InverseDistanceDescriptor::compute(x, conf, phi);
    EXPECT_EQ(phi.size(), 0);
}

TEST(InverseDistanceDescriptor, MixedConfigDropsOnlyEmptyPairs)
{
    auto conf = makeMixedEmptyMovingPairs();
    EXPECT_EQ(InverseDistanceDescriptor::featureDimension(conf), 2);

    const auto pt = InverseDistanceDescriptor::featurePairtypes(conf);
    ASSERT_EQ(pt.size(), 2u);
    EXPECT_EQ(pt[0], 0);
    EXPECT_EQ(pt[1], 0);

    Coord x(1, 9);
    x << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0;
    Eigen::VectorXd phi;
    InverseDistanceDescriptor::compute(x, conf, phi);
    ASSERT_EQ(phi.size(), 2);
    EXPECT_NEAR(phi(0), 0.5, 1e-12);
    EXPECT_NEAR(phi(1), 1.0 / std::sqrt(5.0), 1e-12);
}

TEST(RFFModel, Build)
{
    auto conf = makeSimpleConfig3();

    // Create 3 training points
    Observation train;
    train.R.resize(3, 9);
    train.E.resize(3, 1);
    train.G.resize(3, 9);

    // Point 0: triangle at (0,0,0), (1,0,0), (0,1,0)
    train.R.row(0) << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0;
    train.E(0, 0) = -1.0;
    train.G.row(0) << 0.1, -0.2, 0.0, -0.1, 0.05, 0.0, 0.0, 0.15, 0.0;

    // Point 1: slightly deformed
    train.R.row(1) << 0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 0.0, 1.1, 0.0;
    train.E(1, 0) = -0.9;
    train.G.row(1) << 0.08, -0.15, 0.0, -0.08, 0.04, 0.0, 0.0, 0.11, 0.0;

    // Point 2: more deformed
    train.R.row(2) << 0.0, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.9, 0.0;
    train.E(2, 0) = -1.1;
    train.G.row(2) << 0.12, -0.22, 0.0, -0.12, 0.06, 0.0, 0.0, 0.16, 0.0;

    // Set up kernel
    SexpatCF kernel;
    kernel.setMagnSigma2(1.0);
    kernel.getLengthScaleRef().resize(1, 1);
    kernel.setLengthScale(1.0);
    kernel.setConfInfo(conf);

    RFFModel rff;
    rff.build(kernel, conf, train, 100);

    EXPECT_TRUE(rff.isBuilt());
}

TEST(RFFModel, ReportsCutlassNormalEquationBackendWhenAvailable)
{
    auto conf = makeSimpleConfig3();

    Observation train;
    train.R.resize(3, 9);
    train.E.resize(3, 1);
    train.G.resize(3, 9);

    train.R.row(0) << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0;
    train.E(0, 0) = -1.0;
    train.G.row(0).setZero();

    train.R.row(1) << 0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 0.0, 1.1, 0.0;
    train.E(1, 0) = -0.9;
    train.G.row(1).setZero();

    train.R.row(2) << 0.0, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.9, 0.0;
    train.E(2, 0) = -1.1;
    train.G.row(2).setZero();

    SexpatCF kernel;
    kernel.setMagnSigma2(1.0);
    kernel.getLengthScaleRef().resize(1, 1);
    kernel.setLengthScale(1.0);
    kernel.setConfInfo(conf);

    RFFModel rff;
    rff.build(kernel, conf, train, 128);

#ifdef GPR_HAVE_CUTLASS
    if (gpr::linalg::cutlass::available()) {
        EXPECT_EQ(rff.normalEquationBackend(),
                  RFFModel::NormalEquationBackend::Cutlass);
        return;
    }
#endif
    EXPECT_EQ(rff.normalEquationBackend(),
              RFFModel::NormalEquationBackend::Eigen);
}

TEST(RFFModel, PredictsJointPotentialAtTrainingGeometry)
{
    auto conf = makeSimpleConfig3();

    Observation train;
    train.R.resize(3, 9);
    train.E.resize(3, 1);
    train.G.resize(3, 9);

    train.R.row(0) << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0;
    train.E(0, 0) = -1.0;
    train.G.row(0).setZero();

    train.R.row(1) << 0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 0.0, 1.1, 0.0;
    train.E(1, 0) = -0.9;
    train.G.row(1).setZero();

    train.R.row(2) << 0.0, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.9, 0.0;
    train.E(2, 0) = -1.1;
    train.G.row(2).setZero();

    SexpatCF kernel;
    kernel.setMagnSigma2(1.0);
    kernel.getLengthScaleRef().resize(1, 1);
    kernel.setLengthScale(1.0);
    kernel.setConfInfo(conf);

    RFFModel rff;
    rff.build(kernel, conf, train, 200);

    // Predict at first training point
    Observation query;
    query.R.resize(1, 9);
    query.R.row(0) = train.R.row(0);
    rff.calculatePotential(query);

    // Both channels are populated by every prediction. The value channel at a
    // training point is approximate because the RFF basis is finite.
    EXPECT_NEAR(query.E(0, 0), -1.0, 0.5);
    ASSERT_EQ(query.G.rows(), 1);
    ASSERT_EQ(query.G.cols(), 9);
    for (Eigen::Index d = 0; d < query.G.cols(); ++d) {
        EXPECT_TRUE(std::isfinite(query.G(0, d)));
    }
}

TEST(RFFModel, PredictsJointPotentialWithNonzeroGradientData)
{
    auto conf = makeSimpleConfig3();

    Observation train;
    train.R.resize(3, 9);
    train.E.resize(3, 1);
    train.G.resize(3, 9);

    train.R.row(0) << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0;
    train.E(0, 0) = -1.0;
    train.G.row(0) << 0.1, -0.2, 0.0, -0.1, 0.05, 0.0, 0.0, 0.15, 0.0;

    train.R.row(1) << 0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 0.0, 1.1, 0.0;
    train.E(1, 0) = -0.9;
    train.G.row(1) << 0.08, -0.15, 0.0, -0.08, 0.04, 0.0, 0.0, 0.11, 0.0;

    train.R.row(2) << 0.0, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.9, 0.0;
    train.E(2, 0) = -1.1;
    train.G.row(2) << 0.12, -0.22, 0.0, -0.12, 0.06, 0.0, 0.0, 0.16, 0.0;

    SexpatCF kernel;
    kernel.setMagnSigma2(1.0);
    kernel.getLengthScaleRef().resize(1, 1);
    kernel.setLengthScale(1.0);
    kernel.setConfInfo(conf);

    RFFModel rff;
    rff.build(kernel, conf, train, 200);

    Observation query;
    query.R.resize(1, 9);
    query.R.row(0) = train.R.row(0);
    rff.calculatePotential(query);

    ASSERT_EQ(query.E.rows(), 1);
    ASSERT_EQ(query.E.cols(), 1);
    EXPECT_TRUE(std::isfinite(query.E(0, 0)));
    EXPECT_EQ(query.G.rows(), 1);
    EXPECT_EQ(query.G.cols(), 9);

    double grad_norm = 0.0;
    for (Eigen::Index d = 0; d < 9; ++d) {
        EXPECT_TRUE(std::isfinite(query.G(0, d)));
        grad_norm += query.G(0, d) * query.G(0, d);
    }
    EXPECT_GT(grad_norm, 0.0);
}

TEST(RFFModel, PredictsJointVariance)
{
    auto conf = makeSimpleConfig3();

    Observation train;
    train.R.resize(2, 9);
    train.E.resize(2, 1);
    train.G.resize(2, 9);

    train.R.row(0) << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0;
    train.E(0, 0) = -1.0;
    train.G.row(0).setZero();

    train.R.row(1) << 0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 0.0, 1.1, 0.0;
    train.E(1, 0) = -0.9;
    train.G.row(1).setZero();

    SexpatCF kernel;
    kernel.setMagnSigma2(1.0);
    kernel.getLengthScaleRef().resize(1, 1);
    kernel.setLengthScale(1.0);
    kernel.setConfInfo(conf);

    RFFModel rff;
    rff.build(kernel, conf, train, 200);

    // Variance near training data
    Observation near;
    near.R.resize(1, 9);
    near.R.row(0) = train.R.row(0);
    rff.calculateVariance(near);
    double var_near = near.E(0, 0);
    ASSERT_EQ(near.G.rows(), 1);
    ASSERT_EQ(near.G.cols(), 9);

    // Variance far from training data
    Observation far;
    far.R.resize(1, 9);
    far.R.row(0) << 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 3.0, 0.0;
    rff.calculateVariance(far);
    double var_far = far.E(0, 0);
    ASSERT_EQ(far.G.rows(), 1);
    ASSERT_EQ(far.G.cols(), 9);

    for (Eigen::Index d = 0; d < near.G.cols(); ++d) {
        EXPECT_TRUE(std::isfinite(near.G(0, d)));
        EXPECT_TRUE(std::isfinite(far.G(0, d)));
        EXPECT_GE(near.G(0, d), 0.0);
        EXPECT_GE(far.G(0, d), 0.0);
    }

    // Both should be positive
    EXPECT_GT(var_near, 0.0);
    EXPECT_GT(var_far, 0.0);

    // Variance should be larger far from training data
    EXPECT_GT(var_far, var_near);
}

TEST(RFFModelTest, AnalyticMeanHessianMatchesFiniteDifference)
{
    for (const bool with_frozen: {false, true}) {
        const auto conf =
            with_frozen ? makeConfigWithFrozen() : makeSimpleConfig3();
        const Eigen::Index D = with_frozen ? 6 : 9;

        Observation train;
        train.R.resize(3, D);
        train.E.resize(3, 1);
        train.G.resize(3, D);
        if (with_frozen) {
            train.R.row(0) << 0.0, 0.0, 0.0, 1.2, 0.1, 0.2;
            train.R.row(1) << 0.1, -0.1, 0.2, 1.3, 0.2, -0.1;
            train.R.row(2) << -0.15, 0.2, 0.05, 1.05, -0.15, 0.3;
        } else {
            train.R.row(0) << 0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 0.0, 1.2, 0.1;
            train.R.row(1) << 0.1, -0.1, 0.05, 1.2, 0.15, -0.05, -0.1, 1.1, 0.2;
            train.R.row(2) << -0.05, 0.1, -0.1, 1.0, -0.1, 0.1, 0.15, 1.3,
                -0.05;
        }
        for (Eigen::Index i = 0; i < 3; ++i) {
            train.E(i, 0) = -1.0 + 0.15 * static_cast<double>(i);
            for (Eigen::Index d = 0; d < D; ++d)
                train.G(i, d) = 0.05 * static_cast<double>(i + 1) *
                                std::sin(static_cast<double>(d + 1));
        }

        SexpatCF kernel;
        kernel.setMagnSigma2(1.4);
        kernel.getLengthScaleRef().resize(1, conf.n_pt);
        for (Eigen::Index p = 0; p < conf.n_pt; ++p)
            kernel.getLengthScaleRef()(0, p) =
                0.8 + 0.2 * static_cast<double>(p);
        kernel.setConfInfo(conf);

        RFFModel rff;
        rff.build(kernel, conf, train, 64, 1e-6, 1e-4);
        ASSERT_TRUE(rff.isBuilt());

        Coord query(1, D);
        if (with_frozen)
            query << 0.04, 0.07, -0.03, 1.18, 0.02, 0.11;
        else
            query << 0.03, -0.04, 0.02, 1.14, 0.05, -0.03, 0.02, 1.22, 0.07;

        Eigen::MatrixXd H_analytic;
        ASSERT_TRUE(rff.calculateMeanHessian(query, H_analytic));
        ASSERT_EQ(H_analytic.rows(), D);
        ASSERT_EQ(H_analytic.cols(), D);
        EXPECT_NEAR((H_analytic - H_analytic.transpose()).norm(), 0.0, 1.0e-12);

        // 4th-order central FD of RFF gradient.
        constexpr double h = 1.0e-4;
        Eigen::MatrixXd H_fd(D, D);
        for (Eigen::Index j = 0; j < D; ++j) {
            Observation stencil;
            stencil.R.resize(4, D);
            constexpr double shifts[] = {-2.0, -1.0, 1.0, 2.0};
            for (int s = 0; s < 4; ++s) {
                stencil.R.row(s) = query.row(0);
                stencil.R(s, j) += shifts[s] * h;
            }
            rff.calculatePotential(stencil);
            H_fd.col(j) = (8.0 * (stencil.G.row(2) - stencil.G.row(1)) -
                           (stencil.G.row(3) - stencil.G.row(0)))
                              .transpose() /
                          (12.0 * h);
        }
        EXPECT_NEAR((H_analytic - H_fd).norm(), 0.0,
                    1.0e-7 * std::max(1.0, H_fd.norm()));

        // Prepared block action matches full matrix and vector action.
        RFFModel::PreparedMeanHessian prepared;
        ASSERT_TRUE(rff.prepareMeanHessian(query, prepared));
        Eigen::MatrixXd dirs(D, 3);
        for (Eigen::Index r = 0; r < D; ++r) {
            dirs(r, 0) = std::cos(static_cast<double>(r + 1));
            dirs(r, 1) = std::sin(static_cast<double>(2 * r + 1));
            dirs(r, 2) = 0.3 * static_cast<double>(r) - 0.5;
        }
        Eigen::MatrixXd HQ;
        ASSERT_TRUE(rff.applyMeanHessianBlock(prepared, dirs, HQ));
        EXPECT_NEAR((HQ - H_analytic * dirs).norm(), 0.0, 1.0e-11);

        Eigen::VectorXd hv;
        ASSERT_TRUE(rff.calculateMeanHessianVector(query, dirs.col(0), hv));
        EXPECT_NEAR((hv - H_analytic * dirs.col(0)).norm(), 0.0, 1.0e-11);

        if (!with_frozen) {
            // Isolated molecular system has exact rigid-translation nullspace.
            Eigen::VectorXd tx = Eigen::VectorXd::Zero(D);
            for (Eigen::Index a = 0; a < D / 3; ++a)
                tx(3 * a) = 1.0;
            Eigen::VectorXd htx;
            ASSERT_TRUE(rff.applyMeanHessianVector(prepared, tx, htx));
            EXPECT_NEAR(htx.norm(), 0.0,
                        1.0e-11 * std::max(1.0, H_analytic.norm()));
        }
    }
}

}  // namespace tests
}  // namespace gpr
