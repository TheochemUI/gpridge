// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>

#include "../../../gpr/auxiliary/InverseDistanceDescriptor.h"
#include "../../../gpr/linalg/CutlassGemm.h"
#include "../../../gpr/ml/RFFModel.h"
#include "../../../structures/Structures.h"

namespace gpr {
namespace tests {

// Helper: build a minimal AtomsConfiguration for 3 moving atoms, no frozen.
// All atoms same type (type 0), one pairtype (0-0 = 0).
static AtomsConfiguration makeSimpleConfig3() {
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
static AtomsConfiguration makeConfigWithFrozen() {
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

TEST(InverseDistanceDescriptor, Dimension) {
    auto conf = makeSimpleConfig3();
    // 3 moving atoms: 3*(3-1)/2 = 3 pairs, 0 frozen
    EXPECT_EQ(InverseDistanceDescriptor::featureDimension(conf), 3);

    auto conf2 = makeConfigWithFrozen();
    // 2 moving: 1 pair; 2 moving * 1 frozen = 2; total = 3
    EXPECT_EQ(InverseDistanceDescriptor::featureDimension(conf2), 3);
}

TEST(InverseDistanceDescriptor, Compute) {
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

TEST(InverseDistanceDescriptor, Jacobian) {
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

TEST(InverseDistanceDescriptor, JacobianWithFrozen) {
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

TEST(InverseDistanceDescriptor, DirectionalHessianWithFrozen) {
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

TEST(InverseDistanceDescriptor,
     PreparedDirectionalHessianMatchesDirectForMultipleDirections) {
    auto conf = makeConfigWithFrozen();
    Coord x(1, 6);
    x << 1.0, 0.5, 0.0, 2.0, 0.0, 0.5;

    Eigen::VectorXd phi_ref;
    EigenMatrix J_ref;
    InverseDistanceDescriptor::computeWithJacobian(x, conf, phi_ref, J_ref);

    InverseDistanceDescriptor::PreparedDirectionalHessianGeometry prepared;
    ASSERT_TRUE(InverseDistanceDescriptor::prepareDirectionalHessianGeometry(
        x, conf, prepared));
    ASSERT_TRUE(prepared.valid);
    ASSERT_EQ(prepared.phi.size(), phi_ref.size());
    ASSERT_EQ(prepared.jacobian.rows(), J_ref.rows());
    ASSERT_EQ(prepared.jacobian.cols(), J_ref.cols());

    const double tol = std::sqrt(std::numeric_limits<double>::epsilon());
    EXPECT_TRUE(prepared.phi.isApprox(phi_ref, tol));
    EXPECT_TRUE(prepared.jacobian.isApprox(J_ref, tol));

    const std::array<std::array<double, 6>, 3> directions = {{
        {0.2, -0.3, 0.4, -0.5, 0.1, 0.7},
        {-0.4, 0.2, 0.1, 0.3, -0.6, 0.5},
        {0.0, 0.5, -0.2, -0.1, 0.2, 0.4},
    }};
    for (const auto& raw: directions) {
        Eigen::VectorXd direction(6);
        for (Eigen::Index i = 0; i < direction.size(); ++i)
            direction(i) = raw[static_cast<std::size_t>(i)];
        EigenMatrix direct;
        EigenMatrix from_prepared;
        InverseDistanceDescriptor::computeDirectionalHessian(x, conf, direction,
                                                             direct);
        ASSERT_TRUE(InverseDistanceDescriptor::applyDirectionalHessianGeometry(
            prepared, direction, from_prepared));
        ASSERT_EQ(from_prepared.rows(), direct.rows());
        ASSERT_EQ(from_prepared.cols(), direct.cols());
        EXPECT_TRUE(from_prepared.isApprox(direct, tol));
    }
}

TEST(InverseDistanceDescriptor, Pairtypes) {
    auto conf = makeConfigWithFrozen();
    auto pt = InverseDistanceDescriptor::featurePairtypes(conf);

    // 2 moving atoms: 1 mov-mov pair (pairtype 0)
    // 2 mov-fro pairs (pairtype 1 each)
    ASSERT_EQ(pt.size(), 3u);
    EXPECT_EQ(pt[0], 0);  // mov-mov
    EXPECT_EQ(pt[1], 1);  // mov0-fro0
    EXPECT_EQ(pt[2], 1);  // mov1-fro0
}

TEST(RFFModel, Build) {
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

TEST(RFFModel, ReportsCutlassNormalEquationBackendWhenAvailable) {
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

TEST(RFFModel, PredictEnergy) {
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

    // Energy at training point should be close to training value
    // (not exact because RFF is an approximation)
    EXPECT_NEAR(query.E(0, 0), -1.0, 0.5);
}

TEST(RFFModel, PredictGradient) {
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

    // Check gradient is finite and not all zeros
    EXPECT_EQ(query.G.rows(), 1);
    EXPECT_EQ(query.G.cols(), 9);

    double grad_norm = 0.0;
    for (Eigen::Index d = 0; d < 9; ++d) {
        EXPECT_TRUE(std::isfinite(query.G(0, d)));
        grad_norm += query.G(0, d) * query.G(0, d);
    }
    EXPECT_GT(grad_norm, 0.0);
}

TEST(RFFModel, Variance) {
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

    // Variance far from training data
    Observation far;
    far.R.resize(1, 9);
    far.R.row(0) << 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 3.0, 0.0;
    rff.calculateVariance(far);
    double var_far = far.E(0, 0);

    // Both should be positive
    EXPECT_GT(var_near, 0.0);
    EXPECT_GT(var_far, 0.0);

    // Variance should be larger far from training data
    EXPECT_GT(var_far, var_near);
}

}  // namespace tests
}  // namespace gpr
