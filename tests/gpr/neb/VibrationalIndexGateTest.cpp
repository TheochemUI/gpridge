// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// A three-atom model surface in the vibrational complement of rigid motion.
// At the reference geometry the force is zero and two vibrational curvatures
// are negative. A force-only stop would accept that point. The gate must
// refuse it, step along the softer negative mode, and accept the index-1
// stationary point that lies further along the same mode.
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../../../gpr/neb/VibrationalIndexGate.h"

namespace {

struct ModelSurface {
    static constexpr Eigen::Index atoms = 3;
    static constexpr Eigen::Index dof = 9;
    Eigen::VectorXd masses = Eigen::VectorXd::Ones(atoms);
    Eigen::VectorXd reference;
    Eigen::MatrixXd vibrational;

    ModelSurface()
    {
        reference.resize(dof);
        reference << 0.0, 0.0, 0.0, 1.2, 0.1, 0.0, 0.2, 1.1, 0.05;
        vibrational = gpr::optim::vibrationalComplement(reference, masses);
        if (vibrational.cols() != 3)
            throw std::runtime_error("model surface is not a nonlinear triatomic");
    }

    Eigen::VectorXd coordinates(const Eigen::VectorXd& position) const
    {
        return vibrational.transpose() * (position - reference);
    }

    Eigen::VectorXd position(const Eigen::VectorXd& q) const
    {
        return reference + vibrational * q;
    }

    Eigen::VectorXd gradient(const Eigen::VectorXd& position) const
    {
        const Eigen::VectorXd q = coordinates(position);
        Eigen::VectorXd g(3);
        g(0) = -q(0);
        g(1) = -0.2 * q(1) + 2.0 * q(1) * q(1) * q(1);
        g(2) = q(2);
        return vibrational * g;
    }
};

gpr::neb::VibrationalIndexMeasurement measureAt(const ModelSurface& surface,
                                                const Eigen::VectorXd& position,
                                                double move)
{
    return gpr::neb::measureVibrationalIndex(
        position, surface.masses, 1.0e-3, move,
        [&](const Eigen::VectorXd& point) { return surface.gradient(point); });
}

Eigen::VectorXd relaxForce(const ModelSurface& surface, Eigen::VectorXd position,
                           int cap)
{
    for (int step = 0; step < cap; ++step) {
        const Eigen::VectorXd q = surface.coordinates(position);
        const double q1 = q(1);
        const double slope = -0.2 + 6.0 * q1 * q1;
        if (!(std::abs(slope) > 1.0e-12)) break;
        const double g1 = -0.2 * q1 + 2.0 * q1 * q1 * q1;
        Eigen::VectorXd next = q;
        next(0) = 0.0;
        next(1) = q1 - g1 / slope;
        next(2) = 0.0;
        position = surface.position(next);
        if (surface.gradient(position).norm() < 1.0e-10) break;
    }
    return position;
}

}  // namespace

TEST(VibrationalIndexGate, ForceQuietIndexTwoIsRefusedAndLeft)
{
    ModelSurface surface;
    const Eigen::VectorXd origin = surface.reference;
    const Eigen::VectorXd force = surface.gradient(origin);
    EXPECT_LT(force.norm(), 1.0e-12);

    const auto refused = measureAt(surface, origin, 0.25);
    ASSERT_TRUE(refused.measured) << refused.reason;
    EXPECT_FALSE(refused.pass);
    EXPECT_EQ(refused.negative, 2);
    EXPECT_EQ(refused.unresolved, 0);
    EXPECT_EQ(refused.force_calls, 2 * ModelSurface::dof);
    EXPECT_LT(refused.resolution, 0.05);
    ASSERT_EQ(refused.step.size(), origin.size());
    const Eigen::VectorXd along = surface.coordinates(origin + refused.step);
    EXPECT_GT(std::abs(along(1)), std::abs(along(0)));
    EXPECT_GT(std::abs(along(1)), std::abs(along(2)));

    EXPECT_EQ(gpr::neb::decideIndexGate(false, false),
              gpr::neb::IndexGateAction::Exhausted);
    EXPECT_EQ(gpr::neb::decideIndexGate(false, true),
              gpr::neb::IndexGateAction::Continue);

    const auto continued = relaxForce(surface, origin + refused.step, 8);
    EXPECT_GT((continued - origin).norm(), 1.0e-3);
    const auto accepted = measureAt(surface, continued, 0.05);
    ASSERT_TRUE(accepted.measured) << accepted.reason;
    EXPECT_TRUE(accepted.pass);
    EXPECT_EQ(accepted.negative, 1);
    EXPECT_EQ(accepted.unresolved, 0);
    EXPECT_EQ(accepted.step.size(), 0);
    EXPECT_EQ(accepted.force_calls, 2 * ModelSurface::dof);
}

TEST(VibrationalIndexGate, EmptyMovingSetUsesTheTrueStencil)
{
    // A standard-mode session never loads atoms_mov. The band row is still
    // the full Cartesian geometry. Asking that GP for a surrogate variance
    // used to throw "moving-atom gradient index is outside the moving-atom
    // geometry" because derivative channels were read as moving-atom indices.
    ModelSurface surface;
    Eigen::VectorXd q = Eigen::VectorXd::Zero(3);
    q(1) = std::sqrt(0.1);
    const Eigen::VectorXd saddle = surface.position(q);
    ASSERT_LT(surface.gradient(saddle).norm(), 1.0e-12);

    gpr::AtomsConfiguration atoms;
    gpr::GaussianProcessRegression gp;
    const gpr::neb::NEBOracle oracle =
        [&](const Eigen::VectorXd& point) {
            return std::pair<double, Eigen::VectorXd>{0.0, surface.gradient(point)};
        };
    const auto decision = gpr::neb::decideVibrationalIndex(
        saddle, surface.gradient(saddle), &atoms, &gp,
        std::numeric_limits<double>::quiet_NaN(), 1.0e-6, 0.05, 1.0e-3,
        &oracle);
    EXPECT_TRUE(decision.checked);
    EXPECT_TRUE(decision.accept);
    EXPECT_STREQ(decision.source, "true");
    EXPECT_EQ(decision.negative, 1);
    EXPECT_GT(decision.true_calls, 0);
}

TEST(VibrationalIndexGate, IndexOneSaddlePassesUnchanged)
{
    ModelSurface surface;
    Eigen::VectorXd q = Eigen::VectorXd::Zero(3);
    q(1) = std::sqrt(0.1);
    const Eigen::VectorXd saddle = surface.position(q);
    EXPECT_LT(surface.gradient(saddle).norm(), 1.0e-12);

    const auto measured = measureAt(surface, saddle, 0.05);
    ASSERT_TRUE(measured.measured) << measured.reason;
    EXPECT_TRUE(measured.pass);
    EXPECT_EQ(measured.negative, 1);
    EXPECT_EQ(measured.unresolved, 0);
    EXPECT_EQ(measured.positive, 2);
    EXPECT_EQ(measured.step.size(), 0);
    EXPECT_EQ(measured.force_calls, 2 * ModelSurface::dof);
    EXPECT_EQ(gpr::neb::decideIndexGate(true, false),
              gpr::neb::IndexGateAction::Accept);
    EXPECT_LT((saddle - surface.position(q)).norm(), 1.0e-15);
}

TEST(VibrationalIndexGate, StencilResolutionLeavesAModeUnresolved)
{
    const auto unresolved_pair =
        gpr::neb::classifyVibrationalIndex(Eigen::Vector2d(-1.0e-3, 1.0), 1.0e-3);
    EXPECT_FALSE(unresolved_pair.pass);
    EXPECT_EQ(unresolved_pair.negative, 0);
    EXPECT_EQ(unresolved_pair.unresolved, 1);

    const auto inside = gpr::neb::classifyVibrationalIndex(
        Eigen::Vector2d(-1.0, 1.0e-4), 1.0e-3);
    EXPECT_FALSE(inside.pass);
    EXPECT_EQ(inside.negative, 1);
    EXPECT_EQ(inside.unresolved, 1);

    const auto clear = gpr::neb::classifyVibrationalIndex(
        Eigen::Vector2d(-1.0, 1.0e-2), 1.0e-3);
    EXPECT_TRUE(clear.pass);
    EXPECT_EQ(clear.negative, 1);
    EXPECT_EQ(clear.unresolved, 0);

    ModelSurface surface;
    Eigen::VectorXd q = Eigen::VectorXd::Zero(3);
    q(1) = std::sqrt(0.1);
    const auto measured = measureAt(surface, surface.position(q), 0.05);
    ASSERT_TRUE(measured.measured) << measured.reason;
    ASSERT_TRUE(measured.pass);
    ASSERT_GE(measured.curvatures.size(), 2);
    const double second = std::abs(measured.curvatures(1));
    const auto raised = gpr::neb::classifyVibrationalIndex(
        measured.curvatures, second + measured.resolution);
    EXPECT_FALSE(raised.pass);
    EXPECT_GT(raised.unresolved, 0);
}

// A quadratic in the vibrational complement. lambda(i) is the curvature
// along vibrational column i. Masses are one, so the mass-weighted and
// Cartesian curvatures agree.
struct QuadraticSurface {
    ModelSurface frame;
    Eigen::Vector3d lambda = Eigen::Vector3d::Ones();

    Eigen::VectorXd gradient(const Eigen::VectorXd& position) const
    {
        const Eigen::VectorXd q = frame.coordinates(position);
        return frame.vibrational * lambda.cwiseProduct(q);
    }

    double energy(const Eigen::VectorXd& position) const
    {
        const Eigen::VectorXd q = frame.coordinates(position);
        return 0.5 * q.dot(lambda.cwiseProduct(q));
    }

    Eigen::VectorXd mode(int column) const
    {
        return frame.vibrational.col(column);
    }
};

gpr::neb::DirectionalCurvatureScreen probeQuadratic(
    const QuadraticSurface& surface, const Eigen::VectorXd* second,
    double force_noise)
{
    const Eigen::VectorXd gradient = surface.gradient(surface.frame.reference);
    const auto oracle = [&](const Eigen::VectorXd& point) {
        return std::pair<double, Eigen::VectorXd>{surface.energy(point),
                                                   surface.gradient(point)};
    };
    return gpr::neb::screenDirectionalCurvature(
        surface.frame.reference, surface.frame.masses, surface.mode(0), second,
        &gradient, surface.energy(surface.frame.reference), 1.0e-3, 0.05,
        force_noise, oracle);
}

TEST(VibrationalIndexGate, CurvatureResolutionIsTheMeasuredDisagreement)
{
    const double resolution = gpr::neb::directionalCurvatureResolution(
        0.02, -0.02, 0.01, 1.0, 0.0);
    EXPECT_NEAR(resolution, 0.04, 1.0e-15);
    EXPECT_EQ(gpr::neb::classifyDirectionalCurvature(0.02, resolution),
              gpr::neb::DirectionalCurvatureSign::Unresolved);
    EXPECT_EQ(gpr::neb::classifyDirectionalCurvature(-0.02, resolution),
              gpr::neb::DirectionalCurvatureSign::Unresolved);
    const double clear = gpr::neb::directionalCurvatureResolution(
        1.0, 1.0, 0.01, 1.0, 0.0);
    EXPECT_LT(clear, 1.0);
    EXPECT_EQ(gpr::neb::classifyDirectionalCurvature(1.0, clear),
              gpr::neb::DirectionalCurvatureSign::Positive);
    EXPECT_EQ(gpr::neb::classifyDirectionalCurvature(-1.0, clear),
              gpr::neb::DirectionalCurvatureSign::Negative);
}

TEST(VibrationalIndexGate, PrescreenRejectsAPositiveDimerModeBeforeTheStencil)
{
    QuadraticSurface surface;
    surface.lambda << 2.0, 3.0, 4.0;
    const auto screened = probeQuadratic(surface, nullptr, 0.0);
    ASSERT_TRUE(screened.measured) << screened.reason;
    EXPECT_TRUE(screened.reject);
    EXPECT_EQ(screened.negative, 0);
    EXPECT_EQ(screened.calls, 2);
    EXPECT_NEAR(screened.curvature, 2.0, 1.0e-9);
    EXPECT_EQ(screened.step.size(), surface.frame.reference.size());

    gpr::AtomsConfiguration atoms;
    gpr::GaussianProcessRegression gp;
    int oracle_calls = 0;
    const gpr::neb::NEBOracle oracle = [&](const Eigen::VectorXd& point) {
        ++oracle_calls;
        return std::pair<double, Eigen::VectorXd>{surface.energy(point),
                                                   surface.gradient(point)};
    };
    const Eigen::VectorXd mode = surface.mode(0);
    const Eigen::VectorXd gradient = surface.gradient(surface.frame.reference);
    const auto decision = gpr::neb::decideVibrationalIndex(
        surface.frame.reference, gradient, &atoms, &gp,
        std::numeric_limits<double>::quiet_NaN(), 1.0e-6, 0.05, 1.0e-3,
        &oracle, nullptr, 0, true, &mode, 0.0, 0.0);
    EXPECT_TRUE(decision.checked);
    EXPECT_FALSE(decision.accept);
    EXPECT_STREQ(decision.source, "screen");
    EXPECT_EQ(decision.negative, 0);
    EXPECT_EQ(decision.true_calls, 2);
    EXPECT_EQ(oracle_calls, 2);
}

TEST(VibrationalIndexGate, PrescreenRejectsTwoNegativeDirectionsBeforeTheStencil)
{
    QuadraticSurface surface;
    surface.lambda << -1.0, -0.2, 1.0;
    const Eigen::VectorXd second = surface.mode(1);
    const auto screened = probeQuadratic(surface, &second, 0.0);
    ASSERT_TRUE(screened.measured) << screened.reason;
    EXPECT_TRUE(screened.reject);
    EXPECT_EQ(screened.negative, 2);
    EXPECT_EQ(screened.calls, 4);
    EXPECT_LT(screened.second, -screened.asymmetry);
    EXPECT_EQ(screened.step.size(), surface.frame.reference.size());
}

TEST(VibrationalIndexGate, PrescreenDoesNotAcceptAnIndexOneSaddle)
{
    QuadraticSurface surface;
    surface.lambda << -1.0, 0.4, 1.0;
    const Eigen::VectorXd transverse = surface.mode(1);
    const auto screened = probeQuadratic(surface, &transverse, 0.0);
    ASSERT_TRUE(screened.measured) << screened.reason;
    EXPECT_FALSE(screened.reject);
    EXPECT_EQ(screened.calls, 4);
    EXPECT_LT(screened.curvature, 0.0);

    gpr::AtomsConfiguration atoms;
    gpr::GaussianProcessRegression gp;
    const gpr::neb::NEBOracle oracle = [&](const Eigen::VectorXd& point) {
        return std::pair<double, Eigen::VectorXd>{surface.energy(point),
                                                   surface.gradient(point)};
    };
    const Eigen::VectorXd mode = surface.mode(0);
    const Eigen::VectorXd gradient = surface.gradient(surface.frame.reference);
    const auto decide = [&](bool prescreen) {
        return gpr::neb::decideVibrationalIndex(
            surface.frame.reference, gradient, &atoms, &gp,
            std::numeric_limits<double>::quiet_NaN(), 1.0e-6, 0.05, 1.0e-3,
            &oracle, nullptr, 0, prescreen, &mode, 0.0, 0.0);
    };
    const auto off = decide(false);
    const auto on = decide(true);
    EXPECT_TRUE(off.checked);
    EXPECT_TRUE(off.accept);
    EXPECT_STREQ(off.source, "true");
    EXPECT_EQ(off.negative, 1);
    EXPECT_TRUE(on.checked);
    EXPECT_TRUE(on.accept);
    EXPECT_STREQ(on.source, "true");
    EXPECT_EQ(on.negative, 1);
    EXPECT_EQ(on.true_calls, off.true_calls + 2);
}

TEST(VibrationalIndexGate, PrescreenKeepsACurvatureInsideTheForceNoise)
{
    QuadraticSurface surface;
    surface.lambda << 2.0, 3.0, 4.0;
    const auto screened = probeQuadratic(surface, nullptr, 1.0);
    ASSERT_TRUE(screened.measured) << screened.reason;
    EXPECT_FALSE(screened.reject);
    EXPECT_EQ(screened.calls, 2);
    EXPECT_GT(screened.resolution, std::abs(screened.curvature));
}
