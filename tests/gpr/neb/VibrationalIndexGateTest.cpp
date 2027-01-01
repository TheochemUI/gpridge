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

TEST(VibrationalIndexGate, AnchoredGateOnlyCountsMeasuredDirections)
{
    const Eigen::VectorXd point = Eigen::VectorXd::Zero(6);
    const Eigen::Vector2d masses(1.0, 4.0);
    Eigen::MatrixXd columns = Eigen::MatrixXd::Identity(6, 6);
    columns(0, 0) = -8.0;
    columns(3, 3) = -4.0;
    columns(4, 4) = 12.0;
    columns(5, 5) = -40.0;
    // The last column is reconstructed. Its antisymmetry and negative
    // diagonal provide no evidence about the two measured axes.
    columns(3, 5) = 80.0;
    const Eigen::MatrixXd directions =
        Eigen::MatrixXd::Identity(6, 6).middleCols(3, 2);
    const Eigen::VectorXi frozen = Eigen::Vector2i(1, 0);
    for (const bool packed: {false, true}) {
        const auto gate = gpr::neb::indexFromCartesianColumns(
            columns, point, masses, 0.1, nullptr, packed ? nullptr : &frozen,
            packed, &directions);
        ASSERT_TRUE(gate.measured) << gate.reason;
        ASSERT_TRUE(gate.pass);
        ASSERT_EQ(gate.curvatures.size(), 2);
        EXPECT_DOUBLE_EQ(gate.curvatures(0), -1.0);
        EXPECT_DOUBLE_EQ(gate.curvatures(1), 3.0);
        EXPECT_EQ(gate.step.size(), 0);
    }
}

TEST(VibrationalIndexGate, MissingDirectionCannotSupplyANegativeMode)
{
    const Eigen::Vector3d point = Eigen::Vector3d::Zero();
    const Eigen::VectorXd masses = Eigen::VectorXd::Ones(1);
    Eigen::MatrixXd columns = Eigen::MatrixXd::Identity(3, 3);
    columns(2, 2) = -1.0;
    Eigen::MatrixXd directions = Eigen::MatrixXd::Identity(3, 3);
    directions.col(2) = directions.col(1);
    const auto evaluate = [&] {
        return gpr::neb::indexFromCartesianColumns(
            columns, point, masses, 0.1, nullptr, nullptr, true, &directions);
    };
    const auto gate = evaluate();
    ASSERT_TRUE(gate.measured);
    EXPECT_FALSE(gate.pass);
    EXPECT_EQ(gate.positive, 2);
    EXPECT_EQ(gate.negative, 0);
    ASSERT_EQ(gate.step.size(), 3);
    EXPECT_EQ(gate.step(2), 0.0);
    directions(2, 2) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(evaluate().measured);
    directions.resize(2, 1);
    directions.setOnes();
    EXPECT_FALSE(evaluate().measured);
    directions.resize(3, 0);
    EXPECT_FALSE(evaluate().measured);
}

TEST(VibrationalIndexGate, FrozenRowsConstrainMeasuredLinearCombinations)
{
    const Eigen::VectorXd point = Eigen::VectorXd::Zero(6);
    const Eigen::Vector2d masses(1.0, 1.0);
    const Eigen::VectorXi frozen = Eigen::Vector2i(0, 1);
    Eigen::MatrixXd columns = Eigen::MatrixXd::Identity(6, 6);
    columns(0, 0) = -1.0;
    Eigen::MatrixXd directions = Eigen::MatrixXd::Zero(6, 2);
    directions(0, 0) = directions(3, 0) = directions(3, 1) = 1.0;
    const auto evaluate = [&] {
        return gpr::neb::indexFromCartesianColumns(
            columns, point, masses, 0.1, nullptr, &frozen, false, &directions);
    };
    // Only the difference of the two columns leaves the frozen atom fixed.
    const auto held = evaluate();
    ASSERT_TRUE(held.measured);
    ASSERT_TRUE(held.pass);
    ASSERT_EQ(held.curvatures.size(), 1);
    EXPECT_DOUBLE_EQ(held.curvatures(0), -1.0);
    directions.conservativeResize(6, 1);
    EXPECT_FALSE(evaluate().measured);
}

TEST(VibrationalIndexGate, FrozenStepFollowsTheSofterMovingMode)
{
    const Eigen::VectorXd point = Eigen::VectorXd::Zero(6);
    const Eigen::Vector2d masses(4.0, 9.0);
    const Eigen::VectorXi frozen = Eigen::Vector2i(0, 1);
    Eigen::MatrixXd columns = Eigen::MatrixXd::Identity(6, 6);
    columns(0, 0) = -16.0;
    columns(1, 1) = -4.0;
    columns(4, 4) = -9.0;
    const Eigen::VectorXd gradient = Eigen::VectorXd::Unit(6, 1);
    const auto gate = gpr::neb::indexFromCartesianColumns(
        columns, point, masses, 0.125, &gradient, &frozen);
    ASSERT_TRUE(gate.measured);
    EXPECT_FALSE(gate.pass);
    EXPECT_EQ(gate.negative, 2);
    EXPECT_EQ(gate.positive, 1);
    ASSERT_EQ(gate.step.size(), 6);
    EXPECT_EQ(gate.step, -0.125 * gradient);
}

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
            throw std::runtime_error(
                "model surface is not a nonlinear triatomic");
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

gpr::neb::VibrationalIndexMeasurement measureAt(
    const ModelSurface& surface, const Eigen::VectorXd& position, double move,
    gpr::optim::VibrationalStencil mode =
        gpr::optim::VibrationalStencil::Vibrational)
{
    return gpr::neb::measureVibrationalIndex(
        position, surface.masses, 1.0e-3, move,
        [&](const Eigen::VectorXd& point) { return surface.gradient(point); },
        nullptr, nullptr, mode);
}

Eigen::VectorXd relaxForce(const ModelSurface& surface,
                           Eigen::VectorXd position, int cap)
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

// The opt-in vibrational stencil: the three vibrations of the triatomic,
// displaced both ways, and the center gradient the rigid columns are
// rebuilt about. The default full stencil displaces every coordinate and
// does not add that center call.
constexpr int kStencilCalls = 2 * 3 + 1;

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
    EXPECT_EQ(refused.force_calls, kStencilCalls);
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
    EXPECT_EQ(accepted.force_calls, kStencilCalls);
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
    const gpr::neb::NEBOracle oracle = [&](const Eigen::VectorXd& point) {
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
    EXPECT_EQ(decision.true_calls, 2 * ModelSurface::dof);
}

TEST(VibrationalIndexGate, DefaultFullDisplacesEveryCoordinate)
{
    ModelSurface surface;
    const auto refused = measureAt(surface, surface.reference, 0.25,
                                   gpr::optim::VibrationalStencil::Full);
    ASSERT_TRUE(refused.measured) << refused.reason;
    EXPECT_FALSE(refused.pass);
    EXPECT_EQ(refused.negative, 2);
    EXPECT_EQ(refused.unresolved, 0);
    EXPECT_EQ(refused.force_calls, 2 * ModelSurface::dof);

    Eigen::VectorXd q = Eigen::VectorXd::Zero(3);
    q(1) = std::sqrt(0.1);
    const auto accepted = measureAt(surface, surface.position(q), 0.05,
                                    gpr::optim::VibrationalStencil::Full);
    ASSERT_TRUE(accepted.measured) << accepted.reason;
    EXPECT_TRUE(accepted.pass);
    EXPECT_EQ(accepted.negative, 1);
    EXPECT_EQ(accepted.unresolved, 0);
    EXPECT_EQ(accepted.force_calls, 2 * ModelSurface::dof);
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
    EXPECT_EQ(measured.force_calls, kStencilCalls);
    EXPECT_EQ(gpr::neb::decideIndexGate(true, false),
              gpr::neb::IndexGateAction::Accept);
    EXPECT_LT((saddle - surface.position(q)).norm(), 1.0e-15);
}

TEST(VibrationalIndexGate, StencilResolutionLeavesAModeUnresolved)
{
    const auto unresolved_pair = gpr::neb::classifyVibrationalIndex(
        Eigen::Vector2d(-1.0e-3, 1.0), 1.0e-3);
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

TEST(VibrationalIndexGate, LanczosCertifiesIndexOneAndEscapesIndexTwo)
{
    ModelSurface surface;
    const Eigen::VectorXd origin = surface.reference;
    const Eigen::VectorXd zero_grad = surface.gradient(origin);
    ASSERT_LT(zero_grad.norm(), 1.0e-12);

    const auto refused = gpr::neb::measureVibrationalIndex(
        origin, surface.masses, 1.0e-3, 0.25,
        [&](const Eigen::VectorXd& point) { return surface.gradient(point); },
        &zero_grad, nullptr, gpr::optim::VibrationalStencil::Lanczos);
    ASSERT_TRUE(refused.measured) << refused.reason;
    EXPECT_FALSE(refused.pass);
    EXPECT_EQ(refused.negative, 2);
    EXPECT_EQ(refused.unresolved, 0);
    ASSERT_EQ(refused.step.size(), origin.size());
    const Eigen::VectorXd along = surface.coordinates(origin + refused.step);
    EXPECT_GT(std::abs(along(1)), std::abs(along(0)));
    EXPECT_GT(std::abs(along(1)), std::abs(along(2)));

    const auto continued = relaxForce(surface, origin + refused.step, 8);
    const Eigen::VectorXd saddle_grad = surface.gradient(continued);
    const auto accepted = gpr::neb::measureVibrationalIndex(
        continued, surface.masses, 1.0e-3, 0.05,
        [&](const Eigen::VectorXd& point) { return surface.gradient(point); },
        &saddle_grad, nullptr, gpr::optim::VibrationalStencil::Lanczos);
    ASSERT_TRUE(accepted.measured) << accepted.reason;
    EXPECT_TRUE(accepted.pass);
    EXPECT_EQ(accepted.negative, 1);
    EXPECT_EQ(accepted.unresolved, 0);
    EXPECT_EQ(accepted.step.size(), 0);
}

TEST(VibrationalIndexGate, LanczosRequiresAResolvedPositiveSecondMode)
{
    const ModelSurface surface;
    const Eigen::VectorXd zero = Eigen::VectorXd::Zero(ModelSurface::dof);
    for (const double second: {-5.0e-4, 0.0, 5.0e-4, 0.2}) {
        SCOPED_TRACE(second);
        const auto gradient = [&](const Eigen::VectorXd& x) -> Eigen::VectorXd {
            const Eigen::Vector3d q = surface.coordinates(x);
            return surface.vibrational * Eigen::Vector3d(-q(0), second * q(1),
                                                         q(2));
        };
        const auto measured = gpr::neb::measureVibrationalIndex(
            surface.reference, surface.masses, 1.0e-3, 0.05, gradient, &zero,
            nullptr, gpr::optim::VibrationalStencil::Lanczos);
        ASSERT_TRUE(measured.measured) << measured.reason;
        ASSERT_EQ(measured.curvatures.size(), 3);
        EXPECT_NEAR(measured.curvatures(1), second, 1.0e-10);
        const bool resolved = second == 0.2;
        EXPECT_EQ(measured.negative, 1);
        EXPECT_EQ(measured.positive, resolved ? 2 : 1);
        EXPECT_EQ(measured.unresolved, resolved ? 0 : 1);
        EXPECT_EQ(measured.pass, resolved);
        if (!resolved) {
            ASSERT_EQ(measured.soft_mode, 1);
            ASSERT_EQ(measured.step.size(), ModelSurface::dof);
            EXPECT_NEAR(std::abs(surface.vibrational.col(1).dot(measured.step)),
                        0.05, 1.0e-10);
        }
    }
}

TEST(VibrationalIndexGate, LanczosDecideVibrationalIndexUsesTrueBlockLanczos)
{
    ModelSurface surface;
    Eigen::VectorXd q = Eigen::VectorXd::Zero(3);
    q(1) = std::sqrt(0.1);
    const Eigen::VectorXd saddle = surface.position(q);

    gpr::AtomsConfiguration atoms;
    gpr::GaussianProcessRegression gp;
    int calls = 0;
    const gpr::neb::NEBOracle oracle = [&](const Eigen::VectorXd& point) {
        ++calls;
        return std::pair<double, Eigen::VectorXd>{0.0, surface.gradient(point)};
    };
    const auto decision = gpr::neb::decideVibrationalIndex(
        saddle, surface.gradient(saddle), &atoms, &gp,
        std::numeric_limits<double>::quiet_NaN(), 1.0e-6, 0.05, 1.0e-3, &oracle,
        nullptr, 0, gpr::optim::VibrationalStencil::Lanczos);
    EXPECT_TRUE(decision.checked);
    EXPECT_TRUE(decision.accept);
    EXPECT_STREQ(decision.source, "true");
    EXPECT_EQ(decision.negative, 1);
    EXPECT_EQ(decision.true_calls, calls);
    EXPECT_GT(decision.true_calls, 0);
}

TEST(VibrationalIndexGate, LanczosReportsStiffDiatomicStretchAbovePadding)
{
    Eigen::VectorXd pos(6);
    pos << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    const Eigen::Vector2d masses(1.0, 1.0);
    const Eigen::VectorXd center = Eigen::VectorXd::Zero(6);
    int calls = 0;
    const gpr::neb::NEBHvpOracle action =
        [&](const Eigen::VectorXd&, const Eigen::VectorXd& direction)
        -> Eigen::VectorXd {
        ++calls;
        return 24000.0 * direction;
    };
    const auto result = gpr::neb::detail::measureLanczosIndex(
        pos, masses, 1.0e-3, 0.05, {}, &center, nullptr, nullptr, nullptr,
        false, false, &action);
    const auto& measured = result.measurement;
    ASSERT_TRUE(measured.measured) << measured.reason;
    ASSERT_EQ(measured.curvatures.size(), 1);
    EXPECT_NEAR(measured.curvatures(0), 24000.0, 1.0e-9);
    EXPECT_FALSE(measured.pass);
    EXPECT_EQ(measured.positive, 1);
    EXPECT_GT(calls, 0);
    EXPECT_EQ(measured.force_calls, calls);
}

TEST(VibrationalIndexGate, LanczosProjectsRigidRotationsOnNonStationaryDiatomic)
{
    // Radial double well V(r) = 4 (r - 1)^2 (r - 2)^2 on two atoms, saddle
    // at r = 1.5. Slightly past the saddle (r = 1.505), dV/dr < 0 gives two
    // negative Cartesian rotational eigenvalues (dV/dr)/r < -negative_tol,
    // which vibrational projection must exclude so the index stays 1.
    Eigen::VectorXd pos(6);
    pos << 0.0, 0.0, 0.0, 1.505, 0.0, 0.0;
    const Eigen::VectorXd masses = Eigen::Vector2d(1.008, 1.008);
    const auto grad_fn = [](const Eigen::VectorXd& x) {
        const Eigen::Vector3d d = x.segment<3>(3) - x.segment<3>(0);
        const double r = d.norm();
        const double u = (r - 1.0) * (r - 2.0);
        const double dv = 8.0 * u * (2.0 * r - 3.0);
        const Eigen::Vector3d g1 = dv * d / r;
        Eigen::VectorXd g(6);
        g.segment<3>(0) = -g1;
        g.segment<3>(3) = g1;
        return g;
    };
    const Eigen::VectorXd g0 = grad_fn(pos);
    ASSERT_GT(g0.norm(), 0.01);
    ASSERT_LT(g0.norm(), 0.05);

    int calls = 0;
    const auto measured = gpr::neb::measureVibrationalIndex(
        pos, masses, 1.0e-2, 0.05,
        [&](const Eigen::VectorXd& point) {
            ++calls;
            return grad_fn(point);
        },
        &g0, nullptr, gpr::optim::VibrationalStencil::Lanczos);
    ASSERT_TRUE(measured.measured) << measured.reason;
    EXPECT_TRUE(measured.pass);
    EXPECT_EQ(measured.negative, 1);
    EXPECT_EQ(measured.unresolved, 0);
    EXPECT_EQ(measured.force_calls, calls);
    EXPECT_LE(calls, 4);
}
