// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <utility>
#include <vector>

#include "../../../gpr/optimization/EndpointConnectivity.h"

namespace {

// Three atoms of different elements. Atom 2 moves on a double well along x;
// the other coordinates are pinned. The deposited reactant is the left
// minimum with atom 2 shifted toward the barrier, far enough that its
// Kabsch RMSD to the minimum exceeds 0.30 Å, and still inside that well
// so the same minimizer returns it there.
struct DoubleWell {
    std::vector<int> numbers{8, 6, 1};
    Eigen::VectorXd masses = Eigen::VectorXd::Ones(3);
    double height = 40.0;
    double pin = 20.0;
    double soft = 2.0;
    double bond = 1.5;
    double left = 0.0;
    double right = 2.0;

    // `bend` is an in-basin displacement of atom 2 along z. It is not the
    // reaction coordinate, so a large bend still relaxes to the same well.
    Eigen::VectorXd geometry(double reaction, double bend = 0.0) const
    {
        Eigen::VectorXd x(9);
        x << 0.0, 0.0, 0.0, 0.0, bond, 0.0, reaction, 0.0, bend;
        return x;
    }

    std::pair<double, Eigen::VectorXd> operator()(const Eigen::VectorXd& x) const
    {
        const double x0 = x(0), y0 = x(1), z0 = x(2);
        const double x1 = x(3), y1 = x(4), z1 = x(5);
        const double x2 = x(6), y2 = x(7), z2 = x(8);
        const double f = (x2 - left) * (x2 - right);
        const double energy = pin * (x0 * x0 + y0 * y0 + z0 * z0) +
                              pin * (x1 * x1 + (y1 - bond) * (y1 - bond) +
                                     z1 * z1) +
                              pin * y2 * y2 + soft * z2 * z2 + height * f * f;
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(9);
        gradient(0) = 2.0 * pin * x0;
        gradient(1) = 2.0 * pin * y0;
        gradient(2) = 2.0 * pin * z0;
        gradient(3) = 2.0 * pin * x1;
        gradient(4) = 2.0 * pin * (y1 - bond);
        gradient(5) = 2.0 * pin * z1;
        const double fp = (x2 - right) + (x2 - left);
        gradient(6) = 2.0 * height * f * fp;
        gradient(7) = 2.0 * pin * y2;
        gradient(8) = 2.0 * soft * z2;
        return {energy, gradient};
    }
};

double depositedBend(const DoubleWell& surface, double target_rmsd)
{
    double low = 0.0;
    double high = 2.0;
    for (int i = 0; i < 40; ++i) {
        const double mid = 0.5 * (low + high);
        const double rmsd = gpr::optim::permutationAwareRmsd(
            surface.geometry(surface.left), surface.geometry(surface.left, mid),
            surface.numbers);
        if (rmsd < target_rmsd) low = mid;
        else high = mid;
    }
    return 0.5 * (low + high);
}

}  // namespace

TEST(EndpointConnectivity, IdenticalAtomsMayBeReordered)
{
    Eigen::VectorXd reference(9);
    reference << 0.0, 0.0, 0.0, 1.1, 0.2, 0.0, -0.4, 0.8, 0.1;
    Eigen::VectorXd swapped = reference;
    swapped.segment<3>(3) = reference.segment<3>(6);
    swapped.segment<3>(6) = reference.segment<3>(3);
    const std::vector<int> numbers{8, 1, 1};
    EXPECT_NEAR(gpr::optim::permutationAwareRmsd(reference, swapped, numbers),
                0.0, 1e-10);
}

// Papers' CI-NEB CH3O saddle (bead 9 of package daa1fe27) walks to a
// reactant isomer 0.340 Å from the deposited reactant and 0.746 Å from
// the product. The reverse end is 0.0004 Å from the deposited product.
// A fixed 0.30 Å ball around the deposit rejects the forward end.
TEST(EndpointConnectivity, DepositedShiftPastPointThreeStillConnects)
{
    DoubleWell surface;
    const double bend = depositedBend(surface, 0.340);
    const Eigen::VectorXd reactant = surface.geometry(surface.left);
    const Eigen::VectorXd deposited = surface.geometry(surface.left, bend);
    const Eigen::VectorXd product = surface.geometry(surface.right);
    const double deposited_rmsd = gpr::optim::permutationAwareRmsd(
        reactant, deposited, surface.numbers);
    EXPECT_GT(deposited_rmsd, 0.30);
    EXPECT_NEAR(deposited_rmsd, 0.340, 2e-3);

    const double tolerance = 0.005;
    gpr::optim::RelaxedEndpointCache cache;
    const auto report = gpr::optim::reportEndpointConnectivity(
        surface.geometry(0.5 * (surface.left + surface.right)), surface.masses,
        tolerance, deposited, product, surface.numbers,
        [&](const Eigen::VectorXd& x) { return surface(x); }, &cache);
    EXPECT_TRUE(report.reported) << gpr::optim::formatEndpointConnectivity(report);
    EXPECT_FALSE(report.ambiguous) << gpr::optim::formatEndpointConnectivity(report);
    EXPECT_LT(report.forward_force, tolerance);
    EXPECT_LT(report.reverse_force, tolerance);
    const double forward_deposit = std::min(report.deposited_forward_reactant,
                                            report.deposited_reverse_reactant);
    EXPECT_GT(forward_deposit, 0.30);
    EXPECT_FALSE(gpr::optim::insideEndpointBall(0.340, 0.746, 0.30));
    EXPECT_TRUE(report.connected) << gpr::optim::formatEndpointConnectivity(report);
    EXPECT_LT(std::min(report.forward_reactant, report.reverse_reactant),
              report.reactant_ball);
    EXPECT_LT(std::min(report.forward_product, report.reverse_product),
              report.product_ball);

    const int calls_after_cache = report.calls;
    const auto again = gpr::optim::reportEndpointConnectivity(
        surface.geometry(0.5 * (surface.left + surface.right)), surface.masses,
        tolerance, deposited, product, surface.numbers,
        [&](const Eigen::VectorXd& x) { return surface(x); }, &cache);
    EXPECT_TRUE(again.connected);
    EXPECT_LT(again.calls, calls_after_cache);
}

// HF abstraction. The deposited reactant is a force-quiet saddle: the
// gradient is zero and the curvature along z is negative, above the
// stencil resolution. The IRC from the reaction saddle reaches the
// true well. Leaving that negative mode is what makes the deposit the
// same point.
struct DepositSaddle {
    std::vector<int> numbers{8, 6, 1};
    Eigen::VectorXd masses = Eigen::VectorXd::Ones(3);
    double height = 40.0;
    double pin = 20.0;
    double bond = 1.5;
    double curvature = 4.0;
    double well = 0.4;

    Eigen::VectorXd geometry(double reaction, double bend) const
    {
        Eigen::VectorXd x(9);
        // `bend` stretches the bond: atom 0 and atom 1 move by equal
        // and opposite amounts along y.
        x << 0.0, -0.5 * bend, 0.0, 0.0, bond + 0.5 * bend, 0.0, reaction, 0.0,
            0.0;
        return x;
    }

    std::pair<double, Eigen::VectorXd> operator()(const Eigen::VectorXd& x) const
    {
        const double q = x(6);
        const double s = x(4) - x(1) - bond;
        const double quartic = curvature / (2.0 * well * well);
        const double f = q * (q - 2.0);
        const double ds = -curvature * s + 4.0 * quartic * s * s * s;
        double energy = pin * (x(0) * x(0) + x(2) * x(2)) +
                        pin * (x(3) * x(3) + x(5) * x(5)) + pin * x(7) * x(7) +
                        height * f * f - 0.5 * curvature * s * s +
                        quartic * s * s * s * s;
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(9);
        gradient(0) = 2.0 * pin * x(0);
        gradient(2) = 2.0 * pin * x(2);
        gradient(1) = -ds;
        gradient(3) = 2.0 * pin * x(3);
        gradient(4) = ds;
        gradient(5) = 2.0 * pin * x(5);
        const double fp = (q - 2.0) + q;
        gradient(6) = 2.0 * height * f * fp;
        gradient(7) = 2.0 * pin * x(7);
        return {energy, gradient};
    }
};

TEST(EndpointConnectivity, DepositedSaddleIsLeftForTheMinimum)
{
    DepositSaddle surface;
    const double tolerance = 0.005;
    const auto deposit = gpr::optim::spectrumAt(
        surface.geometry(0.0, 0.0), surface.masses, 0.01,
        [&](const Eigen::VectorXd& x, Eigen::VectorXd& gradient) {
            const auto sample = surface(x);
            gradient = sample.second;
            return true;
        });
    ASSERT_TRUE(deposit.ok);
    EXPECT_LT(deposit.lowest, -deposit.resolution);
    const auto report = gpr::optim::reportEndpointConnectivity(
        surface.geometry(1.0, surface.well), surface.masses, tolerance,
        surface.geometry(0.0, 0.0), surface.geometry(2.0, surface.well),
        surface.numbers, [&](const Eigen::VectorXd& x) { return surface(x); });
    EXPECT_TRUE(report.reported) << gpr::optim::formatEndpointConnectivity(report);
    EXPECT_FALSE(report.ambiguous) << gpr::optim::formatEndpointConnectivity(report);
    EXPECT_TRUE(report.connected) << gpr::optim::formatEndpointConnectivity(report);
    EXPECT_LT(report.forward_force, tolerance);
    EXPECT_LT(report.reverse_force, tolerance);
}

// A pure rotation is not an IRC step. HOCl's imaginary mode is about
// half rigid motion in Cartesian; stepping along that part leaves the
// reaction coordinate.
TEST(EndpointConnectivity, RigidRotationIsRemovedFromTheImaginaryMode)
{
    Eigen::VectorXd positions(9);
    positions << 0.0, 0.0, 0.0, 0.0, 1.5, 0.0, 1.2, 0.0, 0.0;
    Eigen::VectorXd rotation = Eigen::VectorXd::Zero(9);
    // Rotation about z: (-y, x, 0) on each atom.
    for (int atom = 0; atom < 3; ++atom) {
        rotation(3 * atom) = -positions(3 * atom + 1);
        rotation(3 * atom + 1) = positions(3 * atom);
    }
    const Eigen::VectorXd projected =
        gpr::optim::projectOutRigidMotions(positions, rotation);
    EXPECT_LT(projected.norm(), 1e-8 * (1.0 + rotation.norm()));

    DoubleWell surface;
    const auto spec = gpr::optim::spectrumAt(
        surface.geometry(1.0), surface.masses, 0.01,
        [&](const Eigen::VectorXd& x, Eigen::VectorXd& gradient) {
            const auto sample = surface(x);
            gradient = sample.second;
            return true;
        });
    ASSERT_TRUE(spec.ok);
    const Eigen::VectorXd internal = gpr::optim::projectOutRigidMotions(
        surface.geometry(1.0), spec.cartesian);
    const Eigen::VectorXd rigid_part = spec.cartesian - internal;
    EXPECT_LT(rigid_part.norm(), internal.norm());
    const auto report = gpr::optim::reportEndpointConnectivity(
        surface.geometry(1.0), surface.masses, 0.005, surface.geometry(0.0),
        surface.geometry(2.0), surface.numbers,
        [&](const Eigen::VectorXd& x) { return surface(x); });
    EXPECT_TRUE(report.connected) << gpr::optim::formatEndpointConnectivity(report);
}

// A long, low barrier. The transverse curvature is larger than the
// barrier, so force/λ_max does not cross it before steepest descent
// stalls. rgmin's L-BFGS has to finish each end inside its ball.
TEST(EndpointConnectivity, StiffValleyReachesBothMinima)
{
    DoubleWell surface;
    surface.right = 6.0;
    surface.height = 4.0;
    const double tolerance = 0.05;
    const double saddle = 0.5 * (surface.left + surface.right);
    const auto spec = gpr::optim::spectrumAt(
        surface.geometry(saddle), surface.masses, 0.01,
        [&](const Eigen::VectorXd& x, Eigen::VectorXd& gradient) {
            const auto sample = surface(x);
            gradient = sample.second;
            return true;
        });
    ASSERT_TRUE(spec.ok);
    ASSERT_LT(spec.curvature, -spec.resolution) << spec.curvature;
    const auto report = gpr::optim::reportEndpointConnectivity(
        surface.geometry(saddle), surface.masses, tolerance,
        surface.geometry(surface.left), surface.geometry(surface.right),
        surface.numbers, [&](const Eigen::VectorXd& x) { return surface(x); });
    EXPECT_TRUE(report.reported) << gpr::optim::formatEndpointConnectivity(report);
    EXPECT_FALSE(report.ambiguous) << gpr::optim::formatEndpointConnectivity(report);
    EXPECT_TRUE(report.connected) << gpr::optim::formatEndpointConnectivity(report);
    EXPECT_LT(report.forward_force, tolerance);
    EXPECT_LT(report.reverse_force, tolerance);
    EXPECT_GT(report.forward_calls, 0);
    EXPECT_GT(report.reverse_calls, 0);
    EXPECT_LT(std::min(report.forward_reactant, report.reverse_reactant),
              report.reactant_ball);
    EXPECT_LT(std::min(report.forward_product, report.reverse_product),
              report.product_ball);
}

// λ_max is the stiff transverse pin. force/λ_max therefore creeps, and
// one direction spends on the order of reach/stencil oracle calls.
// The step that belongs to the descent is slope/k along -g/m, so the
// same valley is crossed in far fewer calls and still reaches both wells.
TEST(EndpointConnectivity, StiffTransverseCurvatureDoesNotSpendTheReach)
{
    DoubleWell surface;
    surface.right = 6.0;
    surface.height = 4.0;
    surface.pin = 80.0;
    const double tolerance = 0.05;
    const double saddle_q = 0.5 * (surface.left + surface.right);
    const double reach =
        (surface.geometry(saddle_q) - surface.geometry(surface.left)).norm();
    const int cap = static_cast<int>(std::ceil(reach / 0.01));
    const auto report = gpr::optim::reportEndpointConnectivity(
        surface.geometry(saddle_q), surface.masses, tolerance,
        surface.geometry(surface.left), surface.geometry(surface.right),
        surface.numbers, [&](const Eigen::VectorXd& x) { return surface(x); });
    EXPECT_TRUE(report.connected) << gpr::optim::formatEndpointConnectivity(report);
    EXPECT_LT(report.forward_force, tolerance);
    EXPECT_LT(report.reverse_force, tolerance);
    EXPECT_LT(report.forward_calls, cap / 5) << report.forward_calls;
    EXPECT_LT(report.reverse_calls, cap / 5) << report.reverse_calls;
}

TEST(EndpointConnectivity, SkippedCertificatePrintsSkippedFields)
{
    gpr::optim::EndpointConnectivityReport report;
    report.skipped = true;
    EXPECT_STREQ(gpr::optim::endpointConnectivityLabel(report), "skipped");
    const std::string text = gpr::optim::formatEndpointConnectivity(report);
    EXPECT_NE(text.find("ball=skipped"), std::string::npos) << text;
    EXPECT_NE(text.find("graph=skipped"), std::string::npos) << text;
}

TEST(EndpointConnectivity, ExpiredBudgetPrintsUnresolved)
{
    DoubleWell surface;
    int seen = 0;
    const std::function<bool()> stop = [&]() { return seen > 20; };
    const auto report = gpr::optim::reportEndpointConnectivity(
        surface.geometry(1.0), surface.masses, 0.005, surface.geometry(0.0),
        surface.geometry(2.0), surface.numbers,
        [&](const Eigen::VectorXd& x) {
            ++seen;
            return surface(x);
        },
        nullptr, 0.01, &stop);
    EXPECT_TRUE(report.unresolved);
    EXPECT_FALSE(report.connected);
    EXPECT_STREQ(gpr::optim::endpointConnectivityLabel(report), "unresolved");
    const std::string text = gpr::optim::formatEndpointConnectivity(report);
    EXPECT_NE(text.find("ball=unresolved"), std::string::npos) << text;
    EXPECT_NE(text.find("graph=unresolved"), std::string::npos) << text;
}

TEST(EndpointConnectivity, WalksToOneBasinAreNotAConnection)
{
    DoubleWell surface;
    const Eigen::VectorXd reactant = surface.geometry(surface.left);
    // Both deposits relax to the reactant well. The walks still reach
    // both wells, so a match against one shared minimum is not a connection.
    const Eigen::VectorXd product = surface.geometry(0.4, 0.0);
    const auto report = gpr::optim::reportEndpointConnectivity(
        surface.geometry(1.0), surface.masses, 0.005, reactant, product,
        surface.numbers, [&](const Eigen::VectorXd& x) { return surface(x); });
    EXPECT_TRUE(report.reported) << gpr::optim::formatEndpointConnectivity(report);
    EXPECT_FALSE(report.connected) << gpr::optim::formatEndpointConnectivity(report);
}
