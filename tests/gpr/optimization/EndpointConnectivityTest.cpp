// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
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

// HF abstraction, the stall: one walk is on the product. The other
// reaches a shelf whose max-atom force is under the search tolerance
// and whose RMSD is outside the harmonic ball of λ_min. The shelf
// still slopes into the reactant, so the same minimizer at the tighter
// force λ_min * stencil / 2 finishes in that well. A fixed widening of
// the ball is not what admits it.
struct Shelf {
    std::vector<int> numbers{8, 6, 1};
    Eigen::VectorXd masses = Eigen::VectorXd::Ones(3);
    double height = 40.0;
    double shelf = 0.4;
    double pin = 20.0;
    double bond = 1.5;
    double left = 0.0;
    double right = 2.0;
    bool third_well = false;

    Eigen::VectorXd geometry(double reaction) const
    {
        Eigen::VectorXd x(9);
        x << 0.0, 0.0, 0.0, 0.0, bond, 0.0, reaction, 0.0, 0.0;
        return x;
    }

    std::pair<double, Eigen::VectorXd> operator()(const Eigen::VectorXd& x) const
    {
        const double q = x(6);
        double energy = pin * (x(0) * x(0) + x(1) * x(1) + x(2) * x(2)) +
                        pin * (x(3) * x(3) + (x(4) - bond) * (x(4) - bond) +
                               x(5) * x(5)) +
                        pin * (x(7) * x(7) + x(8) * x(8));
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(9);
        gradient(0) = 2.0 * pin * x(0);
        gradient(1) = 2.0 * pin * x(1);
        gradient(2) = 2.0 * pin * x(2);
        gradient(3) = 2.0 * pin * x(3);
        gradient(4) = 2.0 * pin * (x(4) - bond);
        gradient(5) = 2.0 * pin * x(5);
        gradient(7) = 2.0 * pin * x(7);
        gradient(8) = 2.0 * pin * x(8);
        // A narrow barrier at q = 1, so the imaginary-mode kick lands on
        // a shelf whose force is under the search tolerance. The first
        // minimizer call then returns without taking a step. The shelf
        // still slopes into the reactant, and the tighter comparison
        // force is below the shelf force, so that call finishes the
        // descent. A third well on the shelf is its own minimum.
        const double barrier = 80.0;
        const double top = 1.0;
        if (std::abs(q - top) <= 0.03) {
            energy += -0.5 * barrier * (q - top) * (q - top);
            gradient(6) = -barrier * (q - top);
        } else if (q < top) {
            const double edge = top - 0.03;
            if (third_well && q >= 0.35) {
                const double center = 0.55;
                energy += 4.0 * (q - center) * (q - center) - 5.0;
                gradient(6) = 8.0 * (q - center);
            } else if (q <= 0.2) {
                energy += 0.5 * 4.0 * q * q;
                gradient(6) = 4.0 * q;
            } else if (third_well) {
                energy += 2.0 * (q - 0.28) * (q - 0.28);
                gradient(6) = 4.0 * (q - 0.28);
            } else {
                energy += -0.5 * barrier * 0.03 * 0.03 + shelf * (q - edge);
                gradient(6) = shelf;
                if (q < 0.15) {
                    energy += 0.5 * 4.0 * q * q - shelf * (q - edge);
                    gradient(6) = 4.0 * q;
                }
            }
        } else {
            energy += 0.5 * 4.0 * (q - right) * (q - right);
            gradient(6) = 4.0 * (q - right);
        }
        return {energy, gradient};
    }
};

TEST(EndpointConnectivity, SoftShelfReachesTheReactantAtTheTighterForce)
{
    Shelf surface;
    const double tolerance = 2.0;
    const auto report = gpr::optim::reportEndpointConnectivity(
        surface.geometry(1.0), surface.masses, tolerance,
        surface.geometry(surface.left), surface.geometry(surface.right),
        surface.numbers, [&](const Eigen::VectorXd& x) { return surface(x); });
    EXPECT_TRUE(report.reported) << gpr::optim::formatEndpointConnectivity(report);
    EXPECT_FALSE(report.ambiguous) << gpr::optim::formatEndpointConnectivity(report);
    EXPECT_LT(report.comparison_tolerance, surface.shelf);
    EXPECT_LT(report.forward_force, report.comparison_tolerance);
    EXPECT_LT(report.reverse_force, report.comparison_tolerance);
    EXPECT_GT(0.5 / std::sqrt(3.0), 2.0 * tolerance / report.lambda_reactant);
    EXPECT_TRUE(report.connected) << gpr::optim::formatEndpointConnectivity(report);
}

TEST(EndpointConnectivity, ShelfThatIsItsOwnMinimumStaysRejected)
{
    Shelf surface;
    surface.third_well = true;
    const auto report = gpr::optim::reportEndpointConnectivity(
        surface.geometry(1.0), surface.masses, 2.0,
        surface.geometry(surface.left), surface.geometry(surface.right),
        surface.numbers, [&](const Eigen::VectorXd& x) { return surface(x); });
    EXPECT_TRUE(report.reported) << gpr::optim::formatEndpointConnectivity(report);
    EXPECT_FALSE(report.connected) << gpr::optim::formatEndpointConnectivity(report);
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
