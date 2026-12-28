// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../../../gpr/optimization/EndpointConnectivity.h"
#include "../linalg/RestoreLinalgThreads.h"

namespace {

// Independent references for the labelled edges and strict ball boundary.
std::string referenceBonds(const Eigen::VectorXd& positions,
                             const std::vector<int>& atomic_numbers)
{
    std::vector<std::string> edges;
    if (positions.size() <= 0 || positions.size() % 3 != 0 ||
        static_cast<std::size_t>(positions.size() / 3) != atomic_numbers.size())
        return {};
    const Eigen::Index n = positions.size() / 3;
    for (Eigen::Index i = 0; i < n; ++i) {
        const double ri = gpr::geometry::covalentRadiusOr(
            atomic_numbers[static_cast<std::size_t>(i)], 0.0);
        if (!(ri > 0.0)) continue;
        for (Eigen::Index j = i + 1; j < n; ++j) {
            const double rj = gpr::geometry::covalentRadiusOr(
                atomic_numbers[static_cast<std::size_t>(j)], 0.0);
            if (!(rj > 0.0)) continue;
            const double cutoff = 1.2 * (ri + rj);
            const double dx = positions(3 * i) - positions(3 * j);
            const double dy = positions(3 * i + 1) - positions(3 * j + 1);
            const double dz = positions(3 * i + 2) - positions(3 * j + 2);
            if (dx * dx + dy * dy + dz * dz <= cutoff * cutoff)
                edges.push_back(std::to_string(static_cast<long long>(i)) +
                                "-" +
                                std::to_string(static_cast<long long>(j)));
        }
    }
    std::sort(edges.begin(), edges.end());
    std::ostringstream out;
    for (std::size_t i = 0; i < edges.size(); ++i) {
        if (i != 0) out << ",";
        out << edges[i];
    }
    return out.str();
}

bool insideEndpointBall(double to_this, double to_other,
                               double ball) noexcept
{
    return std::isfinite(to_this) && std::isfinite(to_other) &&
           std::isfinite(ball) && ball > 0.0 && to_this < to_other &&
           to_this < ball;
}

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

    std::pair<double, Eigen::VectorXd> operator()(
        const Eigen::VectorXd& x) const
    {
        const double x0 = x(0), y0 = x(1), z0 = x(2);
        const double x1 = x(3), y1 = x(4), z1 = x(5);
        const double x2 = x(6), y2 = x(7), z2 = x(8);
        const double f = (x2 - left) * (x2 - right);
        const double energy =
            pin * (x0 * x0 + y0 * y0 + z0 * z0) +
            pin * (x1 * x1 + (y1 - bond) * (y1 - bond) + z1 * z1) +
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
        if (rmsd < target_rmsd)
            low = mid;
        else
            high = mid;
    }
    return 0.5 * (low + high);
}

}  // namespace

TEST(EndpointConnectivity, PolishBoundsTheFirstStepByReachAndAtomLimit)
{
    using namespace gpr::optim::endpoint_detail;
    for (const double reach: {0.0625, 4.0}) {
        MinimizerState state;
        state.n = 3;
        state.oracle = [](const Eigen::VectorXd& x, double& energy,
                          Eigen::VectorXd& gradient) {
            gradient = x;
            gradient(0) -= 4.0;
            energy = 0.5 * gradient.squaredNorm();
            return true;
        };
        const auto point = relaxWithLbfgs(state, Eigen::VectorXd::Zero(3),
                                          0.005, 1, 0.01, reach, 1);
        ASSERT_FALSE(state.failed);
        ASSERT_EQ(point.steps, 1);
        EXPECT_GT(point.position(0), 0.0);
        EXPECT_LE(point.position.norm(), std::min(0.2, reach));
        EXPECT_FALSE(point.converged);
        EXPECT_DOUBLE_EQ(point.max_force, 4.0 - point.position(0));
    }
}

TEST(EndpointConnectivity, PolishKeepsCallbackFailuresOutsideTheCAbi)
{
    using namespace gpr::optim::endpoint_detail;
    MinimizerState state;
    state.n = 3;
    int calls = 0;
    state.oracle = [&](const Eigen::VectorXd& x, double& energy,
                       Eigen::VectorXd& gradient) {
        if (++calls == 3) throw std::runtime_error("oracle unavailable");
        gradient = x;
        energy = 0.5 * x.squaredNorm();
        return true;
    };
    EXPECT_THROW(relaxWithLbfgs(state, Eigen::VectorXd::Ones(3), 0.001, 0,
                                0.1, 0.2, 4),
                 std::runtime_error);
    EXPECT_EQ(calls, 3);
}

TEST(EndpointConnectivity, PolishRejectsAnIncompleteGradient)
{
    using namespace gpr::optim::endpoint_detail;
    MinimizerState state;
    state.n = 3;
    state.oracle = [](const Eigen::VectorXd&, double& energy,
                      Eigen::VectorXd& gradient) {
        energy = 0.0;
        gradient = Eigen::VectorXd::Zero(2);
        return true;
    };
    const Eigen::VectorXd start = Eigen::VectorXd::Ones(3);
    const auto point = relaxWithLbfgs(state, start, 0.001, 0, 0.1, 0.2, 4);
    EXPECT_TRUE(state.failed);
    EXPECT_FALSE(point.converged);
    EXPECT_EQ(point.position, start);
}

TEST(EndpointConnectivity, SoftModeBacktracksUntilTheEnergyFalls)
{
    using namespace gpr::optim::endpoint_detail;
    MinimizerState state;
    state.n = 3;
    std::vector<double> trials;
    state.oracle = [&](const Eigen::VectorXd& x, double& energy,
                       Eigen::VectorXd& gradient) {
        const double q = x(0);
        trials.push_back(q);
        energy = q * q * (q * q - 0.004);
        gradient = Eigen::VectorXd::Zero(3);
        gradient(0) = 4.0 * q * q * q - 0.008 * q;
        return true;
    };
    RelaxedPoint point;
    point.position = Eigen::VectorXd::Zero(3);
    point.energy = 0.0;
    point.steps = 3;
    const auto step = descendMode(state, point, Eigen::VectorXd::Unit(3, 0),
                                  -0.008, 0.051, 8.0, 8);
    ASSERT_GE(trials.size(), 6u);
    EXPECT_DOUBLE_EQ(trials[0], 0.2);
    EXPECT_DOUBLE_EQ(trials[1], -0.2);
    EXPECT_DOUBLE_EQ(step, 0.05);
    EXPECT_LT(point.energy, 0.0);
    EXPECT_DOUBLE_EQ(point.position.norm(), step);
    EXPECT_EQ(point.steps, 4);
    EXPECT_FALSE(state.failed);
}

TEST(EndpointConnectivity, UphillOrStoppedProbeKeepsTheMeasuredPoint)
{
    using namespace gpr::optim::endpoint_detail;
    for (bool stop: {false, true}) {
        MinimizerState state;
        state.n = 3;
        int calls = 0;
        state.oracle = [&](const Eigen::VectorXd& x, double& energy,
                           Eigen::VectorXd& gradient) {
            ++calls;
            EXPECT_LE(x.norm(), 0.0625);
            if (stop && calls == 2) {
                state.stopped = true;
                return false;
            }
            gradient = x;
            energy = 0.5 * x.squaredNorm();
            return true;
        };
        RelaxedPoint point;
        point.position = Eigen::VectorXd::Zero(3);
        point.energy = 0.0;
        const auto step = descendMode(state, point, Eigen::VectorXd::Unit(3, 0),
                                      -0.008, 0.051, 0.0625, 8);
        EXPECT_GE(calls, 2);
        EXPECT_FALSE(state.failed);
        EXPECT_EQ(point.stopped, stop);
        EXPECT_EQ(step, 0.0);
        EXPECT_EQ(point.position.norm(), 0.0);
        EXPECT_EQ(point.energy, 0.0);
        EXPECT_EQ(point.steps, 0);
    }
}

TEST(EndpointConnectivity, DepositCacheTracksMassesAndStencil)
{
    DoubleWell surface;
    const auto left = surface.geometry(0.0);
    const auto right = surface.geometry(2.0);
    gpr::optim::RelaxedEndpointCache cache;
    const auto assess = [&](double step) {
        return gpr::optim::assessTracedIrc(
            surface.geometry(1.0), surface.masses, 0.005, left, right,
            surface.numbers, {right, left},
            [&](const Eigen::VectorXd& x) { return surface(x); }, cache,
            step);
    };
    const auto measured = assess(0.01);
    ASSERT_TRUE(measured.connected);
    const auto replay = assess(0.01);
    EXPECT_EQ(replay.calls_deposit, 0);
    EXPECT_EQ(replay.calls_endpoint_check, 0);
    EXPECT_EQ(replay.lowest_reactant, measured.lowest_reactant);
    EXPECT_EQ(replay.resolution_product, measured.resolution_product);
    EXPECT_GT(assess(0.005).calls_endpoint_check, 0);
    surface.masses(0) *= 2.0;
    EXPECT_GT(assess(0.005).calls_endpoint_check, 0);
}

TEST(EndpointConnectivity, TracedEndsRestoreCallerProductLimits)
{
    gpr::test_helpers::RestoreLinalgThreads restore;
    gpr::linalg::configureProductThreads(3);
    const int eigen = Eigen::nbThreads();
    const int blas = gpr::linalg::blasThreadCount();
    DoubleWell surface;
    const auto left = surface.geometry(0.0);
    const auto right = surface.geometry(2.0);
    gpr::optim::RelaxedEndpointCache cache;
    const auto report = gpr::optim::assessTracedIrc(
        surface.geometry(1.0), surface.masses, 0.005, left, right,
        surface.numbers, {left, right},
        [&](const Eigen::VectorXd& x) {
            EXPECT_EQ(Eigen::nbThreads(), 1);
            EXPECT_EQ(gpr::linalg::blasThreadCount(), std::min(1, blas));
            return surface(x);
        },
        cache);
    EXPECT_TRUE(report.connected);
    EXPECT_GT(report.calls, 0);
    EXPECT_EQ(Eigen::nbThreads(), eigen);
    EXPECT_EQ(gpr::linalg::blasThreadCount(), blas);
}

TEST(EndpointConnectivity, TracedEndsUseBothDepositsAndRejectOneBasin)
{
    DoubleWell surface;
    const auto left = surface.geometry(0.0);
    const auto right = surface.geometry(2.0);
    gpr::optim::RelaxedEndpointCache cache;
    int calls = 0;
    const auto assess = [&](const gpr::optim::TracedIrcEnds& ends) {
        calls = 0;
        return gpr::optim::assessTracedIrc(
            surface.geometry(1.0), surface.masses, 0.005, left, right,
            surface.numbers, ends,
            [&](const Eigen::VectorXd& x) {
                ++calls;
                return surface(x);
            },
            cache);
    };
    const auto swapped = assess({right, left});
    EXPECT_TRUE(swapped.connected)
        << gpr::optim::formatEndpointConnectivity(swapped);
    EXPECT_TRUE(swapped.graph_connected);
    EXPECT_EQ(swapped.reactant_bonds, swapped.reverse_bonds);
    EXPECT_EQ(swapped.product_bonds, swapped.forward_bonds);
    EXPECT_NE(swapped.reactant_bonds, swapped.product_bonds);
    EXPECT_FALSE(swapped.saddle_index_measured);
    EXPECT_EQ(calls, swapped.calls);
    EXPECT_EQ(swapped.calls_saddle, 0);
    EXPECT_EQ(swapped.forward_reactant, swapped.separation);
    EXPECT_LT(swapped.reverse_reactant, 1.0e-12);
    const auto same = assess({left, left});
    EXPECT_FALSE(same.connected);
    EXPECT_EQ(calls, same.calls);
    EXPECT_EQ(same.calls_deposit, 0);
    EXPECT_FALSE(assess({Eigen::VectorXd::Zero(3), right}).reported);
    EXPECT_EQ(calls, 0);
}

TEST(EndpointConnectivity, MagnesiumBondsRetainTheirAtomLabels)
{
    Eigen::VectorXd x(9);
    x << 0, 0, 0, 2.15, 0, 0, -2.0, 0, 0;
    EXPECT_EQ(referenceBonds(x, {12, 6, 8}), "0-1,0-2");
    EXPECT_EQ(referenceBonds(x, {0, 6, 8}), "");
    x[3] = 2.7;
    EXPECT_EQ(referenceBonds(x, {12, 6, 8}), "0-2");
}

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
    const double deposited_rmsd =
        gpr::optim::permutationAwareRmsd(reactant, deposited, surface.numbers);
    EXPECT_GT(deposited_rmsd, 0.30);
    EXPECT_NEAR(deposited_rmsd, 0.340, 2e-3);

    const double tolerance = 0.005;
    gpr::optim::RelaxedEndpointCache cache;
    const auto report = gpr::optim::reportEndpointConnectivity(
        surface.geometry(0.5 * (surface.left + surface.right)), surface.masses,
        tolerance, deposited, product, surface.numbers,
        [&](const Eigen::VectorXd& x) { return surface(x); }, &cache);
    EXPECT_TRUE(report.reported)
        << gpr::optim::formatEndpointConnectivity(report);
    EXPECT_FALSE(report.ambiguous)
        << gpr::optim::formatEndpointConnectivity(report);
    EXPECT_LT(report.forward_force, tolerance);
    EXPECT_LT(report.reverse_force, tolerance);
    const double forward_deposit = std::min(report.deposited_forward_reactant,
                                            report.deposited_reverse_reactant);
    EXPECT_GT(forward_deposit, 0.30);
    EXPECT_FALSE(insideEndpointBall(0.340, 0.746, 0.30));
    EXPECT_TRUE(report.connected)
        << gpr::optim::formatEndpointConnectivity(report);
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

    std::pair<double, Eigen::VectorXd> operator()(
        const Eigen::VectorXd& x) const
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
    EXPECT_TRUE(report.reported)
        << gpr::optim::formatEndpointConnectivity(report);
    EXPECT_FALSE(report.ambiguous)
        << gpr::optim::formatEndpointConnectivity(report);
    EXPECT_TRUE(report.connected)
        << gpr::optim::formatEndpointConnectivity(report);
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
    EXPECT_TRUE(report.connected)
        << gpr::optim::formatEndpointConnectivity(report);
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
    EXPECT_TRUE(report.reported)
        << gpr::optim::formatEndpointConnectivity(report);
    EXPECT_FALSE(report.ambiguous)
        << gpr::optim::formatEndpointConnectivity(report);
    EXPECT_TRUE(report.connected)
        << gpr::optim::formatEndpointConnectivity(report);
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
    EXPECT_TRUE(report.connected)
        << gpr::optim::formatEndpointConnectivity(report);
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

// A wall stop during steepest descent leaves the end away from the
// kick. The recorded energy has to be the energy of that geometry.
TEST(EndpointConnectivity, StoppedDescentEnergyMatchesTheWrittenEnd)
{
    DoubleWell surface;
    // Endpoint settling and the saddle stencil stay near the deposits
    // or within one stencil of the saddle. Arm on that stencil, then
    // stop once a descent step has left it, before L-BFGS replaces the
    // end.
    bool armed = false;
    int left_saddle = 0;
    const std::function<bool()> stop = [&]() { return left_saddle >= 1; };
    const auto report = gpr::optim::reportEndpointConnectivity(
        surface.geometry(1.0), surface.masses, 0.005, surface.geometry(0.0),
        surface.geometry(2.0), surface.numbers,
        [&](const Eigen::VectorXd& x) {
            const double q = x(6);
            if (armed && std::abs(q - 1.0) > 0.05 && q > 0.2 && q < 1.8)
                ++left_saddle;
            if (std::abs(q - 1.0) < 0.02) armed = true;
            return surface(x);
        },
        nullptr, 0.01, &stop);
    ASSERT_TRUE(report.reported)
        << gpr::optim::formatEndpointConnectivity(report);
    ASSERT_TRUE(report.unresolved);
    ASSERT_EQ(report.forward_position.size(), 9);
    ASSERT_GT(std::abs(report.forward_position(6) - 1.0), 0.05);
    const double at_end = surface(report.forward_position).first;
    EXPECT_EQ(report.forward_energy, at_end);
    if (report.reverse_position.size() == 9 &&
        std::abs(report.reverse_position(6) - 1.0) > 0.05) {
        EXPECT_EQ(report.reverse_energy,
                  surface(report.reverse_position).first);
    }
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
    EXPECT_TRUE(report.reported)
        << gpr::optim::formatEndpointConnectivity(report);
    EXPECT_FALSE(report.connected)
        << gpr::optim::formatEndpointConnectivity(report);
}

// Both wells keep the O–H bond (the hydrogen moves 0.5 Å, inside the
// Cordero cutoff). The graphs match, so the distance balls decide.
TEST(EndpointConnectivity, SameGraphRotamerLetsTheBallDecide)
{
    DoubleWell surface;
    // 1.1 Å is inside the O–H Cordero cutoff, so both wells share a graph.
    // A shorter well makes the barrier curvature fall out of the
    // vibrational complement and the saddle is not reported.
    surface.right = 1.1;
    const Eigen::VectorXd reactant = surface.geometry(surface.left);
    const Eigen::VectorXd product = surface.geometry(surface.right);
    const std::string reactant_bonds =
        referenceBonds(reactant, surface.numbers);
    const std::string product_bonds =
        referenceBonds(product, surface.numbers);
    ASSERT_FALSE(reactant_bonds.empty());
    ASSERT_EQ(reactant_bonds, product_bonds);

    const double tolerance = 0.005;
    const auto report = gpr::optim::reportEndpointConnectivity(
        surface.geometry(0.5 * (surface.left + surface.right)), surface.masses,
        tolerance, reactant, product, surface.numbers,
        [&](const Eigen::VectorXd& x) { return surface(x); });
    const std::string text = gpr::optim::formatEndpointConnectivity(report);
    EXPECT_TRUE(report.reported) << text;
    EXPECT_FALSE(report.ambiguous) << text;
    EXPECT_FALSE(report.unresolved) << text;
    EXPECT_FALSE(report.graph_applicable) << text;
    EXPECT_EQ(report.reactant_bonds, report.product_bonds) << text;
    EXPECT_EQ(report.forward_bonds, report.reactant_bonds) << text;
    EXPECT_EQ(report.reverse_bonds, report.reactant_bonds) << text;
    EXPECT_LT(report.forward_force, tolerance) << text;
    EXPECT_LT(report.reverse_force, tolerance) << text;
    EXPECT_TRUE(report.ball_matched) << text;
    EXPECT_TRUE(report.connected) << text;
    EXPECT_NE(text.find("ball=yes"), std::string::npos) << text;
    EXPECT_NE(text.find("graph=na"), std::string::npos) << text;
    EXPECT_EQ(text.find("graph=no"), std::string::npos) << text;
    EXPECT_EQ(text.find("graph=yes"), std::string::npos) << text;
    EXPECT_STREQ(gpr::optim::endpointConnectivityLabel(report), "connected");
}

// Degenerate rearrangement. The two hydrogens exchange one bonding
// site and one distant site. Swapping their labels maps one minimum
// onto the other, so a permutation-aware distance is zero and the
// half-separation ball has no interior. The bond graph keeps the file
// order, and those two graphs differ. The ball has to use that same
// order: rigid alignment only. The walks then sit in two real balls.
struct LabelSwap {
    std::vector<int> numbers{8, 1, 1};
    Eigen::VectorXd masses = Eigen::VectorXd::Ones(3);
    double height = 2.0;
    double pin = 20.0;
    double near_x = -0.90;
    double far_x = 1.65;
    double hydrogen_y = 0.45;

    double comX() const
    {
        return near_x + far_x;
    }

    Eigen::VectorXd geometry(int which) const
    {
        const double mid = 0.5 * comX();
        const double x1 = which < 0 ? near_x : (which > 0 ? far_x : mid);
        const double x2 = which < 0 ? far_x : (which > 0 ? near_x : mid);
        Eigen::VectorXd x(9);
        x << 0.0, 0.0, 0.0, x1, hydrogen_y, 0.0, x2, hydrogen_y, 0.0;
        return x;
    }

    std::pair<double, Eigen::VectorXd> operator()(
        const Eigen::VectorXd& x) const
    {
        const double x1 = x(3);
        const double x2 = x(6);
        const double s = x1 - x2;
        const double s_left = near_x - far_x;
        const double s_right = far_x - near_x;
        const double f = (s - s_left) * (s - s_right);
        const double c = x1 + x2 - comX();
        const double energy =
            pin * (x(0) * x(0) + x(1) * x(1) + x(2) * x(2)) +
            pin * ((x(4) - hydrogen_y) * (x(4) - hydrogen_y) + x(5) * x(5)) +
            pin * ((x(7) - hydrogen_y) * (x(7) - hydrogen_y) + x(8) * x(8)) +
            pin * c * c + height * f * f;
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(9);
        gradient(0) = 2.0 * pin * x(0);
        gradient(1) = 2.0 * pin * x(1);
        gradient(2) = 2.0 * pin * x(2);
        gradient(4) = 2.0 * pin * (x(4) - hydrogen_y);
        gradient(5) = 2.0 * pin * x(5);
        gradient(7) = 2.0 * pin * (x(7) - hydrogen_y);
        gradient(8) = 2.0 * pin * x(8);
        // s_left + s_right is zero, so d/ds (height f^2) = 4 height f s.
        const double along = 4.0 * height * f * s;
        const double center = 2.0 * pin * c;
        gradient(3) = along + center;
        gradient(6) = -along + center;
        return {energy, gradient};
    }
};

TEST(EndpointConnectivity, DegenerateLabelSwapUsesFixedAtomLabels)
{
    LabelSwap surface;
    const Eigen::VectorXd reactant = surface.geometry(-1);
    const Eigen::VectorXd product = surface.geometry(1);
    const std::string reactant_bonds =
        referenceBonds(reactant, surface.numbers);
    const std::string product_bonds =
        referenceBonds(product, surface.numbers);
    ASSERT_FALSE(reactant_bonds.empty());
    ASSERT_NE(reactant_bonds, product_bonds);
    const double permuted =
        gpr::optim::permutationAwareRmsd(reactant, product, surface.numbers);
    EXPECT_NEAR(permuted, 0.0, 1e-8);
    EXPECT_GT((reactant - product).norm(), permuted);

    const double tolerance = 0.005;
    const auto report = gpr::optim::reportEndpointConnectivity(
        surface.geometry(0), surface.masses, tolerance, reactant, product,
        surface.numbers, [&](const Eigen::VectorXd& x) { return surface(x); });
    const std::string text = gpr::optim::formatEndpointConnectivity(report);
    EXPECT_TRUE(report.reported) << text;
    EXPECT_FALSE(report.ambiguous) << text;
    EXPECT_FALSE(report.unresolved) << text;
    EXPECT_LT(report.forward_force, tolerance) << text;
    EXPECT_LT(report.reverse_force, tolerance) << text;
    EXPECT_NE(report.reactant_bonds, report.product_bonds) << text;
    const bool ends_split = (report.forward_bonds == report.reactant_bonds &&
                             report.reverse_bonds == report.product_bonds) ||
                            (report.forward_bonds == report.product_bonds &&
                             report.reverse_bonds == report.reactant_bonds);
    EXPECT_TRUE(ends_split) << text;
    EXPECT_TRUE(report.graph_connected) << text;
    EXPECT_TRUE(report.connected) << text;
    EXPECT_NE(text.find("ball=yes"), std::string::npos) << text;
    EXPECT_EQ(text.find("ball=no"), std::string::npos) << text;
    EXPECT_EQ(text.find("ball=na"), std::string::npos) << text;
    EXPECT_NE(text.find("graph=yes"), std::string::npos) << text;
    EXPECT_STREQ(gpr::optim::endpointConnectivityLabel(report), "connected");
}

// The reactant well at x=0 and a higher well at x=0.9 share the O–H
// bond. The product well at x=2.4 has broken it. The saddle the walk
// starts from sits between 0.9 and 2.4, so one end is the conformer,
// outside the harmonic ball of the deposited reactant at x=0.
struct ConformerWell {
    std::vector<int> numbers{8, 6, 1};
    Eigen::VectorXd masses = Eigen::VectorXd::Ones(3);
    double height = 8.0;
    double pin = 20.0;
    double bond = 1.5;
    double reactant = 0.0;
    double conformer = 0.9;
    double product = 2.4;

    Eigen::VectorXd geometry(double reaction) const
    {
        Eigen::VectorXd x(9);
        x << 0.0, 0.0, 0.0, 0.0, bond, 0.0, reaction, 0.0, 0.0;
        return x;
    }

    std::pair<double, Eigen::VectorXd> operator()(
        const Eigen::VectorXd& x) const
    {
        const double q = x(6);
        const double u = q - reactant;
        const double v = q - conformer;
        const double w = q - product;
        const double f = q * v * w;
        const double df = v * w + q * w + q * v;
        const double energy =
            pin * (x(0) * x(0) + x(1) * x(1) + x(2) * x(2)) +
            pin * (x(3) * x(3) + (x(4) - bond) * (x(4) - bond) + x(5) * x(5)) +
            pin * (x(7) * x(7) + x(8) * x(8)) + height * f * f;
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(9);
        gradient(0) = 2.0 * pin * x(0);
        gradient(1) = 2.0 * pin * x(1);
        gradient(2) = 2.0 * pin * x(2);
        gradient(3) = 2.0 * pin * x(3);
        gradient(4) = 2.0 * pin * (x(4) - bond);
        gradient(5) = 2.0 * pin * x(5);
        gradient(6) = 2.0 * height * f * df;
        gradient(7) = 2.0 * pin * x(7);
        gradient(8) = 2.0 * pin * x(8);
        (void)u;
        return {energy, gradient};
    }
};

TEST(EndpointConnectivity, ConformerOutsideTheBallKeepsTheGraph)
{
    ConformerWell surface;
    const Eigen::VectorXd reactant = surface.geometry(surface.reactant);
    const Eigen::VectorXd product = surface.geometry(surface.product);
    const std::string reactant_bonds =
        referenceBonds(reactant, surface.numbers);
    const std::string product_bonds =
        referenceBonds(product, surface.numbers);
    const std::string conformer_bonds = referenceBonds(
        surface.geometry(surface.conformer), surface.numbers);
    ASSERT_FALSE(reactant_bonds.empty());
    ASSERT_EQ(conformer_bonds, reactant_bonds);
    ASSERT_NE(reactant_bonds, product_bonds);

    // Critical points of q(q-0.9)(q-2.4). The barrier between the
    // conformer and the product is the one the walk starts on.
    const double saddle_q = 1.8;
    const double tolerance = 0.005;
    const auto report = gpr::optim::reportEndpointConnectivity(
        surface.geometry(saddle_q), surface.masses, tolerance, reactant,
        product, surface.numbers,
        [&](const Eigen::VectorXd& x) { return surface(x); });
    const std::string text = gpr::optim::formatEndpointConnectivity(report);
    EXPECT_TRUE(report.reported) << text;
    EXPECT_FALSE(report.ambiguous) << text;
    EXPECT_TRUE(report.graph_applicable) << text;
    EXPECT_TRUE(report.graph_connected) << text;
    const double reactant_side =
        std::min(report.forward_reactant, report.reverse_reactant);
    EXPECT_GT(reactant_side, report.reactant_ball) << text;
    EXPECT_TRUE(report.connected) << text;
    EXPECT_NE(text.find("graph=yes"), std::string::npos) << text;
    EXPECT_NE(text.find("ball=no"), std::string::npos) << text;
    EXPECT_STREQ(gpr::optim::endpointConnectivityLabel(report), "connected");
}

// Same saddle as the conformer test, but the deposited product is the
// conformer, so it shares the reactant's graph. The far walk breaks
// that bond and matches neither deposit. Identical endpoint graphs
// make the graph test na; the far end is outside both balls, so the
// distance test does not connect it either.
TEST(EndpointConnectivity, FarEndOutsideBothBallsIsNotConnected)
{
    ConformerWell surface;
    const Eigen::VectorXd reactant = surface.geometry(surface.reactant);
    const Eigen::VectorXd product = surface.geometry(surface.conformer);
    ASSERT_EQ(referenceBonds(reactant, surface.numbers),
              referenceBonds(product, surface.numbers));
    const auto report = gpr::optim::reportEndpointConnectivity(
        surface.geometry(1.8), surface.masses, 0.005, reactant, product,
        surface.numbers, [&](const Eigen::VectorXd& x) { return surface(x); });
    const std::string text = gpr::optim::formatEndpointConnectivity(report);
    EXPECT_TRUE(report.reported) << text;
    EXPECT_FALSE(report.graph_applicable) << text;
    EXPECT_FALSE(report.ball_matched) << text;
    EXPECT_FALSE(report.connected) << text;
    EXPECT_NE(text.find("graph=na"), std::string::npos) << text;
    EXPECT_NE(text.find("ball=no"), std::string::npos) << text;
}

TEST(EndpointConnectivity, ReplayFromWrittenSaddleMatchesBitwise)
{
    DoubleWell surface;
    const double tolerance = 0.005;
    const Eigen::VectorXd saddle = surface.geometry(1.0);
    const Eigen::VectorXd reactant = surface.geometry(0.0);
    const Eigen::VectorXd product = surface.geometry(2.0);
    const auto once = gpr::optim::reportEndpointConnectivity(
        saddle, surface.masses, tolerance, reactant, product, surface.numbers,
        [&](const Eigen::VectorXd& x) { return surface(x); });
    ASSERT_TRUE(once.reported) << gpr::optim::formatEndpointConnectivity(once);
    ASSERT_EQ(once.forward_position.size(), saddle.size());
    ASSERT_EQ(once.mode.size(), saddle.size());
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() / "irc_certificate_replay.txt";
    ASSERT_TRUE(
        gpr::optim::writeIrcCertificate(path.string(), once, surface.numbers));
    gpr::optim::IrcCertificateRecord saved;
    ASSERT_TRUE(gpr::optim::readIrcCertificate(path.string(), saved));
    ASSERT_EQ(saved.saddle.size(), saddle.size());
    ASSERT_EQ(saved.forward.size(), once.forward_position.size());
    for (Eigen::Index i = 0; i < saddle.size(); ++i) {
        EXPECT_EQ(saved.saddle(i), saddle(i)) << i;
        EXPECT_EQ(saved.mode(i), once.mode(i)) << i;
        EXPECT_EQ(saved.forward(i), once.forward_position(i)) << i;
        EXPECT_EQ(saved.reverse(i), once.reverse_position(i)) << i;
    }
    EXPECT_EQ(saved.forward_steps, once.forward_steps);
    EXPECT_EQ(saved.reverse_steps, once.reverse_steps);
    const auto twice = gpr::optim::reportEndpointConnectivity(
        saved.saddle, surface.masses, tolerance, reactant, product,
        surface.numbers, [&](const Eigen::VectorXd& x) { return surface(x); });
    ASSERT_TRUE(twice.reported)
        << gpr::optim::formatEndpointConnectivity(twice);
    ASSERT_EQ(twice.forward_position.size(), once.forward_position.size());
    for (Eigen::Index i = 0; i < once.forward_position.size(); ++i) {
        EXPECT_EQ(once.forward_position(i), twice.forward_position(i)) << i;
        EXPECT_EQ(once.reverse_position(i), twice.reverse_position(i)) << i;
        EXPECT_EQ(once.mode(i), twice.mode(i)) << i;
    }
    std::filesystem::remove(path);
}

namespace {

bool sameGeometry(const Eigen::VectorXd& a, const Eigen::VectorXd& b)
{
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(),
                       sizeof(double) * static_cast<std::size_t>(a.size())) ==
               0;
}

gpr::optim::KnownOracleRow oracleRow(
    const Eigen::VectorXd& position,
    const std::pair<double, Eigen::VectorXd>& sample)
{
    gpr::optim::KnownOracleRow row;
    row.position = position;
    row.energy = sample.first;
    row.gradient = sample.second;
    return row;
}

}  // namespace

// Endpoint energies and the start of a minimizer can request coordinates
// held by the certificate. Each distinct geometry costs one evaluation.
TEST(EndpointConnectivity, EachGeometryIsOneOracleCall)
{
    DoubleWell surface;
    const double tolerance = 0.005;
    int invocations = 0;
    std::vector<Eigen::VectorXd> seen;
    const auto report = gpr::optim::reportEndpointConnectivity(
        surface.geometry(1.0), surface.masses, tolerance, surface.geometry(0.0),
        surface.geometry(2.0), surface.numbers, [&](const Eigen::VectorXd& x) {
            ++invocations;
            for (const Eigen::VectorXd& prior: seen)
                EXPECT_FALSE(sameGeometry(prior, x))
                    << "geometry evaluated twice";
            seen.push_back(x);
            return surface(x);
        });
    const std::string text = gpr::optim::formatEndpointConnectivity(report);
    ASSERT_TRUE(report.reported) << text;
    ASSERT_TRUE(report.connected) << text;
    EXPECT_EQ(report.calls, invocations);
    EXPECT_GT(invocations, 0);
}

// Rows the search already holds — the saddle's central-difference
// stencil along every Cartesian coordinate and the deposited endpoints —
// are not evaluated again. The
// mode and both ends stay the bits of a walk that measured them. A
// row one ulp off a stencil point is not that point: its gradient is
// not the column of the Hessian.
TEST(EndpointConnectivity, SuppliedOracleRowsAreNotEvaluatedAgain)
{
    DoubleWell surface;
    const double tolerance = 0.005;
    const Eigen::VectorXd saddle = surface.geometry(1.0);
    const Eigen::VectorXd reactant = surface.geometry(0.0);
    const Eigen::VectorXd product = surface.geometry(2.0);
    const auto plain = gpr::optim::reportEndpointConnectivity(
        saddle, surface.masses, tolerance, reactant, product, surface.numbers,
        [&](const Eigen::VectorXd& x) { return surface(x); });
    ASSERT_TRUE(plain.connected)
        << gpr::optim::formatEndpointConnectivity(plain);

    const double step = gpr::optim::defaultStencilStep();
    std::vector<gpr::optim::KnownOracleRow> known;
    known.push_back(oracleRow(reactant, surface(reactant)));
    known.push_back(oracleRow(product, surface(product)));
    std::vector<Eigen::VectorXd> stencil;
    const Eigen::MatrixXd points = gpr::optim::centralDifferencePoints(
        saddle, step,
        gpr::optim::ircStencilDirections(saddle, surface.masses, nullptr));
    for (Eigen::Index j = 0; j < points.cols(); ++j) {
        const Eigen::VectorXd point = points.col(j);
        stencil.push_back(point);
        known.push_back(oracleRow(point, surface(point)));
    }
    int supplied_hits = 0;
    const auto reused = gpr::optim::reportEndpointConnectivity(
        saddle, surface.masses, tolerance, reactant, product, surface.numbers,
        [&](const Eigen::VectorXd& x) {
            for (const Eigen::VectorXd& row: stencil)
                if (sameGeometry(row, x)) ++supplied_hits;
            if (sameGeometry(reactant, x) || sameGeometry(product, x))
                ++supplied_hits;
            return surface(x);
        },
        nullptr, step, nullptr, &known);
    EXPECT_TRUE(plain.measured_index);
    EXPECT_FALSE(reused.measured_index);
    EXPECT_EQ(supplied_hits, 0);
    EXPECT_EQ(plain.calls - reused.calls, static_cast<int>(stencil.size()) + 2);
    ASSERT_EQ(reused.mode.size(), plain.mode.size());
    ASSERT_EQ(reused.forward_position.size(), plain.forward_position.size());
    for (Eigen::Index i = 0; i < plain.mode.size(); ++i) {
        EXPECT_EQ(reused.mode(i), plain.mode(i)) << i;
        EXPECT_EQ(reused.forward_position(i), plain.forward_position(i)) << i;
        EXPECT_EQ(reused.reverse_position(i), plain.reverse_position(i)) << i;
    }
    EXPECT_EQ(reused.connected, plain.connected);
    EXPECT_EQ(reused.forward_force, plain.forward_force);
    EXPECT_EQ(reused.reverse_force, plain.reverse_force);

    // The exact column is withheld. A row one ulp away, carrying a
    // gradient the surface did not return, must not stand in for it.
    const Eigen::VectorXd exact = stencil.front();
    Eigen::VectorXd neighbour = exact;
    neighbour(0) = std::nextafter(neighbour(0), 1.0e9);
    std::vector<gpr::optim::KnownOracleRow> withheld;
    withheld.reserve(known.size());
    for (const gpr::optim::KnownOracleRow& row: known) {
        if (sameGeometry(row.position, exact)) continue;
        withheld.push_back(row);
    }
    gpr::optim::KnownOracleRow poisoned =
        oracleRow(neighbour, surface(neighbour));
    poisoned.gradient.setConstant(50.0);
    withheld.insert(withheld.begin(), poisoned);
    int exact_evaluations = 0;
    const auto guarded = gpr::optim::reportEndpointConnectivity(
        saddle, surface.masses, tolerance, reactant, product, surface.numbers,
        [&](const Eigen::VectorXd& x) {
            if (sameGeometry(exact, x)) ++exact_evaluations;
            return surface(x);
        },
        nullptr, step, nullptr, &withheld);
    EXPECT_EQ(exact_evaluations, 1);
    ASSERT_EQ(guarded.mode.size(), plain.mode.size());
    for (Eigen::Index i = 0; i < plain.mode.size(); ++i)
        EXPECT_EQ(guarded.mode(i), plain.mode(i)) << i;
}

// The measured stencil is two force evaluations per Cartesian coordinate. A
// model Hessian of that same matrix is not measured again when the true force
// agrees the mode is imaginary. A model Hessian the true force rejects is
// discarded and the stencil is measured, so the mode is the measured one.
TEST(EndpointConnectivity, ModelHessianSkipsTheConfirmedStencil)
{
    DoubleWell surface;
    const double tolerance = 0.005;
    const double step = gpr::optim::defaultStencilStep();
    const Eigen::VectorXd saddle = surface.geometry(1.0);
    const Eigen::VectorXd reactant = surface.geometry(0.0);
    const Eigen::VectorXd product = surface.geometry(2.0);
    // The symmetrized central-difference matrix the walk measures along
    // every Cartesian coordinate of the saddle.
    const Eigen::MatrixXd directions =
        gpr::optim::ircStencilDirections(saddle, surface.masses, nullptr);
    Eigen::MatrixXd hessian;
    double measured_resolution = 0.0;
    ASSERT_TRUE(gpr::optim::cartesianHessianColumns(
        hessian, measured_resolution, saddle, step, directions,
        [&](const Eigen::VectorXd& x, Eigen::VectorXd& out) {
            out = surface(x).second;
            return true;
        }));
    std::vector<Eigen::VectorXd> stencil;
    const Eigen::MatrixXd points =
        gpr::optim::centralDifferencePoints(saddle, step, directions);
    for (Eigen::Index j = 0; j < points.cols(); ++j)
        stencil.push_back(points.col(j));
    const auto count_stencil = [&](const Eigen::MatrixXd* model) {
        int hits = 0;
        const auto report = gpr::optim::reportEndpointConnectivity(
            saddle, surface.masses, tolerance, reactant, product,
            surface.numbers,
            [&](const Eigen::VectorXd& x) {
                for (const Eigen::VectorXd& row: stencil)
                    if (sameGeometry(row, x)) ++hits;
                return surface(x);
            },
            nullptr, step, nullptr, nullptr, model);
        return std::pair{hits, report};
    };
    const auto measured = count_stencil(nullptr);
    const auto confirmed = count_stencil(&hessian);
    EXPECT_EQ(measured.first, static_cast<int>(stencil.size()));
    EXPECT_LT(confirmed.first, measured.first);
    ASSERT_TRUE(measured.second.connected);
    ASSERT_TRUE(confirmed.second.connected);
    ASSERT_EQ(confirmed.second.mode.size(), measured.second.mode.size());
    for (Eigen::Index i = 0; i < measured.second.mode.size(); ++i) {
        EXPECT_EQ(confirmed.second.mode(i), measured.second.mode(i)) << i;
        EXPECT_EQ(confirmed.second.forward_position(i),
                  measured.second.forward_position(i))
            << i;
        EXPECT_EQ(confirmed.second.reverse_position(i),
                  measured.second.reverse_position(i))
            << i;
    }

    Eigen::MatrixXd uphill =
        Eigen::MatrixXd::Identity(saddle.size(), saddle.size());
    const auto rejected = count_stencil(&uphill);
    EXPECT_EQ(rejected.first, measured.first);
    ASSERT_EQ(rejected.second.mode.size(), measured.second.mode.size());
    for (Eigen::Index i = 0; i < measured.second.mode.size(); ++i)
        EXPECT_EQ(rejected.second.mode(i), measured.second.mode(i)) << i;

    // One confirmed direction is not an index. The measured spectrum
    // still publishes its lowest eigenvalue; the model direction does not.
    const std::string measured_text =
        gpr::optim::formatEndpointConnectivity(measured.second);
    const std::string confirmed_text =
        gpr::optim::formatEndpointConnectivity(confirmed.second);
    const std::string rejected_text =
        gpr::optim::formatEndpointConnectivity(rejected.second);
    EXPECT_NE(measured_text.find("saddle_curvature="), std::string::npos);
    EXPECT_EQ(measured_text.find("index not measured"), std::string::npos);
    EXPECT_EQ(confirmed_text.find("saddle_curvature="), std::string::npos);
    EXPECT_NE(
        confirmed_text.find(
            "Saddle index: descent direction verified; index not measured"),
        std::string::npos);
    EXPECT_TRUE(measured.second.saddle_index_measured);
    EXPECT_TRUE(measured.second.measured_index);
    EXPECT_TRUE(measured.second.index_first_order);
    EXPECT_EQ(measured.second.index_negative, 1);
    EXPECT_EQ(measured.second.index_unresolved, 0);
    EXPECT_FALSE(measured.second.index_higher_order);
    EXPECT_GT(measured.second.index_calls, 0);
    EXPECT_FALSE(confirmed.second.saddle_index_measured);
    EXPECT_FALSE(confirmed.second.measured_index);
    EXPECT_TRUE(rejected.second.saddle_index_measured);
    EXPECT_TRUE(rejected.second.measured_index);
    EXPECT_TRUE(rejected.second.index_first_order);
    EXPECT_LT(confirmed.second.directional_curvature, 0.0);
    const std::filesystem::path record =
        std::filesystem::temp_directory_path() / "irc_certificate_index.txt";
    ASSERT_TRUE(gpr::optim::writeIrcCertificate(
        record.string(), confirmed.second, surface.numbers));
    std::ifstream in(record);
    std::stringstream body;
    body << in.rdbuf();
    EXPECT_NE(body.str().find("descent direction verified; index not measured"),
              std::string::npos);
    gpr::optim::IrcCertificateRecord saved;
    ASSERT_TRUE(gpr::optim::readIrcCertificate(record.string(), saved));
    ASSERT_EQ(saved.mode.size(), confirmed.second.mode.size());
    for (Eigen::Index i = 0; i < saved.mode.size(); ++i)
        EXPECT_EQ(saved.mode(i), confirmed.second.mode(i)) << i;
    std::filesystem::remove(record);
    EXPECT_EQ(rejected_text.find("index not measured"), std::string::npos);
}

// A quadratic pin is positive definite. The vibrational expansion
// measures the rigid complement, not the Cartesian axes, and a second
// check at the same bits does not measure it again.
TEST(EndpointConnectivity, VibrationalMinimumMatchesTheCartesianSign)
{
    DoubleWell surface;
    const Eigen::VectorXd minimum = surface.geometry(surface.left);
    const auto gradient = [&](const Eigen::VectorXd& x, Eigen::VectorXd& out) {
        out = surface(x).second;
        return true;
    };
    int cartesian_calls = 0;
    const auto cartesian = gpr::optim::spectrumAt(
        minimum, surface.masses, 0.01,
        [&](const Eigen::VectorXd& x, Eigen::VectorXd& out) {
            ++cartesian_calls;
            return gradient(x, out);
        });
    ASSERT_TRUE(cartesian.ok);
    ASSERT_GT(cartesian.lowest, cartesian.resolution);
    int vibrational_calls = 0;
    gpr::optim::MinimumSpectrumCache cache;
    const auto vibrational = gpr::optim::spectrumForMinimumCheck(
        minimum, surface.masses, 0.01,
        [&](const Eigen::VectorXd& x, Eigen::VectorXd& out) {
            ++vibrational_calls;
            return gradient(x, out);
        },
        &cache);
    ASSERT_TRUE(vibrational.ok);
    EXPECT_GT(vibrational.lowest, vibrational.resolution);
    EXPECT_LT(vibrational_calls, cartesian_calls);
    EXPECT_NEAR(vibrational.lowest, cartesian.lowest, 1e-6);
    ASSERT_EQ(vibrational.cartesian_lowest.size(),
              cartesian.cartesian_lowest.size());
    EXPECT_GT(
        std::abs(vibrational.cartesian_lowest.dot(cartesian.cartesian_lowest)),
        1.0 - 1e-6);
    int repeat_calls = 0;
    const auto repeat = gpr::optim::spectrumForMinimumCheck(
        minimum, surface.masses, 0.01,
        [&](const Eigen::VectorXd& x, Eigen::VectorXd& out) {
            ++repeat_calls;
            return gradient(x, out);
        },
        &cache);
    EXPECT_EQ(repeat_calls, 0);
    EXPECT_EQ(repeat.lowest, vibrational.lowest);
}

// The deposited reactant is a saddle. Lanczos has to report that
// negative mode, aligned with the Cartesian stencil's lowest mode.
TEST(EndpointConnectivity, VibrationalProbeFindsTheDepositedNegativeMode)
{
    DepositSaddle surface;
    const Eigen::VectorXd deposit = surface.geometry(0.0, 0.0);
    const auto gradient = [&](const Eigen::VectorXd& x, Eigen::VectorXd& out) {
        out = surface(x).second;
        return true;
    };
    const auto cartesian = gpr::optim::spectrumAt(
        deposit, surface.masses, 0.01,
        [&](const Eigen::VectorXd& x, Eigen::VectorXd& out) {
            return gradient(x, out);
        });
    int calls = 0;
    const auto vibrational = gpr::optim::probeVibrationalMinimum(
        deposit, surface.masses, 0.01,
        [&](const Eigen::VectorXd& x, Eigen::VectorXd& out) {
            ++calls;
            return gradient(x, out);
        });
    ASSERT_TRUE(cartesian.ok);
    ASSERT_TRUE(vibrational.ok);
    EXPECT_LT(cartesian.lowest, -cartesian.resolution);
    EXPECT_LT(vibrational.lowest, -vibrational.resolution);
    EXPECT_LT(calls, 2 * static_cast<int>(deposit.size()));
    ASSERT_EQ(vibrational.cartesian_lowest.size(),
              cartesian.cartesian_lowest.size());
    EXPECT_GT(
        std::abs(vibrational.cartesian_lowest.dot(cartesian.cartesian_lowest)),
        1.0 - 1e-6);
}

// A dense product that the oracle refuses is not a spectrum. The
// complete stencil is still the answer.
TEST(EndpointConnectivity, UnmeasuredVibrationalProductUsesTheCartesianStencil)
{
    DoubleWell surface;
    const Eigen::VectorXd minimum = surface.geometry(surface.left);
    const auto cartesian = gpr::optim::spectrumAt(
        minimum, surface.masses, 0.01,
        [&](const Eigen::VectorXd& x, Eigen::VectorXd& out) {
            out = surface(x).second;
            return true;
        });
    // Only the center and the complete stencil's own points are answered.
    const Eigen::MatrixXd points = gpr::optim::centralDifferencePoints(
        minimum, 0.01,
        gpr::optim::ircStencilDirections(minimum, surface.masses, nullptr));
    const auto gradient = [&](const Eigen::VectorXd& x, Eigen::VectorXd& out) {
        bool stencil_point = sameGeometry(x, minimum);
        for (Eigen::Index j = 0; j < points.cols() && !stencil_point; ++j)
            stencil_point = sameGeometry(x, points.col(j));
        if (!stencil_point) return false;
        out = surface(x).second;
        return true;
    };
    const auto resolved = gpr::optim::spectrumForMinimumCheck(
        minimum, surface.masses, 0.01, gradient);
    ASSERT_TRUE(cartesian.ok);
    ASSERT_TRUE(resolved.ok);
    EXPECT_NEAR(resolved.lowest, cartesian.lowest, 1e-8);
    EXPECT_GT(
        std::abs(resolved.cartesian_lowest.dot(cartesian.cartesian_lowest)),
        1.0 - 1e-8);
}

TEST(EndpointConnectivity, MinimumChecksCostLessThanTheCartesianStencil)
{
    DoubleWell surface;
    const auto report = gpr::optim::reportEndpointConnectivity(
        surface.geometry(1.0), surface.masses, 0.005, surface.geometry(0.0),
        surface.geometry(2.0), surface.numbers,
        [&](const Eigen::VectorXd& x) { return surface(x); });
    ASSERT_TRUE(report.connected)
        << gpr::optim::formatEndpointConnectivity(report);
    const int cartesian =
        4 * 2 * static_cast<int>(surface.geometry(0.0).size());
    EXPECT_LT(report.calls_endpoint_check + report.calls_end_check, cartesian);
    EXPECT_GT(report.calls_endpoint_check, 0);
    EXPECT_GT(report.calls_end_check, 0);
}

// A symmetric pseudorotation mode has equal magnitude and opposite sign on two
// coordinates, so argmax|component| flips forward and reverse on ~1e-4 A
// saddle perturbations. Both the endpoint-chord projection and the relative
// 1e-3 tie-breaking fallback must keep forward and reverse on the same basins.
TEST(EndpointConnectivity, SymmetricSaddlePerturbationKeepsForwardReverseLabels)
{
    // Four-atom surface where atoms 0 and 1 form a pinned scaffold and
    // atoms 2 and 3 move antisymmetrically along z: q = (z2 - z3)/sqrt(2)
    // is the double-well reaction coordinate with minima at q = -1
    // (reactant) and q = +1 (product) and saddle at q = 0, while
    // s = (z2 + z3)/sqrt(2) is harmonic with a cubic coupling s * q^2
    // that tilts the Hessian at the saddle when s != 0. Because atoms 2
    // and 3 sit at identical (x, y) = (0, 0), the mode (z2, z3) =
    // (1, -1)/sqrt(2) has zero net translation and zero net torque around
    // all three axes, so it is purely vibrational and its two non-zero
    // components (indices 8 and 11) have identical magnitude at the exact
    // saddle. A +/-1e-4 A perturbation in z2 or z3 flips which of
    // |mode(8)| and |mode(11)| is strictly larger.
    const std::vector<int> numbers{6, 6, 1, 1};
    const Eigen::VectorXd masses = Eigen::VectorXd::Ones(4);
    const auto geometry = [](double z2, double z3) {
        Eigen::VectorXd x = Eigen::VectorXd::Zero(12);
        x(0) = 1.5;
        x(3) = -1.5;
        x(4) = 1.0;
        x(8) = z2;
        x(11) = z3;
        return x;
    };
    const Eigen::VectorXd ref = geometry(0.0, 0.0);
    const auto surface = [&](const Eigen::VectorXd& x) {
        constexpr double kPin = 30.0;
        constexpr double kSoft = 10.0;
        constexpr double kHeight = 8.0;
        constexpr double kCoupling = 2.0;
        const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
        const double z2 = x(8);
        const double z3 = x(11);
        const double q = (z2 - z3) * inv_sqrt2;
        const double s = (z2 + z3) * inv_sqrt2;
        const double well = q * q - 1.0;
        double energy =
            kHeight * well * well + 0.5 * kSoft * s * s + kCoupling * s * q * q;
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(12);
        for (int idx = 0; idx < 12; ++idx) {
            if (idx == 8 || idx == 11) continue;
            const double d = x(idx) - ref(idx);
            energy += 0.5 * kPin * d * d;
            gradient(idx) = kPin * d;
        }
        const double dE_dq = 4.0 * kHeight * well * q + 2.0 * kCoupling * s * q;
        const double dE_ds = kSoft * s + kCoupling * q * q;
        gradient(8) = (dE_dq + dE_ds) * inv_sqrt2;
        gradient(11) = (-dE_dq + dE_ds) * inv_sqrt2;
        return std::pair{energy, gradient};
    };

    const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
    const Eigen::VectorXd reactant = geometry(-inv_sqrt2, inv_sqrt2);
    const Eigen::VectorXd product = geometry(inv_sqrt2, -inv_sqrt2);
    const Eigen::VectorXd saddle_plus = geometry(1e-4, 0.0);
    const Eigen::VectorXd saddle_minus = geometry(0.0, 1e-4);
    const double tolerance = 0.01;

    const auto report_plus = gpr::optim::reportEndpointConnectivity(
        saddle_plus, masses, tolerance, reactant, product, numbers, surface);
    const auto report_minus = gpr::optim::reportEndpointConnectivity(
        saddle_minus, masses, tolerance, reactant, product, numbers, surface);
    ASSERT_TRUE(report_plus.connected)
        << gpr::optim::formatEndpointConnectivity(report_plus);
    ASSERT_TRUE(report_minus.connected)
        << gpr::optim::formatEndpointConnectivity(report_minus);
    // The raw component magnitudes swap order between the two +/-1e-4 A
    // perturbations, yet signed_mode keeps the same orientation and the
    // forward walk lands in the product basin on both perturbations.
    EXPECT_GT(report_plus.mode.dot(report_minus.mode), 0.9999);
    EXPECT_LT(report_plus.forward_product, report_plus.forward_reactant);
    EXPECT_LT(report_minus.forward_product, report_minus.forward_reactant);
    EXPECT_LT(report_plus.reverse_reactant, report_plus.reverse_product);
    EXPECT_LT(report_minus.reverse_reactant, report_minus.reverse_product);
}

// A 175-atom (525-DOF, m=519 vibrational complement) positive-definite minimum
// matches the Pt(111) heptamer scale. Exhausting the vibrational complement
// must stay O(m^3) rather than running O(m^4) dense projections, eigensolves,
// and JacobiSVDs per Lanczos step.
TEST(EndpointConnectivity, VibrationalMinimumLargeSystemStaysCubic)
{
    constexpr Eigen::Index kAtoms = 175;
    constexpr Eigen::Index kDof = 3 * kAtoms;
    Eigen::VectorXd positions(kDof);
    for (Eigen::Index i = 0; i < kAtoms; ++i) {
        positions(3 * i) = static_cast<double>(i % 7) * 2.75;
        positions(3 * i + 1) = static_cast<double>((i / 7) % 5) * 2.75;
        positions(3 * i + 2) = static_cast<double>(i / 35) * 2.30;
    }
    const Eigen::VectorXd masses = Eigen::VectorXd::Ones(kAtoms);
    Eigen::VectorXd diag(kDof);
    for (Eigen::Index k = 0; k < kDof; ++k) {
        diag(k) = 1.0 + 0.02 * static_cast<double>(k);
    }
    const auto gradient = [&](const Eigen::VectorXd& x, Eigen::VectorXd& out) {
        out = diag.cwiseProduct(x - positions);
        return true;
    };

    const auto t0 = std::chrono::steady_clock::now();
    const auto vibrational =
        gpr::optim::probeVibrationalMinimum(positions, masses, 0.01, gradient);
    const double elapsed_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();

    ASSERT_TRUE(vibrational.ok);
    const Eigen::MatrixXd full_hessian = diag.asDiagonal();
    const auto exact =
        gpr::optim::spectrumOfColumns(full_hessian, 0.0, positions, masses,
                                      std::numeric_limits<double>::infinity());
    ASSERT_TRUE(exact.ok);
    EXPECT_GT(vibrational.lowest, vibrational.resolution);
    EXPECT_NEAR(vibrational.lowest, exact.lowest, 1e-6);
    EXPECT_NEAR(vibrational.lambda_max, exact.lambda_max, 1e-5);
    // The projected eigenproblems of the probe cost less together than one
    // eigenproblem of the whole complement. One in every 16th step up to
    // m = 519 costs eight times that.
    constexpr double kComplement = static_cast<double>(kDof - 6);
    EXPECT_GT(vibrational.ritz_cost, 0.0);
    EXPECT_LT(vibrational.ritz_cost, kComplement * kComplement * kComplement);
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__) || \
    defined(__SANITIZE_UNDEFINED__)
    constexpr double kMaxElapsedSeconds = 120.0;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || \
    __has_feature(memory_sanitizer) ||                                     \
    __has_feature(undefined_behavior_sanitizer)
    constexpr double kMaxElapsedSeconds = 120.0;
#else
    constexpr double kMaxElapsedSeconds = 10.0;
#endif
#else
    constexpr double kMaxElapsedSeconds = 10.0;
#endif
    EXPECT_LT(elapsed_s, kMaxElapsedSeconds)
        << "probeVibrationalMinimum on m=519 took " << elapsed_s << "s";
}

// On a 175-atom (m=519) saddle with one negative vibrational mode, the probe
// must still certify the negative mode early without exhausting the complement.
TEST(EndpointConnectivity, VibrationalProbeLargeSystemFindsNegativeModeEarly)
{
    constexpr Eigen::Index kAtoms = 175;
    constexpr Eigen::Index kDof = 3 * kAtoms;
    Eigen::VectorXd positions(kDof);
    for (Eigen::Index i = 0; i < kAtoms; ++i) {
        positions(3 * i) = static_cast<double>(i % 7) * 2.75;
        positions(3 * i + 1) = static_cast<double>((i / 7) % 5) * 2.75;
        positions(3 * i + 2) = static_cast<double>(i / 35) * 2.30;
    }
    const Eigen::VectorXd masses = Eigen::VectorXd::Ones(kAtoms);
    const Eigen::MatrixXd rigid = gpr::optim::cartesianRigidMotions(positions);
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(rigid, Eigen::ComputeFullU);
    const Eigen::MatrixXd basis = svd.matrixU().rightCols(kDof - svd.rank());
    const Eigen::VectorXd neg_mode = basis.col(0);

    int calls = 0;
    const auto gradient = [&](const Eigen::VectorXd& x, Eigen::VectorXd& out) {
        ++calls;
        const Eigen::VectorXd dx = x - positions;
        // Vibrational spectrum: -2.5 along neg_mode, positive 4.0 + slight
        // dispersion along the orthogonal complement.
        out = 4.0 * dx - 6.5 * neg_mode.dot(dx) * neg_mode;
        for (Eigen::Index k = 0; k < kDof; ++k) {
            out(k) += 0.05 * static_cast<double>(k % 11) * dx(k);
        }
        return true;
    };

    const auto t0 = std::chrono::steady_clock::now();
    const auto vibrational =
        gpr::optim::probeVibrationalMinimum(positions, masses, 0.01, gradient);
    const double elapsed_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();

    ASSERT_TRUE(vibrational.ok);
    EXPECT_LT(vibrational.lowest, -vibrational.resolution);
    EXPECT_LT(vibrational.lowest, -2.0);
    EXPECT_LT(calls, 200) << "expected early exit well below 2*519=1038 calls";
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__) || \
    defined(__SANITIZE_UNDEFINED__)
    constexpr double kMaxEarlyElapsedSeconds = 60.0;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || \
    __has_feature(memory_sanitizer) ||                                     \
    __has_feature(undefined_behavior_sanitizer)
    constexpr double kMaxEarlyElapsedSeconds = 60.0;
#else
    constexpr double kMaxEarlyElapsedSeconds = 5.0;
#endif
#else
    constexpr double kMaxEarlyElapsedSeconds = 5.0;
#endif
    EXPECT_LT(elapsed_s, kMaxEarlyElapsedSeconds)
        << "early negative-mode probe on m=519 took " << elapsed_s << "s";
}
