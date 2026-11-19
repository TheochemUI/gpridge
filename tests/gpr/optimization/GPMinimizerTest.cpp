// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <vector>

#include "../../../gpr/optimization/GPMinimizer.h"
#include "../../../gpr/potentials/AnalyticalPotentials.h"

namespace {

// Simple 1D harmonic oracle: E = 0.5*(x-2)^2
auto harmonic_oracle =
    [](const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
    double E = 0.0;
    Eigen::VectorXd G(x.size());
    for (int i = 0; i < x.size(); ++i) {
        E += 0.5 * (x(i) - 2.0) * (x(i) - 2.0);
        G(i) = x(i) - 2.0;
    }
    return {E, G};
};

TEST(GPMinimizerTest, ConstructConfig)
{
    gpr::optim::MinimizationConfig config;
    EXPECT_EQ(config.max_iter, 500);
    EXPECT_NEAR(config.trust_radius, 0.1, 1e-15);
    EXPECT_NEAR(config.conv_tol, 5e-3, 1e-15);
}

TEST(GPMinimizerTest, HarmonicMinimization)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 3.0, 0.0, 0.0;

    // Minimal atoms config for 2 atoms
    gpr::AtomsConfiguration atoms_config;
    atoms_config.atoms_mov.type.resize(1, 2);
    atoms_config.atoms_mov.type.setConstant(0);
    atoms_config.pairtype.resize(1, 1);
    atoms_config.pairtype(0, 0) = 0;
    atoms_config.n_pt = 1;

    gpr::optim::MinimizationConfig config;
    config.max_iter = 2;
    config.max_oracle_calls = 8;
    config.gp_train_iter = 5;
    config.n_initial_perturb = 1;
    config.conv_tol = 0.1;
    config.verbose = false;

    auto result =
        gpr::optim::gp_minimize(harmonic_oracle, x_init, atoms_config, config);

    EXPECT_GT(result.oracle_calls, 0);
    EXPECT_TRUE(std::isfinite(result.e_final));
    // Energy should decrease from initial
    double e_init = 0.0;
    for (int i = 0; i < 6; ++i)
        e_init += 0.5 * (x_init(i) - 2.0) * (x_init(i) - 2.0);
    EXPECT_LT(result.e_final, e_init)
        << "Energy should decrease during minimization";
}

TEST(GPMinimizerTest, TrajectoryTracked)
{
    // The coordinates are two atoms of an inverse-distance kernel, so the
    // start and the minimum keep them apart: a coincident pair has no
    // finite feature on any backend.
    const auto separated_oracle =
        [](const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        Eigen::VectorXd centre(6);
        centre << 0.0, 0.0, 0.0, 2.0, 0.0, 0.0;
        const Eigen::VectorXd d = x - centre;
        return {0.5 * d.squaredNorm(), d};
    };
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;

    gpr::AtomsConfiguration atoms_config;
    atoms_config.atoms_mov.type.resize(1, 2);
    atoms_config.atoms_mov.type.setConstant(0);
    atoms_config.pairtype.resize(1, 1);
    atoms_config.pairtype(0, 0) = 0;
    atoms_config.n_pt = 1;

    gpr::optim::MinimizationConfig config;
    config.max_iter = 2;
    config.max_oracle_calls = 6;
    config.gp_train_iter = 5;
    config.n_initial_perturb = 1;
    config.verbose = false;

    auto result =
        gpr::optim::gp_minimize(separated_oracle, x_init, atoms_config, config);

    EXPECT_FALSE(result.energy_trajectory.empty());
    EXPECT_GE(result.oracle_calls,
              static_cast<int>(result.energy_trajectory.size()))
        << "Oracle calls should be >= trajectory entries";
}

TEST(GPMinimizerTest, InsideTrustStepDoesNotForceOracleEvaluation)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 3.0, 0.0, 0.0;

    gpr::AtomsConfiguration atoms_config;
    atoms_config.atoms_mov.type.resize(1, 2);
    atoms_config.atoms_mov.type.setConstant(0);
    atoms_config.pairtype.resize(1, 1);
    atoms_config.pairtype(0, 0) = 0;
    atoms_config.n_pt = 1;

    int oracle_calls = 0;
    auto counting_oracle =
        [&oracle_calls](
            const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        ++oracle_calls;
        return harmonic_oracle(x);
    };

    gpr::optim::MinimizationConfig config;
    config.max_iter = 1;
    config.max_oracle_calls = 10;
    config.gp_train_iter = 5;
    config.n_initial_perturb = 0;
    config.trust_radius = 100.0;
    config.conv_tol = -1.0;
    config.verbose = false;

    auto result =
        gpr::optim::gp_minimize(counting_oracle, x_init, atoms_config, config);

    EXPECT_EQ(oracle_calls, 1);
    EXPECT_EQ(result.oracle_calls, 1);
}

gpr::AtomsConfiguration pairConfiguration()
{
    gpr::AtomsConfiguration atoms_config;
    atoms_config.atoms_mov.type.resize(1, 2);
    atoms_config.atoms_mov.type.setConstant(0);
    atoms_config.pairtype.resize(1, 1);
    atoms_config.pairtype(0, 0) = 0;
    atoms_config.n_pt = 1;
    return atoms_config;
}

std::pair<double, Eigen::VectorXd> ljPair(const Eigen::VectorXd& x)
{
    const std::vector<double> coords(x.data(), x.data() + x.size());
    const auto [energy, gradient] =
        gpr::potentials::lj_energy_gradient(coords, 1.0, 1.0);
    return {energy, Eigen::Map<const Eigen::VectorXd>(gradient.data(),
                                                      gradient.size())};
}

void expectOracleResult(const gpr::optim::MinimizationResult& result,
                        const std::function<std::pair<double, Eigen::VectorXd>(
                            const Eigen::VectorXd&)>& oracle,
                        double conv_tol)
{
    const auto [energy, gradient] = oracle(result.x_final);
    EXPECT_EQ(result.e_final, energy);
    ASSERT_EQ(result.g_final.size(), gradient.size());
    EXPECT_TRUE((result.g_final.array() == gradient.array()).all());
    if (result.converged) EXPECT_LT(gradient.norm(), conv_tol);
}

TEST(GPMinimizerTest, BowlConvergenceIsConfirmedByTheOracle)
{
    // A well in absolute coordinates has no pair-distance feature, so the
    // surrogate gradient vanishes where the true gradient is the position.
    const auto bowl =
        [](const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        return {0.5 * x.squaredNorm(), x};
    };
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;
    gpr::optim::MinimizationConfig config;
    config.max_oracle_calls = 30;
    config.verbose = false;

    const auto result =
        gpr::optim::gp_minimize(bowl, x_init, pairConfiguration(), config);

    expectOracleResult(result, bowl, config.conv_tol);
    EXPECT_LE(result.oracle_calls, config.max_oracle_calls);
}

TEST(GPMinimizerTest, LennardJonesPairReportsTheOracleEnergy)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;
    gpr::optim::MinimizationConfig config;
    config.conv_tol = 1.0e-3;
    config.max_oracle_calls = 40;
    config.verbose = false;

    const auto result =
        gpr::optim::gp_minimize(ljPair, x_init, pairConfiguration(), config);

    expectOracleResult(result, ljPair, config.conv_tol);
    EXPECT_GE(result.e_final, -1.0);
}

TEST(GPMinimizerTest, OracleBudgetBoundsEveryCall)
{
    int calls = 0;
    const auto counted = [&calls](const Eigen::VectorXd& x) {
        ++calls;
        return ljPair(x);
    };
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;
    gpr::optim::MinimizationConfig config;
    config.max_oracle_calls = 2;
    config.verbose = false;

    const auto result =
        gpr::optim::gp_minimize(counted, x_init, pairConfiguration(), config);

    EXPECT_LE(calls, config.max_oracle_calls);
    EXPECT_EQ(result.oracle_calls, calls);
}

TEST(GPMinimizerTest, FrozenAtomsStayBitwiseUnchangedAndCellEntersKernel)
{
    // Atoms 0 and 1 are frozen in a cell periodic along x and y with rows of
    // length L. Atom 2 starts at x = 0.15 and a minimum-image harmonic spring
    // pulls it across the x = 0 boundary to its target at x = 5.5, the image
    // of x = -0.5.
    const double L = 6.0;
    Eigen::VectorXd x_init(9);
    x_init << 1.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.15, 0.2, -0.1;

    gpr::AtomsConfiguration atoms_config;
    atoms_config.is_frozen.resize(1, 3);
    atoms_config.is_frozen(0, 0) = FROZEN_ATOM;
    atoms_config.is_frozen(0, 1) = FROZEN_ATOM;
    atoms_config.is_frozen(0, 2) = MOVING_ATOM;
    atoms_config.cell[0] = L;
    atoms_config.cell[4] = L;
    // Open z axis: row 2 stays zero.

    std::vector<Eigen::VectorXd> seen;
    const Eigen::Vector3d target(5.5, 0.0, 0.0);
    const auto periodic_oracle =
        [&](const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        seen.push_back(x);
        Eigen::Vector3d d = x.segment<3>(6) - target;
        d.x() -= L * std::round(d.x() / L);
        d.y() -= L * std::round(d.y() / L);
        Eigen::VectorXd g = Eigen::VectorXd::Zero(9);
        // Nonzero forces on frozen atoms must not block convergence or move
        // them.
        g.segment<3>(0) = Eigen::Vector3d(3.0, -2.0, 1.0);
        g.segment<3>(3) = Eigen::Vector3d(-1.5, 0.5, -4.0);
        g.segment<3>(6) = d;
        return {0.5 * d.squaredNorm(), g};
    };

    gpr::optim::MinimizationConfig config;
    config.conv_tol = 1.0e-3;
    config.max_oracle_calls = 40;
    config.verbose = false;

    const auto result =
        gpr::optim::gp_minimize(periodic_oracle, x_init, atoms_config, config);

    EXPECT_TRUE(result.converged);
    // Measured with GCC 13.3.0 at -O3, under the LAPACK of OpenBLAS 0.3.26 and
    // under reference LAPACK 3.12.
    EXPECT_EQ(result.oracle_calls, 12);
    EXPECT_EQ(seen.size(), static_cast<std::size_t>(result.oracle_calls));
    for (const auto& x: seen) {
        EXPECT_EQ(x.head<6>(), x_init.head<6>());
    }
    EXPECT_EQ(result.x_final.head<6>(), x_init.head<6>());
    EXPECT_EQ(result.g_final.head<6>(), Eigen::VectorXd::Zero(6));
    EXPECT_LT(result.g_final.tail<3>().norm(), config.conv_tol);
}

}  // namespace
