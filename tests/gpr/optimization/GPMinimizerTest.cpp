// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>

#include "../../../gpr/optimization/GPMinimizer.h"
#include "../../../gpr/potentials/AnalyticalPotentials.h"

namespace {

// Simple 1D harmonic oracle: E = 0.5*(x-2)^2
auto harmonic_oracle = [](const Eigen::VectorXd& x)
    -> std::pair<double, Eigen::VectorXd> {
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
    config.max_iter = 3;
    config.max_oracle_calls = 12;
    config.gp_train_iter = 50;
    config.n_initial_perturb = 2;
    config.conv_tol = 0.5;
    config.jitter_sigma2 = 1e-4;
    config.verbose = false;

    auto result = gpr::optim::gp_minimize(harmonic_oracle, x_init,
                                           atoms_config, config);

    EXPECT_GT(result.oracle_calls, 0);
    EXPECT_TRUE(std::isfinite(result.e_final));
    // Energy should decrease from initial
    double e_init = 0.0;
    for (int i = 0; i < 6; ++i) e_init += 0.5 * (x_init(i) - 2.0) * (x_init(i) - 2.0);
    EXPECT_LE(result.e_final, e_init + 0.1)
        << "Energy should not increase significantly during minimization";
}

TEST(GPMinimizerTest, TrajectoryTracked)
{
    Eigen::VectorXd x_init(6);
    x_init << 1.0, 1.0, 1.0, 1.0, 1.0, 1.0;

    gpr::AtomsConfiguration atoms_config;
    atoms_config.atoms_mov.type.resize(1, 2);
    atoms_config.atoms_mov.type.setConstant(0);
    atoms_config.pairtype.resize(1, 1);
    atoms_config.pairtype(0, 0) = 0;
    atoms_config.n_pt = 1;

    gpr::optim::MinimizationConfig config;
    config.max_iter = 3;
    config.max_oracle_calls = 12;
    config.gp_train_iter = 50;
    config.n_initial_perturb = 2;
    config.jitter_sigma2 = 1e-4;
    config.verbose = false;

    auto result = gpr::optim::gp_minimize(harmonic_oracle, x_init,
                                           atoms_config, config);

    EXPECT_FALSE(result.energy_trajectory.empty());
    EXPECT_GE(result.oracle_calls,
              static_cast<int>(result.energy_trajectory.size()))
        << "Oracle calls should be >= trajectory entries";
}

}  // namespace
