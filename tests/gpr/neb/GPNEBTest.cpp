// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>

#include "../../../gpr/neb/GPNEB.h"
#include "../../../gpr/potentials/AnalyticalPotentials.h"

namespace {

// Muller-Brown oracle
auto mb_oracle = [](const Eigen::VectorXd& x)
    -> std::pair<double, Eigen::VectorXd> {
    std::vector<double> xy = {x(0), x(1)};
    auto [e, g] = gpr::potentials::muller_brown_energy_gradient(xy);
    return {e, Eigen::Map<Eigen::VectorXd>(g.data(), 2)};
};

TEST(GPNEBTest, StandardNEB)
{
    Eigen::VectorXd min1(2), min2(2);
    min1 << gpr::potentials::MULLER_BROWN_MINIMA[0][0],
            gpr::potentials::MULLER_BROWN_MINIMA[0][1];
    min2 << gpr::potentials::MULLER_BROWN_MINIMA[1][0],
            gpr::potentials::MULLER_BROWN_MINIMA[1][1];

    gpr::neb::GPNEBConfig config;
    config.mode = gpr::neb::NEBMode::Standard;
    config.max_outer_iter = 20;
    config.conv_tol = 1.0;  // loose convergence for speed
    config.spring_constant = 0.5;
    config.inner_step_size = 0.001;
    config.climbing_image = false;
    config.verbose = false;

    auto result = gpr::neb::gpNEB(mb_oracle, min1, min2, 5, config);

    EXPECT_GT(result.oracle_calls, 0);
    EXPECT_GT(result.outer_iterations, 0);
    EXPECT_TRUE(std::isfinite(result.barrier_energy));
    EXPECT_FALSE(result.max_force_history.empty());
}

TEST(GPNEBTest, OIEMode)
{
    Eigen::VectorXd min1(2), min2(2);
    min1 << gpr::potentials::MULLER_BROWN_MINIMA[0][0],
            gpr::potentials::MULLER_BROWN_MINIMA[0][1];
    min2 << gpr::potentials::MULLER_BROWN_MINIMA[1][0],
            gpr::potentials::MULLER_BROWN_MINIMA[1][1];

    gpr::neb::GPNEBConfig config;
    config.mode = gpr::neb::NEBMode::OIE;
    config.max_outer_iter = 10;
    config.conv_tol = 1.0;
    config.spring_constant = 0.5;
    config.inner_step_size = 0.001;
    config.evals_per_iter = 1;
    config.acquisition = gpr::neb::AcquisitionType::MaxForce;
    config.climbing_image = false;
    config.verbose = false;

    auto result = gpr::neb::gpNEB(mb_oracle, min1, min2, 5, config);

    // OIE should use fewer oracle calls than standard
    EXPECT_GT(result.oracle_calls, 0);
    EXPECT_TRUE(std::isfinite(result.barrier_energy));
}

TEST(GPNEBTest, OracleCallsOIELessThanStandard)
{
    Eigen::VectorXd min1(2), min2(2);
    min1 << gpr::potentials::MULLER_BROWN_MINIMA[0][0],
            gpr::potentials::MULLER_BROWN_MINIMA[0][1];
    min2 << gpr::potentials::MULLER_BROWN_MINIMA[1][0],
            gpr::potentials::MULLER_BROWN_MINIMA[1][1];

    int n_imgs = 5;
    int n_outer = 10;

    // Standard: evaluates all 5 intermediate images per iteration
    gpr::neb::GPNEBConfig cfg_std;
    cfg_std.mode = gpr::neb::NEBMode::Standard;
    cfg_std.max_outer_iter = n_outer;
    cfg_std.conv_tol = 0.01;
    cfg_std.inner_step_size = 0.001;
    cfg_std.climbing_image = false;
    cfg_std.verbose = false;
    auto res_std = gpr::neb::gpNEB(mb_oracle, min1, min2, n_imgs, cfg_std);

    // OIE: evaluates 1 image per iteration
    gpr::neb::GPNEBConfig cfg_oie;
    cfg_oie.mode = gpr::neb::NEBMode::OIE;
    cfg_oie.max_outer_iter = n_outer;
    cfg_oie.conv_tol = 0.01;
    cfg_oie.evals_per_iter = 1;
    cfg_oie.inner_step_size = 0.001;
    cfg_oie.climbing_image = false;
    cfg_oie.verbose = false;
    auto res_oie = gpr::neb::gpNEB(mb_oracle, min1, min2, n_imgs, cfg_oie);

    EXPECT_LT(res_oie.oracle_calls, res_std.oracle_calls)
        << "OIE should use fewer oracle calls than standard NEB";
}

}  // namespace
