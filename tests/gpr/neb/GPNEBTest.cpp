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

// Verifies that the OIE loop consumes a caller-supplied VarianceEstimator
// instead of the legacy 1.0 placeholder. Stub variance is a spike at one
// specific image (midpoint); under MaxVariance the oracle should be called
// on that image's positions first. This pins the wiring end-to-end from
// GPNEBConfig::variance_estimator through selectNextImage into the oracle.
TEST(GPNEBTest, OIEUsesVarianceEstimator)
{
    Eigen::VectorXd min1(2), min2(2);
    min1 << gpr::potentials::MULLER_BROWN_MINIMA[0][0],
            gpr::potentials::MULLER_BROWN_MINIMA[0][1];
    min2 << gpr::potentials::MULLER_BROWN_MINIMA[1][0],
            gpr::potentials::MULLER_BROWN_MINIMA[1][1];

    const int n_imgs = 5;  // 3 intermediate images
    const int target_idx = 2;  // middle intermediate image

    // Record positions of every oracle call after the initial endpoint +
    // intermediate eval phase. The first MaxVariance-driven pick should
    // hit `target_idx`'s positions.
    std::vector<Eigen::VectorXd> oracle_positions;
    auto recording_oracle = [&oracle_positions](const Eigen::VectorXd& x)
        -> std::pair<double, Eigen::VectorXd> {
        oracle_positions.push_back(x);
        std::vector<double> xy = {x(0), x(1)};
        auto [e, g] = gpr::potentials::muller_brown_energy_gradient(xy);
        return {e, Eigen::Map<Eigen::VectorXd>(g.data(), 2)};
    };

    // Intermediate image positions are interpolated between min1 and min2
    // at (i+1)/(n_imgs-1) for i in 0..n_int-1. Stubbed variance is 10 at
    // image (target_idx+1), 0 elsewhere.
    auto stub_variance = [&](const Eigen::VectorXd& x) -> double {
        const double t =
            static_cast<double>(target_idx + 1) / (n_imgs - 1);
        Eigen::VectorXd target = min1 + t * (min2 - min1);
        return (x - target).norm() < 1e-6 ? 10.0 : 0.0;
    };

    gpr::neb::GPNEBConfig cfg;
    cfg.mode = gpr::neb::NEBMode::OIE;
    cfg.max_outer_iter = 1;        // only need the first OIE pick
    cfg.conv_tol = 1e-9;
    cfg.evals_per_iter = 1;
    cfg.inner_step_size = 1e-6;    // tiny: positions ~= interpolation
    cfg.acquisition = gpr::neb::AcquisitionType::MaxVariance;
    cfg.climbing_image = false;
    cfg.verbose = false;
    cfg.variance_estimator = stub_variance;

    auto result = gpr::neb::gpNEB(recording_oracle, min1, min2, n_imgs, cfg);
    (void)result;

    // First n_imgs calls: endpoints + 3 intermediate initial evals
    // (indices 0 = min1, 1 = target-2-intermediate, ..., 4 = min2 in
    // evaluation order). The OIE-picked image is the (n_imgs+1)-th call.
    ASSERT_GT(static_cast<int>(oracle_positions.size()), n_imgs)
        << "OIE did not perform any acquisition-driven call";

    // gpNEB applies one steepest-descent step before the OIE pick (see the
    // "Step on the surface" block in GPNEB.cpp's outer loop), so the picked
    // image has drifted from its initial interpolation position. Rather
    // than hard-coding a drift tolerance, check that the picked position
    // is closer to the target image's initial interpolation than to any
    // non-target intermediate image -- identity of the picked image, not
    // its post-step location, is what pins the variance-driven pick.
    const Eigen::VectorXd& picked = oracle_positions[n_imgs];
    double target_dist = std::numeric_limits<double>::infinity();
    double best_other_dist = std::numeric_limits<double>::infinity();
    int n_int = n_imgs - 2;
    for (int idx = 0; idx < n_int; ++idx) {
        const double ti = static_cast<double>(idx + 1) / (n_imgs - 1);
        Eigen::VectorXd pos_i = min1 + ti * (min2 - min1);
        const double di = (picked - pos_i).norm();
        if (idx == target_idx) {
            target_dist = di;
        } else {
            best_other_dist = std::min(best_other_dist, di);
        }
    }
    EXPECT_LT(target_dist, best_other_dist)
        << "MaxVariance picked an image other than target " << target_idx
        << "; picked_pos=" << picked.transpose()
        << " target_dist=" << target_dist
        << " best_other_dist=" << best_other_dist;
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
