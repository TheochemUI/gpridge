// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.
//
// Unit tests for the scale-free trust region (gpr/ml/ScaleFreeTrustRegion).
// The radius = tau * median_pairwise_distance is degree-1 homogeneous so it
// auto-rescales per system (tau invariant); the TREGO rho-ratio self-tunes it;
// the restricted-variance floor bounds extrapolation; the split certifier
// accepts a saddle on true-PES force + the all-image variance envelope only.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <vector>

#include "../../../backend/Macros.h"
#include "../../../gpr/ml/ScaleFreeTrustRegion.h"

namespace gpr {
namespace tests {

namespace {

EigenMatrix baseTrainingSet()
{
    EigenMatrix R(3, 9);
    R.row(0) << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0;
    R.row(1) << 0.2, 0.1, 0.0, 1.1, 0.0, 0.0, 0.0, 1.3, 0.0;
    R.row(2) << 0.5, 0.0, 0.3, 1.4, 0.2, 0.0, 0.1, 1.0, 0.2;
    return R;
}

}  // namespace

// (a) System-size invariance: scaling every coordinate by s scales the radius
// by s while tau (radius/spread) is recovered identically.
TEST(ScaleFreeTrustRegion, RadiusScalesLinearlyWithTrainingSpread)
{
    const EigenMatrix R1 = baseTrainingSet();
    for (double s: {2.0, 3.7, 11.0}) {
        const EigenMatrix R2 = s * R1;
        const double m1 = medianPairwiseDistance(R1);
        const double m2 = medianPairwiseDistance(R2);
        ASSERT_GT(m1, 0.0);
        EXPECT_NEAR(m2, s * m1,
                    1e-9 * std::max(1.0, m2));  // degree-1 homogeneous

        ScaleFreeTrustConfig cfg;
        cfg.radius_floor = 0.0;
        ScaleFreeTrustRegion tr1(cfg), tr2(cfg);
        tr1.initFromTrainingSpread(m1);
        tr2.initFromTrainingSpread(m2);
        ASSERT_GT(tr1.radius(), 0.0);
        EXPECT_NEAR(tr2.radius() / tr1.radius(), s, 1e-9);
        EXPECT_NEAR(tr1.radius() / m1, tr2.radius() / m2, 1e-12);
        EXPECT_NEAR(tr1.radius() / m1, cfg.tau, 1e-12);
    }
}

// (b) rho-ratio update is deterministic and monotone in the expected branches.
TEST(ScaleFreeTrustRegion, RhoUpdateGrowsAboveAndShrinksBelowThresholds)
{
    ScaleFreeTrustConfig cfg;
    {  // grow: rho strictly above rho_grow
        ScaleFreeTrustRegion tr(cfg);
        tr.initFromTrainingSpread(10.0);
        const double r0 = tr.radius();
        const double r1 = tr.updateRadiusFromRhoValue(cfg.rho_grow + 0.1);
        EXPECT_GT(r1, r0);
        EXPECT_DOUBLE_EQ(r1, cfg.grow_factor * r0);
    }
    {  // shrink: rho strictly below rho_shrink
        ScaleFreeTrustRegion tr(cfg);
        tr.initFromTrainingSpread(10.0);
        const double r0 = tr.radius();
        const double r1 = tr.updateRadiusFromRhoValue(cfg.rho_shrink - 0.1);
        EXPECT_LT(r1, r0);
        EXPECT_DOUBLE_EQ(r1, cfg.shrink_factor * r0);
    }
    {  // keep: rho strictly inside the band
        ScaleFreeTrustRegion tr(cfg);
        tr.initFromTrainingSpread(10.0);
        const double r0 = tr.radius();
        const double mid = 0.5 * (cfg.rho_shrink + cfg.rho_grow);
        EXPECT_DOUBLE_EQ(tr.updateRadiusFromRhoValue(mid), r0);
    }
    {  // actual/predicted form: zero predicted change forces a shrink
        ScaleFreeTrustRegion tr(cfg);
        tr.initFromTrainingSpread(10.0);
        const double r0 = tr.radius();
        EXPECT_LT(tr.updateRadiusFromRho(/*actual=*/1.0, /*predicted=*/0.0),
                  r0);
    }
}

// (c) Variance floor rejects an over-confident step and admits a calibrated
// one; the threshold is kappa * largest gradient component, not a constant.
TEST(ScaleFreeTrustRegion, VarianceFloorRejectsOverConfidentStep)
{
    ScaleFreeTrustConfig cfg;
    ScaleFreeTrustRegion tr(cfg);
    const double g_max = 2.0;
    const double threshold = cfg.variance_floor_kappa * g_max;
    EXPECT_TRUE(tr.stepWithinVarianceFloor(0.5 * threshold, g_max));
    EXPECT_TRUE(tr.stepWithinVarianceFloor(threshold, g_max));
    EXPECT_FALSE(tr.stepWithinVarianceFloor(1.5 * threshold, g_max));
    EXPECT_FALSE(tr.stepWithinVarianceFloor(1e-6, 0.0));  // flat region
    EXPECT_TRUE(tr.stepWithinVarianceFloor(0.0, 0.0));
}

// (d) Split certifier: certified on true-PES force AND the all-image variance
// envelope, independent of any trust radius.
TEST(ScaleFreeTrustRegion, FinalCertifierSeparatesForceFromVarianceEnvelope)
{
    const double conv_tol = 0.01;
    const double envelope = 1.0;  // eV^2
    {                             // converged
        std::vector<double> var = {0.1, 0.2, 0.3};
        const SaddleCertificate c =
            certifyFinalSaddle(0.5 * conv_tol, conv_tol, var, envelope);
        EXPECT_TRUE(c.force_ok);
        EXPECT_TRUE(c.variance_ok);
        EXPECT_TRUE(c.certified);
    }
    {  // low force but one image still uncertain -> not a saddle
        std::vector<double> var = {0.1, 5.0, 0.3};
        const SaddleCertificate c =
            certifyFinalSaddle(0.5 * conv_tol, conv_tol, var, envelope);
        EXPECT_TRUE(c.force_ok);
        EXPECT_FALSE(c.variance_ok);
        EXPECT_FALSE(c.certified);
    }
    {  // confident band but force above tol -> not converged
        std::vector<double> var = {0.1, 0.2, 0.3};
        const SaddleCertificate c =
            certifyFinalSaddle(2.0 * conv_tol, conv_tol, var, envelope);
        EXPECT_FALSE(c.force_ok);
        EXPECT_FALSE(c.certified);
    }
}

}  // namespace tests
}  // namespace gpr
