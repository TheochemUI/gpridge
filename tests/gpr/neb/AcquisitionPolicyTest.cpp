// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

// Parity tests for the TPE-style OIE acquisition
// (gpr/neb/oie/AcquisitionPolicy) against the validated prototype
// refs/tpe_oie_prototype.py. The three cases reproduce the prototype's Case A /
// B / C assertions and the no-magic-number schedule, per
// docs/orgmode/design/oie_tpe_acquisition.org Acceptance Tests.

#include <gtest/gtest.h>

#include <algorithm>
#include <vector>

#include "../../../gpr/neb/oie/AcquisitionPolicy.h"

namespace {

using gpr::neb::oie::confidenceMet;
using gpr::neb::oie::AcquisitionPolicy;
using gpr::neb::oie::saddleExists;
using gpr::neb::oie::selectTpeOracleTarget;
using gpr::neb::oie::tpeObjectiveLogName;
using gpr::neb::oie::tpeObjectiveForSaddleState;
using gpr::neb::oie::TpeObjective;
using gpr::neb::oie::TpePickResult;
using gpr::neb::oie::ucbBeta;

int argmaxInterior(const std::vector<double>& whole)
{
    int best = 1;
    double v = whole[1];
    for (int i = 1; i < static_cast<int>(whole.size()) - 1; ++i) {
        if (whole[i] > v) {
            v = whole[i];
            best = i;
        }
    }
    return best;
}

// Case A: collapsed / UNCONFIDENT band (early, high variance). The acquisition
// must explore the max-variance interior image first.
TEST(AcquisitionPolicyTest, UnconfidentBandExploresMaxVarianceImage)
{
    const std::vector<double> energy = {0.0, 0.3, 0.5, 0.45, 0.2, 0.0};
    const std::vector<double> e_var = {0.0, 0.4, 0.05, 0.9, 0.3, 0.0};
    const std::vector<double> f_norm = {0.0, 0.6, 0.5, 0.7, 0.4, 0.0};
    const std::vector<double> f_var = {0.0, 0.2, 0.1, 0.8, 0.2, 0.0};

    EXPECT_FALSE(confidenceMet(energy, e_var, /*outer_iter=*/2));
    const TpePickResult r =
        selectTpeOracleTarget(energy, e_var, f_norm, f_var, /*outer_iter=*/2);
    EXPECT_FALSE(r.confident);
    EXPECT_FALSE(r.from_ci_saddle);
    // max-variance interior image is index 3
    const int max_var_idx =
        1 +
        static_cast<int>(std::max_element(e_var.begin() + 1, e_var.end() - 1) -
                         (e_var.begin() + 1));
    EXPECT_EQ(r.image_index, max_var_idx);
    EXPECT_EQ(r.image_index, 3);
}

TEST(AcquisitionPolicyTest, TpeSelectsFromEligibleInteriorImages)
{
    const std::vector<double> energy = {0.0, 0.3, 0.5, 0.45, 0.2, 0.0};
    const std::vector<double> e_var = {0.0, 0.4, 0.05, 0.9, 0.3, 0.0};
    const std::vector<double> f_norm = {0.0, 0.6, 0.5, 0.7, 0.4, 0.0};
    const std::vector<double> f_var = {0.0, 0.2, 0.1, 0.8, 0.2, 0.0};
    const std::vector<char> eligible = {0, 0, 0, 0, 1, 0};

    const AcquisitionPolicy policy(eligible);
    const TpePickResult r = policy.selectTpeOracleTarget(
        energy, e_var, f_norm, f_var, /*outer_iter=*/2);

    EXPECT_FALSE(r.confident);
    EXPECT_FALSE(r.from_ci_saddle);
    EXPECT_EQ(r.image_index, 4);
}

TEST(AcquisitionPolicyTest, AmbiguousSaddleIdentityOverridesForceOutlier)
{
    const std::vector<double> energy = {0.0, 1.0, 1.1, 0.2, -0.2, 0.0};
    const std::vector<double> e_var = {0.0, 0.25, 0.25, 0.01, 0.01, 0.0};
    const std::vector<double> f_norm = {0.0, 0.1, 0.1, 0.1, 10.0, 0.0};
    const std::vector<double> f_var = {0.0, 0.01, 0.01, 0.01, 10.0, 0.0};

    const auto force_pick =
        AcquisitionPolicy({}, TpeObjective::ForceAccuracy)
            .selectTpeOracleTarget(energy, e_var, f_norm, f_var,
                                   /*outer_iter=*/20);
    const auto saddle_pick =
        AcquisitionPolicy({}, TpeObjective::SaddleIdentity)
            .selectTpeOracleTarget(energy, e_var, f_norm, f_var,
                                   /*outer_iter=*/20);

    EXPECT_EQ(force_pick.image_index, 4);
    EXPECT_EQ(saddle_pick.image_index, 2);
}

TEST(AcquisitionPolicyTest, SaddleIdentityRequiresResolvedChainCertificate)
{
    EXPECT_EQ(tpeObjectiveForSaddleState(/*ci_active=*/true,
                                         /*candidate_confident=*/false,
                                         /*chain_certificate_met=*/true),
              TpeObjective::SaddleIdentity);
    EXPECT_EQ(tpeObjectiveForSaddleState(/*ci_active=*/true,
                                         /*candidate_confident=*/false,
                                         /*chain_certificate_met=*/false),
              TpeObjective::ForceAccuracy);
    EXPECT_EQ(tpeObjectiveForSaddleState(/*ci_active=*/true,
                                         /*candidate_confident=*/true,
                                         /*chain_certificate_met=*/true),
              TpeObjective::ForceAccuracy);
    EXPECT_EQ(tpeObjectiveForSaddleState(/*ci_active=*/false,
                                         /*candidate_confident=*/false,
                                         /*chain_certificate_met=*/true),
              TpeObjective::ForceAccuracy);
}

TEST(AcquisitionPolicyTest, InactiveTpeDecisionHasDistinctLogName)
{
    EXPECT_STREQ(tpeObjectiveLogName(/*evaluated=*/false,
                                     TpeObjective::ForceAccuracy),
                 "inactive");
    EXPECT_STREQ(tpeObjectiveLogName(/*evaluated=*/true,
                                     TpeObjective::ForceAccuracy),
                 "force");
    EXPECT_STREQ(tpeObjectiveLogName(/*evaluated=*/true,
                                     TpeObjective::SaddleIdentity),
                 "saddle_identity");
}

// Case B: healthy / CONFIDENT band (late, variance collapsed) with a clear
// interior energy maximum. The acquisition must pick the true interior maximum.
TEST(AcquisitionPolicyTest, ConfidentBandPicksTrueInteriorMaximum)
{
    const std::vector<double> energy = {0.0, 0.6, 1.4, 2.1, 1.1, 0.0};
    const std::vector<double> e_var = {0.0, 1e-4, 1e-4, 1e-4, 1e-4, 0.0};
    const std::vector<double> f_norm = {0.0, 0.1, 0.2, 0.15, 0.1, 0.0};
    const std::vector<double> f_var = {0.0, 1e-5, 1e-5, 1e-5, 1e-5, 0.0};

    EXPECT_TRUE(confidenceMet(energy, e_var, /*outer_iter=*/40));
    EXPECT_TRUE(saddleExists(energy));
    const TpePickResult r =
        selectTpeOracleTarget(energy, e_var, f_norm, f_var, /*outer_iter=*/40);
    EXPECT_TRUE(r.confident);
    EXPECT_TRUE(r.from_ci_saddle);
    EXPECT_EQ(r.image_index, argmaxInterior(energy));
    EXPECT_EQ(r.image_index, 3);
}

// Case C: CONFIDENT but NO saddle (monotonic, endpoints not bracketing). No
// spurious CI is committed; the policy keeps refining the band via TPE.
TEST(AcquisitionPolicyTest, ConfidentMonotonicBandCommitsNoClimbingImage)
{
    const std::vector<double> energy = {0.0, 0.4, 0.8, 1.2, 1.6, 2.0};
    const std::vector<double> e_var = {0.0, 1e-4, 1e-4, 1e-4, 1e-4, 0.0};
    const std::vector<double> f_norm = {0.0, 0.3, 0.2, 0.1, 0.05, 0.0};
    const std::vector<double> f_var = {0.0, 1e-5, 1e-5, 1e-5, 1e-5, 0.0};

    EXPECT_FALSE(saddleExists(energy));
    const TpePickResult r =
        selectTpeOracleTarget(energy, e_var, f_norm, f_var, /*outer_iter=*/40);
    EXPECT_FALSE(r.from_ci_saddle);
    EXPECT_GE(r.image_index, 1);
    EXPECT_LE(r.image_index, static_cast<int>(energy.size()) - 2);
}

// Case D: EXOTHERMIC band, small barrier over a large reaction energy. The
// confidence yardstick must be the saddle prominence (0.6 eV), not the band
// span (3.6 eV): with interior std 0.3 the barrier is NOT resolved
// (beta_t * 0.3 >> 0.6) even though the span-based gate would fire and pin a
// climbing image prematurely. Once variance collapses, confidence follows
// and the CI pick lands on the true interior maximum.
TEST(AcquisitionPolicyTest, ExothermicBandConfidenceUsesProminenceNotSpan)
{
    const std::vector<double> energy = {0.0, 0.4, 0.6, -0.8, -2.2, -3.0};
    const std::vector<double> noisy_var = {0.0, 0.09, 0.09, 0.09, 0.09, 0.0};
    const std::vector<double> f_norm = {0.0, 0.3, 0.2, 0.4, 0.2, 0.0};
    const std::vector<double> f_var = {0.0, 0.02, 0.02, 0.02, 0.02, 0.0};

    EXPECT_TRUE(saddleExists(energy));
    // Unresolved barrier: beta(40, 4) ~ 5.1, so 5.1 * 0.3 = 1.5 > 0.6
    // prominence (but < 3.6 span, which a span-based gate accepts).
    EXPECT_FALSE(confidenceMet(energy, noisy_var, /*outer_iter=*/40));
    const TpePickResult r_noisy = selectTpeOracleTarget(
        energy, noisy_var, f_norm, f_var, /*outer_iter=*/40);
    EXPECT_FALSE(r_noisy.confident);
    EXPECT_FALSE(r_noisy.from_ci_saddle);

    // Resolved barrier: std 0.01, 5.1 * 0.01 well under 0.6 prominence.
    const std::vector<double> tight_var = {0.0, 1e-4, 1e-4, 1e-4, 1e-4, 0.0};
    EXPECT_TRUE(confidenceMet(energy, tight_var, /*outer_iter=*/40));
    const TpePickResult r_tight = selectTpeOracleTarget(
        energy, tight_var, f_norm, f_var, /*outer_iter=*/40);
    EXPECT_TRUE(r_tight.confident);
    EXPECT_TRUE(r_tight.from_ci_saddle);
    EXPECT_EQ(r_tight.image_index, 2);
}

// The GP-UCB schedule grows with both outer iteration and band size, and is
// finite and positive (no hand-set kappa, no NaN at the t=1 boundary).
TEST(AcquisitionPolicyTest, UcbBetaScheduleGrowsAndStaysFinite)
{
    const double b_early = ucbBeta(/*outer_iter=*/1, /*n=*/4);
    const double b_late = ucbBeta(/*outer_iter=*/40, /*n=*/4);
    const double b_wide = ucbBeta(/*outer_iter=*/40, /*n=*/16);
    EXPECT_TRUE(std::isfinite(b_early));
    EXPECT_GT(b_early, 0.0);
    EXPECT_GT(b_late, b_early);  // grows with iteration
    EXPECT_GT(b_wide, b_late);   // grows with band size
}

// A confident band with the interior maximum at the support boundary (image 1)
// is still selected as the CI saddle (no off-by-one from the index mapping).
TEST(AcquisitionPolicyTest, ConfidentSaddleAtBoundaryInteriorImage)
{
    const std::vector<double> energy = {0.0, 2.0, 1.2, 0.6, 0.3, 0.0};
    const std::vector<double> e_var = {0.0, 1e-4, 1e-4, 1e-4, 1e-4, 0.0};
    const std::vector<double> f_norm = {0.0, 0.1, 0.1, 0.1, 0.1, 0.0};
    const std::vector<double> f_var = {0.0, 1e-5, 1e-5, 1e-5, 1e-5, 0.0};
    const TpePickResult r =
        selectTpeOracleTarget(energy, e_var, f_norm, f_var, /*outer_iter=*/40);
    EXPECT_TRUE(r.from_ci_saddle);
    EXPECT_EQ(r.image_index, 1);
}

}  // namespace
