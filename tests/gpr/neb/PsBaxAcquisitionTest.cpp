// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

// Unit tests for the PS-BAX OIE acquisition
// (gpr/neb/oie/AcquisitionPolicy::selectPsBaxOracleTarget). PS-BAX draws M
// band-energy samples from the chain posterior covariance, runs the highest-
// interior-image saddle algorithm on each, and queries the image of maximal
// saddle-position disagreement (p_i * sigma_i). Cheng et al. NeurIPS 2024
// (arXiv:2410.20596); InfoBAX Neiswanger et al. ICML 2021 (arXiv:2104.09460).
//
// Fixture (5 interior images, diagonal K_post):
//   means = [0.0, 0.9, 1.0, 0.2, -8.0]   -> highest-mean / centrality = idx 2
//   std   = [0.05, 0.6, 0.05, 0.05, 3.0] -> max-variance (greedy)     = idx 4
// Monte-Carlo gives saddle-probabilities concentrated on idx 1/2; idx 4 has the
// largest variance but its mean is so low it is almost never the saddle, so a
// pure variance-greedy pick wastes the oracle there; PS-BAX does not.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <vector>

#include "../../../gpr/neb/oie/AcquisitionPolicy.h"

namespace {

using gpr::neb::oie::PsBaxPickResult;
using gpr::neb::oie::selectPsBaxOracleTarget;

int argmaxIndex(const std::vector<double>& v)
{
    int best = 0;
    for (int i = 1; i < static_cast<int>(v.size()); ++i)
        if (v[i] > v[best]) best = i;
    return best;
}

struct Fixture {
    std::vector<double> mean{0.0, 0.9, 1.0, 0.2, -8.0};
    std::vector<double> var{0.0025, 0.36, 0.0025, 0.0025, 9.0};  // std^2
    Eigen::MatrixXd kpost() const
    {
        const int m = static_cast<int>(var.size());
        Eigen::MatrixXd K = Eigen::MatrixXd::Zero(m, m);
        for (int i = 0; i < m; ++i) K(i, i) = var[i];
        return K;
    }
};

}  // namespace

// PS-BAX queries the contested image, NOT the highest-mean (centrality) image.
TEST(PsBaxAcquisitionTest, PicksDisagreementImageNotHighestMean)
{
    const Fixture f;
    const PsBaxPickResult r =
        selectPsBaxOracleTarget(f.mean, f.kpost(), /*num_samples=*/256,
                                /*seed=*/12345ULL);
    EXPECT_GE(r.image_index, 0);
    EXPECT_NE(r.image_index, argmaxIndex(f.mean));  // centrality = idx 2
}

// PS-BAX differs from the variance-greedy pick: idx 4 has the largest posterior
// variance but ~zero saddle-probability, so its score is tiny.
TEST(PsBaxAcquisitionTest, DiffersFromVarianceGreedyPick)
{
    const Fixture f;
    const int var_greedy = argmaxIndex(f.var);  // = 4
    const PsBaxPickResult r =
        selectPsBaxOracleTarget(f.mean, f.kpost(), 256, 12345ULL);
    EXPECT_EQ(var_greedy, 4);
    EXPECT_NE(r.image_index, var_greedy);
    EXPECT_LT(r.score[4], r.score[1]);
    EXPECT_LT(r.saddle_prob[4], 0.05);
}

// Determinism: identical (mean, K_post, seed) -> identical pick, scores, p.
TEST(PsBaxAcquisitionTest, DeterministicForFixedSeed)
{
    const Fixture f;
    const PsBaxPickResult a =
        selectPsBaxOracleTarget(f.mean, f.kpost(), 256, 777ULL);
    const PsBaxPickResult b =
        selectPsBaxOracleTarget(f.mean, f.kpost(), 256, 777ULL);
    EXPECT_EQ(a.image_index, b.image_index);
    EXPECT_EQ(a.modal_index, b.modal_index);
    ASSERT_EQ(a.score.size(), b.score.size());
    for (std::size_t i = 0; i < a.score.size(); ++i) {
        EXPECT_DOUBLE_EQ(a.score[i], b.score[i]);
        EXPECT_DOUBLE_EQ(a.saddle_prob[i], b.saddle_prob[i]);
    }
}

// Empirical saddle-location distribution is a normalized distribution.
TEST(PsBaxAcquisitionTest, SaddleProbabilityNormalized)
{
    const Fixture f;
    const PsBaxPickResult r =
        selectPsBaxOracleTarget(f.mean, f.kpost(), 256, 1ULL);
    ASSERT_EQ(r.saddle_prob.size(), f.mean.size());
    double s = 0.0;
    for (double p : r.saddle_prob) {
        EXPECT_GE(p, 0.0);
        EXPECT_LE(p, 1.0);
        s += p;
    }
    EXPECT_NEAR(s, 1.0, 1e-12);
}

// Non-degeneracy / confident-delta fallback: a flat, near-zero-variance
// posterior collapses every saddle estimate onto the mean peak (a delta
// distribution). MaxVariance would tie everywhere; PS-BAX still returns a valid
// pick -- the consensus saddle = the mean-peak image -- never -1.
TEST(PsBaxAcquisitionTest, FlatVarianceFallsBackToConsensusSaddle)
{
    std::vector<double> mean{0.0, 0.3, 1.0, 0.4, 0.0};  // peak at idx 2
    const int m = static_cast<int>(mean.size());
    Eigen::MatrixXd K = Eigen::MatrixXd::Zero(m, m);
    for (int i = 0; i < m; ++i) K(i, i) = 1e-12;  // flat, ~zero variance
    const PsBaxPickResult r = selectPsBaxOracleTarget(mean, K, 256, 99ULL);
    EXPECT_NE(r.image_index, -1);
    EXPECT_EQ(r.image_index, 2);  // consensus saddle = mean peak
    EXPECT_EQ(r.modal_index, 2);
}

// Degenerate-shape guards: empty band and shape mismatch return no pick.
TEST(PsBaxAcquisitionTest, ShapeGuards)
{
    const PsBaxPickResult empty =
        selectPsBaxOracleTarget({}, Eigen::MatrixXd(0, 0), 256, 0ULL);
    EXPECT_EQ(empty.image_index, -1);

    std::vector<double> mean{0.0, 1.0, 0.0};
    Eigen::MatrixXd wrong = Eigen::MatrixXd::Identity(2, 2);  // m=3 vs 2x2
    const PsBaxPickResult mismatch =
        selectPsBaxOracleTarget(mean, wrong, 256, 0ULL);
    EXPECT_EQ(mismatch.image_index, -1);
}
