// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

#include "../../../gpr/covariance_functions/SexpatCF.h"
#include "../../../gpr/numerics/PortableMath.h"

namespace {
// Reference values are rounded from evaluations at 200 decimal digits.
// Hexadecimal arguments preserve the exact binary64 inputs.
TEST(PortableMathTest, CovarianceExponentialsRoundExactly)
{
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(gpr::numerics::exp(-0x1.d3dfb7fa9ed1fp-1)),
        std::bit_cast<std::uint64_t>(0x1.9a9d64b69e1dep-2));
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(gpr::numerics::exp(-0x1.a7890bfd34465p-1)),
        std::bit_cast<std::uint64_t>(0x1.bfc2367ed3251p-2));
    EXPECT_EQ(gpr::numerics::exp(0.0), 1.0);
    EXPECT_EQ(gpr::numerics::exp(1.0), 0x1.5bf0a8b145769p+1);
    EXPECT_EQ(gpr::numerics::exp(-1.0), 0x1.78b56362cef38p-2);
}

TEST(PortableMathTest, PriorConstantsRoundExactly)
{
    EXPECT_EQ(gpr::numerics::lgamma(10.0), 0x1.99a8921a7f7cfp+3);
    EXPECT_EQ(gpr::numerics::lgamma(10.5), 0x1.be199a0f64394p+3);
    EXPECT_EQ(gpr::numerics::lgamma(20.0), 0x1.3ab8153363985p+5);
    EXPECT_EQ(gpr::numerics::lgamma(20.5), 0x1.46a6e9fba19d8p+5);
    EXPECT_EQ(gpr::numerics::log(1.0), 0.0);
    EXPECT_EQ(gpr::numerics::log(2.0), 0x1.62e42fefa39efp-1);
    EXPECT_EQ(gpr::numerics::log(0x1.9a9d64b69e1dfp-2), -0x1.d3dfb7fa9ed1ep-1);
    EXPECT_EQ(gpr::numerics::log(0x1.bfc2367ed3252p-2), -0x1.a7890bfd34464p-1);
}

TEST(PortableMathTest, QuadratureTailsMatchRoundedReferences)
{
    // MPFR at 192 bits, including the joins in the Gaussian integral.
    EXPECT_EQ(gpr::numerics::erf(-1.25), -0x1.d8865d98abe01p-1);
    EXPECT_EQ(gpr::numerics::erf(0.25), 0x1.1af54e232d609p-2);
    EXPECT_EQ(gpr::numerics::erfc(0.03125), 0x1.edf3a9ba22dadp-1);
    EXPECT_EQ(gpr::numerics::erfc(0.78125), 0x1.13af1e11be721p-2);
    EXPECT_EQ(gpr::numerics::erfc(0.84375), 0x1.dcb8cae2d747fp-3);
    EXPECT_TRUE(std::signbit(gpr::numerics::erf(-0.0)));
    EXPECT_GT(gpr::numerics::erfc(27.0), 0.0);
    EXPECT_EQ(gpr::numerics::erfc(28.0), 0.0);
}

TEST(PortableMathTest, SpecialValuesKeepTheirDomains)
{
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(gpr::numerics::exp(-inf), 0.0);
    EXPECT_EQ(gpr::numerics::exp(inf), inf);
    EXPECT_EQ(gpr::numerics::log(0.0), -inf);
    EXPECT_EQ(gpr::numerics::log(inf), inf);
    EXPECT_TRUE(std::isnan(gpr::numerics::log(-1.0)));
    EXPECT_TRUE(std::isnan(gpr::numerics::exp(nan)));
    EXPECT_TRUE(std::isnan(gpr::numerics::log(nan)));
    EXPECT_TRUE(std::isnan(gpr::numerics::lgamma(nan)));
}

TEST(PortableMathTest, OperatorPredictionAndTrainingUseRoundedExponentials)
{
    gpr::AtomsConfiguration configuration;
    configuration.atoms_mov.type.setZero(1, 2);
    configuration.atoms_froz_active.type.resize(1, 0);
    configuration.atoms_froz_active.positions.resize(1, 0);
    configuration.pairtype.setZero(1, 1);
    configuration.n_pt = 1;
    gpr::SexpatCF covariance;
    covariance.setConfInfo(configuration);
    covariance.setMagnSigma2(1.0);
    covariance.getLengthScaleRef().resize(1, 1);
    gpr::Coord positions = gpr::Coord::Zero(2, 6);
    positions(0, 3) = 1.0;
    positions(1, 3) = 2.0;
    Eigen::VectorXd weights = Eigen::VectorXd::Zero(14);
    weights.head(2).setOnes();

    // For inverse distances 1 and 1/2, the kernel exponent is -1/(4*l*l).
    // The references round that binary64 exponent at 180 decimal digits,
    // then evaluate the analytic energy-only quadratic and its derivative.
    const double cases[][4] = {
        {0x1.0bac710cb295fp-2, 0x1.a62485b9ace87p-6, 0x1.06989216e6b3ap+1,
         0x1.82200a58c5f83p-2},
        {0x1.4ca57a786c226p-2, 0x1.7f42ca2527ed7p-4, 0x1.17f42ca2527edp+1,
         0x1.c5fb6e8a1da25p-1},
        {0x1.8f4f0d844d014p-2, 0x1.8ba79d1d9c528p-3, 0x1.3174f3a3b38a5p+1,
         0x1.453e51b22e56cp+0},
        {0x1.a88ce703afb7ep-2, 0x1.de4b758b14ad2p-3, 0x1.3bc96eb16295ap+1,
         0x1.5bd0617100578p+0},
    };
    for (const auto& values: cases) {
        SCOPED_TRACE(values[0]);
        covariance.setLengthScale(values[0]);
        Eigen::VectorXd quadratic = Eigen::VectorXd::Zero(2);
        covariance.trainingGradientAlphaK(positions, weights.head(2), weights,
                                          quadratic);
        EXPECT_EQ(quadratic(0), values[2]);
        EXPECT_EQ(quadratic(1), values[3]);

        const gpr::Coord train = positions.topRows(1);
        const gpr::Coord query = positions.bottomRows(1);
        Eigen::VectorXd alpha = Eigen::VectorXd::Zero(7);
        alpha(0) = 1.0;
        Eigen::VectorXd energy = Eigen::VectorXd::Zero(1);
        gpr::Coord gradient = gpr::Coord::Zero(1, 6);
        covariance.predictMeanAlphaK(train, query, alpha.head(1), alpha, energy,
                                     gradient);
        EXPECT_EQ(energy(0), values[1]);
        gpr::SexpatCF::PreparedAlphaK prepared;
        ASSERT_TRUE(
            covariance.prepareAlphaK(train, alpha.head(1), alpha, prepared));
        energy.setZero();
        gradient.setZero();
        covariance.predictMeanAlphaKPrepared(prepared, query, energy, gradient);
        EXPECT_EQ(energy(0), values[1]);
    }
}
}  // namespace
