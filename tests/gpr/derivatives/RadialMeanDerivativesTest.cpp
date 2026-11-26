// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <random>
#include <tuple>

#include "gpr/derivatives/RadialMeanDerivatives.h"

namespace {

using gpr::derivatives::MeanDerivativeMethod;
using gpr::derivatives::RadialMeanExpansion;
using gpr::derivatives::RadialProfile;

constexpr MeanDerivativeMethod kMethods[] = {
    MeanDerivativeMethod::Analytic, MeanDerivativeMethod::Generated,
    MeanDerivativeMethod::HyperDual, MeanDerivativeMethod::Jet};
constexpr RadialProfile kProfiles[] = {RadialProfile::SquaredExponential,
                                       RadialProfile::Matern32,
                                       RadialProfile::Matern52};

RadialMeanExpansion expansion(RadialProfile profile, Eigen::Index n,
                              Eigen::Index m, std::uint64_t seed)
{
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    RadialMeanExpansion e;
    e.profile = profile;
    e.magnitude = 1.7;
    e.centers = Eigen::MatrixXd::NullaryExpr(n, m, [&] { return unit(rng); });
    e.energy_weights =
        Eigen::VectorXd::NullaryExpr(n, [&] { return unit(rng); });
    e.gradient_weights =
        Eigen::MatrixXd::NullaryExpr(n, m, [&] { return 0.6 * unit(rng); });
    return e;
}

Eigen::VectorXd randomVector(Eigen::Index m, std::uint64_t seed)
{
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    return Eigen::VectorXd::NullaryExpr(m, [&] { return unit(rng); });
}

double relative(const Eigen::MatrixXd& a, const Eigen::MatrixXd& b)
{
    return (a - b).cwiseAbs().maxCoeff() /
           std::max(1e-300, b.cwiseAbs().maxCoeff());
}

class RadialMeanMethods
    : public ::testing::TestWithParam<std::tuple<RadialProfile, int>> { };

TEST_P(RadialMeanMethods, EveryMethodMatchesAnalyticToRounding)
{
    const RadialProfile profile = std::get<0>(GetParam());
    const Eigen::Index m = std::get<1>(GetParam());
    const auto e = expansion(profile, 7, m, 11 + static_cast<unsigned>(m));
    const Eigen::VectorXd q = randomVector(m, 3);
    const Eigen::VectorXd u = randomVector(m, 5);
    Eigen::VectorXd g0, hu0;
    Eigen::MatrixXd h0;
    ASSERT_TRUE(gpr::derivatives::radialMeanGradient(
        e, MeanDerivativeMethod::Analytic, q, g0));
    ASSERT_TRUE(gpr::derivatives::radialMeanHessianVector(
        e, MeanDerivativeMethod::Analytic, q, u, hu0));
    ASSERT_TRUE(gpr::derivatives::radialMeanHessian(
        e, MeanDerivativeMethod::Analytic, q, h0));
    EXPECT_LE(relative(h0 * u, hu0), 1e-13);
    EXPECT_LE(relative(h0, h0.transpose()), 0.0);
    for (const auto method: kMethods) {
        Eigen::VectorXd g, hu;
        Eigen::MatrixXd h;
        ASSERT_TRUE(gpr::derivatives::radialMeanGradient(e, method, q, g));
        ASSERT_TRUE(
            gpr::derivatives::radialMeanHessianVector(e, method, q, u, hu));
        ASSERT_TRUE(gpr::derivatives::radialMeanHessian(e, method, q, h));
        const int id = static_cast<int>(method);
        EXPECT_LE(relative(g, g0), 1e-12) << "method " << id;
        EXPECT_LE(relative(hu, hu0), 1e-12) << "method " << id;
        EXPECT_LE(relative(h, h0), 1e-12) << "method " << id;
    }
}

TEST_P(RadialMeanMethods, HessianVectorMatchesRichardsonGradientDifference)
{
    const RadialProfile profile = std::get<0>(GetParam());
    const Eigen::Index m = std::get<1>(GetParam());
    const auto e = expansion(profile, 7, m, 29 + static_cast<unsigned>(m));
    const Eigen::VectorXd q = randomVector(m, 7);
    const Eigen::VectorXd u = randomVector(m, 9).normalized();
    const auto gradient_at = [&](double h) {
        Eigen::VectorXd g;
        EXPECT_TRUE(gpr::derivatives::radialMeanGradient(
            e, MeanDerivativeMethod::Analytic, Eigen::VectorXd(q + h * u), g));
        return g;
    };
    const auto central = [&](double h) {
        return Eigen::VectorXd((gradient_at(h) - gradient_at(-h)) / (2.0 * h));
    };
    const double h = 1e-3;
    const Eigen::VectorXd fd = (4.0 * central(0.5 * h) - central(h)) / 3.0;
    for (const auto method: kMethods) {
        Eigen::VectorXd hu;
        ASSERT_TRUE(
            gpr::derivatives::radialMeanHessianVector(e, method, q, u, hu));
        EXPECT_LE(relative(hu, fd), 1e-8) << static_cast<int>(method);
    }
}

INSTANTIATE_TEST_SUITE_P(ProfilesAndDimensions, RadialMeanMethods,
                         ::testing::Combine(::testing::ValuesIn(kProfiles),
                                            ::testing::Values(1, 3, 6)));

TEST(RadialMeanDerivatives, MaternIsRefusedAtAnExactCentre)
{
    for (const auto profile:
         {RadialProfile::Matern32, RadialProfile::Matern52}) {
        const auto e = expansion(profile, 3, 4, 41);
        const Eigen::VectorXd q = e.centers.row(1).transpose();
        const Eigen::VectorXd u = randomVector(4, 43);
        for (const auto method: kMethods) {
            Eigen::VectorXd hu;
            EXPECT_FALSE(
                gpr::derivatives::radialMeanHessianVector(e, method, q, u, hu))
                << static_cast<int>(method);
            EXPECT_EQ(hu.size(), 0);
        }
    }
    // The SE mean is smooth everywhere, including at a centre.
    const auto e = expansion(RadialProfile::SquaredExponential, 3, 4, 41);
    const Eigen::VectorXd q = e.centers.row(1).transpose();
    Eigen::VectorXd h0, h1;
    ASSERT_TRUE(gpr::derivatives::radialMeanHessianVector(
        e, MeanDerivativeMethod::Analytic, q, randomVector(4, 43), h0));
    ASSERT_TRUE(gpr::derivatives::radialMeanHessianVector(
        e, MeanDerivativeMethod::Jet, q, randomVector(4, 43), h1));
    EXPECT_LE(relative(h1, h0), 1e-12);
}

TEST(RadialMeanDerivatives, CountedEvaluationMatchesDoubleToReductionOrder)
{
    using gpr::derivatives::CountedReal;
    using Vector = Eigen::Matrix<CountedReal, Eigen::Dynamic, 1>;
    const auto e = expansion(RadialProfile::Matern52, 5, 4, 51);
    const Eigen::VectorXd q = randomVector(4, 53);
    const Eigen::VectorXd u = randomVector(4, 55);
    for (const auto method:
         {MeanDerivativeMethod::Analytic, MeanDerivativeMethod::Generated}) {
        Eigen::VectorXd plain;
        Vector counted;
        ASSERT_TRUE(
            gpr::derivatives::radialMeanHessianVector(e, method, q, u, plain));
        gpr::derivatives::operationCounts() = {};
        ASSERT_TRUE(gpr::derivatives::radialMeanHessianVector<CountedReal>(
            e, method, q.cast<CountedReal>(), u.cast<CountedReal>(), counted));
        EXPECT_GT(gpr::derivatives::operationCounts().total(), 0u);
        // Eigen vectorises double dot products and not CountedReal ones; the
        // operations are the same, the reduction order is not.
        Eigen::VectorXd values(plain.size());
        for (Eigen::Index i = 0; i < plain.size(); ++i)
            values(i) = counted(i).value();
        EXPECT_LE(relative(values, plain), 1e-14);
    }
    // Nested AutoDiff over a class scalar does not compile in Eigen 3.4,
    // so the AD methods refuse a counting scalar instead of guessing.
    for (const auto method:
         {MeanDerivativeMethod::HyperDual, MeanDerivativeMethod::Jet}) {
        Vector counted;
        EXPECT_FALSE(gpr::derivatives::radialMeanHessianVector<CountedReal>(
            e, method, q.cast<CountedReal>(), u.cast<CountedReal>(), counted));
        EXPECT_EQ(counted.size(), 0);
    }
}

TEST(RadialMeanDerivatives, ClosedFormCountsAreLinearInCentres)
{
    // A deterministic cost model, not a timing: the closed-form HVP spends
    // the same operations on every centre.
    using gpr::derivatives::CountedReal;
    using Vector = Eigen::Matrix<CountedReal, Eigen::Dynamic, 1>;
    const auto count = [](MeanDerivativeMethod method, Eigen::Index n,
                          Eigen::Index m) {
        const auto e = expansion(RadialProfile::SquaredExponential, n, m, 61);
        Vector out;
        gpr::derivatives::operationCounts() = {};
        EXPECT_TRUE(gpr::derivatives::radialMeanHessianVector<CountedReal>(
            e, method, randomVector(m, 63).cast<CountedReal>(),
            randomVector(m, 65).cast<CountedReal>(), out));
        return gpr::derivatives::operationCounts().total();
    };
    for (const auto method:
         {MeanDerivativeMethod::Analytic, MeanDerivativeMethod::Generated}) {
        const auto c4 = count(method, 4, 5), c8 = count(method, 8, 5),
                   c12 = count(method, 12, 5);
        EXPECT_EQ(c12 - c8, c8 - c4) << static_cast<int>(method);
    }
}

}  // namespace
