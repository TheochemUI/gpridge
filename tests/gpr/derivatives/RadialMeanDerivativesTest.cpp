// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <tuple>

#include "gpr/bo/StationaryKernel.h"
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

double radialValue(RadialProfile profile, double squared_distance)
{
    if (profile == RadialProfile::Matern32) {
        return gpr::bo::Matern32(1.0)(squared_distance);
    }
    if (profile == RadialProfile::Matern52) {
        return gpr::bo::Matern52(1.0)(squared_distance);
    }
    return std::exp(-squared_distance);
}

double radialSlope(RadialProfile profile, double squared_distance)
{
    if (profile == RadialProfile::Matern32) {
        return gpr::bo::Matern32(1.0).derivative(squared_distance);
    }
    if (profile == RadialProfile::Matern52) {
        return gpr::bo::Matern52(1.0).derivative(squared_distance);
    }
    return -std::exp(-squared_distance);
}

double predictedEnergy(const RadialMeanExpansion& model,
                       const Eigen::VectorXd& query)
{
    double sum = 0.0;
    for (Eigen::Index i = 0; i < model.centers.rows(); ++i) {
        const Eigen::VectorXd offset = query - model.centers.row(i).transpose();
        const double contraction =
            model.gradient_weights.row(i).transpose().dot(offset);
        sum += model.energy_weights(i) *
                   radialValue(model.profile, offset.squaredNorm()) -
               2.0 * radialSlope(model.profile, offset.squaredNorm()) *
                   contraction;
    }
    return model.magnitude * sum;
}

Eigen::VectorXd energyDifference(const RadialMeanExpansion& model,
                                 const Eigen::VectorXd& query, double step)
{
    Eigen::VectorXd gradient(query.size());
    for (Eigen::Index axis = 0; axis < query.size(); ++axis) {
        Eigen::VectorXd upper = query;
        Eigen::VectorXd lower = query;
        upper(axis) += step;
        lower(axis) -= step;
        gradient(axis) =
            (predictedEnergy(model, upper) - predictedEnergy(model, lower)) /
            (2.0 * step);
    }
    return gradient;
}

RadialMeanExpansion twoCentres(RadialProfile profile, bool zero_gradient)
{
    RadialMeanExpansion model;
    model.profile = profile;
    model.magnitude = 1.7;
    model.centers.resize(2, 3);
    model.centers.row(0) << 0.2, -0.4, 0.1;
    model.centers.row(1) << -0.7, 0.3, 0.5;
    model.energy_weights.resize(2);
    model.energy_weights << -1.2, 0.4;
    model.gradient_weights.resize(2, 3);
    model.gradient_weights.row(0) << 0.5, -0.3, 0.8;
    model.gradient_weights.row(1) << -0.2, 0.1, 0.4;
    if (zero_gradient) model.gradient_weights.setZero();
    return model;
}

RadialMeanExpansion withoutFirst(const RadialMeanExpansion& model)
{
    RadialMeanExpansion rest;
    rest.profile = model.profile;
    rest.magnitude = model.magnitude;
    rest.centers = model.centers.bottomRows(1);
    rest.energy_weights = model.energy_weights.tail(1);
    rest.gradient_weights = model.gradient_weights.bottomRows(1);
    return rest;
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

TEST(RadialMeanDerivatives, Matern32HessianWithGradientWeightsHasNoLimit)
{
    const auto e = expansion(RadialProfile::Matern32, 3, 4, 41);
    ASSERT_GT(e.gradient_weights.cwiseAbs().maxCoeff(), 0.0);
    const Eigen::VectorXd q = e.centers.row(1).transpose();
    const Eigen::VectorXd u = randomVector(4, 43);
    for (const auto method: kMethods) {
        Eigen::VectorXd hu;
        Eigen::MatrixXd hessian;
        EXPECT_FALSE(
            gpr::derivatives::radialMeanHessianVector(e, method, q, u, hu))
            << static_cast<int>(method);
        EXPECT_EQ(hu.size(), 0);
        EXPECT_FALSE(gpr::derivatives::radialMeanHessian(e, method, q, hessian))
            << static_cast<int>(method);
        EXPECT_EQ(hessian.size(), 0);
    }
}

TEST(RadialMeanDerivatives, ForwardModeRefusesAMaternCentre)
{
    Eigen::VectorXd u(3);
    u << 0.2, -0.5, 0.4;
    for (const auto profile:
         {RadialProfile::Matern32, RadialProfile::Matern52}) {
        const auto e = twoCentres(profile, false);
        const Eigen::VectorXd q = e.centers.row(0).transpose();
        for (const auto method:
             {MeanDerivativeMethod::HyperDual, MeanDerivativeMethod::Jet}) {
            Eigen::VectorXd gradient;
            Eigen::VectorXd action;
            EXPECT_FALSE(
                gpr::derivatives::radialMeanGradient(e, method, q, gradient))
                << static_cast<int>(profile) << " " << static_cast<int>(method);
            EXPECT_EQ(gradient.size(), 0);
            EXPECT_FALSE(gpr::derivatives::radialMeanHessianVector(e, method, q,
                                                                   u, action))
                << static_cast<int>(method);
            EXPECT_EQ(action.size(), 0);
        }
    }
}

TEST(RadialMeanDerivatives, ClosedFormsMatchTheLimitAtAnExactCentre)
{
    Eigen::VectorXd direction(3);
    direction << 0.2, -0.5, 0.4;
    const auto check = [&](RadialProfile profile, bool zero_gradient,
                           double energy_factor, double gradient_tolerance,
                           double hessian_tolerance) {
        const auto model = twoCentres(profile, zero_gradient);
        const Eigen::VectorXd query = model.centers.row(0).transpose();
        const Eigen::VectorXd fd = energyDifference(model, query, 1e-6);
        const auto rest = withoutFirst(model);
        for (const auto method: {MeanDerivativeMethod::Analytic,
                                 MeanDerivativeMethod::Generated}) {
            Eigen::VectorXd gradient;
            ASSERT_TRUE(gpr::derivatives::radialMeanGradient(model, method,
                                                             query, gradient))
                << static_cast<int>(method);
            EXPECT_LE(relative(gradient, fd), gradient_tolerance)
                << static_cast<int>(method);
            Eigen::VectorXd rest_gradient;
            ASSERT_TRUE(gpr::derivatives::radialMeanGradient(
                rest, method, query, rest_gradient));
            const double weight =
                profile == RadialProfile::Matern32
                    ? 3.0
                    : (profile == RadialProfile::Matern52 ? 5.0 / 3.0 : 2.0);
            const Eigen::VectorXd limit =
                rest_gradient + model.magnitude * weight *
                                    model.gradient_weights.row(0).transpose();
            EXPECT_LE(relative(gradient, limit), 1e-12);

            Eigen::VectorXd action;
            Eigen::MatrixXd hessian;
            ASSERT_TRUE(gpr::derivatives::radialMeanHessianVector(
                model, method, query, direction, action));
            ASSERT_TRUE(gpr::derivatives::radialMeanHessian(model, method,
                                                            query, hessian));
            EXPECT_LE(relative(hessian * direction, action), 1e-12);
            Eigen::VectorXd rest_action;
            ASSERT_TRUE(gpr::derivatives::radialMeanHessianVector(
                rest, method, query, direction, rest_action));
            const Eigen::VectorXd hessian_limit =
                rest_action + model.magnitude * energy_factor *
                                  model.energy_weights(0) * direction;
            EXPECT_LE(relative(action, hessian_limit), 1e-12);
            const Eigen::VectorXd hessian_fd =
                (energyDifference(model, query + 1e-5 * direction, 1e-5) -
                 energyDifference(model, query - 1e-5 * direction, 1e-5)) /
                (2.0 * 1e-5);
            EXPECT_LE(relative(action, hessian_fd), hessian_tolerance);
        }
    };
    check(RadialProfile::Matern32, true, -3.0, 1e-5, 1e-3);
    check(RadialProfile::Matern52, false, -5.0 / 3.0, 1e-6, 1e-3);
    check(RadialProfile::Matern52, true, -5.0 / 3.0, 1e-6, 1e-3);
    check(RadialProfile::SquaredExponential, false, -2.0, 1e-6, 1e-4);

    // The SE mean is smooth everywhere, including at a centre.
    const auto smooth = expansion(RadialProfile::SquaredExponential, 3, 4, 41);
    const Eigen::VectorXd centre = smooth.centers.row(1).transpose();
    Eigen::VectorXd analytic;
    Eigen::VectorXd jet;
    ASSERT_TRUE(gpr::derivatives::radialMeanHessianVector(
        smooth, MeanDerivativeMethod::Analytic, centre, randomVector(4, 43),
        analytic));
    ASSERT_TRUE(gpr::derivatives::radialMeanHessianVector(
        smooth, MeanDerivativeMethod::Jet, centre, randomVector(4, 43), jet));
    EXPECT_LE(relative(jet, analytic), 1e-12);
}

TEST(RadialMeanDerivatives, MaternGradientScalesPerCoordinate)
{
    Eigen::VectorXd length(3);
    length << 0.4, 1.1, 2.5;
    Eigen::VectorXd cartesian(3);
    cartesian << 0.2, -0.4, 0.1;
    Eigen::VectorXd offset(3);
    offset << 0.3, -0.2, 0.15;
    RadialMeanExpansion model = twoCentres(RadialProfile::Matern32, false);
    model.centers.row(0) = cartesian.cwiseQuotient(length).transpose();
    model.centers.row(1) =
        (cartesian + offset).cwiseQuotient(length).transpose();
    const Eigen::VectorXd query = model.centers.row(0).transpose();
    Eigen::VectorXd descriptor;
    ASSERT_TRUE(gpr::derivatives::radialMeanGradient(
        model, MeanDerivativeMethod::Analytic, query, descriptor));
    const Eigen::VectorXd cartesian_gradient = descriptor.cwiseQuotient(length);
    Eigen::VectorXd difference(3);
    constexpr double step = 1e-6;
    for (Eigen::Index axis = 0; axis < 3; ++axis) {
        Eigen::VectorXd upper = cartesian;
        Eigen::VectorXd lower = cartesian;
        upper(axis) += step;
        lower(axis) -= step;
        const double high = predictedEnergy(model, upper.cwiseQuotient(length));
        const double low = predictedEnergy(model, lower.cwiseQuotient(length));
        difference(axis) = (high - low) / (2.0 * step);
    }
    EXPECT_LE(relative(cartesian_gradient, difference), 1e-4);
    RadialMeanExpansion isotropic = model;
    isotropic.centers.row(0) = cartesian.transpose();
    isotropic.centers.row(1) = (cartesian + offset).transpose();
    Eigen::VectorXd unscaled;
    const Eigen::VectorXd isotropic_query =
        isotropic.centers.row(0).transpose();
    ASSERT_TRUE(gpr::derivatives::radialMeanGradient(
        isotropic, MeanDerivativeMethod::Analytic, isotropic_query, unscaled));
    EXPECT_GT((cartesian_gradient - unscaled).cwiseAbs().maxCoeff(), 1e-2);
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
