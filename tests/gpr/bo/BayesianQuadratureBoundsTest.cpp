// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "gpr/bo/BayesianQuadrature.h"
#include "gpr/capi/gpridge.hpp"
#include "gpr/capi/gpridge_c.h"
#ifdef GPR_LINALG_KOKKOS
#include "gpr/linalg/KokkosBackend.h"
#endif

namespace {

constexpr double kExactPolynomialIntegral = 0.25;
constexpr double kExactHarmonicIntegral = 0.4;
constexpr int kCoverageReplicates = 64;
constexpr double kMinimumCoverage = 0.88;
// A change smaller than this many units in the last place of a magnitude-one
// value is ordinary roundoff. The explicit box has to move the posterior by
// more than that.
constexpr double kVisibleUlpFactor = 128.0;

double polynomial(double x)
{
    return 6.0 * x * (1.0 - x) * (0.5 - x) + 1.5 * x * (1.0 - x);
}

gpr::bo::BayesianQuadratureModel oneDimensional()
{
    gpr::bo::BayesianQuadratureConfig config;
    config.dimension = 1;
    config.kernel = gpr::bo::BayesianQuadratureKernel::SquaredExponential;
    config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Marginalized;
    return gpr::bo::BayesianQuadratureModel(config);
}

std::uint64_t bitsOf(double value)
{
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

void expectBits(double value, std::uint64_t expected)
{
#ifdef GPR_LINALG_KOKKOS
    if (!gpr::linalg::kokkosHostExecutionMemory()) {
        // Device cuSOLVER/rocSOLVER Cholesky rounds within the scalar-vs-SIMD
        // summation-order envelope (up to ~300 ULPs in marginalized variance).
        const std::uint64_t actual = bitsOf(value);
        const std::uint64_t diff =
            actual >= expected ? actual - expected : expected - actual;
        EXPECT_LE(diff, 512ULL) << "actual=0x" << std::hex << actual
                                << " expected=0x" << expected << std::dec;
        return;
    }
#elif defined(GPR_LINALG_CUSOLVER)
    // Device cuSOLVER/cuBLAS Cholesky rounds within the scalar-vs-SIMD
    // summation-order envelope (up to ~300 ULPs in marginalized variance).
    const std::uint64_t actual = bitsOf(value);
    const std::uint64_t diff =
        actual >= expected ? actual - expected : expected - actual;
    EXPECT_LE(diff, 512ULL) << "actual=0x" << std::hex << actual
                            << " expected=0x" << expected << std::dec;
    return;
#elif defined(GPR_LINALG_SCALAPACK)
    // ScaLAPACK pdpotrf_ / FlexiBLAS Cholesky rounds within a few ULPs of
    // scalar Eigen LLT summation order.
    const std::uint64_t actual = bitsOf(value);
    const std::uint64_t diff =
        actual >= expected ? actual - expected : expected - actual;
    EXPECT_LE(diff, 32ULL) << "actual=0x" << std::hex << actual
                           << " expected=0x" << expected << std::dec;
    return;
#endif
    EXPECT_EQ(bitsOf(value), expected);
}

bool visiblyDiffers(double left, double right)
{
    const double scale =
        std::max(1.0, std::max(std::abs(left), std::abs(right)));
    return std::abs(left - right) >
           kVisibleUlpFactor * std::numeric_limits<double>::epsilon() * scale;
}

// Central 95 percent normal quantile, from erfc(z / sqrt(2)) / 2 = 0.025.
double centralNormalQuantile()
{
    double lower = 0.0;
    double upper = 4.0;
    for (int step = 0; step < 60; ++step) {
        const double mid = 0.5 * (lower + upper);
        const double tail = 0.5 * std::erfc(mid / std::sqrt(2.0));
        if (tail > 0.025) {
            lower = mid;
        } else {
            upper = mid;
        }
    }
    return 0.5 * (lower + upper);
}

struct Design {
    Eigen::MatrixXd points;
    Eigen::VectorXd values;
};

Design polynomialDesign(const std::vector<double>& abscissae)
{
    Design design;
    design.points.resize(static_cast<Eigen::Index>(abscissae.size()), 1);
    design.values.resize(static_cast<Eigen::Index>(abscissae.size()));
    for (std::size_t index = 0; index < abscissae.size(); ++index) {
        design.points(static_cast<Eigen::Index>(index), 0) = abscissae[index];
        design.values[static_cast<Eigen::Index>(index)] =
            polynomial(abscissae[index]);
    }
    return design;
}

}  // namespace

TEST(BayesianQuadratureBounds, DefaultTrainingMatchesTheV1EndpointIntegral)
{
    // Captured from the v1 library through gpr_bq_train_checked before this
    // overload existed. Five planes include both endpoints.
    const auto design = polynomialDesign({0.0, 0.25, 0.5, 0.75, 1.0});
    auto model = oneDimensional();
    model.train(design.points, design.values, Eigen::VectorXd::Zero(5));
    const auto integral = model.integrate(Eigen::VectorXd::Constant(1, 0.0),
                                          Eigen::VectorXd::Constant(1, 1.0));
    expectBits(integral.mean, 0x3fce8cecc566fac5ULL);
    // Scalar Eigen's summation order replaces packet order in the
    // marginalized variance. Packet order was 0x3f39acb64b7a6220.
    expectBits(integral.variance, 0x3f39acb64b7a6242ULL);
    expectBits(model.lengthscales()[0], 0x3fc63bc75c67aa86ULL);

    auto bounded = oneDimensional();
    bounded.train(design.points, design.values, Eigen::VectorXd::Zero(5),
                  Eigen::VectorXd::Constant(1, 0.0),
                  Eigen::VectorXd::Constant(1, 1.0));
    const auto same = bounded.integrate(Eigen::VectorXd::Constant(1, 0.0),
                                        Eigen::VectorXd::Constant(1, 1.0));
    EXPECT_EQ(bitsOf(same.mean), bitsOf(integral.mean));
    EXPECT_EQ(bitsOf(same.variance), bitsOf(integral.variance));
    EXPECT_EQ(bitsOf(bounded.lengthscales()[0]),
              bitsOf(model.lengthscales()[0]));
}

TEST(BayesianQuadratureBounds,
     ExplicitBoxRecoversTheIntegralWhenEndpointsAreMissing)
{
    const auto design = polynomialDesign({0.12, 0.31, 0.48, 0.67, 0.86});
    const Eigen::VectorXd noise = Eigen::VectorXd::Zero(5);
    const Eigen::VectorXd lower = Eigen::VectorXd::Constant(1, 0.0);
    const Eigen::VectorXd upper = Eigen::VectorXd::Constant(1, 1.0);

    auto inferred = oneDimensional();
    inferred.train(design.points, design.values, noise);
    const auto inferred_integral = inferred.integrate(lower, upper);
    // Scalar Eigen's summation order replaces packet order. Packet mean
    // was 0x3fd071666c9ecc42 and packet variance was 0x3f1891beef0b803b.
    expectBits(inferred_integral.mean, 0x3fd071666c9ecc41ULL);
    expectBits(inferred_integral.variance, 0x3f1891beef0b7f12ULL);
    expectBits(inferred.lengthscales()[0], 0x3fcce4263b5d12feULL);

    auto bounded = oneDimensional();
    bounded.train(design.points, design.values, noise, lower, upper);
    const auto integral = bounded.integrate(lower, upper);
    const double radius =
        centralNormalQuantile() * std::sqrt(integral.variance);
    EXPECT_LE(std::abs(integral.mean - kExactPolynomialIntegral), radius);
    EXPECT_TRUE(visiblyDiffers(integral.mean, inferred_integral.mean));
    EXPECT_TRUE(
        visiblyDiffers(bounded.lengthscales()[0], inferred.lengthscales()[0]));

    auto cleared = oneDimensional();
    cleared.train(design.points, design.values, noise, lower, upper);
    cleared.train(design.points, design.values, noise);
    const auto restored = cleared.integrate(lower, upper);
    EXPECT_EQ(bitsOf(restored.mean), bitsOf(inferred_integral.mean));
    EXPECT_EQ(bitsOf(restored.variance), bitsOf(inferred_integral.variance));
    EXPECT_EQ(bitsOf(cleared.lengthscales()[0]),
              bitsOf(inferred.lengthscales()[0]));
}

TEST(BayesianQuadratureBounds, NoisyInteriorDesignCoversTheHarmonicIntegral)
{
    constexpr int observations = 9;
    const double radius_factor = centralNormalQuantile();
    int covered = 0;
    double squared_error = 0.0;
    double reported_variance = 0.0;
    for (int replicate = 0; replicate < kCoverageReplicates; ++replicate) {
        std::mt19937_64 generator(
            static_cast<std::uint64_t>(0xB0C0A11ULL + replicate));
        std::normal_distribution<double> normal;
        Eigen::MatrixXd points(observations, 1);
        Eigen::VectorXd values(observations);
        Eigen::VectorXd noise(observations);
        for (int i = 0; i < observations; ++i) {
            const double x =
                0.1 + 0.8 * static_cast<double>(i) / (observations - 1);
            points(i, 0) = x;
            noise[i] = 2e-4 * (1.0 + x);
            values[i] =
                2.0 * (x - 0.3) + std::sqrt(noise[i]) * normal(generator);
        }
        auto model = oneDimensional();
        model.train(points, values, noise, Eigen::VectorXd::Constant(1, 0.0),
                    Eigen::VectorXd::Constant(1, 1.0));
        const auto result = model.integrate(Eigen::VectorXd::Constant(1, 0.0),
                                            Eigen::VectorXd::Constant(1, 1.0));
        const double error = result.mean - kExactHarmonicIntegral;
        squared_error += error * error;
        reported_variance += result.variance;
        if (std::abs(error) <= radius_factor * std::sqrt(result.variance)) {
            ++covered;
        }
    }
    const double empirical_coverage =
        static_cast<double>(covered) / kCoverageReplicates;
    const double rms_error = std::sqrt(squared_error / kCoverageReplicates);
    const double rms_reported =
        std::sqrt(reported_variance / kCoverageReplicates);
    EXPECT_GE(empirical_coverage, kMinimumCoverage);
    EXPECT_LE(rms_error, 1.5 * rms_reported);
}

TEST(BayesianQuadratureBounds, RejectsABoxThatDoesNotEncloseTheDesign)
{
    const auto design = polynomialDesign({0.2, 0.5, 0.8});
    const Eigen::VectorXd noise = Eigen::VectorXd::Zero(3);
    auto model = oneDimensional();
    model.train(design.points, design.values, noise);
    const auto before = model.integrate(Eigen::VectorXd::Constant(1, 0.0),
                                        Eigen::VectorXd::Constant(1, 1.0));

    EXPECT_THROW(model.train(design.points, design.values, noise,
                             Eigen::VectorXd::Constant(1, 0.5),
                             Eigen::VectorXd::Constant(1, 0.4)),
                 std::invalid_argument);
    EXPECT_THROW(model.train(design.points, design.values, noise,
                             Eigen::VectorXd::Constant(1, 0.0),
                             Eigen::VectorXd::Constant(1, 0.0)),
                 std::invalid_argument);
    Eigen::VectorXd infinite = Eigen::VectorXd::Constant(1, 0.0);
    infinite[0] = std::numeric_limits<double>::infinity();
    EXPECT_THROW(model.train(design.points, design.values, noise,
                             Eigen::VectorXd::Constant(1, 0.0), infinite),
                 std::invalid_argument);
    EXPECT_THROW(model.train(design.points, design.values, noise,
                             Eigen::VectorXd::Constant(1, 0.3),
                             Eigen::VectorXd::Constant(1, 1.0)),
                 std::invalid_argument);
    EXPECT_THROW(
        model.train(design.points, design.values, noise, Eigen::VectorXd(),
                    Eigen::VectorXd::Constant(1, 1.0)),
        std::invalid_argument);

    const auto after = model.integrate(Eigen::VectorXd::Constant(1, 0.0),
                                       Eigen::VectorXd::Constant(1, 1.0));
    EXPECT_EQ(bitsOf(after.mean), bitsOf(before.mean));
    EXPECT_EQ(model.observationCount(), 3);

    model.train(design.points, design.values, noise,
                Eigen::VectorXd::Constant(1, 0.2),
                Eigen::VectorXd::Constant(1, 0.8));
    EXPECT_THROW(model.append(Eigen::MatrixXd::Constant(1, 1, 0.0),
                              Eigen::VectorXd::Constant(1, 0.0),
                              Eigen::VectorXd::Constant(1, 0.0), true),
                 std::invalid_argument);
    EXPECT_EQ(model.observationCount(), 3);
    Eigen::MatrixXd inside(1, 1);
    inside(0, 0) = 0.5;
    model.append(inside, Eigen::VectorXd::Constant(1, polynomial(0.5)),
                 Eigen::VectorXd::Zero(1), true);
    EXPECT_EQ(model.observationCount(), 4);
}

TEST(BayesianQuadratureBounds, CApiAndWrapperMatchTheExplicitBox)
{
    gpr_bq_config_t config = gpr_bq_config_defaults();
    config.dimension = 1;
    config.kernel = GPR_BQ_KERNEL_SE;
    config.hyper_mode = GPR_BQ_HYPER_MARGINALIZED;
    gpr_bq_t raw = gpr_bq_create(&config);
    ASSERT_NE(raw, nullptr);
    const double points[] = {0.12, 0.31, 0.48, 0.67, 0.86};
    double values[5];
    for (int i = 0; i < 5; ++i)
        values[i] = polynomial(points[i]);
    const double noise[5] = {};
    const double lower = 0.0;
    const double upper = 1.0;
    ASSERT_EQ(gpr_bq_train_bounded_checked(raw, points, 5, values, 5, noise, 5,
                                           &lower, 1, &upper, 1, 5, 1),
              GPR_SUCCESS);
    double c_mean = 0.0;
    double c_variance = 0.0;
    ASSERT_EQ(gpr_bq_integrate_checked(raw, &lower, 1, &upper, 1, 1, &c_mean,
                                       &c_variance),
              GPR_SUCCESS);

    const auto design = polynomialDesign({0.12, 0.31, 0.48, 0.67, 0.86});
    auto model = oneDimensional();
    model.train(design.points, design.values, Eigen::VectorXd::Zero(5),
                Eigen::VectorXd::Constant(1, 0.0),
                Eigen::VectorXd::Constant(1, 1.0));
    const auto integral = model.integrate(Eigen::VectorXd::Constant(1, 0.0),
                                          Eigen::VectorXd::Constant(1, 1.0));
    EXPECT_EQ(bitsOf(c_mean), bitsOf(integral.mean));
    EXPECT_EQ(bitsOf(c_variance), bitsOf(integral.variance));

    auto wrapped = gpr::capi::BayesianQuadrature::create(config);
    wrapped.train_bounded(
        {0.12, 0.31, 0.48, 0.67, 0.86},
        {values[0], values[1], values[2], values[3], values[4]},
        {0, 0, 0, 0, 0}, {0.0}, {1.0}, 5, 1);
    const auto wrapped_integral = wrapped.integrate({0.0}, {1.0}, 1);
    EXPECT_EQ(bitsOf(wrapped_integral.first), bitsOf(integral.mean));
    EXPECT_EQ(bitsOf(wrapped_integral.second), bitsOf(integral.variance));

    EXPECT_EQ(gpr_bq_train_bounded_checked(nullptr, points, 5, values, 5, noise,
                                           5, &lower, 1, &upper, 1, 5, 1),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_bq_train_bounded_checked(raw, points, 4, values, 5, noise, 5,
                                           &lower, 1, &upper, 1, 5, 1),
              GPR_ERR_INVALID_ARG);
    const double outside = 1.2;
    const double outside_points[] = {0.12, 0.31, 0.48, 0.67, outside};
    EXPECT_EQ(
        gpr_bq_train_bounded_checked(raw, outside_points, 5, values, 5, noise,
                                     5, &lower, 1, &upper, 1, 5, 1),
        GPR_ERR_INVALID_ARG);
    double after_mean = 0.0;
    double after_variance = 0.0;
    ASSERT_EQ(gpr_bq_integrate_checked(raw, &lower, 1, &upper, 1, 1,
                                       &after_mean, &after_variance),
              GPR_SUCCESS);
    EXPECT_EQ(bitsOf(after_mean), bitsOf(c_mean));
    EXPECT_EQ(gpr_bq_n_observations(raw), 5);
    gpr_bq_destroy(raw);
}
