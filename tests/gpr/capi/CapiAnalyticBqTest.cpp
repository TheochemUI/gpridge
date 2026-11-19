// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "gpr/bo/DerivativeQuadrature.h"
#include "gpr/bo/FullySymmetricQuadrature.h"
#include "gpr/bo/LatticeBayesianCubature.h"
#include "gpr/bo/MaternMixture.h"
#include "gpr/capi/gpr_optim.hpp"
#include "gpr/capi/gpr_optim_c.h"

namespace {

constexpr double kEps = std::numeric_limits<double>::epsilon();

bool bitwiseEqual(double a, double b)
{
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}

struct DerivativeProblem {
    int n_obs = 0;
    std::vector<double> x;
    std::vector<double> directions;
    std::vector<double> y;
    std::vector<double> noise;
};

// f(x) = sin(x0) cos(x1) on [0,1]^2 sampled on a 3 x 3 grid with the value at
// every node and the x0 derivative at every node, so the 18 observations mix
// both functional types.
DerivativeProblem derivativeProblem(bool with_slopes)
{
    DerivativeProblem problem;
    const double grid[] = {0.1, 0.5, 0.9};
    for (double a: grid) {
        for (double b: grid) {
            problem.x.insert(problem.x.end(), {a, b});
            problem.directions.insert(problem.directions.end(), {0.0, 0.0});
            problem.y.push_back(std::sin(a) * std::cos(b));
            problem.noise.push_back(0.0);
            ++problem.n_obs;
            if (with_slopes) {
                problem.x.insert(problem.x.end(), {a, b});
                problem.directions.insert(problem.directions.end(), {1.0, 0.0});
                problem.y.push_back(std::cos(a) * std::cos(b));
                problem.noise.push_back(1e-12);
                ++problem.n_obs;
            }
        }
    }
    return problem;
}

const double kExactIntegral = (1.0 - std::cos(1.0)) * std::sin(1.0);

}  // namespace

TEST(CapiAnalyticBq, DerivativeIntegralIsBitIdenticalToTheLibraryPath)
{
    const DerivativeProblem problem = derivativeProblem(true);
    const std::vector<double> lengthscales = {0.7, 0.7};
    const std::vector<double> lower = {0.0, 0.0};
    const std::vector<double> upper = {1.0, 1.0};
    const auto result = gpr::capi::bq_derivative_integrate(
        gpr::capi::BqKernel::SquaredExponential,
        gpr::capi::BqMeasure::LebesgueBox, 2, lengthscales, 1.5, lower, upper,
        0, false, problem.x, problem.directions, problem.y, problem.noise,
        problem.n_obs);

    using namespace gpr::bo;
    KernelEmbeddingSpec spec;
    spec.kernel = EmbeddingKernel::SquaredExponential;
    spec.variance = 1.5;
    spec.lengthscales = Eigen::Vector2d(0.7, 0.7);
    DerivativeQuadrature quadrature(
        KernelEmbedding(spec),
        EmbeddingMeasure::lebesgueBox(Eigen::Vector2d(0, 0),
                                      Eigen::Vector2d(1, 1)),
        DerivativeBasis::Constant);
    std::vector<DerivativeObservation> data;
    for (int i = 0; i < problem.n_obs; ++i) {
        DerivativeObservation datum;
        datum.point = Eigen::Vector2d(problem.x[2 * i], problem.x[2 * i + 1]);
        if (problem.directions[2 * i] != 0.0) {
            datum.direction = Eigen::Vector2d(1.0, 0.0);
        }
        datum.value = problem.y[i];
        datum.noise_variance = problem.noise[i];
        data.push_back(datum);
    }
    quadrature.setObservations(data);
    const auto direct = quadrature.integral();
    EXPECT_TRUE(bitwiseEqual(result.mean, direct.mean));
    EXPECT_TRUE(bitwiseEqual(result.variance, direct.variance));
    ASSERT_EQ(result.weights.size(), static_cast<std::size_t>(problem.n_obs));
    for (int i = 0; i < problem.n_obs; ++i) {
        EXPECT_TRUE(bitwiseEqual(result.weights[i], direct.weights[i]));
    }
    EXPECT_LE(std::abs(result.mean - kExactIntegral),
              4.0 * std::sqrt(result.variance));
}

TEST(CapiAnalyticBq, DerivativeDataShrinkTheVariance)
{
    const DerivativeProblem values = derivativeProblem(false);
    const DerivativeProblem both = derivativeProblem(true);
    const std::vector<double> lengthscales = {0.7, 0.7};
    const std::vector<double> lower = {0.0, 0.0};
    const std::vector<double> upper = {1.0, 1.0};
    const auto call = [&](const DerivativeProblem& problem) {
        return gpr::capi::bq_derivative_integrate(
            gpr::capi::BqKernel::Matern52Product,
            gpr::capi::BqMeasure::UniformBox, 2, lengthscales, 1.0, lower,
            upper, 0, false, problem.x, problem.directions, problem.y,
            problem.noise, problem.n_obs);
    };
    const auto without = call(values);
    const auto with = call(both);
    EXPECT_LT(with.variance, without.variance);
    // The uniform measure normalises the Lebesgue integral on the unit square.
    EXPECT_LE(std::abs(with.mean - kExactIntegral),
              4.0 * std::sqrt(with.variance));
}

TEST(CapiAnalyticBq, DerivativeFitReturnsPositiveHyperparameters)
{
    const DerivativeProblem problem = derivativeProblem(true);
    const std::vector<double> lower = {0.0, 0.0};
    const std::vector<double> upper = {1.0, 1.0};
    const auto fitted = gpr::capi::bq_derivative_integrate(
        gpr::capi::BqKernel::SquaredExponential,
        gpr::capi::BqMeasure::LebesgueBox, 2, {0.3, 0.3}, 1.0, lower, upper, 0,
        true, problem.x, problem.directions, problem.y, problem.noise,
        problem.n_obs);
    ASSERT_EQ(fitted.lengthscales.size(), 2U);
    EXPECT_GT(fitted.lengthscales[0], 0.0);
    EXPECT_GT(fitted.lengthscales[1], 0.0);
    EXPECT_GT(fitted.magn_sigma2, 0.0);
    EXPECT_LE(std::abs(fitted.mean - kExactIntegral),
              4.0 * std::sqrt(fitted.variance));
}

TEST(CapiAnalyticBq, GaussianMeasureIsAccepted)
{
    const DerivativeProblem problem = derivativeProblem(true);
    const auto result = gpr::capi::bq_derivative_integrate(
        gpr::capi::BqKernel::SquaredExponential, gpr::capi::BqMeasure::Gaussian,
        2, {0.7, 0.7}, 1.0, {0.5, 0.5}, {0.04, 0.0, 0.0, 0.04}, 0, false,
        problem.x, problem.directions, problem.y, problem.noise, problem.n_obs);
    // E[sin X] E[cos Y] for independent N(0.5, 0.04) coordinates.
    const double exact = std::exp(-0.04) * std::sin(0.5) * std::cos(0.5);
    EXPECT_LE(std::abs(result.mean - exact), 4.0 * std::sqrt(result.variance));
}

TEST(CapiAnalyticBq, DerivativeRejectsBadArguments)
{
    const DerivativeProblem problem = derivativeProblem(true);
    double lengthscales[2] = {0.7, 0.7};
    double magn = 1.0;
    const double lower[2] = {0.0, 0.0};
    const double upper[2] = {1.0, 1.0};
    double mean = 0.0, variance = 0.0;
    const auto call = [&](int basis, size_t x_len,
                          gpr_bq_measure_kind_t measure, double* mean_out) {
        return gpr_bq_derivative_integrate_checked(
            GPR_BQ_KERNEL_SE, measure, 2, lengthscales, 2, &magn, lower, 2,
            upper, 2, basis, 0, problem.x.data(), x_len,
            problem.directions.data(), problem.directions.size(),
            problem.y.data(), problem.y.size(), problem.noise.data(),
            problem.noise.size(), problem.n_obs, mean_out, &variance, nullptr,
            0);
    };
    EXPECT_EQ(call(0, problem.x.size(), GPR_BQ_MEASURE_LEBESGUE_BOX, &mean),
              GPR_SUCCESS);
    EXPECT_EQ(call(2, problem.x.size(), GPR_BQ_MEASURE_LEBESGUE_BOX, &mean),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(call(0, problem.x.size() - 1, GPR_BQ_MEASURE_LEBESGUE_BOX, &mean),
              GPR_ERR_INVALID_ARG);
    EXPECT_NE(std::string(gpr_last_error_message()).find("X"),
              std::string::npos);
    EXPECT_EQ(
        call(0, problem.x.size(), static_cast<gpr_bq_measure_kind_t>(7), &mean),
        GPR_ERR_INVALID_ARG);
    EXPECT_EQ(call(0, problem.x.size(), GPR_BQ_MEASURE_LEBESGUE_BOX, nullptr),
              GPR_ERR_INVALID_ARG);
}

TEST(CapiAnalyticBq, FreeEnergyProfileRecoversAQuadraticAndIsPathIndependent)
{
    // A(x, y) = x^2 + y^2 / 2 + 0.3 x y, so A(1, 1) - A(0, 0) = 1.8.
    std::vector<double> positions, tangents, forces;
    const double nodes[] = {0.0, 0.35, 0.7, 1.05};
    int count = 0;
    for (double a: nodes) {
        for (double b: nodes) {
            const double angle = 0.4 * count;
            const double t0 = std::cos(angle), t1 = std::sin(angle);
            const double g0 = 2.0 * a + 0.3 * b, g1 = b + 0.3 * a;
            positions.insert(positions.end(), {a, b});
            tangents.insert(tangents.end(), {t0, t1});
            forces.push_back(-(g0 * t0 + g1 * t1));
            ++count;
        }
    }
    const std::vector<double> lengthscales = {1.2, 1.2};
    const std::vector<double> errors(static_cast<std::size_t>(count), 1e-4);
    const auto profile = [&](const std::vector<double>& path, int n_path) {
        return gpr::capi::free_energy_profile(
            gpr::capi::BqKernel::SquaredExponential, 2, lengthscales, 4.0, -1.0,
            positions, tangents, forces, errors, count, path, n_path);
    };
    const auto straight = profile({0, 0, 0.5, 0.5, 1, 1}, 3);
    const auto detour = profile({0, 0, 1.0, 0.0, 1, 1}, 3);
    ASSERT_EQ(straight.mean.size(), 3U);
    EXPECT_EQ(straight.mean[0], 0.0);
    const double sigma = std::sqrt(straight.covariance[8]);
    EXPECT_GT(sigma, 0.0);
    EXPECT_LE(std::abs(straight.mean[2] - 1.8), 4.0 * sigma);
    // The end-point functional does not depend on the intermediate node.
    EXPECT_TRUE(bitwiseEqual(straight.mean[2], detour.mean[2]));
    EXPECT_TRUE(bitwiseEqual(straight.covariance[8], detour.covariance[8]));
    EXPECT_TRUE(bitwiseEqual(straight.covariance[1], straight.covariance[3]));
    EXPECT_TRUE(bitwiseEqual(straight.covariance[2], straight.covariance[6]));
}

TEST(CapiAnalyticBq, SymmetricNodesAndIntegralMatchTheLibrary)
{
    const std::vector<double> generators = {0.0, 0.0, 0.5, 0.0,
                                            0.5, 0.5, 0.9, 0.3};
    const auto nodes = gpr::capi::bq_symmetric_nodes(2, false, generators, 4);
    // Orbit sizes of the origin, an axis point, a diagonal point and a generic
    // point under the hyperoctahedral group in two dimensions.
    ASSERT_EQ(nodes.orbit_sizes.size(), 4U);
    EXPECT_EQ(nodes.orbit_sizes[0], 1);
    EXPECT_EQ(nodes.orbit_sizes[1], 4);
    EXPECT_EQ(nodes.orbit_sizes[2], 4);
    EXPECT_EQ(nodes.orbit_sizes[3], 8);
    EXPECT_EQ(nodes.n_nodes, 17);
    std::vector<double> values(static_cast<std::size_t>(nodes.n_nodes));
    for (int i = 0; i < nodes.n_nodes; ++i) {
        const double a = nodes.nodes[2 * i], b = nodes.nodes[2 * i + 1];
        values[i] = std::exp(-(a * a + b * b));
    }
    const std::vector<double> lengthscales = {0.8, 0.8};
    const auto capi = gpr::capi::bq_symmetric_integrate(
        gpr::capi::BqKernel::SquaredExponential,
        gpr::capi::BqMeasure::LebesgueBox, 2, lengthscales, 1.0, {-2.0, -2.0},
        {2.0, 2.0}, false, true, generators, 4, values);

    using namespace gpr::bo;
    KernelEmbeddingSpec spec;
    spec.lengthscales = Eigen::Vector2d(0.8, 0.8);
    std::vector<Eigen::VectorXd> rows = {
        Eigen::Vector2d(0, 0), Eigen::Vector2d(0.5, 0),
        Eigen::Vector2d(0.5, 0.5), Eigen::Vector2d(0.9, 0.3)};
    FullySymmetricConfig config;
    config.constant_basis = true;
    FullySymmetricQuadrature quadrature(
        KernelEmbedding(spec),
        EmbeddingMeasure::lebesgueBox(Eigen::Vector2d(-2, -2),
                                      Eigen::Vector2d(2, 2)),
        NodeSymmetry::FullySymmetric, rows, config);
    const auto direct = quadrature.integrate(
        Eigen::Map<const Eigen::VectorXd>(values.data(), values.size()));
    EXPECT_TRUE(bitwiseEqual(capi.first, direct.mean));
    EXPECT_TRUE(bitwiseEqual(capi.second, direct.variance));
    const double erf2 = std::erf(2.0);
    const double exact = M_PI * erf2 * erf2;
    EXPECT_LE(std::abs(capi.first - exact), 4.0 * std::sqrt(capi.second));
}

TEST(CapiAnalyticBq, SymmetricNodesReportTheCountWithoutBuffers)
{
    const double generators[] = {0.3, 0.2, 0.1};
    int count = 0;
    ASSERT_EQ(gpr_bq_symmetric_nodes_checked(3, 1, generators, 3, 1, &count,
                                             nullptr, 0, nullptr, 0),
              GPR_SUCCESS);
    EXPECT_EQ(count, 8);  // 2^3 sign patterns
    double too_small[3 * 7];
    EXPECT_EQ(gpr_bq_symmetric_nodes_checked(3, 1, generators, 3, 1, &count,
                                             too_small, 21, nullptr, 0),
              GPR_ERR_INVALID_ARG);
}

TEST(CapiAnalyticBq, LatticeCubatureMatchesTheLibraryAndFitsTheKernel)
{
    constexpr int n = 101;
    constexpr int dims = 3;
    const std::vector<double> shape(dims, 0.5);
    const std::vector<int> z =
        gpr::capi::bq_lattice_generating_vector(n, dims, 2, shape);
    ASSERT_EQ(z.size(), static_cast<std::size_t>(dims));
    EXPECT_EQ(z[0], 1);
    std::vector<double> values(n);
    const double two_pi = 2.0 * M_PI;
    for (int i = 0; i < n; ++i) {
        double f = 1.0;
        for (int d = 0; d < dims; ++d) {
            const double t = std::fmod(static_cast<double>(i) * z[d] / n, 1.0);
            f += 0.3 * std::cos(two_pi * t) / (d + 1);
        }
        values[i] = f;
    }
    const auto fixed = gpr::capi::bq_lattice_integrate(
        n, dims, z, {}, 2, shape, 1.0, 1e-10, true, false, values);
    std::vector<long long> generating(z.begin(), z.end());
    gpr::bo::LatticeKernelSpec spec;
    spec.order = 2;
    spec.shape = Eigen::VectorXd::Constant(dims, 0.5);
    spec.scale = 1.0;
    spec.noise_variance = 1e-10;
    const gpr::bo::LatticeBayesianCubature cubature(
        n, generating, Eigen::VectorXd::Zero(dims), spec);
    const auto direct = cubature.integrate(
        Eigen::Map<const Eigen::VectorXd>(values.data(), n), true);
    EXPECT_TRUE(bitwiseEqual(fixed.mean, direct.mean));
    EXPECT_TRUE(bitwiseEqual(fixed.variance, direct.variance));
    EXPECT_LE(std::abs(fixed.mean - 1.0), 4.0 * std::sqrt(fixed.variance));

    const auto fitted = gpr::capi::bq_lattice_integrate(
        n, dims, z, {}, 2, shape, 1.0, 1e-10, true, true, values);
    EXPECT_GE(fitted.log_marginal_likelihood,
              fixed.log_marginal_likelihood - 16.0 * kEps);
    EXPECT_LE(std::abs(fitted.mean - 1.0), 4.0 * std::sqrt(fitted.variance));
}

TEST(CapiAnalyticBq, LatticeRejectsRepeatedPoints)
{
    // z = n repeats the first point n times, so the circulant Gram matrix is
    // singular and the call must refuse rather than return a number.
    const int z[1] = {8};
    double shape[1] = {1.0};
    double scale = 1.0;
    const std::vector<double> values(8, 1.0);
    double mean = 0.0, variance = 0.0;
    const int status = gpr_bq_lattice_integrate_checked(
        8, 1, z, 1, nullptr, 0, 2, shape, 1, &scale, 0.0, 1, 0, values.data(),
        8, &mean, &variance, nullptr);
    EXPECT_NE(status, GPR_SUCCESS);
}

TEST(CapiAnalyticBq, MaternMixtureRuleIsCertified)
{
    for (const double nu: {1.5, 2.5}) {
        const auto rule = gpr::capi::bq_matern_mixture_rule(nu);
        ASSERT_FALSE(rule.weights.empty());
        ASSERT_EQ(rule.weights.size(), rule.variance_multipliers.size());
        EXPECT_GE(rule.kernel_error_bound, 0.0);
        const double allowance =
            static_cast<double>(rule.weights.size()) * kEps;
        for (double r = 0.0; r <= 12.0; r += 0.125) {
            double sum = 0.0;
            for (std::size_t j = 0; j < rule.weights.size(); ++j) {
                sum += rule.weights[j] * std::exp(-0.5 * nu * r * r /
                                                  rule.variance_multipliers[j]);
            }
            EXPECT_LE(std::abs(sum - gpr::bo::maternProfile(nu, r)),
                      rule.kernel_error_bound + allowance)
                << "nu=" << nu << " r=" << r;
        }
    }
    int count = 0;
    EXPECT_EQ(gpr_bq_matern_mixture_rule_checked(0.5, 0.0, &count, nullptr, 0,
                                                 nullptr, 0, nullptr),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_bq_matern_mixture_rule_checked(1.5, 0.0, &count, nullptr, 0,
                                                 nullptr, 0, nullptr),
              GPR_SUCCESS);
    std::vector<double> small(1);
    EXPECT_EQ(gpr_bq_matern_mixture_rule_checked(1.5, 0.0, &count, small.data(),
                                                 1, nullptr, 0, nullptr),
              GPR_ERR_INVALID_ARG);
}
