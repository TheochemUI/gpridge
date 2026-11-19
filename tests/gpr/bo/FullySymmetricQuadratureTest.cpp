// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <set>
#include <vector>

#include "gpr/bo/DerivativeQuadrature.h"
#include "gpr/bo/FullySymmetricQuadrature.h"
#include "gpr/bo/KernelEmbedding.h"

namespace {

using gpr::bo::DerivativeBasis;
using gpr::bo::DerivativeObservation;
using gpr::bo::DerivativeQuadrature;
using gpr::bo::EmbeddingKernel;
using gpr::bo::EmbeddingMeasure;
using gpr::bo::FullySymmetricConfig;
using gpr::bo::FullySymmetricQuadrature;
using gpr::bo::KernelEmbedding;
using gpr::bo::KernelEmbeddingSpec;
using gpr::bo::NodeSymmetry;

constexpr double kEps = std::numeric_limits<double>::epsilon();

KernelEmbeddingSpec spec(EmbeddingKernel kernel, double variance,
                         std::vector<double> lengthscales)
{
    KernelEmbeddingSpec result;
    result.kernel = kernel;
    result.variance = variance;
    result.lengthscales = Eigen::Map<Eigen::VectorXd>(
        lengthscales.data(), static_cast<Eigen::Index>(lengthscales.size()));
    return result;
}

Eigen::VectorXd vec(std::initializer_list<double> values)
{
    Eigen::VectorXd result(static_cast<Eigen::Index>(values.size()));
    Eigen::Index i = 0;
    for (const double v: values) {
        result[i++] = v;
    }
    return result;
}

DerivativeQuadrature denseModel(const KernelEmbedding& embedding,
                                const EmbeddingMeasure& measure,
                                DerivativeBasis basis,
                                const Eigen::MatrixXd& nodes,
                                const Eigen::VectorXd& values)
{
    DerivativeQuadrature model(embedding, measure, basis);
    std::vector<DerivativeObservation> data;
    for (Eigen::Index i = 0; i < nodes.rows(); ++i) {
        DerivativeObservation datum;
        datum.point = nodes.row(i).transpose();
        datum.value = values[i];
        data.push_back(datum);
    }
    model.setObservations(data);
    return model;
}

double integrand(const Eigen::VectorXd& x)
{
    return std::exp(-x.squaredNorm()) + 0.3 * x.cwiseAbs().sum();
}

}  // namespace

TEST(FullySymmetricQuadrature, OrbitSizeMatchesEnumeration)
{
    for (const NodeSymmetry symmetry:
         {NodeSymmetry::FullySymmetric, NodeSymmetry::SignSymmetric}) {
        for (const Eigen::VectorXd& generator:
             {vec({0.3, 0.3, 0.0}), vec({0.5, 0.2, 0.1}), vec({0.4, 0.4, 0.4}),
              vec({0.0, 0.0, 0.0}), vec({0.7, 0.0, 0.0}),
              vec({0.2, 0.2, 0.5})}) {
            const Eigen::MatrixXd points =
                FullySymmetricQuadrature::orbit(generator, symmetry);
            EXPECT_EQ(points.rows(),
                      FullySymmetricQuadrature::orbitSize(generator, symmetry));
            std::set<std::vector<double>> distinct;
            for (Eigen::Index i = 0; i < points.rows(); ++i) {
                distinct.insert({points(i, 0), points(i, 1), points(i, 2)});
            }
            EXPECT_EQ(static_cast<Eigen::Index>(distinct.size()),
                      points.rows());
            std::vector<double> reference(generator.data(),
                                          generator.data() + 3);
            for (double& v: reference) {
                v = std::abs(v);
            }
            std::sort(reference.begin(), reference.end());
            for (Eigen::Index i = 0; i < points.rows(); ++i) {
                std::vector<double> magnitudes(3);
                for (int c = 0; c < 3; ++c) {
                    magnitudes[static_cast<std::size_t>(c)] =
                        std::abs(points(i, c));
                }
                if (symmetry == NodeSymmetry::FullySymmetric) {
                    std::sort(magnitudes.begin(), magnitudes.end());
                    EXPECT_EQ(magnitudes, reference);
                }
            }
        }
    }
    // Closed forms: (a, b, c) all different has 3! 2^3 = 48 points.
    EXPECT_EQ(FullySymmetricQuadrature::orbitSize(vec({0.5, 0.2, 0.1}),
                                                  NodeSymmetry::FullySymmetric),
              48);
    EXPECT_EQ(FullySymmetricQuadrature::orbitSize(vec({0.5, 0.2, 0.1}),
                                                  NodeSymmetry::SignSymmetric),
              8);
}

TEST(FullySymmetricQuadrature, GeneratorSetCountsNonIncreasingTuples)
{
    const auto set =
        FullySymmetricQuadrature::generatorSet(2, vec({0.0, 0.4, 0.8}), 2);
    // (0,0) (1,0) (1,1) (2,0).
    EXPECT_EQ(set.size(), 4u);
    const auto three =
        FullySymmetricQuadrature::generatorSet(3, vec({0.0, 0.4, 0.8, 1.2}), 3);
    // Partitions of n <= 3 into at most three parts: 1 + 1 + 2 + 3 = 7.
    EXPECT_EQ(three.size(), 7u);
}

TEST(FullySymmetricQuadrature, BlockSolveMatchesTheDenseWeights)
{
    struct Case {
        EmbeddingKernel kernel;
        NodeSymmetry symmetry;
        std::vector<double> lengthscales;
        bool gaussian;
        bool constant_basis;
    };
    const std::vector<Case> cases{
        {EmbeddingKernel::Matern52Product,
         NodeSymmetry::FullySymmetric,
         {0.9, 0.9},
         false,
         false},
        {EmbeddingKernel::Matern52Product,
         NodeSymmetry::FullySymmetric,
         {0.9, 0.9},
         false,
         true},
        {EmbeddingKernel::SquaredExponential,
         NodeSymmetry::FullySymmetric,
         {1.1, 1.1},
         true,
         false},
        {EmbeddingKernel::Matern32Product,
         NodeSymmetry::SignSymmetric,
         {0.8, 1.3},
         false,
         true},
        {EmbeddingKernel::Matern52Product,
         NodeSymmetry::SignSymmetric,
         {0.8, 1.3},
         true,
         false},
    };
    for (const Case& c: cases) {
        const KernelEmbedding embedding(spec(c.kernel, 1.7, c.lengthscales));
        const EmbeddingMeasure measure =
            c.gaussian
                ? EmbeddingMeasure::gaussian(
                      Eigen::VectorXd::Zero(2),
                      Eigen::Vector2d(0.49,
                                      c.symmetry == NodeSymmetry::FullySymmetric
                                          ? 0.49
                                          : 0.81)
                          .asDiagonal())
                : EmbeddingMeasure::lebesgueBox(
                      Eigen::Vector2d(-1.0,
                                      c.symmetry == NodeSymmetry::FullySymmetric
                                          ? -1.0
                                          : -1.4),
                      Eigen::Vector2d(1.0,
                                      c.symmetry == NodeSymmetry::FullySymmetric
                                          ? 1.0
                                          : 1.4));
        FullySymmetricConfig config;
        config.constant_basis = c.constant_basis;
        const FullySymmetricQuadrature symmetric(
            embedding, measure, c.symmetry,
            {vec({0.0, 0.0}), vec({0.5, 0.0}), vec({0.4, 0.4}),
             vec({0.8, 0.3})},
            config);
        const Eigen::MatrixXd nodes = symmetric.nodes();
        Eigen::VectorXd values(nodes.rows());
        for (Eigen::Index i = 0; i < nodes.rows(); ++i) {
            values[i] = integrand(nodes.row(i).transpose());
        }
        const auto block = symmetric.integrate(values);
        const auto dense =
            denseModel(embedding, measure,
                       c.constant_basis ? DerivativeBasis::Constant
                                        : DerivativeBasis::None,
                       nodes, values);
        ASSERT_EQ(symmetric.nugget(), 0.0);
        ASSERT_EQ(dense.process().nugget(), 0.0);
        const auto reference = dense.integral();
        const double kappa = std::max(symmetric.conditionNumber(),
                                      dense.process().conditionNumber());
        const double scale = std::abs(reference.mean) + 1.0;
        EXPECT_NEAR(block.mean, reference.mean, 64.0 * kappa * kEps * scale);
        EXPECT_NEAR(block.variance, reference.variance,
                    64.0 * kappa * kEps * reference.prior_variance);
        const Eigen::VectorXd weights = symmetric.nodeWeights();
        EXPECT_LT(
            (weights - reference.weights).cwiseAbs().maxCoeff(),
            64.0 * kappa * kEps * reference.weights.cwiseAbs().maxCoeff());
    }
}

TEST(FullySymmetricQuadrature, SingleNodeAgreesWithTheGenericPathBitForBit)
{
    const KernelEmbedding embedding(
        spec(EmbeddingKernel::SquaredExponential, 1.3, {0.7, 0.7}));
    const auto measure = EmbeddingMeasure::lebesgueBox(
        Eigen::Vector2d(-1.0, -1.0), Eigen::Vector2d(1.0, 1.0));
    const FullySymmetricQuadrature symmetric(
        embedding, measure, NodeSymmetry::FullySymmetric, {vec({0.0, 0.0})});
    ASSERT_EQ(symmetric.nodeCount(), 1);
    const double value = 0.8125;
    const auto block = symmetric.integrate(vec({value}));
    const auto dense = denseModel(embedding, measure, DerivativeBasis::None,
                                  Eigen::MatrixXd::Zero(1, 2), vec({value}))
                           .integral();
    EXPECT_EQ(std::memcmp(&block.mean, &dense.mean, sizeof(double)), 0);
    EXPECT_EQ(std::memcmp(&block.variance, &dense.variance, sizeof(double)), 0);
}

TEST(FullySymmetricQuadrature, RecoversAnalyticIntegralAndImprovesWithLevel)
{
    const int dimension = 3;
    const KernelEmbedding embedding(
        spec(EmbeddingKernel::Matern52Product, 1.0, {1.0, 1.0, 1.0}));
    const auto measure =
        EmbeddingMeasure::uniformBox(Eigen::VectorXd::Constant(dimension, -1.0),
                                     Eigen::VectorXd::Constant(dimension, 1.0));
    // E[exp(-|x|^2)] over the cube = (sqrt(pi) erf(1) / 2)^3.
    const double one_dimensional = std::sqrt(M_PI) * std::erf(1.0) / 2.0;
    const double exact = std::pow(one_dimensional, 3);
    std::vector<double> errors;
    for (const int level: {1, 2, 3}) {
        FullySymmetricConfig config;
        config.constant_basis = true;
        const FullySymmetricQuadrature rule(
            embedding, measure, NodeSymmetry::FullySymmetric,
            FullySymmetricQuadrature::generatorSet(dimension,
                                                   vec({0.0, 0.5, 1.0}), level),
            config);
        const Eigen::MatrixXd nodes = rule.nodes();
        Eigen::VectorXd values(nodes.rows());
        for (Eigen::Index i = 0; i < nodes.rows(); ++i) {
            values[i] = std::exp(-nodes.row(i).squaredNorm());
        }
        const auto result = rule.integrate(values);
        errors.push_back(std::abs(result.mean - exact));
        EXPECT_LE(std::abs(result.mean - exact),
                  4.0 * std::sqrt(result.variance) + 1e-12)
            << "level " << level;
    }
    EXPECT_LT(errors[1], errors[0]);
    EXPECT_LT(errors[2], errors[1]);
    EXPECT_LT(errors[2], 1e-3);
}

TEST(FullySymmetricQuadrature, RejectsIncompatibleSetups)
{
    const auto cube = EmbeddingMeasure::lebesgueBox(Eigen::Vector2d(-1.0, -1.0),
                                                    Eigen::Vector2d(1.0, 1.0));
    EXPECT_THROW(FullySymmetricQuadrature(
                     KernelEmbedding(spec(EmbeddingKernel::SquaredExponential,
                                          1.0, {0.5, 0.7})),
                     cube, NodeSymmetry::FullySymmetric, {vec({0.1, 0.2})}),
                 std::invalid_argument);
    EXPECT_THROW(FullySymmetricQuadrature(
                     KernelEmbedding(spec(EmbeddingKernel::SquaredExponential,
                                          1.0, {0.5, 0.5})),
                     EmbeddingMeasure::lebesgueBox(Eigen::Vector2d(0.0, -1.0),
                                                   Eigen::Vector2d(1.0, 1.0)),
                     NodeSymmetry::FullySymmetric, {vec({0.1, 0.2})}),
                 std::invalid_argument);
    EXPECT_THROW(FullySymmetricQuadrature(
                     KernelEmbedding(spec(EmbeddingKernel::SquaredExponential,
                                          1.0, {0.5, 0.5})),
                     cube, NodeSymmetry::FullySymmetric,
                     {vec({0.1, 0.2}), vec({-0.2, 0.1})}),
                 std::invalid_argument);
    FullySymmetricConfig tight;
    tight.max_nodes = 3;
    EXPECT_THROW(
        FullySymmetricQuadrature(
            KernelEmbedding(
                spec(EmbeddingKernel::SquaredExponential, 1.0, {0.5, 0.5})),
            cube, NodeSymmetry::FullySymmetric, {vec({0.1, 0.2})}, tight),
        std::length_error);
}

TEST(FullySymmetricQuadrature, PriorDrawCoverage)
{
    const KernelEmbedding embedding(
        spec(EmbeddingKernel::SquaredExponential, 1.2, {0.8, 0.8}));
    const auto measure = EmbeddingMeasure::gaussian(
        Eigen::VectorXd::Zero(2), Eigen::Matrix2d::Identity() * 0.36);
    const FullySymmetricQuadrature rule(
        embedding, measure, NodeSymmetry::FullySymmetric,
        {vec({0.0, 0.0}), vec({0.6, 0.0}), vec({0.5, 0.5})});
    const Eigen::MatrixXd nodes = rule.nodes();
    const Eigen::Index n = nodes.rows();
    Eigen::MatrixXd joint(n + 1, n + 1);
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < n; ++j) {
            joint(i, j) = embedding.kernel(nodes.row(i).transpose(),
                                           nodes.row(j).transpose());
        }
        const double z =
            embedding.kernelMean(measure, nodes.row(i).transpose(), false)
                .value;
        joint(i, n) = z;
        joint(n, i) = z;
    }
    joint(n, n) = embedding.doubleIntegral(measure);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(joint);
    const Eigen::VectorXd root = eigen.eigenvalues().cwiseMax(0.0).cwiseSqrt();

    std::mt19937_64 generator(11192026);
    std::normal_distribution<double> normal;
    const int replicates = 500;
    int covered = 0;
    double sum_z2 = 0.0;
    for (int r = 0; r < replicates; ++r) {
        Eigen::VectorXd draw(n + 1);
        for (Eigen::Index i = 0; i <= n; ++i) {
            draw[i] = root[i] * normal(generator);
        }
        const Eigen::VectorXd sample = eigen.eigenvectors() * draw;
        const auto result = rule.integrate(sample.head(n));
        const double z = (sample[n] - result.mean) / std::sqrt(result.variance);
        covered += std::abs(z) <= 1.959963984540054 ? 1 : 0;
        sum_z2 += z * z;
    }
    const double p = 0.95;
    EXPECT_NEAR(static_cast<double>(covered) / replicates, p,
                3.0 * std::sqrt(p * (1.0 - p) / replicates));
    EXPECT_NEAR(sum_z2 / replicates, 1.0, 3.0 * std::sqrt(2.0 / replicates));
}
