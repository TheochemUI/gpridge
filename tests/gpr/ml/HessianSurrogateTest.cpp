// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#include "gpr/ml/HessianSurrogate.h"

namespace {

using gpr::HessianSurrogate;
using gpr::HessianSurrogateNoise;

/// Energy, gradient and Hessian of a sum of Morse pairs.
struct Sample {
    std::vector<double> x;
    double energy = 0.0;
    std::vector<double> gradient;
    std::vector<double> hessian;
};

Sample morse(const std::vector<double>& x)
{
    const std::size_t n = x.size();
    Sample out{x, 0.0, std::vector<double>(n, 0.0),
               std::vector<double>(n * n, 0.0)};
    for (std::size_t a = 0; a < n; a += 3) {
        for (std::size_t b = a + 3; b < n; b += 3) {
            const double d[3] = {x[a] - x[b], x[a + 1] - x[b + 1],
                                 x[a + 2] - x[b + 2]};
            const double r = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            const double u = std::exp(-(r - 1.4));
            const double slope = 0.2 * (u - u * u);
            const double curvature = 0.2 * (2.0 * u * u - u);
            out.energy += 0.1 * (u * u - 2.0 * u);
            for (std::size_t i = 0; i < 3; ++i) {
                out.gradient[a + i] += slope * d[i] / r;
                out.gradient[b + i] -= slope * d[i] / r;
                for (std::size_t j = 0; j < 3; ++j) {
                    const double value =
                        (curvature - slope / r) * d[i] * d[j] / (r * r) +
                        (i == j ? slope / r : 0.0);
                    out.hessian[(a + i) * n + a + j] += value;
                    out.hessian[(b + i) * n + b + j] += value;
                    out.hessian[(a + i) * n + b + j] -= value;
                    out.hessian[(b + i) * n + a + j] -= value;
                }
            }
        }
    }
    return out;
}

Eigen::VectorXd vec(const std::vector<double>& v)
{
    return Eigen::Map<const Eigen::VectorXd>(
        v.data(), static_cast<Eigen::Index>(v.size()));
}

Eigen::MatrixXd square(const Sample& s)
{
    const auto n = static_cast<Eigen::Index>(s.x.size());
    return Eigen::Map<const Eigen::MatrixXd>(s.hessian.data(), n, n);
}

void add(HessianSurrogate& model, const Sample& s, bool with_hessian,
         const HessianSurrogateNoise& noise = {})
{
    const Eigen::MatrixXd h = square(s);
    model.observe(vec(s.x), s.energy, vec(s.gradient),
                  with_hessian ? &h : nullptr, noise);
}

const std::vector<int> kTypes = {1, 6, 1, 1};

/// A bent four-atom geometry that moves with t.
std::vector<double> path(double t)
{
    return {0.0,  0.0, 0.0,           1.4 + 0.3 * t,  0.1,  0.2 * t,
            -0.4, 1.3, 0.2 - 0.2 * t, -0.5 + 0.1 * t, -0.6, 1.2};
}

double largestHessianError(const HessianSurrogate& model, double t)
{
    const Sample truth = morse(path(t));
    return (model.predict(vec(truth.x), true, true, false).hessian -
            square(truth))
        .cwiseAbs()
        .maxCoeff();
}

}  // namespace

TEST(HessianSurrogateTest, ReproducesItsObservations)
{
    HessianSurrogate model(kTypes);
    for (double t: {-1.0, 0.0, 1.0})
        add(model, morse(path(t)), true);
    add(model, morse(path(0.5)), false);
    EXPECT_EQ(model.observationCount(), 4);
    ASSERT_TRUE(model.fit(true));
    EXPECT_EQ(model.lengthScales().size(), 2);
    EXPECT_GT(model.lengthScales().minCoeff(), 0.0);
    EXPECT_GT(model.signalVariance(), 0.0);
    for (double t: {-1.0, 0.0, 1.0, 0.5}) {
        const Sample truth = morse(path(t));
        const auto found = model.predict(vec(truth.x), true, true, true);
        EXPECT_NEAR(found.energy, truth.energy, 1e-7);
        EXPECT_LT((found.gradient - vec(truth.gradient)).cwiseAbs().maxCoeff(),
                  1e-6);
        EXPECT_LT(found.energy_deviation,
                  1e-6 * std::sqrt(model.signalVariance()));
        if (t != 0.5) {
            EXPECT_LT((found.hessian - square(truth)).cwiseAbs().maxCoeff(),
                      1e-5);
        }
    }
}

TEST(HessianSurrogateTest, HessiansImproveTheCurvatureBetweenThem)
{
    HessianSurrogate with(kTypes);
    HessianSurrogate without(kTypes);
    for (double t: {-1.0, 0.0, 1.0}) {
        add(with, morse(path(t)), true);
        add(without, morse(path(t)), false);
    }
    ASSERT_TRUE(with.fit(true));
    ASSERT_TRUE(without.fit(true));
    EXPECT_LT(largestHessianError(with, 0.5),
              0.1 * largestHessianError(without, 0.5));
}

TEST(HessianSurrogateTest, DerivativesMatchDifferences)
{
    HessianSurrogate model(kTypes);
    add(model, morse(path(-1.0)), true);
    add(model, morse(path(1.0)), true);
    ASSERT_TRUE(model.fit(true));
    const Eigen::VectorXd x = vec(path(0.3));
    const auto centre = model.predict(x, true, true, false);
    constexpr double kStep = 1e-4;
    for (Eigen::Index i = 0; i < x.size(); ++i) {
        const Eigen::VectorXd e = kStep * Eigen::VectorXd::Unit(x.size(), i);
        const auto up = model.predict(x + e, true, false, false);
        const auto down = model.predict(x - e, true, false, false);
        EXPECT_NEAR(centre.gradient[i], (up.energy - down.energy) / (2 * kStep),
                    1e-7);
        EXPECT_LT((centre.hessian.col(i) -
                   (up.gradient - down.gradient) / (2 * kStep))
                      .cwiseAbs()
                      .maxCoeff(),
                  1e-6);
    }
}

TEST(HessianSurrogateTest, RotationAndTranslationAreExact)
{
    HessianSurrogate model(kTypes);
    add(model, morse(path(-1.0)), true);
    add(model, morse(path(1.0)), true);
    ASSERT_TRUE(model.fit(true));
    const Eigen::Matrix3d q =
        Eigen::AngleAxisd(0.7, Eigen::Vector3d(1.0, 2.0, 3.0).normalized())
            .toRotationMatrix();
    const Eigen::VectorXd x = vec(path(0.2));
    Eigen::VectorXd moved(12);
    Eigen::MatrixXd block = Eigen::MatrixXd::Zero(12, 12);
    for (int a = 0; a < 12; a += 3) {
        moved.segment<3>(a) =
            q * x.segment<3>(a) + Eigen::Vector3d(1.0, -2.0, 0.5);
        block.block<3, 3>(a, a) = q;
    }
    const auto here = model.predict(x, true, true, false);
    const auto there = model.predict(moved, true, true, false);
    EXPECT_NEAR(here.energy, there.energy, 1e-9);
    EXPECT_LT((there.gradient - block * here.gradient).norm(), 1e-8);
    EXPECT_LT((there.hessian - block * here.hessian * block.transpose()).norm(),
              1e-7);
}

TEST(HessianSurrogateTest, LikelihoodGradientMatchesDifferences)
{
    for (const bool noisy: {false, true}) {
        HessianSurrogate model(kTypes);
        const HessianSurrogateNoise noise =
            noisy ? HessianSurrogateNoise{1e-4, 1e-3, 1e-2}
                  : HessianSurrogateNoise{};
        add(model, morse(path(-1.0)), true, noise);
        add(model, morse(path(0.0)), false, noise);
        add(model, morse(path(1.0)), true, noise);
        Eigen::VectorXd at(noisy ? 3 : 2);
        // Short enough that the exact covariance is not singular to rounding.
        if (noisy) {
            at << std::log(0.1), std::log(0.14), std::log(0.3);
        } else {
            at << std::log(0.1), std::log(0.14);
        }
        Eigen::VectorXd slope;
        ASSERT_TRUE(std::isfinite(model.negativeLogLikelihood(at, &slope)));
        ASSERT_EQ(slope.size(), at.size());
        constexpr double kStep = 1e-4;
        for (Eigen::Index i = 0; i < at.size(); ++i) {
            const Eigen::VectorXd e =
                kStep * Eigen::VectorXd::Unit(at.size(), i);
            const double expected =
                (model.negativeLogLikelihood(at + e, nullptr) -
                 model.negativeLogLikelihood(at - e, nullptr)) /
                (2 * kStep);
            EXPECT_NEAR(slope[i], expected, 1e-4 * (1.0 + std::abs(expected)));
        }
    }
}

// Length scales this long make the exact covariance singular to rounding.
TEST(HessianSurrogateTest, LikelihoodStaysSmoothAtLongLengthScales)
{
    HessianSurrogate model(kTypes);
    for (int i = 0; i < 9; ++i)
        add(model, morse(path(-1.0 + 0.25 * i)), true);
    const Eigen::Vector2d at(std::log(0.4), std::log(0.5));
    Eigen::VectorXd slope;
    ASSERT_TRUE(std::isfinite(model.negativeLogLikelihood(at, &slope)));
    constexpr double kStep = 1e-2;
    for (Eigen::Index i = 0; i < 2; ++i) {
        const Eigen::VectorXd e = kStep * Eigen::VectorXd::Unit(2, i);
        const double expected = (model.negativeLogLikelihood(at + e, nullptr) -
                                 model.negativeLogLikelihood(at - e, nullptr)) /
                                (2 * kStep);
        EXPECT_NEAR(slope[i], expected, 0.1 * std::abs(expected));
    }
}

TEST(HessianSurrogateTest, ManyExactGeometriesReachTheBestLengthScales)
{
    HessianSurrogate model(kTypes);
    for (int i = 0; i < 9; ++i)
        add(model, morse(path(-1.0 + 0.25 * i)), true);
    ASSERT_TRUE(model.fit(true));
    double best = std::numeric_limits<double>::infinity();
    for (double a = 0.05; a < 1.0; a *= 1.25) {
        for (double b = 0.05; b < 1.0; b *= 1.25) {
            best = std::min(
                best, model.negativeLogLikelihood(
                          Eigen::Vector2d(std::log(a), std::log(b)), nullptr));
        }
    }
    EXPECT_LT(-model.logMarginalLikelihood(), best + 5.0);
}

TEST(HessianSurrogateTest, SpecialShapesNeedNoReferenceGeometry)
{
    const std::vector<std::vector<double>> shapes = {
        {0.0, 0.0, 0.0, 0.0, 0.0, 1.5},
        {0.0, 0.0, -1.6, 0.0, 0.0, 0.0, 0.0, 0.0, 1.7},
        {0.0, 0.0, 0.0, 1.4, 0.1, 0.0, -0.4, 1.3, 0.0, -0.9, -1.1, 0.0}};
    for (const std::vector<double>& shape: shapes) {
        HessianSurrogate model(std::vector<int>(shape.size() / 3, 1));
        const Sample truth = morse(shape);
        add(model, truth, true);
        ASSERT_TRUE(model.fit(false));
        const auto found = model.predict(vec(shape), true, true, false);
        EXPECT_LT((found.gradient - vec(truth.gradient)).norm(), 1e-7);
        EXPECT_LT((found.hessian - square(truth)).norm(), 1e-6);
    }
}

TEST(HessianSurrogateTest, NoiseLoosensTheFit)
{
    HessianSurrogate model(kTypes);
    const HessianSurrogateNoise noise{1e-3, 1e-3, 1e-2};
    for (double t: {-1.0, 0.0, 1.0})
        add(model, morse(path(t)), true, noise);
    ASSERT_TRUE(model.fit(true));
    const auto found = model.predict(vec(path(0.0)), false, false, true);
    EXPECT_NEAR(found.energy, morse(path(0.0)).energy, 3e-3);
    EXPECT_GT(found.energy_deviation, 1e-5);
    EXPECT_LT(found.energy_deviation, 1e-3);
}

TEST(HessianSurrogateTest, NoisyHessiansTurnWithTheMolecule)
{
    const HessianSurrogateNoise noise{1e-4, 1e-3, 3e-2};
    const Eigen::Matrix3d q =
        Eigen::AngleAxisd(0.7, Eigen::Vector3d(1.0, 2.0, 3.0).normalized())
            .toRotationMatrix();
    const auto turned = [&q](std::vector<double> x) {
        for (std::size_t a = 0; a < x.size(); a += 3) {
            Eigen::Map<Eigen::Vector3d> atom(x.data() + a);
            atom = (q * atom).eval();
        }
        return x;
    };
    HessianSurrogate here(kTypes);
    HessianSurrogate there(kTypes);
    for (double t: {-1.0, 0.0, 1.0}) {
        add(here, morse(path(t)), true, noise);
        add(there, morse(turned(path(t))), true, noise);
    }
    const Eigen::Vector3d parameters(-0.5, -0.8, -3.0);
    EXPECT_NEAR(here.negativeLogLikelihood(parameters, nullptr),
                there.negativeLogLikelihood(parameters, nullptr), 1e-6);
}

TEST(HessianSurrogateTest, PredictsFromTheLastFitUntilTheNext)
{
    HessianSurrogate model(kTypes);
    add(model, morse(path(-1.0)), true);
    ASSERT_TRUE(model.fit(true));
    const Eigen::VectorXd x = vec(path(0.0));
    const double before = model.predict(x, false, false, true).energy;
    add(model, morse(path(0.0)), true);
    EXPECT_EQ(model.predict(x, false, false, true).energy, before);
    ASSERT_TRUE(model.fit(true));
    EXPECT_NEAR(model.predict(x, false, false, false).energy,
                morse(path(0.0)).energy, 1e-7);
}

TEST(HessianSurrogateTest, RejectsBadInputUnchanged)
{
    EXPECT_THROW(HessianSurrogate(std::vector<int>{1}), std::invalid_argument);
    HessianSurrogate model(kTypes);
    EXPECT_THROW((void)model.fit(true), std::logic_error);
    const Sample good = morse(path(0.0));
    EXPECT_THROW((void)model.predict(vec(good.x), true, true, true),
                 std::logic_error);
    const Eigen::VectorXd g = vec(good.gradient);
    EXPECT_THROW(model.observe(vec(good.x).head(9), 0.0, g),
                 std::invalid_argument);
    EXPECT_THROW(
        model.observe(vec(good.x), std::numeric_limits<double>::quiet_NaN(), g),
        std::invalid_argument);
    EXPECT_THROW(model.observe(vec(good.x), 0.0, g, nullptr, {-1.0, 0.0, 0.0}),
                 std::invalid_argument);
    Eigen::VectorXd coincident = vec(good.x);
    coincident.segment<3>(3) = coincident.head<3>();
    EXPECT_THROW(model.observe(coincident, 0.0, g), std::invalid_argument);
    EXPECT_EQ(model.observationCount(), 0);
}
