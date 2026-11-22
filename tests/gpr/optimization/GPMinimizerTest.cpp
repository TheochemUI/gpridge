// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <utility>
#include <vector>

#include "../../../gpr/optimization/GPMinimizer.h"
#include "../../../gpr/optimization/SecantCurvature.h"
#include "../../../gpr/optimization/SecantHessian.h"
#include "../../../gpr/potentials/AnalyticalPotentials.h"

namespace {

gpr::AtomsConfiguration pairConfiguration();

// Simple 1D harmonic oracle: E = 0.5*(x-2)^2
auto harmonic_oracle =
    [](const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
    double E = 0.0;
    Eigen::VectorXd G(x.size());
    for (int i = 0; i < x.size(); ++i) {
        E += 0.5 * (x(i) - 2.0) * (x(i) - 2.0);
        G(i) = x(i) - 2.0;
    }
    return {E, G};
};

TEST(GPMinimizerTest, ConstructConfig)
{
    gpr::optim::MinimizationConfig config;
    EXPECT_EQ(config.max_iter, 500);
    EXPECT_NEAR(config.trust_radius, 0.1, 1e-15);
    EXPECT_NEAR(config.conv_tol, 5e-3, 1e-15);
    EXPECT_FALSE(config.secant.enabled());
}

TEST(SecantHessianTest, RecoversOneDimensionalQuadraticExactly)
{
    for (const auto method: {gpr::optim::SecantHessianMethod::BFGS,
                             gpr::optim::SecantHessianMethod::SR1,
                             gpr::optim::SecantHessianMethod::Bofill}) {
        gpr::optim::SecantHessian estimate(method);
        Eigen::VectorXd x0(1), x1(1), g0(1), g1(1);
        x0 << -0.7;
        x1 << 1.3;
        g0 << 3.25 * x0(0) - 0.4;
        g1 << 3.25 * x1(0) - 0.4;
        EXPECT_FALSE(estimate.observe(x0, g0));
        ASSERT_TRUE(estimate.observe(x1, g1));
        EXPECT_DOUBLE_EQ(estimate.hessian()(0, 0), 3.25);
    }
}

TEST(SecantHessianTest, RecoversExactHessianAfterDIndependentQuadraticSteps)
{
    Eigen::Matrix3d exact = Eigen::Vector3d(2.0, 3.0, 5.0).asDiagonal();
    for (const auto method: {gpr::optim::SecantHessianMethod::BFGS,
                             gpr::optim::SecantHessianMethod::SR1,
                             gpr::optim::SecantHessianMethod::Bofill}) {
        gpr::optim::SecantHessian estimate(method);
        Eigen::Vector3d position = Eigen::Vector3d::Zero();
        EXPECT_FALSE(estimate.observe(position, exact * position));
        for (Eigen::Index direction = 0; direction < 3; ++direction) {
            position(direction) += 1.0;
            ASSERT_TRUE(estimate.observe(position, exact * position));
        }
        EXPECT_TRUE(estimate.hessian().isApprox(exact, 1.0e-14));
    }
}

TEST(SecantHessianTest, MatchesQuadraticOnSpannedSubspaceBeforeFullRank)
{
    Eigen::Matrix3d exact;
    exact << 4.0, 0.5, -0.2, 0.5, 3.0, 0.3, -0.2, 0.3, 2.5;
    const Eigen::Vector3d steps[] = {Eigen::Vector3d(0.4, -0.2, 0.1),
                                     Eigen::Vector3d(-0.15, 0.35, 0.25)};
    for (const auto method: {gpr::optim::SecantHessianMethod::BFGS,
                             gpr::optim::SecantHessianMethod::SR1,
                             gpr::optim::SecantHessianMethod::Bofill}) {
        gpr::optim::SecantHessian estimate(method);
        Eigen::Vector3d position(0.2, -0.1, 0.05);
        EXPECT_FALSE(estimate.observe(position, exact * position));
        std::vector<Eigen::Vector3d> accepted;
        for (const Eigen::Vector3d& step: steps) {
            position += step;
            ASSERT_TRUE(estimate.observe(position, exact * position));
            accepted.push_back(step);
        }
        // SR1 carries every accepted secant condition forward. BFGS, from
        // its isotropic first scale, and the symmetric Broyden mix keep
        // the latest one. Two steps in three dimensions are not a full basis.
        const auto begin = method == gpr::optim::SecantHessianMethod::SR1
                               ? accepted.begin()
                               : accepted.end() - 1;
        for (auto step = begin; step != accepted.end(); ++step) {
            const Eigen::Vector3d residual =
                (estimate.hessian() - exact) * (*step);
            EXPECT_LT(residual.norm(), 1.0e-10);
        }
    }
}

TEST(SecantHessianTest, ResidualQuadraticMatchesOnTheSpannedSteps)
{
    Eigen::Matrix3d prior_hessian;
    prior_hessian << 2.0, 0.3, 0.0, 0.3, 1.5, -0.2, 0.0, -0.2, 4.0;
    Eigen::Matrix3d residual_hessian;
    residual_hessian << 1.2, -0.4, 0.1, -0.4, 0.8, 0.25, 0.1, 0.25, 1.7;
    const Eigen::Vector3d linear(0.4, -0.2, 0.7);
    const double constant = 1.3;
    const auto prior = [&](const Eigen::VectorXd& position, double& energy,
                           Eigen::VectorXd& gradient) {
        energy = 0.5 * position.dot(prior_hessian * position) +
                 linear.dot(position) + constant;
        gradient = prior_hessian * position + linear;
    };
    const Eigen::Matrix3d total = prior_hessian + residual_hessian;
    std::vector<gpr::optim::SecantForceSample> samples;
    for (const Eigen::Vector3d& point:
         {Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(0.2, 0.1, 0.0),
          Eigen::Vector3d(0.05, -0.15, 0.2)}) {
        gpr::optim::SecantForceSample sample;
        sample.position = point;
        sample.energy =
            0.5 * point.dot(total * point) + linear.dot(point) + constant;
        sample.gradient = total * point + linear;
        samples.push_back(std::move(sample));
    }
    const gpr::optim::SecantHessian residual =
        gpr::optim::secantFittedToResidual(gpr::optim::SecantHessianMethod::SR1,
                                           samples, prior);
    ASSERT_TRUE(residual.available());
    ASSERT_TRUE(residual.hasReferenceEnergy());
    double prior_at_origin = 0.0;
    Eigen::VectorXd prior_gradient_at_origin;
    prior(samples.front().position, prior_at_origin, prior_gradient_at_origin);
    EXPECT_NEAR(prior_at_origin, constant, 1.0e-15);
    EXPECT_GT(prior_gradient_at_origin.norm(), 0.1);
    for (std::size_t step = 1; step < samples.size(); ++step) {
        const Eigen::VectorXd direction =
            samples[step].position - samples[step - 1].position;
        const Eigen::VectorXd miss =
            (residual.hessian() - residual_hessian) * direction;
        EXPECT_LT(miss.norm(), 1.0e-10);
    }
    const Eigen::VectorXd query =
        samples.back().position +
        0.3 * (samples[1].position - samples.front().position);
    const double true_energy =
        0.5 * query.dot(total * query) + linear.dot(query) + constant;
    const Eigen::VectorXd true_gradient = total * query + linear;
    double prior_energy = 0.0;
    Eigen::VectorXd prior_gradient;
    prior(query, prior_energy, prior_gradient);
    const double composite_energy =
        prior_energy + residual.meanEnergy(query, residual.referenceEnergy());
    const Eigen::VectorXd composite_gradient =
        prior_gradient + residual.meanGradient(query);
    EXPECT_NEAR(composite_energy, true_energy, 1.0e-10);
    EXPECT_LT((composite_gradient - true_gradient).norm(), 1.0e-10);
    const Eigen::VectorXd direction =
        samples.back().position - samples[1].position;
    const Eigen::VectorXd action =
        prior_hessian * direction + residual.hessian() * direction;
    EXPECT_LT((action - total * direction).norm(), 1.0e-10);
}

TEST(SecantCurvatureTest, CountsAnExactPairAsAccepted)
{
    gpr::optim::SecantHessian secant(gpr::optim::SecantHessianMethod::Bofill);
    gpr::optim::SecantCurvatureCounts counts;
    const Eigen::Matrix2d exact = Eigen::Vector2d(2.0, 5.0).asDiagonal();
    Eigen::Vector2d position = Eigen::Vector2d::Zero();
    gpr::optim::recordSecantObservation(secant, position, exact * position, 0.0,
                                        counts);
    position(0) = 0.4;
    gpr::optim::recordSecantObservation(secant, position, exact * position,
                                        0.5 * position.dot(exact * position),
                                        counts);
    position(0) = 0.7;
    gpr::optim::recordSecantObservation(secant, position, exact * position,
                                        0.5 * position.dot(exact * position),
                                        counts);
    EXPECT_EQ(counts.pairs_accepted, 2);
    EXPECT_EQ(counts.pairs_rejected, 0);
}

// A Bofill pair on a stiff, positive definite Hessian that leaves a negative
// eigenvalue pointing out of the single measured step.
gpr::optim::SecantHessian stiffOutOfSpanSecant(double stiffness)
{
    Eigen::Matrix2d exact;
    exact << stiffness, 0.5 * stiffness, 0.5 * stiffness, stiffness;
    gpr::optim::SecantHessian secant(gpr::optim::SecantHessianMethod::Bofill);
    const Eigen::Vector2d start = Eigen::Vector2d::Zero();
    const Eigen::Vector2d stop(1.0, 0.0);
    EXPECT_FALSE(secant.observe(start, exact * start));
    EXPECT_TRUE(secant.observe(stop, exact * stop));
    return secant;
}

TEST(SecantCurvatureTest, OutOfSpanNegativeModeIsRefusedAtEveryStiffness)
{
    const Eigen::Vector2d align(0.3, -0.4);
    for (const double stiffness: {1.0, 1.0e3, 1.0e6, 1.0e9, 1.0e12}) {
        SCOPED_TRACE(stiffness);
        const gpr::optim::SecantHessian secant =
            stiffOutOfSpanSecant(stiffness);
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(
            secant.hessian());
        ASSERT_LT(spectrum.eigenvalues()(0), -1.0e-3 * stiffness)
            << "the update must leave a spurious negative eigenvalue";
        const Eigen::VectorXd seed =
            gpr::optim::secantLowestMode(secant, align);
        ASSERT_EQ(seed.size(), 2);
        EXPECT_TRUE(seed.isApprox(align.normalized(), 1.0e-14)) << seed;
    }
}

TEST(SecantCurvatureTest, SpanFollowsTheStepDirectionNotItsLength)
{
    // The same saddle measured with steps of very different length: the
    // negative mode is in the span of the steps at every scale.
    for (const double length: {1.0e-6, 1.0, 1.0e6}) {
        SCOPED_TRACE(length);
        const Eigen::Matrix2d exact = Eigen::Vector2d(2.0, -3.0).asDiagonal();
        gpr::optim::SecantHessian secant(
            gpr::optim::SecantHessianMethod::Bofill);
        Eigen::Vector2d position = Eigen::Vector2d::Zero();
        EXPECT_FALSE(secant.observe(position, exact * position));
        position(0) = length;
        ASSERT_TRUE(secant.observe(position, exact * position));
        position(1) = 3.0 * length;
        ASSERT_TRUE(secant.observe(position, exact * position));
        const Eigen::VectorXd mode =
            gpr::optim::secantLowestMode(secant, Eigen::Vector2d(1.0, 1.0));
        ASSERT_EQ(mode.size(), 2);
        EXPECT_NEAR(mode(0), 0.0, 1.0e-12);
        EXPECT_NEAR(std::abs(mode(1)), 1.0, 1.0e-12);
    }
}

TEST(SecantCurvatureTest, LowestModeIsAUnitVectorAlignedWithTheCurrentOne)
{
    const Eigen::Matrix2d exact = Eigen::Vector2d(2.0, -3.0).asDiagonal();
    gpr::optim::SecantHessian secant(gpr::optim::SecantHessianMethod::Bofill);
    Eigen::Vector2d position = Eigen::Vector2d::Zero();
    EXPECT_FALSE(secant.observe(position, exact * position));
    position(0) = 1.0;
    ASSERT_TRUE(secant.observe(position, exact * position));
    position(1) = 1.0;
    ASSERT_TRUE(secant.observe(position, exact * position));
    const Eigen::VectorXd up =
        gpr::optim::secantLowestMode(secant, Eigen::Vector2d(0.2, 7.0));
    const Eigen::VectorXd down =
        gpr::optim::secantLowestMode(secant, Eigen::Vector2d(0.2, -7.0));
    EXPECT_NEAR(up.norm(), 1.0, 1.0e-14);
    EXPECT_NEAR(down.norm(), 1.0, 1.0e-14);
    EXPECT_NEAR(up(1), 1.0, 1.0e-12);
    EXPECT_NEAR(down(1), -1.0, 1.0e-12);
}

TEST(SecantCurvatureTest, UnresolvedModeReturnsTheNormalisedCurrentDirection)
{
    const Eigen::Matrix2d exact = Eigen::Vector2d(2.0, 5.0).asDiagonal();
    gpr::optim::SecantHessian secant(gpr::optim::SecantHessianMethod::Bofill);
    Eigen::Vector2d position = Eigen::Vector2d::Zero();
    EXPECT_FALSE(secant.observe(position, exact * position));
    position(0) = 1.0;
    ASSERT_TRUE(secant.observe(position, exact * position));
    position(1) = 1.0;
    ASSERT_TRUE(secant.observe(position, exact * position));
    const Eigen::Vector2d align(30.0, 40.0);
    const Eigen::VectorXd seed = gpr::optim::secantLowestMode(secant, align);
    EXPECT_NEAR(seed.norm(), 1.0, 1.0e-15);
    EXPECT_TRUE(seed.isApprox(Eigen::Vector2d(0.6, 0.8), 1.0e-15));
}

TEST(SecantCurvatureTest, AnUnusableCurrentDirectionIsReportedEmpty)
{
    const gpr::optim::SecantHessian none;
    EXPECT_EQ(gpr::optim::secantLowestMode(none, Eigen::VectorXd()).size(), 0);
    EXPECT_EQ(
        gpr::optim::secantLowestMode(none, Eigen::VectorXd::Zero(3)).size(), 0);
    const gpr::optim::SecantHessian secant = stiffOutOfSpanSecant(1.0);
    EXPECT_EQ(gpr::optim::secantLowestMode(secant, Eigen::VectorXd()).size(),
              0);
    EXPECT_EQ(
        gpr::optim::secantLowestMode(secant, Eigen::VectorXd::Zero(2)).size(),
        0);
    Eigen::VectorXd bad(2);
    bad << 1.0, std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(gpr::optim::secantLowestMode(secant, bad).size(), 0);
}

// The orientation-seed rule, one case per branch.
TEST(SecantCurvatureTest, SeedRuleNegativeModeOutsideTheStepsKeepsDirection)
{
    const Eigen::Vector2d align(0.3, -0.4);
    const gpr::optim::SecantHessian secant = stiffOutOfSpanSecant(1.0e6);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(
        secant.hessian());
    ASSERT_LT(spectrum.eigenvalues()(0), 0.0);
    const Eigen::VectorXd seed = gpr::optim::secantLowestMode(secant, align);
    EXPECT_TRUE(seed.isApprox(align.normalized(), 1.0e-14)) << seed;
}

TEST(SecantCurvatureTest, SeedRuleNegativeModeInsideTheStepsIsUsedAligned)
{
    const Eigen::Matrix2d exact = Eigen::Vector2d(2.0, -3.0).asDiagonal();
    gpr::optim::SecantHessian secant(gpr::optim::SecantHessianMethod::Bofill);
    Eigen::Vector2d position = Eigen::Vector2d::Zero();
    EXPECT_FALSE(secant.observe(position, exact * position));
    position(0) = 1.0;
    ASSERT_TRUE(secant.observe(position, exact * position));
    position(1) = 1.0;
    ASSERT_TRUE(secant.observe(position, exact * position));
    const Eigen::VectorXd with =
        gpr::optim::secantLowestMode(secant, Eigen::Vector2d(0.9, 0.1));
    const Eigen::VectorXd against =
        gpr::optim::secantLowestMode(secant, Eigen::Vector2d(0.9, -0.1));
    EXPECT_TRUE(with.isApprox(Eigen::Vector2d(0.0, 1.0), 1.0e-12)) << with;
    EXPECT_TRUE(against.isApprox(Eigen::Vector2d(0.0, -1.0), 1.0e-12))
        << against;
}

TEST(SecantCurvatureTest, SeedRuleNoNegativeCurvatureKeepsTheDirection)
{
    const Eigen::Matrix2d exact = Eigen::Vector2d(2.0, 5.0).asDiagonal();
    gpr::optim::SecantHessian secant(gpr::optim::SecantHessianMethod::Bofill);
    Eigen::Vector2d position = Eigen::Vector2d::Zero();
    EXPECT_FALSE(secant.observe(position, exact * position));
    position(0) = 1.0;
    ASSERT_TRUE(secant.observe(position, exact * position));
    position(1) = 1.0;
    ASSERT_TRUE(secant.observe(position, exact * position));
    const Eigen::Vector2d align(-0.6, 0.8);
    const Eigen::VectorXd seed = gpr::optim::secantLowestMode(secant, align);
    EXPECT_TRUE(seed.isApprox(align, 1.0e-15)) << seed;
}

TEST(SecantCurvatureTest, WithoutAnAcceptedPairTheCurrentDirectionIsKept)
{
    gpr::optim::SecantHessian secant;
    EXPECT_FALSE(
        secant.observe(Eigen::Vector2d::Zero(), Eigen::Vector2d::Zero()));
    ASSERT_FALSE(secant.available());
    const Eigen::VectorXd seed =
        gpr::optim::secantLowestMode(secant, Eigen::Vector2d(0.0, 2.0));
    EXPECT_TRUE(seed.isApprox(Eigen::Vector2d(0.0, 1.0), 1.0e-15));
}

TEST(SecantCurvatureTest, RejectedPairLeavesTheReferenceEnergyAlone)
{
    gpr::optim::SecantHessian secant(gpr::optim::SecantHessianMethod::BFGS);
    gpr::optim::SecantCurvatureCounts counts;
    const auto at = [](double x) { return Eigen::VectorXd::Constant(1, x); };
    gpr::optim::recordSecantObservation(secant, at(0.0), at(0.0), 0.0, counts);
    gpr::optim::recordSecantObservation(secant, at(1.0), at(1.0), 0.5, counts);
    ASSERT_EQ(counts.pairs_accepted, 1);
    // Falling gradient along a step: BFGS refuses negative curvature.
    gpr::optim::recordSecantObservation(secant, at(2.0), at(0.5), 123.0,
                                        counts);
    EXPECT_EQ(counts.pairs_rejected, 1);
    EXPECT_DOUBLE_EQ(secant.referencePosition()(0), 1.0);
    ASSERT_TRUE(secant.hasReferenceEnergy());
    EXPECT_DOUBLE_EQ(secant.referenceEnergy(), 0.5);
}

TEST(SecantCurvatureTest, AcceptedPairWithoutAnEnergyDropsTheStaleReference)
{
    gpr::optim::SecantHessian secant(gpr::optim::SecantHessianMethod::BFGS);
    gpr::optim::SecantCurvatureCounts counts;
    const auto at = [](double x) { return Eigen::VectorXd::Constant(1, x); };
    gpr::optim::recordSecantObservation(secant, at(0.0), at(0.0), 0.0, counts);
    gpr::optim::recordSecantObservation(secant, at(1.0), at(1.0), 0.5, counts);
    ASSERT_TRUE(secant.hasReferenceEnergy());
    gpr::optim::recordSecantObservation(
        secant, at(2.0), at(3.0), std::numeric_limits<double>::quiet_NaN(),
        counts);
    EXPECT_EQ(counts.pairs_accepted, 2);
    EXPECT_DOUBLE_EQ(secant.referencePosition()(0), 2.0);
    EXPECT_FALSE(secant.hasReferenceEnergy())
        << "the energy at x = 1 is not the energy at the new reference";
}

TEST(SecantCurvatureTest, FirstGeometryWithoutAnEnergyHasNoReferenceEnergy)
{
    gpr::optim::SecantHessian secant;
    gpr::optim::SecantCurvatureCounts counts;
    const auto at = [](double x) { return Eigen::VectorXd::Constant(1, x); };
    gpr::optim::recordSecantObservation(
        secant, at(0.0), at(0.0), std::numeric_limits<double>::quiet_NaN(),
        counts);
    EXPECT_FALSE(secant.hasReferenceEnergy());
    gpr::optim::recordSecantObservation(secant, at(1.0), at(2.0), 4.0, counts);
    EXPECT_DOUBLE_EQ(secant.referenceEnergy(), 4.0);
}

TEST(SecantHessianTest, MeasuredStepsStayBoundedByTheDimension)
{
    const Eigen::Matrix3d exact = Eigen::Vector3d(2.0, -3.0, 5.0).asDiagonal();
    gpr::optim::SecantHessian secant(gpr::optim::SecantHessianMethod::Bofill);
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    EXPECT_FALSE(secant.observe(position, exact * position));
    for (int k = 1; k <= 120; ++k) {
        position(k % 3) += 0.1 * (1 + k % 7);
        ASSERT_TRUE(secant.observe(position, exact * position)) << k;
    }
    EXPECT_EQ(secant.pairs(), 120u);
    EXPECT_LE(secant.measuredSteps().cols(), 3);
    EXPECT_EQ(secant.measuredSteps().cols(), 3);
    const Eigen::MatrixXd gram =
        secant.measuredSteps().transpose() * secant.measuredSteps();
    EXPECT_LT((gram - Eigen::Matrix3d::Identity()).norm(), 1.0e-12);
}

TEST(SecantHessianTest, BfgsAcceptsASmallExactQuadraticStep)
{
    // A step of 1e-5 against curvature 3.25 has y.s = 3e-10: far below an
    // absolute floor of sqrt(eps), and exact.
    gpr::optim::SecantHessian secant(gpr::optim::SecantHessianMethod::BFGS);
    const Eigen::VectorXd start = Eigen::VectorXd::Zero(1);
    const Eigen::VectorXd stop = Eigen::VectorXd::Constant(1, 1.0e-5);
    EXPECT_FALSE(secant.observe(start, 3.25 * start));
    ASSERT_TRUE(secant.observe(stop, 3.25 * stop));
    EXPECT_NEAR(secant.hessian()(0, 0), 3.25, 1.0e-12);
}

TEST(SecantHessianTest, BfgsAcceptsASmallStepAfterTheFirstPair)
{
    const Eigen::Matrix2d exact = Eigen::Vector2d(2.0, 3.0).asDiagonal();
    gpr::optim::SecantHessian secant(gpr::optim::SecantHessianMethod::BFGS);
    Eigen::Vector2d position = Eigen::Vector2d::Zero();
    EXPECT_FALSE(secant.observe(position, exact * position));
    position(0) = 1.0e-5;
    ASSERT_TRUE(secant.observe(position, exact * position));
    position(1) = 1.0e-5;
    ASSERT_TRUE(secant.observe(position, exact * position));
    EXPECT_EQ(secant.pairs(), 2u);
    EXPECT_TRUE(secant.hessian().isApprox(exact, 1.0e-10)) << secant.hessian();
}

TEST(SecantHessianTest, BfgsStillRefusesCurvatureBelowRoundoff)
{
    // y is almost orthogonal to s: the cosine is below sqrt(eps), so y.s is
    // not distinguishable from zero at any scale.
    for (const double scale: {1.0e-8, 1.0, 1.0e8}) {
        SCOPED_TRACE(scale);
        gpr::optim::SecantHessian secant(gpr::optim::SecantHessianMethod::BFGS);
        Eigen::VectorXd x0 = Eigen::VectorXd::Zero(2);
        Eigen::VectorXd x1(2);
        x1 << scale, 0.0;
        Eigen::VectorXd g1(2);
        g1 << 1.0e-12 * scale, scale;
        EXPECT_FALSE(secant.observe(x0, Eigen::VectorXd::Zero(2)));
        EXPECT_FALSE(secant.observe(x1, g1));
        EXPECT_FALSE(secant.available());
    }
}

TEST(SecantHessianTest, BofillRetainsSaddleCurvature)
{
    gpr::optim::SecantHessian estimate(gpr::optim::SecantHessianMethod::Bofill);
    Eigen::VectorXd x0 = Eigen::VectorXd::Zero(1);
    Eigen::VectorXd x1 = Eigen::VectorXd::Ones(1);
    Eigen::VectorXd g0 = Eigen::VectorXd::Zero(1);
    Eigen::VectorXd g1 = Eigen::VectorXd::Constant(1, -2.0);
    EXPECT_FALSE(estimate.observe(x0, g0));
    ASSERT_TRUE(estimate.observe(x1, g1));
    EXPECT_DOUBLE_EQ(estimate.hessian()(0, 0), -2.0);
}

TEST(SecantHessianTest, RejectedPairKeepsTheLastAcceptedReference)
{
    gpr::optim::SecantHessian estimate(gpr::optim::SecantHessianMethod::BFGS);
    gpr::optim::SecantCurvatureCounts counts;
    const auto at = [](double x) { return Eigen::VectorXd::Constant(1, x); };
    gpr::optim::recordSecantObservation(estimate, at(0.0), at(0.0), 0.0,
                                        counts);
    gpr::optim::recordSecantObservation(estimate, at(1.0), at(1.0), 0.5,
                                        counts);
    const Eigen::VectorXd reference = estimate.referencePosition();
    gpr::optim::recordSecantObservation(estimate, at(2.0), at(0.5), 99.0,
                                        counts);
    EXPECT_EQ(counts.pairs_rejected, 1);
    EXPECT_TRUE(estimate.referencePosition().isApprox(reference, 0.0));
    ASSERT_TRUE(estimate.hasReferenceEnergy());
    EXPECT_DOUBLE_EQ(estimate.referenceEnergy(), 0.5);
    estimate.noteEnergy(std::numeric_limits<double>::quiet_NaN());
    EXPECT_FALSE(estimate.hasReferenceEnergy());
}

TEST(SecantHessianTest, QuadraticMeanAtTheReferenceIgnoresARefusedPairEnergy)
{
    gpr::optim::SecantHessian secant(gpr::optim::SecantHessianMethod::BFGS);
    gpr::optim::SecantCurvatureCounts counts;
    const auto at = [](double x) { return Eigen::VectorXd::Constant(1, x); };
    gpr::optim::recordSecantObservation(secant, at(0.0), at(0.0), 0.0, counts);
    gpr::optim::recordSecantObservation(secant, at(1.0), at(1.0), 0.5, counts);
    gpr::optim::recordSecantObservation(secant, at(2.0), at(0.5), 99.0, counts);
    ASSERT_EQ(counts.pairs_rejected, 1);
    EXPECT_DOUBLE_EQ(secant.meanEnergy(at(1.0), secant.referenceEnergy()), 0.5);
}

TEST(SecantCurvatureTest, ResidualFitAnchorsOnTheLastAcceptedEnergy)
{
    std::vector<gpr::optim::SecantForceSample> samples;
    const auto add = [&](double x, double gradient, double energy) {
        gpr::optim::SecantForceSample sample;
        sample.position = Eigen::VectorXd::Constant(1, x);
        sample.gradient = Eigen::VectorXd::Constant(1, gradient);
        sample.energy = energy;
        samples.push_back(sample);
    };
    add(0.0, 0.0, 0.0);
    add(1.0, 1.0, 0.5);
    add(2.0, 0.5, 99.0);
    const gpr::optim::SecantHessian residual =
        gpr::optim::secantFittedToResidual(
            gpr::optim::SecantHessianMethod::BFGS, samples,
            [](const Eigen::VectorXd& position, double& energy,
               Eigen::VectorXd& gradient) {
                energy = 0.1 * position(0);
                gradient = Eigen::VectorXd::Constant(1, 0.1);
            });
    ASSERT_TRUE(residual.available());
    ASSERT_TRUE(residual.hasReferenceEnergy());
    EXPECT_DOUBLE_EQ(residual.referencePosition()(0), 1.0);
    EXPECT_DOUBLE_EQ(residual.referenceEnergy(), 0.5 - 0.1);
}

TEST(SecantHessianTest, ConsistencyFlagsMisfitPosterior)
{
    gpr::optim::SecantHessian estimate;
    Eigen::VectorXd x0 = Eigen::VectorXd::Zero(1);
    Eigen::VectorXd x1 = Eigen::VectorXd::Ones(1);
    Eigen::VectorXd g0 = Eigen::VectorXd::Zero(1);
    Eigen::VectorXd g1 = Eigen::VectorXd::Constant(1, 3.0);
    (void)estimate.observe(x0, g0);
    ASSERT_TRUE(estimate.observe(x1, g1));

    const auto agreement =
        estimate.consistency(Eigen::VectorXd::Constant(1, 3.0), 0.1);
    ASSERT_TRUE(agreement.available);
    EXPECT_TRUE(agreement.trusted);
    const auto mismatch =
        estimate.consistency(Eigen::VectorXd::Constant(1, 9.0), 0.1);
    ASSERT_TRUE(mismatch.available);
    EXPECT_FALSE(mismatch.trusted);
    EXPECT_GT(mismatch.relative_error, 0.1);
}

TEST(SecantHessianTest, QuadraticMeanRestoresEnergyAndGradient)
{
    gpr::optim::SecantHessian estimate;
    Eigen::VectorXd x0 = Eigen::VectorXd::Constant(1, -1.0);
    Eigen::VectorXd x1 = Eigen::VectorXd::Constant(1, 2.0);
    const auto energy = [](double x) { return 1.5 * x * x + 0.4 * x - 2.0; };
    const auto gradient = [](double x) { return 3.0 * x + 0.4; };
    (void)estimate.observe(x0, Eigen::VectorXd::Constant(1, gradient(x0(0))));
    ASSERT_TRUE(
        estimate.observe(x1, Eigen::VectorXd::Constant(1, gradient(x1(0)))));
    Eigen::VectorXd query = Eigen::VectorXd::Constant(1, 0.25);
    EXPECT_NEAR(estimate.meanEnergy(query, energy(x1(0))), energy(query(0)),
                2.0e-15);
    EXPECT_NEAR(estimate.meanGradient(query)(0), gradient(query(0)), 1.0e-15);
}

TEST(GPMinimizerTest, HarmonicMinimization)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 3.0, 0.0, 0.0;

    // Minimal atoms config for 2 atoms
    gpr::AtomsConfiguration atoms_config;
    atoms_config.atoms_mov.type.resize(1, 2);
    atoms_config.atoms_mov.type.setConstant(0);
    atoms_config.pairtype.resize(1, 1);
    atoms_config.pairtype(0, 0) = 0;
    atoms_config.n_pt = 1;

    gpr::optim::MinimizationConfig config;
    config.max_iter = 2;
    config.max_oracle_calls = 8;
    config.gp_train_iter = 5;
    config.n_initial_perturb = 1;
    config.conv_tol = 0.1;
    config.verbose = false;

    auto result =
        gpr::optim::gp_minimize(harmonic_oracle, x_init, atoms_config, config);

    EXPECT_GT(result.oracle_calls, 0);
    EXPECT_TRUE(std::isfinite(result.e_final));
    // Energy should decrease from initial
    double e_init = 0.0;
    for (int i = 0; i < 6; ++i)
        e_init += 0.5 * (x_init(i) - 2.0) * (x_init(i) - 2.0);
    EXPECT_LT(result.e_final, e_init)
        << "Energy should decrease during minimization";
}

TEST(GPMinimizerTest, TrajectoryTracked)
{
    // The coordinates are two atoms of an inverse-distance kernel, so the
    // start and the minimum keep them apart: a coincident pair has no
    // finite feature on any backend.
    const auto separated_oracle =
        [](const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        Eigen::VectorXd centre(6);
        centre << 0.0, 0.0, 0.0, 2.0, 0.0, 0.0;
        const Eigen::VectorXd d = x - centre;
        return {0.5 * d.squaredNorm(), d};
    };
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;

    gpr::AtomsConfiguration atoms_config;
    atoms_config.atoms_mov.type.resize(1, 2);
    atoms_config.atoms_mov.type.setConstant(0);
    atoms_config.pairtype.resize(1, 1);
    atoms_config.pairtype(0, 0) = 0;
    atoms_config.n_pt = 1;

    gpr::optim::MinimizationConfig config;
    config.max_iter = 2;
    config.max_oracle_calls = 6;
    config.gp_train_iter = 5;
    config.n_initial_perturb = 1;
    config.verbose = false;

    auto result =
        gpr::optim::gp_minimize(separated_oracle, x_init, atoms_config, config);

    EXPECT_FALSE(result.energy_trajectory.empty());
    EXPECT_GE(result.oracle_calls,
              static_cast<int>(result.energy_trajectory.size()))
        << "Oracle calls should be >= trajectory entries";
}

TEST(GPMinimizerTest, InsideTrustStepDoesNotForceOracleEvaluation)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 3.0, 0.0, 0.0;

    gpr::AtomsConfiguration atoms_config;
    atoms_config.atoms_mov.type.resize(1, 2);
    atoms_config.atoms_mov.type.setConstant(0);
    atoms_config.pairtype.resize(1, 1);
    atoms_config.pairtype(0, 0) = 0;
    atoms_config.n_pt = 1;

    int oracle_calls = 0;
    auto counting_oracle =
        [&oracle_calls](
            const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        ++oracle_calls;
        return harmonic_oracle(x);
    };

    gpr::optim::MinimizationConfig config;
    config.max_iter = 1;
    config.max_oracle_calls = 10;
    config.gp_train_iter = 5;
    config.n_initial_perturb = 0;
    config.trust_radius = 100.0;
    config.conv_tol = -1.0;
    config.verbose = false;

    auto result =
        gpr::optim::gp_minimize(counting_oracle, x_init, atoms_config, config);

    EXPECT_EQ(oracle_calls, 1);
    EXPECT_EQ(result.oracle_calls, 1);
}

TEST(GPMinimizerTest, OptionsOffMatchesDevelopBitwise)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 3.0, 0.0, 0.0;
    gpr::optim::MinimizationConfig baseline;
    baseline.max_iter = 2;
    baseline.max_oracle_calls = 6;
    baseline.gp_train_iter = 5;
    baseline.n_initial_perturb = 1;
    baseline.verbose = false;
    auto disabled = baseline;
    disabled.secant.consistency_check = false;
    disabled.secant.quadratic_prior_mean = false;
    disabled.secant.seed_curvature = false;

    const auto first = gpr::optim::gp_minimize(harmonic_oracle, x_init,
                                               pairConfiguration(), baseline);
    const auto second = gpr::optim::gp_minimize(harmonic_oracle, x_init,
                                                pairConfiguration(), disabled);

    EXPECT_EQ(first.oracle_calls, second.oracle_calls);
    EXPECT_EQ(first.total_iterations, second.total_iterations);
    EXPECT_EQ(first.e_final, second.e_final);
    EXPECT_TRUE((first.x_final.array() == second.x_final.array()).all());
    EXPECT_TRUE((first.g_final.array() == second.g_final.array()).all());
    EXPECT_EQ(first.energy_trajectory, second.energy_trajectory);
}

TEST(GPMinimizerTest, BfgsSecantSeedsMinimizerCurvature)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 3.0, 0.0, 0.0;
    gpr::optim::MinimizationConfig config;
    config.max_iter = 1;
    config.max_oracle_calls = 6;
    config.gp_train_iter = 5;
    config.n_initial_perturb = 1;
    config.verbose = false;
    config.secant.method = gpr::optim::SecantHessianMethod::BFGS;
    config.secant.seed_curvature = true;

    const auto result = gpr::optim::gp_minimize(harmonic_oracle, x_init,
                                                pairConfiguration(), config);

    EXPECT_GE(result.secant_pairs, 1);
    EXPECT_EQ(result.secant_curvature_seed_steps, 1);
}

TEST(GPMinimizerTest, CurvatureSeedValidatesEveryMethodBeforeTheOracle)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 3.0, 0.0, 0.0;
    for (const auto method: {gpr::optim::SecantHessianMethod::BFGS,
                             gpr::optim::SecantHessianMethod::SR1,
                             gpr::optim::SecantHessianMethod::Bofill}) {
        SCOPED_TRACE(static_cast<int>(method));
        int calls = 0;
        gpr::optim::MinimizationConfig config;
        config.max_iter = 1;
        config.max_oracle_calls = 6;
        config.gp_train_iter = 5;
        config.n_initial_perturb = 1;
        config.verbose = false;
        config.secant.method = method;
        config.secant.seed_curvature = true;
        const auto minimize = [&] {
            return gpr::optim::gp_minimize(
                [&](const Eigen::VectorXd& x) {
                    ++calls;
                    return harmonic_oracle(x);
                },
                x_init, pairConfiguration(), config);
        };
        if (method == gpr::optim::SecantHessianMethod::BFGS) {
            const auto result = minimize();
            EXPECT_GT(calls, 0);
            EXPECT_EQ(result.secant_curvature_seed_steps, 1);
        } else {
            EXPECT_THROW(minimize(), std::invalid_argument);
            EXPECT_EQ(calls, 0);
        }
    }
}

gpr::AtomsConfiguration pairConfiguration()
{
    gpr::AtomsConfiguration atoms_config;
    atoms_config.atoms_mov.type.resize(1, 2);
    atoms_config.atoms_mov.type.setConstant(0);
    atoms_config.pairtype.resize(1, 1);
    atoms_config.pairtype(0, 0) = 0;
    atoms_config.n_pt = 1;
    return atoms_config;
}

std::pair<double, Eigen::VectorXd> ljPair(const Eigen::VectorXd& x)
{
    const std::vector<double> coords(x.data(), x.data() + x.size());
    const auto [energy, gradient] =
        gpr::potentials::lj_energy_gradient(coords, 1.0, 1.0);
    return {energy, Eigen::Map<const Eigen::VectorXd>(gradient.data(),
                                                      gradient.size())};
}

void expectOracleResult(const gpr::optim::MinimizationResult& result,
                        const std::function<std::pair<double, Eigen::VectorXd>(
                            const Eigen::VectorXd&)>& oracle,
                        double conv_tol)
{
    const auto [energy, gradient] = oracle(result.x_final);
    EXPECT_EQ(result.e_final, energy);
    ASSERT_EQ(result.g_final.size(), gradient.size());
    EXPECT_TRUE((result.g_final.array() == gradient.array()).all());
    if (result.converged) EXPECT_LT(gradient.norm(), conv_tol);
}

TEST(GPMinimizerTest, BowlConvergenceIsConfirmedByTheOracle)
{
    // A well in absolute coordinates has no pair-distance feature, so the
    // surrogate gradient vanishes where the true gradient is the position.
    const auto bowl =
        [](const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        return {0.5 * x.squaredNorm(), x};
    };
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;
    gpr::optim::MinimizationConfig config;
    config.max_oracle_calls = 30;
    config.verbose = false;

    const auto result =
        gpr::optim::gp_minimize(bowl, x_init, pairConfiguration(), config);

    expectOracleResult(result, bowl, config.conv_tol);
    EXPECT_LE(result.oracle_calls, config.max_oracle_calls);
}

TEST(GPMinimizerTest, SecantTrustFlagsDeliberatelyMisfitGP)
{
    const auto absolute_bowl =
        [](const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        return {0.5 * x.squaredNorm(), x};
    };
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;
    gpr::optim::MinimizationConfig config;
    config.max_iter = 2;
    config.max_oracle_calls = 10;
    config.gp_train_iter = 5;
    config.n_initial_perturb = 1;
    config.verbose = false;
    config.secant.consistency_check = true;
    config.secant.consistency_relative_tolerance = 1.0e-6;

    const auto result = gpr::optim::gp_minimize(absolute_bowl, x_init,
                                                pairConfiguration(), config);

    EXPECT_GT(result.last_secant_relative_error,
              config.secant.consistency_relative_tolerance);
    EXPECT_EQ(result.finite_difference_hvp_calls, 1);
}

TEST(GPMinimizerTest, LennardJonesPairReportsTheOracleEnergy)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;
    gpr::optim::MinimizationConfig config;
    config.conv_tol = 1.0e-3;
    config.max_oracle_calls = 40;
    config.verbose = false;

    const auto result =
        gpr::optim::gp_minimize(ljPair, x_init, pairConfiguration(), config);

    expectOracleResult(result, ljPair, config.conv_tol);
    EXPECT_GE(result.e_final, -1.0);
}

TEST(GPMinimizerTest, OracleBudgetBoundsEveryCall)
{
    int calls = 0;
    const auto counted = [&calls](const Eigen::VectorXd& x) {
        ++calls;
        return ljPair(x);
    };
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;
    gpr::optim::MinimizationConfig config;
    config.max_oracle_calls = 2;
    config.verbose = false;

    const auto result =
        gpr::optim::gp_minimize(counted, x_init, pairConfiguration(), config);

    EXPECT_LE(calls, config.max_oracle_calls);
    EXPECT_EQ(result.oracle_calls, calls);
}

}  // namespace
