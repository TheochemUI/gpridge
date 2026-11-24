// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <random>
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
    EXPECT_EQ(config.abi_version, gpr::optim::kMinimizationLayoutVersion);
    EXPECT_EQ(config.config_bytes, sizeof(config));
    EXPECT_EQ(config.result_bytes, sizeof(gpr::optim::MinimizationResult));
}

TEST(GPMinimizerTest, StaleLayoutIsRefusedBeforeTheOracle)
{
    const auto driver = gpr::optim::compiledMinimizationLayout();
    const auto library = gpr::optim::libraryMinimizationLayout();
    EXPECT_EQ(driver.version, gpr::optim::kMinimizationLayoutVersion);
    EXPECT_EQ(driver.config_bytes, sizeof(gpr::optim::MinimizationConfig));
    EXPECT_EQ(driver.result_bytes, sizeof(gpr::optim::MinimizationResult));
    EXPECT_TRUE(
        gpr::optim::minimizationLayoutMismatch(driver, library).empty());
    EXPECT_NO_THROW(gpr::optim::requireMinimizationLayout());

    auto stale = driver;
    stale.config_bytes += 8;
    const std::string grown =
        gpr::optim::minimizationLayoutMismatch(driver, stale);
    EXPECT_NE(
        grown.find("MinimizationConfig " + std::to_string(driver.config_bytes)),
        std::string::npos)
        << grown;
    EXPECT_NE(
        grown.find("MinimizationConfig " + std::to_string(stale.config_bytes)),
        std::string::npos)
        << grown;

    gpr::optim::MinimizationConfig config;
    int calls = 0;
    auto oracle =
        [&](const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        ++calls;
        return {0.0, Eigen::VectorXd::Zero(x.size())};
    };
    Eigen::VectorXd x(3);
    x.setZero();
    const auto atoms = pairConfiguration();
    auto expect_refuse = [&](std::uint32_t version, std::uint32_t config_bytes,
                             std::uint32_t result_bytes) {
        auto broken = config;
        broken.abi_version = version;
        broken.config_bytes = config_bytes;
        broken.result_bytes = result_bytes;
        EXPECT_THROW(gpr::optim::gp_minimize(oracle, x, atoms, broken),
                     std::runtime_error);
        EXPECT_THROW(gpr::optim::gp_minimize(oracle, x, atoms, broken, nullptr),
                     std::runtime_error);
    };
    expect_refuse(0, config.config_bytes, config.result_bytes);
    expect_refuse(config.abi_version, config.config_bytes + 8,
                  config.result_bytes);
    expect_refuse(config.abi_version, config.config_bytes,
                  config.result_bytes + 8);
    EXPECT_EQ(calls, 0);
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

// Bofill pairs measured on `exact` along the given steps from the origin.
gpr::optim::SecantHessian secantMeasuredOn(
    gpr::optim::SecantHessianMethod method, const Eigen::MatrixXd& exact,
    const std::vector<Eigen::VectorXd>& steps)
{
    gpr::optim::SecantHessian secant(method);
    Eigen::VectorXd position = Eigen::VectorXd::Zero(exact.rows());
    EXPECT_FALSE(secant.observe(position, exact * position));
    for (const Eigen::VectorXd& step: steps) {
        position += step;
        EXPECT_TRUE(secant.observe(position, exact * position));
    }
    return secant;
}

// One step along x of a saddle whose negative mode is not along x. SR1 and
// Bofill start from zero, so their full-space update leaves the measured
// span, but only the projected curvature along x is observed.
const Eigen::Matrix2d kSkewSaddle =
    (Eigen::Matrix2d() << -1.0, 2.0, 2.0, 1.0).finished();

TEST(SecantCurvatureTest, SeedIsTheLowestRitzModeOnTheMeasuredSteps)
{
    for (const auto method: {gpr::optim::SecantHessianMethod::SR1,
                             gpr::optim::SecantHessianMethod::Bofill}) {
        SCOPED_TRACE(static_cast<int>(method));
        const gpr::optim::SecantHessian secant =
            secantMeasuredOn(method, kSkewSaddle, {Eigen::Vector2d(1.0, 0.0)});
        const Eigen::Vector2d align(0.3, 0.9);
        const gpr::optim::SecantSeed seed =
            gpr::optim::secantSeedDirection(secant, align);
        EXPECT_EQ(seed.status, gpr::optim::SecantSeedStatus::Seeded);
        EXPECT_TRUE(
            seed.direction.isApprox(Eigen::Vector2d(1.0, 0.0), 1.0e-12));
    }
}

TEST(SecantCurvatureTest, ConvexBowlBofillArtefactDoesNotSeedANegativeMode)
{
    const Eigen::Matrix2d convex =
        (Eigen::Matrix2d() << 2.0, 1.0, 1.0, 2.0).finished();
    const gpr::optim::SecantHessian secant =
        secantMeasuredOn(gpr::optim::SecantHessianMethod::Bofill, convex,
                         {Eigen::Vector2d(1.0, 0.0)});
    ASSERT_LT(secant.hessian().determinant(), 0.0)
        << "the full-space Bofill update has the known one-step artefact";
    const auto seed =
        gpr::optim::secantSeedDirection(secant, Eigen::Vector2d(0.0, 1.0));
    EXPECT_EQ(seed.status, gpr::optim::SecantSeedStatus::NoResolvedCurvature);
    EXPECT_TRUE(seed.direction.isApprox(Eigen::Vector2d(0.0, 1.0), 1.0e-15));
}

TEST(SecantCurvatureTest, ConvexBowlBofillArtefactDoesNotEnterTheSeededHessian)
{
    const Eigen::Matrix2d convex =
        (Eigen::Matrix2d() << 2.0, 1.0, 1.0, 2.0).finished();
    const gpr::optim::SecantHessian secant =
        secantMeasuredOn(gpr::optim::SecantHessianMethod::Bofill, convex,
                         {Eigen::Vector2d(1.0, 0.0)});
    ASSERT_LT(secant.hessian().determinant(), 0.0)
        << "the full-space Bofill update has the known one-step artefact";
    Eigen::MatrixXd model = Eigen::Matrix2d::Identity();
    ASSERT_EQ(gpr::optim::seedHessianFromSecant(
                  model, secant, Eigen::Matrix2d::Ones(),
                  gpr::optim::SecantSeedSupport::MeasuredSteps),
              gpr::optim::SecantSeedStatus::Seeded);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(model);
    ASSERT_EQ(spectrum.info(), Eigen::Success);
    EXPECT_GE(spectrum.eigenvalues().minCoeff(), 0.0) << model;
    const Eigen::Matrix2d expected = Eigen::Vector2d(2.0, 1.0).asDiagonal();
    EXPECT_TRUE(model.isApprox(expected, 1.0e-12)) << model;
}

TEST(SecantCurvatureTest, WholeHessianSeedKeepsCurvatureOutsideTheMeasuredSteps)
{
    const Eigen::Matrix2d convex =
        (Eigen::Matrix2d() << 2.0, 1.0, 1.0, 2.0).finished();
    const gpr::optim::SecantHessian secant =
        secantMeasuredOn(gpr::optim::SecantHessianMethod::Bofill, convex,
                         {Eigen::Vector2d(1.0, 0.0)});
    ASSERT_LT(secant.hessian().determinant(), 0.0);
    Eigen::MatrixXd model = Eigen::Matrix2d::Identity();
    ASSERT_EQ(gpr::optim::seedHessianFromSecant(model, secant,
                                                Eigen::Matrix2d::Ones()),
              gpr::optim::SecantSeedStatus::Seeded)
        << "the default takes the whole secant Hessian";
    EXPECT_TRUE(model.isApprox(secant.hessian(), 1.0e-12)) << model;
    Eigen::MatrixXd explicit_model = Eigen::Matrix2d::Identity();
    ASSERT_EQ(gpr::optim::seedHessianFromSecant(
                  explicit_model, secant, Eigen::Matrix2d::Ones(),
                  gpr::optim::SecantSeedSupport::WholeHessian),
              gpr::optim::SecantSeedStatus::Seeded);
    EXPECT_TRUE(explicit_model == model);
}

TEST(SecantCurvatureTest, SeedFollowsTheCurrentSignOnly)
{
    const gpr::optim::SecantHessian secant = secantMeasuredOn(
        gpr::optim::SecantHessianMethod::SR1,
        Eigen::Vector2d(2.0, -3.0).asDiagonal(),
        {Eigen::Vector2d(1.0, 0.0), Eigen::Vector2d(0.0, 1.0)});
    const auto with =
        gpr::optim::secantSeedDirection(secant, Eigen::Vector2d(0.2, 7.0));
    const auto against =
        gpr::optim::secantSeedDirection(secant, Eigen::Vector2d(0.2, -7.0));
    EXPECT_NEAR(with.direction.norm(), 1.0, 1.0e-14);
    EXPECT_NEAR(against.direction.norm(), 1.0, 1.0e-14);
    EXPECT_NEAR(with.direction(1), 1.0, 1.0e-12);
    EXPECT_NEAR(against.direction(1), -1.0, 1.0e-12);
}

TEST(SecantCurvatureTest, NegativeModeResolutionHasNoUnits)
{
    for (const double unit: {1.0e-12, 1.0e-6, 1.0, 1.0e6, 1.0e12}) {
        SCOPED_TRACE(unit);
        const Eigen::Matrix2d exact = unit * kSkewSaddle;
        const gpr::optim::SecantHessian secant =
            secantMeasuredOn(gpr::optim::SecantHessianMethod::SR1, exact,
                             {Eigen::Vector2d(1.0, 0.0)});
        const auto seed =
            gpr::optim::secantSeedDirection(secant, Eigen::Vector2d(0.3, 0.9));
        EXPECT_EQ(seed.status, gpr::optim::SecantSeedStatus::Seeded);
    }
}

TEST(SecantCurvatureTest, WithoutNegativeCurvatureTheDirectionIsKept)
{
    const gpr::optim::SecantHessian secant = secantMeasuredOn(
        gpr::optim::SecantHessianMethod::Bofill,
        Eigen::Vector2d(2.0, 5.0).asDiagonal(),
        {Eigen::Vector2d(1.0, 0.0), Eigen::Vector2d(0.0, 1.0)});
    const auto seed =
        gpr::optim::secantSeedDirection(secant, Eigen::Vector2d(30.0, 40.0));
    EXPECT_EQ(seed.status, gpr::optim::SecantSeedStatus::NoResolvedCurvature);
    EXPECT_TRUE(seed.direction.isApprox(Eigen::Vector2d(0.6, 0.8), 1.0e-15));
}

TEST(SecantCurvatureTest, ASeedWithoutAnAcceptedPairIsATypedRefusal)
{
    gpr::optim::SecantHessian secant;
    EXPECT_FALSE(
        secant.observe(Eigen::Vector2d::Zero(), Eigen::Vector2d::Zero()));
    ASSERT_FALSE(secant.available());
    gpr::optim::SecantSeed seed;
    ASSERT_NO_THROW(seed = gpr::optim::secantSeedDirection(
                        secant, Eigen::Vector2d(0.0, 2.0)));
    EXPECT_EQ(seed.status, gpr::optim::SecantSeedStatus::NoAcceptedPair);
    EXPECT_TRUE(seed.direction.isApprox(Eigen::Vector2d(0.0, 1.0), 1.0e-15));
    const gpr::optim::SecantHessian never;
    EXPECT_EQ(gpr::optim::secantSeedDirection(never, Eigen::VectorXd()).status,
              gpr::optim::SecantSeedStatus::NoAcceptedPair);
}

TEST(SecantCurvatureTest, AnUnusableDirectionOrDimensionIsATypedRefusal)
{
    const gpr::optim::SecantHessian secant =
        secantMeasuredOn(gpr::optim::SecantHessianMethod::SR1, kSkewSaddle,
                         {Eigen::Vector2d(1.0, 0.0)});
    Eigen::VectorXd nan_direction(2);
    nan_direction << 1.0, std::numeric_limits<double>::quiet_NaN();
    for (const Eigen::VectorXd& bad:
         {Eigen::VectorXd(), Eigen::VectorXd(Eigen::Vector2d::Zero()),
          nan_direction}) {
        const auto seed = gpr::optim::secantSeedDirection(secant, bad);
        EXPECT_EQ(seed.status,
                  gpr::optim::SecantSeedStatus::NoCurrentDirection);
        EXPECT_EQ(seed.direction.size(), 0);
    }
    const auto wrong_size =
        gpr::optim::secantSeedDirection(secant, Eigen::Vector3d(1.0, 0.0, 0.0));
    EXPECT_EQ(wrong_size.status,
              gpr::optim::SecantSeedStatus::DimensionMismatch);
    EXPECT_TRUE(
        wrong_size.direction.isApprox(Eigen::Vector3d(1.0, 0.0, 0.0), 1.0e-15));
}

TEST(SecantCurvatureTest, HessianSeedingRefusesWithoutAPairAndLeavesTheModel)
{
    const Eigen::MatrixXd model = Eigen::Matrix2d::Identity() * 3.0;
    const Eigen::MatrixXd weight = Eigen::Matrix2d::Ones();
    Eigen::MatrixXd seeded = model;
    gpr::optim::SecantHessian none;
    EXPECT_EQ(gpr::optim::seedHessianFromSecant(seeded, none, weight),
              gpr::optim::SecantSeedStatus::NoAcceptedPair);
    EXPECT_TRUE(seeded == model);

    const gpr::optim::SecantHessian three_dimensional = secantMeasuredOn(
        gpr::optim::SecantHessianMethod::Bofill, Eigen::Matrix3d::Identity(),
        {Eigen::Vector3d(1.0, 0.0, 0.0)});
    EXPECT_EQ(
        gpr::optim::seedHessianFromSecant(seeded, three_dimensional, weight),
        gpr::optim::SecantSeedStatus::DimensionMismatch);
    EXPECT_TRUE(seeded == model);

    const gpr::optim::SecantHessian curved = secantMeasuredOn(
        gpr::optim::SecantHessianMethod::SR1,
        Eigen::Vector2d(4.0, 9.0).asDiagonal(), {Eigen::Vector2d(1.0, 0.0)});
    ASSERT_TRUE(curved.available());
    EXPECT_EQ(gpr::optim::seedHessianFromSecant(seeded, curved,
                                                Eigen::Matrix2d::Zero()),
              gpr::optim::SecantSeedStatus::NoResolvedCurvature)
        << "a weight that removes every entry leaves nothing to seed";
    EXPECT_TRUE(seeded == model);
}

TEST(SecantCurvatureTest, HessianSeedingReplacesTheModelOnTheSecantRange)
{
    const Eigen::Matrix2d exact = Eigen::Vector2d(4.0, 9.0).asDiagonal();
    const gpr::optim::SecantHessian secant = secantMeasuredOn(
        gpr::optim::SecantHessianMethod::Bofill, exact,
        {Eigen::Vector2d(1.0, 0.0), Eigen::Vector2d(0.0, 1.0)});
    Eigen::MatrixXd model = Eigen::Matrix2d::Identity();
    ASSERT_EQ(gpr::optim::seedHessianFromSecant(model, secant,
                                                Eigen::Matrix2d::Ones()),
              gpr::optim::SecantSeedStatus::Seeded);
    EXPECT_TRUE(model.isApprox(exact, 1.0e-12)) << model;
}

// The model lives in mass-weighted coordinates, where a Cartesian step s
// is M^{1/2} s. Masses 1 and 4 turn the step (1, 1) into the direction
// (1, 2), so projecting on the Cartesian step reads the wrong curvature.
TEST(SecantCurvatureTest, MeasuredStepSeedProjectsOntoTheMassWeightedSteps)
{
    const Eigen::Matrix2d exact =
        (Eigen::Matrix2d() << 3.0, 1.0, 1.0, 2.0).finished();
    const gpr::optim::SecantHessian secant =
        secantMeasuredOn(gpr::optim::SecantHessianMethod::Bofill, exact,
                         {Eigen::Vector2d(1.0, 1.0)});
    const Eigen::Vector2d masses(1.0, 4.0);
    const Eigen::Vector2d inverse_root = masses.cwiseSqrt().cwiseInverse();
    const Eigen::Matrix2d weight = inverse_root * inverse_root.transpose();
    const Eigen::Vector2d direction = Eigen::Vector2d(1.0, 2.0).normalized();
    const double curvature =
        direction.dot((secant.hessian().cwiseProduct(weight)) * direction);
    ASSERT_GT(std::abs(curvature - 3.0), 0.5);
    Eigen::MatrixXd model = 3.0 * Eigen::Matrix2d::Identity();
    ASSERT_EQ(gpr::optim::seedHessianFromSecant(
                  model, secant, weight,
                  gpr::optim::SecantSeedSupport::MeasuredSteps),
              gpr::optim::SecantSeedStatus::Seeded);
    const Eigen::Matrix2d expected =
        3.0 * Eigen::Matrix2d::Identity() +
        (curvature - 3.0) * direction * direction.transpose();
    EXPECT_TRUE(model.isApprox(expected, 1.0e-12)) << "model\n"
                                                   << model << "\nexpected\n"
                                                   << expected;
}

// Masses 194, 24 and 1 span the range of a heavy atom beside hydrogen. One
// Bofill step on a convex quadratic leaves a full-space update with a
// spurious negative eigenvalue, so a measured-step seed is only safe when its
// projection lives in the coordinates of the Hessian it projects: the
// weighted step M^{1/2} s, whose weighted gradient change is M^{-1/2} y. The
// seed must then keep the sign of the true weighted curvature and reproduce it
// along the measured step.
TEST(SecantCurvatureTest, MeasuredStepSeedKeepsTheSignOfAConvexMassWeightedBowl)
{
    const Eigen::Vector3d masses(194.0, 24.0, 1.0);
    const Eigen::Vector3d inverse_root = masses.cwiseSqrt().cwiseInverse();
    const Eigen::Matrix3d weight = inverse_root * inverse_root.transpose();
    std::mt19937 engine(20260723);
    std::normal_distribution<double> normal;
    int wrong_sign = 0;
    int wrong_ritz = 0;
    const int cases = 2000;
    for (int trial = 0; trial < cases; ++trial) {
        Eigen::Matrix3d factor;
        for (int k = 0; k < 9; ++k)
            factor(k / 3, k % 3) = normal(engine);
        const Eigen::Matrix3d exact =
            factor * factor.transpose() + 0.05 * Eigen::Matrix3d::Identity();
        Eigen::Vector3d step;
        for (int k = 0; k < 3; ++k)
            step(k) = normal(engine);
        const gpr::optim::SecantHessian secant = secantMeasuredOn(
            gpr::optim::SecantHessianMethod::Bofill, exact, {step});
        const Eigen::Matrix3d weighted_exact = weight.cwiseProduct(exact);
        Eigen::MatrixXd model = weighted_exact;
        ASSERT_EQ(gpr::optim::seedHessianFromSecant(
                      model, secant, weight,
                      gpr::optim::SecantSeedSupport::MeasuredSteps),
                  gpr::optim::SecantSeedStatus::Seeded);
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(model);
        ASSERT_EQ(spectrum.info(), Eigen::Success);
        const double truth =
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(weighted_exact)
                .eigenvalues()(0);
        ASSERT_GT(truth, 0.0);
        if (!(spectrum.eigenvalues()(0) >= -1.0e-12 * truth)) ++wrong_sign;
        const Eigen::Vector3d direction =
            masses.cwiseSqrt().cwiseProduct(step).normalized();
        const double seeded = direction.dot(model * direction);
        const double measured = direction.dot(weighted_exact * direction);
        if (std::abs(seeded - measured) > 1.0e-9 * measured) ++wrong_ritz;
    }
    EXPECT_EQ(wrong_sign, 0) << "of " << cases << " convex cases";
    EXPECT_EQ(wrong_ritz, 0) << "of " << cases << " convex cases";
}

// The whole-Hessian seed that the dimer walk uses takes no steps, so its only
// coordinate transformation is the mass weight on the Hessian entries. With
// exact curvature measured along every axis the seeded model is the true
// mass-weighted Hessian, whatever the masses.
TEST(SecantCurvatureTest,
     WholeHessianSeedIsTheMassWeightedHessianAtUnequalMasses)
{
    const Eigen::Vector3d masses(194.0, 24.0, 1.0);
    const Eigen::Vector3d inverse_root = masses.cwiseSqrt().cwiseInverse();
    const Eigen::Matrix3d weight = inverse_root * inverse_root.transpose();
    const Eigen::Matrix3d exact = Eigen::Vector3d(3.0, 5.0, 7.0).asDiagonal();
    const gpr::optim::SecantHessian secant = secantMeasuredOn(
        gpr::optim::SecantHessianMethod::Bofill, exact,
        {Eigen::Vector3d(1.0, 0.0, 0.0), Eigen::Vector3d(0.0, 1.0, 0.0),
         Eigen::Vector3d(0.0, 0.0, 1.0)});
    const Eigen::Matrix3d expected = weight.cwiseProduct(exact);
    Eigen::MatrixXd model = Eigen::Matrix3d::Identity();
    ASSERT_EQ(
        gpr::optim::seedHessianFromSecant(
            model, secant, weight, gpr::optim::SecantSeedSupport::WholeHessian),
        gpr::optim::SecantSeedStatus::Seeded);
    EXPECT_TRUE(model.isApprox(expected, 1.0e-12)) << model;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(model);
    ASSERT_EQ(spectrum.info(), Eigen::Success);
    EXPECT_NEAR(spectrum.eigenvalues()(0), 3.0 / 194.0, 1.0e-12);
}

TEST(SecantCurvatureTest, MeasuredStepSeedIsUnchangedByAUniformMassWeight)
{
    const Eigen::Matrix2d exact =
        (Eigen::Matrix2d() << 3.0, 1.0, 1.0, 2.0).finished();
    const gpr::optim::SecantHessian secant =
        secantMeasuredOn(gpr::optim::SecantHessianMethod::Bofill, exact,
                         {Eigen::Vector2d(1.0, 1.0)});
    const Eigen::Matrix2d weight = 0.25 * Eigen::Matrix2d::Ones();
    const Eigen::Vector2d direction = Eigen::Vector2d(1.0, 1.0).normalized();
    const double curvature =
        direction.dot((secant.hessian().cwiseProduct(weight)) * direction);
    Eigen::MatrixXd model = 3.0 * Eigen::Matrix2d::Identity();
    ASSERT_EQ(gpr::optim::seedHessianFromSecant(
                  model, secant, weight,
                  gpr::optim::SecantSeedSupport::MeasuredSteps),
              gpr::optim::SecantSeedStatus::Seeded);
    const Eigen::Matrix2d expected =
        3.0 * Eigen::Matrix2d::Identity() +
        (curvature - 3.0) * direction * direction.transpose();
    EXPECT_TRUE(model.isApprox(expected, 1.0e-12)) << model;
}

TEST(SecantCurvatureTest, MeasuredStepSeedRefusesAWeightThatIsNoCoordinateScale)
{
    const gpr::optim::SecantHessian secant = secantMeasuredOn(
        gpr::optim::SecantHessianMethod::Bofill,
        Eigen::Vector2d(4.0, 9.0).asDiagonal(), {Eigen::Vector2d(1.0, 1.0)});
    for (const Eigen::Matrix2d& weight:
         {Eigen::Matrix2d(Eigen::Matrix2d::Zero()),
          Eigen::Matrix2d(-Eigen::Matrix2d::Ones())}) {
        Eigen::MatrixXd model = Eigen::Matrix2d::Identity();
        EXPECT_THROW((void)gpr::optim::seedHessianFromSecant(
                         model, secant, weight,
                         gpr::optim::SecantSeedSupport::MeasuredSteps),
                     std::invalid_argument);
        EXPECT_TRUE(model == Eigen::Matrix2d::Identity());
    }
}

TEST(SecantCurvatureTest, HessianSeedingResolvesCurvatureAtEveryUnit)
{
    for (const double unit: {1.0e-12, 1.0e-6, 1.0, 1.0e6, 1.0e12}) {
        SCOPED_TRACE(unit);
        const Eigen::Matrix2d exact =
            unit * Eigen::Vector2d(4.0, 9.0).asDiagonal();
        const gpr::optim::SecantHessian secant = secantMeasuredOn(
            gpr::optim::SecantHessianMethod::Bofill, exact,
            {Eigen::Vector2d(1.0, 0.0), Eigen::Vector2d(0.0, 1.0)});
        Eigen::MatrixXd model = unit * Eigen::Matrix2d::Identity();
        EXPECT_EQ(gpr::optim::seedHessianFromSecant(model, secant,
                                                    Eigen::Matrix2d::Ones()),
                  gpr::optim::SecantSeedStatus::Seeded);
        EXPECT_TRUE(model.isApprox(exact, 1.0e-10));
    }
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

// Positions and gradients of a pair sequence with every kind of decision in
// it: two resolved pairs, a pair whose gradient change is nearly orthogonal to
// its step (refused by BFGS), a pair on a repeated relation, and a pair
// along a falling gradient.
struct SecantTrace {
    std::vector<Eigen::VectorXd> positions;
    std::vector<Eigen::VectorXd> gradients;
};

SecantTrace skewTrace()
{
    SecantTrace trace;
    const auto add = [&](double x, double y, double gx, double gy) {
        trace.positions.push_back(Eigen::Vector2d(x, y));
        trace.gradients.push_back(Eigen::Vector2d(gx, gy));
    };
    add(0.0, 0.0, 0.0, 0.0);
    add(1.0, 0.0, 3.0, 1.0);
    add(1.0, 1.0, 4.0, 3.5);
    add(2.0, 1.0, 4.0 + 1.0e-12, 4.5);
    add(2.0, 2.0, 5.5, 7.0);
    add(3.0, 2.0, 5.0, 7.5);
    return trace;
}

std::vector<bool> decisionsOn(gpr::optim::SecantHessian& secant,
                              const SecantTrace& trace, double length_unit,
                              double gradient_unit)
{
    std::vector<bool> decisions;
    for (std::size_t k = 0; k < trace.positions.size(); ++k)
        decisions.push_back(secant.observe(length_unit * trace.positions[k],
                                           gradient_unit * trace.gradients[k]));
    return decisions;
}

TEST(SecantHessianTest, DecisionsAndEstimateDoNotDependOnTheUnits)
{
    const SecantTrace trace = skewTrace();
    for (const auto method: {gpr::optim::SecantHessianMethod::BFGS,
                             gpr::optim::SecantHessianMethod::SR1,
                             gpr::optim::SecantHessianMethod::Bofill}) {
        SCOPED_TRACE(static_cast<int>(method));
        gpr::optim::SecantHessian reference(method);
        const std::vector<bool> expected =
            decisionsOn(reference, trace, 1.0, 1.0);
        ASSERT_GT(reference.pairs(), 0u);
        if (method == gpr::optim::SecantHessianMethod::BFGS)
            ASSERT_LT(reference.pairs(), trace.positions.size() - 1)
                << "the trace must hold a refused pair";
        for (const double length: {1.0e-8, 1.0, 1.0e8}) {
            for (const double gradient: {1.0e-8, 1.0, 1.0e8}) {
                SCOPED_TRACE(::testing::Message() << "length " << length
                                                  << " gradient " << gradient);
                gpr::optim::SecantHessian scaled(method);
                EXPECT_EQ(decisionsOn(scaled, trace, length, gradient),
                          expected);
                EXPECT_EQ(scaled.pairs(), reference.pairs());
                EXPECT_TRUE((scaled.hessian() * (length / gradient))
                                .isApprox(reference.hessian(), 1.0e-9));
            }
        }
    }
}

TEST(SecantHessianTest, NonFiniteObservationsAreRejectedBeforeAnyStateChanges)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    gpr::optim::SecantHessian secant;
    EXPECT_THROW((void)secant.observe(Eigen::VectorXd(), Eigen::VectorXd()),
                 std::invalid_argument);
    EXPECT_THROW((void)secant.observe(Eigen::Vector2d(nan, 0.0),
                                      Eigen::Vector2d::Zero()),
                 std::invalid_argument);
    EXPECT_THROW((void)secant.observe(Eigen::Vector2d::Zero(),
                                      Eigen::Vector2d(0.0, inf)),
                 std::invalid_argument);
    EXPECT_THROW(
        (void)secant.observe(Eigen::Vector2d::Zero(), Eigen::Vector3d::Zero()),
        std::invalid_argument);
    EXPECT_EQ(secant.referencePosition().size(), 0);
    ASSERT_FALSE(
        secant.observe(Eigen::Vector2d::Zero(), Eigen::Vector2d::Zero()));
    EXPECT_THROW(
        (void)secant.observe(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()),
        std::invalid_argument);
    EXPECT_THROW((void)secant.observe(Eigen::Vector2d(1.0, nan),
                                      Eigen::Vector2d::Zero()),
                 std::invalid_argument);
    EXPECT_EQ(secant.pairs(), 0u);
    EXPECT_TRUE(secant.referencePosition().isZero(0.0));
}

TEST(SecantHessianTest, OverflowingStepOrGradientChangeIsARefusedPair)
{
    const double big = 1.0e308;
    for (const auto method: {gpr::optim::SecantHessianMethod::BFGS,
                             gpr::optim::SecantHessianMethod::SR1,
                             gpr::optim::SecantHessianMethod::Bofill}) {
        SCOPED_TRACE(static_cast<int>(method));
        {
            gpr::optim::SecantHessian secant(method);
            ASSERT_FALSE(secant.observe(Eigen::VectorXd::Constant(1, -big),
                                        Eigen::VectorXd::Zero(1)));
            EXPECT_FALSE(secant.observe(Eigen::VectorXd::Constant(1, big),
                                        Eigen::VectorXd::Zero(1)))
                << "the step overflows";
            EXPECT_FALSE(secant.available());
            EXPECT_DOUBLE_EQ(secant.referencePosition()(0), -big);
        }
        {
            gpr::optim::SecantHessian secant(method);
            ASSERT_FALSE(secant.observe(Eigen::VectorXd::Zero(1),
                                        Eigen::VectorXd::Constant(1, -big)));
            EXPECT_FALSE(secant.observe(Eigen::VectorXd::Ones(1),
                                        Eigen::VectorXd::Constant(1, big)))
                << "the gradient change overflows";
            EXPECT_FALSE(secant.available());
        }
    }
}

TEST(SecantHessianTest, ProductsThatOverflowAreRefusedByEveryUpdate)
{
    const double large = 1.0e200;
    for (const auto method: {gpr::optim::SecantHessianMethod::BFGS,
                             gpr::optim::SecantHessianMethod::SR1,
                             gpr::optim::SecantHessianMethod::Bofill}) {
        SCOPED_TRACE(static_cast<int>(method));
        gpr::optim::SecantHessian secant(method);
        ASSERT_FALSE(
            secant.observe(Eigen::VectorXd::Zero(1), Eigen::VectorXd::Zero(1)));
        EXPECT_FALSE(secant.observe(Eigen::VectorXd::Constant(1, large),
                                    Eigen::VectorXd::Constant(1, large)))
            << "y.s and |s|^2 overflow";
        EXPECT_FALSE(secant.available());
        EXPECT_DOUBLE_EQ(secant.referencePosition()(0), 0.0);
    }
    Eigen::MatrixXd matrix = Eigen::MatrixXd::Identity(2, 2);
    matrix(0, 0) = std::numeric_limits<double>::infinity();
    for (const auto method: {gpr::optim::SecantHessianMethod::BFGS,
                             gpr::optim::SecantHessianMethod::SR1,
                             gpr::optim::SecantHessianMethod::Bofill}) {
        Eigen::MatrixXd copy = matrix;
        EXPECT_FALSE(gpr::optim::SecantHessian::update(
            copy, method, Eigen::Vector2d(1.0, 0.0),
            Eigen::Vector2d(1.0, 0.0)));
        Eigen::MatrixXd finite = Eigen::MatrixXd::Identity(2, 2);
        EXPECT_FALSE(gpr::optim::SecantHessian::update(
            finite, method,
            Eigen::Vector2d(1.0, std::numeric_limits<double>::quiet_NaN()),
            Eigen::Vector2d(1.0, 0.0)));
        EXPECT_TRUE(finite.isIdentity(0.0))
            << "a refused update changes nothing";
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

// With every secant option off the minimizer is the one without the secant
// state, whatever the remaining secant fields hold. The runs below differ
// only in those fields; a field that leaked into a disabled run would show in
// the counters or in the trajectory, which the same configuration with an
// option on does change.
TEST(GPMinimizerTest, DisabledSecantOptionsNeverReachTheMinimizer)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 3.0, 0.0, 0.0;
    gpr::optim::MinimizationConfig baseline;
    baseline.max_iter = 2;
    baseline.max_oracle_calls = 6;
    baseline.gp_train_iter = 5;
    baseline.n_initial_perturb = 1;
    baseline.verbose = false;
    ASSERT_FALSE(baseline.secant.enabled());

    auto perturbed = baseline;
    perturbed.secant.method = gpr::optim::SecantHessianMethod::SR1;
    perturbed.secant.consistency_relative_tolerance = 1.0e-12;
    perturbed.secant.finite_difference_step = 0.5;
    ASSERT_FALSE(perturbed.secant.enabled());

    auto enabled = baseline;
    enabled.secant.method = gpr::optim::SecantHessianMethod::BFGS;
    enabled.secant.seed_curvature = true;
    ASSERT_TRUE(enabled.secant.enabled());

    const auto first = gpr::optim::gp_minimize(harmonic_oracle, x_init,
                                               pairConfiguration(), baseline);
    const auto second = gpr::optim::gp_minimize(harmonic_oracle, x_init,
                                                pairConfiguration(), perturbed);
    const auto control = gpr::optim::gp_minimize(harmonic_oracle, x_init,
                                                 pairConfiguration(), enabled);

    for (const auto* run: {&first, &second}) {
        EXPECT_EQ(run->secant_pairs, 0);
        EXPECT_EQ(run->secant_update_failures, 0);
        EXPECT_EQ(run->finite_difference_hvp_calls, 0);
        EXPECT_EQ(run->secant_curvature_seed_steps, 0);
        EXPECT_TRUE(std::isnan(run->last_secant_relative_error));
    }
    EXPECT_EQ(first.oracle_calls, second.oracle_calls);
    EXPECT_EQ(first.total_iterations, second.total_iterations);
    EXPECT_EQ(first.e_final, second.e_final);
    EXPECT_TRUE((first.x_final.array() == second.x_final.array()).all());
    EXPECT_TRUE((first.g_final.array() == second.g_final.array()).all());
    EXPECT_EQ(first.energy_trajectory, second.energy_trajectory);

    EXPECT_GE(control.secant_pairs, 1)
        << "the control run must register the secant it enables";
    EXPECT_GE(control.secant_curvature_seed_steps, 1);
    EXPECT_TRUE(!(control.x_final.array() == first.x_final.array()).all() ||
                control.energy_trajectory != first.energy_trajectory)
        << "the option under test changes this trajectory";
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

TEST(GPMinimizerTest, QuadraticPriorMeanIsResidualizedAndRestored)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 3.0, 0.0, 0.0;
    gpr::optim::MinimizationConfig config;
    config.max_iter = 2;
    config.max_oracle_calls = 8;
    config.gp_train_iter = 5;
    config.n_initial_perturb = 1;
    config.verbose = false;
    config.secant.method = gpr::optim::SecantHessianMethod::BFGS;
    config.secant.quadratic_prior_mean = true;
    config.secant.consistency_check = true;
    config.secant.consistency_relative_tolerance = 1.0e-8;

    const auto result = gpr::optim::gp_minimize(harmonic_oracle, x_init,
                                                pairConfiguration(), config);

    EXPECT_GE(result.secant_pairs, 1);
    EXPECT_EQ(result.secant_update_failures, 0);
    EXPECT_TRUE(std::isfinite(result.e_final));
    EXPECT_TRUE(result.g_final.allFinite());
    ASSERT_FALSE(result.energy_trajectory.empty());
    EXPECT_TRUE(std::isfinite(result.last_secant_relative_error));
    EXPECT_LE(result.last_secant_relative_error,
              config.secant.consistency_relative_tolerance);
    EXPECT_EQ(result.finite_difference_hvp_calls, 0)
        << "the restored quadratic action must not be counted twice";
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
