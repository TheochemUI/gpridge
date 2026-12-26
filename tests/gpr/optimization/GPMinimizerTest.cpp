// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../../gpr/ml/GaussianProcessRegression.h"
#include "../../../gpr/optimization/GPMinimizer.h"
#include "../../../gpr/optimization/RgminStep.h"
#include "../../../gpr/optimization/SecantCurvature.h"
#include "../../../gpr/optimization/SecantHessian.h"
#include "../../../gpr/potentials/AnalyticalPotentials.h"
#include "../../../managers/io/GpState.h"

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

TEST(GPMinimizerTest, SeededStartIsNotAnOracleCall)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 3.0, 0.0, 0.0;
    gpr::AtomsConfiguration atoms_config;
    atoms_config.atoms_mov.type.resize(1, 2);
    atoms_config.atoms_mov.type.setConstant(0);
    atoms_config.pairtype.resize(1, 1);
    atoms_config.pairtype(0, 0) = 0;
    atoms_config.n_pt = 1;

    gpr::optim::MinimizationConfig config;
    config.max_iter = 0;
    config.n_initial_perturb = 0;
    config.verbose = false;
    const auto cold =
        gpr::optim::gp_minimize(harmonic_oracle, x_init, atoms_config, config);
    EXPECT_EQ(cold.oracle_calls, 1);
    EXPECT_EQ(cold.prior_observations, 0);

    gpr::Observation seed;
    seed.R.resize(1, 6);
    seed.R.row(0) = x_init.transpose();
    seed.E.resize(1, 1);
    seed.E(0, 0) = cold.e_final;
    seed.G.resize(1, 6);
    seed.G.row(0) = cold.g_final.transpose();
    const auto warm = gpr::optim::gp_minimize(
        harmonic_oracle, x_init, atoms_config, config, nullptr, &seed);
    EXPECT_EQ(warm.oracle_calls, 0);
    EXPECT_EQ(warm.prior_observations, 1);
    EXPECT_EQ(warm.e_final, cold.e_final);
    EXPECT_EQ(warm.g_final, cold.g_final);
    // energy_trajectory is this run's oracle energies. A prior row at the
    // start is not a call, so the list stays empty when nothing is measured.
    EXPECT_EQ(cold.energy_trajectory.size(),
              static_cast<std::size_t>(cold.oracle_calls));
    EXPECT_EQ(warm.energy_trajectory.size(),
              static_cast<std::size_t>(warm.oracle_calls));
}

TEST(GPMinimizerTest, MismatchedKernelWarnsAndKeepsSeedRows)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.2, 0.0, 0.0, 1.4, 0.0, 0.0;
    const auto atoms = pairConfiguration();
    gpr::io::TrainedGpState state;
    state.observations.R.resize(1, 6);
    state.observations.R.row(0) = x_init.transpose();
    state.observations.E.resize(1, 1);
    state.observations.E(0, 0) = 1.0;
    state.observations.G.resize(1, 6);
    state.observations.G.setConstant(0.2);
    state.has_pair_kernel = true;
    state.kernel_text = "not-a-kernel\n";

    gpr::optim::MinimizationConfig config;
    config.max_iter = 1;
    config.n_initial_perturb = 0;
    config.verbose = false;
    config.max_oracle_calls = 3;

    std::stringstream captured;
    std::streambuf* previous = std::cerr.rdbuf(captured.rdbuf());
    gpr::optim::MinimizationResult result;
    try {
        result = gpr::optim::gp_minimize(harmonic_oracle, x_init, atoms, config,
                                         nullptr, nullptr, &state);
    } catch (...) {
        std::cerr.rdbuf(previous);
        throw;
    }
    std::cerr.rdbuf(previous);
    EXPECT_NE(captured.str().find("saved GP kernel does not match"),
              std::string::npos)
        << captured.str();
    EXPECT_EQ(result.prior_observations, 1);
}

TEST(GPMinimizerTest, ConstructConfig)
{
    gpr::optim::MinimizationConfig config;
    EXPECT_EQ(config.max_iter, 500);
    EXPECT_EQ(gpr::optim::MinimizationConfig::kDefaultMaxInnerSteps, 200);
    EXPECT_EQ(config.max_inner_steps, 200);
    EXPECT_EQ(config.n_initial_perturb, 4);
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

TEST(SecantHessianTest, ConcurrentBofillCallsShareOnlyTheLinkedAbi)
{
    using namespace gpr::optim;
    std::vector<std::future<void>> runs;
    for (int i = 1; i <= 4; ++i) {
        runs.emplace_back(std::async(std::launch::async, [i] {
            const std::string path(64 * i, 'x');
            const Eigen::Vector2d step(1, 0), change(i + 1, i);
            for (int repeat = 0; repeat < 32; ++repeat) {
                setBofillRgsaddleLibrary(repeat % 2 ? path.c_str() : nullptr);
                Eigen::MatrixXd h = Eigen::MatrixXd::Identity(2, 2);
                ASSERT_TRUE(SecantHessian::update(
                    h, SecantHessianMethod::Bofill, step, change));
                EXPECT_TRUE((h * step).isApprox(change, 1e-14));
                EXPECT_TRUE(h.isApprox(h.transpose(), 1e-14));
            }
        }));
    }
    for (auto& run: runs)
        run.get();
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

// SR1's 1e-12 floor is absolute. Above it, this saddle's negative mode
// still resolves when the Hessian and the gradient share a scale. At the
// floor, |δ·s| does not clear 1e-12, the pair is not stored, and there is
// no seed. 807abdcc accepted that pair: its check was sqrt(eps), not 1e-12.
TEST(SecantCurvatureTest, NegativeModeResolutionClearsTheAbsoluteFloor)
{
    for (const double unit: {1.0e-6, 1.0, 1.0e6, 1.0e12}) {
        SCOPED_TRACE(unit);
        const Eigen::Matrix2d exact = unit * kSkewSaddle;
        const gpr::optim::SecantHessian secant =
            secantMeasuredOn(gpr::optim::SecantHessianMethod::SR1, exact,
                             {Eigen::Vector2d(1.0, 0.0)});
        const auto seed =
            gpr::optim::secantSeedDirection(secant, Eigen::Vector2d(0.3, 0.9));
        EXPECT_EQ(seed.status, gpr::optim::SecantSeedStatus::Seeded);
    }

    gpr::optim::SecantHessian skipped(gpr::optim::SecantHessianMethod::SR1);
    const Eigen::Matrix2d at_floor = 1.0e-12 * kSkewSaddle;
    Eigen::Vector2d position = Eigen::Vector2d::Zero();
    EXPECT_FALSE(skipped.observe(position, at_floor * position));
    position += Eigen::Vector2d(1.0, 0.0);
    EXPECT_FALSE(skipped.observe(position, at_floor * position));
    EXPECT_EQ(skipped.pairs(), 0u);
    const auto refused =
        gpr::optim::secantSeedDirection(skipped, Eigen::Vector2d(0.3, 0.9));
    EXPECT_EQ(refused.status, gpr::optim::SecantSeedStatus::NoAcceptedPair);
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
// its step (accepted by BFGS at unit scale, because y·s clears 1e-12, and
// refused when a smaller length drops that product to the floor), a pair on
// a repeated relation, and a pair along a falling gradient.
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

// `rgmin_bfgs_hessian_update` refuses a pair unless both y·s and
// |sᵀ B s| exceed 1e-12. That floor is absolute, so a BFGS accept/refuse
// decision changes when length and gradient units change. SR1 uses
// `rgmin_sr1_hessian_update`, whose 1e-12 floor is absolute too, so it is
// not in DecisionsAndEstimateDoNotDependOnTheUnits. Bofill keeps a
// relative resolution and stays in that test.
TEST(SecantHessianTest, BfgsFollowsRgminAbsoluteCurvature)
{
    const SecantTrace trace = skewTrace();
    gpr::optim::SecantHessian reference(gpr::optim::SecantHessianMethod::BFGS);
    const std::vector<bool> unit = decisionsOn(reference, trace, 1.0, 1.0);
    EXPECT_EQ(unit, (std::vector<bool>{false, true, true, true, true, false}));
    EXPECT_EQ(reference.pairs(), 4u);

    gpr::optim::SecantHessian tiny(gpr::optim::SecantHessianMethod::BFGS);
    EXPECT_EQ(decisionsOn(tiny, trace, 1.0e-8, 1.0e-8),
              (std::vector<bool>{false, false, false, false, false, false}));
    EXPECT_EQ(tiny.pairs(), 0u);

    // The third step is the near-orthogonal pair. At unit scale its y·s
    // clears 1e-12; shrinking the length by 1e-8 drops it under the floor
    // while the other positive pairs stay above it.
    gpr::optim::SecantHessian scaled(gpr::optim::SecantHessianMethod::BFGS);
    EXPECT_EQ(decisionsOn(scaled, trace, 1.0e-8, 1.0),
              (std::vector<bool>{false, true, true, false, true, false}));
    EXPECT_EQ(scaled.pairs(), 3u);
}

#if defined(USE_RGMIN) && \
    (defined(GPR_RGMIN_BFGS_HESSIAN) || defined(GPR_RGMIN_SR1_HESSIAN))
#include <rgmin.h>

// The header's ABI determines the status for a curvature-floor refusal.
#if RGMIN_ABI_VERSION_MINOR >= 77
constexpr auto kRgminCurvatureRefused = RGMIN_HESSIAN_CURVATURE_REFUSED;
#else
constexpr auto kRgminCurvatureRefused = RGMIN_HESSIAN_UPDATE_SKIPPED;
#endif
#endif

#if defined(USE_RGMIN) && defined(GPR_RGMIN_BFGS_HESSIAN)
// Length-16 identity. ndarray's dot of this pair is just above 1e-12 and
// vecops::dot, the dot bfgs_hessian_update uses, is just below it.
// |sᵀ B s| on the identity is far above the floor. A wrapper that trusts
// the other dot returns success and leaves every entry in place.
void bfgsStraddle(Eigen::VectorXd& step, Eigen::VectorXd& gradient_change)
{
    const double steps[16] = {
        1.2666071617557888,    -1.2273154119774317,  -0.25422040745140828,
        0.16198389993436857,   0.080073837284246441, -0.91689509147767145,
        -1.5809343524244004,   1.1766259498660667,   1.5101401275288513,
        -1.6811348739361129,   0.53866885792586849,  -0.58613578866463945,
        -0.099179476815597134, -0.35257634722775855, -0.86236742680583056,
        -1.4561600068711686};
    const double gradients[16] = {
        -3.8125764727680329e-11, -1.2702971140291139e-11,
        1.8225484715049342e-11,  1.3450498669497001e-11,
        -3.7868516438524823e-11, -2.0425911112519662e-11,
        3.8401148207888616e-11,  -3.3813772384736367e-12,
        -3.2436727243091721e-12, -2.3830360710920585e-11,
        -2.2943361250250972e-11, -2.0000044139832496e-11,
        4.6607778477876221e-12,  -2.9726530498577153e-11,
        -3.0209982174976217e-11, -9.9908460848721265e-12};
    step.resize(16);
    gradient_change.resize(16);
    for (int i = 0; i < 16; ++i) {
        step[i] = steps[i];
        gradient_change[i] = gradients[i];
    }
}

TEST(SecantHessianTest, BfgsStraddleRefusesCurvatureAndDoesNotWrite)
{
    Eigen::VectorXd step, gradient_change;
    bfgsStraddle(step, gradient_change);
    std::vector<double> hessian(256, 0.0);
    for (int i = 0; i < 16; ++i)
        hessian[static_cast<std::size_t>(i * 16 + i)] = 1.0;
    const std::vector<double> before = hessian;
    EXPECT_EQ(rgmin_bfgs_hessian_update(16, hessian.data(), step.data(),
                                        gradient_change.data()),
              kRgminCurvatureRefused);
    EXPECT_EQ(hessian, before);

    Eigen::MatrixXd matrix = Eigen::MatrixXd::Identity(16, 16);
    EXPECT_FALSE(gpr::optim::SecantHessian::update(
        matrix, gpr::optim::SecantHessianMethod::BFGS, step, gradient_change));
    EXPECT_TRUE(matrix.isIdentity(0.0));
}

TEST(SecantHessianTest, BfgsSkippedPairDoesNotAdvanceTheReference)
{
    Eigen::VectorXd step, gradient_change;
    bfgsStraddle(step, gradient_change);
    gpr::optim::SecantHessian secant(gpr::optim::SecantHessianMethod::BFGS);
    const Eigen::VectorXd origin = Eigen::VectorXd::Zero(16);
    ASSERT_FALSE(secant.observe(origin, origin));
    // The library skips this pair. The reference stays on the first
    // geometry and the pair is not counted.
    EXPECT_FALSE(secant.observe(step, gradient_change));
    EXPECT_EQ(secant.pairs(), 0u);
    EXPECT_TRUE(secant.referencePosition().isApprox(origin, 0.0));
}
#endif

// The local SR1 check on 807abdcc accepts a parallel pair whose |δᵀs| is
// 5e-13, because that product clears sqrt(eps) ‖δ‖ ‖s‖. rgmin skips it:
// |δᵀs| <= 1e-12. The same library writes a pair whose cosine sits between
// 1e-8 and sqrt(eps); the local check refuses that pair.
TEST(SecantHessianTest, Sr1FollowsRgminSkip)
{
    Eigen::MatrixXd matrix = Eigen::MatrixXd::Identity(2, 2);
    const Eigen::Vector2d step(1.0, 0.0);
    const Eigen::Vector2d below_floor(1.0 + 5.0e-13, 0.0);
    const Eigen::MatrixXd before = matrix;
    EXPECT_FALSE(gpr::optim::SecantHessian::update(
        matrix, gpr::optim::SecantHessianMethod::SR1, step, below_floor));
    EXPECT_TRUE(matrix.isApprox(before, 0.0));

    // The first stored SR1 matrix is zero, so the absolute floor is on
    // y·s itself. 1e-13 is under 1e-12 and above the old sqrt(eps) check.
    gpr::optim::SecantHessian secant(gpr::optim::SecantHessianMethod::SR1);
    const Eigen::Vector2d origin = Eigen::Vector2d::Zero();
    ASSERT_FALSE(secant.observe(origin, origin));
    EXPECT_FALSE(secant.observe(step, Eigen::Vector2d(1.0e-13, 0.0)));
    EXPECT_EQ(secant.pairs(), 0u);
    EXPECT_TRUE(secant.referencePosition().isApprox(origin, 0.0));

    Eigen::MatrixXd written = Eigen::MatrixXd::Zero(2, 2);
    const Eigen::Vector2d wide_step(1.0, 0.0);
    const Eigen::Vector2d between(1.2e-8, 1.0);
    EXPECT_TRUE(gpr::optim::SecantHessian::update(
        written, gpr::optim::SecantHessianMethod::SR1, wide_step, between));
    EXPECT_FALSE(written.isZero(0.0));

    Eigen::MatrixXd orthogonal = Eigen::MatrixXd::Zero(2, 2);
    const Eigen::Vector2d nearly(1.0e-9, 1.0);
    EXPECT_FALSE(gpr::optim::SecantHessian::update(
        orthogonal, gpr::optim::SecantHessianMethod::SR1, wide_step, nearly));
    EXPECT_TRUE(orthogonal.isZero(0.0));
}

#if defined(USE_RGMIN) && defined(GPR_RGMIN_SR1_HESSIAN)
TEST(SecantHessianTest, Sr1AbsoluteFloorRefusesCurvatureAndDoesNotWrite)
{
    std::vector<double> hessian(4, 0.0);
    hessian[0] = 1.0;
    hessian[3] = 1.0;
    const double step[2] = {1.0, 0.0};
    const double gradient[2] = {1.0 + 5.0e-13, 0.0};
    const std::vector<double> before = hessian;
    EXPECT_EQ(rgmin_sr1_hessian_update(2, hessian.data(), step, gradient),
              kRgminCurvatureRefused);
    EXPECT_EQ(hessian, before);
}
#endif

TEST(SecantHessianTest, DecisionsAndEstimateDoNotDependOnTheUnits)
{
    const SecantTrace trace = skewTrace();
    for (const auto method: {gpr::optim::SecantHessianMethod::Bofill}) {
        SCOPED_TRACE(static_cast<int>(method));
        gpr::optim::SecantHessian reference(method);
        const std::vector<bool> expected =
            decisionsOn(reference, trace, 1.0, 1.0);
        ASSERT_GT(reference.pairs(), 0u);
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
    EXPECT_EQ(result.secant_curvature_seed_refusals, 0);
    EXPECT_EQ(result.last_secant_seed_status,
              gpr::optim::SecantSeedStatus::Seeded);
}

// The consistency probe is an oracle evaluation like any other: the policy
// sees its distance to the training rows, the search continues from it when
// it is the best point, and a gradient below conv_tol ends the search there.
TEST(GPMinimizerTest, ConsistencyProbeIsMeasuredLikeAnyOracleCall)
{
    constexpr double kStep = 0.0137;
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 3.0, 0.0, 0.0;
    std::vector<Eigen::VectorXd> calls;
    int probe_call = 0;
    const auto oracle =
        [&](const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        const bool probe =
            !calls.empty() &&
            std::abs((x - calls.back()).norm() - kStep) < 1.0e-12;
        calls.push_back(x);
        if (probe) {
            probe_call = static_cast<int>(calls.size());
            return {-10.0, Eigen::VectorXd::Zero(x.size())};
        }
        return harmonic_oracle(x);
    };
    struct ProbeRecorder : gpr::policy::DefaultTrainingPolicy {
        mutable std::vector<double> exit_distances;
        mutable std::vector<bool> exit_within_trust;
        bool should_call_oracle(
            const gpr::policy::SearchState& state) const override
        {
            if (state.role == gpr::policy::OracleRole::TrustExit) {
                exit_distances.push_back(state.distance_to_training);
                exit_within_trust.push_back(state.within_trust);
            }
            return true;
        }
    } recorder;

    gpr::optim::MinimizationConfig config;
    config.max_iter = 3;
    config.max_oracle_calls = 8;
    config.gp_train_iter = 5;
    config.n_initial_perturb = 1;
    config.conv_tol = 1.0e-3;
    config.verbose = false;
    config.secant.method = gpr::optim::SecantHessianMethod::BFGS;
    config.secant.consistency_check = true;
    config.secant.consistency_relative_tolerance = 0.0;
    config.secant.finite_difference_step = kStep;

    const auto result = gpr::optim::gp_minimize(
        oracle, x_init, pairConfiguration(), config, &recorder);

    ASSERT_EQ(result.finite_difference_hvp_calls, 1);
    ASSERT_GT(probe_call, 0);
    ASSERT_FALSE(recorder.exit_distances.empty());
    EXPECT_LT(recorder.exit_distances.front(), kStep)
        << "the policy sees the distance to the nearest training row, not "
           "the probe length";
    EXPECT_TRUE(recorder.exit_within_trust.front());
    EXPECT_TRUE(result.converged);
    EXPECT_EQ(result.oracle_calls, probe_call);
    EXPECT_EQ(result.e_final, -10.0);
    EXPECT_TRUE(
        (result.x_final.array() == calls[probe_call - 1].array()).all());
}

TEST(GPMinimizerTest, SecantNewtonFactorRefusesWhatItCannotSolve)
{
    const auto observe = [](gpr::optim::SecantHessian& secant,
                            const Eigen::MatrixXd& hessian,
                            const std::vector<Eigen::VectorXd>& points) {
        for (const Eigen::VectorXd& x: points)
            (void)secant.observe(x, hessian * x, 0.5 * x.dot(hessian * x));
    };
    const std::vector<Eigen::VectorXd> points = {Eigen::Vector2d(0.0, 0.0),
                                                 Eigen::Vector2d(0.3, 0.0),
                                                 Eigen::Vector2d(0.3, 0.2)};

    gpr::optim::SecantHessian none(gpr::optim::SecantHessianMethod::BFGS);
    EXPECT_EQ(gpr::optim::secantNewtonFactor(none).status,
              gpr::optim::SecantSeedStatus::NoAcceptedPair);

    const Eigen::Matrix2d convex = Eigen::Vector2d(2.0, 0.5).asDiagonal();
    gpr::optim::SecantHessian bfgs(gpr::optim::SecantHessianMethod::BFGS);
    observe(bfgs, convex, points);
    const gpr::optim::SecantNewtonFactor solved =
        gpr::optim::secantNewtonFactor(bfgs);
    ASSERT_EQ(solved.status, gpr::optim::SecantSeedStatus::Seeded);
    const Eigen::Vector2d g(1.0, -1.0);
    EXPECT_TRUE(solved.factor.solve(g).isApprox(convex.inverse() * g, 1e-12));

    const Eigen::Matrix2d saddle = Eigen::Vector2d(2.0, -0.5).asDiagonal();
    gpr::optim::SecantHessian sr1(gpr::optim::SecantHessianMethod::SR1);
    observe(sr1, saddle, points);
    ASSERT_TRUE(sr1.available());
    gpr::optim::SecantNewtonFactor refused;
    EXPECT_NO_THROW(refused = gpr::optim::secantNewtonFactor(sr1));
    EXPECT_EQ(refused.status,
              gpr::optim::SecantSeedStatus::NotPositiveDefinite);

    const Eigen::Matrix2d stiff = Eigen::Vector2d(1.0, 1.0e-10).asDiagonal();
    gpr::optim::SecantHessian unresolved(gpr::optim::SecantHessianMethod::BFGS);
    observe(unresolved, stiff, points);
    ASSERT_TRUE(unresolved.available());
    EXPECT_EQ(gpr::optim::secantNewtonFactor(unresolved).status,
              gpr::optim::SecantSeedStatus::NotPositiveDefinite)
        << "an eigenvalue below the resolution of the largest is not "
           "positive curvature";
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

// A non-finite oracle energy drops the reference energy of an accepted pair.
// Installing the quadratic mean from that pair must fail in the open, not by
// an unguarded referenceEnergy() call and not by keeping the previous energy.
TEST(GPMinimizerTest, QuadraticPriorMeanRefusesANonFiniteOracleEnergy)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 3.0, 0.0, 0.0;
    int calls = 0;
    const auto oracle =
        [&](const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        ++calls;
        auto measured = harmonic_oracle(x);
        if (calls >= 2)
            measured.first = std::numeric_limits<double>::quiet_NaN();
        return measured;
    };
    gpr::optim::MinimizationConfig config;
    config.max_iter = 1;
    config.max_oracle_calls = 6;
    config.gp_train_iter = 1;
    config.n_initial_perturb = 1;
    config.perturb_scale = 0.2;
    config.verbose = false;
    config.seed = 42;
    config.secant.method = gpr::optim::SecantHessianMethod::BFGS;
    config.secant.quadratic_prior_mean = true;

    try {
        (void)gpr::optim::gp_minimize(oracle, x_init, pairConfiguration(),
                                      config);
        FAIL() << "a non-finite reference energy installed a quadratic mean";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("finite oracle energy"),
                  std::string::npos)
            << error.what();
    }
    EXPECT_GE(calls, 2);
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

TEST(GPMinimizerTest, SixCoordinateQuadraticConvergesWithinThreeOracleCalls)
{
    Eigen::VectorXd target(6);
    target << -0.03, 0.0, 0.0, 1.03, 0.0, 0.0;
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    const auto quadratic =
        [&target](
            const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        const Eigen::VectorXd d = x - target;
        return {0.5 * d.squaredNorm(), d};
    };
    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.n_initial_perturb = 0;

    const auto result =
        gpr::optim::gp_minimize(quadratic, x_init, pairConfiguration(), config);

    expectOracleResult(result, quadratic, config.conv_tol);
    EXPECT_TRUE(result.converged);
    EXPECT_LE(result.oracle_calls, 3);
}

TEST(GPMinimizerTest, LjClusterRetrainsAtMostPostDesignOracleCalls)
{
    gpr::AtomsConfiguration atoms_config;
    atoms_config.atoms_mov.type.resize(1, 3);
    atoms_config.atoms_mov.type.setConstant(0);
    atoms_config.pairtype.resize(1, 1);
    atoms_config.pairtype(0, 0) = 0;
    atoms_config.n_pt = 1;

    Eigen::VectorXd x_init(9);
    x_init << 0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.6, 1.05, 0.0;

    struct CountingPolicy : gpr::policy::DefaultTrainingPolicy {
        mutable int retrains = 0;
        bool should_retrain_hyperparameters(
            const gpr::policy::SearchState& state) const override
        {
            const bool answer =
                DefaultTrainingPolicy::should_retrain_hyperparameters(state);
            if (answer) ++retrains;
            return answer;
        }
    } counter;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;

    const auto result =
        gpr::optim::gp_minimize(ljPair, x_init, atoms_config, config, &counter);

    const int design_calls = 1 + config.n_initial_perturb;
    expectOracleResult(result, ljPair, config.conv_tol);
    EXPECT_TRUE(result.converged);
    EXPECT_LE(counter.retrains, result.oracle_calls - design_calls);
}

TEST(GPMinimizerTest, MaxTrainingPointsAndFpsHistoryAreHonoured)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;

    struct InspectingPolicy : gpr::policy::DefaultTrainingPolicy {
        mutable int max_seen_training_size = 0;
        mutable int seen_fps_history = -1;
        bool should_retrain_hyperparameters(
            const gpr::policy::SearchState& state) const override
        {
            max_seen_training_size =
                std::max(max_seen_training_size, state.training_size);
            if (state.gp != nullptr) {
                seen_fps_history = state.gp->getOptimizationSubsetHistory();
            }
            return DefaultTrainingPolicy::should_retrain_hyperparameters(state);
        }
    } inspector;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.n_initial_perturb = 3;
    config.max_training_points = 2;
    config.fps_history = 2;

    const auto result = gpr::optim::gp_minimize(
        ljPair, x_init, pairConfiguration(), config, &inspector);

    expectOracleResult(result, ljPair, config.conv_tol);
    EXPECT_GT(inspector.max_seen_training_size, 0);
    EXPECT_LE(inspector.max_seen_training_size, config.max_training_points);
    EXPECT_EQ(inspector.seen_fps_history, config.fps_history);
}

TEST(GPMinimizerTest, NeverRetrainPolicyLeavesHyperparameterRefitsAtZero)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;

    struct NeverRetrainPolicy : gpr::policy::DefaultTrainingPolicy {
        mutable int retrain_queries = 0;
        mutable int max_seen_refits = 0;
        bool should_retrain_hyperparameters(
            const gpr::policy::SearchState& state) const override
        {
            ++retrain_queries;
            max_seen_refits =
                std::max(max_seen_refits, state.hyperparameter_refits);
            return false;
        }
        bool should_call_oracle(
            const gpr::policy::SearchState& state) const override
        {
            max_seen_refits =
                std::max(max_seen_refits, state.hyperparameter_refits);
            return DefaultTrainingPolicy::should_call_oracle(state);
        }
    } policy;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.n_initial_perturb = 0;
    config.max_oracle_calls = 6;

    const auto result = gpr::optim::gp_minimize(
        ljPair, x_init, pairConfiguration(), config, &policy);

    expectOracleResult(result, ljPair, config.conv_tol);
    EXPECT_GE(policy.retrain_queries, 2);
    EXPECT_EQ(policy.max_seen_refits, 0);
}

TEST(
    GPMinimizerTest,
    NearCoincidentOppositeGradientsRequireExactOracleMatchAndDoNotConvergeFromAveragedRow)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;

    int calls = 0;
    std::vector<std::tuple<Eigen::VectorXd, double, Eigen::VectorXd>>
        evaluations;
    const auto cancelling_pair =
        [&calls, &evaluations](
            const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        ++calls;
        Eigen::VectorXd g = Eigen::VectorXd::Zero(6);
        g(3) = (calls == 1) ? 1.0 : -1.0;
        const double energy = (calls == 1) ? 1.0 : (calls == 2 ? 0.5 : 2.0);
        evaluations.emplace_back(x, energy, g);
        return {energy, g};
    };

    struct RoleRecorder : gpr::policy::DefaultTrainingPolicy {
        mutable int convergence_checks = 0;
        bool should_call_oracle(
            const gpr::policy::SearchState& state) const override
        {
            if (state.role == gpr::policy::OracleRole::ConvergenceCheck) {
                ++convergence_checks;
            }
            return true;
        }
    } recorder;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.n_initial_perturb = 1;
    config.perturb_scale = 1.0e-7;
    config.max_iter = 1;
    config.max_oracle_calls = 3;

    const auto result = gpr::optim::gp_minimize(
        cancelling_pair, x_init, pairConfiguration(), config, &recorder);

    EXPECT_FALSE(result.converged);
    EXPECT_GE(recorder.convergence_checks, 1);
    EXPECT_EQ(result.oracle_calls, 3);
    EXPECT_EQ(result.e_final, 0.5);
    EXPECT_EQ(result.g_final(3), -1.0);
    bool matched_exact_eval = false;
    for (const auto& [x_eval, e_eval, g_eval]: evaluations) {
        if ((x_eval.array() == result.x_final.array()).all() &&
            e_eval == result.e_final &&
            (g_eval.array() == result.g_final.array()).all()) {
            matched_exact_eval = true;
            break;
        }
    }
    EXPECT_TRUE(matched_exact_eval);
}

TEST(GPMinimizerTest, UnmeasuredNearCoincidentPointTriggersConvergenceCheck)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;

    int calls = 0;
    std::vector<std::tuple<Eigen::VectorXd, double, Eigen::VectorXd>>
        evaluations;
    const auto cancelling_tiny_grad =
        [&calls, &evaluations](
            const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        ++calls;
        Eigen::VectorXd g = Eigen::VectorXd::Zero(6);
        double energy = 0.0;
        if (calls == 1) {
            energy = 1.0;
            g(3) = 5.0e-7;
        } else if (calls == 2) {
            energy = 2.0;
            g(3) = -5.0e-7;
        } else {
            energy = 0.25;
            g(3) = 0.0;
        }
        evaluations.emplace_back(x, energy, g);
        return {energy, g};
    };

    struct RoleRecorder : gpr::policy::DefaultTrainingPolicy {
        mutable int convergence_checks = 0;
        bool should_call_oracle(
            const gpr::policy::SearchState& state) const override
        {
            if (state.role == gpr::policy::OracleRole::ConvergenceCheck) {
                ++convergence_checks;
            }
            return true;
        }
    } recorder;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.n_initial_perturb = 1;
    config.perturb_scale = 1.0e-7;
    config.conv_tol = 1.0e-8;
    config.trust_radius = 0.1;
    config.max_move = 0.1;
    config.max_iter = 1;

    const auto result = gpr::optim::gp_minimize(
        cancelling_tiny_grad, x_init, pairConfiguration(), config, &recorder);

    EXPECT_TRUE(result.converged);
    EXPECT_GE(recorder.convergence_checks, 1);
    EXPECT_EQ(result.oracle_calls, 3);
    EXPECT_EQ(result.e_final, 0.25);
    EXPECT_EQ(result.g_final.norm(), 0.0);
    ASSERT_EQ(evaluations.size(), 3u);
    EXPECT_TRUE(
        (result.x_final.array() == std::get<0>(evaluations[2]).array()).all());
}

TEST(GPMinimizerTest, DeclinedAdmissionDoesNotReMeasureSamePoint)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;

    int calls = 0;
    std::vector<Eigen::VectorXd> queried;
    const auto high_exit_oracle =
        [&calls, &queried](
            const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        ++calls;
        queried.push_back(x);
        if (calls == 1) {
            return ljPair(x);
        }
        Eigen::VectorXd g = Eigen::VectorXd::Zero(6);
        g(3) = -10.0;
        return {10.0, g};
    };

    struct AdmitOnlyInitialPolicy : gpr::policy::DefaultTrainingPolicy {
        mutable int seen = 0;
        std::vector<int> select_training_points(
            const std::vector<gpr::policy::CandidatePoint>& candidates,
            const std::vector<Eigen::VectorXd>&) const override
        {
            ++seen;
            if (seen == 1 && !candidates.empty()) {
                return {0};
            }
            return {};
        }
    } policy;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.n_initial_perturb = 0;
    config.trust_radius = 0.015;
    config.max_move = 0.1;
    config.max_iter = 5;
    config.max_oracle_calls = 5;

    const auto result = gpr::optim::gp_minimize(
        high_exit_oracle, x_init, pairConfiguration(), config, &policy);

    EXPECT_FALSE(result.converged);
    EXPECT_EQ(result.oracle_calls, 2);
    ASSERT_EQ(queried.size(), 2u);
    EXPECT_FALSE((queried[0].array() == queried[1].array()).all());
    EXPECT_TRUE((result.x_final.array() == x_init.array()).all());
}

TEST(GPMinimizerTest, RetainedAwayTrustExitIsReadmittedWithoutOracleCall)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;

    struct Query {
        Eigen::VectorXd x;
        double energy;
    };
    std::vector<Query> queried;
    const auto high_exit_oracle =
        [&queried](
            const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        if (queried.size() < 2) {
            auto measured = ljPair(x);
            queried.push_back({x, measured.first});
            return measured;
        }
        Eigen::VectorXd g = Eigen::VectorXd::Zero(6);
        g(3) = -10.0;
        const double energy = 10.0 + static_cast<double>(queried.size());
        queried.push_back({x, energy});
        return {energy, g};
    };

    // Keeps only the two initial-design rows and freezes the hyperparameters
    // after the first fit, so every trust exit is dropped again and the
    // surrogate proposes the same exit until the record is reused.
    struct DropTrustExitsPolicy : gpr::policy::DefaultTrainingPolicy {
        mutable std::vector<gpr::policy::CandidatePoint> selected;
        mutable int retain_calls = 0;
        std::vector<int> select_training_points(
            const std::vector<gpr::policy::CandidatePoint>& candidates,
            const std::vector<Eigen::VectorXd>& current) const override
        {
            selected.insert(selected.end(), candidates.begin(),
                            candidates.end());
            return DefaultTrainingPolicy::select_training_points(candidates,
                                                                 current);
        }
        std::vector<int> retain_training_rows(
            const std::vector<Eigen::VectorXd>& rows) const override
        {
            ++retain_calls;
            const int keep = std::min<int>(2, static_cast<int>(rows.size()));
            std::vector<int> indices(static_cast<std::size_t>(keep));
            for (int i = 0; i < keep; ++i)
                indices[static_cast<std::size_t>(i)] = i;
            return indices;
        }
        bool should_retrain_hyperparameters(
            const gpr::policy::SearchState& state) const override
        {
            return state.hyperparameter_refits == 0 &&
                   state.engine_would_retrain;
        }
    } policy;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.n_initial_perturb = 1;
    config.trust_radius = 0.015;
    config.max_move = 0.1;
    config.max_iter = 6;
    config.max_oracle_calls = 8;

    const auto result = gpr::optim::gp_minimize(
        high_exit_oracle, x_init, pairConfiguration(), config, &policy);

    EXPECT_FALSE(result.converged);
    EXPECT_EQ(result.oracle_calls, static_cast<int>(queried.size()));
    for (std::size_t i = 0; i < queried.size(); ++i) {
        for (std::size_t j = i + 1; j < queried.size(); ++j) {
            EXPECT_FALSE((queried[i].x.array() == queried[j].x.array()).all())
                << "oracle queried twice at one point: " << i << ", " << j;
        }
    }

    int readmitted = 0;
    for (std::size_t c = 0; c < policy.selected.size(); ++c) {
        const auto& candidate = policy.selected[c];
        int earlier = 0;
        for (std::size_t p = 0; p < c; ++p) {
            if ((policy.selected[p].positions.array() ==
                 candidate.positions.array())
                    .all()) {
                ++earlier;
            }
        }
        if (earlier == 0) continue;
        ++readmitted;
        const auto measured =
            std::find_if(queried.begin(), queried.end(), [&](const Query& q) {
                return (q.x.array() == candidate.positions.array()).all();
            });
        ASSERT_NE(measured, queried.end());
        EXPECT_EQ(candidate.energy, measured->energy);
    }
    EXPECT_GE(readmitted, 1);
    const int trust_exit_selections =
        static_cast<int>(policy.selected.size()) - 2;
    EXPECT_EQ(policy.retain_calls, 1 + trust_exit_selections);
    EXPECT_EQ(result.energy_trajectory.size(), queried.size());
    EXPECT_TRUE((result.x_final.array() == queried[0].x.array()).all() ||
                (result.x_final.array() == queried[1].x.array()).all());
}

TEST(GPMinimizerTest,
     SurrogateOvershootAndRejectedOracleResetStepperAndConvergeQuickly)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;

    for (double tol: {1.0e-2, 5.0e-3, 1.0e-3}) {
        gpr::optim::MinimizationConfig config;
        config.conv_tol = tol;
        config.verbose = false;
        config.n_initial_perturb = 0;
        const auto result = gpr::optim::gp_minimize(
            ljPair, x_init, pairConfiguration(), config);
        expectOracleResult(result, ljPair, config.conv_tol);
        EXPECT_TRUE(result.converged);
        EXPECT_LE(result.oracle_calls, 6);
        EXPECT_GT(result.total_iterations, result.oracle_calls);
    }

    // Exercise both the surrogate overshoot branch (large trust_radius with
    // multi-point curvature) and the rejected-energy oracle rollback branch
    // (aggressive initial trust step into the repulsive wall).
    gpr::optim::MinimizationConfig aggressive;
    aggressive.verbose = false;
    aggressive.n_initial_perturb = 0;
    aggressive.trust_radius = 0.22;
    aggressive.max_move = 0.22;
    aggressive.conv_tol = 5.0e-3;
    const auto aggressive_res = gpr::optim::gp_minimize(
        ljPair, x_init, pairConfiguration(), aggressive);
    expectOracleResult(aggressive_res, ljPair, aggressive.conv_tol);
    EXPECT_TRUE(aggressive_res.converged);
}

TEST(GPMinimizerTest, NonFiniteJitterIsRejectedBeforeAStep)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.n_initial_perturb = 0;
    config.jitter_sigma2 = std::numeric_limits<double>::quiet_NaN();
    config.max_oracle_calls = 10;

    // NaN used to miss the positive-jitter test, so a Cholesky surrogate
    // minimised the jitter-free posterior. Model initialisation rejects it
    // before an oracle call or a step.
    try {
        gpr::optim::gp_minimize(ljPair, x_init, pairConfiguration(), config);
        FAIL() << "non-finite jitter was accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), "jitter_sigma2 must be finite");
    }
}

TEST(GPMinimizerTest, TrustRegionCrossingTruncatesToBoundaryAndClipsPerAtom)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;

    struct ExitInspector : gpr::policy::DefaultTrainingPolicy {
        mutable int exit_calls = 0;
        mutable double first_exit_dist = -1.0;
        mutable Eigen::VectorXd first_exit_pos;
        bool should_call_oracle(
            const gpr::policy::SearchState& state) const override
        {
            if (state.role == gpr::policy::OracleRole::TrustExit &&
                exit_calls == 0) {
                ++exit_calls;
                first_exit_dist = state.distance_to_training;
                first_exit_pos = Eigen::Map<const Eigen::VectorXd>(
                    state.positions, state.n_coords);
            }
            return true;
        }
    } inspector;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.n_initial_perturb = 0;
    config.trust_radius = 0.015;
    config.max_move = 0.25;
    config.max_iter = 1;

    const auto result = gpr::optim::gp_minimize(
        ljPair, x_init, pairConfiguration(), config, &inspector);

    EXPECT_EQ(inspector.exit_calls, 1);
    EXPECT_NEAR(inspector.first_exit_dist, config.trust_radius, 1.0e-6);
    ASSERT_EQ(inspector.first_exit_pos.size(), 6);
    const Eigen::VectorXd delta = inspector.first_exit_pos - x_init;
    const double atom_disp =
        std::max(delta.segment<3>(0).norm(), delta.segment<3>(3).norm());
    EXPECT_NEAR(atom_disp, config.trust_radius, 1.0e-6);
    EXPECT_LE(atom_disp, config.trust_radius + 1.0e-12);
    (void)result;
}

TEST(GPMinimizerTest, PerAtomMoveAndTrustBoundaryDoNotShrinkWithSqrtNAtoms)
{
    const auto make_replicated_config = [](int n_atoms) {
        gpr::AtomsConfiguration atoms_config;
        atoms_config.atoms_mov.type.resize(1, n_atoms);
        atoms_config.atoms_mov.type.setConstant(0);
        atoms_config.pairtype.resize(1, 1);
        atoms_config.pairtype(0, 0) = 0;
        atoms_config.n_pt = 1;
        return atoms_config;
    };

    const auto run_for_pairs = [&](int n_pairs) {
        const int n_atoms = 2 * n_pairs;
        Eigen::VectorXd x_init = Eigen::VectorXd::Zero(3 * n_atoms);
        for (int p = 0; p < n_pairs; ++p) {
            x_init(6 * p + 0) = 50.0 * static_cast<double>(p);
            x_init(6 * p + 3) = 50.0 * static_cast<double>(p) + 1.4;
        }
        const auto oracle = [n_pairs](const Eigen::VectorXd& x)
            -> std::pair<double, Eigen::VectorXd> {
            double total_e = 0.0;
            Eigen::VectorXd total_g = Eigen::VectorXd::Zero(x.size());
            for (int p = 0; p < n_pairs; ++p) {
                const auto [e_p, g_p] = ljPair(x.segment<6>(6 * p));
                total_e += e_p;
                total_g.segment<6>(6 * p) = g_p;
            }
            return {total_e, total_g};
        };

        struct FirstStepRecorder : gpr::policy::DefaultTrainingPolicy {
            mutable Eigen::VectorXd exit_pos;
            bool should_call_oracle(
                const gpr::policy::SearchState& state) const override
            {
                if (state.role == gpr::policy::OracleRole::TrustExit &&
                    exit_pos.size() == 0) {
                    exit_pos = Eigen::Map<const Eigen::VectorXd>(
                        state.positions, state.n_coords);
                }
                return true;
            }
        } rec;

        gpr::optim::MinimizationConfig config;
        config.verbose = false;
        config.n_initial_perturb = 0;
        config.trust_radius = 0.015;
        config.max_move = 0.08;
        config.max_iter = 1;

        (void)gpr::optim::gp_minimize(
            oracle, x_init, make_replicated_config(n_atoms), config, &rec);
        EXPECT_EQ(rec.exit_pos.size(), x_init.size());
        if (rec.exit_pos.size() != x_init.size()) return -1.0;
        const Eigen::VectorXd delta = rec.exit_pos - x_init;
        double max_atom = 0.0;
        for (int a = 0; a < n_atoms; ++a) {
            max_atom = std::max(max_atom, delta.segment<3>(3 * a).norm());
        }
        return max_atom;
    };

    const double disp_one_pair = run_for_pairs(1);
    const double disp_four_pairs = run_for_pairs(4);
    EXPECT_NEAR(disp_one_pair, 0.015, 1.0e-6);
    EXPECT_NEAR(disp_four_pairs, 0.015, 1.0e-6);
}

TEST(GPMinimizerTest, PolicyRejectingTrustExitDoesNotCommitUnsupportedPoint)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;

    struct RejectExitPolicy : gpr::policy::DefaultTrainingPolicy {
        mutable int exit_queries = 0;
        mutable double max_seen_distance = 0.0;
        bool should_call_oracle(
            const gpr::policy::SearchState& state) const override
        {
            if (state.role == gpr::policy::OracleRole::TrustExit) {
                ++exit_queries;
                max_seen_distance =
                    std::max(max_seen_distance, state.distance_to_training);
                return false;
            }
            return true;
        }
    } policy;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.n_initial_perturb = 0;
    config.trust_radius = 0.015;
    config.max_move = 0.1;
    config.max_iter = 5;

    const auto result = gpr::optim::gp_minimize(
        ljPair, x_init, pairConfiguration(), config, &policy);

    EXPECT_EQ(policy.exit_queries, 1);
    EXPECT_LE(policy.max_seen_distance, config.trust_radius + 1.0e-9);
    EXPECT_EQ(result.oracle_calls, 1);
    EXPECT_FALSE(result.converged);
    EXPECT_DOUBLE_EQ((result.x_final - x_init).norm(), 0.0);
}

TEST(GPMinimizerTest, InvalidInitialOracleDoesNotPoisonBestObservation)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;

    int calls = 0;
    const auto nan_first_oracle =
        [&calls](
            const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        ++calls;
        if (calls == 1) {
            return {std::numeric_limits<double>::quiet_NaN(),
                    Eigen::VectorXd::Constant(
                        x.size(), std::numeric_limits<double>::quiet_NaN())};
        }
        return ljPair(x);
    };

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.n_initial_perturb = 2;
    config.perturb_scale = 0.05;

    const auto result = gpr::optim::gp_minimize(nan_first_oracle, x_init,
                                                pairConfiguration(), config);

    EXPECT_TRUE(result.converged);
    EXPECT_TRUE(std::isfinite(result.e_final));
    EXPECT_TRUE(result.g_final.allFinite());
    EXPECT_LT(result.g_final.norm(), config.conv_tol);
    for (double e: result.energy_trajectory) {
        EXPECT_TRUE(std::isfinite(e));
    }
}

TEST(GPMinimizerTest, RejectedInitialObservationCountsTowardExactAndBestRecord)
{
    struct RejectFirstInitialPolicy : gpr::policy::DefaultTrainingPolicy {
        mutable int seen = 0;
        std::vector<int> select_training_points(
            const std::vector<gpr::policy::CandidatePoint>& candidates,
            const std::vector<Eigen::VectorXd>&) const override
        {
            ++seen;
            if (seen == 1 || candidates.empty()) return {};
            return {0};
        }
    };

    // 1. Best-result tracking must keep a rejected finite initial measurement
    // when it has lower energy than admitted initial perturbations.
    {
        Eigen::VectorXd x_init(6);
        x_init << 0.0, 0.0, 0.0, 1.125, 0.0, 0.0;

        gpr::optim::MinimizationConfig config;
        config.verbose = false;
        config.n_initial_perturb = 1;
        config.perturb_scale = 0.4;
        config.max_iter = 0;

        RejectFirstInitialPolicy policy;
        const auto [e_init, g_init] = ljPair(x_init);
        const auto result = gpr::optim::gp_minimize(
            ljPair, x_init, pairConfiguration(), config, &policy);

        EXPECT_FALSE(result.converged);
        EXPECT_EQ(result.oracle_calls, 2);
        EXPECT_DOUBLE_EQ(result.e_final, e_init);
        EXPECT_DOUBLE_EQ((result.x_final - x_init).norm(), 0.0);
        EXPECT_DOUBLE_EQ((result.g_final - g_init).norm(), 0.0);
    }

    // 2. Exact-observation tracking must retain a rejected initial measurement
    // so the inner loop reads its exact gradient instead of re-measuring it.
    {
        Eigen::VectorXd x_init(6);
        x_init << 0.0, 0.0, 0.0, 1.5, 0.0, 0.0;

        int calls_at_init = 0;
        const auto zero_gp_oracle = [&](const Eigen::VectorXd& x)
            -> std::pair<double, Eigen::VectorXd> {
            if ((x - x_init).norm() < 1e-12) {
                ++calls_at_init;
                Eigen::VectorXd g = Eigen::VectorXd::Zero(6);
                g(3) = 1.0;
                return {-5.0, g};
            }
            return {0.0, Eigen::VectorXd::Zero(6)};
        };

        gpr::optim::MinimizationConfig config;
        config.verbose = false;
        config.n_initial_perturb = 1;
        config.perturb_scale = 0.2;
        config.trust_radius = 0.02;
        config.max_move = 0.02;
        config.conv_tol = 1.0e-3;
        config.max_iter = 1;

        RejectFirstInitialPolicy policy;
        const auto result = gpr::optim::gp_minimize(
            zero_gp_oracle, x_init, pairConfiguration(), config, &policy);

        EXPECT_EQ(calls_at_init, 1);
        EXPECT_DOUBLE_EQ(result.e_final, -5.0);
        EXPECT_DOUBLE_EQ((result.x_final - x_init).norm(), 0.0);
    }

    // 3. A converged initial measurement still converges even if declined.
    {
        Eigen::VectorXd x_init(6);
        x_init << 0.0, 0.0, 0.0, std::pow(2.0, 1.0 / 6.0), 0.0, 0.0;

        gpr::optim::MinimizationConfig config;
        config.verbose = false;
        config.n_initial_perturb = 0;

        RejectFirstInitialPolicy policy;
        const auto result = gpr::optim::gp_minimize(
            ljPair, x_init, pairConfiguration(), config, &policy);

        EXPECT_TRUE(result.converged);
        EXPECT_EQ(result.oracle_calls, 1);
        EXPECT_DOUBLE_EQ((result.x_final - x_init).norm(), 0.0);
    }
}

TEST(GPMinimizerTest, MaxTrainingPointsRetainsNewestObservation)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.45, 0.0, 0.0;

    Eigen::VectorXd last_oracle_x;
    const auto tracking_oracle =
        [&last_oracle_x](
            const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        last_oracle_x = x;
        return ljPair(x);
    };

    struct NewestRetentionCheckPolicy : gpr::policy::DefaultTrainingPolicy {
        const Eigen::VectorXd* latest_x = nullptr;
        mutable int checks = 0;
        std::vector<int> retain_training_rows(
            const std::vector<Eigen::VectorXd>& current_positions)
            const override
        {
            if (latest_x != nullptr && latest_x->size() > 0 &&
                !current_positions.empty()) {
                ++checks;
                bool found = false;
                for (const auto& row: current_positions) {
                    if ((row - *latest_x).norm() <= 1.0e-6) {
                        found = true;
                        break;
                    }
                }
                EXPECT_TRUE(found);
            }
            return DefaultTrainingPolicy::retain_training_rows(
                current_positions);
        }
    } policy;
    policy.latest_x = &last_oracle_x;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.max_training_points = 3;
    config.conv_tol = 1.0e-3;

    const auto result = gpr::optim::gp_minimize(
        tracking_oracle, x_init, pairConfiguration(), config, &policy);

    expectOracleResult(result, ljPair, config.conv_tol);
    EXPECT_TRUE(result.converged);
    EXPECT_GE(policy.checks, 4);
}

TEST(GPMinimizerTest,
     LbfgsHistoryResetPreventsStaleCurvatureStallingAndConverges)
{
    // 1) Aggressive trust-region 3-atom and 2-atom LJ minimizations hit both
    // surrogate refits and rejected-energy / overshoot resets. With
    // gp_stepper.forget(), both converge rapidly; without the resets, stale
    // L-BFGS curvature pairs stall the inner stepper and fail to converge.
    {
        gpr::AtomsConfiguration tri_cfg;
        tri_cfg.atoms_mov.type.resize(1, 3);
        tri_cfg.atoms_mov.type.setConstant(0);
        tri_cfg.pairtype.resize(1, 1);
        tri_cfg.pairtype(0, 0) = 0;
        tri_cfg.n_pt = 1;

        Eigen::VectorXd tri_init(9);
        tri_init << 0.0, 0.0, 0.0, 1.35, 0.0, 0.0, 0.675, 1.15, 0.0;

        gpr::optim::MinimizationConfig cfg;
        cfg.verbose = false;
        cfg.n_initial_perturb = 0;
        cfg.trust_radius = 0.22;
        cfg.max_move = 0.22;
        cfg.conv_tol = 5.0e-3;
        cfg.max_iter = 20;
        cfg.max_oracle_calls = 20;

        const auto tri_res =
            gpr::optim::gp_minimize(ljPair, tri_init, tri_cfg, cfg);
        expectOracleResult(tri_res, ljPair, cfg.conv_tol);
        EXPECT_TRUE(tri_res.converged);
        EXPECT_LE(tri_res.oracle_calls, 10);
        EXPECT_LE(tri_res.total_iterations, 60);

        Eigen::VectorXd pair_far(6);
        pair_far << 0.0, 0.0, 0.0, 1.5, 0.0, 0.0;
        cfg.trust_radius = 0.25;
        cfg.max_move = 0.25;
        const auto pair_res =
            gpr::optim::gp_minimize(ljPair, pair_far, pairConfiguration(), cfg);
        expectOracleResult(pair_res, ljPair, cfg.conv_tol);
        EXPECT_TRUE(pair_res.converged);
        EXPECT_LE(pair_res.oracle_calls, 10);
        EXPECT_LE(pair_res.total_iterations, 60);
    }

    // 2) After an admitted oracle evaluation triggers conditioning at the top
    // of the next outer cycle while retraining is suppressed by policy, the
    // post-refit/conditioning gp_stepper.forget() clears stale curvature
    // history so later outer cycles keep the steepest-descent probe scaling.
    {
        Eigen::VectorXd x_init(6);
        x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;

        int calls = 0;
        const auto high_exit_oracle = [&calls](const Eigen::VectorXd& x)
            -> std::pair<double, Eigen::VectorXd> {
            ++calls;
            if (calls == 1) {
                return ljPair(x);
            }
            Eigen::VectorXd g = Eigen::VectorXd::Zero(6);
            g(3) = -100.0;
            return {10.0, g};
        };

        struct RollbackFreezePolicy : gpr::policy::DefaultTrainingPolicy {
            mutable std::vector<std::pair<gpr::policy::OracleRole, int>> events;
            bool should_retrain_hyperparameters(
                const gpr::policy::SearchState&) const override
            {
                return false;
            }
            bool should_call_oracle(
                const gpr::policy::SearchState& state) const override
            {
                if (state.role != gpr::policy::OracleRole::InitialDesign) {
                    events.emplace_back(state.role, state.iteration);
                }
                return true;
            }
        } policy;

        gpr::optim::MinimizationConfig config;
        config.verbose = false;
        config.n_initial_perturb = 0;
        config.trust_radius = 0.02;
        config.max_move = 0.02;
        config.conv_tol = 1.0e-4;
        config.max_iter = 3;

        const auto result = gpr::optim::gp_minimize(
            high_exit_oracle, x_init, pairConfiguration(), config, &policy);

        EXPECT_FALSE(result.converged);
        ASSERT_EQ(policy.events.size(), 3u);
        EXPECT_EQ(policy.events[2].second - policy.events[1].second, 5);
    }
}

TEST(GPMinimizerTest, PolicyHooksShareInnerStepIterationScale)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;

    struct ScaleRecorder : gpr::policy::DefaultTrainingPolicy {
        enum class Hook { Oracle, Retrain, Rebuild };
        mutable std::vector<std::pair<Hook, int>> timeline;

        bool should_call_oracle(
            const gpr::policy::SearchState& state) const override
        {
            if (state.role != gpr::policy::OracleRole::InitialDesign) {
                timeline.emplace_back(Hook::Oracle, state.iteration);
            }
            return true;
        }
        bool should_retrain_hyperparameters(
            const gpr::policy::SearchState& state) const override
        {
            timeline.emplace_back(Hook::Retrain, state.iteration);
            return true;
        }
        bool should_rebuild_factor(
            const gpr::policy::SearchState& state) const override
        {
            timeline.emplace_back(Hook::Rebuild, state.iteration);
            return true;
        }
    } recorder;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.n_initial_perturb = 0;
    config.trust_radius = 0.02;
    config.max_move = 0.02;
    config.conv_tol = 1.0e-4;
    config.max_iter = 4;

    const auto result = gpr::optim::gp_minimize(
        ljPair, x_init, pairConfiguration(), config, &recorder);

    int retrain_count = 0;
    int oracle_count = 0;
    int last_iter = -1;
    int last_oracle_iter = -1;
    for (const auto& [hook, iter]: recorder.timeline) {
        EXPECT_GE(iter, last_iter);
        last_iter = iter;
        if (hook == ScaleRecorder::Hook::Oracle) {
            ++oracle_count;
            last_oracle_iter = iter;
        } else if (hook == ScaleRecorder::Hook::Retrain) {
            ++retrain_count;
            if (last_oracle_iter >= 0) {
                EXPECT_EQ(iter, last_oracle_iter);
            }
        }
    }
    EXPECT_GE(retrain_count, 3);
    EXPECT_GE(oracle_count, 3);
    EXPECT_GT(last_iter, retrain_count);
    EXPECT_LE(last_iter, result.total_iterations);
}

TEST(GPMinimizerTest, DeclinedInitialRefitDoesNotAdvanceSeedTracking)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;

    // Decline the first refit (at 3 initial rows), then allow the second
    // refit (at 4 rows). Without the fix, has_fitted_gp and seeded_row_count
    // advanced on the declined refit, so the first actual refit ran with
    // reinit_seeds=false from unseeded defaults (magnSigma2 ~ 1.505 after 1
    // SCG step) instead of data-driven seeds (magnSigma2 ~ 0.879).
    struct DeclineFirstRetrainPolicy : gpr::policy::DefaultTrainingPolicy {
        mutable int retrain_queries = 0;
        mutable double signal_variance_after_first_refit = -1.0;
        bool should_retrain_hyperparameters(
            const gpr::policy::SearchState&) const override
        {
            return (retrain_queries++) >= 1;
        }
        bool should_call_oracle(
            const gpr::policy::SearchState& state) const override
        {
            if (state.hyperparameter_refits >= 1 &&
                signal_variance_after_first_refit < 0.0 &&
                state.gp != nullptr) {
                signal_variance_after_first_refit =
                    state.gp->getSexpAtCovarianceFunction().getMagnSigma2();
            }
            return true;
        }
    } policy;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.n_initial_perturb = 2;
    config.perturb_scale = 0.05;
    config.trust_radius = 0.03;
    config.max_move = 0.03;
    config.gp_train_iter = 1;
    config.max_iter = 3;

    const auto result = gpr::optim::gp_minimize(
        ljPair, x_init, pairConfiguration(), config, &policy);

    EXPECT_GE(policy.retrain_queries, 2);
    EXPECT_NEAR(policy.signal_variance_after_first_refit, 0.8787390638695773,
                1.0e-4);
    EXPECT_GT(result.total_iterations, 0);
}

TEST(GPMinimizerTest, PostRefitResetClearsStepperAcrossAcceptedCycles)
{
    // Exercises ONLY the post-refit/conditioning reset at the top of the
    // outer loop: every oracle step lowers energy (no rollback reset) and no
    // surrogate overshoot occurs (no inner-loop overshoot reset).
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.8, 0.0, 0.0;

    struct TrustExitCounter : gpr::policy::DefaultTrainingPolicy {
        mutable std::vector<std::pair<gpr::policy::OracleRole, int>> events;
        bool should_call_oracle(
            const gpr::policy::SearchState& state) const override
        {
            if (state.role != gpr::policy::OracleRole::InitialDesign) {
                events.emplace_back(state.role, state.iteration);
            }
            return true;
        }
    } policy;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.n_initial_perturb = 0;
    config.trust_radius = 0.03;
    config.max_move = 0.01;
    config.conv_tol = 1.0e-4;
    config.max_iter = 3;

    const auto result = gpr::optim::gp_minimize(
        ljPair, x_init, pairConfiguration(), config, &policy);

    EXPECT_FALSE(result.converged);
    ASSERT_EQ(policy.events.size(), 3u);
    for (std::size_t i = 1; i < result.energy_trajectory.size(); ++i) {
        EXPECT_LE(result.energy_trajectory[i], result.energy_trajectory[i - 1]);
    }
    EXPECT_EQ(policy.events[1].first, gpr::policy::OracleRole::TrustExit);
    EXPECT_EQ(policy.events[2].first, gpr::policy::OracleRole::TrustExit);
    // Cycle 2 starts after refitGP + gp_stepper.forget() with probe scaling
    // (0.25 * max_move = 0.0025), taking 12 inner steps to cross trust_radius
    // = 0.03 rather than reusing stale L-BFGS curvature from cycle 1.
    EXPECT_EQ(policy.events[2].second - policy.events[1].second, 12);
    EXPECT_EQ(result.total_iterations, 17);
}

TEST(GPMinimizerTest, SurrogateOvershootResetClearsStepper)
{
    // 1. Deterministic single-cycle check (no SCG hyperparameter refit) that
    // directly distinguishes gp_stepper.forget() on surrogate overshoot from
    // keeping stale L-BFGS curvature across the pullback:
    // at x_init = 1.40 with trust_radius = 0.34, max_move = 0.15, the inner
    // L-BFGS trajectory overshoots onto the trust boundary (x3 = 1.06) past
    // the surrogate minimum (x3 ~= 1.1217) where predicted energy rises and
    // directional gradient reverses, triggering the pullback + forget().
    // With the reset, the stepper restarts from steepest-descent probe
    // scaling and exits cleanly via TrustExit at iteration 5 (x3 = 1.06);
    // without forget(), stale curvature steers the pullback back toward the
    // surrogate minimum and emits ConvergenceCheck at iteration 7 instead.
    {
        struct NeverRetrainOvershootProbe : gpr::policy::DefaultTrainingPolicy {
            mutable std::vector<std::pair<gpr::policy::OracleRole, int>> events;
            mutable Eigen::VectorXd last_pos;
            mutable double last_dist = -1.0;

            bool should_retrain_hyperparameters(
                const gpr::policy::SearchState&) const override
            {
                return false;
            }

            bool should_call_oracle(
                const gpr::policy::SearchState& state) const override
            {
                if (state.role != gpr::policy::OracleRole::InitialDesign) {
                    events.emplace_back(state.role, state.iteration);
                    last_dist = state.distance_to_training;
                    if (state.positions != nullptr && state.n_coords > 0) {
                        last_pos = Eigen::Map<const Eigen::VectorXd>(
                            state.positions, state.n_coords);
                    }
                }
                return true;
            }
        } policy;

        Eigen::VectorXd x_init(6);
        x_init << 0.0, 0.0, 0.0, 1.40, 0.0, 0.0;

        gpr::optim::MinimizationConfig config;
        config.verbose = false;
        config.n_initial_perturb = 0;
        config.trust_radius = 0.34;
        config.max_move = 0.15;
        config.max_iter = 1;

        const auto result = gpr::optim::gp_minimize(
            ljPair, x_init, pairConfiguration(), config, &policy);

        EXPECT_FALSE(result.converged);
        ASSERT_EQ(policy.events.size(), 1u);
        EXPECT_EQ(policy.events[0].first, gpr::policy::OracleRole::TrustExit);
        EXPECT_EQ(policy.events[0].second, 5);
        EXPECT_EQ(result.total_iterations, 5);
        ASSERT_EQ(policy.last_pos.size(), 6);
        EXPECT_NEAR(policy.last_pos(3), 1.06, 1.0e-12);
        EXPECT_NEAR(policy.last_dist, 0.34, 1.0e-12);
    }

    // 2. Two-point-pruned multi-cycle LJ runs still converge cleanly across
    // compilers and BLAS kernels (without pinning platform-sensitive SCG step
    // counts).
    for (double tr: {0.30, -1.0}) {
        Eigen::VectorXd x_init(6);
        x_init << 0.0, 0.0, 0.0, tr > 0.0 ? 1.45 : 1.40, 0.0, 0.0;

        gpr::optim::MinimizationConfig config;
        config.verbose = false;
        config.n_initial_perturb = 3;
        config.max_training_points = 2;
        config.fps_history = 2;
        if (tr > 0.0) {
            config.trust_radius = tr;
            config.max_move = tr;
        }
        config.max_iter = 30;

        const auto result = gpr::optim::gp_minimize(
            ljPair, x_init, pairConfiguration(), config);

        expectOracleResult(result, ljPair, config.conv_tol);
        EXPECT_TRUE(result.converged);
    }
}

TEST(GPMinimizerTest,
     SurrogateConvergedRollbackResetClearsStepperOnDeclinedAdmission)
{
    // Exercises the surrogate_converged rollback reset when e_true >
    // best_observed_energy and admission is declined (so no refit occurs on
    // the next outer cycle). With gp_stepper.forget(), outer cycle 1 retraces
    // cleanly from best_observed_x, resets L-BFGS on the surrogate-to-exact
    // gradient switch at step 22, and reaches the next surrogate minimum in
    // 15 inner steps at iter 26 (vs 14 steps / iter 25 without the switch
    // reset).
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;

    int calls = 0;
    const auto trap_oracle =
        [&calls](
            const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        ++calls;
        if (calls <= 2) {
            return ljPair(x);
        }
        Eigen::VectorXd g = Eigen::VectorXd::Zero(6);
        g(3) = -10.0;
        return {10.0, g};
    };

    struct DeclineAfterInitialPolicy : gpr::policy::DefaultTrainingPolicy {
        mutable int seen = 0;
        mutable std::vector<int> check_iters;
        std::vector<int> select_training_points(
            const std::vector<gpr::policy::CandidatePoint>& candidates,
            const std::vector<Eigen::VectorXd>&) const override
        {
            ++seen;
            if (seen <= 2 && !candidates.empty()) {
                return {0};
            }
            return {};
        }
        bool should_call_oracle(
            const gpr::policy::SearchState& state) const override
        {
            if (state.role == gpr::policy::OracleRole::ConvergenceCheck) {
                check_iters.push_back(state.iteration);
            }
            return true;
        }
    } policy;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.n_initial_perturb = 1;
    config.perturb_scale = 0.2;
    config.trust_radius = 0.35;
    config.max_move = 0.04;
    config.conv_tol = 1.0e-3;
    config.max_iter = 2;
    config.max_oracle_calls = 5;

    const auto result = gpr::optim::gp_minimize(
        trap_oracle, x_init, pairConfiguration(), config, &policy);

    EXPECT_FALSE(result.converged);
    EXPECT_EQ(result.oracle_calls, 4);
    EXPECT_EQ(result.total_iterations, 26);
    ASSERT_EQ(policy.check_iters.size(), 2u);
    EXPECT_EQ(policy.check_iters[0], 11);
    EXPECT_EQ(policy.check_iters[1], 26);
}

TEST(GPMinimizerTest, SurrogateToExactGradientSwitchResetsStepper)
{
    // When an inner trajectory lands on a held raw_oracle_obs point whose
    // surrogate gradient is below conv_tol while its exact gradient is above
    // conv_tol, gp_stepper.forget() must clear the accumulated surrogate
    // L-BFGS history before stepping with the exact gradient. With the reset,
    // cycle 1 reaches the new surrogate minimum in 12 inner steps after the
    // switch (total_iterations = 20) and confirms surrogate_converged on the
    // 13th iteration of the inner loop (max_inner_steps = 13), triggering the
    // 4th oracle call; without the reset, stale surrogate curvature does not
    // converge within 13 inner iterations and stays at 3 oracle calls.
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;

    int calls = 0;
    const auto trap_oracle =
        [&calls](
            const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        ++calls;
        if (calls <= 2) {
            return ljPair(x);
        }
        Eigen::VectorXd g = Eigen::VectorXd::Zero(6);
        g(3) = 5.0;
        return {10.0, g};
    };

    struct DeclineAfterInitialPolicy : gpr::policy::DefaultTrainingPolicy {
        mutable int seen = 0;
        mutable std::vector<int> check_iters;
        std::vector<int> select_training_points(
            const std::vector<gpr::policy::CandidatePoint>& candidates,
            const std::vector<Eigen::VectorXd>&) const override
        {
            ++seen;
            if (seen <= 2 && !candidates.empty()) {
                return {0};
            }
            return {};
        }
        bool should_call_oracle(
            const gpr::policy::SearchState& state) const override
        {
            if (state.role == gpr::policy::OracleRole::ConvergenceCheck) {
                check_iters.push_back(state.iteration);
            }
            return true;
        }
    } policy;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.n_initial_perturb = 1;
    config.perturb_scale = 0.2;
    config.trust_radius = 0.25;
    config.max_move = 0.08;
    config.conv_tol = 1.0e-3;
    config.max_iter = 2;
    config.max_inner_steps = 13;
    config.max_oracle_calls = 5;

    const auto result = gpr::optim::gp_minimize(
        trap_oracle, x_init, pairConfiguration(), config, &policy);

    EXPECT_FALSE(result.converged);
    EXPECT_EQ(result.oracle_calls, 4);
    EXPECT_EQ(result.total_iterations, 20);
    ASSERT_EQ(policy.check_iters.size(), 2u);
    EXPECT_EQ(policy.check_iters[0], 8);
    EXPECT_EQ(policy.check_iters[1], 20);
}

TEST(GPMinimizerTest, CurvatureHistoryNeverPairsAcrossObjectives)
{
    // The trap oracle makes the inner trajectory land on a held exact
    // evaluation whose gradient disagrees with the surrogate, so the search
    // steps from the exact gradient and then from the surrogate again. A
    // curvature pair is a secant of one function: the pair that would join the
    // exact gradient to the next surrogate gradient belongs to neither.
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;

    int calls = 0;
    const auto trap_oracle =
        [&calls](
            const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        ++calls;
        if (calls <= 2) {
            return ljPair(x);
        }
        Eigen::VectorXd g = Eigen::VectorXd::Zero(6);
        g(3) = 5.0;
        return {10.0, g};
    };

    struct DeclineAfterInitialPolicy : gpr::policy::DefaultTrainingPolicy {
        mutable int seen = 0;
        std::vector<int> select_training_points(
            const std::vector<gpr::policy::CandidatePoint>& candidates,
            const std::vector<Eigen::VectorXd>&) const override
        {
            ++seen;
            if (seen <= 2 && !candidates.empty()) {
                return {0};
            }
            return {};
        }
    } policy;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.n_initial_perturb = 1;
    config.perturb_scale = 0.2;
    config.trust_radius = 0.25;
    config.max_move = 0.08;
    config.conv_tol = 1.0e-3;
    config.max_iter = 2;
    config.max_inner_steps = 13;
    config.max_oracle_calls = 5;

    std::vector<gpr::optim::RgminStep::PairRecord> pairs;
    gpr::optim::RgminStep::pairTrace() = &pairs;
    const auto result = gpr::optim::gp_minimize(
        trap_oracle, x_init, pairConfiguration(), config, &policy);
    gpr::optim::RgminStep::pairTrace() = nullptr;

    // The search did switch to the held exact gradient and back.
    EXPECT_EQ(result.oracle_calls, 4);
    EXPECT_FALSE(pairs.empty());
    for (const auto& pair: pairs) {
        EXPECT_EQ(pair.from, pair.to);
    }
}

TEST(GPMinimizerTest, TrustExitRollbackResetClearsStepperOnDeclinedAdmission)
{
    // Exercises the TrustExit rollback reset when e_new > best_observed_energy
    // and admission is declined (so no refit occurs on the next outer cycle).
    // Requires >= 2 inner steps to reach the trust boundary so previous_x_ !=
    // best_observed_x; with gp_stepper.forget(), outer cycle 1 retraces the
    // same 4 steps to the already-measured boundary point and stops without
    // a redundant TrustExit oracle call.
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;

    int calls = 0;
    const auto high_exit_oracle =
        [&calls](
            const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        ++calls;
        if (calls <= 2) {
            return ljPair(x);
        }
        Eigen::VectorXd g = Eigen::VectorXd::Zero(6);
        g(3) = -10.0;
        return {10.0, g};
    };

    struct AdmitOnlyInitialPolicy : gpr::policy::DefaultTrainingPolicy {
        mutable int seen = 0;
        mutable std::vector<gpr::policy::OracleRole> roles;
        std::vector<int> select_training_points(
            const std::vector<gpr::policy::CandidatePoint>& candidates,
            const std::vector<Eigen::VectorXd>&) const override
        {
            ++seen;
            if (seen <= 2 && !candidates.empty()) {
                return {0};
            }
            return {};
        }
        bool should_call_oracle(
            const gpr::policy::SearchState& state) const override
        {
            if (state.role != gpr::policy::OracleRole::InitialDesign) {
                roles.push_back(state.role);
            }
            return true;
        }
    } policy;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.n_initial_perturb = 1;
    config.perturb_scale = 0.05;
    config.trust_radius = 0.04;
    config.max_move = 0.02;
    config.conv_tol = 1.0e-4;
    config.max_iter = 2;
    config.max_oracle_calls = 5;

    const auto result = gpr::optim::gp_minimize(
        high_exit_oracle, x_init, pairConfiguration(), config, &policy);

    EXPECT_FALSE(result.converged);
    ASSERT_EQ(policy.roles.size(), 1u);
    EXPECT_EQ(policy.roles[0], gpr::policy::OracleRole::TrustExit);
    EXPECT_EQ(result.oracle_calls, 3);
    EXPECT_EQ(result.total_iterations, 8);
}

TEST(GPMinimizerTest, MaxInnerStepsOptionCapsInnerLoopPerOuterCycle)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.8, 0.0, 0.0;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.n_initial_perturb = 1;
    config.perturb_scale = 0.1;
    config.max_iter = 1;
    config.max_inner_steps = 2;
    config.trust_radius = 100.0;
    config.max_move = 0.005;
    config.conv_tol = -1.0;

    const auto result =
        gpr::optim::gp_minimize(ljPair, x_init, pairConfiguration(), config);

    EXPECT_FALSE(result.converged);
    EXPECT_EQ(result.oracle_calls, 2);
    EXPECT_EQ(result.total_iterations, 2);
}

TEST(GPMinimizerTest, MaxInnerStepsRejectsNonPositive)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.8, 0.0, 0.0;

    int calls = 0;
    const auto counted = [&calls](const Eigen::VectorXd& x) {
        ++calls;
        return ljPair(x);
    };

    for (int bad_steps: {0, -1, -5}) {
        gpr::optim::MinimizationConfig config;
        config.verbose = false;
        config.max_inner_steps = bad_steps;
        try {
            (void)gpr::optim::gp_minimize(counted, x_init, pairConfiguration(),
                                          config);
            FAIL() << "expected std::invalid_argument for max_inner_steps="
                   << bad_steps;
        } catch (const std::invalid_argument& err) {
            EXPECT_NE(std::string(err.what()).find("max_inner_steps"),
                      std::string::npos);
        }
    }
    EXPECT_EQ(calls, 0);
}

TEST(GPMinimizerTest, SeedWiderThanTheSearchIsRefused)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 3.0, 0.0, 0.0;
    gpr::Observation seed;
    seed.R.resize(1, 3);
    seed.R << 0.0, 0.0, 0.0;
    seed.E.resize(1, 1);
    seed.E << 1.0;
    seed.G.resize(1, 3);
    seed.G.setZero();
    gpr::AtomsConfiguration atoms_config;
    atoms_config.atoms_mov.type.resize(1, 2);
    atoms_config.atoms_mov.type.setConstant(0);
    atoms_config.pairtype.resize(1, 1);
    atoms_config.pairtype(0, 0) = 0;
    atoms_config.n_pt = 1;
    gpr::optim::MinimizationConfig config;
    config.max_iter = 0;
    config.n_initial_perturb = 0;
    config.verbose = false;
    EXPECT_THROW(gpr::optim::gp_minimize(harmonic_oracle, x_init, atoms_config,
                                         config, nullptr, &seed),
                 std::runtime_error);
}

TEST(GPMinimizerTest, ImportedKernelIsNotReseededOnTheNextObservation)
{
    auto atoms = pairConfiguration();
    atoms.positions.resize(1, 6);
    atoms.positions << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;
    atoms.atomicNrs = gpr::FieldMatrixi::Ones(1, 2);
    atoms.type = gpr::FieldMatrixIdx::Zero(1, 2);
    atoms.is_frozen = gpr::FieldMatrixU8::Zero(1, 2);
    atoms.atoms_mov.positions = atoms.positions;
    atoms.atoms_mov.type = atoms.type;

    gpr::InputParameters parameters;
    parameters.magnSigma2.value = 8.0;
    parameters.constSigma2.value = 0.3;
    parameters.sigma2.value = 0.1;
    parameters.gp_sigma2.value = 0.1;
    gpr::GaussianProcessRegression model;
    model.initialize(parameters, atoms);
    model.getSexpAtCovarianceFunction().setMagnSigma2(8.0);
    model.getLikGaussian().setSigma2(0.1);
    model.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(1.4);
    model.markHyperparametersFitted();

    gpr::Observation rows;
    rows.R.resize(4, 6);
    rows.E.resize(4, 1);
    rows.G.resize(4, 6);
    for (Eigen::Index row = 0; row < rows.R.rows(); ++row) {
        Eigen::VectorXd x(6);
        x << 0.0, 0.0, 0.0, 1.2 + 0.1 * row, 0.0, 0.0;
        const auto [energy, gradient] = ljPair(x);
        rows.R.row(row) = x.transpose();
        rows.E(row, 0) = energy;
        rows.G.row(row) = gradient.transpose();
    }
    const auto directory = std::filesystem::path(::testing::TempDir()) /
                           "gp-minimize-imported-kernel";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const auto path = directory / "gp-state.npz";
    gpr::io::saveTrainedGpState(path.string(), model, rows, atoms);
    const auto state = gpr::io::loadTrainedGpState(path.string());
    ASSERT_TRUE(state.has_pair_kernel);
    ASSERT_DOUBLE_EQ(state.magn_sigma2, 8.0);

    struct RecordSignal : gpr::policy::DefaultTrainingPolicy {
        mutable double signal = -1.0;
        bool should_call_oracle(
            const gpr::policy::SearchState& search) const override
        {
            if (search.hyperparameter_refits >= 1 && signal < 0.0 &&
                search.gp != nullptr) {
                signal =
                    search.gp->getSexpAtCovarianceFunction().getMagnSigma2();
            }
            return true;
        }
    } policy;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.n_initial_perturb = 0;
    config.gp_train_iter = 1;
    config.max_iter = 2;
    config.max_oracle_calls = 8;
    config.conv_tol = 1e-12;
    config.trust_radius = 0.05;
    config.max_move = 0.05;
    const Eigen::VectorXd x_init = rows.R.row(0).transpose();
    (void)gpr::optim::gp_minimize(ljPair, x_init, atoms, config, &policy,
                                  nullptr, &state);
    EXPECT_GT(policy.signal, 3.0) << policy.signal;
}

TEST(GPMinimizerTest, NonFiniteSeedRowIsRefused)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 3.0, 0.0, 0.0;
    gpr::Observation seed;
    seed.R.resize(1, 6);
    seed.R.row(0) = x_init.transpose();
    seed.E.resize(1, 1);
    seed.E(0, 0) = std::numeric_limits<double>::quiet_NaN();
    seed.G.resize(1, 6);
    seed.G.setZero();
    gpr::AtomsConfiguration atoms_config;
    atoms_config.atoms_mov.type.resize(1, 2);
    atoms_config.atoms_mov.type.setConstant(0);
    atoms_config.pairtype.resize(1, 1);
    atoms_config.pairtype(0, 0) = 0;
    atoms_config.n_pt = 1;
    gpr::optim::MinimizationConfig config;
    config.max_iter = 0;
    config.n_initial_perturb = 0;
    config.verbose = false;
    bool refused = false;
    try {
        (void)gpr::optim::gp_minimize(harmonic_oracle, x_init, atoms_config,
                                      config, nullptr, &seed);
    } catch (const std::runtime_error& error) {
        refused =
            std::string(error.what()).find("non-finite") != std::string::npos;
    }
    EXPECT_TRUE(refused) << "a non-finite seed row was not refused";
}

}  // namespace
