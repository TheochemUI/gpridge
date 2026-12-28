// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// A force-quiet climbing image stops the force loop. One Cartesian
// stencil then certifies it. More than one negative mode is not a
// saddle, and the band is not resumed.
#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "../../../data_types/EigenHelpers.h"
#include "../../../gpr/ParameterDefaults.h"
#ifdef GPR_HAVE_MPI
#include "../../../gpr/linalg/DistributedState.h"
#endif
#include "../../../gpr/neb/GPNEB.h"
#include "../../../gpr/neb/OCINEBController.h"
#include "../../../gpr/neb/VibrationalIndexGate.h"

namespace {

struct Surface {
    Eigen::VectorXd reference;
    Eigen::MatrixXd vibrational;
    Eigen::VectorXd masses = Eigen::VectorXd::Ones(3);

    Surface()
    {
        reference.resize(9);
        reference << 0.0, 0.0, 0.0, 1.2, 0.1, 0.0, 0.2, 1.1, 0.05;
        vibrational = gpr::optim::vibrationalComplement(reference, masses);
    }

    Eigen::VectorXd position(double q0, double q1) const
    {
        Eigen::VectorXd q = Eigen::VectorXd::Zero(vibrational.cols());
        q(0) = q0;
        q(1) = q1;
        return reference + vibrational * q;
    }

    std::pair<double, Eigen::VectorXd> evaluate(const Eigen::VectorXd& x) const
    {
        const Eigen::VectorXd q = vibrational.transpose() * (x - reference);
        const double q0 = q(0);
        const double q1 = q(1);
        const double q2 = q.size() > 2 ? q(2) : 0.0;
        Eigen::VectorXd gq = Eigen::VectorXd::Zero(q.size());
        // (q0^2 - 1)^2 has a barrier at q0 = 0. q1 is a second negative mode
        // on the plane q1 = 0, which the band never leaves.
        gq(0) = 4.0 * q0 * q0 * q0 - 4.0 * q0;
        // q1 stays negative out to |q1| ~ 2.9, so one soft-mode step of
        // the band tolerance cannot reach an index-1 point.
        gq(1) = -0.1 * q1 + 0.004 * q1 * q1 * q1;
        if (gq.size() > 2) gq(2) = q2;
        const double energy = std::pow(q0 * q0 - 1.0, 2) - 0.05 * q1 * q1 +
                              0.001 * std::pow(q1, 4) + 0.5 * q2 * q2;
        return {energy, vibrational * gq};
    }
};

// The top of the barrier is a hollow: (q0^2 - 1)^2 (1 + 3 q0^2) has a minimum
// at q0 = 0 between two saddles at -1/3 and 1/3. The tilt makes the left one
// 0.03 higher than the right one and leaves both endpoints at rest. It moves
// the minimum by 0.025 and the saddles by 0.013. Every other vibration has a
// positive curvature.
struct HollowTop : Surface {
    static constexpr double kHollow = 0.0251;
    static constexpr double kSaddle = 1.0 / 3.0;

    double along(const Eigen::VectorXd& x) const
    {
        return vibrational.col(0).dot(x - reference);
    }

    std::pair<double, Eigen::VectorXd> evaluate(const Eigen::VectorXd& x) const
    {
        Eigen::VectorXd gq = vibrational.transpose() * (x - reference);
        const double q0 = gq(0);
        const double well = q0 * q0 - 1.0;
        gq(0) = 0.0;
        const double energy = well * well * (1.0 + 3.0 * q0 * q0) +
                              0.05 * q0 * (q0 * q0 / 3.0 - 1.0) +
                              0.5 * gq.squaredNorm();
        gq(0) = well * (2.0 * q0 * (9.0 * q0 * q0 - 1.0) + 0.05);
        return {energy, vibrational * gq};
    }
};

gpr::AtomsConfiguration atomsFor(const Eigen::VectorXd& positions)
{
    gpr::AtomsConfiguration cfg;
    const gpr::Index_t n_atoms =
        static_cast<gpr::Index_t>(positions.size() / 3);
    cfg.positions.resize(1, positions.size());
    cfg.positions.row(0) = positions.transpose();
    cfg.is_frozen.resize(1, n_atoms);
    cfg.is_frozen.setConstant(MOVING_ATOM);
    cfg.id.resize(1, n_atoms);
    cfg.atomicNrs.resize(1, n_atoms);
    cfg.atomicNrs.setConstant(1);
    cfg.type.resize(1, n_atoms);
    cfg.type.setZero();
    cfg.atoms_mov.resize(n_atoms);
    cfg.atoms_mov.type.resize(1, n_atoms);
    cfg.atoms_mov.type.setZero();
    for (gpr::Index_t i = 0; i < n_atoms; ++i)
        gpr::coord::set(cfg.atoms_mov.positions, 0, i,
                        gpr::coord::at(cfg.positions, i));
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    cfg.n_pt = 1;
    cfg.atomic_masses = Eigen::VectorXd::Ones(n_atoms);
    return cfg;
}

gpr::InputParameters parameters()
{
    gpr::InputParameters params;
    params.gp_sigma2.value = 1e-5;
    params.jitter_sigma2.value = 1e-4;
    params.sigma2.value = 1e-6;
    params.magnSigma2.value = 0.0;
    params.constSigma2.value = 0.0;
    params.prior_mu.value = 0;
    params.prior_nu.value = 20;
    params.prior_s2.value = 1;
    params.optimization_alg.value = "SCG_opt";
    params.max_iter.value = 8;
#ifndef USE_RGMIN
    // Eight builtin SCG steps stop short of tolerance_func once the signal
    // prior is the plain energy variance. The resumed band then sits at a
    // true force of 0.058. Twelve steps meet the tolerance and the band
    // reaches the index-one saddle.
    params.max_iter.value = 12;
#endif
    params.tolerance_func.value = 1e-3;
    params.tolerance_sol.value = 1e-3;
    params.lambda_limit.value = 1e16;
    params.lambda.value = 100.0;
    params.check_derivative.value = "false";
    params.es_dist_metric.value = DistanceMetricType::EMD;
    params.fps_metric.value = DistanceMetricType::EMD;
    params.fps_history.value = 5;
    return params;
}

gpr::neb::GPNEBConfig bandConfig(const Surface& surface)
{
    gpr::neb::GPNEBConfig config;
    config.mode = gpr::neb::NEBMode::GP_OIE;
    config.use_idpp = false;
    config.sidpp_geodesic = false;
    config.verbose = false;
    config.climbing_image = true;
    config.climbing_image_converged_only = true;
    config.conv_tol = 0.05;
    // One iteration is spent converging on the index-2 image, so the
    // gate still has a step left. The resumed search then spends the cap.
    config.max_outer_iter = 2;
    config.max_inner_iter = 1;
    config.spring_constant = 0.1;
    config.lbfgs_max_move = 0.05;
    config.ci_stencil_step = 1e-3;
    // These tests are about the index certificate, which a search spends
    // only when it is asked for.
    config.force_stop_certificate = true;
    const Eigen::VectorXd reactant = surface.position(-1.0, 0.0);
    const Eigen::VectorXd product = surface.position(1.0, 0.0);
    const Eigen::VectorXd saddle = surface.position(0.0, 0.0);
    config.has_initial_path = true;
    config.initial_path.resize(3, reactant.size());
    config.initial_path.row(0) = reactant.transpose();
    config.initial_path.row(1) = saddle.transpose();
    config.initial_path.row(2) = product.transpose();
    config.gp_setup = [reactant](gpr::InputParameters& params,
                                 gpr::AtomsConfiguration& atoms) {
        params = parameters();
        atoms = atomsFor(reactant);
    };
    return config;
}

void report(const char* label, const gpr::neb::GPNEBResult& result, int calls)
{
    std::cout << label << " converged=" << (result.converged ? 1 : 0)
              << " index_refused=" << (result.index_refused ? 1 : 0)
              << " index_checked=" << (result.index_checked ? 1 : 0)
              << " negative=" << result.index_negative
              << " unresolved=" << result.index_unresolved
              << " true_calls=" << result.index_gate_true_calls
              << " oracle_calls=" << calls << "\n";
}

// The gate writes the true eigenvalues and the continue/refuse actions
// to cout. Hold them, then replay so the test log keeps both.
struct CoutCapture {
    std::stringstream buffer;
    std::streambuf* previous = nullptr;
    CoutCapture()
    {
        previous = std::cout.rdbuf(buffer.rdbuf());
    }
    ~CoutCapture()
    {
        std::cout.rdbuf(previous);
        std::cout << buffer.str();
    }
    std::string text() const
    {
        return buffer.str();
    }
};

void expectHigherOrderStopEscapesToFirstOrder(
    const std::string& log, const gpr::neb::GPNEBResult& result)
{
    // A final-stage search used to refuse the higher-order stencil after
    // one soft step, which cannot leave this well. The escape walks the
    // extra negative mode and the next stencil is index one.
    EXPECT_TRUE(result.converged);
    EXPECT_FALSE(result.index_refused);
    EXPECT_FALSE(result.force_stop_hand_off);
    EXPECT_TRUE(result.force_stop_certified);
    EXPECT_EQ(result.index_negative, 1);
    EXPECT_FALSE(result.index_continue);
    EXPECT_NE(log.find("min-mode escape"), std::string::npos);
    EXPECT_EQ(log.find("action=continue"), std::string::npos);
    // The escape lands where the index is one and the force is not small:
    // the first index-one point on the q1 axis is far from the stationary
    // one at |q1| = 5. The band resumes from there, and the geometry it
    // returns holds the force tolerance it reports.
    EXPECT_NE(log.find("the band resumes"), std::string::npos);
    ASSERT_TRUE(result.path);
    const int image = result.max_energy_image;
    EXPECT_LT(result.path->saddleForce(image), 0.05);
    EXPECT_LT(result.returned_true_force, 0.05);
}

// Outer iterations for the band to walk from the escaped point to the
// stationary one.
constexpr int kResumedOuterBudget = 80;

}  // namespace

TEST(VibrationalIndexPath, HigherOrderForceStopDefersToTheSaddle)
{
    gpr::neb::resetForceStopStencilCache();
    Surface surface;
    int calls = 0;
    auto oracle = [&](const Eigen::VectorXd& x) {
        ++calls;
        return surface.evaluate(x);
    };
    auto config = bandConfig(surface);
    config.saddle_stage_follows = true;
    gpr::neb::GPNEBResult result;
    {
        result = gpr::neb::gpNEB(oracle, surface.position(-1.0, 0.0),
                                 surface.position(1.0, 0.0), 1, config);
    }
    // bb314653 marked this band unconverged and measured the Cartesian
    // stencil three times, then the wall loop measured it again.
    EXPECT_TRUE(result.converged);
    EXPECT_FALSE(result.index_refused);
    EXPECT_TRUE(result.force_stop_hand_off);
    EXPECT_TRUE(result.force_stop_deferred);
    EXPECT_FALSE(result.force_stop_certified);
    EXPECT_FALSE(result.index_continue);
    // The saddle owns the index. A Cartesian stencil here ends unresolved
    // and is measured again after the saddle moves.
    EXPECT_EQ(result.force_stop_certificate_calls, 0);
    const int after_search = calls;
    gpr::neb::NEBOracle neb_oracle = oracle;
    gpr::neb::certifyForceStoppedNeb(result, neb_oracle, config, nullptr);
    EXPECT_EQ(calls, after_search);
    EXPECT_EQ(result.force_stop_certificate_calls, 0);
    EXPECT_TRUE(result.force_stop_hand_off);
}

TEST(VibrationalIndexPath, HandoffSeedsTheModeAndKeepsTheRows)
{
    const auto dir =
        std::filesystem::temp_directory_path() / "gpridge-force-stop-handoff";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    gpr::neb::GPNEBResult result;
    result.force_stop_hand_off = true;
    result.force_stop_inconclusive = true;
    result.force_stop_positions.resize(3, 2);
    result.force_stop_positions.col(0) << 0.0, 0.0, 0.0;
    result.force_stop_positions.col(1) << 0.01, 0.0, 0.0;
    result.force_stop_gradients.resize(2, 3);
    result.force_stop_gradients.row(0) << 0.0, 0.0, 0.0;
    result.force_stop_gradients.row(1) << 0.2, 0.0, 0.0;
    result.force_stop_energies.resize(2);
    result.force_stop_energies << -1.0, -0.9;
    result.force_stop_modes.resize(3, 1);
    result.force_stop_modes.col(0) << 0.0, 2.0, 0.0;
    result.force_stop_displacement = 0.01;
    gpr::neb::writeForceStopHandoff(dir.string(), result);
    const auto handed = gpr::neb::readForceStopHandoff(
        dir.string(), result.force_stop_positions.col(0));
    ASSERT_TRUE(handed.has_value());
    EXPECT_TRUE(handed->inconclusive);
    EXPECT_FALSE(handed->deferred);
    ASSERT_EQ(handed->lowest_modes.cols(), 1);
    gpr::Coord orient(1, 3);
    orient << 1.0, 0.0, 0.0;
    EXPECT_TRUE(gpr::neb::seedDimerModeFromForceStop(orient, *handed));
    EXPECT_NEAR(orient(0, 0), 0.0, 1e-12);
    EXPECT_NEAR(orient(0, 1), 1.0, 1e-12);
    gpr::Observation observations;
    observations.R.resize(1, 3);
    observations.E.resize(1, 1);
    observations.G.resize(1, 3);
    observations.R.row(0) = result.force_stop_positions.col(0).transpose();
    observations.E(0, 0) = -1.0;
    observations.G.row(0) = result.force_stop_gradients.row(0);
    EXPECT_EQ(gpr::neb::appendForceStopObservations(observations, *handed), 1);
    EXPECT_EQ(observations.R.rows(), 2);
    EXPECT_EQ(gpr::neb::appendForceStopObservations(observations, *handed), 0);
    Eigen::VectorXd moved = result.force_stop_positions.col(0);
    moved(0) += 1.0;
    EXPECT_FALSE(
        gpr::neb::readForceStopHandoff(dir.string(), moved).has_value());
    std::filesystem::remove_all(dir);
}

TEST(VibrationalIndexPath, EveryForceStopProbeHasOneOwner)
{
#ifdef GPR_HAVE_MPI
    gpr::linalg::DistributedState::instance().initialize();
#endif
    const Surface surface;
    const auto atoms = atomsFor(surface.reference);
    for (bool batched: {false, true}) {
        SCOPED_TRACE(batched);
        gpr::neb::resetForceStopStencilCache();
        auto config = bandConfig(surface);
        gpr::neb::GPNEBResult result;
        result.converged = true;
        result.max_energy_image = 1;
        result.path = std::make_unique<gpr::neb::NEBPath>(config.initial_path);
        for (int i = 0; i < 3; ++i) {
            auto& image = result.path->image(i);
            std::tie(image.energy, image.gradient) =
                surface.evaluate(image.positions);
            image.evaluated = true;
        }

        int single_rows = 0, batch_rows = 0;
        gpr::neb::NEBOracle oracle = [&](const Eigen::VectorXd& x) {
            ++single_rows;
            return surface.evaluate(x);
        };
        if (batched) {
            config.oracle_batch_chunk = 2;
            config.batch_oracle = [&](const std::vector<Eigen::VectorXd>& xs) {
                std::vector<std::pair<double, Eigen::VectorXd>> rows;
                for (const auto& x: xs) {
                    ++batch_rows;
                    rows.push_back(surface.evaluate(x));
                }
                return rows;
            };
        }
        gpr::neb::certifyForceStoppedNeb(result, oracle, config, &atoms);
        const int singles = gpr::neb::reduceOracleProviderCalls(single_rows);
        const int batches = gpr::neb::reduceOracleProviderCalls(batch_rows);
        EXPECT_GT(result.force_stop_certificate_calls,
                  2 * surface.reference.size());
        EXPECT_GT((result.path->image(1).positions - surface.reference).norm(),
                  config.ci_stencil_step);
        EXPECT_EQ(singles + batches, result.force_stop_certificate_calls);
        EXPECT_EQ(singles + batches, result.oracle_calls_validation);
        EXPECT_EQ(singles + batches, result.oracle_calls);
        EXPECT_EQ(batched ? singles : batches, 0);
    }
    gpr::neb::resetForceStopStencilCache();
}

TEST(VibrationalIndexPath, GpNebRefusesAnIndexTwoClimbingImage)
{
    gpr::neb::resetForceStopStencilCache();
    Surface surface;
    ASSERT_EQ(surface.vibrational.cols(), 3);
    int calls = 0;
    auto oracle = [&](const Eigen::VectorXd& x) {
        ++calls;
        return surface.evaluate(x);
    };
    auto config = bandConfig(surface);
    config.max_outer_iter = kResumedOuterBudget;
    std::string log;
    gpr::neb::GPNEBResult result;
    {
        CoutCapture capture;
        result = gpr::neb::gpNEB(oracle, surface.position(-1.0, 0.0),
                                 surface.position(1.0, 0.0), 1, config);
        log = capture.text();
    }
    report("gpNEB", result, calls);
    expectHigherOrderStopEscapesToFirstOrder(log, result);
}

// An image that rests in the hollow has no force and no negative mode. The
// search returned it as a converged saddle.
TEST(VibrationalIndexPath, BandLeavesAMinimumOnTopOfTheBarrier)
{
    using gpr::neb::NEBMode;
    const HollowTop surface;
    const Eigen::VectorXd reactant = surface.position(-1.0, 0.0);
    const Eigen::VectorXd product = surface.position(1.0, 0.0);
    auto oracle = [&](const Eigen::VectorXd& x) { return surface.evaluate(x); };
    auto config = bandConfig(surface);
    config.max_outer_iter = kResumedOuterBudget;
    config.initial_path.row(1) =
        surface.position(HollowTop::kHollow, 0.0).transpose();
    const auto expectSaddle = [&](const gpr::neb::GPNEBResult& result,
                                  const std::string& log) {
        EXPECT_NE(log.find("the image is in a minimum"), std::string::npos);
        EXPECT_NE(log.find("the band resumes"), std::string::npos);
        EXPECT_TRUE(result.converged);
        EXPECT_TRUE(result.force_stop_certified);
        EXPECT_FALSE(result.force_stop_inconclusive);
        EXPECT_FALSE(result.index_refused);
        EXPECT_FALSE(result.index_continue);
        EXPECT_EQ(result.index_negative, 1);
        EXPECT_EQ(result.index_unresolved, 0);
        ASSERT_TRUE(result.path);
        // The force tolerance of the search leaves 0.03 on either side of a
        // saddle.
        const auto& climbing = result.path->image(result.max_energy_image);
        EXPECT_NEAR(std::abs(surface.along(climbing.positions)),
                    HollowTop::kSaddle, 0.013 + 0.03);
        EXPECT_LT(result.returned_true_force, config.conv_tol);
    };
    for (const auto mode: {NEBMode::Standard, NEBMode::GP_AIE, NEBMode::GP_OIE,
                           NEBMode::GP_LOCAL}) {
        for (const bool backward: {false, true}) {
            SCOPED_TRACE(::testing::Message()
                         << "mode=" << static_cast<int>(mode)
                         << " backward=" << backward);
            gpr::neb::resetForceStopStencilCache();
            auto searched = config;
            searched.mode = mode;
            if (backward)
                searched.initial_path.row(0).swap(searched.initial_path.row(2));
            std::string log;
            gpr::neb::GPNEBResult result;
            {
                CoutCapture capture;
                result =
                    gpr::neb::gpNEB(oracle, backward ? product : reactant,
                                    backward ? reactant : product, 1, searched);
                log = capture.text();
            }
            expectSaddle(result, log);
        }
    }

    gpr::neb::resetForceStopStencilCache();
    gpr::neb::ActiveLearningSession session;
    session.gp_setup = config.gp_setup;
    gpr::neb::OCINEBConfig oci;
    oci.use_mmf = false;
    std::string log;
    gpr::neb::OCINEBResult result;
    {
        CoutCapture capture;
        result = gpr::neb::runOCINEBRefined(oracle, reactant, product, 1,
                                            config, oci, session);
        log = capture.text();
    }
    SCOPED_TRACE("OCINEB");
    expectSaddle(result.neb_result, log);
}

// The place where the band goes on has no energy and no force yet. Without
// budget left the band returns the image it measured.
TEST(VibrationalIndexPath, SpentBandReturnsTheMinimumItMeasured)
{
    const HollowTop surface;
    auto config = bandConfig(surface);
    config.max_outer_iter = 1;
    config.initial_path.row(1) =
        surface.position(HollowTop::kHollow, 0.0).transpose();
    gpr::neb::resetForceStopStencilCache();
    auto oracle = [&](const Eigen::VectorXd& x) { return surface.evaluate(x); };
    gpr::neb::GPNEBResult result;
    {
        CoutCapture capture;
        result = gpr::neb::gpNEB(oracle, surface.position(-1.0, 0.0),
                                 surface.position(1.0, 0.0), 1, config);
    }
    EXPECT_FALSE(result.converged);
    EXPECT_EQ(result.stop_reason, gpr::neb::GPNEBStopReason::IterationBudget);
    EXPECT_TRUE(result.index_refused);
    EXPECT_FALSE(result.index_continue);
    EXPECT_FALSE(result.force_stop_certified);
    EXPECT_EQ(result.index_negative, 0);
    ASSERT_TRUE(result.path);
    const auto& climbing = result.path->image(result.max_energy_image);
    ASSERT_TRUE(climbing.evaluated);
    EXPECT_NEAR(surface.along(climbing.positions), HollowTop::kHollow, 1e-12);
    const auto measured = surface.evaluate(climbing.positions);
    EXPECT_DOUBLE_EQ(climbing.energy, measured.first);
    EXPECT_DOUBLE_EQ(result.returned_true_force,
                     result.path->forceMagnitude(measured.second));
}

// A minimum below both endpoints has no barrier beside it.
TEST(VibrationalIndexPath, MinimumWithoutAHigherPointIsRefused)
{
    const Surface surface;
    gpr::neb::NEBOracle bowl = [&](const Eigen::VectorXd& x) {
        const Eigen::VectorXd q =
            surface.vibrational.transpose() * (x - surface.reference);
        return std::pair<double, Eigen::VectorXd>{0.5 * q.squaredNorm(),
                                                  surface.vibrational * q};
    };
    gpr::neb::GPNEBResult result;
    result.converged = true;
    result.stop_reason = gpr::neb::GPNEBStopReason::Converged;
    result.max_energy_image = 1;
    result.path = std::make_unique<gpr::neb::NEBPath>(
        surface.position(-1.0, 0.0), surface.position(1.0, 0.0), 1);
    for (int i = 0; i < 3; ++i) {
        auto& image = result.path->image(i);
        std::tie(image.energy, image.gradient) = bowl(image.positions);
        image.evaluated = true;
    }
    const auto& climbing = result.path->image(1);
    const Eigen::VectorXd stopped_at = climbing.positions;
    const auto config = bandConfig(surface);
    const auto atoms = atomsFor(surface.reference);
    gpr::neb::resetForceStopStencilCache();
    gpr::neb::certifyForceStoppedNeb(result, bowl, config, &atoms);
    EXPECT_TRUE(result.index_checked);
    EXPECT_EQ(result.index_negative, 0);
    EXPECT_EQ(result.index_unresolved, 0);
    EXPECT_FALSE(result.converged);
    EXPECT_EQ(result.stop_reason, gpr::neb::GPNEBStopReason::Unspecified);
    EXPECT_TRUE(result.index_refused);
    EXPECT_FALSE(result.index_continue);
    EXPECT_FALSE(result.force_stop_inconclusive);
    EXPECT_FALSE(result.force_stop_certified);
    EXPECT_TRUE(climbing.evaluated);
    EXPECT_EQ(climbing.positions, stopped_at);
}

// A refused geometry is not a converged stop. A search that a limit had
// already ended keeps the limit as its reason.
TEST(VibrationalIndexPath, WithdrawnConvergenceIsNoStopReason)
{
    using gpr::neb::GPNEBConvergenceStatus;
    using gpr::neb::GPNEBStopReason;
    gpr::neb::GPNEBResult result;
    result.converged = true;
    result.convergence_status = GPNEBConvergenceStatus::ForceTolerance;
    result.stop_reason = GPNEBStopReason::Converged;
    result.withdrawConvergence();
    EXPECT_FALSE(result.converged);
    EXPECT_EQ(result.convergence_status, GPNEBConvergenceStatus::NotConverged);
    EXPECT_EQ(result.stop_reason, GPNEBStopReason::Unspecified);

    for (const auto limit:
         {GPNEBStopReason::IterationBudget, GPNEBStopReason::WallClockLimit}) {
        result.stop_reason = limit;
        result.withdrawConvergence();
        EXPECT_EQ(result.stop_reason, limit);
    }
}

// The resumed band continues on the rows its search measured. Without a
// session each pass built an empty model: the resumed band measured both
// endpoints again and fitted three rows, the tied minima and the stepped
// image, so the hyperprior alone set its length scale.
TEST(VibrationalIndexPath, ResumedBandKeepsTheRowsItMeasured)
{
    gpr::neb::resetForceStopStencilCache();
    Surface surface;
    const Eigen::VectorXd reactant = surface.position(-1.0, 0.0);
    const Eigen::VectorXd product = surface.position(1.0, 0.0);
    int endpoint_calls = 0;
    auto oracle = [&](const Eigen::VectorXd& x) {
        if (x == reactant || x == product) ++endpoint_calls;
        return surface.evaluate(x);
    };
    auto config = bandConfig(surface);
    std::string log;
    {
        CoutCapture capture;
        (void)gpr::neb::gpNEB(oracle, reactant, product, 1, config);
        log = capture.text();
    }
    ASSERT_NE(log.find("the band resumes"), std::string::npos);
    EXPECT_EQ(endpoint_calls, 2);
}

// A band its outer budget stops reports the oracle force at the geometry
// it returns, as a converged band does. It reported NaN.
TEST(VibrationalIndexPath, BudgetStopReportsTheReturnedForce)
{
    Surface surface;
    const Eigen::VectorXd reactant = surface.position(-1.0, 0.0);
    const Eigen::VectorXd product = surface.position(1.0, 0.0);
    for (const auto mode:
         {gpr::neb::NEBMode::GP_OIE, gpr::neb::NEBMode::Standard}) {
        auto config = bandConfig(surface);
        config.mode = mode;
        config.force_stop_certificate = false;
        config.initial_path.row(1) = surface.position(0.3, 0.0).transpose();
        config.max_outer_iter = 1;
        auto oracle = [&](const Eigen::VectorXd& x) {
            return surface.evaluate(x);
        };
        gpr::neb::GPNEBResult result;
        {
            CoutCapture capture;
            result = gpr::neb::gpNEB(oracle, reactant, product, 1, config);
        }
        ASSERT_FALSE(result.converged);
        EXPECT_EQ(result.stop_reason,
                  gpr::neb::GPNEBStopReason::IterationBudget);
        ASSERT_TRUE(result.path);
        const int image = result.max_energy_image;
        ASSERT_GT(image, 0);
        ASSERT_LT(image, result.path->numImages() - 1);
        const auto measured =
            surface.evaluate(result.path->image(image).positions);
        EXPECT_DOUBLE_EQ(result.returned_true_force,
                         result.path->forceMagnitude(measured.second));
    }
}

// Without the request the band returns the climbing image its force loop
// stopped on, as a plain band does: nothing is measured after the force
// stop, on gpNEB or on OCI-NEB, and the index is left to the caller.
TEST(VibrationalIndexPath, UnrequestedCertificateReturnsAtTheForceStop)
{
    Surface surface;
    auto config = bandConfig(surface);
    config.force_stop_certificate = false;

    gpr::neb::resetForceStopStencilCache();
    int calls = 0;
    auto oracle = [&](const Eigen::VectorXd& x) {
        ++calls;
        return surface.evaluate(x);
    };
    std::string log;
    gpr::neb::GPNEBResult band;
    {
        CoutCapture capture;
        band = gpr::neb::gpNEB(oracle, surface.position(-1.0, 0.0),
                               surface.position(1.0, 0.0), 1, config);
        log = capture.text();
    }
    report("gpNEB unrequested", band, calls);
    EXPECT_TRUE(band.converged);
    EXPECT_FALSE(band.index_checked);
    EXPECT_FALSE(band.index_refused);
    EXPECT_FALSE(band.index_continue);
    EXPECT_FALSE(band.force_stop_certified);
    EXPECT_FALSE(band.force_stop_hand_off);
    EXPECT_FALSE(band.force_stop_deferred);
    EXPECT_EQ(band.force_stop_certificate_calls, 0);
    EXPECT_EQ(band.index_gate_true_calls, 0);
    EXPECT_EQ(band.oracle_calls_validation, 0);
    EXPECT_EQ(band.oracle_calls, calls);
    EXPECT_EQ(log.find("force-stop stencil"), std::string::npos);
    EXPECT_EQ(log.find("min-mode escape"), std::string::npos);
    // The explicit entry is inert as well.
    const int after_search = calls;
    gpr::neb::NEBOracle neb_oracle = oracle;
    gpr::neb::certifyForceStoppedNeb(band, neb_oracle, config, nullptr);
    EXPECT_EQ(calls, after_search);
    EXPECT_EQ(band.force_stop_certificate_calls, 0);

    // The requested search on the same surface pays for the stencil, so
    // the unrequested one is strictly cheaper.
    gpr::neb::resetForceStopStencilCache();
    auto asked = config;
    asked.force_stop_certificate = true;
    int asked_calls = 0;
    auto asked_oracle = [&](const Eigen::VectorXd& x) {
        ++asked_calls;
        return surface.evaluate(x);
    };
    gpr::neb::GPNEBResult certified;
    {
        CoutCapture capture;
        certified = gpr::neb::gpNEB(asked_oracle, surface.position(-1.0, 0.0),
                                    surface.position(1.0, 0.0), 1, asked);
    }
    EXPECT_GT(certified.force_stop_certificate_calls, 0);
    EXPECT_LT(calls, asked_calls);

    gpr::neb::resetForceStopStencilCache();
    int oci_calls = 0;
    auto oci_oracle = [&](const Eigen::VectorXd& x) {
        ++oci_calls;
        return surface.evaluate(x);
    };
    gpr::neb::ActiveLearningSession session;
    session.gp_setup = config.gp_setup;
    gpr::neb::OCINEBConfig oci;
    oci.use_mmf = false;
    gpr::neb::OCINEBResult result;
    {
        CoutCapture capture;
        result = gpr::neb::runOCINEBRefined(
            oci_oracle, surface.position(-1.0, 0.0), surface.position(1.0, 0.0),
            1, config, oci, session);
        log = capture.text();
    }
    report("OCINEB unrequested", result.neb_result, oci_calls);
    EXPECT_TRUE(result.neb_result.converged);
    EXPECT_FALSE(result.neb_result.index_checked);
    EXPECT_FALSE(result.neb_result.index_refused);
    EXPECT_EQ(result.neb_result.force_stop_certificate_calls, 0);
    EXPECT_EQ(result.neb_result.index_gate_true_calls, 0);
    EXPECT_EQ(log.find("force-stop stencil"), std::string::npos);
}

TEST(VibrationalIndexPath, OcinebRefusesAnIndexTwoClimbingImage)
{
    gpr::neb::resetForceStopStencilCache();
    Surface surface;
    int calls = 0;
    auto oracle = [&](const Eigen::VectorXd& x) {
        ++calls;
        return surface.evaluate(x);
    };
    auto config = bandConfig(surface);
    config.max_outer_iter = kResumedOuterBudget;
    gpr::neb::ActiveLearningSession session;
    session.gp_setup = config.gp_setup;
    gpr::neb::OCINEBConfig oci;
    oci.use_mmf = false;
    std::string log;
    gpr::neb::OCINEBResult result;
    {
        CoutCapture capture;
        result = gpr::neb::runOCINEBRefined(oracle, surface.position(-1.0, 0.0),
                                            surface.position(1.0, 0.0), 1,
                                            config, oci, session);
        log = capture.text();
    }
    report("OCINEB", result.neb_result, calls);
    expectHigherOrderStopEscapesToFirstOrder(log, result.neb_result);
}
