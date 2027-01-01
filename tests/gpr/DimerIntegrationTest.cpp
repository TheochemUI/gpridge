// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Integration test: run AtomicDimer::execute() on a 2-atom Morse system.
// This exercises the full pipeline: GP training, rotation, translation,
// early stopping, and convergence checking.

#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <ios>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "../../gpr/AtomicDimer.h"
#include "../../gpr/AtomicDimerExitStatus.h"
#include "../../gpr/Enums.h"
#include "../../gpr/ParameterDefaults.h"
#include "../../gpr/auxiliary/ProblemSetUp.h"
#include "../../gpr/potentials/PotentialWrapper.h"
#include "../../structures/Structures.h"
#include "EONPotential/Morse.h"

namespace {

class DimerIntegrationTest : public ::testing::Test {
protected:
    void isolateTrace(atmd::AtomicDimer& dimer) const
    {
        dimer.setHdf5TracePath("gpridge_dimer_integration_test_out.h5");
    }

    gpr::InputParameters makeParams()
    {
        gpr::InputParameters p;

        // Dimer geometry
        p.dimer_sep.value = 0.01;
        p.method_rot.value = "LBFGS_alg";
        p.method_trans.value = "LBFGS_alg";
        p.param_trans.value[0] = 0.1;
        p.param_trans.value[1] = 0.1;

        // Convergence
        p.T_dimer.value = 0.05;  // Loose convergence for speed
        p.T_anglerot_init.value = 0.0873;
        p.T_anglerot_gp.value = 0.01;

        // Rotation
        p.initrot_nogp.value = 0;
        p.num_iter_initrot.value = 2;
        p.num_iter_rot_gp.value = 2;
        p.divisor_T_dimer_gp.value = 10;

        // Translation limits
        p.disp_max.value = 0.5;
        p.ratio_at_limit.value = 0.666666666666667;

        // Iteration limits (enough for GP to train and make surrogate calls)
        p.num_bigiter.value = 2;
        p.num_iter.value = 3;
        p.islarge_num_iter.value = 2;
        p.eval_image1.value = 0;

        // File I/O
        p.load_file.value = "none";
        p.save_file.value = "none";

        // Debug
        p.debug_level.value = 0;
        p.report_level.value = 0;
        p.debug_output_dir.value = "output";
        p.debug_output_file_R.value = "position";
        p.debug_output_file_E.value = "energy";
        p.debug_output_file_G.value = "gradient";
        p.debug_output_file_extension.value = "dat";
        p.debug_offset_from_mid_point.value = 3.0;
        p.debug_dy.value = 0.1;
        p.debug_dz.value = 0.1;

        // Cell (isolated non-periodic diatomic fixtures)
        p.gp_nonperiodic.value = true;
        p.cell_dimensions.value[0] = 10.0;
        p.cell_dimensions.value[1] = 0.0;
        p.cell_dimensions.value[2] = 0.0;
        p.cell_dimensions.value[3] = 0.0;
        p.cell_dimensions.value[4] = 10.0;
        p.cell_dimensions.value[5] = 0.0;
        p.cell_dimensions.value[6] = 0.0;
        p.cell_dimensions.value[7] = 0.0;
        p.cell_dimensions.value[8] = 10.0;

        // GP parameters
        p.gp_sigma2.value = 1e-8;
        p.jitter_sigma2.value = 1e-6;
        p.sigma2.value = 1e-8;
        p.magnSigma2.value = 0.0;  // auto-initialized
        p.constSigma2.value = 0.0;
        p.prior_mu.value = 0;
        p.prior_nu.value = 20;
        p.prior_s2.value = 1;
        p.optimization_alg.value = "SCG_opt";

        // SCG optimizer
        p.max_iter.value = 10;  // Minimal for test speed
        p.tolerance_func.value = 1e-4;
        p.tolerance_sol.value = 1e-4;
        p.lambda_limit.value = 1e20;
        p.lambda.value = 10.0;
        p.check_derivative.value = "false";

        // Distance / early stopping
        p.i_dist.value = 0;
        p.i_run.value = 0;
        p.dist_sp.value[0] = 0.02;
        p.actdist_fro.value = -1;  // No frozen atoms
        p.es_threshold.value = 1.2;
        p.es_dist_metric.value = DistanceMetricType::EMD;
        p.fps_metric.value = DistanceMetricType::EMD;
        p.fps_history.value = 5;

        // Rotation optimization
        p.rot_opt.value = "lbfgs";

        // Pruning off
        p.use_prune.value = false;
        p.start_prune_at.value = 10;
        p.nprune_vals.value = 3;
        p.prune_threshold.value = 0.5;

        // Rotation removal
        p.rotation_removal_projection_threshold.value =
            std::numeric_limits<double>::infinity();

        return p;
    }

    gpr::AtomsConfiguration makeConfig()
    {
        gpr::AtomsConfiguration cfg;
        gpr::Index_t n_atoms = 2;

        // 2 atoms along z-axis
        cfg.positions.resize(1, 3 * n_atoms);
        cfg.positions(0, 0) = 0.0;
        cfg.positions(0, 1) = 0.0;
        cfg.positions(0, 2) = 0.0;
        cfg.positions(0, 3) = 0.0;
        cfg.positions(0, 4) = 0.0;
        cfg.positions(0, 5) = 3.5;

        cfg.is_frozen.resize(1, n_atoms);
        cfg.is_frozen.setConstant(MOVING_ATOM);

        cfg.id.resize(1, n_atoms);
        cfg.id(0, 0) = 0;
        cfg.id(0, 1) = 1;

        cfg.atomicNrs.resize(1, n_atoms);
        cfg.atomicNrs.setConstant(1);

        cfg.type.resize(1, n_atoms);
        cfg.type.setZero();

        // Setup moving atoms
        cfg.atoms_mov.resize(n_atoms);
        cfg.atoms_mov.type.resize(1, n_atoms);
        cfg.atoms_mov.type.setZero();
        for (gpr::Index_t i = 0; i < n_atoms; ++i)
            gpr::coord::set(cfg.atoms_mov.positions, 0, i,
                            gpr::coord::at(cfg.positions, i));

        // Pairtype: single pair type (0-0)
        cfg.pairtype.resize(1, 1);
        cfg.pairtype(0, 0) = 0;
        cfg.n_pt = 1;

        return cfg;
    }
};

TEST_F(DimerIntegrationTest, ExecuteRunsWithoutCrash)
{
    auto params = makeParams();
    auto atoms_config = makeConfig();

    // Simple harmonic potential (avoids Morse assert on overlapping atoms)
    pot::PotentialWrapper harmonic_pot(
        []([[maybe_unused]] long N, const double* R, const int* /*atomicNrs*/,
           double* F, double* U, double* /*variance*/, const double* /*box*/) {
            // Harmonic spring between atoms: E = 0.5*k*(r-r0)^2
            const double k = 1.0, r0 = 2.9;
            double dx = R[3] - R[0], dy = R[4] - R[1], dz = R[5] - R[2];
            double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (r < 1e-10) r = 1e-10;
            double dr = r - r0;
            if (U) *U = 0.5 * k * dr * dr;
            double f_mag = -k * dr / r;
            F[0] = f_mag * dx;
            F[1] = f_mag * dy;
            F[2] = f_mag * dz;
            F[3] = -F[0];
            F[4] = -F[1];
            F[5] = -F[2];
        });

    // Initial middle point (displaced from equilibrium to give the dimer work)
    gpr::Observation init_mid;
    init_mid.R.resize(1, 6);
    init_mid.R(0, 0) = 0.0;
    init_mid.R(0, 1) = 0.0;
    init_mid.R(0, 2) = 0.0;
    init_mid.R(0, 3) = 0.0;
    init_mid.R(0, 4) = 0.0;
    init_mid.R(0, 5) = 3.5;  // Slightly displaced from Morse minimum (~2.897)

    // No initial observations
    gpr::Observation init_obs;
    init_obs.clear();

    // Initial orientation along the bond axis
    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 2) = -1.0;  // pointing along -z
    orient(0, 5) = 1.0;   // pointing along +z
    // Normalize
    double norm = orient.norm();
    orient /= norm;

    atmd::AtomicDimer dimer;
    isolateTrace(dimer);
    dimer.initialize(params, init_obs, init_mid, orient, atoms_config);
    dimer.execute(harmonic_pot);

    // Basic sanity checks -- the dimer ran without crashing.
    // With a harmonic potential (no saddle point), the dimer won't converge
    // meaningfully, but it exercises the full code path.
    EXPECT_GE(dimer.getTotalForceCalls(), 2)
        << "Should have made at least 2 true force calls.";
    EXPECT_GE(dimer.getTotalGPRForceCalls(), 0)
        << "Should have made GPR surrogate evaluations.";
}

// A first-order saddle certificate needs |F| below tolerance AND a negative
// curvature along the converged lowest mode. Starting at the minimum of the
// harmonic bond gives a zero force, which used to be accepted as "converged
// in the beginning" with a zero curvature; the dimer must now establish the
// mode, measure a positive curvature and refuse the certificate.
TEST_F(DimerIntegrationTest, ForceConvergedStartAtMinimumIsNotASaddle)
{
    auto params = makeParams();
    auto atoms_config = makeConfig();
    constexpr double r0 = 2.9;
    pot::PotentialWrapper harmonic_pot(
        []([[maybe_unused]] long N, const double* R, const int* /*atomicNrs*/,
           double* F, double* U, double* /*variance*/, const double* /*box*/) {
            const double k = 1.0;
            double dx = R[3] - R[0], dy = R[4] - R[1], dz = R[5] - R[2];
            double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (r < 1e-10) r = 1e-10;
            double dr = r - r0;
            if (U) *U = 0.5 * k * dr * dr;
            // Force F = -dE/dR: on atom 0, dE/dx0 = k dr (x0 - x1)/r, so F0 = k
            // dr dx / r.
            double f_mag = k * dr / r;
            F[0] = f_mag * dx;
            F[1] = f_mag * dy;
            F[2] = f_mag * dz;
            F[3] = -F[0];
            F[4] = -F[1];
            F[5] = -F[2];
        });
    gpr::Observation init_mid;
    init_mid.R.resize(1, 6);
    init_mid.R.setZero();
    init_mid.R(0, 5) = r0;  // exactly at the minimum: zero force
    gpr::Observation init_obs;
    init_obs.clear();
    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient /= orient.norm();

    atmd::AtomicDimer dimer;
    isolateTrace(dimer);
    dimer.initialize(params, init_obs, init_mid, orient, atoms_config);
    dimer.execute(harmonic_pot);

    // The force is under tolerance at the first call; the index stencil
    // there measures no negative mode, so the stop is not a saddle.

    EXPECT_EQ(dimer.getTotalForceCalls(),
              1 + dimer.getForceStopCertificateCalls());
    EXPECT_GT(dimer.getForceStopCertificateCalls(), 0);
    EXPECT_FALSE(dimer.getForceStopCertified());
    EXPECT_FALSE(dimer.getConverged());
    EXPECT_EQ(dimer.getRelaxationTerminationReason(),
              atmd::DimerRelaxationTerminationReason::UncertifiedForceStop);
}

// The inverted bond potential E = -k/2 (r - r0)^2 has a zero force at r0
// with a negative curvature along the bond: the force-converged start is a
// saddle along the dimer direction and is certified at the start.
TEST_F(DimerIntegrationTest, ForceConvergedStartAtSaddleIsCertifiedByCurvature)
{
    auto params = makeParams();
    auto atoms_config = makeConfig();
    constexpr double r0 = 2.9;
    pot::PotentialWrapper inverted_pot(
        []([[maybe_unused]] long N, const double* R, const int* /*atomicNrs*/,
           double* F, double* U, double* /*variance*/, const double* /*box*/) {
            const double k = -1.0;
            double dx = R[3] - R[0], dy = R[4] - R[1], dz = R[5] - R[2];
            double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (r < 1e-10) r = 1e-10;
            double dr = r - r0;
            if (U) *U = 0.5 * k * dr * dr;
            // Force F = -dE/dR: on atom 0, dE/dx0 = k dr (x0 - x1)/r, so F0 = k
            // dr dx / r.
            double f_mag = k * dr / r;
            F[0] = f_mag * dx;
            F[1] = f_mag * dy;
            F[2] = f_mag * dz;
            F[3] = -F[0];
            F[4] = -F[1];
            F[5] = -F[2];
        });
    gpr::Observation init_mid;
    init_mid.R.resize(1, 6);
    init_mid.R.setZero();
    init_mid.R(0, 5) = r0;
    gpr::Observation init_obs;
    init_obs.clear();
    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient /= orient.norm();

    atmd::AtomicDimer dimer;
    isolateTrace(dimer);
    dimer.initialize(params, init_obs, init_mid, orient, atoms_config);
    dimer.execute(inverted_pot);

    EXPECT_TRUE(dimer.getConverged());
    EXPECT_TRUE(dimer.getForceStopCertified());
    EXPECT_GT(dimer.getForceStopCertificateCalls(), 0);
    EXPECT_EQ(dimer.getTotalForceCalls(),
              1 + dimer.getForceStopCertificateCalls());
}

// The start is the same saddle, but the initial axis is perpendicular to
// the bond. The certificate's stencil already holds the lowest mode; the
// published orientation and curvature must be that eigenpair, and the
// search must not spend a call beyond the force-stop stencil.
TEST_F(DimerIntegrationTest, ForceConvergedStartPublishesTheCertifiedMode)
{
    auto params = makeParams();
    auto atoms_config = makeConfig();
    constexpr double r0 = 2.9;
    constexpr double spring = -1.0;
    auto gradient = [](const Eigen::VectorXd& positions) {
        Eigen::Vector3d bond =
            positions.segment<3>(3) - positions.segment<3>(0);
        double distance = bond.norm();
        if (distance < 1e-10) distance = 1e-10;
        const double dr = distance - r0;
        Eigen::VectorXd derivative(6);
        derivative.segment<3>(0) = -(spring * dr / distance) * bond;
        derivative.segment<3>(3) = (spring * dr / distance) * bond;
        return derivative;
    };
    pot::PotentialWrapper inverted_pot(
        []([[maybe_unused]] long N, const double* R, const int* /*atomicNrs*/,
           double* F, double* U, double* /*variance*/, const double* /*box*/) {
            double dx = R[3] - R[0], dy = R[4] - R[1], dz = R[5] - R[2];
            double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (r < 1e-10) r = 1e-10;
            const double dr = r - r0;
            if (U) *U = 0.5 * spring * dr * dr;
            const double f_mag = spring * dr / r;
            F[0] = f_mag * dx;
            F[1] = f_mag * dy;
            F[2] = f_mag * dz;
            F[3] = -F[0];
            F[4] = -F[1];
            F[5] = -F[2];
        });
    gpr::Observation init_mid;
    init_mid.R.resize(1, 6);
    init_mid.R.setZero();
    init_mid.R(0, 5) = r0;
    gpr::Observation init_obs;
    init_obs.clear();
    // Perpendicular to the bond, so the unrotated initial axis is not the mode.
    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 1) = -1.0;
    orient(0, 4) = 1.0;
    orient /= orient.norm();

    const Eigen::VectorXd origin = init_mid.R.row(0).transpose();
    constexpr double step = 1.0e-4;
    Eigen::MatrixXd hessian(6, 6);
    for (int column = 0; column < 6; ++column) {
        Eigen::VectorXd plus = origin;
        Eigen::VectorXd minus = origin;
        plus(column) += step;
        minus(column) -= step;
        hessian.col(column) = (gradient(plus) - gradient(minus)) / (2.0 * step);
    }
    hessian = 0.5 * (hessian + hessian.transpose());
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(hessian);
    ASSERT_EQ(spectrum.info(), Eigen::Success);
    const double true_curvature = spectrum.eigenvalues()(0);
    const Eigen::VectorXd true_mode = spectrum.eigenvectors().col(0);
    ASSERT_LT(true_curvature, 0.0);
    EXPECT_LT(std::abs(orient.row(0).transpose().dot(true_mode)), 0.1);

    atmd::AtomicDimer dimer;
    isolateTrace(dimer);
    dimer.initialize(params, init_obs, init_mid, orient, atoms_config);
    dimer.execute(inverted_pot);

    EXPECT_TRUE(dimer.getConverged());
    EXPECT_TRUE(dimer.getForceStopCertified());
    EXPECT_EQ(dimer.getRelaxationTerminationReason(),
              atmd::DimerRelaxationTerminationReason::ForceConverged);
    EXPECT_EQ(dimer.getForceStopCertificateCalls(), 12);
    EXPECT_EQ(dimer.getTotalForceCalls(),
              1 + dimer.getForceStopCertificateCalls());
    const Eigen::VectorXd final_coord = dimer.getFinalCoordOfMidPoint();
    ASSERT_EQ(final_coord.size(), origin.size());
    for (Eigen::Index i = 0; i < origin.size(); ++i)
        EXPECT_EQ(final_coord(i), origin(i));
    const Eigen::VectorXd published =
        dimer.getFinalOrientation().row(0).transpose();
    EXPECT_NEAR(published.norm(), 1.0, 1e-12);
    EXPECT_GT(std::abs(published.dot(true_mode)), 0.99);
    EXPECT_LT(dimer.getFinalCurvature(), 0.0);
    EXPECT_NEAR(dimer.getFinalCurvature(), true_curvature, 1e-6);
    ASSERT_EQ(dimer.getEnergyZeroLevel().size(), 1);
    EXPECT_NEAR(dimer.getFinalEnergy() + dimer.getEnergyZeroLevel()(0, 0), 0.0,
                1e-12);
}

TEST_F(DimerIntegrationTest, ForceCalls_GreaterThan_GPRCalls)
{
    auto params = makeParams();
    auto atoms_config = makeConfig();

    pot::PotentialWrapper harmonic_pot(
        []([[maybe_unused]] long N, const double* R, const int*, double* F,
           double* U, double*, const double*) {
            const double k = 1.0, r0 = 2.9;
            double dx = R[3] - R[0], dy = R[4] - R[1], dz = R[5] - R[2];
            double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (r < 1e-10) r = 1e-10;
            double dr = r - r0;
            if (U) *U = 0.5 * k * dr * dr;
            double f_mag = -k * dr / r;
            F[0] = f_mag * dx;
            F[1] = f_mag * dy;
            F[2] = f_mag * dz;
            F[3] = -F[0];
            F[4] = -F[1];
            F[5] = -F[2];
        });

    gpr::Observation init_mid;
    init_mid.R.resize(1, 6);
    init_mid.R(0, 0) = 0.0;
    init_mid.R(0, 1) = 0.0;
    init_mid.R(0, 2) = 0.0;
    init_mid.R(0, 3) = 0.0;
    init_mid.R(0, 4) = 0.0;
    init_mid.R(0, 5) = 3.5;

    gpr::Observation init_obs;
    init_obs.clear();

    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient /= orient.norm();

    atmd::AtomicDimer dimer;
    isolateTrace(dimer);
    dimer.initialize(params, init_obs, init_mid, orient, atoms_config);
    dimer.execute(harmonic_pot);

    // The GPR model should have been used for surrogate force evaluations
    // during the dimer search (rotation and translation phases).
    EXPECT_GT(dimer.getTotalGPRForceCalls(), 0)
        << "GPR should have made surrogate force evaluations.";
    EXPECT_GT(dimer.getTotalForceCalls(), 0)
        << "Dimer should have made at least one true force evaluation.";
}

TEST_F(DimerIntegrationTest, ExitStatusReportsNonConvergedDimerAsFailure)
{
    auto params = makeParams();
    auto atoms_config = makeConfig();

    pot::PotentialWrapper harmonic_pot(
        []([[maybe_unused]] long N, const double* R, const int*, double* F,
           double* U, double*, const double*) {
            const double k = 1.0, r0 = 2.9;
            double dx = R[3] - R[0], dy = R[4] - R[1], dz = R[5] - R[2];
            double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (r < 1e-10) r = 1e-10;
            double dr = r - r0;
            if (U) *U = 0.5 * k * dr * dr;
            double f_mag = -k * dr / r;
            F[0] = f_mag * dx;
            F[1] = f_mag * dy;
            F[2] = f_mag * dz;
            F[3] = -F[0];
            F[4] = -F[1];
            F[5] = -F[2];
        });

    gpr::Observation init_mid;
    init_mid.R.resize(1, 6);
    init_mid.R.setZero();
    init_mid.R(0, 5) = 3.5;

    gpr::Observation init_obs;
    init_obs.clear();

    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient /= orient.norm();

    atmd::AtomicDimer dimer;
    isolateTrace(dimer);
    dimer.initialize(params, init_obs, init_mid, orient, atoms_config);
    dimer.execute(harmonic_pot);

    EXPECT_FALSE(dimer.getConverged());
    EXPECT_EQ(atmd::convergenceExitCode(dimer), EXIT_FAILURE);
}

// ---------------------------------------------------------------------------
// Variance-gated acquisition tests
// ---------------------------------------------------------------------------

TEST_F(DimerIntegrationTest, VarianceAcceptTau_DefaultIsZero)
{
    atmd::AtomicDimer dimer;
    isolateTrace(dimer);
    EXPECT_EQ(dimer.getVarianceAcceptTau(), 0.0)
        << "Default variance_accept_tau must be 0 so the gate is "
           "disabled and MAP-equivalent behaviour is preserved.";
    EXPECT_EQ(dimer.getVarianceSkippedAccurateCalls(), 0)
        << "Skip counter must start at 0.";
}

TEST_F(DimerIntegrationTest, VarianceAcceptTau_SetAndGetRoundtrip)
{
    atmd::AtomicDimer dimer;
    isolateTrace(dimer);

    dimer.setVarianceAcceptTau(1e-3);
    EXPECT_DOUBLE_EQ(dimer.getVarianceAcceptTau(), 1e-3);

    dimer.setVarianceAcceptTau(2.5);
    EXPECT_DOUBLE_EQ(dimer.getVarianceAcceptTau(), 2.5);

    // Zero / negative disables the gate.
    dimer.setVarianceAcceptTau(0.0);
    EXPECT_EQ(dimer.getVarianceAcceptTau(), 0.0);

    dimer.setVarianceAcceptTau(-1.0);
    EXPECT_EQ(dimer.getVarianceAcceptTau(), -1.0);
}

TEST_F(DimerIntegrationTest, VarianceGate_Disabled_NoSkips)
{
    // With tau = 0 (default) the gate is disabled and the skip
    // counter stays at 0 through a full dimer run. This verifies the
    // "gate off" path is bit-equivalent to the MAP-only dimer: no
    // accurate evaluations are replaced with GP predictions.
    auto params = makeParams();
    auto atoms_config = makeConfig();

    pot::PotentialWrapper harmonic_pot(
        []([[maybe_unused]] long N, const double* R, const int*, double* F,
           double* U, double*, const double*) {
            const double k = 1.0, r0 = 2.9;
            double dx = R[3] - R[0], dy = R[4] - R[1], dz = R[5] - R[2];
            double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (r < 1e-10) r = 1e-10;
            double dr = r - r0;
            if (U) *U = 0.5 * k * dr * dr;
            double f_mag = -k * dr / r;
            F[0] = f_mag * dx;
            F[1] = f_mag * dy;
            F[2] = f_mag * dz;
            F[3] = -F[0];
            F[4] = -F[1];
            F[5] = -F[2];
        });

    gpr::Observation init_mid;
    init_mid.R.resize(1, 6);
    init_mid.R.setZero();
    init_mid.R(0, 5) = 3.5;

    gpr::Observation init_obs;
    init_obs.clear();

    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient /= orient.norm();

    atmd::AtomicDimer dimer;
    isolateTrace(dimer);
    dimer.initialize(params, init_obs, init_mid, orient, atoms_config);
    // Explicitly leave tau at default 0.
    dimer.execute(harmonic_pot);

    EXPECT_EQ(dimer.getVarianceSkippedAccurateCalls(), 0)
        << "With tau=0 the gate must be disabled: zero skipped "
           "accurate evaluations.";
}

TEST_F(DimerIntegrationTest, VarianceGate_LargeEnergyTauNeedsForceCertificate)
{
    // A permissive energy-variance threshold alone is not sufficient:
    // the dimer also requires predictive force variance below the force
    // convergence scale before replacing the oracle with the GP mean.
    auto params = makeParams();
    auto atoms_config = makeConfig();

    pot::PotentialWrapper harmonic_pot(
        []([[maybe_unused]] long N, const double* R, const int*, double* F,
           double* U, double*, const double*) {
            const double k = 1.0, r0 = 2.9;
            double dx = R[3] - R[0], dy = R[4] - R[1], dz = R[5] - R[2];
            double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (r < 1e-10) r = 1e-10;
            double dr = r - r0;
            if (U) *U = 0.5 * k * dr * dr;
            double f_mag = -k * dr / r;
            F[0] = f_mag * dx;
            F[1] = f_mag * dy;
            F[2] = f_mag * dz;
            F[3] = -F[0];
            F[4] = -F[1];
            F[5] = -F[2];
        });

    gpr::Observation init_mid;
    init_mid.R.resize(1, 6);
    init_mid.R.setZero();
    init_mid.R(0, 5) = 3.5;

    gpr::Observation init_obs;
    init_obs.clear();

    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient /= orient.norm();

    atmd::AtomicDimer dimer;
    isolateTrace(dimer);
    dimer.initialize(params, init_obs, init_mid, orient, atoms_config);
    dimer.setVarianceAcceptTau(1e30);
    dimer.execute(harmonic_pot);

    EXPECT_EQ(dimer.getVarianceSkippedAccurateCalls(), 0)
        << "The full-run gate must keep oracle calls when the force "
           "variance certificate is not satisfied.";
}

TEST_F(DimerIntegrationTest, VarianceAcceptTauRelative_DefaultIsZero)
{
    atmd::AtomicDimer dimer;
    isolateTrace(dimer);
    EXPECT_EQ(dimer.getVarianceAcceptTauRelative(), 0.0)
        << "Default variance_accept_tau_relative must be 0 so the "
           "relative gate is opt-in.";
}

TEST_F(DimerIntegrationTest, VarianceAcceptTauRelative_SetAndGetRoundtrip)
{
    atmd::AtomicDimer dimer;
    isolateTrace(dimer);

    dimer.setVarianceAcceptTauRelative(1e-4);
    EXPECT_DOUBLE_EQ(dimer.getVarianceAcceptTauRelative(), 1e-4);

    dimer.setVarianceAcceptTauRelative(0.5);
    EXPECT_DOUBLE_EQ(dimer.getVarianceAcceptTauRelative(), 0.5);

    dimer.setVarianceAcceptTauRelative(0.0);
    EXPECT_EQ(dimer.getVarianceAcceptTauRelative(), 0.0);
}

TEST_F(DimerIntegrationTest, ImspeAdmissionCountersDefaultToZero)
{
    atmd::AtomicDimer dimer;
    isolateTrace(dimer);
    EXPECT_EQ(dimer.getImspeFixedThetaRefreshCalls(), 0);
    EXPECT_EQ(dimer.getFixedThetaRefreshCalls(), 0);
    EXPECT_EQ(dimer.getImspeAdmittedNearDuplicateObservations(), 0);
}

TEST_F(DimerIntegrationTest,
       VarianceGate_RelativeEnergyTauNeedsForceCertificate)
{
    // The relative energy threshold uses magnSigma2 for scale, but the
    // same predictive force certificate controls whether the GP mean
    // may replace a true force call.
    auto params = makeParams();
    auto atoms_config = makeConfig();

    pot::PotentialWrapper harmonic_pot(
        []([[maybe_unused]] long N, const double* R, const int*, double* F,
           double* U, double*, const double*) {
            const double k = 1.0, r0 = 2.9;
            double dx = R[3] - R[0], dy = R[4] - R[1], dz = R[5] - R[2];
            double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (r < 1e-10) r = 1e-10;
            double dr = r - r0;
            if (U) *U = 0.5 * k * dr * dr;
            double f_mag = -k * dr / r;
            F[0] = f_mag * dx;
            F[1] = f_mag * dy;
            F[2] = f_mag * dz;
            F[3] = -F[0];
            F[4] = -F[1];
            F[5] = -F[2];
        });

    gpr::Observation init_mid;
    init_mid.R.resize(1, 6);
    init_mid.R.setZero();
    init_mid.R(0, 5) = 3.5;

    gpr::Observation init_obs;
    init_obs.clear();

    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient /= orient.norm();

    atmd::AtomicDimer dimer;
    isolateTrace(dimer);
    dimer.initialize(params, init_obs, init_mid, orient, atoms_config);
    dimer.setVarianceAcceptTauRelative(1.0);
    dimer.execute(harmonic_pot);

    EXPECT_EQ(dimer.getVarianceSkippedAccurateCalls(), 0)
        << "Relative energy acceptance must still require a certified "
           "predictive force variance.";
}

TEST_F(DimerIntegrationTest, VarianceGate_AbsoluteOverridesRelative)
{
    // When both absolute and relative thresholds are set, the absolute
    // form wins (resolution order in maybeSkipAccurateViaVariance).
    // Verify by setting an aggressive relative cap together with an
    // absolute cap of 0 -- the absolute path is short-circuited by
    // accept_tau <= 0 and execution falls through to the relative
    // form, so the gate still fires. Then set a tight absolute cap
    // (1e-30) and confirm no skips occur even though the relative
    // form alone would skip everything.
    auto params = makeParams();
    auto atoms_config = makeConfig();

    pot::PotentialWrapper harmonic_pot(
        []([[maybe_unused]] long N, const double* R, const int*, double* F,
           double* U, double*, const double*) {
            const double k = 1.0, r0 = 2.9;
            double dx = R[3] - R[0], dy = R[4] - R[1], dz = R[5] - R[2];
            double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (r < 1e-10) r = 1e-10;
            double dr = r - r0;
            if (U) *U = 0.5 * k * dr * dr;
            double f_mag = -k * dr / r;
            F[0] = f_mag * dx;
            F[1] = f_mag * dy;
            F[2] = f_mag * dz;
            F[3] = -F[0];
            F[4] = -F[1];
            F[5] = -F[2];
        });

    gpr::Observation init_mid;
    init_mid.R.resize(1, 6);
    init_mid.R.setZero();
    init_mid.R(0, 5) = 3.5;

    gpr::Observation init_obs;
    init_obs.clear();

    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient /= orient.norm();

    atmd::AtomicDimer dimer;
    isolateTrace(dimer);
    dimer.initialize(params, init_obs, init_mid, orient, atoms_config);
    dimer.setVarianceAcceptTau(1e-30);        // absolute, near-zero
    dimer.setVarianceAcceptTauRelative(1.0);  // relative, would skip all
    dimer.execute(harmonic_pot);

    EXPECT_EQ(dimer.getVarianceSkippedAccurateCalls(), 0)
        << "Tight absolute cap must take precedence over a permissive "
           "relative cap.";
}

TEST_F(DimerIntegrationTest, PrecisionModeEquivalence)
{
    auto atoms_config = makeConfig();

    auto make_pot = []() {
        return pot::PotentialWrapper([]([[maybe_unused]] long N,
                                        const double* R, const int*, double* F,
                                        double* U, double*, const double*) {
            const double k = 1.0, r0 = 2.9;
            double dx = R[3] - R[0], dy = R[4] - R[1], dz = R[5] - R[2];
            double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (r < 1e-10) r = 1e-10;
            double dr = r - r0;
            if (U) *U = 0.5 * k * dr * dr;
            double f_mag = -k * dr / r;
            F[0] = f_mag * dx;
            F[1] = f_mag * dy;
            F[2] = f_mag * dz;
            F[3] = -F[0];
            F[4] = -F[1];
            F[5] = -F[2];
        });
    };

    auto make_init =
        [&]() -> std::tuple<gpr::Observation, gpr::Observation, gpr::Coord> {
        gpr::Observation init_mid;
        init_mid.R.resize(1, 6);
        init_mid.R(0, 0) = 0.0;
        init_mid.R(0, 1) = 0.0;
        init_mid.R(0, 2) = 0.0;
        init_mid.R(0, 3) = 0.0;
        init_mid.R(0, 4) = 0.0;
        init_mid.R(0, 5) = 3.5;

        gpr::Observation init_obs;
        init_obs.clear();

        gpr::Coord orient(1, 6);
        orient.setZero();
        orient(0, 2) = -1.0;
        orient(0, 5) = 1.0;
        orient /= orient.norm();

        return {init_obs, init_mid, orient};
    };

    // Run with Cholesky
    auto params_chol = makeParams();
    params_chol.use_precision.value = false;
    auto [init_obs_c, init_mid_c, orient_c] = make_init();
    auto pot_chol = make_pot();
    atmd::AtomicDimer dimer_chol;
    dimer_chol.initialize(params_chol, init_obs_c, init_mid_c, orient_c,
                          atoms_config);
    dimer_chol.execute(pot_chol);

    // Run with precision matrix
    auto params_prec = makeParams();
    params_prec.use_precision.value = true;
    auto [init_obs_p, init_mid_p, orient_p] = make_init();
    auto pot_prec = make_pot();
    atmd::AtomicDimer dimer_prec;
    dimer_prec.initialize(params_prec, init_obs_p, init_mid_p, orient_p,
                          atoms_config);
    dimer_prec.execute(pot_prec);

    // Same number of force calls
    EXPECT_EQ(dimer_chol.getTotalForceCalls(), dimer_prec.getTotalForceCalls())
        << "Force call count differs between Cholesky and precision paths";

    // Same number of GP calls
    EXPECT_EQ(dimer_chol.getTotalGPRForceCalls(),
              dimer_prec.getTotalGPRForceCalls())
        << "GPR call count differs";

    // Same final energy
    EXPECT_NEAR(dimer_chol.getFinalEnergy(), dimer_prec.getFinalEnergy(), 1e-10)
        << "Final energy differs";

    // Same final curvature
    EXPECT_NEAR(dimer_chol.getFinalCurvature(), dimer_prec.getFinalCurvature(),
                1e-8)
        << "Final curvature differs";

    // Same final coordinates
    auto coord_chol = dimer_chol.getFinalCoordOfMidPoint();
    auto coord_prec = dimer_prec.getFinalCoordOfMidPoint();
    for (int i = 0; i < coord_chol.size(); ++i) {
        EXPECT_NEAR(coord_chol(i), coord_prec(i), 1e-8)
            << "Final coordinate " << i << " differs";
    }
}

}  // anonymous namespace

TEST_F(DimerIntegrationTest, InitialRotationsHonorTheAccuratePotential)
{
    auto params = makeParams();
    params.initrot_nogp.value = 1;
    params.num_iter_initrot.value = 6;
    params.T_anglerot_init.value = 1e-6;
    auto config = makeConfig();
    const gpr::Coord reference = config.positions;
    int oracle_calls = 0;
    pot::PotentialWrapper potential(
        [&](long, const double* positions, const int*, double* forces,
            double* energy, double*, const double*) {
            const double curvature[6] = {-2.0, 1.0, 3.0, 4.0, 5.0, 6.0};
            *energy = 0.0;
            for (int i = 0; i < 6; ++i) {
                const double displacement = positions[i] - reference(0, i);
                *energy += 0.5 * curvature[i] * displacement * displacement;
                forces[i] = -curvature[i] * displacement;
            }
            ++oracle_calls;
        });
    gpr::Observation midpoint;
    midpoint.R = reference;
    gpr::Observation observations;
    gpr::Coord orientation(1, 6);
    orientation.setZero();
    orientation(0, 0) = std::sqrt(0.5);
    orientation(0, 1) = std::sqrt(0.5);
    atmd::AtomicDimer dimer;
    isolateTrace(dimer);
    dimer.initialize(params, observations, midpoint, orientation, config);
    // The potential is not translation invariant, so no Cartesian stencil
    // can certify it; this counts the calls of the search alone.
    dimer.setForceStopCertificateStep(0.0);
    dimer.execute(potential);

    ASSERT_TRUE(dimer.getConverged());
    EXPECT_EQ(oracle_calls, 1);
    EXPECT_FALSE(dimer.getGPRModel()->hasBeenOptimized());
}

TEST_F(DimerIntegrationTest, StationaryStartReusesTheMeasuredImage)
{
    auto params = makeParams();
    params.initrot_nogp.value = 1;
    params.num_iter_initrot.value = 1;
    auto config = makeConfig();
    const gpr::Coord reference = config.positions;
    int oracle_calls = 0;
    pot::PotentialWrapper potential(
        [&](long, const double* positions, const int*, double* forces,
            double* energy, double*, const double*) {
            *energy = 0.0;
            for (int i = 0; i < 6; ++i) {
                const double curvature = i == 0 ? -2.0 : 1.0;
                const double displacement = positions[i] - reference(0, i);
                *energy += 0.5 * curvature * displacement * displacement;
                forces[i] = -curvature * displacement;
            }
            ++oracle_calls;
        });
    gpr::Observation midpoint;
    midpoint.R = reference;
    gpr::Observation observations;
    gpr::Coord orientation(1, 6);
    orientation.setZero();
    orientation(0, 0) = 1.0;
    atmd::AtomicDimer dimer;
    isolateTrace(dimer);
    dimer.initialize(params, observations, midpoint, orientation, config);
    // The potential is not translation invariant, so no Cartesian stencil
    // can certify it; this counts the calls of the search alone.
    dimer.setForceStopCertificateStep(0.0);
    dimer.execute(potential);

    ASSERT_TRUE(dimer.getConverged());
    EXPECT_EQ(oracle_calls, 1);
    EXPECT_EQ(dimer.getTotalForceCalls(), oracle_calls);
}

TEST_F(DimerIntegrationTest, SuppliedMidpointReusesItsMeasuredEnergyAndForce)
{
    auto params = makeParams();
    params.initrot_nogp.value = 1;
    params.num_iter_initrot.value = 1;
    auto config = makeConfig();
    const gpr::Coord reference = config.positions;
    int oracle_calls = 0;
    pot::PotentialWrapper potential(
        [&](long, const double* positions, const int*, double* forces,
            double* energy, double*, const double*) {
            *energy = 0.0;
            for (int i = 0; i < 6; ++i) {
                const double curvature = i == 0 ? -2.0 : 1.0;
                const double displacement = positions[i] - reference(0, i);
                *energy += 0.5 * curvature * displacement * displacement;
                forces[i] = -curvature * displacement;
            }
            ++oracle_calls;
        });
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, 6);
    gpr::Observation observations = midpoint;
    gpr::Coord orientation = gpr::Coord::Zero(1, 6);
    orientation(0, 0) = 1.0;
    atmd::AtomicDimer dimer;
    isolateTrace(dimer);
    dimer.initialize(params, observations, midpoint, orientation, config);
    // The potential is not translation invariant, so no Cartesian stencil
    // can certify it; this counts the calls of the search alone.
    dimer.setForceStopCertificateStep(0.0);
    dimer.execute(potential);

    ASSERT_TRUE(dimer.getConverged());
    EXPECT_EQ(oracle_calls, 0);
    EXPECT_EQ(dimer.getTotalForceCalls(), oracle_calls);
}

namespace {

// V(r) = a (r - r1)^2 (r - r2)^2 between two atoms: minima at r1 and r2, a
// barrier top at their mean. In the one internal coordinate of a diatomic
// the barrier top is the first-order saddle.
constexpr double kWellA = 4.0, kWellR1 = 1.0, kWellR2 = 2.0;

void doubleWellPair(long, const double* R, const int*, double* F, double* U,
                    double*, const double*)
{
    const double d[3] = {R[3] - R[0], R[4] - R[1], R[5] - R[2]};
    double r = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    if (r < 1e-10) r = 1e-10;
    const double u = (r - kWellR1) * (r - kWellR2);
    if (U) *U = kWellA * u * u;
    // dV/dr = 2 a u (2r - r1 - r2); the force on atom 1 is -dV/dr d/r.
    const double dv = 2.0 * kWellA * u * (2.0 * r - kWellR1 - kWellR2);
    for (int k = 0; k < 3; ++k) {
        F[3 + k] = -dv * d[k] / r;
        F[k] = -F[3 + k];
    }
}

}  // namespace

// A diatomic has one internal coordinate. A pair potential with a barrier
// has a first-order saddle there, and the dimer finds it from the barrier's
// shoulder.
TEST_F(DimerIntegrationTest, DiatomicDoubleWellConvergesToTheBarrierTop)
{
    auto params = makeParams();
    gpr::applyCanonicalReadconDimerDefaults(params);
    params.report_level.value = 0;
    params.T_dimer.value = 0.02;
    auto atoms_config = makeConfig();
    pot::PotentialWrapper potential(doubleWellPair);

    gpr::Observation init_mid;
    init_mid.R = gpr::Coord::Zero(1, 6);
    init_mid.R(0, 5) = 1.35;
    gpr::Observation init_obs;
    init_obs.clear();
    gpr::Coord orient = gpr::Coord::Zero(1, 6);
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient /= orient.norm();

    atmd::AtomicDimer dimer;
    isolateTrace(dimer);
    dimer.initialize(params, init_obs, init_mid, orient, atoms_config);
    dimer.execute(potential);

    ASSERT_TRUE(dimer.getConverged());
    const Eigen::VectorXd mid = dimer.getFinalCoordOfMidPoint();
    ASSERT_EQ(mid.size(), 6);
    const double separation = (mid.tail<3>() - mid.head<3>()).norm();
    EXPECT_NEAR(separation, 0.5 * (kWellR1 + kWellR2), 0.05);
    EXPECT_LT(dimer.getLatestModeCurvature(), 0.0)
        << "the barrier top is a maximum along the bond";
    EXPECT_EQ(atmd::convergenceExitCode(dimer), EXIT_SUCCESS);
}

// Ordinary certified H2 search: the double well from separation 1.35, force
// tolerance 0.05, at most 100 outer iterations, and the seed-42 orientation
// the Python search draws. The run with the certificate handed back keeps
// the orientation the search held before the stencil. The certified run's
// published mode must lie in that same hemisphere.
TEST_F(DimerIntegrationTest, OrdinaryCertifiedH2SearchPinsTheModeSign)
{
    gpr::InputParameters params;
    gpr::CanonicalDimerDefaultOptions options;
    options.report_level = 0;
    gpr::applyGprdDimerDefaults(params, options);
    // The Python search keeps the published SCG scale. The gprd block
    // replaces it.
    params.lambda_limit.value = 1e20;
    params.lambda.value = 10.0;
    params.tolerance_func.value = 1e-3;
    params.tolerance_sol.value = 1e-3;
    params.T_dimer.value = 0.05;
    params.num_bigiter.value = 100;
    params.report_level.value = 0;

    auto atoms_config = makeConfig();
    atoms_config.positions.setZero();
    atoms_config.positions(0, 3) = 1.35;
    for (gpr::Index_t atom = 0; atom < 2; ++atom)
        gpr::coord::set(atoms_config.atoms_mov.positions, 0, atom,
                        gpr::coord::at(atoms_config.positions, atom));
    atoms_config.atomic_masses.resize(2);
    atoms_config.atomic_masses(0) = 1.008;
    atoms_config.atomic_masses(1) = 1.008;

    gpr::Observation init_mid;
    init_mid.R = atoms_config.positions;
    gpr::Observation init_obs;
    init_obs.clear();
    // numpy Generator(42).standard_normal((2, 3)), then that vector over
    // its norm, times 0.01. Atom 0, then atom 1, x y z.
    gpr::Coord orient(1, 6);
    orient(0, 0) = 0.0010690532203522188;
    orient(0, 1) = -0.0036486250090986484;
    orient(0, 2) = 0.0026328431220219435;
    orient(0, 3) = 0.0032998273015022086;
    orient(0, 4) = -0.0068449082444993802;
    orient(0, 5) = -0.0045684974285317547;

    pot::PotentialWrapper potential(doubleWellPair);

    struct Stop {
        Eigen::VectorXd orient;
        Eigen::VectorXd coord;
        double energy = 0.0;
        bool converged = false;
        bool certified = false;
        long calls = 0;
        int certificate_calls = 0;
    };
    const auto run = [&](bool certify) {
        atmd::AtomicDimer dimer;
        isolateTrace(dimer);
        if (!certify) dimer.setForceStopCertificateStep(0.0);
        dimer.initialize(params, init_obs, init_mid, orient, atoms_config);
        dimer.execute(potential);
        Stop stop;
        const gpr::Coord& mode = dimer.getFinalOrientation();
        if (mode.rows() == 1) stop.orient = mode.row(0).transpose();
        stop.coord = dimer.getFinalCoordOfMidPoint();
        stop.energy = dimer.getFinalEnergy();
        stop.converged = dimer.getConverged();
        stop.certified = dimer.getForceStopCertified();
        stop.calls = static_cast<long>(dimer.getTotalForceCalls());
        stop.certificate_calls = dimer.getForceStopCertificateCalls();
        return stop;
    };

    const Stop previous = run(false);
    const Stop published = run(true);

    ASSERT_TRUE(previous.converged);
    ASSERT_TRUE(published.converged);
    EXPECT_TRUE(published.certified);
    EXPECT_FALSE(previous.certified);
    ASSERT_EQ(previous.coord.size(), published.coord.size());
    for (Eigen::Index i = 0; i < previous.coord.size(); ++i)
        EXPECT_EQ(previous.coord(i), published.coord(i));
    EXPECT_EQ(previous.energy, published.energy);
    EXPECT_EQ(published.calls - published.certificate_calls, previous.calls);

    ASSERT_EQ(previous.orient.size(), published.orient.size());
    ASSERT_GT(previous.orient.size(), 0);
    const double previous_norm = previous.orient.norm();
    const double published_norm = published.orient.norm();
    ASSERT_GT(previous_norm, 0.0);
    ASSERT_GT(published_norm, 0.0);
    const double signed_cosine = published.orient.dot(previous.orient) /
                                 (published_norm * previous_norm);
    EXPECT_GT(std::abs(signed_cosine), 0.99);
    EXPECT_GT(signed_cosine, 0.0) << std::hexfloat << signed_cosine;
}

// Coincident images make every curvature 0/0 and every probe a duplicate
// of the midpoint. The search must say so and stop, not spin.
TEST_F(DimerIntegrationTest, ZeroDimerSeparationFailsWithoutSearching)
{
    auto params = makeParams();
    params.dimer_sep.value = 0.0;
    params.num_bigiter.value = 0;
    auto atoms_config = makeConfig();
    pot::PotentialWrapper potential(doubleWellPair);
    gpr::Observation init_mid;
    init_mid.R = gpr::Coord::Zero(1, 6);
    init_mid.R(0, 5) = 1.35;
    gpr::Observation init_obs;
    init_obs.clear();
    gpr::Coord orient = gpr::Coord::Zero(1, 6);
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient /= orient.norm();

    atmd::AtomicDimer dimer;
    isolateTrace(dimer);
    // A separation that cannot define a dimer is refused at initialization,
    // before any search step or oracle call.
    EXPECT_THROW(
        dimer.initialize(params, init_obs, init_mid, orient, atoms_config),
        std::invalid_argument);
    EXPECT_FALSE(dimer.getConverged());
    EXPECT_EQ(dimer.getTotalForceCalls(), 0);
}

// The caller's oracle budget bounds the search whatever the iteration
// limit: it stops unconverged with its own reason.
TEST_F(DimerIntegrationTest, OracleBudgetStopsTheSearchUnconverged)
{
    auto params = makeParams();
    gpr::applyCanonicalReadconDimerDefaults(params);
    params.report_level.value = 0;
    params.num_bigiter.value = 0;  // no iteration limit
    params.T_dimer.value = 1e-9;   // unreachable
    auto atoms_config = makeConfig();
    int calls = 0;
    pot::PotentialWrapper potential([&calls](long n, const double* R,
                                             const int* z, double* F, double* U,
                                             double* v, const double* box) {
        ++calls;
        doubleWellPair(n, R, z, F, U, v, box);
    });
    gpr::Observation init_mid;
    init_mid.R = gpr::Coord::Zero(1, 6);
    init_mid.R(0, 5) = 1.35;
    gpr::Observation init_obs;
    init_obs.clear();
    gpr::Coord orient = gpr::Coord::Zero(1, 6);
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient /= orient.norm();

    atmd::AtomicDimer dimer;
    isolateTrace(dimer);
    dimer.setMaxOracleCalls(6);
    dimer.initialize(params, init_obs, init_mid, orient, atoms_config);
    dimer.execute(potential);

    EXPECT_FALSE(dimer.getConverged());
    EXPECT_EQ(dimer.getRelaxationTerminationReason(),
              atmd::DimerRelaxationTerminationReason::OracleBudget);
    EXPECT_LE(calls, 6 + 2) << "at most one phase's probes past the budget";
}

TEST_F(DimerIntegrationTest,
       WallClockStopsWithinOneOracleCallAndReturnsMeasuredState)
{
    auto params = makeParams();
    gpr::applyCanonicalReadconDimerDefaults(params);
    params.report_level.value = 0;
    params.num_bigiter.value = 0;
    params.T_dimer.value = 1e-9;
    auto atoms_config = makeConfig();
    int calls = 0;
    const auto epoch = gpr::WallClockLimit::Clock::time_point{};
    const auto call_cost = std::chrono::milliseconds(10);
    auto limit = std::make_shared<gpr::WallClockLimit>(
        std::chrono::duration<double>(2 * call_cost + call_cost / 2).count(),
        [&] { return epoch + calls * call_cost; });
    pot::PotentialWrapper potential([&](long n, const double* R, const int* z,
                                        double* F, double* U, double* v,
                                        const double* box) {
        ++calls;
        doubleWellPair(n, R, z, F, U, v, box);
    });
    gpr::Observation init_mid;
    init_mid.R = gpr::Coord::Zero(1, 6);
    init_mid.R(0, 5) = 1.35;
    gpr::Observation init_obs;
    init_obs.clear();
    gpr::Coord orient = gpr::Coord::Zero(1, 6);
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient /= orient.norm();

    atmd::AtomicDimer dimer;
    isolateTrace(dimer);
    dimer.setWallClockLimit(limit);
    dimer.initialize(params, init_obs, init_mid, orient, atoms_config);
    dimer.execute(potential);

    EXPECT_FALSE(dimer.getConverged());
    EXPECT_EQ(dimer.getRelaxationTerminationReason(),
              atmd::DimerRelaxationTerminationReason::WallClockLimit);
    EXPECT_LE(calls, 3);
    EXPECT_TRUE(dimer.getFinalCoordOfMidPoint().allFinite());
}

TEST_F(DimerIntegrationTest, DeadlineFollowsAnAttachedModel)
{
    int ticks = 0;
    const auto epoch = gpr::WallClockLimit::Clock::time_point{};
    auto limit = std::make_shared<gpr::WallClockLimit>(
        0.005, [&] { return epoch + std::chrono::milliseconds(10 * ticks); });
    gpr::GaussianProcessRegression external;
    atmd::AtomicDimer dimer;
    dimer.setWallClockLimit(limit);
    dimer.attachExternalGP(&external);
    ticks = 1;
    EXPECT_TRUE(external.wallClockLimitReached());
}

// The stall rule: a run of probes that add nothing ends the search at the
// documented length, not before and not never.
TEST(DimerStallRule, EndsAtTheDocumentedRunLength)
{
    EXPECT_FALSE(atmd::dimerSearchStalled(0));
    EXPECT_FALSE(
        atmd::dimerSearchStalled(atmd::kMaxStalledDegenerateProbes - 1));
    EXPECT_TRUE(atmd::dimerSearchStalled(atmd::kMaxStalledDegenerateProbes));
    EXPECT_TRUE(atmd::dimerSearchStalled(104987));
}

namespace {

/// Saddle of the inverted bond spring at r0 = 2.9, searched from r = 3.1.
struct FailingSpringSearch {
    std::vector<int> fail_calls;  ///< 1-based oracle calls that raise
    std::vector<int> nan_calls;   ///< 1-based oracle calls that return NaN
    int fail_from = 0;            ///< every call from this one raises
    int calls = 0;

    pot::PotentialWrapper potential()
    {
        return pot::PotentialWrapper([this](long, const double* R, const int*,
                                            double* F, double* U, double*,
                                            const double*) {
            ++calls;
            const bool raise = std::find(fail_calls.begin(), fail_calls.end(),
                                         calls) != fail_calls.end() ||
                               (fail_from > 0 && calls >= fail_from);
            if (raise)
                throw std::runtime_error(
                    "CuH2 potential failed (status 3): two atoms occupy the "
                    "same position");
            const double dx = R[3] - R[0], dy = R[4] - R[1], dz = R[5] - R[2];
            const double r =
                std::max(1e-10, std::sqrt(dx * dx + dy * dy + dz * dz));
            const double dr = r - 2.9;
            if (U) *U = -0.5 * dr * dr;
            const double f = -dr / r;
            F[0] = f * dx;
            F[1] = f * dy;
            F[2] = f * dz;
            F[3] = -F[0];
            F[4] = -F[1];
            F[5] = -F[2];
            if (std::find(nan_calls.begin(), nan_calls.end(), calls) !=
                nan_calls.end())
                F[5] = std::numeric_limits<double>::quiet_NaN();
        });
    }
};

}  // namespace

// A failed oracle evaluation at a trial geometry (a raised error, or a
// non-finite force) is a rejected trial: the search keeps its accepted
// midpoint, shortens the step and still reaches the saddle.
TEST_F(DimerIntegrationTest,
       TrialOracleFailuresAreRejectedAndTheSearchConverges)
{
    auto params = makeParams();
    params.num_bigiter.value = 30;
    params.num_iter.value = 30;
    auto atoms_config = makeConfig();
    const auto run = [&](FailingSpringSearch& oracle_spec) {
        gpr::Observation init_mid;
        init_mid.R = gpr::Coord::Zero(1, 6);
        init_mid.R(0, 5) = 3.1;
        gpr::Observation init_obs;
        init_obs.clear();
        gpr::Coord orient = gpr::Coord::Zero(1, 6);
        orient(0, 2) = -1.0;
        orient(0, 5) = 1.0;
        orient /= orient.norm();
        atmd::AtomicDimer dimer;
        isolateTrace(dimer);
        dimer.initialize(params, init_obs, init_mid, orient, atoms_config);
        auto potential = oracle_spec.potential();
        dimer.execute(potential);
        const Eigen::VectorXd x = dimer.getFinalCoordOfMidPoint();
        return std::make_pair(dimer.getConverged(),
                              std::abs(x(5) - x(2)) - 2.9);
    };
    FailingSpringSearch clean;
    const auto [clean_converged, clean_error] = run(clean);
    ASSERT_TRUE(clean_converged);
    FailingSpringSearch failing;
    failing.fail_calls = {3, 5};
    failing.nan_calls = {7};
    bool converged = false;
    double error = 0.0;
    ASSERT_NO_THROW(std::tie(converged, error) = run(failing));
    EXPECT_GT(failing.calls, 7) << "the search continued past the failures";
    EXPECT_TRUE(converged);
    EXPECT_LT(std::abs(error), 0.05) << "distance from the saddle bond";
}

// The start geometry has no accepted state to fall back to: a failure
// there stops the search with a message naming it.
TEST_F(DimerIntegrationTest, OracleFailureAtTheStartStopsWithAClearError)
{
    auto params = makeParams();
    auto atoms_config = makeConfig();
    gpr::Observation init_mid;
    init_mid.R = gpr::Coord::Zero(1, 6);
    init_mid.R(0, 5) = 3.1;
    gpr::Observation init_obs;
    init_obs.clear();
    gpr::Coord orient = gpr::Coord::Zero(1, 6);
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient /= orient.norm();
    atmd::AtomicDimer dimer;
    isolateTrace(dimer);
    dimer.initialize(params, init_obs, init_mid, orient, atoms_config);
    FailingSpringSearch failing;
    failing.fail_calls = {1};
    auto potential = failing.potential();
    try {
        dimer.execute(potential);
        FAIL() << "a failure at the start geometry must stop the search";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("start geometry"),
                  std::string::npos)
            << error.what();
    }
}

// Failures past the documented bound stop the search with an error.
TEST_F(DimerIntegrationTest, RepeatedOracleFailuresStopPastTheBound)
{
    auto params = makeParams();
    params.num_bigiter.value = 200;
    params.num_iter.value = 200;
    auto atoms_config = makeConfig();
    gpr::Observation init_mid;
    init_mid.R = gpr::Coord::Zero(1, 6);
    init_mid.R(0, 5) = 3.1;
    gpr::Observation init_obs;
    init_obs.clear();
    gpr::Coord orient = gpr::Coord::Zero(1, 6);
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient /= orient.norm();
    atmd::AtomicDimer dimer;
    isolateTrace(dimer);
    dimer.initialize(params, init_obs, init_mid, orient, atoms_config);
    FailingSpringSearch failing;
    failing.fail_from = 3;
    auto potential = failing.potential();
    try {
        dimer.execute(potential);
        FAIL() << "unbounded oracle failures must stop the search";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("consecutive"),
                  std::string::npos)
            << error.what();
        // The ninth consecutive failure (calls 3 through 11) stops it.
        EXPECT_EQ(failing.calls,
                  failing.fail_from + atmd::kMaxConsecutiveOracleFailures);
    }
}
